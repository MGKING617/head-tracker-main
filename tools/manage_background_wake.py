#!/usr/bin/env python3
"""Install and manage the per-user Head Mouse wake-word LaunchAgent."""

from __future__ import annotations

import argparse
import os
import plistlib
import subprocess
import sys
import tempfile
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional


LABEL = "com.igyeongmin.headmouse.wake-launcher"
PLIST_FILENAME = f"{LABEL}.plist"
DEFAULT_WAKE_WORD = "Hey Dongwoo"
DEFAULT_LANGUAGE = "en-US"


def project_directory() -> Path:
    return Path(__file__).resolve().parent.parent


def launch_agent_path(home: Path) -> Path:
    return Path(home) / "Library" / "LaunchAgents" / PLIST_FILENAME


def log_path(home: Path) -> Path:
    return Path(home) / "Library" / "Logs" / "HeadMouse" / "wake-launcher.log"


def service_target(uid: Optional[int] = None) -> str:
    actual_uid = os.getuid() if uid is None else int(uid)
    return f"gui/{actual_uid}/{LABEL}"


def service_domain(uid: Optional[int] = None) -> str:
    actual_uid = os.getuid() if uid is None else int(uid)
    return f"gui/{actual_uid}"


def build_launch_agent_payload(
    project_dir: Path,
    home: Path,
    *,
    wake_word: str = DEFAULT_WAKE_WORD,
    language: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    root = Path(project_dir).resolve()
    python_executable = root / ".venv" / "bin" / "python"
    launcher_script = root / "background_wake_launcher.py"
    return {
        "Label": LABEL,
        "ProgramArguments": [
            str(python_executable),
            "-u",
            str(launcher_script),
            "--project-dir",
            str(root),
            "--wake-word",
            wake_word,
            "--language",
            language,
            "--log-path",
            str(log_path(home)),
        ],
        "WorkingDirectory": str(root),
        "LimitLoadToSessionType": "Aqua",
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 10,
        "ExitTimeOut": 15,
        "Umask": 0o077,
        "StandardOutPath": "/dev/null",
        "StandardErrorPath": "/dev/null",
    }


def validate_project(project_dir: Path) -> None:
    root = Path(project_dir).resolve()
    checks = (
        (root / ".venv" / "bin" / "python", "가상환경 Python"),
        (root / "background_wake_launcher.py", "백그라운드 실행기"),
        (root / "head_mouse.py", "헤드 마우스"),
        (
            root
            / "VoiceHelper"
            / "HeadMouseVoice.app"
            / "Contents"
            / "MacOS"
            / "HeadMouseVoice",
            "음성 호출어 도우미",
        ),
    )
    for path, label in checks:
        if not path.is_file():
            raise FileNotFoundError(f"{label} 없음: {path}")
    for path, label in (checks[0], checks[-1]):
        if not os.access(path, os.X_OK):
            raise PermissionError(f"{label} 실행 권한 없음: {path}")


def authorize_voice_helper(project_dir: Path) -> None:
    """Verify the signed helper's mic and speech grants in GUI context."""

    root = Path(project_dir).resolve()
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    from background_wake_launcher import (  # pylint: disable=import-outside-toplevel
        LauncherPaths,
        run_voice_helper,
    )

    outcome = run_voice_helper(
        LauncherPaths.from_project(root),
        ["--authorize-only"],
        threading.Event(),
        timeout=65.0,
    )
    if outcome.error:
        raise RuntimeError(outcome.error)


def validate_wake_settings(wake_word: str, language: str) -> tuple[str, str]:
    normalized_wake_word = re.sub(
        r"\s+", " ", str(wake_word or "")
    ).strip()
    if (
        not normalized_wake_word
        or len(normalized_wake_word) > 32
        or normalized_wake_word.startswith("--")
        or any(
            ord(character) < 32 or ord(character) == 127
            for character in normalized_wake_word
        )
    ):
        raise ValueError("호출어는 1~32자의 일반 문구여야 합니다")
    normalized_language = str(language or "").strip()
    if not re.fullmatch(
        r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*",
        normalized_language,
    ):
        raise ValueError("음성 언어 코드 형식이 올바르지 않습니다")
    return normalized_wake_word, normalized_language


def write_launch_agent(
    destination: Path,
    payload: dict[str, Any],
) -> None:
    data = plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=False)
    write_launch_agent_data(destination, data)


def write_launch_agent_data(destination: Path, data: bytes) -> None:
    destination.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        os.replace(temporary, destination)
        destination.chmod(0o600)
    finally:
        temporary.unlink(missing_ok=True)


def run_launchctl(
    arguments: list[str],
    *,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/launchctl", *arguments],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
    )


def service_is_loaded() -> bool:
    return run_launchctl(["print", service_target()]).returncode == 0


def launchctl_state(output: str) -> str:
    for line in str(output or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("state ="):
            return stripped.partition("=")[2].strip()
    return ""


def wait_until_running(timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        result = run_launchctl(["print", service_target()])
        if result.returncode == 0 and launchctl_state(result.stdout) == "running":
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.10)


def wait_until_unloaded(timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        if not service_is_loaded():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.10)


def bootstrap_service(
    destination: Path,
    timeout: float = 5.0,
) -> subprocess.CompletedProcess[str]:
    """Retry launchd's brief post-bootout EIO transition."""

    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        result = run_launchctl(
            ["bootstrap", service_domain(), str(destination)]
        )
        if result.returncode == 0:
            return result
        if service_is_loaded():
            return subprocess.CompletedProcess(
                result.args,
                0,
                result.stdout,
                result.stderr,
            )
        detail = (result.stderr or result.stdout or "").casefold()
        if (
            "input/output error" not in detail
            or time.monotonic() >= deadline
        ):
            return result
        time.sleep(0.20)


def bootout_existing(*, allow_missing: bool = True) -> bool:
    result = run_launchctl(["bootout", service_target()])
    if result.returncode == 0:
        if not wait_until_unloaded():
            raise RuntimeError("기존 자동 시작 프로세스 종료 시간 초과")
        return True
    detail = (result.stderr or result.stdout or "").strip()
    normalized = detail.casefold()
    missing = any(
        marker in normalized
        for marker in (
            "no such process",
            "could not find service",
            "service not found",
        )
    )
    if allow_missing and (result.returncode == 3 or missing):
        return False
    raise RuntimeError(detail or "기존 자동 시작 중지 실패")


def install(
    project_dir: Path,
    home: Path,
    *,
    wake_word: str,
    language: str,
) -> int:
    wake_word, language = validate_wake_settings(wake_word, language)
    validate_project(project_dir)
    authorize_voice_helper(project_dir)
    destination = launch_agent_path(home)
    launch_log = log_path(home)
    launch_log.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    launch_log.parent.chmod(0o700)
    old_plist = destination.read_bytes() if destination.is_file() else None
    old_loaded = service_is_loaded()
    if old_loaded:
        bootout_existing()
    payload = build_launch_agent_payload(
        project_dir,
        home,
        wake_word=wake_word,
        language=language,
    )
    try:
        write_launch_agent(destination, payload)

        lint = subprocess.run(
            ["/usr/bin/plutil", "-lint", str(destination)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if lint.returncode != 0:
            raise RuntimeError(
                (lint.stderr or lint.stdout or "LaunchAgent 형식 오류").strip()
            )

        enabled = run_launchctl(["enable", service_target()])
        if enabled.returncode != 0:
            raise RuntimeError(
                (enabled.stderr or enabled.stdout or "자동 시작 활성화 실패").strip()
            )
        bootstrap = bootstrap_service(destination)
        if bootstrap.returncode != 0:
            raise RuntimeError(
                (
                    bootstrap.stderr
                    or bootstrap.stdout
                    or "자동 시작 등록 실패"
                ).strip()
            )
        kickstart = run_launchctl(["kickstart", service_target()])
        if kickstart.returncode != 0:
            raise RuntimeError(
                (
                    kickstart.stderr
                    or kickstart.stdout
                    or "자동 시작 즉시 실행 실패"
                ).strip()
            )
        if not wait_until_running():
            raise RuntimeError("자동 시작 프로세스가 실행 상태에 도달하지 못함")
    except Exception as exc:
        rollback_errors: list[str] = []
        try:
            if service_is_loaded():
                bootout_existing()
        except RuntimeError as rollback_exc:
            rollback_errors.append(str(rollback_exc))
        if old_plist is None:
            try:
                destination.unlink(missing_ok=True)
            except OSError as rollback_exc:
                rollback_errors.append(str(rollback_exc))
        else:
            try:
                write_launch_agent_data(destination, old_plist)
                if old_loaded:
                    restored = bootstrap_service(destination)
                    if restored.returncode != 0:
                        rollback_errors.append(
                            (
                                restored.stderr
                                or restored.stdout
                                or "이전 자동 시작 복구 실패"
                            ).strip()
                        )
            except OSError as rollback_exc:
                rollback_errors.append(str(rollback_exc))
        if rollback_errors:
            raise RuntimeError(
                f"{exc} · 이전 설정 복구 오류: "
                + " · ".join(rollback_errors)
            ) from exc
        raise
    print(f'자동 시작 켜짐 · 백그라운드에서 "{wake_word}" 대기')
    print(f"음성 인식: {language}")
    print(f"설정 파일: {destination}")
    print(f"로그: {launch_log}")
    return 0


def status(home: Path) -> int:
    destination = launch_agent_path(home)
    result = run_launchctl(["print", service_target()])
    if result.returncode != 0:
        print("자동 시작: 꺼짐")
        print(f"설정 파일: {'있음' if destination.is_file() else '없음'}")
        return 1
    state = launchctl_state(result.stdout)
    if state == "running":
        print("자동 시작: 실행 중")
    else:
        print(f"자동 시작: 등록됨 · {state or '상태 확인 불가'}")
    if state:
        print(f"state = {state}")
    printed: set[str] = set()
    for line in result.stdout.splitlines():
        stripped = line.strip()
        key = stripped.partition("=")[0].strip()
        if (
            key in {"pid", "last exit code"}
            and key not in printed
        ):
            print(stripped)
            printed.add(key)
    return 0 if state == "running" else 1


def restart(home: Path) -> int:
    destination = launch_agent_path(home)
    if not destination.is_file():
        raise RuntimeError("자동 시작 설정 없음 · 먼저 install 실행")
    if service_is_loaded():
        bootout_existing()
    bootstrap = bootstrap_service(destination)
    if bootstrap.returncode != 0:
        raise RuntimeError(
            (
                bootstrap.stderr
                or bootstrap.stdout
                or "자동 시작 재등록 실패"
            ).strip()
        )
    kickstart = run_launchctl(["kickstart", service_target()])
    if kickstart.returncode != 0:
        raise RuntimeError(
            (
                kickstart.stderr
                or kickstart.stdout
                or "자동 시작 재실행 실패"
            ).strip()
        )
    if not wait_until_running():
        raise RuntimeError("자동 시작 프로세스가 실행 상태에 도달하지 못함")
    print("자동 시작 다시 실행됨")
    return 0


def uninstall(home: Path) -> int:
    destination = launch_agent_path(home)
    if service_is_loaded():
        bootout_existing()
    destination.unlink(missing_ok=True)
    print("자동 시작 꺼짐")
    print("권한과 사용자 설정은 유지됨")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='로그인 후 "Hey Dongwoo" 백그라운드 자동 실행 관리'
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    install_parser = subparsers.add_parser("install")
    install_parser.add_argument("--wake-word", default=DEFAULT_WAKE_WORD)
    install_parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    subparsers.add_parser("status")
    subparsers.add_parser("restart")
    subparsers.add_parser("uninstall")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    project_dir = project_directory()
    home = Path.home()
    try:
        if args.command == "install":
            return install(
                project_dir,
                home,
                wake_word=str(args.wake_word),
                language=str(args.language),
            )
        if args.command == "status":
            return status(home)
        if args.command == "restart":
            return restart(home)
        return uninstall(home)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"자동 시작 설정 실패: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
