"""Login-time wake-word supervisor for Head Mouse on macOS.

Only the signed background VoiceHelper owns the microphone while Head Mouse is
closed.  After the configured wake phrase is detected, the helper exits before
the full camera application is launched.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from runtime_lock import (
    ExclusiveProcessLock,
    app_support_directory,
    head_mouse_lock_path,
    process_lock_is_held,
    wake_launcher_lock_path,
)


DEFAULT_WAKE_WORD = "Hey Dongwoo"
DEFAULT_LANGUAGE = "en-US"
WAKE_SESSION_SECONDS = 70.0
PERMISSION_RETRY_SECONDS = 15.0
ERROR_RETRY_SECONDS = 2.0
NORMAL_RETRY_SECONDS = 0.25
LAUNCH_GRACE_SECONDS = 2.0
CANCEL_PID_HANDSHAKE_SECONDS = 1.5
HELPER_EXIT_GRACE_SECONDS = 1.5
PUBLIC_LOG_MAX_BYTES = 512 * 1024
_PUBLIC_LOG_PATH: Optional[Path] = None


@dataclass(frozen=True)
class LauncherPaths:
    project_dir: Path
    python_executable: Path
    head_mouse_script: Path
    voice_app: Path
    state_dir: Path

    @classmethod
    def from_project(cls, project_dir: Path) -> "LauncherPaths":
        root = Path(project_dir).resolve()
        return cls(
            project_dir=root,
            python_executable=root / ".venv" / "bin" / "python",
            head_mouse_script=root / "head_mouse.py",
            voice_app=root / "VoiceHelper" / "HeadMouseVoice.app",
            state_dir=app_support_directory(),
        )

    @property
    def voice_executable(self) -> Path:
        return self.voice_app / "Contents" / "MacOS" / "HeadMouseVoice"

    def validate(self) -> None:
        checks = (
            (self.python_executable, "가상환경 Python"),
            (self.head_mouse_script, "Head Mouse 실행 파일"),
            (self.voice_executable, "음성 호출어 도우미"),
        )
        for path, label in checks:
            if not path.is_file():
                raise FileNotFoundError(f"{label} 없음: {path}")
        if not os.access(self.python_executable, os.X_OK):
            raise PermissionError(
                f"가상환경 Python 실행 권한 없음: {self.python_executable}"
            )
        if not os.access(self.voice_executable, os.X_OK):
            raise PermissionError(
                f"음성 호출어 도우미 실행 권한 없음: {self.voice_executable}"
            )


@dataclass(frozen=True)
class HelperOutcome:
    text: str = ""
    error: Optional[str] = None
    aborted: bool = False


def normalize_wake_phrase(value: str) -> str:
    return "".join(character.casefold() for character in value if character.isalnum())


def validate_wake_word(value: str) -> str:
    normalized = re.sub(r"\s+", " ", str(value or "")).strip()
    if (
        not normalized
        or len(normalized) > 32
        or normalized.startswith("--")
        or any(ord(character) < 32 or ord(character) == 127 for character in normalized)
    ):
        raise ValueError("호출어는 1~32자의 표시 가능한 문구여야 합니다")
    return normalized


def wake_word_matches(value: str, wake_word: str) -> bool:
    expected = normalize_wake_phrase(wake_word)
    return bool(expected and normalize_wake_phrase(value) == expected)


def _secure_temporary_path(directory: Path, prefix: str, suffix: str) -> Path:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(directory, 0o700)
    except OSError:
        pass
    descriptor, name = tempfile.mkstemp(
        prefix=prefix,
        suffix=suffix,
        dir=directory,
    )
    os.close(descriptor)
    path = Path(name)
    path.unlink(missing_ok=True)
    return path


class VoiceHelperSession:
    """One bounded LaunchServices invocation of HeadMouseVoice.app."""

    def __init__(
        self,
        paths: LauncherPaths,
        arguments: list[str],
        *,
        runner: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
    ) -> None:
        self.paths = paths
        self.output_path = _secure_temporary_path(
            paths.state_dir, "wake-result-", ".json"
        )
        self.pid_path = _secure_temporary_path(
            paths.state_dir, "wake-helper-pid-", ".txt"
        )
        self.ready_path = _secure_temporary_path(
            paths.state_dir, "wake-helper-ready-", ".txt"
        )
        self.created_at = time.monotonic()
        self.helper_pid: Optional[int] = None
        self.process = runner(
            [
                "/usr/bin/open",
                "-n",
                "-W",
                str(paths.voice_app),
                "--args",
                *arguments,
                "--output",
                str(self.output_path),
                "--pid-output",
                str(self.pid_path),
                "--ready-output",
                str(self.ready_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(paths.project_dir),
        )

    def _actual_helper_pid(
        self,
        wait_seconds: float = 0.0,
    ) -> Optional[int]:
        if self.helper_pid is not None:
            return self.helper_pid
        deadline = time.monotonic() + max(0.0, float(wait_seconds))
        while True:
            try:
                value = int(
                    self.pid_path.read_text(encoding="utf-8").strip()
                )
                if value > 1 and value != os.getpid():
                    self.helper_pid = value
                    return value
            except (OSError, TypeError, ValueError):
                pass
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.01)

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except (OSError, ProcessLookupError):
            return False

    def _output_is_ready(self) -> bool:
        try:
            return self.output_path.is_file()
        except OSError:
            return False

    def _completion_status(self) -> Optional[int]:
        # The helper writes JSON atomically. That file is a stronger completion
        # signal than `/usr/bin/open -W`, which can return before the app exits
        # or remain alive after the result is ready.
        if self._output_is_ready():
            return 0
        helper_pid = self._actual_helper_pid()
        if helper_pid is not None:
            if self._pid_is_alive(helper_pid):
                return None
            launcher_status = self.process.poll()
            return 0 if launcher_status is None else launcher_status
        launcher_status = self.process.poll()
        if launcher_status is None:
            return None
        if time.monotonic() - self.created_at < LAUNCH_GRACE_SECONDS:
            return None
        return launcher_status

    def _wait_for_helper_exit(self, timeout: float) -> bool:
        helper_pid = self._actual_helper_pid()
        if helper_pid is None:
            return True
        deadline = time.monotonic() + max(0.0, float(timeout))
        while self._pid_is_alive(helper_pid):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def terminate(self) -> None:
        elapsed = max(0.0, time.monotonic() - self.created_at)
        handshake_seconds = min(
            CANCEL_PID_HANDSHAKE_SECONDS,
            max(0.0, LAUNCH_GRACE_SECONDS - elapsed),
        )
        helper_pid = self._actual_helper_pid(handshake_seconds)
        if helper_pid is not None and self._pid_is_alive(helper_pid):
            try:
                os.kill(helper_pid, signal.SIGTERM)
            except (OSError, ProcessLookupError):
                pass
            if (
                self._pid_is_alive(helper_pid)
                and not self._wait_for_helper_exit(2.5)
            ):
                try:
                    os.kill(helper_pid, signal.SIGKILL)
                except (OSError, ProcessLookupError):
                    pass
                self._wait_for_helper_exit(0.5)
        if self.process.poll() is None:
            try:
                self.process.terminate()
            except (OSError, ProcessLookupError):
                pass
        try:
            self.process.wait(timeout=2.5)
        except subprocess.TimeoutExpired:
            if helper_pid is not None:
                try:
                    os.kill(helper_pid, signal.SIGKILL)
                except (OSError, ProcessLookupError):
                    pass
            try:
                self.process.kill()
            except (OSError, ProcessLookupError):
                pass
            try:
                self.process.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _read_outcome(self) -> HelperOutcome:
        launcher_error = ""
        if self.process.poll() is not None:
            try:
                _, launcher_error = self.process.communicate(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        try:
            if not self.output_path.is_file():
                return HelperOutcome(
                    error=(launcher_error or "").strip()
                    or "음성 호출어 결과 없음"
                )
            payload = json.loads(self.output_path.read_text(encoding="utf-8"))
            text = str(payload.get("text") or "").strip()
            error = str(payload.get("error") or "").strip() or None
            return HelperOutcome(text=text, error=error)
        except (OSError, TypeError, ValueError) as exc:
            return HelperOutcome(error=f"음성 호출어 결과 오류: {exc}")

    def wait(
        self,
        stop_event: threading.Event,
        *,
        abort_if: Optional[Callable[[], bool]] = None,
        timeout: float = WAKE_SESSION_SECONDS,
    ) -> HelperOutcome:
        deadline = time.monotonic() + max(1.0, float(timeout))
        try:
            try:
                while self._completion_status() is None:
                    if stop_event.is_set() or (
                        abort_if is not None and bool(abort_if())
                    ):
                        self.terminate()
                        return HelperOutcome(aborted=True)
                    if time.monotonic() >= deadline:
                        self.terminate()
                        return HelperOutcome(error="음성 호출어 감지 시간 초과")
                    stop_event.wait(0.10)
                outcome = self._read_outcome()
                if not self._wait_for_helper_exit(HELPER_EXIT_GRACE_SECONDS):
                    self.terminate()
                elif self.process.poll() is None:
                    try:
                        self.process.wait(timeout=0.5)
                    except (OSError, subprocess.TimeoutExpired):
                        self.terminate()
                return outcome
            except Exception as exc:
                self.terminate()
                return HelperOutcome(
                    error=f"음성 호출어 상태 확인 실패: {exc}"
                )
        finally:
            for path in (self.output_path, self.pid_path, self.ready_path):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass


def run_voice_helper(
    paths: LauncherPaths,
    arguments: list[str],
    stop_event: threading.Event,
    *,
    abort_if: Optional[Callable[[], bool]] = None,
    timeout: float = WAKE_SESSION_SECONDS,
) -> HelperOutcome:
    try:
        session = VoiceHelperSession(paths, arguments)
    except OSError as exc:
        return HelperOutcome(error=f"음성 호출어 도우미 실행 실패: {exc}")
    return session.wait(stop_event, abort_if=abort_if, timeout=timeout)


def head_mouse_command(
    paths: LauncherPaths,
    wake_word: str,
    language: str,
) -> list[str]:
    return [
        str(paths.python_executable),
        "-u",
        str(paths.head_mouse_script),
        "--no-tutorial",
        "--listen-on-start",
        "--wake-word",
        wake_word,
        "--language",
        language,
    ]


def launch_head_mouse(
    paths: LauncherPaths,
    wake_word: str,
    language: str,
    *,
    runner: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
) -> subprocess.Popen[str]:
    return runner(
        head_mouse_command(paths, wake_word, language),
        cwd=str(paths.project_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )


def _wait_for_head_mouse_to_exit(
    stop_event: threading.Event,
    child: Optional[subprocess.Popen[str]] = None,
) -> None:
    while not stop_event.is_set():
        child_running = child is not None and child.poll() is None
        try:
            lock_held = process_lock_is_held(head_mouse_lock_path())
        except OSError:
            # Losing access to the ownership lock must never reopen the
            # microphone beside a possibly running manual Head Mouse.
            lock_held = True
        if not child_running and not lock_held:
            return
        stop_event.wait(0.50)


def _terminate_head_mouse_child(
    child: Optional[subprocess.Popen[str]],
) -> None:
    """Stop only the Head Mouse process started by this supervisor."""

    if child is None or child.poll() is not None:
        return
    try:
        child.terminate()
    except (OSError, ProcessLookupError):
        return
    try:
        child.wait(timeout=8.0)
        return
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        child.kill()
    except (OSError, ProcessLookupError):
        return
    try:
        child.wait(timeout=2.0)
    except (OSError, subprocess.TimeoutExpired):
        pass


def configure_public_log(path: Optional[Path]) -> None:
    global _PUBLIC_LOG_PATH
    _PUBLIC_LOG_PATH = None if path is None else Path(path).expanduser()


def _append_rotating_public_log(line: str) -> bool:
    path = _PUBLIC_LOG_PATH
    if path is None:
        return False
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
        if path.is_file() and path.stat().st_size >= PUBLIC_LOG_MAX_BYTES:
            backup = path.with_suffix(path.suffix + ".1")
            backup.unlink(missing_ok=True)
            os.replace(path, backup)
            os.chmod(backup, 0o600)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.write("\n")
        os.chmod(path, 0o600)
        return True
    except OSError:
        return False


def _public_log(message: str, *, error: bool = False) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    if not _append_rotating_public_log(line):
        print(
            line,
            file=sys.stderr if error else sys.stdout,
            flush=True,
        )


def run_launcher(
    paths: LauncherPaths,
    wake_word: str,
    language: str,
    stop_event: threading.Event,
) -> int:
    paths.validate()
    singleton = ExclusiveProcessLock(wake_launcher_lock_path())
    if not singleton.acquire():
        _public_log("백그라운드 호출어 감시기가 이미 실행 중")
        # launchd retries temporary failures. A manually started supervisor
        # can therefore hand ownership back without waiting for the next login.
        return 75
    child: Optional[subprocess.Popen[str]] = None
    try:
        _public_log(f'백그라운드 호출어 대기: "{wake_word}"')
        authorized = False
        while not stop_event.is_set():
            try:
                if process_lock_is_held(head_mouse_lock_path()):
                    _wait_for_head_mouse_to_exit(stop_event)
                    authorized = False
                    continue
            except OSError as exc:
                _public_log(f"실행 상태 확인 실패: {exc}", error=True)
                stop_event.wait(ERROR_RETRY_SECONDS)
                continue

            if not authorized:
                permission = run_voice_helper(
                    paths,
                    ["--authorize-only"],
                    stop_event,
                    abort_if=lambda: process_lock_is_held(
                        head_mouse_lock_path()
                    ),
                    timeout=65.0,
                )
                if permission.aborted:
                    continue
                if permission.error:
                    _public_log(permission.error, error=True)
                    stop_event.wait(PERMISSION_RETRY_SECONDS)
                    continue
                authorized = True

            outcome = run_voice_helper(
                paths,
                [
                    "--language",
                    language,
                    "--wake-word",
                    wake_word,
                ],
                stop_event,
                abort_if=lambda: process_lock_is_held(
                    head_mouse_lock_path()
                ),
            )
            if outcome.aborted:
                continue
            if outcome.error:
                _public_log(outcome.error, error=True)
                stop_event.wait(ERROR_RETRY_SECONDS)
                continue
            if not wake_word_matches(outcome.text, wake_word):
                stop_event.wait(NORMAL_RETRY_SECONDS)
                continue

            _public_log("호출어 감지 · 헤드 마우스 시작")
            try:
                child = launch_head_mouse(paths, wake_word, language)
            except OSError as exc:
                _public_log(f"헤드 마우스 시작 실패: {exc}", error=True)
                stop_event.wait(ERROR_RETRY_SECONDS)
                continue
            _wait_for_head_mouse_to_exit(stop_event, child)
            if child.poll() is not None:
                child = None
            if not stop_event.is_set():
                _public_log(f'헤드 마우스 종료 · "{wake_word}" 대기')
                authorized = False
        return 0
    finally:
        _terminate_head_mouse_child(child)
        singleton.close()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="로그인 중 Head Mouse 호출어를 백그라운드에서 감시"
    )
    parser.add_argument("--wake-word", default=DEFAULT_WAKE_WORD)
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    parser.add_argument(
        "--project-dir",
        default=str(Path(__file__).resolve().parent),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--log-path", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.wake_word = validate_wake_word(args.wake_word)
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    configure_public_log(
        Path(args.log_path) if str(args.log_path).strip() else None
    )
    stop_event = threading.Event()

    def request_stop(_signum, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        return run_launcher(
            LauncherPaths.from_project(Path(args.project_dir)),
            args.wake_word,
            args.language,
            stop_event,
        )
    except (FileNotFoundError, PermissionError, ValueError) as exc:
        _public_log(str(exc), error=True)
        # Static installation/configuration errors must not create a launchd
        # crash loop. Reinstalling or the next login loads the corrected job.
        return 0
    except OSError as exc:
        _public_log(str(exc), error=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
