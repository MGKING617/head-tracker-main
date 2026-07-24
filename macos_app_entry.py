#!/usr/bin/env python3
"""Finder-launchable entry point for the standalone macOS app bundle."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Optional
from urllib.request import Request, urlopen

APP_NAME = "Head Mouse"
APP_SUPPORT_DIR = (
    Path.home() / "Library" / "Application Support" / "HeadMouse"
)
APP_LOG_DIR = Path.home() / "Library" / "Logs" / "HeadMouse"
APP_LOG_PATH = APP_LOG_DIR / "app.log"
LOCAL_MODEL_PREFERENCE = (
    "qwen3.6:latest",
    "qwen3-vl:8b-instruct",
    "qwen3-vl:4b",
)
ASSISTANT_MODE_OPTIONS = frozenset(
    {
        "--screen-assistant",
        "--ax-intent-only",
        "--no-screen-assistant",
    }
)
head_mouse: Optional[Any] = None


def _load_head_mouse() -> Any:
    """Delay native imports until Finder output has been redirected."""
    global head_mouse
    if head_mouse is None:
        # Keep this as a regular import so PyInstaller follows the complete
        # head_mouse dependency graph.  It remains lazy because Finder-launched
        # apps redirect stdout/stderr before this function is called.
        import head_mouse as runtime

        head_mouse = runtime
    return head_mouse


def _installed_ollama_models(
    base_url: str,
    *,
    timeout: float = 0.65,
) -> tuple[str, ...]:
    """Return bounded local model names without using a shell command."""
    request = Request(
        str(base_url).rstrip("/") + "/api/tags",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urlopen(request, timeout=max(0.1, float(timeout))) as response:
            payload = json.loads(response.read(512 * 1024).decode("utf-8"))
    except Exception:
        return ()
    names: list[str] = []
    for record in payload.get("models", ()) if isinstance(payload, dict) else ():
        if not isinstance(record, dict):
            continue
        value = str(record.get("name") or record.get("model") or "").strip()
        if value and len(value) <= 200:
            names.append(value)
    return tuple(dict.fromkeys(names))


def _select_local_model(
    installed: Iterable[str],
    requested: str,
) -> Optional[str]:
    """Prefer the configured model, then the strongest installed profile."""
    actual = {
        str(name).strip().casefold(): str(name).strip()
        for name in installed
        if str(name).strip()
    }
    requested_key = str(requested or "").strip().casefold()
    if requested_key in actual:
        return actual[requested_key]
    for candidate in LOCAL_MODEL_PREFERENCE:
        if candidate.casefold() in actual:
            return actual[candidate.casefold()]
    return None


def _with_assistant_mode(
    argv: list[str],
    mode: str,
) -> list[str]:
    if any(option in argv for option in ASSISTANT_MODE_OPTIONS):
        return argv
    return [*argv, mode]


def prepare_packaged_runtime(argv: list[str]) -> list[str]:
    """Load writable settings and degrade gracefully when Ollama is absent."""
    runtime = _load_head_mouse()
    APP_SUPPORT_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(APP_SUPPORT_DIR, 0o700)
    except OSError:
        pass

    resource_dir = runtime.runtime_resource_directory()
    runtime.load_environment_file(APP_SUPPORT_DIR / ".env")
    runtime.load_environment_file(resource_dir / "default.env")

    backend = os.environ.get("AGENT_BACKEND", "local").strip().casefold()
    local_url = os.environ.get(
        "LOCAL_AGENT_URL",
        os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
    ).strip()
    installed = _installed_ollama_models(local_url)
    selected_model: Optional[str] = None
    if backend == "local":
        selected_model = _select_local_model(
            installed,
            os.environ.get("LOCAL_AGENT_MODEL", "qwen3-vl:4b"),
        )
        if selected_model is None:
            # Head tracking, keyboard commands, and Accessibility actions must
            # remain usable on a clean Mac. Reopening the app after installing
            # Ollama/model automatically enables the local agent.
            os.environ["AGENT_BACKEND"] = "disabled"
        else:
            os.environ["LOCAL_AGENT_MODEL"] = selected_model

    prepared = list(argv)
    if selected_model is not None and "--screen-model" not in prepared:
        prepared.extend(("--screen-model", selected_model))
    if not installed:
        prepared = _with_assistant_mode(prepared, "--ax-intent-only")
    return prepared


def _redirect_gui_output() -> bool:
    """Capture Python and native framework diagnostics for a windowed app."""
    descriptor: Optional[int] = None
    try:
        APP_LOG_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(APP_LOG_DIR, 0o700)
        except OSError:
            pass
        descriptor = os.open(
            APP_LOG_PATH,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        os.dup2(descriptor, 1)
        os.dup2(descriptor, 2)
        if descriptor not in {1, 2}:
            os.close(descriptor)
            descriptor = None
        sys.stdout = os.fdopen(
            os.dup(1),
            "w",
            buffering=1,
            encoding="utf-8",
            errors="replace",
        )
        sys.stderr = os.fdopen(
            os.dup(2),
            "w",
            buffering=1,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        if descriptor not in {None, 1, 2}:
            try:
                os.close(descriptor)
            except OSError:
                pass
        return False
    return True


def _show_failure_alert(message: str) -> None:
    """Show one actionable native alert when Finder has no Terminal output."""
    try:
        from AppKit import NSAlert, NSApplication, NSWorkspace
        from Foundation import NSURL

        NSApplication.sharedApplication()
        alert = NSAlert.alloc().init()
        alert.setMessageText_("Head Mouse를 시작할 수 없음")
        alert.setInformativeText_(
            message
            + "\n\n시스템 설정에서 권한을 허용한 뒤 앱을 다시 여세요."
            + f"\n로그: {APP_LOG_PATH}"
        )
        alert.addButtonWithTitle_("시스템 설정 열기")
        alert.addButtonWithTitle_("종료")
        response = int(alert.runModal())
        first_button = 1000
        if response == first_button:
            url = NSURL.URLWithString_(
                "x-apple.systempreferences:"
                "com.apple.preference.security?Privacy_Accessibility"
            )
            NSWorkspace.sharedWorkspace().openURL_(url)
    except Exception:
        return


def main(argv: Optional[list[str]] = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not {"--doctor", "--help", "-h"}.intersection(arguments):
        _redirect_gui_output()
    try:
        runtime = _load_head_mouse()
        if {"--help", "-h"}.intersection(arguments):
            return int(runtime.main(arguments))
        arguments = prepare_packaged_runtime(arguments)
        exit_code = int(runtime.main(arguments))
    except Exception as exc:
        print(f"Head Mouse app error: {type(exc).__name__}: {exc}", file=sys.stderr)
        _show_failure_alert("예상하지 못한 실행 오류가 발생했습니다.")
        return 1
    if exit_code == 2:
        _show_failure_alert("필수 권한 또는 에이전트 설정을 확인해야 합니다.")
    elif exit_code != 0:
        _show_failure_alert("실행 중 오류가 발생했습니다.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
