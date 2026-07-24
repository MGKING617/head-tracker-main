#!/usr/bin/env python3
"""Move the macOS cursor with head movement, using only the Mac's built-in camera."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import ctypes
import difflib
import ipaddress
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import tempfile
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Generic, Optional, TypeVar
from urllib.parse import urlsplit

# Vision/AppKit write framework diagnostics such as FBBA/IMK messages directly
# to the terminal.  They are useful only during development and make the normal
# user-facing launcher look broken.  HEAD_MOUSE_DEBUG_NATIVE=1 restores them.
if os.environ.get("HEAD_MOUSE_DEBUG_NATIVE") != "1":
    os.environ.setdefault("OS_ACTIVITY_MODE", "disable")

import cv2
import numpy as np
import objc
import pyautogui
from PIL import Image, ImageDraw, ImageFont
from AppKit import (
    NSApplicationActivateAllWindows,
    NSApplicationActivateIgnoringOtherApps,
    NSRunningApplication,
    NSScreen,
)
from AVFoundation import (
    AVCaptureDevice,
    AVCaptureDeviceInput,
    AVCaptureDeviceTypeBuiltInWideAngleCamera,
    AVCaptureSession,
    AVCaptureSessionPreset640x480,
    AVCaptureVideoDataOutput,
    AVMediaTypeVideo,
)
from CoreMedia import CMSampleBufferGetImageBuffer
# CoreVideo bindings are exposed through PyObjC's Quartz package.
from Quartz import (
    CFMachPortCreateRunLoopSource,
    CFMachPortInvalidate,
    CFRunLoopAddSource,
    CFRunLoopGetCurrent,
    CFRunLoopRemoveSource,
    CFRunLoopRunInMode,
    CFRunLoopSourceInvalidate,
    CFRunLoopStop,
    CFRunLoopWakeUp,
    CGEventCreate,
    CVPixelBufferGetBaseAddress,
    CVPixelBufferGetBytesPerRow,
    CVPixelBufferGetHeight,
    CVPixelBufferGetWidth,
    CVPixelBufferLockBaseAddress,
    CVPixelBufferUnlockBaseAddress,
    CGEventCreateKeyboardEvent,
    CGEventCreateMouseEvent,
    CGEventGetFlags,
    CGEventGetIntegerValueField,
    CGEventGetLocation,
    CGEventMaskBit,
    CGEventKeyboardSetUnicodeString,
    CGEventPost,
    CGEventSetIntegerValueField,
    CGEventTapCreate,
    CGEventTapEnable,
    CGWarpMouseCursorPosition,
    kCGHIDEventTap,
    kCGEventFlagMaskAlternate,
    kCGEventFlagMaskCommand,
    kCGEventFlagMaskControl,
    kCGEventFlagMaskShift,
    kCGEventKeyDown,
    kCGEventLeftMouseDown,
    kCGEventLeftMouseUp,
    kCGEventTapDisabledByTimeout,
    kCGEventTapDisabledByUserInput,
    kCGEventTapOptionListenOnly,
    kCGHeadInsertEventTap,
    kCGKeyboardEventKeycode,
    kCGKeyboardEventAutorepeat,
    kCGMouseButtonLeft,
    kCGMouseEventClickState,
    kCGSessionEventTap,
    kCGImagePropertyOrientationUp,
    kCVPixelBufferPixelFormatTypeKey,
    kCVPixelBufferLock_ReadOnly,
    kCVPixelFormatType_32BGRA,
    kCFRunLoopDefaultMode,
)

try:
    from Quartz import CGPreflightScreenCaptureAccess
except (ImportError, AttributeError):  # pragma: no cover - SDK dependent.
    CGPreflightScreenCaptureAccess = None

try:
    from Quartz import CGRequestScreenCaptureAccess
except (ImportError, AttributeError):  # pragma: no cover - SDK dependent.
    CGRequestScreenCaptureAccess = None

try:
    from Quartz import CGPreflightListenEventAccess
except (ImportError, AttributeError):  # pragma: no cover - SDK dependent.
    CGPreflightListenEventAccess = None

try:
    from Quartz import CGRequestListenEventAccess
except (ImportError, AttributeError):  # pragma: no cover - SDK dependent.
    CGRequestListenEventAccess = None

try:
    from Quartz import CGPreflightPostEventAccess
except (ImportError, AttributeError):  # pragma: no cover - SDK dependent.
    CGPreflightPostEventAccess = None

try:
    from Quartz import CGRequestPostEventAccess
except (ImportError, AttributeError):  # pragma: no cover - SDK dependent.
    CGRequestPostEventAccess = None
from Foundation import NSObject
import dispatch

from screen_assistant import (
    OllamaVisionClient,
    PyAutoGuiCircularCapture,
    ScreenAssistantError,
    ScreenAssistantWorker,
    TrajectoryIntentResolver,
    VoiceRoute,
    VoiceShortcut,
    VoiceShortcutKind,
    decide_screen_action,
    explicit_dictation_text,
    focused_accessibility_identity,
    frontmost_application_pid,
    frontmost_window_context,
    parse_allowlisted_low_risk_intent,
    parse_voice_shortcut,
    perform_accessibility_result,
    perform_application_activate,
    perform_application_window_minimize,
    perform_frontmost_window_close,
    quartz_primary_screen_rgb,
    route_voice_text,
    validate_loopback_base_url,
    window_identity_at_point,
)
from voice_agent import (
    VoiceAgentDecision,
    VoiceAgentTool,
    build_web_search_url,
    command_has_multiple_actions,
    command_may_need_voice_agent,
    parse_deterministic_voice_agent_decision,
    split_compound_voice_command,
    validate_voice_agent_payload,
)
from adaptive_profile import (
    AdaptiveLearner,
    AdaptiveProfileStore,
    DEFAULT_PROFILE_PATH,
)
from agent_memory import (
    AgentAppContext,
    AgentIntent,
    AgentMemoryLearner,
    AgentMemoryStore,
    AgentTimeBucket,
    AgentTool,
)
from screen_overlay import (
    OverlayCandidate,
    ScreenRadiusOverlay,
    StatusOverlayPresentation,
    TopRightStatusOverlay,
)
from trajectory_assistant import (
    PrivacyJSONLLogger,
    TrajectoryBuffer,
    TrajectorySnapshot,
)
from text_command_dialog import show_text_command_dialog
from computer_agent import (
    AgentConfig,
    AgentConfigurationError,
    AgentState,
    ComputerAgentController,
    classify_control_phrase,
    create_computer_agent_controller,
    load_environment_file,
)
from macos_computer import MacOSComputer
from runtime_lock import (
    ExclusiveProcessLock,
    app_support_directory,
    head_mouse_lock_path,
)

HEAD_MOUSE_BUILD = "2026-07-24-auto-start-macos-app-33"
TEXT_COMMAND_TIMEOUT_SECONDS = 15.0
HEAD_MOUSE_VOICE_BUNDLE_ID = "com.igyeongmin.headmouse.voice"


def running_as_macos_app_bundle() -> bool:
    """Return whether PyInstaller is running this module from a frozen app."""
    return bool(getattr(sys, "frozen", False))


def runtime_resource_directory() -> Path:
    """Resolve bundled read-only resources without assuming one layout."""
    source_directory = Path(__file__).resolve().parent
    if not running_as_macos_app_bundle():
        return source_directory
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass).resolve())
    try:
        candidates.append(
            Path(sys.executable).resolve().parent.parent / "Resources"
        )
    except (OSError, RuntimeError):
        pass
    candidates.append(source_directory)
    for candidate in candidates:
        if (
            candidate / "VoiceHelper" / "HeadMouseVoice.app"
        ).is_dir():
            return candidate
    return candidates[0]


def runtime_state_directory() -> Path:
    """Use writable Application Support storage for a packaged app."""
    if running_as_macos_app_bundle():
        return app_support_directory()
    return Path(__file__).resolve().parent

# Cursor tuning keeps the neutral deadzones and immediate braking unchanged.
# The default maximum speed is exactly 20% above the previous 1.30 profile,
# while the slightly higher response and shorter ramp reduce perceived lag
# without making detector jitter inside the deadzone move the pointer.
PREVIOUS_CURSOR_SENSITIVITY = 1.30
DEFAULT_CURSOR_SENSITIVITY = PREVIOUS_CURSOR_SENSITIVITY * 1.20
DEFAULT_CURSOR_RESPONSE = 0.90
DEFAULT_PRECISION_DELAY = 0.20
DEFAULT_ACCELERATION_TIME = 0.60
DEFAULT_HOLD_ACCELERATION_TIME = 1.20
DEFAULT_PRECISION_SPEED_FRACTION = 0.006
DEFAULT_SHALLOW_ACCELERATION_FRACTION = 0.08
DEFAULT_SCROLL_SPEED = 1.30
DEFAULT_WAKE_WORD = "Hey Dongwoo"
DEFAULT_VOICE_LANGUAGE = "en-US"
DEFAULT_VOICE_CONFIRMATION_TIMEOUT = 12.0
DEFAULT_VOICE_EYE_HOLD_SECONDS = 0.55
MIN_VOICE_EYE_HOLD_SECONDS = 0.50
MAX_VOICE_EYE_HOLD_SECONDS = 3.0


@dataclass
class StartupVoiceGate:
    """Retry the first command listener after background wake calibration."""

    pending: bool
    retry_interval: float = 0.50
    next_attempt_at: float = 0.0

    def should_attempt(
        self,
        now: float,
        *,
        voice_available: bool,
        gestures_armed: bool,
        voice_listening: bool,
    ) -> bool:
        if not self.pending:
            return False
        if not voice_available:
            self.pending = False
            return False
        if (
            voice_listening
            or not gestures_armed
            or now < self.next_attempt_at
        ):
            return False
        self.next_attempt_at = now + self.retry_interval
        return True

    def complete(self) -> None:
        self.pending = False


def coarse_agent_app_context(value: Any) -> AgentAppContext:
    """Map an ephemeral app identity to a content-free memory category."""
    normalized = unicodedata.normalize(
        "NFKC", str(value or "")
    ).casefold()
    groups = (
        (
            AgentAppContext.FINDER,
            ("com.apple.finder", "finder"),
        ),
        (
            AgentAppContext.BROWSER,
            (
                "safari",
                "chrome",
                "chromium",
                "firefox",
                "edge",
                "brave",
                "opera",
                "vivaldi",
                "arc",
                "whale",
            ),
        ),
        (
            AgentAppContext.TERMINAL,
            ("terminal", "iterm", "warp"),
        ),
        (
            AgentAppContext.EDITOR,
            ("xcode", "visualstudiocode", "vscode", "codex", "textedit"),
        ),
        (
            AgentAppContext.MEDIA,
            ("spotify", "vlc", "quicktime", "music"),
        ),
        (
            AgentAppContext.COMMUNICATION,
            ("slack", "teams", "discord", "messages", "mail", "zoom"),
        ),
        (
            AgentAppContext.SYSTEM_SETTINGS,
            ("systempreferences", "systemsettings"),
        ),
    )
    for context, markers in groups:
        if any(marker in normalized for marker in markers):
            return context
    return (
        AgentAppContext.UNKNOWN
        if not normalized
        else AgentAppContext.OTHER
    )


def current_agent_time_bucket(
    value: Optional[time.struct_time] = None,
) -> AgentTimeBucket:
    """Return a coarse local bucket; no date or exact time is persisted."""
    local = time.localtime() if value is None else value
    day = "weekend" if int(local.tm_wday) >= 5 else "weekday"
    hour = int(local.tm_hour)
    period = (
        "night"
        if hour < 6 or hour >= 22
        else "morning"
        if hour < 12
        else "afternoon"
        if hour < 18
        else "evening"
    )
    return AgentTimeBucket(f"{day}_{period}")


def canonical_agent_route(
    action_types: tuple[str, ...],
) -> Optional[tuple[AgentIntent, tuple[AgentTool, ...]]]:
    """Convert verified executor actions to an argument-free memory route."""
    action_to_tools: dict[str, tuple[AgentTool, ...]] = {
        "click": (AgentTool.POINTER_CLICK,),
        "double_click": (AgentTool.POINTER_DOUBLE_CLICK,),
        "move": (AgentTool.COMPUTER_USE,),
        "drag": (AgentTool.POINTER_DRAG,),
        "scroll": (AgentTool.POINTER_SCROLL,),
        "type": (AgentTool.TEXT_INPUT,),
        "keypress": (AgentTool.KEYBOARD_SHORTCUT,),
        "activate_app": (AgentTool.APPKIT_ACTIVATE,),
        "web_search": (
            AgentTool.BROWSER_OPEN,
            AgentTool.SEARCH_URL,
        ),
        "open_url": (AgentTool.BROWSER_OPEN,),
    }
    tools: list[AgentTool] = [AgentTool.SCREEN_OBSERVE]
    normalized_actions: list[str] = []
    for value in action_types:
        action_type = str(value or "").strip().casefold()
        mapped = action_to_tools.get(action_type)
        if not mapped:
            continue
        normalized_actions.append(action_type)
        tools.extend(mapped)
    if not normalized_actions:
        return None
    if len(tools) > 6:
        tools = [AgentTool.SCREEN_OBSERVE, *tools[-5:]]
    action_set = set(normalized_actions)
    if "web_search" in action_set:
        intent = AgentIntent.WEB_SEARCH
    elif "open_url" in action_set:
        intent = AgentIntent.OPEN_URL
    else:
        intent = {
            "activate_app": AgentIntent.ACTIVATE_APP,
            "drag": AgentIntent.DRAG,
            "scroll": AgentIntent.SCROLL,
            "type": AgentIntent.TEXT_ENTRY,
            "keypress": AgentIntent.HOTKEY,
            "double_click": AgentIntent.OPEN_ITEM,
            "click": AgentIntent.ACTIVATE_TARGET,
            "move": AgentIntent.NAVIGATE,
        }.get(normalized_actions[-1], AgentIntent.NAVIGATE)
    return intent, tuple(tools)
DEFAULT_INTERACTION_LOG = (
    runtime_state_directory() / "logs" / "interactions.jsonl"
)

_DEBUG_OUTPUT = False
_NATIVE_STDERR_LOCK = threading.Lock()


def configure_debug_output(enabled: bool) -> None:
    global _DEBUG_OUTPUT
    _DEBUG_OUTPUT = bool(enabled)


def debug_log(message: Any, *, error: bool = False) -> None:
    """Keep implementation details out of the normal user-facing console."""
    if _DEBUG_OUTPUT:
        print(message, file=sys.stderr if error else sys.stdout)


def _public_log_text(value: Any, *, limit: int = 300) -> str:
    """Collapse control characters without exposing raw helper diagnostics."""
    cleaned = " ".join(str(value or "").split())
    cleaned = "".join(
        character if character.isprintable() else " " for character in cleaned
    )
    return " ".join(cleaned.split())[:limit].strip()


def _public_command_log_text(value: Any, *, limit: int = 300) -> str:
    text = _public_log_text(value, limit=limit)
    normalized = text.casefold()
    if (
        re.search(r"(?<!\d)\d{5,19}(?!\d)", normalized)
        or re.search(r"(?:\d[ -]?){12,19}", normalized)
        or re.search(r"\bsk-[a-z0-9_-]{8,}\b", normalized)
        or re.search(
            r"\beyj[a-z0-9_-]{10,}\.[a-z0-9_-]{8,}"
            r"(?:\.[a-z0-9_-]{8,})?\b",
            normalized,
        )
        or re.search(r"\b[a-z0-9_-]{24,}\b", normalized)
        or re.search(
            r"(비밀번호|암호|인증번호|보안코드|일회용.?코드|"
            r"password|passcode|secret|token|otp|api.?key)",
            normalized,
        )
    ):
        return f"민감 내용 숨김 · {len(text)}자"
    return text


def print_voice_transcript(text: str) -> None:
    """Always show what Speech recognized, independently of debug logging."""
    transcript = _public_command_log_text(text)
    if transcript:
        print(f"[음성 인식] {transcript}", flush=True)


def print_text_command(text: str) -> None:
    """Show an explicitly typed command using the same concise public log."""
    command = _public_command_log_text(text, limit=500)
    if command:
        print(f"[텍스트 명령] {command}", flush=True)


def print_voice_status(label: str, message: str = "", *, error: bool = False) -> None:
    """Print a short user-facing voice status while hiding implementation tokens."""
    safe_label = _public_log_text(label, limit=40) or "음성"
    safe_message = _public_command_log_text(message)
    suffix = f" {safe_message}" if safe_message else ""
    print(
        f"[{safe_label}]{suffix}",
        file=sys.stderr if error else sys.stdout,
        flush=True,
    )


def public_voice_error(message: Optional[str]) -> str:
    """Map helper/framework errors to concise actionable copy."""
    value = _public_log_text(message)
    if not value:
        return "음성 미인식"
    if "권한" in value:
        return "마이크·음성 인식 권한 필요"
    if "시간 초과" in value:
        return "시간 초과"
    if "미인식" in value:
        return "음성 미인식"
    if "서비스 사용 불가" in value:
        return "음성 인식 서비스 사용 불가"
    if "마이크" in value and ("시작" in value or "입력" in value):
        return "마이크 시작 실패"
    return "음성 인식 실패"


def print_screen_command_outcome(event: str, detail: str = "") -> None:
    """Expose useful command outcomes without leaking AX/model diagnostics."""
    if event == "SCREEN CLICK":
        print_voice_status("명령 완료", "입력 실행")
        return
    if event in {"AGENT ACTION", "COMPOUND ACTION"}:
        print_voice_status("명령 완료", detail)
        return
    if event == "SCREEN DESCRIBED":
        print_voice_status("화면 설명", detail)
        return
    if event == "SCREEN CLARIFY":
        print_voice_status("명령 실패", "대상 불명확", error=True)
        return
    if event == "SCREEN CANCELLED":
        print_voice_status("명령 취소")
        return

    safe_detail = _public_log_text(detail)
    if event == "SCREEN NOOP" or any(
        token in safe_detail
        for token in ("일치하는", "후보 없음", "대상 없음", "찾지 못")
    ):
        message = "일치하는 대상 없음"
    elif "권한" in safe_detail:
        message = "입력 권한 필요"
    elif any(token in safe_detail for token in ("얼굴", "안전 상태", "추적")):
        message = "얼굴 추적 대기"
    elif "창" in safe_detail and ("변경" in safe_detail or "없" in safe_detail):
        message = "대상 창 변경"
    elif event == "SCREEN UNAVAILABLE":
        message = "화면 제어 사용 불가"
    else:
        message = "실행 실패"
    print_voice_status("명령 실패", message, error=True)


@contextmanager
def suppress_first_native_vision_diagnostics():
    """Hide Apple's one-time Vision implementation banner in normal runs."""
    if os.environ.get("HEAD_MOUSE_DEBUG_NATIVE") == "1":
        yield
        return
    with _NATIVE_STDERR_LOCK:
        saved_fd: Optional[int] = None
        null_fd: Optional[int] = None
        try:
            saved_fd = os.dup(2)
            null_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null_fd, 2)
        except OSError:
            if saved_fd is not None:
                try:
                    os.dup2(saved_fd, 2)
                except OSError:
                    pass
                os.close(saved_fd)
            if null_fd is not None:
                os.close(null_fd)
            yield
            return
        try:
            yield
        finally:
            try:
                os.dup2(saved_fd, 2)
            except OSError:
                pass
            os.close(saved_fd)
            os.close(null_fd)

try:
    from Vision import VNDetectFaceLandmarksRequest, VNImageRequestHandler
    VISION_IMPORT_ERROR = None
except ImportError as exc:
    VNDetectFaceLandmarksRequest = None
    VNImageRequestHandler = None
    VISION_IMPORT_ERROR = exc


class BuiltInCameraNotFound(RuntimeError):
    """Raised rather than silently opening a Continuity/iPhone camera."""


class ScreenSizeUnavailable(RuntimeError):
    """Raised before cursor control when no valid macOS display size exists."""


@dataclass(frozen=True)
class MacOSPermissionPreflight:
    """Non-prompting macOS permission state for startup diagnostics."""

    screen_capture: Optional[bool]
    accessibility: Optional[bool]
    listen_events: Optional[bool]
    post_events: Optional[bool]


def _optional_boolean_preflight(
    check: Optional[Callable[[], Any]],
) -> Optional[bool]:
    if not callable(check):
        return None
    try:
        return bool(check())
    except Exception:
        return None


def accessibility_is_trusted() -> Optional[bool]:
    """Return AX trust without opening a System Settings permission prompt."""
    try:
        application_services = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/"
            "ApplicationServices"
        )
        check = application_services.AXIsProcessTrusted
        check.argtypes = []
        check.restype = ctypes.c_ubyte
        return bool(check())
    except Exception:
        return None


def collect_macos_permission_preflight() -> MacOSPermissionPreflight:
    """Collect permission status only; never request or mutate TCC consent."""
    return MacOSPermissionPreflight(
        screen_capture=_optional_boolean_preflight(
            CGPreflightScreenCaptureAccess
        ),
        accessibility=accessibility_is_trusted(),
        listen_events=_optional_boolean_preflight(
            CGPreflightListenEventAccess
        ),
        post_events=_optional_boolean_preflight(CGPreflightPostEventAccess),
    )


def python_permission_app_path(
    python_executable: Optional[str] = None,
) -> Optional[Path]:
    """Return the concrete application identity macOS TCC must authorize."""
    executable = Path(python_executable or sys.executable)
    try:
        resolved_executable = executable.resolve()
    except OSError:
        resolved_executable = executable
    if running_as_macos_app_bundle():
        try:
            application = resolved_executable.parents[2]
        except IndexError:
            application = Path()
        if application.suffix.casefold() == ".app" and application.is_dir():
            return application
    python_app = resolved_executable.parent.parent / "Resources" / "Python.app"
    return python_app if python_app.is_dir() else None


def runtime_control_permission_denials(
    status: MacOSPermissionPreflight,
    *,
    require_screen_capture: bool,
    require_accessibility: bool = True,
) -> tuple[str, ...]:
    """Return unconfirmed TCC grants that make real control unavailable."""
    missing: list[str] = []
    if require_screen_capture and status.screen_capture is not True:
        missing.append("화면 기록")
    if require_accessibility and status.accessibility is not True:
        missing.append("손쉬운 사용(대상 확인)")
    if status.post_events is not True:
        missing.append("손쉬운 사용(입력 합성)")
    if status.listen_events is not True:
        missing.append("입력 모니터링(전역 비상키)")
    return tuple(missing)


def request_macos_control_permissions(
    status: MacOSPermissionPreflight,
    *,
    require_screen_capture: bool,
    require_accessibility: bool = True,
    screen_request: Optional[Callable[[], Any]] = CGRequestScreenCaptureAccess,
    post_request: Optional[Callable[[], Any]] = CGRequestPostEventAccess,
    listen_request: Optional[Callable[[], Any]] = CGRequestListenEventAccess,
) -> tuple[str, ...]:
    """Ask macOS for denied control permissions without changing TCC itself.

    Accessibility target discovery and synthesized input share the same
    user-facing TCC pane, so the post-event request is intentionally issued at
    most once even when both preflights are denied.
    """
    requested: list[str] = []

    def request(label: str, callback: Optional[Callable[[], Any]]) -> None:
        if not callable(callback):
            return
        try:
            callback()
        except Exception as exc:
            debug_log(f"권한 요청 실패 · {label}: {exc}", error=True)
            return
        requested.append(label)

    if require_screen_capture and status.screen_capture is not True:
        request("화면 기록", screen_request)
    if (
        (require_accessibility and status.accessibility is not True)
        or status.post_events is not True
    ):
        request("손쉬운 사용", post_request)
    if status.listen_events is not True:
        request("입력 모니터링", listen_request)
    return tuple(requested)


def ensure_runtime_control_permissions(
    args: argparse.Namespace,
    *,
    permission_probe: Callable[[], MacOSPermissionPreflight] = (
        collect_macos_permission_preflight
    ),
    permission_request: Callable[..., tuple[str, ...]] = (
        request_macos_control_permissions
    ),
    output: Callable[[str], Any] = print,
    python_executable: Optional[str] = None,
) -> bool:
    """Fail before camera startup when macOS would discard real actions."""
    status = permission_probe()
    computer_agent_enabled = bool(
        getattr(args, "computer_agent_enabled", False)
    )
    require_screen_capture = bool(
        computer_agent_enabled
        or (args.screen_assistant and not args.ax_intent_only)
    )
    require_accessibility = bool(
        computer_agent_enabled or args.screen_assistant
    )
    missing = runtime_control_permission_denials(
        status,
        require_screen_capture=require_screen_capture,
        require_accessibility=require_accessibility,
    )
    if not missing:
        return True

    requested = permission_request(
        status,
        require_screen_capture=require_screen_capture,
        require_accessibility=require_accessibility,
    )
    output("[권한 필요] " + " · ".join(missing))
    if requested:
        output("[권한 요청] macOS 요청 표시: " + " · ".join(requested))
    python_app = python_permission_app_path(python_executable)
    if python_app is not None:
        output(f"[권한 대상] {python_app}")
    if running_as_macos_app_bundle():
        output("[재실행] 권한을 켠 뒤 Head Mouse를 완전히 종료하고 다시 열기")
        output(f"[로그] {Path.home() / 'Library/Logs/HeadMouse/app.log'}")
    else:
        output(
            "[재실행] 권한을 켠 뒤 Terminal과 Python을 완전히 종료하고 "
            "python -u head_mouse.py"
        )
        output("[진단] python head_mouse.py --doctor")
    return False


def voice_helper_application_path() -> Path:
    if running_as_macos_app_bundle():
        try:
            bundled = (
                Path(sys.executable).resolve().parent.parent
                / "Helpers"
                / "HeadMouseVoice.app"
            )
            if bundled.is_dir():
                return bundled
        except (OSError, RuntimeError):
            pass
    return (
        runtime_resource_directory()
        / "VoiceHelper"
        / "HeadMouseVoice.app"
    )


def voice_helper_executable_path() -> Path:
    return (
        voice_helper_application_path()
        / "Contents"
        / "MacOS"
        / "HeadMouseVoice"
    )


def check_ollama_vision_ready(
    base_url: str,
    model: str,
    timeout: float = 5.0,
) -> tuple[bool, str]:
    """Check that the configured local Ollama model exists and supports vision."""
    try:
        client = OllamaVisionClient(
            base_url,
            model,
            timeout=timeout,
            show_timeout=min(float(timeout), 5.0),
        )
        client.begin_request()
        client._ensure_vision_model()
    except Exception as exc:
        return False, str(exc)
    return True, f"{str(model).strip()} · vision 준비"


def screen_assistant_permission_warning(
    status: MacOSPermissionPreflight,
    *,
    require_screen_capture: bool = True,
) -> Optional[str]:
    """Build one actionable warning for permissions required by screen control."""
    missing = runtime_control_permission_denials(
        status,
        require_screen_capture=require_screen_capture,
        require_accessibility=True,
    )
    if not missing:
        return None
    return (
        "경고: 화면 도우미 권한 부족 · "
        + ", ".join(missing)
        + " · 시스템 설정 → 개인정보 보호 및 보안 · "
        "상세: python head_mouse.py --doctor"
    )


def run_doctor(
    args: argparse.Namespace,
    *,
    permission_probe: Callable[[], MacOSPermissionPreflight] = (
        collect_macos_permission_preflight
    ),
    ollama_probe: Callable[[str, str], tuple[bool, str]] = (
        check_ollama_vision_ready
    ),
    helper_path: Optional[Path] = None,
    python_executable: Optional[str] = None,
    output: Callable[[str], Any] = print,
) -> int:
    """Print a Korean readiness report without opening camera or permission UI."""
    executable = Path(python_executable or sys.executable)
    try:
        resolved_executable = executable.resolve()
    except OSError:
        resolved_executable = executable
    output(f"[정보] Python 실행 파일: {executable}")
    if resolved_executable != executable:
        output(f"[정보] Python 실제 경로: {resolved_executable}")
    python_app = python_permission_app_path(str(resolved_executable))
    if python_app is not None:
        output(f"[정보] 권한 목록에 추가할 Python 앱: {python_app}")

    permissions = permission_probe()
    concrete_failures = False

    def emit_permission(
        label: str,
        value: Optional[bool],
        denied_help: str,
    ) -> None:
        nonlocal concrete_failures
        if value is True:
            output(f"[정상] {label}: 허용")
        elif value is False:
            concrete_failures = True
            output(f"[조치 필요] {label}: 허용 안 됨 · {denied_help}")
        else:
            output(f"[확인 불가] {label}: preflight API 없음 또는 조회 실패")

    settings = "시스템 설정 → 개인정보 보호 및 보안"
    computer_agent_enabled = bool(
        getattr(args, "computer_agent_enabled", False)
    )
    if computer_agent_enabled:
        emit_permission(
            "화면 기록",
            permissions.screen_capture,
            f"{settings} → 화면 및 시스템 오디오 녹화",
        )
    elif not getattr(args, "screen_assistant", False):
        output("[선택] 화면 기록: 화면 명령 비활성 모드에서는 불필요")
    elif getattr(args, "ax_intent_only", False):
        output("[선택] 화면 기록: AX 전용 모드에서는 불필요")
    else:
        emit_permission(
            "화면 기록",
            permissions.screen_capture,
            f"{settings} → 화면 및 시스템 오디오 녹화",
        )
    if computer_agent_enabled or getattr(args, "screen_assistant", False):
        emit_permission(
            "손쉬운 사용",
            permissions.accessibility,
            f"{settings} → 손쉬운 사용",
        )
    else:
        output("[선택] 접근성 대상 확인: 화면 명령 비활성 모드에서는 불필요")
    emit_permission(
        "입력 모니터링",
        permissions.listen_events,
        f"{settings} → 입력 모니터링",
    )
    emit_permission(
        "마우스·키보드 입력 합성",
        permissions.post_events,
        f"{settings} → 손쉬운 사용",
    )

    if getattr(args, "no_voice", False):
        output("[선택] 음성 도우미: --no-voice 모드에서는 불필요")
    else:
        voice_helper = helper_path or voice_helper_executable_path()
        try:
            helper_ready = voice_helper.is_file() and os.access(
                voice_helper, os.X_OK
            )
        except OSError:
            helper_ready = False
        if helper_ready:
            output(f"[정상] 음성 도우미: {voice_helper}")
        else:
            concrete_failures = True
            output(
                "[조치 필요] 음성 도우미: 없음 또는 실행 불가 · "
                "./build_voice_helper.sh"
            )

    if computer_agent_enabled:
        agent_config = getattr(args, "computer_agent_config", None)
        agent_backend = getattr(agent_config, "backend", "local")
        if agent_backend == "openai":
            output(
                "[정상] 컴퓨터 에이전트: "
                f"OpenAI · {getattr(agent_config, 'model', 'gpt-5.6')}"
                " · reasoning "
                f"{getattr(agent_config, 'openai_reasoning_effort', 'medium')}"
            )
            output("[정상] OpenAI API 키: 설정됨")
            try:
                import openai  # noqa: F401
            except ImportError:
                concrete_failures = True
                output(
                    "[조치 필요] OpenAI SDK: 없음 · "
                    "python -m pip install -r requirements.txt"
                )
            else:
                output("[정상] OpenAI SDK: 사용 가능")
            output("[선택] Ollama: OpenAI 에이전트 모드에서는 불필요")
        else:
            ollama_ready, ollama_detail = ollama_probe(
                getattr(agent_config, "local_url", args.screen_llm_url),
                getattr(agent_config, "model", args.screen_model),
            )
            if ollama_ready:
                output(f"[정상] 로컬 컴퓨터 에이전트: {ollama_detail}")
                output(
                    "[정보] 로컬 모델 제한: context "
                    f"{getattr(agent_config, 'local_num_ctx', 8192)}"
                    " · output "
                    f"{getattr(agent_config, 'local_num_predict', 640)}"
                )
            else:
                concrete_failures = True
                output(f"[조치 필요] 로컬 컴퓨터 에이전트: {ollama_detail}")
        try:
            display_count = len(NSScreen.screens())
        except Exception:
            display_count = 0
        if display_count > 1:
            output(
                f"[정보] 디스플레이: {display_count}개 감지 · "
                "컴퓨터 에이전트는 macOS 주 화면만 제어"
            )
        else:
            output("[정보] 디스플레이: 컴퓨터 에이전트는 주 화면 사용")
    elif not getattr(args, "screen_assistant", False):
        output("[선택] Ollama: 화면 명령 비활성 모드에서는 불필요")
    elif getattr(args, "ax_intent_only", False):
        output("[선택] Ollama: AX 전용 모드에서는 불필요")
    else:
        ollama_ready, ollama_detail = ollama_probe(
            args.screen_llm_url,
            args.screen_model,
        )
        if ollama_ready:
            output(f"[정상] Ollama: {ollama_detail}")
        else:
            concrete_failures = True
            output(f"[조치 필요] Ollama: {ollama_detail}")

    if not computer_agent_enabled:
        output(
            "[선택] 컴퓨터 에이전트: AGENT_BACKEND=disabled"
        )

    if concrete_failures:
        output("[결과] 조치 필요 · 권한 변경 후 실행 앱을 완전히 재시작")
        return 1
    output("[결과] 준비 완료")
    return 0


T = TypeVar("T")


class SafetyStopEvent(threading.Event):
    """Stop/pause immediately while gating admission of external side effects."""

    def __init__(self) -> None:
        super().__init__()
        self._action_lock = threading.RLock()
        self._pause_lock = threading.Lock()
        self._external_actions_blocked = threading.Event()
        self._recoverable_transition_pending = threading.Event()
        self._pending_pause_toggles = 0
        self._pending_text_command_requests = 0

    def set(self) -> None:
        # Do not wait for an in-flight OS call: worker/UI shutdown must observe
        # the request even if PyAutoGUI, Quartz, or Popen happens to stall.
        super().set()

    def clear(self) -> None:
        with self._action_lock:
            super().clear()

    def request_pause_toggle(self) -> None:
        """Block immediately; the main thread consumes every requested toggle."""
        with self._pause_lock:
            self._pending_pause_toggles += 1
            self.block_external_actions()

    def request_text_command(self) -> None:
        """Ask the main/UI thread to open the native text-command dialog."""
        with self._pause_lock:
            # One dialog already represents every request received before the
            # main thread consumes it.  The same physical Control+Option+T can
            # be observed by both the global event tap and HighGUI, so counting
            # requests would occasionally open a second hidden dialog.
            self._pending_text_command_requests = 1

    def block_external_actions(self) -> None:
        """Close the side-effect gate without creating another toggle."""
        self._external_actions_blocked.set()

    def begin_recoverable_transition(self) -> None:
        """Keep the gate closed until main installs a non-active safety state."""
        with self._pause_lock:
            self._recoverable_transition_pending.set()
            self._external_actions_blocked.set()

    def acknowledge_recoverable_transition(self) -> None:
        """Main installed RECOVERING/PAUSED; leave the action gate closed."""
        with self._pause_lock:
            self._recoverable_transition_pending.clear()

    def recoverable_transition_pending(self) -> bool:
        return self._recoverable_transition_pending.is_set()

    def consume_pause_toggles(self) -> int:
        with self._pause_lock:
            count = self._pending_pause_toggles
            self._pending_pause_toggles = 0
            return count

    def consume_text_command_requests(self) -> int:
        with self._pause_lock:
            count = self._pending_text_command_requests
            self._pending_text_command_requests = 0
            return count

    def external_actions_blocked(self) -> bool:
        return self._external_actions_blocked.is_set()

    def complete_pause_recovery(self) -> bool:
        """Open the gate only after main has completed safe gesture recovery."""
        with self._pause_lock:
            if (
                self.is_set()
                or self._pending_pause_toggles
                or self.recoverable_transition_pending()
            ):
                return False
            self._external_actions_blocked.clear()
            return True

    def complete_pause_recovery_with(
        self, prepare: Callable[[], bool]
    ) -> bool:
        """Prepare recovery and open the gate atomically against pause toggles."""
        with self._pause_lock:
            if (
                self.is_set()
                or self._pending_pause_toggles
                or self.recoverable_transition_pending()
            ):
                return False
            if not prepare() or self.is_set():
                return False
            self._external_actions_blocked.clear()
            return True

    def run_if_clear(self, action: Callable[[], T]) -> tuple[bool, Optional[T]]:
        """Linearize an action before stop/pause, or reject it afterwards."""
        with self._action_lock:
            if self.is_set() or self.external_actions_blocked():
                return False, None
            return True, action()


def run_if_not_stopped(
    stop_event: Optional[threading.Event], action: Callable[[], T]
) -> tuple[bool, Optional[T]]:
    if stop_event is None:
        return True, action()
    atomic_runner = getattr(stop_event, "run_if_clear", None)
    if atomic_runner is not None:
        return atomic_runner(action)
    if stop_event.is_set():
        return False, None
    return True, action()


class LatestFrameSlot(Generic[T]):
    """Thread-safe single-item slot that always keeps the newest value."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._item: Optional[T] = None

    def put_latest(self, item: T) -> Optional[T]:
        with self._condition:
            replaced = self._item
            self._item = item
            self._condition.notify()
            return replaced

    def get(self, timeout: Optional[float] = None) -> Optional[T]:
        with self._condition:
            if self._item is None:
                self._condition.wait_for(lambda: self._item is not None, timeout=timeout)
            item = self._item
            self._item = None
            return item

    def peek(self) -> Optional[T]:
        """Return the newest item without consuming it."""
        with self._condition:
            return self._item

    def clear(self) -> Optional[T]:
        with self._condition:
            item = self._item
            self._item = None
            return item

    def qsize(self) -> int:
        with self._condition:
            return int(self._item is not None)


class BoundedFrameQueue(Generic[T]):
    """Small FIFO that preserves short gesture edges without unbounded lag."""

    def __init__(self, max_items: int) -> None:
        if int(max_items) < 1:
            raise ValueError("max_items must be at least 1")
        self.max_items = int(max_items)
        self._condition = threading.Condition()
        self._items: deque[T] = deque()

    def put_latest(self, item: T) -> Optional[T]:
        with self._condition:
            dropped = (
                self._items.popleft()
                if len(self._items) >= self.max_items
                else None
            )
            self._items.append(item)
            self._condition.notify()
            return dropped

    def get(self, timeout: Optional[float] = None) -> Optional[T]:
        with self._condition:
            if not self._items:
                self._condition.wait_for(lambda: bool(self._items), timeout=timeout)
            return self._items.popleft() if self._items else None

    def peek(self) -> Optional[T]:
        """Return the newest queued item without consuming it."""
        with self._condition:
            return self._items[-1] if self._items else None

    def clear(self) -> tuple[T, ...]:
        with self._condition:
            items = tuple(self._items)
            self._items.clear()
            return items

    def qsize(self) -> int:
        with self._condition:
            return len(self._items)


@dataclass(frozen=True)
class CapturedFrame:
    captured_at: float
    pixel_buffer: Any


@dataclass
class FaceContinuityGate:
    max_gap: float = 0.25
    last_capture_at: Optional[float] = None
    face_valid: bool = False
    last_observation_stale: bool = False

    def observe(self, captured_at: float, observed_at: float, has_face: bool) -> bool:
        capture_gap = (
            0.0 if self.last_capture_at is None else captured_at - self.last_capture_at
        )
        stale = observed_at - captured_at > self.max_gap
        continuity_broken = self.face_valid and (capture_gap > self.max_gap or stale)
        self.last_capture_at = captured_at
        self.last_observation_stale = stale
        self.face_valid = bool(has_face and not stale)
        return continuity_broken

    def expire(self, now: float) -> bool:
        if (
            self.face_valid
            and self.last_capture_at is not None
            and now - self.last_capture_at > self.max_gap
        ):
            self.face_valid = False
            return True
        return False

    def is_fresh(self, now: float) -> bool:
        return bool(
            self.face_valid
            and self.last_capture_at is not None
            and now - self.last_capture_at <= self.max_gap
        )


@dataclass
class ConsecutiveTimeoutTracker:
    limit: int
    count: int = 0

    def record_timeout(self) -> bool:
        self.count += 1
        return self.count >= self.limit

    def record_success(self) -> None:
        self.count = 0


def _positive_screen_size(value: Any) -> Optional[tuple[int, int]]:
    try:
        if hasattr(value, "width") and hasattr(value, "height"):
            raw_width, raw_height = value.width, value.height
        else:
            raw_width, raw_height = value
        width = float(raw_width)
        height = float(raw_height)
    except (TypeError, ValueError, AttributeError):
        return None
    if not math.isfinite(width) or not math.isfinite(height):
        return None
    rounded = (int(round(width)), int(round(height)))
    return rounded if rounded[0] > 0 and rounded[1] > 0 else None


def resolve_screen_size() -> tuple[int, int]:
    """Resolve positive logical display dimensions without inventing a fallback."""
    try:
        primary = _positive_screen_size(pyautogui.size())
    except Exception:
        primary = None
    if primary is not None:
        return primary

    try:
        screen = NSScreen.mainScreen()
        if screen is None:
            screens = NSScreen.screens() or []
            screen = screens[0] if screens else None
        if screen is not None:
            frame = screen.frame()
            frame_size = frame.size if hasattr(frame, "size") else frame[1]
            appkit_size = _positive_screen_size(frame_size)
            if appkit_size is not None:
                return appkit_size
    except Exception:
        pass

    raise ScreenSizeUnavailable(
        "macOS 화면 크기 확인 실패 · 커서 제어 차단 · "
        "디스플레이/손쉬운 사용 권한 확인 후 재실행"
    )


def find_builtin_camera():
    """Return the Mac's built-in wide-angle camera and never a Continuity camera."""
    devices = AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo)
    built_in = [
        device for device in devices
        if str(device.deviceType()) == str(AVCaptureDeviceTypeBuiltInWideAngleCamera)
    ]
    if not built_in:
        names = ", ".join(str(d.localizedName()) for d in devices) or "없음"
        raise BuiltInCameraNotFound(
            "MacBook 내장 카메라 없음 · 대체 카메라 사용 안 함 · "
            f"감지 장치: {names}"
        )
    return built_in[0]


class FrameReceiver(NSObject):
    """Retain the newest CVPixelBuffer for the Vision worker."""

    def initWithQueue_stopEvent_(self, frame_queue, stop_event):
        # NSObject subclasses must use PyObjC's super bridge, not Python's super().
        self = objc.super(FrameReceiver, self).init()
        if self is None:
            return None
        self.frame_queue = frame_queue
        self.stop_event = stop_event
        return self

    def captureOutput_didOutputSampleBuffer_fromConnection_(self, output, sample_buffer, connection):
        try:
            if self.stop_event is not None and self.stop_event.is_set():
                return
            pixel_buffer = CMSampleBufferGetImageBuffer(sample_buffer)
            if pixel_buffer is None:
                return
            # PyObjC's CVPixelBuffer proxy owns a strong CF reference while it is
            # stored in this slot. Replacing the Python reference releases the old one.
            if self.stop_event is None or not self.stop_event.is_set():
                self.frame_queue.put_latest(CapturedFrame(time.monotonic(), pixel_buffer))
        except Exception as exc:
            # Exceptions escaping an Objective-C callback abort the whole app.
            # Keep the capture session alive and make the cause visible instead.
            debug_log(f"카메라 프레임 수신 오류: {exc}", error=True)


class BuiltInCamera:
    def __init__(self, stop_event: Optional[threading.Event] = None) -> None:
        device = find_builtin_camera()
        self.name = str(device.localizedName())
        # Three frames cover roughly 100 ms at 30 fps: enough to preserve a
        # one-frame eye closure while still bounding Vision latency.
        self.frames: BoundedFrameQueue[CapturedFrame] = BoundedFrameQueue(3)
        self.session = AVCaptureSession.alloc().init()
        self.session.beginConfiguration()
        try:
            error = None
            camera_input, error = AVCaptureDeviceInput.deviceInputWithDevice_error_(device, error)
            if camera_input is None:
                raise RuntimeError(f"내장 카메라 열기 실패: {error}")
            if not self.session.canAddInput_(camera_input):
                raise RuntimeError("카메라 입력 추가 실패")
            self.session.addInput_(camera_input)

            self.output = AVCaptureVideoDataOutput.alloc().init()
            self.output.setAlwaysDiscardsLateVideoFrames_(True)
            self.output.setVideoSettings_(
                {kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA}
            )
            self.delegate = FrameReceiver.alloc().initWithQueue_stopEvent_(
                self.frames, stop_event
            )
            # A queue label is optional. Passing a Python str here trips an
            # incompatible char conversion in some PyObjC/libdispatch releases.
            self.callback_queue = dispatch.dispatch_queue_create(None, None)
            self.output.setSampleBufferDelegate_queue_(self.delegate, self.callback_queue)
            if not self.session.canAddOutput_(self.output):
                raise RuntimeError("카메라 출력 추가 실패")
            self.session.addOutput_(self.output)
            if not self.session.canSetSessionPreset_(AVCaptureSessionPreset640x480):
                raise RuntimeError("640x480 캡처 미지원")
            self.session.setSessionPreset_(AVCaptureSessionPreset640x480)
        finally:
            self.session.commitConfiguration()
        self._started = False
        self._closed = False

    def start(self) -> None:
        if not self._closed and not self._started:
            self.session.startRunning()
            self._started = True

    def read(self, timeout: float = 1.0):
        return self.frames.get(timeout=timeout)

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.output.setSampleBufferDelegate_queue_(None, None)
        except Exception as exc:
            debug_log(f"카메라 delegate 해제 경고: {exc}", error=True)
        if self._started:
            self.session.stopRunning()
            self._started = False
        pending = self.frames.clear()
        del pending
        self._closed = True


@dataclass
class FaceGestureFrame:
    face_center: np.ndarray
    control_point: np.ndarray
    bounding_box: tuple[float, float, float, float]
    left_eye: float
    right_eye: float
    mouth_roundness: float
    mouth_width: float
    left_brow_gap: float
    right_brow_gap: float


def median_control_point(frames: list[FaceGestureFrame]) -> np.ndarray:
    if not frames:
        raise ValueError("at least one valid face frame is required")
    return np.median(np.array([frame.control_point for frame in frames]), axis=0)


@dataclass(frozen=True)
class CalibrationResult:
    center: np.ndarray
    gesture_baseline: np.ndarray


class CalibrationProfileStore:
    """One shared reference makes center and gesture baseline an atomic profile."""

    def __init__(self) -> None:
        self.active: Optional[CalibrationResult] = None

    def commit(self, result: CalibrationResult) -> None:
        self.active = result


@dataclass(frozen=True)
class CalibrationAttempt:
    result: Optional[CalibrationResult] = None
    unstable: bool = False


class CalibrationAccumulator:
    """Collect one shared calibration session for cursor and gesture baselines."""

    def __init__(
        self,
        required_frames: int = 24,
        max_central_range: float = 0.055,
        max_mad: float = 0.018,
    ) -> None:
        self.required_frames = required_frames
        self.max_central_range = max_central_range
        self.max_mad = max_mad
        self.samples: list[FaceGestureFrame] = []

    @property
    def progress(self) -> int:
        return min(len(self.samples), self.required_frames)

    def reset(self) -> None:
        self.samples.clear()

    def add(self, frame: FaceGestureFrame) -> Optional[CalibrationAttempt]:
        self.samples.append(frame)
        if len(self.samples) < self.required_frames:
            return None

        samples = self.samples[: self.required_frames]
        self.samples.clear()
        points = np.array([sample.control_point for sample in samples])
        center = np.median(points, axis=0)
        central_range = np.percentile(points, 90, axis=0) - np.percentile(points, 10, axis=0)
        mad = np.median(np.abs(points - center), axis=0)
        if np.any(central_range > self.max_central_range) or np.any(mad > self.max_mad):
            return CalibrationAttempt(unstable=True)

        values = np.array([
            [sample.left_eye, sample.right_eye, sample.mouth_roundness, sample.mouth_width,
             sample.left_brow_gap, sample.right_brow_gap]
            for sample in samples
        ])
        center = center.copy()
        baseline = np.median(values, axis=0)
        center.setflags(write=False)
        baseline.setflags(write=False)
        return CalibrationAttempt(result=CalibrationResult(center, baseline))


def apply_vertical_gain(raw_delta: float, vertical_gain: float, down_gain: float) -> float:
    """Scale top-left screen Y; positive values always mean screen-down."""
    scaled = float(raw_delta) * vertical_gain
    if scaled > 0.0:
        scaled *= down_gain
    return scaled


def transform_cursor_delta(
    raw_delta: np.ndarray, vertical_gain: float, down_gain: float
) -> np.ndarray:
    transformed = np.array(raw_delta, dtype=float).copy()
    transformed[1] = apply_vertical_gain(transformed[1], vertical_gain, down_gain)
    return transformed


def scroll_ticks_per_second(
    intensity: float,
    speed_multiplier: float = DEFAULT_SCROLL_SPEED,
) -> float:
    """Return bounded scroll speed with the configured user multiplier."""
    amount = float(np.clip(float(intensity), 0.0, 1.0))
    multiplier = float(speed_multiplier)
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("speed_multiplier must be positive")
    return (4.0 + 22.0 * amount ** 1.5) * multiplier


def apply_velocity_response(
    current: float,
    target: float,
    acceleration_response: float,
    braking_response: float,
) -> float:
    """Use a separate, faster response whenever commanded speed decreases."""
    same_direction = current == 0.0 or target == 0.0 or np.sign(current) == np.sign(target)
    slowing_down = same_direction and abs(target) < abs(current)
    response = braking_response if slowing_down else acceleration_response
    return float(current + response * (target - current))


def motion_adaptive_parameters(
    motion: float,
    base_response: float,
    precision_delay: float,
    acceleration_time: float,
    enabled: bool = True,
) -> tuple[float, float, float, float]:
    """Keep tiny motion precise while reacting quickly to deliberate motion."""
    if not enabled:
        return base_response, precision_delay, acceleration_time, 0.0
    amount = float(np.clip(motion, 0.0, 1.0))
    response = base_response + (1.0 - base_response) * amount
    delay = precision_delay * (1.0 - 0.85 * amount)
    ramp_time = acceleration_time * (1.0 - 0.65 * amount)
    immediate_ramp = 0.70 * amount * amount
    return response, delay, max(ramp_time, 1e-6), immediate_ramp


def time_normalized_response(
    response: float, dt: float, reference_fps: float = 30.0
) -> float:
    """Make per-frame response feel the same across camera frame rates."""
    response = float(np.clip(response, 0.0, 1.0))
    if response >= 1.0:
        return 1.0
    elapsed_frames = max(float(dt), 0.0) * reference_fps
    return float(1.0 - (1.0 - response) ** elapsed_frames)


class AxisHysteresis:
    def __init__(self, activation_deadzone: float, stop_deadzone: float) -> None:
        if not 0 <= stop_deadzone < activation_deadzone:
            raise ValueError("stop deadzone must be smaller than activation deadzone")
        self.activation_deadzone = activation_deadzone
        self.stop_deadzone = stop_deadzone
        self.direction = 0.0

    @property
    def active(self) -> bool:
        return self.direction != 0.0

    def reset(self) -> None:
        self.direction = 0.0

    def filter(self, value: float) -> float:
        value = float(value)
        direction = float(np.sign(value))
        magnitude = abs(value)
        if self.active and direction != 0.0 and direction != self.direction:
            self.reset()
        threshold = self.stop_deadzone if self.active else self.activation_deadzone
        if magnitude <= threshold:
            if self.active and magnitude <= self.stop_deadzone:
                self.reset()
            return 0.0
        if not self.active:
            self.direction = direction
        return value


class ScrollInput:
    """Convert control-point Y into a stable, direction-aware scroll displacement."""

    def __init__(self, vertical_gain: float, down_gain: float, deadzone: float) -> None:
        self.vertical_gain = vertical_gain
        self.down_gain = down_gain
        self.hysteresis = AxisHysteresis(deadzone, deadzone * 0.60)
        self.anchor_y: Optional[float] = None

    def start(self, control_point_y: float) -> None:
        self.anchor_y = float(control_point_y)
        self.hysteresis.reset()

    def stop(self) -> None:
        self.anchor_y = None
        self.hysteresis.reset()

    def update(self, control_point_y: float) -> float:
        if self.anchor_y is None:
            return 0.0
        raw_delta = float(control_point_y) - self.anchor_y
        adjusted = apply_vertical_gain(raw_delta, self.vertical_gain, self.down_gain)
        return self.hysteresis.filter(adjusted)


def _region_points(region) -> Optional[np.ndarray]:
    if region is None or region.pointCount() == 0:
        return None
    points = region.normalizedPoints().as_tuple(region.pointCount())
    return np.array([
        (float(point.x), float(point.y)) if hasattr(point, "x") else (float(point[0]), float(point[1]))
        for point in points
    ])


def _face_horizontal_axis(
    left_eye: np.ndarray, right_eye: np.ndarray
) -> np.ndarray:
    """Use the eye-center line as a stable semantic left/right face axis."""
    left_center = np.mean(np.asarray(left_eye, dtype=float), axis=0)
    right_center = np.mean(np.asarray(right_eye, dtype=float), axis=0)
    horizontal = right_center - left_center
    length = float(np.linalg.norm(horizontal))
    if not math.isfinite(length) or length <= 1e-6:
        return np.array([1.0, 0.0])
    horizontal = horizontal / length
    # Keep the perpendicular axis pointing toward increasing Vision Y so brow
    # gaps retain the same sign regardless of left/right landmark naming.
    if horizontal[0] < 0.0:
        horizontal = -horizontal
    return horizontal


def _oriented_shape_extents(
    points: np.ndarray,
    horizontal_axis: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """Return semantic face-horizontal width and face-vertical height.

    Axis-aligned image dimensions make a flat mouth look round during head
    roll.  A PCA major/minor axis is also incorrect because a genuine tall O
    mouth swaps which axis is longer.  The eye-center line preserves the
    meaning of width and height through both cases.
    """
    values = np.asarray(points, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 2:
        return 0.0, 0.0
    centered = values - np.mean(values, axis=0)
    if not np.all(np.isfinite(centered)):
        return 0.0, 0.0
    horizontal = np.asarray(
        [1.0, 0.0] if horizontal_axis is None else horizontal_axis,
        dtype=float,
    )
    if horizontal.shape != (2,) or not np.all(np.isfinite(horizontal)):
        return 0.0, 0.0
    length = float(np.linalg.norm(horizontal))
    if not math.isfinite(length) or length <= 1e-6:
        return 0.0, 0.0
    horizontal = horizontal / length
    vertical = np.array([-horizontal[1], horizontal[0]])
    width = float(np.ptp(centered @ horizontal))
    height = float(np.ptp(centered @ vertical))
    return width, height


def _shape_ratio(
    points: np.ndarray,
    horizontal_axis: Optional[np.ndarray] = None,
) -> float:
    width, height = _oriented_shape_extents(points, horizontal_axis)
    return height / max(width, 1e-6)


def copy_pixel_buffer_bgr(pixel_buffer) -> np.ndarray:
    """Copy only the BGR preview channels from a retained BGRA CVPixelBuffer."""
    lock_status = CVPixelBufferLockBaseAddress(
        pixel_buffer, kCVPixelBufferLock_ReadOnly
    )
    if lock_status != 0:
        raise RuntimeError(f"CVPixelBuffer lock failed: {lock_status}")
    try:
        width = int(CVPixelBufferGetWidth(pixel_buffer))
        height = int(CVPixelBufferGetHeight(pixel_buffer))
        stride = int(CVPixelBufferGetBytesPerRow(pixel_buffer))
        if width <= 0 or height <= 0 or stride < width * 4:
            raise RuntimeError(
                f"invalid CVPixelBuffer layout: {width}x{height}, stride={stride}"
            )
        address = CVPixelBufferGetBaseAddress(pixel_buffer)
        if address is None:
            raise RuntimeError("CVPixelBuffer base address is unavailable")
        raw = np.frombuffer(address.as_buffer(height * stride), dtype=np.uint8)
        bgra = raw.reshape((height, stride))[:, : width * 4].reshape((height, width, 4))
        return bgra[:, :, :3].copy()
    finally:
        unlock_status = CVPixelBufferUnlockBaseAddress(
            pixel_buffer, kCVPixelBufferLock_ReadOnly
        )
        if unlock_status != 0:
            if sys.exc_info()[0] is None:
                raise RuntimeError(f"CVPixelBuffer unlock failed: {unlock_status}")
            debug_log(
                f"CVPixelBuffer unlock warning: {unlock_status}", error=True
            )


class VisionGestureAnalyzer:
    """Extract face geometry with Apple's built-in Vision framework."""

    def __init__(self, control_point_y_weight: float = 0.40) -> None:
        if VISION_IMPORT_ERROR is not None:
            raise RuntimeError(
                "Vision 바인딩 없음 · 설치: "
                "python3 -m pip install pyobjc-framework-Vision"
            ) from VISION_IMPORT_ERROR
        self.request = VNDetectFaceLandmarksRequest.alloc().init()
        self.control_point_y_weight = control_point_y_weight
        self._first_request = True

    def analyze_pixel_buffer(self, pixel_buffer) -> Optional[FaceGestureFrame]:
        """Analyze the capture CVPixelBuffer directly, without JPEG round-tripping."""
        handler = VNImageRequestHandler.alloc().initWithCVPixelBuffer_orientation_options_(
            pixel_buffer, kCGImagePropertyOrientationUp, {}
        )
        if self._first_request:
            try:
                with suppress_first_native_vision_diagnostics():
                    success, error = handler.performRequests_error_(
                        [self.request], None
                    )
            finally:
                self._first_request = False
        else:
            success, error = handler.performRequests_error_([self.request], None)
        if not success:
            raise RuntimeError(f"Vision 얼굴 분석 실패: {error}")
        results = self.request.results() or []
        observations = [item for item in results if item.landmarks() is not None]
        if not observations:
            return None
        observation = max(
            observations,
            key=lambda item: float(item.boundingBox().size.width * item.boundingBox().size.height),
        )
        landmarks = observation.landmarks()
        left_eye = _region_points(landmarks.leftEye())
        right_eye = _region_points(landmarks.rightEye())
        outer_lips = _region_points(landmarks.outerLips())
        nose = _region_points(landmarks.nose())
        left_brow = _region_points(landmarks.leftEyebrow())
        right_brow = _region_points(landmarks.rightEyebrow())
        if any(region is None for region in (
            left_eye, right_eye, outer_lips, nose, left_brow, right_brow
        )):
            return None
        face_horizontal = _face_horizontal_axis(left_eye, right_eye)
        face_vertical = np.array([-face_horizontal[1], face_horizontal[0]])
        mouth_width, mouth_height = _oriented_shape_extents(
            outer_lips, face_horizontal
        )

        box = observation.boundingBox()
        # Vision coordinates originate at bottom-left. The preview is mirrored,
        # so x is inverted for cursor control and preview drawing.
        center = np.array([
            1.0 - float(box.origin.x + box.size.width / 2),
            1.0 - float(box.origin.y + box.size.height / 2),
        ])
        # Face-box center mainly reacts to translation. The nose position
        # inside the face reacts to yaw/pitch, so combining both lets a smaller
        # head rotation control the cursor without increasing raw sensitivity.
        nose_local = np.array([
            1.0 - float(nose[:, 0].mean()),
            1.0 - float(nose[:, 1].mean()),
        ])
        control_point = np.clip(
            center + np.array([0.35, self.control_point_y_weight]) * (nose_local - 0.5),
            0.0,
            1.0,
        )
        mirrored_box = (
            1.0 - float(box.origin.x + box.size.width),
            1.0 - float(box.origin.y + box.size.height),
            float(box.size.width),
            float(box.size.height),
        )
        return FaceGestureFrame(
            face_center=center,
            control_point=control_point,
            bounding_box=mirrored_box,
            left_eye=_shape_ratio(left_eye, face_horizontal),
            right_eye=_shape_ratio(right_eye, face_horizontal),
            mouth_roundness=mouth_height / max(mouth_width, 1e-6),
            mouth_width=mouth_width,
            left_brow_gap=float(
                (left_brow.mean(axis=0) - left_eye.mean(axis=0)) @ face_vertical
            ),
            right_brow_gap=float(
                (right_brow.mean(axis=0) - right_eye.mean(axis=0)) @ face_vertical
            ),
        )


@dataclass
class AnalysisResult:
    gesture_frame: Optional[FaceGestureFrame]
    captured_at: float
    error: Optional[str] = None


@dataclass
class PreviewRequest:
    pixel_buffer: Any
    gesture_frame: Optional[FaceGestureFrame]
    captured_at: float


@dataclass
class PreviewPacket:
    frame_bgr: Optional[np.ndarray]
    gesture_frame: Optional[FaceGestureFrame]
    captured_at: float
    error: Optional[str] = None


def latest_available_face_is_fresh(
    current_gesture_frame: Optional[FaceGestureFrame],
    continuity: FaceContinuityGate,
    pending_result: Optional[AnalysisResult],
    now: float,
) -> bool:
    """Prefer a newer, not-yet-consumed Vision result over cached face state."""
    if pending_result is not None:
        captured_at = float(pending_result.captured_at)
        if (
            continuity.last_capture_at is None
            or captured_at >= continuity.last_capture_at
        ):
            age = float(now) - captured_at
            return bool(
                math.isfinite(age)
                and 0 <= age <= continuity.max_gap
                and pending_result.gesture_frame is not None
            )
    return bool(
        current_gesture_frame is not None
        and continuity.is_fresh(float(now))
    )


def newer_queued_face_is_fresh(
    current_result: AnalysisResult,
    pending_result: Optional[AnalysisResult],
    now: float,
    max_gap: float,
) -> bool:
    """Let an ordered backlog preserve gesture edges without faking a stall."""
    if pending_result is None or pending_result.gesture_frame is None:
        return False
    try:
        current_at = float(current_result.captured_at)
        pending_at = float(pending_result.captured_at)
        age = float(now) - pending_at
        gap_limit = float(max_gap)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(
        all(math.isfinite(value) for value in (current_at, pending_at, age, gap_limit))
        and pending_at >= current_at
        and 0.0 <= age <= gap_limit
    )


def queued_result_reports_face_loss(
    pending_result: Optional[AnalysisResult],
    last_capture_at: Optional[float],
) -> bool:
    if pending_result is None or pending_result.gesture_frame is not None:
        return False
    try:
        return bool(
            last_capture_at is None
            or float(pending_result.captured_at) >= float(last_capture_at)
        )
    except (TypeError, ValueError, OverflowError):
        return True


def pending_double_click_grace_is_active(
    pending_second_click_at: Optional[float],
    grace_until: Optional[float],
    pending_result: Optional[AnalysisResult],
    last_capture_at: Optional[float],
    now: float,
) -> bool:
    if pending_second_click_at is None or grace_until is None:
        return False
    try:
        within_grace = float(now) <= float(grace_until)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(
        within_grace
        and not queued_result_reports_face_loss(
            pending_result,
            last_capture_at,
        )
    )


class VisionWorker:
    """Run Vision off the UI thread while preserving short gesture samples."""

    def __init__(
        self,
        frames: Any,
        analyzer: VisionGestureAnalyzer,
        stop_event: threading.Event,
        preview_fps: float = 15.0,
    ) -> None:
        if not np.isfinite(preview_fps) or preview_fps <= 0:
            raise ValueError("preview_fps must be a positive finite number")
        self.frames = frames
        self.analyzer = analyzer
        self.stop_event = stop_event
        # Main normally drains this immediately. A short FIFO prevents one
        # closed-eye result from being overwritten during UI/LLM work.
        self.results: BoundedFrameQueue[AnalysisResult] = BoundedFrameQueue(8)
        self.preview_inputs: LatestFrameSlot[PreviewRequest] = LatestFrameSlot()
        self.preview_frames: LatestFrameSlot[PreviewPacket] = LatestFrameSlot()
        self._preview_interval = 1.0 / preview_fps
        # Bounded join is attempted on every exit; daemon is the last-resort escape
        # if an OS Vision call never returns during an emergency shutdown.
        self._thread = threading.Thread(target=self._run, name="vision-worker", daemon=True)
        self._preview_thread = threading.Thread(
            target=self._run_preview, name="preview-worker", daemon=True
        )
        self._vision_started = False
        self._preview_started = False
        self._closed = False

    def start(self) -> None:
        if self._closed:
            return
        if not self._preview_started:
            self._preview_thread.start()
            self._preview_started = True
        if not self._vision_started:
            self._thread.start()
            self._vision_started = True

    def get(self, timeout: float = 0.03) -> Optional[AnalysisResult]:
        return self.results.get(timeout=timeout)

    def peek(self) -> Optional[AnalysisResult]:
        return self.results.peek()

    def get_preview(self) -> Optional[PreviewPacket]:
        return self.preview_frames.get(timeout=0.0)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            captured_frame = self.frames.get(timeout=0.10)
            if captured_frame is None:
                continue
            if self.stop_event.is_set():
                break
            pixel_buffer = captured_frame.pixel_buffer
            gesture_frame: Optional[FaceGestureFrame] = None
            error: Optional[str] = None
            try:
                with objc.autorelease_pool():
                    try:
                        gesture_frame = self.analyzer.analyze_pixel_buffer(pixel_buffer)
                    except Exception as exc:  # surfaced to the UI; the worker stays alive
                        error = f"Vision 얼굴 분석 오류: {exc}"
                    # Publish tracking first, then transfer a retained pixel-buffer
                    # reference to the independent preview worker.
                    if not self.stop_event.is_set() and not self._closed:
                        self.results.put_latest(
                            AnalysisResult(
                                gesture_frame,
                                captured_frame.captured_at,
                                error,
                            )
                        )
                        self.preview_inputs.put_latest(
                            PreviewRequest(
                                pixel_buffer,
                                gesture_frame,
                                captured_frame.captured_at,
                            )
                        )
            except Exception as exc:
                if not self.stop_event.is_set() and not self._closed:
                    self.results.put_latest(
                        AnalysisResult(
                            None,
                            captured_frame.captured_at,
                            error or f"Vision worker 오류: {exc}",
                        )
                    )
            finally:
                pixel_buffer = None

    def _run_preview(self) -> None:
        last_preview_at = float("-inf")
        while not self.stop_event.is_set():
            request = self.preview_inputs.get(timeout=0.10)
            if request is None:
                continue
            if self.stop_event.is_set() or self._closed:
                break
            preview_now = time.monotonic()
            if preview_now - last_preview_at < self._preview_interval:
                continue
            last_preview_at = preview_now
            frame_bgr: Optional[np.ndarray] = None
            preview_error: Optional[str] = None
            try:
                with objc.autorelease_pool():
                    if self.stop_event.is_set() or self._closed:
                        break
                    frame_bgr = copy_pixel_buffer_bgr(request.pixel_buffer)
            except Exception as exc:
                preview_error = f"카메라 미리보기 복사 오류: {exc}"
                debug_log(preview_error, error=True)
            if not self.stop_event.is_set() and not self._closed:
                self.preview_frames.put_latest(
                    PreviewPacket(
                        frame_bgr,
                        request.gesture_frame,
                        request.captured_at,
                        preview_error,
                    )
                )

    def close(self, join_timeout: float = 2.0) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        if self._vision_started and self._thread is not threading.current_thread():
            self._thread.join(timeout=join_timeout)
            if self._thread.is_alive():
                debug_log("Vision worker 종료 시간 초과", error=True)
        if self._preview_started and self._preview_thread is not threading.current_thread():
            self._preview_thread.join(timeout=join_timeout)
            if self._preview_thread.is_alive():
                debug_log("preview worker 종료 시간 초과", error=True)
        pending = self.frames.clear()
        del pending
        self.results.clear()
        self.preview_inputs.clear()
        self.preview_frames.clear()


class TripleQuickBlinkGesture:
    """Recognize three-blink click and very-rapid two-blink double click."""

    def __init__(
        self,
        minimum: float = 0.012,
        maximum: float = 0.45,
        sequence_timeout: float = 1.20,
        rapid_blink_maximum: float = 0.32,
        rapid_pair_max_interval: float = 0.20,
        double_click_decision_delay: float = 0.0,
        max_sample_gap: float = 0.35,
    ) -> None:
        self.minimum = minimum
        self.maximum = maximum
        self.sequence_timeout = sequence_timeout
        self.rapid_blink_maximum = rapid_blink_maximum
        # This is the open-eye gap from the first reopening to the second
        # closure, not reopen-to-reopen time. It stays stable when the second
        # blink itself lasts slightly longer.
        self.rapid_pair_max_interval = rapid_pair_max_interval
        # Kept as a public compatibility attribute. Ultra-fast pairs now emit
        # on the second reopening, so no decision delay is added.
        self.double_click_decision_delay = double_click_decision_delay
        self.max_sample_gap = max_sample_gap
        self.closed_since: Optional[float] = None
        self.last_blink_at: Optional[float] = None
        self.last_sample_at: Optional[float] = None
        self.first_blink_duration: Optional[float] = None
        self.open_gap_before_current: Optional[float] = None
        self.count = 0

    def reset(self) -> None:
        self.closed_since = None
        self.last_blink_at = None
        self.last_sample_at = None
        self.first_blink_duration = None
        self.open_gap_before_current = None
        self.count = 0

    @property
    def waiting_for_double_click(self) -> bool:
        return False

    @property
    def double_click_sequence_pending(self) -> bool:
        """Ultra-fast pairs resolve immediately; only physical click two can wait."""
        return False

    def update(
        self, both_closed: bool, both_open: bool, now: float
    ) -> Optional[str]:
        sample_at = float(now)
        if not math.isfinite(sample_at):
            self.reset()
            return None
        if self.last_sample_at is not None:
            gap = sample_at - self.last_sample_at
            if gap <= 0.0 or gap > self.max_sample_gap:
                self.reset()
        self.last_sample_at = sample_at

        # Only expire while waiting with the eyes open; never reset a blink
        # that is already in progress.
        if self.count and self.last_blink_at is not None and self.closed_since is None:
            if not both_closed and now - self.last_blink_at > self.sequence_timeout:
                debug_log(
                    f"빠른 눈 깜빡임 대기 시간 초과 "
                    f"({self.sequence_timeout:.1f}초) - 초기화"
                )
                self.reset()
        if both_closed and self.closed_since is None:
            self.open_gap_before_current = (
                None
                if self.last_blink_at is None
                else now - self.last_blink_at
            )
            self.closed_since = now
            return None
        # A hysteresis band between closed and open prevents landmark noise
        # from splitting one long blink into multiple short detections.
        if both_open and self.closed_since is not None:
            duration = now - self.closed_since
            self.closed_since = None
            if self.minimum <= duration <= self.maximum:
                self.count += 1
                self.last_blink_at = now
                debug_log(
                    f"빠른 눈 깜빡임 감지: {self.count}/3 "
                    f"({duration:.2f}초)"
                )
                if self.count == 1:
                    self.first_blink_duration = duration
                elif self.count == 2:
                    ultra_fast_pair = bool(
                        self.first_blink_duration is not None
                        and self.first_blink_duration <= self.rapid_blink_maximum
                        and duration <= self.rapid_blink_maximum
                        and self.open_gap_before_current is not None
                        and 0.0 <= self.open_gap_before_current
                        <= self.rapid_pair_max_interval
                    )
                    if ultra_fast_pair:
                        debug_log("초고속 깜빡임 2회 감지 · 실제 입력 전")
                        self.reset()
                        return "double_click"
                if self.count >= 3:
                    self.reset()
                    return "click"
            elif duration > self.maximum:
                debug_log(
                    f"빠른 깜빡임 기준보다 오래 감음 "
                    f"({duration:.2f}초) - 초기화"
                )
                self.reset()
            elif duration < self.minimum:
                debug_log(
                    f"눈 감은 시간이 너무 짧음 ({duration:.2f}초) - 무시"
                )
        return None


class HoldGesture:
    def __init__(
        self,
        duration: float,
        max_sample_gap: float = 0.25,
        minimum_samples: int = 3,
    ) -> None:
        self.duration = duration
        self.max_sample_gap = max_sample_gap
        self.minimum_samples = minimum_samples
        self.started_at: Optional[float] = None
        self.last_active_at: Optional[float] = None
        self.active_samples = 0
        self.fired = False

    def reset(self) -> None:
        self.started_at = None
        self.last_active_at = None
        self.active_samples = 0
        self.fired = False

    def update(self, active: bool, now: float) -> bool:
        sample_at = float(now)
        if not active or not math.isfinite(sample_at):
            self.reset()
            return False
        if self.last_active_at is not None:
            gap = sample_at - self.last_active_at
            if gap <= 0.0 or gap > self.max_sample_gap:
                self.reset()
        if self.started_at is None:
            self.started_at = sample_at
        self.last_active_at = sample_at
        self.active_samples += 1
        if (
            not self.fired
            and self.active_samples >= self.minimum_samples
            and sample_at - self.started_at >= self.duration
        ):
            self.fired = True
            return True
        return False

    def progress(self, now: float) -> float:
        if self.started_at is None or self.last_active_at is None:
            return 0.0
        sample_at = float(now)
        if (
            not math.isfinite(sample_at)
            or sample_at < self.last_active_at
            or sample_at - self.last_active_at > self.max_sample_gap
        ):
            return 0.0
        return float(
            np.clip((sample_at - self.started_at) / self.duration, 0.0, 1.0)
        )


def _post_event_access_allowed(
    check: Optional[Callable[[], Any]],
) -> bool:
    """Fail closed when macOS cannot prove synthesized-input permission."""
    if not callable(check):
        return False
    try:
        return bool(check())
    except Exception:
        return False


def _mouse_input_access_allowed(mouse: Any) -> bool:
    """Read a hardware boundary's permission when it exposes one.

    Test and alternate mouse implementations without a macOS preflight method
    keep their existing contract; the production ``PyAutoGuiMouse`` always
    exposes the fail-closed method below.
    """
    check = getattr(mouse, "post_event_access_allowed", None)
    if not callable(check):
        return True
    try:
        return bool(check())
    except Exception:
        return False


def type_unicode_text(
    text: str,
    stop_event: Optional[threading.Event] = None,
    *,
    post_event_access_check: Optional[Callable[[], Any]] = None,
) -> bool:
    """Type Unicode into the currently focused macOS control without using the clipboard."""
    # Quartz keyboard events have a small practical payload limit, so send
    # short chunks. Korean syllables are preserved without depending on the
    # currently selected keyboard layout.
    if stop_event is not None and stop_event.is_set():
        return False
    permission_check = (
        CGPreflightPostEventAccess
        if post_event_access_check is None
        else post_event_access_check
    )
    for start in range(0, len(text), 20):
        if not _post_event_access_allowed(permission_check):
            print("입력 권한 필요", file=sys.stderr)
            return False
        chunk = text[start:start + 20]

        def post_chunk() -> None:
            utf16_length = len(chunk.encode("utf-16-le")) // 2
            key_down = CGEventCreateKeyboardEvent(None, 0, True)
            CGEventKeyboardSetUnicodeString(key_down, utf16_length, chunk)
            CGEventPost(kCGHIDEventTap, key_down)
            key_up = CGEventCreateKeyboardEvent(None, 0, False)
            CGEventKeyboardSetUnicodeString(key_up, utf16_length, chunk)
            CGEventPost(kCGHIDEventTap, key_up)

        posted, _ = run_if_not_stopped(stop_event, post_chunk)
        if not posted:
            return False
    return stop_event is None or not stop_event.is_set()


@dataclass(frozen=True)
class CornerRecoveryNotice:
    """One recoverable PyAutoGUI corner event for the main safety state."""

    restore_point: tuple[int, int]
    position_ready: bool
    mouse_button_released: bool


class PyAutoGuiMouse:
    """Thin hardware boundary; tests replace this object with a fake."""

    def __init__(
        self,
        stop_event: Optional[threading.Event] = None,
        *,
        post_event_access_check: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.stop_event = stop_event
        self._post_event_access_check = (
            CGPreflightPostEventAccess
            if post_event_access_check is None
            else post_event_access_check
        )
        self._permission_warning_emitted = False
        self._corner_lock = threading.RLock()
        self._last_safe_position: Optional[tuple[int, int]] = None
        self._pending_corner_recovery: Optional[CornerRecoveryNotice] = None

    @staticmethod
    def _normalized_point(point: Any) -> Optional[tuple[int, int]]:
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, OverflowError, IndexError):
            return None
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        return int(round(x)), int(round(y))

    @staticmethod
    def _is_fail_safe_point(point: tuple[int, int]) -> bool:
        try:
            return point in {
                (int(item[0]), int(item[1]))
                for item in pyautogui.FAILSAFE_POINTS
            }
        except Exception:
            return point == (0, 0)

    @staticmethod
    def _screen_center() -> tuple[int, int]:
        try:
            width, height = map(int, pyautogui.size())
            if width > 1 and height > 1:
                return width // 2, height // 2
        except Exception:
            pass
        return 100, 100

    def _remember_safe_position(self, point: Any) -> None:
        normalized = self._normalized_point(point)
        if (
            normalized is None
            or self._is_fail_safe_point(normalized)
        ):
            return
        with self._corner_lock:
            self._last_safe_position = normalized

    def _remember_current_position(self) -> Optional[tuple[int, int]]:
        try:
            current_event = CGEventCreate(None)
            if current_event is None:
                return None
            location = CGEventGetLocation(current_event)
            current = self._normalized_point((location.x, location.y))
        except Exception:
            current = None
        if current is not None:
            self._remember_safe_position(current)
        return current

    def _corner_restore_point(
        self,
        current: Optional[tuple[int, int]],
    ) -> tuple[int, int]:
        if current is not None and not self._is_fail_safe_point(current):
            return current
        if (
            self._last_safe_position is not None
            and not self._is_fail_safe_point(self._last_safe_position)
        ):
            return self._last_safe_position
        center = self._screen_center()
        return (100, 100) if self._is_fail_safe_point(center) else center

    @staticmethod
    def _post_native_left_mouse_up(point: tuple[int, int]) -> bool:
        try:
            mouse_up = CGEventCreateMouseEvent(
                None,
                kCGEventLeftMouseUp,
                (float(point[0]), float(point[1])),
                kCGMouseButtonLeft,
            )
            if mouse_up is None:
                return False
            CGEventPost(kCGHIDEventTap, mouse_up)
            return True
        except Exception:
            return False

    def _begin_corner_recovery(self) -> CornerRecoveryNotice:
        """Block actions, release drag, and leave the fail-safe coordinate."""
        if self.stop_event is not None:
            begin_transition = getattr(
                self.stop_event,
                "begin_recoverable_transition",
                None,
            )
            if callable(begin_transition):
                begin_transition()
            else:
                block = getattr(self.stop_event, "block_external_actions", None)
                if callable(block):
                    block()
        with self._corner_lock:
            if self._pending_corner_recovery is not None:
                return self._pending_corner_recovery
            current = self._remember_current_position()
            restore_point = self._corner_restore_point(current)
            release_point = current or restore_point
            mouse_button_released = self._post_native_left_mouse_up(release_point)
            # Never warp a possibly held drag.  A failed native button-up is
            # recoverable, but it needs a manual retry rather than moving a
            # selected file/window across the screen.
            position_ready = bool(
                mouse_button_released
                and current is not None
                and current == restore_point
                and not self._is_fail_safe_point(current)
            )
            if mouse_button_released and not position_ready:
                try:
                    warp_result = CGWarpMouseCursorPosition(
                        (float(restore_point[0]), float(restore_point[1]))
                    )
                    position_ready = warp_result in (None, 0)
                except Exception:
                    position_ready = False
            if position_ready:
                self._last_safe_position = restore_point
            notice = CornerRecoveryNotice(
                restore_point=restore_point,
                position_ready=position_ready,
                mouse_button_released=mouse_button_released,
            )
            self._pending_corner_recovery = notice
            return notice

    def _target_is_guarded_corner(self, x: int, y: int) -> bool:
        point = self._normalized_point((x, y))
        if point is None or not self._is_fail_safe_point(point):
            return False
        self._remember_current_position()
        self._begin_corner_recovery()
        return True

    @property
    def corner_recovery_pending(self) -> bool:
        with self._corner_lock:
            return self._pending_corner_recovery is not None

    def consume_corner_recovery(self) -> Optional[CornerRecoveryNotice]:
        with self._corner_lock:
            notice = self._pending_corner_recovery
            self._pending_corner_recovery = None
            return notice

    def pointer_outside_fail_safe(self) -> bool:
        current = self._remember_current_position()
        return bool(current is not None and not self._is_fail_safe_point(current))

    def sample_safe_position(self) -> Optional[tuple[int, int]]:
        """Refresh the restore point and detect physical corner entry."""
        current = self._remember_current_position()
        if current is not None and self._is_fail_safe_point(current):
            self._begin_corner_recovery()
        return current

    def _run_action(self, action: Callable[[], None]) -> bool:
        permission_denied = False

        def permitted_action() -> bool:
            nonlocal permission_denied
            if not self.post_event_access_allowed():
                permission_denied = True
                return False
            action()
            return True

        self._remember_current_position()
        try:
            admitted, executed = run_if_not_stopped(
                self.stop_event,
                permitted_action,
            )
        except pyautogui.FailSafeException:
            self._begin_corner_recovery()
            return False
        if permission_denied and not self._permission_warning_emitted:
            self._permission_warning_emitted = True
            print("입력 권한 필요", file=sys.stderr)
        if executed:
            self._permission_warning_emitted = False
        return bool(admitted and executed)

    def position(self) -> tuple[int, int]:
        current_event = CGEventCreate(None)
        if current_event is None:
            raise RuntimeError("현재 커서 위치 이벤트 생성 실패")
        location = CGEventGetLocation(current_event)
        point = (int(round(location.x)), int(round(location.y)))
        self._remember_safe_position(point)
        return point

    def post_event_access_allowed(self) -> bool:
        return _post_event_access_allowed(self._post_event_access_check)

    def move_to(self, x: int, y: int) -> bool:
        if self._target_is_guarded_corner(x, y):
            return False
        return self._run_action(lambda: pyautogui.moveTo(x, y, _pause=False))

    def click(self) -> bool:
        return self._run_action(lambda: pyautogui.click(button="left", _pause=False))

    def click_at(self, x: int, y: int) -> bool:
        """Atomically position and left-click inside the shared safety gate."""
        return self.click_at_button(x, y, "left")

    def click_at_button(self, x: int, y: int, button: str) -> bool:
        """Atomically position and click one supported macOS mouse button."""
        normalized = str(button).strip().lower()
        if normalized not in {"left", "right", "middle"}:
            raise ValueError(f"unsupported mouse button: {button}")
        if self._target_is_guarded_corner(x, y):
            return False
        return self._run_action(
            lambda: pyautogui.click(
                x=x,
                y=y,
                button=normalized,
                _pause=False,
            )
        )

    def double_click_phase_at(
        self,
        x: int,
        y: int,
        click_state: int,
    ) -> bool:
        """Post one native phase of a macOS double-click without mouseMoved.

        Finder/AppKit needs the second mouse-down/up pair to carry a click
        state of 2.  Two independent ``pyautogui.click(x, y)`` calls do not do
        that and also insert a zero-distance mouseMoved between the clicks.
        Keeping the phases separate preserves the pause/face/stop check before
        the second click.
        """
        if click_state not in (1, 2):
            raise ValueError("double-click phase must be 1 or 2")
        if self._target_is_guarded_corner(x, y):
            return False

        posted = False

        def post_native_phase() -> None:
            nonlocal posted
            pyautogui.failSafeCheck()
            point = (float(x), float(y))
            down = CGEventCreateMouseEvent(
                None,
                kCGEventLeftMouseDown,
                point,
                kCGMouseButtonLeft,
            )
            up = CGEventCreateMouseEvent(
                None,
                kCGEventLeftMouseUp,
                point,
                kCGMouseButtonLeft,
            )
            if down is None or up is None:
                return
            CGEventSetIntegerValueField(
                down,
                kCGMouseEventClickState,
                click_state,
            )
            CGEventSetIntegerValueField(
                up,
                kCGMouseEventClickState,
                click_state,
            )
            CGEventPost(kCGHIDEventTap, down)
            CGEventPost(kCGHIDEventTap, up)
            posted = True

        admitted = self._run_action(post_native_phase)
        return bool(admitted and posted)

    def hotkey(
        self,
        *keys: str,
        final_check: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Press one local shortcut while always releasing held modifiers."""
        normalized = tuple(str(key).strip().lower() for key in keys)
        if len(normalized) < 2 or any(not key for key in normalized):
            raise ValueError("hotkey requires modifiers and one key")
        executed = False

        def gate_is_open() -> bool:
            if self.stop_event is None:
                return True
            if self.stop_event.is_set():
                return False
            blocked = getattr(self.stop_event, "external_actions_blocked", None)
            return not (callable(blocked) and blocked())

        def release_modifier(modifier: str) -> Optional[BaseException]:
            try:
                pyautogui.keyUp(modifier, _pause=False)
                return None
            except BaseException as original_error:
                corner_fail_safe = isinstance(
                    original_error,
                    pyautogui.FailSafeException,
                )
                # A stuck Command/Option key is worse than cancelling the
                # current interaction. Retry once, then post a native key-up.
                released = False
                fallback_error: Optional[BaseException] = None
                try:
                    pyautogui.keyUp(modifier, _pause=False)
                    released = True
                except BaseException as retry_error:
                    fallback_error = retry_error
                    try:
                        platform_module = getattr(
                            pyautogui, "_pyautogui_osx", None
                        )
                        mapping = getattr(
                            platform_module, "keyboardMapping", {}
                        )
                        keycode = mapping.get(modifier)
                        if keycode is None:
                            raise RuntimeError(
                                f"Quartz keycode 없음: {modifier}"
                            )
                        key_up = CGEventCreateKeyboardEvent(
                            None, int(keycode), False
                        )
                        if key_up is None:
                            raise RuntimeError("Quartz key-up 생성 실패")
                        CGEventPost(kCGHIDEventTap, key_up)
                        released = True
                    except BaseException as quartz_error:
                        fallback_error = quartz_error
                if corner_fail_safe and released:
                    self._begin_corner_recovery()
                elif self.stop_event is not None:
                    # Never auto-resume with Command/Option potentially held.
                    # This is an input-release failure, not an ordinary corner
                    # event, so the process-wide emergency stop remains valid.
                    self.stop_event.set()
                debug_log(
                    (
                        f"모서리 보호 · 단축키 modifier 해제: {modifier}"
                        if corner_fail_safe and released
                        else f"단축키 modifier 해제 실패 · 안전 종료: {modifier}"
                        if corner_fail_safe
                        else f"단축키 modifier 해제 오류 · 제어 정지: {modifier}"
                    ),
                    error=True,
                )
                if released:
                    return None
                if fallback_error is not None:
                    original_error.__cause__ = fallback_error
                return original_error

        def press_shortcut() -> None:
            nonlocal executed
            if not gate_is_open() or (
                final_check is not None and not final_check()
            ):
                return
            held: list[str] = []
            try:
                for modifier in normalized[:-1]:
                    held.append(modifier)
                    pyautogui.keyDown(modifier, _pause=False)
                    if not gate_is_open():
                        return
                if not gate_is_open() or (
                    final_check is not None and not final_check()
                ):
                    return
                pyautogui.press(normalized[-1], _pause=False)
                executed = True
            finally:
                release_error: Optional[BaseException] = None
                for modifier in reversed(held):
                    error = release_modifier(modifier)
                    if release_error is None and error is not None:
                        release_error = error
                if release_error is not None and sys.exc_info()[0] is None:
                    raise release_error

        return bool(self._run_action(press_shortcut) and executed and gate_is_open())

    def press_key(
        self,
        key: str,
        final_check: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Press one allowlisted non-modifier key through the stop gate."""
        normalized = str(key).strip().lower()
        if not normalized:
            raise ValueError("key is required")
        executed = False

        def press() -> None:
            nonlocal executed
            if final_check is not None and not final_check():
                return
            pyautogui.press(normalized, _pause=False)
            executed = True

        return bool(self._run_action(press) and executed)

    def key_down(self, key: str) -> bool:
        """Hold one normalized key through the shared action gate."""
        normalized = str(key).strip().lower()
        if not normalized:
            raise ValueError("key is required")
        return self._run_action(
            lambda: pyautogui.keyDown(normalized, _pause=False)
        )

    def key_up(self, key: str) -> bool:
        """Release a held key even after the normal action gate closes."""
        normalized = str(key).strip().lower()
        if not normalized:
            raise ValueError("key is required")
        try:
            pyautogui.keyUp(normalized, _pause=False)
            return True
        except BaseException as original_error:
            try:
                platform_module = getattr(pyautogui, "_pyautogui_osx", None)
                mapping = getattr(platform_module, "keyboardMapping", {})
                keycode = mapping.get(normalized)
                if keycode is None:
                    raise RuntimeError(f"Quartz keycode 없음: {normalized}")
                key_up = CGEventCreateKeyboardEvent(
                    None, int(keycode), False
                )
                if key_up is None:
                    raise RuntimeError("Quartz key-up 생성 실패")
                CGEventPost(kCGHIDEventTap, key_up)
                return True
            except BaseException as fallback_error:
                if self.stop_event is not None:
                    self.stop_event.set()
                raise original_error from fallback_error

    def mouse_down(self) -> bool:
        return self._run_action(
            lambda: pyautogui.mouseDown(button="left", _pause=False)
        )

    def mouse_up(self) -> bool:
        try:
            pyautogui.mouseUp(button="left", _pause=False)
            return True
        except pyautogui.FailSafeException:
            # Corner recovery owns a native button-up followed by a safe warp.
            # It is recoverable and must not set the process-wide stop event.
            return self._begin_corner_recovery().mouse_button_released
        except Exception as original_error:
            # Keep FAILSAFE enabled and make a best-effort safety release via Quartz.
            try:
                current_event = CGEventCreate(None)
                location = CGEventGetLocation(current_event)
                mouse_up = CGEventCreateMouseEvent(
                    None, kCGEventLeftMouseUp, location, kCGMouseButtonLeft
                )
                if mouse_up is None:
                    raise RuntimeError("Quartz mouse-up event creation failed")
                CGEventPost(kCGHIDEventTap, mouse_up)
            except Exception as fallback_error:
                raise original_error from fallback_error
            if self.stop_event is None:
                raise original_error
            self.stop_event.set()
            debug_log(
                f"PyAutoGUI 버튼 해제 실패 · Quartz fallback · 제어 정지: {original_error}",
                error=True,
            )
            return True

    def scroll(self, ticks: int) -> bool:
        return self._run_action(lambda: pyautogui.scroll(ticks, _pause=False))


class VoiceUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class WakeWordEvent:
    detected: bool
    error: Optional[str] = None


def normalize_wake_phrase(value: str) -> str:
    """Normalize spacing/punctuation only; wake matching is never fuzzy."""
    return re.sub(r"[\W_]+", "", str(value or "").casefold(), flags=re.UNICODE)


def wake_word_matches(value: str, wake_word: str) -> bool:
    expected = normalize_wake_phrase(wake_word)
    return bool(expected and normalize_wake_phrase(value) == expected)


def wake_monitor_is_allowed(
    *,
    voice_available: bool,
    voice_listening: bool,
    text_command_pending: bool,
    tutorial_visible: bool,
    manual_paused: bool,
    external_actions_blocked: bool,
    gestures_armed: bool,
    interaction_pending: bool,
    screen_assistant_busy: bool,
) -> bool:
    """Keep standby listening out of command, modal, and analysis phases."""
    return bool(
        voice_available
        and not voice_listening
        and not text_command_pending
        and not tutorial_visible
        and not manual_paused
        and not external_actions_blocked
        and not screen_assistant_busy
        and (gestures_armed or interaction_pending)
    )


def must_bypass_general_agent(
    text: str,
    *,
    shortcut_confirmation_pending: bool = False,
    screen_prompt_pending: bool = False,
) -> bool:
    """Route deterministic local operations outside the visual planner."""
    if shortcut_confirmation_pending or screen_prompt_pending:
        return True
    if explicit_dictation_text(text) is not None:
        return True
    desktop_intent = resolve_desktop_command_intent(text)
    if desktop_intent is not None:
        desktop_target, _ = resolve_desktop_open_target(desktop_intent)
        if desktop_target is not None:
            return True
    compound_plan = parse_local_compound_plan(text)
    if (
        compound_plan is not None
        and not compound_plan.requires_screen_action
    ):
        for step in compound_plan.steps:
            if (
                step.desktop_intent is not None
                and resolve_desktop_open_target(step.desktop_intent)[0]
                is None
            ):
                break
        else:
            return True
    shortcut = parse_voice_shortcut(text)
    return bool(
        shortcut is not None
        and shortcut.kind == VoiceShortcutKind.QUIT_HEAD_MOUSE
    )


def prefer_local_voice_command(
    text: str,
    *,
    shortcut_confirmation_pending: bool = False,
    screen_prompt_pending: bool = False,
) -> bool:
    """Compatibility name for the narrow agent-bypass policy."""
    return must_bypass_general_agent(
        text,
        shortcut_confirmation_pending=shortcut_confirmation_pending,
        screen_prompt_pending=screen_prompt_pending,
    )


def text_command_runs_without_frozen_target(text: str) -> bool:
    """Return whether a typed command is independent of the focused window.

    These bounded operations can safely run after the modal closes even when
    the preview had focus or the user's face is temporarily outside the
    camera frame. Target-bound clicks, shortcuts, scrolling, and dictation
    retain the frozen-window and fresh-face gates.
    """
    if resolve_desktop_command_intent(text) is not None:
        return True
    compound_plan = parse_local_compound_plan(text)
    if compound_plan is not None:
        return not compound_plan.requires_screen_action
    shortcut = parse_voice_shortcut(text)
    if (
        shortcut is not None
        and shortcut.kind == VoiceShortcutKind.QUIT_HEAD_MOUSE
    ):
        return True
    decision = parse_deterministic_voice_agent_decision(text)
    return bool(
        decision is not None
        and decision.tool
        in {
            VoiceAgentTool.ACTIVATE_APP,
            VoiceAgentTool.WEB_SEARCH,
            VoiceAgentTool.OPEN_URL,
        }
    )


@dataclass(frozen=True)
class PendingTextCommand:
    text: str
    modal_closed_at: float
    expires_at: float
    requires_fresh_face: bool


def pending_text_command_state(
    pending: PendingTextCommand,
    *,
    now: float,
    gate_open: bool,
    face_ready: bool,
    capture_barrier_cleared: bool,
) -> str:
    """Return wait/ready/rejected/expired for one accepted modal command."""
    if not gate_open:
        return "rejected"
    if now >= pending.expires_at:
        return "expired"
    if not pending.requires_fresh_face:
        return "ready"
    if face_ready and capture_barrier_cleared:
        return "ready"
    return "wait"


def voice_shortcut_label(shortcut: VoiceShortcut) -> str:
    labels = {
        VoiceShortcutKind.QUIT_CURRENT_APP: "현재 앱 종료",
        VoiceShortcutKind.QUIT_HEAD_MOUSE: "헤드 마우스 종료",
        VoiceShortcutKind.CLOSE_CURRENT_WINDOW: "현재 창 닫기",
        VoiceShortcutKind.MINIMIZE_WINDOW: "창 최소화",
        VoiceShortcutKind.APP_SWITCH_NEXT: "앱 전환",
        VoiceShortcutKind.APP_SWITCH_PREVIOUS: "이전 앱",
    }
    if shortcut.kind in labels:
        return labels[shortcut.kind]
    key_labels = {
        "command": "⌘",
        "ctrl": "⌃",
        "option": "⌥",
        "shift": "⇧",
        "escape": "Esc",
        "space": "Space",
        "enter": "Enter",
        "tab": "Tab",
    }
    return "+".join(key_labels.get(key, key.upper()) for key in shortcut.keys)


def is_internal_head_mouse_pid(
    pid: Optional[int],
    own_pid: int,
    *,
    application_lookup_fn: Optional[Callable[[int], Any]] = None,
) -> bool:
    """Identify the preview process and the signed speech helper."""
    try:
        normalized_pid = int(pid or 0)
        normalized_own_pid = int(own_pid)
    except (TypeError, ValueError, OverflowError):
        return False
    if normalized_pid <= 0:
        return False
    if normalized_pid == normalized_own_pid:
        return True
    lookup = application_lookup_fn
    if lookup is None:
        lookup = (
            NSRunningApplication.runningApplicationWithProcessIdentifier_
        )
    try:
        application = lookup(normalized_pid)
        bundle_identifier = (
            None if application is None else application.bundleIdentifier()
        )
    except Exception:
        return False
    return str(bundle_identifier or "") == HEAD_MOUSE_VOICE_BUNDLE_ID


def contextualize_quit_shortcut(
    shortcut: VoiceShortcut,
    frozen_target_pid: Optional[int],
    current_frontmost_pid: Optional[int],
    own_pid: int,
    *,
    internal_pid_fn: Callable[[Optional[int]], bool],
) -> tuple[VoiceShortcut, Optional[int]]:
    """Bind "current program" to the app the user can actually identify.

    The preview is a real, visible program.  When it is frontmost, a request
    for the current program means Head Mouse and uses its dedicated cleanup
    path.  Otherwise the app frozen before speech remains the target.
    """
    if shortcut.kind != VoiceShortcutKind.QUIT_CURRENT_APP:
        return shortcut, frozen_target_pid
    try:
        process_pid = int(own_pid)
        current_pid = int(current_frontmost_pid or 0)
        frozen_pid = int(frozen_target_pid or 0)
    except (TypeError, ValueError, OverflowError):
        return shortcut, None
    if current_pid == process_pid or frozen_pid == process_pid:
        return VoiceShortcut(VoiceShortcutKind.QUIT_HEAD_MOUSE), None
    if frozen_pid > 0 and not internal_pid_fn(frozen_pid):
        return shortcut, frozen_pid
    if current_pid > 0 and not internal_pid_fn(current_pid):
        return shortcut, current_pid
    return shortcut, None


def freeze_requested_frontmost_context(
    requested_pid: Optional[int],
    context: Optional[Any],
) -> tuple[
    Optional[int],
    Optional[tuple[float, float]],
    Optional[tuple[int, int]],
]:
    """Keep an explicit app PID even when cursor fallback finds another app."""
    try:
        frozen_pid = int(requested_pid or 0)
    except (TypeError, ValueError, OverflowError):
        frozen_pid = 0
    if context is None:
        return (
            frozen_pid if frozen_pid > 0 else None,
            None,
            None,
        )
    try:
        context_pid = int(context.identity[0])
        context_identity = tuple(map(int, context.identity))
        context_anchor = tuple(map(float, context.anchor))
    except (
        AttributeError,
        IndexError,
        TypeError,
        ValueError,
        OverflowError,
    ):
        return (
            frozen_pid if frozen_pid > 0 else None,
            None,
            None,
        )
    if len(context_identity) != 2 or len(context_anchor) != 2:
        return (
            frozen_pid if frozen_pid > 0 else None,
            None,
            None,
        )
    if frozen_pid > 0 and context_pid != frozen_pid:
        return frozen_pid, None, None
    return (
        context_pid if context_pid > 0 else None,
        context_anchor,
        context_identity,
    )


def frontmost_pid_below_own_preview(
    native_pid: Optional[int],
    own_pid: int,
    preferred_anchor: tuple[float, float],
    screen_size: tuple[float, float],
    identity_fn: Callable[
        [tuple[float, float]], Optional[tuple[int, int]]
    ],
    context_fn: Callable[..., Any] = frontmost_window_context,
    ignored_owner_pids: Optional[tuple[int, ...]] = None,
) -> Optional[int]:
    """Return the top controllable app behind an internal helper/preview."""
    try:
        current_pid = int(native_pid or 0)
        process_pid = int(own_pid)
    except (TypeError, ValueError, OverflowError):
        return None
    if current_pid <= 0:
        return None
    normalized_ignored_pids: list[int] = []
    for value in (
        ignored_owner_pids
        if ignored_owner_pids is not None
        else (process_pid,)
    ):
        try:
            ignored_pid = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if ignored_pid > 0 and ignored_pid not in normalized_ignored_pids:
            normalized_ignored_pids.append(ignored_pid)
    ignored_pids = tuple(normalized_ignored_pids)
    if current_pid not in ignored_pids:
        return current_pid
    try:
        anchor = tuple(map(float, preferred_anchor))
        width, height = map(float, screen_size)
    except (TypeError, ValueError, OverflowError):
        return current_pid
    if (
        len(anchor) != 2
        or not all(math.isfinite(value) for value in (*anchor, width, height))
        or width <= 0
        or height <= 0
    ):
        return current_pid
    context = context_fn(
        current_pid,
        anchor,
        ignored_owner_pids=ignored_pids,
        screen_bounds=(0.0, 0.0, width, height),
        identity_fn=identity_fn,
    )
    if context is None:
        return current_pid
    try:
        resolved_pid = int(context.identity[0])
    except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
        return current_pid
    return resolved_pid if resolved_pid > 0 else current_pid


def restore_frozen_application_focus(
    target_pid: Optional[int],
    stop_event: SafetyStopEvent,
    *,
    manual_paused_fn: Callable[[], bool],
    actual_frontmost_pid_fn: Callable[
        [], Optional[int]
    ] = frontmost_application_pid,
    application_lookup_fn: Optional[Callable[[int], Any]] = None,
    timeout: float = 1.25,
    retry_interval: float = 0.12,
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """Activate one frozen app and verify that it really owns macOS focus."""
    try:
        expected_pid = int(target_pid or 0)
    except (TypeError, ValueError, OverflowError):
        return False
    if expected_pid <= 0:
        return False

    def gate_is_closed() -> bool:
        try:
            manually_paused = bool(manual_paused_fn())
        except Exception:
            manually_paused = True
        return bool(
            stop_event.is_set()
            or stop_event.external_actions_blocked()
            or manually_paused
        )

    def target_is_actual_frontmost() -> bool:
        try:
            return int(actual_frontmost_pid_fn() or 0) == expected_pid
        except (TypeError, ValueError, OverflowError, RuntimeError):
            return False

    if gate_is_closed():
        return False
    if target_is_actual_frontmost():
        return True
    lookup = application_lookup_fn
    if lookup is None:
        lookup = (
            NSRunningApplication.runningApplicationWithProcessIdentifier_
        )
    try:
        application = lookup(expected_pid)
    except Exception:
        return False
    if application is None or gate_is_closed():
        return False

    def activate_target() -> bool:
        if gate_is_closed():
            return False
        try:
            unhide = getattr(application, "unhide", None)
            if callable(unhide):
                unhide()
        except Exception:
            # Activation itself remains the authoritative operation.  Some
            # applications do not expose a usable unhide selector.
            pass
        result = application.activateWithOptions_(
            NSApplicationActivateIgnoringOtherApps
            | NSApplicationActivateAllWindows
        )
        return result is not False

    try:
        timeout_seconds = max(0.0, float(timeout))
        retry_seconds = min(
            max(0.02, float(retry_interval)),
            max(0.02, timeout_seconds),
        )
        started_at = float(monotonic_fn())
    except (TypeError, ValueError, OverflowError):
        return False
    if not all(
        math.isfinite(value)
        for value in (timeout_seconds, retry_seconds, started_at)
    ):
        return False
    deadline = started_at + timeout_seconds

    # AppKit focus changes are asynchronous.  A single activation followed by
    # the old 250 ms deadline produced false failures on otherwise healthy
    # systems.  Retry the same frozen PID while the safety gate remains open.
    last_activation_at = started_at
    try:
        admitted, activated = run_if_not_stopped(stop_event, activate_target)
    except Exception:
        return False
    if not admitted or gate_is_closed():
        return False

    while not gate_is_closed():
        if target_is_actual_frontmost():
            return True
        try:
            now = float(monotonic_fn())
            if not math.isfinite(now) or now >= deadline:
                break
            if now - last_activation_at >= retry_seconds:
                admitted, activated = run_if_not_stopped(
                    stop_event,
                    activate_target,
                )
                if not admitted or gate_is_closed():
                    return False
                last_activation_at = now
            sleep_fn(min(0.02, max(0.0, deadline - now)))
        except Exception:
            return False
    return bool(not gate_is_closed() and target_is_actual_frontmost())


def restored_application_window_context(
    target_pid: Optional[int],
    preferred_anchor: tuple[float, float],
    screen_size: tuple[float, float],
    identity_fn: Callable[
        [tuple[float, float]], Optional[tuple[int, int]]
    ],
    *,
    current_frontmost_pid_fn: Callable[
        [], Optional[int]
    ] = frontmost_application_pid,
    context_fn: Callable[..., Any] = frontmost_window_context,
    ignored_owner_pids: tuple[int, ...] = (),
) -> Optional[Any]:
    """Return a fresh visible window owned by the restored application.

    Finder and several document applications replace a window while opening
    an item.  Treating the old Quartz window number as permanent caused a
    false failure even after the correct application regained focus.
    """
    try:
        expected_pid = int(target_pid or 0)
        anchor = tuple(map(float, preferred_anchor))
        width, height = map(float, screen_size)
        actual_pid = int(current_frontmost_pid_fn() or 0)
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        expected_pid <= 0
        or actual_pid != expected_pid
        or len(anchor) != 2
        or not all(math.isfinite(value) for value in (*anchor, width, height))
        or width <= 1.0
        or height <= 1.0
    ):
        return None
    try:
        context = context_fn(
            expected_pid,
            anchor,
            ignored_owner_pids=ignored_owner_pids,
            screen_bounds=(0.0, 0.0, width, height),
            identity_fn=identity_fn,
        )
        context_pid = int(context.identity[0])
    except Exception:
        return None
    return context if context_pid == expected_pid else None


def execute_voice_shortcut(
    shortcut: VoiceShortcut,
    expected_frontmost_pid: Optional[int],
    mouse: PyAutoGuiMouse,
    stop_event: SafetyStopEvent,
    frontmost_pid_fn: Callable[[], Optional[int]] = frontmost_application_pid,
    own_pid: Optional[int] = None,
    frontmost_window_close_fn: Callable[
        [int, str], tuple[bool, str]
    ] = perform_frontmost_window_close,
    window_minimize_fn: Callable[
        [int, str], tuple[bool, str]
    ] = perform_application_window_minimize,
) -> tuple[bool, str]:
    """Execute one exact local shortcut after checking the target app twice."""
    label = voice_shortcut_label(shortcut)
    if shortcut.kind == VoiceShortcutKind.QUIT_HEAD_MOUSE:
        stop_event.set()
        return True, label
    if stop_event.is_set() or stop_event.external_actions_blocked():
        return False, "제어 정지"
    try:
        expected_pid = int(expected_frontmost_pid or 0)
    except (TypeError, ValueError, OverflowError):
        expected_pid = 0
    if expected_pid <= 0:
        return False, "대상 앱 확인 실패"

    def target_is_unchanged() -> bool:
        try:
            return int(frontmost_pid_fn() or 0) == expected_pid
        except (TypeError, ValueError, OverflowError):
            return False

    if not target_is_unchanged():
        return False, "대상 앱 변경"
    if shortcut.kind == VoiceShortcutKind.CLOSE_CURRENT_WINDOW:
        if not target_is_unchanged():
            return False, "대상 앱 변경"
        return frontmost_window_close_fn(expected_pid, shortcut.target)
    if shortcut.kind == VoiceShortcutKind.MINIMIZE_WINDOW:
        if not target_is_unchanged():
            return False, "대상 앱 변경"
        return window_minimize_fn(expected_pid, shortcut.target)
    process_pid = os.getpid() if own_pid is None else int(own_pid)
    if (
        shortcut.kind == VoiceShortcutKind.QUIT_CURRENT_APP
        and expected_pid == process_pid
    ):
        # Self-termination must use QUIT_HEAD_MOUSE so cleanup and the spoken
        # confirmation cannot be bypassed by a missing contextual conversion.
        return False, "대상 앱 확인 실패"
    if len(shortcut.keys) < 2:
        return False, "단축키 없음"
    # A parsed shortcut is not evidence that macOS accepted synthesized input.
    # Fail before reporting success when Accessibility input posting is denied.
    post_event_check = getattr(mouse, "post_event_access_allowed", None)
    if not callable(post_event_check) or not post_event_check():
        return False, "손쉬운 사용 입력 합성 권한 없음"
    if not mouse.hotkey(*shortcut.keys, final_check=target_is_unchanged):
        return (
            (False, "대상 앱 변경")
            if not target_is_unchanged()
            else (False, "제어 정지")
        )
    return True, label


VOICE_AGENT_HOTKEYS: dict[str, tuple[str, ...]] = {
    "copy": ("command", "c"),
    "paste": ("command", "v"),
    "undo": ("command", "z"),
    "redo": ("command", "shift", "z"),
    "save": ("command", "s"),
    "select_all": ("command", "a"),
    "find": ("command", "f"),
    "new_tab": ("command", "t"),
    "close_tab": ("command", "w"),
    "refresh": ("command", "r"),
    "back": ("command", "["),
    "forward": ("command", "]"),
    "play_pause": ("space",),
}

VOICE_AGENT_ACTION_LABELS = {
    "copy": "복사",
    "paste": "붙여넣기",
    "undo": "실행 취소",
    "redo": "다시 실행",
    "save": "저장",
    "select_all": "전체 선택",
    "find": "찾기",
    "new_tab": "새 탭",
    "close_tab": "탭 닫기",
    "refresh": "새로고침",
    "back": "뒤로",
    "forward": "앞으로",
    "play_pause": "재생 전환",
}


_VOICE_AGENT_BROWSER_APPS = {
    "chrome": "Google Chrome",
    "safari": "Safari",
}


@dataclass(frozen=True)
class DesktopOpenIntent:
    """One bounded Desktop item request grounded in the real directory."""

    names: tuple[str, ...] = ()
    kind: str = ""
    action: str = "open"
    allow_spoken_name_match: bool = False


@dataclass(frozen=True)
class LocalCompoundStep:
    """One validated step in a narrow two-action local plan."""

    kind: str
    command: str
    desktop_intent: Optional[DesktopOpenIntent] = None
    agent_decision: Optional[VoiceAgentDecision] = None


@dataclass(frozen=True)
class LocalCompoundPlan:
    """At most two low-risk steps; the final step is target-independent."""

    steps: tuple[LocalCompoundStep, ...]

    @property
    def requires_screen_action(self) -> bool:
        return any(step.kind == "screen" for step in self.steps)


@dataclass(frozen=True)
class PendingCompoundFollowup:
    """Follow-up bound to the current request in one prompt-aware flow."""

    request_id: int
    decision: VoiceAgentDecision
    source: str

    def rebind(self, request_id: int) -> "PendingCompoundFollowup":
        return PendingCompoundFollowup(
            int(request_id),
            self.decision,
            self.source,
        )


def bind_compound_followup_submission(
    pending: Optional[PendingCompoundFollowup],
    request_id: Optional[int],
    *,
    followup_decision: Optional[VoiceAgentDecision] = None,
    source: str = "voice",
    prompt_reply: bool = False,
) -> Optional[PendingCompoundFollowup]:
    """Bind a new flow or advance an existing flow to a prompt reply ID."""

    if request_id is None:
        return pending
    if followup_decision is not None:
        return PendingCompoundFollowup(
            int(request_id),
            followup_decision,
            str(source),
        )
    if pending is not None and prompt_reply:
        return pending.rebind(int(request_id))
    return pending


def consume_compound_followup_result(
    pending: Optional[PendingCompoundFollowup],
    request_id: int,
    first_step_executed: bool,
) -> tuple[
    Optional[PendingCompoundFollowup],
    Optional[PendingCompoundFollowup],
]:
    """Consume only the terminal result for this flow's current request."""

    if pending is None or pending.request_id != int(request_id):
        return pending, None
    return None, pending if first_step_executed else None


def discard_inactive_compound_followup(
    pending: Optional[PendingCompoundFollowup],
    *,
    screen_busy: bool,
    prompt_pending: bool,
) -> Optional[PendingCompoundFollowup]:
    """Drop a flow cancelled or expired without producing a terminal result."""

    if pending is not None and not screen_busy and not prompt_pending:
        return None
    return pending


_DESKTOP_LOCATION_PATTERN = r"(?:바탕\s*화면|데스크톱|데스크탑)"
_DESKTOP_OPEN_TAIL = (
    r"(?:열어|켜)"
    r"(?:\s*(?:줘|주세요|줘요|줄래|줄래요|주실래요))?"
)
_DESKTOP_REVEAL_TAIL = (
    r"(?:검색해|검색|찾아)"
    r"(?:\s*(?:줘|주세요|줘요|줄래|줄래요|주실래요))?"
)
_DESKTOP_ITEM_TAIL = (
    rf"(?P<action>{_DESKTOP_OPEN_TAIL}|{_DESKTOP_REVEAL_TAIL})"
)
_SPOKEN_FOLDER_ROLE_PATTERN = r"(?:폴더|풀더|폴도|풀도)"
_ENGLISH_DESKTOP_LOCATION = r"(?:(?:the|my)\s+)?desktop"
_ENGLISH_REQUEST_PREFIX = (
    r"(?:(?:please|can\s+you|could\s+you|would\s+you)\s+)?"
)
_ENGLISH_REQUEST_SUFFIX = r"(?:\s+please)?"


def _desktop_action_from_tail(value: str) -> str:
    compact = re.sub(r"\s+", "", str(value or ""))
    return "reveal" if compact.startswith(("검색", "찾아")) else "open"


def _desktop_item_names(name: str, spoken_kind: str) -> tuple[str, ...]:
    clean_name = re.sub(r"\s+", " ", str(name or "")).strip()
    kind_label = (
        "폴더"
        if re.fullmatch(
            _SPOKEN_FOLDER_ROLE_PATTERN,
            spoken_kind,
            flags=re.IGNORECASE,
        )
        else str(spoken_kind or "")
    )
    return tuple(
        dict.fromkeys(
            (
                clean_name,
                f"{clean_name} {kind_label}".strip(),
                f"{clean_name}{kind_label}".strip(),
            )
        )
    )


def _english_desktop_item_intent(
    name: str,
    kind: str,
    action: str,
) -> Optional[DesktopOpenIntent]:
    clean_name = re.sub(r"\s+", " ", str(name or "")).strip()
    clean_name = re.sub(r"^(?:the|a|an)\s+", "", clean_name, flags=re.I)
    if not clean_name:
        return None
    normalized_kind = str(kind or "").casefold()
    normalized_action = str(action or "").casefold()
    intent_action = (
        "reveal"
        if normalized_action in {"find", "locate", "reveal", "show"}
        else "open"
    )
    if normalized_kind == "folder":
        return DesktopOpenIntent(
            tuple(
                dict.fromkeys(
                    (clean_name, f"{clean_name} folder")
                )
            ),
            "folder",
            intent_action,
            True,
        )
    if re.search(r"\.[^\s./\\:]{1,16}$", clean_name):
        return DesktopOpenIntent(
            (clean_name,),
            "file",
            intent_action,
            False,
        )
    # Spoken "file/document/photo/image" often omits the extension.  The
    # existing grounded item resolver admits only one exact stem match.
    return DesktopOpenIntent(
        (clean_name,),
        "item",
        intent_action,
        True,
    )


def _parse_english_desktop_open_intent(
    normalized: str,
) -> Optional[DesktopOpenIntent]:
    """Parse one whole English Desktop command into the grounded resolver."""

    root = re.fullmatch(
        _ENGLISH_REQUEST_PREFIX
        + rf"(?:open|show\s+me)\s+{_ENGLISH_DESKTOP_LOCATION}"
        + _ENGLISH_REQUEST_SUFFIX,
        normalized,
        flags=re.IGNORECASE,
    )
    if root is not None:
        return DesktopOpenIntent()

    action_first = re.fullmatch(
        _ENGLISH_REQUEST_PREFIX
        + r"(?P<action>open|launch|find|locate|reveal|show)\s+"
        + r"(?P<article>the\s+|a\s+|an\s+)?"
        + r"(?P<name>[^\r\n/\\:]{1,160}?)"
        + r"(?:\s+(?P<kind>folder|file|document|photo|image))?\s+"
        + rf"(?:from|on|in)\s+{_ENGLISH_DESKTOP_LOCATION}"
        + _ENGLISH_REQUEST_SUFFIX,
        normalized,
        flags=re.IGNORECASE,
    )
    if action_first is not None:
        return _english_desktop_item_intent(
            action_first.group("name"),
            action_first.group("kind") or "",
            action_first.group("action"),
        )

    location_first = re.fullmatch(
        _ENGLISH_REQUEST_PREFIX
        + rf"(?:from|on|in)\s+{_ENGLISH_DESKTOP_LOCATION}\s*,?\s*"
        + r"(?P<action>open|launch|find|locate|reveal|show)\s+"
        + r"(?P<article>the\s+|a\s+|an\s+)?"
        + r"(?P<name>[^\r\n/\\:]{1,160}?)"
        + r"(?:\s+(?P<kind>folder|file|document|photo|image))?"
        + _ENGLISH_REQUEST_SUFFIX,
        normalized,
        flags=re.IGNORECASE,
    )
    if location_first is None:
        return None
    return _english_desktop_item_intent(
        location_first.group("name"),
        location_first.group("kind") or "",
        location_first.group("action"),
    )


def parse_desktop_open_intent(text: str) -> Optional[DesktopOpenIntent]:
    """Parse an explicit Desktop-root or Desktop-child open/find command."""
    if command_has_multiple_actions(text):
        return None
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = re.sub(r"[\x00-\x1f\x7f]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip(
        " \t\r\n.!?…,:;\"'“”‘’"
    )
    if not normalized or len(normalized) > 220:
        return None
    english = _parse_english_desktop_open_intent(normalized)
    if english is not None:
        return english

    if re.fullmatch(
        rf"{_DESKTOP_LOCATION_PATTERN}(?:\s*폴더)?(?:을|를)?\s*"
        rf"{_DESKTOP_OPEN_TAIL}",
        normalized,
        flags=re.IGNORECASE,
    ):
        return DesktopOpenIntent()

    typed_item = re.fullmatch(
        rf"{_DESKTOP_LOCATION_PATTERN}(?:에서|에)\s*"
        rf"(?:(?:있는|보이는)\s*)?"
        rf"(?P<name>[^\r\n/\\:]{{1,160}}?)\s*"
        rf"(?P<kind>{_SPOKEN_FOLDER_ROLE_PATTERN}|파일|문서|사진|이미지)"
        rf"(?:을|를)?\s*{_DESKTOP_ITEM_TAIL}",
        normalized,
        flags=re.IGNORECASE,
    )
    if typed_item is not None:
        name = re.sub(r"\s+", " ", typed_item.group("name")).strip()
        kind = typed_item.group("kind")
        if not name:
            return None
        return DesktopOpenIntent(
            _desktop_item_names(name, kind),
            (
                "folder"
                if re.fullmatch(
                    _SPOKEN_FOLDER_ROLE_PATTERN,
                    kind,
                    flags=re.IGNORECASE,
                )
                else "item"
                if kind == "파일"
                else "file"
            ),
            _desktop_action_from_tail(typed_item.group("action")),
            True,
        )

    direct_item = re.fullmatch(
        rf"{_DESKTOP_LOCATION_PATTERN}(?:에서|에)\s*"
        rf"(?:(?:있는|보이는)\s*)?"
        rf"(?P<name>[^\r\n/\\:]{{1,180}}?\.[^\s./\\:]{{1,16}})"
        rf"(?:을|를)?\s*{_DESKTOP_ITEM_TAIL}",
        normalized,
        flags=re.IGNORECASE,
    )
    if direct_item is None:
        return None
    return DesktopOpenIntent(
        (direct_item.group("name").strip(),),
        "file",
        _desktop_action_from_tail(direct_item.group("action")),
        False,
    )


def parse_unscoped_desktop_folder_intent(
    text: str,
) -> Optional[DesktopOpenIntent]:
    """Parse a named folder request that may fall back to the Desktop.

    This parser alone never authorizes an action.  The caller admits it only
    when the real Desktop contains one unambiguous spoken-name match.
    """
    if command_has_multiple_actions(text):
        return None
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = re.sub(r"[\x00-\x1f\x7f]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip(
        " \t\r\n.!?…,:;\"'“”‘’"
    )
    if not normalized or len(normalized) > 220:
        return None
    match = re.fullmatch(
        rf"(?P<name>[^\r\n/\\:]{{1,160}}?)\s*"
        rf"(?P<kind>{_SPOKEN_FOLDER_ROLE_PATTERN})(?:을|를)?\s*"
        rf"{_DESKTOP_ITEM_TAIL}",
        normalized,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    name = re.sub(r"\s+", " ", match.group("name")).strip()
    if (
        not name
        or _desktop_name_key(name)
        in {
            "이",
            "저",
            "그",
            "현재",
            "지금",
            "선택한",
            "보이는",
        }
    ):
        return None
    return DesktopOpenIntent(
        _desktop_item_names(name, match.group("kind")),
        "folder",
        _desktop_action_from_tail(match.group("action")),
        True,
    )


def _desktop_name_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"[^0-9a-z가-힣]+", "", normalized)


def _desktop_spoken_name_score(requested: str, candidate: str) -> float:
    requested_key = _desktop_name_key(requested)
    candidate_key = _desktop_name_key(candidate)
    if not requested_key or not candidate_key:
        return 0.0
    if requested_key == candidate_key:
        return 1.0
    # A longer visible name beginning with the exact request is usually a
    # different item ("무제 폴더 백업"), not speech-recognition noise.
    if requested_key in candidate_key or candidate_key in requested_key:
        return 0.0
    requested_jamo = unicodedata.normalize("NFD", requested_key)
    candidate_jamo = unicodedata.normalize("NFD", candidate_key)
    return float(
        difflib.SequenceMatcher(
            None,
            requested_jamo,
            candidate_jamo,
            autojunk=False,
        ).ratio()
    )


def _desktop_child_matches_kind(child: Path, kind: str) -> bool:
    try:
        if kind == "folder":
            return bool(child.is_dir())
        if kind == "file":
            return bool(child.is_file())
        if kind == "item":
            return bool(child.is_dir() or child.is_file())
    except OSError:
        return False
    return False


def resolve_desktop_open_target(
    intent: DesktopOpenIntent,
    *,
    desktop_dir: Optional[Path] = None,
) -> tuple[Optional[Path], str]:
    """Resolve exactly one real Desktop child, with bounded speech repair."""
    root = Path.home() / "Desktop" if desktop_dir is None else Path(desktop_dir)
    if not intent.names:
        return (root, "") if root.is_dir() else (None, "바탕화면 폴더 없음")
    requested = {_desktop_name_key(name) for name in intent.names}
    requested.discard("")
    if not requested:
        return None, "바탕화면 항목 이름 없음"
    try:
        children = tuple(root.iterdir())
    except OSError:
        return None, "바탕화면 읽기 실패"
    matches: list[Path] = []
    for child in children:
        if _desktop_name_key(child.name) not in requested:
            continue
        if not _desktop_child_matches_kind(child, intent.kind):
            continue
        matches.append(child)
    if len(matches) == 1:
        return matches[0], ""
    if len(matches) > 1:
        return None, "바탕화면 항목 이름 중복"
    if not intent.allow_spoken_name_match:
        return None, "바탕화면 항목 없음"

    if intent.kind == "item":
        # Spoken "파일" can mean a generic desktop item. Prefer a real file
        # whose stem exactly matches the dictated base. Only when no such file
        # exists may one folder with the exact base replace the spoken role.
        # Do not combine that role repair with fuzzy name repair.
        base_key = _desktop_name_key(intent.names[0])
        exact_files: list[Path] = []
        exact_folders: list[Path] = []
        for child in children:
            if child.name.startswith("."):
                continue
            try:
                if child.is_file():
                    if _desktop_name_key(child.stem) == base_key:
                        exact_files.append(child)
                    continue
                if (
                    not child.is_dir()
                    or child.suffix.casefold() == ".app"
                ):
                    continue
            except OSError:
                continue
            candidate_base = re.sub(
                r"\s*(?:폴더|파일)\s*$",
                "",
                unicodedata.normalize("NFKC", child.name),
                flags=re.IGNORECASE,
            )
            if _desktop_name_key(candidate_base) == base_key:
                exact_folders.append(child)
        if len(exact_files) == 1:
            return exact_files[0], ""
        if len(exact_files) > 1:
            return None, "바탕화면 항목 이름 중복"
        if len(exact_folders) == 1:
            return exact_folders[0], ""
        if len(exact_folders) > 1:
            return None, "바탕화면 항목 이름 중복"
        return None, "바탕화면 항목 없음"

    scored: list[tuple[float, Path]] = []
    for child in children:
        if child.name.startswith("."):
            continue
        if not _desktop_child_matches_kind(child, intent.kind):
            continue
        if intent.kind == "folder" and child.suffix.casefold() == ".app":
            continue
        spoken_names = intent.names
        candidate_name = child.name
        if intent.kind == "folder":
            # "폴더" is often a spoken role rather than part of the Finder
            # label. Compare only the dictated base name to a label with one
            # terminal role removed. This keeps "무제 폴더 백업" distinct.
            spoken_names = intent.names[:1]
            candidate_name = re.sub(
                r"\s*폴더\s*$",
                "",
                unicodedata.normalize("NFKC", child.name),
                flags=re.IGNORECASE,
            )
        score = max(
            (
                _desktop_spoken_name_score(name, candidate_name)
                for name in spoken_names
            ),
            default=0.0,
        )
        if score > 0:
            scored.append((score, child))
    scored.sort(key=lambda item: (-item[0], _desktop_name_key(item[1].name)))
    if not scored:
        return None, "바탕화면 항목 없음"
    best_score, best = scored[0]
    next_score = scored[1][0] if len(scored) > 1 else 0.0
    high_confidence = best_score >= 0.82 and best_score - next_score >= 0.08
    folder_with_clear_margin = bool(
        intent.kind == "folder"
        and best_score >= 0.58
        and best_score - next_score >= 0.18
    )
    if not (high_confidence or folder_with_clear_margin):
        return None, "바탕화면 항목 이름 불명확"
    return best, ""


def resolve_desktop_command_intent(
    text: str,
    *,
    desktop_dir: Optional[Path] = None,
) -> Optional[DesktopOpenIntent]:
    """Prefer explicit Desktop commands; admit unscoped folders only if unique."""
    explicit = parse_desktop_open_intent(text)
    if explicit is not None:
        return explicit
    fallback = parse_unscoped_desktop_folder_intent(text)
    if fallback is None:
        return None
    target, _error = resolve_desktop_open_target(
        fallback,
        desktop_dir=desktop_dir,
    )
    return fallback if target is not None else None


_COMPOUND_TARGET_INDEPENDENT_TOOLS = frozenset(
    {
        VoiceAgentTool.ACTIVATE_APP,
        VoiceAgentTool.WEB_SEARCH,
        VoiceAgentTool.OPEN_URL,
    }
)


def _parse_local_compound_step(
    command: str,
    *,
    desktop_dir: Optional[Path] = None,
    allow_screen: bool,
) -> Optional[LocalCompoundStep]:
    desktop_intent = resolve_desktop_command_intent(
        command,
        desktop_dir=desktop_dir,
    )
    if desktop_intent is not None:
        return LocalCompoundStep(
            "desktop",
            command,
            desktop_intent=desktop_intent,
        )
    decision = parse_deterministic_voice_agent_decision(command)
    if (
        decision is not None
        and decision.tool in _COMPOUND_TARGET_INDEPENDENT_TOOLS
    ):
        return LocalCompoundStep(
            "agent",
            command,
            agent_decision=decision,
        )
    if allow_screen and parse_allowlisted_low_risk_intent(command) is not None:
        return LocalCompoundStep("screen", command)
    return None


def parse_local_compound_plan(
    text: str,
    *,
    desktop_dir: Optional[Path] = None,
) -> Optional[LocalCompoundPlan]:
    """Parse the common ``open … then search`` flow without an LLM.

    Only two steps are admitted. The final step must be an app activation,
    URL open, or web search, so a verified first screen/file activation can
    finish without guessing coordinates on the changed screen. More complex
    flows remain assigned to the iterative computer agent.
    """

    if parse_deterministic_voice_agent_decision(text) is not None:
        # Browser-open + search commands are already collapsed into one URL.
        return None
    clauses = split_compound_voice_command(text)
    if len(clauses) != 2:
        return None
    first = _parse_local_compound_step(
        clauses[0],
        desktop_dir=desktop_dir,
        allow_screen=True,
    )
    final = _parse_local_compound_step(
        clauses[1],
        desktop_dir=desktop_dir,
        allow_screen=False,
    )
    if (
        first is None
        or final is None
        or final.kind != "agent"
        or final.agent_decision is None
    ):
        return None
    return LocalCompoundPlan((first, final))


def perform_desktop_open(
    intent: DesktopOpenIntent,
    *,
    desktop_dir: Optional[Path] = None,
    runner: Callable[..., Any] = subprocess.Popen,
) -> tuple[bool, str]:
    """Open or reveal one grounded Desktop path without invoking a shell."""
    target, error = resolve_desktop_open_target(
        intent,
        desktop_dir=desktop_dir,
    )
    if target is None:
        return False, error
    if intent.action not in {"open", "reveal"}:
        return False, "바탕화면 동작 없음"
    command = ["/usr/bin/open"]
    if intent.action == "reveal":
        command.append("-R")
    command.append(str(target))
    try:
        process = runner(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            return_code = int(
                process.wait(timeout=_VOICE_AGENT_OPEN_PROBE_SECONDS)
            )
        except subprocess.TimeoutExpired:
            threading.Thread(
                target=_reap_voice_agent_open_process,
                args=(process,),
                name="head-mouse-desktop-open-reaper",
                daemon=True,
            ).start()
            return_code = 0
    except (OSError, subprocess.SubprocessError, TypeError, ValueError):
        return False, "바탕화면 항목 열기 실패"
    if return_code != 0:
        return False, "바탕화면 항목 열기 실패"
    if intent.action == "reveal":
        return True, "바탕화면 항목 표시"
    return True, "바탕화면 열기" if not intent.names else "바탕화면 항목 열기"


# `/usr/bin/open` normally acknowledges a LaunchServices request in a few
# milliseconds.  Probe only long enough to catch an immediate non-zero exit;
# waiting for its full completion on the camera/UI thread makes the preview
# unresponsive when LaunchServices stalls.
_VOICE_AGENT_OPEN_PROBE_SECONDS = 0.15


_UNSAFE_BIDI_CODEPOINTS = frozenset(
    {
        0x061C,
        0x200E,
        0x200F,
        *range(0x202A, 0x202F),
        *range(0x2066, 0x206A),
    }
)


def _has_unsafe_invisible_text(value: str) -> bool:
    for character in value:
        codepoint = ord(character)
        if (
            codepoint < 32
            or 127 <= codepoint <= 159
            or codepoint in _UNSAFE_BIDI_CODEPOINTS
            or unicodedata.category(character) == "Cf"
        ):
            return True
    return False


def voice_agent_web_search_url(
    query: str,
    search_engine: str = "google",
) -> str:
    """Build one encoded URL for an allow-listed search provider."""
    try:
        return build_web_search_url(query, search_engine)
    except ValueError as exc:
        raise ValueError("검색어 오류") from exc


def _validated_voice_agent_url(url: str) -> str:
    value = str(url or "").strip()
    if (
        not value
        or len(value) > 2048
        or any(character.isspace() for character in value)
        or _has_unsafe_invisible_text(value)
        or "\\" in value
    ):
        raise ValueError("웹 주소 오류")
    try:
        parts = urlsplit(value)
        parts.port
    except ValueError as exc:
        raise ValueError("웹 주소 오류") from exc
    if (
        parts.scheme.casefold() not in {"http", "https"}
        or not parts.netloc
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
    ):
        raise ValueError("웹 주소 오류")
    hostname = str(parts.hostname)
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        try:
            ascii_hostname = hostname.encode("idna").decode("ascii")
        except (UnicodeError, ValueError) as exc:
            raise ValueError("웹 주소 오류") from exc
        labels = ascii_hostname.rstrip(".").split(".")
        if (
            not labels
            or ascii_hostname == "."
            or any(
                not re.fullmatch(
                    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?",
                    label,
                )
                for label in labels
            )
        ):
            raise ValueError("웹 주소 오류")
    return value


def _reap_voice_agent_open_process(process: Any) -> None:
    """Reap a still-running `open` helper without holding the preview loop."""
    try:
        process.wait()
    except (OSError, subprocess.SubprocessError, TypeError, ValueError):
        pass


def perform_voice_agent_web_open(
    url: str,
    browser: str = "default",
    *,
    runner: Callable[..., Any] = subprocess.Popen,
) -> tuple[bool, str]:
    """Ask LaunchServices to open one HTTP(S) URL, without shell execution."""
    try:
        validated_url = _validated_voice_agent_url(url)
    except ValueError as exc:
        return False, str(exc)
    selected_browser = str(browser or "default").strip().casefold()
    if selected_browser not in {"default", "chrome", "safari"}:
        return False, "브라우저 오류"
    command = ["/usr/bin/open"]
    app_name = _VOICE_AGENT_BROWSER_APPS.get(selected_browser)
    if app_name is not None:
        command.extend(("-a", app_name))
    command.append(validated_url)
    try:
        process = runner(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            return_code = int(
                process.wait(timeout=_VOICE_AGENT_OPEN_PROBE_SECONDS)
            )
        except subprocess.TimeoutExpired:
            # LaunchServices accepted the request but its helper has not
            # returned yet.  Reap it asynchronously and let the UI continue.
            threading.Thread(
                target=_reap_voice_agent_open_process,
                args=(process,),
                name="head-mouse-web-open-reaper",
                daemon=True,
            ).start()
            return_code = 0
    except (
        OSError,
        subprocess.SubprocessError,
        TypeError,
        ValueError,
    ):
        return False, "브라우저 실행 실패"
    if return_code != 0:
        return False, "브라우저 실행 실패"
    return True, "검색 열기" if "/search?" in validated_url else "웹 주소 열기"


def execute_voice_agent_decision(
    decision: VoiceAgentDecision,
    expected_frontmost_pid: Optional[int],
    mouse: PyAutoGuiMouse,
    stop_event: SafetyStopEvent,
    *,
    frontmost_pid_fn: Callable[[], Optional[int]] = frontmost_application_pid,
    application_activate_fn: Callable[[str], tuple[bool, str]] = (
        perform_application_activate
    ),
    web_open_fn: Callable[[str, str], tuple[bool, str]] = (
        perform_voice_agent_web_open
    ),
    preferred_search_engine: str = "google",
) -> tuple[bool, str]:
    """Map one validated local-agent tool to one real, bounded OS action."""
    if stop_event.is_set() or stop_event.external_actions_blocked():
        return False, "제어 정지"
    if decision.tool == VoiceAgentTool.ACTIVATE_APP:
        admitted, outcome = run_if_not_stopped(
            stop_event,
            lambda: application_activate_fn(decision.target),
        )
        if not admitted or outcome is None:
            return False, "제어 정지"
        executed, detail = outcome
        if stop_event.is_set() or stop_event.external_actions_blocked():
            return False, "제어 정지"
        return bool(executed), str(detail)
    if decision.tool in {
        VoiceAgentTool.WEB_SEARCH,
        VoiceAgentTool.OPEN_URL,
    }:
        try:
            target_url = (
                voice_agent_web_search_url(
                    decision.query,
                    str(
                        decision.search_engine
                        or preferred_search_engine
                        or "google"
                    ),
                )
                if decision.tool == VoiceAgentTool.WEB_SEARCH
                else _validated_voice_agent_url(decision.url)
            )
        except ValueError as exc:
            return False, str(exc)
        admitted, outcome = run_if_not_stopped(
            stop_event,
            lambda: web_open_fn(
                target_url,
                str(decision.browser or "default"),
            ),
        )
        if not admitted or outcome is None:
            return False, "제어 정지"
        executed, detail = outcome
        if stop_event.is_set() or stop_event.external_actions_blocked():
            return False, "제어 정지"
        if decision.tool == VoiceAgentTool.WEB_SEARCH and executed:
            detail = "검색 열기"
        return bool(executed), str(detail)
    if decision.tool not in {VoiceAgentTool.SCROLL, VoiceAgentTool.HOTKEY}:
        return False, "실행 가능한 로컬 동작 없음"
    try:
        expected_pid = int(expected_frontmost_pid or 0)
    except (TypeError, ValueError, OverflowError):
        expected_pid = 0
    if expected_pid <= 0:
        return False, "대상 앱 확인 실패"

    def target_is_unchanged() -> bool:
        try:
            return int(frontmost_pid_fn() or 0) == expected_pid
        except (TypeError, ValueError, OverflowError):
            return False

    if not target_is_unchanged():
        return False, "대상 앱 변경"
    post_event_check = getattr(mouse, "post_event_access_allowed", None)
    if not callable(post_event_check) or not post_event_check():
        return False, "손쉬운 사용 입력 합성 권한 없음"
    if decision.tool == VoiceAgentTool.SCROLL:
        ticks = max(1, min(3, int(decision.amount))) * 6
        if decision.direction == "down":
            ticks = -ticks
        elif decision.direction != "up":
            return False, "스크롤 방향 오류"
        if not target_is_unchanged():
            return False, "대상 앱 변경"
        if not mouse.scroll(ticks):
            return False, (
                "대상 앱 변경" if not target_is_unchanged() else "제어 정지"
            )
        return True, "위로 스크롤" if ticks > 0 else "아래로 스크롤"

    keys = VOICE_AGENT_HOTKEYS.get(decision.shortcut)
    if keys is None:
        return False, "지원하지 않는 단축키"
    if len(keys) == 1:
        executed = mouse.press_key(keys[0], final_check=target_is_unchanged)
    else:
        executed = mouse.hotkey(*keys, final_check=target_is_unchanged)
    if not executed:
        return False, (
            "대상 앱 변경" if not target_is_unchanged() else "제어 정지"
        )
    return True, VOICE_AGENT_ACTION_LABELS[decision.shortcut]


@dataclass
class ConsequentialShortcutConfirmation:
    """Two-step confirmation for app or Head Mouse termination."""

    timeout: float = 5.0
    shortcut: Optional[VoiceShortcut] = None
    target_pid: Optional[int] = None
    expires_at: Optional[float] = None
    response_window_started: bool = False

    @staticmethod
    def _control_word(text: str) -> str:
        compact = str(text or "").casefold()
        for character in " \t\r\n.!?…,:;\"'“”‘’":
            compact = compact.replace(character, "")
        followup = re.sub(
            r"(?:해주세요|하세요|해줘|주세요|줘|해|요)$", "", compact
        )
        if followup in {
            "확인", "네", "예", "응", "진행", "실행",
            "confirm", "yes", "ok",
        }:
            return "confirm"
        if followup in {
            "취소", "아니", "그만", "중단", "멈춰",
            "cancel", "no", "stop",
        }:
            return "cancel"
        return "other"

    def cancel(self) -> None:
        self.shortcut = None
        self.target_pid = None
        self.expires_at = None
        self.response_window_started = False

    def pending(self, now: float) -> bool:
        if self.shortcut is None or self.expires_at is None:
            return False
        return bool(math.isfinite(now) and now < self.expires_at)

    def expire(self, now: float) -> bool:
        """Clear one elapsed offer explicitly; status reads never mutate it."""
        if self.shortcut is None or self.expires_at is None:
            return False
        if math.isfinite(now) and now < self.expires_at:
            return False
        self.cancel()
        return True

    def begin_response_window(self, now: float) -> bool:
        """Start the full reply window once the follow-up microphone is ready."""
        if (
            self.shortcut is None
            or self.expires_at is None
            or self.response_window_started
            or not math.isfinite(now)
        ):
            return False
        self.expires_at = float(now) + max(
            3.0, min(float(self.timeout), 20.0)
        )
        self.response_window_started = True
        return True

    def offer(
        self,
        shortcut: VoiceShortcut,
        target_pid: Optional[int],
        now: float,
        *,
        own_pid: Optional[int] = None,
    ) -> bool:
        if (
            shortcut.kind
            not in {
                VoiceShortcutKind.QUIT_CURRENT_APP,
                VoiceShortcutKind.QUIT_HEAD_MOUSE,
            }
            or not math.isfinite(now)
        ):
            return False
        if (
            shortcut.kind == VoiceShortcutKind.QUIT_CURRENT_APP
            and (
                int(target_pid or 0) <= 0
                or (
                    own_pid is not None
                    and int(target_pid or 0) == int(own_pid)
                )
            )
        ):
            return False
        self.shortcut = shortcut
        self.target_pid = (
            int(target_pid)
            if shortcut.kind == VoiceShortcutKind.QUIT_CURRENT_APP
            else None
        )
        self.expires_at = float(now) + max(
            3.0, min(float(self.timeout), 20.0)
        )
        self.response_window_started = False
        return True

    def handle(
        self,
        text: str,
        current_frontmost_pid: Optional[int],
        now: float,
    ) -> tuple[str, Optional[VoiceShortcut], Optional[int]]:
        if not self.pending(now):
            self.cancel()
            return "expired", None, None
        control = self._control_word(text)
        if control != "confirm":
            self.cancel()
            return ("cancelled" if control == "cancel" else "different"), None, None
        if (
            self.shortcut is None
            or (
                self.shortcut.kind == VoiceShortcutKind.QUIT_CURRENT_APP
                and int(current_frontmost_pid or 0)
                != int(self.target_pid or 0)
            )
        ):
            self.cancel()
            return "target_changed", None, None
        shortcut, target_pid = self.shortcut, self.target_pid
        self.cancel()
        return "ready", shortcut, target_pid


def confirmation_frontmost_pid(
    shortcut: VoiceShortcut,
    target_pid: Optional[int],
    current_frontmost_pid: Optional[int],
    *,
    current_is_internal_fn: Callable[[Optional[int]], bool],
    restore_target_fn: Callable[[int], bool],
) -> Optional[int]:
    """Resolve only internal focus theft; preserve real app switches."""
    if shortcut.kind != VoiceShortcutKind.QUIT_CURRENT_APP:
        return current_frontmost_pid
    try:
        expected_pid = int(target_pid or 0)
        current_pid = int(current_frontmost_pid or 0)
    except (TypeError, ValueError, OverflowError):
        return current_frontmost_pid
    if expected_pid <= 0 or current_pid == expected_pid:
        return current_frontmost_pid
    if not current_is_internal_fn(current_frontmost_pid):
        return current_frontmost_pid
    try:
        restored = bool(restore_target_fn(expected_pid))
    except Exception:
        restored = False
    return expected_pid if restored else current_frontmost_pid


def execute_contextual_quit_shortcut(
    shortcut: VoiceShortcut,
    frozen_target_pid: Optional[int],
    command_frontmost_pid: Optional[int],
    current_frontmost_pid: Optional[int],
    mouse: PyAutoGuiMouse,
    stop_event: SafetyStopEvent,
    *,
    own_pid: Optional[int] = None,
    internal_pid_fn: Callable[[Optional[int]], bool],
    restore_target_fn: Callable[[int], bool],
    frontmost_pid_fn: Callable[[], Optional[int]] = frontmost_application_pid,
) -> tuple[bool, str]:
    """Execute one explicit quit utterance without a second spoken turn."""
    process_pid = os.getpid() if own_pid is None else int(own_pid)
    resolved, target_pid = contextualize_quit_shortcut(
        shortcut,
        frozen_target_pid,
        command_frontmost_pid,
        process_pid,
        internal_pid_fn=internal_pid_fn,
    )
    if resolved.kind == VoiceShortcutKind.QUIT_HEAD_MOUSE:
        return execute_voice_shortcut(
            resolved,
            None,
            mouse,
            stop_event,
            own_pid=process_pid,
        )
    if resolved.kind != VoiceShortcutKind.QUIT_CURRENT_APP:
        return False, "종료 명령 아님"
    checked_frontmost_pid = confirmation_frontmost_pid(
        resolved,
        target_pid,
        current_frontmost_pid,
        current_is_internal_fn=internal_pid_fn,
        restore_target_fn=restore_target_fn,
    )
    if int(checked_frontmost_pid or 0) != int(target_pid or 0):
        return False, (
            "대상 앱 확인 실패"
            if int(target_pid or 0) <= 0
            else "대상 앱 변경"
        )
    return execute_voice_shortcut(
        resolved,
        target_pid,
        mouse,
        stop_event,
        frontmost_pid_fn=frontmost_pid_fn,
        own_pid=process_pid,
    )


def shortcut_followup_expired(
    confirmation: ConsequentialShortcutConfirmation,
    voice: Any,
    now: float,
) -> bool:
    """Never delete a completed reply before the voice result is polled."""
    if bool(getattr(voice, "listening", False)):
        if bool(getattr(voice, "command_ready", False)):
            confirmation.begin_response_window(now)
        return False
    return confirmation.expire(now)


def frozen_command_context_is_in_use(
    shortcut_confirmation: ConsequentialShortcutConfirmation,
    screen_assistant: Optional[Any],
    now: float,
) -> bool:
    """Keep the frozen target until every pending follow-up has finished."""
    if shortcut_confirmation.pending(now):
        return True
    return bool(
        screen_assistant is not None
        and (
            bool(getattr(screen_assistant, "busy", False))
            or bool(getattr(screen_assistant, "prompt_pending", False))
        )
    )


class LaunchServicesVoiceProcess:
    """Popen-compatible handle for one app launched through LaunchServices."""

    LAUNCH_GRACE_SECONDS = 2.0
    CANCEL_PID_HANDSHAKE_SECONDS = 1.5

    def __init__(
        self,
        launcher: subprocess.Popen[str],
        pid_path: Path,
        output_path: Optional[Path] = None,
        ready_path: Optional[Path] = None,
    ) -> None:
        self.launcher = launcher
        self.pid_path = pid_path
        self.output_path = output_path
        self.ready_path = ready_path
        self.created_at = time.monotonic()
        self.helper_pid: Optional[int] = None
        self.synthetic_returncode: Optional[int] = None

    @property
    def returncode(self) -> Optional[int]:
        launcher_returncode = self.launcher.returncode
        return (
            launcher_returncode
            if launcher_returncode is not None
            else self.synthetic_returncode
        )

    @property
    def output_ready(self) -> bool:
        try:
            return bool(self.output_path is not None and self.output_path.is_file())
        except OSError:
            return False

    @property
    def microphone_ready(self) -> bool:
        try:
            return bool(self.ready_path is not None and self.ready_path.is_file())
        except OSError:
            return False

    def poll(self) -> Optional[int]:
        # The result is written atomically at the end of the helper.  It is a
        # stronger completion signal than `/usr/bin/open -W`, which can exit
        # early on macOS even while the launched app is still running.
        if self.output_ready:
            self.synthetic_returncode = 0
            return 0

        helper_pid = self._helper_pid()
        if helper_pid is not None:
            try:
                os.kill(helper_pid, 0)
                return None
            except PermissionError:
                return None
            except ProcessLookupError:
                launcher_returncode = self.launcher.poll()
                self.synthetic_returncode = (
                    launcher_returncode
                    if launcher_returncode is not None
                    else 0
                )
                return self.synthetic_returncode
            except OSError:
                # An indeterminate PID check must not declare completion while
                # the LaunchServices waiter is still alive.
                if self.launcher.poll() is None:
                    return None

        launcher_returncode = self.launcher.poll()
        if launcher_returncode is None:
            return None
        if time.monotonic() - self.created_at < self.LAUNCH_GRACE_SECONDS:
            return None
        self.synthetic_returncode = launcher_returncode
        return launcher_returncode

    def _helper_pid(self, wait_seconds: float = 0.0) -> Optional[int]:
        if self.helper_pid is not None:
            return self.helper_pid
        deadline = time.monotonic() + max(0.0, wait_seconds)
        while True:
            try:
                pid = int(self.pid_path.read_text(encoding="utf-8").strip())
                if pid > 1 and pid != os.getpid():
                    self.helper_pid = pid
                    return self.helper_pid
            except (OSError, TypeError, ValueError):
                pass
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.01)

    def _remove_pid_path(self) -> None:
        try:
            self.pid_path.unlink(missing_ok=True)
        except OSError:
            pass

    def release_metadata(self) -> None:
        self._remove_pid_path()
        if self.ready_path is not None:
            try:
                self.ready_path.unlink(missing_ok=True)
            except OSError:
                pass

    def collect_stderr(self) -> str:
        """Read launcher stderr only when doing so cannot block the main loop."""
        if self.launcher.poll() is None:
            return ""
        try:
            _, stderr = self.launcher.communicate()
        except OSError:
            return ""
        return str(stderr or "")

    def communicate(self) -> tuple[Optional[str], Optional[str]]:
        try:
            return self.launcher.communicate()
        finally:
            self.release_metadata()

    def terminate(self) -> None:
        # `open -W` may hand the request to LaunchServices before the app has
        # written its PID.  Killing only `open` in that interval can orphan an
        # always-listening helper.  Wait for the bounded PID handshake first.
        elapsed = max(0.0, time.monotonic() - self.created_at)
        wait_seconds = min(
            self.CANCEL_PID_HANDSHAKE_SECONDS,
            max(0.0, self.LAUNCH_GRACE_SECONDS - elapsed),
        )
        helper_pid = self._helper_pid(wait_seconds)
        if helper_pid is not None:
            try:
                os.kill(helper_pid, signal.SIGTERM)
                return
            except ProcessLookupError:
                return
            except OSError:
                pass
        self.launcher.terminate()

    def kill(self) -> None:
        helper_pid = self._helper_pid()
        if helper_pid is not None:
            try:
                os.kill(helper_pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass
        try:
            self.launcher.kill()
        except (OSError, ProcessLookupError):
            pass

    def wait(self, timeout: Optional[float] = None) -> int:
        try:
            return self.launcher.wait(timeout=timeout)
        finally:
            if self.launcher.poll() is not None:
                self.release_metadata()


class VoiceDictation:
    """Run the signed macOS voice helper without stealing browser focus."""

    LISTEN_TIMEOUT_SECONDS = 25.0

    def __init__(self, locale_identifier: str) -> None:
        self.locale_identifier = locale_identifier
        self.app = voice_helper_application_path()
        self.helper = self.app / "Contents" / "MacOS" / "HeadMouseVoice"
        try:
            helper_exists = self.helper.is_file()
        except OSError as exc:
            raise VoiceUnavailableError(f"음성 인식 도우미 확인 실패: {exc}") from exc
        if not helper_exists:
            raise VoiceUnavailableError(
                "음성 도우미 없음 · README VoiceHelper 빌드 필요"
            )
        try:
            helper_is_executable = bool(self.helper.stat().st_mode & 0o111)
        except OSError as exc:
            raise VoiceUnavailableError(f"음성 인식 도우미 확인 실패: {exc}") from exc
        if not helper_is_executable:
            raise VoiceUnavailableError(f"음성 도우미 실행 권한 없음: {self.helper}")
        self.available = True
        self.listening = False
        self.process: Optional[LaunchServicesVoiceProcess] = None
        self.output_path: Optional[Path] = None
        self.started_at: Optional[float] = None
        self.ready_announced = False
        self.cleanup_thread: Optional[threading.Thread] = None
        self.cleanup_failed = False
        self.cleanup_process: Optional[LaunchServicesVoiceProcess] = None
        self.cleanup_output_path: Optional[Path] = None
        self.cleanup_lock = threading.Lock()
        self.authorization_checked = False
        self.authorization_error: Optional[str] = None
        self.wake_word = ""
        self.wake_process: Optional[LaunchServicesVoiceProcess] = None
        self.wake_output_path: Optional[Path] = None
        self.wake_started_at: Optional[float] = None
        self.wake_retry_at = 0.0
        self.wake_error: Optional[str] = None
        # Ask for permissions at startup, before the user focuses a search box.
        self.authorization_process, self.authorization_output_path = self._launch(
            ["--authorize-only"]
        )

    def _launch(self, arguments: list[str]) -> tuple[LaunchServicesVoiceProcess, Path]:
        descriptor: Optional[int] = None
        pid_descriptor: Optional[int] = None
        ready_descriptor: Optional[int] = None
        output_path: Optional[Path] = None
        pid_path: Optional[Path] = None
        ready_path: Optional[Path] = None
        try:
            descriptor, output_name = tempfile.mkstemp(
                prefix="head-mouse-voice-", suffix=".json"
            )
            os.close(descriptor)
            descriptor = None
            output_path = Path(output_name)
            output_path.unlink(missing_ok=True)
            pid_descriptor, pid_name = tempfile.mkstemp(
                prefix="head-mouse-voice-pid-", suffix=".txt"
            )
            os.close(pid_descriptor)
            pid_descriptor = None
            pid_path = Path(pid_name)
            pid_path.unlink(missing_ok=True)
            ready_descriptor, ready_name = tempfile.mkstemp(
                prefix="head-mouse-voice-ready-", suffix=".txt"
            )
            os.close(ready_descriptor)
            ready_descriptor = None
            ready_path = Path(ready_name)
            ready_path.unlink(missing_ok=True)
            launcher = subprocess.Popen(
                [
                    "/usr/bin/open",
                    "-n",
                    "-W",
                    str(self.app),
                    "--args",
                    *arguments,
                    "--output",
                    str(output_path),
                    "--pid-output",
                    str(pid_path),
                    "--ready-output",
                    str(ready_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            process = LaunchServicesVoiceProcess(
                launcher,
                pid_path,
                output_path,
                ready_path,
            )
        except OSError as exc:
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
            if pid_descriptor is not None:
                try:
                    os.close(pid_descriptor)
                except OSError:
                    pass
            if ready_descriptor is not None:
                try:
                    os.close(ready_descriptor)
                except OSError:
                    pass
            self._remove_output(output_path)
            self._remove_output(pid_path)
            self._remove_output(ready_path)
            raise VoiceUnavailableError(f"음성 인식 도우미 실행 실패: {exc}") from exc
        assert output_path is not None
        return process, output_path

    @staticmethod
    def _remove_output(output_path: Optional[Path]) -> bool:
        if output_path is None:
            return True
        try:
            output_path.unlink(missing_ok=True)
        except OSError as exc:
            debug_log(f"음성 결과 파일 정리 경고: {exc}", error=True)
            return False
        return True

    @staticmethod
    def _read_result(process: Any, output_path: Path) -> tuple[str, Optional[str]]:
        text = ""
        error: Optional[str] = None
        launcher_stderr = ""
        try:
            try:
                if isinstance(process, LaunchServicesVoiceProcess):
                    launcher_stderr = str(process.collect_stderr() or "")
                else:
                    _, launcher_stderr = process.communicate()
            except OSError as exc:
                error = f"음성 인식 도우미 통신 오류: {exc}"
            try:
                if output_path.is_file():
                    payload = json.loads(output_path.read_text(encoding="utf-8"))
                    text = str(payload.get("text") or "").strip()
                    error = str(payload.get("error") or "").strip() or error
                elif error is None:
                    error = (
                        (launcher_stderr or "").strip()
                        or "음성 인식 결과 파일 없음"
                    )
            except (OSError, ValueError, TypeError) as exc:
                error = f"음성 인식 결과 파일 오류: {exc}"
            return text, error
        finally:
            VoiceDictation._remove_output(output_path)
            release_metadata = getattr(process, "release_metadata", None)
            if callable(release_metadata):
                release_metadata()

    def permission_message(self) -> Optional[str]:
        if self.authorization_process is None:
            return "음성 권한 도우미 종료"
        if self.authorization_process.poll() is None:
            return "Head Mouse Voice · 마이크/음성 인식 권한 필요"
        if not self.authorization_checked:
            _, self.authorization_error = self._read_result(
                self.authorization_process, self.authorization_output_path
            )
            self.authorization_checked = True
        return self.authorization_error

    @property
    def wake_monitoring(self) -> bool:
        return self.wake_process is not None

    @property
    def wake_ready(self) -> bool:
        process = self.wake_process
        return bool(
            process is not None
            and getattr(process, "microphone_ready", False)
        )

    @property
    def command_ready(self) -> bool:
        process = self.process
        return bool(
            self.listening
            and process is not None
            and getattr(process, "microphone_ready", False)
        )

    def configure_wake_word(self, wake_word: str) -> None:
        normalized = re.sub(r"\s+", " ", str(wake_word or "")).strip()
        if not normalized:
            raise ValueError("wake word must not be empty")
        if len(normalized) > 32 or any(
            ord(character) < 32 or ord(character) == 127
            for character in normalized
        ):
            raise ValueError("wake word is invalid")
        if self.wake_process is not None:
            raise RuntimeError("호출어 감지 중에는 호출어 변경 불가")
        self.wake_word = normalized
        self.wake_error = None
        self.wake_retry_at = 0.0

    def arm_wake_word(
        self, now: Optional[float] = None
    ) -> tuple[bool, str]:
        """Start one bounded wake session without entering command listening."""
        current = time.monotonic() if now is None else float(now)
        if not self.wake_word:
            return False, "호출어 미설정"
        if self.listening:
            return False, "음성 명령 듣는 중"
        if self.wake_process is not None:
            return True, "호출어 대기 중"
        if current < self.wake_retry_at:
            return False, "호출어 재시작 대기"
        cleanup_thread = getattr(self, "cleanup_thread", None)
        if cleanup_thread is not None and cleanup_thread.is_alive():
            return False, "이전 음성 도우미 정리 중"
        if getattr(self, "cleanup_failed", False):
            return False, "음성 도우미 종료 실패 · 프로그램 재실행"
        if self.authorization_process is None:
            try:
                (
                    self.authorization_process,
                    self.authorization_output_path,
                ) = self._launch(["--authorize-only"])
            except VoiceUnavailableError as exc:
                self.wake_error = str(exc)
                self.wake_retry_at = current + 2.0
                return False, self.wake_error
            self.authorization_checked = False
            self.wake_retry_at = current + 1.0
            return False, "마이크/음성 권한 확인 중"
        if self.authorization_process.poll() is None:
            return False, "마이크/음성 권한 승인 대기"
        permission_error = self.permission_message()
        if permission_error:
            # Re-probe occasionally so a grant made in System Settings becomes
            # visible without restarting the Python process.
            try:
                (
                    self.authorization_process,
                    self.authorization_output_path,
                ) = self._launch(["--authorize-only"])
            except VoiceUnavailableError as exc:
                self.wake_error = str(exc)
                self.wake_retry_at = current + 2.0
                return False, self.wake_error
            self.authorization_checked = False
            self.authorization_error = None
            self.wake_error = permission_error
            self.wake_retry_at = current + 2.0
            return False, permission_error
        try:
            self.wake_process, self.wake_output_path = self._launch(
                [
                    "--language",
                    self.locale_identifier,
                    "--wake-word",
                    self.wake_word,
                ]
            )
        except VoiceUnavailableError as exc:
            self.wake_error = str(exc)
            self.wake_retry_at = current + 2.0
            return False, self.wake_error
        self.wake_started_at = current
        self.wake_error = None
        return True, "호출어 대기 중"

    def poll_wake_word(self, now: float) -> Optional[WakeWordEvent]:
        process = self.wake_process
        output_path = self.wake_output_path
        if process is None or output_path is None:
            return None
        if process.poll() is None:
            started_at = self.wake_started_at
            if started_at is None or now - started_at <= 70.0:
                return None
            self.wake_process = None
            self.wake_output_path = None
            self.wake_started_at = None
            self.wake_error = "호출어 인식 시간 초과"
            self.wake_retry_at = now + 2.0
            self._cancel_in_background(process, output_path)
            return WakeWordEvent(False, self.wake_error)

        text, error = self._read_result(process, output_path)
        self.wake_process = None
        self.wake_output_path = None
        self.wake_started_at = None
        detected = wake_word_matches(text, self.wake_word)
        if detected:
            self.wake_error = None
            self.wake_retry_at = now
            return WakeWordEvent(True)
        self.wake_error = error
        self.wake_retry_at = now + (2.0 if error else 0.25)
        return WakeWordEvent(False, error)

    def suspend_wake_word(self) -> bool:
        process, output_path = self.wake_process, self.wake_output_path
        started_at = self.wake_started_at
        self.wake_process = None
        self.wake_output_path = None
        self.wake_started_at = None
        if process is None and output_path is None:
            return True
        stopped = self._cancel_independently(process, output_path)
        if not stopped:
            self.wake_process = process
            self.wake_output_path = output_path
            self.wake_started_at = started_at
            return False
        return True

    def start(self, mode: str = "command") -> tuple[bool, str]:
        if mode not in {"command", "confirmation"}:
            raise ValueError("unsupported voice listening mode")
        if self.listening:
            return False, "이미 음성 입력 중"
        if self.wake_process is not None:
            return False, "호출어 도우미 종료 대기"
        cleanup_thread = getattr(self, "cleanup_thread", None)
        if cleanup_thread is not None and cleanup_thread.is_alive():
            return False, "이전 음성 도우미 정리 중"
        if getattr(self, "cleanup_failed", False):
            return False, "음성 도우미 종료 실패 · 프로그램 재실행"
        if self.authorization_process is None:
            self.authorization_process, self.authorization_output_path = self._launch(
                ["--authorize-only"]
            )
            self.authorization_checked = False
            return False, "마이크/음성 권한 확인 재시작"
        if self.authorization_process.poll() is None:
            return False, "마이크/음성 권한 승인 대기"
        permission_error = self.permission_message()
        if permission_error:
            # Retry the authorization helper so permission changes in System
            # Settings are picked up without restarting the Python process.
            self.authorization_process, self.authorization_output_path = self._launch(
                ["--authorize-only"]
            )
            self.authorization_checked = False
            self.authorization_error = None
            return False, permission_error
        arguments = ["--language", self.locale_identifier]
        if mode == "confirmation":
            arguments.append("--confirmation")
        self.process, self.output_path = self._launch(arguments)
        self.started_at = time.monotonic()
        self.listening = True
        self.ready_announced = False
        debug_log("음성 입력 시작")
        print_voice_status("음성 입력", "준비 중")
        return True, "VOICE STARTING"

    def poll(self, now: float) -> Optional[tuple[str, Optional[str]]]:
        if not self.listening or self.process is None:
            return None
        if (
            getattr(self.process, "microphone_ready", False) is True
            and not getattr(self, "ready_announced", False)
        ):
            self.ready_announced = True
            print_voice_status("음성 입력", "듣는 중")
        if self.process.poll() is None:
            if (
                getattr(self, "started_at", None) is None
                or now - self.started_at <= self.LISTEN_TIMEOUT_SECONDS
            ):
                return None
            process, output_path = self.process, self.output_path
            self.process = None
            self.output_path = None
            self.started_at = None
            self.listening = False
            self.ready_announced = False
            self._cancel_in_background(process, output_path)
            return "", "음성 인식 시간 초과 · 마우스 제어 복귀"
        assert self.output_path is not None
        text, error = self._read_result(self.process, self.output_path)
        self.process = None
        self.output_path = None
        self.started_at = None
        self.listening = False
        self.ready_announced = False
        return text, error

    def _cancel_in_background(
        self,
        process: Optional[Any],
        output_path: Optional[Path],
    ) -> None:
        """Bound a hung helper without blocking the camera/main-loop thread."""
        with self.cleanup_lock:
            self.cleanup_process = process
            self.cleanup_output_path = output_path
            self.cleanup_failed = False

        def clean() -> None:
            succeeded = self._cancel_independently(
                process, output_path
            )
            with self.cleanup_lock:
                if self.cleanup_process is process:
                    if succeeded:
                        self.cleanup_process = None
                        self.cleanup_output_path = None
                    self.cleanup_failed = not succeeded

        thread = threading.Thread(
            target=clean,
            name="VoiceHelperCleanup",
            daemon=True,
        )
        self.cleanup_thread = thread
        try:
            thread.start()
        except Exception as exc:
            # Preserve both references so close() can retry synchronously.
            self.cleanup_thread = None
            debug_log(
                f"음성 도우미 백그라운드 정리 시작 실패: {exc}",
                error=True,
            )
            succeeded = self._cancel_independently(process, output_path)
            with self.cleanup_lock:
                if succeeded and self.cleanup_process is process:
                    self.cleanup_process = None
                    self.cleanup_output_path = None
                self.cleanup_failed = not succeeded

    @staticmethod
    def _cancel_process(
        process: Optional[Any], output_path: Optional[Path]
    ) -> bool:
        if process is None:
            return VoiceDictation._remove_output(output_path)
        try:
            running = process.poll() is None
        except Exception as exc:
            debug_log(f"음성 도우미 상태 확인 경고: {exc}", error=True)
            running = True
        if not running:
            removed = VoiceDictation._remove_output(output_path)
            release_metadata = getattr(process, "release_metadata", None)
            if callable(release_metadata):
                release_metadata()
            return removed

        stopped = False
        try:
            process.terminate()
            process.wait(timeout=1.0)
            stopped = True
        except Exception as exc:
            debug_log(f"음성 도우미 정상 종료 경고: {exc}", error=True)
        if not stopped:
            try:
                process.kill()
                process.wait(timeout=1.0)
                stopped = True
            except Exception as exc:
                debug_log(f"음성 도우미 강제 종료 경고: {exc}", error=True)
        if not stopped:
            # Keep both references for a later cleanup retry. Deleting the path
            # while the helper is alive lets it recreate an orphaned temp file.
            return False
        return VoiceDictation._remove_output(output_path)

    def _cancel_independently(
        self,
        process: Optional[Any],
        output_path: Optional[Path],
    ) -> bool:
        try:
            return self._cancel_process(process, output_path)
        except Exception as exc:
            debug_log(f"음성 도우미 정리 경고: {exc}", error=True)
            return False

    def cancel(self) -> None:
        cleanup_stopped = True
        cleanup_thread = getattr(self, "cleanup_thread", None)
        if cleanup_thread is not None and cleanup_thread.is_alive():
            cleanup_thread.join(timeout=2.25)
        if cleanup_thread is not None and cleanup_thread.is_alive():
            cleanup_stopped = False
        else:
            cleanup_lock = getattr(self, "cleanup_lock", None)
            if cleanup_lock is not None:
                with cleanup_lock:
                    cleanup_process = self.cleanup_process
                    cleanup_output_path = self.cleanup_output_path
                if cleanup_process is not None or cleanup_output_path is not None:
                    cleanup_stopped = self._cancel_independently(
                        cleanup_process, cleanup_output_path
                    )
                    with cleanup_lock:
                        if (
                            cleanup_stopped
                            and self.cleanup_process is cleanup_process
                        ):
                            self.cleanup_process = None
                            self.cleanup_output_path = None
                        self.cleanup_failed = not cleanup_stopped
                elif getattr(self, "cleanup_failed", False):
                    # A legacy/partially initialized object reports the failure
                    # instead of silently claiming that cleanup succeeded.
                    cleanup_stopped = False

        process, output_path = self.process, self.output_path
        started_at = getattr(self, "started_at", None)
        wake_process, wake_output_path = (
            getattr(self, "wake_process", None),
            getattr(self, "wake_output_path", None),
        )
        wake_started_at = getattr(self, "wake_started_at", None)
        authorization_process = self.authorization_process
        authorization_output_path = self.authorization_output_path
        self.process = None
        self.output_path = None
        self.started_at = None
        self.wake_process = None
        self.wake_output_path = None
        self.wake_started_at = None
        self.ready_announced = False
        self.authorization_process = None
        self.authorization_output_path = None
        self.listening = False
        recognition_stopped = self._cancel_independently(process, output_path)
        wake_stopped = True
        if wake_process is not None or wake_output_path is not None:
            wake_stopped = self._cancel_independently(
                wake_process, wake_output_path
            )
        authorization_stopped = self._cancel_independently(
            authorization_process, authorization_output_path
        )
        if not recognition_stopped:
            self.process = process
            self.output_path = output_path
            self.started_at = started_at
        if not wake_stopped:
            self.wake_process = wake_process
            self.wake_output_path = wake_output_path
            self.wake_started_at = wake_started_at
        if not authorization_stopped:
            self.authorization_process = authorization_process
            self.authorization_output_path = authorization_output_path
        if (
            not cleanup_stopped
            or not recognition_stopped
            or not wake_stopped
            or not authorization_stopped
        ):
            raise RuntimeError("음성 도우미 종료 미완료 · 재시도 필요")

    def cancel_listening(self) -> None:
        process, output_path = self.process, self.output_path
        started_at = getattr(self, "started_at", None)
        ready_announced = getattr(self, "ready_announced", False)
        self.process = None
        self.output_path = None
        self.started_at = None
        self.ready_announced = False
        self.listening = False
        if not self._cancel_independently(process, output_path):
            self.process = process
            self.output_path = output_path
            self.started_at = started_at
            self.ready_announced = ready_announced
            # A live helper may still own the microphone. Keep recovery blocked
            # until it exits or a later cleanup attempt succeeds.
            self.listening = True
            raise RuntimeError("음성 도우미 종료 미완료")


class DisabledVoiceDictation:
    available = False
    listening = False
    wake_monitoring = False
    wake_ready = False
    command_ready = False
    wake_word = ""
    wake_error = None

    def permission_message(self) -> Optional[str]:
        return None

    def start(self, mode: str = "command") -> tuple[bool, str]:
        return False, "음성 기능 비활성"

    def poll(self, now: float) -> Optional[tuple[str, Optional[str]]]:
        return None

    def cancel(self) -> None:
        return None

    def cancel_listening(self) -> None:
        return None

    def configure_wake_word(self, wake_word: str) -> None:
        return None

    def arm_wake_word(
        self, now: Optional[float] = None
    ) -> tuple[bool, str]:
        return False, "음성 입력 비활성"

    def poll_wake_word(self, now: float) -> Optional[WakeWordEvent]:
        return None

    def suspend_wake_word(self) -> bool:
        return True


def create_voice_dictation(language: str, disabled: bool = False):
    if disabled:
        return DisabledVoiceDictation()
    try:
        return VoiceDictation(language)
    except VoiceUnavailableError as exc:
        debug_log(f"음성 사용 불가: {exc}", error=True)
        return DisabledVoiceDictation()


@dataclass
class GestureUpdate:
    events: list[str]
    calibration_result: Optional[CalibrationResult] = None
    allow_external_actions: bool = False


class GestureController:
    CALIBRATION_FRAMES = 24
    RECOVERY_FRAMES = 12
    EYE_VOICE_HOLD_SECONDS = DEFAULT_VOICE_EYE_HOLD_SECONDS
    EYE_VOICE_RELEASE_SECONDS = 0.20
    HEAD_GESTURE_SETTLE_SECONDS = 0.15
    HEAD_GESTURE_MAX_SAMPLE_GAP = 0.25
    HEAD_GESTURE_MAX_TRANSLATION_SPEED = 0.30
    HEAD_GESTURE_MAX_POSE_SPEED = 0.20
    HEAD_GESTURE_MAX_SCALE_SPEED = 1.50
    HEAD_GESTURE_HORIZONTAL_ZONE_MULTIPLIER = 2.5
    HEAD_GESTURE_VERTICAL_ZONE_MULTIPLIER = 2.5
    HEAD_GESTURE_MIN_HORIZONTAL_ZONE = 0.040
    HEAD_GESTURE_MIN_VERTICAL_ZONE = 0.025
    HEAD_GESTURE_MAX_HORIZONTAL_ZONE = 0.075
    HEAD_GESTURE_MAX_VERTICAL_ZONE = 0.060
    CALIBRATING = "CALIBRATING"
    ACTIVE = "ACTIVE"
    RECOVERING = "RECOVERING"
    PAUSED = "PAUSED"
    MANUAL_PAUSED = "MANUAL PAUSED"
    FACE_NOT_FOUND = "FACE NOT FOUND"
    TRACKING_DELAY = "TRACKING DELAY"

    def __init__(
        self,
        mouse: Any,
        vertical_gain: float,
        down_gain: float,
        scroll_deadzone: float,
        face_loss_pause: float,
        voice_enabled: bool = True,
        profile_store: Optional[CalibrationProfileStore] = None,
        recovery_horizontal_deadzone: float = 0.020,
        recovery_vertical_deadzone: float = 0.010,
        scroll_speed: float = DEFAULT_SCROLL_SPEED,
        voice_eye_hold_seconds: float = DEFAULT_VOICE_EYE_HOLD_SECONDS,
        eye_voice_trigger_enabled: bool = True,
    ) -> None:
        if not math.isfinite(float(scroll_speed)) or float(scroll_speed) <= 0.0:
            raise ValueError("scroll_speed must be positive")
        voice_eye_hold_seconds = float(voice_eye_hold_seconds)
        if (
            not math.isfinite(voice_eye_hold_seconds)
            or not MIN_VOICE_EYE_HOLD_SECONDS
            <= voice_eye_hold_seconds
            <= MAX_VOICE_EYE_HOLD_SECONDS
        ):
            raise ValueError(
                "voice_eye_hold_seconds must be between "
                f"{MIN_VOICE_EYE_HOLD_SECONDS:g} and "
                f"{MAX_VOICE_EYE_HOLD_SECONDS:g}"
            )
        self.mouse = mouse
        self.vertical_gain = vertical_gain
        self.down_gain = down_gain
        self.face_loss_pause = face_loss_pause
        self.voice_enabled = voice_enabled
        self.eye_voice_trigger_enabled = bool(eye_voice_trigger_enabled)
        self.profile_store = profile_store or CalibrationProfileStore()
        self.recovery_horizontal_deadzone = recovery_horizontal_deadzone
        self.recovery_vertical_deadzone = recovery_vertical_deadzone
        self.scroll_speed = float(scroll_speed)
        self.voice_eye_hold_seconds = voice_eye_hold_seconds
        self.calibration = CalibrationAccumulator(self.CALIBRATION_FRAMES)
        self.calibration_pending = True
        self.control_state = self.CALIBRATING
        self.status_message = "CALIBRATING"
        self.recovery_valid_frames = 0
        self.face_missing_since: Optional[float] = None
        self.tracking_issue: Optional[str] = None
        self.manual_paused = False
        self.corner_recovery_active = False
        self.corner_position_ready = True
        self.corner_input_release_failed = False
        self.scroll_input = ScrollInput(vertical_gain, down_gain, scroll_deadzone)
        self.scroll_mode = False
        self.scroll_remainder = 0.0
        self.last_scroll_time: Optional[float] = None
        self.drag_active = False
        self.pending_second_click_at: Optional[float] = None
        self.pending_double_click_point: Optional[tuple[int, int]] = None
        self.pending_double_click_grace_until: Optional[float] = None
        self.voice_cooldown_until = 0.0
        self.voice_eye_release_required = False
        self.voice_eye_release_hold = HoldGesture(
            self.EYE_VOICE_RELEASE_SECONDS,
            self.HEAD_GESTURE_MAX_SAMPLE_GAP,
        )
        self._reset_gesture_detectors()

    def _reset_gesture_detectors(self) -> None:
        self.triple_quick_blink = TripleQuickBlinkGesture()
        self.mouth_hold = HoldGesture(0.70, self.HEAD_GESTURE_MAX_SAMPLE_GAP)
        self.brow_hold = HoldGesture(0.50, self.HEAD_GESTURE_MAX_SAMPLE_GAP)
        self.voice_eye_hold = HoldGesture(
            self.voice_eye_hold_seconds,
            self.HEAD_GESTURE_MAX_SAMPLE_GAP,
        )
        self._head_gesture_last_at: Optional[float] = None
        self._head_gesture_last_center: Optional[np.ndarray] = None
        self._head_gesture_last_pose: Optional[np.ndarray] = None
        self._head_gesture_last_scale: Optional[float] = None
        self._head_gesture_stable_since: Optional[float] = None

    @property
    def calibration_progress(self) -> int:
        return self.calibration.progress

    @property
    def baseline(self) -> Optional[np.ndarray]:
        profile = self.profile_store.active
        return None if profile is None else profile.gesture_baseline

    @property
    def armed(self) -> bool:
        return (
            self.control_state == self.ACTIVE
            and not self.calibration_pending
            and self.baseline is not None
            and self.face_missing_since is None
        )

    @property
    def click_sequence_pending(self) -> bool:
        return bool(
            self.triple_quick_blink.double_click_sequence_pending
            or self.pending_second_click_at is not None
        )

    def release_drag(self, reason: Optional[str] = None) -> bool:
        if not self.drag_active:
            return True
        released = self.mouse.mouse_up()
        # Alternate/test mouse adapters historically returned None on success.
        # Only an explicit False means the physical button may still be held.
        if released is False:
            return False
        self.drag_active = False
        if reason:
            debug_log(f"드래그 해제: {reason}")
        return True

    def reset_transient_state(self, reason: Optional[str] = None) -> bool:
        drag_released = self.release_drag(reason)
        self.scroll_mode = False
        self.scroll_input.stop()
        self.scroll_remainder = 0.0
        self.last_scroll_time = None
        self.pending_second_click_at = None
        self.pending_double_click_point = None
        self.pending_double_click_grace_until = None
        self.voice_cooldown_until = 0.0
        self._reset_gesture_detectors()
        return drag_released

    def poll_pending_double_click(
        self,
        now: float,
        allow_external_actions: bool,
        final_safety_check: Optional[Callable[[], bool]] = None,
        max_pointer_drift: float = 6.0,
    ) -> Optional[bool]:
        """Run the second click on a later main-loop tick after safety polling."""
        if self.pending_second_click_at is None or now < self.pending_second_click_at:
            return None
        if now - self.pending_second_click_at > 0.30:
            self.pending_second_click_at = None
            self.pending_double_click_point = None
            self.pending_double_click_grace_until = None
            return False
        point = self.pending_double_click_point
        self.pending_second_click_at = None
        self.pending_double_click_point = None
        try:
            if not allow_external_actions or point is None:
                return False
            try:
                current = np.array(self.mouse.position(), dtype=float)
            except Exception:
                return False
            if (
                float(np.linalg.norm(current - np.array(point, dtype=float)))
                > max_pointer_drift
            ):
                return False
            if final_safety_check is not None and not final_safety_check():
                return False
            return bool(self.mouse.double_click_phase_at(*point, 2))
        finally:
            # Keep the short first-click grace visible to the final predicate,
            # then clear every pending-sequence field on all exit paths.
            self.pending_double_click_grace_until = None

    def _begin_calibration(self) -> bool:
        self.reset_transient_state("재보정")
        self.calibration.reset()
        self.calibration_pending = True
        self.face_missing_since = None
        self.tracking_issue = None
        self.control_state = self.CALIBRATING
        self.status_message = "CALIBRATING 0/24"
        self.recovery_valid_frames = 0
        return True

    def start_calibration(self, current_face_valid: bool) -> bool:
        if self.manual_paused:
            self.status_message = "Resume before calibrating"
            return False
        if not current_face_valid:
            issue = self.tracking_issue or self.FACE_NOT_FOUND
            self.status_message = f"Cannot calibrate: {issue.lower()}"
            return False
        return self._begin_calibration()

    def start_corner_calibration(self, current_face_valid: bool) -> bool:
        """Commit pause release and corner recalibration only when both are safe."""
        if not (self.corner_recovery_active and self.manual_paused):
            return self.start_calibration(current_face_valid)
        if not self.corner_position_ready:
            self.status_message = "CORNER RECOVERY - MOVE POINTER AND PRESS C"
            return False
        if not current_face_valid:
            issue = self.tracking_issue or self.FACE_NOT_FOUND
            self.status_message = f"Cannot calibrate: {issue.lower()}"
            return False
        if self.drag_active and not self.release_drag("모서리 재보정"):
            self.corner_position_ready = False
            self.corner_input_release_failed = True
            self.status_message = "CORNER RECOVERY - INPUT RELEASE FAILED"
            return False
        self.corner_input_release_failed = False
        self.manual_paused = False
        return self._begin_calibration()

    def _tracking_unavailable(self, now: float, issue: str) -> None:
        if self.face_missing_since is None:
            self.face_missing_since = now
            self.reset_transient_state("얼굴 인식 중단")
            self.recovery_valid_frames = 0
            if self.calibration_pending:
                self.calibration.reset()
        self.tracking_issue = issue
        if self.manual_paused:
            self.control_state = self.MANUAL_PAUSED
            self.status_message = f"{self.MANUAL_PAUSED} - {issue}"
            return
        if now - self.face_missing_since >= self.face_loss_pause:
            self.control_state = self.PAUSED
            self.status_message = (
                f"{self.PAUSED} - {self.TRACKING_DELAY}"
                if issue == self.TRACKING_DELAY
                else self.PAUSED
            )
            return
        self.control_state = self.RECOVERING
        self.status_message = issue

    def face_missing(self, now: float) -> None:
        self._tracking_unavailable(now, self.FACE_NOT_FOUND)

    def tracking_delayed(self, now: float) -> None:
        self._tracking_unavailable(now, self.TRACKING_DELAY)

    def continue_tracking_unavailable(self, now: float) -> None:
        self._tracking_unavailable(
            now,
            self.tracking_issue or self.FACE_NOT_FOUND,
        )

    def observe_face_without_actions(self) -> None:
        """Refresh face presence while every external action remains blocked."""
        returning_after_loss = self.face_missing_since is not None
        self.face_missing_since = None
        self.tracking_issue = None
        if self.manual_paused:
            self.control_state = self.MANUAL_PAUSED
            self.status_message = self.MANUAL_PAUSED
        elif returning_after_loss or self.control_state == self.PAUSED:
            self.control_state = self.RECOVERING
            self.recovery_valid_frames = 0
            self.status_message = f"RECOVERING 0/{self.RECOVERY_FRAMES}"

    def request_resume(self, current_face_valid: bool) -> bool:
        if self.manual_paused:
            self.status_message = "Use R or Control+Option+Space to resume"
            return False
        if not current_face_valid:
            issue = self.tracking_issue or self.FACE_NOT_FOUND
            self.status_message = f"Cannot resume: {issue.lower()}"
            return False
        self.reset_transient_state()
        self.recovery_valid_frames = 0
        self.face_missing_since = None
        self.tracking_issue = None
        self.control_state = self.CALIBRATING if self.calibration_pending else self.RECOVERING
        self.status_message = self.control_state
        return True

    def set_manual_pause(self, paused: bool) -> None:
        if paused:
            if self.manual_paused:
                return
            self.manual_paused = True
            self.reset_transient_state("수동 일시정지")
            if self.calibration_pending:
                self.calibration.reset()
            self.recovery_valid_frames = 0
            self.control_state = self.MANUAL_PAUSED
            self.status_message = self.MANUAL_PAUSED
            return
        if not self.manual_paused:
            return
        self.manual_paused = False
        self.reset_transient_state()
        self.recovery_valid_frames = 0
        self.control_state = (
            self.CALIBRATING if self.calibration_pending else self.RECOVERING
        )
        self.status_message = self.control_state

    def request_manual_pause(self) -> None:
        self.set_manual_pause(True)

    def request_manual_resume(self, current_face_valid: bool) -> bool:
        if not self.manual_paused:
            return False
        if not current_face_valid:
            issue = self.tracking_issue or self.FACE_NOT_FOUND
            self.status_message = f"Cannot resume: {issue.lower()}"
            return False
        self.observe_face_without_actions()
        self.set_manual_pause(False)
        return True

    def enter_corner_recovery(
        self,
        mouse_button_released: bool,
        position_ready: bool = True,
    ) -> None:
        """Require a neutral head before resuming from a protected corner."""
        if mouse_button_released:
            # The hardware boundary already posted an unconditional native up.
            self.drag_active = False
        retry_released = self.reset_transient_state("모서리 보호")
        self.corner_recovery_active = True
        self.corner_position_ready = bool(position_ready)
        self.corner_input_release_failed = not bool(
            mouse_button_released or retry_released
        )
        self.recovery_valid_frames = 0
        self.face_missing_since = None
        self.tracking_issue = None
        if not self.corner_position_ready:
            self.manual_paused = True
            self.control_state = self.MANUAL_PAUSED
            self.status_message = "CORNER RECOVERY - MOVE POINTER AND PRESS R"
        elif self.manual_paused:
            self.control_state = self.MANUAL_PAUSED
            self.status_message = "CORNER RECOVERY - PRESS R"
        elif self.calibration_pending:
            self.control_state = self.CALIBRATING
            self.status_message = "CALIBRATING 0/24"
        else:
            self.control_state = self.RECOVERING
            self.status_message = (
                f"CORNER RECOVERY 0/{self.RECOVERY_FRAMES} - CENTER HEAD"
            )

    def enter_corner_cleanup_failure(self) -> None:
        """Fail closed without retrying a physical input release."""
        self.scroll_mode = False
        self.scroll_input.stop()
        self.scroll_remainder = 0.0
        self.last_scroll_time = None
        self.pending_second_click_at = None
        self.pending_double_click_point = None
        self.pending_double_click_grace_until = None
        self.voice_cooldown_until = 0.0
        self._reset_gesture_detectors()
        self.corner_recovery_active = True
        self.corner_position_ready = False
        self.corner_input_release_failed = True
        self.manual_paused = True
        self.recovery_valid_frames = 0
        self.control_state = self.MANUAL_PAUSED
        self.status_message = "CORNER RECOVERY - INPUT RELEASE FAILED"

    def voice_finished(self, now: float) -> None:
        self.voice_cooldown_until = now + 1.5
        self._reset_gesture_detectors()

    def enter_voice_mode(self) -> bool:
        """Commit voice mode only after every held pointer input is released."""
        drag_released = self.release_drag("음성 입력 시작")
        self.scroll_mode = False
        self.scroll_input.stop()
        self.scroll_remainder = 0.0
        self.last_scroll_time = None
        return drag_released

    def _require_voice_eye_release(self) -> None:
        self.voice_eye_release_required = True
        self.voice_eye_release_hold = HoldGesture(
            self.EYE_VOICE_RELEASE_SECONDS,
            self.HEAD_GESTURE_MAX_SAMPLE_GAP,
        )

    def _update_voice_eye_release(self, both_open: bool, now: float) -> None:
        if not self.voice_eye_release_required:
            return
        if self.voice_eye_release_hold.update(both_open, now):
            self.voice_eye_release_required = False
            self.voice_eye_release_hold = HoldGesture(
                self.EYE_VOICE_RELEASE_SECONDS,
                self.HEAD_GESTURE_MAX_SAMPLE_GAP,
            )

    def resume_after_voice(self, current_face_valid: bool) -> bool:
        """Restore ACTIVE immediately after a safe, fresh voice interaction."""
        # Voice listening itself leaves an otherwise-safe controller ACTIVE.
        # RECOVERING/PAUSED means tracking was lost during the interaction and
        # must still complete the normal consecutive-frame recovery process.
        if self.manual_paused or not current_face_valid or not self.armed:
            return False
        self.reset_transient_state()
        self.face_missing_since = None
        self.tracking_issue = None
        self.recovery_valid_frames = 0
        self.control_state = self.ACTIVE
        self.status_message = self.ACTIVE
        return True

    def finish_calibration_commit(self) -> None:
        self.calibration_pending = False
        self.control_state = self.ACTIVE
        self.status_message = "CALIBRATED"
        self._reset_gesture_detectors()
        debug_log("커서 및 얼굴 제스처 24프레임 보정 완료")

    def finish_corner_recovery_gate(self) -> None:
        """Clear corner UI only after the external-action gate has reopened."""
        self.corner_recovery_active = False
        self.corner_position_ready = True
        self.corner_input_release_failed = False

    def _gesture_flags(self, frame: FaceGestureFrame) -> dict[str, bool]:
        assert self.baseline is not None
        (left_eye_base, right_eye_base, mouth_base, mouth_width_base,
         left_brow_base, right_brow_base) = self.baseline
        left_eye_level = frame.left_eye / max(left_eye_base, 1e-6)
        right_eye_level = frame.right_eye / max(right_eye_base, 1e-6)
        average_eye_level = (left_eye_level + right_eye_level) / 2.0
        # A natural blink can occupy only one 30 fps frame. Strong average
        # closure plus a tolerant per-eye cap catches slightly asynchronous
        # lids without accepting an ordinary one-eye wink.
        both_closed = (
            average_eye_level < 0.70
            and max(left_eye_level, right_eye_level) < 0.86
            and min(left_eye_level, right_eye_level) < 0.60
        )
        both_open = (
            average_eye_level > 0.80
            and min(left_eye_level, right_eye_level) > 0.70
        )
        mouth_o = frame.mouth_roundness > max(0.44, mouth_base * 1.65)
        wide_smile = (
            frame.mouth_width > mouth_width_base * 1.12
            and frame.mouth_roundness < max(0.42, mouth_base * 1.30)
        )
        brows_up = (
            frame.left_brow_gap > left_brow_base + 0.035
            and frame.right_brow_gap > right_brow_base + 0.035
        )
        neutral = (
            both_open
            and not mouth_o
            and not wide_smile
            and not brows_up
        )
        return {
            "both_closed": both_closed,
            "both_open": both_open,
            "mouth_o": mouth_o,
            "wide_smile": wide_smile,
            "brows_up": brows_up,
            "neutral": neutral,
        }

    def _head_position_is_neutral(self, frame: FaceGestureFrame) -> bool:
        profile = self.profile_store.active
        if profile is None:
            return False
        raw_delta = frame.control_point - profile.center
        transformed = transform_cursor_delta(
            raw_delta, self.vertical_gain, self.down_gain
        )
        return bool(
            abs(raw_delta[0]) <= self.recovery_horizontal_deadzone
            and abs(transformed[1]) <= self.recovery_vertical_deadzone
        )

    def _head_is_stable_for_hold_gestures(
        self, frame: FaceGestureFrame, now: float
    ) -> bool:
        """Require a settled, near-center head before hold gestures accrue."""
        profile = self.profile_store.active
        sample_at = float(now)
        center = np.asarray(frame.face_center, dtype=float)
        control_point = np.asarray(frame.control_point, dtype=float)
        bounding_box = np.asarray(frame.bounding_box, dtype=float)
        face_scale = (
            math.sqrt(float(bounding_box[2] * bounding_box[3]))
            if bounding_box.shape == (4,)
            and np.all(np.isfinite(bounding_box))
            and bounding_box[2] > 0.0
            and bounding_box[3] > 0.0
            else float("nan")
        )
        if (
            profile is None
            or not math.isfinite(sample_at)
            or not math.isfinite(face_scale)
            or center.shape != (2,)
            or control_point.shape != (2,)
            or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(control_point))
        ):
            self._head_gesture_last_at = None
            self._head_gesture_last_center = None
            self._head_gesture_last_pose = None
            self._head_gesture_last_scale = None
            self._head_gesture_stable_since = None
            return False

        raw_offset = control_point - profile.center
        transformed_offset = transform_cursor_delta(
            raw_offset, self.vertical_gain, self.down_gain
        )
        horizontal_zone = min(
            max(
                self.recovery_horizontal_deadzone
                * self.HEAD_GESTURE_HORIZONTAL_ZONE_MULTIPLIER,
                self.HEAD_GESTURE_MIN_HORIZONTAL_ZONE,
            ),
            self.HEAD_GESTURE_MAX_HORIZONTAL_ZONE,
        )
        vertical_zone = min(
            max(
                self.recovery_vertical_deadzone
                * self.HEAD_GESTURE_VERTICAL_ZONE_MULTIPLIER,
                self.HEAD_GESTURE_MIN_VERTICAL_ZONE,
            ),
            self.HEAD_GESTURE_MAX_VERTICAL_ZONE,
        )
        position_is_safe = bool(
            abs(raw_offset[0]) <= horizontal_zone
            and abs(transformed_offset[1]) <= vertical_zone
        )
        pose = control_point - center
        motion_is_stable = False
        if (
            self._head_gesture_last_at is not None
            and self._head_gesture_last_center is not None
            and self._head_gesture_last_pose is not None
            and self._head_gesture_last_scale is not None
        ):
            dt = sample_at - self._head_gesture_last_at
            if 0.0 < dt <= self.HEAD_GESTURE_MAX_SAMPLE_GAP:
                translation_speed = float(
                    np.linalg.norm(center - self._head_gesture_last_center) / dt
                )
                pose_speed = float(
                    np.linalg.norm(pose - self._head_gesture_last_pose) / dt
                )
                scale_speed = abs(
                    math.log(face_scale / self._head_gesture_last_scale)
                ) / dt
                motion_is_stable = bool(
                    math.isfinite(translation_speed)
                    and math.isfinite(pose_speed)
                    and math.isfinite(scale_speed)
                    and translation_speed
                    <= self.HEAD_GESTURE_MAX_TRANSLATION_SPEED
                    and pose_speed <= self.HEAD_GESTURE_MAX_POSE_SPEED
                    and scale_speed <= self.HEAD_GESTURE_MAX_SCALE_SPEED
                )

        self._head_gesture_last_at = sample_at
        self._head_gesture_last_center = center.copy()
        self._head_gesture_last_pose = pose.copy()
        self._head_gesture_last_scale = face_scale
        if not position_is_safe or not motion_is_stable:
            self._head_gesture_stable_since = None
            return False
        if self._head_gesture_stable_since is None:
            self._head_gesture_stable_since = sample_at
            return False
        return bool(
            sample_at - self._head_gesture_stable_since
            >= self.HEAD_GESTURE_SETTLE_SECONDS
        )

    def update(
        self,
        frame: FaceGestureFrame,
        now: float,
        action_clock: Optional[Callable[[], float]] = None,
        external_action_allowed: Optional[Callable[[], bool]] = None,
    ) -> GestureUpdate:
        def external_actions_open() -> bool:
            if external_action_allowed is None:
                return True
            try:
                return bool(external_action_allowed())
            except Exception:
                return False

        returning_after_loss = self.face_missing_since is not None
        self.face_missing_since = None
        self.tracking_issue = None

        if self.manual_paused:
            self.control_state = self.MANUAL_PAUSED
            self.status_message = self.MANUAL_PAUSED
            return GestureUpdate([])

        if self.calibration_pending:
            self.control_state = self.CALIBRATING
            attempt = self.calibration.add(frame)
            self.status_message = f"CALIBRATING {self.calibration_progress}/24"
            if attempt is None:
                return GestureUpdate([])
            if attempt.unstable:
                self.status_message = "CALIBRATION UNSTABLE - HOLD STILL"
                return GestureUpdate([])
            assert attempt.result is not None
            self.status_message = "CALIBRATION READY"
            return GestureUpdate([], attempt.result)

        assert self.baseline is not None
        flags = self._gesture_flags(frame)
        if returning_after_loss or self.control_state in (self.RECOVERING, self.PAUSED):
            self.control_state = self.RECOVERING
            self.reset_transient_state()
            head_is_neutral = self._head_position_is_neutral(frame)
            if flags["neutral"] and head_is_neutral:
                self.recovery_valid_frames += 1
            else:
                self.recovery_valid_frames = 0
            self.status_message = (
                f"RECOVERING {self.recovery_valid_frames}/{self.RECOVERY_FRAMES}"
                if head_is_neutral
                else f"RECOVERING 0/{self.RECOVERY_FRAMES} - CENTER HEAD"
            )
            if self.recovery_valid_frames >= self.RECOVERY_FRAMES:
                self.control_state = self.ACTIVE
                self.status_message = "ACTIVE"
                self.recovery_valid_frames = 0
            # The frame that completes recovery is still action-free.
            return GestureUpdate([])

        if not self.armed:
            return GestureUpdate([])

        if self.status_message == "CALIBRATED":
            self.status_message = "ACTIVE"

        events: list[str] = []
        head_is_stable_for_holds = self._head_is_stable_for_hold_gestures(
            frame, now
        )
        self._update_voice_eye_release(flags["both_open"], now)
        if self.voice_enabled and self.eye_voice_trigger_enabled:
            eye_hold_is_active = bool(
                now >= self.voice_cooldown_until
                and not self.voice_eye_release_required
                and head_is_stable_for_holds
                and flags["both_closed"]
            )
            if self.voice_eye_hold.update(eye_hold_is_active, now):
                self.release_drag("음성 입력 시작")
                self.triple_quick_blink.reset()
                self.mouth_hold = HoldGesture(
                    0.70, self.HEAD_GESTURE_MAX_SAMPLE_GAP
                )
                self.brow_hold = HoldGesture(
                    0.50, self.HEAD_GESTURE_MAX_SAMPLE_GAP
                )
                self._require_voice_eye_release()
                events.append("VOICE START")
                return GestureUpdate(events, allow_external_actions=True)
        else:
            self.voice_eye_hold.update(False, now)

        if self.mouth_hold.update(
            flags["mouth_o"] and head_is_stable_for_holds, now
        ):
            requested_scroll_mode = not self.scroll_mode
            if requested_scroll_mode and not _mouse_input_access_allowed(
                self.mouse
            ):
                self.scroll_mode = False
                self.scroll_input.stop()
                self.scroll_remainder = 0.0
                events.append("INPUT PERMISSION REQUIRED")
                requested_scroll_mode = False
            else:
                self.scroll_mode = requested_scroll_mode
            self.scroll_remainder = 0.0
            self.last_scroll_time = now
            if self.scroll_mode:
                self.scroll_input.start(frame.control_point[1])
                self.release_drag("스크롤 모드 활성화")
                events.append("SCROLL ON")
            elif "INPUT PERMISSION REQUIRED" not in events:
                self.scroll_input.stop()
                events.append("SCROLL OFF")

        # Pitching the head upward can enlarge Vision's projected eye-to-brow
        # gap.  Accrue the brow hold only after the same near-center, settled
        # head check used by the other hold gestures.
        brow_hold_is_active = bool(
            flags["brows_up"] and head_is_stable_for_holds
        )
        if not self.scroll_mode and self.brow_hold.update(
            brow_hold_is_active, now
        ):
            if self.drag_active:
                self.release_drag()
                events.append("DRAG OFF")
            else:
                # Record intent first so partial mouseDown failures are still
                # visible to the unconditional cleanup release path.
                self.drag_active = True
                if not external_actions_open():
                    self.drag_active = False
                else:
                    mouse_down_result = self.mouse.mouse_down()
                    if mouse_down_result is False:
                        self.drag_active = False
                    else:
                        events.append("DRAG ON")
        elif self.scroll_mode:
            self.brow_hold.update(False, now)

        if (
            not self.scroll_mode
            and not self.drag_active
            and not self.voice_eye_release_required
        ):
            blink_action = self.triple_quick_blink.update(
                flags["both_closed"], flags["both_open"], now
            )
            if blink_action == "click":
                if external_actions_open() and self.mouse.click():
                    events.append("LEFT CLICK")
            elif blink_action == "double_click":
                # The two clicks are admitted independently. The main loop
                # checks P/Q, the global gate, and face freshness before the
                # second click instead of blocking inside one PyAutoGUI call.
                try:
                    point = tuple(map(int, self.mouse.position()))
                except Exception:
                    point = None
                if (
                    point is not None
                    and external_actions_open()
                    and self.mouse.double_click_phase_at(*point, 1)
                ):
                    try:
                        click_completed_at = float(
                            action_clock() if action_clock is not None else now
                        )
                    except Exception:
                        click_completed_at = float("nan")
                    if math.isfinite(click_completed_at):
                        self.pending_second_click_at = click_completed_at + 0.07
                        self.pending_double_click_point = point
                        self.pending_double_click_grace_until = (
                            click_completed_at + 0.16
                        )
                    else:
                        self.pending_second_click_at = None
                        self.pending_double_click_point = None
                        self.pending_double_click_grace_until = None
        else:
            self.triple_quick_blink.reset()

        if self.scroll_mode:
            # Face continuity accepts gaps up to 0.25 s. Preserve elapsed-time
            # scroll speed throughout that same valid window instead of losing
            # motion below 10 FPS.
            dt = min(max(now - (self.last_scroll_time or now), 0.0), 0.25)
            self.last_scroll_time = now
            displacement = self.scroll_input.update(frame.control_point[1])
            if displacement:
                intensity = min(
                    (abs(displacement) - self.scroll_input.hysteresis.stop_deadzone) / 0.12,
                    1.0,
                )
                ticks_per_second = scroll_ticks_per_second(
                    intensity,
                    self.scroll_speed,
                )
                # Positive screen Y is down; PyAutoGUI uses negative ticks for down.
                self.scroll_remainder += -np.sign(displacement) * ticks_per_second * dt
                ticks = int(self.scroll_remainder)
                if ticks:
                    if not external_actions_open():
                        self.scroll_remainder = 0.0
                    elif self.mouse.scroll(ticks) is False:
                        self.scroll_mode = False
                        self.scroll_input.stop()
                        self.scroll_remainder = 0.0
                        events.append(
                            "INPUT PERMISSION REQUIRED"
                            if not _mouse_input_access_allowed(self.mouse)
                            else "SCROLL OFF"
                        )
                    else:
                        self.scroll_remainder -= ticks
        return GestureUpdate(events, allow_external_actions=True)

    def update_voice_activation_only(
        self,
        frame: FaceGestureFrame,
        now: float,
    ) -> GestureUpdate:
        """Allow only the long eye-close voice gesture while an AX prompt is open.

        Candidate selection and consequential-action confirmation freeze all
        pointer, blink, scroll, and drag side effects.  This narrow path lets
        the user answer the prompt again by voice if automatic follow-up
        listening was unavailable.
        """
        self.face_missing_since = None
        self.tracking_issue = None
        if self.manual_paused or self.calibration_pending or not self.armed:
            self.reset_transient_state("화면 선택 대기")
            return GestureUpdate([])
        flags = self._gesture_flags(frame)
        head_is_stable = self._head_is_stable_for_hold_gestures(frame, now)
        self._update_voice_eye_release(flags["both_open"], now)
        self.mouth_hold.update(False, now)
        self.brow_hold.update(False, now)
        self.triple_quick_blink.reset()
        if not self.voice_enabled or not self.eye_voice_trigger_enabled:
            self.voice_eye_hold.update(False, now)
            return GestureUpdate([])
        eye_hold_is_active = bool(
            now >= self.voice_cooldown_until
            and not self.voice_eye_release_required
            and head_is_stable
            and flags["both_closed"]
        )
        if not self.voice_eye_hold.update(eye_hold_is_active, now):
            return GestureUpdate([])
        self.release_drag("화면 선택 음성 입력")
        self._require_voice_eye_release()
        return GestureUpdate(["VOICE START"], allow_external_actions=True)


def clamp_synthesized_cursor_target(
    position: np.ndarray,
    screen_width: int,
    screen_height: int,
    fail_safe_points: Optional[Any] = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Keep head-generated motion at the edge without entering a corner stop.

    Normal edge coordinates remain available. Only an exact PyAutoGUI
    fail-safe point produced by head motion is nudged one pixel inward; direct
    mouse actions and physical-mouse corner detection keep their existing
    emergency behavior.
    """
    width = max(1, int(screen_width))
    height = max(1, int(screen_height))
    clipped = np.array(position, dtype=float, copy=True)
    clipped[0] = np.clip(clipped[0], 0, width - 1)
    clipped[1] = np.clip(clipped[1], 0, height - 1)
    target = (int(clipped[0]), int(clipped[1]))
    try:
        guarded = {
            (int(round(float(point[0]))), int(round(float(point[1]))))
            for point in (
                pyautogui.FAILSAFE_POINTS
                if fail_safe_points is None
                else fail_safe_points
            )
        }
    except Exception:
        guarded = {(0, 0)}
    if target not in guarded or width < 3 or height < 3:
        return clipped, target
    x, y = target
    if x <= 0:
        x = 1
    elif x >= width - 1:
        x = width - 2
    if y <= 0:
        y = 1
    elif y >= height - 1:
        y = height - 2
    safe_target = (x, y)
    if safe_target in guarded:
        safe_target = (width // 2, height // 2)
    clipped[:] = safe_target
    return clipped, safe_target


@dataclass
class CursorController:
    screen_width: int
    screen_height: int
    sensitivity: float
    smoothing: float
    mouse: Any
    profile_store: CalibrationProfileStore
    vertical_gain: float
    down_gain: float
    vertical_deadzone: float
    vertical_stop_deadzone: float
    horizontal_deadzone: float = 0.020
    horizontal_stop_deadzone: float = 0.018
    braking: float = 1.0
    max_offset: float = 0.12
    precision_speed_fraction: float = DEFAULT_PRECISION_SPEED_FRACTION
    cursor: Optional[np.ndarray] = None
    velocity: Optional[np.ndarray] = None
    last_time: Optional[float] = None
    motion_started_at: Optional[np.ndarray] = None
    motion_direction: Optional[np.ndarray] = None
    precision_delay: float = DEFAULT_PRECISION_DELAY
    acceleration_time: float = DEFAULT_ACCELERATION_TIME
    hold_acceleration_time: float = DEFAULT_HOLD_ACCELERATION_TIME
    adaptive_response: bool = True
    position_observer: Optional[Callable[[float, float, float], None]] = None
    motion_observer: Optional[Callable[[float, float, bool], None]] = None

    def __post_init__(self) -> None:
        if (
            not math.isfinite(float(self.hold_acceleration_time))
            or self.hold_acceleration_time <= 0.0
        ):
            raise ValueError("hold_acceleration_time must be positive")
        self._active_profile: Optional[CalibrationResult] = None
        self.horizontal_hysteresis = AxisHysteresis(
            self.horizontal_deadzone, self.horizontal_stop_deadzone
        )
        self.vertical_hysteresis = AxisHysteresis(
            self.vertical_deadzone, self.vertical_stop_deadzone
        )
        self._adaptive_peak_delta = np.zeros(2, dtype=float)
        self._adaptive_peak_direction = np.zeros(2, dtype=float)
        self._adaptive_peak_at = -math.inf
        self._adaptive_neutral_started_at: Optional[float] = None
        self._adaptive_neutral_window: deque[np.ndarray] = deque(maxlen=15)

    def consume_adaptive_motion_peak(
        self,
        *,
        now: Optional[float] = None,
        max_age: float = 4.0,
    ) -> Optional[tuple[float, float]]:
        """Return one recent signed movement envelope, never raw samples."""
        sampled_at = float(time.monotonic() if now is None else now)
        peak = np.array(self._adaptive_peak_delta, dtype=float, copy=True)
        age = sampled_at - float(self._adaptive_peak_at)
        self._adaptive_peak_delta.fill(0.0)
        self._adaptive_peak_direction.fill(0.0)
        self._adaptive_peak_at = -math.inf
        if (
            not math.isfinite(age)
            or age < 0.0
            or age > max(float(max_age), 0.0)
            or not np.any(np.abs(peak) > 0.0)
        ):
            return None
        return float(peak[0]), float(peak[1])

    @property
    def center(self) -> Optional[np.ndarray]:
        profile = self.profile_store.active
        return None if profile is None else profile.center

    def prepare_profile_commit(self, result: CalibrationResult) -> tuple[Any, ...]:
        """Prepare every fallible value before the shared live profile changes."""
        return (
            np.array(self.mouse.position(), dtype=float),
            np.zeros(2, dtype=float),
            np.zeros(2, dtype=float),
            np.zeros(2, dtype=float),
            time.monotonic(),
        )

    def finish_profile_commit(
        self, result: CalibrationResult, prepared: tuple[Any, ...]
    ) -> None:
        (self.cursor, self.velocity, self.motion_started_at,
         self.motion_direction, self.last_time) = prepared
        self._active_profile = result
        self.horizontal_hysteresis.reset()
        self.vertical_hysteresis.reset()
        self._adaptive_peak_delta.fill(0.0)
        self._adaptive_peak_direction.fill(0.0)
        self._adaptive_peak_at = -math.inf
        self._adaptive_neutral_started_at = None
        self._adaptive_neutral_window.clear()

    def stop(
        self,
        reacquire_position: bool = False,
        *,
        preserve_adaptive_peak: bool = False,
    ) -> None:
        if self.velocity is not None:
            self.velocity.fill(0.0)
        if self.motion_started_at is not None:
            self.motion_started_at.fill(0.0)
        if self.motion_direction is not None:
            self.motion_direction.fill(0.0)
        self.horizontal_hysteresis.reset()
        self.vertical_hysteresis.reset()
        self._adaptive_neutral_started_at = None
        self._adaptive_neutral_window.clear()
        if not preserve_adaptive_peak:
            self._adaptive_peak_delta.fill(0.0)
            self._adaptive_peak_direction.fill(0.0)
            self._adaptive_peak_at = -math.inf
        if reacquire_position:
            # The user may move a physical mouse while paused. Reading the real
            # pointer on the first resumed move prevents a stale-position jump.
            self.cursor = None
        self.last_time = time.monotonic()

    def move(
        self,
        tracking_point: np.ndarray,
        *,
        observe_adaptation: bool = True,
    ) -> None:
        profile = self.profile_store.active
        if profile is None or profile is not self._active_profile:
            return
        now = time.monotonic()
        # Match the face-continuity window so low preview/analysis FPS does not
        # accelerate the velocity clock while under-integrating cursor distance.
        dt = min(max(now - (self.last_time or now), 0.001), 0.25)
        self.last_time = now
        raw_delta = tracking_point - profile.center
        transformed_delta = transform_cursor_delta(
            raw_delta, self.vertical_gain, self.down_gain
        )
        horizontal_delta = self.horizontal_hysteresis.filter(raw_delta[0])
        vertical_delta = transformed_delta[1]
        vertical_delta = self.vertical_hysteresis.filter(vertical_delta)
        delta = np.array([horizontal_delta, vertical_delta], dtype=float)
        axis_active = bool(horizontal_delta != 0.0 or vertical_delta != 0.0)
        if not observe_adaptation:
            self._adaptive_peak_delta.fill(0.0)
            self._adaptive_peak_direction.fill(0.0)
            self._adaptive_peak_at = -math.inf
            self._adaptive_neutral_started_at = None
            self._adaptive_neutral_window.clear()
        else:
            if axis_active:
                filtered_axes = (horizontal_delta, vertical_delta)
                for axis in range(2):
                    if filtered_axes[axis] == 0.0:
                        continue
                    raw_direction = float(np.sign(raw_delta[axis]))
                    if (
                        raw_direction != 0.0
                        and self._adaptive_peak_direction[axis] != 0.0
                        and raw_direction
                        != self._adaptive_peak_direction[axis]
                    ):
                        self._adaptive_peak_delta[axis] = 0.0
                    if raw_direction != 0.0:
                        self._adaptive_peak_direction[axis] = raw_direction
                    if (
                        abs(float(raw_delta[axis]))
                        > abs(float(self._adaptive_peak_delta[axis]))
                    ):
                        self._adaptive_peak_delta[axis] = float(
                            raw_delta[axis]
                        )
                self._adaptive_peak_at = now
            elif now - float(self._adaptive_peak_at) > 4.0:
                self._adaptive_peak_delta.fill(0.0)
                self._adaptive_peak_direction.fill(0.0)
                self._adaptive_peak_at = -math.inf
            neutral_candidate = bool(
                not axis_active
                and abs(float(raw_delta[0])) <= 0.012
                and abs(float(raw_delta[1])) <= 0.006
            )
            if neutral_candidate:
                if self._adaptive_neutral_started_at is None:
                    self._adaptive_neutral_started_at = now
                    self._adaptive_neutral_window.clear()
                self._adaptive_neutral_window.append(
                    np.array(raw_delta, dtype=float, copy=True)
                )
                stable_neutral = bool(
                    now - self._adaptive_neutral_started_at >= 0.25
                    and len(self._adaptive_neutral_window) >= 4
                )
            else:
                self._adaptive_neutral_started_at = None
                self._adaptive_neutral_window.clear()
                stable_neutral = False
            if self.motion_observer is not None:
                try:
                    observed_delta = np.array(
                        raw_delta,
                        dtype=float,
                        copy=True,
                    )
                    if stable_neutral:
                        observed_delta -= np.median(
                            np.stack(tuple(self._adaptive_neutral_window)),
                            axis=0,
                        )
                    self.motion_observer(
                        float(observed_delta[0]),
                        float(observed_delta[1]),
                        stable_neutral,
                    )
                except Exception:
                    # Personalization is advisory and must never affect control.
                    pass

        # Relative control: webcam/face-detector jitter around center falls in
        # the deadzone. Outside it, a small head turn produces continuous motion.

        # Y gain is applied before hysteresis so a small screen-down nod crosses
        # the activation threshold earlier. Sensitivity still affects max speed only.
        effective_deadzone = np.array([
            self.horizontal_stop_deadzone,
            self.vertical_stop_deadzone,
        ])
        effective_max_offset = np.array([self.max_offset, self.max_offset * 0.6])

        distance = np.abs(delta)
        outside_deadzone = np.maximum(distance - effective_deadzone, 0.0)
        if horizontal_delta == 0.0:
            outside_deadzone[0] = 0.0
        if vertical_delta == 0.0:
            outside_deadzone[1] = 0.0
        normalized = np.clip(outside_deadzone / (effective_max_offset - effective_deadzone), 0.0, 1.0)
        direction = np.sign(delta)
        screen_size = np.array([self.screen_width, self.screen_height], dtype=float)
        maximum_speed = screen_size * 0.33 * self.sensitivity
        precision_speed = np.minimum(
            screen_size * self.precision_speed_fraction,
            maximum_speed,
        )
        target_velocity = np.zeros(2, dtype=float)

        if self.velocity is None:
            self.velocity = np.zeros(2, dtype=float)
        if self.cursor is None:
            self.cursor = np.array(self.mouse.position(), dtype=float)
        if self.motion_started_at is None:
            self.motion_started_at = np.zeros(2, dtype=float)
        if self.motion_direction is None:
            self.motion_direction = np.zeros(2, dtype=float)

        # Start slowly for precise placement. Holding the same direction first
        # waits briefly, then smoothly accelerates so a small head tilt can
        # still cross the entire screen. Each axis resets independently when it
        # returns to the deadzone or reverses direction.
        for axis in range(2):
            if outside_deadzone[axis] == 0:
                self.velocity[axis] = 0.0
                self.motion_direction[axis] = 0.0
                self.motion_started_at[axis] = 0.0
                continue

            if self.motion_direction[axis] != direction[axis]:
                self.velocity[axis] = 0.0
                self.motion_direction[axis] = direction[axis]
                self.motion_started_at[axis] = now

            held_for = now - self.motion_started_at[axis]
            (
                response,
                precision_delay,
                acceleration_time,
                immediate_ramp,
            ) = motion_adaptive_parameters(
                normalized[axis],
                self.smoothing,
                self.precision_delay,
                self.acceleration_time,
                self.adaptive_response,
            )
            ramp = np.clip(
                (held_for - precision_delay) / acceleration_time,
                0.0,
                1.0,
            )
            # Smoothstep avoids a noticeable speed jump when acceleration begins.
            ramp = ramp * ramp * (3.0 - 2.0 * ramp)
            ramp = max(float(ramp), immediate_ramp)
            base_speed = precision_speed[axis] + (
                maximum_speed[axis] - precision_speed[axis]
            ) * normalized[axis] ** 2
            initial_speed = precision_speed[axis] + (
                base_speed - precision_speed[axis]
            ) * ramp
            # Keep adding speed while the head remains in the same direction.
            # A shallow tilt starts gently; a deliberate tilt accelerates more
            # strongly.  Re-centering or reversing resets held_for above.
            active_hold_time = max(held_for - precision_delay, 0.0)
            constant_acceleration = (
                (maximum_speed[axis] - precision_speed[axis])
                / max(self.hold_acceleration_time, 1e-6)
                * (
                    DEFAULT_SHALLOW_ACCELERATION_FRACTION
                    + (1.0 - DEFAULT_SHALLOW_ACCELERATION_FRACTION)
                    * normalized[axis]
                )
            )
            speed = min(
                maximum_speed[axis],
                initial_speed + constant_acceleration * active_hold_time,
            )
            target_velocity[axis] = direction[axis] * speed
            self.velocity[axis] = apply_velocity_response(
                self.velocity[axis],
                target_velocity[axis],
                time_normalized_response(response, dt),
                time_normalized_response(self.braking, dt),
            )
            self.velocity[axis] = float(
                np.clip(
                    self.velocity[axis],
                    -maximum_speed[axis],
                    maximum_speed[axis],
                )
            )

        next_cursor, target = clamp_synthesized_cursor_target(
            self.cursor + self.velocity * dt,
            self.screen_width,
            self.screen_height,
        )
        move_admitted = self.mouse.move_to(*target)
        if move_admitted is False:
            # A global pause may close the gate between the frame update and
            # this OS call. Do not let the logical cursor advance on its own.
            self.stop(reacquire_position=True)
            return
        self.cursor = next_cursor
        if self.position_observer is not None:
            try:
                self.position_observer(
                    now,
                    float(next_cursor[0]),
                    float(next_cursor[1]),
                )
            except Exception:
                # Telemetry must never disrupt cursor control.
                pass


def commit_calibration_profile(
    result: CalibrationResult,
    store: CalibrationProfileStore,
    gestures: GestureController,
    cursor: CursorController,
) -> None:
    if gestures.profile_store is not store or cursor.profile_store is not store:
        raise ValueError("gesture and cursor controllers must share one profile store")
    prepared_cursor_state = cursor.prepare_profile_commit(result)
    # This single reference replacement exposes center and baseline together.
    store.commit(result)
    cursor.finish_profile_commit(result, prepared_cursor_state)
    gestures.finish_calibration_commit()


def cancel_voice_for_safety(voice: Any) -> bool:
    wake_stopped = True
    if bool(getattr(voice, "wake_monitoring", False)):
        try:
            wake_stopped = bool(voice.suspend_wake_word())
        except Exception as exc:
            wake_stopped = False
            debug_log(
                f"안전 정지 중 호출어 도우미 종료 실패: {exc}",
                error=True,
            )
    if not voice.listening:
        return wake_stopped
    try:
        voice.cancel_listening()
        return wake_stopped
    except Exception as exc:
        debug_log(
            f"안전 정지 중 음성 도우미 종료 실패: {exc} · "
            "제어 정지 · 정리 재시도",
            error=True,
        )
        return False


def commit_voice_mode_safely(
    gestures: GestureController,
    voice: Any,
    cursor: CursorController,
    stop_event: SafetyStopEvent,
) -> tuple[bool, str]:
    """Enter voice mode only after drag and scroll input are physically quiet."""
    if gestures.enter_voice_mode():
        return True, ""
    stop_event.block_external_actions()
    gestures.request_manual_pause()
    cursor.stop(reacquire_position=True)
    voice_stopped = cancel_voice_for_safety(voice)
    return (
        False,
        (
            "마우스 버튼 해제 실패"
            if voice_stopped
            else "입력·음성 도우미 해제 실패"
        ),
    )


def voice_tracking_loss_requires_cancel(gestures: Any) -> bool:
    """Keep recording through brief detector misses; stop on a real pause."""
    return bool(
        getattr(gestures, "manual_paused", False)
        or getattr(gestures, "control_state", None)
        in {
            getattr(gestures, "PAUSED", "PAUSED"),
            getattr(gestures, "MANUAL_PAUSED", "MANUAL PAUSED"),
        }
    )


def computer_agent_blocks_cursor(computer_agent: Optional[Any]) -> bool:
    """Fail closed while the agent owns input or could not release it."""
    if computer_agent is None:
        return False
    try:
        return bool(computer_agent.cursor_output_paused)
    except Exception:
        return True


def process_corner_recovery(
    notice: CornerRecoveryNotice,
    gestures: GestureController,
    cursor: CursorController,
    stop_event: SafetyStopEvent,
    voice: Any,
    screen_assistant: Optional[Any] = None,
) -> str:
    """Convert one corner notice into a recoverable, action-free UI state."""
    stop_event.block_external_actions()
    assistant_cancelled = True
    if screen_assistant is not None:
        try:
            screen_assistant.cancel_current()
        except Exception as exc:
            assistant_cancelled = False
            debug_log(
                f"모서리 복구 · 화면 분석 취소 경고: {exc}", error=True
            )
    cursor.stop(reacquire_position=True)
    try:
        gestures.enter_corner_recovery(
            notice.mouse_button_released,
            notice.position_ready,
        )
    except Exception as exc:
        # Keep the program alive and the action gate closed.  The logical drag
        # remains set so a later R/C or final cleanup can retry the release.
        gestures.enter_corner_cleanup_failure()
        debug_log(f"모서리 복구 · 입력 해제 재시도 필요: {exc}", error=True)
    voice_cancelled = cancel_voice_for_safety(voice)
    if not assistant_cancelled or not voice_cancelled:
        # A helper that may still own a microphone/screen workflow must be
        # explicitly cleaned up before automatic recovery can continue.
        gestures.request_manual_pause()
    stop_event.acknowledge_recoverable_transition()
    return (
        "CORNER RECOVERY"
        if gestures.corner_position_ready
        else "CORNER RECOVERY FAILED"
    )


def prepare_corner_resume_position(
    gestures: GestureController,
    mouse: PyAutoGuiMouse,
) -> bool:
    """Revalidate the real pointer and any held drag before corner recovery."""
    if not gestures.corner_recovery_active:
        return True
    if not mouse.pointer_outside_fail_safe():
        gestures.corner_position_ready = False
        gestures.status_message = "CORNER RECOVERY - MOVE POINTER"
        return False
    if gestures.drag_active and not gestures.release_drag("모서리 복구"):
        gestures.corner_position_ready = False
        gestures.corner_input_release_failed = True
        gestures.status_message = "CORNER RECOVERY - INPUT RELEASE FAILED"
        return False
    gestures.corner_input_release_failed = False
    gestures.corner_position_ready = True
    return True


def process_calibration_request(
    current_face_valid: bool,
    gestures: GestureController,
    cursor: CursorController,
    voice: Any,
    mouse: PyAutoGuiMouse,
    stop_event: SafetyStopEvent,
) -> tuple[bool, str]:
    """Start C-key calibration only after all recoverable inputs are quiet."""
    stop_event.block_external_actions()
    cursor.stop(reacquire_position=True)
    if not cancel_voice_for_safety(voice):
        gestures.request_manual_pause()
        return False, "CONTROL PAUSED - VOICE CLEANUP"
    if (
        gestures.corner_recovery_active
        and not prepare_corner_resume_position(gestures, mouse)
    ):
        return False, "CORNER RECOVERY FAILED"
    if gestures.corner_recovery_active and gestures.manual_paused:
        started = gestures.start_corner_calibration(current_face_valid)
    else:
        started = gestures.start_calibration(current_face_valid)
    return (
        (True, "CALIBRATION STARTED")
        if started
        else (False, gestures.status_message)
    )


def finish_voice_interaction(
    now: float,
    current_face_valid: bool,
    gestures: GestureController,
    cursor: CursorController,
    stop_event: SafetyStopEvent,
) -> bool:
    """End listening and immediately restore fresh tracking without overriding pause."""
    cursor.stop(reacquire_position=True)
    if stop_event.is_set() or gestures.manual_paused:
        gestures.voice_finished(now)
        return False

    if not current_face_valid:
        stop_event.block_external_actions()
        if gestures.control_state == gestures.ACTIVE:
            gestures.tracking_delayed(now)
        gestures.voice_finished(now)
        return False

    if not gestures.armed:
        # A face may have returned without completing RECOVERY_FRAMES.  Do not
        # let a late/cancelled screen-assistant result bypass that safety state.
        stop_event.block_external_actions()
        gestures.voice_finished(now)
        return False

    prepared = False

    def prepare_resume() -> bool:
        nonlocal prepared
        prepared = gestures.resume_after_voice(True)
        if prepared:
            # resume_after_voice resets transient state, so apply cooldown last.
            gestures.voice_finished(now)
        return prepared

    # Pause admission and the ACTIVE transition share one lock.  A queued
    # global pause therefore wins before any visible state is rewritten.
    completed = stop_event.complete_pause_recovery_with(prepare_resume)
    if not prepared:
        gestures.voice_finished(now)
    return completed


def process_manual_pause_toggles(
    toggle_count: int,
    current_face_valid: bool,
    gestures: GestureController,
    cursor: CursorController,
    voice: Any,
) -> list[str]:
    events: list[str] = []
    for _ in range(toggle_count):
        cursor.stop(reacquire_position=True)
        if gestures.manual_paused:
            if not cancel_voice_for_safety(voice):
                events.append("CONTROL PAUSED - VOICE CLEANUP")
                continue
            if gestures.request_manual_resume(current_face_valid):
                events.append("RECOVERY STARTED")
            else:
                events.append(gestures.status_message)
        else:
            gestures.request_manual_pause()
            if cancel_voice_for_safety(voice):
                events.append("CONTROL PAUSED")
            else:
                events.append("CONTROL PAUSED - VOICE CLEANUP")
    return events


def process_corner_aware_pause_toggles(
    toggle_count: int,
    current_face_valid: bool,
    gestures: GestureController,
    cursor: CursorController,
    voice: Any,
    mouse: PyAutoGuiMouse,
    stop_event: SafetyStopEvent,
) -> list[str]:
    """Apply local/global pause toggles without bypassing corner recovery."""
    if (
        toggle_count > 0
        and gestures.corner_recovery_active
        and gestures.manual_paused
        and not prepare_corner_resume_position(gestures, mouse)
    ):
        stop_event.block_external_actions()
        cursor.stop(reacquire_position=True)
        cancel_voice_for_safety(voice)
        return ["CORNER RECOVERY FAILED"]
    return process_manual_pause_toggles(
        toggle_count,
        current_face_valid,
        gestures,
        cursor,
        voice,
    )


def process_local_pause_request(
    stop_event: SafetyStopEvent,
    current_face_valid: bool,
    gestures: GestureController,
    cursor: CursorController,
    voice: Any,
) -> list[str]:
    """Make local P idempotent so OS key-repeat cannot accidentally resume."""
    if gestures.manual_paused:
        stop_event.block_external_actions()
        cursor.stop(reacquire_position=True)
        return ["CONTROL PAUSED - PRESS R TO RESUME"]
    stop_event.request_pause_toggle()
    return process_manual_pause_toggles(
        stop_event.consume_pause_toggles(),
        current_face_valid,
        gestures,
        cursor,
        voice,
    )


def adaptive_target_distance(
    anchor: tuple[float, float],
    candidate: Any,
) -> Optional[float]:
    """Return point-to-target distance without retaining either coordinate."""
    try:
        point_x, point_y = map(float, anchor)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(value) for value in (point_x, point_y)):
        return None
    frame = getattr(candidate, "screen_frame", None)
    if frame is not None:
        try:
            left, top, width, height = map(float, frame)
        except (TypeError, ValueError, OverflowError):
            frame = None
        else:
            if (
                all(
                    math.isfinite(value)
                    for value in (left, top, width, height)
                )
                and width >= 0.0
                and height >= 0.0
            ):
                nearest_x = min(max(point_x, left), left + width)
                nearest_y = min(max(point_y, top), top + height)
                return math.hypot(point_x - nearest_x, point_y - nearest_y)
    try:
        center_x, center_y = map(float, candidate.center_screen)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(value) for value in (center_x, center_y)):
        return None
    return math.hypot(center_x - point_x, center_y - point_y)


def execute_screen_assistant_result(
    result: Any,
    now: float,
    face_is_fresh: bool,
    gestures: GestureController,
    cursor: CursorController,
    mouse: PyAutoGuiMouse,
    stop_event: SafetyStopEvent,
    max_age: float,
    max_cursor_drift: float,
    after_move_validator: Optional[Callable[[Any], Any]] = None,
    final_stop_check: Optional[Callable[[], bool]] = None,
    final_face_check: Optional[Callable[[], bool]] = None,
    final_clock: Optional[Callable[[], float]] = None,
    between_click_validator: Optional[Callable[[Any], Any]] = None,
    inter_click_wait: Optional[Callable[[float], Any]] = None,
    inter_click_clock: Optional[Callable[[], float]] = None,
    max_inter_click_interval: float = 0.45,
    accessibility_executor: Optional[Callable[[Any], Any]] = None,
) -> tuple[str, str, bool]:
    """Execute one activation; a file-item open uses two gated clicks.

    The two clicks are intentionally separate instead of using
    ``pyautogui.doubleClick``.  This leaves a 75 ms stop/pause window and lets
    us recheck face freshness, age, pointer position, window, and AX identity
    before the second click.  Native click states 1 then 2 let Finder/AppKit
    recognize the pair without an intervening synthetic mouseMoved event.
    """
    executed = False
    latest_face_is_fresh = bool(face_is_fresh)
    click_interval_clock = inter_click_clock or time.monotonic
    first_click_completed_at: Optional[float] = None
    detail = str(result.message or "화면 명령 결과 없음")
    event = {
        "described": "SCREEN DESCRIBED",
        "clarify": "SCREEN CLARIFY",
        "noop": "SCREEN NOOP",
        "cancelled": "SCREEN CANCELLED",
        "error": "SCREEN ERROR",
        "rejected": "SCREEN REJECTED",
    }.get(result.status, "SCREEN REJECTED")

    def final_safety_error(
        validated_result: Any,
        *,
        second_click: bool,
    ) -> Optional[str]:
        nonlocal latest_face_is_fresh
        phase = "두 번째 클릭" if second_click else "클릭"
        if final_stop_check is not None and final_stop_check():
            return f"일시정지 감지 · {phase} 취소"
        try:
            if final_face_check is not None:
                latest_face_is_fresh = bool(final_face_check())
            final_now = (
                float(final_clock())
                if final_clock is not None
                else float(now)
            )
        except Exception as exc:
            return f"{phase} 직전 안전 상태 확인 실패: {exc}"
        capture = validated_result.observation.capture
        final_age = final_now - float(capture.captured_at)
        if (
            not math.isfinite(final_age)
            or final_age < 0
            or final_age > max_age
        ):
            return f"화면 분석 만료 · {phase} 취소"
        if (
            stop_event.is_set()
            or stop_event.external_actions_blocked()
            or gestures.manual_paused
            or not gestures.armed
            or not latest_face_is_fresh
        ):
            return f"안전 상태 변경 · {phase} 취소"
        try:
            final_cursor = tuple(map(float, mouse.position()))
        except Exception as exc:
            return f"{phase} 직전 커서 위치 확인 실패: {exc}"
        expected_cursor = (
            tuple(
                validated_result.observation.capture.safety_anchor
                or validated_result.observation.capture.anchor
            )
            if direct_accessibility
            else decision.point
        )
        permitted_drift = max_cursor_drift if direct_accessibility else 3.0
        if math.hypot(
            final_cursor[0] - expected_cursor[0],
            final_cursor[1] - expected_cursor[1],
        ) > permitted_drift:
            return f"커서 재이동 · {phase} 취소"
        return None

    def run_accessibility_action(validated_result: Any) -> tuple[bool, str]:
        if accessibility_executor is None:
            return False, "접근성 직접 실행기 없음"
        admitted, accessibility_decision = run_if_not_stopped(
            stop_event,
            lambda: accessibility_executor(validated_result),
        )
        if not admitted or accessibility_decision is None:
            return False, "일시/비상 정지 · 접근성 동작 차단"
        allowed = bool(getattr(accessibility_decision, "allowed", False))
        message = str(
            getattr(
                accessibility_decision,
                "message",
                "접근성 동작 실패",
            )
        )
        return allowed, message

    def run_coordinate_click(click_state: Optional[int] = None) -> bool:
        if click_state is None:
            return bool(mouse.click_at(*decision.point))
        native_phase = getattr(mouse, "double_click_phase_at", None)
        if not callable(native_phase):
            return False
        return bool(native_phase(*decision.point, click_state))

    try:
        if result.status != "ready":
            return event, detail, False
        intent = parse_allowlisted_low_risk_intent(
            str(getattr(result, "command", "") or "")
        )
        activation = str(getattr(result, "activation", "click") or "click")
        direct_accessibility = activation == "accessibility"
        file_item_open = bool(
            activation == "double_click"
            or (
            intent is not None
            and intent.kind == "file_item"
            and intent.action == "open"
            )
        )
        if direct_accessibility and accessibility_executor is None:
            return (
                "SCREEN REJECTED",
                "접근성 직접 실행기 없음",
                False,
            )
        post_event_check = getattr(mouse, "post_event_access_allowed", None)
        if (
            not direct_accessibility
            and callable(post_event_check)
            and not post_event_check()
        ):
            return (
                "SCREEN REJECTED",
                "손쉬운 사용 입력 합성 권한 없음",
                False,
            )
        if file_item_open and (
            after_move_validator is None
            or between_click_validator is None
        ):
            return (
                "SCREEN REJECTED",
                "파일 열기 · 두 번째 클릭 재검증 불가",
                False,
            )
        if (
            stop_event.is_set()
            or stop_event.external_actions_blocked()
            or gestures.manual_paused
            or not gestures.armed
            or not face_is_fresh
        ):
            return "SCREEN REJECTED", "안전 상태 불충족 · 클릭 취소", False
        try:
            current_cursor = tuple(map(float, mouse.position()))
        except Exception as exc:
            return "SCREEN REJECTED", f"현재 커서 위치 확인 실패: {exc}", False
        decision = decide_screen_action(
            result,
            now,
            current_cursor,
            max_age,
            max_cursor_drift,
        )
        if not decision.allowed or decision.point is None:
            return "SCREEN REJECTED", decision.message, False
        validated_result = result
        if after_move_validator is not None:
            if not direct_accessibility and not mouse.move_to(*decision.point):
                return "SCREEN REJECTED", "대상 커서 이동 실패", False
            validated_result = after_move_validator(result)
            if validated_result.status != "ready":
                return (
                    "SCREEN REJECTED",
                    str(validated_result.message or "클릭 전 화면 변경"),
                    False,
                )
            safety_error = final_safety_error(
                validated_result,
                second_click=False,
            )
            if safety_error is not None:
                return "SCREEN REJECTED", safety_error, False
            # Send the checked coordinate through the same stop-gated mouse
            # boundary. A physical move after validation cannot redirect the
            # event to an unrelated current location.
            if direct_accessibility:
                executed, accessibility_message = run_accessibility_action(
                    validated_result
                )
                if not executed:
                    return (
                        "SCREEN REJECTED",
                        accessibility_message,
                        False,
                    )
            else:
                executed = run_coordinate_click(1 if file_item_open else None)
        else:
            if direct_accessibility:
                executed, accessibility_message = run_accessibility_action(
                    validated_result
                )
                if not executed:
                    return (
                        "SCREEN REJECTED",
                        accessibility_message,
                        False,
                    )
            else:
                executed = run_coordinate_click(1 if file_item_open else None)
        if not executed:
            return "SCREEN REJECTED", "일시/비상 정지 · 클릭 차단", False
        if direct_accessibility:
            return (
                "SCREEN CLICK",
                f"{decision.message} (AX 동작 전송 · 결과 미확인)",
                True,
            )
        if file_item_open:
            try:
                first_click_completed_at = float(click_interval_clock())
            except Exception as exc:
                return (
                    "SCREEN REJECTED",
                    f"파일 선택 완료 · 더블클릭 시간 확인 실패 · 열기 취소: {exc}",
                    False,
                )
            try:
                if inter_click_wait is not None:
                    inter_click_wait(0.075)
                else:
                    stop_event.wait(0.075)
            except Exception as exc:
                return (
                    "SCREEN REJECTED",
                    f"파일 선택 완료 · 두 번째 클릭 대기 실패 · 열기 취소: {exc}",
                    False,
                )
            safety_error = final_safety_error(
                validated_result,
                second_click=True,
            )
            if safety_error is not None:
                return (
                    "SCREEN REJECTED",
                    f"파일 선택 완료 · {safety_error} · 열기 취소",
                    False,
                )
            second_click_result = between_click_validator(validated_result)
            if second_click_result.status != "ready":
                return (
                    "SCREEN REJECTED",
                    str(
                        second_click_result.message
                        or "첫 클릭 후 파일 항목 변경 · 열기 취소"
                    ),
                    False,
                )
            safety_error = final_safety_error(
                second_click_result,
                second_click=True,
            )
            if safety_error is not None:
                return (
                    "SCREEN REJECTED",
                    f"파일 선택 완료 · {safety_error} · 열기 취소",
                    False,
                )
            try:
                inter_click_elapsed = (
                    float(click_interval_clock()) - first_click_completed_at
                )
            except Exception as exc:
                return (
                    "SCREEN REJECTED",
                    f"파일 선택 완료 · 더블클릭 시간 확인 실패 · 열기 취소: {exc}",
                    False,
                )
            if (
                not math.isfinite(inter_click_elapsed)
                or inter_click_elapsed < 0
                or inter_click_elapsed > max_inter_click_interval
            ):
                return (
                    "SCREEN REJECTED",
                    "파일 선택 완료 · 두 번째 클릭 검증 지연 · 열기 취소",
                    False,
                )
            if not run_coordinate_click(2):
                return (
                    "SCREEN REJECTED",
                    "일시/비상 정지 · 두 번째 클릭 차단",
                    False,
                )
            return (
                "SCREEN CLICK",
                f"{decision.message} (더블클릭 입력 전송 · 결과 미확인)",
                True,
            )
        return (
            "SCREEN CLICK",
            f"{decision.message} (클릭 입력 전송 · 결과 미확인)",
            True,
        )
    finally:
        if final_face_check is not None:
            try:
                latest_face_is_fresh = bool(final_face_check())
            except Exception:
                latest_face_is_fresh = False
        finish_voice_interaction(
            time.monotonic(),
            latest_face_is_fresh,
            gestures,
            cursor,
            stop_event,
        )


def is_emergency_shortcut(keycode: int, flags: int, autorepeat: bool = False) -> bool:
    if autorepeat or keycode != 53:
        return False
    modifier_mask = (
        kCGEventFlagMaskControl
        | kCGEventFlagMaskAlternate
        | kCGEventFlagMaskShift
        | kCGEventFlagMaskCommand
    )
    required = kCGEventFlagMaskControl | kCGEventFlagMaskAlternate
    return flags & modifier_mask == required


def is_pause_shortcut(keycode: int, flags: int, autorepeat: bool = False) -> bool:
    if autorepeat or keycode != 49:  # Space
        return False
    modifier_mask = (
        kCGEventFlagMaskControl
        | kCGEventFlagMaskAlternate
        | kCGEventFlagMaskShift
        | kCGEventFlagMaskCommand
    )
    required = kCGEventFlagMaskControl | kCGEventFlagMaskAlternate
    return flags & modifier_mask == required


def is_text_command_shortcut(
    keycode: int,
    flags: int,
    autorepeat: bool = False,
) -> bool:
    """Control+Option+T, available while another application owns focus."""
    if autorepeat or keycode != 17:  # ANSI T
        return False
    modifier_mask = (
        kCGEventFlagMaskControl
        | kCGEventFlagMaskAlternate
        | kCGEventFlagMaskShift
        | kCGEventFlagMaskCommand
    )
    required = kCGEventFlagMaskControl | kCGEventFlagMaskAlternate
    return flags & modifier_mask == required


class EmergencyHotkey:
    """Listen for global stop, pause, and text-command shortcuts."""

    ESCAPE_KEYCODE = 53

    def __init__(self, stop_event: threading.Event) -> None:
        self.stop_event = stop_event
        self._closing = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._closed = False
        self._tap = None
        self._source = None
        self._run_loop = None
        self._error: Optional[str] = None
        self._started = False
        self._callback_ref = self._callback
        self._thread = threading.Thread(
            target=self._run, name="emergency-hotkey", daemon=True
        )

    def start(self) -> bool:
        if self._started:
            return self._tap is not None and self._error is None
        self._started = True
        try:
            self._thread.start()
        except RuntimeError as exc:
            self._error = f"전역 비상키 스레드 시작 실패: {exc}"
            self._warn_unavailable()
            return False
        if not self._ready.wait(timeout=1.0):
            self._error = "전역 비상키 준비 시간 초과"
            self._closing.set()
            self._warn_unavailable()
            self.close()
            return False
        if self._error:
            self._warn_unavailable()
            return False
        return self._tap is not None

    def _warn_unavailable(self) -> None:
        print("전역 단축키 사용 불가", file=sys.stderr)
        debug_log(f"전역 비상키 비활성: {self._error}", error=True)

    def _callback(self, proxy, event_type, event, user_info):
        try:
            if event_type in (kCGEventTapDisabledByTimeout, kCGEventTapDisabledByUserInput):
                if self._tap is not None:
                    CGEventTapEnable(self._tap, True)
                return event
            if event_type != kCGEventKeyDown:
                return event
            if CGEventGetIntegerValueField(event, kCGKeyboardEventAutorepeat):
                return event
            keycode = CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode)
            flags = CGEventGetFlags(event)
            if is_emergency_shortcut(keycode, flags):
                self.stop_event.set()
            elif is_pause_shortcut(keycode, flags):
                request_toggle = getattr(
                    self.stop_event, "request_pause_toggle", None
                )
                if request_toggle is not None:
                    request_toggle()
            elif is_text_command_shortcut(keycode, flags):
                request_text = getattr(
                    self.stop_event, "request_text_command", None
                )
                if request_text is not None:
                    request_text()
        except Exception as exc:
            debug_log(f"전역 비상키 처리 경고: {exc}", error=True)
        return event

    def _run(self) -> None:
        try:
            with objc.autorelease_pool():
                mask = CGEventMaskBit(kCGEventKeyDown)
                self._tap = CGEventTapCreate(
                    kCGSessionEventTap,
                    kCGHeadInsertEventTap,
                    kCGEventTapOptionListenOnly,
                    mask,
                    self._callback_ref,
                    None,
                )
                if self._tap is None:
                    self._error = "Quartz event tap 생성 거부"
                    return
                self._source = CFMachPortCreateRunLoopSource(None, self._tap, 0)
                if self._source is None:
                    self._error = "Quartz run-loop source 생성 실패"
                    return
                self._run_loop = CFRunLoopGetCurrent()
                CFRunLoopAddSource(self._run_loop, self._source, kCFRunLoopDefaultMode)
                CGEventTapEnable(self._tap, True)
                self._ready.set()
            while not self._closing.is_set() and not self.stop_event.is_set():
                with objc.autorelease_pool():
                    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.25, True)
        except Exception as exc:
            self._error = str(exc)
            if self._ready.is_set():
                self._warn_unavailable()
        finally:
            self._ready.set()
            cleanup_operations = (
                ("event tap 비활성화", lambda: self._tap is not None and CGEventTapEnable(self._tap, False)),
                (
                    "run-loop source 제거",
                    lambda: (
                        self._run_loop is not None
                        and self._source is not None
                        and CFRunLoopRemoveSource(
                            self._run_loop, self._source, kCFRunLoopDefaultMode
                        )
                    ),
                ),
                ("run-loop source 무효화", lambda: self._source is not None and CFRunLoopSourceInvalidate(self._source)),
                ("event tap 무효화", lambda: self._tap is not None and CFMachPortInvalidate(self._tap)),
            )
            for label, operation in cleanup_operations:
                try:
                    operation()
                except Exception as exc:
                    debug_log(
                        f"전역 비상키 {label} 정리 경고: {exc}", error=True
                    )
            self._source = None
            self._tap = None
            self._run_loop = None

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._closing.set()
        run_loop = self._run_loop
        if run_loop is not None:
            for label, operation in (
                ("run-loop 중지", lambda: CFRunLoopStop(run_loop)),
                ("run-loop 깨우기", lambda: CFRunLoopWakeUp(run_loop)),
            ):
                try:
                    operation()
                except Exception as exc:
                    debug_log(f"전역 비상키 {label} 경고: {exc}", error=True)
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                debug_log("전역 비상키 스레드 종료 시간 초과", error=True)


class IdempotentCleanup:
    """Best-effort cleanup where one failing component never skips the rest."""

    def __init__(self, stop_event: threading.Event) -> None:
        self.stop_event = stop_event
        self.gestures: Optional[GestureController] = None
        self.voice: Optional[Any] = None
        self.camera: Optional[BuiltInCamera] = None
        self.worker: Optional[VisionWorker] = None
        self.hotkey: Optional[EmergencyHotkey] = None
        self.computer_agent: Optional[ComputerAgentController] = None
        self.screen_assistant: Optional[ScreenAssistantWorker] = None
        self.screen_overlay: Optional[ScreenRadiusOverlay] = None
        self.status_overlay: Optional[TopRightStatusOverlay] = None
        self.adaptive_learner: Optional[AdaptiveLearner] = None
        self.agent_memory_learner: Optional[AgentMemoryLearner] = None
        self.destroy_windows: Optional[Callable[[], None]] = None
        self._lock = threading.Lock()
        self._completed: set[str] = set()
        self._closed = False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self.stop_event.set()
            operations = (
                (
                    "마우스 버튼",
                    lambda: self.gestures
                    and self.gestures.release_drag("프로그램 종료"),
                ),
                ("음성 도우미", lambda: self.voice and self.voice.cancel()),
                (
                    "컴퓨터 에이전트",
                    lambda: self.computer_agent
                    and self.computer_agent.close(),
                ),
                (
                    "화면 명령 worker",
                    lambda: self.screen_assistant and self.screen_assistant.close(),
                ),
                (
                    "화면 범위 표시",
                    lambda: self.screen_overlay and self.screen_overlay.close(),
                ),
                (
                    "상태 표시",
                    lambda: self.status_overlay and self.status_overlay.close(),
                ),
                (
                    "사용자 적응 프로필",
                    lambda: self.adaptive_learner
                    and self.adaptive_learner.close(),
                ),
                (
                    "에이전트 장기 기억",
                    lambda: self.agent_memory_learner
                    and self.agent_memory_learner.close(),
                ),
                ("카메라", lambda: self.camera and self.camera.close()),
                ("Vision worker", lambda: self.worker and self.worker.close()),
                ("전역 비상키", lambda: self.hotkey and self.hotkey.close()),
                ("OpenCV 창", lambda: self.destroy_windows and self.destroy_windows()),
            )
            for label, operation in operations:
                if label in self._completed:
                    continue
                attempts = 2 if label in {"마우스 버튼", "음성 도우미", "카메라"} else 1
                for _ in range(attempts):
                    try:
                        operation()
                    except Exception as exc:
                        debug_log(f"{label} 정리 경고: {exc}", error=True)
                    else:
                        self._completed.add(label)
                        break
            self._closed = len(self._completed) == len(operations)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    raw_argv = None if argv is None else list(argv)
    parser = argparse.ArgumentParser(
        description="MacBook 내장 카메라 전용 머리 마우스",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="선택한 모드의 권한·음성 도우미·Ollama 준비 상태를 진단하고 종료",
    )
    parser.add_argument(
        "--sensitivity", type=float, default=DEFAULT_CURSOR_SENSITIVITY,
        help="커서 최고 속도 배율; 이동 시작 각도는 바꾸지 않음 (기본값: 1.56)",
    )
    parser.add_argument("--smoothing", type=float, default=DEFAULT_CURSOR_RESPONSE,
                        help="가속 반응값; 높을수록 목표 속도에 빨리 도달 (기본값: 0.90)")
    parser.add_argument(
        "--braking", type=float, default=1.0,
        help="감속 반응값; 1.0이면 속도 감소 명령을 즉시 반영 (기본값: 1.0)",
    )
    parser.add_argument(
        "--hold-acceleration-time",
        type=float,
        default=DEFAULT_HOLD_ACCELERATION_TIME,
        help="같은 방향 유지 시 최고 속도까지 가속하는 기준 시간 (기본값: 1.20)",
    )
    parser.add_argument(
        "--precision-speed-fraction",
        type=float,
        default=DEFAULT_PRECISION_SPEED_FRACTION,
        help="작은 고개 움직임의 화면 대비 최저 속도 비율 (기본값: 0.006)",
    )
    parser.add_argument(
        "--control-point-y-weight", type=float, default=0.40,
        help="얼굴 control point에 반영할 코의 Y축 가중치 (기본값: 0.40)",
    )
    parser.add_argument(
        "--vertical-gain", type=float, default=1.0,
        help="위아래 입력 전체 게인 (기본값: 1.0)",
    )
    parser.add_argument(
        "--down-gain", type=float, default=1.6,
        help="화면 아래 방향에만 추가되는 입력 게인 (기본값: 1.6)",
    )
    parser.add_argument(
        "--vertical-deadzone", type=float, default=0.010,
        help="Y축 이동 시작 deadzone (기본값: 0.010)",
    )
    parser.add_argument(
        "--vertical-stop-deadzone", type=float, default=0.008,
        help="이동 중 Y축 정지 deadzone (기본값: 0.008)",
    )
    parser.add_argument(
        "--horizontal-deadzone", type=float, default=0.020,
        help="X축 이동 시작 deadzone (기본값: 0.020)",
    )
    parser.add_argument(
        "--horizontal-stop-deadzone", type=float, default=0.018,
        help="이동 중 X축 정지 deadzone (기본값: 0.018)",
    )
    parser.add_argument(
        "--scroll-deadzone", type=float, default=0.012,
        help="control point 기반 스크롤 deadzone (기본값: 0.012)",
    )
    parser.add_argument(
        "--scroll-speed", type=float, default=DEFAULT_SCROLL_SPEED,
        help="스크롤 속도 배율 (기본값: 1.30)",
    )
    parser.add_argument(
        "--voice-hold-seconds",
        type=float,
        default=DEFAULT_VOICE_EYE_HOLD_SECONDS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--wake-word",
        default=DEFAULT_WAKE_WORD,
        help='음성 명령 호출어 (기본값: "Hey Dongwoo")',
    )
    parser.add_argument(
        "--face-loss-pause", type=float, default=2.0,
        help="얼굴 장기 손실 후 자동 제어 정지까지의 시간(초) (기본값: 2.0)",
    )
    parser.add_argument(
        "--camera-timeout-retries", type=int, default=5,
        help="종료 전 허용할 연속 1초 파이프라인 타임아웃 수 (기본값: 5)",
    )
    parser.add_argument(
        "--preview-fps", type=float, default=15.0,
        help="커서 추적과 독립적인 미리보기 최대 FPS (기본값: 15)",
    )
    parser.add_argument(
        "--no-adaptive-response", action="store_true",
        help="큰 의도적 움직임에 즉시 반응하는 적응형 가속을 끔",
    )
    parser.add_argument(
        "--no-user-adaptation",
        action="store_true",
        help="검색·탐색 범위·고개 습관의 로컬 집계 학습을 끔",
    )
    parser.add_argument(
        "--adaptation-profile",
        default=str(DEFAULT_PROFILE_PATH),
        help="개인정보 없는 로컬 적응 프로필 경로",
    )
    tutorial_mode = parser.add_mutually_exclusive_group()
    tutorial_mode.add_argument(
        "--tutorial",
        dest="no_tutorial",
        action="store_false",
        help="시작 시 한글 안내 패널을 열고 R 입력을 기다림",
    )
    tutorial_mode.add_argument(
        "--no-tutorial",
        dest="no_tutorial",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(no_tutorial=True)
    parser.add_argument(
        "--listen-on-start",
        action="store_true",
        help=(
            "첫 보정 직후 음성 명령 듣기를 한 번 시작 "
            "(백그라운드 호출어 실행용)"
        ),
    )
    parser.add_argument(
        "--language",
        default=DEFAULT_VOICE_LANGUAGE,
        help="음성 인식 언어 코드 (기본값: en-US)",
    )
    assistant_mode = parser.add_mutually_exclusive_group()
    assistant_mode.add_argument(
        "--screen-assistant",
        dest="screen_assistant_mode",
        action="store_const",
        const="hybrid",
        help="음성·텍스트용 AX 우선·로컬 VLM fallback 화면 제어 (기본값)",
    )
    assistant_mode.add_argument(
        "--ax-intent-only",
        dest="screen_assistant_mode",
        action="store_const",
        const="ax",
        help="화면 캡처/Ollama 없는 AX 전용 명령 제어",
    )
    assistant_mode.add_argument(
        "--no-screen-assistant",
        dest="screen_assistant_mode",
        action="store_const",
        const="off",
        help="음성·텍스트 화면 명령 제어를 끄고 일반 머리 마우스만 사용",
    )
    parser.add_argument(
        "--screen-model",
        default="qwen3-vl:4b",
        help="vision capability가 있는 Ollama 모델 (기본값: qwen3-vl:4b)",
    )
    parser.add_argument(
        "--screen-llm-url",
        default="http://127.0.0.1:11434",
        help="loopback 전용 Ollama 주소 (기본값: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--screen-radius",
        type=float,
        default=None,
        help="원형 시각 탐색 반지름(기본값: --intent-radius와 동일)",
    )
    parser.add_argument(
        "--screen-policy",
        choices=("relaxed", "strict"),
        default="relaxed",
        help="로컬 화면 명령 정책 (기본값: relaxed)",
    )
    parser.add_argument(
        "--no-screen-overlay",
        action="store_true",
        help="커서 주변 원형 분석 범위 표시를 숨김",
    )
    parser.add_argument(
        "--no-status-overlay",
        action="store_true",
        help="오른쪽 위 현재 기능 표시를 숨김",
    )
    parser.add_argument(
        "--screen-confidence",
        type=float,
        default=0.82,
        help="자동 클릭 최소 모델 confidence (기본값: 0.82)",
    )
    parser.add_argument(
        "--screen-timeout",
        type=float,
        default=60.0,
        help="로컬 비전 LLM 요청 제한 시간(초, 기본값: 60)",
    )
    parser.add_argument(
        "--screen-result-max-age",
        type=float,
        default=30.0,
        help="자동 클릭을 허용할 화면 캡처 최대 나이(초, 기본값: 30)",
    )
    parser.add_argument(
        "--screen-cursor-drift",
        type=float,
        default=80.0,
        help="분석 중 허용할 커서 이동 거리(px, 기본값: 80)",
    )
    parser.add_argument(
        "--intent-radius", type=float, default=160.0,
        help="커서 우선 AX 탐색·표시 반지름(논리 px, 기본값: 160)",
    )
    parser.add_argument(
        "--intent-grid-spacing", type=float, default=45.0,
        help="AX 격자 간격(논리 px, 기본값: 45)",
    )
    parser.add_argument(
        "--intent-auto-score", type=float, default=0.60,
        help="궤적 AX 자동 실행 최소 점수(기본값: 0.60)",
    )
    parser.add_argument(
        "--intent-auto-margin", type=float, default=0.15,
        help="궤적 AX 1·2위 최소 점수 차(기본값: 0.15)",
    )
    parser.add_argument(
        "--intent-prompt-timeout", type=float, default=5.0,
        help="화면 후보 번호 선택/확인 대기 시간(초, 기본값: 5)",
    )
    parser.add_argument(
        "--interaction-log", default=str(DEFAULT_INTERACTION_LOG),
        help="개인정보 제한 화면 명령 JSONL 경로",
    )
    parser.add_argument(
        "--no-interaction-log", action="store_true",
        help="화면 명령 JSONL 기록 비활성",
    )
    parser.add_argument(
        "--no-voice", action="store_true",
        help=(
            "음성 입력 도우미를 끔; Control+Option+T 텍스트 명령은 "
            "계속 사용 가능"
        ),
    )
    parser.add_argument("--debug", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(raw_argv)
    option_tokens = sys.argv[1:] if raw_argv is None else raw_argv
    args.explicit_options = frozenset(
        token.split("=", 1)[0]
        for token in option_tokens
        if isinstance(token, str) and token.startswith("--")
    )
    args.wake_word = re.sub(r"\s+", " ", str(args.wake_word or "")).strip()
    if (
        not args.wake_word
        or len(args.wake_word) > 32
        or any(
            ord(character) < 32 or ord(character) == 127
            for character in args.wake_word
        )
    ):
        parser.error("--wake-word 범위: 1~32자의 표시 가능한 문구")
    if args.listen_on_start and args.no_voice:
        parser.error("--listen-on-start와 --no-voice는 함께 사용할 수 없음")
    if args.screen_radius is None:
        args.screen_radius = float(args.intent_radius)
    selected_assistant_mode = args.screen_assistant_mode
    if selected_assistant_mode is None:
        selected_assistant_mode = "hybrid"
    args.screen_assistant = selected_assistant_mode != "off"
    args.ax_intent_only = selected_assistant_mode == "ax"
    numeric_positive = {
        "--sensitivity": args.sensitivity,
        "--braking": args.braking,
        "--hold-acceleration-time": args.hold_acceleration_time,
        "--precision-speed-fraction": args.precision_speed_fraction,
        "--control-point-y-weight": args.control_point_y_weight,
        "--vertical-gain": args.vertical_gain,
        "--down-gain": args.down_gain,
        "--vertical-deadzone": args.vertical_deadzone,
        "--horizontal-deadzone": args.horizontal_deadzone,
        "--scroll-deadzone": args.scroll_deadzone,
        "--scroll-speed": args.scroll_speed,
        "--voice-hold-seconds": args.voice_hold_seconds,
        "--face-loss-pause": args.face_loss_pause,
        "--preview-fps": args.preview_fps,
        "--screen-timeout": args.screen_timeout,
        "--screen-result-max-age": args.screen_result_max_age,
        "--screen-cursor-drift": args.screen_cursor_drift,
    }
    for option, value in numeric_positive.items():
        if not np.isfinite(value) or value <= 0:
            parser.error(f"{option} 범위: 0보다 큰 유한수")
    if args.control_point_y_weight > 1.0:
        parser.error("--control-point-y-weight 범위: 0 초과~1")
    if not np.isfinite(args.smoothing) or not 0 < args.smoothing <= 1:
        parser.error("--smoothing 범위: 0 초과~1")
    if not np.isfinite(args.braking) or not 0 < args.braking <= 1:
        parser.error("--braking 범위: 0 초과~1")
    if args.precision_speed_fraction > 0.05:
        parser.error("--precision-speed-fraction 범위: 0 초과~0.05")
    if not (
        MIN_VOICE_EYE_HOLD_SECONDS
        <= args.voice_hold_seconds
        <= MAX_VOICE_EYE_HOLD_SECONDS
    ):
        parser.error(
            "--voice-hold-seconds 범위: "
            f"{MIN_VOICE_EYE_HOLD_SECONDS:g}~"
            f"{MAX_VOICE_EYE_HOLD_SECONDS:g}"
        )
    if (
        not np.isfinite(args.vertical_stop_deadzone)
        or args.vertical_stop_deadzone < 0
        or args.vertical_stop_deadzone >= args.vertical_deadzone
    ):
        parser.error(
            "--vertical-stop-deadzone 범위: 0 이상, "
            "--vertical-deadzone 미만"
        )
    if args.vertical_deadzone >= 0.072:
        parser.error("--vertical-deadzone 범위: 0 초과~0.072 미만")
    if (
        not np.isfinite(args.horizontal_stop_deadzone)
        or args.horizontal_stop_deadzone < 0
        or args.horizontal_stop_deadzone >= args.horizontal_deadzone
    ):
        parser.error(
            "--horizontal-stop-deadzone 범위: 0 이상, "
            "--horizontal-deadzone 미만"
        )
    if args.horizontal_deadzone >= 0.12:
        parser.error("--horizontal-deadzone 범위: 0 초과~0.12 미만")
    if args.scroll_deadzone >= 0.12:
        parser.error("--scroll-deadzone 범위: 0 초과~0.12 미만")
    if args.camera_timeout_retries < 1:
        parser.error("--camera-timeout-retries 범위: 1 이상")
    if not 1 <= args.preview_fps <= 60:
        parser.error("--preview-fps 범위: 1~60")
    if not np.isfinite(args.screen_radius) or not 40 <= args.screen_radius <= 1200:
        parser.error("--screen-radius 범위: 40~1200")
    if not np.isfinite(args.intent_radius) or not 80 <= args.intent_radius <= 400:
        parser.error("--intent-radius 범위: 80~400")
    if (
        not np.isfinite(args.intent_grid_spacing)
        or not 25 <= args.intent_grid_spacing <= 80
    ):
        parser.error("--intent-grid-spacing 범위: 25~80")
    if not np.isfinite(args.intent_auto_score) or not 0 <= args.intent_auto_score <= 1:
        parser.error("--intent-auto-score 범위: 0~1")
    if not np.isfinite(args.intent_auto_margin) or not 0 <= args.intent_auto_margin <= 1:
        parser.error("--intent-auto-margin 범위: 0~1")
    if (
        not np.isfinite(args.intent_prompt_timeout)
        or not 3 <= args.intent_prompt_timeout <= 8
    ):
        parser.error("--intent-prompt-timeout 범위: 3~8")
    if (
        not np.isfinite(args.screen_confidence)
        or not 0 <= args.screen_confidence <= 1
    ):
        parser.error("--screen-confidence 범위: 0~1")
    if not str(args.screen_model).strip() or len(args.screen_model) > 200:
        parser.error("잘못된 --screen-model 이름")
    if (
        not str(args.adaptation_profile).strip()
        or "\x00" in str(args.adaptation_profile)
    ):
        parser.error("--adaptation-profile 경로 오류")
    try:
        args.screen_llm_url = validate_loopback_base_url(args.screen_llm_url)
    except ScreenAssistantError as exc:
        parser.error(str(exc))
    return args


@dataclass
class TutorialOverlay:
    visible: bool = True

    def handle_key(self, key: int) -> Optional[str]:
        if key in (ord("h"), ord("H")):
            self.visible = not self.visible
            return "opened" if self.visible else "closed"
        if self.visible and key in (ord("r"), ord("R")):
            self.visible = False
            return "closed_resume"
        if self.visible and key in (10, 13):
            self.visible = False
            return "closed"
        return None


TUTORIAL_PANEL_SOURCE_SIZE = (560, 500)
_KOREAN_FONT_PATHS = (
    Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
    Path("/System/Library/Fonts/Supplemental/AppleGothic.ttf"),
)


def tutorial_panel_size(camera_size: tuple[int, int]) -> tuple[int, int]:
    """Fit the guide to camera height without distorting its aspect ratio."""
    _, camera_height = camera_size
    source_width, source_height = TUTORIAL_PANEL_SOURCE_SIZE
    return (
        max(1, int(round(source_width * camera_height / source_height))),
        camera_height,
    )


def preview_window_size(
    camera_size: tuple[int, int], tutorial_visible: bool
) -> tuple[int, int]:
    """Return the native preview size, including the optional right guide."""
    camera_width, camera_height = camera_size
    panel_width = tutorial_panel_size(camera_size)[0] if tutorial_visible else 0
    return (camera_width + panel_width, camera_height)


def fit_preview_window_to_screen(
    content_size: tuple[int, int],
    screen_size: Optional[tuple[int, int]],
) -> tuple[int, int]:
    """Uniformly shrink a preview that would exceed the visible display."""
    if screen_size is None:
        return content_size
    content_width, content_height = content_size
    screen_width, screen_height = screen_size
    if screen_width <= 0 or screen_height <= 0:
        return content_size
    available_width = max(1, screen_width - 40)
    available_height = max(1, screen_height - 100)
    scale = min(
        1.0,
        available_width / content_width,
        available_height / content_height,
    )
    return (
        max(1, int(round(content_width * scale))),
        max(1, int(round(content_height * scale))),
    )


def preview_window_position(
    screen_size: tuple[int, int],
    window_size: tuple[int, int],
) -> tuple[int, int]:
    """Place the preview near bottom-left while keeping it fully on-screen."""
    screen_width, screen_height = screen_size
    window_width, window_height = window_size
    if screen_width <= 0 or screen_height <= 0:
        return (20, 20)
    max_x = max(0, screen_width - window_width)
    max_y = max(0, screen_height - window_height)
    return (
        min(20, max_x),
        min(max(20, screen_height - window_height - 70), max_y),
    )


def resize_preview_window(
    title: str,
    camera_size: tuple[int, int],
    tutorial_visible: bool,
    screen_size: Optional[tuple[int, int]] = None,
) -> tuple[int, int]:
    """Resize the one HighGUI window as the inline guide opens or closes."""
    content_size = preview_window_size(camera_size, tutorial_visible)
    window_size = fit_preview_window_to_screen(content_size, screen_size)
    cv2.resizeWindow(title, *window_size)
    return window_size


@lru_cache(maxsize=32)
def _korean_font(size: int) -> Any:
    for font_path in _KOREAN_FONT_PATHS:
        if font_path.is_file():
            return ImageFont.truetype(str(font_path), size=size)
    raise RuntimeError(
        "macOS 한국어 글꼴 없음"
    )


def _duration_label(seconds: float) -> str:
    return f"{float(seconds):.2f}".rstrip("0").rstrip(".")


def tutorial_guide_lines(
    voice_enabled: bool,
    voice_hold_seconds: float = DEFAULT_VOICE_EYE_HOLD_SECONDS,
    wake_word: str = DEFAULT_WAKE_WORD,
) -> tuple[str, ...]:
    voice_line = (
        f'"{wake_word}" → 음성 · Ctrl+Opt+T → 텍스트'
        if voice_enabled
        else "Ctrl+Opt+T  →  텍스트 명령"
    )
    return (
        "머리 중앙 고정  →  제스처 준비",
        "빠른 깜빡임 3회  →  클릭",
        "초고속 깜빡임 2회  →  더블클릭",
        "입 O · 0.7초  →  스크롤 전환",
        "양쪽 눈썹 · 0.5초  →  드래그 전환",
        voice_line,
    )


def _render_tutorial_panel_fallback(
    voice_enabled: bool,
    size: tuple[int, int],
    voice_hold_seconds: float = DEFAULT_VOICE_EYE_HOLD_SECONDS,
    wake_word: str = DEFAULT_WAKE_WORD,
) -> np.ndarray:
    """Render a readable ASCII guide when no Korean system font is available."""
    width, height = TUTORIAL_PANEL_SOURCE_SIZE
    panel = np.full((height, width, 3), (23, 18, 12), dtype=np.uint8)
    cv2.rectangle(panel, (14, 14), (width - 15, height - 15), (214, 175, 97), 2)
    lines = (
        "HEAD MOUSE QUICK GUIDE",
        "CENTER + HOLD: GESTURES READY",
        "3 quick blinks: click",
        "2 ultra-quick blinks: double click",
        "Hold O 0.7s: scroll on / off",
        "Raise brows 0.5s: drag / drop",
        (
            f"Say {wake_word}: voice"
            if voice_enabled
            else "Ctrl+Opt+T: text command"
        ),
        "Ctrl+Opt+T: text | P pause | R resume",
        "R: close guide and start  |  H/Enter: close",
    )
    for index, line in enumerate(lines):
        cv2.putText(
            panel,
            line,
            (30, 58 + index * 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.67 if index == 0 else 0.48,
            (255, 226, 153)
            if index in (0, len(lines) - 1)
            else (235, 238, 244),
            2 if index == 0 else 1,
            cv2.LINE_AA,
        )
    if size != TUTORIAL_PANEL_SOURCE_SIZE:
        panel = cv2.resize(panel, size, interpolation=cv2.INTER_AREA)
    return panel


@lru_cache(maxsize=8)
def render_tutorial_panel(
    voice_enabled: bool,
    size: tuple[int, int] = TUTORIAL_PANEL_SOURCE_SIZE,
    voice_hold_seconds: float = DEFAULT_VOICE_EYE_HOLD_SECONDS,
    wake_word: str = DEFAULT_WAKE_WORD,
) -> np.ndarray:
    """Render and cache the Korean guide for the fixed right-hand panel."""
    width, height = TUTORIAL_PANEL_SOURCE_SIZE
    canvas = Image.new("RGB", TUTORIAL_PANEL_SOURCE_SIZE, (12, 16, 23))
    draw = ImageDraw.Draw(canvas, "RGBA")
    try:
        title_font = _korean_font(30)
        subtitle_font = _korean_font(15)
        body_font = _korean_font(19)
        shortcut_font = _korean_font(17)
    except (OSError, RuntimeError):
        return _render_tutorial_panel_fallback(
            voice_enabled,
            size,
            voice_hold_seconds,
            wake_word,
        )

    draw.rounded_rectangle(
        (14, 14, width - 15, height - 15),
        radius=18,
        fill=(24, 30, 41, 245),
        outline=(97, 175, 214, 230),
        width=2,
    )
    draw.text(
        (30, 28),
        "헤드 마우스 조작",
        font=title_font,
        fill=(133, 226, 255),
    )
    draw.text(
        (31, 68),
        "안내 표시 중 · 제어 정지",
        font=subtitle_font,
        fill=(190, 199, 212),
    )

    draw.rounded_rectangle(
        (27, 101, width - 28, 377), radius=12, fill=(10, 14, 21, 190)
    )
    guide_lines = tutorial_guide_lines(
        voice_enabled, voice_hold_seconds, wake_word
    )
    for index, line in enumerate(guide_lines):
        y = 119 + index * 42
        draw.ellipse((38, y + 8, 45, y + 15), fill=(98, 208, 241, 255))
        is_voice_line = index == len(guide_lines) - 1
        color = (
            (229, 234, 241)
            if voice_enabled or not is_voice_line
            else (135, 143, 155)
        )
        draw.text((55, y), line, font=body_font, fill=color)

    draw.rounded_rectangle(
        (27, 395, width - 28, height - 28), radius=12, fill=(34, 42, 56, 235)
    )
    draw.text(
        (42, 407),
        "Ctrl+Opt+T 텍스트  ·  P 정지  ·  C 보정",
        font=shortcut_font,
        fill=(216, 232, 255),
    )
    draw.text(
        (42, 440),
        "R 닫기+시작  ·  H/Enter 닫기",
        font=shortcut_font,
        fill=(255, 218, 139),
    )
    panel = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    if size != TUTORIAL_PANEL_SOURCE_SIZE:
        panel = cv2.resize(panel, size, interpolation=cv2.INTER_AREA)
    return panel


def draw_translucent_rect(
    image: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    overlay = image.copy()
    cv2.rectangle(overlay, top_left, bottom_right, color, -1)
    cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0, dst=image)


def event_caption_text(event_text: str) -> str:
    """Return only short, user-facing copy; unknown internal tokens stay hidden."""
    captions = {
        "SCROLL ON": "스크롤 켜짐",
        "SCROLL OFF": "스크롤 꺼짐",
        "DRAG ON": "드래그 시작",
        "DRAG OFF": "드래그 종료",
        "LEFT CLICK": "클릭",
        "DOUBLE CLICK": "더블클릭",
        "DOUBLE CLICK CANCELLED": "더블클릭 취소",
        "VOICE START": "듣는 중",
        "VOICE STARTING": "음성 준비 중",
        "LISTENING": "듣는 중",
        "VOICE ERROR": "음성 인식 실패",
        "VOICE DISABLED": "음성 인식 사용 불가",
        "VOICE EMPTY": "음성 미인식",
        "WAKE BLOCKED": "호출 대기",
        "WAKE ERROR": "호출어 오류",
        "CONTROL PAUSED": "제어 정지",
        "CALIBRATION STARTED": "보정 중",
        "FACE CONTINUITY LOST": "얼굴 없음",
        "TRACKING DELAY": "추적 대기",
        "TUTORIAL OPENED": "사용법 열림",
        "TUTORIAL CLOSED": "사용법 닫힘",
        "TUTORIAL OPEN - PRESS R TO START": "사용법",
        "SCREEN ANALYZING": "처리 중",
        "SCREEN CLICK": "완료",
        "SCREEN DESCRIBED": "완료",
        "SCREEN CLARIFY": "대상 선택",
        "SCREEN CANCELLED": "명령 취소",
        "SCREEN REJECTED": "명령 취소",
        "SCREEN UNAVAILABLE": "음성 제어 사용 불가",
        "SCREEN ERROR": "실행 실패",
        "SCREEN NOOP": "대상을 찾지 못함",
        "AGENT ACTION": "완료",
        "AGENT REJECTED": "실행 실패",
        "COMMAND REJECTED": "명령 취소",
        "DICTATION DONE": "완료",
        "DICTATION STOPPED": "입력 중단",
        "INPUT PERMISSION REQUIRED": "입력 권한 필요",
        "INPUT RELEASE FAILED": "입력 해제 실패",
        "SHORTCUT DONE": "완료",
        "SHORTCUT REJECTED": "명령 취소",
        "CORNER RECOVERY": "제어 정지",
        "CORNER RECOVERY FAILED": "제어 정지",
        "번호 선택 대기": "대상 선택",
        "실행 확인 대기": "실행 확인",
        "선택 음성 대기": "대상 선택",
        "앱 종료 확인 · 듣는 중": "실행 확인",
        "선택 시간 만료": "선택 취소",
        "앱 종료 확인 만료": "실행 취소",
        "선택 음성 재시도 실패": "음성 재시도 실패",
        "텍스트 명령": "명령 접수",
        "텍스트 명령 취소": "명령 취소",
        "텍스트 명령 대기": "이전 명령 대기",
        "명령 시간 초과": "명령 취소",
        "R 먼저": "R로 시작",
        "음성 입력 중": "듣는 중",
        "명령 처리 중": "처리 중",
    }
    if event_text.startswith("CONTROL PAUSED"):
        return "제어 정지"
    if event_text.startswith("RECOVERING"):
        return ""
    if event_text == "RECOVERY STARTED":
        return ""
    if event_text.startswith("FRAME TIMEOUT"):
        return "카메라 지연"
    if event_text.startswith("Cannot resume:"):
        return "재개 불가"
    if event_text.startswith("Cannot calibrate:"):
        return "보정 불가"
    if event_text.startswith("단축키 취소 ·"):
        return "단축키 실패"
    if event_text.startswith("단축키 ·"):
        return "단축키 실행"
    state_captions = {
        "FACE NOT FOUND": "얼굴 없음",
        "TRACKING DELAY": "추적 지연",
        "MANUAL PAUSED": "제어 정지",
        "PAUSED": "제어 정지",
        "Resume before calibrating": "R 재개 후 C 보정",
        "Use R or Control+Option+Space to resume": "R / Control+Option+Space · 재개",
        "ACTIVE": "마우스 제어",
        "CALIBRATED": "보정 완료",
    }
    if event_text.startswith("CALIBRATING"):
        return "보정 중"
    if event_text.startswith("CALIBRATION UNSTABLE"):
        return "보정 재시도"
    if event_text.startswith("MANUAL PAUSED"):
        return "제어 정지"
    if event_text.startswith("PAUSED"):
        return "제어 정지"
    if event_text in state_captions:
        return state_captions[event_text]
    return captions.get(event_text, "")


@dataclass(frozen=True)
class PreviewStatusCard:
    title: str
    detail: str
    color: tuple[int, int, int]


def preview_status_card(
    gestures: GestureController,
    voice_listening: bool,
    face_visible: bool,
    show_face_status: bool = True,
    assistant_busy: bool = False,
    assistant_prompt: str = "",
) -> PreviewStatusCard:
    """Expose only the current user-visible mode, never state-machine details."""
    active = (72, 220, 145)
    info = (103, 190, 255)
    warning = (255, 184, 76)
    danger = (255, 92, 102)
    voice_color = (178, 137, 255)

    if gestures.corner_recovery_active:
        if gestures.corner_input_release_failed:
            return PreviewStatusCard("입력 해제 실패", "", danger)
        if not gestures.corner_position_ready or gestures.manual_paused:
            return PreviewStatusCard("제어 정지", "", danger)
        if gestures.tracking_issue == gestures.TRACKING_DELAY:
            return PreviewStatusCard("추적 대기", "", warning)
        if show_face_status and not face_visible:
            return PreviewStatusCard("얼굴 없음", "", danger)
        if gestures.control_state == gestures.CALIBRATING:
            return PreviewStatusCard("보정 중", "", info)
        return PreviewStatusCard("제어 대기", "", warning)

    if gestures.manual_paused or gestures.control_state == gestures.MANUAL_PAUSED:
        return PreviewStatusCard("제어 정지", "", danger)
    if gestures.control_state == gestures.CALIBRATING:
        if "UNSTABLE" in gestures.status_message:
            return PreviewStatusCard("보정 재시도", "", warning)
        return PreviewStatusCard("보정 중", "", info)
    if gestures.control_state == gestures.RECOVERING:
        if gestures.tracking_issue == gestures.FACE_NOT_FOUND:
            return PreviewStatusCard("얼굴 없음", "", warning)
        if gestures.tracking_issue == gestures.TRACKING_DELAY:
            return PreviewStatusCard("추적 대기", "", warning)
        return PreviewStatusCard("제어 대기", "", warning)
    if gestures.control_state == gestures.PAUSED:
        if gestures.tracking_issue == gestures.TRACKING_DELAY:
            return PreviewStatusCard("추적 대기", "", danger)
        return PreviewStatusCard("얼굴 없음", "", danger)
    if show_face_status and not face_visible:
        return PreviewStatusCard("얼굴 없음", "", danger)
    if assistant_prompt.strip():
        return PreviewStatusCard(
            "실행 확인",
            re.sub(r"\s+", " ", assistant_prompt).strip()[:700],
            warning,
        )
    if assistant_busy:
        return PreviewStatusCard("처리 중", "", voice_color)
    if voice_listening:
        return PreviewStatusCard("듣는 중", "", voice_color)
    if gestures.drag_active:
        return PreviewStatusCard("드래그", "", danger)
    if gestures.scroll_mode:
        return PreviewStatusCard("스크롤", "", warning)
    return PreviewStatusCard("마우스 제어", "", active)


_STATUS_TOAST_CAPTIONS = {
    "클릭",
    "더블클릭",
    "더블클릭 취소",
    "드래그 시작",
    "드래그 종료",
    "스크롤 켜짐",
    "스크롤 꺼짐",
    "명령 접수",
    "명령 취소",
    "완료",
}


def status_overlay_card(
    gestures: GestureController,
    voice: Any,
    *,
    face_visible: bool,
    show_face_status: bool,
    assistant_busy: bool,
    assistant_prompt: str,
    event_text: str,
    show_event: bool,
    wake_word: str = DEFAULT_WAKE_WORD,
) -> PreviewStatusCard:
    """Compose one compact status shared by every app and Space."""
    base = preview_status_card(
        gestures,
        bool(getattr(voice, "listening", False)),
        face_visible,
        show_face_status,
        assistant_busy,
        assistant_prompt,
    )
    wake_detail = (
        "Ctrl+Opt+T · 텍스트 명령"
        if not bool(getattr(voice, "available", False))
        else (
            "호출어 오류 · T 사용"
            if getattr(voice, "wake_error", None)
            else f'"{wake_word}" 대기'
            if bool(getattr(voice, "wake_ready", False))
            else "호출어 준비 중"
        )
    )
    detail_by_title = {
        "입력 해제 실패": "마우스 버튼 확인 · 재실행",
        "제어 정지": "R · 재개",
        "보정 재시도": "머리 중앙 · 정면 유지",
        "얼굴 없음": "카메라 정면",
        "추적 대기": "머리 중앙",
        "제어 대기": "머리 중앙",
        "처리 중": f'"{wake_word}" · 중지/취소',
        "듣는 중": "명령 말하기",
        "드래그": "눈썹 0.5초 · 놓기",
        "스크롤": "입 O 0.7초 · 종료",
        "마우스 제어": wake_detail,
    }
    if base.title == "보정 중":
        detail = f"정면 유지 · {gestures.calibration_progress}/24"
    else:
        detail = base.detail or detail_by_title.get(base.title, "")
    if base.title == "마우스 제어" and show_event:
        caption = event_caption_text(event_text)
        if caption in _STATUS_TOAST_CAPTIONS:
            return PreviewStatusCard(caption, wake_detail, base.color)
    return PreviewStatusCard(base.title, detail, base.color)


def preview_warning_text(warning: str) -> str:
    return {
        "Preview error": "미리보기 오류",
        "Preview waiting": "카메라 대기",
        "Preview stale": "미리보기 지연",
        "Vision error": "얼굴 분석 오류",
    }.get(warning, "")


def _fit_korean_font(
    draw: Any,
    text: str,
    max_width: int,
    preferred_size: int,
    minimum_size: int,
) -> Any:
    for size in range(preferred_size, minimum_size - 1, -1):
        font = _korean_font(size)
        if draw.textbbox((0, 0), text, font=font)[2] <= max_width:
            return font
    return _korean_font(minimum_size)


def hold_progress_for_display(hold: HoldGesture, render_now: float) -> float:
    """Show confirmed camera-sample progress without extrapolating render time."""
    last_sample = hold.last_active_at
    if last_sample is None or not math.isfinite(float(render_now)):
        return 0.0
    if render_now < last_sample or render_now - last_sample > hold.max_sample_gap:
        return 0.0
    return hold.progress(last_sample)


def _wrap_preview_detail(
    draw: Any,
    text: str,
    font: Any,
    max_width: int,
    max_lines: int = 3,
) -> tuple[str, ...]:
    """Wrap Korean or Latin confirmation text without hiding its beginning."""
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized or max_width <= 0 or max_lines <= 0:
        return ()
    lines: list[str] = []
    current = ""
    index = 0
    while index < len(normalized) and len(lines) < max_lines:
        character = normalized[index]
        candidate = current + character
        if (
            not current
            or draw.textbbox((0, 0), candidate, font=font)[2] <= max_width
        ):
            current = candidate
            index += 1
            continue
        lines.append(current.rstrip())
        current = character.lstrip()
        index += 1
    if current and len(lines) < max_lines:
        lines.append(current.rstrip())
    if index < len(normalized):
        last = (lines[-1] if lines else "") + "…"
        while (
            len(last) > 1
            and draw.textbbox((0, 0), last, font=font)[2] > max_width
        ):
            last = last[:-2].rstrip() + "…"
        if lines:
            lines[-1] = last
        else:
            lines.append(last)
    return tuple(line for line in lines if line)


def _draw_preview_hud(
    image: np.ndarray,
    gestures: GestureController,
    voice: Any,
    event_text: str,
    show_event: bool,
    progress_now: float,
    preview_warning: Optional[str],
    face_visible: bool,
    show_face_status: bool,
    assistant_busy: bool,
    assistant_prompt: str,
) -> np.ndarray:
    """Draw the complete Korean HUD in one cached-font PIL pass."""
    height, width = image.shape[:2]
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas, "RGBA")
    scale = float(np.clip(height / 360.0, 0.78, 1.35))
    margin = max(8, int(round(10 * scale)))
    status = preview_status_card(
        gestures,
        bool(voice.listening),
        face_visible,
        show_face_status,
        assistant_busy,
        assistant_prompt,
    )
    detail_size = max(11, int(round(13 * scale)))
    detail_font = _korean_font(detail_size)
    detail_lines = _wrap_preview_detail(
        draw,
        status.detail,
        detail_font,
        width - margin * 4,
        max_lines=3,
    )
    has_detail = bool(detail_lines)
    card_height = max(
        42,
        int(
            round(
                (
                    51 + 18 * len(detail_lines)
                    if has_detail
                    else 46
                )
                * scale
            )
        ),
    )
    card_right = width - margin - 1
    card_bottom = margin + card_height
    title_size = max(17, int(round(20 * scale)))
    title_font = _fit_korean_font(
        draw, status.title, width - margin * 4, title_size, 14
    )

    card_fill = (
        (54, 15, 22, 235)
        if status.color == (255, 92, 102)
        else (10, 17, 27, 226)
    )
    draw.rounded_rectangle(
        (margin, margin, card_right, card_bottom),
        radius=max(10, int(round(13 * scale))),
        fill=card_fill,
        outline=(*status.color, 205),
        width=max(1, int(round(1.5 * scale))),
    )
    accent_width = max(4, int(round(5 * scale)))
    draw.rounded_rectangle(
        (margin, margin, margin + accent_width, card_bottom),
        radius=max(2, int(round(3 * scale))),
        fill=(*status.color, 255),
    )
    text_x = margin + max(14, int(round(17 * scale)))
    draw.text(
        (text_x, margin + max(4, int(round(5 * scale)))),
        status.title,
        font=title_font,
        fill=(248, 250, 252, 255),
    )
    if has_detail:
        detail_y = margin + max(29, int(round(33 * scale)))
        detail_step = max(14, int(round(17 * scale)))
        for line_index, line in enumerate(detail_lines):
            draw.text(
                (text_x, detail_y + line_index * detail_step),
                line,
                font=detail_font,
                fill=(205, 215, 228, 255),
            )

    sub_y = card_bottom + max(7, int(round(9 * scale)))
    blink_count = gestures.triple_quick_blink.count
    if blink_count > 0:
        blink_text = f"빠른 깜빡임  {blink_count}/3"
        blink_font = _korean_font(max(11, int(round(13 * scale))))
        blink_box = draw.textbbox((0, 0), blink_text, font=blink_font)
        blink_width = blink_box[2] - blink_box[0] + margin * 2
        blink_height = max(25, blink_box[3] - blink_box[1] + 10)
        draw.rounded_rectangle(
            (margin, sub_y, margin + blink_width, sub_y + blink_height),
            radius=blink_height // 2,
            fill=(17, 27, 40, 220),
            outline=(103, 190, 255, 210),
            width=1,
        )
        draw.text(
            (margin * 2, sub_y + 4),
            blink_text,
            font=blink_font,
            fill=(222, 238, 255, 255),
        )

    progress_rows = (
        (
            "입 O · 스크롤",
            hold_progress_for_display(gestures.mouth_hold, progress_now),
            (255, 184, 76),
        ),
        (
            "눈썹 · 드래그",
            hold_progress_for_display(gestures.brow_hold, progress_now),
            (255, 92, 102),
        ),
        (
            "음성 입력",
            hold_progress_for_display(gestures.voice_eye_hold, progress_now)
            if (
                gestures.voice_enabled
                and gestures.eye_voice_trigger_enabled
            )
            else 0.0,
            (178, 137, 255),
        ),
    )
    visible_progress = [row for row in progress_rows if row[1] > 0.0]
    progress_width = max(128, min(190, int(width * 0.38)))
    progress_x = width - margin - progress_width
    progress_font = _korean_font(max(10, int(round(12 * scale))))
    row_height = max(31, int(round(34 * scale)))
    for index, (label, progress, color) in enumerate(visible_progress):
        y = sub_y + index * row_height
        draw.rounded_rectangle(
            (progress_x, y, width - margin, y + row_height - 4),
            radius=max(7, int(round(8 * scale))),
            fill=(10, 17, 27, 225),
        )
        draw.text(
            (progress_x + 9, y + 3),
            label,
            font=progress_font,
            fill=(235, 240, 247, 255),
        )
        bar_left = progress_x + 9
        bar_right = width - margin - 9
        bar_top = y + row_height - 11
        draw.rounded_rectangle(
            (bar_left, bar_top, bar_right, bar_top + 4),
            radius=2,
            fill=(72, 82, 96, 230),
        )
        fill_right = bar_left + int(
            (bar_right - bar_left) * float(np.clip(progress, 0.0, 1.0))
        )
        if fill_right > bar_left:
            draw.rounded_rectangle(
                (bar_left, bar_top, fill_right, bar_top + 4),
                radius=2,
                fill=(*color, 255),
            )

    warning_text = preview_warning_text(preview_warning or "")
    if warning_text:
        warning_font = _korean_font(max(10, int(round(12 * scale))))
        warning_box = draw.textbbox((0, 0), warning_text, font=warning_font)
        warning_width = warning_box[2] - warning_box[0] + 20
        warning_height = max(25, warning_box[3] - warning_box[1] + 10)
        warning_x = width - margin - warning_width
        warning_y = sub_y + len(visible_progress) * row_height
        draw.rounded_rectangle(
            (
                warning_x,
                warning_y,
                width - margin,
                warning_y + warning_height,
            ),
            radius=warning_height // 2,
            fill=(126, 32, 38, 235),
        )
        draw.text(
            (warning_x + 10, warning_y + 4),
            warning_text,
            font=warning_font,
            fill=(255, 236, 238, 255),
        )

    caption = event_caption_text(event_text) if show_event else ""
    if caption:
        toast_font = _fit_korean_font(
            draw,
            caption,
            width - margin * 5,
            max(14, int(round(17 * scale))),
            11,
        )
        caption_box = draw.textbbox((0, 0), caption, font=toast_font)
        caption_width = caption_box[2] - caption_box[0]
        caption_height = caption_box[3] - caption_box[1]
        toast_width = min(width - margin * 2, caption_width + margin * 3)
        toast_height = max(34, caption_height + 16)
        toast_x = (width - toast_width) // 2
        toast_y = height - margin - toast_height
        draw.rounded_rectangle(
            (toast_x, toast_y, toast_x + toast_width, toast_y + toast_height),
            radius=toast_height // 2,
            fill=(8, 13, 21, 232),
            outline=(124, 142, 166, 170),
            width=1,
        )
        draw.text(
            (
                (width - caption_width) // 2,
                toast_y + (toast_height - caption_height) // 2 - caption_box[1],
            ),
            caption,
            font=toast_font,
            fill=(250, 252, 255, 255),
        )

    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def _draw_preview_hud_fallback(
    image: np.ndarray,
    gestures: GestureController,
    voice: Any,
    event_text: str,
    show_event: bool,
    progress_now: float,
    preview_warning: Optional[str],
    face_visible: bool,
    show_face_status: bool,
    assistant_busy: bool,
    assistant_prompt: str,
) -> None:
    """Use color and geometry only when a Korean font cannot be loaded."""
    if gestures.corner_recovery_active:
        state_color = (76, 184, 255)
    elif gestures.manual_paused or gestures.control_state == gestures.MANUAL_PAUSED:
        state_color = (102, 92, 255)
    elif gestures.control_state == gestures.CALIBRATING:
        state_color = (255, 190, 103)
    elif gestures.control_state == gestures.RECOVERING:
        state_color = (76, 184, 255)
    elif gestures.control_state == gestures.PAUSED:
        state_color = (102, 92, 255)
    elif show_face_status and not face_visible:
        state_color = (102, 92, 255)
    elif assistant_busy or assistant_prompt.strip():
        state_color = (255, 137, 178)
    elif voice.listening:
        state_color = (255, 137, 178)
    elif gestures.drag_active:
        state_color = (102, 92, 255)
    elif gestures.scroll_mode:
        state_color = (76, 184, 255)
    else:
        state_color = (145, 220, 72)
    draw_translucent_rect(
        image,
        (6, 6),
        (image.shape[1] - 7, 43),
        (16, 20, 28),
        0.84,
    )
    cv2.rectangle(image, (6, 6), (12, 43), state_color, -1)
    progress_rows = (
        (
            hold_progress_for_display(gestures.mouth_hold, progress_now),
            (76, 184, 255),
        ),
        (
            hold_progress_for_display(gestures.brow_hold, progress_now),
            (102, 92, 255),
        ),
        (
            hold_progress_for_display(gestures.voice_eye_hold, progress_now)
            if (
                gestures.voice_enabled
                and gestures.eye_voice_trigger_enabled
            )
            else 0.0,
            (255, 137, 178),
        ),
    )
    progress_y = 62
    for progress, color in progress_rows:
        if progress <= 0.0:
            continue
        bar_left, bar_right = 14, min(image.shape[1] - 14, 154)
        cv2.rectangle(
            image, (bar_left, progress_y - 8), (bar_right, progress_y - 3),
            (65, 65, 65), -1,
        )
        cv2.rectangle(
            image,
            (bar_left, progress_y - 8),
            (
                bar_left
                + int((bar_right - bar_left) * float(np.clip(progress, 0.0, 1.0))),
                progress_y - 3,
            ),
            color,
            -1,
        )
        progress_y += 22
    if preview_warning_text(preview_warning or ""):
        cv2.fillConvexPoly(
            image,
            np.array(((14, 52), (24, 52), (19, 43)), dtype=np.int32),
            (0, 120, 255),
        )
    public_event = event_caption_text(event_text) if show_event else ""
    if public_event:
        draw_translucent_rect(
            image,
            (max(6, image.shape[1] // 3), image.shape[0] - 18),
            (min(image.shape[1] - 7, image.shape[1] * 2 // 3), image.shape[0] - 7),
            state_color,
            0.72,
        )


def control_aligned_preview_frame(
    preview_gesture_frame: Optional[FaceGestureFrame],
    preview_captured_at: Optional[float],
    current_gesture_frame: Optional[FaceGestureFrame],
    continuity: FaceContinuityGate,
    now: float,
    preview_warning: Optional[str] = None,
) -> Optional[FaceGestureFrame]:
    """Show tracking geometry only when preview and control are both fresh."""
    if (
        preview_warning is not None
        or preview_gesture_frame is None
        or preview_captured_at is None
        or current_gesture_frame is None
        or now - preview_captured_at > continuity.max_gap
        or not continuity.is_fresh(now)
    ):
        return None
    return preview_gesture_frame


def render_preview(
    frame_bgr: np.ndarray,
    gesture_frame: Optional[FaceGestureFrame],
    gestures: GestureController,
    voice: Any,
    event_text: str,
    show_event: bool,
    size: tuple[int, int],
    tutorial: Optional[TutorialOverlay] = None,
    now: Optional[float] = None,
    preview_warning: Optional[str] = None,
    show_face_status: bool = True,
    assistant_busy: bool = False,
    assistant_prompt: str = "",
    wake_word: str = DEFAULT_WAKE_WORD,
) -> np.ndarray:
    image = cv2.resize(
        cv2.flip(frame_bgr, 1), size, interpolation=cv2.INTER_AREA
    )
    if gestures.manual_paused or gestures.control_state == gestures.PAUSED:
        mode_color = (102, 92, 255)
    elif gestures.control_state in (gestures.CALIBRATING, gestures.RECOVERING):
        mode_color = (76, 184, 255)
    elif assistant_busy:
        mode_color = (255, 137, 178)
    elif voice.listening:
        mode_color = (255, 137, 178)
    elif gestures.drag_active:
        mode_color = (102, 92, 255)
    elif gestures.scroll_mode:
        mode_color = (76, 184, 255)
    else:
        mode_color = (145, 220, 72)
    if gesture_frame is not None:
        h, w = image.shape[:2]
        bx, by, bw, bh = gesture_frame.bounding_box
        x, y = int(bx * w), int(by * h)
        width, height = int(bw * w), int(bh * h)
        cv2.rectangle(image, (x, y), (x + width, y + height), mode_color, 2)
        cv2.circle(
            image,
            (int(gesture_frame.control_point[0] * w), int(gesture_frame.control_point[1] * h)),
            6,
            mode_color,
            -1,
        )
    if (
        gestures.scroll_mode
        or gestures.drag_active
        or voice.listening
        or assistant_busy
    ):
        border_width = (
            5 if gestures.drag_active or voice.listening or assistant_busy else 3
        )
        cv2.rectangle(
            image,
            (3, 3),
            (image.shape[1] - 4, image.shape[0] - 4),
            mode_color,
            border_width,
        )
    progress_now = time.monotonic() if now is None else now
    try:
        image = _draw_preview_hud(
            image,
            gestures,
            voice,
            event_text,
            show_event,
            progress_now,
            preview_warning,
            gesture_frame is not None,
            show_face_status,
            assistant_busy,
            assistant_prompt,
        )
    except (OSError, RuntimeError):
        _draw_preview_hud_fallback(
            image,
            gestures,
            voice,
            event_text,
            show_event,
            progress_now,
            preview_warning,
            gesture_frame is not None,
            show_face_status,
            assistant_busy,
            assistant_prompt,
        )
    if tutorial is not None and tutorial.visible:
        # Keep the guide in the same native window so macOS cannot hide a
        # second HighGUI window behind the camera preview. The camera pixels
        # remain unchanged on the left; the Korean guide occupies only the
        # fixed panel appended on the right.
        panel = render_tutorial_panel(
            gestures.voice_enabled,
            tutorial_panel_size(size),
            gestures.voice_eye_hold.duration,
            wake_word,
        )
        image = np.concatenate((image, panel), axis=1)
    return image


def apply_adaptive_startup_profile(
    args: argparse.Namespace,
    learner: AdaptiveLearner,
) -> None:
    """Apply one bounded snapshot before controllers share the same settings."""
    snapshot = learner.snapshot(
        fallback_search_engine="google",
        intent_radius=args.intent_radius,
        horizontal_deadzone=args.horizontal_deadzone,
        vertical_deadzone=args.vertical_deadzone,
        vertical_gain=args.vertical_gain,
        down_gain=args.down_gain,
        sensitivity=args.sensitivity,
    )
    original_motion_values = {
        "horizontal_deadzone": float(args.horizontal_deadzone),
        "horizontal_stop_deadzone": float(args.horizontal_stop_deadzone),
        "vertical_deadzone": float(args.vertical_deadzone),
        "vertical_stop_deadzone": float(args.vertical_stop_deadzone),
    }
    learned_options = (
        (
            "--horizontal-deadzone",
            "horizontal_deadzone",
            snapshot.motion.horizontal_deadzone,
        ),
        (
            "--horizontal-stop-deadzone",
            "horizontal_stop_deadzone",
            snapshot.motion.horizontal_stop_deadzone,
        ),
        (
            "--vertical-deadzone",
            "vertical_deadzone",
            snapshot.motion.vertical_deadzone,
        ),
        (
            "--vertical-stop-deadzone",
            "vertical_stop_deadzone",
            snapshot.motion.vertical_stop_deadzone,
        ),
        (
            "--vertical-gain",
            "vertical_gain",
            snapshot.motion.vertical_gain,
        ),
        (
            "--down-gain",
            "down_gain",
            snapshot.motion.down_gain,
        ),
        (
            "--sensitivity",
            "sensitivity",
            snapshot.motion.sensitivity,
        ),
    )
    for option, attribute, learned_value in learned_options:
        if option in args.explicit_options:
            continue
        setattr(args, attribute, float(learned_value))
    for activation_name, stop_name, stop_option in (
        (
            "horizontal_deadzone",
            "horizontal_stop_deadzone",
            "--horizontal-stop-deadzone",
        ),
        (
            "vertical_deadzone",
            "vertical_stop_deadzone",
            "--vertical-stop-deadzone",
        ),
    ):
        activation = float(getattr(args, activation_name))
        stop = float(getattr(args, stop_name))
        if 0.0 <= stop < activation:
            continue
        if stop_option in args.explicit_options:
            setattr(
                args,
                activation_name,
                original_motion_values[activation_name],
            )
        else:
            setattr(
                args,
                stop_name,
                max(0.0, min(activation * 0.80, activation - 0.001)),
            )
    if "--intent-radius" not in args.explicit_options:
        args.intent_radius = float(snapshot.intent_radius)
    if "--screen-radius" not in args.explicit_options:
        args.screen_radius = float(args.intent_radius)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    configure_debug_output(args.debug)
    project_dir = runtime_resource_directory()
    state_dir = runtime_state_directory()
    try:
        if running_as_macos_app_bundle():
            # A signed app bundle is read-only.  User choices live outside the
            # bundle and take precedence because dotenv loading never
            # overwrites an existing process value.
            load_environment_file(state_dir / ".env")
            load_environment_file(project_dir / "default.env")
        else:
            load_environment_file(project_dir / ".env")
        computer_agent_config = AgentConfig.from_env(
            project_dir=state_dir
        )
    except AgentConfigurationError as exc:
        print(f"[에이전트 설정 오류] {exc}", file=sys.stderr)
        return 2
    args.computer_agent_enabled = computer_agent_config.enabled
    args.computer_agent_config = computer_agent_config
    if args.doctor:
        return run_doctor(args)

    instance_lock = ExclusiveProcessLock(head_mouse_lock_path())
    try:
        instance_acquired = instance_lock.acquire_with_retry()
    except OSError as exc:
        print(f"실행 상태 잠금 실패: {exc}", file=sys.stderr)
        return 2
    if not instance_acquired:
        print("헤드 마우스가 이미 실행 중입니다.")
        return 0

    if not ensure_runtime_control_permissions(
        args,
        output=lambda message: print(message, file=sys.stderr),
    ):
        # Do not open the camera or accept speech when macOS would discard the
        # resulting AX/mouse action. The native request has been issued; a
        # fresh process is required after the user grants it.
        instance_lock.close()
        return 2

    stop_event = SafetyStopEvent()
    cleanup = IdempotentCleanup(stop_event)
    previous_sigterm_handler: Any = None
    sigterm_handler_installed = False
    try:
        previous_sigterm_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(
            signal.SIGTERM,
            lambda _signum, _frame: stop_event.set(),
        )
        sigterm_handler_installed = True
    except (OSError, ValueError):
        # Unit tests may call main from a worker thread. macOS launchd always
        # starts the real application on the process main thread.
        pass
    adaptive_learner: Optional[AdaptiveLearner] = None
    agent_memory_learner: Optional[AgentMemoryLearner] = None
    if not args.no_user_adaptation:
        try:
            adaptation_store = AdaptiveProfileStore(
                Path(args.adaptation_profile).expanduser()
            )
            adaptive_learner = AdaptiveLearner.from_store(adaptation_store)
            apply_adaptive_startup_profile(args, adaptive_learner)
            cleanup.adaptive_learner = adaptive_learner
            if adaptation_store.last_error is not None:
                debug_log(
                    "사용자 적응 프로필 초기화: "
                    f"{adaptation_store.last_error}",
                    error=True,
                )
        except (OSError, TypeError, ValueError) as exc:
            # Personalization is optional. A damaged profile must never keep
            # the head mouse from starting with its normal defaults.
            adaptive_learner = None
            debug_log(f"사용자 적응 비활성: {exc}", error=True)
        try:
            agent_memory_store = AgentMemoryStore()
            agent_memory_learner = AgentMemoryLearner.from_store(
                agent_memory_store
            )
            cleanup.agent_memory_learner = agent_memory_learner
            if agent_memory_store.last_error is not None:
                debug_log(
                    "에이전트 기억 초기화: "
                    f"{agent_memory_store.last_error}",
                    error=True,
                )
        except (OSError, TypeError, ValueError) as exc:
            agent_memory_learner = None
            debug_log(f"에이전트 기억 비활성: {exc}", error=True)
    exit_code = 0
    pyautogui.PAUSE = 0
    pyautogui.FAILSAFE = True
    try:
        mouse = PyAutoGuiMouse(stop_event)
        camera = BuiltInCamera(stop_event)
        cleanup.camera = camera
        analyzer = VisionGestureAnalyzer(args.control_point_y_weight)
        worker = VisionWorker(
            camera.frames, analyzer, stop_event, preview_fps=args.preview_fps
        )
        cleanup.worker = worker
        voice = create_voice_dictation(args.language, args.no_voice)
        if voice.available:
            voice.configure_wake_word(args.wake_word)
        cleanup.voice = voice
        screen_width, screen_height = resolve_screen_size()
        screen_assistant: Optional[ScreenAssistantWorker] = None
        screen_overlay: Optional[ScreenRadiusOverlay] = None
        status_overlay: Optional[TopRightStatusOverlay] = None
        if not args.no_status_overlay:
            status_overlay = TopRightStatusOverlay()
            cleanup.status_overlay = status_overlay
            if not status_overlay.available:
                debug_log(
                    f"경고: 상태 표시 비활성: {status_overlay.error}",
                    error=True,
                )
        trajectory_buffer: Optional[TrajectoryBuffer] = (
            TrajectoryBuffer() if args.screen_assistant else None
        )

        def identity_below_radius_overlay(
            point: tuple[float, float],
        ) -> Optional[tuple[int, int]]:
            radius_window_number = (
                screen_overlay.window_number
                if screen_overlay is not None
                else None
            )
            status_window_number = (
                status_overlay.window_number
                if status_overlay is not None
                else None
            )
            ignored = tuple(
                number
                for number in (
                    radius_window_number,
                    status_window_number,
                )
                if number is not None
            )
            return window_identity_at_point(point, ignored)

        if args.screen_assistant:
            try:
                if not args.no_screen_overlay:
                    screen_overlay = ScreenRadiusOverlay(
                        args.intent_radius
                    )
                    cleanup.screen_overlay = screen_overlay
                    if not screen_overlay.available:
                        debug_log(
                            f"경고: 화면 범위 표시 비활성: {screen_overlay.error}",
                            error=True,
                        )

                def capture_without_radius_overlay() -> np.ndarray:
                    radius_window_number = (
                        screen_overlay.window_number
                        if screen_overlay is not None
                        else None
                    )
                    status_window_number = (
                        status_overlay.window_number
                        if status_overlay is not None
                        else None
                    )
                    return quartz_primary_screen_rgb(
                        excluded_owner_pids=(os.getpid(),),
                        unmasked_excluded_window_numbers=tuple(
                            number
                            for number in (
                                radius_window_number,
                                status_window_number,
                            )
                            if number is not None
                        ),
                    )

                screen_capture = PyAutoGuiCircularCapture(
                    screenshot_fn=capture_without_radius_overlay,
                    window_identity_fn=identity_below_radius_overlay,
                    ignored_owner_pids=(os.getpid(),),
                )
                relaxed_screen_policy = args.screen_policy == "relaxed"
                screen_planner: Any
                if args.ax_intent_only:
                    # Never invoked: the worker closes after the deterministic
                    # resolver when visual fallback is disabled.
                    screen_planner = object()
                else:
                    screen_planner = OllamaVisionClient(
                        args.screen_llm_url,
                        args.screen_model,
                        timeout=args.screen_timeout,
                        relaxed_policy=relaxed_screen_policy,
                    )
                interaction_logger = None
                if not args.no_interaction_log:
                    interaction_logger = PrivacyJSONLLogger(
                        Path(args.interaction_log).expanduser()
                    )
                intent_resolver = TrajectoryIntentResolver(
                    radius=args.intent_radius,
                    grid_spacing=args.intent_grid_spacing,
                    min_score=args.intent_auto_score,
                    min_margin=args.intent_auto_margin,
                    prompt_timeout=args.intent_prompt_timeout,
                    screen_bounds=(
                        0.0, 0.0, float(screen_width), float(screen_height)
                    ),
                    window_identity_fn=identity_below_radius_overlay,
                    logger=interaction_logger,
                )
                screen_assistant = ScreenAssistantWorker(
                    screen_planner,
                    radius=args.screen_radius,
                    min_confidence=args.screen_confidence,
                    capture=screen_capture,
                    relaxed_policy=relaxed_screen_policy,
                    intent_resolver=intent_resolver,
                    allow_visual_fallback=not args.ax_intent_only,
                )
                cleanup.screen_assistant = screen_assistant
            except ScreenAssistantError as exc:
                if screen_overlay is not None:
                    screen_overlay.close()
                    screen_overlay = None
                print("명령 제어 사용 불가", file=sys.stderr)
                debug_log(f"화면 도우미 초기화 실패: {exc}", error=True)

        computer_agent: Optional[ComputerAgentController] = None
        if computer_agent_config.enabled:
            def capture_for_computer_agent() -> np.ndarray:
                # Build the API screenshot from every unrelated on-screen
                # CoreGraphics window.  Excluding this process by owner PID
                # removes the live webcam preview without hiding/flashing it.
                # The radius overlay is click-through, so it is omitted without
                # an occlusion mask; the non-click-through preview is masked.
                overlay_window_number = (
                    screen_overlay.window_number
                    if screen_overlay is not None
                    else None
                )
                status_window_number = (
                    status_overlay.window_number
                    if status_overlay is not None
                    else None
                )
                return quartz_primary_screen_rgb(
                    excluded_owner_pids=(os.getpid(),),
                    unmasked_excluded_window_numbers=(
                        tuple(
                            number
                            for number in (
                                overlay_window_number,
                                status_window_number,
                            )
                            if number is not None
                        )
                    ),
                )

            def agent_unicode_type(
                text: str,
                task_cancel_event: Optional[threading.Event] = None,
            ) -> bool:
                class CombinedStop:
                    def is_set(self) -> bool:
                        return bool(
                            stop_event.is_set()
                            or stop_event.external_actions_blocked()
                            or (
                                task_cancel_event is not None
                                and task_cancel_event.is_set()
                            )
                        )

                    def run_if_clear(
                        self, action: Callable[[], Any]
                    ) -> tuple[bool, Optional[Any]]:
                        def run_under_process_gate():
                            return run_if_not_stopped(stop_event, action)

                        task_runner = getattr(
                            task_cancel_event, "run_if_clear", None
                        )
                        if callable(task_runner):
                            admitted, nested = task_runner(
                                run_under_process_gate
                            )
                            if not admitted:
                                return False, None
                            return nested
                        if (
                            task_cancel_event is not None
                            and task_cancel_event.is_set()
                        ):
                            return False, None
                        return run_under_process_gate()

                return type_unicode_text(text, CombinedStop())

            def agent_semantic_tool(
                plan: Any,
                task_cancel_event: Optional[threading.Event] = None,
            ) -> tuple[bool, str]:
                """Execute one model-selected high-level tool through validators."""
                action_type = str(
                    getattr(plan, "action_type", "")
                ).strip().casefold()
                payload = {
                    "tool": action_type,
                    "target": str(getattr(plan, "target", "")),
                    "direction": "",
                    "amount": 0,
                    "shortcut": "",
                    "confidence": float(
                        getattr(plan, "confidence", 0.0)
                    ),
                    "message": "",
                    "query": str(getattr(plan, "query", "")),
                    "url": str(getattr(plan, "url", "")),
                    "browser": str(getattr(plan, "browser", "")),
                    "search_engine": str(
                        getattr(plan, "search_engine", "")
                    ),
                }
                try:
                    decision = validate_voice_agent_payload(payload)
                except (TypeError, ValueError, OverflowError) as exc:
                    return False, f"고수준 도구 검증 실패: {exc}"

                class CombinedAgentStop:
                    def is_set(self) -> bool:
                        return bool(
                            stop_event.is_set()
                            or stop_event.external_actions_blocked()
                            or (
                                task_cancel_event is not None
                                and task_cancel_event.is_set()
                            )
                        )

                    def external_actions_blocked(self) -> bool:
                        return self.is_set()

                    def run_if_clear(
                        self, action: Callable[[], Any]
                    ) -> tuple[bool, Optional[Any]]:
                        def run_under_process_gate():
                            return run_if_not_stopped(stop_event, action)

                        task_runner = getattr(
                            task_cancel_event, "run_if_clear", None
                        )
                        if callable(task_runner):
                            admitted, nested = task_runner(
                                run_under_process_gate
                            )
                            if not admitted:
                                return False, None
                            return nested
                        if (
                            task_cancel_event is not None
                            and task_cancel_event.is_set()
                        ):
                            return False, None
                        return run_under_process_gate()

                executed, detail = execute_voice_agent_decision(
                    decision,
                    controllable_frontmost_application_pid(),
                    mouse,
                    CombinedAgentStop(),
                    frontmost_pid_fn=(
                        controllable_frontmost_application_pid
                    ),
                    preferred_search_engine=(
                        adaptive_learner.preferred_search_engine("google")
                        if adaptive_learner is not None
                        else "google"
                    ),
                )
                return bool(executed), str(detail)

            def agent_route_result(
                action_types: tuple[str, ...],
                success: bool,
                context: dict[str, str],
            ) -> None:
                """Persist a verified, argument-free execution route."""
                if agent_memory_learner is None or not action_types:
                    return
                route = canonical_agent_route(action_types)
                if route is None:
                    return
                intent, tools = route
                agent_memory_learner.record_route(
                    intent,
                    tools,
                    success=bool(success),
                    verified=True,
                    app_context=coarse_agent_app_context(
                        context.get("active_application", "")
                    ),
                    time_bucket=current_agent_time_bucket(),
                )
                agent_memory_learner.flush()

            agent_computer = MacOSComputer(
                mouse=mouse,
                screenshot_fn=capture_for_computer_agent,
                type_text_fn=agent_unicode_type,
                max_image_width=(
                    computer_agent_config.capture_max_width
                ),
                max_image_height=(
                    computer_agent_config.capture_max_height
                ),
                dry_run=computer_agent_config.dry_run,
                key_down_fn=mouse.key_down,
                key_up_fn=mouse.key_up,
                key_press_fn=mouse.press_key,
                # One stability/capture phase belongs after the complete
                # Responses action batch, not after each individual action.
                stabilize_after_action=False,
            )
            computer_agent = create_computer_agent_controller(
                computer_agent_config,
                agent_computer,
                context_fn=lambda: computer_agent_active_context(),
                semantic_tool_fn=agent_semantic_tool,
                route_result_fn=agent_route_result,
            )
            cleanup.computer_agent = computer_agent

        last_external_frontmost_pid: Optional[int] = None

        def controllable_frontmost_application_pid() -> Optional[int]:
            """Look through the preview and speech helper when they own focus."""
            nonlocal last_external_frontmost_pid
            native_pid = frontmost_application_pid()
            if native_pid is None:
                return last_external_frontmost_pid
            native_is_internal = is_internal_head_mouse_pid(
                native_pid,
                os.getpid(),
            )
            if not native_is_internal:
                if int(native_pid) > 0:
                    last_external_frontmost_pid = int(native_pid)
                return native_pid
            try:
                preferred_anchor = tuple(map(float, mouse.position()))
            except Exception:
                return last_external_frontmost_pid or native_pid
            ignored_pids = tuple(
                dict.fromkeys((os.getpid(), int(native_pid)))
            )
            resolved_pid = frontmost_pid_below_own_preview(
                native_pid,
                os.getpid(),
                preferred_anchor,
                (float(screen_width), float(screen_height)),
                identity_below_radius_overlay,
                ignored_owner_pids=ignored_pids,
            )
            try:
                normalized_pid = int(resolved_pid or 0)
            except (TypeError, ValueError, OverflowError):
                normalized_pid = 0
            if (
                normalized_pid > 0
                and not is_internal_head_mouse_pid(
                    normalized_pid,
                    os.getpid(),
                )
            ):
                last_external_frontmost_pid = normalized_pid
                return normalized_pid
            return last_external_frontmost_pid

        def computer_agent_active_context() -> dict[str, Any]:
            """Return current identity and aggregate, content-free hints."""
            pid = controllable_frontmost_application_pid()
            try:
                normalized_pid = int(pid or 0)
            except (TypeError, ValueError, OverflowError):
                return {}
            if normalized_pid <= 0:
                return {}
            application_label = f"pid:{normalized_pid}"
            try:
                application = (
                    NSRunningApplication
                    .runningApplicationWithProcessIdentifier_(normalized_pid)
                )
                if application is not None:
                    application_label = str(
                        application.bundleIdentifier()
                        or application.localizedName()
                        or application_label
                    )
            except Exception:
                pass
            context: dict[str, Any] = {
                "active_application": application_label,
                "active_pid": str(normalized_pid),
            }
            focused_identity = focused_accessibility_identity(normalized_pid)
            if focused_identity:
                context["focused_element"] = focused_identity
            planner_hints: dict[str, Any] = {}
            if adaptive_learner is not None:
                try:
                    planner_hints["preferences"] = (
                        adaptive_learner.planner_hints()
                    )
                except Exception:
                    pass
            if agent_memory_learner is not None:
                try:
                    route_hints = (
                        agent_memory_learner.planner_hints_for_context(
                            app_context=coarse_agent_app_context(
                                application_label
                            ),
                            time_bucket=current_agent_time_bucket(),
                        )
                    )
                    if len(route_hints):
                        planner_hints["proven_routes"] = (
                            route_hints.to_payload()
                        )
                except Exception:
                    pass
            if planner_hints:
                context["planner_hints"] = planner_hints
            try:
                preferred_anchor = tuple(map(float, mouse.position()))
                window = frontmost_window_context(
                    normalized_pid,
                    preferred_anchor,
                    ignored_owner_pids=(os.getpid(),),
                    screen_bounds=(
                        0.0,
                        0.0,
                        float(screen_width),
                        float(screen_height),
                    ),
                    identity_fn=identity_below_radius_overlay,
                )
                if window is not None:
                    owner_pid, window_number = map(int, window.identity)
                    context["active_window"] = (
                        f"{owner_pid}:{window_number}"
                    )
            except Exception:
                pass
            return context

        profile_store = CalibrationProfileStore()
        gestures = GestureController(
            mouse,
            args.vertical_gain,
            args.down_gain,
            args.scroll_deadzone,
            args.face_loss_pause,
            voice_enabled=voice.available,
            profile_store=profile_store,
            recovery_horizontal_deadzone=args.horizontal_deadzone,
            recovery_vertical_deadzone=args.vertical_deadzone,
            scroll_speed=args.scroll_speed,
            voice_eye_hold_seconds=args.voice_hold_seconds,
            eye_voice_trigger_enabled=False,
        )
        cleanup.gestures = gestures
        if status_overlay is not None and status_overlay.available:
            status_overlay.update(
                StatusOverlayPresentation(
                    "보정 중",
                    "정면 유지 · 0/24",
                    (103, 190, 255),
                )
            )
        def observe_adaptive_head_motion(
            raw_x: float,
            raw_y: float,
            stable_neutral: bool,
        ) -> None:
            if adaptive_learner is None:
                return
            adaptive_learner.observe_head_sample(
                raw_x,
                raw_y,
                active=True,
                stable_neutral=stable_neutral,
                purposeful_success=False,
            )

        controller = CursorController(
            screen_width,
            screen_height,
            args.sensitivity,
            args.smoothing,
            mouse,
            profile_store,
            args.vertical_gain,
            args.down_gain,
            args.vertical_deadzone,
            args.vertical_stop_deadzone,
            horizontal_deadzone=args.horizontal_deadzone,
            horizontal_stop_deadzone=args.horizontal_stop_deadzone,
            braking=args.braking,
            precision_speed_fraction=args.precision_speed_fraction,
            hold_acceleration_time=args.hold_acceleration_time,
            adaptive_response=not args.no_adaptive_response,
            position_observer=(
                (
                    lambda sample_at, x, y: trajectory_buffer.add(
                        x, y, sample_at
                    )
                )
                if trajectory_buffer is not None
                else None
            ),
            motion_observer=(
                observe_adaptive_head_motion
                if adaptive_learner is not None
                else None
            ),
        )

        def record_adaptive_action(
            category: str,
            source: str,
            success: bool,
            *,
            consume_motion: bool = False,
        ) -> None:
            if adaptive_learner is None:
                return
            normalized_source = (
                source
                if source in {"head", "voice", "text", "agent",
                              "accessibility", "vision"}
                else "agent"
            )
            adaptive_learner.observe_action(
                category,
                normalized_source,
                success=bool(success),
            )
            if not success or not consume_motion:
                return
            peak = controller.consume_adaptive_motion_peak()
            if peak is not None:
                adaptive_learner.observe_head_sample(
                    peak[0],
                    peak[1],
                    active=True,
                    purposeful_success=True,
                )

        def record_voice_agent_adaptation(
            decision: VoiceAgentDecision,
            success: bool,
            source: str,
        ) -> None:
            category = {
                VoiceAgentTool.ACTIVATE_APP: "app_action",
                VoiceAgentTool.SCROLL: "scroll",
                VoiceAgentTool.HOTKEY: "hotkey",
                VoiceAgentTool.SCREEN_ACTIVATE: "screen_action",
                VoiceAgentTool.WEB_SEARCH: "web_search",
                VoiceAgentTool.OPEN_URL: "web_search",
            }.get(decision.tool, "voice_command")
            record_adaptive_action(
                category,
                source,
                success,
                consume_motion=bool(
                    success
                    and decision.tool == VoiceAgentTool.SCREEN_ACTIVATE
                ),
            )
            if (
                adaptive_learner is not None
                and decision.tool == VoiceAgentTool.WEB_SEARCH
            ):
                adaptive_learner.record_search_engine(
                    decision.search_engine
                    or adaptive_learner.preferred_search_engine("google"),
                    explicit=bool(decision.search_engine),
                    success=bool(success),
                )

        def preferred_adaptive_search_engine() -> str:
            if adaptive_learner is None:
                return "google"
            return adaptive_learner.preferred_search_engine("google")

        tutorial = TutorialOverlay(visible=not args.no_tutorial)
        if tutorial.visible:
            stop_event.block_external_actions()
            gestures.request_manual_pause()
            controller.stop(reacquire_position=True)

        preview_title = (
            "헤드 마우스 · ⌃⌥T 텍스트 명령 · H 사용법 · "
            "P 일시정지 · R 다시 시작 · Q 종료"
        )
        preview_size = (480, 360)
        cv2.namedWindow(preview_title, cv2.WINDOW_NORMAL)
        cleanup.destroy_windows = cv2.destroyAllWindows
        displayed_preview_size = resize_preview_window(
            preview_title,
            preview_size,
            tutorial.visible,
            (screen_width, screen_height),
        )
        cv2.moveWindow(
            preview_title,
            *preview_window_position(
                (screen_width, screen_height), displayed_preview_size
            ),
        )
        blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.imshow(
            preview_title,
            render_preview(
                blank_frame,
                None,
                gestures,
                voice,
                "",
                False,
                preview_size,
                tutorial,
                time.monotonic(),
                wake_word=args.wake_word,
            ),
        )
        # Cocoa can ignore a resize requested before the first native window
        # mapping. Reapply it after imshow so the inline panel is immediately
        # visible on the first frame as well.
        displayed_preview_size = resize_preview_window(
            preview_title,
            preview_size,
            tutorial.visible,
            (screen_width, screen_height),
        )
        cv2.moveWindow(
            preview_title,
            *preview_window_position(
                (screen_width, screen_height), displayed_preview_size
            ),
        )

        hotkey = EmergencyHotkey(stop_event)
        cleanup.hotkey = hotkey
        hotkey.start()
        if not stop_event.is_set():
            camera.start()
            worker.start()

        print(f"헤드 마우스 실행 · {HEAD_MOUSE_BUILD}")
        debug_log(
            f"실행 빌드: {HEAD_MOUSE_BUILD} | "
            f"소스: {Path(__file__).resolve()}"
        )
        debug_log(f"사용 카메라: {camera.name} (640x480)")
        if voice.available:
            permission_message = voice.permission_message()
            if permission_message:
                debug_log(f"음성 입력 권한: {permission_message}")
            print(f'음성 호출어: "{args.wake_word}"')
        else:
            print("음성 입력: 비활성화")
        print(
            "상태 표시: "
            + (
                "오른쪽 위"
                if status_overlay is not None and status_overlay.available
                else "꺼짐"
            )
        )
        print("텍스트 명령: Control+Option+T (전역) · T (미리보기)")
        if computer_agent is not None:
            print(
                "컴퓨터 에이전트: "
                f"{computer_agent_config.backend} · "
                f"{computer_agent_config.model}"
            )
            if computer_agent_config.backend == "local":
                print(
                    "로컬 모델 제한: context "
                    f"{computer_agent_config.local_num_ctx}"
                    " · output "
                    f"{computer_agent_config.local_num_predict}"
                )
            elif computer_agent_config.backend == "openai":
                print(
                    "OpenAI reasoning: "
                    f"{computer_agent_config.openai_reasoning_effort}"
                )
            if computer_agent_config.dry_run:
                print("[개발자 모드] 에이전트 dry-run · 입력 실행 안 함")
            if computer_agent_config.coordinate_diagnostic:
                print("[개발자 모드] 좌표 변환 진단 로그 켜짐")
        if screen_assistant is not None:
            debug_log(
                "화면 도우미: 커서+현재 창 AX"
                + (
                    " 전용"
                    if args.ax_intent_only
                    else f" 우선 · {args.screen_model} 시각 fallback"
                )
                + f" | 커서 범위 {args.intent_radius:g}px"
                + f" | 정책 {args.screen_policy}"
            )
            debug_log(
                "탐색 순서: 커서 주변 → 현재 창 전체 AX"
                + (
                    ""
                    if args.ax_intent_only
                    else " → 주 화면 전체 VLM"
                )
            )
            debug_log(
                "화면 범위 표시: "
                + (
                    "켜짐"
                    if screen_overlay is not None and screen_overlay.available
                    else "꺼짐"
                )
            )
            debug_log(
                "명령형 음성(예: '파일 첨부 버튼 눌러줘') → "
                "명확 후보 실행 · 애매 후보 1/2/3 · 위험 동작 확인"
            )
            debug_log(
                "진단 로그: "
                + (
                    "꺼짐"
                    if args.no_interaction_log
                    else str(Path(args.interaction_log).expanduser())
                )
            )
        timeouts = ConsecutiveTimeoutTracker(args.camera_timeout_retries)
        continuity = FaceContinuityGate(max_gap=0.25)
        next_timeout_at = time.monotonic() + 1.0
        event_text = ""
        event_display_until = 0.0
        current_gesture_frame: Optional[FaceGestureFrame] = None
        last_frame_bgr = blank_frame
        preview_gesture_frame: Optional[FaceGestureFrame] = None
        last_preview_captured_at: Optional[float] = None
        preview_error: Optional[str] = None
        preview_started_at = time.monotonic()
        # A green preview box must never outlive the face sample admitted by
        # the safety gate. Lower preview FPS may therefore show a STALE badge
        # instead of implying that an old face box is still control-valid.
        preview_stale_after = continuity.max_gap
        last_vision_error: Optional[str] = None
        vision_error_until = 0.0
        voice_screen_anchor: Optional[tuple[float, float]] = None
        voice_screen_identity: Optional[tuple[int, int]] = None
        voice_frontmost_anchor: Optional[tuple[float, float]] = None
        voice_frontmost_identity: Optional[tuple[int, int]] = None
        voice_trajectory_snapshot: Optional[TrajectorySnapshot] = None
        voice_frontmost_pid: Optional[int] = None
        voice_raw_frontmost_pid: Optional[int] = None
        pending_text_command: Optional[PendingTextCommand] = None
        text_command_capture_after: Optional[float] = None
        screen_request_source = "voice"
        pending_compound_followup: Optional[
            PendingCompoundFollowup
        ] = None
        deferred_key: Optional[int] = None
        shortcut_confirmation = ConsequentialShortcutConfirmation(
            DEFAULT_VOICE_CONFIRMATION_TIMEOUT
        )
        followup_voice_kind: Optional[str] = None
        next_preview_render_at = 0.0
        agent_confirmation_prompt = ""
        next_adaptation_flush_at = time.monotonic() + 60.0
        startup_voice_gate = StartupVoiceGate(
            pending=bool(args.listen_on_start and voice.available)
        )

        def capture_command_context(
            reference_at: float,
            requested_frontmost_pid: Optional[int] = None,
            requested_raw_frontmost_pid: Optional[int] = None,
        ) -> None:
            """Freeze the target before speech or a modal can take focus."""
            nonlocal voice_screen_anchor, voice_screen_identity
            nonlocal voice_frontmost_anchor, voice_frontmost_identity
            nonlocal voice_trajectory_snapshot, voice_frontmost_pid
            nonlocal voice_raw_frontmost_pid
            voice_frontmost_pid = (
                requested_frontmost_pid
                if requested_frontmost_pid is not None
                else controllable_frontmost_application_pid()
            )
            voice_raw_frontmost_pid = (
                requested_raw_frontmost_pid
                if requested_raw_frontmost_pid is not None
                else frontmost_application_pid()
            )
            try:
                frozen_requested_pid = int(voice_frontmost_pid or 0)
            except (TypeError, ValueError, OverflowError):
                frozen_requested_pid = 0
            voice_screen_anchor = None
            voice_screen_identity = None
            voice_frontmost_anchor = None
            voice_frontmost_identity = None
            voice_trajectory_snapshot = None
            if screen_assistant is None:
                return
            try:
                position = mouse.position()
                voice_screen_anchor = (
                    float(position[0]),
                    float(position[1]),
                )
                identity_fn = getattr(
                    screen_assistant.capture,
                    "window_identity_fn",
                    None,
                )
                if callable(identity_fn):
                    voice_screen_identity = identity_fn(voice_screen_anchor)
                    front_context = frontmost_window_context(
                        voice_frontmost_pid,
                        voice_screen_anchor,
                        ignored_owner_pids=(os.getpid(),),
                        screen_bounds=(
                            0.0,
                            0.0,
                            float(screen_width),
                            float(screen_height),
                        ),
                        identity_fn=identity_fn,
                    )
                    (
                        frozen_context_pid,
                        frozen_context_anchor,
                        frozen_context_identity,
                    ) = freeze_requested_frontmost_context(
                        frozen_requested_pid,
                        front_context,
                    )
                    if frozen_context_pid is not None:
                        voice_frontmost_pid = frozen_context_pid
                    voice_frontmost_anchor = frozen_context_anchor
                    voice_frontmost_identity = frozen_context_identity
                if trajectory_buffer is not None:
                    voice_trajectory_snapshot = trajectory_buffer.snapshot(
                        reference_at
                    )
            except Exception as exc:
                debug_log(
                    f"명령 기준 화면 확인 경고: {exc}",
                    error=True,
                )

        def restore_command_target_application() -> bool:
            """Return focus from the text modal to its frozen target process."""
            nonlocal voice_frontmost_pid
            nonlocal voice_frontmost_anchor, voice_frontmost_identity
            nonlocal voice_screen_anchor, voice_screen_identity
            if (
                stop_event.is_set()
                or stop_event.external_actions_blocked()
                or gestures.manual_paused
            ):
                return False
            try:
                target_pid = int(voice_frontmost_pid or 0)
            except (TypeError, ValueError, OverflowError):
                target_pid = 0
            if target_pid <= 0 or is_internal_head_mouse_pid(
                target_pid,
                os.getpid(),
            ):
                try:
                    target_pid = int(
                        controllable_frontmost_application_pid() or 0
                    )
                except (TypeError, ValueError, OverflowError):
                    target_pid = 0
            if target_pid <= 0 or is_internal_head_mouse_pid(
                target_pid,
                os.getpid(),
            ):
                return False
            voice_frontmost_pid = target_pid

            try:
                restored = restore_frozen_application_focus(
                    target_pid,
                    stop_event,
                    manual_paused_fn=lambda: gestures.manual_paused,
                    actual_frontmost_pid_fn=frontmost_application_pid,
                    timeout=1.25,
                )
            except Exception as exc:
                debug_log(f"텍스트 명령 대상 복귀 경고: {exc}", error=True)
                return False
            if not restored:
                return False

            preferred_anchor = (
                voice_frontmost_anchor
                or voice_screen_anchor
            )
            if preferred_anchor is None:
                try:
                    preferred_anchor = tuple(map(float, mouse.position()))
                except Exception:
                    return voice_frontmost_identity is None

            if (
                voice_frontmost_anchor is not None
                and voice_frontmost_identity is not None
            ):
                try:
                    if (
                        identity_below_radius_overlay(
                            voice_frontmost_anchor
                        )
                        == voice_frontmost_identity
                    ):
                        return True
                except Exception:
                    pass

            live_context = restored_application_window_context(
                target_pid,
                preferred_anchor,
                (float(screen_width), float(screen_height)),
                identity_below_radius_overlay,
                current_frontmost_pid_fn=frontmost_application_pid,
                ignored_owner_pids=(os.getpid(),),
            )
            if live_context is None:
                # PID-only commands such as shortcuts can still proceed when
                # the original capture had no concrete window.  A previously
                # frozen window, however, must be rebound to another verified
                # window owned by the same process.
                return voice_frontmost_identity is None

            voice_frontmost_anchor = tuple(map(float, live_context.anchor))
            voice_frontmost_identity = tuple(map(int, live_context.identity))
            try:
                live_screen_identity = (
                    identity_below_radius_overlay(voice_screen_anchor)
                    if voice_screen_anchor is not None
                    else None
                )
            except Exception:
                live_screen_identity = None
            if (
                live_screen_identity is not None
                and int(live_screen_identity[0]) == target_pid
            ):
                voice_screen_identity = tuple(
                    map(int, live_screen_identity)
                )
            else:
                voice_screen_anchor = voice_frontmost_anchor
                voice_screen_identity = voice_frontmost_identity
            debug_log("텍스트 명령 대상 창 갱신")
            return True

        def cancel_computer_agent(reason: str) -> bool:
            if computer_agent is None:
                return False
            return computer_agent.cancel_current(reason)

        def apply_pending_corner_recovery(handled_at: float) -> bool:
            nonlocal event_text, event_display_until
            nonlocal voice_screen_anchor, voice_screen_identity
            nonlocal voice_frontmost_anchor, voice_frontmost_identity
            nonlocal voice_trajectory_snapshot, voice_frontmost_pid
            nonlocal voice_raw_frontmost_pid
            notice = mouse.consume_corner_recovery()
            if notice is None:
                return False
            cancel_computer_agent("모서리 보호")
            event_text = process_corner_recovery(
                notice,
                gestures,
                controller,
                stop_event,
                voice,
                screen_assistant,
            )
            shortcut_confirmation.cancel()
            event_display_until = handled_at + 2.5
            voice_screen_anchor = None
            voice_screen_identity = None
            voice_frontmost_anchor = None
            voice_frontmost_identity = None
            voice_trajectory_snapshot = None
            voice_frontmost_pid = None
            voice_raw_frontmost_pid = None
            restore_x, restore_y = notice.restore_point
            if gestures.corner_position_ready:
                next_step = (
                    "고개 중앙 후 R/전역 재개"
                    if gestures.manual_paused
                    else "고개 중앙 후 자동 재개"
                )
                debug_log(
                    "모서리 감지 · 직전 안전 위치 "
                    f"({restore_x}, {restore_y}) · {next_step}"
                )
            else:
                debug_log(
                    "모서리 감지 · 위치 복구 실패 · "
                    "물리 커서를 모서리 밖으로 이동 후 R",
                    error=True,
                )
            return True

        def apply_tutorial_transition(transition: str, handled_at: float) -> None:
            nonlocal event_text, event_display_until
            cancel_computer_agent("사용법 열기")
            if screen_assistant is not None:
                screen_assistant.cancel_current()
            shortcut_confirmation.cancel()
            stop_event.block_external_actions()
            gestures.request_manual_pause()
            controller.stop(reacquire_position=True)
            cancel_voice_for_safety(voice)
            displayed_size = resize_preview_window(
                preview_title,
                preview_size,
                transition == "opened",
                (screen_width, screen_height),
            )
            cv2.moveWindow(
                preview_title,
                *preview_window_position(
                    (screen_width, screen_height), displayed_size
                ),
            )
            event_text = (
                "TUTORIAL OPENED" if transition == "opened" else "TUTORIAL CLOSED"
            )
            event_display_until = handled_at + 1.8

        def handle_tutorial_key(key: int, handled_at: float) -> Optional[str]:
            transition = tutorial.handle_key(key)
            if transition is None:
                return None
            apply_tutorial_transition(
                "opened" if transition == "opened" else "closed",
                handled_at,
            )
            return transition

        def commit_started_voice_mode() -> tuple[bool, str]:
            """Release pointer modes before a live microphone session proceeds."""

            nonlocal event_text, event_display_until
            committed, detail = commit_voice_mode_safely(
                gestures,
                voice,
                controller,
                stop_event,
            )
            if committed:
                return True, ""
            event_text = "INPUT RELEASE FAILED"
            event_display_until = time.monotonic() + 2.0
            debug_log(f"{detail} · 제어 정지", error=True)
            return False, detail

        def start_followup_voice(kind: str, handled_at: float) -> tuple[bool, str]:
            """Start constrained prompt listening without enabling pointers."""

            nonlocal followup_voice_kind, event_text, event_display_until
            if kind not in {"screen", "shortcut"}:
                return False, "잘못된 후속 음성 종류"
            if voice.listening:
                followup_voice_kind = kind
                return True, "이미 듣는 중"
            if voice.wake_monitoring and not voice.suspend_wake_word():
                return False, "호출어 도우미 종료 실패"
            try:
                listening_mode = (
                    "confirmation" if kind == "shortcut" else "command"
                )
                launched, followup = run_if_not_stopped(
                    stop_event,
                    lambda: voice.start(listening_mode),
                )
                if launched and followup is not None:
                    started, message = followup
                else:
                    started, message = False, "CONTROL PAUSED"
            except VoiceUnavailableError as exc:
                started, message = False, str(exc)
            if not started:
                return False, str(message)
            committed, commit_message = commit_started_voice_mode()
            if not committed:
                return False, commit_message
            followup_voice_kind = kind
            event_text = (
                "선택 음성 대기" if kind == "screen" else "앱 종료 확인 · 듣는 중"
            )
            event_display_until = handled_at + 1.5
            return True, str(message)

        def begin_primary_voice(
            trigger_at: float,
            requested_frontmost_pid: Optional[int] = None,
        ) -> tuple[bool, str]:
            """Start the existing command recognizer after a completed wake turn."""

            nonlocal voice, event_text, event_display_until
            nonlocal voice_screen_anchor, voice_screen_identity
            nonlocal voice_frontmost_anchor, voice_frontmost_identity
            nonlocal voice_trajectory_snapshot, voice_frontmost_pid
            nonlocal voice_raw_frontmost_pid
            if (
                tutorial.visible
                or gestures.manual_paused
                or not gestures.armed
                or stop_event.external_actions_blocked()
            ):
                return False, "제어 정지"
            requested_raw_frontmost_pid = frontmost_application_pid()
            try:
                launched, voice_start_result = run_if_not_stopped(
                    stop_event, voice.start
                )
                if not launched:
                    return False, "제어 정지"
                assert voice_start_result is not None
                started, message = voice_start_result
            except VoiceUnavailableError as exc:
                debug_log(f"음성 도우미 비활성: {exc}", error=True)
                voice.cancel()
                voice = DisabledVoiceDictation()
                cleanup.voice = voice
                gestures.voice_enabled = False
                started, message = False, "음성 인식 사용 불가"
            if started:
                committed, commit_message = commit_started_voice_mode()
                if not committed:
                    return False, commit_message
                if (
                    computer_agent is not None
                    and not computer_agent_blocks_cursor(computer_agent)
                ):
                    computer_agent.voice_listening_started()
                capture_command_context(
                    trigger_at,
                    requested_frontmost_pid,
                    requested_raw_frontmost_pid,
                )
                event_text = "VOICE STARTING"
                event_display_until = time.monotonic() + 1.5
                return True, str(message)

            if computer_agent is not None:
                computer_agent.voice_listening_finished()
            voice_screen_anchor = None
            voice_screen_identity = None
            voice_frontmost_anchor = None
            voice_frontmost_identity = None
            voice_trajectory_snapshot = None
            voice_frontmost_pid = None
            voice_raw_frontmost_pid = None
            gestures.voice_finished(time.monotonic())
            return False, str(message)

        def begin_wake_word_voice(trigger_at: float) -> tuple[bool, str]:
            """Route a wake activation to a task, prompt response, or cancellation."""

            nonlocal event_text, event_display_until
            agent_pending = bool(
                computer_agent is not None and computer_agent.active
            )
            screen_prompt_pending = bool(
                screen_assistant is not None
                and screen_assistant.prompt_pending
            )
            shortcut_prompt_pending = shortcut_confirmation.pending(trigger_at)
            if agent_pending:
                try:
                    launched, voice_start_result = run_if_not_stopped(
                        stop_event, voice.start
                    )
                    if launched and voice_start_result is not None:
                        started, message = voice_start_result
                    else:
                        started, message = False, "제어 정지"
                except VoiceUnavailableError as exc:
                    started, message = False, str(exc)
                if started:
                    committed, commit_message = commit_started_voice_mode()
                    if not committed:
                        return False, commit_message
                    assert computer_agent is not None
                    computer_agent.begin_control_utterance()
                    event_text = "에이전트 음성 제어"
                    event_display_until = time.monotonic() + 1.5
                return started, str(message)
            if screen_prompt_pending:
                return start_followup_voice("screen", trigger_at)
            if shortcut_prompt_pending:
                return start_followup_voice("shortcut", trigger_at)
            return begin_primary_voice(
                trigger_at,
                controllable_frontmost_application_pid(),
            )

        while not stop_event.is_set():
            result = worker.get(timeout=0.008)
            if result is not None and text_command_capture_after is not None:
                if result.captured_at < text_command_capture_after:
                    result = None
                else:
                    text_command_capture_after = None
            now = time.monotonic()
            if (
                adaptive_learner is not None
                and now >= next_adaptation_flush_at
            ):
                try:
                    adaptive_learner.flush()
                except (OSError, TypeError, ValueError) as exc:
                    debug_log(
                        f"사용자 적응 저장 보류: {exc}",
                        error=True,
                    )
                next_adaptation_flush_at = now + 60.0

            if startup_voice_gate.should_attempt(
                now,
                voice_available=bool(voice.available),
                gestures_armed=bool(gestures.armed),
                voice_listening=bool(voice.listening),
            ):
                startup_started, startup_message = begin_primary_voice(
                    now,
                    controllable_frontmost_application_pid(),
                )
                if startup_started:
                    startup_voice_gate.complete()
                else:
                    debug_log(
                        "자동 음성 입력 준비 대기: "
                        f"{startup_message}"
                    )

            wake_event = voice.poll_wake_word(now)
            if wake_event is not None and wake_event.detected:
                debug_log("호출어 감지")
                print_voice_status("호출어", f'"{args.wake_word}"')
                wake_started, wake_message = begin_wake_word_voice(now)
                if not wake_started:
                    event_text = "WAKE BLOCKED"
                    event_display_until = now + 1.5
                    debug_log(
                        f"호출어 후 음성 시작 실패: {wake_message}",
                        error=True,
                    )
            elif wake_event is not None and wake_event.error:
                event_text = "WAKE ERROR"
                event_display_until = now + 1.5
                debug_log(
                    f"호출어 감지 재시작: {wake_event.error}",
                    error=True,
                )

            wake_interaction_pending = bool(
                (computer_agent is not None and computer_agent.active)
                or (
                    screen_assistant is not None
                    and screen_assistant.prompt_pending
                )
                or shortcut_confirmation.pending(now)
            )
            wake_monitor_allowed = (
                not startup_voice_gate.pending
                and wake_monitor_is_allowed(
                    voice_available=bool(voice.available),
                    voice_listening=bool(voice.listening),
                    text_command_pending=bool(
                        pending_text_command is not None
                        or text_command_capture_after is not None
                    ),
                    tutorial_visible=bool(tutorial.visible),
                    manual_paused=bool(gestures.manual_paused),
                    external_actions_blocked=bool(
                        stop_event.external_actions_blocked()
                    ),
                    gestures_armed=bool(gestures.armed),
                    interaction_pending=wake_interaction_pending,
                    screen_assistant_busy=bool(
                        screen_assistant is not None
                        and screen_assistant.busy
                    ),
                )
            )
            if wake_monitor_allowed:
                voice.arm_wake_word(now)
            elif voice.wake_monitoring:
                if not voice.suspend_wake_word():
                    event_text = "WAKE ERROR"
                    event_display_until = now + 1.5

            preview_packet = worker.get_preview()
            if preview_packet is not None:
                last_preview_captured_at = preview_packet.captured_at
                preview_error = preview_packet.error
                if preview_packet.frame_bgr is not None:
                    last_frame_bgr = preview_packet.frame_bgr
                    preview_gesture_frame = preview_packet.gesture_frame
                else:
                    preview_gesture_frame = None
            if stop_event.is_set():
                break

            # Sample continuously so a physical-mouse corner entry restores
            # the point from the immediately preceding loop, not merely the
            # position before the last synthesized mouse action.
            mouse.sample_safe_position()

            # Pump local emergency input before this iteration can emit a
            # gesture, cursor move, scroll, or completed model click.
            if deferred_key is None:
                key = cv2.waitKey(1) & 0xFF
            else:
                key = deferred_key
                deferred_key = None
            if (
                stop_event.consume_text_command_requests()
                and key == 255
            ):
                # A global Control+Option+T request is handled by the same
                # main-thread path as a local T press. This preserves AppKit's
                # main-thread modal requirement without stealing plain T from
                # whichever application the user is typing in.
                key = ord("T")
            key_now = time.monotonic()
            # Installing the corner state must not swallow an explicit key
            # pressed in the same tick.  R/C still pass all fresh-face and
            # pointer checks below; Q/Esc/P retain emergency priority.
            apply_pending_corner_recovery(key_now)
            if key in (ord("q"), 27):
                cancel_computer_agent("프로그램 종료")
                shortcut_confirmation.cancel()
                if screen_assistant is not None:
                    screen_assistant.cancel_current()
                stop_event.set()
                break
            if key in (ord("p"), ord("P")):
                cancel_computer_agent("제어 일시정지")
                shortcut_confirmation.cancel()
                if screen_assistant is not None:
                    screen_assistant.cancel_current()
                pause_events = process_local_pause_request(
                    stop_event,
                    current_gesture_frame is not None
                    and continuity.is_fresh(key_now),
                    gestures,
                    controller,
                    voice,
                )
                if pause_events:
                    event_text = pause_events[-1]
                    debug_log(" | ".join(pause_events))
                event_display_until = key_now + 1.5
                key = 255
            else:
                tutorial_key_action = handle_tutorial_key(key, key_now)
                # R intentionally survives this early safety pass: it closes
                # the guide above, then reaches the normal resume branch below
                # in the same loop iteration. H/Enter remain close-only.
                if tutorial_key_action not in (None, "closed_resume"):
                    key = 255
            text_modal_was_shown = False
            if key in (ord("t"), ord("T")):
                if (
                    tutorial.visible
                    or gestures.manual_paused
                    or not gestures.armed
                    or stop_event.external_actions_blocked()
                ):
                    event_text = "R 먼저"
                    event_display_until = key_now + 1.2
                elif voice.listening:
                    event_text = "음성 입력 중"
                    event_display_until = key_now + 1.2
                elif pending_text_command is not None:
                    event_text = "텍스트 명령 대기"
                    event_display_until = key_now + 1.2
                elif (
                    screen_assistant is not None
                    and screen_assistant.busy
                    and not screen_assistant.prompt_pending
                ):
                    event_text = "명령 처리 중"
                    event_display_until = key_now + 1.2
                else:
                    if (
                        voice.wake_monitoring
                        and not voice.suspend_wake_word()
                    ):
                        event_text = "WAKE ERROR"
                        event_display_until = key_now + 1.5
                        continue
                    if (
                        computer_agent is not None
                        and computer_agent.active
                    ):
                        computer_agent.begin_control_utterance()
                    controller.stop(reacquire_position=True)
                    if not gestures.reset_transient_state("텍스트 명령"):
                        stop_event.block_external_actions()
                        gestures.request_manual_pause()
                        event_text = "INPUT RELEASE FAILED"
                        debug_log(
                            "텍스트 명령 차단: 눌린 마우스 버튼 해제 실패",
                            error=True,
                        )
                    else:
                        if not (
                            shortcut_confirmation.pending(key_now)
                            or (
                                screen_assistant is not None
                                and screen_assistant.prompt_pending
                            )
                        ):
                            capture_command_context(key_now)
                        text_modal_was_shown = True
                        typed_command = show_text_command_dialog(
                            cancel_requested=lambda: bool(
                                stop_event.is_set()
                                or stop_event.external_actions_blocked()
                                or gestures.manual_paused
                            )
                        )
                        modal_closed_at = time.monotonic()
                        # Coalesce the global event-tap copy of the same
                        # Control+Option+T that HighGUI may already have
                        # consumed.  Requests made while a modal is open cannot
                        # represent a second usable dialog.
                        stop_event.consume_text_command_requests()
                        # The dequeued sample and every sample captured behind
                        # the blocking modal predate the user's final choice.
                        # Require a post-modal face before dispatching it.
                        worker.results.clear()
                        continuity.last_capture_at = None
                        continuity.face_valid = False
                        continuity.last_observation_stale = False
                        current_gesture_frame = None
                        text_command_capture_after = modal_closed_at
                        command_gate_closed = bool(
                            stop_event.is_set()
                            or stop_event.external_actions_blocked()
                            or gestures.manual_paused
                        )
                        typed_shortcut = (
                            parse_voice_shortcut(typed_command)
                            if typed_command is not None
                            else None
                        )
                        target_independent = bool(
                            typed_command is not None
                            and (
                                text_command_runs_without_frozen_target(
                                    typed_command
                                )
                                or (
                                    typed_shortcut is not None
                                    and (
                                        typed_shortcut.kind
                                        == VoiceShortcutKind.QUIT_HEAD_MOUSE
                                        or (
                                            typed_shortcut.kind
                                            == VoiceShortcutKind.QUIT_CURRENT_APP
                                            and int(
                                                voice_raw_frontmost_pid or 0
                                            )
                                            == os.getpid()
                                        )
                                    )
                                )
                            )
                        )
                        focus_restored = target_independent
                        if (
                            typed_command is not None
                            and not command_gate_closed
                            and not target_independent
                        ):
                            focus_restored = (
                                restore_command_target_application()
                            )
                        if command_gate_closed:
                            if computer_agent is not None:
                                computer_agent.end_control_utterance()
                            event_text = "COMMAND REJECTED"
                        elif typed_command is None:
                            if computer_agent is not None:
                                computer_agent.end_control_utterance()
                            event_text = "텍스트 명령 취소"
                        elif not focus_restored:
                            if computer_agent is not None:
                                computer_agent.end_control_utterance()
                            event_text = "COMMAND REJECTED"
                            print_text_command(typed_command)
                            print_voice_status(
                                "명령 실패",
                                "대상 앱 복귀 실패",
                                error=True,
                            )
                        else:
                            pending_text_command = PendingTextCommand(
                                text=typed_command,
                                modal_closed_at=modal_closed_at,
                                expires_at=(
                                    modal_closed_at
                                    + TEXT_COMMAND_TIMEOUT_SECONDS
                                ),
                                requires_fresh_face=not target_independent,
                            )
                            event_text = "텍스트 명령"
                    event_display_until = time.monotonic() + 1.2
                key = 255
            if text_modal_was_shown:
                # Never let pre-modal `result`, `now`, or gesture state reach
                # an input side effect in this iteration.
                continue
            if tutorial.visible and key in (ord("c"), ord("C")):
                event_text = "TUTORIAL OPEN - PRESS R TO START"
                event_display_until = key_now + 1.2
                key = 255

            pause_toggle_count = stop_event.consume_pause_toggles()
            if pause_toggle_count:
                cancel_computer_agent("전역 일시정지")
                shortcut_confirmation.cancel()
                if screen_assistant is not None:
                    screen_assistant.cancel_current()
                if tutorial.visible:
                    stop_event.block_external_actions()
                    gestures.request_manual_pause()
                    controller.stop(reacquire_position=True)
                    cancel_voice_for_safety(voice)
                    pause_events = ["CONTROL PAUSED - CLOSE TUTORIAL"]
                else:
                    face_is_fresh = (
                        current_gesture_frame is not None
                        and continuity.is_fresh(now)
                    )
                    pause_events = process_corner_aware_pause_toggles(
                        pause_toggle_count,
                        face_is_fresh,
                        gestures,
                        controller,
                        voice,
                        mouse,
                        stop_event,
                    )
                if pause_events:
                    event_text = pause_events[-1]
                    event_display_until = now + 1.5
                    debug_log(" | ".join(pause_events))

            # The helper's own timeout is longer than the bounded prompt TTL.
            # End listening at the state-machine deadline so tracking cannot
            # remain frozen for an extra 15 seconds.
            followup_expired = False
            if followup_voice_kind == "screen":
                followup_expired = bool(
                    screen_assistant is None
                    or not screen_assistant.prompt_pending
                )
            elif followup_voice_kind == "shortcut":
                followup_expired = shortcut_followup_expired(
                    shortcut_confirmation,
                    voice,
                    now,
                )
            if followup_voice_kind is not None and followup_expired:
                expired_kind = followup_voice_kind
                followup_voice_kind = None
                cancel_voice_for_safety(voice)
                finish_voice_interaction(
                    now,
                    current_gesture_frame is not None
                    and continuity.is_fresh(now),
                    gestures,
                    controller,
                    stop_event,
                )
                if expired_kind == "screen":
                    voice_screen_anchor = None
                    voice_screen_identity = None
                    voice_frontmost_anchor = None
                    voice_frontmost_identity = None
                    voice_trajectory_snapshot = None
                    event_text = "선택 시간 만료"
                    print_voice_status("명령 취소", "선택 시간 초과")
                else:
                    event_text = "앱 종료 확인 만료"
                    print_voice_status("명령 취소", "확인 시간 초과")
                event_display_until = now + 1.5
                debug_log(event_text)
            elif (
                followup_voice_kind != "shortcut"
                and shortcut_confirmation.expire(now)
            ):
                event_text = "앱 종료 확인 만료"
                event_display_until = now + 1.5
                print_voice_status("명령 취소", "확인 시간 초과")
                debug_log(event_text)
            if result is not None:
                timeouts.record_success()
                next_timeout_at = now + 1.0
                newest_queued_result = worker.peek()
                backlog_has_fresh_face = newer_queued_face_is_fresh(
                    result,
                    newest_queued_result,
                    now,
                    continuity.max_gap,
                )
                result_supported_by_double_click_grace = bool(
                    result.gesture_frame is not None
                    and pending_double_click_grace_is_active(
                        gestures.pending_second_click_at,
                        gestures.pending_double_click_grace_until,
                        newest_queued_result,
                        continuity.last_capture_at,
                        now,
                    )
                )
                result_face_is_admissible = bool(
                    backlog_has_fresh_face
                    or result_supported_by_double_click_grace
                )
                continuity_broken = continuity.observe(
                    result.captured_at,
                    result.captured_at if result_face_is_admissible else now,
                    result.gesture_frame is not None,
                )
                if continuity_broken:
                    gestures.tracking_delayed(now)
                    controller.stop(reacquire_position=True)
                current_gesture_frame = (
                    result.gesture_frame
                    if continuity.is_fresh(now) or result_face_is_admissible
                    else None
                )
                if result.error and result.error != last_vision_error:
                    debug_log(result.error, error=True)
                    last_vision_error = result.error
                    vision_error_until = now + 1.5
                elif not result.error:
                    last_vision_error = None

                if current_gesture_frame is None:
                    if continuity.last_observation_stale:
                        gestures.tracking_delayed(now)
                    else:
                        gestures.face_missing(now)
                    controller.stop(reacquire_position=True)
                    if voice_tracking_loss_requires_cancel(gestures):
                        cancel_computer_agent("얼굴 추적 중단")
                        shortcut_confirmation.cancel()
                        if screen_assistant is not None:
                            screen_assistant.cancel_current()
                        if voice.listening:
                            cancel_voice_for_safety(voice)
                elif gestures.manual_paused:
                    shortcut_confirmation.cancel()
                    # A fresh face fixes stale UI state even while the tutorial
                    # or a manual pause keeps every external action blocked.
                    gestures.observe_face_without_actions()
                    controller.stop(reacquire_position=True)
                elif voice.listening or pending_text_command is not None or (
                    screen_assistant is not None
                    and (
                        screen_assistant.busy
                        or screen_assistant.prompt_pending
                    )
                ) or shortcut_confirmation.pending(now) or (
                    computer_agent_blocks_cursor(computer_agent)
                ):
                    screen_prompt_pending = bool(
                        screen_assistant is not None
                        and screen_assistant.prompt_pending
                    )
                    shortcut_prompt_pending = shortcut_confirmation.pending(now)
                    agent_control_pending = bool(
                        computer_agent is not None
                        and computer_agent.active
                    )
                    if (
                        pending_text_command is None
                        and
                        not voice.listening
                        and (
                            screen_prompt_pending
                            or shortcut_prompt_pending
                            or agent_control_pending
                        )
                    ):
                        retry_update = gestures.update_voice_activation_only(
                            current_gesture_frame,
                            result.captured_at,
                        )
                        if "VOICE START" in retry_update.events:
                            if agent_control_pending:
                                try:
                                    launched, voice_start_result = (
                                        run_if_not_stopped(
                                            stop_event, voice.start
                                        )
                                    )
                                    if (
                                        launched
                                        and voice_start_result is not None
                                    ):
                                        retry_started, retry_message = (
                                            voice_start_result
                                        )
                                    else:
                                        retry_started, retry_message = (
                                            False,
                                            "CONTROL PAUSED",
                                        )
                                except VoiceUnavailableError as exc:
                                    retry_started, retry_message = (
                                        False,
                                        str(exc),
                                    )
                                if retry_started:
                                    retry_started, commit_message = (
                                        commit_started_voice_mode()
                                    )
                                    if not retry_started:
                                        retry_message = commit_message
                                    else:
                                        assert computer_agent is not None
                                        computer_agent.begin_control_utterance()
                                        event_text = "에이전트 음성 제어"
                                        event_display_until = now + 1.5
                            else:
                                retry_kind = (
                                    "screen"
                                    if screen_prompt_pending
                                    else "shortcut"
                                )
                                retry_started, retry_message = (
                                    start_followup_voice(
                                        retry_kind, time.monotonic()
                                    )
                                )
                            if retry_started:
                                debug_log(event_text)
                            else:
                                event_text = "선택 음성 재시도 실패"
                                event_display_until = now + 1.5
                                debug_log(
                                    f"{event_text}: {retry_message}",
                                    error=True,
                                )
                    else:
                        gestures.observe_face_without_actions()
                    controller.stop(reacquire_position=True)
                elif tutorial.visible:
                    stop_event.block_external_actions()
                    gestures.request_manual_pause()
                    controller.stop(reacquire_position=True)
                else:
                    was_scroll_mode = gestures.scroll_mode
                    # Gesture hold durations follow the camera capture timeline,
                    # not variable Vision processing latency. Actual side-effect
                    # scheduling still reads the live monotonic clock.
                    update = gestures.update(
                        current_gesture_frame,
                        result.captured_at,
                        action_clock=time.monotonic,
                        external_action_allowed=lambda: bool(
                            not stop_event.is_set()
                            and not stop_event.external_actions_blocked()
                            and not computer_agent_blocks_cursor(
                                computer_agent
                            )
                        ),
                    )
                    if update.calibration_result is not None:
                        commit_calibration_profile(
                            update.calibration_result,
                            profile_store,
                            gestures,
                            controller,
                        )
                    events = update.events
                    if "VOICE START" in events:
                        trajectory_reference_at = (
                            gestures.voice_eye_hold.started_at
                            if gestures.voice_eye_hold.started_at is not None
                            else result.captured_at
                        )
                        requested_raw_frontmost_pid = (
                            frontmost_application_pid()
                        )
                        requested_frontmost_pid = (
                            controllable_frontmost_application_pid()
                        )
                        try:
                            launched, voice_start_result = run_if_not_stopped(
                                stop_event, voice.start
                            )
                            if not launched:
                                if stop_event.is_set():
                                    break
                                started, message = False, "CONTROL PAUSED"
                            else:
                                assert voice_start_result is not None
                                started, message = voice_start_result
                        except VoiceUnavailableError as exc:
                            debug_log(f"음성 도우미 비활성: {exc}", error=True)
                            voice.cancel()
                            voice = DisabledVoiceDictation()
                            cleanup.voice = voice
                            gestures.voice_enabled = False
                            started, message = False, "VOICE DISABLED"
                        if started:
                            started, commit_message = commit_started_voice_mode()
                            if not started:
                                message = commit_message
                        if started:
                            if (
                                computer_agent is not None
                                and not computer_agent_blocks_cursor(
                                    computer_agent
                                )
                            ):
                                computer_agent.voice_listening_started()
                            capture_command_context(
                                trajectory_reference_at,
                                requested_frontmost_pid,
                                requested_raw_frontmost_pid,
                            )
                            events = ["VOICE STARTING"]
                        else:
                            if computer_agent is not None:
                                computer_agent.voice_listening_finished()
                            voice_frontmost_pid = None
                            voice_screen_anchor = None
                            voice_screen_identity = None
                            voice_frontmost_anchor = None
                            voice_frontmost_identity = None
                            voice_trajectory_snapshot = None
                            voice_raw_frontmost_pid = None
                            debug_log(f"음성 입력 시작 실패: {message}", error=True)
                            print_voice_status(
                                "음성 시작 실패",
                                public_voice_error(str(message)),
                                error=True,
                            )
                            gestures.voice_finished(now)
                            events = ["VOICE ERROR"]
                    for adaptive_event in events:
                        if adaptive_event == "LEFT CLICK":
                            record_adaptive_action(
                                "click",
                                "head",
                                True,
                                consume_motion=True,
                            )
                        elif adaptive_event == "DRAG ON":
                            record_adaptive_action(
                                "drag",
                                "head",
                                True,
                                consume_motion=True,
                            )
                        elif adaptive_event == "SCROLL ON":
                            record_adaptive_action(
                                "scroll",
                                "head",
                                True,
                            )
                    if (
                        update.allow_external_actions
                        and gestures.armed
                        and not gestures.scroll_mode
                        and not voice.listening
                        and not was_scroll_mode
                        and not gestures.click_sequence_pending
                        and worker.peek() is None
                        and not (
                            screen_assistant is not None
                            and screen_assistant.prompt_pending
                        )
                        and not shortcut_confirmation.pending(now)
                        and not computer_agent_blocks_cursor(computer_agent)
                    ):
                        controller.move(
                            current_gesture_frame.control_point,
                            observe_adaptation=bool(
                                not gestures.drag_active
                                and "DRAG OFF" not in events
                            ),
                        )
                    else:
                        controller.stop(
                            reacquire_position=True,
                            preserve_adaptive_peak=(
                                gestures.click_sequence_pending
                            ),
                        )
                    if events:
                        event_text = events[-1]
                        event_display_until = now + 1.2
                        debug_log(" | ".join(events))

            else:
                pending_face_result = worker.peek()
                double_click_grace_active = pending_double_click_grace_is_active(
                    gestures.pending_second_click_at,
                    gestures.pending_double_click_grace_until,
                    pending_face_result,
                    continuity.last_capture_at,
                    now,
                )
                if not double_click_grace_active and continuity.expire(now):
                    current_gesture_frame = None
                    gestures.tracking_delayed(now)
                    controller.stop(reacquire_position=True)
                    event_text = "TRACKING DELAY"
                    event_display_until = now + 1.0
                if gestures.face_missing_since is not None:
                    gestures.continue_tracking_unavailable(now)
                if voice_tracking_loss_requires_cancel(gestures):
                    cancel_computer_agent("얼굴 추적 중단")
                    shortcut_confirmation.cancel()
                    if screen_assistant is not None:
                        screen_assistant.cancel_current()
                    if voice.listening:
                        cancel_voice_for_safety(voice)
                if now >= next_timeout_at and not stop_event.is_set():
                    fatal = timeouts.record_timeout()
                    current_gesture_frame = None
                    gestures.tracking_delayed(now)
                    controller.stop(reacquire_position=True)
                    if voice_tracking_loss_requires_cancel(gestures):
                        cancel_computer_agent("카메라 프레임 중단")
                        shortcut_confirmation.cancel()
                        if screen_assistant is not None:
                            screen_assistant.cancel_current()
                        if voice.listening:
                            cancel_voice_for_safety(voice)
                    debug_log(
                        f"카메라/Vision 프레임 타임아웃 "
                        f"({timeouts.count}/{timeouts.limit})",
                        error=True,
                    )
                    event_text = f"FRAME TIMEOUT {timeouts.count}/{timeouts.limit}"
                    event_display_until = now + 1.0
                    next_timeout_at = now + 1.0
                    if fatal:
                        print("카메라 연결 끊김", file=sys.stderr)
                        exit_code = 1
                        stop_event.set()

            pending_now = time.monotonic()
            apply_pending_corner_recovery(pending_now)

            def pending_double_click_is_safe() -> bool:
                final_now = time.monotonic()
                pending_face_result = worker.peek()
                face_is_fresh = latest_available_face_is_fresh(
                    current_gesture_frame,
                    continuity,
                    pending_face_result,
                    final_now,
                )
                pending_reports_face_loss = queued_result_reports_face_loss(
                    pending_face_result,
                    continuity.last_capture_at,
                )
                first_click_grace = bool(
                    gestures.pending_double_click_grace_until is not None
                    and final_now
                    <= gestures.pending_double_click_grace_until
                    and current_gesture_frame is not None
                    and gestures.tracking_issue is None
                    and not pending_reports_face_loss
                )
                return bool(
                    not stop_event.is_set()
                    and not stop_event.external_actions_blocked()
                    and not tutorial.visible
                    and not gestures.manual_paused
                    and gestures.armed
                    and (face_is_fresh or first_click_grace)
                    and not gestures.scroll_mode
                    and not gestures.drag_active
                    and not voice.listening
                    and not (
                        screen_assistant is not None
                        and (
                            screen_assistant.busy
                            or screen_assistant.prompt_pending
                        )
                    )
                    and not (
                        computer_agent is not None
                        and computer_agent.cursor_output_paused
                    )
                    and not shortcut_confirmation.pending(final_now)
                )

            pending_double_click = gestures.poll_pending_double_click(
                pending_now,
                allow_external_actions=pending_double_click_is_safe(),
                final_safety_check=pending_double_click_is_safe,
            )
            if pending_double_click is True:
                event_text = "DOUBLE CLICK"
                event_display_until = pending_now + 1.0
                debug_log("DOUBLE CLICK")
                record_adaptive_action(
                    "double_click",
                    "head",
                    True,
                    consume_motion=True,
                )
            elif pending_double_click is False:
                event_text = "DOUBLE CLICK CANCELLED"
                event_display_until = pending_now + 1.2
                debug_log("더블클릭 두 번째 입력 취소")

            if (
                screen_assistant is not None
                and screen_assistant.busy
                and now >= event_display_until
            ):
                event_text = "SCREEN ANALYZING"
                event_display_until = now + 0.2

            if screen_assistant is not None:
                screen_result = screen_assistant.poll()
                if screen_result is not None:
                    action_now = time.monotonic()
                    if screen_result.status in {
                        "choice_required", "confirmation_required"
                    }:
                        gestures.reset_transient_state("화면 선택 대기")
                        controller.stop(reacquire_position=True)
                        prompt = screen_assistant.pending_prompt()
                        event_text = (
                            "번호 선택 대기"
                            if screen_result.status == "choice_required"
                            else "실행 확인 대기"
                        )
                        event_display_until = action_now + 1.5
                        debug_log(f"{event_text}: {screen_result.message}")
                        # Follow-up is deliberately constrained by the pending
                        # resolver state to 1/2/3/확인/취소. Starting it here
                        # keeps the user's head still and avoids another long
                        # eye-hold gesture while every pointer action is frozen.
                        if (
                            prompt is not None
                            and screen_request_source == "voice"
                            and voice.available
                            and not voice.listening
                        ):
                            started, followup_message = start_followup_voice(
                                "screen", action_now
                            )
                            if started:
                                debug_log(event_text)
                            else:
                                debug_log(
                                    "선택 음성 시작 실패 · 호출어로 재시도: "
                                    f"{followup_message}",
                                    error=True,
                                )
                    else:
                        face_is_fresh = latest_available_face_is_fresh(
                            current_gesture_frame,
                            continuity,
                            worker.peek(),
                            action_now,
                        )

                        def final_local_stop_check() -> bool:
                            nonlocal deferred_key
                            final_key = cv2.waitKey(1) & 0xFF
                            if final_key == 255:
                                return False
                            final_key_now = time.monotonic()
                            if final_key in (ord("q"), 27):
                                stop_event.set()
                                return True
                            if final_key in (ord("p"), ord("P")):
                                pause_events = process_local_pause_request(
                                    stop_event,
                                    current_gesture_frame is not None
                                    and continuity.is_fresh(final_key_now),
                                    gestures,
                                    controller,
                                    voice,
                                )
                                if pause_events:
                                    debug_log(" | ".join(pause_events))
                                return True
                            if handle_tutorial_key(final_key, final_key_now):
                                return True
                            if final_key in (ord("t"), ord("T")):
                                deferred_key = final_key
                            return True

                        def final_face_is_fresh() -> bool:
                            check_now = time.monotonic()
                            return latest_available_face_is_fresh(
                                current_gesture_frame,
                                continuity,
                                worker.peek(),
                                check_now,
                            )

                        if (
                            screen_result.status == "agent_ready"
                            and screen_result.agent_decision is not None
                        ):
                            agent_safe = bool(
                                face_is_fresh
                                and gestures.armed
                                and not gestures.manual_paused
                                and not stop_event.is_set()
                                and not stop_event.external_actions_blocked()
                                and not final_local_stop_check()
                                and final_face_is_fresh()
                            )
                            if agent_safe:
                                screen_executed, screen_detail = (
                                    execute_voice_agent_decision(
                                        screen_result.agent_decision,
                                        voice_frontmost_pid,
                                        mouse,
                                        stop_event,
                                        frontmost_pid_fn=(
                                            frontmost_application_pid
                                            if screen_request_source == "text"
                                            else
                                            controllable_frontmost_application_pid
                                        ),
                                        preferred_search_engine=(
                                            preferred_adaptive_search_engine()
                                        ),
                                    )
                                )
                            else:
                                screen_executed, screen_detail = (
                                    False,
                                    "안전 상태 변경 · 실행 취소",
                                )
                            screen_event = (
                                "AGENT ACTION"
                                if screen_executed
                                else "AGENT REJECTED"
                            )
                        else:
                            screen_event, screen_detail, screen_executed = (
                                execute_screen_assistant_result(
                                    screen_result,
                                    action_now,
                                    face_is_fresh,
                                    gestures,
                                    controller,
                                    mouse,
                                    stop_event,
                                    args.screen_result_max_age,
                                    args.screen_cursor_drift,
                                    screen_assistant.revalidate_before_action,
                                    final_local_stop_check,
                                    final_face_is_fresh,
                                    time.monotonic,
                                    screen_assistant.revalidate_before_second_file_open_click,
                                    accessibility_executor=(
                                        lambda bound_result: perform_accessibility_result(
                                            bound_result,
                                            window_identity_fn=(
                                                identity_below_radius_overlay
                                            ),
                                        )
                                    ),
                                )
                            )
                        screen_assistant.record_outcome(
                            screen_result, screen_executed, screen_detail
                        )
                        if (
                            screen_result.status == "agent_ready"
                            and screen_result.agent_decision is not None
                        ):
                            record_voice_agent_adaptation(
                                screen_result.agent_decision,
                                screen_executed,
                                screen_request_source,
                            )
                        else:
                            record_adaptive_action(
                                "screen_action",
                                screen_request_source,
                                screen_executed,
                                consume_motion=screen_executed,
                            )
                            if (
                                adaptive_learner is not None
                                and screen_executed
                                and screen_result.observation is not None
                                and screen_result.candidate is not None
                            ):
                                anchor = (
                                    screen_result.observation.capture.anchor
                                )
                                target_distance = adaptive_target_distance(
                                    anchor,
                                    screen_result.candidate,
                                )
                                if target_distance is not None:
                                    adaptive_learner.observe_target_distance(
                                        target_distance,
                                        success=True,
                                    )
                        (
                            pending_compound_followup,
                            ready_compound_followup,
                        ) = consume_compound_followup_result(
                            pending_compound_followup,
                            int(screen_result.request_id),
                            screen_executed,
                        )
                        if ready_compound_followup is not None:
                            if final_face_is_fresh():
                                (
                                    followup_executed,
                                    followup_detail,
                                ) = execute_voice_agent_decision(
                                    ready_compound_followup.decision,
                                    voice_frontmost_pid,
                                    mouse,
                                    stop_event,
                                    frontmost_pid_fn=(
                                        controllable_frontmost_application_pid
                                    ),
                                    preferred_search_engine=(
                                        preferred_adaptive_search_engine()
                                    ),
                                )
                                record_voice_agent_adaptation(
                                    ready_compound_followup.decision,
                                    followup_executed,
                                    ready_compound_followup.source,
                                )
                                screen_detail = (
                                    f"{screen_detail} · {followup_detail}"
                                )
                                screen_executed = bool(followup_executed)
                                screen_event = (
                                    "COMPOUND ACTION"
                                    if followup_executed
                                    else "COMPOUND REJECTED"
                                )
                            else:
                                screen_executed = False
                                screen_detail = (
                                    f"{screen_detail} · 얼굴 추적 대기"
                                )
                                screen_event = "COMPOUND REJECTED"
                        event_text = screen_event
                        event_display_until = action_now + 2.5
                        debug_log(
                            f"{screen_event}: {screen_detail}",
                            error=not screen_executed,
                        )
                        print_screen_command_outcome(screen_event, screen_detail)
                        voice_frontmost_pid = None
                        voice_raw_frontmost_pid = None
                        voice_screen_anchor = None
                        voice_screen_identity = None
                        voice_frontmost_anchor = None
                        voice_frontmost_identity = None
                        voice_trajectory_snapshot = None
                        screen_request_source = "voice"
                pending_compound_followup = (
                    discard_inactive_compound_followup(
                        pending_compound_followup,
                        screen_busy=screen_assistant.busy,
                        prompt_pending=screen_assistant.prompt_pending,
                    )
                )

            if computer_agent is not None:
                while True:
                    agent_event = computer_agent.poll()
                    if agent_event is None:
                        break
                    if agent_event.kind == "confirmation_required":
                        agent_confirmation_prompt = agent_event.message
                        event_text = "실행 확인"
                        event_display_until = time.monotonic() + 3.0
                        # The full prompt remains in the transient preview UI.
                        # Never persist credentials, OTPs, or form values in
                        # Terminal scrollback.
                        print_voice_status("확인 필요")
                    elif agent_event.kind == "clarification_required":
                        agent_confirmation_prompt = agent_event.message
                        controller.stop(reacquire_position=True)
                        event_text = "추가 정보 필요"
                        event_display_until = time.monotonic() + 4.0
                        print_voice_status(
                            "추가 질문",
                            agent_event.message,
                        )
                    elif agent_event.kind in {
                        "completed",
                        "cancelled",
                        "error",
                    }:
                        agent_confirmation_prompt = ""
                        controller.stop(reacquire_position=True)
                        event_text = {
                            "completed": "명령 완료",
                            "cancelled": "명령 취소",
                            "error": "명령 실패",
                        }[agent_event.kind]
                        event_display_until = time.monotonic() + 2.5
                        print_voice_status(
                            event_text,
                            agent_event.message,
                            error=agent_event.error,
                        )
                        if agent_event.kind in {"completed", "error"}:
                            record_adaptive_action(
                                "voice_command",
                                "agent",
                                agent_event.kind == "completed",
                            )
                    elif agent_event.kind == "task_submitted":
                        agent_confirmation_prompt = ""
                        event_text = "에이전트 실행"
                        event_display_until = time.monotonic() + 1.2
                    elif agent_event.kind in {
                        "confirmation_confirmed",
                        "confirmation_declined",
                    }:
                        agent_confirmation_prompt = ""
                    elif agent_event.kind == "confirmation_retry":
                        event_text = "확인 또는 취소"
                        event_display_until = time.monotonic() + 1.5
                        print_voice_status(
                            "확인 대기", agent_event.message
                        )

            if stop_event.is_set():
                break

            command_source = "voice"
            command_requires_fresh_face = True
            command_result: Optional[tuple[Optional[str], Optional[str]]]
            if pending_text_command is not None:
                command_source = "text"
                pending_state = pending_text_command_state(
                    pending_text_command,
                    now=time.monotonic(),
                    gate_open=bool(
                        not stop_event.is_set()
                        and not stop_event.external_actions_blocked()
                        and not gestures.manual_paused
                    ),
                    face_ready=bool(
                        gestures.armed
                        and current_gesture_frame is not None
                        and continuity.is_fresh(time.monotonic())
                    ),
                    capture_barrier_cleared=(
                        text_command_capture_after is None
                    ),
                )
                if pending_state == "rejected":
                    pending_text_command = None
                    command_result = None
                    event_text = "COMMAND REJECTED"
                elif pending_state == "expired":
                    pending_text_command = None
                    command_result = None
                    event_text = "명령 시간 초과"
                    print_voice_status(
                        "명령 취소",
                        "얼굴 추적 시간 초과",
                        error=True,
                    )
                elif pending_state == "ready":
                    command_requires_fresh_face = (
                        pending_text_command.requires_fresh_face
                    )
                    command_result = (pending_text_command.text, None)
                    pending_text_command = None
                else:
                    command_result = None
            else:
                command_result = voice.poll(time.monotonic())
            if command_result is not None:
                action_now = time.monotonic()
                command_frontmost_pid_fn = (
                    controllable_frontmost_application_pid
                )
                # The helper has returned; any next constrained reply gets a
                # fresh state-machine-bound listening session.
                if command_source == "voice":
                    followup_voice_kind = None
                recognized_text, recognition_error = command_result
                if recognized_text:
                    if command_source == "voice":
                        print_voice_transcript(recognized_text)
                    else:
                        print_text_command(recognized_text)
                target_independent_text_command = bool(
                    command_source == "text"
                    and not command_requires_fresh_face
                )
                command_admission_allowed = bool(
                    not stop_event.is_set()
                    and not stop_event.external_actions_blocked()
                    and not tutorial.visible
                    and not gestures.manual_paused
                    and (
                        gestures.armed
                        or target_independent_text_command
                    )
                )
                face_action_allowed = bool(
                    command_admission_allowed
                    and latest_available_face_is_fresh(
                        current_gesture_frame,
                        continuity,
                        worker.peek(),
                        action_now,
                    )
                    and current_gesture_frame is not None
                )
                general_agent_bypass = bool(
                    recognized_text
                    and must_bypass_general_agent(
                        recognized_text,
                        shortcut_confirmation_pending=(
                            shortcut_confirmation.pending(action_now)
                        ),
                        screen_prompt_pending=(
                            screen_assistant is not None
                            and screen_assistant.prompt_pending
                        ),
                    )
                )
                agent_command_handled = False
                if (
                    recognized_text
                    and not stop_event.is_set()
                    and computer_agent is not None
                ):
                    if computer_agent.active:
                        agent_command_handled = True
                        control_result = (
                            computer_agent.handle_active_transcript(
                                recognized_text
                            )
                        )
                        event_text = (
                            "명령 취소"
                            if control_result.status == "cancelled"
                            else "실행 확인"
                            if control_result.status == "confirmed"
                            else "확인 취소"
                            if control_result.status == "declined"
                            else "에이전트 실행"
                        )
                        print_voice_status(
                            "명령 제어",
                            control_result.message,
                            error=control_result.status
                            in {"invalid", "expired", "stale"},
                        )
                        if control_result.status in {
                            "confirmed",
                            "declined",
                            "expired",
                            "cancelled",
                        }:
                            agent_confirmation_prompt = ""
                    elif not command_admission_allowed:
                        agent_command_handled = True
                        computer_agent.voice_listening_finished()
                        event_text = "COMMAND REJECTED"
                        print_voice_status(
                            "명령 실패", "제어 정지", error=True
                        )
                    elif (
                        classify_control_phrase(recognized_text) is not None
                        and not computer_agent.clarification_pending
                    ):
                        agent_command_handled = True
                        computer_agent.voice_listening_finished()
                        event_text = "명령 없음"
                        print_voice_status(
                            "명령 제어", "실행 중인 작업 없음"
                        )
                    elif general_agent_bypass:
                        # Finish the agent's LISTENING bookkeeping, then let
                        # the bounded shortcut/AX/browser executor below own
                        # this utterance exactly once.
                        computer_agent.voice_listening_finished()
                    else:
                        agent_command_handled = True
                        admission_context: dict[str, Any] = {
                            "target_bound": (
                                "0"
                                if text_command_runs_without_frozen_target(
                                    recognized_text
                                )
                                else "1"
                            ),
                            "cursor_radius": float(args.intent_radius),
                        }
                        try:
                            frozen_pid = int(voice_frontmost_pid or 0)
                        except (TypeError, ValueError, OverflowError):
                            frozen_pid = 0
                        if frozen_pid > 0:
                            admission_context["active_pid"] = str(frozen_pid)
                        if voice_frontmost_identity is not None:
                            try:
                                owner_pid, window_number = map(
                                    int, voice_frontmost_identity
                                )
                                if owner_pid > 0 and window_number > 0:
                                    admission_context["active_window"] = (
                                        f"{owner_pid}:{window_number}"
                                    )
                            except (
                                TypeError,
                                ValueError,
                                OverflowError,
                            ):
                                pass
                        anchor = (
                            voice_screen_anchor
                            or voice_frontmost_anchor
                        )
                        if anchor is None:
                            try:
                                anchor = tuple(map(float, mouse.position()))
                            except Exception:
                                anchor = None
                        if anchor is not None:
                            admission_context["cursor_x"] = float(anchor[0])
                            admission_context["cursor_y"] = float(anchor[1])
                        submission = computer_agent.submit(
                            recognized_text,
                            source=command_source,
                            context=admission_context,
                        )
                        if submission.accepted:
                            controller.stop(reacquire_position=True)
                            event_text = "에이전트 실행"
                            print_voice_status(
                                "명령 처리", "화면 제어 시작"
                            )
                        else:
                            computer_agent.voice_listening_finished()
                            event_text = "명령 실패"
                            print_voice_status(
                                "명령 실패",
                                submission.message,
                                error=True,
                            )

                if (
                    not agent_command_handled
                    and recognized_text
                    and not stop_event.is_set()
                ):
                    local_interaction_pending = bool(
                        shortcut_confirmation.pending(action_now)
                        or (
                            screen_assistant is not None
                            and screen_assistant.prompt_pending
                        )
                    )
                    desktop_open_intent = (
                        None
                        if local_interaction_pending
                        else resolve_desktop_command_intent(recognized_text)
                    )
                    direct_agent_decision = (
                        None
                        if local_interaction_pending
                        or desktop_open_intent is not None
                        else parse_deterministic_voice_agent_decision(
                            recognized_text
                        )
                    )
                    local_compound_plan = (
                        None
                        if (
                            local_interaction_pending
                            or desktop_open_intent is not None
                            or direct_agent_decision is not None
                        )
                        else parse_local_compound_plan(recognized_text)
                    )
                    compound_followup_decision: Optional[
                        VoiceAgentDecision
                    ] = None
                    route = (
                        VoiceRoute.SHORTCUT
                        if shortcut_confirmation.pending(action_now)
                        else VoiceRoute.SCREEN_COMMAND
                        if screen_assistant is not None
                        and screen_assistant.prompt_pending
                        else route_voice_text(
                            recognized_text,
                            assistant_enabled=args.screen_assistant,
                        )
                    )
                    if not command_admission_allowed:
                        event_text = "COMMAND REJECTED"
                        print_voice_status(
                            "명령 실패",
                            "제어 정지",
                            error=True,
                        )
                    elif (
                        route != VoiceRoute.SCREEN_COMMAND
                        and not face_action_allowed
                        and not target_independent_text_command
                    ):
                        event_text = "VOICE ERROR"
                        print_voice_status(
                            "명령 실패",
                            "얼굴 추적 대기",
                            error=True,
                        )
                    elif route == VoiceRoute.SHORTCUT:
                        controller.stop(reacquire_position=True)
                        if shortcut_confirmation.pending(action_now):
                            pending_shortcut = (
                                shortcut_confirmation.shortcut
                            )
                            confirmation_pid = (
                                frontmost_application_pid()
                            )
                            if pending_shortcut is not None:
                                confirmation_pid = (
                                    confirmation_frontmost_pid(
                                        pending_shortcut,
                                        shortcut_confirmation.target_pid,
                                        confirmation_pid,
                                        current_is_internal_fn=lambda pid: (
                                            is_internal_head_mouse_pid(
                                                pid,
                                                os.getpid(),
                                            )
                                        ),
                                        restore_target_fn=lambda pid: (
                                            restore_frozen_application_focus(
                                                pid,
                                                stop_event,
                                                manual_paused_fn=lambda: (
                                                    gestures.manual_paused
                                                ),
                                                actual_frontmost_pid_fn=(
                                                    frontmost_application_pid
                                                ),
                                            )
                                        ),
                                    )
                                )
                            confirmation_status, shortcut, target_pid = (
                                shortcut_confirmation.handle(
                                    recognized_text,
                                    confirmation_pid,
                                    action_now,
                                )
                            )
                            if (
                                confirmation_status == "ready"
                                and shortcut is not None
                            ):
                                shortcut_executed, shortcut_detail = (
                                    execute_voice_shortcut(
                                        shortcut,
                                        target_pid,
                                        mouse,
                                        stop_event,
                                        frontmost_pid_fn=(
                                            frontmost_application_pid
                                            if shortcut.kind
                                            == VoiceShortcutKind.QUIT_CURRENT_APP
                                            else command_frontmost_pid_fn
                                        ),
                                    )
                                )
                            else:
                                shortcut_executed = False
                                shortcut_detail = {
                                    "cancelled": "앱 종료 취소",
                                    "different": "다른 응답 · 앱 종료 취소",
                                    "target_changed": "대상 앱 변경",
                                    "expired": "앱 종료 확인 만료",
                                }.get(
                                    confirmation_status,
                                    "앱 종료 확인 실패",
                                )
                        else:
                            shortcut = parse_voice_shortcut(recognized_text)
                            if (
                                shortcut is not None
                                and shortcut.kind
                                in {
                                    VoiceShortcutKind.QUIT_CURRENT_APP,
                                    VoiceShortcutKind.QUIT_HEAD_MOUSE,
                                }
                            ):
                                shortcut_executed, shortcut_detail = (
                                    execute_contextual_quit_shortcut(
                                        shortcut,
                                        voice_frontmost_pid,
                                        voice_raw_frontmost_pid,
                                        frontmost_application_pid(),
                                        mouse,
                                        stop_event,
                                        own_pid=os.getpid(),
                                        internal_pid_fn=lambda pid: (
                                            is_internal_head_mouse_pid(
                                                pid,
                                                os.getpid(),
                                            )
                                        ),
                                        restore_target_fn=lambda pid: (
                                            restore_frozen_application_focus(
                                                pid,
                                                stop_event,
                                                manual_paused_fn=lambda: (
                                                    gestures.manual_paused
                                                ),
                                                actual_frontmost_pid_fn=(
                                                    frontmost_application_pid
                                                ),
                                            )
                                        ),
                                        frontmost_pid_fn=(
                                            frontmost_application_pid
                                        ),
                                    )
                                )
                            elif shortcut is None:
                                shortcut_executed, shortcut_detail = (
                                    False,
                                    "단축키 해석 실패",
                                )
                            else:
                                shortcut_executed, shortcut_detail = (
                                    execute_voice_shortcut(
                                        shortcut,
                                        voice_frontmost_pid,
                                        mouse,
                                        stop_event,
                                        frontmost_pid_fn=(
                                            command_frontmost_pid_fn
                                        ),
                                    )
                                )
                        if shortcut_executed:
                            record_adaptive_action(
                                "hotkey",
                                command_source,
                                True,
                            )
                            event_text = f"단축키 · {shortcut_detail}"
                            debug_log(f"단축키 · {shortcut_detail}")
                            print_voice_status("명령 완료", shortcut_detail)
                        elif "확인/취소" in shortcut_detail:
                            print_voice_status(
                                "명령 대기",
                                shortcut_detail.replace(
                                    "확인/취소",
                                    "확인 또는 취소",
                                ),
                            )
                        elif "확인/취소" not in shortcut_detail:
                            record_adaptive_action(
                                "hotkey",
                                command_source,
                                False,
                            )
                            event_text = f"단축키 취소 · {shortcut_detail}"
                            debug_log(
                                f"단축키 취소 · {shortcut_detail}",
                                error=True,
                            )
                            print_voice_status(
                                "명령 실패",
                                shortcut_detail,
                                error=True,
                            )
                    elif route == VoiceRoute.SCREEN_COMMAND:
                        controller.stop(reacquire_position=True)
                        compound_executed_locally = False
                        if local_compound_plan is not None:
                            first_step, final_step = (
                                local_compound_plan.steps
                            )
                            if (
                                first_step.kind == "screen"
                                and final_step.agent_decision is not None
                            ):
                                # Submit the first visible-file/control action
                                # through the existing staged verifier. The
                                # target-independent final action runs only
                                # after that exact request reports success.
                                recognized_text = first_step.command
                                compound_followup_decision = (
                                    final_step.agent_decision
                                )
                            else:
                                compound_executed_locally = True
                                compound_success = bool(
                                    face_action_allowed
                                    or target_independent_text_command
                                )
                                compound_details: list[str] = []
                                if not compound_success:
                                    compound_details.append("얼굴 추적 대기")
                                for step_index, step in enumerate(
                                    local_compound_plan.steps,
                                    start=1,
                                ):
                                    if not compound_success:
                                        break
                                    if (
                                        step.kind == "desktop"
                                        and step.desktop_intent is not None
                                    ):
                                        admitted, outcome = run_if_not_stopped(
                                            stop_event,
                                            lambda intent=step.desktop_intent: (
                                                perform_desktop_open(intent)
                                            ),
                                        )
                                        if not admitted or outcome is None:
                                            step_executed, step_detail = (
                                                False,
                                                "제어 정지",
                                            )
                                        else:
                                            step_executed, step_detail = (
                                                bool(outcome[0]),
                                                str(outcome[1]),
                                            )
                                        record_adaptive_action(
                                            "app_action",
                                            command_source,
                                            step_executed,
                                        )
                                    elif (
                                        step.kind == "agent"
                                        and step.agent_decision is not None
                                    ):
                                        step_executed, step_detail = (
                                            execute_voice_agent_decision(
                                                step.agent_decision,
                                                voice_frontmost_pid,
                                                mouse,
                                                stop_event,
                                                frontmost_pid_fn=(
                                                    command_frontmost_pid_fn
                                                ),
                                                preferred_search_engine=(
                                                    preferred_adaptive_search_engine()
                                                ),
                                            )
                                        )
                                        record_voice_agent_adaptation(
                                            step.agent_decision,
                                            step_executed,
                                            command_source,
                                        )
                                    else:
                                        step_executed, step_detail = (
                                            False,
                                            "지원하지 않는 단계",
                                        )
                                    compound_details.append(
                                        f"{step_index}. {step_detail}"
                                    )
                                    compound_success = bool(step_executed)
                                event_text = (
                                    "COMPOUND ACTION"
                                    if compound_success
                                    else "COMPOUND REJECTED"
                                )
                                compound_detail = " · ".join(
                                    compound_details
                                )
                                print_voice_status(
                                    "명령 완료"
                                    if compound_success
                                    else "명령 실패",
                                    compound_detail,
                                    error=not compound_success,
                                )
                                debug_log(
                                    f"{event_text}: {compound_detail}",
                                    error=not compound_success,
                                )
                        if compound_executed_locally:
                            pass
                        elif desktop_open_intent is not None:
                            if not (
                                face_action_allowed
                                or target_independent_text_command
                            ):
                                desktop_executed, desktop_detail = (
                                    False,
                                    "얼굴 추적 대기",
                                )
                            else:
                                admitted, desktop_outcome = run_if_not_stopped(
                                    stop_event,
                                    lambda: perform_desktop_open(
                                        desktop_open_intent
                                    ),
                                )
                                if not admitted or desktop_outcome is None:
                                    desktop_executed, desktop_detail = (
                                        False,
                                        "제어 정지",
                                    )
                                else:
                                    desktop_executed, desktop_detail = (
                                        bool(desktop_outcome[0]),
                                        str(desktop_outcome[1]),
                                    )
                            event_text = (
                                "DESKTOP OPEN"
                                if desktop_executed
                                else "DESKTOP OPEN REJECTED"
                            )
                            record_adaptive_action(
                                "app_action",
                                command_source,
                                desktop_executed,
                            )
                            print_voice_status(
                                "명령 완료"
                                if desktop_executed
                                else "명령 실패",
                                desktop_detail,
                                error=not desktop_executed,
                            )
                            debug_log(
                                f"{event_text}: {desktop_detail}",
                                error=not desktop_executed,
                            )
                        elif direct_agent_decision is not None:
                            if not (
                                face_action_allowed
                                or target_independent_text_command
                            ):
                                agent_executed, agent_detail = (
                                    False,
                                    "얼굴 추적 대기",
                                )
                            else:
                                agent_executed, agent_detail = (
                                    execute_voice_agent_decision(
                                        direct_agent_decision,
                                        voice_frontmost_pid,
                                        mouse,
                                        stop_event,
                                        frontmost_pid_fn=(
                                            command_frontmost_pid_fn
                                        ),
                                        preferred_search_engine=(
                                            preferred_adaptive_search_engine()
                                        ),
                                    )
                                )
                            record_voice_agent_adaptation(
                                direct_agent_decision,
                                agent_executed,
                                command_source,
                            )
                            event_text = (
                                "AGENT ACTION"
                                if agent_executed
                                else "AGENT REJECTED"
                            )
                            print_voice_status(
                                "명령 완료" if agent_executed else "명령 실패",
                                agent_detail,
                                error=not agent_executed,
                            )
                            debug_log(
                                f"{event_text}: {agent_detail}",
                                error=not agent_executed,
                            )
                        elif (
                            command_has_multiple_actions(recognized_text)
                            and local_compound_plan is None
                        ):
                            event_text = "COMPOUND REJECTED"
                            print_voice_status(
                                "명령 실패",
                                "다단계 에이전트가 필요한 명령",
                                error=True,
                            )
                            debug_log(
                                "지원 범위를 벗어난 다단계 명령",
                                error=True,
                            )
                        elif screen_assistant is None:
                            debug_log("화면 도우미 사용 불가", error=True)
                            event_text = "SCREEN UNAVAILABLE"
                            print_screen_command_outcome(
                                event_text, "화면 제어 사용 불가"
                            )
                        elif voice_screen_anchor is None:
                            debug_log("화면 명령 기준점 없음", error=True)
                            event_text = "SCREEN REJECTED"
                            print_screen_command_outcome(
                                event_text, "화면 명령 기준점 없음"
                            )
                        elif (
                            voice_screen_identity is None
                            and not command_may_need_voice_agent(
                                recognized_text
                            )
                        ):
                            debug_log("화면 명령 대상 창 없음", error=True)
                            event_text = "SCREEN REJECTED"
                            print_screen_command_outcome(
                                event_text, "대상 창 없음"
                            )
                        else:
                            screen_prompt_reply = bool(
                                screen_assistant.prompt_pending
                            )
                            submission = screen_assistant.submit(
                                recognized_text,
                                voice_screen_anchor,
                                voice_screen_identity,
                                voice_trajectory_snapshot or (),
                                expected_frontmost_window_identity=(
                                    voice_frontmost_identity
                                ),
                                frontmost_anchor=voice_frontmost_anchor,
                            )
                            if submission.accepted:
                                screen_request_source = command_source
                                pending_compound_followup = (
                                    bind_compound_followup_submission(
                                        pending_compound_followup,
                                        submission.request_id,
                                        followup_decision=(
                                            compound_followup_decision
                                        ),
                                        source=command_source,
                                        prompt_reply=screen_prompt_reply,
                                    )
                                )
                                event_text = "SCREEN ANALYZING"
                                debug_log("화면 명령 수신")
                                print_voice_status("명령 처리", "화면 확인 중")
                            else:
                                if compound_followup_decision is not None:
                                    pending_compound_followup = None
                                event_text = "SCREEN REJECTED"
                                debug_log(
                                    f"화면 명령 실패: {submission.message}",
                                    error=True,
                                )
                                print_screen_command_outcome(
                                    event_text, submission.message
                                )
                    elif route == VoiceRoute.DICTATION:
                        dictation_text = explicit_dictation_text(
                            recognized_text
                        )
                        if dictation_text is None:
                            debug_log(
                                "명시되지 않은 텍스트 입력 차단",
                                error=True,
                            )
                            event_text = "DICTATION STOPPED"
                            print_voice_status(
                                "명령 실패",
                                "받아쓰기 형식 오류",
                                error=True,
                            )
                        elif not dictation_text:
                            event_text = "DICTATION STOPPED"
                            print_voice_status(
                                "명령 실패",
                                "입력할 내용 없음",
                                error=True,
                            )
                        elif not mouse.post_event_access_allowed():
                            print("입력 권한 필요", file=sys.stderr)
                            event_text = "INPUT PERMISSION REQUIRED"
                        elif type_unicode_text(dictation_text, stop_event):
                            debug_log("받아쓰기 완료")
                            event_text = "DICTATION DONE"
                            print_voice_status("명령 완료", "텍스트 입력")
                        else:
                            debug_log("받아쓰기 중단", error=True)
                            event_text = "DICTATION STOPPED"
                            print_voice_status(
                                "명령 실패", "텍스트 입력 중단", error=True
                            )
                    elif route == VoiceRoute.NONE:
                        event_text = "VOICE EMPTY"
                        print_voice_status(
                            "명령 실패", "지원하지 않는 명령", error=True
                        )
                    else:
                        debug_log("음성 전송 중단", error=True)
                        event_text = "DICTATION STOPPED"
                        print_voice_status(
                            "명령 실패", "실행 중단", error=True
                        )
                elif not agent_command_handled:
                    if computer_agent is not None:
                        computer_agent.end_control_utterance()
                        computer_agent.voice_listening_finished()
                    message = recognition_error or "안전 상태 불충족 · 음성 결과 폐기"
                    debug_log(f"음성 입력 실패: {message}", error=True)
                    if not recognized_text:
                        print_voice_status(
                            "음성 인식 실패",
                            public_voice_error(recognition_error),
                            error=True,
                        )
                    elif stop_event.is_set():
                        print_voice_status(
                            "명령 실패", "제어 정지", error=True
                        )
                    event_text = "VOICE ERROR"
                if command_source == "voice":
                    if (
                        computer_agent is not None
                        and computer_agent.active
                    ):
                        gestures.voice_finished(action_now)
                        controller.stop(reacquire_position=True)
                    elif (
                        screen_assistant is not None
                        and screen_assistant.busy
                    ):
                        # The screen worker owns the remaining interaction. Its
                        # completion path starts recovery after any admitted click.
                        gestures.voice_finished(action_now)
                    else:
                        finish_voice_interaction(
                            action_now,
                            latest_available_face_is_fresh(
                                current_gesture_frame,
                                continuity,
                                worker.peek(),
                                action_now,
                            ),
                            gestures,
                            controller,
                            stop_event,
                        )
                else:
                    controller.stop(reacquire_position=True)
                if not frozen_command_context_is_in_use(
                    shortcut_confirmation,
                    screen_assistant,
                    action_now,
                ):
                    voice_frontmost_pid = None
                    voice_raw_frontmost_pid = None
                    voice_screen_anchor = None
                    voice_screen_identity = None
                    voice_frontmost_anchor = None
                    voice_frontmost_identity = None
                    voice_trajectory_snapshot = None
                event_display_until = action_now + 1.5

            apply_pending_corner_recovery(time.monotonic())

            if key in (ord("q"), 27):
                cancel_computer_agent("프로그램 종료")
                shortcut_confirmation.cancel()
                stop_event.set()
            elif key in (ord("p"), ord("P")):
                cancel_computer_agent("제어 일시정지")
                shortcut_confirmation.cancel()
                if screen_assistant is not None:
                    screen_assistant.cancel_current()
                pause_events = process_local_pause_request(
                    stop_event,
                    current_gesture_frame is not None
                    and continuity.is_fresh(key_now),
                    gestures,
                    controller,
                    voice,
                )
                if pause_events:
                    event_text = pause_events[-1]
                    debug_log(" | ".join(pause_events))
                event_display_until = key_now + 1.5
            elif key in (ord("c"), ord("C")):
                cancel_computer_agent("새 보정")
                shortcut_confirmation.cancel()
                if screen_assistant is not None:
                    screen_assistant.cancel_current()
                face_is_fresh = (
                    current_gesture_frame is not None
                    and continuity.is_fresh(key_now)
                )
                calibration_started, calibration_event = (
                    process_calibration_request(
                        face_is_fresh,
                        gestures,
                        controller,
                        voice,
                        mouse,
                        stop_event,
                    )
                )
                if calibration_started:
                    event_text = calibration_event
                    debug_log("24프레임 보정 시작")
                else:
                    event_text = calibration_event
                event_display_until = key_now + 1.5
            elif key in (ord("r"), ord("R")):
                cancel_computer_agent("제어 재개")
                shortcut_confirmation.cancel()
                if screen_assistant is not None:
                    screen_assistant.cancel_current()
                face_is_fresh = (
                    current_gesture_frame is not None
                    and continuity.is_fresh(key_now)
                )
                corner_still_blocked = bool(
                    gestures.corner_recovery_active
                    and not prepare_corner_resume_position(gestures, mouse)
                )
                if corner_still_blocked:
                    event_text = "CORNER RECOVERY FAILED"
                    debug_log("물리 커서를 모서리 밖으로 이동 후 R", error=True)
                elif gestures.manual_paused:
                    stop_event.block_external_actions()
                    pause_events = process_corner_aware_pause_toggles(
                        1,
                        face_is_fresh,
                        gestures,
                        controller,
                        voice,
                        mouse,
                        stop_event,
                    )
                    event_text = pause_events[-1]
                    debug_log(" | ".join(pause_events))
                elif gestures.request_resume(face_is_fresh):
                    controller.stop(reacquire_position=True)
                    if cancel_voice_for_safety(voice):
                        event_text = "RECOVERY STARTED"
                    else:
                        event_text = "RECOVERING - VOICE CLEANUP"
                else:
                    event_text = gestures.status_message
                event_display_until = key_now + 1.5

            apply_pending_corner_recovery(time.monotonic())
            render_now = time.monotonic()
            if render_now >= next_preview_render_at:
                if screen_overlay is not None:
                    overlay_allowed = bool(
                        screen_assistant is not None
                        and screen_overlay.available
                        and not tutorial.visible
                        and not gestures.manual_paused
                        and gestures.armed
                        and not (
                            computer_agent is not None
                            and computer_agent.cursor_output_paused
                        )
                    )
                    if overlay_allowed:
                        pending_prompt = screen_assistant.pending_prompt()
                        overlay_anchor = (
                            pending_prompt.anchor
                            if pending_prompt is not None
                            else voice_screen_anchor
                            if voice_screen_anchor is not None
                            and (
                                voice.listening
                                or screen_assistant.busy
                            )
                            else None
                        )
                        if overlay_anchor is None:
                            try:
                                live_position = mouse.position()
                                overlay_anchor = (
                                    float(live_position[0]),
                                    float(live_position[1]),
                                )
                            except Exception:
                                screen_overlay.hide()
                        if overlay_anchor is not None:
                            if pending_prompt is None:
                                screen_overlay.update(overlay_anchor)
                            else:
                                prompt_candidates = tuple(
                                    OverlayCandidate(
                                        index,
                                        candidate.screen_frame,
                                        (
                                            candidate.labels[0]
                                            if candidate.labels else "대상"
                                        ),
                                    )
                                    for index, candidate in enumerate(
                                        pending_prompt.candidates[:3], 1
                                    )
                                    if candidate.screen_frame is not None
                                )
                                if (
                                    pending_prompt.kind == "confirmation"
                                    and prompt_candidates
                                ):
                                    screen_overlay.show_confirmation(
                                        overlay_anchor,
                                        prompt_candidates[0],
                                        prompt=pending_prompt.message,
                                    )
                                elif prompt_candidates:
                                    screen_overlay.show_candidates(
                                        overlay_anchor,
                                        prompt_candidates,
                                        prompt=pending_prompt.message,
                                    )
                                else:
                                    screen_overlay.hide()
                    else:
                        screen_overlay.hide()
                preview_age = (
                    float("inf")
                    if last_preview_captured_at is None
                    else render_now - last_preview_captured_at
                )
                if render_now < vision_error_until:
                    preview_warning = "Vision error"
                elif preview_error:
                    preview_warning = "Preview error"
                elif last_preview_captured_at is None:
                    preview_warning = (
                        "Preview waiting"
                        if render_now - preview_started_at > 0.50
                        else None
                    )
                elif preview_age > preview_stale_after:
                    preview_warning = "Preview stale"
                else:
                    preview_warning = None
                display_gesture_frame = control_aligned_preview_frame(
                    preview_gesture_frame,
                    last_preview_captured_at,
                    current_gesture_frame,
                    continuity,
                    render_now,
                    preview_warning,
                )
                show_face_status = bool(
                    preview_warning is None
                    and gestures.tracking_issue == gestures.FACE_NOT_FOUND
                )
                assistant_busy = bool(
                    screen_assistant is not None
                    and (
                        screen_assistant.busy
                        or screen_assistant.prompt_pending
                    )
                ) or shortcut_confirmation.pending(render_now) or bool(
                    computer_agent is not None
                    and computer_agent.cursor_output_paused
                )
                if status_overlay is not None and status_overlay.available:
                    overlay_card = status_overlay_card(
                        gestures,
                        voice,
                        face_visible=display_gesture_frame is not None,
                        show_face_status=show_face_status,
                        assistant_busy=assistant_busy,
                        assistant_prompt=agent_confirmation_prompt,
                        event_text=event_text,
                        show_event=render_now < event_display_until,
                        wake_word=args.wake_word,
                    )
                    status_overlay.update(
                        StatusOverlayPresentation(
                            overlay_card.title,
                            overlay_card.detail,
                            overlay_card.color,
                        )
                    )
                cv2.imshow(
                    preview_title,
                    render_preview(
                        last_frame_bgr,
                        display_gesture_frame,
                        gestures,
                        voice,
                        event_text,
                        render_now < event_display_until,
                        preview_size,
                        tutorial,
                        render_now,
                        preview_warning,
                        show_face_status,
                        assistant_busy,
                        agent_confirmation_prompt,
                        args.wake_word,
                    ),
                )
                next_preview_render_at = render_now + 1.0 / 30.0

            if (
                not tutorial.visible
                and not gestures.manual_paused
                and gestures.control_state == gestures.ACTIVE
                and not mouse.corner_recovery_pending
            ):
                if (
                    gestures.corner_recovery_active
                    and not prepare_corner_resume_position(gestures, mouse)
                ):
                    stop_event.block_external_actions()
                    gestures.enter_corner_recovery(
                        mouse_button_released=not gestures.drag_active,
                        position_ready=False,
                    )
                    event_text = "CORNER RECOVERY FAILED"
                    event_display_until = time.monotonic() + 1.5
                elif stop_event.complete_pause_recovery():
                    gestures.finish_corner_recovery_gate()
    except (BuiltInCameraNotFound, ScreenSizeUnavailable) as exc:
        print("카메라 사용 불가", file=sys.stderr)
        debug_log(exc, error=True)
        exit_code = 1
    except pyautogui.FailSafeException:
        debug_log("모서리 경계 예외", error=True)
        stop_event.set()
    except KeyboardInterrupt:
        debug_log("Ctrl+C · 종료")
        stop_event.set()
    except Exception as exc:
        print("프로그램 종료", file=sys.stderr)
        debug_log(f"프로그램 오류: {exc}", error=True)
        if _DEBUG_OUTPUT:
            traceback.print_exc()
        exit_code = 1
    finally:
        cleanup.close()
        instance_lock.close()
        if sigterm_handler_installed:
            try:
                signal.signal(signal.SIGTERM, previous_sigterm_handler)
            except (OSError, ValueError):
                pass
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
