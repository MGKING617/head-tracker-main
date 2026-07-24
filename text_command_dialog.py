"""Small native macOS dialog for entering one text command.

The module deliberately imports AppKit only when the default backend is used.
Call :func:`show_text_command_dialog` from the application's main thread.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import threading
from typing import Any, Callable, Optional, Protocol


MAX_COMMAND_LENGTH = 500
CancelPredicate = Callable[[], bool]


@dataclass(frozen=True)
class TextCommandDialogSpec:
    """User-visible copy and input constraints for the native dialog."""

    title: str = "텍스트 명령"
    placeholder: str = "명령 입력"
    execute_label: str = "실행"
    cancel_label: str = "취소"
    max_length: int = MAX_COMMAND_LENGTH


@dataclass(frozen=True)
class TextCommandDialogResponse:
    """Backend-neutral modal response."""

    accepted: bool
    text: Optional[str] = None


class TextCommandDialogBackend(Protocol):
    """Test seam for creating and running the modal UI."""

    def run_modal(
        self,
        spec: TextCommandDialogSpec,
        cancel_requested: Optional[CancelPredicate] = None,
    ) -> TextCommandDialogResponse:
        """Show the modal and return the selected action and entered text."""


def _normalize_command(
    value: Optional[str],
    max_length: int = MAX_COMMAND_LENGTH,
) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[: max(0, int(max_length))] or None


def _cancel_is_requested(
    cancel_requested: Optional[CancelPredicate],
) -> bool:
    if cancel_requested is None:
        return False
    try:
        return bool(cancel_requested())
    except Exception:
        # A broken safety predicate must never admit a command.
        return True


class _AppKitTextCommandDialogBackend:
    """NSAlert-backed implementation, instantiated only on demand."""

    def __init__(self, appkit: Optional[Any] = None) -> None:
        self._appkit = (
            appkit
            if appkit is not None
            else importlib.import_module("AppKit")
        )

    def run_modal(
        self,
        spec: TextCommandDialogSpec,
        cancel_requested: Optional[CancelPredicate] = None,
    ) -> TextCommandDialogResponse:
        appkit = self._appkit
        if _cancel_is_requested(cancel_requested):
            return TextCommandDialogResponse(False)
        alert = appkit.NSAlert.alloc().init()
        alert.setMessageText_(spec.title)
        alert.addButtonWithTitle_(spec.execute_label)
        alert.addButtonWithTitle_(spec.cancel_label)

        make_rect = getattr(appkit, "NSMakeRect", None)
        frame = (
            make_rect(0.0, 0.0, 420.0, 24.0)
            if callable(make_rect)
            else ((0.0, 0.0), (420.0, 24.0))
        )
        field = appkit.NSTextField.alloc().initWithFrame_(frame)
        field.setStringValue_("")
        field.setPlaceholderString_(spec.placeholder)
        field.setEditable_(True)
        field.setSelectable_(True)

        cell = field.cell()
        if cell is not None:
            set_single_line = getattr(cell, "setUsesSingleLineMode_", None)
            if callable(set_single_line):
                set_single_line(True)
            set_scrollable = getattr(cell, "setScrollable_", None)
            if callable(set_scrollable):
                set_scrollable(True)
            set_wraps = getattr(cell, "setWraps_", None)
            if callable(set_wraps):
                set_wraps(False)

        alert.setAccessoryView_(field)
        window = alert.window()
        if window is not None:
            set_responder = getattr(window, "setInitialFirstResponder_", None)
            if callable(set_responder):
                set_responder(field)

        application_class = getattr(appkit, "NSApplication", None)
        application = None
        if application_class is not None:
            application = application_class.sharedApplication()
            activate = getattr(application, "activateIgnoringOtherApps_", None)
            if callable(activate):
                activate(True)

        cancel_timer = None
        cancelled_by_watchdog = {"value": False}
        if cancel_requested is not None:
            timer_class = getattr(appkit, "NSTimer", None)
            run_loop_class = getattr(appkit, "NSRunLoop", None)
            modal_mode = getattr(appkit, "NSModalPanelRunLoopMode", None)
            abort_modal = (
                getattr(application, "abortModal", None)
                if application is not None
                else None
            )
            create_timer = (
                getattr(
                    timer_class,
                    "timerWithTimeInterval_repeats_block_",
                    None,
                )
                if timer_class is not None
                else None
            )
            current_run_loop = (
                getattr(run_loop_class, "currentRunLoop", None)
                if run_loop_class is not None
                else None
            )
            if (
                not callable(create_timer)
                or not callable(current_run_loop)
                or modal_mode is None
                or not callable(abort_modal)
            ):
                return TextCommandDialogResponse(False)

            def cancel_modal_if_requested(_timer: Any) -> None:
                if not _cancel_is_requested(cancel_requested):
                    return
                cancelled_by_watchdog["value"] = True
                invalidate = getattr(_timer, "invalidate", None)
                if callable(invalidate):
                    invalidate()
                abort_modal()

            try:
                cancel_timer = create_timer(
                    0.05,
                    True,
                    cancel_modal_if_requested,
                )
                add_timer = getattr(
                    current_run_loop(),
                    "addTimer_forMode_",
                    None,
                )
                if cancel_timer is None or not callable(add_timer):
                    return TextCommandDialogResponse(False)
                add_timer(cancel_timer, modal_mode)
            except Exception:
                return TextCommandDialogResponse(False)

        try:
            modal_response = alert.runModal()
        finally:
            if cancel_timer is not None:
                invalidate = getattr(cancel_timer, "invalidate", None)
                if callable(invalidate):
                    invalidate()
            if cancelled_by_watchdog["value"] and window is not None:
                order_out = getattr(window, "orderOut_", None)
                if callable(order_out):
                    order_out(None)
        if (
            cancelled_by_watchdog["value"]
            or _cancel_is_requested(cancel_requested)
        ):
            return TextCommandDialogResponse(False)
        first_button = getattr(appkit, "NSAlertFirstButtonReturn", 1000)
        if int(modal_response) != int(first_button):
            return TextCommandDialogResponse(False)
        return TextCommandDialogResponse(True, str(field.stringValue()))


def show_text_command_dialog(
    backend: Optional[TextCommandDialogBackend] = None,
    *,
    cancel_requested: Optional[CancelPredicate] = None,
) -> Optional[str]:
    """Return one trimmed command, or ``None`` when cancelled/unavailable.

    The caller must invoke this function on the main thread. AppKit absence,
    backend errors, cancellation, and blank input all fail closed as ``None``.
    Accepted input is capped at 500 Unicode code points.
    """

    if threading.current_thread() is not threading.main_thread():
        return None
    if _cancel_is_requested(cancel_requested):
        return None
    try:
        active_backend = (
            backend
            if backend is not None
            else _AppKitTextCommandDialogBackend()
        )
        response = active_backend.run_modal(
            TextCommandDialogSpec(),
            cancel_requested=cancel_requested,
        )
        if (
            not response.accepted
            or _cancel_is_requested(cancel_requested)
        ):
            return None
        return _normalize_command(response.text, MAX_COMMAND_LENGTH)
    except Exception:
        return None


__all__ = [
    "MAX_COMMAND_LENGTH",
    "CancelPredicate",
    "TextCommandDialogBackend",
    "TextCommandDialogResponse",
    "TextCommandDialogSpec",
    "show_text_command_dialog",
]
