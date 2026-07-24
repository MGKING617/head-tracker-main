"""Validated macOS computer-use adapter.

The adapter deliberately does not import ``head_mouse`` or
``screen_assistant``.  The application injects its existing
``PyAutoGuiMouse``, ``type_unicode_text`` and
``quartz_primary_screen_rgb`` implementations, which keeps this module thin
and avoids the existing ``head_mouse -> screen_assistant`` import direction
turning into a cycle.
"""

from __future__ import annotations

import base64
import hashlib
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Optional

import cv2
import numpy as np


class MacOSComputerError(RuntimeError):
    """Base class for a truthful capture or input failure."""


class ScreenCaptureError(MacOSComputerError):
    """The selected display could not be captured or encoded."""


class DisplayChangedError(ScreenCaptureError):
    """The selected display changed during capture or before an action."""


class CoordinateError(MacOSComputerError, ValueError):
    """A model coordinate is invalid for the screenshot that grounded it."""


class ActionValidationError(MacOSComputerError, ValueError):
    """A computer-use action is malformed or unsupported."""


class ActionExecutionError(MacOSComputerError):
    """A real input boundary reported that an action did not execute."""


class ComputerCancelledError(MacOSComputerError):
    """Execution was cancelled at a checkpoint."""


@dataclass(frozen=True)
class DisplayGeometry:
    """Logical CoreGraphics geometry for the captured display."""

    display_id: int
    origin_x: float
    origin_y: float
    width_points: float
    height_points: float


@dataclass(frozen=True)
class ScreenshotMetadata:
    """Coordinate metadata attached to one concrete screenshot."""

    image_pixel_width: int
    image_pixel_height: int
    captured_display_id: int
    captured_display_origin: tuple[float, float]
    captured_display_width_in_points: float
    captured_display_height_in_points: float
    scale_x: float
    scale_y: float
    source_pixel_width: int
    source_pixel_height: int

    @property
    def origin_x(self) -> float:
        return self.captured_display_origin[0]

    @property
    def origin_y(self) -> float:
        return self.captured_display_origin[1]


@dataclass(frozen=True, repr=False)
class ScreenshotFrame:
    """One real PNG observation and its coordinate system."""

    png_data_url: str
    sha256: str
    metadata: ScreenshotMetadata
    captured_at: float

    @property
    def data_url(self) -> str:
        """Compatibility alias for image-capable provider clients."""

        return self.png_data_url

    def as_computer_screenshot(self) -> dict[str, str]:
        return {
            "type": "computer_screenshot",
            "image_url": self.png_data_url,
        }

    def __repr__(self) -> str:
        # A frame is safe to put in a debug structure without dumping base64.
        return (
            "ScreenshotFrame("
            f"png_data_url='<redacted>', sha256={self.sha256!r}, "
            f"metadata={self.metadata!r}, captured_at={self.captured_at!r})"
        )


@dataclass(frozen=True)
class StabilizationResult:
    """Result of a bounded consecutive-frame stability check."""

    frame: ScreenshotFrame
    stable: bool
    captures: int
    difference_ratio: Optional[float]


@dataclass(frozen=True)
class ActionExecution:
    """Truthful result of validating and executing one action."""

    action_type: str
    executed: bool
    dry_run: bool
    logical_points: tuple[tuple[int, int], ...] = ()
    screenshot: Optional[ScreenshotFrame] = None
    stabilized: Optional[bool] = None
    detail: str = ""


_MODIFIER_ALIASES = {
    "CMD": "command",
    "COMMAND": "command",
    "META": "command",
    "CTRL": "ctrl",
    "CONTROL": "ctrl",
    "OPTION": "option",
    "ALT": "option",
    "SHIFT": "shift",
}

_KEY_ALIASES = {
    "ENTER": "enter",
    "RETURN": "enter",
    "TAB": "tab",
    "ESC": "escape",
    "ESCAPE": "escape",
    "BACKSPACE": "backspace",
    "DELETE": "delete",
    "DEL": "delete",
    "UP": "up",
    "ARROWUP": "up",
    "DOWN": "down",
    "ARROWDOWN": "down",
    "LEFT": "left",
    "ARROWLEFT": "left",
    "RIGHT": "right",
    "ARROWRIGHT": "right",
    "SPACE": "space",
    "SPACEBAR": "space",
    "HOME": "home",
    "END": "end",
    "PAGEUP": "pageup",
    "PAGEDOWN": "pagedown",
}

_ACTION_ALIASES = {
    "click": "click",
    "double_click": "double_click",
    "double-click": "double_click",
    "doubleclick": "double_click",
    "move": "move",
    "mouse_move": "move",
    "drag": "drag",
    "drag_to": "drag",
    "scroll": "scroll",
    "type": "type",
    "type_text": "type",
    "keypress": "keypress",
    "key_press": "keypress",
    "wait": "wait",
    "screenshot": "screenshot",
    "capture": "screenshot",
}


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ActionValidationError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ActionValidationError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ActionValidationError(f"{label} must be a finite number")
    return number


def _origin_pair(value: Any) -> tuple[float, float]:
    if isinstance(value, Mapping):
        x, y = value.get("x"), value.get("y")
    elif hasattr(value, "x") and hasattr(value, "y"):
        x, y = value.x, value.y
    else:
        try:
            x, y = value[0], value[1]
        except (TypeError, IndexError, KeyError) as exc:
            raise ScreenCaptureError("display origin is invalid") from exc
    try:
        normalized = float(x), float(y)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ScreenCaptureError("display origin is invalid") from exc
    if not all(math.isfinite(item) for item in normalized):
        raise ScreenCaptureError("display origin is invalid")
    return normalized


def _normalize_display_geometry(value: Any) -> DisplayGeometry:
    if isinstance(value, DisplayGeometry):
        geometry = value
    else:
        display_id = _field(
            value,
            "captured_display_id",
            _field(value, "display_id", None),
        )
        origin = _field(
            value,
            "captured_display_origin",
            _field(value, "origin", None),
        )
        if origin is None:
            origin = (
                _field(value, "origin_x", None),
                _field(value, "origin_y", None),
            )
        width = _field(
            value,
            "captured_display_width_in_points",
            _field(value, "width_points", None),
        )
        height = _field(
            value,
            "captured_display_height_in_points",
            _field(value, "height_points", None),
        )
        try:
            normalized_id = int(display_id)
            normalized_width = float(width)
            normalized_height = float(height)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ScreenCaptureError("display geometry is invalid") from exc
        origin_x, origin_y = _origin_pair(origin)
        geometry = DisplayGeometry(
            display_id=normalized_id,
            origin_x=origin_x,
            origin_y=origin_y,
            width_points=normalized_width,
            height_points=normalized_height,
        )
    values = (
        geometry.origin_x,
        geometry.origin_y,
        geometry.width_points,
        geometry.height_points,
    )
    if (
        isinstance(geometry.display_id, bool)
        or not all(math.isfinite(float(item)) for item in values)
        or geometry.width_points <= 0.0
        or geometry.height_points <= 0.0
    ):
        raise ScreenCaptureError("display geometry is invalid")
    return geometry


def primary_display_geometry() -> DisplayGeometry:
    """Read the current primary display without assuming a Retina scale."""

    try:
        from Quartz import CGDisplayBounds, CGMainDisplayID

        display_id = int(CGMainDisplayID())
        bounds = CGDisplayBounds(display_id)
        try:
            origin_x = float(bounds.origin.x)
            origin_y = float(bounds.origin.y)
            width = float(bounds.size.width)
            height = float(bounds.size.height)
        except AttributeError:
            (origin_x, origin_y), (width, height) = bounds
        return _normalize_display_geometry(
            DisplayGeometry(
                display_id=display_id,
                origin_x=float(origin_x),
                origin_y=float(origin_y),
                width_points=float(width),
                height_points=float(height),
            )
        )
    except ScreenCaptureError:
        raise
    except Exception as exc:
        raise ScreenCaptureError(
            f"primary display geometry unavailable: {exc}"
        ) from exc


def pixel_to_logical(
    metadata: ScreenshotMetadata,
    x: Any,
    y: Any,
) -> tuple[float, float]:
    """Map one screenshot pixel coordinate into global logical coordinates.

    Screenshot coordinates and CoreGraphics input coordinates both use a
    top-left origin here.  Bounds are half-open: ``0 <= x < width`` and
    ``0 <= y < height``.
    """

    try:
        pixel_x = _finite_number(x, "x")
        pixel_y = _finite_number(y, "y")
    except ActionValidationError as exc:
        raise CoordinateError("point coordinates must be finite") from exc
    if (
        pixel_x < 0.0
        or pixel_y < 0.0
        or pixel_x >= metadata.image_pixel_width
        or pixel_y >= metadata.image_pixel_height
    ):
        raise CoordinateError("point is outside the captured display")
    return (
        metadata.origin_x + pixel_x * metadata.scale_x,
        metadata.origin_y + pixel_y * metadata.scale_y,
    )


def _same_geometry(
    left: DisplayGeometry,
    right: DisplayGeometry,
) -> bool:
    return bool(
        left.display_id == right.display_id
        and math.isclose(left.origin_x, right.origin_x, abs_tol=1e-6)
        and math.isclose(left.origin_y, right.origin_y, abs_tol=1e-6)
        and math.isclose(left.width_points, right.width_points, abs_tol=1e-6)
        and math.isclose(left.height_points, right.height_points, abs_tol=1e-6)
    )


class MacOSComputer:
    """Thin validated adapter around the project's existing hardware edges."""

    def __init__(
        self,
        *,
        mouse: Any,
        screenshot_fn: Callable[[], Any],
        type_text_fn: Callable[..., Any],
        display_info_fn: Callable[[], Any] = primary_display_geometry,
        max_image_size: Optional[tuple[int, int]] = (1600, 1000),
        max_image_width: Optional[int] = None,
        max_image_height: Optional[int] = None,
        dry_run: bool = False,
        verify_display_before_action: bool = True,
        key_down_fn: Optional[Callable[[str], Any]] = None,
        key_up_fn: Optional[Callable[[str], Any]] = None,
        key_press_fn: Optional[Callable[[str], Any]] = None,
        sleep_fn: Callable[[float], Any] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        double_click_interval: float = 0.06,
        max_scroll_delta: float = 1200.0,
        scroll_pixels_per_tick: float = 80.0,
        max_wait_seconds: float = 5.0,
        cancellation_poll_interval: float = 0.05,
        stabilize_after_action: bool = False,
        stability_timeout: float = 0.8,
        stability_interval: float = 0.10,
        stability_difference_threshold: float = 0.002,
        stability_required_frames: int = 2,
    ) -> None:
        if mouse is None:
            raise ValueError("mouse is required")
        if not callable(screenshot_fn):
            raise ValueError("screenshot_fn is required")
        if not callable(type_text_fn):
            raise ValueError("type_text_fn is required")
        if not callable(display_info_fn):
            raise ValueError("display_info_fn is required")

        if max_image_size is None:
            configured_width = configured_height = None
        else:
            try:
                configured_width = int(max_image_size[0])
                configured_height = int(max_image_size[1])
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError("max_image_size must be a width/height pair") from exc
        if max_image_width is not None:
            configured_width = int(max_image_width)
        if max_image_height is not None:
            configured_height = int(max_image_height)
        if (
            (configured_width is None) != (configured_height is None)
            or configured_width is not None
            and (configured_width < 1 or configured_height < 1)
        ):
            raise ValueError("maximum image dimensions must be positive")

        numeric_config = {
            "double_click_interval": double_click_interval,
            "max_scroll_delta": max_scroll_delta,
            "scroll_pixels_per_tick": scroll_pixels_per_tick,
            "max_wait_seconds": max_wait_seconds,
            "cancellation_poll_interval": cancellation_poll_interval,
            "stability_timeout": stability_timeout,
            "stability_interval": stability_interval,
            "stability_difference_threshold": stability_difference_threshold,
        }
        normalized_config: dict[str, float] = {}
        for name, value in numeric_config.items():
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be finite") from exc
            if not math.isfinite(number):
                raise ValueError(f"{name} must be finite")
            normalized_config[name] = number
        if (
            normalized_config["double_click_interval"] < 0.0
            or normalized_config["max_scroll_delta"] <= 0.0
            or normalized_config["scroll_pixels_per_tick"] <= 0.0
            or normalized_config["max_wait_seconds"] < 0.0
            or normalized_config["cancellation_poll_interval"] <= 0.0
            or normalized_config["stability_timeout"] < 0.0
            or normalized_config["stability_interval"] <= 0.0
            or not 0.0
            <= normalized_config["stability_difference_threshold"]
            <= 1.0
        ):
            raise ValueError("computer timing/limit configuration is invalid")
        if int(stability_required_frames) < 2:
            raise ValueError("stability_required_frames must be at least 2")

        if key_down_fn is None or key_up_fn is None or key_press_fn is None:
            import pyautogui

            key_down_fn = key_down_fn or (
                lambda key: pyautogui.keyDown(key, _pause=False)
            )
            key_up_fn = key_up_fn or (
                lambda key: pyautogui.keyUp(key, _pause=False)
            )
            key_press_fn = key_press_fn or (
                lambda key: pyautogui.press(key, _pause=False)
            )

        self.mouse = mouse
        self.screenshot_fn = screenshot_fn
        self.type_text_fn = type_text_fn
        self.display_info_fn = display_info_fn
        self.max_image_size = (
            None
            if configured_width is None
            else (configured_width, configured_height)
        )
        self.dry_run = bool(dry_run)
        self.verify_display_before_action = bool(verify_display_before_action)
        self.key_down_fn = key_down_fn
        self.key_up_fn = key_up_fn
        self.key_press_fn = key_press_fn
        self.sleep_fn = sleep_fn
        self.clock = clock
        self.double_click_interval = normalized_config["double_click_interval"]
        self.max_scroll_delta = normalized_config["max_scroll_delta"]
        self.scroll_pixels_per_tick = normalized_config[
            "scroll_pixels_per_tick"
        ]
        self.max_wait_seconds = normalized_config["max_wait_seconds"]
        self.cancellation_poll_interval = normalized_config[
            "cancellation_poll_interval"
        ]
        self.stabilize_after_action = bool(stabilize_after_action)
        self.stability_timeout = normalized_config["stability_timeout"]
        self.stability_interval = normalized_config["stability_interval"]
        self.stability_difference_threshold = normalized_config[
            "stability_difference_threshold"
        ]
        self.stability_required_frames = int(stability_required_frames)

        self._state_lock = threading.RLock()
        self._action_lock = threading.RLock()
        self._last_frame: Optional[ScreenshotFrame] = None
        self._held_modifiers: list[str] = []
        self._mouse_button_down = False

    @property
    def last_frame(self) -> Optional[ScreenshotFrame]:
        with self._state_lock:
            return self._last_frame

    @staticmethod
    def _cancelled(cancel_event: Any) -> bool:
        if cancel_event is None:
            return False
        is_set = getattr(cancel_event, "is_set", None)
        if callable(is_set):
            return bool(is_set())
        if callable(cancel_event):
            return bool(cancel_event())
        return bool(cancel_event)

    def _checkpoint(
        self,
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
    ) -> None:
        if self._cancelled(cancel_event):
            raise ComputerCancelledError("computer action cancelled")
        if checkpoint is not None:
            if not callable(checkpoint):
                raise ActionValidationError("checkpoint must be callable")
            if checkpoint() is False:
                raise ComputerCancelledError("computer action cancelled")
        if self._cancelled(cancel_event):
            raise ComputerCancelledError("computer action cancelled")

    def _input_boundary(
        self,
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
        action: Callable[[], Any],
    ) -> Any:
        """Linearize one irreversible OS input against task cancellation."""
        self._checkpoint(cancel_event, checkpoint)
        atomic_runner = getattr(cancel_event, "run_if_clear", None)
        if callable(atomic_runner):
            admitted, result = atomic_runner(action)
            if not admitted:
                raise ComputerCancelledError("computer action cancelled")
            return result
        if self._cancelled(cancel_event):
            raise ComputerCancelledError("computer action cancelled")
        return action()

    def _sleep_cancellable(
        self,
        seconds: float,
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
    ) -> None:
        remaining = max(0.0, float(seconds))
        while remaining > 0.0:
            self._checkpoint(cancel_event, checkpoint)
            duration = min(remaining, self.cancellation_poll_interval)
            self.sleep_fn(duration)
            remaining -= duration
        self._checkpoint(cancel_event, checkpoint)

    @staticmethod
    def _rgb_array(value: Any) -> np.ndarray:
        if isinstance(value, np.ndarray):
            image = np.asarray(value)
        else:
            try:
                image = np.asarray(value.convert("RGB"))
            except Exception as exc:
                raise ScreenCaptureError(
                    f"screenshot is not an RGB image: {exc}"
                ) from exc
        if (
            image.ndim != 3
            or image.shape[0] < 1
            or image.shape[1] < 1
            or image.shape[2] not in (3, 4)
        ):
            raise ScreenCaptureError("screenshot is empty or malformed")
        if image.dtype != np.uint8:
            raise ScreenCaptureError("screenshot must contain 8-bit RGB pixels")
        return np.ascontiguousarray(image[:, :, :3])

    def _downscale(self, image: np.ndarray) -> np.ndarray:
        if self.max_image_size is None:
            return image
        max_width, max_height = self.max_image_size
        height, width = image.shape[:2]
        ratio = min(1.0, max_width / width, max_height / height)
        if ratio >= 1.0:
            return image
        output_width = min(max_width, max(1, int(math.floor(width * ratio))))
        output_height = min(
            max_height,
            max(1, int(math.floor(height * ratio))),
        )
        return np.ascontiguousarray(
            cv2.resize(
                image,
                (output_width, output_height),
                interpolation=cv2.INTER_AREA,
            )
        )

    def _capture_with_rgb(
        self,
        *,
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> tuple[ScreenshotFrame, np.ndarray]:
        self._checkpoint(cancel_event, checkpoint)
        before = _normalize_display_geometry(self.display_info_fn())
        try:
            source = self._rgb_array(self.screenshot_fn())
        except ScreenCaptureError:
            raise
        except Exception as exc:
            raise ScreenCaptureError(f"screen capture failed: {exc}") from exc
        self._checkpoint(cancel_event, checkpoint)
        after = _normalize_display_geometry(self.display_info_fn())
        if not _same_geometry(before, after):
            raise DisplayChangedError("captured display changed during capture")

        source_height, source_width = source.shape[:2]
        image = self._downscale(source)
        image_height, image_width = image.shape[:2]
        metadata = ScreenshotMetadata(
            image_pixel_width=image_width,
            image_pixel_height=image_height,
            captured_display_id=after.display_id,
            captured_display_origin=(after.origin_x, after.origin_y),
            captured_display_width_in_points=after.width_points,
            captured_display_height_in_points=after.height_points,
            scale_x=after.width_points / image_width,
            scale_y=after.height_points / image_height,
            source_pixel_width=source_width,
            source_pixel_height=source_height,
        )
        try:
            encoded_ok, encoded = cv2.imencode(
                ".png",
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            )
        except Exception as exc:
            raise ScreenCaptureError(f"PNG encoding failed: {exc}") from exc
        if not encoded_ok or encoded is None or encoded.size == 0:
            raise ScreenCaptureError("PNG encoding failed")
        png = encoded.tobytes()
        frame = ScreenshotFrame(
            png_data_url=(
                "data:image/png;base64,"
                + base64.b64encode(png).decode("ascii")
            ),
            sha256=hashlib.sha256(png).hexdigest(),
            metadata=metadata,
            captured_at=float(self.clock()),
        )
        with self._state_lock:
            self._last_frame = frame
        return frame, image

    def capture(
        self,
        *,
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ScreenshotFrame:
        """Capture the real selected display as a lossless PNG data URL."""

        frame, _ = self._capture_with_rgb(
            cancel_event=cancel_event,
            checkpoint=checkpoint,
        )
        return frame

    def screenshot(
        self,
        *,
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ScreenshotFrame:
        return self.capture(cancel_event=cancel_event, checkpoint=checkpoint)

    def _metadata_for_coordinates(self) -> ScreenshotMetadata:
        frame = self.last_frame
        if frame is None:
            raise CoordinateError(
                "capture() is required before coordinate actions"
            )
        metadata = frame.metadata
        if self.verify_display_before_action and not self.dry_run:
            current = _normalize_display_geometry(self.display_info_fn())
            grounded = DisplayGeometry(
                display_id=metadata.captured_display_id,
                origin_x=metadata.origin_x,
                origin_y=metadata.origin_y,
                width_points=metadata.captured_display_width_in_points,
                height_points=metadata.captured_display_height_in_points,
            )
            if not _same_geometry(grounded, current):
                raise DisplayChangedError(
                    "target display changed after the screenshot"
                )
        return metadata

    @staticmethod
    def _input_point(
        metadata: ScreenshotMetadata,
        x: Any,
        y: Any,
    ) -> tuple[int, int]:
        logical_x, logical_y = pixel_to_logical(metadata, x, y)
        minimum_x = int(math.ceil(metadata.origin_x))
        minimum_y = int(math.ceil(metadata.origin_y))
        maximum_x = (
            int(
                math.ceil(
                    metadata.origin_x
                    + metadata.captured_display_width_in_points
                )
            )
            - 1
        )
        maximum_y = (
            int(
                math.ceil(
                    metadata.origin_y
                    + metadata.captured_display_height_in_points
                )
            )
            - 1
        )
        return (
            min(maximum_x, max(minimum_x, int(round(logical_x)))),
            min(maximum_y, max(minimum_y, int(round(logical_y)))),
        )

    @staticmethod
    def normalize_key(key: Any) -> str:
        if hasattr(key, "value"):
            key = key.value
        normalized = str(key or "").strip().upper().replace(" ", "")
        if not normalized:
            raise ActionValidationError("key is required")
        if normalized in _MODIFIER_ALIASES:
            return _MODIFIER_ALIASES[normalized]
        if normalized in _KEY_ALIASES:
            return _KEY_ALIASES[normalized]
        if len(normalized) == 1 and (
            "A" <= normalized <= "Z" or "0" <= normalized <= "9"
        ):
            return normalized.lower()
        if (
            normalized.startswith("F")
            and normalized[1:].isdigit()
            and 1 <= int(normalized[1:]) <= 12
        ):
            return normalized.lower()
        raise ActionValidationError(f"unsupported key: {key}")

    @classmethod
    def _normalize_modifiers(cls, modifiers: Any) -> tuple[str, ...]:
        if modifiers in (None, "", ()):
            return ()
        if isinstance(modifiers, str):
            values: Sequence[Any] = [
                item for item in modifiers.replace("+", " ").split() if item
            ]
        elif isinstance(modifiers, Sequence):
            values = modifiers
        else:
            raise ActionValidationError("modifiers must be a sequence")
        output: list[str] = []
        for value in values:
            key = cls.normalize_key(value)
            if key not in {"command", "ctrl", "option", "shift"}:
                raise ActionValidationError(f"not a modifier: {value}")
            if key not in output:
                output.append(key)
        return tuple(output)

    @classmethod
    def _normalize_keypress(cls, keys: Any) -> tuple[tuple[str, ...], str]:
        if isinstance(keys, str):
            values: Sequence[Any] = [
                item for item in keys.replace("+", " ").split() if item
            ]
        elif isinstance(keys, Sequence):
            values = keys
        else:
            raise ActionValidationError("keypress keys must be a sequence")
        normalized = [cls.normalize_key(value) for value in values]
        if not normalized:
            raise ActionValidationError("keypress keys are required")
        modifiers: list[str] = []
        ordinary: list[str] = []
        for key in normalized:
            if key in {"command", "ctrl", "option", "shift"}:
                if key not in modifiers:
                    modifiers.append(key)
            else:
                ordinary.append(key)
        if len(ordinary) != 1:
            raise ActionValidationError(
                "keypress requires exactly one non-modifier key"
            )
        return tuple(modifiers), ordinary[0]

    def _ensure_input_access(self) -> None:
        check = getattr(self.mouse, "post_event_access_allowed", None)
        if callable(check) and not bool(check()):
            raise ActionExecutionError("macOS input permission is not granted")

    @staticmethod
    def _require_success(result: Any, label: str) -> None:
        if result is False:
            raise ActionExecutionError(f"{label} was rejected")

    def _release_modifiers(self, modifiers: Sequence[str]) -> bool:
        succeeded = True
        for modifier in reversed(tuple(modifiers)):
            try:
                result = self.key_up_fn(modifier)
                if result is False:
                    succeeded = False
                    continue
            except BaseException:
                succeeded = False
                continue
            with self._state_lock:
                for index in range(len(self._held_modifiers) - 1, -1, -1):
                    if self._held_modifiers[index] == modifier:
                        del self._held_modifiers[index]
                        break
        return succeeded

    @contextmanager
    def _holding_modifiers(
        self,
        modifiers: Sequence[str],
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
    ):
        held_here: list[str] = []
        body_failed = False
        try:
            for modifier in modifiers:
                self._checkpoint(cancel_event, checkpoint)
                self._ensure_input_access()
                # Record before the call so cleanup also covers a boundary
                # that posts the event and then raises.
                with self._state_lock:
                    self._held_modifiers.append(modifier)
                held_here.append(modifier)
                result = self._input_boundary(
                    cancel_event,
                    checkpoint,
                    lambda modifier=modifier: self.key_down_fn(modifier),
                )
                self._require_success(result, f"{modifier} key-down")
            yield
        except BaseException:
            body_failed = True
            raise
        finally:
            released = self._release_modifiers(held_here)
            if not released and not body_failed:
                raise ActionExecutionError("modifier key release failed")

    def release_all(self) -> bool:
        """Best-effort release of every button/modifier held by this adapter."""

        succeeded = True
        with self._action_lock:
            with self._state_lock:
                button_may_be_down = self._mouse_button_down
            if button_may_be_down:
                try:
                    result = self.mouse.mouse_up()
                    if result is False:
                        succeeded = False
                    else:
                        with self._state_lock:
                            self._mouse_button_down = False
                except BaseException:
                    succeeded = False
            with self._state_lock:
                modifiers = tuple(self._held_modifiers)
            if modifiers and not self._release_modifiers(modifiers):
                succeeded = False
        return succeeded

    @staticmethod
    def _action_type(action: Any) -> str:
        raw_type = _field(action, "type", None)
        if hasattr(raw_type, "value"):
            raw_type = raw_type.value
        normalized = str(raw_type or "").strip().lower().replace(" ", "_")
        action_type = _ACTION_ALIASES.get(normalized)
        if action_type is None:
            raise ActionValidationError(f"unsupported action: {raw_type}")
        return action_type

    @staticmethod
    def _validate_button(value: Any) -> str:
        if hasattr(value, "value"):
            value = value.value
        normalized = str(value or "left").strip().lower()
        if normalized in {"left", "primary", "1"}:
            return "left"
        if normalized in {"right", "secondary", "2"}:
            return "right"
        if normalized in {"wheel", "middle", "3"}:
            return "middle"
        raise ActionValidationError(
            f"unsupported mouse button: {value}"
        )

    @staticmethod
    def _effective_dry_run(default: bool, action: Any) -> bool:
        requested = _field(action, "dry_run", False)
        if requested not in (True, False, None):
            raise ActionValidationError("dry_run must be boolean")
        return bool(default or requested)

    def _execute_click(
        self,
        action_type: str,
        action: Any,
        *,
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
        dry_run: bool,
    ) -> ActionExecution:
        button = self._validate_button(_field(action, "button", "left"))
        if action_type == "double_click" and button != "left":
            raise ActionValidationError(
                "double-click currently supports only the left button"
            )
        modifiers = self._normalize_modifiers(
            _field(action, "keys", _field(action, "modifiers", ()))
        )
        metadata = self._metadata_for_coordinates()
        point = self._input_point(
            metadata,
            _field(action, "x", None),
            _field(action, "y", None),
        )
        if dry_run:
            return ActionExecution(
                action_type=action_type,
                executed=False,
                dry_run=True,
                logical_points=(point,),
            )
        self._checkpoint(cancel_event, checkpoint)
        with self._holding_modifiers(modifiers, cancel_event, checkpoint):
            if action_type == "click":
                click_with_button = getattr(
                    self.mouse, "click_at_button", None
                )
                if callable(click_with_button):
                    result = self._input_boundary(
                        cancel_event,
                        checkpoint,
                        lambda: click_with_button(*point, button),
                    )
                elif button == "left":
                    result = self._input_boundary(
                        cancel_event,
                        checkpoint,
                        lambda: self.mouse.click_at(*point),
                    )
                else:
                    raise ActionExecutionError(
                        f"{button} click boundary unavailable"
                    )
                self._require_success(result, "click")
            else:
                first = self._input_boundary(
                    cancel_event,
                    checkpoint,
                    lambda: self.mouse.double_click_phase_at(*point, 1),
                )
                self._require_success(first, "first double-click phase")
                self._sleep_cancellable(
                    self.double_click_interval,
                    cancel_event,
                    checkpoint,
                )
                second = self._input_boundary(
                    cancel_event,
                    checkpoint,
                    lambda: self.mouse.double_click_phase_at(*point, 2),
                )
                self._require_success(second, "second double-click phase")
        return ActionExecution(
            action_type=action_type,
            executed=True,
            dry_run=False,
            logical_points=(point,),
        )

    def _execute_move(
        self,
        action: Any,
        *,
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
        dry_run: bool,
    ) -> ActionExecution:
        modifiers = self._normalize_modifiers(
            _field(action, "keys", _field(action, "modifiers", ()))
        )
        metadata = self._metadata_for_coordinates()
        point = self._input_point(
            metadata,
            _field(action, "x", None),
            _field(action, "y", None),
        )
        if dry_run:
            return ActionExecution(
                "move", False, True, logical_points=(point,)
            )
        self._checkpoint(cancel_event, checkpoint)
        with self._holding_modifiers(
            modifiers, cancel_event, checkpoint
        ):
            self._require_success(
                self._input_boundary(
                    cancel_event,
                    checkpoint,
                    lambda: self.mouse.move_to(*point),
                ),
                "move",
            )
        return ActionExecution(
            "move", True, False, logical_points=(point,)
        )

    @staticmethod
    def _path_points(value: Any) -> list[tuple[Any, Any]]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ActionValidationError("drag path must be a sequence")
        points: list[tuple[Any, Any]] = []
        for item in value:
            if isinstance(item, Mapping) or hasattr(item, "x"):
                x = _field(item, "x", None)
                y = _field(item, "y", None)
            else:
                try:
                    x, y = item[0], item[1]
                except (TypeError, IndexError, KeyError) as exc:
                    raise ActionValidationError(
                        "drag path point is invalid"
                    ) from exc
            points.append((x, y))
        if len(points) < 2:
            raise ActionValidationError(
                "drag path requires at least two points"
            )
        return points

    def _execute_drag(
        self,
        action: Any,
        *,
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
        dry_run: bool,
    ) -> ActionExecution:
        button = self._validate_button(_field(action, "button", "left"))
        if button != "left":
            raise ActionValidationError(
                "drag currently supports only the left button"
            )
        modifiers = self._normalize_modifiers(
            _field(action, "keys", _field(action, "modifiers", ()))
        )
        metadata = self._metadata_for_coordinates()
        # Validate the complete path before generating any input.
        logical_points = tuple(
            self._input_point(metadata, x, y)
            for x, y in self._path_points(_field(action, "path", None))
        )
        if dry_run:
            return ActionExecution(
                "drag",
                False,
                True,
                logical_points=logical_points,
            )

        release_error: Optional[BaseException] = None
        body_error: Optional[BaseException] = None
        with self._holding_modifiers(modifiers, cancel_event, checkpoint):
            try:
                self._checkpoint(cancel_event, checkpoint)
                self._require_success(
                    self._input_boundary(
                        cancel_event,
                        checkpoint,
                        lambda: self.mouse.move_to(*logical_points[0]),
                    ),
                    "drag start move",
                )
                with self._state_lock:
                    # Mark first so a boundary that posts and raises is still
                    # followed by an unconditional release.
                    self._mouse_button_down = True
                self._require_success(
                    self._input_boundary(
                        cancel_event,
                        checkpoint,
                        self.mouse.mouse_down,
                    ),
                    "mouse-down",
                )
                for point in logical_points[1:]:
                    self._checkpoint(cancel_event, checkpoint)
                    self._require_success(
                        self._input_boundary(
                            cancel_event,
                            checkpoint,
                            lambda point=point: self.mouse.move_to(*point),
                        ),
                        "drag move",
                    )
            except BaseException as exc:
                body_error = exc
            finally:
                with self._state_lock:
                    must_release = self._mouse_button_down
                if must_release:
                    try:
                        result = self.mouse.mouse_up()
                        self._require_success(result, "mouse-up")
                        with self._state_lock:
                            self._mouse_button_down = False
                    except BaseException as exc:
                        release_error = exc
            if body_error is not None:
                if release_error is not None:
                    body_error.__cause__ = release_error
                raise body_error
            if release_error is not None:
                raise release_error
        return ActionExecution(
            "drag",
            True,
            False,
            logical_points=logical_points,
        )

    def _scroll_ticks(self, delta: float) -> int:
        if delta == 0.0:
            return 0
        clamped = max(-self.max_scroll_delta, min(self.max_scroll_delta, delta))
        magnitude = max(
            1,
            int(round(abs(clamped) / self.scroll_pixels_per_tick)),
        )
        # Computer-use screenshot coordinates grow downwards; PyAutoGUI
        # positive ticks scroll upwards.
        return -magnitude if clamped > 0.0 else magnitude

    def _execute_scroll(
        self,
        action: Any,
        *,
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
        dry_run: bool,
    ) -> ActionExecution:
        scroll_x = _finite_number(_field(action, "scroll_x", 0.0), "scroll_x")
        scroll_y = _finite_number(
            _field(
                action,
                "scroll_y",
                _field(action, "delta_y", 0.0),
            ),
            "scroll_y",
        )
        if scroll_x == 0.0 and scroll_y == 0.0:
            raise ActionValidationError("scroll delta cannot be zero")
        modifiers = self._normalize_modifiers(
            _field(action, "keys", _field(action, "modifiers", ()))
        )
        raw_x = _field(action, "x", None)
        raw_y = _field(action, "y", None)
        points: tuple[tuple[int, int], ...] = ()
        if (raw_x is None) != (raw_y is None):
            raise ActionValidationError(
                "scroll x and y must be supplied together"
            )
        if raw_x is not None:
            metadata = self._metadata_for_coordinates()
            points = (self._input_point(metadata, raw_x, raw_y),)
        if dry_run:
            return ActionExecution(
                "scroll", False, True, logical_points=points
            )

        self._checkpoint(cancel_event, checkpoint)
        if points:
            self._require_success(
                self._input_boundary(
                    cancel_event,
                    checkpoint,
                    lambda: self.mouse.move_to(*points[0]),
                ),
                "scroll move",
            )
        vertical_ticks = self._scroll_ticks(scroll_y)
        horizontal_ticks = self._scroll_ticks(scroll_x)
        if vertical_ticks:
            with self._holding_modifiers(
                modifiers,
                cancel_event,
                checkpoint,
            ):
                self._require_success(
                    self._input_boundary(
                        cancel_event,
                        checkpoint,
                        lambda: self.mouse.scroll(vertical_ticks),
                    ),
                    "vertical scroll",
                )
        if horizontal_ticks:
            horizontal_modifiers = tuple(
                dict.fromkeys((*modifiers, "shift"))
            )
            with self._holding_modifiers(
                horizontal_modifiers,
                cancel_event,
                checkpoint,
            ):
                self._require_success(
                    self._input_boundary(
                        cancel_event,
                        checkpoint,
                        lambda: self.mouse.scroll(horizontal_ticks),
                    ),
                    "horizontal scroll",
                )
        return ActionExecution(
            "scroll",
            True,
            False,
            logical_points=points,
        )

    def _execute_type(
        self,
        action: Any,
        *,
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
        dry_run: bool,
    ) -> ActionExecution:
        text = _field(action, "text", None)
        if not isinstance(text, str) or not text:
            raise ActionValidationError("type text must be non-empty")
        if len(text) > 100_000:
            raise ActionValidationError("type text is too long")
        if dry_run:
            return ActionExecution(
                "type",
                False,
                True,
                detail=f"{len(text)} characters",
            )
        self._checkpoint(cancel_event, checkpoint)
        # The existing ``type_unicode_text`` accepts this exact two-argument
        # form.  Do not retry a TypeError: the boundary could have posted part
        # of the text before raising, and replaying it would duplicate input.
        result = self.type_text_fn(text, cancel_event)
        self._require_success(result, "Unicode text input")
        self._checkpoint(cancel_event, checkpoint)
        return ActionExecution(
            "type",
            True,
            False,
            detail=f"{len(text)} characters",
        )

    def _execute_keypress(
        self,
        action: Any,
        *,
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
        dry_run: bool,
    ) -> ActionExecution:
        modifiers, key = self._normalize_keypress(
            _field(action, "keys", _field(action, "key", None))
        )
        if dry_run:
            return ActionExecution("keypress", False, True)
        self._checkpoint(cancel_event, checkpoint)
        with self._holding_modifiers(modifiers, cancel_event, checkpoint):
            press_key = getattr(self.mouse, "press_key", None)
            if callable(press_key):
                result = self._input_boundary(
                    cancel_event,
                    checkpoint,
                    lambda: press_key(key),
                )
            else:
                self._ensure_input_access()
                result = self._input_boundary(
                    cancel_event,
                    checkpoint,
                    lambda: self.key_press_fn(key),
                )
            self._require_success(result, "keypress")
        return ActionExecution("keypress", True, False)

    def _execute_wait(
        self,
        action: Any,
        *,
        cancel_event: Any,
        checkpoint: Optional[Callable[[], Any]],
        dry_run: bool,
    ) -> ActionExecution:
        seconds = _finite_number(_field(action, "seconds", 1.0), "seconds")
        bounded = max(0.0, min(self.max_wait_seconds, seconds))
        if dry_run:
            return ActionExecution(
                "wait", False, True, detail=f"{bounded:.3f}s"
            )
        self._sleep_cancellable(bounded, cancel_event, checkpoint)
        return ActionExecution(
            "wait", True, False, detail=f"{bounded:.3f}s"
        )

    def stabilize(
        self,
        *,
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
        timeout: Optional[float] = None,
    ) -> StabilizationResult:
        """Wait for two or more sufficiently similar real screen frames."""

        bounded_timeout = (
            self.stability_timeout
            if timeout is None
            else max(
                0.0,
                min(
                    self.max_wait_seconds,
                    _finite_number(timeout, "timeout"),
                ),
            )
        )
        frame, previous = self._capture_with_rgb(
            cancel_event=cancel_event,
            checkpoint=checkpoint,
        )
        captures = 1
        matching_frames = 1
        difference: Optional[float] = None
        start = float(self.clock())
        maximum_captures = max(
            2,
            int(math.ceil(bounded_timeout / self.stability_interval)) + 1,
        )

        while captures < maximum_captures:
            elapsed = max(0.0, float(self.clock()) - start)
            if captures > 1 and elapsed >= bounded_timeout:
                break
            remaining = max(0.0, bounded_timeout - elapsed)
            if remaining <= 0.0 and captures > 1:
                break
            self._sleep_cancellable(
                min(self.stability_interval, remaining)
                if bounded_timeout > 0.0
                else 0.0,
                cancel_event,
                checkpoint,
            )
            current_frame, current = self._capture_with_rgb(
                cancel_event=cancel_event,
                checkpoint=checkpoint,
            )
            captures += 1
            frame = current_frame
            if current.shape != previous.shape:
                difference = None
                matching_frames = 1
            else:
                difference = float(
                    np.mean(
                        np.abs(
                            current.astype(np.int16)
                            - previous.astype(np.int16)
                        )
                    )
                    / 255.0
                )
                if difference <= self.stability_difference_threshold:
                    matching_frames += 1
                else:
                    matching_frames = 1
            if matching_frames >= self.stability_required_frames:
                return StabilizationResult(
                    frame=frame,
                    stable=True,
                    captures=captures,
                    difference_ratio=difference,
                )
            previous = current

        return StabilizationResult(
            frame=frame,
            stable=False,
            captures=captures,
            difference_ratio=difference,
        )

    wait_for_stable_screen = stabilize

    def execute_action(
        self,
        action: Any,
        *,
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ActionExecution:
        """Validate and execute a dict action or an object with typed attrs."""

        action_type = self._action_type(action)
        dry_run = self._effective_dry_run(self.dry_run, action)
        with self._action_lock:
            try:
                self._checkpoint(cancel_event, checkpoint)
                if action_type == "screenshot":
                    frame = self.capture(
                        cancel_event=cancel_event,
                        checkpoint=checkpoint,
                    )
                    return ActionExecution(
                        action_type="screenshot",
                        executed=True,
                        dry_run=False,
                        screenshot=frame,
                    )
                if action_type in {"click", "double_click"}:
                    execution = self._execute_click(
                        action_type,
                        action,
                        cancel_event=cancel_event,
                        checkpoint=checkpoint,
                        dry_run=dry_run,
                    )
                elif action_type == "move":
                    execution = self._execute_move(
                        action,
                        cancel_event=cancel_event,
                        checkpoint=checkpoint,
                        dry_run=dry_run,
                    )
                elif action_type == "drag":
                    execution = self._execute_drag(
                        action,
                        cancel_event=cancel_event,
                        checkpoint=checkpoint,
                        dry_run=dry_run,
                    )
                elif action_type == "scroll":
                    execution = self._execute_scroll(
                        action,
                        cancel_event=cancel_event,
                        checkpoint=checkpoint,
                        dry_run=dry_run,
                    )
                elif action_type == "type":
                    execution = self._execute_type(
                        action,
                        cancel_event=cancel_event,
                        checkpoint=checkpoint,
                        dry_run=dry_run,
                    )
                elif action_type == "keypress":
                    execution = self._execute_keypress(
                        action,
                        cancel_event=cancel_event,
                        checkpoint=checkpoint,
                        dry_run=dry_run,
                    )
                else:
                    execution = self._execute_wait(
                        action,
                        cancel_event=cancel_event,
                        checkpoint=checkpoint,
                        dry_run=dry_run,
                    )

                if (
                    execution.executed
                    and self.stabilize_after_action
                    and action_type not in {"wait"}
                ):
                    stable = self.stabilize(
                        cancel_event=cancel_event,
                        checkpoint=checkpoint,
                    )
                    execution = replace(
                        execution,
                        screenshot=stable.frame,
                        stabilized=stable.stable,
                    )
                return execution
            except BaseException:
                self.release_all()
                raise

    def execute_actions(
        self,
        actions: Sequence[Any],
        *,
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> tuple[ActionExecution, ...]:
        """Execute a model-provided action batch in its original order."""

        if isinstance(actions, (str, bytes)) or not isinstance(
            actions, Sequence
        ):
            raise ActionValidationError("actions must be a sequence")
        results: list[ActionExecution] = []
        for action in actions:
            self._checkpoint(cancel_event, checkpoint)
            results.append(
                self.execute_action(
                    action,
                    cancel_event=cancel_event,
                    checkpoint=checkpoint,
                )
            )
        return tuple(results)

    def click(
        self,
        x: Any,
        y: Any,
        *,
        button: str = "left",
        modifiers: Sequence[str] = (),
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ActionExecution:
        return self.execute_action(
            {
                "type": "click",
                "x": x,
                "y": y,
                "button": button,
                "modifiers": modifiers,
            },
            cancel_event=cancel_event,
            checkpoint=checkpoint,
        )

    def double_click(
        self,
        x: Any,
        y: Any,
        *,
        button: str = "left",
        modifiers: Sequence[str] = (),
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ActionExecution:
        return self.execute_action(
            {
                "type": "double_click",
                "x": x,
                "y": y,
                "button": button,
                "modifiers": modifiers,
            },
            cancel_event=cancel_event,
            checkpoint=checkpoint,
        )

    def move(
        self,
        x: Any,
        y: Any,
        *,
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ActionExecution:
        return self.execute_action(
            {"type": "move", "x": x, "y": y},
            cancel_event=cancel_event,
            checkpoint=checkpoint,
        )

    def drag(
        self,
        path: Sequence[Any],
        *,
        button: str = "left",
        modifiers: Sequence[str] = (),
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ActionExecution:
        return self.execute_action(
            {
                "type": "drag",
                "path": path,
                "button": button,
                "modifiers": modifiers,
            },
            cancel_event=cancel_event,
            checkpoint=checkpoint,
        )

    def scroll(
        self,
        scroll_y: Any,
        *,
        scroll_x: Any = 0,
        x: Any = None,
        y: Any = None,
        modifiers: Sequence[str] = (),
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ActionExecution:
        return self.execute_action(
            {
                "type": "scroll",
                "scroll_x": scroll_x,
                "scroll_y": scroll_y,
                "x": x,
                "y": y,
                "modifiers": modifiers,
            },
            cancel_event=cancel_event,
            checkpoint=checkpoint,
        )

    def type_text(
        self,
        text: str,
        *,
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ActionExecution:
        return self.execute_action(
            {"type": "type", "text": text},
            cancel_event=cancel_event,
            checkpoint=checkpoint,
        )

    def keypress(
        self,
        keys: Any,
        *,
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ActionExecution:
        return self.execute_action(
            {"type": "keypress", "keys": keys},
            cancel_event=cancel_event,
            checkpoint=checkpoint,
        )

    def wait(
        self,
        seconds: Any = 1.0,
        *,
        cancel_event: Any = None,
        checkpoint: Optional[Callable[[], Any]] = None,
    ) -> ActionExecution:
        return self.execute_action(
            {"type": "wait", "seconds": seconds},
            cancel_event=cancel_event,
            checkpoint=checkpoint,
        )


__all__ = [
    "ActionExecution",
    "ActionExecutionError",
    "ActionValidationError",
    "ComputerCancelledError",
    "CoordinateError",
    "DisplayChangedError",
    "DisplayGeometry",
    "MacOSComputer",
    "MacOSComputerError",
    "ScreenCaptureError",
    "ScreenshotFrame",
    "ScreenshotMetadata",
    "StabilizationResult",
    "pixel_to_logical",
    "primary_display_geometry",
]
