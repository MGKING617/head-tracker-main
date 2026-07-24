"""Click-through macOS overlay for the screen-assistant capture radius.

The overlay owns no cursor polling or timing.  Callers decide which anchor to
show (live or frozen) and when to update it.  Importing this module is safe on
hosts without AppKit; in that case ``ScreenRadiusOverlay`` is simply
unavailable and all lifecycle methods remain harmless.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable, Optional, Sequence


APPKIT_IMPORT_ERROR: Optional[BaseException] = None

try:  # pragma: no branch - one platform branch is exercised per host.
    import objc
    from AppKit import (
        NSApplication,
        NSBackingStoreBuffered,
        NSBezierPath,
        NSColor,
        NSFont,
        NSFontAttributeName,
        NSFloatingWindowLevel,
        NSForegroundColorAttributeName,
        NSInsetRect,
        NSMakePoint,
        NSMakeRect,
        NSPanel,
        NSScreen,
        NSString,
        NSView,
        NSViewHeightSizable,
        NSViewWidthSizable,
        NSWindowCollectionBehaviorCanJoinAllSpaces,
        NSWindowCollectionBehaviorFullScreenAuxiliary,
        NSWindowCollectionBehaviorStationary,
        NSWindowSharingNone,
        NSWindowStyleMaskBorderless,
        NSWindowStyleMaskNonactivatingPanel,
    )
    from Quartz import CGWindowLevelForKey, kCGOverlayWindowLevelKey
except (ImportError, AttributeError) as exc:  # pragma: no cover - non-macOS.
    APPKIT_AVAILABLE = False
    APPKIT_IMPORT_ERROR = exc
else:
    APPKIT_AVAILABLE = True


ScreenFrame = tuple[float, float, float, float]
PanelFrame = tuple[float, float, float, float]


class OverlayMode(str, Enum):
    """Visible content of the single click-through overlay panel."""

    RADIUS = "radius"
    CANDIDATES = "candidates"
    CONFIRMATION = "confirmation"


@dataclass(frozen=True)
class OverlayCandidate:
    """One numbered UI target in primary-screen, top-left coordinates.

    ``bbox_screen`` uses logical screen points, not capture pixels. Candidate
    numbering is deliberately separate from internal AX/VLM IDs so callers can
    present a stable 1..3 voice-selection vocabulary.
    """

    number: int
    bbox_screen: tuple[float, float, float, float]
    label: str = "후보"

    def __post_init__(self) -> None:
        if isinstance(self.number, bool) or not isinstance(self.number, int):
            raise ValueError("candidate number must be an integer")
        if not 1 <= self.number <= 3:
            raise ValueError("candidate number must be between 1 and 3")
        try:
            left, top, width, height = map(float, self.bbox_screen)
        except (TypeError, ValueError) as exc:
            raise ValueError("candidate bbox must contain four finite numbers") from exc
        if not all(math.isfinite(value) for value in (left, top, width, height)):
            raise ValueError("candidate bbox must contain four finite numbers")
        if width <= 0.0 or height <= 0.0:
            raise ValueError("candidate bbox dimensions must be positive")
        cleaned_label = re.sub(r"[\x00-\x1f\x7f]+", " ", str(self.label or ""))
        cleaned_label = re.sub(r"\s+", " ", cleaned_label).strip()
        object.__setattr__(
            self,
            "bbox_screen",
            (left, top, width, height),
        )
        object.__setattr__(self, "label", (cleaned_label or "후보")[:28])


@dataclass(frozen=True)
class OverlayDrawCandidate:
    """Validated candidate geometry local to the AppKit panel."""

    number: int
    frame: PanelFrame
    label: str
    recommended: bool = False


@dataclass(frozen=True)
class OverlayPresentation:
    """Immutable render state passed to native and fake backends."""

    mode: OverlayMode = OverlayMode.RADIUS
    candidates: tuple[OverlayDrawCandidate, ...] = ()
    prompt: str = ""
    # Local AppKit frame of the original analysis circle when a prompt panel
    # expands to include a trajectory candidate outside the current radius.
    radius_frame: Optional[PanelFrame] = None


def _clean_prompt(value: str) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
    return re.sub(r"\s+", " ", cleaned).strip()[:56]


def _validated_screen_frame(screen_frame: ScreenFrame) -> ScreenFrame:
    try:
        screen_x, screen_y, screen_width, screen_height = map(float, screen_frame)
    except (TypeError, ValueError) as exc:
        raise ValueError("screen_frame must contain four finite numbers") from exc
    if not all(
        math.isfinite(value)
        for value in (screen_x, screen_y, screen_width, screen_height)
    ):
        raise ValueError("screen_frame must contain four finite numbers")
    if screen_width <= 0.0 or screen_height <= 0.0:
        raise ValueError("screen dimensions must be positive")
    return screen_x, screen_y, screen_width, screen_height


def primary_overlay_frame(
    anchor: tuple[float, float],
    radius: float,
    screen_frame: ScreenFrame,
    padding: float = 12.0,
) -> Optional[PanelFrame]:
    """Map a primary-screen top-left anchor to an AppKit panel frame.

    ``anchor`` uses the same logical, top-left-origin coordinate system as
    PyAutoGUI and the screen assistant.  ``screen_frame`` uses AppKit global
    coordinates, whose Y axis starts at the bottom.  The returned panel frame
    is also in AppKit global logical points.  An anchor outside the primary
    display returns ``None`` so a caller can hide a potentially misleading
    overlay on an unsupported secondary display.
    """

    screen_x, screen_y, screen_width, screen_height = _validated_screen_frame(
        screen_frame
    )
    try:
        radius_value = float(radius)
        padding_value = float(padding)
    except (TypeError, ValueError) as exc:
        raise ValueError("radius and padding must be finite numbers") from exc
    if not math.isfinite(radius_value) or radius_value <= 0.0:
        raise ValueError("radius must be positive and finite")
    if not math.isfinite(padding_value) or padding_value < 0.0:
        raise ValueError("padding must be non-negative and finite")

    try:
        anchor_x, anchor_y = map(float, anchor)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(anchor_x) or not math.isfinite(anchor_y):
        return None
    if not (0.0 <= anchor_x < screen_width and 0.0 <= anchor_y < screen_height):
        return None

    half_side = radius_value + padding_value
    side = half_side * 2.0
    # AppKit's global origin is bottom-left.  PyAutoGUI's primary-screen origin
    # is top-left, so the anchor's global AppKit Y is maxY - anchor_y.
    panel_x = screen_x + anchor_x - half_side
    panel_y = screen_y + screen_height - anchor_y - half_side
    return panel_x, panel_y, side, side


def candidate_panel_frame(
    candidate: OverlayCandidate,
    anchor: tuple[float, float],
    radius: float,
    screen_frame: ScreenFrame,
    padding: float = 12.0,
) -> Optional[PanelFrame]:
    """Convert a screen candidate to a clipped AppKit-local panel frame.

    Candidate rectangles and anchors use primary-screen top-left coordinates.
    The returned rectangle uses the panel's bottom-left AppKit coordinates.
    Targets with no visible intersection with the overlay panel return ``None``.
    """

    panel_frame = primary_overlay_frame(anchor, radius, screen_frame, padding)
    if panel_frame is None:
        return None
    return _candidate_frame_in_panel(candidate, panel_frame, screen_frame)


def _candidate_frame_in_panel(
    candidate: OverlayCandidate,
    panel_frame: PanelFrame,
    screen_frame: ScreenFrame,
) -> Optional[PanelFrame]:
    screen_x, screen_y, _, screen_height = _validated_screen_frame(screen_frame)
    panel_x, panel_y, panel_width, panel_height = panel_frame
    left, top, width, height = candidate.bbox_screen

    global_left = screen_x + left
    global_bottom = screen_y + screen_height - (top + height)
    local_left = global_left - panel_x
    local_bottom = global_bottom - panel_y
    local_right = local_left + width
    local_top = local_bottom + height

    clipped_left = max(0.0, local_left)
    clipped_bottom = max(0.0, local_bottom)
    clipped_right = min(panel_width, local_right)
    clipped_top = min(panel_height, local_top)
    if clipped_right <= clipped_left or clipped_top <= clipped_bottom:
        return None
    return (
        clipped_left,
        clipped_bottom,
        clipped_right - clipped_left,
        clipped_top - clipped_bottom,
    )


def prompt_overlay_frame(
    candidates: Sequence[OverlayCandidate],
    anchor: tuple[float, float],
    radius: float,
    screen_frame: ScreenFrame,
    padding: float = 12.0,
) -> Optional[PanelFrame]:
    """Union the analysis circle and visible candidate boxes in one panel."""

    base = primary_overlay_frame(anchor, radius, screen_frame, padding)
    if base is None:
        return None
    screen_x, screen_y, screen_width, screen_height = _validated_screen_frame(
        screen_frame
    )
    left = base[0]
    bottom = base[1]
    right = base[0] + base[2]
    top = base[1] + base[3]
    margin = min(10.0, max(4.0, float(padding)))
    for candidate in tuple(candidates):
        if not isinstance(candidate, OverlayCandidate):
            raise ValueError("candidates must be OverlayCandidate values")
        box_left, box_top, box_width, box_height = candidate.bbox_screen
        global_left = max(screen_x, screen_x + box_left)
        global_right = min(
            screen_x + screen_width,
            screen_x + box_left + box_width,
        )
        global_bottom = max(
            screen_y,
            screen_y + screen_height - (box_top + box_height),
        )
        global_top = min(
            screen_y + screen_height,
            screen_y + screen_height - box_top,
        )
        if global_right <= global_left or global_top <= global_bottom:
            raise ValueError("candidate lies outside the primary screen")
        left = min(left, global_left - margin)
        bottom = min(bottom, global_bottom - margin)
        right = max(right, global_right + margin)
        top = max(top, global_top + margin)
    return left, bottom, right - left, top - bottom


def overlay_presentation(
    candidates: Sequence[OverlayCandidate],
    anchor: tuple[float, float],
    radius: float,
    screen_frame: ScreenFrame,
    *,
    padding: float = 12.0,
    confirmation: bool = False,
    prompt: str = "",
    panel_frame: Optional[PanelFrame] = None,
) -> OverlayPresentation:
    """Build bounded render state without touching AppKit.

    This pure boundary keeps candidate validation and coordinate conversion
    directly testable on hosts where AppKit is unavailable.  The first item is
    the recommended candidate; confirmation mode accepts exactly one item.
    """

    supplied = tuple(candidates)
    expected_count = 1 if confirmation else len(supplied)
    if confirmation:
        if len(supplied) != 1:
            raise ValueError("confirmation overlay requires exactly one candidate")
    elif not 1 <= len(supplied) <= 3:
        raise ValueError("candidate overlay requires between one and three candidates")
    expected_numbers = tuple(range(1, expected_count + 1))
    if any(not isinstance(candidate, OverlayCandidate) for candidate in supplied):
        raise ValueError("candidates must be OverlayCandidate values")
    actual_numbers = tuple(candidate.number for candidate in supplied)
    if actual_numbers != expected_numbers:
        raise ValueError("candidate numbers must be ordered consecutively from 1")

    resolved_panel = panel_frame
    if resolved_panel is None:
        resolved_panel = primary_overlay_frame(
            anchor, radius, screen_frame, padding
        )
    if resolved_panel is None:
        raise ValueError("anchor lies outside the primary screen")

    draw_candidates: list[OverlayDrawCandidate] = []
    for index, candidate in enumerate(supplied):
        frame = _candidate_frame_in_panel(
            candidate, resolved_panel, screen_frame
        )
        if frame is None:
            continue
        draw_candidates.append(
            OverlayDrawCandidate(
                candidate.number,
                frame,
                candidate.label,
                recommended=bool(index == 0 and not confirmation),
            )
        )
    if len(draw_candidates) != len(supplied):
        raise ValueError("candidate lies outside the overlay panel")
    mode = OverlayMode.CONFIRMATION if confirmation else OverlayMode.CANDIDATES
    default_prompt = "확인 · 취소" if confirmation else "번호 선택 · 1 / 2 / 3"
    return OverlayPresentation(
        mode,
        tuple(draw_candidates),
        _clean_prompt(prompt) or default_prompt,
    )


def _primary_screen_frame() -> Optional[ScreenFrame]:
    if not APPKIT_AVAILABLE:
        return None
    try:
        # NSScreen.screens()[0] is the menu-bar/primary display.  mainScreen()
        # may follow another key window, which would diverge from PyAutoGUI's
        # primary-only coordinates.
        screens = NSScreen.screens() or []
        if not screens:
            return None
        frame = screens[0].frame()
        return (
            float(frame.origin.x),
            float(frame.origin.y),
            float(frame.size.width),
            float(frame.size.height),
        )
    except Exception:
        return None


if APPKIT_AVAILABLE:

    class _RadiusOverlayView(NSView):
        """Small transparent view; the window performs the actual hit bypass."""

        def initWithFrame_(self, frame: Any) -> Any:
            self = objc.super(_RadiusOverlayView, self).initWithFrame_(frame)
            if self is not None:
                self._overlay_padding = 12.0
                self._overlay_presentation = OverlayPresentation()
            return self

        def setOverlayPadding_(self, padding: float) -> None:
            self._overlay_padding = max(0.0, float(padding))
            self.setNeedsDisplay_(True)

        def isOpaque(self) -> bool:
            return False

        def acceptsFirstResponder(self) -> bool:
            return False

        def hitTest_(self, point: Any) -> None:
            return None

        @staticmethod
        def _text_attributes(size: float, color: Any, bold: bool = False) -> dict:
            font = (
                NSFont.boldSystemFontOfSize_(size)
                if bold
                else NSFont.systemFontOfSize_(size)
            )
            return {
                NSFontAttributeName: font,
                NSForegroundColorAttributeName: color,
            }

        @staticmethod
        def _fill_rounded_rect(frame: PanelFrame, color: Any, radius: float) -> None:
            path = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                NSMakeRect(*frame),
                radius,
                radius,
            )
            color.setFill()
            path.fill()

        def _draw_candidate(
            self,
            candidate: OverlayDrawCandidate,
            presentation: OverlayPresentation,
        ) -> None:
            bounds = self.bounds()
            view_width = float(bounds.size.width)
            view_height = float(bounds.size.height)
            x, y, width, height = candidate.frame
            confirmation = presentation.mode == OverlayMode.CONFIRMATION
            if confirmation:
                stroke = NSColor.colorWithSRGBRed_green_blue_alpha_(
                    1.00, 0.45, 0.30, 0.96
                )
                fill = NSColor.colorWithSRGBRed_green_blue_alpha_(
                    0.98, 0.28, 0.20, 0.10
                )
            elif candidate.recommended:
                stroke = NSColor.colorWithSRGBRed_green_blue_alpha_(
                    0.16, 0.84, 1.00, 0.98
                )
                fill = NSColor.colorWithSRGBRed_green_blue_alpha_(
                    0.08, 0.70, 0.95, 0.09
                )
            else:
                stroke = NSColor.colorWithSRGBRed_green_blue_alpha_(
                    0.67, 0.55, 1.00, 0.94
                )
                fill = NSColor.colorWithSRGBRed_green_blue_alpha_(
                    0.51, 0.36, 0.98, 0.07
                )

            box = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                NSMakeRect(x, y, width, height),
                min(8.0, width * 0.18, height * 0.18),
                min(8.0, width * 0.18, height * 0.18),
            )
            fill.setFill()
            box.fill()
            box.setLineWidth_(3.0 if candidate.recommended or confirmation else 1.8)
            stroke.setStroke()
            box.stroke()

            badge_size = 24.0
            badge_x = min(max(2.0, x - 7.0), max(2.0, view_width - badge_size - 2.0))
            badge_y = min(
                max(2.0, y + height - badge_size * 0.55),
                max(2.0, view_height - badge_size - 2.0),
            )
            badge = NSBezierPath.bezierPathWithOvalInRect_(
                NSMakeRect(badge_x, badge_y, badge_size, badge_size)
            )
            NSColor.colorWithSRGBRed_green_blue_alpha_(0.04, 0.07, 0.12, 0.96).setFill()
            badge.fill()
            badge.setLineWidth_(1.6)
            stroke.setStroke()
            badge.stroke()
            badge_text = "!" if confirmation else str(candidate.number)
            badge_attrs = self._text_attributes(
                14.0,
                NSColor.colorWithSRGBRed_green_blue_alpha_(0.96, 0.99, 1.0, 1.0),
                bold=True,
            )
            badge_value = NSString.stringWithString_(badge_text)
            badge_text_size = badge_value.sizeWithAttributes_(badge_attrs)
            badge_value.drawAtPoint_withAttributes_(
                NSMakePoint(
                    badge_x + (badge_size - float(badge_text_size.width)) * 0.5,
                    badge_y + (badge_size - float(badge_text_size.height)) * 0.5,
                ),
                badge_attrs,
            )

            prefix = "확인 · " if confirmation else "추천 · " if candidate.recommended else ""
            label = f"{prefix}{candidate.label}"
            label_attrs = self._text_attributes(
                12.0,
                NSColor.colorWithSRGBRed_green_blue_alpha_(0.95, 0.98, 1.0, 1.0),
                bold=candidate.recommended or confirmation,
            )
            label_value = NSString.stringWithString_(label)
            label_size = label_value.sizeWithAttributes_(label_attrs)
            label_width = min(float(label_size.width) + 16.0, max(40.0, view_width - 8.0))
            label_height = float(label_size.height) + 8.0
            label_x = min(
                max(4.0, badge_x + badge_size + 5.0),
                max(4.0, view_width - label_width - 4.0),
            )
            label_y = min(
                max(4.0, badge_y + (badge_size - label_height) * 0.5),
                max(4.0, view_height - label_height - 4.0),
            )
            self._fill_rounded_rect(
                (label_x, label_y, label_width, label_height),
                NSColor.colorWithSRGBRed_green_blue_alpha_(0.03, 0.06, 0.11, 0.91),
                7.0,
            )
            label_value.drawInRect_withAttributes_(
                NSMakeRect(
                    label_x + 8.0,
                    label_y + 4.0,
                    max(1.0, label_width - 16.0),
                    max(1.0, label_height - 8.0),
                ),
                label_attrs,
            )

        def _draw_prompt(self, presentation: OverlayPresentation) -> None:
            if not presentation.prompt:
                return
            bounds = self.bounds()
            view_width = float(bounds.size.width)
            view_height = float(bounds.size.height)
            confirmation = presentation.mode == OverlayMode.CONFIRMATION
            attributes = self._text_attributes(
                12.5,
                NSColor.colorWithSRGBRed_green_blue_alpha_(0.97, 0.99, 1.0, 1.0),
                bold=True,
            )
            value = NSString.stringWithString_(presentation.prompt)
            size = value.sizeWithAttributes_(attributes)
            width = min(float(size.width) + 22.0, max(48.0, view_width - 12.0))
            height = float(size.height) + 10.0
            x = max(6.0, (view_width - width) * 0.5)
            y = max(6.0, view_height - height - 7.0)
            background = (
                NSColor.colorWithSRGBRed_green_blue_alpha_(0.30, 0.07, 0.06, 0.94)
                if confirmation
                else NSColor.colorWithSRGBRed_green_blue_alpha_(0.03, 0.08, 0.14, 0.94)
            )
            self._fill_rounded_rect((x, y, width, height), background, 9.0)
            value.drawInRect_withAttributes_(
                NSMakeRect(
                    x + 11.0,
                    y + 5.0,
                    max(1.0, width - 22.0),
                    max(1.0, height - 10.0),
                ),
                attributes,
            )

        def drawRect_(self, dirty_rect: Any) -> None:
            bounds = self.bounds()
            padding = float(getattr(self, "_overlay_padding", 12.0))
            presentation = getattr(
                self,
                "_overlay_presentation",
                OverlayPresentation(),
            )
            circle_bounds = bounds
            if presentation.radius_frame is not None:
                circle_bounds = NSMakeRect(*presentation.radius_frame)
            circle_rect = NSInsetRect(circle_bounds, padding, padding)

            circle = NSBezierPath.bezierPathWithOvalInRect_(circle_rect)
            NSColor.colorWithSRGBRed_green_blue_alpha_(
                0.10,
                0.68,
                0.98,
                0.025 if presentation.mode != OverlayMode.RADIUS else 0.04,
            ).setFill()
            circle.fill()
            circle.setLineWidth_(1.4)
            NSColor.colorWithSRGBRed_green_blue_alpha_(
                0.18, 0.76, 1.00, 0.32
            ).setStroke()
            circle.stroke()

            radius = max(0.0, float(circle_rect.size.width) * 0.5)
            inner_inset = min(3.0, radius * 0.10)
            inner = NSBezierPath.bezierPathWithOvalInRect_(
                NSInsetRect(circle_rect, inner_inset, inner_inset)
            )
            inner.setLineWidth_(0.7)
            NSColor.colorWithSRGBRed_green_blue_alpha_(
                0.65, 0.91, 1.00, 0.13
            ).setStroke()
            inner.stroke()

            if presentation.mode != OverlayMode.RADIUS:
                for candidate in presentation.candidates:
                    self._draw_candidate(candidate, presentation)
                self._draw_prompt(presentation)


class _NativeOverlayBackend:
    """Thin AppKit adapter kept behind an injectable, GUI-free interface."""

    def __init__(self, side: float, padding: float) -> None:
        if not APPKIT_AVAILABLE:  # pragma: no cover - guarded by the factory.
            raise RuntimeError("AppKit unavailable")
        # OpenCV usually creates the shared application first, but the overlay
        # must also work when constructed before the preview window.
        NSApplication.sharedApplication()
        initial_frame = NSMakeRect(0.0, 0.0, side, side)
        style_mask = (
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
        )
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            initial_frame,
            style_mask,
            NSBackingStoreBuffered,
            False,
        )
        if panel is None:
            raise RuntimeError("NSPanel creation failed")

        view = _RadiusOverlayView.alloc().initWithFrame_(initial_frame)
        if view is None:
            panel.close()
            raise RuntimeError("overlay view creation failed")
        view.setOverlayPadding_(padding)
        view.setAutoresizingMask_(NSViewWidthSizable | NSViewHeightSizable)

        panel.setContentView_(view)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(False)
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        try:
            overlay_level = int(
                CGWindowLevelForKey(kCGOverlayWindowLevelKey)
            )
        except Exception:
            overlay_level = NSFloatingWindowLevel
        # ``OnScreenBelowWindow`` capture excludes this panel. Keep it above
        # normal modal panels and popup menus so those targets remain below it
        # and therefore stay present in the captured image.
        panel.setLevel_(overlay_level)
        panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        panel.setSharingType_(NSWindowSharingNone)
        panel.setReleasedWhenClosed_(False)
        if hasattr(panel, "setMovable_"):
            panel.setMovable_(False)
        if hasattr(panel, "setExcludedFromWindowsMenu_"):
            panel.setExcludedFromWindowsMenu_(True)
        if hasattr(panel, "setAccessibilityElement_"):
            panel.setAccessibilityElement_(False)
        if hasattr(view, "setAccessibilityElement_"):
            view.setAccessibilityElement_(False)

        self._panel = panel
        self._view = view

    @property
    def window_number(self) -> Optional[int]:
        number = int(self._panel.windowNumber())
        return number if number > 0 else None

    def set_frame(self, frame: PanelFrame) -> None:
        self._panel.setFrame_display_(NSMakeRect(*frame), False)

    def set_presentation(self, presentation: OverlayPresentation) -> None:
        # AppKit access remains on the caller/main thread.  Keeping every mode
        # in this same panel preserves its cached window number for capture
        # exclusion and prevents a second overlay from stealing focus.
        self._view._overlay_presentation = presentation
        self._view.setNeedsDisplay_(True)

    def show(self) -> None:
        # This displays the nonactivating panel without making it key.
        self._panel.orderFrontRegardless()

    def hide(self) -> None:
        self._panel.orderOut_(None)

    def close(self) -> None:
        self._panel.close()


def _native_backend_factory(side: float, padding: float) -> _NativeOverlayBackend:
    return _NativeOverlayBackend(side, padding)


class ScreenRadiusOverlay:
    """Lifecycle wrapper for a primary-screen circular analysis indicator.

    The caller owns update cadence and anchor freezing.  ``update`` only moves
    the panel to the supplied point; it never reads the mouse itself.
    """

    def __init__(
        self,
        radius: float,
        *,
        screen_frame: Optional[ScreenFrame] = None,
        padding: float = 12.0,
        backend_factory: Optional[Callable[[float, float], Any]] = None,
    ) -> None:
        self._backend: Optional[Any] = None
        self._window_number: Optional[int] = None
        self._visible = False
        self._closed = False
        self._error: Optional[str] = None
        self._presentation = OverlayPresentation()

        try:
            self.radius = float(radius)
            self.padding = float(padding)
            if not math.isfinite(self.radius) or self.radius <= 0.0:
                raise ValueError("radius must be positive and finite")
            if not math.isfinite(self.padding) or self.padding < 0.0:
                raise ValueError("padding must be non-negative and finite")
            resolved_screen = (
                screen_frame if screen_frame is not None else _primary_screen_frame()
            )
            if resolved_screen is None:
                detail = (
                    str(APPKIT_IMPORT_ERROR)
                    if APPKIT_IMPORT_ERROR is not None
                    else "primary screen unavailable"
                )
                raise RuntimeError(f"AppKit overlay unavailable: {detail}")
            self.screen_frame = _validated_screen_frame(resolved_screen)

            if backend_factory is None:
                if not APPKIT_AVAILABLE:
                    raise RuntimeError("AppKit overlay unavailable")
                backend_factory = _native_backend_factory
            side = 2.0 * (self.radius + self.padding)
            self._backend = backend_factory(side, self.padding)
            if self._backend is None:
                raise RuntimeError("overlay backend creation failed")
            self._cache_window_number()
        except Exception as exc:
            self._error = str(exc)
            backend, self._backend = self._backend, None
            if backend is not None:
                try:
                    backend.close()
                except Exception:
                    pass

    @property
    def available(self) -> bool:
        return self._backend is not None and not self._closed

    @property
    def visible(self) -> bool:
        return self.available and self._visible

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def window_number(self) -> Optional[int]:
        return self._window_number if self.available else None

    @property
    def presentation(self) -> OverlayPresentation:
        """Current immutable mode; useful to a coordinator and fake backend."""
        return self._presentation

    def _cache_window_number(self) -> None:
        """Read NSWindow state only on the caller/main thread, then cache it."""
        if self._backend is None:
            self._window_number = None
            return
        try:
            number = self._backend.window_number
            value = int(number or 0)
            self._window_number = value if value > 0 else None
        except Exception as exc:
            self._error = str(exc)
            self._window_number = None

    def _show_presentation(
        self,
        anchor: tuple[float, float],
        presentation: OverlayPresentation,
        *,
        panel_frame: Optional[PanelFrame] = None,
    ) -> bool:
        if not self.available:
            return False
        frame = panel_frame or primary_overlay_frame(
            anchor, self.radius, self.screen_frame, self.padding
        )
        if frame is None:
            self.hide()
            return False
        try:
            self._backend.set_frame(frame)
            set_presentation = getattr(self._backend, "set_presentation", None)
            if callable(set_presentation):
                set_presentation(presentation)
            if not self._visible:
                self._backend.show()
            if self._window_number is None:
                self._cache_window_number()
            self._presentation = presentation
            self._visible = True
            return True
        except Exception as exc:
            self._error = str(exc)
            self.close()
            return False

    def update(self, anchor: tuple[float, float]) -> bool:
        """Move/show the original radius-only mode at ``anchor``."""
        return self._show_presentation(anchor, OverlayPresentation())

    def show_candidates(
        self,
        anchor: tuple[float, float],
        candidates: Sequence[OverlayCandidate],
        *,
        prompt: str = "",
    ) -> bool:
        """Show one to three numbered candidates without starting a timer."""
        try:
            panel_frame = prompt_overlay_frame(
                candidates,
                anchor,
                self.radius,
                self.screen_frame,
                self.padding,
            )
            if panel_frame is None:
                raise ValueError("anchor lies outside the primary screen")
            presentation = overlay_presentation(
                candidates,
                anchor,
                self.radius,
                self.screen_frame,
                padding=self.padding,
                prompt=prompt,
                panel_frame=panel_frame,
            )
            base_frame = primary_overlay_frame(
                anchor, self.radius, self.screen_frame, self.padding
            )
            assert base_frame is not None
            presentation = replace(
                presentation,
                radius_frame=(
                    base_frame[0] - panel_frame[0],
                    base_frame[1] - panel_frame[1],
                    base_frame[2],
                    base_frame[3],
                ),
            )
        except (TypeError, ValueError) as exc:
            self._error = str(exc)
            self.hide()
            return False
        return self._show_presentation(
            anchor, presentation, panel_frame=panel_frame
        )

    def show_confirmation(
        self,
        anchor: tuple[float, float],
        candidate: OverlayCandidate,
        *,
        prompt: str = "",
    ) -> bool:
        """Highlight one bound target with a confirmation prompt."""
        try:
            panel_frame = prompt_overlay_frame(
                (candidate,),
                anchor,
                self.radius,
                self.screen_frame,
                self.padding,
            )
            if panel_frame is None:
                raise ValueError("anchor lies outside the primary screen")
            presentation = overlay_presentation(
                (candidate,),
                anchor,
                self.radius,
                self.screen_frame,
                padding=self.padding,
                confirmation=True,
                prompt=prompt,
                panel_frame=panel_frame,
            )
            base_frame = primary_overlay_frame(
                anchor, self.radius, self.screen_frame, self.padding
            )
            assert base_frame is not None
            presentation = replace(
                presentation,
                radius_frame=(
                    base_frame[0] - panel_frame[0],
                    base_frame[1] - panel_frame[1],
                    base_frame[2],
                    base_frame[3],
                ),
            )
        except (TypeError, ValueError) as exc:
            self._error = str(exc)
            self.hide()
            return False
        return self._show_presentation(
            anchor, presentation, panel_frame=panel_frame
        )

    def clear_prompt(self) -> bool:
        """Return the visible panel to radius mode; the caller owns TTL policy."""
        if not self.available:
            return False
        presentation = OverlayPresentation()
        try:
            set_presentation = getattr(self._backend, "set_presentation", None)
            if callable(set_presentation):
                set_presentation(presentation)
            self._presentation = presentation
            return True
        except Exception as exc:
            self._error = str(exc)
            self.close()
            return False

    def hide(self) -> None:
        if not self.available or not self._visible:
            return
        try:
            self._backend.hide()
        except Exception as exc:
            self._error = str(exc)
        finally:
            self._visible = False

    def close(self) -> None:
        if self._closed:
            return
        backend = self._backend
        if backend is not None and self._visible:
            try:
                backend.hide()
            except Exception as exc:
                self._error = str(exc)
        self._visible = False
        self._closed = True
        self._backend = None
        self._window_number = None
        if backend is not None:
            try:
                backend.close()
            except Exception as exc:
                self._error = str(exc)


@dataclass(frozen=True)
class StatusOverlayPresentation:
    """Short public status shown in the fixed top-right card."""

    title: str
    detail: str = ""
    accent_rgb: tuple[int, int, int] = (72, 220, 145)

    def __post_init__(self) -> None:
        title = _clean_status_text(self.title, 28)
        detail = _clean_status_text(self.detail, 72)
        if not title:
            raise ValueError("status title must not be empty")
        try:
            red, green, blue = self.accent_rgb
        except (TypeError, ValueError) as exc:
            raise ValueError("accent_rgb must contain three integers") from exc
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= 255
            for value in (red, green, blue)
        ):
            raise ValueError("accent_rgb values must be integers from 0 to 255")
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "detail", detail)
        object.__setattr__(self, "accent_rgb", (red, green, blue))


def _clean_status_text(value: str, limit: int) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
    return re.sub(r"\s+", " ", cleaned).strip()[:limit]


def top_right_status_frame(
    screen_frame: ScreenFrame,
    panel_size: tuple[float, float] = (300.0, 76.0),
    *,
    margin: float = 16.0,
) -> PanelFrame:
    """Place a logical-point panel inside the visible primary screen."""
    screen_x, screen_y, screen_width, screen_height = _validated_screen_frame(
        screen_frame
    )
    try:
        width, height = map(float, panel_size)
        inset = float(margin)
    except (TypeError, ValueError) as exc:
        raise ValueError("status overlay geometry must be finite") from exc
    if (
        not all(math.isfinite(value) for value in (width, height, inset))
        or width <= 0.0
        or height <= 0.0
        or inset < 0.0
    ):
        raise ValueError("status overlay geometry must be positive and finite")
    fitted_width = min(width, max(1.0, screen_width - inset * 2.0))
    fitted_height = min(height, max(1.0, screen_height - inset * 2.0))
    return (
        screen_x + screen_width - inset - fitted_width,
        screen_y + screen_height - inset - fitted_height,
        fitted_width,
        fitted_height,
    )


def _primary_visible_screen_frame() -> Optional[ScreenFrame]:
    if not APPKIT_AVAILABLE:
        return None
    try:
        screens = NSScreen.screens() or []
        if not screens:
            return None
        frame = screens[0].visibleFrame()
        return (
            float(frame.origin.x),
            float(frame.origin.y),
            float(frame.size.width),
            float(frame.size.height),
        )
    except Exception:
        return None


if APPKIT_AVAILABLE:

    class _StatusOverlayView(NSView):
        def initWithFrame_(self, frame: Any) -> Any:
            self = objc.super(_StatusOverlayView, self).initWithFrame_(frame)
            if self is not None:
                self._status_presentation = StatusOverlayPresentation(
                    "마우스 제어"
                )
            return self

        def isOpaque(self) -> bool:
            return False

        def acceptsFirstResponder(self) -> bool:
            return False

        def hitTest_(self, point: Any) -> None:
            return None

        def drawRect_(self, dirty_rect: Any) -> None:
            presentation = self._status_presentation
            bounds = self.bounds()
            width = float(bounds.size.width)
            height = float(bounds.size.height)
            card = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                NSInsetRect(bounds, 1.0, 1.0),
                14.0,
                14.0,
            )
            NSColor.colorWithSRGBRed_green_blue_alpha_(
                0.025, 0.045, 0.075, 0.91
            ).setFill()
            card.fill()
            red, green, blue = (
                value / 255.0 for value in presentation.accent_rgb
            )
            accent = NSColor.colorWithSRGBRed_green_blue_alpha_(
                red, green, blue, 0.98
            )
            card.setLineWidth_(1.2)
            accent.colorWithAlphaComponent_(0.66).setStroke()
            card.stroke()
            stripe = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                NSMakeRect(8.0, 10.0, 5.0, max(1.0, height - 20.0)),
                2.5,
                2.5,
            )
            accent.setFill()
            stripe.fill()

            title_attributes = {
                NSFontAttributeName: NSFont.boldSystemFontOfSize_(17.0),
                NSForegroundColorAttributeName: NSColor.colorWithSRGBRed_green_blue_alpha_(
                    0.97, 0.985, 1.0, 1.0
                ),
            }
            detail_attributes = {
                NSFontAttributeName: NSFont.systemFontOfSize_(12.0),
                NSForegroundColorAttributeName: NSColor.colorWithSRGBRed_green_blue_alpha_(
                    0.73, 0.79, 0.87, 1.0
                ),
            }
            title = NSString.stringWithString_(presentation.title)
            title.drawInRect_withAttributes_(
                NSMakeRect(25.0, height - 36.0, max(1.0, width - 38.0), 23.0),
                title_attributes,
            )
            if presentation.detail:
                detail = NSString.stringWithString_(presentation.detail)
                detail.drawInRect_withAttributes_(
                    NSMakeRect(25.0, 12.0, max(1.0, width - 38.0), 19.0),
                    detail_attributes,
                )


    class _NativeStatusOverlayBackend:
        def __init__(self, frame: PanelFrame) -> None:
            NSApplication.sharedApplication()
            rect = NSMakeRect(*frame)
            style_mask = (
                NSWindowStyleMaskBorderless
                | NSWindowStyleMaskNonactivatingPanel
            )
            panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                rect,
                style_mask,
                NSBackingStoreBuffered,
                False,
            )
            if panel is None:
                raise RuntimeError("status panel creation failed")
            view = _StatusOverlayView.alloc().initWithFrame_(
                NSMakeRect(0.0, 0.0, frame[2], frame[3])
            )
            if view is None:
                panel.close()
                raise RuntimeError("status view creation failed")
            view.setAutoresizingMask_(NSViewWidthSizable | NSViewHeightSizable)
            panel.setContentView_(view)
            panel.setOpaque_(False)
            panel.setBackgroundColor_(NSColor.clearColor())
            panel.setHasShadow_(True)
            panel.setIgnoresMouseEvents_(True)
            panel.setHidesOnDeactivate_(False)
            try:
                level = int(CGWindowLevelForKey(kCGOverlayWindowLevelKey))
            except Exception:
                level = NSFloatingWindowLevel
            panel.setLevel_(level)
            panel.setCollectionBehavior_(
                NSWindowCollectionBehaviorCanJoinAllSpaces
                | NSWindowCollectionBehaviorStationary
                | NSWindowCollectionBehaviorFullScreenAuxiliary
            )
            panel.setSharingType_(NSWindowSharingNone)
            panel.setReleasedWhenClosed_(False)
            if hasattr(panel, "setMovable_"):
                panel.setMovable_(False)
            if hasattr(panel, "setExcludedFromWindowsMenu_"):
                panel.setExcludedFromWindowsMenu_(True)
            if hasattr(panel, "setAccessibilityElement_"):
                panel.setAccessibilityElement_(False)
            if hasattr(view, "setAccessibilityElement_"):
                view.setAccessibilityElement_(False)
            self._panel = panel
            self._view = view

        @property
        def window_number(self) -> Optional[int]:
            number = int(self._panel.windowNumber())
            return number if number > 0 else None

        def set_frame(self, frame: PanelFrame) -> None:
            self._panel.setFrame_display_(NSMakeRect(*frame), False)

        def set_presentation(
            self, presentation: StatusOverlayPresentation
        ) -> None:
            self._view._status_presentation = presentation
            self._view.setNeedsDisplay_(True)

        def show(self) -> None:
            self._panel.orderFrontRegardless()

        def close(self) -> None:
            self._panel.close()


def _native_status_backend_factory(frame: PanelFrame) -> Any:
    if not APPKIT_AVAILABLE:
        raise RuntimeError("AppKit status overlay unavailable")
    return _NativeStatusOverlayBackend(frame)


class TopRightStatusOverlay:
    """Always-front, nonactivating and click-through status card."""

    def __init__(
        self,
        *,
        screen_frame: Optional[ScreenFrame] = None,
        panel_size: tuple[float, float] = (300.0, 76.0),
        margin: float = 16.0,
        backend_factory: Optional[Callable[[PanelFrame], Any]] = None,
    ) -> None:
        self._backend: Optional[Any] = None
        self._window_number: Optional[int] = None
        self._visible = False
        self._closed = False
        self._error: Optional[str] = None
        self._presentation: Optional[StatusOverlayPresentation] = None
        self._frame: Optional[PanelFrame] = None
        self._fixed_screen_frame = screen_frame
        self.panel_size = panel_size
        self.margin = margin
        try:
            resolved = (
                screen_frame
                if screen_frame is not None
                else _primary_visible_screen_frame()
            )
            if resolved is None:
                detail = (
                    str(APPKIT_IMPORT_ERROR)
                    if APPKIT_IMPORT_ERROR is not None
                    else "primary visible screen unavailable"
                )
                raise RuntimeError(f"AppKit status overlay unavailable: {detail}")
            frame = top_right_status_frame(
                resolved, panel_size, margin=margin
            )
            factory = backend_factory or _native_status_backend_factory
            self._backend = factory(frame)
            if self._backend is None:
                raise RuntimeError("status overlay backend creation failed")
            self._frame = frame
            self._cache_window_number()
        except Exception as exc:
            self._error = str(exc)
            backend, self._backend = self._backend, None
            if backend is not None:
                try:
                    backend.close()
                except Exception:
                    pass

    @property
    def available(self) -> bool:
        return self._backend is not None and not self._closed

    @property
    def visible(self) -> bool:
        return self.available and self._visible

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def window_number(self) -> Optional[int]:
        return self._window_number if self.available else None

    @property
    def presentation(self) -> Optional[StatusOverlayPresentation]:
        return self._presentation

    def _cache_window_number(self) -> None:
        try:
            value = int(getattr(self._backend, "window_number", 0) or 0)
            self._window_number = value if value > 0 else None
        except Exception as exc:
            self._error = str(exc)
            self._window_number = None

    def update(self, presentation: StatusOverlayPresentation) -> bool:
        if not self.available:
            return False
        if not isinstance(presentation, StatusOverlayPresentation):
            raise TypeError("presentation must be StatusOverlayPresentation")
        try:
            resolved = (
                self._fixed_screen_frame
                if self._fixed_screen_frame is not None
                else _primary_visible_screen_frame()
            )
            if resolved is None:
                raise RuntimeError("primary visible screen unavailable")
            frame = top_right_status_frame(
                resolved, self.panel_size, margin=self.margin
            )
            if frame != self._frame:
                self._backend.set_frame(frame)
                self._frame = frame
            if presentation != self._presentation:
                self._backend.set_presentation(presentation)
                self._presentation = presentation
            if not self._visible:
                self._backend.show()
                self._visible = True
            if self._window_number is None:
                self._cache_window_number()
            return True
        except Exception as exc:
            self._error = str(exc)
            self.close()
            return False

    def close(self) -> None:
        if self._closed:
            return
        backend, self._backend = self._backend, None
        self._visible = False
        self._closed = True
        self._window_number = None
        if backend is not None:
            try:
                backend.close()
            except Exception as exc:
                self._error = str(exc)
