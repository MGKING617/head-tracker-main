#!/usr/bin/env python3
"""Read-only capture check with an optional reversible pointer-move check."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from head_mouse import (  # noqa: E402
    PyAutoGuiMouse,
    SafetyStopEvent,
    quartz_primary_screen_rgb,
)
from macos_computer import MacOSComputer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "실제 주 화면 PNG·좌표 메타데이터를 확인합니다. "
            "--move는 커서를 12px 이동한 뒤 원위치합니다."
        )
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="실제 입력 합성 확인(작은 이동 후 원위치)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stop_event = SafetyStopEvent()
    mouse = PyAutoGuiMouse(stop_event)
    computer = MacOSComputer(
        mouse=mouse,
        screenshot_fn=quartz_primary_screen_rgb,
        type_text_fn=lambda *_args: True,
        key_down_fn=mouse.key_down,
        key_up_fn=mouse.key_up,
        key_press_fn=mouse.press_key,
    )
    frame = computer.capture()
    metadata = frame.metadata
    print(
        "CAPTURE_OK",
        metadata.image_pixel_width,
        metadata.image_pixel_height,
        frame.sha256[:16],
    )
    print(
        "DISPLAY",
        metadata.captured_display_id,
        metadata.captured_display_origin,
        metadata.captured_display_width_in_points,
        metadata.captured_display_height_in_points,
    )
    print("SCALE", metadata.scale_x, metadata.scale_y)
    if not args.move:
        return 0

    original = mouse.position()
    if mouse._is_fail_safe_point(original):
        print("MOVE_SKIPPED 커서가 PyAutoGUI 모서리에 있음", file=sys.stderr)
        return 2

    left, top = metadata.captured_display_origin
    right = left + metadata.captured_display_width_in_points
    bottom = top + metadata.captured_display_height_in_points
    target_x = original[0] + (12 if original[0] + 28 < right else -12)
    target_y = original[1]
    target_x = min(max(target_x, left + 16), right - 16)
    target_y = min(max(target_y, top + 16), bottom - 16)
    pixel_x = (target_x - left) / metadata.scale_x
    pixel_y = (target_y - top) / metadata.scale_y

    moved = None
    restored = False
    try:
        result = computer.execute_action(
            {"type": "move", "x": pixel_x, "y": pixel_y}
        )
        moved = mouse.position()
        if not result.executed:
            raise RuntimeError("move action did not execute")
    finally:
        restored = mouse.move_to(*original)
        computer.release_all()
    print("MOVE_OK", original, moved)
    print("RESTORE_OK", bool(restored), mouse.position())
    return 0 if restored else 1


if __name__ == "__main__":
    raise SystemExit(main())
