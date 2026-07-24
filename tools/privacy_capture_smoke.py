#!/usr/bin/env python3
"""Real macOS smoke check for Head Mouse preview redaction."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from screen_assistant import quartz_primary_screen_rgb


def main() -> int:
    title = "Head Mouse Privacy Smoke"
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    frame[:, :] = (0, 255, 0)
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 320, 180)
        cv2.moveWindow(title, 80, 120)
        cv2.imshow(title, frame)
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            cv2.waitKey(10)
        captured = quartz_primary_screen_rgb(
            excluded_owner_pids=(os.getpid(),)
        )
        privacy_pixels = int(
            np.count_nonzero(
                np.all(captured == np.array((20, 24, 31)), axis=2)
            )
        )
        green_pixels = int(
            np.count_nonzero(
                np.all(captured == np.array((0, 255, 0)), axis=2)
            )
        )
        if privacy_pixels < 1000:
            print(
                "PRIVACY_CAPTURE_FAIL no stable preview mask",
                file=sys.stderr,
            )
            return 1
        if green_pixels > 100:
            print(
                "PRIVACY_CAPTURE_FAIL preview pixels visible",
                file=sys.stderr,
            )
            return 1
        print(
            "PRIVACY_CAPTURE_OK "
            f"{captured.shape[1]}x{captured.shape[0]} "
            f"mask_pixels={privacy_pixels}"
        )
        return 0
    finally:
        try:
            cv2.destroyWindow(title)
            cv2.waitKey(1)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
