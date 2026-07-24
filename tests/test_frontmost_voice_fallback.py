import time
import unittest
from unittest import mock

import numpy as np

import screen_assistant as sa


CURSOR_IDENTITY = (22, 7)
FRONT_IDENTITY = (99, 9)
CURSOR_ANCHOR = (40.0, 50.0)
FRONT_ANCHOR = (400.0, 250.0)


def poll_worker(worker, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = worker.poll()
        if result is not None:
            return result
        time.sleep(0.005)
    raise AssertionError("screen assistant worker did not finish")


def make_capture(
    request_id,
    anchor,
    identity,
    *,
    scope=sa.CAPTURE_SCOPE_CURSOR_CIRCLE,
    safety_anchor=None,
):
    return sa.CircularCapture(
        request_id=request_id,
        captured_at=time.monotonic(),
        anchor=anchor,
        radius=900.0 if scope == sa.CAPTURE_SCOPE_PRIMARY_SCREEN else 160.0,
        logical_origin=(0.0, 0.0),
        logical_size=(800.0, 600.0),
        image_rgb=np.full((120, 160, 3), 180, dtype=np.uint8),
        window_identity=identity,
        frontmost_pid=FRONT_IDENTITY[0],
        scope=scope,
        safety_anchor=safety_anchor,
    )


class RecordingResolver:
    def __init__(self, results=()):
        self.calls = []
        self.results = list(results)

    def resolve(self, request):
        self.calls.append(request)
        if self.results:
            return self.results.pop(0)
        return None


class OneCandidateDetector:
    def detect(self, capture):
        center_px = (80.0, 60.0)
        return (
            sa.UiCandidate(
                "C01",
                (70, 50, 20, 20),
                center_px,
                capture.pixel_to_screen(*center_px),
                "vision",
            ),
        )


class StagedPlanner:
    def __init__(self):
        self.calls = []

    def plan(self, request, observation):
        self.calls.append((request, observation))
        if len(self.calls) == 1:
            return sa.ScreenActionPlan(
                request.request_id,
                "noop",
                "",
                0.0,
                "",
                "low",
            )
        return sa.ScreenActionPlan(
            request.request_id,
            "describe",
            "",
            0.99,
            "전면 창",
            "low",
        )


class FrontmostVisualCapture:
    def __init__(self):
        self.circle_calls = []
        self.full_calls = []

    def capture(self, request_id, anchor, radius):
        self.circle_calls.append((request_id, anchor, radius))
        return make_capture(request_id, anchor, CURSOR_IDENTITY)

    def capture_full_screen(self, request_id, anchor):
        self.full_calls.append((request_id, anchor))
        return make_capture(
            request_id,
            anchor,
            FRONT_IDENTITY,
            scope=sa.CAPTURE_SCOPE_PRIMARY_SCREEN,
        )


class FrontmostVoiceFallbackTests(unittest.TestCase):
    def test_cursor_miss_retries_resolver_with_frontmost_request(self):
        resolver = RecordingResolver()
        worker = sa.ScreenAssistantWorker(
            object(),
            intent_resolver=resolver,
            allow_visual_fallback=False,
        )
        try:
            submitted = worker.submit(
                "파란 버튼 눌러줘",
                CURSOR_ANCHOR,
                CURSOR_IDENTITY,
                ((1.0, 39.0, 49.0),),
                expected_frontmost_window_identity=FRONT_IDENTITY,
                frontmost_anchor=FRONT_ANCHOR,
            )
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertTrue(submitted.accepted)
        self.assertEqual(result.status, "noop")
        self.assertEqual(len(resolver.calls), 2)
        cursor_request, front_request = resolver.calls
        self.assertEqual(cursor_request.anchor, CURSOR_ANCHOR)
        self.assertEqual(
            cursor_request.expected_window_identity,
            CURSOR_IDENTITY,
        )
        self.assertEqual(front_request.anchor, FRONT_ANCHOR)
        self.assertEqual(
            front_request.expected_window_identity,
            FRONT_IDENTITY,
        )
        self.assertEqual(front_request.trajectory, ())
        self.assertEqual(front_request.safety_anchor, CURSOR_ANCHOR)

    def test_clear_cursor_result_does_not_retry_frontmost_resolver(self):
        ready = sa.ScreenAssistantResult(
            1,
            "ready",
            "커서 대상",
            time.monotonic(),
            command="파란 버튼 눌러줘",
        )
        resolver = RecordingResolver((ready,))
        worker = sa.ScreenAssistantWorker(
            object(),
            intent_resolver=resolver,
            allow_visual_fallback=False,
        )
        try:
            worker.submit(
                "파란 버튼 눌러줘",
                CURSOR_ANCHOR,
                CURSOR_IDENTITY,
                expected_frontmost_window_identity=FRONT_IDENTITY,
                frontmost_anchor=FRONT_ANCHOR,
            )
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(result.status, ready.status)
        self.assertEqual(result.message, ready.message)
        self.assertEqual(len(resolver.calls), 1)
        self.assertEqual(resolver.calls[0].anchor, CURSOR_ANCHOR)
        self.assertEqual(
            resolver.calls[0].expected_window_identity,
            CURSOR_IDENTITY,
        )

    def test_full_visual_uses_frontmost_binding_and_cursor_safety_anchor(self):
        resolver = RecordingResolver()
        capture = FrontmostVisualCapture()
        planner = StagedPlanner()
        worker = sa.ScreenAssistantWorker(
            planner,
            capture=capture,
            detector=OneCandidateDetector(),
            intent_resolver=resolver,
            allow_visual_fallback=True,
            relaxed_policy=True,
        )
        try:
            worker.submit(
                "파란 버튼 눌러줘",
                CURSOR_ANCHOR,
                CURSOR_IDENTITY,
                expected_frontmost_window_identity=FRONT_IDENTITY,
                frontmost_anchor=FRONT_ANCHOR,
            )
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(result.status, "described")
        self.assertEqual(len(resolver.calls), 2)
        self.assertEqual(capture.circle_calls[0][1], CURSOR_ANCHOR)
        self.assertEqual(capture.full_calls, [(1, FRONT_ANCHOR)])
        self.assertEqual(
            result.observation.capture.window_identity,
            FRONT_IDENTITY,
        )
        self.assertEqual(result.observation.capture.anchor, FRONT_ANCHOR)
        self.assertEqual(
            result.observation.capture.safety_anchor,
            CURSOR_ANCHOR,
        )

    def test_deictic_file_command_remains_cursor_bound(self):
        resolver = RecordingResolver()
        worker = sa.ScreenAssistantWorker(
            object(),
            intent_resolver=resolver,
            allow_visual_fallback=False,
        )
        try:
            worker.submit(
                "이 폴더 열어줘",
                CURSOR_ANCHOR,
                CURSOR_IDENTITY,
                expected_frontmost_window_identity=FRONT_IDENTITY,
                frontmost_anchor=FRONT_ANCHOR,
            )
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(result.status, "noop")
        self.assertEqual(len(resolver.calls), 1)
        self.assertEqual(resolver.calls[0].anchor, CURSOR_ANCHOR)
        self.assertEqual(
            resolver.calls[0].expected_window_identity,
            CURSOR_IDENTITY,
        )

    def test_frontmost_window_context_chooses_window_center_or_keeps_cursor(self):
        windows = (
            {
                sa.kCGWindowBounds: {
                    "X": 0.0,
                    "Y": 0.0,
                    "Width": 120.0,
                    "Height": 120.0,
                },
                sa.kCGWindowLayer: 0,
                sa.kCGWindowNumber: CURSOR_IDENTITY[1],
                sa.kCGWindowOwnerPID: CURSOR_IDENTITY[0],
            },
            {
                sa.kCGWindowBounds: {
                    "X": 200.0,
                    "Y": 100.0,
                    "Width": 400.0,
                    "Height": 300.0,
                },
                sa.kCGWindowLayer: 0,
                sa.kCGWindowNumber: FRONT_IDENTITY[1],
                sa.kCGWindowOwnerPID: FRONT_IDENTITY[0],
            },
        )

        def identity_at(point):
            x, y = point
            if 200.0 <= x < 600.0 and 100.0 <= y < 400.0:
                return FRONT_IDENTITY
            if 0.0 <= x < 120.0 and 0.0 <= y < 120.0:
                return CURSOR_IDENTITY
            return None

        background_context = sa.frontmost_window_context(
            FRONT_IDENTITY[0],
            CURSOR_ANCHOR,
            window_list_fn=lambda: windows,
            identity_fn=identity_at,
        )
        self.assertIsNotNone(background_context)
        self.assertEqual(background_context.identity, FRONT_IDENTITY)
        self.assertEqual(background_context.anchor, FRONT_ANCHOR)
        self.assertEqual(
            background_context.bounds,
            (200.0, 100.0, 400.0, 300.0),
        )

        cursor_in_front = (250.0, 150.0)
        foreground_context = sa.frontmost_window_context(
            FRONT_IDENTITY[0],
            cursor_in_front,
            window_list_fn=lambda: windows,
            identity_fn=identity_at,
        )
        self.assertIsNotNone(foreground_context)
        self.assertEqual(foreground_context.identity, FRONT_IDENTITY)
        self.assertEqual(foreground_context.anchor, cursor_in_front)

    def test_transient_front_process_falls_back_to_top_normal_window(self):
        transient_pid = 77
        windows = (
            {
                sa.kCGWindowBounds: {
                    "X": 450.0, "Y": 120.0, "Width": 260.0, "Height": 330.0,
                },
                sa.kCGWindowLayer: 8,
                sa.kCGWindowNumber: 70,
                sa.kCGWindowOwnerPID: transient_pid,
            },
            {
                sa.kCGWindowBounds: {
                    "X": 0.0, "Y": 20.0, "Width": 800.0, "Height": 580.0,
                },
                sa.kCGWindowLayer: 0,
                sa.kCGWindowNumber: FRONT_IDENTITY[1],
                sa.kCGWindowOwnerPID: FRONT_IDENTITY[0],
            },
        )

        context = sa.frontmost_window_context(
            transient_pid,
            CURSOR_ANCHOR,
            window_list_fn=lambda: windows,
            identity_fn=lambda point: FRONT_IDENTITY,
        )

        self.assertIsNotNone(context)
        self.assertEqual(context.identity, FRONT_IDENTITY)

    def test_bound_full_capture_accepts_frozen_controllable_front_window(self):
        provider = sa.PyAutoGuiCircularCapture(
            screenshot_fn=lambda: np.zeros((600, 800, 3), dtype=np.uint8),
            size_fn=lambda: (800, 600),
            permission_check=None,
            window_identity_fn=lambda point: FRONT_IDENTITY,
            frontmost_pid_fn=lambda: 77,
            ignored_owner_pids=(123,),
        )
        live_context = sa.WindowContext(
            FRONT_IDENTITY,
            FRONT_ANCHOR,
            (0.0, 0.0, 800.0, 600.0),
        )

        with mock.patch.object(
            sa,
            "frontmost_window_context",
            return_value=live_context,
        ):
            capture = provider.capture_full_screen_bound(
                1,
                FRONT_ANCHOR,
                FRONT_IDENTITY,
            )

        self.assertEqual(capture.window_identity, FRONT_IDENTITY)
        self.assertEqual(capture.frontmost_pid, FRONT_IDENTITY[0])


if __name__ == "__main__":
    unittest.main()
