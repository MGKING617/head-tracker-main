"""Regression tests for the trajectory/AX spec's final safety boundaries."""

from dataclasses import replace
import threading
import time
import unittest

import screen_assistant as sa
import screen_overlay as overlay
import trajectory_assistant as ta
from head_mouse import (
    ConsequentialShortcutConfirmation,
    SafetyStopEvent,
    execute_screen_assistant_result,
)


class FakeIdentity:
    def __init__(self, token: str) -> None:
        self.token = token
        self.performed: list[str] = []

    def same_element(self, other: object) -> bool:
        return isinstance(other, FakeIdentity) and other.token == self.token

    def perform_action(self, action: str) -> int:
        self.performed.append(action)
        return 0


def make_hit(
    token: str = "target",
    *,
    title: str = "저장",
    bounds: tuple[float, float, float, float] = (90, 90, 20, 20),
    role: str = "AXButton",
    actions: tuple[str, ...] = ("AXPress",),
) -> ta.AXElementSnapshot:
    identity = FakeIdentity(token)
    node = sa.AccessibilityNodeSemantics(
        roles=(role,),
        labels=(title,),
        states=(("AXEnabled", True),),
        identity_token=hash(token),
        element_identity=identity,
        actions=actions,
    )
    semantics = sa.AccessibilitySemantics(
        "ok",
        (role,),
        (title,),
        42,
        (node,),
        "com.example.spec-regression",
    )
    return ta.AXElementSnapshot(
        identity,
        42,
        role,
        title,
        tuple(map(float, bounds)),
        actions,
        True,
        semantics,
    )


class BlockingAdapter:
    """Hold the first AX lookup so cancellation can race real analysis."""

    def __init__(self, hit: ta.AXElementSnapshot) -> None:
        self.hit = hit
        self.started = threading.Event()
        self.release = threading.Event()

    def lookup_actionable(
        self, point, *, command, expected_pid, max_parent_depth
    ):
        del point, command, expected_pid, max_parent_depth
        self.started.set()
        if not self.release.wait(2.0):
            raise AssertionError("test did not release blocked AX lookup")
        return self.hit

    @staticmethod
    def same_identity(left, right) -> bool:
        return bool(left is not None and left.same_element(right))

    def close(self) -> None:
        pass


class SpatialAdapter:
    def __init__(self, hit: ta.AXElementSnapshot) -> None:
        self.hit = hit

    def lookup_actionable(
        self, point, *, command, expected_pid, max_parent_depth
    ):
        del command, expected_pid, max_parent_depth
        left, top, width, height = self.hit.bounds
        x, y = map(float, point)
        if left <= x <= left + width and top <= y <= top + height:
            return self.hit
        return None

    @staticmethod
    def same_identity(left, right) -> bool:
        return bool(left is not None and left.same_element(right))

    def close(self) -> None:
        pass


def make_request(
    request_id: int,
    command: str,
    *,
    anchor: tuple[float, float] = (100, 100),
    trajectory=(),
) -> sa.ScreenAssistantRequest:
    return sa.ScreenAssistantRequest(
        request_id,
        command,
        anchor,
        time.monotonic(),
        (42, 7),
        trajectory,
    )


class ResolverCancellationRegressions(unittest.TestCase):
    def test_cancel_is_nonblocking_and_discards_late_ax_result(self):
        adapter = BlockingAdapter(make_hit())
        resolver = sa.TrajectoryIntentResolver(
            radius=90,
            grid_spacing=45,
            screen_bounds=(0, 0, 400, 300),
            window_identity_fn=lambda point: (42, 7),
            adapter_factory=lambda: adapter,
        )
        output: dict[str, object] = {}

        def analyze() -> None:
            output["result"] = resolver.resolve(make_request(1, "저장"))

        worker = threading.Thread(target=analyze)
        worker.start()
        self.assertTrue(adapter.started.wait(1.0))
        started_at = time.perf_counter()
        resolver.cancel("전역 일시정지")
        cancel_elapsed = time.perf_counter() - started_at
        adapter.release.set()
        worker.join(1.0)
        try:
            self.assertFalse(worker.is_alive())
            self.assertLess(cancel_elapsed, 0.10)
            result = output["result"]
            self.assertIsInstance(result, sa.ScreenAssistantResult)
            self.assertEqual(result.status, "cancelled")
            self.assertFalse(resolver.prompt_pending)
        finally:
            adapter.release.set()
            resolver.close()


class TrajectoryOutsideRadiusRegressions(unittest.TestCase):
    def test_outside_trajectory_file_open_is_double_click_but_grid_is_rejected(self):
        hit = make_hit(
            title="report.pdf 파일",
            bounds=(210, 90, 20, 20),
            role="AXRow",
            actions=(),
        )
        adapter = SpatialAdapter(hit)
        resolver = sa.TrajectoryIntentResolver(
            radius=90,
            grid_spacing=45,
            screen_bounds=(0, 0, 400, 300),
            window_identity_fn=lambda point: (42, 7),
            adapter_factory=lambda: adapter,
        )
        now = time.monotonic()
        trail = ta.TrajectorySnapshot(
            now,
            1.0,
            (ta.CursorPoint(now - 0.1, 215, 100),),
        )
        try:
            result = resolver.resolve(make_request(
                2,
                "report.pdf 파일 열어줘",
                trajectory=trail,
            ))
            self.assertEqual(result.status, "ready")
            self.assertEqual(result.activation, "double_click")
            self.assertIn("trajectory", result.candidate.sample_sources)
            self.assertGreater(
                result.candidate.center_screen[0] - 100,
                result.observation.capture.radius,
            )
            trajectory_decision = sa.decide_screen_action(
                result,
                result.finished_at,
                (100, 100),
                5.0,
                20.0,
            )
            self.assertTrue(trajectory_decision.allowed)

            verified = resolver.revalidate(result)
            self.assertEqual(verified.status, "ready")
            self.assertIn("revalidated", verified.candidate.sample_sources)
            verified_decision = sa.decide_screen_action(
                verified,
                verified.finished_at,
                (100, 100),
                5.0,
                20.0,
            )
            self.assertTrue(verified_decision.allowed)

            grid_candidate = replace(
                result.candidate,
                sample_sources=("grid",),
            )
            grid_result = replace(
                result,
                candidate=grid_candidate,
                observation=replace(
                    result.observation,
                    candidates=(grid_candidate,),
                ),
            )
            grid_decision = sa.decide_screen_action(
                grid_result,
                grid_result.finished_at,
                (100, 100),
                5.0,
                20.0,
            )
            self.assertFalse(grid_decision.allowed)
            self.assertIn("범위 밖", grid_decision.message)

            for unsafe_result in (
                replace(
                    result,
                    command="report.pdf 파일 선택해줘",
                    activation="click",
                ),
                replace(
                    result,
                    observation=replace(
                        result.observation,
                        capture=replace(
                            result.observation.capture,
                            frontmost_pid=99,
                        ),
                    ),
                ),
                replace(
                    result,
                    target_semantics=make_hit(
                        token="other",
                        title="report.pdf 파일",
                        bounds=(210, 90, 20, 20),
                        role="AXRow",
                        actions=(),
                    ).semantics,
                ),
            ):
                with self.subTest(unsafe_result=unsafe_result):
                    unsafe_decision = sa.decide_screen_action(
                        unsafe_result,
                        unsafe_result.finished_at,
                        (100, 100),
                        5.0,
                        20.0,
                    )
                    self.assertFalse(unsafe_decision.allowed)
                    self.assertIn("범위 밖", unsafe_decision.message)

            adapter.hit = make_hit(
                token="replacement",
                title="report.pdf 파일",
                bounds=(210, 90, 20, 20),
                role="AXRow",
                actions=(),
            )
            identity_rejected = resolver.revalidate(result)
            self.assertEqual(identity_rejected.status, "rejected")
            self.assertIn("교체", identity_rejected.message)
        finally:
            resolver.close()

    def test_outside_trajectory_file_open_reaches_both_click_phases(self):
        hit = make_hit(
            title="report.pdf 파일",
            bounds=(210, 90, 20, 20),
            role="AXRow",
            actions=(),
        )
        adapter = SpatialAdapter(hit)
        resolver = sa.TrajectoryIntentResolver(
            radius=90,
            grid_spacing=45,
            screen_bounds=(0, 0, 400, 300),
            window_identity_fn=lambda point: (42, 7),
            adapter_factory=lambda: adapter,
        )
        now = time.monotonic()
        trail = ta.TrajectorySnapshot(
            now,
            1.0,
            (ta.CursorPoint(now - 0.1, 215, 100),),
        )

        class Mouse:
            def __init__(self):
                self.point = (100, 100)
                self.click_states: list[int] = []

            def position(self):
                return self.point

            def move_to(self, x, y):
                self.point = (x, y)
                return True

            def double_click_phase_at(self, x, y, click_state):
                self.point = (x, y)
                self.click_states.append(click_state)
                return True

        class Gestures:
            ACTIVE = "active"

            def __init__(self):
                self.manual_paused = False
                self.armed = True
                self.control_state = self.ACTIVE

            def resume_after_voice(self, face_valid):
                return bool(face_valid)

            def voice_finished(self, finished_at):
                del finished_at

        class Cursor:
            def stop(self, reacquire_position=False):
                del reacquire_position

        mouse = Mouse()
        gestures = Gestures()
        try:
            result = resolver.resolve(make_request(
                3,
                "report.pdf 파일 열어줘",
                trajectory=trail,
            ))
            event, _detail, executed = execute_screen_assistant_result(
                result,
                result.finished_at,
                True,
                gestures,
                Cursor(),
                mouse,
                SafetyStopEvent(),
                5.0,
                20.0,
                after_move_validator=resolver.revalidate,
                final_stop_check=lambda: False,
                final_face_check=lambda: True,
                final_clock=lambda: result.finished_at,
                between_click_validator=resolver.revalidate,
                inter_click_wait=lambda seconds: None,
            )
            self.assertTrue(executed)
            self.assertEqual(event, "SCREEN CLICK")
            self.assertEqual(mouse.click_states, [1, 2])
            self.assertEqual(
                mouse.point,
                tuple(map(round, result.candidate.center_screen)),
            )
        finally:
            resolver.close()


class FakeOverlayBackend:
    def __init__(self, side, padding) -> None:
        self.side = side
        self.padding = padding
        self.frames = []
        self.presentations = []
        self.window_number = 123

    def set_frame(self, frame) -> None:
        self.frames.append(frame)

    def set_presentation(self, presentation) -> None:
        self.presentations.append(presentation)

    def show(self) -> None:
        pass

    def hide(self) -> None:
        pass

    def close(self) -> None:
        pass


class ExpandedOverlayRegressions(unittest.TestCase):
    def test_on_screen_trajectory_candidate_outside_radius_expands_prompt_panel(self):
        created = []

        def factory(side, padding):
            backend = FakeOverlayBackend(side, padding)
            created.append(backend)
            return backend

        radius_overlay = overlay.ScreenRadiusOverlay(
            40,
            screen_frame=(0, 0, 400, 300),
            padding=5,
            backend_factory=factory,
        )
        candidate = overlay.OverlayCandidate(
            1,
            (220, 90, 20, 20),
            "report.pdf",
        )
        try:
            self.assertTrue(radius_overlay.show_candidates(
                (100, 100),
                (candidate,),
            ))
            backend = created[0]
            self.assertGreater(backend.frames[-1][2], backend.side)
            presentation = backend.presentations[-1]
            self.assertEqual(presentation.mode, overlay.OverlayMode.CANDIDATES)
            self.assertEqual(len(presentation.candidates), 1)
            self.assertIsNotNone(presentation.radius_frame)
            self.assertTrue(radius_overlay.visible)
        finally:
            radius_overlay.close()


class FollowupParserRegressions(unittest.TestCase):
    def test_spoken_choice_variants_remain_control_commands(self):
        cases = {
            "첫 번째 선택해줘": 1,
            "두 번째 거 선택": 2,
            "세 번째 눌러줘": 3,
            "일 번": 1,
            "이 번": 2,
            "삼 번": 3,
        }
        for text, ordinal in cases.items():
            with self.subTest(text=text):
                parsed = ta.parse_short_command(text)
                self.assertEqual(parsed.action, "choose")
                self.assertEqual(parsed.ordinal, ordinal)

    def test_polite_confirmation_and_cancellation_variants(self):
        for text in ("확인해 주세요", "진행해줘"):
            with self.subTest(text=text):
                self.assertEqual(ta.parse_short_command(text).action, "confirm")
        for text in ("취소해 주세요", "그만해줘"):
            with self.subTest(text=text):
                self.assertEqual(ta.parse_short_command(text).action, "cancel")

    def test_current_app_quit_uses_the_same_followup_vocabulary(self):
        for text in ("확인해 주세요", "실행해줘"):
            with self.subTest(text=text):
                self.assertEqual(
                    ConsequentialShortcutConfirmation._control_word(text),
                    "confirm",
                )
        for text in ("취소해 주세요", "그만해줘"):
            with self.subTest(text=text):
                self.assertEqual(
                    ConsequentialShortcutConfirmation._control_word(text),
                    "cancel",
                )


class FinalAXWindowIdentityRegressions(unittest.TestCase):
    @staticmethod
    def result_with_identity(window_identity):
        hit = make_hit()
        candidate = sa.UiCandidate(
            "A00",
            (0, 0, 1, 1),
            (1, 1),
            (100, 100),
            "trajectory_accessibility",
            (hit.role,),
            (hit.title,),
            hit.actions,
            hit.semantics,
            hit.bounds,
            ("trajectory", "revalidated"),
        )
        capture = sa.CircularCapture(
            9,
            time.monotonic(),
            (100, 100),
            90,
            (10, 10),
            (180, 180),
            __import__("numpy").zeros((2, 2, 3), dtype="uint8"),
            window_identity,
            42,
        )
        observation = sa.ScreenObservation(capture, (candidate,), b"")
        plan = sa.ScreenActionPlan(9, "click", "A00", 1.0, "저장", "low")
        return sa.ScreenAssistantResult(
            9,
            "ready",
            "저장",
            time.monotonic(),
            observation,
            plan,
            candidate,
            "저장",
            hit.semantics,
            "accessibility",
            "AXPress",
        ), hit.identity

    def test_final_window_mismatch_blocks_retained_ax_action(self):
        result, identity = self.result_with_identity((42, 7))
        decision = sa.perform_accessibility_result(
            result,
            window_identity_fn=lambda point: (42, 8),
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(identity.performed, [])

    def test_missing_original_window_identity_fails_closed_when_checked(self):
        result, identity = self.result_with_identity(None)
        decision = sa.perform_accessibility_result(
            result,
            window_identity_fn=lambda point: None,
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(identity.performed, [])


if __name__ == "__main__":
    unittest.main()
