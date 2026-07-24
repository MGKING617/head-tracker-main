import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import screen_assistant as sa
import trajectory_assistant as ta


class ManualClock:
    def __init__(self, value=10.0):
        self.value = float(value)

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += float(seconds)


class FakeAXIdentity:
    def __init__(self, token):
        self.token = str(token)
        self.performed = []

    def same_element(self, other):
        return (
            isinstance(other, FakeAXIdentity)
            and self.token == other.token
        )

    def perform_action(self, action):
        self.performed.append(str(action))
        return 0


def make_ax_hit(
    token,
    *,
    title="저장",
    bounds=(90.0, 90.0, 20.0, 20.0),
    pid=42,
    bundle_id="com.example.integration",
):
    identity = FakeAXIdentity(token)
    node = sa.AccessibilityNodeSemantics(
        roles=("AXButton",),
        labels=(title,),
        states=(("AXEnabled", True),),
        identity_token=hash(token),
        element_identity=identity,
        actions=("AXPress",),
    )
    semantics = sa.AccessibilitySemantics(
        "ok",
        roles=("AXButton",),
        labels=(title,),
        owner_pid=pid,
        nodes=(node,),
        owner_bundle_id=bundle_id,
    )
    return ta.AXElementSnapshot(
        identity,
        pid,
        "AXButton",
        title,
        tuple(map(float, bounds)),
        ("AXPress",),
        True,
        semantics,
    )


def make_finder_folder_hit(
    token,
    *,
    title="무제 폴더",
    bounds=(80.0, 80.0, 40.0, 40.0),
    pid=42,
    selected=False,
):
    identity = FakeAXIdentity(token)
    scroll_identity = FakeAXIdentity(f"{token}-desktop")
    nodes = (
        sa.AccessibilityNodeSemantics(
            roles=("AXImage",),
            labels=(title,),
            states=(("AXEnabled", True), ("AXSelected", bool(selected))),
            identity_token=hash(token),
            element_identity=identity,
            actions=("AXOpen",),
        ),
        sa.AccessibilityNodeSemantics(
            roles=("AXScrollArea",),
            labels=(),
            identity_token=hash(f"{token}-desktop"),
            element_identity=scroll_identity,
        ),
    )
    semantics = sa.AccessibilitySemantics(
        "ok",
        roles=("AXImage", "AXScrollArea"),
        labels=(title,),
        owner_pid=pid,
        nodes=nodes,
        owner_bundle_id="com.apple.finder",
    )
    return ta.AXElementSnapshot(
        identity,
        pid,
        "AXImage",
        title,
        tuple(map(float, bounds)),
        ("AXOpen",),
        True,
        semantics,
    )


class SpatialFakeAXAdapter:
    """Point-hit fake that also supports exact-identity revalidation."""

    def __init__(self, hits=()):
        self.hits = tuple(hits)
        self.calls = []
        self.closed = False

    def lookup_actionable(
        self, point, *, command, expected_pid, max_parent_depth
    ):
        point = tuple(map(float, point))
        self.calls.append(
            (point, str(command), expected_pid, int(max_parent_depth))
        )
        for hit in self.hits:
            left, top, width, height = hit.bounds
            if left <= point[0] <= left + width and top <= point[1] <= top + height:
                return hit
        return None

    @staticmethod
    def same_identity(left, right):
        return bool(left is not None and left.same_element(right))

    def close(self):
        self.closed = True


class MutableWindowIdentity:
    def __init__(self, identity=(42, 7)):
        self.identity = identity
        self.calls = []

    def __call__(self, point):
        self.calls.append(tuple(point))
        return self.identity


class BombCapture:
    def __init__(self):
        self.calls = 0

    def capture(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("AX-only path must not capture the screen")


class BombPlanner:
    def __init__(self):
        self.calls = []

    def begin_request(self):
        self.calls.append("begin_request")
        raise AssertionError("AX-only path must not start the visual planner")

    def warm_up(self):
        self.calls.append("warm_up")
        raise AssertionError("AX-only path must not warm the visual planner")

    def plan(self, *args, **kwargs):
        self.calls.append("plan")
        raise AssertionError("AX-only path must not call the visual planner")

    def cancel(self):
        self.calls.append("cancel")


class BombDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, capture):
        self.calls += 1
        raise AssertionError("AX-only path must not run visual detection")


class FakeFullScreenAXDetector:
    """Return retained AX candidates without invoking native screen capture."""

    def __init__(self, hits=()):
        self.hits = tuple(hits)
        self.calls = []

    def detect(self, capture):
        self.calls.append(capture)
        candidates = []
        for index, hit in enumerate(self.hits):
            left, top, width, height = hit.bounds
            candidates.append(sa.UiCandidate(
                f"F{index:02d}",
                (0, 0, 1, 1),
                (1.0, 1.0),
                (left + width / 2.0, top + height / 2.0),
                source="fullscreen_accessibility",
                roles=(hit.role,),
                labels=(hit.title,),
                actions=hit.actions,
                semantics=hit.semantics,
                screen_frame=hit.bounds,
                sample_sources=("fullscreen",),
            ))
        return tuple(candidates)


class RecordingLogger:
    def __init__(self):
        self.records = []

    def log(self, record):
        self.records.append(record)


def request(
    request_id,
    command,
    clock,
    *,
    identity=(42, 7),
    anchor=(100.0, 100.0),
    trajectory=(),
):
    return sa.ScreenAssistantRequest(
        request_id=request_id,
        command=command,
        anchor=anchor,
        created_at=clock(),
        expected_window_identity=identity,
        trajectory=trajectory,
    )


def poll_worker(worker, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = worker.poll()
        if result is not None:
            return result
        time.sleep(0.005)
    raise AssertionError("screen assistant worker did not finish")


class TrajectoryResolverIntegrationTests(unittest.TestCase):
    def make_resolver(
        self,
        hits,
        *,
        clock=None,
        window=None,
        logger=None,
        prompt_timeout=5.0,
        full_screen_hits=(),
    ):
        clock = clock or ManualClock()
        adapter = SpatialFakeAXAdapter(hits)
        window = window or MutableWindowIdentity()
        full_screen_detector = FakeFullScreenAXDetector(full_screen_hits)
        resolver = sa.TrajectoryIntentResolver(
            radius=90,
            grid_spacing=45,
            prompt_timeout=prompt_timeout,
            screen_bounds=(0, 0, 400, 300),
            window_identity_fn=window,
            adapter_factory=lambda: adapter,
            full_screen_detector=full_screen_detector,
            logger=logger,
            clock=clock,
        )
        resolver.test_full_screen_detector = full_screen_detector
        return resolver, adapter, clock, window

    def test_clear_candidate_is_ready_and_revalidates_same_ax_identity(self):
        hit = make_ax_hit("save")
        resolver, adapter, clock, window = self.make_resolver((hit,))
        try:
            result = resolver.resolve(request(1, "저장", clock))

            self.assertEqual(result.status, "ready")
            self.assertEqual(result.candidate.source, "trajectory_accessibility")
            self.assertEqual(result.activation, "accessibility")
            self.assertEqual(result.accessibility_action, "AXPress")
            self.assertIs(result.target_semantics.nodes[0].element_identity, hit.identity)
            self.assertFalse(resolver.prompt_pending)

            verified = resolver.revalidate(result)
            self.assertEqual(verified.status, "ready")
            self.assertIs(
                verified.target_semantics.nodes[0].element_identity,
                hit.identity,
            )
            self.assertEqual(window.calls[-1], result.candidate.center_screen)
            self.assertTrue(all(call[2:] == (42, 5) for call in adapter.calls))
        finally:
            resolver.close()

    def test_named_target_falls_back_to_bounded_front_window_ax_tree(self):
        logger = RecordingLogger()
        far_save = make_ax_hit(
            "far-save",
            title="저장",
            bounds=(300, 200, 24, 24),
        )
        resolver, adapter, clock, _ = self.make_resolver(
            (far_save,),
            full_screen_hits=(far_save,),
            logger=logger,
        )
        try:
            result = resolver.resolve(request(11, "저장", clock))

            self.assertEqual(result.status, "ready")
            self.assertEqual(
                result.candidate.source,
                "fullscreen_accessibility",
            )
            self.assertEqual(result.diagnostics["path"], "fullscreen_ax")
            self.assertIn("fullscreen", result.candidate.sample_sources)
            self.assertEqual(
                len(resolver.test_full_screen_detector.calls),
                1,
            )
            full_capture = resolver.test_full_screen_detector.calls[0]
            self.assertEqual(full_capture.anchor, (100.0, 100.0))
            self.assertGreater(
                full_capture.radius,
                ((400.0 - 100.0) ** 2 + (300.0 - 100.0) ** 2) ** 0.5,
            )
            self.assertTrue(all(call[2:] == (42, 5) for call in adapter.calls))

            admitted = sa.decide_screen_action(
                result,
                result.finished_at,
                (100, 100),
                5.0,
                20.0,
            )
            self.assertTrue(admitted.allowed)

            verified = resolver.revalidate(result)
            self.assertEqual(verified.status, "ready")
            self.assertEqual(
                verified.candidate.source,
                "fullscreen_accessibility",
            )
            self.assertIn("revalidated", verified.candidate.sample_sources)

            resolver.record_outcome(verified, True, "AXPress 실행")
            self.assertEqual(len(logger.records), 1)
            self.assertFalse(logger.records[0].used_fallback_click)
        finally:
            resolver.close()

    def test_relevant_cursor_candidate_skips_full_window_tree_walk(self):
        local_save = make_ax_hit("local-save", title="저장")
        resolver, _, clock, _ = self.make_resolver(
            (local_save,),
            full_screen_hits=(make_ax_hit(
                "far-save",
                title="저장",
                bounds=(300, 200, 24, 24),
            ),),
        )
        try:
            result = resolver.resolve(request(12, "저장", clock))

            self.assertEqual(result.status, "ready")
            self.assertEqual(
                result.candidate.source,
                "trajectory_accessibility",
            )
            self.assertEqual(
                resolver.test_full_screen_detector.calls,
                [],
            )
        finally:
            resolver.close()

    def test_deictic_folder_uses_dense_cursor_tree_after_grid_miss(self):
        folder = make_ax_hit(
            "untitled-folder",
            title="무제 폴더",
            bounds=(92, 92, 24, 24),
            bundle_id="com.apple.finder",
        )
        folder = sa.replace(folder, role="AXImage")
        resolver, _, clock, _ = self.make_resolver(
            (),
            full_screen_hits=(folder,),
        )
        trail = ta.TrajectorySnapshot(
            clock(),
            1.0,
            (ta.CursorPoint(clock(), 100.0, 100.0),),
        )
        try:
            result = resolver.resolve(
                request(16, "이 폴더 열어줘", clock, trajectory=trail)
            )

            self.assertEqual(result.status, "ready")
            self.assertEqual(
                result.candidate.source,
                "trajectory_accessibility",
            )
            self.assertIn("local_tree", result.candidate.sample_sources)
            self.assertNotIn("fullscreen", result.candidate.sample_sources)
            self.assertEqual(result.activation, "double_click")
            self.assertEqual(
                len(resolver.test_full_screen_detector.calls),
                1,
            )
        finally:
            resolver.close()

    def test_unrelated_local_control_does_not_suppress_full_window_match(self):
        local_help = make_ax_hit("local-help", title="도움말")
        far_save = make_ax_hit(
            "far-save",
            title="저장",
            bounds=(300, 200, 24, 24),
        )
        resolver, _, clock, _ = self.make_resolver(
            (local_help, far_save),
            full_screen_hits=(far_save,),
        )
        try:
            result = resolver.resolve(request(13, "저장", clock))

            self.assertEqual(result.status, "ready")
            self.assertEqual(result.candidate.labels, ("저장",))
            self.assertEqual(result.diagnostics["path"], "fullscreen_ax")
            self.assertEqual(
                len(resolver.test_full_screen_detector.calls),
                1,
            )
        finally:
            resolver.close()

    def test_full_window_keeps_far_named_match_after_dense_unrelated_controls(self):
        noise = tuple(
            make_ax_hit(
                f"noise-{index}",
                title=f"도구 {index}",
                bounds=(
                    10 + (index % 10) * 28,
                    10 + (index // 10) * 26,
                    20,
                    20,
                ),
            )
            for index in range(60)
        )
        far_save = make_ax_hit(
            "far-save-after-48",
            title="저장",
            bounds=(360, 260, 20, 20),
        )
        resolver, _, clock, _ = self.make_resolver(
            (),
            full_screen_hits=(*noise, far_save),
        )
        try:
            result = resolver.resolve(request(14, "저장", clock))

            self.assertEqual(result.status, "ready")
            self.assertEqual(result.candidate.candidate_id, "F60")
            self.assertEqual(result.candidate.labels, ("저장",))
            self.assertEqual(result.diagnostics["candidate_count"], 1)
        finally:
            resolver.close()

    def test_full_window_result_is_cancelled_if_voice_start_window_changes(self):
        class ChangingWindow:
            def __init__(self):
                self.calls = 0

            def __call__(self, point):
                del point
                self.calls += 1
                return (42, 7) if self.calls < 3 else (42, 8)

        far_save = make_ax_hit(
            "far-save-window-change",
            title="저장",
            bounds=(300, 200, 24, 24),
        )
        window = ChangingWindow()
        resolver, _, clock, _ = self.make_resolver(
            (),
            window=window,
            full_screen_hits=(far_save,),
        )
        try:
            result = resolver.resolve(request(15, "저장", clock))

            self.assertEqual(result.status, "cancelled")
            self.assertIn("대상 창 변경", result.message)
            self.assertIsNone(result.candidate)
        finally:
            resolver.close()

    def test_ambiguous_then_number_selection_becomes_ready_and_corrected(self):
        left = make_ax_hit(
            "left-save", title="저장", bounds=(45, 90, 20, 20)
        )
        right = make_ax_hit(
            "right-save", title="저장", bounds=(135, 90, 20, 20)
        )
        resolver, _, clock, _ = self.make_resolver((left, right))
        try:
            offered = resolver.resolve(request(1, "저장", clock))
            self.assertEqual(offered.status, "choice_required")
            self.assertEqual(len(offered.alternatives), 2)
            self.assertTrue(resolver.prompt_pending)
            prompt = resolver.pending_prompt()
            self.assertEqual(prompt.kind, "choice")
            self.assertEqual(len(prompt.candidates), 2)

            chosen_id = offered.alternatives[1].candidate_id
            selected = resolver.resolve(request(2, "2번", clock))

            self.assertEqual(selected.status, "ready")
            self.assertEqual(selected.candidate.candidate_id, chosen_id)
            self.assertEqual(selected.command, "저장")
            self.assertTrue(selected.diagnostics["user_corrected"])
            self.assertFalse(resolver.prompt_pending)
        finally:
            resolver.close()

    def test_risky_first_utterance_is_not_executable_until_confirmation(self):
        delete = make_ax_hit("delete", title="삭제")
        resolver, _, clock, _ = self.make_resolver((delete,))
        try:
            first = resolver.resolve(request(1, "삭제", clock))

            self.assertEqual(first.status, "confirmation_required")
            self.assertIsNone(first.plan)
            self.assertFalse(
                sa.decide_screen_action(first, clock(), (100, 100), 5, 20).allowed
            )
            self.assertFalse(sa.perform_accessibility_result(first).allowed)

            confirmed = resolver.resolve(request(2, "확인", clock))

            self.assertEqual(confirmed.status, "ready")
            self.assertEqual(confirmed.command, "삭제")
            self.assertEqual(confirmed.plan.risk, "high")
            self.assertFalse(resolver.prompt_pending)
        finally:
            resolver.close()

    def test_relaxed_worker_policy_cannot_bypass_risky_confirmation(self):
        delete = make_ax_hit("delete", title="삭제")
        resolver, _, clock, _ = self.make_resolver((delete,))
        capture = BombCapture()
        planner = BombPlanner()
        detector = BombDetector()
        worker = sa.ScreenAssistantWorker(
            planner,
            radius=90,
            capture=capture,
            detector=detector,
            clock=clock,
            relaxed_policy=True,
            intent_resolver=resolver,
            allow_visual_fallback=False,
        )
        try:
            submitted = worker.submit(
                "삭제", (100, 100), expected_window_identity=(42, 7)
            )
            self.assertTrue(submitted.accepted)
            first = poll_worker(worker)

            self.assertEqual(first.status, "confirmation_required")
            self.assertEqual(capture.calls, 0)
            self.assertEqual(detector.calls, 0)
            self.assertEqual(planner.calls, [])
        finally:
            worker.close()

    def test_risky_command_without_bound_ax_target_never_falls_through_to_vlm(self):
        resolver, _, clock, _ = self.make_resolver(())
        capture = BombCapture()
        planner = BombPlanner()
        worker = sa.ScreenAssistantWorker(
            planner,
            radius=90,
            capture=capture,
            detector=BombDetector(),
            clock=clock,
            relaxed_policy=True,
            intent_resolver=resolver,
            allow_visual_fallback=True,
        )
        try:
            self.assertTrue(worker.submit(
                "삭제", (100, 100), expected_window_identity=(42, 7)
            ).accepted)
            result = poll_worker(worker)
            self.assertEqual(result.status, "rejected")
            self.assertIn("AX 대상 없음", result.message)
            self.assertEqual(capture.calls, 0)
            self.assertEqual(planner.calls, [])
        finally:
            worker.close()

    def test_cancel_ttl_and_followup_window_change_clear_pending_state(self):
        hits = (
            make_ax_hit("left", title="저장", bounds=(45, 90, 20, 20)),
            make_ax_hit("right", title="저장", bounds=(135, 90, 20, 20)),
        )

        resolver, _, clock, _ = self.make_resolver(hits)
        try:
            self.assertEqual(
                resolver.resolve(request(1, "저장", clock)).status,
                "choice_required",
            )
            cancelled = resolver.resolve(request(2, "취소", clock))
            self.assertEqual(cancelled.status, "cancelled")
            self.assertFalse(resolver.prompt_pending)
        finally:
            resolver.close()

        resolver, _, clock, _ = self.make_resolver(
            hits, prompt_timeout=1.0
        )
        try:
            self.assertEqual(
                resolver.resolve(request(3, "저장", clock)).status,
                "choice_required",
            )
            clock.advance(1.0)
            self.assertFalse(resolver.prompt_pending)
            expired_followup = resolver.resolve(request(4, "1번", clock))
            self.assertEqual(expired_followup.status, "noop")
            self.assertIsNone(expired_followup.candidate)
        finally:
            resolver.close()

        resolver, _, clock, _ = self.make_resolver(hits)
        try:
            self.assertEqual(
                resolver.resolve(request(5, "저장", clock)).status,
                "choice_required",
            )
            changed = resolver.resolve(
                request(6, "1번", clock, identity=(42, 8))
            )
            self.assertEqual(changed.status, "cancelled")
            self.assertIn("창 변경", changed.message)
            self.assertFalse(resolver.prompt_pending)
        finally:
            resolver.close()

    def test_live_window_change_and_ax_identity_replacement_are_rejected(self):
        original = make_ax_hit("save")
        window = MutableWindowIdentity()
        resolver, adapter, clock, _ = self.make_resolver(
            (original,), window=window
        )
        try:
            result = resolver.resolve(request(1, "저장", clock))
            self.assertEqual(result.status, "ready")

            window.identity = (42, 8)
            wrong_window = resolver.revalidate(result)
            self.assertEqual(wrong_window.status, "rejected")
            self.assertIn("창 변경", wrong_window.message)
            self.assertIsNone(wrong_window.candidate)

            window.identity = (42, 7)
            adapter.hits = (make_ax_hit("replacement"),)
            replaced = resolver.revalidate(result)
            self.assertEqual(replaced.status, "rejected")
            self.assertIn("객체 교체", replaced.message)
            self.assertIsNone(replaced.candidate)
        finally:
            resolver.close()

    def test_named_finder_item_survives_hover_wrapper_replacement_only(self):
        original = make_finder_folder_hit("folder-before")
        resolver, adapter, clock, _ = self.make_resolver((original,))
        try:
            result = resolver.resolve(
                request(7, "무제 폴더 열어줘", clock)
            )
            self.assertEqual(result.status, "ready")
            self.assertEqual(result.activation, "double_click")

            replacement = make_finder_folder_hit("folder-after")
            adapter.hits = (replacement,)
            verified = resolver.revalidate(result)
            self.assertEqual(verified.status, "ready")
            self.assertIs(
                verified.target_semantics.nodes[0].element_identity,
                replacement.identity,
            )

            adapter.hits = (
                make_finder_folder_hit(
                    "wrong-title",
                    title="다운로드",
                ),
            )
            wrong_title = resolver.revalidate(result)
            self.assertEqual(wrong_title.status, "rejected")

            adapter.hits = (
                make_finder_folder_hit(
                    "wrong-bounds",
                    bounds=(65.0, 65.0, 70.0, 70.0),
                ),
            )
            wrong_bounds = resolver.revalidate(result)
            self.assertEqual(wrong_bounds.status, "rejected")
        finally:
            resolver.close()

    def test_outcome_logger_records_once_with_abc_and_execution_result(self):
        logger = RecordingLogger()
        resolver, _, clock, _ = self.make_resolver(
            (make_ax_hit("save"),), logger=logger
        )
        try:
            result = resolver.resolve(request(11, "저장", clock))
            self.assertEqual(result.status, "ready")
            resolver.record_outcome(result, True, "AXPress 실행")
            resolver.record_outcome(result, False, "중복")

            self.assertEqual(len(logger.records), 1)
            record = logger.records[0]
            self.assertEqual(record.result, "executed")
            self.assertEqual(record.application, "com.example.integration")
            self.assertEqual(record.command_action, "save")
            self.assertIsNotNone(record.prediction_a)
            self.assertIsNotNone(record.prediction_b)
            self.assertIsNotNone(record.prediction_c)
        finally:
            resolver.close()

    def test_prompt_expiration_is_logged_as_one_no_selection_outcome(self):
        logger = RecordingLogger()
        hits = (
            make_ax_hit("left", title="저장", bounds=(45, 90, 20, 20)),
            make_ax_hit("right", title="저장", bounds=(135, 90, 20, 20)),
        )
        resolver, _, clock, _ = self.make_resolver(
            hits,
            logger=logger,
            prompt_timeout=1.0,
        )
        try:
            offered = resolver.resolve(request(21, "저장", clock))
            self.assertEqual(offered.status, "choice_required")
            self.assertEqual(logger.records, [])
            clock.advance(1.0)
            self.assertFalse(resolver.prompt_pending)
            self.assertEqual(len(logger.records), 1)
            self.assertEqual(logger.records[0].result, "selection_expired")
            self.assertGreaterEqual(logger.records[0].latency_ms, 1000.0)
        finally:
            resolver.close()

    def test_privacy_logger_outcome_contains_no_raw_command(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "interactions.jsonl"
            logger = ta.PrivacyJSONLLogger(path)
            resolver, _, clock, _ = self.make_resolver(
                (make_ax_hit("save"),), logger=logger
            )
            try:
                raw_command = "저장해줘"
                result = resolver.resolve(request(12, raw_command, clock))
                resolver.record_outcome(result, True, "AXPress 실행")
            finally:
                resolver.close()

            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn(raw_command, path.read_text(encoding="utf-8"))
            self.assertEqual(payload["result"], "executed")
            self.assertEqual(payload["application"], "com.example.integration")

    def test_cancel_and_close_clear_prompt_and_close_adapter(self):
        hits = (
            make_ax_hit("left", title="저장", bounds=(45, 90, 20, 20)),
            make_ax_hit("right", title="저장", bounds=(135, 90, 20, 20)),
        )
        resolver, adapter, clock, _ = self.make_resolver(hits)

        self.assertEqual(
            resolver.resolve(request(1, "저장", clock)).status,
            "choice_required",
        )
        resolver.cancel("global pause")
        self.assertFalse(resolver.prompt_pending)
        self.assertFalse(adapter.closed)

        resolver.close()
        self.assertFalse(resolver.prompt_pending)
        self.assertTrue(adapter.closed)
        resolver.close()


class WorkerTrajectoryIntegrationTests(unittest.TestCase):
    def test_second_finder_click_accepts_selected_recreated_wrapper(self):
        clock = ManualClock()
        original = make_finder_folder_hit("folder-before")
        adapter = SpatialFakeAXAdapter((original,))
        resolver = sa.TrajectoryIntentResolver(
            radius=90,
            grid_spacing=45,
            screen_bounds=(0, 0, 400, 300),
            window_identity_fn=MutableWindowIdentity(),
            adapter_factory=lambda: adapter,
            clock=clock,
        )
        worker = sa.ScreenAssistantWorker(
            BombPlanner(),
            radius=90,
            capture=BombCapture(),
            detector=BombDetector(),
            clock=clock,
            intent_resolver=resolver,
            allow_visual_fallback=False,
        )
        try:
            result = resolver.resolve(
                request(19, "무제 폴더 열어줘", clock)
            )
            self.assertEqual(result.status, "ready")
            adapter.hits = (
                make_finder_folder_hit(
                    "folder-after-click",
                    selected=True,
                ),
            )

            checked = worker.revalidate_before_second_file_open_click(result)

            self.assertEqual(checked.status, "ready")
            self.assertIs(
                checked.target_semantics.nodes[0].element_identity,
                adapter.hits[0].identity,
            )
        finally:
            worker.close()

    def test_pending_prompt_and_cancel_stay_responsive_during_ax_scan(self):
        class BlockingAXAdapter(SpatialFakeAXAdapter):
            def __init__(self):
                super().__init__(())
                self.entered = threading.Event()
                self.release = threading.Event()
                self._blocked_once = False

            def lookup_actionable(
                self, point, *, command, expected_pid, max_parent_depth
            ):
                if not self._blocked_once:
                    self._blocked_once = True
                    self.entered.set()
                    if not self.release.wait(timeout=2.0):
                        raise AssertionError("test AX lookup release timed out")
                return super().lookup_actionable(
                    point,
                    command=command,
                    expected_pid=expected_pid,
                    max_parent_depth=max_parent_depth,
                )

        adapter = BlockingAXAdapter()
        resolver = sa.TrajectoryIntentResolver(
            radius=90,
            grid_spacing=45,
            screen_bounds=(0, 0, 400, 300),
            window_identity_fn=MutableWindowIdentity(),
            adapter_factory=lambda: adapter,
            clock=time.monotonic,
        )
        worker = sa.ScreenAssistantWorker(
            BombPlanner(),
            radius=90,
            capture=BombCapture(),
            detector=BombDetector(),
            clock=time.monotonic,
            intent_resolver=resolver,
            allow_visual_fallback=False,
        )
        prompt_result = []
        prompt_error = []
        prompt_done = threading.Event()
        cancel_error = []
        cancel_done = threading.Event()

        def read_pending_prompt():
            try:
                prompt_result.append(worker.pending_prompt())
            except BaseException as exc:  # surfaced in the test thread below
                prompt_error.append(exc)
            finally:
                prompt_done.set()

        def cancel_current():
            try:
                worker.cancel_current()
            except BaseException as exc:  # surfaced in the test thread below
                cancel_error.append(exc)
            finally:
                cancel_done.set()

        try:
            submitted = worker.submit(
                "저장", (100, 100), expected_window_identity=(42, 7)
            )
            self.assertTrue(submitted.accepted)
            self.assertTrue(adapter.entered.wait(timeout=1.0))

            prompt_thread = threading.Thread(
                target=read_pending_prompt,
                name="test-pending-prompt",
                daemon=True,
            )
            prompt_thread.start()
            self.assertTrue(
                prompt_done.wait(timeout=0.3),
                "pending_prompt blocked behind the AX traversal lock",
            )
            self.assertEqual(prompt_error, [])
            self.assertEqual(prompt_result, [None])

            cancel_thread = threading.Thread(
                target=cancel_current,
                name="test-cancel-current",
                daemon=True,
            )
            cancel_thread.start()
            self.assertTrue(
                cancel_done.wait(timeout=0.3),
                "cancel_current blocked behind the AX traversal lock",
            )
            self.assertEqual(cancel_error, [])

            adapter.release.set()
            result = poll_worker(worker)
            self.assertEqual(result.status, "cancelled")
            self.assertIn("안전 정지", result.message)
        finally:
            adapter.release.set()
            worker.close()

    def test_ax_only_worker_never_calls_capture_detector_or_planner(self):
        clock = ManualClock()
        adapter = SpatialFakeAXAdapter((make_ax_hit("save"),))
        resolver = sa.TrajectoryIntentResolver(
            radius=90,
            grid_spacing=45,
            screen_bounds=(0, 0, 400, 300),
            window_identity_fn=MutableWindowIdentity(),
            adapter_factory=lambda: adapter,
            clock=clock,
        )
        capture = BombCapture()
        planner = BombPlanner()
        detector = BombDetector()
        worker = sa.ScreenAssistantWorker(
            planner,
            radius=90,
            capture=capture,
            detector=detector,
            clock=clock,
            intent_resolver=resolver,
            allow_visual_fallback=False,
        )
        trail = ta.TrajectorySnapshot(
            clock(),
            1.0,
            (ta.CursorPoint(clock() - 0.1, 100, 100),),
        )
        try:
            submitted = worker.submit(
                "저장",
                (100, 100),
                expected_window_identity=(42, 7),
                trajectory=trail,
            )
            self.assertTrue(submitted.accepted)
            result = poll_worker(worker)

            self.assertEqual(result.status, "ready")
            self.assertEqual(result.candidate.source, "trajectory_accessibility")
            self.assertEqual(capture.calls, 0)
            self.assertEqual(detector.calls, 0)
            self.assertEqual(planner.calls, [])
        finally:
            worker.close()

    def test_worker_preserves_frozen_trajectory_object_for_resolver(self):
        class SpyResolver:
            def __init__(self, clock):
                self.clock = clock
                self.requests = []
                self.cancelled = 0
                self.closed = 0

            def resolve(self, submitted_request):
                self.requests.append(submitted_request)
                return sa.ScreenAssistantResult(
                    submitted_request.request_id,
                    "noop",
                    "spy",
                    self.clock(),
                    command=submitted_request.command,
                )

            def cancel(self, reason):
                self.cancelled += 1

            def close(self):
                self.closed += 1

        clock = ManualClock()
        spy = SpyResolver(clock)
        capture = BombCapture()
        planner = BombPlanner()
        detector = BombDetector()
        worker = sa.ScreenAssistantWorker(
            planner,
            radius=90,
            capture=capture,
            detector=detector,
            clock=clock,
            intent_resolver=spy,
            allow_visual_fallback=False,
        )
        trail = ta.TrajectorySnapshot(
            clock(), 1.0, (ta.CursorPoint(clock(), 80, 100),)
        )
        try:
            submitted = worker.submit(
                "저장",
                (100, 100),
                expected_window_identity=(42, 7),
                trajectory=trail,
            )
            self.assertTrue(submitted.accepted)
            result = poll_worker(worker)
            self.assertEqual(result.status, "noop")
            self.assertEqual(len(spy.requests), 1)
            self.assertIs(spy.requests[0].trajectory, trail)
            self.assertEqual(capture.calls, 0)
            self.assertEqual(detector.calls, 0)
            self.assertEqual(planner.calls, [])
        finally:
            worker.close()
        self.assertGreaterEqual(spy.cancelled, 1)
        self.assertEqual(spy.closed, 1)


if __name__ == "__main__":
    unittest.main()
