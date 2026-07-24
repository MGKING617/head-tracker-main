import dataclasses
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import unittest

import trajectory_assistant as ta


class TrajectoryBufferTests(unittest.TestCase):
    def test_retains_two_and_a_half_seconds_and_rejects_bad_order(self):
        buffer = ta.TrajectoryBuffer(spatial_epsilon=0)
        self.assertTrue(buffer.add(0, 0, 0.0))
        self.assertTrue(buffer.add(10, 0, 1.0))
        self.assertTrue(buffer.add(20, 0, 2.0))
        self.assertTrue(buffer.add(30, 0, 3.0))
        self.assertEqual(len(buffer), 3)
        self.assertFalse(buffer.add(40, 0, 3.0))
        self.assertFalse(buffer.add(math.nan, 0, 4.0))

    def test_snapshot_uses_requested_reference_not_voice_completion(self):
        buffer = ta.TrajectoryBuffer(spatial_epsilon=1.0)
        for index in range(24):
            timestamp = index * 0.1
            # Motion happens before the eye hold starts at t=1.0; the pointer
            # then remains still while the 1.5-second gesture completes.
            x = min(timestamp, 1.0) * 100.0
            self.assertTrue(buffer.add(x, 50.0, timestamp))

        snapshot = buffer.snapshot(1.0)

        self.assertEqual(snapshot.reference_at, 1.0)
        self.assertTrue(snapshot.points)
        self.assertEqual(snapshot.points[-1].x, 100.0)
        self.assertLess(snapshot.points[0].x, snapshot.points[-1].x)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snapshot.reference_at = 2.0

    def test_downsamples_at_fifty_ms_and_removes_spatial_duplicates(self):
        buffer = ta.TrajectoryBuffer(
            sample_interval_seconds=0.05,
            spatial_epsilon=5.0,
        )
        for timestamp, x in (
            (0.00, 0),
            (0.02, 10),
            (0.05, 10),
            (0.10, 12),
            (0.15, 20),
        ):
            buffer.add(x, 0, timestamp)

        snapshot = buffer.snapshot(0.15, duration_seconds=0.15)

        self.assertEqual(
            [(point.timestamp, point.x) for point in snapshot.points],
            [(0.0, 0.0), (0.05, 10.0), (0.15, 20.0)],
        )

    def test_snapshot_is_capped_at_twenty_and_preserves_endpoints(self):
        buffer = ta.TrajectoryBuffer(spatial_epsilon=0.0)
        for index in range(21):
            buffer.add(index * 10, 0, index * 0.05)

        snapshot = buffer.snapshot(1.0)

        self.assertEqual(len(snapshot.points), 20)
        self.assertEqual(snapshot.points[0].x, 0)
        self.assertEqual(snapshot.points[-1].x, 200)

    def test_configuration_enforces_spec_bounds(self):
        with self.assertRaises(ValueError):
            ta.TrajectoryBuffer(retention_seconds=1.9)
        with self.assertRaises(ValueError):
            ta.TrajectoryBuffer(sample_interval_seconds=0.039)
        with self.assertRaises(ValueError):
            ta.TrajectoryBuffer(sample_interval_seconds=0.061)
        with self.assertRaises(ValueError):
            ta.TrajectoryBuffer(max_snapshot_points=21)


class SamplePointTests(unittest.TestCase):
    def test_circular_grid_is_center_first_inside_circle_and_bounded(self):
        grid = ta.circular_grid_points((100, 100), 200, spacing=40)

        self.assertEqual(grid[0].point, (100.0, 100.0))
        self.assertLessEqual(len(grid), 49)
        self.assertTrue(all(
            math.hypot(point.x - 100, point.y - 100) <= 200
            for point in grid
        ))

    def test_trajectory_is_bounded_to_twenty_and_cross_deduped_with_grid(self):
        raw = tuple(
            ta.CursorPoint(index * 0.05, index * 10.0, 100.0)
            for index in range(25)
        )
        snapshot = ta.TrajectorySnapshot(1.2, 1.0, raw)

        points = ta.build_ax_sample_points(
            (100, 100),
            120,
            snapshot,
            grid_spacing=40,
            max_grid_points=49,
            max_trajectory_points=20,
            dedupe_distance=6,
        )

        self.assertLessEqual(len(points), 69)
        trajectory_points = [p for p in points if "trajectory" in p.sources]
        self.assertLessEqual(len(trajectory_points), 20)
        merged_anchor = next(p for p in points if p.point == (100.0, 100.0))
        self.assertEqual(merged_anchor.sources, frozenset({"grid", "trajectory"}))

    def test_cross_dedupe_preserves_exact_trajectory_coordinate(self):
        snapshot = ta.TrajectorySnapshot(
            1.0,
            1.0,
            (ta.CursorPoint(1.0, 103.0, 100.0),),
        )
        points = ta.build_ax_sample_points(
            (100, 100), 80, snapshot, dedupe_distance=5
        )

        merged = next(point for point in points if "trajectory" in point.sources)
        self.assertEqual(merged.point, (103.0, 100.0))
        self.assertIn("grid", merged.sources)


class CommandParserTests(unittest.TestCase):
    def test_known_short_commands_and_synonyms(self):
        cases = {
            "저장해줘": ("save", "저장", False),
            "파일 첨부 버튼 눌러줘": ("attach", "파일 첨부", False),
            "보고서 파일 열어줘": ("open", "보고서 파일", False),
            "이거 삭제해줘": ("delete", "이거", True),
            "공유": ("share", "공유", True),
            "뒤로": ("back", "뒤로", False),
            "무제 폴더 꺼줘": ("close", "무제 폴더", True),
            "무제 폴더 닫아줘": ("close", "무제 폴더", True),
            "현재 창 끄기": ("close", "현재 창", True),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                parsed = ta.parse_short_command(text)
                self.assertEqual(
                    (parsed.action, parsed.normalized_target, parsed.requires_confirmation),
                    expected,
                )

    def test_spatial_hints_and_ordinals(self):
        left = ta.parse_short_command("왼쪽 거")
        self.assertEqual(left.spatial_hint, ta.SpatialHint.LEFT)
        self.assertIsNone(left.normalized_target)
        self.assertEqual(ta.parse_short_command("두 번째").ordinal, 2)
        self.assertEqual(ta.parse_short_command("3번 선택").ordinal, 3)
        self.assertEqual(ta.parse_short_command("first").ordinal, 1)
        self.assertEqual(ta.parse_short_command("choose the second one").ordinal, 2)
        self.assertEqual(ta.parse_short_command("third option please").ordinal, 3)

    def test_english_spatial_words_require_word_boundaries(self):
        desktop = ta.parse_short_command("open desktop")
        top = ta.parse_short_command("open the top folder")

        self.assertIsNone(desktop.spatial_hint)
        self.assertEqual(desktop.normalized_target, "desktop")
        self.assertEqual(top.spatial_hint, ta.SpatialHint.UP)

    def test_confirmation_and_cancel_are_control_commands(self):
        confirm = ta.parse_short_command("확인")
        cancel = ta.parse_short_command("취소")
        self.assertEqual(confirm.action, "confirm")
        self.assertEqual(cancel.action, "cancel")
        self.assertFalse(confirm.requires_confirmation)
        self.assertFalse(cancel.requires_confirmation)

    def test_action_word_inside_filename_does_not_override_terminal_open(self):
        for text in (
            "저장계획.pdf 파일 열어줘",
            "삭제목록.txt 파일 열어줘",
        ):
            with self.subTest(text=text):
                parsed = ta.parse_short_command(text)
                self.assertEqual(parsed.action, "open")
                self.assertFalse(parsed.requires_confirmation)

    def test_cursor_bound_file_phrases_do_not_become_literal_names(self):
        for text in (
            "이 폴더 열어줘",
            "이 폴더를 열어줘",
            "이 파일 선택해줘",
            "이 파일을 선택해줘",
            "해당 파일을 열어줘",
            "커서 주변 항목 눌러줘",
            # Common VoiceHelper rendering of spoken "이 폴더".
            "이제 폴더 열어줘",
            "이제 폴더를 열어줘",
        ):
            with self.subTest(text=text):
                parsed = ta.parse_short_command(text)
                self.assertIsNone(parsed.normalized_target)

        named = ta.parse_short_command("이제 작업 폴더 열어줘")
        self.assertEqual(named.normalized_target, "이제 작업 폴더")


def candidate(candidate_id, title, bounds, role="AXButton"):
    return ta.UIElementCandidate(candidate_id, role, title, bounds, ("AXPress",))


class RankingTests(unittest.TestCase):
    def test_point_to_rectangle_distance_not_center_distance(self):
        self.assertEqual(ta.point_to_rect_distance((20, 20), (0, 0, 100, 50)), 0)
        self.assertEqual(ta.point_to_rect_distance((110, 20), (0, 0, 100, 50)), 10)

    def test_full_score_uses_documented_weights(self):
        command = ta.parse_short_command("저장")
        target = candidate("A00", "저장", (0, 0, 20, 20))
        trail = ta.TrajectorySnapshot(
            1.0, 1.0, (ta.CursorPoint(1.0, 10, 10),)
        )

        ranked = ta.rank_candidates(command, (target,), (10, 10), trail).ranked[0]

        self.assertEqual(ranked.command_match, 1.0)
        self.assertEqual(ranked.trajectory_match, 1.0)
        self.assertEqual(ranked.current_proximity, 1.0)
        self.assertEqual(ranked.score, 1.0)

    def test_file_type_suffix_and_one_character_asr_slip_match_ax_label(self):
        typed = ta.parse_short_command("Intro to DS 폴더 열어줘")
        folder = candidate(
            "A00", "Intro to DS", (0, 0, 20, 20), role="AXImage"
        )
        self.assertGreaterEqual(
            ta.candidate_command_match(typed, folder, (10, 10)),
            0.90,
        )

        slipped = ta.parse_short_command("무재 폴더 열어줘")
        untitled = candidate(
            "A01", "무제 폴더", (0, 0, 20, 20), role="AXImage"
        )
        self.assertGreaterEqual(
            ta.candidate_command_match(slipped, untitled, (10, 10)),
            0.80,
        )

    def test_korean_turn_on_phrase_is_a_folder_open_action(self):
        parsed = ta.parse_short_command("무제 폴더 켜줘")

        self.assertEqual(parsed.action, "open")
        self.assertEqual(parsed.normalized_target, "무제 폴더")

        desktop = ta.parse_short_command(
            "바탕화면에서 무제 폴더 켜줘"
        )
        self.assertEqual(desktop.action, "open")
        self.assertEqual(desktop.normalized_target, "무제 폴더")

    def test_named_target_never_matches_generic_action_button(self):
        command = ta.parse_short_command("Intro to DS 폴더 열어줘")
        for title in ("Open", "열기", ""):
            with self.subTest(title=title):
                generic = candidate("A09", title, (0, 0, 20, 20))
                self.assertEqual(
                    ta.candidate_command_match(command, generic, (10, 10)),
                    0.0,
                )

    def test_deictic_folder_at_cursor_is_actionable(self):
        command = ta.parse_short_command("이 폴더 열어줘")
        folder = candidate(
            "A00", "무제 폴더", (0, 0, 20, 20), role="AXImage"
        )
        trail = ta.TrajectorySnapshot(
            1.0, 1.0, (ta.CursorPoint(1.0, 10, 10),)
        )

        decision = ta.rank_candidates(command, (folder,), (10, 10), trail)

        self.assertEqual(decision.status, "selected")
        self.assertEqual(decision.selected.candidate.candidate_id, "A00")

    def test_trajectory_recovers_passed_target_and_abc_predictions_differ(self):
        command = ta.parse_short_command("저장")
        passed = candidate("A00", "저장", (0, 0, 20, 20))
        current_nearest = candidate("A01", "저장", (95, 0, 20, 20))
        trail = ta.TrajectorySnapshot(
            1.0, 1.0, (ta.CursorPoint(0.8, 10, 10),)
        )

        decision = ta.rank_candidates(
            command,
            (passed, current_nearest),
            (105, 10),
            trail,
            min_margin=0.10,
        )
        predictions = ta.predict_abc(
            command, (passed, current_nearest), (105, 10), trail
        )

        self.assertEqual(decision.selected.candidate.candidate_id, "A00")
        self.assertEqual(predictions.baseline_a_nearest, "A01")
        self.assertEqual(predictions.baseline_b_command_current, "A01")
        self.assertEqual(predictions.proposed_c_trajectory, "A00")

    def test_small_margin_returns_top_three_without_auto_selection(self):
        command = ta.parse_short_command("저장")
        candidates = (
            candidate("A00", "저장", (-30, 0, 20, 20)),
            candidate("A01", "저장", (10, 0, 20, 20)),
            candidate("A02", "Save", (50, 0, 20, 20)),
        )

        decision = ta.rank_candidates(command, candidates, (10, 10))

        self.assertEqual(decision.status, "ambiguous")
        self.assertIsNone(decision.selected)
        self.assertLessEqual(len(decision.choices), 3)

    def test_spatial_hint_penalizes_wrong_side(self):
        command = ta.parse_short_command("오른쪽 거")
        left = candidate("A00", "", (-100, 0, 20, 20))
        right = candidate("A01", "", (80, 0, 20, 20))

        ranked = ta.rank_candidates(
            command, (left, right), (0, 10), min_score=0, min_margin=0
        ).ranked

        self.assertEqual(ranked[0].candidate.candidate_id, "A01")
        self.assertGreater(ranked[0].command_match, ranked[1].command_match)

    def test_baseline_b_excludes_candidates_outside_current_radius(self):
        command = ta.parse_short_command("저장")
        far_exact = candidate("A00", "저장", (500, 0, 20, 20))
        near_other = candidate("A01", "공유", (10, 0, 20, 20))

        predictions = ta.predict_abc(
            command,
            (far_exact, near_other),
            (0, 10),
            current_distance_limit=100,
        )

        self.assertEqual(predictions.baseline_b_command_current, "A01")


class FakeIdentity:
    def __init__(self, token, fake_hash=1):
        self.token = token
        self.fake_hash = fake_hash

    def same_element(self, other):
        return isinstance(other, FakeIdentity) and self.token == other.token


class FakeAXAdapter:
    def __init__(self, results):
        self.results = results
        self.calls = []
        self.closed = False

    def lookup_actionable(
        self, point, *, command, expected_pid, max_parent_depth
    ):
        self.calls.append((point, command, expected_pid, max_parent_depth))
        result = self.results.get(tuple(point))
        if isinstance(result, Exception):
            raise result
        return result

    @staticmethod
    def same_identity(left, right):
        return left.same_element(right)

    def close(self):
        self.closed = True


def ax_hit(
    token,
    *,
    title="저장",
    bounds=(10, 10, 30, 20),
    pid=10,
    enabled=True,
    identity=True,
):
    return ta.AXElementSnapshot(
        FakeIdentity(token) if identity else None,
        pid,
        "AXButton",
        title,
        bounds,
        ("AXPress",),
        enabled,
    )


class AXCollectorTests(unittest.TestCase):
    def test_merges_repeated_identity_and_sample_sources(self):
        first = ax_hit("same")
        second = ax_hit("same")
        adapter = FakeAXAdapter({(1, 1): first, (2, 2): second})
        collector = ta.AXCandidateCollector(adapter)
        samples = (
            ta.AXSamplePoint(1, 1, frozenset({"trajectory"})),
            ta.AXSamplePoint(2, 2, frozenset({"grid"})),
        )

        result = collector.collect(samples, command="저장", expected_pid=10)

        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(
            result.candidates[0].sample_sources,
            frozenset({"trajectory", "grid"}),
        )
        self.assertEqual(adapter.calls[0][3], 5)

    def test_does_not_merge_distinct_identities_with_same_hash(self):
        adapter = FakeAXAdapter({
            (1, 1): ax_hit("first"),
            (2, 2): ax_hit("second"),
        })
        collector = ta.AXCandidateCollector(adapter)

        result = collector.collect(
            (ta.AXSamplePoint(1, 1), ta.AXSamplePoint(2, 2)),
            command="저장",
            expected_pid=10,
        )

        self.assertEqual(len(result.candidates), 2)

    def test_fallback_fingerprint_deduplicates_only_identityless_hits(self):
        adapter = FakeAXAdapter({
            (1, 1): ax_hit("ignored", identity=False),
            (2, 2): ax_hit("ignored", identity=False),
        })
        result = ta.AXCandidateCollector(adapter).collect(
            (ta.AXSamplePoint(1, 1), ta.AXSamplePoint(2, 2)),
            command="저장",
        )
        self.assertEqual(len(result.candidates), 1)

    def test_filters_disabled_wrong_pid_invalid_and_offscreen_hits(self):
        adapter = FakeAXAdapter({
            (1, 1): ax_hit("disabled", enabled=False),
            (2, 2): ax_hit("pid", pid=99),
            (3, 3): ax_hit("zero", bounds=(0, 0, 0, 10)),
            (4, 4): ax_hit("off", bounds=(500, 500, 20, 20)),
            (5, 5): ax_hit("ok", bounds=(20, 20, 20, 20)),
            (6, 6): RuntimeError("one bad AX point"),
        })
        collector = ta.AXCandidateCollector(
            adapter, screen_bounds=(0, 0, 200, 200)
        )
        samples = tuple(ta.AXSamplePoint(i, i) for i in range(1, 7))

        result = collector.collect(samples, command="저장", expected_pid=10)

        self.assertEqual([item.title for item in result.candidates], ["저장"])
        self.assertEqual(result.error_count, 1)
        self.assertEqual(result.queried_points, 6)

    def test_common_deadline_stops_collection(self):
        class StepClock:
            def __init__(self):
                self.value = -0.2

            def __call__(self):
                self.value += 0.2
                return self.value

        adapter = FakeAXAdapter({
            (1, 1): ax_hit("one"),
            (2, 2): ax_hit("two"),
            (3, 3): ax_hit("three"),
        })
        collector = ta.AXCandidateCollector(
            adapter, max_seconds=0.55, clock=StepClock()
        )

        result = collector.collect(
            tuple(ta.AXSamplePoint(i, i) for i in range(1, 4)),
            command="저장",
        )

        self.assertTrue(result.timed_out)
        self.assertEqual(result.queried_points, 2)


class PendingInteractionTests(unittest.TestCase):
    def setUp(self):
        self.first = candidate("A00", "저장", (0, 0, 20, 20))
        self.second = candidate("A01", "공유", (30, 0, 20, 20))

    @staticmethod
    def ranked(item, score):
        return ta.RankedCandidate(item, 1, 1, 1, 0, 0, score)

    def test_safe_clear_selection_is_immediately_ready(self):
        machine = ta.PendingInteractionMachine()
        decision = ta.RankDecision(
            "selected", (self.ranked(self.first, 1),), self.ranked(self.first, 1)
        )

        transition = machine.offer(ta.parse_short_command("저장"), decision, now=1)

        self.assertEqual(transition.status, "ready")
        self.assertIs(transition.candidate, self.first)
        self.assertEqual(machine.state, ta.PendingState.IDLE)

    def test_risky_selection_requires_explicit_confirmation(self):
        machine = ta.PendingInteractionMachine()
        ranked = self.ranked(self.second, 1)
        transition = machine.offer(
            ta.parse_short_command("공유"),
            ta.RankDecision("selected", (ranked,), ranked),
            now=1,
        )
        self.assertEqual(transition.status, "confirmation_required")

        ready = machine.handle(ta.parse_short_command("확인"), now=2)

        self.assertEqual(ready.status, "ready")
        self.assertIs(ready.candidate, self.second)
        self.assertEqual(machine.state, ta.PendingState.IDLE)

    def test_ambiguous_choice_then_confirmation_and_cancel(self):
        machine = ta.PendingInteractionMachine()
        choices = (self.ranked(self.first, .8), self.ranked(self.second, .79))
        offered = machine.offer(
            ta.parse_short_command("공유"),
            ta.RankDecision("ambiguous", choices, choices=choices),
            now=1,
        )
        self.assertEqual(offered.status, "choice_required")

        chosen = machine.handle(ta.parse_short_command("2번"), now=2)
        self.assertEqual(chosen.status, "confirmation_required")
        self.assertIs(chosen.candidate, self.second)

        cancelled = machine.handle(ta.parse_short_command("취소"), now=3)
        self.assertEqual(cancelled.status, "cancelled")
        self.assertEqual(machine.state, ta.PendingState.IDLE)

    def test_invalid_choice_keeps_pending_and_ttl_expires(self):
        machine = ta.PendingInteractionMachine(choice_ttl=1)
        choices = (self.ranked(self.first, .8),)
        machine.offer(
            ta.parse_short_command("저장"),
            ta.RankDecision("ambiguous", choices, choices=choices),
            now=10,
        )
        invalid = machine.handle(ta.parse_short_command("3번"), now=10.5)
        self.assertEqual(invalid.status, "invalid_choice")
        self.assertEqual(machine.state, ta.PendingState.CHOICE)

        expired = machine.handle(ta.parse_short_command("1번"), now=11)
        self.assertEqual(expired.status, "expired")
        self.assertEqual(machine.state, ta.PendingState.IDLE)


class PrivacyLoggerTests(unittest.TestCase):
    def test_logger_is_0600_bounded_and_does_not_store_raw_command(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "logs" / "interactions.jsonl"
            logger = ta.PrivacyJSONLLogger(path)
            secret = "급여명세서-아주민감한파일.pdf 열어줘"
            record = ta.InteractionLogRecord(
                timestamp=123.5,
                application="com.apple.finder",
                command=secret,
                command_action="open",
                candidate_count=2,
                selected_role="AXRow" * 30,
                selected_title="x" * 200,
                top_score=1.2,
                second_score=-1,
                used_trajectory=True,
                result="ready",
                latency_ms=700000,
                prediction_a="A00",
                prediction_b="A01",
                prediction_c="A00",
            )

            logger.log(record)

            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn(secret, raw)
            payload = json.loads(raw)
            self.assertNotIn("command_digest", payload)
            self.assertEqual(payload["command_length"], len(secret))
            self.assertNotIn("selected_title", payload)
            self.assertEqual(payload["selected_title_length"], 200)
            self.assertEqual(payload["top_score"], 1.0)
            self.assertEqual(payload["second_score"], 0.0)
            self.assertEqual(payload["latency_ms"], 600000.0)

    def test_existing_permissive_file_is_tightened_and_records_append(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "interactions.jsonl"
            path.write_text("", encoding="utf-8")
            os.chmod(path, 0o644)
            logger = ta.PrivacyJSONLLogger(path)
            record = ta.InteractionLogRecord(
                1, "app", "저장", "save", 1, result="ready"
            )

            logger.log(record)
            logger.log(record)

            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 2)

    def test_result_text_is_canonicalized_and_log_rotates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "interactions.jsonl"
            logger = ta.PrivacyJSONLLogger(path)
            logger._MAX_FILE_BYTES = 320
            secret = "/Users/name/Desktop/private-report.pdf"
            for index in range(12):
                logger.log(
                    ta.InteractionLogRecord(
                        index,
                        "app",
                        "명령",
                        "open",
                        1,
                        result=secret,
                    )
                )
            combined = "".join(
                candidate.read_text(encoding="utf-8")
                for candidate in path.parent.glob("interactions.jsonl*")
            )
            self.assertNotIn(secret, combined)
            self.assertIn('"result":"failed"', combined)
            self.assertTrue(
                path.with_name(path.name + ".1").is_file()
            )
            self.assertFalse(
                path.with_name(path.name + ".3").exists()
            )


if __name__ == "__main__":
    unittest.main()
