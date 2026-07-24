import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import evaluate_intent_trials as evaluator


def overshoot_trial():
    return {
        "trial_id": "overshoot-1",
        "application_name": "Finder",
        "ground_truth_id": "save",
        "command_normalized": "저장",
        "current_cursor": [150, 100],
        "trajectory": [[90, 100], [100, 100], [110, 100]],
        "overshoot": True,
        "candidates": [
            {
                "id": "save",
                "title": "저장",
                "role": "AXButton",
                "frame": [95, 95, 10, 10],
                "command_match": 0.7,
            },
            {
                "id": "nearby-save",
                "title": "저장 옵션",
                "role": "AXButton",
                "frame": [145, 95, 10, 10],
                "command_match": 0.7,
            },
        ],
        "measurements": {
            "A": {"selection_time_ms": 1000, "latency_ms": 10, "reselection_count": 2},
            "B": {"selection_time_ms": 900, "latency_ms": 20, "reselection_count": 1},
            "C": {"selection_time_ms": 700, "latency_ms": 30, "reselection_count": 0},
        },
    }


class GeometryAndScoringTests(unittest.TestCase):
    def test_point_to_rectangle_distance_is_zero_inside_and_correct_outside(self):
        frame = (10.0, 10.0, 20.0, 20.0)
        self.assertEqual(evaluator.point_to_rect_distance((15.0, 15.0), frame), 0.0)
        self.assertEqual(evaluator.point_to_rect_distance((5.0, 20.0), frame), 5.0)
        self.assertAlmostEqual(
            evaluator.point_to_rect_distance((4.0, 2.0), frame), 10.0
        )

    def test_trajectory_recovers_target_that_a_and_b_miss(self):
        report = evaluator.evaluate_trials([overshoot_trial()])

        self.assertEqual(report["predictions"]["A"][0]["selected_id"], "nearby-save")
        self.assertEqual(report["predictions"]["B"][0]["selected_id"], "nearby-save")
        self.assertEqual(report["predictions"]["C"][0]["selected_id"], "save")
        self.assertEqual(report["strategies"]["A"]["success_rate"], 0.0)
        self.assertEqual(report["strategies"]["C"]["success_rate"], 1.0)
        self.assertEqual(report["strategies"]["C"]["overshoot_recovery_rate"], 1.0)
        self.assertEqual(
            report["comparisons"]["C_minus_A_overshoot_recovery_rate"], 1.0
        )

    def test_b_excludes_candidates_outside_fixed_current_radius(self):
        trial = overshoot_trial()
        trial["search_radius"] = 20
        trial["candidates"] = [trial["candidates"][0]]
        validated = evaluator._validated_trial(trial, 1)

        prediction = evaluator.predict_trial(validated, "B")

        self.assertIsNone(prediction.selected_id)
        self.assertFalse(prediction.wrong_execution)

    def test_missing_command_match_uses_small_synonym_matcher(self):
        trial = overshoot_trial()
        trial["command_normalized"] = "세이브"
        candidate = dict(trial["candidates"][0])
        candidate.pop("command_match")

        self.assertEqual(evaluator.command_match(trial, candidate), 0.9)

    def test_equal_scores_keep_input_order_for_reproducibility(self):
        trial = overshoot_trial()
        trial["current_cursor"] = [125, 100]
        trial["trajectory"] = []
        trial["candidates"][0]["frame"] = [115, 95, 10, 10]
        trial["candidates"][1]["frame"] = [125, 95, 10, 10]
        validated = evaluator._validated_trial(trial, 1)

        prediction = evaluator.predict_trial(validated, "A")

        self.assertEqual(prediction.selected_id, "save")


class AggregationTests(unittest.TestCase):
    def test_observed_time_latency_and_reselection_are_aggregated_per_strategy(self):
        report = evaluator.evaluate_trials([overshoot_trial()])

        self.assertEqual(report["strategies"]["A"]["average_selection_time_ms"], 1000)
        self.assertEqual(report["strategies"]["B"]["average_latency_ms"], 20)
        self.assertEqual(report["strategies"]["A"]["total_reselections"], 2)
        self.assertEqual(report["strategies"]["C"]["wrong_execution_count"], 0)

    def test_zero_denominators_and_missing_times_become_none(self):
        trial = overshoot_trial()
        trial["overshoot"] = False
        trial.pop("measurements")
        report = evaluator.evaluate_trials([trial])

        for strategy in evaluator.STRATEGIES:
            self.assertIsNone(report["strategies"][strategy]["overshoot_recovery_rate"])
            self.assertIsNone(report["strategies"][strategy]["average_selection_time_ms"])
            self.assertEqual(report["strategies"][strategy]["selection_time_sample_count"], 0)
        self.assertIsNone(
            report["comparisons"]["C_minus_A_overshoot_recovery_rate"]
        )

    def test_empty_dataset_is_valid_and_has_no_division_errors(self):
        report = evaluator.evaluate_trials([])

        self.assertEqual(report["trial_count"], 0)
        for strategy in evaluator.STRATEGIES:
            self.assertIsNone(report["strategies"][strategy]["success_rate"])
            self.assertIsNone(report["strategies"][strategy]["average_latency_ms"])

    def test_manual_verification_counts_distinct_verified_apps(self):
        trials = []
        for application_name in ("Finder", "Finder", "Safari", "메모"):
            trial = overshoot_trial()
            trial["trial_id"] = f"manual-{len(trials)}"
            trial["application_name"] = application_name
            trial["manual_verified"] = True
            trials.append(trial)
        unverified = overshoot_trial()
        unverified["trial_id"] = "calculator-unverified"
        unverified["application_name"] = "계산기"
        trials.append(unverified)

        coverage = evaluator.evaluate_trials(trials)["manual_verification"]

        self.assertEqual(coverage["verified_trial_count"], 4)
        self.assertEqual(coverage["verified_application_count"], 3)
        self.assertTrue(coverage["minimum_three_apps_met"])


class InputOutputTests(unittest.TestCase):
    def test_load_jsonl_ignores_blank_lines_and_comments(self):
        stream = io.StringIO("\n# fixture\n" + json.dumps(overshoot_trial()) + "\n")

        trials = evaluator.load_jsonl(stream)

        self.assertEqual(len(trials), 1)

    def test_invalid_json_reports_source_line(self):
        with self.assertRaisesRegex(evaluator.TrialFormatError, "line 2"):
            evaluator.load_jsonl(io.StringIO("\n{bad}\n"))

    def test_duplicate_candidate_ids_are_rejected(self):
        trial = overshoot_trial()
        trial["candidates"][1]["id"] = "save"

        with self.assertRaisesRegex(evaluator.TrialFormatError, "duplicate id"):
            evaluator.evaluate_trials([trial])

    def test_markdown_marks_unavailable_denominators_as_na(self):
        trial = overshoot_trial()
        trial["overshoot"] = False
        trial.pop("measurements")

        markdown = evaluator.render_markdown(evaluator.evaluate_trials([trial]))

        self.assertIn("지나침 복구율", markdown)
        self.assertIn("N/A", markdown)
        self.assertIn("C - A", markdown)

    def test_cli_writes_valid_json_report(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "trials.jsonl"
            output_path = Path(directory) / "report.json"
            input_path.write_text(
                json.dumps(overshoot_trial(), ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            return_code = evaluator.main(
                [str(input_path), "--format", "json", "--output", str(output_path)]
            )

            self.assertEqual(return_code, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["trial_count"], 1)
            self.assertEqual(report["strategies"]["C"]["success_count"], 1)

    def test_cli_bad_input_returns_two_without_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "bad.jsonl"
            input_path.write_text("not-json\n", encoding="utf-8")
            stderr = io.StringIO()

            with redirect_stderr(stderr):
                return_code = evaluator.main([str(input_path)])

            self.assertEqual(return_code, 2)
            self.assertIn("평가 실패", stderr.getvalue())

    def test_cli_stdout_markdown(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "trials.jsonl"
            input_path.write_text(json.dumps(overshoot_trial()) + "\n", encoding="utf-8")
            stdout = io.StringIO()

            with redirect_stdout(stdout):
                return_code = evaluator.main([str(input_path)])

            self.assertEqual(return_code, 0)
            self.assertIn("커서 의도 선택 A/B/C 평가", stdout.getvalue())


class ProductionAdapterTests(unittest.TestCase):
    def test_optional_production_ranker_is_used_for_c_only(self):
        fake_module = mock.Mock()
        fake_module.rank_evaluation_trial.return_value = {
            "selected_id": "save",
            "score": 0.88,
        }
        validated = evaluator._validated_trial(overshoot_trial(), 1)

        with mock.patch.object(evaluator.importlib, "import_module", return_value=fake_module):
            prediction = evaluator.predict_trial(
                validated, "C", use_production_ranker=True
            )

        self.assertEqual(prediction.selected_id, "save")
        self.assertEqual(prediction.score, 0.88)
        self.assertTrue(prediction.used_production_ranker)
        fake_module.rank_evaluation_trial.assert_called_once()

    def test_current_project_primitives_are_a_supported_fallback(self):
        validated = evaluator._validated_trial(overshoot_trial(), 1)

        prediction = evaluator.predict_trial(
            validated, "C", use_production_ranker=True
        )

        self.assertEqual(prediction.selected_id, "save")
        self.assertTrue(prediction.used_production_ranker)
        self.assertGreater(prediction.score, 0.0)


if __name__ == "__main__":
    unittest.main()
