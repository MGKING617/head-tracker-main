#!/usr/bin/env python3
"""Offline A/B/C evaluator for cursor-intent selection trials.

The input is JSONL: one object per annotated trial.  A minimal trial is::

    {
      "trial_id": "finder-overshoot-01",
      "ground_truth_id": "save",
      "command_normalized": "저장",
      "current_cursor": [150, 100],
      "trajectory": [[90, 100], [100, 100], [110, 100]],
      "overshoot": true,
      "candidates": [
        {"id": "save", "title": "저장", "role": "AXButton",
         "frame": [95, 95, 10, 10], "command_match": 1.0}
      ],
      "measurements": {
        "C": {"selection_time_ms": 740, "latency_ms": 31,
              "reselection_count": 0}
      }
    }

Candidate ``frame`` values use macOS logical screen coordinates ``[x, y, w, h]``.
``command_match`` is optional; when absent, a deliberately small synonym/string
matcher derives it from the command and candidate label.  The evaluator never
stores images, audio, or full accessibility trees.

Strategies:

* A: candidate with the shortest current-cursor-to-rectangle distance.
* B: candidates inside the current fixed radius, scored with command (0.70)
  and current proximity (0.30).
* C: all supplied current/path candidates, using the specification's exact
  0.55 command + 0.30 trajectory + 0.15 current formula.

For optional production integration, ``--production-ranker`` looks for a
``trajectory_assistant.rank_evaluation_trial(trial, strategy="C")`` function.
It may return a candidate id, a mapping containing ``selected_id``, or an
ordered sequence whose first item contains ``candidate_id``/``id``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TextIO
import unicodedata


STRATEGIES = ("A", "B", "C")
DEFAULT_CURRENT_DISTANCE_LIMIT = 180.0
DEFAULT_TRAJECTORY_DISTANCE_LIMIT = 90.0


class TrialFormatError(ValueError):
    """Raised when an input line cannot be evaluated safely."""


@dataclass(frozen=True)
class Prediction:
    trial_id: str
    strategy: str
    selected_id: str | None
    ground_truth_id: str
    correct: bool
    wrong_execution: bool
    overshoot: bool
    score: float | None
    computation_latency_ms: float
    latency_ms: float
    selection_time_ms: float | None
    reselection_count: int
    used_production_ranker: bool = False


def _finite_number(value: Any, *, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TrialFormatError(f"{field}: finite number required") from exc
    if not math.isfinite(number):
        raise TrialFormatError(f"{field}: finite number required")
    return number


def _nonnegative_number(value: Any, *, field: str) -> float:
    number = _finite_number(value, field=field)
    if number < 0:
        raise TrialFormatError(f"{field}: non-negative number required")
    return number


def _point(value: Any, *, field: str) -> tuple[float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise TrialFormatError(f"{field}: [x, y] required")
    return (
        _finite_number(value[0], field=f"{field}[0]"),
        _finite_number(value[1], field=f"{field}[1]"),
    )


def _frame(candidate: Mapping[str, Any], *, index: int) -> tuple[float, float, float, float]:
    value = candidate.get("frame", candidate.get("frame_screen"))
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 4:
        raise TrialFormatError(f"candidates[{index}].frame: [x, y, width, height] required")
    x = _finite_number(value[0], field=f"candidates[{index}].frame[0]")
    y = _finite_number(value[1], field=f"candidates[{index}].frame[1]")
    width = _finite_number(value[2], field=f"candidates[{index}].frame[2]")
    height = _finite_number(value[3], field=f"candidates[{index}].frame[3]")
    if width <= 0 or height <= 0:
        raise TrialFormatError(f"candidates[{index}].frame: positive width and height required")
    return x, y, width, height


def point_to_rect_distance(
    point: tuple[float, float], frame: tuple[float, float, float, float]
) -> float:
    """Euclidean distance from a point to a rectangle (zero when inside)."""

    px, py = point
    x, y, width, height = frame
    dx = max(x - px, 0.0, px - (x + width))
    dy = max(y - py, 0.0, py - (y + height))
    return math.hypot(dx, dy)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _proximity(distance: float, limit: float) -> float:
    if limit <= 0:
        return 1.0 if distance <= 0 else 0.0
    return _clamp01(1.0 - (distance / limit))


_SYNONYM_GROUPS = (
    ("저장", "세이브", "save"),
    ("전송", "보내", "보내기", "send"),
    ("닫기", "꺼", "창닫아", "close"),
    ("첨부", "파일붙여", "attach"),
    ("검색", "찾기", "search"),
    ("열기", "열어", "open"),
    ("공유", "share"),
    ("뒤로", "back"),
)


def _normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(character for character in text if character.isalnum())


def _derived_command_match(command: str, candidate: Mapping[str, Any]) -> float:
    labels = [
        candidate.get("title"),
        candidate.get("label"),
        candidate.get("identifier"),
        candidate.get("value"),
    ]
    command_key = _normalize_text(command)
    label_keys = tuple(key for key in (_normalize_text(label) for label in labels) if key)
    if not command_key or not label_keys:
        return 0.0
    if command_key in label_keys:
        return 1.0
    for group in _SYNONYM_GROUPS:
        normalized_group = tuple(_normalize_text(item) for item in group)
        command_has_group = any(item and item in command_key for item in normalized_group)
        label_has_group = any(any(item and item in label for item in normalized_group) for label in label_keys)
        if command_has_group and label_has_group:
            return 0.9
    if any(
        (len(label) >= 2 and label in command_key)
        or (len(command_key) >= 2 and command_key in label)
        for label in label_keys
    ):
        return 0.7
    role = _normalize_text(candidate.get("role"))
    if ("버튼" in command_key or "button" in command_key) and "button" in role:
        return 0.4
    return 0.0


def command_match(trial: Mapping[str, Any], candidate: Mapping[str, Any]) -> float:
    if "command_match" in candidate:
        return _clamp01(_finite_number(candidate["command_match"], field="candidate.command_match"))
    command = trial.get("command_normalized", trial.get("command_raw", ""))
    return _derived_command_match(str(command), candidate)


def _candidate_id(candidate: Mapping[str, Any], *, index: int) -> str:
    value = candidate.get("id", candidate.get("candidate_id"))
    if not isinstance(value, str) or not value.strip():
        raise TrialFormatError(f"candidates[{index}].id: non-empty string required")
    return value.strip()


def _validated_trial(trial: Mapping[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(trial, Mapping):
        raise TrialFormatError(f"trial {index}: JSON object required")
    trial_id = str(trial.get("trial_id", f"trial-{index:04d}"))
    ground_truth = trial.get("ground_truth_id", trial.get("target_id"))
    if not isinstance(ground_truth, str) or not ground_truth.strip():
        raise TrialFormatError(f"{trial_id}.ground_truth_id: non-empty string required")
    current = _point(trial.get("current_cursor"), field=f"{trial_id}.current_cursor")
    raw_trajectory = trial.get("trajectory", ())
    if not isinstance(raw_trajectory, Sequence) or isinstance(raw_trajectory, (str, bytes)):
        raise TrialFormatError(f"{trial_id}.trajectory: array of [x, y] required")
    trajectory = tuple(
        _point(item, field=f"{trial_id}.trajectory[{point_index}]")
        for point_index, item in enumerate(raw_trajectory)
    )
    raw_candidates = trial.get("candidates")
    if not isinstance(raw_candidates, Sequence) or isinstance(raw_candidates, (str, bytes)):
        raise TrialFormatError(f"{trial_id}.candidates: array required")
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for candidate_index, raw_candidate in enumerate(raw_candidates):
        if not isinstance(raw_candidate, Mapping):
            raise TrialFormatError(f"{trial_id}.candidates[{candidate_index}]: object required")
        candidate = dict(raw_candidate)
        identifier = _candidate_id(candidate, index=candidate_index)
        if identifier in seen_ids:
            raise TrialFormatError(f"{trial_id}.candidates: duplicate id {identifier!r}")
        seen_ids.add(identifier)
        candidate["id"] = identifier
        candidate["frame"] = _frame(candidate, index=candidate_index)
        candidates.append(candidate)
    result = dict(trial)
    result.update(
        trial_id=trial_id,
        ground_truth_id=ground_truth.strip(),
        current_cursor=current,
        trajectory=trajectory,
        candidates=tuple(candidates),
    )
    return result


def _measurement(trial: Mapping[str, Any], strategy: str, field: str) -> Any:
    measurements = trial.get("measurements", trial.get("observed", {}))
    if isinstance(measurements, Mapping):
        strategy_values = measurements.get(strategy, measurements.get(strategy.lower(), {}))
        if isinstance(strategy_values, Mapping) and field in strategy_values:
            return strategy_values[field]
    return trial.get(field)


def _is_overshoot(trial: Mapping[str, Any]) -> bool:
    if "overshoot" in trial:
        return bool(trial["overshoot"])
    target = next(
        (candidate for candidate in trial["candidates"] if candidate["id"] == trial["ground_truth_id"]),
        None,
    )
    if target is None or not trial["trajectory"]:
        return False
    current_distance = point_to_rect_distance(trial["current_cursor"], target["frame"])
    path_distance = min(point_to_rect_distance(point, target["frame"]) for point in trial["trajectory"])
    return path_distance == 0.0 and current_distance > 0.0


def _score_candidates(trial: Mapping[str, Any], strategy: str) -> list[tuple[float, int, str]]:
    current_limit = _nonnegative_number(
        trial.get("current_distance_limit", trial.get("search_radius", DEFAULT_CURRENT_DISTANCE_LIMIT)),
        field=f"{trial['trial_id']}.current_distance_limit",
    )
    trajectory_limit = _nonnegative_number(
        trial.get("trajectory_distance_limit", DEFAULT_TRAJECTORY_DISTANCE_LIMIT),
        field=f"{trial['trial_id']}.trajectory_distance_limit",
    )
    scored: list[tuple[float, int, str]] = []
    for index, candidate in enumerate(trial["candidates"]):
        current_distance = point_to_rect_distance(trial["current_cursor"], candidate["frame"])
        current_score = _proximity(current_distance, current_limit)
        command_score = command_match(trial, candidate)
        if trial["trajectory"]:
            trajectory_distance = min(
                point_to_rect_distance(point, candidate["frame"])
                for point in trial["trajectory"]
            )
            trajectory_score = _proximity(trajectory_distance, trajectory_limit)
        else:
            trajectory_score = 0.0
        if strategy == "A":
            # Monotonic with distance while keeping the reported value in 0..1.
            score = 1.0 / (1.0 + current_distance)
        elif strategy == "B":
            if current_distance > current_limit:
                continue
            score = 0.70 * command_score + 0.30 * current_score
        elif strategy == "C":
            score = 0.55 * command_score + 0.30 * trajectory_score + 0.15 * current_score
        else:
            raise ValueError(f"unknown strategy: {strategy}")
        scored.append((score, index, candidate["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored


def _extract_production_selection(result: Any) -> tuple[str | None, float | None]:
    if result is None:
        return None, None
    if isinstance(result, str):
        return result, None
    if isinstance(result, Mapping):
        identifier = result.get("selected_id", result.get("candidate_id", result.get("id")))
        score = result.get("score")
        return (str(identifier) if identifier is not None else None,
                float(score) if score is not None else None)
    if isinstance(result, Sequence) and not isinstance(result, (str, bytes)):
        if not result:
            return None, None
        return _extract_production_selection(result[0])
    identifier = getattr(result, "candidate_id", getattr(result, "id", None))
    score = getattr(result, "score", None)
    return (str(identifier) if identifier is not None else None,
            float(score) if score is not None else None)


def _production_prediction(trial: Mapping[str, Any], strategy: str) -> tuple[str | None, float | None]:
    try:
        module = importlib.import_module("trajectory_assistant")
    except (ImportError, ModuleNotFoundError) as exc:
        raise TrialFormatError(
            "--production-ranker requested, but trajectory_assistant is unavailable"
        ) from exc
    ranker = getattr(module, "rank_evaluation_trial", None)
    if callable(ranker):
        return _extract_production_selection(ranker(dict(trial), strategy=strategy))

    # Adapter for the project's public primitive API.  Keeping this here makes
    # the evaluator useful before a convenience adapter is added to production.
    required = (
        "parse_short_command",
        "UIElementCandidate",
        "CursorPoint",
        "TrajectorySnapshot",
        "rank_candidates",
    )
    if not all(callable(getattr(module, name, None)) for name in required):
        raise TrialFormatError(
            "trajectory_assistant has no compatible evaluation ranking API"
        )
    command_text = trial.get("command_normalized", trial.get("command_raw", ""))
    command = module.parse_short_command(str(command_text))
    candidates = tuple(
        module.UIElementCandidate(
            candidate_id=candidate["id"],
            role=str(candidate.get("role", "")),
            title=str(candidate.get("title", candidate.get("label", ""))),
            bounds=tuple(candidate["frame"]),
            actions=tuple(candidate.get("actions", ())),
        )
        for candidate in trial["candidates"]
    )
    point_count = len(trial["trajectory"])
    points = tuple(
        module.CursorPoint(
            index * 0.05,
            coordinate[0],
            coordinate[1],
        )
        for index, coordinate in enumerate(trial["trajectory"])
    )
    snapshot = module.TrajectorySnapshot(
        max(0.0, (point_count - 1) * 0.05),
        1.0,
        points,
    )
    decision = module.rank_candidates(
        command,
        candidates,
        tuple(trial["current_cursor"]),
        snapshot,
        trajectory_distance_limit=float(
            trial.get("trajectory_distance_limit", DEFAULT_TRAJECTORY_DISTANCE_LIMIT)
        ),
        current_distance_limit=float(
            trial.get("current_distance_limit", trial.get("search_radius", DEFAULT_CURRENT_DISTANCE_LIMIT))
        ),
        min_score=0.0,
        min_margin=0.0,
    )
    if not decision.ranked:
        return None, None
    top = decision.ranked[0]
    return top.candidate.candidate_id, top.score


def predict_trial(
    trial: Mapping[str, Any],
    strategy: str,
    *,
    use_production_ranker: bool = False,
    clock: Callable[[], float] = time.perf_counter,
) -> Prediction:
    """Predict one validated trial and attach observed/performance timing."""

    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    started = clock()
    production = bool(use_production_ranker and strategy == "C")
    if production:
        selected_id, score = _production_prediction(trial, strategy)
    else:
        ranking = _score_candidates(trial, strategy)
        score, _, selected_id = ranking[0] if ranking else (None, -1, None)
    computed_latency = max(0.0, (clock() - started) * 1000.0)
    observed_latency = _measurement(trial, strategy, "latency_ms")
    latency = (
        _nonnegative_number(observed_latency, field=f"{trial['trial_id']}.{strategy}.latency_ms")
        if observed_latency is not None
        else computed_latency
    )
    selection_time_value = _measurement(trial, strategy, "selection_time_ms")
    selection_time = (
        _nonnegative_number(
            selection_time_value,
            field=f"{trial['trial_id']}.{strategy}.selection_time_ms",
        )
        if selection_time_value is not None
        else None
    )
    reselection_value = _measurement(trial, strategy, "reselection_count")
    reselections = 0 if reselection_value is None else int(
        _nonnegative_number(
            reselection_value,
            field=f"{trial['trial_id']}.{strategy}.reselection_count",
        )
    )
    correct = selected_id == trial["ground_truth_id"]
    return Prediction(
        trial_id=trial["trial_id"],
        strategy=strategy,
        selected_id=selected_id,
        ground_truth_id=trial["ground_truth_id"],
        correct=correct,
        wrong_execution=selected_id is not None and not correct,
        overshoot=_is_overshoot(trial),
        score=score,
        computation_latency_ms=computed_latency,
        latency_ms=latency,
        selection_time_ms=selection_time,
        reselection_count=reselections,
        used_production_ranker=production,
    )


def _safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _mean(values: Iterable[float]) -> float | None:
    materialized = list(values)
    return statistics.fmean(materialized) if materialized else None


def _percentile_95(values: Iterable[float]) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def aggregate_predictions(predictions: Sequence[Prediction]) -> dict[str, Any]:
    total = len(predictions)
    successes = sum(item.correct for item in predictions)
    overshoot_trials = [item for item in predictions if item.overshoot]
    overshoot_successes = sum(item.correct for item in overshoot_trials)
    latency_values = [item.latency_ms for item in predictions]
    selection_times = [item.selection_time_ms for item in predictions if item.selection_time_ms is not None]
    return {
        "trial_count": total,
        "success_count": successes,
        "success_rate": _safe_rate(successes, total),
        "wrong_execution_count": sum(item.wrong_execution for item in predictions),
        "no_selection_count": sum(item.selected_id is None for item in predictions),
        "average_selection_time_ms": _mean(selection_times),
        "selection_time_sample_count": len(selection_times),
        "overshoot_trial_count": len(overshoot_trials),
        "overshoot_recovery_count": overshoot_successes,
        "overshoot_recovery_rate": _safe_rate(overshoot_successes, len(overshoot_trials)),
        "total_reselections": sum(item.reselection_count for item in predictions),
        "average_reselections": _mean(float(item.reselection_count) for item in predictions),
        "average_latency_ms": _mean(latency_values),
        "p95_latency_ms": _percentile_95(latency_values),
        "average_computation_latency_ms": _mean(
            item.computation_latency_ms for item in predictions
        ),
    }


def evaluate_trials(
    raw_trials: Sequence[Mapping[str, Any]], *, use_production_ranker: bool = False
) -> dict[str, Any]:
    trials = tuple(_validated_trial(trial, index + 1) for index, trial in enumerate(raw_trials))
    by_strategy: dict[str, list[Prediction]] = {strategy: [] for strategy in STRATEGIES}
    for trial in trials:
        for strategy in STRATEGIES:
            by_strategy[strategy].append(
                predict_trial(
                    trial,
                    strategy,
                    use_production_ranker=use_production_ranker,
                )
            )
    metrics = {
        strategy: aggregate_predictions(predictions)
        for strategy, predictions in by_strategy.items()
    }
    c_success = metrics["C"]["success_rate"]
    c_overshoot = metrics["C"]["overshoot_recovery_rate"]
    comparisons: dict[str, float | None] = {}
    for baseline in ("A", "B"):
        baseline_success = metrics[baseline]["success_rate"]
        baseline_overshoot = metrics[baseline]["overshoot_recovery_rate"]
        comparisons[f"C_minus_{baseline}_success_rate"] = (
            c_success - baseline_success
            if c_success is not None and baseline_success is not None
            else None
        )
        comparisons[f"C_minus_{baseline}_overshoot_recovery_rate"] = (
            c_overshoot - baseline_overshoot
            if c_overshoot is not None and baseline_overshoot is not None
            else None
        )
    verified_trials = [trial for trial in trials if trial.get("manual_verified") is True]
    verified_applications = sorted(
        {
            str(trial.get("application_name", "")).strip()
            for trial in verified_trials
            if str(trial.get("application_name", "")).strip()
        }
    )
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trial_count": len(trials),
        "strategies": metrics,
        "comparisons": comparisons,
        "manual_verification": {
            "verified_trial_count": len(verified_trials),
            "verified_applications": verified_applications,
            "verified_application_count": len(verified_applications),
            "minimum_three_apps_met": len(verified_applications) >= 3,
        },
        "predictions": {
            strategy: [asdict(item) for item in predictions]
            for strategy, predictions in by_strategy.items()
        },
    }


def load_jsonl(stream: TextIO) -> list[Mapping[str, Any]]:
    trials: list[Mapping[str, Any]] = []
    for line_number, line in enumerate(stream, 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise TrialFormatError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(value, Mapping):
            raise TrialFormatError(f"line {line_number}: JSON object required")
        trials.append(value)
    return trials


def _format_number(value: Any, *, percent: bool = False) -> str:
    if value is None:
        return "N/A"
    if percent:
        return f"{float(value) * 100.0:.1f}%"
    return f"{float(value):.2f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# 커서 의도 선택 A/B/C 평가",
        "",
        f"평가 trial: {report['trial_count']}개",
        "",
        "| 방식 | 성공률 | 평균 선택 시간(ms) | 오실행 | 지나침 복구율 | 재선택 | 평균 지연(ms) | p95 지연(ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy in STRATEGIES:
        values = report["strategies"][strategy]
        lines.append(
            "| " + " | ".join(
                (
                    strategy,
                    _format_number(values["success_rate"], percent=True),
                    _format_number(values["average_selection_time_ms"]),
                    str(values["wrong_execution_count"]),
                    _format_number(values["overshoot_recovery_rate"], percent=True),
                    str(values["total_reselections"]),
                    _format_number(values["average_latency_ms"]),
                    _format_number(values["p95_latency_ms"]),
                )
            ) + " |"
        )
    lines.extend(("", "## C 개선폭", ""))
    for baseline in ("A", "B"):
        success_delta = report["comparisons"][f"C_minus_{baseline}_success_rate"]
        overshoot_delta = report["comparisons"][
            f"C_minus_{baseline}_overshoot_recovery_rate"
        ]
        lines.append(
            f"- C - {baseline}: 성공률 {_format_number(success_delta, percent=True)}, "
            f"지나침 복구율 {_format_number(overshoot_delta, percent=True)}"
        )
    lines.extend(
        (
            "",
            "## 수동 검증 범위",
            "",
            f"- 확인 trial: {report['manual_verification']['verified_trial_count']}개",
            f"- 확인 앱: {', '.join(report['manual_verification']['verified_applications']) or '없음'}",
            "- 3개 이상 앱 기준: "
            + ("충족" if report["manual_verification"]["minimum_three_apps_met"] else "미충족"),
            "",
            "선택 시간은 JSONL에 측정값이 있는 trial만 집계한다. "
            "지나침 trial이 없으면 복구율은 N/A다.",
            "",
        )
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="동일 JSONL trial로 A/B/C 커서 의도 선택 성능을 비교합니다."
    )
    parser.add_argument("input", help="입력 JSONL 경로. 표준 입력은 '-'.")
    parser.add_argument(
        "--format", choices=("json", "markdown"), default="markdown", help="출력 형식"
    )
    parser.add_argument("--output", help="출력 파일. 생략 시 표준 출력")
    parser.add_argument(
        "--production-ranker",
        action="store_true",
        help="C에 trajectory_assistant.rank_evaluation_trial 사용",
    )
    parser.add_argument(
        "--compact", action="store_true", help="JSON을 들여쓰기 없이 출력"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            trials = load_jsonl(sys.stdin)
        else:
            with Path(args.input).open("r", encoding="utf-8") as stream:
                trials = load_jsonl(stream)
        report = evaluate_trials(trials, use_production_ranker=args.production_ranker)
        if args.format == "json":
            rendered = json.dumps(
                report,
                ensure_ascii=False,
                indent=None if args.compact else 2,
                sort_keys=True,
            ) + "\n"
        else:
            rendered = render_markdown(report)
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
        return 0
    except (OSError, TrialFormatError, ValueError) as exc:
        print(f"평가 실패: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
