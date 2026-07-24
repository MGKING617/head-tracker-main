"""Trajectory-assisted accessibility target selection primitives for macOS.

This module is deliberately independent from the head-tracking main loop.  It
contains deterministic, unit-testable data processing and one small native AX
adapter.  The adapter lazily reuses ``screen_assistant``'s existing private
ctypes boundary so there is only one implementation of CoreFoundation
ownership and AX attribute decoding in the project.

No AX object is retained in :class:`TrajectoryBuffer`; native identities live
only in request-scoped candidates returned by :class:`AXCandidateCollector`.
"""

from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass, field, replace
from enum import Enum
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import time
import unicodedata
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence


def _finite(value: Any) -> Optional[float]:
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return converted if math.isfinite(converted) else None


@dataclass(frozen=True)
class CursorPoint:
    timestamp: float
    x: float
    y: float


@dataclass(frozen=True)
class TrajectorySnapshot:
    """An immutable path ending at a meaningful interaction timestamp."""

    reference_at: float
    duration_seconds: float
    points: tuple[CursorPoint, ...]

    def coordinates(self) -> tuple[tuple[float, float], ...]:
        return tuple((point.x, point.y) for point in self.points)


class TrajectoryBuffer:
    """Keep raw cursor samples briefly and produce bounded immutable trails.

    The default retention is intentionally longer than the one-second output
    window.  The project's voice gesture takes 1.3 seconds to fire, so callers
    can request the one second immediately *before the gesture started* even
    after the gesture finishes.
    """

    def __init__(
        self,
        retention_seconds: float = 2.5,
        snapshot_seconds: float = 1.0,
        sample_interval_seconds: float = 0.05,
        spatial_epsilon: float = 5.0,
        max_snapshot_points: int = 20,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(retention_seconds) or retention_seconds < 2.0:
            raise ValueError("retention_seconds must be at least 2.0")
        if not math.isfinite(snapshot_seconds) or not 0 < snapshot_seconds <= retention_seconds:
            raise ValueError("snapshot_seconds must be positive and within retention")
        if not math.isfinite(sample_interval_seconds) or not 0.04 <= sample_interval_seconds <= 0.06:
            raise ValueError("sample_interval_seconds must be 0.04..0.06")
        if not math.isfinite(spatial_epsilon) or spatial_epsilon < 0:
            raise ValueError("spatial_epsilon must be non-negative")
        if not 1 <= int(max_snapshot_points) <= 20:
            raise ValueError("max_snapshot_points must be 1..20")
        self.retention_seconds = float(retention_seconds)
        self.snapshot_seconds = float(snapshot_seconds)
        self.sample_interval_seconds = float(sample_interval_seconds)
        self.spatial_epsilon = float(spatial_epsilon)
        self.max_snapshot_points = int(max_snapshot_points)
        self.clock = clock
        self._points: deque[CursorPoint] = deque()
        self._lock = threading.RLock()

    def _trim_locked(self, newest_at: float) -> None:
        cutoff = newest_at - self.retention_seconds
        while self._points and self._points[0].timestamp < cutoff:
            self._points.popleft()

    def add(
        self,
        x: float,
        y: float,
        timestamp: Optional[float] = None,
    ) -> bool:
        sample_at = _finite(self.clock() if timestamp is None else timestamp)
        point_x, point_y = _finite(x), _finite(y)
        if sample_at is None or point_x is None or point_y is None:
            return False
        with self._lock:
            if self._points and sample_at <= self._points[-1].timestamp:
                return False
            self._points.append(CursorPoint(sample_at, point_x, point_y))
            self._trim_locked(sample_at)
        return True

    def clear(self) -> None:
        with self._lock:
            self._points.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._points)

    @staticmethod
    def _evenly_bounded(
        points: list[CursorPoint], maximum: int
    ) -> list[CursorPoint]:
        if len(points) <= maximum:
            return points
        if maximum == 1:
            return [points[-1]]
        last_index = len(points) - 1
        indexes = {
            int(round(index * last_index / (maximum - 1)))
            for index in range(maximum)
        }
        # Rounding can theoretically collapse indexes. Fill any missing slots
        # in time order while still keeping both endpoints.
        if len(indexes) < maximum:
            for index in range(1, last_index):
                indexes.add(index)
                if len(indexes) == maximum:
                    break
        return [points[index] for index in sorted(indexes)[:maximum]]

    def snapshot(
        self,
        reference_at: Optional[float] = None,
        *,
        duration_seconds: Optional[float] = None,
        max_points: Optional[int] = None,
    ) -> TrajectorySnapshot:
        reference = _finite(self.clock() if reference_at is None else reference_at)
        if reference is None:
            raise ValueError("reference_at must be finite")
        duration = self.snapshot_seconds if duration_seconds is None else _finite(duration_seconds)
        if duration is None or not 0 < duration <= self.retention_seconds:
            raise ValueError("duration_seconds must be positive and within retention")
        maximum = self.max_snapshot_points if max_points is None else int(max_points)
        if not 1 <= maximum <= 20:
            raise ValueError("max_points must be 1..20")
        lower = reference - duration
        with self._lock:
            raw = [
                point
                for point in self._points
                if lower <= point.timestamp <= reference
            ]

        sampled: list[CursorPoint] = []
        for point in raw:
            if not sampled:
                sampled.append(point)
                continue
            previous = sampled[-1]
            elapsed = point.timestamp - previous.timestamp
            distance = math.hypot(point.x - previous.x, point.y - previous.y)
            if (
                elapsed + 1e-12 >= self.sample_interval_seconds
                and distance + 1e-12 >= self.spatial_epsilon
            ):
                sampled.append(point)
        sampled = self._evenly_bounded(sampled, maximum)
        return TrajectorySnapshot(reference, duration, tuple(sampled))


@dataclass(frozen=True)
class AXSamplePoint:
    x: float
    y: float
    sources: frozenset[str] = frozenset({"grid"})
    timestamp: Optional[float] = None

    @property
    def point(self) -> tuple[float, float]:
        return self.x, self.y


def _dedupe_sample_points(
    points: Iterable[AXSamplePoint],
    distance: float,
) -> tuple[AXSamplePoint, ...]:
    merged: list[AXSamplePoint] = []
    for point in points:
        matching_index = next(
            (
                index
                for index, existing in enumerate(merged)
                if math.hypot(existing.x - point.x, existing.y - point.y)
                <= distance
            ),
            None,
        )
        if matching_index is None:
            merged.append(point)
            continue
        existing = merged[matching_index]
        # Trajectory coordinates are the user's actual path and are therefore
        # preferable to a nearby synthetic grid point for tiny controls.
        prefer_new = "trajectory" in point.sources and "trajectory" not in existing.sources
        coordinate = point if prefer_new else existing
        timestamps = [
            value
            for value in (existing.timestamp, point.timestamp)
            if value is not None
        ]
        merged[matching_index] = AXSamplePoint(
            coordinate.x,
            coordinate.y,
            existing.sources | point.sources,
            max(timestamps) if timestamps else None,
        )
    return tuple(merged)


def circular_grid_points(
    anchor: tuple[float, float],
    radius: float,
    *,
    spacing: float = 40.0,
    max_points: int = 49,
) -> tuple[AXSamplePoint, ...]:
    anchor_x, anchor_y = map(float, anchor)
    if not all(math.isfinite(value) for value in (anchor_x, anchor_y, radius, spacing)):
        raise ValueError("grid arguments must be finite")
    if radius <= 0 or spacing <= 0 or not 1 <= int(max_points) <= 49:
        raise ValueError("invalid grid radius, spacing, or limit")
    # Only the nearest ``max_points`` survive the distance sort. Bounding the
    # generated rings prevents a hostile tiny spacing from creating millions
    # of throw-away grid points.
    needed_rings = int(math.ceil(math.sqrt(max_points))) + 2
    extent = min(int(math.floor(radius / spacing)), needed_rings)
    points: list[AXSamplePoint] = []
    for row in range(-extent, extent + 1):
        for column in range(-extent, extent + 1):
            dx, dy = column * spacing, row * spacing
            if math.hypot(dx, dy) <= radius + 1e-9:
                points.append(
                    AXSamplePoint(anchor_x + dx, anchor_y + dy, frozenset({"grid"}))
                )
    points.sort(key=lambda item: (
        math.hypot(item.x - anchor_x, item.y - anchor_y),
        item.y,
        item.x,
    ))
    return tuple(points[: int(max_points)])


def build_ax_sample_points(
    anchor: tuple[float, float],
    radius: float,
    trajectory: Optional[TrajectorySnapshot] = None,
    *,
    grid_spacing: float = 40.0,
    max_grid_points: int = 49,
    max_trajectory_points: int = 20,
    dedupe_distance: float = 6.0,
) -> tuple[AXSamplePoint, ...]:
    if not math.isfinite(dedupe_distance) or dedupe_distance < 0:
        raise ValueError("dedupe_distance must be non-negative")
    if not 0 <= int(max_trajectory_points) <= 20:
        raise ValueError("max_trajectory_points must be 0..20")
    trail = list(trajectory.points if trajectory is not None else ())
    if max_trajectory_points == 0:
        trail = []
    elif len(trail) > max_trajectory_points:
        trail = TrajectoryBuffer._evenly_bounded(trail, max_trajectory_points)
    trajectory_points = [
        AXSamplePoint(
            point.x,
            point.y,
            frozenset({"trajectory"}),
            point.timestamp,
        )
        for point in trail
    ]
    grid = circular_grid_points(
        anchor,
        radius,
        spacing=grid_spacing,
        max_points=max_grid_points,
    )
    # Actual path points lead so cross-source dedupe preserves their exact hit
    # coordinates. Each source is independently bounded before merging.
    return _dedupe_sample_points((*trajectory_points, *grid), dedupe_distance)


class SpatialHint(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"


@dataclass(frozen=True)
class ParsedCommand:
    raw_text: str
    normalized_text: str
    normalized_target: Optional[str]
    spatial_hint: Optional[SpatialHint]
    ordinal: Optional[int]
    action: str
    requires_confirmation: bool


_ORDINALS = {
    "1": 1, "1번": 1, "첫번째": 1, "첫째": 1, "하나": 1,
    "one": 1, "first": 1, "firstone": 1, "numberone": 1,
    "2": 2, "2번": 2, "두번째": 2, "둘째": 2, "둘": 2,
    "two": 2, "second": 2, "secondone": 2, "numbertwo": 2,
    "3": 3, "3번": 3, "세번째": 3, "셋째": 3, "셋": 3,
    "three": 3, "third": 3, "thirdone": 3, "numberthree": 3,
}
_SPATIAL_MARKERS: tuple[tuple[SpatialHint, tuple[str, ...]], ...] = (
    (SpatialHint.LEFT, ("왼쪽", "좌측", "left")),
    (SpatialHint.RIGHT, ("오른쪽", "우측", "right")),
    (SpatialHint.UP, ("위쪽", "위에", "상단", "위", "top", "upper")),
    (SpatialHint.DOWN, ("아래쪽", "아래에", "하단", "아래", "bottom", "lower")),
)
_ACTION_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("delete", ("삭제", "지워", "제거", "delete", "remove")),
    ("send", ("전송", "보내", "발송", "send", "submit")),
    ("share", ("공유", "share")),
    ("attach", ("파일 첨부", "파일첨부", "첨부", "attach")),
    ("search", ("검색", "찾기", "search")),
    ("close", ("종료", "닫기", "닫아", "꺼", "끄기", "close", "quit")),
    ("save", ("저장", "세이브", "save")),
    ("back", ("뒤로", "이전", "back")),
    ("open", ("열어", "열기", "켜", "open")),
    ("select", ("선택", "고르", "choose", "select")),
    ("play", ("재생", "틀어", "play", "resume")),
    ("activate", ("눌러", "클릭", "실행", "press", "click", "activate")),
)
_CONFIRM_ACTIONS = frozenset({"delete", "send", "share", "close"})


def _normalize_command_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    normalized = re.sub(r"[\x00-\x1f\x7f]+", " ", normalized)
    normalized = re.sub(r"[.!?…,:;\"'“”‘’]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _compact(value: str) -> str:
    return re.sub(r"[\s_-]+", "", value)


_DEICTIC_OBJECT_TARGETS = frozenset({
    "이", "이거", "이것", "해당", "여기", "현재", "지금",
    "커서", "커서근처", "커서주변", "마우스", "마우스근처",
    "마우스주변",
})
_GENERIC_OBJECT_SUFFIXES = (
    "디렉터리", "애플리케이션", "application", "directory",
    "문서", "폴더", "파일", "어플", "folder", "document",
    "file", "앱", "app", "항목", "item", "거", "것",
)


def _deictic_object_target(value: str) -> bool:
    """Recognize cursor-bound speech without treating the noun as a name.

    Korean ASR occasionally expands ``이 폴더`` to ``이제 폴더``.  ``이제``
    is accepted only in this exact demonstrative + generic-object shape; a
    longer named target remains a normal label lookup.
    """

    compact = _compact(value)
    if compact.endswith(("을", "를")):
        compact = compact[:-1]
    for suffix in _GENERIC_OBJECT_SUFFIXES:
        if not compact.endswith(suffix):
            continue
        prefix = compact[:-len(suffix)]
        return prefix in _DEICTIC_OBJECT_TARGETS or prefix == "이제"
    return compact in _DEICTIC_OBJECT_TARGETS


def parse_short_command(text: str) -> ParsedCommand:
    raw = str(text or "")[:500]
    normalized = _normalize_command_text(raw)
    compact = _compact(normalized)
    # VoiceHelper commonly preserves or inserts Korean polite endings.  Strip
    # only a terminal request ending so constrained prompt replies such as
    # "확인해 주세요" cannot fall through as a new screen command.
    followup_compact = re.sub(
        r"(?:해주세요|해줘|주세요|줘|해|요)$", "", compact
    )
    if followup_compact in {
        "확인", "네", "예", "응", "진행", "실행",
        "confirm", "yes", "ok", "okay",
    }:
        return ParsedCommand(raw, normalized, None, None, None, "confirm", False)
    if followup_compact in {
        "취소", "아니", "그만", "중단", "멈춰",
        "cancel", "no", "stop",
    }:
        return ParsedCommand(raw, normalized, None, None, None, "cancel", False)

    english_ordinal = re.fullmatch(
        r"(?:(?:choose|select|pick|click|press)\s+)?"
        r"(?:the\s+)?(?P<ordinal>first|second|third|one|two|three)"
        r"(?:\s+(?:one|option|choice))?(?:\s+please)?",
        normalized,
    )
    if english_ordinal is not None:
        ordinal = _ORDINALS.get(english_ordinal.group("ordinal"))
        return ParsedCommand(
            raw, normalized, None, None, ordinal, "choose", False
        )

    # Treat the words surrounding a numbered prompt response as grammar, not
    # target text.  This accepts natural ASR output such as "두 번째 거 선택"
    # while keeping ordinary commands out of the choice state.
    ordinal_compact = re.sub(
        r"(?:선택|골라|고르기|눌러|누르기)$", "", followup_compact
    )
    ordinal_compact = re.sub(r"(?:거|것)$", "", ordinal_compact)
    ordinal = _ORDINALS.get(ordinal_compact)
    if ordinal is None:
        ordinal = {"일번": 1, "이번": 2, "삼번": 3}.get(ordinal_compact)
    if ordinal is None:
        ordinal_match = re.fullmatch(
            r"([123])(?:번|번째)?", ordinal_compact
        )
        if ordinal_match:
            ordinal = int(ordinal_match.group(1))
    if ordinal is not None:
        return ParsedCommand(raw, normalized, None, None, ordinal, "choose", False)

    spatial_hint: Optional[SpatialHint] = None
    working = normalized
    for hint, markers in _SPATIAL_MARKERS:
        matching: Optional[tuple[str, int, int]] = None
        for marker in markers:
            if marker.isascii():
                boundary_match = re.search(
                    rf"\b{re.escape(marker)}\b",
                    working,
                )
                if boundary_match is not None:
                    matching = (
                        marker,
                        boundary_match.start(),
                        boundary_match.end(),
                    )
                    break
            else:
                position = working.find(marker)
                if position >= 0:
                    matching = (marker, position, position + len(marker))
                    break
        if matching is not None:
            spatial_hint = hint
            _, start, end = matching
            working = working[:start] + " " + working[end:]
            break

    action = "activate"
    found_marker = ""
    matches: list[tuple[int, int, int, str, str, int]] = []
    for order, (candidate_action, markers) in enumerate(_ACTION_MARKERS):
        for marker in markers:
            position = working.rfind(marker)
            if position >= 0:
                matches.append((
                    position + len(marker),
                    len(marker),
                    -order,
                    candidate_action,
                    marker,
                    position,
                ))
    # A generic trailing "press/click" describes how to activate a named
    # action control; it must not turn "파일 첨부 버튼 눌러" into a generic
    # command. Among semantic verbs, the final one is normally the requested
    # operation (e.g. a file named "저장계획" followed by "열어줘").
    semantic_matches = [item for item in matches if item[3] != "activate"]
    selected_match = max(semantic_matches or matches, default=None)
    if selected_match is not None:
        _, _, _, action, found_marker, marker_position = selected_match
        working = (
            working[:marker_position]
            + " "
            + working[marker_position + len(found_marker):]
        )

    target = re.sub(
        r"(?:해\s*줘|해\s*주세요|해주세요|해줘|주세요|줘|해|요)$",
        " ",
        working,
    )
    target = re.sub(
        r"(?:눌러|누르기|클릭|press|click|activate)\s*$",
        " ",
        target,
    )
    target = re.sub(
        r"\b(?:버튼|아이콘|항목|메뉴|거|것|the|a|an|button|icon|item)\b",
        " ",
        target,
    )
    target = re.sub(r"\s+", " ", target).strip()
    if action == "open":
        target = re.sub(
            r"^(?:바탕\s*화면|데스크톱|데스크탑)(?:에서|에)?\s*"
            r"(?:(?:있는|보이는)\s*)?",
            "",
            target,
        ).strip()
    if not target and found_marker:
        target = found_marker
    if action in {"open", "select", "activate"} and _deictic_object_target(target):
        target = ""
    if spatial_hint is not None and _compact(target) in {"", "거", "것"}:
        target = None
    return ParsedCommand(
        raw,
        normalized,
        target or None,
        spatial_hint,
        None,
        action,
        action in _CONFIRM_ACTIONS,
    )


@dataclass(frozen=True)
class UIElementCandidate:
    candidate_id: str
    role: str
    title: str
    bounds: tuple[float, float, float, float]
    actions: tuple[str, ...] = ()
    owner_pid: Optional[int] = None
    identity: Any = field(default=None, compare=False, repr=False)
    semantics: Any = field(default=None, compare=False, repr=False)
    sample_sources: frozenset[str] = frozenset()


@dataclass(frozen=True)
class RankedCandidate:
    candidate: UIElementCandidate
    command_match: float
    trajectory_match: float
    current_proximity: float
    current_distance: float
    trajectory_distance: float
    score: float


@dataclass(frozen=True)
class RankDecision:
    status: str
    ranked: tuple[RankedCandidate, ...]
    selected: Optional[RankedCandidate] = None
    choices: tuple[RankedCandidate, ...] = ()


@dataclass(frozen=True)
class PredictionSet:
    baseline_a_nearest: Optional[str]
    baseline_b_command_current: Optional[str]
    proposed_c_trajectory: Optional[str]


def point_to_rect_distance(
    point: tuple[float, float],
    bounds: tuple[float, float, float, float],
) -> float:
    x, y = map(float, point)
    left, top, width, height = map(float, bounds)
    if not all(math.isfinite(value) for value in (x, y, left, top, width, height)):
        return math.inf
    if width <= 0 or height <= 0:
        return math.inf
    right, bottom = left + width, top + height
    dx = max(left - x, 0.0, x - right)
    dy = max(top - y, 0.0, y - bottom)
    return math.hypot(dx, dy)


def _canonical_label(value: str) -> str:
    normalized = _normalize_command_text(value)
    return re.sub(r"[^0-9a-z가-힣]+", "", normalized)


def _label_aliases(value: str) -> tuple[str, ...]:
    """Return conservative AX/name aliases with a trailing type noun removed."""

    canonical = _canonical_label(value)
    aliases = [canonical] if canonical else []
    for suffix in _GENERIC_OBJECT_SUFFIXES:
        suffix_key = _canonical_label(suffix)
        if (
            suffix_key
            and canonical.endswith(suffix_key)
            and len(canonical) > len(suffix_key)
        ):
            aliases.append(canonical[:-len(suffix_key)])
            break
    return tuple(dict.fromkeys(alias for alias in aliases if alias))


def _bounded_edit_distance(left: str, right: str, maximum: int) -> int:
    """Small bounded Levenshtein distance used only for named UI labels."""

    if abs(len(left) - len(right)) > maximum:
        return maximum + 1
    previous = list(range(len(right) + 1))
    for row, left_character in enumerate(left, 1):
        current = [row]
        row_minimum = row
        for column, right_character in enumerate(right, 1):
            value = min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (left_character != right_character),
            )
            current.append(value)
            row_minimum = min(row_minimum, value)
        if row_minimum > maximum:
            return maximum + 1
        previous = current
    return previous[-1]


def _candidate_direction_matches(
    hint: Optional[SpatialHint],
    candidate: UIElementCandidate,
    current: tuple[float, float],
) -> bool:
    if hint is None:
        return True
    left, top, width, height = candidate.bounds
    dx = left + width / 2.0 - current[0]
    dy = top + height / 2.0 - current[1]
    if hint == SpatialHint.LEFT:
        return dx < -1.0
    if hint == SpatialHint.RIGHT:
        return dx > 1.0
    if hint == SpatialHint.UP:
        return dy < -1.0
    return dy > 1.0


_ACTION_LABELS = {
    "save": ("저장", "save"),
    "share": ("공유", "share"),
    "close": ("닫기", "종료", "close", "quit"),
    "open": ("열기", "open"),
    "select": ("선택", "choose", "select"),
    "search": ("검색", "찾기", "search"),
    "back": ("뒤로", "이전", "back"),
    "attach": ("첨부", "파일첨부", "attach"),
    "send": ("전송", "보내기", "send", "submit"),
    "delete": ("삭제", "제거", "delete", "remove"),
    "play": ("재생", "플레이", "play", "resume", "playpause"),
}


def candidate_command_match(
    command: ParsedCommand,
    candidate: UIElementCandidate,
    current: tuple[float, float],
) -> float:
    title = _canonical_label(candidate.title)
    target = _canonical_label(command.normalized_target or "")
    title_aliases = _label_aliases(candidate.title)
    target_aliases = _label_aliases(command.normalized_target or "")
    action_labels = tuple(_canonical_label(value) for value in _ACTION_LABELS.get(command.action, ()))
    if target:
        if title == target:
            score = 1.0
        elif target_aliases and title_aliases and any(
            left == right for left in target_aliases for right in title_aliases
        ):
            score = 0.95
        elif (
            title
            and (target in title or title in target)
            and min(len(target), len(title)) >= 2
        ):
            score = 0.7
        elif (
            title
            and min(len(target), len(title)) >= 4
            and _bounded_edit_distance(target, title, 1) <= 1
        ):
            # One-character ASR slips are common in short Finder labels. Keep
            # the correction label-bound; a nearby generic Open button is not
            # a match for a spoken filename or folder name.
            score = 0.82
        else:
            score = 0.0
    elif title and title in action_labels:
        score = 0.9
    elif any(label and label in title for label in action_labels):
        score = 0.85
    else:
        role = _canonical_label(candidate.role)
        role_markers = {
            "search": ("searchfield", "textfield"),
            "select": ("checkbox", "radiobutton", "menuitem", "row", "cell"),
            "open": (
                "button", "link", "row", "cell", "image",
                "outlineitem", "listitem", "fileitem",
            ),
            "activate": ("button", "link", "menuitem"),
            "play": ("button", "link", "menuitem"),
        }
        score = 0.4 if any(marker in role for marker in role_markers.get(command.action, ())) else 0.0
    if command.spatial_hint is not None:
        if _candidate_direction_matches(command.spatial_hint, candidate, current):
            score = max(score, 0.65 if not target else score)
        else:
            score *= 0.35
    return min(1.0, max(0.0, score))


def rank_candidates(
    command: ParsedCommand,
    candidates: Sequence[UIElementCandidate],
    current: tuple[float, float],
    trajectory: Optional[TrajectorySnapshot] = None,
    *,
    trajectory_distance_limit: float = 80.0,
    current_distance_limit: float = 220.0,
    min_score: float = 0.60,
    min_margin: float = 0.15,
    max_choices: int = 3,
) -> RankDecision:
    if trajectory_distance_limit <= 0 or current_distance_limit <= 0:
        raise ValueError("distance limits must be positive")
    if not 0 <= min_score <= 1 or not 0 <= min_margin <= 1:
        raise ValueError("score thresholds must be 0..1")
    if not 1 <= max_choices <= 3:
        raise ValueError("max_choices must be 1..3")
    trail = trajectory.coordinates() if trajectory is not None else ()
    ranked: list[RankedCandidate] = []
    for candidate in candidates:
        current_distance = point_to_rect_distance(current, candidate.bounds)
        trajectory_distance = min(
            (point_to_rect_distance(point, candidate.bounds) for point in trail),
            default=math.inf,
        )
        current_proximity = max(0.0, 1.0 - current_distance / current_distance_limit)
        trajectory_match = (
            max(0.0, 1.0 - trajectory_distance / trajectory_distance_limit)
            if math.isfinite(trajectory_distance)
            else 0.0
        )
        command_match = candidate_command_match(command, candidate, current)
        score = (
            0.55 * command_match
            + 0.30 * trajectory_match
            + 0.15 * current_proximity
        )
        ranked.append(RankedCandidate(
            candidate,
            command_match,
            trajectory_match,
            current_proximity,
            current_distance,
            trajectory_distance,
            min(1.0, max(0.0, score)),
        ))
    ranked.sort(key=lambda item: (
        -item.score,
        item.trajectory_distance,
        item.current_distance,
        item.candidate.candidate_id,
    ))
    immutable = tuple(ranked)
    if not immutable:
        return RankDecision("none", immutable)
    top = immutable[0]
    second_score = immutable[1].score if len(immutable) > 1 else 0.0
    if top.score >= min_score and top.score - second_score >= min_margin:
        return RankDecision("selected", immutable, selected=top)
    return RankDecision("ambiguous", immutable, choices=immutable[:max_choices])


def predict_abc(
    command: ParsedCommand,
    candidates: Sequence[UIElementCandidate],
    current: tuple[float, float],
    trajectory: Optional[TrajectorySnapshot] = None,
    *,
    trajectory_distance_limit: float = 80.0,
    current_distance_limit: float = 220.0,
) -> PredictionSet:
    ranked = rank_candidates(
        command,
        candidates,
        current,
        trajectory,
        trajectory_distance_limit=trajectory_distance_limit,
        current_distance_limit=current_distance_limit,
        min_score=0.0,
        min_margin=0.0,
    ).ranked
    if not ranked:
        return PredictionSet(None, None, None)
    baseline_a = min(
        ranked,
        key=lambda item: (item.current_distance, item.candidate.candidate_id),
    )
    baseline_b_pool = tuple(
        item for item in ranked if item.current_distance <= current_distance_limit
    )
    baseline_b = (
        min(
            baseline_b_pool,
            key=lambda item: (
                -(0.70 * item.command_match + 0.30 * item.current_proximity),
                item.current_distance,
                item.candidate.candidate_id,
            ),
        )
        if baseline_b_pool
        else None
    )
    return PredictionSet(
        baseline_a.candidate.candidate_id,
        baseline_b.candidate.candidate_id if baseline_b is not None else None,
        ranked[0].candidate.candidate_id,
    )


@dataclass(frozen=True)
class AXElementSnapshot:
    identity: Any
    owner_pid: Optional[int]
    role: str
    title: str
    bounds: tuple[float, float, float, float]
    actions: tuple[str, ...] = ()
    enabled: bool = True
    semantics: Any = field(default=None, compare=False, repr=False)


class AXPointAdapter(Protocol):
    """Small test seam around native AX point hit-testing."""

    def lookup_actionable(
        self,
        point: tuple[float, float],
        *,
        command: str,
        expected_pid: Optional[int],
        max_parent_depth: int,
    ) -> Optional[AXElementSnapshot]: ...

    def same_identity(self, left: Any, right: Any) -> bool: ...

    def close(self) -> None: ...


class AXUnavailableError(RuntimeError):
    pass


class NativeScreenAssistantAXAdapter:
    """Native AX adapter reusing ``screen_assistant``'s ctypes wrappers."""

    def __init__(self, messaging_timeout: float = 0.20) -> None:
        try:
            import screen_assistant as screen
            libraries = screen._accessibility_libraries()
        except Exception as exc:  # pragma: no cover - platform dependent.
            raise AXUnavailableError(f"macOS AX unavailable: {exc}") from exc
        if not bool(libraries.ax.AXIsProcessTrusted()):
            raise AXUnavailableError("macOS Accessibility permission denied")
        system = libraries.ax.AXUIElementCreateSystemWide()
        if not system:
            raise AXUnavailableError("AX system-wide element unavailable")
        self.screen = screen
        self.libraries = libraries
        self.system_element = int(system)
        self.messaging_timeout = min(0.5, max(0.05, float(messaging_timeout)))
        self.libraries.set_messaging_timeout(
            self.system_element,
            self.messaging_timeout,
        )

    @staticmethod
    def same_identity(left: Any, right: Any) -> bool:
        if left is None or right is None:
            return False
        compare = getattr(left, "same_element", None)
        if not callable(compare):
            return left is right
        try:
            return bool(compare(right))
        except Exception:
            return False

    def lookup_actionable(
        self,
        point: tuple[float, float],
        *,
        command: str,
        expected_pid: Optional[int],
        max_parent_depth: int,
    ) -> Optional[AXElementSnapshot]:
        hit = self.libraries.copy_element_at_position(self.system_element, point)
        if not hit:
            return None
        owned = [hit]
        try:
            pid = ctypes.c_int32()
            if self.libraries.ax.AXUIElementGetPid(
                ctypes.c_void_p(hit), ctypes.byref(pid)
            ) != 0:
                owner_pid = None
            else:
                owner_pid = int(pid.value)
            if expected_pid is not None and owner_pid != int(expected_pid):
                return None

            nodes: list[Any] = []
            frames: list[Optional[tuple[float, float, float, float]]] = []
            current = hit
            visited: list[int] = []
            for _ in range(max(1, int(max_parent_depth)) + 1):
                if any(bool(self.libraries.cf.CFEqual(
                    ctypes.c_void_p(current), ctypes.c_void_p(previous)
                )) for previous in visited):
                    break
                visited.append(current)
                self.libraries.set_messaging_timeout(
                    current, self.messaging_timeout
                )
                node = self.screen._read_accessibility_node(
                    self.libraries, current
                )
                position = self.libraries.copy_ax_pair_attribute(
                    current, "AXPosition", 1
                )
                size = self.libraries.copy_ax_pair_attribute(
                    current, "AXSize", 2
                )
                frame = (
                    (position[0], position[1], size[0], size[1])
                    if position is not None and size is not None
                    else None
                )
                nodes.append(node)
                frames.append(frame)
                if self.screen._normalized_ax_roles(node.roles) & {
                    "axwindow", "axapplication"
                }:
                    break
                parent = self.libraries.copy_attribute(current, "AXParent")
                if not parent:
                    break
                owned.append(parent)
                current = parent

            if not nodes:
                return None
            semantics = self.screen.AccessibilitySemantics(
                "ok",
                tuple(dict.fromkeys(role for node in nodes for role in node.roles)),
                tuple(dict.fromkeys(label for node in nodes for label in node.labels)),
                owner_pid,
                tuple(nodes),
                self.screen._bundle_identifier_for_pid(owner_pid),
            )
            retargeted = self.screen.actionable_accessibility_semantics(
                semantics, command
            )
            target_node = retargeted.nodes[0] if retargeted.nodes else nodes[0]
            target_index = next(
                (
                    index
                    for index, node in enumerate(nodes)
                    if self.same_identity(
                        node.element_identity,
                        target_node.element_identity,
                    )
                ),
                0,
            )
            direct_actions = set(target_node.actions) & set(
                self.screen._AX_DIRECT_ACTIONS
            )
            roles = self.screen._normalized_ax_roles(target_node.roles)
            if not direct_actions and not roles.intersection(
                self.screen._AX_INTERACTIVE_ROLES
            ):
                # No command-specific action was found. Select the nearest
                # bounded interactive ancestor without borrowing its child's
                # label across that boundary.
                target_index = next(
                    (
                        index
                        for index, node in enumerate(nodes)
                        if (
                            set(node.actions) & set(self.screen._AX_DIRECT_ACTIONS)
                            or self.screen._normalized_ax_roles(node.roles)
                            & self.screen._AX_INTERACTIVE_ROLES
                        )
                    ),
                    -1,
                )
                if target_index < 0:
                    return None
                target_node = nodes[target_index]
                retargeted = self.screen.AccessibilitySemantics(
                    "ok",
                    tuple(dict.fromkeys(
                        role for node in nodes[target_index:] for role in node.roles
                    )),
                    tuple(dict.fromkeys(
                        label for node in nodes[target_index:] for label in node.labels
                    )),
                    owner_pid,
                    tuple(nodes[target_index:]),
                    semantics.owner_bundle_id,
                )
            frame = frames[target_index]
            if frame is None:
                return None
            states = dict(target_node.states)
            title = next(
                (str(label).strip() for label in target_node.labels if str(label).strip()),
                "",
            )
            role = next(
                (str(value).strip() for value in target_node.roles if str(value).strip()),
                "",
            )
            return AXElementSnapshot(
                target_node.element_identity,
                owner_pid,
                role,
                title,
                frame,
                tuple(target_node.actions),
                states.get("AXEnabled", True),
                retargeted,
            )
        finally:
            for element in reversed(owned):
                self.libraries.release(element)

    def close(self) -> None:
        system = getattr(self, "system_element", 0)
        if system:
            self.system_element = 0
            self.libraries.release(system)

    def __enter__(self) -> "NativeScreenAssistantAXAdapter":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - interpreter-owned timing.
        try:
            self.close()
        except Exception:
            pass


@dataclass(frozen=True)
class AXCollectionResult:
    candidates: tuple[UIElementCandidate, ...]
    queried_points: int
    timed_out: bool
    error_count: int


class AXCandidateCollector:
    """Collect and exactly deduplicate actionable AX point hits."""

    def __init__(
        self,
        adapter: AXPointAdapter,
        *,
        max_parent_depth: int = 5,
        max_candidates: int = 32,
        max_seconds: float = 0.55,
        clock: Callable[[], float] = time.monotonic,
        screen_bounds: Optional[tuple[float, float, float, float]] = None,
    ) -> None:
        if not 1 <= int(max_parent_depth) <= 12:
            raise ValueError("max_parent_depth must be 1..12")
        if not 1 <= int(max_candidates) <= 69:
            raise ValueError("max_candidates must be 1..69")
        if not math.isfinite(max_seconds) or not 0.01 <= max_seconds <= 2.0:
            raise ValueError("max_seconds must be 0.01..2.0")
        self.adapter = adapter
        self.max_parent_depth = int(max_parent_depth)
        self.max_candidates = int(max_candidates)
        self.max_seconds = float(max_seconds)
        self.clock = clock
        self.screen_bounds = screen_bounds

    @staticmethod
    def _valid_bounds(bounds: tuple[float, float, float, float]) -> bool:
        try:
            left, top, width, height = map(float, bounds)
        except (TypeError, ValueError, OverflowError):
            return False
        return bool(
            all(math.isfinite(value) for value in (left, top, width, height))
            and width > 1.0
            and height > 1.0
        )

    def _on_screen(self, bounds: tuple[float, float, float, float]) -> bool:
        if self.screen_bounds is None:
            return True
        left, top, width, height = bounds
        screen_left, screen_top, screen_width, screen_height = self.screen_bounds
        return bool(
            left + width > screen_left
            and top + height > screen_top
            and left < screen_left + screen_width
            and top < screen_top + screen_height
        )

    @staticmethod
    def _fallback_fingerprint(hit: AXElementSnapshot) -> tuple[Any, ...]:
        left, top, width, height = hit.bounds
        return (
            hit.owner_pid,
            _canonical_label(hit.role),
            _canonical_label(hit.title),
            tuple(round(value, 1) for value in (left, top, width, height)),
        )

    def collect(
        self,
        sample_points: Sequence[AXSamplePoint],
        *,
        command: str,
        expected_pid: Optional[int] = None,
    ) -> AXCollectionResult:
        started = self.clock()
        records: list[tuple[AXElementSnapshot, frozenset[str]]] = []
        queried = 0
        errors = 0
        timed_out = False
        for sample in sample_points:
            if self.clock() - started > self.max_seconds:
                timed_out = True
                break
            queried += 1
            try:
                hit = self.adapter.lookup_actionable(
                    sample.point,
                    command=command,
                    expected_pid=expected_pid,
                    max_parent_depth=self.max_parent_depth,
                )
            except Exception:
                errors += 1
                continue
            if (
                hit is None
                or not hit.enabled
                or (expected_pid is not None and hit.owner_pid != int(expected_pid))
                or not self._valid_bounds(hit.bounds)
                or not self._on_screen(hit.bounds)
            ):
                continue
            duplicate_index: Optional[int] = None
            for index, (existing, _) in enumerate(records):
                same = False
                if hit.identity is not None and existing.identity is not None:
                    try:
                        same = bool(self.adapter.same_identity(
                            existing.identity, hit.identity
                        ))
                    except Exception:
                        same = False
                elif hit.identity is None and existing.identity is None:
                    same = self._fallback_fingerprint(existing) == self._fallback_fingerprint(hit)
                if same:
                    duplicate_index = index
                    break
            if duplicate_index is not None:
                existing, sources = records[duplicate_index]
                records[duplicate_index] = (existing, sources | sample.sources)
                continue
            records.append((hit, sample.sources))
            if len(records) >= self.max_candidates:
                break

        candidates = tuple(
            UIElementCandidate(
                candidate_id=f"A{index:02d}",
                role=hit.role,
                title=hit.title,
                bounds=hit.bounds,
                actions=hit.actions,
                owner_pid=hit.owner_pid,
                identity=hit.identity,
                semantics=hit.semantics,
                sample_sources=sources,
            )
            for index, (hit, sources) in enumerate(records)
        )
        return AXCollectionResult(candidates, queried, timed_out, errors)


class PendingState(str, Enum):
    IDLE = "idle"
    CHOICE = "choice"
    CONFIRMATION = "confirmation"


@dataclass(frozen=True)
class InteractionTransition:
    status: str
    state: PendingState
    candidate: Optional[UIElementCandidate] = None
    choices: tuple[UIElementCandidate, ...] = ()
    message: str = ""


class PendingInteractionMachine:
    """Bounded choice/confirmation state with monotonic TTLs."""

    def __init__(
        self,
        choice_ttl: float = 5.0,
        confirmation_ttl: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0.5 <= choice_ttl <= 30 or not 0.5 <= confirmation_ttl <= 30:
            raise ValueError("TTLs must be 0.5..30 seconds")
        self.choice_ttl = float(choice_ttl)
        self.confirmation_ttl = float(confirmation_ttl)
        self.clock = clock
        self.state = PendingState.IDLE
        self._expires_at: Optional[float] = None
        self._choices: tuple[UIElementCandidate, ...] = ()
        self._candidate: Optional[UIElementCandidate] = None
        self._requires_confirmation = False

    @property
    def expires_at(self) -> Optional[float]:
        """Current monotonic deadline, or ``None`` while idle.

        The UI reads this value instead of independently reconstructing a
        deadline, so its countdown cannot drift from the state machine.
        """

        return self._expires_at

    def _now(self, now: Optional[float]) -> float:
        value = _finite(self.clock() if now is None else now)
        if value is None:
            raise ValueError("now must be finite")
        return value

    def _clear(self) -> None:
        self.state = PendingState.IDLE
        self._expires_at = None
        self._choices = ()
        self._candidate = None
        self._requires_confirmation = False

    def expire(self, now: Optional[float] = None) -> Optional[InteractionTransition]:
        current = self._now(now)
        if (
            self.state != PendingState.IDLE
            and self._expires_at is not None
            and current >= self._expires_at
        ):
            self._clear()
            return InteractionTransition("expired", self.state, message="선택 시간 만료")
        return None

    def offer(
        self,
        command: ParsedCommand,
        decision: RankDecision,
        now: Optional[float] = None,
    ) -> InteractionTransition:
        current = self._now(now)
        self._clear()
        if decision.status == "none" or not decision.ranked:
            return InteractionTransition("no_candidate", self.state, message="후보 없음")
        if decision.status == "ambiguous":
            self.state = PendingState.CHOICE
            self._choices = tuple(item.candidate for item in decision.choices[:3])
            self._requires_confirmation = command.requires_confirmation
            self._expires_at = current + self.choice_ttl
            return InteractionTransition(
                "choice_required",
                self.state,
                choices=self._choices,
                message="1~3번 선택",
            )
        if decision.selected is None:
            return InteractionTransition("no_candidate", self.state, message="후보 없음")
        candidate = decision.selected.candidate
        if command.requires_confirmation:
            self.state = PendingState.CONFIRMATION
            self._candidate = candidate
            self._expires_at = current + self.confirmation_ttl
            return InteractionTransition(
                "confirmation_required",
                self.state,
                candidate=candidate,
                message="확인 또는 취소",
            )
        return InteractionTransition("ready", self.state, candidate=candidate)

    def handle(
        self,
        command: ParsedCommand,
        now: Optional[float] = None,
    ) -> InteractionTransition:
        current = self._now(now)
        expired = self.expire(current)
        if expired is not None:
            return expired
        if command.action == "cancel":
            self._clear()
            return InteractionTransition("cancelled", self.state, message="취소")
        if self.state == PendingState.CHOICE:
            if command.action != "choose" or command.ordinal is None:
                return InteractionTransition(
                    "choice_pending", self.state, choices=self._choices,
                    message="1~3번 선택",
                )
            index = command.ordinal - 1
            if not 0 <= index < len(self._choices):
                return InteractionTransition(
                    "invalid_choice", self.state, choices=self._choices,
                    message="없는 번호",
                )
            candidate = self._choices[index]
            if self._requires_confirmation:
                self.state = PendingState.CONFIRMATION
                self._candidate = candidate
                self._choices = ()
                self._expires_at = current + self.confirmation_ttl
                return InteractionTransition(
                    "confirmation_required", self.state, candidate=candidate,
                    message="확인 또는 취소",
                )
            self._clear()
            return InteractionTransition("ready", self.state, candidate=candidate)
        if self.state == PendingState.CONFIRMATION:
            if command.action != "confirm":
                return InteractionTransition(
                    "confirmation_pending", self.state,
                    candidate=self._candidate, message="확인 또는 취소",
                )
            candidate = self._candidate
            self._clear()
            return InteractionTransition("ready", self.state, candidate=candidate)
        return InteractionTransition("idle", self.state)


@dataclass(frozen=True)
class InteractionLogRecord:
    timestamp: float
    application: str
    command: str
    command_action: str
    candidate_count: int
    selected_role: str = ""
    selected_title: str = ""
    top_score: float = 0.0
    second_score: float = 0.0
    used_trajectory: bool = False
    used_fallback_click: bool = False
    result: str = ""
    latency_ms: float = 0.0
    user_corrected: bool = False
    prediction_a: Optional[str] = None
    prediction_b: Optional[str] = None
    prediction_c: Optional[str] = None


class PrivacyJSONLLogger:
    """Append bounded interaction metadata to a mode-0600 JSONL file.

    Raw command/labels and deterministic content hashes are never persisted.
    Screenshots, audio, arbitrary dictionaries, and full accessibility trees
    are not accepted by this API.
    """

    _MAX_FILE_BYTES = 2 * 1024 * 1024
    _BACKUP_COUNT = 2
    _OUTCOME_CODES = frozenset(
        {
            "executed",
            "ready",
            "rejected",
            "cancelled",
            "no_match",
            "choice_required",
            "selection_expired",
            "confirmation_required",
            "error",
            "failed",
            "noop",
            "blocked",
            "stale",
            "expired",
        }
    )

    def __init__(self, path: os.PathLike[str] | str, *, fsync: bool = False) -> None:
        self.path = Path(path)
        self.fsync = bool(fsync)
        self._lock = threading.Lock()

    @staticmethod
    def _bounded_text(value: Any, limit: int) -> str:
        text = unicodedata.normalize("NFKC", str(value or ""))
        text = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()[:limit]

    @staticmethod
    def _bounded_score(value: Any) -> float:
        converted = _finite(value)
        return round(min(1.0, max(0.0, converted or 0.0)), 6)

    def _payload(self, record: InteractionLogRecord) -> dict[str, Any]:
        timestamp = _finite(record.timestamp)
        latency = _finite(record.latency_ms)
        outcome = self._bounded_text(record.result, 48).casefold()
        if outcome not in self._OUTCOME_CODES:
            outcome = "failed"
        return {
            "timestamp": timestamp if timestamp is not None else 0.0,
            "application": self._bounded_text(record.application, 96),
            "command_length": min(len(str(record.command or "")), 500),
            "command_action": self._bounded_text(record.command_action, 32),
            "candidate_count": min(1000, max(0, int(record.candidate_count))),
            "selected_role": self._bounded_text(record.selected_role, 48),
            "selected_title_length": min(
                len(str(record.selected_title or "")), 500
            ),
            "top_score": self._bounded_score(record.top_score),
            "second_score": self._bounded_score(record.second_score),
            "used_trajectory": bool(record.used_trajectory),
            "used_fallback_click": bool(record.used_fallback_click),
            "result": outcome,
            "latency_ms": round(min(600000.0, max(0.0, latency or 0.0)), 3),
            "user_corrected": bool(record.user_corrected),
            "prediction_a": self._bounded_text(record.prediction_a, 32) or None,
            "prediction_b": self._bounded_text(record.prediction_b, 32) or None,
            "prediction_c": self._bounded_text(record.prediction_c, 32) or None,
        }

    def log(self, record: InteractionLogRecord) -> None:
        payload = self._payload(record)
        encoded = (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        if len(encoded) > 4096:
            raise ValueError("interaction log record exceeds privacy bound")
        parent = self.path.parent
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        with self._lock:
            self._rotate_if_needed(len(encoded))
            descriptor = os.open(self.path, flags, 0o600)
            try:
                os.fchmod(descriptor, 0o600)
                remaining = memoryview(encoded)
                while remaining:
                    written = os.write(descriptor, remaining)
                    if written <= 0:
                        raise OSError("interaction log write made no progress")
                    remaining = remaining[written:]
                if self.fsync:
                    os.fsync(descriptor)
            finally:
                os.close(descriptor)
        mode = stat.S_IMODE(self.path.stat().st_mode)
        if mode != 0o600:
            raise PermissionError(f"unsafe interaction log mode: {oct(mode)}")

    def _rotate_if_needed(self, incoming_bytes: int) -> None:
        try:
            info = self.path.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise PermissionError("unsafe interaction log path")
        if info.st_size + int(incoming_bytes) <= self._MAX_FILE_BYTES:
            return
        oldest = self.path.with_name(
            f"{self.path.name}.{self._BACKUP_COUNT}"
        )
        try:
            oldest.unlink()
        except FileNotFoundError:
            pass
        for index in range(self._BACKUP_COUNT - 1, 0, -1):
            source = self.path.with_name(f"{self.path.name}.{index}")
            target = self.path.with_name(f"{self.path.name}.{index + 1}")
            if source.exists():
                source.replace(target)
        self.path.replace(self.path.with_name(f"{self.path.name}.1"))


__all__ = [
    "AXCandidateCollector",
    "AXCollectionResult",
    "AXElementSnapshot",
    "AXPointAdapter",
    "AXSamplePoint",
    "AXUnavailableError",
    "CursorPoint",
    "InteractionLogRecord",
    "InteractionTransition",
    "NativeScreenAssistantAXAdapter",
    "ParsedCommand",
    "PendingInteractionMachine",
    "PendingState",
    "PredictionSet",
    "PrivacyJSONLLogger",
    "RankDecision",
    "RankedCandidate",
    "SpatialHint",
    "TrajectoryBuffer",
    "TrajectorySnapshot",
    "UIElementCandidate",
    "build_ax_sample_points",
    "candidate_command_match",
    "circular_grid_points",
    "parse_short_command",
    "point_to_rect_distance",
    "predict_abc",
    "rank_candidates",
]
