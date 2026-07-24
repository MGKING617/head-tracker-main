"""Privacy-preserving, bounded personalization for Head Mouse.

The runtime can feed this module small *aggregate* observations.  It never
accepts transcripts, file names, window titles, screenshots, absolute cursor
coordinates, or face landmarks for persistence.  Raw samples remain owned by
the caller; only fixed-size histograms and allow-listed counters are stored.

Motion recommendations are deliberately conservative:

* enough evidence is required before a value changes;
* every recommendation has an absolute safety range;
* each completed evidence batch permits only one additional small step.

The number of completed batches is persisted through fixed histograms, so the
same defaults can evolve across later launches without storing raw samples.
This keeps online learning bounded and prevents one noisy session from
changing the controls abruptly.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import threading
from typing import Any, Iterable, Mapping, Optional

from search_providers import SEARCH_PROVIDER_IDS


PROFILE_SCHEMA_VERSION = 1
PROFILE_MAX_BYTES = 64 * 1024
MAX_COUNTER = 65_535
MAX_SEARCH_PREFERENCE_EVIDENCE = 256
MAX_TARGET_DISTANCE_EVIDENCE = 256
MAX_HEAD_JITTER_EVIDENCE = 2_048
MAX_HEAD_EXTENT_EVIDENCE = 512
MAX_RECOMMENDATION_EPOCHS = 4

_LEGACY_SEARCH_ENGINES = (
    "google",
    "naver",
    "daum",
    "duckduckgo",
)
SUPPORTED_SEARCH_ENGINES = SEARCH_PROVIDER_IDS

ACTION_CATEGORIES = (
    "click",
    "double_click",
    "drag",
    "scroll",
    "voice_command",
    "text_command",
    "screen_action",
    "app_action",
    "web_search",
    "hotkey",
)

ACTION_SOURCES = (
    "head",
    "voice",
    "text",
    "agent",
    "accessibility",
    "vision",
)

DEFAULT_PROFILE_PATH = (
    Path.home()
    / "Library"
    / "Application Support"
    / "HeadMouse"
    / "adaptive-profile-v1.json"
)

# Histogram values are upper bounds.  Values beyond the last edge are placed
# in the last bin, so input size and output size always remain bounded.
TARGET_DISTANCE_EDGES = (
    20.0,
    40.0,
    60.0,
    80.0,
    100.0,
    120.0,
    160.0,
    200.0,
    240.0,
    320.0,
    480.0,
)
HEAD_JITTER_EDGES = (
    0.001,
    0.002,
    0.003,
    0.004,
    0.005,
    0.006,
    0.008,
    0.010,
    0.012,
    0.016,
    0.024,
    0.040,
    0.080,
    0.120,
)
HEAD_EXTENT_EDGES = (
    0.005,
    0.010,
    0.015,
    0.020,
    0.030,
    0.040,
    0.050,
    0.060,
    0.075,
    0.090,
    0.120,
)

_DIRECTIONS = ("left", "right", "up", "down")


class AdaptiveProfileError(ValueError):
    """Base error for a malformed or unsafe adaptive profile."""


class AdaptiveProfileSecurityError(AdaptiveProfileError):
    """Raised when a profile path or permission mode is unsafe."""


def _zero_counts(edges: Iterable[float]) -> list[int]:
    return [0 for _ in edges]


def _bounded_nonnegative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AdaptiveProfileError("profile counter must be an integer")
    if not 0 <= value <= MAX_COUNTER:
        raise AdaptiveProfileError("profile counter is outside its bound")
    return value


def _validated_counts(value: Any, expected_length: int) -> list[int]:
    if not isinstance(value, list) or len(value) != expected_length:
        raise AdaptiveProfileError("profile histogram has the wrong shape")
    return [_bounded_nonnegative_int(item) for item in value]


def _validated_engine_counts(value: Any) -> dict[str, int]:
    if type(value) is not dict:
        raise AdaptiveProfileError("search-engine counters have the wrong keys")
    keys = set(value)
    if (
        keys != set(SUPPORTED_SEARCH_ENGINES)
        and keys != set(_LEGACY_SEARCH_ENGINES)
    ):
        raise AdaptiveProfileError("search-engine counters have the wrong keys")
    return {
        engine: (
            _bounded_nonnegative_int(value[engine])
            if engine in value
            else 0
        )
        for engine in SUPPORTED_SEARCH_ENGINES
    }


def _empty_outcomes(keys: Iterable[str]) -> dict[str, list[int]]:
    return {key: [0, 0] for key in keys}


def _validated_outcomes(
    value: Any,
    expected_keys: tuple[str, ...],
) -> dict[str, list[int]]:
    if type(value) is not dict or set(value) != set(expected_keys):
        raise AdaptiveProfileError("action outcome counters have wrong keys")
    validated: dict[str, list[int]] = {}
    for key in expected_keys:
        pair = value[key]
        if not isinstance(pair, list) or len(pair) != 2:
            raise AdaptiveProfileError("action outcome counter has wrong shape")
        validated[key] = [
            _bounded_nonnegative_int(pair[0]),
            _bounded_nonnegative_int(pair[1]),
        ]
    return validated


def _finite_nonnegative(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(converted) or converted < 0.0:
        return None
    return converted


def _increment_bounded(
    counts: list[int],
    index: int,
    *,
    history_limit: int,
) -> None:
    """Increment one bin while keeping every counter bounded.

    A rolling half-decay keeps recent habits able to replace old ones. Ratios
    and quantiles remain useful while the profile can never grow or overflow.
    """

    if (
        _histogram_total(counts) >= max(2, int(history_limit))
        or counts[index] >= MAX_COUNTER
    ):
        for position, count in enumerate(counts):
            counts[position] = count // 2
    counts[index] += 1


def _increment_engine_count(counts: dict[str, int], engine: str) -> None:
    # A bounded rolling aggregate can follow a changed preference.  Without
    # this decay, thousands of old searches would make later choices inert.
    if (
        sum(counts.values()) >= MAX_SEARCH_PREFERENCE_EVIDENCE
        or counts[engine] >= MAX_COUNTER
    ):
        for key in SUPPORTED_SEARCH_ENGINES:
            counts[key] //= 2
    counts[engine] += 1


def _histogram_add(
    counts: list[int],
    edges: tuple[float, ...],
    value: Any,
    *,
    history_limit: int,
) -> bool:
    converted = _finite_nonnegative(value)
    if converted is None:
        return False
    index = min(bisect_left(edges, converted), len(edges) - 1)
    _increment_bounded(
        counts,
        index,
        history_limit=history_limit,
    )
    return True


def _histogram_total(counts: Iterable[int]) -> int:
    return sum(int(value) for value in counts)


def _evidence_epochs(counts: Iterable[int], minimum_samples: int) -> int:
    """Return bounded evidence batches for deterministic cumulative tuning."""

    return min(
        MAX_RECOMMENDATION_EPOCHS,
        _histogram_total(counts) // max(1, int(minimum_samples)),
    )


def _histogram_quantile(
    counts: list[int],
    edges: tuple[float, ...],
    quantile: float,
) -> Optional[float]:
    total = _histogram_total(counts)
    if total <= 0:
        return None
    q = min(1.0, max(0.0, float(quantile)))
    target = max(1, int(math.ceil(total * q)))
    cumulative = 0
    for count, edge in zip(counts, edges):
        cumulative += int(count)
        if cumulative >= target:
            return float(edge)
    return float(edges[-1])


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, float(value)))


def _bounded_step(
    desired: float,
    current: float,
    *,
    minimum: float,
    maximum: float,
    max_step: float,
) -> float:
    current_value = _clamp(current, minimum, maximum)
    stepped = _clamp(
        desired,
        current_value - abs(max_step),
        current_value + abs(max_step),
    )
    return _clamp(stepped, minimum, maximum)


@dataclass
class AdaptiveProfile:
    """Fixed-schema aggregate profile.

    All fields are categorical counters or fixed-bin histograms.  Adding an
    arbitrary string field requires changing the schema version and therefore
    cannot happen accidentally through an observation API.
    """

    search_engine_successes: dict[str, int] = field(
        default_factory=lambda: {
            engine: 0 for engine in SUPPORTED_SEARCH_ENGINES
        }
    )
    target_distance_counts: list[int] = field(
        default_factory=lambda: _zero_counts(TARGET_DISTANCE_EDGES)
    )
    head_jitter_x_counts: list[int] = field(
        default_factory=lambda: _zero_counts(HEAD_JITTER_EDGES)
    )
    head_jitter_y_counts: list[int] = field(
        default_factory=lambda: _zero_counts(HEAD_JITTER_EDGES)
    )
    head_extent_counts: dict[str, list[int]] = field(
        default_factory=lambda: {
            direction: _zero_counts(HEAD_EXTENT_EDGES)
            for direction in _DIRECTIONS
        }
    )
    action_outcomes: dict[str, list[int]] = field(
        default_factory=lambda: _empty_outcomes(ACTION_CATEGORIES)
    )
    source_outcomes: dict[str, list[int]] = field(
        default_factory=lambda: _empty_outcomes(ACTION_SOURCES)
    )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "search_engine_successes": {
                engine: int(self.search_engine_successes[engine])
                for engine in SUPPORTED_SEARCH_ENGINES
            },
            "target_distance_counts": list(self.target_distance_counts),
            "head_jitter_x_counts": list(self.head_jitter_x_counts),
            "head_jitter_y_counts": list(self.head_jitter_y_counts),
            "head_extent_counts": {
                direction: list(self.head_extent_counts[direction])
                for direction in _DIRECTIONS
            },
            # Each fixed pair is [successes, failures].  Categories and sources
            # are allow-listed; no command, label, or target string is stored.
            "action_outcomes": {
                category: list(self.action_outcomes[category])
                for category in ACTION_CATEGORIES
            },
            "source_outcomes": {
                source: list(self.source_outcomes[source])
                for source in ACTION_SOURCES
            },
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "AdaptiveProfile":
        expected_keys = {
            "schema_version",
            "search_engine_successes",
            "target_distance_counts",
            "head_jitter_x_counts",
            "head_jitter_y_counts",
            "head_extent_counts",
            "action_outcomes",
            "source_outcomes",
        }
        if type(payload) is not dict or set(payload) != expected_keys:
            raise AdaptiveProfileError("adaptive profile fields do not match")
        if payload["schema_version"] != PROFILE_SCHEMA_VERSION:
            raise AdaptiveProfileError("unsupported adaptive profile version")
        extents = payload["head_extent_counts"]
        if type(extents) is not dict or set(extents) != set(_DIRECTIONS):
            raise AdaptiveProfileError("head-extent counters have wrong keys")
        return cls(
            search_engine_successes=_validated_engine_counts(
                payload["search_engine_successes"]
            ),
            target_distance_counts=_validated_counts(
                payload["target_distance_counts"],
                len(TARGET_DISTANCE_EDGES),
            ),
            head_jitter_x_counts=_validated_counts(
                payload["head_jitter_x_counts"],
                len(HEAD_JITTER_EDGES),
            ),
            head_jitter_y_counts=_validated_counts(
                payload["head_jitter_y_counts"],
                len(HEAD_JITTER_EDGES),
            ),
            head_extent_counts={
                direction: _validated_counts(
                    extents[direction],
                    len(HEAD_EXTENT_EDGES),
                )
                for direction in _DIRECTIONS
            },
            action_outcomes=_validated_outcomes(
                payload["action_outcomes"],
                ACTION_CATEGORIES,
            ),
            source_outcomes=_validated_outcomes(
                payload["source_outcomes"],
                ACTION_SOURCES,
            ),
        )


class AdaptiveProfileStore:
    """Load and atomically save one private fixed-size JSON profile.

    ``load`` is fail-closed but non-fatal: a malformed or unsafe file returns a
    fresh profile and records the exception in ``last_error``.  The head mouse
    must remain usable even when personalization data is damaged.
    """

    def __init__(
        self,
        path: os.PathLike[str] | str = DEFAULT_PROFILE_PATH,
        *,
        max_bytes: int = PROFILE_MAX_BYTES,
    ) -> None:
        self.path = Path(path).expanduser()
        self.max_bytes = int(max_bytes)
        if self.max_bytes <= 0 or self.max_bytes > PROFILE_MAX_BYTES:
            raise ValueError("max_bytes must be within the profile size bound")
        self.last_error: Optional[BaseException] = None
        self._lock = threading.RLock()

    def _secure_parent(self) -> None:
        parent = self.path.parent
        if parent.exists():
            info = parent.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise AdaptiveProfileSecurityError(
                    "adaptive profile parent is not a private directory"
                )
            if stat.S_IMODE(info.st_mode) & 0o077:
                raise AdaptiveProfileSecurityError(
                    "adaptive profile directory permissions are too broad"
                )
            return
        parent.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.chmod(parent, 0o700)

    def _load_strict(self) -> AdaptiveProfile:
        try:
            file_info = self.path.lstat()
        except FileNotFoundError:
            return AdaptiveProfile()
        if stat.S_ISLNK(file_info.st_mode) or not stat.S_ISREG(file_info.st_mode):
            raise AdaptiveProfileSecurityError(
                "adaptive profile must be a regular non-symlink file"
            )
        if stat.S_IMODE(file_info.st_mode) != 0o600:
            raise AdaptiveProfileSecurityError(
                "adaptive profile permissions must be 0600"
            )
        if file_info.st_size > self.max_bytes:
            raise AdaptiveProfileError("adaptive profile exceeds size bound")

        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(self.path, flags)
        try:
            opened_info = os.fstat(descriptor)
            if (
                not stat.S_ISREG(opened_info.st_mode)
                or stat.S_IMODE(opened_info.st_mode) != 0o600
                or opened_info.st_size > self.max_bytes
            ):
                raise AdaptiveProfileSecurityError(
                    "adaptive profile changed during secure open"
                )
            chunks: list[bytes] = []
            remaining = self.max_bytes + 1
            while remaining > 0:
                chunk = os.read(descriptor, min(8192, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            encoded = b"".join(chunks)
        finally:
            os.close(descriptor)
        if len(encoded) > self.max_bytes:
            raise AdaptiveProfileError("adaptive profile exceeds size bound")
        try:
            payload = json.loads(encoded.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AdaptiveProfileError("adaptive profile is not valid JSON") from exc
        return AdaptiveProfile.from_payload(payload)

    def load(self) -> AdaptiveProfile:
        with self._lock:
            try:
                profile = self._load_strict()
            except (OSError, AdaptiveProfileError) as exc:
                self.last_error = exc
                return AdaptiveProfile()
            self.last_error = None
            return profile

    def save(self, profile: AdaptiveProfile) -> None:
        if not isinstance(profile, AdaptiveProfile):
            raise TypeError("profile must be an AdaptiveProfile")
        # Round-trip validation guarantees that manually mutated public lists
        # cannot smuggle an invalid counter or extra field into storage.
        payload = profile.to_payload()
        validated = AdaptiveProfile.from_payload(payload)
        encoded = (
            json.dumps(
                validated.to_payload(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        if len(encoded) > self.max_bytes:
            raise AdaptiveProfileError("adaptive profile exceeds size bound")

        with self._lock:
            self._secure_parent()
            try:
                existing_info = self.path.lstat()
            except FileNotFoundError:
                existing_info = None
            if existing_info is not None and (
                stat.S_ISLNK(existing_info.st_mode)
                or not stat.S_ISREG(existing_info.st_mode)
            ):
                raise AdaptiveProfileSecurityError(
                    "adaptive profile target is not a regular file"
                )
            temporary_path: Optional[str] = None
            try:
                descriptor, temporary_path = tempfile.mkstemp(
                    prefix=".adaptive-profile-",
                    suffix=".tmp",
                    dir=self.path.parent,
                )
                try:
                    os.fchmod(descriptor, 0o600)
                    remaining = memoryview(encoded)
                    while remaining:
                        written = os.write(descriptor, remaining)
                        if written <= 0:
                            raise OSError(
                                "adaptive profile write made no progress"
                            )
                        remaining = remaining[written:]
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                os.replace(temporary_path, self.path)
                temporary_path = None
                os.chmod(self.path, 0o600)
                try:
                    parent_descriptor = os.open(
                        self.path.parent,
                        os.O_RDONLY
                        | (getattr(os, "O_DIRECTORY", 0)),
                    )
                except OSError:
                    parent_descriptor = None
                if parent_descriptor is not None:
                    try:
                        os.fsync(parent_descriptor)
                    finally:
                        os.close(parent_descriptor)
            finally:
                if temporary_path is not None:
                    try:
                        os.unlink(temporary_path)
                    except FileNotFoundError:
                        pass
            self.last_error = None


@dataclass(frozen=True)
class MotionTuning:
    horizontal_deadzone: float
    horizontal_stop_deadzone: float
    vertical_deadzone: float
    vertical_stop_deadzone: float
    vertical_gain: float
    down_gain: float
    sensitivity: float


@dataclass(frozen=True)
class AdaptiveRuntimeSnapshot:
    search_engine: str
    intent_radius: float
    motion: MotionTuning


class AdaptiveLearner:
    """Bounded in-memory online learner backed by :class:`AdaptiveProfile`.

    Session caps prevent a runaway camera loop from dominating historical
    evidence.  The learner performs no I/O on observation calls; callers may
    invoke :meth:`flush` at a quiet point or during shutdown.
    """

    MIN_ENGINE_EXPLICIT_SUCCESSES = 5
    MIN_ENGINE_SHARE = 0.70
    MIN_TARGET_DISTANCE_SAMPLES = 10
    MIN_JITTER_SAMPLES = 120
    MIN_EXTENT_SAMPLES = 20

    MAX_SESSION_SEARCH_EVENTS = 100
    MAX_SESSION_TARGET_EVENTS = 200
    MAX_SESSION_HEAD_SAMPLES = 2_000
    MAX_SESSION_EXTENT_EVENTS = 200
    MAX_SESSION_ACTION_EVENTS = 500

    def __init__(
        self,
        profile: Optional[AdaptiveProfile] = None,
        *,
        store: Optional[AdaptiveProfileStore] = None,
    ) -> None:
        self.profile = profile if profile is not None else AdaptiveProfile()
        self.store = store
        self._lock = threading.RLock()
        self._session_search_events = 0
        self._session_target_events = 0
        self._session_head_samples = 0
        self._session_extent_events = 0
        self._session_action_events = 0
        self.dirty = False

    @classmethod
    def from_store(cls, store: AdaptiveProfileStore) -> "AdaptiveLearner":
        return cls(store.load(), store=store)

    def observe_search(
        self,
        engine: str,
        *,
        explicit: bool,
        success: bool,
    ) -> bool:
        """Learn only an explicitly requested search engine that succeeded."""

        normalized = str(engine or "").strip().casefold()
        if (
            normalized not in SUPPORTED_SEARCH_ENGINES
            or type(explicit) is not bool
            or type(success) is not bool
            or not explicit
            or not success
        ):
            return False
        with self._lock:
            if self._session_search_events >= self.MAX_SESSION_SEARCH_EVENTS:
                return False
            _increment_engine_count(
                self.profile.search_engine_successes,
                normalized,
            )
            self._session_search_events += 1
            self.dirty = True
        return True

    def record_search_engine(
        self,
        engine: str,
        *,
        explicit: bool,
        success: bool,
    ) -> bool:
        """Public integration name for an executed search result."""

        return self.observe_search(
            engine,
            explicit=explicit,
            success=success,
        )

    def preferred_search_engine(self, fallback: str = "google") -> str:
        fallback_value = str(fallback or "").strip().casefold()
        if fallback_value not in SUPPORTED_SEARCH_ENGINES:
            fallback_value = "google"
        with self._lock:
            counts = dict(self.profile.search_engine_successes)
        total = sum(counts.values())
        if total <= 0:
            return fallback_value
        best_count = max(counts.values())
        winners = [
            engine
            for engine in SUPPORTED_SEARCH_ENGINES
            if counts[engine] == best_count
        ]
        if len(winners) != 1:
            return fallback_value
        winner = winners[0]
        if (
            best_count < self.MIN_ENGINE_EXPLICIT_SUCCESSES
            or best_count / total < self.MIN_ENGINE_SHARE
        ):
            return fallback_value
        return winner

    def observe_target_outcome(
        self,
        distance_from_anchor: Any,
        *,
        success: bool,
    ) -> bool:
        """Record only the distance bucket of a successfully activated target."""

        if type(success) is not bool or not success:
            return False
        with self._lock:
            if self._session_target_events >= self.MAX_SESSION_TARGET_EVENTS:
                return False
            accepted = _histogram_add(
                self.profile.target_distance_counts,
                TARGET_DISTANCE_EDGES,
                distance_from_anchor,
                history_limit=MAX_TARGET_DISTANCE_EVIDENCE,
            )
            if accepted:
                self._session_target_events += 1
                self.dirty = True
            return accepted

    def observe_target_distance(
        self,
        distance_from_anchor: Any,
        *,
        success: bool,
    ) -> bool:
        """Public integration name for a target activation outcome."""

        return self.observe_target_outcome(
            distance_from_anchor,
            success=success,
        )

    def recommended_intent_radius(
        self,
        current_radius: float = 160.0,
        *,
        max_step: float = 10.0,
    ) -> float:
        """Recommend once per startup from the configured base radius.

        ``max_step`` is a per-evidence-batch value and is capped at 10 pixels.
        The runtime intentionally calls this only once before controllers are
        created; repeatedly feeding the returned value back as a new base is
        outside this method's contract.
        """

        with self._lock:
            counts = list(self.profile.target_distance_counts)
        per_epoch_step = _finite_nonnegative(max_step)
        if per_epoch_step is None:
            return _clamp(current_radius, 120.0, 220.0)
        per_epoch_step = min(10.0, per_epoch_step)
        evidence_epochs = _evidence_epochs(
            counts,
            self.MIN_TARGET_DISTANCE_SAMPLES,
        )
        if evidence_epochs <= 0:
            return _clamp(current_radius, 120.0, 220.0)
        p90 = _histogram_quantile(
            counts,
            TARGET_DISTANCE_EDGES,
            0.90,
        )
        assert p90 is not None
        desired = _clamp(p90 + 20.0, 120.0, 220.0)
        return _bounded_step(
            desired,
            current_radius,
            minimum=120.0,
            maximum=220.0,
            max_step=per_epoch_step * evidence_epochs,
        )

    def observe_neutral_head_jitter(
        self,
        horizontal_absolute_offset: Any,
        vertical_absolute_offset: Any,
        *,
        stable: bool,
    ) -> bool:
        """Record stable neutral jitter only; both axes must be valid."""

        if type(stable) is not bool or not stable:
            return False
        horizontal = _finite_nonnegative(horizontal_absolute_offset)
        vertical = _finite_nonnegative(vertical_absolute_offset)
        if horizontal is None or vertical is None:
            return False
        with self._lock:
            if self._session_head_samples >= self.MAX_SESSION_HEAD_SAMPLES:
                return False
            accepted_x = _histogram_add(
                self.profile.head_jitter_x_counts,
                HEAD_JITTER_EDGES,
                horizontal,
                history_limit=MAX_HEAD_JITTER_EVIDENCE,
            )
            accepted_y = _histogram_add(
                self.profile.head_jitter_y_counts,
                HEAD_JITTER_EDGES,
                vertical,
                history_limit=MAX_HEAD_JITTER_EVIDENCE,
            )
            if accepted_x and accepted_y:
                self._session_head_samples += 1
                self.dirty = True
                return True
        return False

    def observe_successful_head_extent(
        self,
        horizontal_offset: Any,
        vertical_offset: Any,
        *,
        success: bool,
    ) -> bool:
        """Record signed peak offsets from one successful movement episode."""

        if type(success) is not bool or not success:
            return False
        if isinstance(horizontal_offset, bool) or isinstance(
            vertical_offset, bool
        ):
            return False
        try:
            signed_horizontal = float(horizontal_offset)
            signed_vertical = float(vertical_offset)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(signed_horizontal) or not math.isfinite(
            signed_vertical
        ):
            return False
        horizontal = abs(signed_horizontal)
        vertical = abs(signed_vertical)
        horizontal_sign = math.copysign(1.0, signed_horizontal)
        vertical_sign = math.copysign(1.0, signed_vertical)
        if horizontal is None or vertical is None:
            return False
        if horizontal == 0.0 and vertical == 0.0:
            return False

        observations: list[tuple[str, float]] = []
        if horizontal > 0.0:
            observations.append(
                ("right" if horizontal_sign > 0.0 else "left", horizontal)
            )
        if vertical > 0.0:
            observations.append(
                ("down" if vertical_sign > 0.0 else "up", vertical)
            )
        with self._lock:
            if self._session_extent_events >= self.MAX_SESSION_EXTENT_EVENTS:
                return False
            accepted = False
            for direction, extent in observations:
                accepted = (
                    _histogram_add(
                        self.profile.head_extent_counts[direction],
                        HEAD_EXTENT_EDGES,
                        extent,
                        history_limit=MAX_HEAD_EXTENT_EVIDENCE,
                    )
                    or accepted
                )
            if accepted:
                self._session_extent_events += 1
                self.dirty = True
            return accepted

    def observe_head_sample(
        self,
        raw_x: Any,
        raw_y: Any,
        *,
        active: bool,
        stable_neutral: bool = False,
        purposeful_success: bool = False,
    ) -> bool:
        """Accept one active-frame sample without retaining its raw values.

        ``stable_neutral`` feeds only the jitter histograms.
        ``purposeful_success`` feeds only signed extent histograms.  The caller
        must keep calibration, recovery, voice, scroll, and drag frames out by
        passing ``active=False``.
        """

        if (
            type(active) is not bool
            or type(stable_neutral) is not bool
            or type(purposeful_success) is not bool
            or not active
        ):
            return False
        if stable_neutral and purposeful_success:
            # One sample cannot be both settled neutral jitter and the peak of
            # an intentional movement episode.
            return False
        accepted = False
        if stable_neutral:
            try:
                jitter_x = abs(float(raw_x))
                jitter_y = abs(float(raw_y))
            except (TypeError, ValueError, OverflowError):
                return False
            accepted = self.observe_neutral_head_jitter(
                jitter_x,
                jitter_y,
                stable=True,
            )
        if purposeful_success:
            accepted = (
                self.observe_successful_head_extent(
                    raw_x,
                    raw_y,
                    success=True,
                )
                or accepted
            )
        return accepted

    @staticmethod
    def _increment_outcome_pair(pair: list[int], success: bool) -> None:
        index = 0 if success else 1
        if pair[index] >= MAX_COUNTER:
            pair[0] //= 2
            pair[1] //= 2
        pair[index] += 1

    def observe_action(
        self,
        category: str,
        source: str,
        *,
        success: bool,
    ) -> bool:
        """Store one categorical outcome with no command or target content."""

        normalized_category = str(category or "").strip().casefold()
        normalized_source = str(source or "").strip().casefold()
        if (
            normalized_category not in ACTION_CATEGORIES
            or normalized_source not in ACTION_SOURCES
            or type(success) is not bool
        ):
            return False
        with self._lock:
            if self._session_action_events >= self.MAX_SESSION_ACTION_EVENTS:
                return False
            self._increment_outcome_pair(
                self.profile.action_outcomes[normalized_category],
                success,
            )
            self._increment_outcome_pair(
                self.profile.source_outcomes[normalized_source],
                success,
            )
            self._session_action_events += 1
            self.dirty = True
        return True

    def planner_hints(self) -> dict[str, Any]:
        """Return small aggregate hints for a semantic planner.

        Only fixed allow-listed enums and coarse success ratios leave the
        profile.  Raw commands, targets, file names, URLs, coordinates, and
        timestamps are never accepted or returned by this class.
        """
        with self._lock:
            action_outcomes = {
                name: tuple(values)
                for name, values in self.profile.action_outcomes.items()
            }
            source_outcomes = {
                name: tuple(values)
                for name, values in self.profile.source_outcomes.items()
            }
        reliable_actions: list[dict[str, Any]] = []
        for name in ACTION_CATEGORIES:
            successes, failures = action_outcomes[name]
            total = successes + failures
            if total < 4 or successes / total < 0.75:
                continue
            reliable_actions.append(
                {
                    "action": name,
                    "success_rate": round(successes / total, 2),
                    "evidence": min(total, 32),
                }
            )
        reliable_actions.sort(
            key=lambda item: (
                -float(item["success_rate"]),
                -int(item["evidence"]),
                str(item["action"]),
            )
        )
        reliable_sources: list[dict[str, Any]] = []
        for name in ACTION_SOURCES:
            successes, failures = source_outcomes[name]
            total = successes + failures
            if total < 4 or successes / total < 0.75:
                continue
            reliable_sources.append(
                {
                    "source": name,
                    "success_rate": round(successes / total, 2),
                    "evidence": min(total, 32),
                }
            )
        reliable_sources.sort(
            key=lambda item: (
                -float(item["success_rate"]),
                -int(item["evidence"]),
                str(item["source"]),
            )
        )
        return {
            "default_search_engine": self.preferred_search_engine(),
            "reliable_actions": reliable_actions[:3],
            "reliable_sources": reliable_sources[:2],
        }

    @staticmethod
    def _extent_value(
        counts: Mapping[str, list[int]],
        direction: str,
    ) -> Optional[float]:
        values = counts[direction]
        if _histogram_total(values) < AdaptiveLearner.MIN_EXTENT_SAMPLES:
            return None
        return _histogram_quantile(values, HEAD_EXTENT_EDGES, 0.80)

    def motion_tuning(
        self,
        *,
        horizontal_deadzone: float = 0.020,
        vertical_deadzone: float = 0.010,
        vertical_gain: float = 1.0,
        down_gain: float = 1.6,
        sensitivity: float = 1.56,
    ) -> MotionTuning:
        """Return evidence-gated and step-limited motion recommendations."""

        with self._lock:
            jitter_x = list(self.profile.head_jitter_x_counts)
            jitter_y = list(self.profile.head_jitter_y_counts)
            extents = {
                direction: list(values)
                for direction, values in self.profile.head_extent_counts.items()
            }

        horizontal_value = _clamp(horizontal_deadzone, 0.016, 0.032)
        horizontal_jitter_epochs = _evidence_epochs(
            jitter_x,
            self.MIN_JITTER_SAMPLES,
        )
        if horizontal_jitter_epochs > 0:
            jitter_p95_x = _histogram_quantile(
                jitter_x,
                HEAD_JITTER_EDGES,
                0.95,
            )
            assert jitter_p95_x is not None
            horizontal_value = _bounded_step(
                max(horizontal_value, 3.0 * jitter_p95_x),
                horizontal_value,
                minimum=0.016,
                maximum=0.032,
                max_step=0.001 * horizontal_jitter_epochs,
            )

        vertical_value = _clamp(vertical_deadzone, 0.007, 0.018)
        vertical_jitter_epochs = _evidence_epochs(
            jitter_y,
            self.MIN_JITTER_SAMPLES,
        )
        if vertical_jitter_epochs > 0:
            jitter_p95_y = _histogram_quantile(
                jitter_y,
                HEAD_JITTER_EDGES,
                0.95,
            )
            assert jitter_p95_y is not None
            vertical_value = _bounded_step(
                max(vertical_value, 3.0 * jitter_p95_y),
                vertical_value,
                minimum=0.007,
                maximum=0.018,
                max_step=0.001 * vertical_jitter_epochs,
            )

        left = self._extent_value(extents, "left")
        right = self._extent_value(extents, "right")
        up = self._extent_value(extents, "up")
        down = self._extent_value(extents, "down")

        sensitivity_value = _clamp(sensitivity, 1.30, 1.90)
        horizontal_extents = [
            value for value in (left, right) if value is not None
        ]
        if horizontal_extents:
            horizontal_extent_epochs = max(
                _evidence_epochs(
                    extents[direction],
                    self.MIN_EXTENT_SAMPLES,
                )
                for direction, value in (("left", left), ("right", right))
                if value is not None
            )
            comfortable_horizontal = sum(horizontal_extents) / len(
                horizontal_extents
            )
            desired_sensitivity = (
                sensitivity_value
                * 0.060
                / max(comfortable_horizontal, HEAD_EXTENT_EDGES[0])
            )
            sensitivity_value = _bounded_step(
                desired_sensitivity,
                sensitivity_value,
                minimum=1.30,
                maximum=1.90,
                max_step=0.05 * horizontal_extent_epochs,
            )

        vertical_gain_value = _clamp(vertical_gain, 0.85, 1.30)
        if up is not None:
            up_extent_epochs = _evidence_epochs(
                extents["up"],
                self.MIN_EXTENT_SAMPLES,
            )
            desired_vertical_gain = (
                vertical_gain_value
                * 0.050
                / max(up, HEAD_EXTENT_EDGES[0])
            )
            vertical_gain_value = _bounded_step(
                desired_vertical_gain,
                vertical_gain_value,
                minimum=0.85,
                maximum=1.30,
                max_step=0.05 * up_extent_epochs,
            )

        down_gain_value = _clamp(down_gain, 1.30, 2.20)
        if down is not None:
            down_extent_epochs = _evidence_epochs(
                extents["down"],
                self.MIN_EXTENT_SAMPLES,
            )
            desired_down_gain = (
                down_gain_value
                * 0.050
                / max(down, HEAD_EXTENT_EDGES[0])
            )
            down_gain_value = _bounded_step(
                desired_down_gain,
                down_gain_value,
                minimum=1.30,
                maximum=2.20,
                max_step=0.05 * down_extent_epochs,
            )

        horizontal_stop = min(
            horizontal_value - 0.001,
            horizontal_value * 0.85,
        )
        vertical_stop = min(
            vertical_value - 0.001,
            vertical_value * 0.80,
        )
        return MotionTuning(
            horizontal_deadzone=round(horizontal_value, 6),
            horizontal_stop_deadzone=round(max(0.0, horizontal_stop), 6),
            vertical_deadzone=round(vertical_value, 6),
            vertical_stop_deadzone=round(max(0.0, vertical_stop), 6),
            vertical_gain=round(vertical_gain_value, 6),
            down_gain=round(down_gain_value, 6),
            sensitivity=round(sensitivity_value, 6),
        )

    def runtime_snapshot(
        self,
        *,
        fallback_search_engine: str = "google",
        intent_radius: float = 160.0,
        horizontal_deadzone: float = 0.020,
        vertical_deadzone: float = 0.010,
        vertical_gain: float = 1.0,
        down_gain: float = 1.6,
        sensitivity: float = 1.56,
    ) -> AdaptiveRuntimeSnapshot:
        return AdaptiveRuntimeSnapshot(
            search_engine=self.preferred_search_engine(
                fallback_search_engine
            ),
            intent_radius=self.recommended_intent_radius(intent_radius),
            motion=self.motion_tuning(
                horizontal_deadzone=horizontal_deadzone,
                vertical_deadzone=vertical_deadzone,
                vertical_gain=vertical_gain,
                down_gain=down_gain,
                sensitivity=sensitivity,
            ),
        )

    def snapshot(self, **base_values: Any) -> AdaptiveRuntimeSnapshot:
        """Short public alias used by the runtime integration."""

        return self.runtime_snapshot(**base_values)

    def flush(self) -> bool:
        """Persist if dirty.  Observation methods themselves never perform I/O."""

        with self._lock:
            if not self.dirty or self.store is None:
                return False
            self.store.save(self.profile)
            self.dirty = False
            return True

    def close(self) -> bool:
        """Flush the bounded profile during idempotent runtime cleanup."""

        return self.flush()


__all__ = [
    "ACTION_CATEGORIES",
    "ACTION_SOURCES",
    "AdaptiveLearner",
    "AdaptiveProfile",
    "AdaptiveProfileError",
    "AdaptiveProfileSecurityError",
    "AdaptiveProfileStore",
    "AdaptiveRuntimeSnapshot",
    "DEFAULT_PROFILE_PATH",
    "HEAD_EXTENT_EDGES",
    "HEAD_JITTER_EDGES",
    "MAX_COUNTER",
    "MAX_HEAD_EXTENT_EVIDENCE",
    "MAX_HEAD_JITTER_EVIDENCE",
    "MAX_RECOMMENDATION_EPOCHS",
    "MAX_SEARCH_PREFERENCE_EVIDENCE",
    "MAX_TARGET_DISTANCE_EVIDENCE",
    "MotionTuning",
    "PROFILE_MAX_BYTES",
    "PROFILE_SCHEMA_VERSION",
    "SUPPORTED_SEARCH_ENGINES",
    "TARGET_DISTANCE_EDGES",
]
