"""Bounded, content-free long-term memory for the computer-control agent.

This module deliberately cannot persist a transcript, query, file name, window
title, URL, coordinate, screenshot, or wall-clock timestamp.  Callers submit a
strict :class:`CanonicalAgentEvent` made only from fixed enums and a verified
outcome.  The resulting profile contains at most 64 aggregate route records.

The memory is a routing hint, not an execution authority.  It records which
canonical tool paths worked in coarse application/time contexts; it never
stores tool arguments or user content.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
from typing import Any, Iterable, Iterator, Optional, TypeVar


MEMORY_SCHEMA_VERSION = 1
MEMORY_MAX_BYTES = 64 * 1024
MAX_ROUTES = 64
MAX_ROUTE_STEPS = 6
MAX_ROUTE_EVIDENCE = 256
MAX_COUNTER = 65_535
MAX_SESSION_EVENTS = 1_024
MAX_PLANNER_HINTS = 3
MAX_PLANNER_HINT_BYTES = 2 * 1024
MIN_HINT_EVIDENCE = 3
MIN_HINT_SUCCESSES = 2
MIN_HINT_SUCCESS_RATE = 2.0 / 3.0

DEFAULT_MEMORY_PATH = (
    Path.home()
    / "Library"
    / "Application Support"
    / "HeadMouse"
    / "agent-memory-v1.json"
)


class AgentIntent(str, Enum):
    """Content-free user-goal categories accepted by persistent memory."""

    ACTIVATE_APP = "activate_app"
    CLOSE_APP = "close_app"
    MINIMIZE_WINDOW = "minimize_window"
    OPEN_ITEM = "open_item"
    WEB_SEARCH = "web_search"
    OPEN_URL = "open_url"
    NAVIGATE = "navigate"
    ACTIVATE_TARGET = "activate_target"
    TEXT_ENTRY = "text_entry"
    SCROLL = "scroll"
    HOTKEY = "hotkey"
    DRAG = "drag"
    MEDIA_CONTROL = "media_control"
    FILE_OPERATION = "file_operation"
    SYSTEM_CONTROL = "system_control"
    COMMUNICATION = "communication"
    OBSERVE = "observe"


class AgentTool(str, Enum):
    """Canonical executor boundaries; arguments are intentionally absent."""

    APPKIT_ACTIVATE = "appkit_activate"
    ACCESSIBILITY_ACTION = "accessibility_action"
    FINDER_OPEN = "finder_open"
    BROWSER_OPEN = "browser_open"
    SEARCH_URL = "search_url"
    KEYBOARD_SHORTCUT = "keyboard_shortcut"
    POINTER_CLICK = "pointer_click"
    POINTER_DOUBLE_CLICK = "pointer_double_click"
    POINTER_DRAG = "pointer_drag"
    POINTER_SCROLL = "pointer_scroll"
    TEXT_INPUT = "text_input"
    COMPUTER_USE = "computer_use"
    SCREEN_OBSERVE = "screen_observe"
    WAIT = "wait"


class AgentAppContext(str, Enum):
    """Coarse foreground-application families, never app or window names."""

    UNKNOWN = "unknown"
    FINDER = "finder"
    BROWSER = "browser"
    TERMINAL = "terminal"
    EDITOR = "editor"
    MEDIA = "media"
    COMMUNICATION = "communication"
    SYSTEM_SETTINGS = "system_settings"
    OTHER = "other"


class AgentTimeBucket(str, Enum):
    """Coarse local-time context without a date or exact timestamp."""

    ANY = "any"
    WEEKDAY_NIGHT = "weekday_night"
    WEEKDAY_MORNING = "weekday_morning"
    WEEKDAY_AFTERNOON = "weekday_afternoon"
    WEEKDAY_EVENING = "weekday_evening"
    WEEKEND_NIGHT = "weekend_night"
    WEEKEND_MORNING = "weekend_morning"
    WEEKEND_AFTERNOON = "weekend_afternoon"
    WEEKEND_EVENING = "weekend_evening"


class AgentMemoryError(ValueError):
    """Base error for malformed or unsafe agent memory."""


class AgentMemorySecurityError(AgentMemoryError):
    """Raised when a memory path or its permissions are unsafe."""


_EnumT = TypeVar("_EnumT", bound=Enum)


def _require_enum(value: Any, enum_type: type[_EnumT], field_name: str) -> _EnumT:
    if type(value) is not enum_type:
        raise TypeError(f"{field_name} must be {enum_type.__name__}")
    return value


def _enum_from_payload(
    value: Any,
    enum_type: type[_EnumT],
    field_name: str,
) -> _EnumT:
    if type(value) is not str:
        raise AgentMemoryError(f"{field_name} must be a canonical enum string")
    try:
        return enum_type(value)
    except ValueError as exc:
        raise AgentMemoryError(
            f"{field_name} is not a supported canonical enum"
        ) from exc


def _bounded_counter(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AgentMemoryError(f"{field_name} must be an integer")
    if not 0 <= value <= MAX_COUNTER:
        raise AgentMemoryError(f"{field_name} is outside its bound")
    return value


def _validated_tools(value: Any, *, payload: bool) -> tuple[AgentTool, ...]:
    if payload:
        if not isinstance(value, list):
            raise AgentMemoryError("tools must be a JSON list")
        raw_tools: Iterable[Any] = value
    else:
        if type(value) is not tuple:
            raise TypeError("tools must be a tuple of AgentTool values")
        raw_tools = value
    tools = tuple(
        _enum_from_payload(item, AgentTool, "tool")
        if payload
        else _require_enum(item, AgentTool, "tool")
        for item in raw_tools
    )
    if not 1 <= len(tools) <= MAX_ROUTE_STEPS:
        error_type = AgentMemoryError if payload else ValueError
        raise error_type(f"tools must contain 1..{MAX_ROUTE_STEPS} steps")
    return tools


def _route_key(
    intent: AgentIntent,
    tools: tuple[AgentTool, ...],
    app_context: AgentAppContext,
    time_bucket: AgentTimeBucket,
) -> tuple[str, str, str, tuple[str, ...]]:
    return (
        intent.value,
        app_context.value,
        time_bucket.value,
        tuple(tool.value for tool in tools),
    )


@dataclass(frozen=True)
class CanonicalAgentEvent:
    """One verified, argument-free outcome offered to long-term memory."""

    intent: AgentIntent
    tools: tuple[AgentTool, ...]
    success: bool
    verified: bool
    app_context: AgentAppContext = AgentAppContext.UNKNOWN
    time_bucket: AgentTimeBucket = AgentTimeBucket.ANY

    def __post_init__(self) -> None:
        _require_enum(self.intent, AgentIntent, "intent")
        _validated_tools(self.tools, payload=False)
        _require_enum(self.app_context, AgentAppContext, "app_context")
        _require_enum(self.time_bucket, AgentTimeBucket, "time_bucket")
        if type(self.success) is not bool:
            raise TypeError("success must be bool")
        if type(self.verified) is not bool:
            raise TypeError("verified must be bool")


@dataclass
class RouteStats:
    """Mutable aggregate for one canonical route and coarse context."""

    intent: AgentIntent
    tools: tuple[AgentTool, ...]
    app_context: AgentAppContext = AgentAppContext.UNKNOWN
    time_bucket: AgentTimeBucket = AgentTimeBucket.ANY
    successes: int = 0
    failures: int = 0
    last_epoch: int = 0

    def __post_init__(self) -> None:
        _require_enum(self.intent, AgentIntent, "intent")
        self.tools = _validated_tools(self.tools, payload=False)
        _require_enum(self.app_context, AgentAppContext, "app_context")
        _require_enum(self.time_bucket, AgentTimeBucket, "time_bucket")
        self.successes = _bounded_counter(self.successes, "successes")
        self.failures = _bounded_counter(self.failures, "failures")
        self.last_epoch = _bounded_counter(self.last_epoch, "last_epoch")

    @property
    def key(self) -> tuple[str, str, str, tuple[str, ...]]:
        return _route_key(
            self.intent,
            self.tools,
            self.app_context,
            self.time_bucket,
        )

    @property
    def evidence(self) -> int:
        return self.successes + self.failures

    @property
    def success_rate(self) -> float:
        return self.successes / self.evidence if self.evidence else 0.0

    def to_payload(self) -> dict[str, Any]:
        return {
            "intent": self.intent.value,
            "tools": [tool.value for tool in self.tools],
            "app_context": self.app_context.value,
            "time_bucket": self.time_bucket.value,
            "successes": int(self.successes),
            "failures": int(self.failures),
            "last_epoch": int(self.last_epoch),
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "RouteStats":
        expected = {
            "intent",
            "tools",
            "app_context",
            "time_bucket",
            "successes",
            "failures",
            "last_epoch",
        }
        if type(payload) is not dict or set(payload) != expected:
            raise AgentMemoryError("route fields do not match the fixed schema")
        return cls(
            intent=_enum_from_payload(
                payload["intent"], AgentIntent, "intent"
            ),
            tools=_validated_tools(payload["tools"], payload=True),
            app_context=_enum_from_payload(
                payload["app_context"], AgentAppContext, "app_context"
            ),
            time_bucket=_enum_from_payload(
                payload["time_bucket"], AgentTimeBucket, "time_bucket"
            ),
            successes=_bounded_counter(payload["successes"], "successes"),
            failures=_bounded_counter(payload["failures"], "failures"),
            last_epoch=_bounded_counter(payload["last_epoch"], "last_epoch"),
        )


@dataclass(frozen=True)
class PlannerHint:
    """One content-free route suggestion safe to serialize into a prompt."""

    intent: AgentIntent
    tools: tuple[AgentTool, ...]
    confidence: float
    evidence: int
    context_specificity: int

    def __post_init__(self) -> None:
        _require_enum(self.intent, AgentIntent, "intent")
        _validated_tools(self.tools, payload=False)
        if isinstance(self.confidence, bool) or not isinstance(
            self.confidence, (int, float)
        ):
            raise TypeError("confidence must be numeric")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be 0..1")
        if (
            isinstance(self.evidence, bool)
            or not isinstance(self.evidence, int)
            or not 0 <= self.evidence <= MAX_ROUTE_EVIDENCE
        ):
            raise ValueError("evidence is outside its bound")
        if (
            isinstance(self.context_specificity, bool)
            or not isinstance(self.context_specificity, int)
            or not 0 <= self.context_specificity <= 2
        ):
            raise ValueError("context_specificity must be 0..2")

    def to_payload(self) -> dict[str, Any]:
        return {
            "intent": self.intent.value,
            "tools": [tool.value for tool in self.tools],
            "confidence": round(float(self.confidence), 4),
            "evidence": int(self.evidence),
            "context_specificity": int(self.context_specificity),
        }


@dataclass(frozen=True)
class PlannerHints:
    """A prompt-safe collection capped by count and encoded byte size."""

    routes: tuple[PlannerHint, ...] = ()

    def __post_init__(self) -> None:
        if type(self.routes) is not tuple:
            raise TypeError("routes must be a tuple")
        if len(self.routes) > MAX_PLANNER_HINTS:
            raise ValueError("too many planner hints")
        if any(type(route) is not PlannerHint for route in self.routes):
            raise TypeError("routes must contain PlannerHint values")
        if len(self.to_json().encode("utf-8")) > MAX_PLANNER_HINT_BYTES:
            raise ValueError("planner hints exceed their byte bound")

    def __len__(self) -> int:
        return len(self.routes)

    def __iter__(self) -> Iterator[PlannerHint]:
        return iter(self.routes)

    def to_payload(self) -> dict[str, Any]:
        return {"routes": [route.to_payload() for route in self.routes]}

    def to_json(self) -> str:
        return json.dumps(
            self.to_payload(),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )


@dataclass
class AgentMemoryProfile:
    """Strict fixed-schema profile containing no user-authored text."""

    epoch: int = 0
    routes: list[RouteStats] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        ordered = sorted(self.routes, key=lambda route: route.key)
        return {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "epoch": int(self.epoch),
            "routes": [route.to_payload() for route in ordered],
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "AgentMemoryProfile":
        expected = {"schema_version", "epoch", "routes"}
        if type(payload) is not dict or set(payload) != expected:
            raise AgentMemoryError("agent memory fields do not match")
        if payload["schema_version"] != MEMORY_SCHEMA_VERSION:
            raise AgentMemoryError("unsupported agent memory version")
        epoch = _bounded_counter(payload["epoch"], "epoch")
        raw_routes = payload["routes"]
        if not isinstance(raw_routes, list) or len(raw_routes) > MAX_ROUTES:
            raise AgentMemoryError("route collection exceeds its bound")
        routes = [RouteStats.from_payload(item) for item in raw_routes]
        keys = [route.key for route in routes]
        if len(set(keys)) != len(keys):
            raise AgentMemoryError("duplicate canonical route")
        return cls(epoch=epoch, routes=routes)

    def _context_specificity(
        self,
        route: RouteStats,
        app_context: AgentAppContext,
        time_bucket: AgentTimeBucket,
    ) -> Optional[int]:
        if route.app_context == app_context:
            app_score = (
                0 if app_context == AgentAppContext.UNKNOWN else 1
            )
        elif route.app_context == AgentAppContext.UNKNOWN:
            app_score = 0
        else:
            return None
        if route.time_bucket == time_bucket:
            time_score = (
                0 if time_bucket == AgentTimeBucket.ANY else 1
            )
        elif route.time_bucket == AgentTimeBucket.ANY:
            time_score = 0
        else:
            return None
        return app_score + time_score

    def planner_hints(
        self,
        intent: AgentIntent,
        *,
        app_context: AgentAppContext = AgentAppContext.UNKNOWN,
        time_bucket: AgentTimeBucket = AgentTimeBucket.ANY,
    ) -> PlannerHints:
        """Return up to three proven paths for the requested canonical intent."""

        _require_enum(intent, AgentIntent, "intent")
        _require_enum(app_context, AgentAppContext, "app_context")
        _require_enum(time_bucket, AgentTimeBucket, "time_bucket")
        ranked: list[tuple[RouteStats, int]] = []
        for route in self.routes:
            if route.intent != intent:
                continue
            specificity = self._context_specificity(
                route, app_context, time_bucket
            )
            if specificity is None:
                continue
            if (
                route.evidence < MIN_HINT_EVIDENCE
                or route.successes < MIN_HINT_SUCCESSES
                or route.success_rate < MIN_HINT_SUCCESS_RATE
            ):
                continue
            ranked.append((route, specificity))
        ranked.sort(
            key=lambda item: (
                -item[1],
                -item[0].success_rate,
                -item[0].successes,
                -item[0].evidence,
                -item[0].last_epoch,
                item[0].key,
            )
        )

        selected: list[PlannerHint] = []
        seen_tools: set[tuple[AgentTool, ...]] = set()
        for route, specificity in ranked:
            if route.tools in seen_tools:
                continue
            hint = PlannerHint(
                intent=route.intent,
                tools=route.tools,
                confidence=route.success_rate,
                evidence=min(route.evidence, MAX_ROUTE_EVIDENCE),
                context_specificity=specificity,
            )
            candidate = PlannerHints(tuple((*selected, hint)))
            if len(candidate.to_json().encode("utf-8")) > MAX_PLANNER_HINT_BYTES:
                break
            selected.append(hint)
            seen_tools.add(route.tools)
            if len(selected) >= MAX_PLANNER_HINTS:
                break
        return PlannerHints(tuple(selected))

    def planner_hints_for_context(
        self,
        *,
        app_context: AgentAppContext = AgentAppContext.UNKNOWN,
        time_bucket: AgentTimeBucket = AgentTimeBucket.ANY,
    ) -> PlannerHints:
        """Return the strongest proven routes across canonical intents."""
        _require_enum(app_context, AgentAppContext, "app_context")
        _require_enum(time_bucket, AgentTimeBucket, "time_bucket")
        ranked: list[tuple[RouteStats, int]] = []
        for route in self.routes:
            specificity = self._context_specificity(
                route, app_context, time_bucket
            )
            if specificity is None:
                continue
            if (
                route.evidence < MIN_HINT_EVIDENCE
                or route.successes < MIN_HINT_SUCCESSES
                or route.success_rate < MIN_HINT_SUCCESS_RATE
            ):
                continue
            ranked.append((route, specificity))
        ranked.sort(
            key=lambda item: (
                -item[1],
                -item[0].success_rate,
                -item[0].successes,
                -item[0].evidence,
                -item[0].last_epoch,
                item[0].key,
            )
        )
        selected: list[PlannerHint] = []
        seen: set[tuple[AgentIntent, tuple[AgentTool, ...]]] = set()
        for route, specificity in ranked:
            identity = (route.intent, route.tools)
            if identity in seen:
                continue
            hint = PlannerHint(
                intent=route.intent,
                tools=route.tools,
                confidence=route.success_rate,
                evidence=min(route.evidence, MAX_ROUTE_EVIDENCE),
                context_specificity=specificity,
            )
            candidate = PlannerHints(tuple((*selected, hint)))
            if len(candidate.to_json().encode("utf-8")) > MAX_PLANNER_HINT_BYTES:
                break
            selected.append(hint)
            seen.add(identity)
            if len(selected) >= MAX_PLANNER_HINTS:
                break
        return PlannerHints(tuple(selected))


class AgentMemoryStore:
    """Load and atomically save one private, bounded memory profile."""

    def __init__(
        self,
        path: os.PathLike[str] | str = DEFAULT_MEMORY_PATH,
        *,
        max_bytes: int = MEMORY_MAX_BYTES,
    ) -> None:
        self.path = Path(path).expanduser()
        self.max_bytes = int(max_bytes)
        if self.max_bytes <= 0 or self.max_bytes > MEMORY_MAX_BYTES:
            raise ValueError("max_bytes must be within the memory size bound")
        self.last_error: Optional[BaseException] = None
        self._lock = threading.RLock()

    def _check_parent(self, *, create: bool) -> bool:
        parent = self.path.parent
        try:
            info = parent.lstat()
        except FileNotFoundError:
            if not create:
                return False
            parent.mkdir(mode=0o700, parents=True, exist_ok=False)
            os.chmod(parent, 0o700)
            info = parent.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise AgentMemorySecurityError(
                "agent memory parent is not a private directory"
            )
        if stat.S_IMODE(info.st_mode) & 0o077:
            raise AgentMemorySecurityError(
                "agent memory directory permissions are too broad"
            )
        return True

    def _load_strict(self) -> AgentMemoryProfile:
        if not self._check_parent(create=False):
            return AgentMemoryProfile()
        try:
            file_info = self.path.lstat()
        except FileNotFoundError:
            return AgentMemoryProfile()
        if stat.S_ISLNK(file_info.st_mode) or not stat.S_ISREG(file_info.st_mode):
            raise AgentMemorySecurityError(
                "agent memory must be a regular non-symlink file"
            )
        if stat.S_IMODE(file_info.st_mode) != 0o600:
            raise AgentMemorySecurityError(
                "agent memory permissions must be 0600"
            )
        if file_info.st_size > self.max_bytes:
            raise AgentMemoryError("agent memory exceeds size bound")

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
                or opened_info.st_dev != file_info.st_dev
                or opened_info.st_ino != file_info.st_ino
            ):
                raise AgentMemorySecurityError(
                    "agent memory changed during secure open"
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
            raise AgentMemoryError("agent memory exceeds size bound")
        try:
            payload = json.loads(encoded.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AgentMemoryError("agent memory is not valid JSON") from exc
        return AgentMemoryProfile.from_payload(payload)

    def load(self) -> AgentMemoryProfile:
        with self._lock:
            try:
                profile = self._load_strict()
            except (OSError, AgentMemoryError) as exc:
                self.last_error = exc
                return AgentMemoryProfile()
            self.last_error = None
            return profile

    def _encoded_profile(self, profile: AgentMemoryProfile) -> bytes:
        if not isinstance(profile, AgentMemoryProfile):
            raise TypeError("profile must be AgentMemoryProfile")
        validated = AgentMemoryProfile.from_payload(profile.to_payload())
        encoded = (
            json.dumps(
                validated.to_payload(),
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        if len(encoded) > self.max_bytes:
            raise AgentMemoryError("agent memory exceeds size bound")
        return encoded

    def save(self, profile: AgentMemoryProfile) -> None:
        encoded = self._encoded_profile(profile)
        with self._lock:
            self._check_parent(create=True)
            try:
                existing_info = self.path.lstat()
            except FileNotFoundError:
                existing_info = None
            if existing_info is not None and (
                stat.S_ISLNK(existing_info.st_mode)
                or not stat.S_ISREG(existing_info.st_mode)
            ):
                raise AgentMemorySecurityError(
                    "agent memory target is not a regular file"
                )

            temporary_path: Optional[str] = None
            try:
                descriptor, temporary_path = tempfile.mkstemp(
                    prefix=".agent-memory-",
                    suffix=".tmp",
                    dir=self.path.parent,
                )
                try:
                    os.fchmod(descriptor, 0o600)
                    remaining = memoryview(encoded)
                    while remaining:
                        written = os.write(descriptor, remaining)
                        if written <= 0:
                            raise OSError("agent memory write made no progress")
                        remaining = remaining[written:]
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                os.replace(temporary_path, self.path)
                temporary_path = None
                os.chmod(self.path, 0o600)
                parent_descriptor: Optional[int]
                try:
                    parent_descriptor = os.open(
                        self.path.parent,
                        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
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


class AgentMemoryLearner:
    """Thread-safe online learner for verified canonical route outcomes."""

    def __init__(
        self,
        profile: Optional[AgentMemoryProfile] = None,
        *,
        store: Optional[AgentMemoryStore] = None,
    ) -> None:
        self.profile = (
            profile if profile is not None else AgentMemoryProfile()
        )
        # Reject a manually constructed malformed starting profile.
        self.profile = AgentMemoryProfile.from_payload(
            self.profile.to_payload()
        )
        self.store = store
        self._lock = threading.RLock()
        self._session_events = 0
        self.dirty = False

    @classmethod
    def from_store(cls, store: AgentMemoryStore) -> "AgentMemoryLearner":
        if not isinstance(store, AgentMemoryStore):
            raise TypeError("store must be AgentMemoryStore")
        return cls(store.load(), store=store)

    def _advance_epoch(self) -> int:
        if self.profile.epoch >= MAX_COUNTER:
            self.profile.epoch //= 2
            for route in self.profile.routes:
                route.last_epoch //= 2
        self.profile.epoch += 1
        return self.profile.epoch

    @staticmethod
    def _increment(record: RouteStats, success: bool) -> None:
        while (
            record.evidence >= MAX_ROUTE_EVIDENCE
            or record.successes >= MAX_COUNTER
            or record.failures >= MAX_COUNTER
        ):
            record.successes //= 2
            record.failures //= 2
        if success:
            record.successes += 1
        else:
            record.failures += 1

    @staticmethod
    def _eviction_key(
        route: RouteStats,
    ) -> tuple[int, float, int, int, tuple[str, str, str, tuple[str, ...]]]:
        # Unsuccessful and weakly supported routes leave first; ties evict the
        # least recently updated route.  The canonical key makes ties stable.
        return (
            route.successes,
            route.success_rate,
            route.evidence,
            route.last_epoch,
            route.key,
        )

    def observe(self, event: CanonicalAgentEvent) -> bool:
        """Aggregate one event only when the caller marks its outcome verified."""

        if type(event) is not CanonicalAgentEvent:
            raise TypeError("event must be CanonicalAgentEvent")
        if not event.verified:
            return False
        with self._lock:
            if self._session_events >= MAX_SESSION_EVENTS:
                return False
            key = _route_key(
                event.intent,
                event.tools,
                event.app_context,
                event.time_bucket,
            )
            record = next(
                (route for route in self.profile.routes if route.key == key),
                None,
            )
            if record is None:
                if len(self.profile.routes) >= MAX_ROUTES:
                    weakest = min(
                        self.profile.routes,
                        key=self._eviction_key,
                    )
                    self.profile.routes.remove(weakest)
                record = RouteStats(
                    intent=event.intent,
                    tools=event.tools,
                    app_context=event.app_context,
                    time_bucket=event.time_bucket,
                )
                self.profile.routes.append(record)
            record.last_epoch = self._advance_epoch()
            self._increment(record, event.success)
            self._session_events += 1
            self.dirty = True
            return True

    def record_route(
        self,
        intent: AgentIntent,
        tools: tuple[AgentTool, ...],
        *,
        success: bool,
        verified: bool,
        app_context: AgentAppContext = AgentAppContext.UNKNOWN,
        time_bucket: AgentTimeBucket = AgentTimeBucket.ANY,
    ) -> bool:
        """Convenience API retaining the same strict canonical boundary."""

        return self.observe(
            CanonicalAgentEvent(
                intent=intent,
                tools=tools,
                success=success,
                verified=verified,
                app_context=app_context,
                time_bucket=time_bucket,
            )
        )

    def planner_hints(
        self,
        intent: AgentIntent,
        *,
        app_context: AgentAppContext = AgentAppContext.UNKNOWN,
        time_bucket: AgentTimeBucket = AgentTimeBucket.ANY,
    ) -> PlannerHints:
        with self._lock:
            return self.profile.planner_hints(
                intent,
                app_context=app_context,
                time_bucket=time_bucket,
            )

    def planner_hints_for_context(
        self,
        *,
        app_context: AgentAppContext = AgentAppContext.UNKNOWN,
        time_bucket: AgentTimeBucket = AgentTimeBucket.ANY,
    ) -> PlannerHints:
        with self._lock:
            return self.profile.planner_hints_for_context(
                app_context=app_context,
                time_bucket=time_bucket,
            )

    def flush(self) -> bool:
        with self._lock:
            if not self.dirty or self.store is None:
                return False
            self.store.save(self.profile)
            self.dirty = False
            return True

    def close(self) -> bool:
        return self.flush()


__all__ = [
    "AgentAppContext",
    "AgentIntent",
    "AgentMemoryError",
    "AgentMemoryLearner",
    "AgentMemoryProfile",
    "AgentMemorySecurityError",
    "AgentMemoryStore",
    "AgentTimeBucket",
    "AgentTool",
    "CanonicalAgentEvent",
    "DEFAULT_MEMORY_PATH",
    "MAX_COUNTER",
    "MAX_PLANNER_HINT_BYTES",
    "MAX_PLANNER_HINTS",
    "MAX_ROUTE_EVIDENCE",
    "MAX_ROUTES",
    "MAX_ROUTE_STEPS",
    "MEMORY_MAX_BYTES",
    "MEMORY_SCHEMA_VERSION",
    "PlannerHint",
    "PlannerHints",
    "RouteStats",
]
