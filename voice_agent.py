"""Bounded voice-agent intents for trusted local executors.

This module deliberately contains no OS input, network, or model calls.  It
defines the only tool vocabulary a local classifier may return and provides a
small deterministic fast path for commands that do not need screen vision.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import ipaddress
import math
import re
import unicodedata
from typing import Any, Optional
from urllib.parse import urlsplit

from search_providers import (
    SEARCH_PROVIDERS,
    SEARCH_PROVIDER_IDS,
    build_search_url,
    normalize_search_provider_alias,
)


class VoiceAgentTool(str, Enum):
    SCREEN_ACTIVATE = "screen_activate"
    ACTIVATE_APP = "activate_app"
    SCROLL = "scroll"
    HOTKEY = "hotkey"
    CLARIFY = "clarify"
    WEB_SEARCH = "web_search"
    OPEN_URL = "open_url"


@dataclass(frozen=True)
class VoiceAgentDecision:
    tool: VoiceAgentTool
    target: str = ""
    direction: str = ""
    amount: int = 0
    shortcut: str = ""
    confidence: float = 0.0
    message: str = ""
    query: str = ""
    url: str = ""
    browser: str = ""
    # Kept outside the strict model payload for backward compatibility with
    # the existing exact-key Ollama schema. Deterministic parsing can still
    # bind an explicit provider. Empty means no explicit provider, allowing a
    # bounded runtime preference to choose one; URL validation uses Google as
    # the conservative fallback.
    search_engine: str = ""


VOICE_AGENT_SHORTCUTS = frozenset(
    {
        "copy",
        "paste",
        "undo",
        "redo",
        "save",
        "select_all",
        "find",
        "new_tab",
        "close_tab",
        "refresh",
        "back",
        "forward",
        "play_pause",
    }
)

_LEGACY_PAYLOAD_KEYS = frozenset(
    {
        "tool",
        "target",
        "direction",
        "amount",
        "shortcut",
        "confidence",
        "message",
        "query",
        "url",
        "browser",
    }
)
_PAYLOAD_KEYS = _LEGACY_PAYLOAD_KEYS | {"search_engine"}

_VOICE_AGENT_BROWSERS = frozenset({"", "default", "chrome", "safari"})
VOICE_AGENT_SEARCH_ENGINES = frozenset(SEARCH_PROVIDER_IDS)
_MAX_WEB_URL_LENGTH = 2048
_BIDI_CONTROL_CHARACTERS = frozenset(
    {
        "\u061c",
        "\u200e",
        "\u200f",
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
    }
)
_ZERO_WIDTH_CHARACTERS = frozenset(
    {
        "\u200b",
        "\u200c",
        "\u200d",
        "\u2060",
        "\ufeff",
    }
)


def _plain_string(value: Any, field: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{field} must be a string")
    return value.strip()


def _validated_search_engine(value: str) -> str:
    engine = _plain_string(value, "search_engine").casefold()
    if engine and engine not in VOICE_AGENT_SEARCH_ENGINES:
        raise ValueError("unsupported search engine")
    return engine


def _search_url_from_validated_query(query: str, search_engine: str) -> str:
    return build_search_url(query, search_engine)


def _contains_c0_or_c1(value: str) -> bool:
    return any(
        ord(character) <= 0x1F or 0x7F <= ord(character) <= 0x9F
        for character in value
    )


def _validated_web_query(
    value: str,
    search_engine: str = "",
) -> str:
    engine = _validated_search_engine(search_engine)
    if type(value) is not str:
        raise ValueError("web_search query must be a string")
    if _contains_c0_or_c1(value):
        raise ValueError("web_search query contains control characters")
    if any(character in _BIDI_CONTROL_CHARACTERS for character in value):
        raise ValueError("web_search query contains bidi controls")
    query = re.sub(r" +", " ", value).strip()
    visible_query = "".join(
        character
        for character in query
        if not character.isspace()
        and character not in _ZERO_WIDTH_CHARACTERS
    )
    if not visible_query or not 1 <= len(query) <= 200:
        raise ValueError("web_search query must be between 1 and 200 characters")
    search_url = _search_url_from_validated_query(
        query,
        engine or "google",
    )
    if len(search_url) > _MAX_WEB_URL_LENGTH:
        raise ValueError("web_search query produces a URL longer than 2048 characters")
    return query


def build_web_search_url(
    query: str,
    search_engine: str = "",
) -> str:
    """Build one validated HTTPS search URL for an allowlisted provider."""

    engine = _validated_search_engine(search_engine)
    validated_query = _validated_web_query(query, engine)
    return _search_url_from_validated_query(
        validated_query,
        engine or "google",
    )


def _validated_hostname(hostname: str) -> None:
    host = str(hostname or "")
    if not host:
        raise ValueError("URL requires a host")
    if "%" in host:
        raise ValueError("invalid URL host")
    try:
        ipaddress.ip_address(host)
        return
    except ValueError:
        pass
    # Reject non-canonical numeric forms such as 127.1, 2130706433, and
    # 0x7f000001. Browsers may interpret these as IP addresses while urlsplit
    # presents them as ordinary host names.
    if re.fullmatch(r"(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+))*", host, re.I):
        raise ValueError("ambiguous numeric URL host")
    dns_host = host[:-1] if host.endswith(".") else host
    if not dns_host:
        raise ValueError("invalid URL host")
    try:
        ascii_host = dns_host.encode("idna").decode("ascii")
    except (UnicodeError, ValueError) as exc:
        raise ValueError("invalid URL host") from exc
    if len(ascii_host) > 253:
        raise ValueError("invalid URL host")
    labels = ascii_host.split(".")
    if any(
        not label
        or len(label) > 63
        or re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label, re.I)
        is None
        for label in labels
    ):
        raise ValueError("invalid URL host")


def _validated_http_url(value: str) -> str:
    if not value or len(value) > _MAX_WEB_URL_LENGTH:
        raise ValueError("open_url requires a URL of at most 2048 characters")
    if (
        re.search(r"\s", value)
        or _contains_c0_or_c1(value)
        or any(unicodedata.category(character) == "Cf" for character in value)
    ):
        raise ValueError("URL must not contain whitespace or control characters")
    if "\\" in value or re.search(r"%(?![0-9a-fA-F]{2})", value):
        raise ValueError("invalid URL")
    try:
        parts = urlsplit(value)
        hostname = parts.hostname
        # Accessing port also rejects malformed and out-of-range ports.
        parts.port
    except ValueError as exc:
        raise ValueError("invalid URL") from exc
    if parts.scheme.casefold() not in {"http", "https"} or not parts.netloc:
        raise ValueError("URL scheme must be http or https")
    if parts.username is not None or parts.password is not None:
        raise ValueError("URL userinfo is not allowed")
    _validated_hostname(hostname or "")
    return value


def validate_voice_agent_payload(payload: Any) -> VoiceAgentDecision:
    """Validate one exact JSON object and return its immutable decision.

    Both the legacy exact-key object and the search-engine-aware exact-key
    object are accepted. This keeps the deployed Ollama schema compatible
    while deterministic decisions can round-trip with their provider slot.
    Fields irrelevant to the selected tool must still be empty (or zero for
    ``amount``).
    """

    if type(payload) is not dict:
        raise ValueError("voice-agent payload must be an object")
    keys = frozenset(payload)
    if keys not in {_LEGACY_PAYLOAD_KEYS, _PAYLOAD_KEYS}:
        expected_keys = (
            _LEGACY_PAYLOAD_KEYS
            if len(keys ^ _LEGACY_PAYLOAD_KEYS)
            <= len(keys ^ _PAYLOAD_KEYS)
            else _PAYLOAD_KEYS
        )
        missing = sorted(expected_keys - keys)
        extra = sorted((str(key) for key in keys - expected_keys))
        detail = []
        if missing:
            detail.append("missing=" + ",".join(missing))
        if extra:
            detail.append("extra=" + ",".join(extra))
        raise ValueError("voice-agent payload fields mismatch: " + " ".join(detail))

    tool_text = _plain_string(payload["tool"], "tool")
    try:
        tool = VoiceAgentTool(tool_text)
    except ValueError as exc:
        raise ValueError("unsupported voice-agent tool") from exc

    target = _plain_string(payload["target"], "target")
    direction = _plain_string(payload["direction"], "direction").casefold()
    shortcut = _plain_string(payload["shortcut"], "shortcut").casefold()
    message = _plain_string(payload["message"], "message")
    query = _plain_string(payload["query"], "query")
    url = _plain_string(payload["url"], "url")
    browser = _plain_string(payload["browser"], "browser").casefold()
    search_engine = _plain_string(
        payload.get("search_engine", ""),
        "search_engine",
    ).casefold()

    if len(target) > 96:
        raise ValueError("target is longer than 96 characters")
    if len(message) > 160:
        raise ValueError("message is longer than 160 characters")
    if browser not in _VOICE_AGENT_BROWSERS:
        raise ValueError("unsupported browser")
    if type(payload["amount"]) is not int:
        raise ValueError("amount must be an integer")
    amount = payload["amount"]
    confidence_value = payload["confidence"]
    if (
        isinstance(confidence_value, bool)
        or not isinstance(confidence_value, (int, float))
    ):
        raise ValueError("confidence must be a number")
    confidence = float(confidence_value)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be finite and between 0 and 1")

    if tool == VoiceAgentTool.SCREEN_ACTIVATE:
        if direction or amount != 0 or shortcut or query or url or browser:
            raise ValueError("screen_activate has irrelevant fields")
    elif tool == VoiceAgentTool.ACTIVATE_APP:
        if not target:
            raise ValueError("activate_app requires target")
        if direction or amount != 0 or shortcut or query or url or browser:
            raise ValueError("activate_app has irrelevant fields")
    elif tool == VoiceAgentTool.SCROLL:
        if target or shortcut or query or url or browser:
            raise ValueError("scroll has irrelevant fields")
        if direction not in {"up", "down"}:
            raise ValueError("scroll direction must be up or down")
        if amount not in {1, 2, 3}:
            raise ValueError("scroll amount must be between 1 and 3")
    elif tool == VoiceAgentTool.HOTKEY:
        if target or direction or amount != 0 or query or url or browser:
            raise ValueError("hotkey has irrelevant fields")
        if shortcut not in VOICE_AGENT_SHORTCUTS:
            raise ValueError("unsupported voice-agent shortcut")
    elif tool == VoiceAgentTool.CLARIFY:
        if (
            target
            or direction
            or amount != 0
            or shortcut
            or query
            or url
            or browser
        ):
            raise ValueError("clarify has irrelevant fields")
    elif tool == VoiceAgentTool.WEB_SEARCH:
        if target or direction or amount != 0 or shortcut or url:
            raise ValueError("web_search has irrelevant fields")
        search_engine = _validated_search_engine(search_engine)
        query = _validated_web_query(payload["query"], search_engine)
    elif tool == VoiceAgentTool.OPEN_URL:
        if target or direction or amount != 0 or shortcut or query:
            raise ValueError("open_url has irrelevant fields")
        url = _validated_http_url(url)
    if tool != VoiceAgentTool.WEB_SEARCH and search_engine:
        raise ValueError("search_engine is irrelevant to this tool")

    return VoiceAgentDecision(
        tool=tool,
        target=target,
        direction=direction,
        amount=amount,
        shortcut=shortcut,
        confidence=confidence,
        message=message,
        query=query,
        url=url,
        browser=browser,
        search_engine=search_engine,
    )


def _normalized_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    normalized = re.sub(r"[\x00-\x1f\x7f]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip(" \t\r\n.!?…,:;\"'“”‘’")


def _compact_text(text: str) -> str:
    return re.sub(r"[\s.!?…,:;+&/\\\-\"'“”‘’]+", "", text)


_APP_ALIASES = {
    "safari": "Safari",
    "사파리": "Safari",
    "googlechrome": "Google Chrome",
    "chrome": "Google Chrome",
    "구글크롬": "Google Chrome",
    "크롬": "Google Chrome",
    "terminal": "Terminal",
    "터미널": "Terminal",
    "kakaotalk": "KakaoTalk",
    "kakaotalkmac": "KakaoTalk",
    "카카오톡": "KakaoTalk",
    "카톡": "KakaoTalk",
    "discord": "Discord",
    "디스코드": "Discord",
    "notion": "Notion",
    "노션": "Notion",
    "slack": "Slack",
    "슬랙": "Slack",
    "finder": "Finder",
    "파인더": "Finder",
    "codex": "Codex",
    "코덱스": "Codex",
    "chatgpt": "ChatGPT",
    "챗지피티": "ChatGPT",
    "챗gpt": "ChatGPT",
    "systemsettings": "System Settings",
    "systempreferences": "System Settings",
    "시스템설정": "System Settings",
    "시스템환경설정": "System Settings",
    "설정": "System Settings",
    "notes": "Notes",
    "메모": "Notes",
    "mail": "Mail",
    "메일": "Mail",
    "calendar": "Calendar",
    "캘린더": "Calendar",
    "preview": "Preview",
    "미리보기": "Preview",
    "music": "Music",
    "뮤직": "Music",
    "음악": "Music",
    "visualstudiocode": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "브이에스코드": "Visual Studio Code",
}

_KOREAN_APP_SUFFIX = (
    r"(?:앱|어플|어플리케이션|애플리케이션|응용\s*프로그램|프로그램)"
)
_KOREAN_REQUEST_TAIL = (
    r"(?:\s*(?:해)?(?:\s*(?:줘|주세요|줘요|줄래|줄래요|주실래요))|"
    r"\s*해|\s*해봐|\s*해봐요|\s*하세요)?"
)
_KOREAN_APP_ACTION = (
    r"(?:열어|켜|실행|띄워)"
    + _KOREAN_REQUEST_TAIL
    + r"|(?:으로|로)?(?:전환|이동|바꿔|가)"
    + _KOREAN_REQUEST_TAIL
)


def _canonical_app_target(value: str) -> str:
    target = re.sub(r"\s+", " ", str(value or "")).strip()
    target = re.sub(r"(?:을|를|으로|로)$", "", target).strip()
    alias = _APP_ALIASES.get(_compact_text(target))
    return alias or target


def _parse_korean_app_command(normalized: str) -> Optional[str]:
    explicit = re.fullmatch(
        rf"(?P<target>[0-9a-z가-힣 ._()\-]{{1,96}}?)\s*"
        rf"{_KOREAN_APP_SUFFIX}(?:을|를|으로|로)?\s*"
        rf"(?P<action>{_KOREAN_APP_ACTION})",
        normalized,
    )
    if explicit is not None:
        target = _canonical_app_target(explicit.group("target"))
        return target or None

    compact = _compact_text(normalized)
    for alias_key in sorted(_APP_ALIASES, key=len, reverse=True):
        if not compact.startswith(alias_key):
            continue
        remainder = compact[len(alias_key):]
        if re.fullmatch(
            r"(?:(?:을|를)?(?:열어|켜|실행|띄워)"
            r"(?:해)?(?:줘|주세요|줘요|줄래|줄래요|주실래요|해|해봐요?)?|"
            r"(?:으로|로)?(?:전환|이동|바꿔|가)"
            r"(?:해)?(?:줘|주세요|줘요|줄래|줄래요|주실래요|해|해봐요?)?)",
            remainder,
        ):
            return _APP_ALIASES[alias_key]
    return None


def _parse_english_app_command(normalized: str) -> Optional[str]:
    match = re.fullmatch(
        r"(?:(?:please|can you|could you|would you)\s+)?"
        r"(?:(?P<open>open|launch|start|activate)\s+"
        r"(?:the\s+)?(?P<open_target>[a-z0-9 ._()\-]{1,96}?)"
        r"(?P<open_suffix>\s+(?:app|application|program))?|"
        r"(?P<switch>switch|go|move)\s+(?:over\s+)?to\s+(?:the\s+)?"
        r"(?P<switch_target>[a-z0-9 ._()\-]{1,96}?)"
        r"(?P<switch_suffix>\s+(?:app|application|program))?)"
        r"(?:\s+please)?",
        normalized,
    )
    if match is None:
        return None
    raw_target = match.group("open_target") or match.group("switch_target") or ""
    explicit_suffix = match.group("open_suffix") or match.group("switch_suffix")
    canonical = _canonical_app_target(raw_target)
    if explicit_suffix or _compact_text(raw_target) in _APP_ALIASES:
        return canonical or None
    return None


_KOREAN_SCROLL_PATTERNS = (
    re.compile(
        r"^(?:(?P<count>한|두|세|1|2|3)\s*(?:번|회|칸|페이지)?\s*)?"
        r"(?P<direction>위|위쪽|아래|아래쪽|밑)"
        r"(?:으로|로|쪽으로)?\s*"
        r"스크롤(?:을)?"
        r"(?:\s*(?:해)?(?:줘|주세요|줘요|줄래|줄래요|해|해봐요?))?$"
    ),
    re.compile(
        r"^스크롤(?:을)?\s*"
        r"(?P<direction>위|위쪽|아래|아래쪽|밑|올려|내려)"
        r"(?:으로|로|쪽으로)?\s*"
        r"(?:(?P<count>한|두|세|1|2|3)\s*(?:번|회|칸|페이지)?\s*)?"
        r"(?:해)?(?:줘|주세요|줘요|줄래|줄래요|해|해봐요?)?$"
    ),
    re.compile(
        r"^(?P<direction>위|위쪽|아래|아래쪽|밑)"
        r"(?:으로|로|쪽으로)?\s*"
        r"(?P<count>한|두|세|1|2|3)\s*(?:번|회|칸|페이지)\s*"
        r"스크롤(?:을)?"
        r"(?:\s*(?:해)?(?:줘|주세요|줘요|줄래|줄래요|해|해봐요?))?$"
    ),
    re.compile(
        r"^(?P<direction>위|위쪽|아래|아래쪽|밑)"
        r"(?:으로|로|쪽으로)?\s*스크롤(?:을)?\s*"
        r"(?P<count>한|두|세|1|2|3)\s*(?:번|회|칸|페이지)\s*"
        r"(?:해)?(?:줘|주세요|줘요|줄래|줄래요|해|해봐요?)?$"
    ),
    re.compile(
        r"^스크롤(?:을)?\s*(?:좀\s*)?"
        r"(?:(?P<count>한|두|세|1|2|3)\s*(?:번|회|칸|페이지)\s*)?"
        r"(?P<direction>위|위쪽|아래|아래쪽|밑|올려|내려)"
        r"(?:으로|로|쪽으로)?\s*"
        r"(?:올려|내려)?\s*"
        r"(?:해)?(?:줘|주세요|줘요|줄래|줄래요|해|해봐요?)?$"
    ),
)

_COUNT_VALUES = {
    None: 1,
    "": 1,
    "한": 1,
    "1": 1,
    "one": 1,
    "once": 1,
    "두": 2,
    "2": 2,
    "two": 2,
    "twice": 2,
    "세": 3,
    "3": 3,
    "three": 3,
    "thrice": 3,
}


def _parse_scroll(normalized: str) -> Optional[VoiceAgentDecision]:
    compact = _compact_text(normalized)
    has_up = bool(re.search(r"(?:위(?:쪽)?(?:으로|로)?|올려|올리)", compact))
    has_down = bool(
        re.search(r"(?:아래(?:쪽)?(?:으로|로)?|밑(?:으로|로)?|내려|내리)", compact)
    )
    if has_up and has_down:
        return None

    for pattern in _KOREAN_SCROLL_PATTERNS:
        match = pattern.fullmatch(normalized)
        if match is None:
            continue
        direction_text = match.group("direction")
        direction = (
            "up"
            if direction_text.startswith(("위", "올려"))
            else "down"
        )
        return VoiceAgentDecision(
            VoiceAgentTool.SCROLL,
            direction=direction,
            amount=_COUNT_VALUES[match.group("count")],
            confidence=1.0,
        )

    match = re.fullmatch(
        r"(?:(?:please|can you|could you|would you)\s+)?"
        r"scroll\s+(?:the\s+)?(?:page\s+)?"
        r"(?:(?P<count_before>one|two|three|once|twice|thrice|1|2|3)\s+"
        r"(?:times?\s+|pages?\s+)?)?"
        r"(?P<direction>up|down)"
        r"(?:\s+(?P<count_after>one|two|three|once|twice|thrice|1|2|3)"
        r"(?:\s+times?|\s+pages?)?)?"
        r"(?:\s+please)?",
        normalized,
    )
    if match is None:
        return None
    if match.group("count_before") and match.group("count_after"):
        return None
    count = match.group("count_before") or match.group("count_after")
    return VoiceAgentDecision(
        VoiceAgentTool.SCROLL,
        direction=match.group("direction"),
        amount=_COUNT_VALUES[count],
        confidence=1.0,
    )


_KOREAN_HOTKEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("copy", re.compile(r"^(?:이거|이것|선택한\s*내용)?\s*복사(?:해)?(?:줘|주세요|줘요|해)?$")),
    (
        "paste",
        re.compile(
            r"^(?:붙여\s*넣기|붙여\s*넣어(?:줘|주세요|줘요)?)$"
        ),
    ),
    ("undo", re.compile(r"^(?:실행\s*취소|되돌리기|되돌려(?:줘|주세요|줘요)?)$")),
    ("redo", re.compile(r"^(?:다시\s*실행|재실행)(?:해)?(?:줘|주세요|줘요)?$")),
    (
        "save",
        re.compile(r"^저장(?:해|해줘|해주세요|해줘요|해봐요?)$"),
    ),
    ("select_all", re.compile(r"^(?:전체|모두)\s*선택(?:해)?(?:줘|주세요|줘요|해)?$")),
    ("find", re.compile(r"^(?:페이지(?:에서)?\s*)?(?:찾기|검색)\s*(?:열어)?(?:줘|주세요|줘요|해)?$")),
    ("new_tab", re.compile(r"^새\s*탭(?:을)?\s*(?:열어|만들어)(?:줘|주세요|줘요|줄래요?)?$")),
    (
        "close_tab",
        re.compile(
            r"^(?:(?:현재(?:\s*(?:google|구글|크롬|사파리|브라우저))?)|이)"
            r"\s*탭(?:을)?\s*(?:하나|한\s*개|1\s*개)\s*만\s*"
            r"(?:닫아|꺼)(?:\s*(?:줘|주세요|줘요|줄래|줄래요))?$"
        ),
    ),
    ("close_tab", re.compile(r"^(?:현재\s*)?탭(?:을)?\s*닫아(?:줘|주세요|줘요|줄래요?)?$")),
    ("refresh", re.compile(r"^(?:새로\s*고침|새로고침|리로드)(?:해)?(?:줘|주세요|줘요|해)?$")),
    ("back", re.compile(r"^뒤로(?:\s*가)?(?:줘|주세요|줘요|줄래요?)?$")),
    ("forward", re.compile(r"^앞으로(?:\s*가)?(?:줘|주세요|줘요|줄래요?)?$")),
    (
        "play_pause",
        re.compile(
            r"^(?:(?:유튜브|영상|음악)(?:을|를)?)?"
            r"(?:재생(?:해)?(?:줘|주세요|줘요|해)?|"
            r"일시\s*정지(?:해)?(?:줘|주세요|줘요|해)?|"
            r"재생\s*(?:또는|및|\/)\s*일시\s*정지)$"
        ),
    ),
)

_ENGLISH_HOTKEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("copy", re.compile(r"^(?:please\s+)?copy(?:\s+(?:this|that|the selection))?(?:\s+please)?$")),
    ("paste", re.compile(r"^(?:please\s+)?paste(?:\s+it)?(?:\s+please)?$")),
    ("undo", re.compile(r"^(?:please\s+)?undo(?:\s+that)?(?:\s+please)?$")),
    ("redo", re.compile(r"^(?:please\s+)?redo(?:\s+that)?(?:\s+please)?$")),
    ("save", re.compile(r"^(?:please\s+)?save(?:\s+this)?(?:\s+please)?$")),
    ("select_all", re.compile(r"^(?:please\s+)?select\s+all(?:\s+please)?$")),
    ("find", re.compile(r"^(?:please\s+)?(?:find|find\s+on\s+(?:the\s+)?page)(?:\s+please)?$")),
    ("new_tab", re.compile(r"^(?:please\s+)?(?:open|create)\s+(?:a\s+)?new\s+tab(?:\s+please)?$")),
    ("close_tab", re.compile(r"^(?:please\s+)?close\s+(?:the\s+)?(?:current\s+)?tab(?:\s+please)?$")),
    ("refresh", re.compile(r"^(?:please\s+)?(?:refresh|reload)(?:\s+(?:the\s+)?page)?(?:\s+please)?$")),
    ("back", re.compile(r"^(?:please\s+)?go\s+back(?:\s+please)?$")),
    ("forward", re.compile(r"^(?:please\s+)?go\s+forward(?:\s+please)?$")),
    (
        "play_pause",
        re.compile(
            r"^(?:please\s+)?(?:play|pause|play\s*(?:\/|or)\s*pause|"
            r"toggle\s+playback)(?:\s+please)?$"
        ),
    ),
)


def _looks_like_visible_screen_target(normalized: str) -> bool:
    compact = _compact_text(normalized)
    korean_object = any(
        token in compact
        for token in (
            "버튼",
            "아이콘",
            "링크",
            "파일",
            "폴더",
            "문서",
            "첨부",
            "커서주변",
            "화면에서",
        )
    )
    korean_action = any(
        token in compact
        for token in ("눌러", "클릭", "열어", "켜", "선택", "골라", "첨부")
    )
    if korean_object and korean_action:
        return True
    return bool(
        re.search(r"\b(?:button|icon|link|file|folder|document)\b", normalized)
        and re.search(r"\b(?:click|press|open|select|choose|attach)\b", normalized)
    )


_BROWSER_ALIASES = {
    "chrome": "chrome",
    "googlechrome": "chrome",
    "크롬": "chrome",
    "구글크롬": "chrome",
    "safari": "safari",
    "사파리": "safari",
    "default": "default",
    "defaultbrowser": "default",
    "기본브라우저": "default",
}


def _browser_from_text(value: str, *, fallback: str = "default") -> str:
    if not value:
        return fallback
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return _BROWSER_ALIASES.get(_compact_text(normalized), fallback)


def _search_engine_from_text(
    value: str,
    *,
    fallback: str = "",
) -> str:
    if not value:
        return fallback
    try:
        normalized = normalize_search_provider_alias(value)
    except ValueError:
        return fallback
    return normalized or fallback


def _parser_text_preserving_case(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    if _contains_c0_or_c1(value):
        return ""
    return re.sub(r"\s+", " ", value).strip()


def _clean_captured_url(value: str) -> str:
    url = value.strip()
    # A particle spoken immediately after a bare ASCII host is not part of the
    # URL. Preserve path text, including a real final "을/를", because there is
    # no reliable way to infer that it is grammatical rather than URL data.
    if url.endswith(("을", "를")):
        candidate = url[:-1]
        try:
            candidate_parts = urlsplit(candidate)
        except ValueError:
            candidate_parts = None
        if (
            candidate_parts is not None
            and candidate_parts.path == ""
            and candidate_parts.hostname
            and candidate_parts.hostname.isascii()
        ):
            url = candidate
    return url


def _parse_open_url(text: str) -> Optional[VoiceAgentDecision]:
    raw = _parser_text_preserving_case(text)
    if not raw:
        return None

    korean_browser = (
        r"(?:구글\s*크롬|크롬|사파리|기본\s*브라우저|"
        r"google\s*chrome|chrome|safari|default\s*browser)"
    )
    korean_action = (
        r"(?:열어|접속|띄워)"
        r"(?:\s*해)?(?:\s*(?:줘|주세요|줘요|줄래|줄래요))?"
    )
    sentence_end = r"(?:\s*[.!?…。，、])?"
    match = re.fullmatch(
        rf"(?:(?P<prefix>{korean_browser})(?:에서|에|으로|로)\s*)?"
        rf"(?P<url>https?://[^\s<>\"']+)\s*"
        rf"(?:(?P<suffix>{korean_browser})(?:에서|에|으로|로)\s*)?"
        rf"{korean_action}{sentence_end}",
        raw,
        flags=re.IGNORECASE,
    )
    browser = ""
    url = ""
    if match is not None:
        browser = _browser_from_text(
            match.group("prefix") or match.group("suffix") or ""
        )
        url = _clean_captured_url(match.group("url"))
    else:
        match = re.fullmatch(
            r"(?:(?:please|can you|could you|would you)"
            r"(?:\s+please)?\s+)?"
            r"(?:open|visit|go\s+to|navigate\s+to)\s+"
            r"(?:(?:the\s+)?url\s+)?"
            r"(?P<url>https?://[^\s<>\"']+)"
            r"(?:\s+(?:in|with)\s+(?:the\s+)?"
            r"(?P<browser>google\s+chrome|chrome|safari|"
            r"default(?:\s+browser)?))?"
            r"(?:\s+please)?"
            r"(?:\s*[.!?…])?",
            raw,
            flags=re.IGNORECASE,
        )
        if match is None:
            return None
        browser = _browser_from_text(match.group("browser") or "")
        url = _clean_captured_url(match.group("url"))

    try:
        url = _validated_http_url(url)
    except ValueError:
        return None
    return VoiceAgentDecision(
        VoiceAgentTool.OPEN_URL,
        confidence=1.0,
        url=url,
        browser=browser,
    )


def _hangul_has_final_consonant(character: str) -> Optional[bool]:
    if len(character) != 1 or not 0xAC00 <= ord(character) <= 0xD7A3:
        return None
    return (ord(character) - 0xAC00) % 28 != 0


def _strip_korean_object_particle(value: str) -> str:
    query = value.rstrip()
    if len(query) < 2 or query[-1] not in {"을", "를"}:
        return query
    has_final = _hangul_has_final_consonant(query[-2])
    if query[-2].isascii() and query[-2].isalnum():
        return query[:-1].rstrip()
    if (
        query[-1] == "을"
        and has_final is True
        or query[-1] == "를"
        and has_final is False
    ):
        return query[:-1].rstrip()
    return query


def _clean_captured_query(value: str) -> str:
    query = re.sub(r"\s+", " ", str(value or "")).strip()
    quote_pairs = {
        '"': '"',
        "'": "'",
        "“": "”",
        "‘": "’",
    }
    if len(query) >= 2 and quote_pairs.get(query[0]) == query[-1]:
        query = query[1:-1].strip()
    query = query.strip(" \t\r\n.!?…,:;")
    return _strip_korean_object_particle(query)


def _web_search_decision(
    query: str,
    browser: str,
    search_engine: str = "",
) -> Optional[VoiceAgentDecision]:
    try:
        engine = _validated_search_engine(search_engine)
        query = _validated_web_query(
            _clean_captured_query(query),
            engine,
        )
    except ValueError:
        return None
    return VoiceAgentDecision(
        VoiceAgentTool.WEB_SEARCH,
        confidence=1.0,
        query=query,
        browser=browser,
        search_engine=engine,
    )


def _search_provider_context_pattern() -> str:
    aliases: set[tuple[int, str]] = set()
    for provider in SEARCH_PROVIDERS:
        for raw_alias in provider.aliases:
            normalized = unicodedata.normalize(
                "NFKC",
                raw_alias,
            ).casefold().strip()
            pieces = tuple(
                piece
                for piece in re.split(r"[\s_-]+", normalized)
                if piece
            )
            if not pieces:
                continue
            pattern = r"[\s_-]*".join(
                re.escape(piece) for piece in pieces
            )
            aliases.add((len(normalized), pattern))
    return "|".join(
        pattern
        for _length, pattern in sorted(
            aliases,
            key=lambda item: (-item[0], item[1]),
        )
    )


_KOREAN_SEARCH_ENGINE_CONTEXT = (
    rf"(?:{_search_provider_context_pattern()})"
)
_KOREAN_WEB_CONTEXT = (
    r"구글\s*크롬|크롬|사파리|기본\s*브라우저|"
    r"웹\s*브라우저|브라우저|google\s*chrome|chrome|safari|"
    rf"{_KOREAN_SEARCH_ENGINE_CONTEXT}|웹|인터넷|온라인"
)
_KOREAN_WEB_CONNECTOR = (
    r"(?:에서|에|으로|로|(?:을|를)?\s*(?:써서|사용해서|이용해서|"
    r"사용해|이용해))"
)
_KOREAN_SEARCH_TAIL = (
    r"검색(?:\s*좀)?"
    r"(?:\s*(?:해|해봐|해봐요|하세요))?"
    r"(?:\s*(?:줘|주세요|줘요|줄래|줄래요))?"
)
_KOREAN_FIND_TAIL = (
    r"찾아(?:\s*(?:봐|봐요))?"
    r"(?:\s*(?:줘|주세요|줘요|줄래|줄래요))?"
)


def _looks_like_local_search_target(value: str) -> bool:
    normalized = _normalized_text(value)
    compact = _compact_text(normalized)
    if any(
        token in compact
        for token in (
            "파인더",
            "finder",
            "스포트라이트",
            "spotlight",
            "현재창",
            "이창",
            "창에서",
            "현재페이지",
            "이페이지",
            "페이지에서",
            "검색창",
            "검색필드",
            "필드",
            "메뉴",
            "탭",
            "버튼",
            "아이콘",
            "링크",
            "파일",
            "폴더",
            "문서",
            "첨부",
            "화면",
            "바탕화면",
            "데스크톱",
        )
    ):
        return True
    if re.search(
        r"\b(?:finder|spotlight|current\s+window|this\s+window|"
        r"current\s+page|this\s+page|page|search\s+(?:box|field)|"
        r"field|menu|tab|button|icon|link|file|folder|document)\b",
        normalized,
    ):
        return True
    return bool(
        re.search(
            r"(?:^|[\s/\\])[^\s/\\]+\.[0-9a-z]{1,16}"
            r"(?=$|[\s은는이가을를에에서])",
            normalized,
        )
    )


def _decision_for_explicit_web_match(
    match: re.Match[str],
) -> Optional[VoiceAgentDecision]:
    groups = match.groupdict()
    contexts = tuple(
        value
        for name, value in groups.items()
        if name != "query" and value
    )
    explicit_browsers = {
        browser
        for context in contexts
        if (browser := _browser_from_text(context, fallback=""))
    }
    explicit_engines = {
        engine
        for context in contexts
        if (engine := _search_engine_from_text(context, fallback=""))
    }
    if len(explicit_browsers) > 1 or len(explicit_engines) > 1:
        return None
    browser = next(iter(explicit_browsers), "default")
    search_engine = next(iter(explicit_engines), "")
    return _web_search_decision(
        match.group("query"),
        browser,
        search_engine,
    )


def _parse_web_search(text: str) -> Optional[VoiceAgentDecision]:
    source = _parser_text_preserving_case(text)
    if not source:
        return None
    source = re.sub(r"\s*[.!?…。，、]+\s*$", "", source).strip()
    flags = re.IGNORECASE

    context_first_find = re.fullmatch(
        rf"(?P<context>{_KOREAN_WEB_CONTEXT})\s*"
        rf"{_KOREAN_WEB_CONNECTOR}\s*"
        rf"(?:(?P<secondary_before>{_KOREAN_WEB_CONTEXT})"
        rf"{_KOREAN_WEB_CONNECTOR}\s*)?"
        rf"(?P<query>.+?)\s*"
        rf"(?:(?P<secondary_after>{_KOREAN_WEB_CONTEXT})"
        rf"{_KOREAN_WEB_CONNECTOR}\s*)?"
        rf"{_KOREAN_FIND_TAIL}",
        source,
        flags=flags,
    )
    if context_first_find is not None:
        return _decision_for_explicit_web_match(context_first_find)

    query_first_find = re.fullmatch(
        rf"(?P<query>.+?)\s*"
        rf"(?P<context>{_KOREAN_WEB_CONTEXT})"
        rf"(?:에서|에|으로|로)?\s*"
        rf"{_KOREAN_FIND_TAIL}",
        source,
        flags=flags,
    )
    if query_first_find is not None:
        return _decision_for_explicit_web_match(query_first_find)

    context_first_search = re.fullmatch(
        rf"(?P<context>{_KOREAN_WEB_CONTEXT})\s*"
        rf"{_KOREAN_WEB_CONNECTOR}\s*"
        rf"(?:(?P<secondary_context>{_KOREAN_WEB_CONTEXT})"
        rf"{_KOREAN_WEB_CONNECTOR}\s*)?"
        rf"(?P<query>.+?)\s*{_KOREAN_SEARCH_TAIL}",
        source,
        flags=flags,
    )
    if context_first_search is not None:
        return _decision_for_explicit_web_match(context_first_search)

    query_first_search = re.fullmatch(
        rf"(?P<query>.+?)\s*"
        rf"(?P<context>{_KOREAN_WEB_CONTEXT})"
        rf"(?:에서|에|으로|로)?\s*{_KOREAN_SEARCH_TAIL}",
        source,
        flags=flags,
    )
    if query_first_search is not None:
        return _decision_for_explicit_web_match(query_first_search)

    generic_korean_search = re.fullmatch(
        rf"(?P<query>.+?)\s*{_KOREAN_SEARCH_TAIL}",
        source,
        flags=flags,
    )
    if generic_korean_search is not None:
        query = generic_korean_search.group("query")
        if (
            re.fullmatch(rf"{_KOREAN_WEB_CONTEXT}", query, flags=flags)
            or _looks_like_local_search_target(query)
        ):
            return None
        return _web_search_decision(query, "default")

    # Wake-word commands commonly omit the final verb: "네이버에 안녕".
    # Keep this narrow by requiring an explicit allowlisted engine plus a
    # Korean selector particle; ordinary bare text still falls through.
    korean_engine_shorthand = re.fullmatch(
        rf"(?P<context>{_KOREAN_SEARCH_ENGINE_CONTEXT})\s*"
        rf"{_KOREAN_WEB_CONNECTOR}\s*(?P<query>.+?)",
        source,
        flags=flags,
    )
    if korean_engine_shorthand is not None:
        shorthand_query = _compact_text(
            _normalized_text(korean_engine_shorthand.group("query"))
        )
        if any(
            marker in shorthand_query
            for marker in (
                "검색",
                "찾아",
                "찾기",
                "알아봐",
                "조회",
                "열어",
                "열기",
                "켜줘",
                "꺼줘",
                "닫아",
                "눌러",
                "클릭",
                "실행",
                "스크롤",
            )
        ):
            return None
        return _decision_for_explicit_web_match(korean_engine_shorthand)

    polite = (
        r"(?:(?:please|can\s+you|could\s+you|would\s+you)"
        r"(?:\s+please)?\s+)?"
    )
    english_search = re.fullmatch(
        polite
        + r"(?:search\s+"
        rf"(?:(?P<context>google\s+chrome|"
        rf"{_KOREAN_SEARCH_ENGINE_CONTEXT}|chrome|safari|"
        r"the\s+web|web|the\s+internet|internet|online)\s+)?"
        r"for\s+(?P<query>.+?)|"
        rf"(?P<leading_context>{_KOREAN_SEARCH_ENGINE_CONTEXT}|web)"
        r"\s+search\s+for\s+"
        r"(?P<leading_query>.+?))"
        r"(?:\s+(?:in|with|using|on)\s+(?:the\s+)?"
        r"(?P<browser>google\s+chrome|chrome|safari|"
        r"default(?:\s+browser)?|google|web|internet|online))?"
        r"(?:\s+please)?",
        source,
        flags=flags,
    )
    if english_search is not None:
        groups = english_search.groupdict()
        query = groups.get("query") or groups.get("leading_query") or ""
        explicit_context = (
            groups.get("context")
            or groups.get("leading_context")
            or groups.get("browser")
            or ""
        )
        if not explicit_context and _looks_like_local_search_target(query):
            return None
        contexts = (
            groups.get("browser") or "",
            groups.get("context") or "",
            groups.get("leading_context") or "",
        )
        explicit_browsers = {
            browser
            for context in contexts
            if (browser := _browser_from_text(context, fallback=""))
        }
        explicit_engines = {
            engine
            for context in contexts
            if (engine := _search_engine_from_text(context, fallback=""))
        }
        if len(explicit_browsers) > 1 or len(explicit_engines) > 1:
            return None
        return _web_search_decision(
            query,
            next(iter(explicit_browsers), "default"),
            next(iter(explicit_engines), ""),
        )

    natural_english = re.fullmatch(
        polite
        + r"(?P<action>find|look\s+up)\s+(?P<query>.+?)"
        r"(?:\s+(?:on|in|using|with)\s+(?:the\s+)?"
        rf"(?P<context>google\s+chrome|{_KOREAN_SEARCH_ENGINE_CONTEXT}|"
        r"web|internet|online|chrome|safari)|"
        r"\s+(?P<online>online))?"
        r"(?:\s+please)?",
        source,
        flags=flags,
    )
    if natural_english is None:
        return None
    natural_groups = natural_english.groupdict()
    explicit_context = (
        natural_groups.get("context") or natural_groups.get("online") or ""
    )
    if (
        natural_groups.get("action", "").casefold() == "find"
        and not explicit_context
    ):
        return None
    if not explicit_context and _looks_like_local_search_target(
        natural_groups["query"]
    ):
        return None
    contexts = (
        natural_groups.get("context") or "",
        natural_groups.get("online") or "",
    )
    explicit_browsers = {
        browser
        for context in contexts
        if (browser := _browser_from_text(context, fallback=""))
    }
    explicit_engines = {
        engine
        for context in contexts
        if (engine := _search_engine_from_text(context, fallback=""))
    }
    if len(explicit_browsers) > 1 or len(explicit_engines) > 1:
        return None
    return _web_search_decision(
        natural_groups["query"],
        next(iter(explicit_browsers), "default"),
        next(iter(explicit_engines), ""),
    )


def _parse_hotkey(normalized: str) -> Optional[VoiceAgentDecision]:
    if _looks_like_visible_screen_target(normalized):
        return None
    compact = _compact_text(normalized)
    for shortcut, pattern in _KOREAN_HOTKEY_PATTERNS:
        if pattern.fullmatch(compact):
            return VoiceAgentDecision(
                VoiceAgentTool.HOTKEY,
                shortcut=shortcut,
                confidence=1.0,
            )
    for shortcut, pattern in _ENGLISH_HOTKEY_PATTERNS:
        if pattern.fullmatch(normalized):
            return VoiceAgentDecision(
                VoiceAgentTool.HOTKEY,
                shortcut=shortcut,
                confidence=1.0,
            )
    return None


_KOREAN_COMPOUND_CONNECTOR = re.compile(
    r"(?P<head>.+?)\s*"
    r"(?P<connector>"
    r"열고(?:\s*나서)?|열어서|연\s*뒤(?:에)?|"
    r"켜고(?:\s*나서)?|실행하고(?:\s*나서)?|띄우고|"
    r"검색하고(?:\s*나서)?|검색해서|"
    r"찾고(?:\s*나서)?|찾아서|"
    r"선택하고(?:\s*나서)?|클릭하고|누르고|"
    r"닫고(?:\s*나서)?|종료하고(?:\s*나서)?"
    r")\s*(?P<tail>.+)",
    flags=re.IGNORECASE,
)
_KOREAN_COMPLETED_SEQUENCE = re.compile(
    r"(?P<head>.+?(?:줘|주세요|해|하세요|해줘|해주세요))\s+"
    r"(?:그리고|그\s*다음(?:에)?|그\s*후(?:에)?|그\s*뒤(?:에)?)\s+"
    r"(?P<tail>.+)",
    flags=re.IGNORECASE,
)
_ENGLISH_SEQUENCE = re.compile(
    r"(?P<head>.+?)\s+(?:and\s+then|then)\s+(?P<tail>.+)",
    flags=re.IGNORECASE,
)


def _completed_clause_for_connector(head: str, connector: str) -> str:
    compact = re.sub(r"\s+", "", connector).casefold()
    if compact.startswith(("열", "연")):
        action = "열어줘"
    elif compact.startswith("켜"):
        action = "켜줘"
    elif compact.startswith("실행"):
        action = "실행해줘"
    elif compact.startswith("띄우"):
        action = "띄워줘"
    elif compact.startswith("검색"):
        action = "검색해줘"
    elif compact.startswith("찾"):
        action = "찾아줘"
    elif compact.startswith("선택"):
        action = "선택해줘"
    elif compact.startswith("클릭"):
        action = "클릭해줘"
    elif compact.startswith("누르"):
        action = "눌러줘"
    elif compact.startswith("닫"):
        action = "닫아줘"
    else:
        action = "종료해줘"
    return f"{head.strip()} {action}".strip()


def _split_compound_once(value: str) -> Optional[tuple[str, str]]:
    korean = _KOREAN_COMPOUND_CONNECTOR.fullmatch(value)
    if korean is not None:
        return (
            _completed_clause_for_connector(
                korean.group("head"),
                korean.group("connector"),
            ),
            korean.group("tail").strip(),
        )
    completed = _KOREAN_COMPLETED_SEQUENCE.fullmatch(value)
    if completed is not None:
        return (
            completed.group("head").strip(),
            completed.group("tail").strip(),
        )
    english = _ENGLISH_SEQUENCE.fullmatch(value)
    if english is not None:
        return (
            english.group("head").strip(),
            english.group("tail").strip(),
        )
    return None


def split_compound_voice_command(text: str) -> tuple[str, ...]:
    """Split up to three explicitly sequenced actions without guessing.

    Search-query conjunctions such as ``사과 그리고 배 검색`` stay intact.
    Korean connective action forms (``파일 열고 …``) are converted into a
    complete first command so existing one-action parsers can validate it.
    """

    source = _parser_text_preserving_case(text)
    if not source or len(source) > 400:
        return ()
    source = source.strip(" \t\r\n.!?…,:;\"'“”‘’")
    clauses: list[str] = []
    remaining = source
    for _index in range(2):
        split = _split_compound_once(remaining)
        if split is None:
            break
        first, remaining = split
        if not first or not remaining:
            return (source,)
        clauses.append(first)
    if not clauses:
        return (source,)
    clauses.append(remaining)
    return tuple(clauses)


def command_has_multiple_actions(text: str) -> bool:
    return len(split_compound_voice_command(text)) > 1


def _parse_browser_search_compound(
    text: str,
) -> Optional[VoiceAgentDecision]:
    clauses = split_compound_voice_command(text)
    if len(clauses) != 2:
        return None
    first = _normalized_text(clauses[0])
    app_target = (
        _parse_korean_app_command(first)
        or _parse_english_app_command(first)
    )
    browser = {
        "Google Chrome": "chrome",
        "Safari": "safari",
    }.get(app_target or "")
    if browser is None:
        return None
    search = _parse_web_search(clauses[1])
    if search is None or search.browser not in {"", "default", browser}:
        return None
    return VoiceAgentDecision(
        VoiceAgentTool.WEB_SEARCH,
        confidence=search.confidence,
        query=search.query,
        browser=browser,
        search_engine=search.search_engine,
    )


def parse_deterministic_voice_agent_decision(
    text: str,
) -> Optional[VoiceAgentDecision]:
    """Parse clear non-visual commands; leave visible UI targets untouched."""

    browser_search = _parse_browser_search_compound(text)
    if browser_search is not None:
        return browser_search
    if command_has_multiple_actions(text):
        return None

    open_url = _parse_open_url(text)
    if open_url is not None:
        return open_url

    normalized = _normalized_text(text)
    if not normalized:
        return None

    # Explicit visual/file references stay with the existing AX/VLM screen
    # assistant.  An explicit ``… app/program`` suffix is handled first below,
    # so an application whose name happens to contain "file" remains valid.
    app_target = (
        _parse_korean_app_command(normalized)
        or _parse_english_app_command(normalized)
    )
    if app_target:
        return VoiceAgentDecision(
            VoiceAgentTool.ACTIVATE_APP,
            target=app_target,
            confidence=1.0,
        )
    if _looks_like_visible_screen_target(normalized):
        return None

    web_search = _parse_web_search(text)
    if web_search is not None:
        return web_search
    scroll = _parse_scroll(normalized)
    if scroll is not None:
        return scroll
    return _parse_hotkey(normalized)


def command_may_need_voice_agent(text: str) -> bool:
    """Return whether a non-visual utterance merits bounded tool classification."""

    normalized = _normalized_text(text)
    if not normalized:
        return False
    if parse_deterministic_voice_agent_decision(normalized) is not None:
        return True
    if _looks_like_visible_screen_target(normalized):
        return False
    if (
        "검색" in _compact_text(normalized)
        or re.search(r"\bsearch\b", normalized)
    ) and _looks_like_local_search_target(normalized):
        return False
    if re.search(r"(?:^|\s)[^\s/\\]+\.[0-9a-z]{1,16}(?:\s|$)", normalized):
        return False
    compact = _compact_text(normalized)
    if compact.startswith(("받아쓰기", "텍스트입력", "타이핑")):
        return False
    if any(
        marker in compact
        for marker in ("종료", "꺼줘", "닫아줘", "삭제", "전송", "설치", "허용")
    ):
        return False
    if re.search(r"https?://", normalized) and (
        re.search(r"(?:열어|접속|띄워)", normalized)
        or re.search(r"\b(?:open|visit|go to|navigate to)\b", normalized)
    ):
        return True
    if "검색" in compact and any(
        token in compact
        for token in ("화면", "버튼", "아이콘", "링크", "파일", "폴더", "문서", "첨부")
    ) and not re.match(
        r"^(?:구글|구글\s*크롬|크롬|사파리|웹|인터넷)(?:에서|으로|로)",
        normalized,
    ):
        return False
    if "검색" in compact or re.search(
        r"\b(?:search(?:\s+google)?\s+for|google\s+search\s+for)\b",
        normalized,
    ):
        return True
    if (
        any(marker in compact for marker in ("구글", "인터넷", "온라인", "웹"))
        and any(marker in compact for marker in ("찾아", "찾기", "알아봐"))
    ) or re.search(
        r"\b(?:find|look up)\b.+\b(?:google|web|internet|chrome|safari)\b",
        normalized,
    ):
        return True

    app_signal = bool(
        re.search(
            r"(?:앱|어플|애플리케이션|어플리케이션|프로그램)",
            normalized,
        )
        or re.search(
            r"\b(?:app|application|program)\b",
            normalized,
        )
        or any(alias in compact for alias in _APP_ALIASES)
    )
    app_action = bool(
        re.search(r"(?:열|켜|실행|띄|전환|이동|바꿔|틀어)", normalized)
        or re.search(
            r"\b(?:open|launch|start|activate|switch|go to)\b",
            normalized,
        )
    )
    if app_signal and app_action:
        return True
    if app_action and len(normalized) <= 120:
        return True
    if "스크롤" in compact or re.search(r"\bscroll\b", normalized):
        return True

    hotkey_signals = (
        "복사",
        "붙여넣",
        "실행취소",
        "되돌",
        "다시실행",
        "전체선택",
        "모두선택",
        "새탭",
        "탭닫",
        "새로고침",
        "리로드",
        "페이지찾기",
        "재생",
        "일시정지",
        "유튜브",
        "영상",
        "틀어",
    )
    if any(signal in compact for signal in hotkey_signals):
        return True
    return bool(
        re.search(
            r"\b(?:copy|paste|undo|redo|save|select all|find on|new tab|"
            r"close tab|refresh|reload|go back|go forward|play|pause)\b",
            normalized,
        )
    )
