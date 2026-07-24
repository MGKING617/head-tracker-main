"""Fixed, validated search-provider catalog.

This module is deliberately data-only apart from normalization and URL
construction.  It performs no network or operating-system calls, so command
parsers can safely share one provider vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Final, Iterable
from urllib.parse import urlencode, urlsplit


_BIDI_CONTROLS: Final[frozenset[str]] = frozenset(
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
_ZERO_WIDTH_CHARACTERS: Final[frozenset[str]] = frozenset(
    {
        "\u200b",
        "\u200c",
        "\u200d",
        "\u2060",
        "\ufeff",
    }
)
_PROVIDER_ID_PATTERN = re.compile(r"[a-z][a-z0-9]*\Z")
_PARAMETER_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*\Z")
_ALIAS_SEPARATORS = re.compile(r"[\s_-]+")
MAX_SEARCH_QUERY_CHARACTERS: Final[int] = 200


@dataclass(frozen=True, slots=True)
class SearchProvider:
    """One allowlisted general-web search provider."""

    canonical_id: str
    display_name: str
    base_url: str
    query_parameter: str
    fixed_query_params: tuple[tuple[str, str], ...]
    aliases: tuple[str, ...]


# Fixed order: the six providers individually reported by StatCounter's
# worldwide share table, followed by high-traffic regional providers from
# Similarweb's worldwide Search Engines category.  This is a support order,
# not a claim that positions 7-15 are exact worldwide market-share ranks.
SEARCH_PROVIDERS: Final[tuple[SearchProvider, ...]] = (
    SearchProvider(
        canonical_id="google",
        display_name="Google",
        base_url="https://www.google.com/search",
        query_parameter="q",
        fixed_query_params=(),
        aliases=("google", "구글", "구글 검색"),
    ),
    SearchProvider(
        canonical_id="bing",
        display_name="Microsoft Bing",
        base_url="https://www.bing.com/search",
        query_parameter="q",
        fixed_query_params=(),
        aliases=("bing", "빙", "마이크로소프트 빙", "microsoft bing"),
    ),
    SearchProvider(
        canonical_id="yahoo",
        display_name="Yahoo",
        base_url="https://search.yahoo.com/search",
        query_parameter="p",
        fixed_query_params=(),
        aliases=("yahoo", "야후", "야후 검색"),
    ),
    SearchProvider(
        canonical_id="yandex",
        display_name="Yandex",
        base_url="https://yandex.com/search/",
        query_parameter="text",
        fixed_query_params=(),
        aliases=("yandex", "얀덱스", "얀댁스"),
    ),
    SearchProvider(
        canonical_id="duckduckgo",
        display_name="DuckDuckGo",
        base_url="https://duckduckgo.com/",
        query_parameter="q",
        fixed_query_params=(),
        aliases=("duckduckgo", "ddg", "덕덕고", "덕덕고우"),
    ),
    SearchProvider(
        canonical_id="baidu",
        display_name="Baidu",
        base_url="https://www.baidu.com/s",
        query_parameter="wd",
        fixed_query_params=(),
        aliases=("baidu", "바이두", "百度"),
    ),
    SearchProvider(
        canonical_id="naver",
        display_name="Naver",
        base_url="https://search.naver.com/search.naver",
        query_parameter="query",
        fixed_query_params=(),
        aliases=("naver", "네이버", "네이버 검색"),
    ),
    SearchProvider(
        canonical_id="daum",
        display_name="Daum",
        base_url="https://search.daum.net/search",
        query_parameter="q",
        fixed_query_params=(),
        aliases=("daum", "다음", "다음 검색"),
    ),
    SearchProvider(
        canonical_id="ecosia",
        display_name="Ecosia",
        base_url="https://www.ecosia.org/search",
        query_parameter="q",
        fixed_query_params=(),
        aliases=("ecosia", "에코시아"),
    ),
    SearchProvider(
        canonical_id="seznam",
        display_name="Seznam",
        base_url="https://search.seznam.cz/",
        query_parameter="q",
        fixed_query_params=(),
        aliases=("seznam", "세즈남", "세즈냠"),
    ),
    SearchProvider(
        canonical_id="startpage",
        display_name="Startpage",
        base_url="https://www.startpage.com/sp/search",
        query_parameter="query",
        fixed_query_params=(),
        aliases=("startpage", "스타트 페이지"),
    ),
    SearchProvider(
        canonical_id="so360",
        display_name="360 Search",
        base_url="https://www.so.com/s",
        query_parameter="q",
        fixed_query_params=(),
        aliases=(
            "so360",
            "360",
            "360search",
            "360 검색",
            "삼육공",
            "삼육공 검색",
            "하오소우",
            "하오써우",
            "so.com",
        ),
    ),
    SearchProvider(
        canonical_id="qwant",
        display_name="Qwant",
        base_url="https://www.qwant.com/",
        query_parameter="q",
        fixed_query_params=(("t", "web"),),
        aliases=("qwant", "콴트", "퀀트"),
    ),
    SearchProvider(
        canonical_id="sogou",
        display_name="Sogou",
        base_url="https://www.sogou.com/web",
        query_parameter="query",
        fixed_query_params=(),
        aliases=("sogou", "소고우", "써우거우", "搜狗"),
    ),
    SearchProvider(
        canonical_id="coccoc",
        display_name="Cốc Cốc",
        base_url="https://coccoc.com/search",
        query_parameter="query",
        fixed_query_params=(),
        aliases=("coccoc", "cốc cốc", "콕콕", "꼭꼭"),
    ),
)


def _contains_forbidden_text_character(value: str) -> bool:
    return any(
        ord(character) <= 0x1F
        or 0x7F <= ord(character) <= 0x9F
        or character in _BIDI_CONTROLS
        or character in _ZERO_WIDTH_CHARACTERS
        for character in value
    )


def _normalized_alias_key(value: str) -> str:
    if type(value) is not str:
        raise ValueError("search provider alias must be a string")
    if _contains_forbidden_text_character(value):
        raise ValueError("search provider alias contains unsafe characters")
    normalized = unicodedata.normalize("NFKC", value).casefold().strip()
    return _ALIAS_SEPARATORS.sub("", normalized)


def validate_search_provider_catalog(
    providers: Iterable[SearchProvider],
    *,
    expected_count: int | None = None,
) -> None:
    """Raise ``ValueError`` when a provider catalog is not deterministic."""

    catalog = tuple(providers)
    if expected_count is not None and len(catalog) != expected_count:
        raise ValueError(
            f"search provider catalog must contain exactly {expected_count} entries"
        )

    seen_ids: set[str] = set()
    seen_aliases: dict[str, str] = {}
    for provider in catalog:
        if not isinstance(provider, SearchProvider):
            raise ValueError("catalog entries must be SearchProvider instances")
        if not _PROVIDER_ID_PATTERN.fullmatch(provider.canonical_id):
            raise ValueError("invalid canonical search provider id")
        if provider.canonical_id in seen_ids:
            raise ValueError("duplicate canonical search provider id")
        seen_ids.add(provider.canonical_id)

        if not provider.display_name.strip():
            raise ValueError("search provider display name is required")
        parsed_url = urlsplit(provider.base_url)
        if (
            parsed_url.scheme != "https"
            or not parsed_url.hostname
            or parsed_url.username is not None
            or parsed_url.password is not None
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise ValueError("search provider base URL must be a clean HTTPS URL")
        if not _PARAMETER_PATTERN.fullmatch(provider.query_parameter):
            raise ValueError("invalid search query parameter")

        seen_parameters = {provider.query_parameter}
        for name, value in provider.fixed_query_params:
            if not _PARAMETER_PATTERN.fullmatch(name):
                raise ValueError("invalid fixed search parameter")
            if name in seen_parameters:
                raise ValueError("duplicate search URL parameter")
            if type(value) is not str or _contains_forbidden_text_character(value):
                raise ValueError("invalid fixed search parameter value")
            seen_parameters.add(name)

        if not provider.aliases:
            raise ValueError("search provider requires at least one alias")
        canonical_alias_key = _normalized_alias_key(provider.canonical_id)
        provider_alias_keys: set[str] = set()
        for alias in provider.aliases:
            alias_key = _normalized_alias_key(alias)
            if not alias_key:
                raise ValueError("empty search provider alias")
            if alias_key in provider_alias_keys:
                raise ValueError("duplicate search provider alias")
            provider_alias_keys.add(alias_key)
            if alias_key in seen_aliases:
                raise ValueError("search provider alias is shared by two providers")
            seen_aliases[alias_key] = provider.canonical_id
        if canonical_alias_key not in provider_alias_keys:
            raise ValueError("canonical search provider id must also be an alias")


validate_search_provider_catalog(SEARCH_PROVIDERS, expected_count=15)

SEARCH_PROVIDER_IDS: Final[tuple[str, ...]] = tuple(
    provider.canonical_id for provider in SEARCH_PROVIDERS
)
SEARCH_PROVIDER_BY_ID: Final[dict[str, SearchProvider]] = {
    provider.canonical_id: provider for provider in SEARCH_PROVIDERS
}
_SEARCH_PROVIDER_BY_ALIAS: Final[dict[str, SearchProvider]] = {
    _normalized_alias_key(alias): provider
    for provider in SEARCH_PROVIDERS
    for alias in provider.aliases
}


def normalize_search_provider_alias(value: str) -> str:
    """Return a canonical provider ID for one exact alias, or ``""``."""

    alias_key = _normalized_alias_key(value)
    provider = _SEARCH_PROVIDER_BY_ALIAS.get(alias_key)
    return provider.canonical_id if provider is not None else ""


def get_search_provider(value: str) -> SearchProvider:
    """Resolve a canonical ID or alias to an allowlisted provider."""

    canonical_id = normalize_search_provider_alias(value)
    if not canonical_id:
        raise ValueError("unsupported search provider")
    return SEARCH_PROVIDER_BY_ID[canonical_id]


def validated_search_query(value: str) -> str:
    """Validate and minimally normalize one user search query."""

    if type(value) is not str:
        raise ValueError("search query must be a string")
    if _contains_forbidden_text_character(value):
        raise ValueError("search query contains unsafe characters")
    query = re.sub(r"\s+", " ", value).strip()
    if not 1 <= len(query) <= MAX_SEARCH_QUERY_CHARACTERS:
        raise ValueError("search query must be between 1 and 200 characters")
    return query


def build_search_url(
    query: str,
    provider: str = "google",
) -> str:
    """Build one percent-encoded URL for an allowlisted search provider."""

    resolved_provider = get_search_provider(provider)
    validated_query = validated_search_query(query)
    parameters = (
        (resolved_provider.query_parameter, validated_query),
        *resolved_provider.fixed_query_params,
    )
    return resolved_provider.base_url + "?" + urlencode(parameters)


__all__ = (
    "MAX_SEARCH_QUERY_CHARACTERS",
    "SEARCH_PROVIDERS",
    "SEARCH_PROVIDER_BY_ID",
    "SEARCH_PROVIDER_IDS",
    "SearchProvider",
    "build_search_url",
    "get_search_provider",
    "normalize_search_provider_alias",
    "validate_search_provider_catalog",
    "validated_search_query",
)
