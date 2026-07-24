from __future__ import annotations

from dataclasses import replace
import unittest
from urllib.parse import parse_qs, urlsplit

import search_providers as providers


class SearchProviderCatalogTests(unittest.TestCase):
    def test_catalog_contains_exactly_fifteen_providers_in_fixed_order(self):
        self.assertIsInstance(providers.SEARCH_PROVIDERS, tuple)
        self.assertEqual(15, len(providers.SEARCH_PROVIDERS))
        self.assertEqual(
            (
                "google",
                "bing",
                "yahoo",
                "yandex",
                "duckduckgo",
                "baidu",
                "naver",
                "daum",
                "ecosia",
                "seznam",
                "startpage",
                "so360",
                "qwant",
                "sogou",
                "coccoc",
            ),
            providers.SEARCH_PROVIDER_IDS,
        )

    def test_every_alias_resolves_to_its_canonical_provider(self):
        for provider in providers.SEARCH_PROVIDERS:
            for alias in provider.aliases:
                with self.subTest(provider=provider.canonical_id, alias=alias):
                    self.assertEqual(
                        provider.canonical_id,
                        providers.normalize_search_provider_alias(alias),
                    )
                    self.assertIs(
                        provider,
                        providers.get_search_provider(alias),
                    )

    def test_alias_normalization_is_case_spacing_and_separator_tolerant(self):
        cases = {
            "  Goo_Gle  ": "google",
            "Microsoft-Bing": "bing",
            "Duck Duck Go": "duckduckgo",
            "  네이버 검색 ": "naver",
            "360 Search": "so360",
            "CỐC CỐC": "coccoc",
        }
        for alias, canonical_id in cases.items():
            with self.subTest(alias=alias):
                self.assertEqual(
                    canonical_id,
                    providers.normalize_search_provider_alias(alias),
                )

    def test_unknown_alias_is_empty_but_provider_lookup_rejects_it(self):
        self.assertEqual(
            "",
            providers.normalize_search_provider_alias("not-a-search-engine"),
        )
        with self.assertRaises(ValueError):
            providers.get_search_provider("not-a-search-engine")

    def test_all_provider_urls_and_parameters_are_exact(self):
        expected = {
            "google": ("https://www.google.com/search", "q", {}),
            "bing": ("https://www.bing.com/search", "q", {}),
            "yahoo": ("https://search.yahoo.com/search", "p", {}),
            "yandex": ("https://yandex.com/search/", "text", {}),
            "duckduckgo": ("https://duckduckgo.com/", "q", {}),
            "baidu": ("https://www.baidu.com/s", "wd", {}),
            "naver": (
                "https://search.naver.com/search.naver",
                "query",
                {},
            ),
            "daum": ("https://search.daum.net/search", "q", {}),
            "ecosia": ("https://www.ecosia.org/search", "q", {}),
            "seznam": ("https://search.seznam.cz/", "q", {}),
            "startpage": (
                "https://www.startpage.com/sp/search",
                "query",
                {},
            ),
            "so360": ("https://www.so.com/s", "q", {}),
            "qwant": ("https://www.qwant.com/", "q", {"t": ["web"]}),
            "sogou": ("https://www.sogou.com/web", "query", {}),
            "coccoc": ("https://coccoc.com/search", "query", {}),
        }

        for canonical_id, (base_url, query_parameter, fixed) in expected.items():
            with self.subTest(provider=canonical_id):
                provider = providers.SEARCH_PROVIDER_BY_ID[canonical_id]
                self.assertEqual(base_url, provider.base_url)
                self.assertEqual(query_parameter, provider.query_parameter)
                built = urlsplit(
                    providers.build_search_url("안녕 세계", canonical_id)
                )
                base = urlsplit(base_url)
                self.assertEqual("https", built.scheme)
                self.assertEqual(base.netloc, built.netloc)
                self.assertEqual(base.path, built.path)
                parsed_query = parse_qs(built.query, keep_blank_values=True)
                self.assertEqual(["안녕 세계"], parsed_query.pop(query_parameter))
                self.assertEqual(fixed, parsed_query)

    def test_url_builder_uses_urlencode_instead_of_query_interpolation(self):
        url = providers.build_search_url("a&x=1 #테스트", "네이버")
        self.assertEqual(
            "https://search.naver.com/search.naver?"
            "query=a%26x%3D1+%23%ED%85%8C%EC%8A%A4%ED%8A%B8",
            url,
        )
        self.assertNotIn("&x=1", url)

    def test_default_provider_is_google_and_query_whitespace_is_collapsed(self):
        self.assertEqual(
            "https://www.google.com/search?"
            "q=%EC%95%88%EB%85%95+%EC%84%B8%EA%B3%84",
            providers.build_search_url("  안녕   세계  "),
        )

    def test_query_validation_rejects_bad_type_length_and_unsafe_characters(self):
        invalid_queries = (
            "",
            " ",
            "x" * 201,
            "line\nbreak",
            "c1\u0085control",
            "bidi\u202etxt.exe",
            "zero\u200bwidth",
            "\u200c\u200d",
        )
        for query in invalid_queries:
            with self.subTest(query=repr(query)):
                with self.assertRaises(ValueError):
                    providers.build_search_url(query)
        with self.assertRaises(ValueError):
            providers.build_search_url(123)  # type: ignore[arg-type]

        self.assertEqual("x" * 200, providers.validated_search_query("x" * 200))

    def test_alias_validation_rejects_unsafe_characters_and_bad_types(self):
        for alias in ("goo\ngle", "goo\u202egle", "goo\u200bgle"):
            with self.subTest(alias=repr(alias)):
                with self.assertRaises(ValueError):
                    providers.normalize_search_provider_alias(alias)
        with self.assertRaises(ValueError):
            providers.normalize_search_provider_alias(None)  # type: ignore[arg-type]

    def test_catalog_validator_rejects_duplicate_ids_and_aliases(self):
        google, bing = providers.SEARCH_PROVIDERS[:2]
        duplicate_id = replace(bing, canonical_id="google", aliases=("bing",))
        with self.assertRaisesRegex(ValueError, "duplicate canonical"):
            providers.validate_search_provider_catalog((google, duplicate_id))

        duplicate_alias = replace(bing, aliases=("bing", "구글"))
        with self.assertRaisesRegex(ValueError, "shared by two"):
            providers.validate_search_provider_catalog((google, duplicate_alias))

    def test_catalog_validator_rejects_non_https_and_parameter_collisions(self):
        google = providers.SEARCH_PROVIDERS[0]
        insecure = replace(google, base_url="http://www.google.com/search")
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            providers.validate_search_provider_catalog((insecure,))

        query_in_base = replace(
            google,
            base_url="https://www.google.com/search?unsafe=1",
        )
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            providers.validate_search_provider_catalog((query_in_base,))

        duplicate_parameter = replace(
            google,
            fixed_query_params=(("q", "other"),),
        )
        with self.assertRaisesRegex(ValueError, "duplicate search URL parameter"):
            providers.validate_search_provider_catalog((duplicate_parameter,))

    def test_catalog_validator_checks_expected_count(self):
        with self.assertRaisesRegex(ValueError, "exactly 15"):
            providers.validate_search_provider_catalog(
                providers.SEARCH_PROVIDERS[:-1],
                expected_count=15,
            )


if __name__ == "__main__":
    unittest.main()
