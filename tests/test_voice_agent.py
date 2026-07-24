import dataclasses
import json
import math
import unittest

import search_providers as providers
import voice_agent as va


def payload(**overrides):
    value = {
        "tool": "clarify",
        "target": "",
        "direction": "",
        "amount": 0,
        "shortcut": "",
        "confidence": 0.5,
        "message": "",
        "query": "",
        "url": "",
        "browser": "",
    }
    value.update(overrides)
    return value


def assert_decision(
    case,
    text,
    tool,
    *,
    target="",
    direction="",
    amount=0,
    shortcut="",
):
    decision = va.parse_deterministic_voice_agent_decision(text)
    case.assertIsNotNone(decision, text)
    case.assertEqual(tool, decision.tool, text)
    case.assertEqual(target, decision.target, text)
    case.assertEqual(direction, decision.direction, text)
    case.assertEqual(amount, decision.amount, text)
    case.assertEqual(shortcut, decision.shortcut, text)
    case.assertEqual(1.0, decision.confidence, text)


class VoiceAgentContractTests(unittest.TestCase):
    def test_tool_values_are_the_bounded_contract(self):
        self.assertEqual(
            {
                "screen_activate",
                "activate_app",
                "scroll",
                "hotkey",
                "clarify",
                "web_search",
                "open_url",
            },
            {tool.value for tool in va.VoiceAgentTool},
        )

    def test_decision_is_frozen_and_has_contract_defaults(self):
        decision = va.VoiceAgentDecision(va.VoiceAgentTool.CLARIFY)
        self.assertEqual("", decision.target)
        self.assertEqual("", decision.direction)
        self.assertEqual(0, decision.amount)
        self.assertEqual("", decision.shortcut)
        self.assertEqual(0.0, decision.confidence)
        self.assertEqual("", decision.message)
        self.assertEqual("", decision.query)
        self.assertEqual("", decision.url)
        self.assertEqual("", decision.browser)
        self.assertEqual("", decision.search_engine)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            decision.target = "changed"

    def test_valid_payload_for_every_tool(self):
        cases = (
            payload(
                tool="screen_activate",
                target="파일 첨부",
                confidence=0.91,
                message="화면 대상",
            ),
            payload(tool="activate_app", target="Terminal", confidence=1),
            payload(
                tool="scroll",
                direction="down",
                amount=3,
                confidence=0,
            ),
            payload(tool="hotkey", shortcut="save", confidence=0.75),
            payload(tool="clarify", message="어느 앱인지 말해 주세요"),
            payload(
                tool="web_search",
                query="선글라스",
                browser="chrome",
                confidence=0.9,
            ),
            payload(
                tool="open_url",
                url="https://example.com/path",
                browser="safari",
                confidence=0.9,
            ),
        )
        expected_tools = tuple(va.VoiceAgentTool)
        for raw, expected in zip(cases, expected_tools):
            with self.subTest(raw=raw):
                result = va.validate_voice_agent_payload(raw)
                self.assertEqual(expected, result.tool)
                self.assertIsInstance(result, va.VoiceAgentDecision)

    def test_exact_keys_are_required(self):
        missing = payload()
        missing.pop("message")
        extra = payload(debug=True)
        for invalid in (missing, extra, [], None, "{}", object()):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(invalid)

    def test_all_string_fields_must_be_plain_strings(self):
        for field in (
            "tool",
            "target",
            "direction",
            "shortcut",
            "message",
            "query",
            "url",
            "browser",
        ):
            invalid = payload()
            invalid[field] = None
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(invalid)

    def test_amount_is_an_integer_but_not_bool(self):
        for invalid_amount in (True, False, 1.0, "1", None):
            with self.subTest(amount=invalid_amount):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(
                            tool="scroll",
                            direction="down",
                            amount=invalid_amount,
                        )
                    )

    def test_confidence_is_finite_and_in_range(self):
        for value in (0, 0.25, 1):
            with self.subTest(valid=value):
                self.assertEqual(
                    float(value),
                    va.validate_voice_agent_payload(
                        payload(confidence=value)
                    ).confidence,
                )
        for value in (
            True,
            False,
            "0.5",
            None,
            -0.01,
            1.01,
            math.nan,
            math.inf,
            -math.inf,
        ):
            with self.subTest(invalid=value):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(confidence=value)
                    )

    def test_target_length_limit(self):
        result = va.validate_voice_agent_payload(
            payload(tool="activate_app", target="가" * 96)
        )
        self.assertEqual(96, len(result.target))
        with self.assertRaises(ValueError):
            va.validate_voice_agent_payload(
                payload(tool="activate_app", target="가" * 97)
            )

    def test_message_length_limit_matches_model_schema(self):
        result = va.validate_voice_agent_payload(
            payload(message="가" * 160)
        )
        self.assertEqual(160, len(result.message))
        with self.assertRaises(ValueError):
            va.validate_voice_agent_payload(
                payload(message="가" * 161)
            )

    def test_activate_app_requires_only_target(self):
        with self.assertRaises(ValueError):
            va.validate_voice_agent_payload(
                payload(tool="activate_app", target="")
            )
        for field, value in (
            ("direction", "up"),
            ("amount", 1),
            ("shortcut", "copy"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(
                            tool="activate_app",
                            target="Safari",
                            **{field: value},
                        )
                    )

    def test_screen_activate_rejects_non_screen_fields(self):
        for field, value in (
            ("direction", "down"),
            ("amount", 1),
            ("shortcut", "find"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(
                            tool="screen_activate",
                            **{field: value},
                        )
                    )

    def test_scroll_contract(self):
        for direction in ("up", "down", " UP "):
            for amount in (1, 2, 3):
                with self.subTest(direction=direction, amount=amount):
                    result = va.validate_voice_agent_payload(
                        payload(
                            tool="scroll",
                            direction=direction,
                            amount=amount,
                        )
                    )
                    self.assertEqual(direction.strip().casefold(), result.direction)
        for direction in ("", "left", "right", "위"):
            with self.subTest(direction=direction):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(
                            tool="scroll",
                            direction=direction,
                            amount=1,
                        )
                    )
        for amount in (-1, 0, 4, 99):
            with self.subTest(amount=amount):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(
                            tool="scroll",
                            direction="down",
                            amount=amount,
                        )
                    )
        for field, value in (("target", "page"), ("shortcut", "copy")):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(
                            tool="scroll",
                            direction="down",
                            amount=1,
                            **{field: value},
                        )
                    )

    def test_hotkey_contract_accepts_only_allowlist(self):
        for shortcut in sorted(va.VOICE_AGENT_SHORTCUTS):
            with self.subTest(shortcut=shortcut):
                result = va.validate_voice_agent_payload(
                    payload(tool="hotkey", shortcut=shortcut.upper())
                )
                self.assertEqual(shortcut, result.shortcut)
        for shortcut in ("", "quit", "delete", "command_q", "open"):
            with self.subTest(shortcut=shortcut):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(tool="hotkey", shortcut=shortcut)
                    )
        for field, value in (
            ("target", "Terminal"),
            ("direction", "up"),
            ("amount", 1),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(
                            tool="hotkey",
                            shortcut="copy",
                            **{field: value},
                        )
                    )

    def test_clarify_accepts_message_only(self):
        result = va.validate_voice_agent_payload(
            payload(tool="clarify", message="어느 대상을 말하나요?")
        )
        self.assertEqual("어느 대상을 말하나요?", result.message)
        for field, value in (
            ("target", "thing"),
            ("direction", "up"),
            ("amount", 1),
            ("shortcut", "copy"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(
                            tool="clarify",
                            **{field: value},
                        )
                    )

    def test_unknown_tool_is_rejected(self):
        with self.assertRaises(ValueError):
            va.validate_voice_agent_payload(payload(tool="shell"))


class DeterministicAppParserTests(unittest.TestCase):
    def test_known_korean_app_aliases(self):
        cases = {
            "터미널 열어줘": "Terminal",
            "카카오톡 켜줘": "KakaoTalk",
            "크롬으로 전환해줘": "Google Chrome",
            "코덱스 앱으로 전환해줘": "Codex",
            "ChatGPT 어플 실행해 주세요": "ChatGPT",
            "시스템 설정 열어줘": "System Settings",
            "브이에스코드 켜줘": "Visual Studio Code",
        }
        for text, target in cases.items():
            with self.subTest(text=text):
                assert_decision(
                    self,
                    text,
                    va.VoiceAgentTool.ACTIVATE_APP,
                    target=target,
                )

    def test_explicit_korean_app_suffix_accepts_unknown_app(self):
        cases = {
            "오브시디언 앱 열어줘": "오브시디언",
            "픽셀메이터 어플리케이션 실행해줘": "픽셀메이터",
            "Acme Notes 프로그램으로 전환해줘": "acme notes",
        }
        for text, target in cases.items():
            with self.subTest(text=text):
                assert_decision(
                    self,
                    text,
                    va.VoiceAgentTool.ACTIVATE_APP,
                    target=target,
                )

    def test_english_app_commands_require_alias_or_app_suffix(self):
        cases = {
            "Open Safari": "Safari",
            "Please launch the Terminal app": "Terminal",
            "switch to ChatGPT": "ChatGPT",
            "activate Acme Notes application": "acme notes",
            "go to the Google Chrome app please": "Google Chrome",
        }
        for text, target in cases.items():
            with self.subTest(text=text):
                assert_decision(
                    self,
                    text,
                    va.VoiceAgentTool.ACTIVATE_APP,
                    target=target,
                )

    def test_visible_buttons_files_and_folders_stay_with_screen_assistant(self):
        texts = (
            "파일 첨부 버튼 눌러줘",
            "무제 폴더 열어줘",
            "보고서.pdf 열어줘",
            "뒤로 버튼 눌러줘",
            "화면에서 저장 아이콘 눌러줘",
            "click the Save button",
            "open report.pdf",
            "open the downloads folder",
            "YouTube 재생해줘",
            "open quarterly report",
        )
        for text in texts:
            with self.subTest(text=text):
                self.assertIsNone(
                    va.parse_deterministic_voice_agent_decision(text)
                )

    def test_incomplete_or_destructive_app_phrases_are_not_parsed(self):
        for text in (
            "터미널",
            "앱 열어줘",
            "프로그램 종료해줘",
            "터미널 꺼줘",
            "quit ChatGPT",
            "delete the Safari app",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    va.parse_deterministic_voice_agent_decision(text)
                )


class DeterministicScrollParserTests(unittest.TestCase):
    def test_korean_scroll_commands(self):
        cases = {
            "아래로 스크롤해줘": ("down", 1),
            "두 번 위로 스크롤해줘": ("up", 2),
            "스크롤 내려줘": ("down", 1),
            "스크롤 위로 세 번 해줘": ("up", 3),
            "1회 밑으로 스크롤": ("down", 1),
            "스크롤 좀 내려줘": ("down", 1),
            "스크롤을 아래로 내려줘": ("down", 1),
            "위로 두 칸 스크롤해줘": ("up", 2),
            "스크롤을 두 칸 내려줘": ("down", 2),
            "아래로 스크롤 두 번 해줘": ("down", 2),
        }
        for text, (direction, amount) in cases.items():
            with self.subTest(text=text):
                assert_decision(
                    self,
                    text,
                    va.VoiceAgentTool.SCROLL,
                    direction=direction,
                    amount=amount,
                )

    def test_english_scroll_commands(self):
        cases = {
            "scroll down": ("down", 1),
            "please scroll up twice": ("up", 2),
            "scroll two pages down": ("down", 2),
            "could you scroll the page 3 times up": ("up", 3),
        }
        for text, (direction, amount) in cases.items():
            with self.subTest(text=text):
                assert_decision(
                    self,
                    text,
                    va.VoiceAgentTool.SCROLL,
                    direction=direction,
                    amount=amount,
                )

    def test_ambiguous_or_out_of_range_scroll_is_not_parsed(self):
        for text in (
            "스크롤",
            "왼쪽으로 스크롤해줘",
            "네 번 아래로 스크롤해줘",
            "scroll left",
            "scroll down four times",
            "scroll up and down",
            "스크롤 위로 내려줘",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    va.parse_deterministic_voice_agent_decision(text)
                )


class DeterministicHotkeyParserTests(unittest.TestCase):
    def test_korean_hotkeys(self):
        cases = {
            "이거 복사해줘": "copy",
            "붙여 넣어줘": "paste",
            "실행 취소": "undo",
            "다시 실행해줘": "redo",
            "저장해줘": "save",
            "전체 선택해줘": "select_all",
            "페이지에서 찾기 열어줘": "find",
            "새 탭 열어줘": "new_tab",
            "현재 탭 닫아줘": "close_tab",
            "새로고침해줘": "refresh",
            "뒤로 가줘": "back",
            "앞으로 가줘": "forward",
            "일시 정지해줘": "play_pause",
            "유튜브 재생해줘": "play_pause",
            "복사해 주세요": "copy",
            "붙여 넣어 주세요": "paste",
            "다시 실행 해줘": "redo",
            "새 탭을 열어 주세요": "new_tab",
            "탭 닫아 주세요": "close_tab",
            "현재 Google 탭 하나만 꺼줘": "close_tab",
            "현재 구글 탭 하나만 닫아줘": "close_tab",
            "현재 크롬 탭 한 개만 꺼 주세요": "close_tab",
            "현재 사파리 탭 1개만 닫아줘": "close_tab",
            "현재 브라우저 탭 하나만 닫아줘": "close_tab",
            "현재 탭 하나만 꺼줘": "close_tab",
            "이 탭 하나만 닫아줘": "close_tab",
        }
        for text, shortcut in cases.items():
            with self.subTest(text=text):
                assert_decision(
                    self,
                    text,
                    va.VoiceAgentTool.HOTKEY,
                    shortcut=shortcut,
                )

    def test_ambiguous_browser_close_does_not_become_close_tab(self):
        for text in (
            "Google 탭 꺼줘",
            "Google 탭 하나만 꺼줘",
            "현재 Google 탭 꺼줘",
            "현재 Google 탭 두 개 닫아줘",
            "현재 Google 탭 전부 닫아줘",
            "현재 크롬 꺼줘",
            "이 브라우저 꺼줘",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    va.parse_deterministic_voice_agent_decision(text)
                )

    def test_english_hotkeys(self):
        cases = {
            "copy that": "copy",
            "paste": "paste",
            "undo that": "undo",
            "redo": "redo",
            "save this": "save",
            "select all": "select_all",
            "find on the page": "find",
            "open a new tab": "new_tab",
            "close the current tab": "close_tab",
            "reload page": "refresh",
            "go back": "back",
            "go forward": "forward",
            "pause": "play_pause",
        }
        for text, shortcut in cases.items():
            with self.subTest(text=text):
                assert_decision(
                    self,
                    text,
                    va.VoiceAgentTool.HOTKEY,
                    shortcut=shortcut,
                )

    def test_screen_target_words_prevent_hotkey_capture(self):
        for text in (
            "저장",
            "저장 버튼 눌러줘",
            "뒤로 버튼 눌러줘",
            "재생 아이콘 클릭해줘",
            "click the copy button",
            "press the back icon",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    va.parse_deterministic_voice_agent_decision(text)
                )


class WebToolContractTests(unittest.TestCase):
    def test_web_search_contract(self):
        for browser in ("", "default", "chrome", "safari", " CHROME "):
            with self.subTest(browser=browser):
                result = va.validate_voice_agent_payload(
                    payload(
                        tool="web_search",
                        query="  선글라스 추천  ",
                        browser=browser,
                    )
                )
                self.assertEqual("선글라스 추천", result.query)
                self.assertEqual(browser.strip().casefold(), result.browser)
                self.assertEqual("", result.search_engine)

        for query in ("", " ", "가" * 201):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(tool="web_search", query=query)
                    )

        result = va.validate_voice_agent_payload(
            payload(tool="web_search", query="가" * 200)
        )
        self.assertEqual(200, len(result.query))

    def test_search_engine_slot_accepts_legacy_and_extended_exact_payloads(self):
        legacy = payload(tool="web_search", query="안녕")
        self.assertNotIn("search_engine", legacy)
        legacy_result = va.validate_voice_agent_payload(legacy)
        self.assertEqual("", legacy_result.search_engine)

        for engine in ("", *providers.SEARCH_PROVIDER_IDS):
            with self.subTest(engine=engine):
                extended = dict(legacy, search_engine=engine)
                result = va.validate_voice_agent_payload(extended)
                self.assertEqual(engine, result.search_engine)

        for engine in ("brave", "NAVER Beta", 3, None):
            with self.subTest(engine=engine):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        dict(legacy, search_engine=engine)
                    )

        with self.assertRaises(ValueError):
            va.validate_voice_agent_payload(
                dict(payload(tool="clarify"), search_engine="naver")
            )

    def test_search_engine_url_builder_uses_provider_specific_endpoint(self):
        for engine in providers.SEARCH_PROVIDER_IDS:
            with self.subTest(engine=engine):
                self.assertEqual(
                    providers.build_search_url("안녕 세계", engine),
                    va.build_web_search_url("  안녕   세계  ", engine),
                )

        with self.assertRaises(ValueError):
            va.build_web_search_url("안녕", "brave")

    def test_web_search_rejects_controls_invisible_only_and_oversized_url(self):
        invalid_queries = (
            "line\nbreak",
            "c1\u0085control",
            "bidi\u202etxt.exe",
            "\u200b\u200c\u200d",
            "😀" * 169,
        )
        for query in invalid_queries:
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(tool="web_search", query=query)
                    )

        accepted = va.validate_voice_agent_payload(
            payload(tool="web_search", query="😀" * 168)
        )
        self.assertEqual("😀" * 168, accepted.query)

    def test_web_search_rejects_irrelevant_fields(self):
        for field, value in (
            ("target", "button"),
            ("direction", "up"),
            ("amount", 1),
            ("shortcut", "find"),
            ("url", "https://example.com"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(
                            tool="web_search",
                            query="test",
                            **{field: value},
                        )
                    )

    def test_open_url_contract(self):
        prefix = "https://example.com/"
        for url in (
            "http://example.com",
            "https://example.com/path?q=one#two",
            "https://127.0.0.1:8443/",
            "https://[::1]/",
            prefix + ("x" * (2048 - len(prefix))),
        ):
            for browser in ("", "default", "chrome", "safari"):
                with self.subTest(url=url, browser=browser):
                    result = va.validate_voice_agent_payload(
                        payload(
                            tool="open_url",
                            url=url,
                            browser=browser,
                        )
                    )
                    self.assertEqual(url, result.url)
                    self.assertEqual(browser, result.browser)

    def test_open_url_rejects_unsafe_or_invalid_urls(self):
        invalid_urls = (
            "",
            "example.com",
            "//example.com",
            "ftp://example.com",
            "file:///tmp/test",
            "javascript:alert(1)",
            "https://",
            "https://user@example.com",
            "https://user:pass@example.com",
            "https://example.com:99999/",
            "https://exa mple.com/",
            "https://example.com\\path",
            "https://example.com/path\\other",
            "https://exa_mple.com/",
            "https://127.1/",
            "https://2130706433/",
            "https://%65xample.com/",
            "https://example.com\u200b.evil/",
            "https://example.com/%broken",
            "https://example.com/" + ("x" * 2048),
        )
        for url in invalid_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(tool="open_url", url=url)
                    )

    def test_open_url_rejects_irrelevant_fields(self):
        for field, value in (
            ("target", "address bar"),
            ("direction", "down"),
            ("amount", 1),
            ("shortcut", "new_tab"),
            ("query", "example"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(
                            tool="open_url",
                            url="https://example.com",
                            **{field: value},
                        )
                    )

    def test_browser_allowlist_applies_strictly(self):
        for tool_fields in (
            {"tool": "web_search", "query": "test"},
            {"tool": "open_url", "url": "https://example.com"},
        ):
            for browser in ("firefox", "edge", "Chrome Beta", 3, None):
                with self.subTest(tool=tool_fields["tool"], browser=browser):
                    with self.assertRaises(ValueError):
                        va.validate_voice_agent_payload(
                            payload(**tool_fields, browser=browser)
                        )

        for tool_fields in (
            {"tool": "screen_activate"},
            {"tool": "activate_app", "target": "Safari"},
            {"tool": "scroll", "direction": "down", "amount": 1},
            {"tool": "hotkey", "shortcut": "save"},
            {"tool": "clarify"},
        ):
            with self.subTest(tool=tool_fields["tool"]):
                with self.assertRaises(ValueError):
                    va.validate_voice_agent_payload(
                        payload(**tool_fields, browser="default")
                    )


class DeterministicWebParserTests(unittest.TestCase):
    def test_all_fifteen_provider_prefixes_bind_without_entering_query(self):
        for provider in providers.SEARCH_PROVIDERS:
            for spoken_alias in provider.aliases:
                text = f"{spoken_alias}에서 안녕 검색해줘"
                with self.subTest(
                    provider=provider.canonical_id,
                    text=text,
                ):
                    result = va.parse_deterministic_voice_agent_decision(text)
                    self.assertIsNotNone(result)
                    self.assertEqual(
                        va.VoiceAgentTool.WEB_SEARCH,
                        result.tool,
                    )
                    self.assertEqual(
                        provider.canonical_id,
                        result.search_engine,
                    )
                    self.assertEqual("안녕", result.query)

    def test_search_engine_prefix_is_bound_and_removed_from_query(self):
        cases = {
            "구글에 안녕 검색해줘": ("안녕", "default", "google"),
            "네이버에 안녕 검색해줘": ("안녕", "default", "naver"),
            "다음에 안녕 검색해줘": ("안녕", "default", "daum"),
            "덕덕고에 안녕 검색해줘": (
                "안녕",
                "default",
                "duckduckgo",
            ),
            "크롬으로 네이버에서 안녕 검색해줘": (
                "안녕",
                "chrome",
                "naver",
            ),
            "네이버에서 사파리로 안녕 검색해줘": (
                "안녕",
                "safari",
                "naver",
            ),
            "search Naver for sunglasses": (
                "sunglasses",
                "default",
                "naver",
            ),
            "find privacy news on DuckDuckGo": (
                "privacy news",
                "default",
                "duckduckgo",
            ),
        }
        for text, (query, browser, search_engine) in cases.items():
            with self.subTest(text=text):
                result = va.parse_deterministic_voice_agent_decision(text)
                self.assertIsNotNone(result)
                self.assertEqual(va.VoiceAgentTool.WEB_SEARCH, result.tool)
                self.assertEqual(query, result.query)
                self.assertEqual(browser, result.browser)
                self.assertEqual(search_engine, result.search_engine)

    def test_explicit_engine_shorthand_is_a_web_search(self):
        cases = {
            "구글에 안녕": ("안녕", "google"),
            "네이버에 안녕": ("안녕", "naver"),
            "다음에 안녕": ("안녕", "daum"),
            "덕덕고에 안녕": ("안녕", "duckduckgo"),
            "덕덕고우에서 개인정보 보호": (
                "개인정보 보호",
                "duckduckgo",
            ),
        }
        for text, (query, search_engine) in cases.items():
            with self.subTest(text=text):
                result = va.parse_deterministic_voice_agent_decision(text)
                self.assertIsNotNone(result)
                self.assertEqual(va.VoiceAgentTool.WEB_SEARCH, result.tool)
                self.assertEqual(query, result.query)
                self.assertEqual("default", result.browser)
                self.assertEqual(search_engine, result.search_engine)
                self.assertTrue(va.command_may_need_voice_agent(text))

        self.assertIsNone(
            va.parse_deterministic_voice_agent_decision(
                "구글에서 선글라스를 검색해서 첫 결과까지 열어줘"
            )
        )

    def test_compound_commands_are_split_instead_of_becoming_one_query(self):
        cases = {
            "파일 열고 안녕 검색해줘": (
                "파일 열어줘",
                "안녕 검색해줘",
            ),
            "구글에서 선글라스를 검색해서 첫 결과까지 열어줘": (
                "구글에서 선글라스를 검색해줘",
                "첫 결과까지 열어줘",
            ),
            "open Chrome and then search Naver for hello": (
                "open Chrome",
                "search Naver for hello",
            ),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(
                    va.split_compound_voice_command(text),
                    expected,
                )
                self.assertTrue(va.command_has_multiple_actions(text))

        for text in (
            "파일 열고 안녕 검색해줘",
            "구글에서 선글라스를 검색해서 첫 결과까지 열어줘",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    va.parse_deterministic_voice_agent_decision(text)
                )

    def test_browser_open_then_search_collapses_to_one_bound_search(self):
        decision = va.parse_deterministic_voice_agent_decision(
            "크롬 열고 네이버에 안녕 검색해줘"
        )

        self.assertIsNotNone(decision)
        self.assertEqual(va.VoiceAgentTool.WEB_SEARCH, decision.tool)
        self.assertEqual("chrome", decision.browser)
        self.assertEqual("naver", decision.search_engine)
        self.assertEqual("안녕", decision.query)

    def test_query_conjunction_and_daum_shorthand_are_not_compounds(self):
        for text in (
            "구글에서 사과 그리고 배 검색해줘",
            "다음에 안녕",
        ):
            with self.subTest(text=text):
                self.assertFalse(va.command_has_multiple_actions(text))
                self.assertIsNotNone(
                    va.parse_deterministic_voice_agent_decision(text)
                )

    def test_korean_web_search_commands(self):
        cases = {
            "구글에서 선글라스 검색해줘": ("선글라스", "default"),
            "크롬에서 제주도 날씨 검색해줘": ("제주도 날씨", "chrome"),
            "구글 크롬으로 파이썬 문서 검색해 주세요": (
                "파이썬 문서",
                "chrome",
            ),
            "사파리로 근처 카페 검색": ("근처 카페", "safari"),
            "웹에서 macOS 단축키 검색해줘": (
                "macOS 단축키",
                "default",
            ),
            "오늘 날씨 검색해줘": ("오늘 날씨", "default"),
            "웹 브라우저를 써서 요즘 유행하는 선글라스를 찾아봐": (
                "요즘 유행하는 선글라스",
                "default",
            ),
            "Chrome을 이용해서 Python dataclass를 인터넷에서 찾아줘": (
                "Python dataclass",
                "chrome",
            ),
            "Safari로 OpenAI API를 웹에서 찾아봐": (
                "OpenAI API",
                "safari",
            ),
            "선글라스를 온라인에서 찾아줘": (
                "선글라스",
                "default",
            ),
            "PyObjC 문서를 크롬에서 찾아봐": (
                "PyObjC 문서",
                "chrome",
            ),
        }
        for text, (query, browser) in cases.items():
            with self.subTest(text=text):
                assert_decision(
                    self,
                    text,
                    va.VoiceAgentTool.WEB_SEARCH,
                )
                result = va.parse_deterministic_voice_agent_decision(text)
                self.assertEqual(query, result.query)
                self.assertEqual(browser, result.browser)

    def test_english_web_search_commands(self):
        cases = {
            "search Google for sunglasses": ("sunglasses", "default"),
            "please search for weather tomorrow": (
                "weather tomorrow",
                "default",
            ),
            "search Chrome for PyObjC docs": ("PyObjC docs", "chrome"),
            "search the web for local LLM in Safari": (
                "local LLM",
                "safari",
            ),
            "Google search for macOS accessibility": (
                "macOS accessibility",
                "default",
            ),
            "find trending sunglasses on Google": (
                "trending sunglasses",
                "default",
            ),
            "look up PyObjC docs using Safari": (
                "PyObjC docs",
                "safari",
            ),
        }
        for text, (query, browser) in cases.items():
            with self.subTest(text=text):
                result = va.parse_deterministic_voice_agent_decision(text)
                self.assertIsNotNone(result)
                self.assertEqual(va.VoiceAgentTool.WEB_SEARCH, result.tool)
                self.assertEqual(query, result.query)
                self.assertEqual(browser, result.browser)
                self.assertEqual(1.0, result.confidence)

    def test_local_search_context_stays_with_screen_assistant(self):
        texts = (
            "파인더에서 다운로드 검색해줘",
            "Spotlight에서 Codex 검색해줘",
            "현재 창에서 설정 검색해줘",
            "이 페이지에서 OpenAI 검색해줘",
            "검색창에서 무제 검색해줘",
            "필드에서 이름 검색해줘",
            "메뉴 검색해줘",
            "탭 검색해줘",
            "버튼 검색해줘",
            "report.pdf 검색해줘",
            "search for the Save button",
            "search for the Downloads folder",
            "search for report.pdf",
            "search for the current page",
            "search for the menu",
        )
        for text in texts:
            with self.subTest(text=text):
                self.assertIsNone(
                    va.parse_deterministic_voice_agent_decision(text)
                )
                self.assertFalse(va.command_may_need_voice_agent(text))

    def test_explicit_web_context_overrides_screen_like_search_terms(self):
        cases = {
            "구글에서 report.pdf 검색해줘": ("report.pdf", "default"),
            "온라인에서 저장 버튼 검색해줘": ("저장 버튼", "default"),
            "search Google for report.pdf": ("report.pdf", "default"),
            "search the web for the Save button": (
                "the Save button",
                "default",
            ),
        }
        for text, (query, browser) in cases.items():
            with self.subTest(text=text):
                result = va.parse_deterministic_voice_agent_decision(text)
                self.assertIsNotNone(result)
                self.assertEqual(va.VoiceAgentTool.WEB_SEARCH, result.tool)
                self.assertEqual(query, result.query)
                self.assertEqual(browser, result.browser)

    def test_korean_particles_context_order_and_original_case_are_preserved(self):
        cases = {
            "구글에서 가을 검색해줘": ("가을", "default"),
            "구글에서 마을 검색해줘": ("마을", "default"),
            "구글에서 노을 검색해줘": ("노을", "default"),
            "구글에서 서울을 검색해줘": ("서울", "default"),
            "Chrome에서 CMakeLists.txt 검색해줘": (
                "CMakeLists.txt",
                "chrome",
            ),
            "Safari로 OpenAI API를 검색해줘": (
                "OpenAI API",
                "safari",
            ),
            "PyObjC 문서를 크롬에서 검색해줘": (
                "PyObjC 문서",
                "chrome",
            ),
            "고양이 웹 검색해줘": ("고양이", "default"),
            "구글에 고양이 검색해줘": ("고양이", "default"),
            "Google에 선글라스 검색해줘": ("선글라스", "default"),
            "google에서 제주도 날씨 검색해줘": (
                "제주도 날씨",
                "default",
            ),
            "Google 에 macOS 단축키 검색해줘": (
                "macOS 단축키",
                "default",
            ),
            "Google으로 CMakeLists.txt를 검색해줘": (
                "CMakeLists.txt",
                "default",
            ),
            "크롬으로 인터넷에서 선글라스를 찾아봐": (
                "선글라스",
                "chrome",
            ),
            "Chrome으로 Google에서 선글라스를 검색해줘": (
                "선글라스",
                "chrome",
            ),
            "사파리에서 Google에 OpenAI API 검색해줘": (
                "OpenAI API",
                "safari",
            ),
        }
        for text, (query, browser) in cases.items():
            with self.subTest(text=text):
                result = va.parse_deterministic_voice_agent_decision(text)
                self.assertIsNotNone(result)
                self.assertEqual(query, result.query)
                self.assertEqual(browser, result.browser)

    def test_direct_url_open_commands(self):
        cases = {
            "https://example.com 열어줘": (
                "https://example.com",
                "default",
            ),
            "크롬에서 https://example.com/docs?q=One 열어줘": (
                "https://example.com/docs?q=One",
                "chrome",
            ),
            "https://openai.com 사파리로 접속해줘": (
                "https://openai.com",
                "safari",
            ),
            "open https://example.com/CaseSensitive": (
                "https://example.com/CaseSensitive",
                "default",
            ),
            "please visit http://example.com in Chrome": (
                "http://example.com",
                "chrome",
            ),
            "go to https://example.com with Safari please": (
                "https://example.com",
                "safari",
            ),
        }
        for text, (url, browser) in cases.items():
            with self.subTest(text=text):
                result = va.parse_deterministic_voice_agent_decision(text)
                self.assertIsNotNone(result)
                self.assertEqual(va.VoiceAgentTool.OPEN_URL, result.tool)
                self.assertEqual(url, result.url)
                self.assertEqual(browser, result.browser)
                self.assertEqual(1.0, result.confidence)

    def test_url_path_punctuation_particles_and_browser_order_are_preserved(self):
        cases = {
            "https://example.com/a! 열어줘?": (
                "https://example.com/a!",
                "default",
            ),
            "https://example.com/path? 열어줘!": (
                "https://example.com/path?",
                "default",
            ),
            "https://example.com/마을 열어줘": (
                "https://example.com/마을",
                "default",
            ),
            "https://example.com/를 열어줘": (
                "https://example.com/를",
                "default",
            ),
            "https://example.com을 열어줘": (
                "https://example.com",
                "default",
            ),
            "크롬으로 https://example.com 열어줘": (
                "https://example.com",
                "chrome",
            ),
            "https://example.com Chrome으로 열어줘": (
                "https://example.com",
                "chrome",
            ),
            "could you please open the URL https://example.com please?": (
                "https://example.com",
                "default",
            ),
        }
        for text, (url, browser) in cases.items():
            with self.subTest(text=text):
                result = va.parse_deterministic_voice_agent_decision(text)
                self.assertIsNotNone(result)
                self.assertEqual(va.VoiceAgentTool.OPEN_URL, result.tool)
                self.assertEqual(url, result.url)
                self.assertEqual(browser, result.browser)

    def test_invalid_urls_and_visible_targets_are_not_parsed(self):
        texts = (
            "example.com 열어줘",
            "file:///tmp/report 열어줘",
            "https://user@example.com 열어줘",
            "검색 버튼 눌러줘",
            "파일 검색해줘",
            "무제 폴더 검색해줘",
            "화면에서 설정 버튼 찾아줘",
            "open the search button",
            "open report.pdf",
        )
        for text in texts:
            with self.subTest(text=text):
                self.assertIsNone(
                    va.parse_deterministic_voice_agent_decision(text)
                )


class VoiceAgentRoutingSignalTests(unittest.TestCase):
    def test_clear_agent_commands_return_true(self):
        for text in (
            "터미널 열어줘",
            "오브시디언 앱으로 전환해줘",
            "open the Safari app",
            "아래로 스크롤해줘",
            "scroll up twice",
            "복사해줘",
            "새 탭 열어줘",
            "카카오톡 켜줘",
            "유튜브 틀어줘",
            "please reload the page",
            "구글에서 선글라스 검색해줘",
            "search Google for sunglasses",
            "https://example.com 열어줘",
            "open https://example.com in Safari",
            "선글라스를 온라인에서 찾아줘",
            "find trending sunglasses on Google",
        ):
            with self.subTest(text=text):
                self.assertTrue(va.command_may_need_voice_agent(text))

    def test_visual_dictation_ordinary_and_destructive_commands_return_false(self):
        for text in (
            "",
            "파일 첨부 버튼 눌러줘",
            "무제 폴더 열어줘",
            "open report.pdf",
            "받아쓰기 오늘 날씨가 좋다",
            "텍스트 입력 안녕하세요",
            "안녕하세요",
            "프로그램 종료해줘",
            "무제 폴더 꺼줘",
            "파일 삭제해줘",
            "메일 전송해줘",
            "검색 버튼 눌러줘",
            "파일 검색해줘",
            "화면에서 설정 버튼 찾아줘",
        ):
            with self.subTest(text=text):
                self.assertFalse(va.command_may_need_voice_agent(text))

    def test_every_deterministic_result_round_trips_through_json_validator(self):
        texts = (
            "터미널 열어줘",
            "아래로 스크롤해줘",
            "저장해줘",
            "구글에서 선글라스 검색해줘",
            "https://example.com 열어줘",
        )
        for text in texts:
            with self.subTest(text=text):
                decision = va.parse_deterministic_voice_agent_decision(text)
                encoded = json.dumps(dataclasses.asdict(decision))
                validated = va.validate_voice_agent_payload(
                    json.loads(encoded)
                )
                self.assertEqual(decision, validated)


if __name__ == "__main__":
    unittest.main()
