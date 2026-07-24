import base64
import json
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np

import search_providers as providers
import screen_assistant as sa


def make_capture(
    *,
    request_id=1,
    size=(200, 200),
    anchor=(100.0, 100.0),
    radius=100.0,
    origin=(0.0, 0.0),
    logical_size=(200.0, 200.0),
    captured_at=10.0,
    image=None,
    window_identity=(10, 20),
    frontmost_pid=10,
    scope=sa.CAPTURE_SCOPE_CURSOR_CIRCLE,
):
    width, height = size
    if image is None:
        image = np.full((height, width, 3), 180, dtype=np.uint8)
    return sa.CircularCapture(
        request_id=request_id,
        captured_at=captured_at,
        anchor=anchor,
        radius=radius,
        logical_origin=origin,
        logical_size=logical_size,
        image_rgb=image,
        window_identity=window_identity,
        frontmost_pid=frontmost_pid,
        scope=scope,
    )


def make_candidate(capture, candidate_id="C01", center=(120.0, 80.0)):
    x, y = center
    return sa.UiCandidate(
        candidate_id=candidate_id,
        bbox_px=(int(x - 10), int(y - 10), 20, 20),
        center_px=(x, y),
        center_screen=capture.pixel_to_screen(x, y),
    )


def make_observation(capture=None, candidate=None):
    capture = capture or make_capture()
    candidate = candidate or make_candidate(capture)
    return sa.ScreenObservation(capture, (candidate,), b"png")


def make_plan(
    *, request_id=1, action="click", target_id="C01", confidence=0.95,
    message="첨부 버튼", risk="low",
):
    return sa.ScreenActionPlan(
        request_id=request_id,
        action=action,
        target_id=target_id,
        confidence=confidence,
        message=message,
        risk=risk,
    )


class ApplicationActivationTests(unittest.TestCase):
    def test_known_korean_app_name_launches_and_verifies_frontmost_pid(self):
        runner = mock.Mock(return_value=mock.Mock(returncode=0))

        executed, detail = sa.perform_application_activate(
            "터미널",
            runner=runner,
            records_fn=lambda: ((44, "Terminal", "com.apple.Terminal"),),
            frontmost_pid_fn=lambda: 44,
            clock=lambda: 10.0,
            sleeper=lambda _seconds: None,
        )

        self.assertTrue(executed)
        self.assertEqual(detail, "Terminal 열기")
        self.assertEqual(
            runner.call_args.args[0],
            ("/usr/bin/open", "-a", "Terminal"),
        )
        self.assertFalse(runner.call_args.kwargs["check"])

    def test_launch_request_is_not_reported_as_success_without_focus(self):
        runner = mock.Mock(return_value=mock.Mock(returncode=0))
        times = iter((10.0, 12.0))

        executed, detail = sa.perform_application_activate(
            "없는 테스트 앱",
            runner=runner,
            records_fn=lambda: (),
            frontmost_pid_fn=lambda: 7,
            clock=lambda: next(times),
            sleeper=lambda _seconds: None,
        )

        self.assertFalse(executed)
        self.assertEqual(detail, "없는 테스트 전면 전환 확인 실패")

    def test_launchservices_failure_never_reports_completion(self):
        executed, detail = sa.perform_application_activate(
            "사파리",
            runner=mock.Mock(return_value=mock.Mock(returncode=1)),
        )
        self.assertFalse(executed)
        self.assertEqual(detail, "Safari 앱 없음")


class VoiceAgentWorkerTests(unittest.TestCase):
    def test_deterministic_app_command_returns_executable_agent_result(self):
        planner = mock.Mock()
        capture = mock.Mock()
        worker = sa.ScreenAssistantWorker(
            planner,
            capture=capture,
            intent_resolver=None,
        )
        try:
            result = worker._result_from_request(
                sa.ScreenAssistantRequest(
                    1,
                    "터미널 열어줘",
                    (100.0, 100.0),
                    10.0,
                    (44, 9001),
                    expected_frontmost_window_identity=(44, 9001),
                    frontmost_anchor=(100.0, 100.0),
                )
            )
        finally:
            worker.close()

        self.assertEqual(result.status, "agent_ready")
        self.assertEqual(result.agent_decision.tool, sa.VoiceAgentTool.ACTIVATE_APP)
        self.assertEqual(result.agent_decision.target, "Terminal")
        capture.capture.assert_not_called()
        planner.plan.assert_not_called()

    def test_local_model_tool_plan_runs_before_screen_capture(self):
        planner = mock.Mock()
        planner.plan_voice_agent.return_value = sa.VoiceAgentDecision(
            sa.VoiceAgentTool.SCROLL,
            direction="down",
            amount=2,
            confidence=0.96,
        )
        capture = mock.Mock()
        worker = sa.ScreenAssistantWorker(
            planner,
            capture=capture,
            intent_resolver=None,
        )
        try:
            result = worker._result_from_request(
                sa.ScreenAssistantRequest(
                    2,
                    "화면을 아래 방향으로 조금 스크롤할래",
                    (100.0, 100.0),
                    11.0,
                    (44, 9001),
                    expected_frontmost_window_identity=(44, 9001),
                    frontmost_anchor=(100.0, 100.0),
                )
            )
        finally:
            worker.close()

        self.assertEqual(result.status, "agent_ready")
        self.assertEqual(result.agent_decision.tool, sa.VoiceAgentTool.SCROLL)
        planner.plan_voice_agent.assert_called_once()
        capture.capture.assert_not_called()

    def test_named_folder_open_uses_ax_resolver_before_local_model(self):
        planner = mock.Mock()
        capture = mock.Mock()
        resolver = mock.Mock()
        resolver.resolve.return_value = sa.ScreenAssistantResult(
            3,
            "noop",
            "일치하는 접근성 후보 없음",
            12.0,
            command="무제 폴더 켜줘",
        )
        worker = sa.ScreenAssistantWorker(
            planner,
            capture=capture,
            intent_resolver=resolver,
        )
        request = sa.ScreenAssistantRequest(
            3,
            "무제 폴더 켜줘",
            (100.0, 100.0),
            12.0,
            (44, 9001),
            expected_frontmost_window_identity=(44, 9001),
            frontmost_anchor=(100.0, 100.0),
        )
        try:
            result = worker._result_from_request(request)
        finally:
            worker.close()

        self.assertEqual(result.status, "noop")
        resolver.resolve.assert_called_once_with(request)
        planner.plan_voice_agent.assert_not_called()
        planner.begin_request.assert_not_called()
        capture.capture.assert_not_called()


class VoiceRoutingTests(unittest.TestCase):
    def test_named_local_shortcuts_route_before_assistant_availability(self):
        cases = {
            "현재 프로그램 종료해줘": sa.VoiceShortcut(
                sa.VoiceShortcutKind.QUIT_CURRENT_APP,
                ("command", "q"),
            ),
            "프로그램 꺼줘": sa.VoiceShortcut(
                sa.VoiceShortcutKind.QUIT_HEAD_MOUSE,
            ),
            "프로그램 종료 해 줘": sa.VoiceShortcut(
                sa.VoiceShortcutKind.QUIT_HEAD_MOUSE,
            ),
            "헤드 마우스 종료": sa.VoiceShortcut(
                sa.VoiceShortcutKind.QUIT_HEAD_MOUSE,
            ),
            "헤드 마우스 꺼줘": sa.VoiceShortcut(
                sa.VoiceShortcutKind.QUIT_HEAD_MOUSE,
            ),
            "무제 폴더 꺼줘": sa.VoiceShortcut(
                sa.VoiceShortcutKind.CLOSE_CURRENT_WINDOW,
                target="무제폴더",
            ),
            "현재 창 닫아줘": sa.VoiceShortcut(
                sa.VoiceShortcutKind.CLOSE_CURRENT_WINDOW,
            ),
            "현재 폴더 창 닫아줘": sa.VoiceShortcut(
                sa.VoiceShortcutKind.CLOSE_CURRENT_WINDOW,
            ),
            "알트탭 해줘": sa.VoiceShortcut(
                sa.VoiceShortcutKind.APP_SWITCH_NEXT,
                ("command", "tab"),
            ),
            "이전 앱으로 전환해줘": sa.VoiceShortcut(
                sa.VoiceShortcutKind.APP_SWITCH_PREVIOUS,
                ("command", "shift", "tab"),
            ),
            "Please quit the current app": sa.VoiceShortcut(
                sa.VoiceShortcutKind.QUIT_CURRENT_APP,
                ("command", "q"),
            ),
            "quit Head Mouse": sa.VoiceShortcut(
                sa.VoiceShortcutKind.QUIT_HEAD_MOUSE,
            ),
            "switch to the next app": sa.VoiceShortcut(
                sa.VoiceShortcutKind.APP_SWITCH_NEXT,
                ("command", "tab"),
            ),
            "Alt+Tab": sa.VoiceShortcut(
                sa.VoiceShortcutKind.APP_SWITCH_NEXT,
                ("command", "tab"),
            ),
            "switch to previous app": sa.VoiceShortcut(
                sa.VoiceShortcutKind.APP_SWITCH_PREVIOUS,
                ("command", "shift", "tab"),
            ),
            "Shift+Alt+Tab": sa.VoiceShortcut(
                sa.VoiceShortcutKind.APP_SWITCH_PREVIOUS,
                ("command", "shift", "tab"),
            ),
            "Close the current window": sa.VoiceShortcut(
                sa.VoiceShortcutKind.CLOSE_CURRENT_WINDOW,
            ),
            "Please close the Finder window": sa.VoiceShortcut(
                sa.VoiceShortcutKind.CLOSE_CURRENT_WINDOW,
                target="finder",
            ),
            "Minimize this window": sa.VoiceShortcut(
                sa.VoiceShortcutKind.MINIMIZE_WINDOW,
            ),
            "Send the ChatGPT app to the Dock": sa.VoiceShortcut(
                sa.VoiceShortcutKind.MINIMIZE_WINDOW,
                target="chatgpt",
            ),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(sa.parse_voice_shortcut(text), expected)
                self.assertEqual(
                    sa.route_voice_text(text, assistant_enabled=False),
                    sa.VoiceRoute.SHORTCUT,
                )

    def test_general_modifier_chords_are_canonical_and_bounded(self):
        cases = {
            "커맨드 시프트 에스 눌러줘": ("command", "shift", "s"),
            "press control option f12": ("ctrl", "option", "f12"),
            "옵션 왼쪽 화살표": ("option", "left"),
            "command + option + space": ("command", "option", "space"),
            "컨트롤 알트 딜리트 실행": ("ctrl", "option", "delete"),
        }
        for text, keys in cases.items():
            with self.subTest(text=text):
                self.assertEqual(
                    sa.parse_voice_shortcut(text),
                    sa.VoiceShortcut(sa.VoiceShortcutKind.HOTKEY, keys),
                )

        self.assertEqual(
            sa.parse_voice_shortcut("커맨드 큐 눌러줘").kind,
            sa.VoiceShortcutKind.QUIT_CURRENT_APP,
        )
        self.assertEqual(
            sa.parse_voice_shortcut("command shift tab").kind,
            sa.VoiceShortcutKind.APP_SWITCH_PREVIOUS,
        )

    def test_reserved_or_ambiguous_chords_are_not_shortcuts(self):
        for text in (
            "컨트롤 옵션 이스케이프 눌러줘",
            "control option space",
            "커맨드 커맨드 씨",
            "커맨드 씨 브이",
            "씨 눌러줘",
            "커맨드 미지의키 눌러줘",
            "알트탭이 뭐야",
            "커맨드 패턴을 설명해줘",
            "모든 프로그램 종료해줘",
            "모든 프로그램 꺼줘",
            "X 프로그램 꺼줘",
            "현재 프로그램 강제 종료해줘",
        ):
            with self.subTest(text=text):
                self.assertIsNone(sa.parse_voice_shortcut(text))

    def test_natural_korean_shortcut_variants_stay_deterministic(self):
        cases = {
            "앱 전환해줘요": sa.VoiceShortcutKind.APP_SWITCH_NEXT,
            "Alt 탭 해줘": sa.VoiceShortcutKind.APP_SWITCH_NEXT,
            "이전 앱으로 가 줄래": sa.VoiceShortcutKind.APP_SWITCH_PREVIOUS,
            "현재 앱 종료해줘요": sa.VoiceShortcutKind.QUIT_CURRENT_APP,
        }
        for text, kind in cases.items():
            with self.subTest(text=text):
                shortcut = sa.parse_voice_shortcut(text)
                self.assertIsNotNone(shortcut)
                self.assertEqual(shortcut.kind, kind)
                self.assertEqual(
                    sa.route_voice_text(text, True),
                    sa.VoiceRoute.SHORTCUT,
                )

    def test_example_attachment_request_routes_to_screen(self):
        self.assertEqual(
            sa.route_voice_text("파일첨부해줘", True),
            sa.VoiceRoute.SCREEN_COMMAND,
        )

    def test_explicit_prefix_routes_to_screen(self):
        self.assertEqual(
            sa.route_voice_text("화면 명령 설정 아이콘", True),
            sa.VoiceRoute.SCREEN_COMMAND,
        )

    def test_voice_activation_defaults_to_local_agent(self):
        self.assertEqual(
            sa.route_voice_text("오늘 회의는 세 시입니다", True),
            sa.VoiceRoute.SCREEN_COMMAND,
        )

    def test_natural_requests_reach_agent_without_fixed_command_endings(self):
        for text in (
            "OpenAI에 대해 설명해줘",
            "버튼의 역사를 정리해줘",
            "이 기능은 선택적으로 구현합니다",
            "저기 보이는 터미널 아이콘 한 번 눌러줄래?",
            "인트로 투 디에스 폴더 좀 열어줄 수 있어?",
            "파일 첨부하는 플러스 아이콘 눌러줄래",
            "터미널 켜줘",
            "설정 들어가줘",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    sa.route_voice_text(text, True),
                    sa.VoiceRoute.SCREEN_COMMAND,
                )

    def test_dictation_requires_an_explicit_prefix_and_strips_it(self):
        expected = {
            "받아쓰기 오늘 회의는 세 시입니다": "오늘 회의는 세 시입니다",
            "받아쓰기 모드 시작해줘 안녕하세요": "안녕하세요",
            "받아 쓸 내용 테스트 문장": "테스트 문장",
            "텍스트 입력: 파일 첨부 버튼 눌러줘": "파일 첨부 버튼 눌러줘",
            "타이핑 - hello world": "hello world",
            "Dictate hello": "hello",
            "type text: hello": "hello",
        }
        for text, payload in expected.items():
            with self.subTest(text=text):
                self.assertEqual(sa.explicit_dictation_text(text), payload)
                self.assertEqual(
                    sa.route_voice_text(text, True),
                    sa.VoiceRoute.DICTATION,
                )

    def test_ui_label_named_text_input_is_not_mistaken_for_dictation(self):
        for text in (
            "텍스트 입력 버튼 눌러줘",
            "타이핑 설정 열어줘",
            "받아쓰기 설정 열어줘",
        ):
            with self.subTest(text=text):
                self.assertIsNone(sa.explicit_dictation_text(text))
                self.assertEqual(
                    sa.route_voice_text(text, True),
                    sa.VoiceRoute.SCREEN_COMMAND,
                )

    def test_english_imperative_routes_without_openai_false_positive(self):
        self.assertEqual(
            sa.route_voice_text("Please click the plus button", True),
            sa.VoiceRoute.SCREEN_COMMAND,
        )

    def test_relaxed_action_verbs_reach_screen_worker_for_policy_decision(self):
        for text in (
            "계정을 삭제해줘",
            "설정을 저장해줘",
            "메시지를 전송해줘",
            "Please install the visible item",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    sa.route_voice_text(text, True),
                    sa.VoiceRoute.SCREEN_COMMAND,
                )

    def test_file_picker_synonyms_and_spaced_korean_route_and_parse_together(self):
        expected = {
            "보고서.pdf 파일 선택해 줘": sa.LowRiskIntent(
                "file_item", "보고서.pdf", "select"
            ),
            "보고서.pdf 파일을 선택해 주세요": sa.LowRiskIntent(
                "file_item", "보고서.pdf", "select"
            ),
            "이 파일 골라 줘": sa.LowRiskIntent("file_item", "", "select"),
            "보고서.pdf 열어줘": sa.LowRiskIntent(
                "file_item", "보고서.pdf", "open"
            ),
            "이 파일 열어줘": sa.LowRiskIntent("file_item", "", "open"),
            "인트로투 DS 폴더 열어줘": sa.LowRiskIntent(
                "file_item", "인트로투 ds", "open"
            ),
            "무제폴더 열어줘": sa.LowRiskIntent(
                "file_item", "무제", "open"
            ),
            "무제 폴더 켜줘": sa.LowRiskIntent(
                "file_item", "무제", "open"
            ),
            "무제폴더 켜줘": sa.LowRiskIntent(
                "file_item", "무제", "open"
            ),
            "바탕화면에 있는 무제 폴더 열어줘": sa.LowRiskIntent(
                "file_item", "무제", "open"
            ),
            "바탕 화면에 있는 무제폴더 열어줘": sa.LowRiskIntent(
                "file_item", "무제", "open"
            ),
            "바탕화면에서 무제 폴더 켜줘": sa.LowRiskIntent(
                "file_item", "무제", "open"
            ),
            "이폴더 열어줘": sa.LowRiskIntent("file_item", "", "open"),
            "이 폴더 열어줘": sa.LowRiskIntent("file_item", "", "open"),
            "이 폴더를 열어줘": sa.LowRiskIntent("file_item", "", "open"),
            "이제 폴더를 열어줘": sa.LowRiskIntent("file_item", "", "open"),
            "choose report.pdf": sa.LowRiskIntent(
                "file_item", "report.pdf", "select"
            ),
            "open report.pdf": sa.LowRiskIntent(
                "file_item", "report.pdf", "open"
            ),
            "open the Intro to DS folder": sa.LowRiskIntent(
                "file_item", "intro to ds", "open"
            ),
        }
        for text, intent in expected.items():
            with self.subTest(text=text):
                self.assertEqual(
                    sa.route_voice_text(text, True),
                    sa.VoiceRoute.SCREEN_COMMAND,
                )
                self.assertEqual(sa.parse_allowlisted_low_risk_intent(text), intent)

    def test_desktop_without_a_named_item_is_not_a_file_item(self):
        self.assertIsNone(
            sa.parse_allowlisted_low_risk_intent("바탕화면 열어줘")
        )

    def test_local_risk_classifier_allows_picker_but_blocks_consequences(self):
        self.assertFalse(sa.command_requires_confirmation("파일 첨부 버튼 눌러줘"))
        self.assertFalse(sa.command_requires_confirmation("메뉴 버튼 열어줘"))
        for text in (
            "파일을 선택해줘",
            "이 파일 선택해줘",
            "보고서.pdf 파일 선택해줘",
            "보고서.pdf 열어줘",
            "실행계획.pdf 열어줘",
            "인트로투 DS 폴더 열어줘",
            "계정 삭제 파일 선택해줘",
            "열기 버튼 눌러줘",
            "선택한 파일 업로드해줘",
            "select report.pdf",
            "select delete account file",
            "click the Open button",
            "upload the selected file",
        ):
            with self.subTest(text=text):
                self.assertFalse(sa.command_requires_confirmation(text))
        for text in (
            "이거 선택해줘",
            "확인 버튼 눌러줘",
            "동의 버튼 눌러줘",
            "이 문서를 업로드해줘",
            "화면 명령 이 파일 올려줘",
            "파일을 선택해서 업로드해줘",
            "attach report.pdf",
            "메시지를 전송해줘",
            "메시지 보내기 버튼 눌러줘",
            "메일 발송 버튼 눌러줘",
            "계정을 삭제해줘",
            "계정 제거 버튼 눌러줘",
            "계정을 없애줘",
            "화면 명령 휴지통 비워줘",
            "Allow permission",
        ):
            with self.subTest(text=text):
                self.assertTrue(sa.command_requires_confirmation(text))

        self.assertFalse(sa.command_requires_confirmation("이 파일 열어줘"))
        self.assertTrue(sa.command_is_allowlisted_low_risk("이 파일 열어줘"))
        self.assertTrue(sa.command_is_allowlisted_low_risk("실행계획.pdf 열어줘"))

    def test_low_risk_allowlist_matches_the_whole_utterance(self):
        for text in (
            "설정 메뉴에서 방화벽 끄기 버튼 눌러줘",
            "메뉴에서 계정 차단 버튼 눌러줘",
            "메뉴에서 이거 선택해줘",
            "검색창 옆 이거 눌러줘",
            "settings menu disable firewall button",
            "menu block user",
            "click quit next to help",
        ):
            with self.subTest(text=text):
                self.assertIsNone(sa.parse_allowlisted_low_risk_intent(text))
                self.assertTrue(sa.command_requires_confirmation(text))

        self.assertEqual(
            sa.parse_allowlisted_low_risk_intent(
                "Please click the attachment button"
            ),
            sa.LowRiskIntent("attachment"),
        )
        self.assertEqual(
            sa.parse_allowlisted_low_risk_intent("click the project tab"),
            sa.LowRiskIntent("tab", "project"),
        )
        self.assertEqual(
            sa.parse_allowlisted_low_risk_intent(
                "화면 명령 보고서.pdf 파일 선택해줘"
            ),
            sa.LowRiskIntent("file_item", "보고서.pdf", "select"),
        )
        self.assertEqual(
            sa.parse_allowlisted_low_risk_intent("보고서.pdf를 선택해줘"),
            sa.LowRiskIntent("file_item", "보고서.pdf", "select"),
        )
        self.assertEqual(
            sa.parse_allowlisted_low_risk_intent("열기 버튼 눌러줘"),
            sa.LowRiskIntent("file_dialog_confirm", action="open"),
        )
        self.assertEqual(
            sa.parse_allowlisted_low_risk_intent("select the file"),
            sa.LowRiskIntent("file_item", action="select"),
        )
        self.assertEqual(
            sa.parse_allowlisted_low_risk_intent("upload the selected file"),
            sa.LowRiskIntent("file_dialog_confirm", action="confirm"),
        )

    def test_compound_file_commands_are_not_collapsed_into_one_file_name(self):
        for text in (
            "무제 폴더 열고 그 안에서 파일 열어줘",
            "보고서.pdf 열고 구글에 내용 검색해줘",
            "open report.pdf and then search Google for its title",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    sa.parse_allowlisted_low_risk_intent(text)
                )

    def test_disabled_assistant_fails_closed_instead_of_typing_a_command(self):
        self.assertEqual(
            sa.route_voice_text("파일 첨부 버튼 눌러줘", False),
            sa.VoiceRoute.SCREEN_COMMAND,
        )
        self.assertEqual(
            sa.route_voice_text("받아쓰기 파일 첨부 버튼 눌러줘", False),
            sa.VoiceRoute.DICTATION,
        )

    def test_blank_voice_result_is_none(self):
        self.assertEqual(sa.route_voice_text("   ", True), sa.VoiceRoute.NONE)


class FrontmostWindowCloseTests(unittest.TestCase):
    def test_spoken_folder_name_matches_only_the_same_window_title(self):
        self.assertTrue(
            sa.voice_window_title_matches("무제폴더", "무제 폴더")
        )
        self.assertTrue(
            sa.voice_window_title_matches("프로젝트 폴더", "프로젝트")
        )
        self.assertFalse(
            sa.voice_window_title_matches("무제 폴더", "다운로드")
        )
        self.assertFalse(sa.voice_window_title_matches("", "무제 폴더"))

    def test_verified_ax_close_button_is_pressed_without_coordinate_click(self):
        class FakeCF:
            @staticmethod
            def CFEqual(left, right):
                return left.value == right.value

        class FakeAX:
            @staticmethod
            def AXIsProcessTrusted():
                return True

            @staticmethod
            def AXUIElementCreateApplication(pid):
                return 100 if pid == 44 else 0

        class FakeLibraries:
            def __init__(self):
                self.ax = FakeAX()
                self.cf = FakeCF()
                self.actions = []

            def set_messaging_timeout(self, element):
                return None

            def copy_attribute(self, element, attribute):
                if element == 100 and attribute == "AXFocusedWindow":
                    return 200
                if element == 200 and attribute == "AXCloseButton":
                    return 300
                return None

            def copy_string_attribute(self, element, attribute):
                return {
                    (200, "AXTitle"): "무제 폴더",
                    (300, "AXRole"): "AXButton",
                    (300, "AXSubrole"): "AXCloseButton",
                }.get((element, attribute))

            def copy_action_names(self, element):
                return ("AXPress",) if element == 300 else ()

            def copy_boolean_attribute(self, element, attribute):
                return True

            def perform_action(self, element, action):
                self.actions.append((element, action))
                return 0

            def release(self, element):
                return None

        libraries = FakeLibraries()
        with (
            mock.patch.object(
                sa, "_accessibility_libraries", return_value=libraries
            ),
            mock.patch.object(
                sa, "frontmost_application_pid", return_value=44
            ),
        ):
            closed, detail = sa.perform_frontmost_window_close(
                44,
                "무제폴더",
            )
        self.assertTrue(closed)
        self.assertEqual(detail, "무제 폴더 닫기")
        self.assertEqual(libraries.actions, [(300, "AXPress")])


class CircularCaptureTests(unittest.TestCase):
    def test_circle_mask_removes_corners_and_preserves_input(self):
        original = np.full((100, 100, 3), 255, dtype=np.uint8)
        masked = sa.circular_mask(original)
        self.assertTrue(np.all(original == 255))
        self.assertTrue(np.all(masked[0, 0] == 0))
        self.assertTrue(np.all(masked[50, 50] == 255))

    def test_quartz_capture_decodes_an_in_memory_image(self):
        expected_rgb = np.zeros((4, 5, 3), dtype=np.uint8)
        expected_rgb[:, :] = (12, 34, 56)
        success, png = cv2.imencode(
            ".png", cv2.cvtColor(expected_rgb, cv2.COLOR_RGB2BGR)
        )
        self.assertTrue(success)

        class FakeData:
            def __bytes__(self):
                return png.tobytes()

        class FakeMutableData:
            @staticmethod
            def data():
                return FakeData()

        with (
            mock.patch.object(sa, "CGMainDisplayID", return_value=1),
            mock.patch.object(sa, "CGDisplayCreateImage", return_value=object()),
            mock.patch.object(
                sa, "CGImageDestinationCreateWithData", return_value=object()
            ),
            mock.patch.object(sa, "CGImageDestinationAddImage"),
            mock.patch.object(sa, "CGImageDestinationFinalize", return_value=True),
            mock.patch.object(sa, "NSMutableData", FakeMutableData),
        ):
            captured = sa.quartz_primary_screen_rgb()

        np.testing.assert_array_equal(captured, expected_rgb)

    def test_quartz_capture_can_exclude_overlay_window(self):
        expected_rgb = np.full((3, 4, 3), (18, 52, 91), dtype=np.uint8)
        success, png = cv2.imencode(
            ".png", cv2.cvtColor(expected_rgb, cv2.COLOR_RGB2BGR)
        )
        self.assertTrue(success)

        class FakeData:
            def __bytes__(self):
                return png.tobytes()

        class FakeMutableData:
            @staticmethod
            def data():
                return FakeData()

        with (
            mock.patch.object(sa, "CGMainDisplayID", return_value=1),
            mock.patch.object(sa, "CGDisplayBounds", return_value="bounds"),
            mock.patch.object(
                sa, "CGWindowListCreateImage", return_value=object()
            ) as window_capture,
            mock.patch.object(sa, "CGDisplayCreateImage") as display_capture,
            mock.patch.object(
                sa, "CGImageDestinationCreateWithData", return_value=object()
            ),
            mock.patch.object(sa, "CGImageDestinationAddImage"),
            mock.patch.object(sa, "CGImageDestinationFinalize", return_value=True),
            mock.patch.object(sa, "NSMutableData", FakeMutableData),
        ):
            captured = sa.quartz_primary_screen_rgb(below_window_number=77)

        window_capture.assert_called_once_with(
            "bounds",
            sa.kCGWindowListOptionOnScreenBelowWindow,
            77,
            sa.kCGWindowImageBestResolution,
        )
        display_capture.assert_not_called()
        np.testing.assert_array_equal(captured, expected_rgb)

    def test_quartz_capture_excludes_every_window_owned_by_preview_process(self):
        expected_rgb = np.full((3, 4, 3), (91, 52, 18), dtype=np.uint8)
        success, png = cv2.imencode(
            ".png", cv2.cvtColor(expected_rgb, cv2.COLOR_RGB2BGR)
        )
        self.assertTrue(success)

        class FakeData:
            def __bytes__(self):
                return png.tobytes()

        class FakeMutableData:
            @staticmethod
            def data():
                return FakeData()

        windows = (
            {sa.kCGWindowNumber: 11, sa.kCGWindowOwnerPID: 101},
            {
                sa.kCGWindowNumber: 12,
                sa.kCGWindowOwnerPID: 777,
                sa.kCGWindowBounds: {
                    "X": 1000,
                    "Y": 1000,
                    "Width": 100,
                    "Height": 100,
                },
            },
            {
                sa.kCGWindowNumber: 13,
                sa.kCGWindowOwnerPID: 777,
                sa.kCGWindowBounds: {
                    "X": 1200,
                    "Y": 1000,
                    "Width": 100,
                    "Height": 100,
                },
            },
            {
                sa.kCGWindowNumber: 15,
                sa.kCGWindowOwnerPID: 777,
                sa.kCGWindowBounds: {
                    "X": 0,
                    "Y": 0,
                    "Width": 4,
                    "Height": 3,
                },
            },
            {sa.kCGWindowNumber: 14, sa.kCGWindowOwnerPID: 202},
        )
        display_bounds = {
            "X": 0,
            "Y": 0,
            "Width": 4,
            "Height": 3,
        }
        with (
            mock.patch.object(sa, "CGMainDisplayID", return_value=1),
            mock.patch.object(
                sa, "CGDisplayBounds", return_value=display_bounds
            ),
            mock.patch.object(
                sa, "CGWindowListCopyWindowInfo", return_value=windows
            ),
            mock.patch.object(
                sa, "CGWindowListCreateImageFromArray", return_value=object()
            ) as owner_filtered_capture,
            mock.patch.object(sa, "CGWindowListCreateImage") as below_capture,
            mock.patch.object(sa, "CGDisplayCreateImage") as display_capture,
            mock.patch.object(
                sa, "CGImageDestinationCreateWithData", return_value=object()
            ),
            mock.patch.object(sa, "CGImageDestinationAddImage"),
            mock.patch.object(sa, "CGImageDestinationFinalize", return_value=True),
            mock.patch.object(sa, "NSMutableData", FakeMutableData),
        ):
            captured = sa.quartz_primary_screen_rgb(
                excluded_owner_pids=(777,),
                unmasked_excluded_window_numbers=(15,),
            )

        owner_filtered_capture.assert_called_once_with(
            display_bounds,
            [11, 14],
            sa.kCGWindowImageBestResolution,
        )
        below_capture.assert_not_called()
        display_capture.assert_not_called()
        np.testing.assert_array_equal(captured, expected_rgb)

    def test_preview_window_changes_do_not_change_agent_capture_window_set(self):
        expected_rgb = np.full((2, 3, 3), 120, dtype=np.uint8)
        success, png = cv2.imencode(
            ".png", cv2.cvtColor(expected_rgb, cv2.COLOR_RGB2BGR)
        )
        self.assertTrue(success)

        class FakeData:
            def __bytes__(self):
                return png.tobytes()

        class FakeMutableData:
            @staticmethod
            def data():
                return FakeData()

        window_lists = (
            (
                {sa.kCGWindowNumber: 21, sa.kCGWindowOwnerPID: 101},
                {
                    sa.kCGWindowNumber: 900,
                    sa.kCGWindowOwnerPID: 777,
                    sa.kCGWindowBounds: {
                        "X": 1000,
                        "Y": 1000,
                        "Width": 100,
                        "Height": 100,
                    },
                },
                {sa.kCGWindowNumber: 22, sa.kCGWindowOwnerPID: 202},
            ),
            (
                {sa.kCGWindowNumber: 21, sa.kCGWindowOwnerPID: 101},
                {
                    sa.kCGWindowNumber: 901,
                    sa.kCGWindowOwnerPID: 777,
                    sa.kCGWindowBounds: {
                        "X": 1000,
                        "Y": 1000,
                        "Width": 100,
                        "Height": 100,
                    },
                },
                {sa.kCGWindowNumber: 22, sa.kCGWindowOwnerPID: 202},
            ),
        )
        display_bounds = {
            "X": 0,
            "Y": 0,
            "Width": 3,
            "Height": 2,
        }
        with (
            mock.patch.object(sa, "CGMainDisplayID", return_value=1),
            mock.patch.object(
                sa, "CGDisplayBounds", return_value=display_bounds
            ),
            mock.patch.object(
                sa,
                "CGWindowListCopyWindowInfo",
                side_effect=(
                    window_lists[0],
                    window_lists[0],
                    window_lists[1],
                    window_lists[1],
                ),
            ),
            mock.patch.object(
                sa, "CGWindowListCreateImageFromArray", return_value=object()
            ) as owner_filtered_capture,
            mock.patch.object(
                sa, "CGImageDestinationCreateWithData", return_value=object()
            ),
            mock.patch.object(sa, "CGImageDestinationAddImage"),
            mock.patch.object(sa, "CGImageDestinationFinalize", return_value=True),
            mock.patch.object(sa, "NSMutableData", FakeMutableData),
        ):
            first = sa.quartz_primary_screen_rgb(
                excluded_owner_pids=(777,)
            )
            second = sa.quartz_primary_screen_rgb(
                excluded_owner_pids=(777,)
            )

        self.assertEqual(
            [call.args[1] for call in owner_filtered_capture.call_args_list],
            [[21, 22], [21, 22]],
        )
        np.testing.assert_array_equal(first, second)

    def test_excluded_preview_region_is_stably_redacted_not_revealed(self):
        original = np.full((80, 100, 3), 210, dtype=np.uint8)
        display_bounds = {
            "X": 0,
            "Y": 0,
            "Width": 100,
            "Height": 80,
        }

        redacted = sa._redact_excluded_window_regions(
            original,
            display_bounds,
            ((30.0, 20.0, 40.0, 30.0),),
        )

        np.testing.assert_array_equal(original[0:10, 0:10], redacted[0:10, 0:10])
        self.assertTrue(
            np.all(redacted[26:44, 38:62] == np.array((20, 24, 31)))
        )
        self.assertFalse(np.array_equal(original, redacted))

    def test_preview_move_during_capture_masks_before_and_after_regions(self):
        expected_rgb = np.full((80, 100, 3), 210, dtype=np.uint8)
        success, png = cv2.imencode(
            ".png", cv2.cvtColor(expected_rgb, cv2.COLOR_RGB2BGR)
        )
        self.assertTrue(success)

        class FakeData:
            def __bytes__(self):
                return png.tobytes()

        class FakeMutableData:
            @staticmethod
            def data():
                return FakeData()

        def window_list(x):
            return (
                {sa.kCGWindowNumber: 21, sa.kCGWindowOwnerPID: 101},
                {
                    sa.kCGWindowNumber: 900,
                    sa.kCGWindowOwnerPID: 777,
                    sa.kCGWindowBounds: {
                        "X": x,
                        "Y": 10,
                        "Width": 20,
                        "Height": 20,
                    },
                },
            )

        recorded = {}
        real_redact = sa._redact_excluded_window_regions

        def capture_redaction(image, display_bounds, window_bounds):
            recorded["bounds"] = tuple(window_bounds)
            return real_redact(image, display_bounds, window_bounds)

        display_bounds = {
            "X": 0,
            "Y": 0,
            "Width": 100,
            "Height": 80,
        }
        with (
            mock.patch.object(sa, "CGMainDisplayID", return_value=1),
            mock.patch.object(
                sa, "CGDisplayBounds", return_value=display_bounds
            ),
            mock.patch.object(
                sa,
                "CGWindowListCopyWindowInfo",
                side_effect=(window_list(10), window_list(50)),
            ),
            mock.patch.object(
                sa, "CGWindowListCreateImageFromArray", return_value=object()
            ),
            mock.patch.object(
                sa, "CGImageDestinationCreateWithData", return_value=object()
            ),
            mock.patch.object(sa, "CGImageDestinationAddImage"),
            mock.patch.object(sa, "CGImageDestinationFinalize", return_value=True),
            mock.patch.object(sa, "NSMutableData", FakeMutableData),
            mock.patch.object(
                sa,
                "_redact_excluded_window_regions",
                side_effect=capture_redaction,
            ),
        ):
            sa.quartz_primary_screen_rgb(excluded_owner_pids=(777,))

        self.assertIn((10.0, 10.0, 20.0, 20.0), recorded["bounds"])
        self.assertIn((50.0, 10.0, 20.0, 20.0), recorded["bounds"])

    def test_preview_exclusion_fails_closed_when_filtered_capture_is_missing(self):
        with (
            mock.patch.object(sa, "CGMainDisplayID", return_value=1),
            mock.patch.object(sa, "CGDisplayBounds", return_value="bounds"),
            mock.patch.object(
                sa,
                "CGWindowListCopyWindowInfo",
                return_value=(
                    {sa.kCGWindowNumber: 21, sa.kCGWindowOwnerPID: 101},
                ),
            ),
            mock.patch.object(sa, "CGWindowListCreateImageFromArray", None),
            mock.patch.object(sa, "CGDisplayCreateImage") as display_capture,
        ):
            with self.assertRaisesRegex(
                sa.ScreenAssistantError,
                "자체 미리보기 제외",
            ):
                sa.quartz_primary_screen_rgb(
                    excluded_owner_pids=(777,)
                )

        display_capture.assert_not_called()

    def test_window_identity_ignores_overlay_window_number(self):
        def window(number, owner):
            return {
                sa.kCGWindowBounds: {
                    "X": 0,
                    "Y": 0,
                    "Width": 200,
                    "Height": 200,
                },
                sa.kCGWindowLayer: 0,
                sa.kCGWindowNumber: number,
                sa.kCGWindowOwnerPID: owner,
            }

        with mock.patch.object(
            sa,
            "CGWindowListCopyWindowInfo",
            return_value=[window(77, 700), window(22, 200)],
        ):
            self.assertEqual(sa.window_identity_at_point((50, 50)), (700, 77))
            self.assertEqual(
                sa.window_identity_at_point(
                    (50, 50), ignored_window_numbers=(77,)
                ),
                (200, 22),
            )

    def test_window_identity_accepts_only_negative_layer_finder_desktop(self):
        def window(number, owner, layer):
            return {
                sa.kCGWindowBounds: {
                    "X": 0,
                    "Y": 0,
                    "Width": 200,
                    "Height": 200,
                },
                sa.kCGWindowLayer: layer,
                sa.kCGWindowNumber: number,
                sa.kCGWindowOwnerPID: owner,
            }

        with (
            mock.patch.object(
                sa,
                "CGWindowListCopyWindowInfo",
                return_value=[window(31, 300, -1), window(44, 400, -10)],
            ),
            mock.patch.object(
                sa,
                "_bundle_identifier_for_pid",
                side_effect=lambda pid: (
                    "com.example.background"
                    if pid == 300
                    else "com.apple.finder"
                ),
            ),
        ):
            self.assertEqual(
                sa.window_identity_at_point((50, 50)),
                (400, 44),
            )

    def test_retina_capture_preserves_logical_coordinate_mapping(self):
        full = np.full((200, 400, 3), 120, dtype=np.uint8)
        capture = sa.PyAutoGuiCircularCapture(
            screenshot_fn=lambda: full,
            size_fn=lambda: (200, 100),
            permission_check=lambda: True,
            clock=lambda: 7.0,
            window_identity_fn=lambda point: (1, 2),
            frontmost_pid_fn=lambda: 1,
        ).capture(3, (100, 50), 25)

        self.assertEqual(capture.image_rgb.shape, (100, 100, 3))
        self.assertEqual(capture.logical_origin, (75.0, 25.0))
        self.assertEqual(capture.pixel_to_screen(50, 50), (100.0, 50.0))
        self.assertEqual(capture.screen_to_pixel(100, 50), (50.0, 50.0))
        self.assertEqual(capture.captured_at, 7.0)

    def test_full_screen_capture_is_rectangular_bounded_and_coordinate_safe(self):
        full = np.zeros((200, 400, 3), dtype=np.uint8)
        full[0, 0] = (17, 31, 47)
        capture = sa.PyAutoGuiCircularCapture(
            screenshot_fn=lambda: full,
            size_fn=lambda: (200, 100),
            permission_check=lambda: True,
            clock=lambda: 8.0,
            window_identity_fn=lambda point: (7, 9),
            frontmost_pid_fn=lambda: 7,
        ).capture_full_screen(4, (20, 10))

        self.assertEqual(capture.scope, sa.CAPTURE_SCOPE_PRIMARY_SCREEN)
        self.assertEqual(capture.logical_origin, (0.0, 0.0))
        self.assertEqual(capture.logical_size, (200.0, 100.0))
        self.assertEqual(capture.pixel_size, (400, 200))
        self.assertEqual(capture.pixel_to_screen(200, 100), (100.0, 50.0))
        self.assertEqual(capture.screen_to_pixel(100, 50), (200.0, 100.0))
        self.assertTrue(capture.contains_pixel(0, 0))
        self.assertTrue(capture.contains_pixel(399, 199))
        self.assertFalse(capture.contains_pixel(400, 199))
        np.testing.assert_array_equal(capture.image_rgb[0, 0], (17, 31, 47))
        self.assertGreater(
            capture.radius,
            np.hypot(200 - capture.anchor[0], 100 - capture.anchor[1]),
        )

    def test_full_screen_capture_requires_anchor_window_to_be_frontmost_app(self):
        provider = sa.PyAutoGuiCircularCapture(
            screenshot_fn=lambda: np.zeros((100, 100, 3), dtype=np.uint8),
            size_fn=lambda: (100, 100),
            permission_check=lambda: True,
            window_identity_fn=lambda point: (22, 7),
            frontmost_pid_fn=lambda: 99,
        )

        with self.assertRaisesRegex(sa.ScreenAssistantError, "전면 앱 불일치"):
            provider.capture_full_screen(1, (50, 50))

    def test_visible_window_under_cursor_need_not_be_global_frontmost_app(self):
        capture = sa.PyAutoGuiCircularCapture(
            screenshot_fn=lambda: np.full((100, 100, 3), 120, dtype=np.uint8),
            size_fn=lambda: (100, 100),
            permission_check=lambda: True,
            window_identity_fn=lambda point: (22, 7),
            frontmost_pid_fn=lambda: 99,
        ).capture(1, (50, 50), 40)

        self.assertEqual(capture.window_identity, (22, 7))
        self.assertEqual(capture.frontmost_pid, 99)
        self.assertTrue(sa._has_reliable_window_identity(capture))

    def test_edge_capture_keeps_anchor_at_circle_center(self):
        full = np.full((100, 100, 3), 200, dtype=np.uint8)
        capture = sa.PyAutoGuiCircularCapture(
            screenshot_fn=lambda: full,
            size_fn=lambda: (100, 100),
            permission_check=lambda: True,
            window_identity_fn=lambda point: (1, 2),
            frontmost_pid_fn=lambda: 1,
        ).capture(1, (5, 5), 20)

        self.assertEqual(capture.logical_origin, (-15.0, -15.0))
        self.assertEqual(capture.pixel_to_screen(20, 20), (5.0, 5.0))
        self.assertTrue(np.all(capture.image_rgb[20, 20] == 200))

    def test_permission_denial_never_attempts_screenshot(self):
        screenshot = mock.Mock()
        capture = sa.PyAutoGuiCircularCapture(
            screenshot_fn=screenshot,
            size_fn=lambda: (100, 100),
            permission_check=lambda: False,
            window_identity_fn=lambda point: (1, 2),
            frontmost_pid_fn=lambda: 1,
        )
        with self.assertRaises(sa.ScreenAssistantError):
            capture.capture(1, (50, 50), 40)
        screenshot.assert_not_called()

    def test_anchor_outside_primary_screen_is_rejected_before_screenshot(self):
        screenshot = mock.Mock()
        capture = sa.PyAutoGuiCircularCapture(
            screenshot_fn=screenshot,
            size_fn=lambda: (100, 100),
            permission_check=lambda: True,
            window_identity_fn=lambda point: (1, 2),
            frontmost_pid_fn=lambda: 1,
        )

        with self.assertRaises(sa.ScreenAssistantError):
            capture.capture(1, (-1, 50), 40)
        screenshot.assert_not_called()

    def test_inconsistent_screenshot_scale_is_rejected(self):
        capture = sa.PyAutoGuiCircularCapture(
            screenshot_fn=lambda: np.zeros((100, 200, 3), dtype=np.uint8),
            size_fn=lambda: (100, 100),
            permission_check=lambda: True,
            window_identity_fn=lambda point: (1, 2),
            frontmost_pid_fn=lambda: 1,
        )

        with self.assertRaises(sa.ScreenAssistantError):
            capture.capture(1, (50, 50), 40)

    def test_large_roi_is_capped_without_losing_small_far_control(self):
        full = np.full((2400, 2400, 3), 245, dtype=np.uint8)
        cv2.line(full, (1590, 1200), (1610, 1200), (20, 20, 20), 3)
        cv2.line(full, (1600, 1190), (1600, 1210), (20, 20, 20), 3)
        capture = sa.PyAutoGuiCircularCapture(
            screenshot_fn=lambda: full,
            size_fn=lambda: (2400, 2400),
            permission_check=lambda: True,
            window_identity_fn=lambda point: (1, 2),
            frontmost_pid_fn=lambda: 1,
        ).capture(1, (1200, 1200), 1200)

        self.assertEqual(capture.pixel_size, (1600, 1600))
        expected_x = 1600 * 1600 / 2400
        expected_y = 1200 * 1600 / 2400
        candidates = sa.VisualCandidateDetector().detect(capture)
        self.assertTrue(any(
            np.hypot(
                item.center_px[0] - expected_x,
                item.center_px[1] - expected_y,
            ) < 10
            for item in candidates
        ))

    def test_pixel_on_circle_boundary_allowed_and_outside_rejected(self):
        capture = make_capture()
        self.assertTrue(capture.contains_pixel(199, 100))
        self.assertFalse(capture.contains_pixel(199, 0))

    def test_detector_finds_synthetic_plus_button_inside_circle(self):
        image = np.full((240, 240, 3), 245, dtype=np.uint8)
        cv2.circle(image, (165, 120), 22, (30, 30, 30), 2)
        cv2.line(image, (155, 120), (175, 120), (30, 30, 30), 3)
        cv2.line(image, (165, 110), (165, 130), (30, 30, 30), 3)
        capture = make_capture(
            size=(240, 240),
            anchor=(120, 120),
            radius=120,
            logical_size=(240, 240),
            image=sa.circular_mask(image),
        )
        candidates = sa.VisualCandidateDetector().detect(capture)

        self.assertTrue(any(
            np.hypot(item.center_px[0] - 165, item.center_px[1] - 120) < 8
            for item in candidates
        ))
        encoded = sa.annotate_candidates(capture, candidates)
        self.assertTrue(encoded.startswith(b"\x89PNG"))

    def test_full_screen_cursor_candidate_uses_actual_anchor_not_image_center(self):
        capture = make_capture(
            size=(400, 200),
            anchor=(50.0, 30.0),
            radius=100.0,
            logical_size=(400.0, 200.0),
            scope=sa.CAPTURE_SCOPE_PRIMARY_SCREEN,
        )

        cursor = sa.VisualCandidateDetector().detect(capture)[0]

        self.assertEqual(cursor.candidate_id, "C00")
        self.assertEqual(cursor.source, "cursor")
        self.assertAlmostEqual(cursor.center_px[0], 50.0, delta=1.0)
        self.assertAlmostEqual(cursor.center_px[1], 30.0, delta=1.0)
        self.assertTrue(sa._candidate_contains_capture_anchor(cursor, capture))
        screen_center = sa.UiCandidate(
            "C99", (194, 94, 12, 12), (200.0, 100.0), (200.0, 100.0),
            "cursor",
        )
        self.assertFalse(
            sa._candidate_contains_capture_anchor(screen_center, capture)
        )

    def test_candidate_label_does_not_cover_small_control_interior(self):
        image = np.full((120, 120, 3), 245, dtype=np.uint8)
        cv2.line(image, (55, 60), (65, 60), (20, 20, 20), 2)
        cv2.line(image, (60, 55), (60, 65), (20, 20, 20), 2)
        capture = make_capture(
            size=(120, 120),
            anchor=(60, 60),
            radius=60,
            logical_size=(120, 120),
            image=sa.circular_mask(image),
        )
        candidate = sa.UiCandidate(
            candidate_id="C01",
            bbox_px=(50, 50, 20, 20),
            center_px=(60.0, 60.0),
            center_screen=(60.0, 60.0),
        )

        encoded = sa.annotate_candidates(capture, (candidate,))
        decoded_bgr = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)

        np.testing.assert_array_equal(
            decoded_rgb[52:68, 52:68],
            capture.image_rgb[52:68, 52:68],
        )

    def test_dense_center_distractors_do_not_hide_far_target(self):
        image = np.full((640, 640, 3), 245, dtype=np.uint8)
        for y in range(250, 391, 14):
            for x in range(250, 391, 14):
                cv2.rectangle(image, (x, y), (x + 10, y + 10), (25, 25, 25), 2)
        cv2.circle(image, (520, 320), 22, (20, 20, 20), 2)
        cv2.line(image, (510, 320), (530, 320), (20, 20, 20), 3)
        cv2.line(image, (520, 310), (520, 330), (20, 20, 20), 3)
        capture = make_capture(
            size=(640, 640),
            anchor=(320, 320),
            radius=320,
            logical_size=(640, 640),
            image=sa.circular_mask(image),
        )

        candidates = sa.VisualCandidateDetector().detect(capture)

        self.assertLessEqual(len(candidates), 48)
        self.assertTrue(any(
            np.hypot(item.center_px[0] - 520, item.center_px[1] - 320) < 10
            for item in candidates
        ))


class ModelValidationTests(unittest.TestCase):
    def valid_payload(self):
        return {
            "request_id": 1,
            "action": "click",
            "target_id": "C01",
            "confidence": 0.93,
            "message": "파일 첨부",
            "risk": "low",
        }

    def test_valid_plan_is_accepted(self):
        plan = sa.validate_plan_payload(self.valid_payload(), 1, ["C01"])
        self.assertEqual(plan.target_id, "C01")
        self.assertAlmostEqual(plan.confidence, 0.93)

    def test_extra_field_is_rejected(self):
        payload = self.valid_payload()
        payload["x"] = 0.5
        with self.assertRaises(sa.ScreenAssistantError):
            sa.validate_plan_payload(payload, 1, ["C01"])

    def test_float_request_id_is_rejected(self):
        payload = self.valid_payload()
        payload["request_id"] = 1.0
        with self.assertRaises(sa.ScreenAssistantError):
            sa.validate_plan_payload(payload, 1, ["C01"])

    def test_unknown_candidate_is_rejected(self):
        payload = self.valid_payload()
        payload["target_id"] = "C99"
        with self.assertRaises(sa.ScreenAssistantError):
            sa.validate_plan_payload(payload, 1, ["C01"])

    def test_non_click_must_not_smuggle_target(self):
        payload = self.valid_payload()
        payload.update(action="clarify", target_id="C01")
        with self.assertRaises(sa.ScreenAssistantError):
            sa.validate_plan_payload(payload, 1, ["C01"])

    def test_duplicate_keys_and_nan_are_rejected(self):
        with self.assertRaises(sa.ScreenAssistantError):
            sa.strict_json_loads('{"a": 1, "a": 2}')
        with self.assertRaises(sa.ScreenAssistantError):
            sa.strict_json_loads('{"confidence": NaN}')

    def test_only_loopback_ollama_urls_are_allowed(self):
        self.assertEqual(
            sa.validate_loopback_base_url("http://localhost:11434/"),
            "http://localhost:11434",
        )
        self.assertEqual(
            sa.validate_loopback_base_url("http://127.0.0.1:11434"),
            "http://127.0.0.1:11434",
        )
        for url in (
            "https://example.com",
            "http://192.168.0.10:11434",
            "http://localhost:11434/api/chat",
        ):
            with self.subTest(url=url), self.assertRaises(sa.ScreenAssistantError):
                sa.validate_loopback_base_url(url)


class FakeResponse:
    def __init__(self, payload):
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, limit):
        return self.body[:limit]


class BlockingResponse:
    def __init__(self):
        self.started = threading.Event()
        self.closed = threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, limit):
        self.started.set()
        self.closed.wait(timeout=1.0)
        raise OSError("response closed")

    def close(self):
        self.closed.set()


class BlockingConnection:
    def __init__(self):
        self.started = threading.Event()
        self.closed = threading.Event()
        self.sock = None

    def request(self, method, path, body, headers):
        self.started.set()

    def getresponse(self):
        self.closed.wait(timeout=1.0)
        raise OSError("connection closed")

    def close(self):
        self.closed.set()


class FakeOpener:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        response = self.responses.pop(0)
        return response if hasattr(response, "read") else FakeResponse(response)


class OllamaClientTests(unittest.TestCase):
    def test_structured_response_accepts_qwen_json_in_thinking_field(self):
        payload = '{"tool":"scroll"}'
        self.assertEqual(
            sa._ollama_structured_message_text(
                {"content": "", "thinking": payload}
            ),
            payload,
        )
        self.assertEqual(
            sa._ollama_structured_message_text(
                {"content": '{"tool":"hotkey"}', "thinking": payload}
            ),
            '{"tool":"hotkey"}',
        )

    def test_voice_agent_plan_uses_text_only_bounded_tool_schema(self):
        content = {
            "tool": "activate_app",
            "target": "Terminal",
            "direction": "",
            "amount": 0,
            "shortcut": "",
            "confidence": 0.97,
            "message": "터미널",
            "query": "",
            "url": "",
            "browser": "",
            "search_engine": "naver",
        }
        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            {"message": {"content": json.dumps(content)}},
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
        )

        decision = client.plan_voice_agent("터미널을 화면 앞으로 가져와")

        self.assertEqual(decision.tool, sa.VoiceAgentTool.ACTIVATE_APP)
        self.assertEqual(decision.target, "Terminal")
        payload = json.loads(opener.requests[1][0].data.decode("utf-8"))
        self.assertIs(payload["think"], False)
        self.assertEqual(payload["format"]["additionalProperties"], False)
        self.assertIn("web_search", payload["format"]["properties"]["tool"]["enum"])
        self.assertIn("open_url", payload["format"]["properties"]["tool"]["enum"])
        self.assertIn("query", payload["format"]["required"])
        self.assertIn("url", payload["format"]["required"])
        self.assertIn("browser", payload["format"]["required"])
        self.assertIn("search_engine", payload["format"]["required"])
        self.assertEqual(
            payload["format"]["properties"]["search_engine"]["enum"],
            ["", *providers.SEARCH_PROVIDER_IDS],
        )
        self.assertNotIn("images", payload["messages"][1])
        self.assertIn("Never output coordinates", payload["messages"][0]["content"])
        self.assertIn("bing", payload["messages"][0]["content"])
        self.assertIn("coccoc", payload["messages"][0]["content"])
        self.assertIn("never part of query", payload["messages"][0]["content"])

    def test_voice_agent_plan_can_select_web_search(self):
        content = {
            "tool": "web_search",
            "target": "",
            "direction": "",
            "amount": 0,
            "shortcut": "",
            "confidence": 0.98,
            "message": "검색",
            "query": "선글라스",
            "url": "",
            "browser": "chrome",
        }
        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            {"message": {"content": json.dumps(content)}},
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
        )

        decision = client.plan_voice_agent(
            "크롬으로 인터넷에서 선글라스를 찾아봐"
        )

        self.assertEqual(decision.tool, sa.VoiceAgentTool.WEB_SEARCH)
        self.assertEqual(decision.query, "선글라스")
        self.assertEqual(decision.browser, "chrome")

    def test_model_search_engine_is_bound_from_command_not_model(self):
        def planned(command, model_query, model_engine=None):
            content = {
                "tool": "web_search",
                "target": "",
                "direction": "",
                "amount": 0,
                "shortcut": "",
                "confidence": 0.98,
                "message": "검색",
                "query": model_query,
                "url": "",
                "browser": "default",
            }
            # Omission intentionally exercises deployed 10-key responses.
            if model_engine is not None:
                content["search_engine"] = model_engine
            opener = FakeOpener(
                {"capabilities": ["completion", "vision"]},
                {"message": {"content": json.dumps(content)}},
            )
            client = sa.OllamaVisionClient(
                "http://127.0.0.1:11434",
                "vision-model",
                opener=opener,
            )
            return client.plan_voice_agent(command)

        cases = (
            (
                "네이버에서 선글라스 검색해줘",
                "네이버에서 선글라스",
                None,
                "naver",
                "선글라스",
            ),
            (
                "다음에서 맛집 검색해줘",
                "다음 맛집",
                "google",
                "daum",
                "맛집",
            ),
            (
                "덕덕고로 개인정보 보호 검색해줘",
                "덕덕고 개인정보 보호",
                "naver",
                "duckduckgo",
                "개인정보 보호",
            ),
            (
                "search Naver for sunglasses",
                "Naver sunglasses",
                "duckduckgo",
                "naver",
                "sunglasses",
            ),
            (
                "빙에서 인공지능 검색해줘",
                "빙에서 인공지능",
                "google",
                "bing",
                "인공지능",
            ),
            (
                "소고우에서 중국 뉴스 검색해줘",
                "소고우 중국 뉴스",
                "naver",
                "sogou",
                "중국 뉴스",
            ),
        )
        for command, model_query, model_engine, engine, query in cases:
            with self.subTest(command=command):
                decision = planned(command, model_query, model_engine)
                self.assertEqual(decision.tool, sa.VoiceAgentTool.WEB_SEARCH)
                self.assertEqual(decision.search_engine, engine)
                self.assertEqual(decision.query, query)

    def test_query_word_daum_is_not_bound_as_search_engine(self):
        def planned(command, query):
            content = {
                "tool": "web_search",
                "target": "",
                "direction": "",
                "amount": 0,
                "shortcut": "",
                "confidence": 0.98,
                "message": "검색",
                "query": query,
                "url": "",
                "browser": "default",
                # The model is not authority to select a provider.
                "search_engine": "daum",
            }
            opener = FakeOpener(
                {"capabilities": ["completion", "vision"]},
                {"message": {"content": json.dumps(content)}},
            )
            return sa.OllamaVisionClient(
                "http://127.0.0.1:11434",
                "vision-model",
                opener=opener,
            ).plan_voice_agent(command)

        cases = (
            ("웹에서 다음 영화 검색해줘", "다음 영화"),
            ("다음에 갈 여행지를 웹에서 검색해줘", "다음에 갈 여행지"),
        )
        for command, query in cases:
            with self.subTest(command=command):
                self.assertEqual(
                    sa._search_engine_choice_bound_to_command(command),
                    "",
                )
                decision = planned(command, query)
                self.assertEqual(decision.tool, sa.VoiceAgentTool.WEB_SEARCH)
                self.assertEqual(decision.search_engine, "")
                self.assertEqual(decision.query, query)

        self.assertEqual(
            sa._search_engine_choice_bound_to_command(
                "다음에서 선글라스 검색해줘"
            ),
            "daum",
        )

        conflicting = planned(
            "네이버에서 다음에서 선글라스 검색해줘",
            "선글라스",
        )
        self.assertEqual(conflicting.tool, sa.VoiceAgentTool.SCREEN_ACTIVATE)
        self.assertEqual(conflicting.confidence, 0.0)

    def test_contextual_engine_prefix_is_removed_or_rejected(self):
        def planned(model_query):
            content = {
                "tool": "web_search",
                "target": "",
                "direction": "",
                "amount": 0,
                "shortcut": "",
                "confidence": 0.98,
                "message": "검색",
                "query": model_query,
                "url": "",
                "browser": "default",
                "search_engine": "naver",
            }
            opener = FakeOpener(
                {"capabilities": ["completion", "vision"]},
                {"message": {"content": json.dumps(content)}},
            )
            return sa.OllamaVisionClient(
                "http://127.0.0.1:11434",
                "vision-model",
                opener=opener,
            ).plan_voice_agent(
                "네이버를 사용해서 요즘 선글라스 유행이 뭔지 알아봐줘"
            )

        cleaned = planned("네이버에서 요즘 선글라스 유행")
        self.assertEqual(cleaned.tool, sa.VoiceAgentTool.WEB_SEARCH)
        self.assertEqual(cleaned.search_engine, "naver")
        self.assertEqual(cleaned.query, "요즘 선글라스 유행")

        unbound = planned("네이버 요즘 선글라스 유행")
        self.assertEqual(unbound.tool, sa.VoiceAgentTool.SCREEN_ACTIVATE)
        self.assertEqual(unbound.confidence, 0.0)

    def test_model_browser_choice_is_bound_to_the_command(self):
        def planned_browser(command, model_browser):
            content = {
                "tool": "web_search",
                "target": "",
                "direction": "",
                "amount": 0,
                "shortcut": "",
                "confidence": 0.98,
                "message": "",
                "query": "선글라스",
                "url": "",
                "browser": model_browser,
            }
            opener = FakeOpener(
                {"capabilities": ["completion", "vision"]},
                {"message": {"content": json.dumps(content)}},
            )
            client = sa.OllamaVisionClient(
                "http://127.0.0.1:11434",
                "vision-model",
                opener=opener,
            )
            return client.plan_voice_agent(command)

        default_decision = planned_browser(
            "브라우저에서 인기 있는 선글라스를 알아봐줘",
            "chrome",
        )
        self.assertEqual(default_decision.tool, sa.VoiceAgentTool.WEB_SEARCH)
        self.assertEqual(default_decision.browser, "default")

        safari_decision = planned_browser(
            "사파리로 인기 있는 선글라스를 알아봐줘",
            "chrome",
        )
        self.assertEqual(safari_decision.tool, sa.VoiceAgentTool.WEB_SEARCH)
        self.assertEqual(safari_decision.browser, "safari")

        ambiguous = planned_browser(
            "브라우저는 크롬 아니면 사파리 중 하나로 선글라스를 알아봐줘",
            "chrome",
        )
        self.assertEqual(ambiguous.tool, sa.VoiceAgentTool.SCREEN_ACTIVATE)
        self.assertEqual(ambiguous.confidence, 0.0)

    def test_model_web_search_requires_explicit_web_search_intent(self):
        content = {
            "tool": "web_search",
            "target": "",
            "direction": "",
            "amount": 0,
            "shortcut": "",
            "confidence": 0.98,
            "message": "검색",
            "query": "보고서",
            "url": "",
            "browser": "default",
        }
        for command in (
            "보고서 열어줘",
            "검색 버튼 눌러줘",
            "search for the Save button",
        ):
            with self.subTest(command=command):
                opener = FakeOpener(
                    {"capabilities": ["completion", "vision"]},
                    {"message": {"content": json.dumps(content)}},
                )
                client = sa.OllamaVisionClient(
                    "http://127.0.0.1:11434",
                    "vision-model",
                    opener=opener,
                )

                decision = client.plan_voice_agent(command)

                self.assertEqual(
                    decision.tool,
                    sa.VoiceAgentTool.SCREEN_ACTIVATE,
                )
                self.assertEqual(decision.confidence, 0.0)

        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            {"message": {"content": json.dumps(content)}},
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
        )
        decision = client.plan_voice_agent(
            "웹에서 보고서 작성법을 알아봐"
        )
        self.assertEqual(decision.tool, sa.VoiceAgentTool.WEB_SEARCH)
        self.assertEqual(decision.query, "보고서")

    def test_model_open_url_requires_one_identical_explicit_http_url(self):
        def model_decision(
            command,
            model_url,
        ):
            content = {
                "tool": "open_url",
                "target": "",
                "direction": "",
                "amount": 0,
                "shortcut": "",
                "confidence": 0.99,
                "message": "열기",
                "query": "",
                "url": model_url,
                "browser": "default",
            }
            opener = FakeOpener(
                {"capabilities": ["completion", "vision"]},
                {"message": {"content": json.dumps(content)}},
            )
            client = sa.OllamaVisionClient(
                "http://127.0.0.1:11434",
                "vision-model",
                opener=opener,
            )
            return client.plan_voice_agent(command)

        exact = model_decision(
            "이 주소를 브라우저로 열어 볼래 https://example.com/docs",
            "https://example.com/docs",
        )
        self.assertEqual(exact.tool, sa.VoiceAgentTool.OPEN_URL)
        self.assertEqual(exact.url, "https://example.com/docs")

        for command, model_url in (
            (
                "이 주소를 브라우저로 열어 볼래 https://example.com/docs",
                "https://example.com/other",
            ),
            ("example.com 열어줘", "https://example.com"),
            (
                "둘 중 하나 열어줘 https://one.example https://two.example",
                "https://one.example",
            ),
        ):
            with self.subTest(command=command, model_url=model_url):
                decision = model_decision(command, model_url)
                self.assertEqual(
                    decision.tool,
                    sa.VoiceAgentTool.SCREEN_ACTIVATE,
                )
                self.assertEqual(decision.confidence, 0.0)

    def test_model_message_over_schema_limit_falls_back_to_screen(self):
        content = {
            "tool": "screen_activate",
            "target": "",
            "direction": "",
            "amount": 0,
            "shortcut": "",
            "confidence": 0.99,
            "message": "x" * 161,
            "query": "",
            "url": "",
            "browser": "",
        }
        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            {"message": {"content": json.dumps(content)}},
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
        )

        decision = client.plan_voice_agent("보고서 열어줘")

        self.assertEqual(decision.tool, sa.VoiceAgentTool.SCREEN_ACTIVATE)
        self.assertEqual(decision.confidence, 0.0)
        self.assertEqual(decision.message, "화면 대상 재탐색")

    def test_voice_agent_clears_only_irrelevant_model_fields(self):
        content = {
            "tool": "hotkey",
            "target": "YouTube",
            "direction": "down",
            "amount": 2,
            "shortcut": "play_pause",
            "confidence": 0.94,
            "message": "재생",
            "query": "",
            "url": "",
            "browser": "",
            "search_engine": "naver",
        }
        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            {"message": {"content": json.dumps(content)}},
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
        )

        decision = client.plan_voice_agent("유튜브 재생해줘")

        self.assertEqual(decision.tool, sa.VoiceAgentTool.HOTKEY)
        self.assertEqual(decision.shortcut, "play_pause")
        self.assertEqual(decision.target, "")
        self.assertEqual(decision.direction, "")
        self.assertEqual(decision.amount, 0)
        self.assertEqual(decision.search_engine, "")

    def test_invalid_model_tool_falls_back_to_deterministic_or_screen(self):
        invalid_hotkey = {
            "tool": "hotkey",
            "target": "",
            "direction": "",
            "amount": 0,
            "shortcut": "",
            "confidence": 1.0,
            "message": "Play YouTube",
        }
        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            {"message": {"content": json.dumps(invalid_hotkey)}},
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
        )

        decision = client.plan_voice_agent("유튜브 재생해줘")

        self.assertEqual(decision.tool, sa.VoiceAgentTool.HOTKEY)
        self.assertEqual(decision.shortcut, "play_pause")

    def test_warmup_repeats_after_keepalive_ttl_and_chat_refreshes_it(self):
        now = [100.0]
        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            {"done": True},
            {"done": True},
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
            clock=lambda: now[0],
            warm_ttl=540.0,
        )

        self.assertTrue(client.warm_up())
        self.assertFalse(client.warm_up())
        now[0] += 541.0
        self.assertTrue(client.warm_up())

        self.assertEqual(len(opener.requests), 3)
        first_warm = json.loads(opener.requests[1][0].data.decode("utf-8"))
        second_warm = json.loads(opener.requests[2][0].data.decode("utf-8"))
        self.assertEqual(first_warm["keep_alive"], "10m")
        self.assertEqual(second_warm["keep_alive"], "10m")
        self.assertEqual(first_warm["options"]["num_ctx"], 8192)
        self.assertEqual(second_warm["options"]["num_ctx"], 8192)

    def test_client_checks_vision_and_sends_schema_image_request(self):
        content = {
            "request_id": 1,
            "action": "click",
            "target_id": "C01",
            "confidence": 0.95,
            "message": "첨부",
            "risk": "low",
        }
        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            {"message": {"content": json.dumps(content)}},
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
        )
        self.assertFalse(client.relaxed_policy)
        request = sa.ScreenAssistantRequest(1, "파일 첨부해줘", (100, 100), 1.0)
        observation = make_observation()
        plan = client.plan(request, observation)

        self.assertEqual(plan.target_id, "C01")
        self.assertEqual(len(opener.requests), 2)
        chat_request = opener.requests[1][0]
        payload = json.loads(chat_request.data.decode("utf-8"))
        self.assertFalse(payload["stream"])
        self.assertIs(payload["think"], False)
        self.assertEqual(payload["keep_alive"], "10m")
        self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertEqual(payload["options"]["num_predict"], 640)
        self.assertIsInstance(payload["format"], dict)
        system_prompt = payload["messages"][0]["content"]
        self.assertIn("revalidated double click", system_prompt)
        self.assertIn("filename data", system_prompt)
        self.assertNotIn("only one left click", system_prompt)
        images = payload["messages"][1]["images"]
        self.assertEqual(len(images), 2)
        self.assertNotIn("data:image", images[0])
        clean_bgr = cv2.imdecode(
            np.frombuffer(base64.b64decode(images[0]), np.uint8),
            cv2.IMREAD_COLOR,
        )
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(clean_rgb, observation.capture.image_rgb)

    def test_client_prompt_describes_full_primary_screen_scope(self):
        content = {
            "request_id": 1,
            "action": "noop",
            "target_id": "",
            "confidence": 0.0,
            "message": "없음",
            "risk": "low",
        }
        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            {"message": {"content": json.dumps(content)}},
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
        )
        capture = make_capture(
            radius=300.0,
            scope=sa.CAPTURE_SCOPE_PRIMARY_SCREEN,
        )

        client.plan(
            sa.ScreenAssistantRequest(1, "저장 찾아줘", (100, 100), 1.0),
            make_observation(capture=capture),
        )

        payload = json.loads(opener.requests[1][0].data.decode("utf-8"))
        system_prompt = payload["messages"][0]["content"]
        self.assertIn("full macOS primary-screen image", system_prompt)
        self.assertIn("rectangular screen", system_prompt)
        self.assertNotIn("clean circular cursor ROI", system_prompt)

    def test_relaxed_client_prompt_allows_one_visible_action_only(self):
        content = {
            "request_id": 1,
            "action": "click",
            "target_id": "C01",
            "confidence": 0.95,
            "message": "닫기",
            "risk": "high",
        }
        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            {"message": {"content": json.dumps(content)}},
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
            relaxed_policy=True,
        )
        client.plan(
            sa.ScreenAssistantRequest(1, "현재 창 닫기 눌러줘", (100, 100), 1.0),
            make_observation(),
        )

        payload = json.loads(opener.requests[1][0].data.decode("utf-8"))
        system_prompt = payload["messages"][0]["content"]
        self.assertIn("single explicitly requested visible UI activation", system_prompt)
        self.assertIn("exactly one overlaid candidate ID", system_prompt)
        self.assertIn("Never invent coordinates", system_prompt)
        self.assertIn("shell commands", system_prompt)
        self.assertIn("multiple targets", system_prompt)
        self.assertNotIn("must return clarify with no target", system_prompt)

    def test_non_vision_model_is_rejected_before_chat(self):
        opener = FakeOpener({"capabilities": ["completion"]})
        client = sa.OllamaVisionClient(
            "http://localhost:11434", "text-only", opener=opener
        )
        request = sa.ScreenAssistantRequest(1, "버튼 눌러", (100, 100), 1.0)
        with self.assertRaises(sa.ScreenAssistantError):
            client.plan(request, make_observation())
        self.assertEqual(len(opener.requests), 1)

    def test_cancel_closes_an_active_ollama_response(self):
        blocking = BlockingResponse()
        opener = FakeOpener(
            {"capabilities": ["completion", "vision"]},
            blocking,
        )
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            opener=opener,
        )
        errors = []

        def run_plan():
            try:
                client.plan(
                    sa.ScreenAssistantRequest(
                        1, "파일 첨부해줘", (100, 100), 1.0
                    ),
                    make_observation(),
                )
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=run_plan)
        thread.start()
        self.assertTrue(blocking.started.wait(timeout=1.0))
        client.cancel()
        thread.join(timeout=1.0)

        self.assertFalse(thread.is_alive())
        self.assertTrue(blocking.closed.is_set())
        self.assertIsInstance(errors[0], sa.ScreenAssistantError)

    def test_cancel_closes_connection_while_headers_are_pending(self):
        blocking = BlockingConnection()
        client = sa.OllamaVisionClient(
            "http://127.0.0.1:11434",
            "vision-model",
            connection_factory=lambda timeout: blocking,
        )
        errors = []

        def run_plan():
            try:
                client.plan(
                    sa.ScreenAssistantRequest(
                        1, "파일 첨부해줘", (100, 100), 1.0
                    ),
                    make_observation(),
                )
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=run_plan)
        thread.start()
        self.assertTrue(blocking.started.wait(timeout=1.0))
        client.cancel()
        thread.join(timeout=1.0)

        self.assertFalse(thread.is_alive())
        self.assertTrue(blocking.closed.is_set())
        self.assertIsInstance(errors[0], sa.ScreenAssistantError)
        self.assertIn("취소", str(errors[0]))


class FakeCapture:
    def __init__(self):
        self.calls = []

    def capture(self, request_id, anchor, radius):
        self.calls.append((request_id, anchor, radius))
        return make_capture(
            request_id=request_id,
            anchor=anchor,
            radius=radius,
            origin=(anchor[0] - radius, anchor[1] - radius),
            logical_size=(radius * 2, radius * 2),
            captured_at=time.monotonic(),
        )


class FakeDetector:
    def detect(self, capture):
        return (make_candidate(capture),)


class FakeAccessibilityIdentity:
    def __init__(self, element_key):
        self.element_key = element_key

    def same_element(self, other):
        return (
            isinstance(other, FakeAccessibilityIdentity)
            and self.element_key == other.element_key
        )


class FakeActionIdentity(FakeAccessibilityIdentity):
    def __init__(self, element_key, error=0):
        super().__init__(element_key)
        self.error = error
        self.performed = []

    def perform_action(self, action):
        self.performed.append(action)
        return self.error


class FakePlanner:
    def __init__(self, plan=None, error=None, wait_event=None, started=None):
        self.value = plan
        self.error = error
        self.wait_event = wait_event
        self.started = started

    def plan(self, request, observation):
        if self.started is not None:
            self.started.set()
        if self.wait_event is not None:
            self.wait_event.wait(timeout=1.0)
        if self.error is not None:
            raise self.error
        return self.value or make_plan(request_id=request.request_id)


def poll_worker(worker, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = worker.poll()
        if result is not None:
            return result
        time.sleep(0.005)
    raise AssertionError("screen assistant worker did not finish")


class AccessibilityFirstTests(unittest.TestCase):
    @staticmethod
    def structured_candidate(capture, *, actions=("AXPress",), identity=None):
        identity = identity or FakeActionIdentity("attach")
        node = sa.AccessibilityNodeSemantics(
            ("AXButton",),
            ("Attach files",),
            (("AXEnabled", True),),
            identity_token=501,
            element_identity=identity,
            actions=actions,
        )
        semantics = sa.AccessibilitySemantics(
            "ok", ("AXButton",), ("Attach files",), 10, (node,)
        )
        return sa.UiCandidate(
            "A00",
            (80, 80, 40, 40),
            (100.0, 100.0),
            (100.0, 100.0),
            "accessibility",
            ("AXButton",),
            ("Attach files",),
            actions,
            semantics,
        )

    def test_manifest_exposes_ax_labels_roles_actions_and_distance(self):
        capture = make_capture()
        candidate = self.structured_candidate(capture)
        manifest = sa.OllamaVisionClient._candidate_manifest(
            sa.ScreenObservation(capture, (candidate,), b"png")
        )

        self.assertEqual(manifest[0]["labels"], ["Attach files"])
        self.assertEqual(manifest[0]["roles"], ["AXButton"])
        self.assertEqual(manifest[0]["supported_actions"], ["AXPress"])
        self.assertEqual(manifest[0]["distance_from_cursor"], 0.0)

    def test_local_ax_fast_path_does_not_borrow_generic_action_words(self):
        capture = make_capture()
        base = self.structured_candidate(capture)
        open_node = sa.replace(
            base.semantics.nodes[0],
            labels=("Open",),
            element_identity=FakeActionIdentity("open"),
        )
        open_candidate = sa.replace(
            base,
            labels=("Open",),
            semantics=sa.AccessibilitySemantics(
                "ok", ("AXButton",), ("Open",), 10, (open_node,)
            ),
        )
        attach_node = sa.replace(
            base.semantics.nodes[0],
            labels=("Attach",),
            element_identity=FakeActionIdentity("attach"),
        )
        attach_candidate = sa.replace(
            base,
            labels=("Attach",),
            semantics=sa.AccessibilitySemantics(
                "ok", ("AXButton",), ("Attach",), 10, (attach_node,)
            ),
        )
        cases = (
            ("인트로투 DS 폴더 열어줘", open_candidate),
            ("Delete attachment button", attach_candidate),
        )
        for command, candidate in cases:
            with self.subTest(command=command):
                request = sa.ScreenAssistantRequest(
                    1, command, capture.anchor, capture.captured_at
                )
                observation = sa.ScreenObservation(
                    capture, (candidate,), b"png"
                )
                self.assertIsNone(
                    sa.local_accessibility_plan(request, observation)
                )

    def test_hybrid_detector_always_reserves_cursor_candidate(self):
        capture = make_capture()
        structured = self.structured_candidate(capture)
        cursor = sa.UiCandidate(
            "ignored", (94, 94, 12, 12), (100.0, 100.0),
            (100.0, 100.0), "cursor",
        )
        accessibility = mock.Mock()
        accessibility.detect.return_value = (structured,)
        visual = mock.Mock()
        visual.detect.return_value = (cursor,)
        detector = sa.HybridCandidateDetector(
            accessibility=accessibility,
            visual=visual,
            max_candidates=1,
        )

        detected = detector.detect(capture)

        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0].candidate_id, "C00")
        self.assertEqual(detected[0].source, "cursor")

    def test_accessibility_activation_and_filesystem_double_click_selection(self):
        capture = make_capture()
        button = self.structured_candidate(capture)
        self.assertEqual(
            sa.activation_for_candidate("파일 첨부 버튼 눌러줘", button),
            ("accessibility", "AXPress"),
        )
        folder = sa.UiCandidate(
            "A01", (80, 80, 40, 40), (100.0, 100.0), (100.0, 100.0),
            "accessibility", ("AXCell",), ("Intro to DS",), (),
            button.semantics,
        )
        self.assertEqual(
            sa.activation_for_candidate("인트로투 DS 폴더 열어줘", folder),
            ("double_click", ""),
        )
        selectable_file = sa.replace(folder, actions=("AXShowMenu", "AXPress"))
        self.assertEqual(
            sa.activation_for_candidate(
                "인트로투 DS 폴더 선택해줘", selectable_file
            ),
            ("click", ""),
        )
        confirm_folder = sa.replace(folder, actions=("AXConfirm",))
        self.assertEqual(
            sa.activation_for_candidate("인트로투 DS 폴더 열어줘", confirm_folder),
            ("accessibility", "AXConfirm"),
        )

    def test_enumerated_target_matches_when_hit_test_adds_child(self):
        target_identity = FakeAccessibilityIdentity("target")
        target = sa.AccessibilityNodeSemantics(
            ("AXButton",), ("Attach files",), (("AXEnabled", True),),
            identity_token=7, element_identity=target_identity,
            actions=("AXPress",),
        )
        child = sa.AccessibilityNodeSemantics(
            ("AXStaticText",), ("Attach files",), (), identity_token=8,
            element_identity=FakeAccessibilityIdentity("child"),
        )
        fresh_target = sa.replace(
            target,
            element_identity=FakeAccessibilityIdentity("target"),
        )
        original = sa.AccessibilitySemantics(
            "ok", owner_pid=10, nodes=(target,)
        )
        fresh = sa.AccessibilitySemantics(
            "ok", owner_pid=10, nodes=(child, fresh_target)
        )

        self.assertTrue(sa._same_accessibility_target(original, fresh))

    def test_ax_press_parent_wins_over_static_child_show_menu(self):
        child = sa.AccessibilityNodeSemantics(
            ("AXStaticText",),
            ("Attach files",),
            identity_token=61,
            element_identity=FakeAccessibilityIdentity("label"),
            actions=("AXShowMenu",),
        )
        parent = sa.AccessibilityNodeSemantics(
            ("AXButton",),
            ("Attach files",),
            (("AXEnabled", True),),
            identity_token=62,
            element_identity=FakeAccessibilityIdentity("button"),
            actions=("AXPress",),
        )
        semantics = sa.AccessibilitySemantics(
            "ok", ("AXStaticText", "AXButton"), ("Attach files",), 10,
            (child, parent),
        )

        retargeted = sa.actionable_accessibility_semantics(
            semantics,
            "파일 첨부 버튼 눌러줘",
        )
        candidate = sa.UiCandidate(
            "V00", (80, 80, 40, 40), (100.0, 100.0), (100.0, 100.0),
            "vision", retargeted.nodes[0].roles, retargeted.nodes[0].labels,
            retargeted.nodes[0].actions, retargeted,
        )

        self.assertEqual(retargeted.nodes[0].roles, ("AXButton",))
        self.assertEqual(
            sa.activation_for_candidate("파일 첨부 버튼 눌러줘", candidate),
            ("accessibility", "AXPress"),
        )

    def test_file_selection_keeps_row_chain_instead_of_menu_ancestor(self):
        label = sa.AccessibilityNodeSemantics(
            ("AXStaticText",), ("report.pdf",), identity_token=71,
            element_identity=FakeAccessibilityIdentity("label"),
        )
        row = sa.AccessibilityNodeSemantics(
            ("AXRow",), ("report.pdf",), identity_token=72,
            element_identity=FakeAccessibilityIdentity("row"),
        )
        outline = sa.AccessibilityNodeSemantics(
            ("AXOutline",), ("Files",), identity_token=73,
            element_identity=FakeAccessibilityIdentity("outline"),
            actions=("AXShowMenu",),
        )
        semantics = sa.AccessibilitySemantics(
            "ok", ("AXStaticText", "AXRow", "AXOutline"),
            ("report.pdf", "Files"), 10, (label, row, outline),
            "com.apple.finder",
        )

        retargeted = sa.actionable_accessibility_semantics(
            semantics,
            "report.pdf 파일 선택해줘",
        )

        self.assertIs(retargeted, semantics)
        self.assertTrue(sa._semantics_has_file_item_target(retargeted))
        open_target = sa.actionable_accessibility_semantics(
            semantics,
            "report.pdf 파일 열어줘",
        )
        open_candidate = sa.UiCandidate(
            "A00", (80, 80, 40, 40), (100.0, 100.0), (100.0, 100.0),
            "accessibility", row.roles, row.labels, row.actions, open_target,
        )
        self.assertIs(open_target, semantics)
        self.assertEqual(
            sa.activation_for_candidate("report.pdf 파일 열어줘", open_candidate),
            ("double_click", ""),
        )

    def test_perform_accessibility_result_uses_retained_object(self):
        capture = make_capture()
        identity = FakeActionIdentity("attach")
        candidate = self.structured_candidate(capture, identity=identity)
        result = sa.ScreenAssistantResult(
            1, "ready", "첨부", 10.1,
            sa.ScreenObservation(capture, (candidate,), b"png"),
            make_plan(target_id="A00"), candidate,
            "파일 첨부 버튼 눌러줘", candidate.semantics,
            "accessibility", "AXPress",
        )

        decision = sa.perform_accessibility_result(result)

        self.assertTrue(decision.allowed)
        self.assertEqual(identity.performed, ["AXPress"])

    def test_worker_uses_local_ax_plan_without_warming_or_point_lookup(self):
        order = []
        capture_provider = FakeCapture()
        original_capture = capture_provider.capture

        def capture(*args):
            order.append("capture")
            return original_capture(*args)

        capture_provider.capture = capture
        candidate_holder = {}

        class Detector:
            def detect(self, captured):
                candidate_holder["candidate"] = (
                    AccessibilityFirstTests.structured_candidate(captured)
                )
                return (candidate_holder["candidate"],)

        class Planner(FakePlanner):
            def warm_up(self):
                order.append("warm")
                return True

            def plan(self, request, observation):
                raise AssertionError("VLM should not run for exact AX match")

        semantics_lookup = mock.Mock(side_effect=AssertionError("point lookup used"))
        worker = sa.ScreenAssistantWorker(
            Planner(), capture=capture_provider, detector=Detector(),
            semantics_lookup=semantics_lookup, relaxed_policy=True,
        )
        try:
            worker.submit("파일 첨부 버튼 눌러줘", (100, 100))
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(order, ["capture"])
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.activation, "accessibility")
        semantics_lookup.assert_not_called()

    def test_cold_vlm_reobserves_after_warmup(self):
        order = []

        class Capture(FakeCapture):
            def capture(self, request_id, anchor, radius):
                order.append("capture")
                return super().capture(request_id, anchor, radius)

        class Planner(FakePlanner):
            def warm_up(self):
                order.append("warm")
                return True

            def plan(self, request, observation):
                order.append("plan")
                return make_plan(request_id=request.request_id)

        semantics = sa.AccessibilitySemantics(
            "ok", ("AXButton",), ("Attach files",), 10,
            (sa.AccessibilityNodeSemantics(
                ("AXButton",), ("Attach files",), identity_token=31,
                element_identity=FakeAccessibilityIdentity("attach"),
            ),),
        )
        worker = sa.ScreenAssistantWorker(
            Planner(), capture=Capture(), detector=FakeDetector(),
            semantics_lookup=lambda point: semantics,
        )
        try:
            worker.submit("파일 첨부 버튼 눌러줘", (100, 100))
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(order, ["capture", "warm", "capture", "plan"])
        self.assertEqual(result.status, "ready")

    def test_expected_voice_start_window_is_bound_across_observation(self):
        worker = sa.ScreenAssistantWorker(
            FakePlanner(), capture=FakeCapture(), detector=FakeDetector(),
            relaxed_policy=True,
        )
        try:
            submitted = worker.submit(
                "파일 첨부 버튼 눌러줘",
                (100, 100),
                expected_window_identity=(10, 999),
            )
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertTrue(submitted.accepted)
        self.assertEqual(result.status, "error")
        self.assertIn("음성 시작 후 대상 창 변경", result.message)

    def test_deictic_file_rejects_broad_accessibility_container(self):
        capture = make_capture()
        node = sa.AccessibilityNodeSemantics(
            ("AXOutline",),
            ("Files",),
            (("AXEnabled", True),),
            identity_token=811,
            element_identity=FakeAccessibilityIdentity("outline"),
            actions=("AXOpen",),
        )
        semantics = sa.AccessibilitySemantics(
            "ok", ("AXOutline",), ("Files",), 10, (node,),
            "com.apple.finder",
        )
        candidate = sa.UiCandidate(
            "A00", (0, 0, 200, 200), (100.0, 100.0), (100.0, 100.0),
            "accessibility", ("AXOutline",), ("Files",), ("AXOpen",),
            semantics,
        )

        class Detector:
            def detect(self, captured):
                return (candidate,)

        worker = sa.ScreenAssistantWorker(
            FakePlanner(make_plan(target_id="A00")),
            capture=FakeCapture(),
            detector=Detector(),
            relaxed_policy=True,
        )
        try:
            worker.submit("이 파일 열어줘", (100, 100))
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(result.status, "rejected")
        self.assertIn("커서 바로 아래 파일", result.message)

    def test_deictic_ax_image_is_file_only_in_finder_or_file_list(self):
        class CursorDetector:
            def detect(self, captured):
                return (
                    sa.UiCandidate(
                        "C00", (94, 94, 12, 12), (100.0, 100.0),
                        (100.0, 100.0), "cursor",
                    ),
                )

        def image_semantics(bundle_id):
            node = sa.AccessibilityNodeSemantics(
                ("AXImage",),
                ("Account banner",),
                (("AXEnabled", True),),
                identity_token=821,
                element_identity=FakeAccessibilityIdentity("image"),
            )
            nodes = (node,)
            roles = ("AXImage",)
            if bundle_id == "com.apple.finder":
                scroll = sa.AccessibilityNodeSemantics(
                    ("AXScrollArea",),
                    ("Desktop",),
                    identity_token=822,
                    element_identity=FakeAccessibilityIdentity("desktop"),
                )
                nodes = (node, scroll)
                roles = ("AXImage", "AXScrollArea")
            return sa.AccessibilitySemantics(
                "ok", roles, ("Account banner",), 10, nodes,
                bundle_id,
            )

        for bundle_id, expected_status in (
            ("com.google.Chrome", "rejected"),
            ("com.apple.finder", "ready"),
        ):
            with self.subTest(bundle_id=bundle_id):
                worker = sa.ScreenAssistantWorker(
                    FakePlanner(make_plan(target_id="C00")),
                    capture=FakeCapture(),
                    detector=CursorDetector(),
                    semantics_lookup=lambda point, value=bundle_id: (
                        image_semantics(value)
                    ),
                    relaxed_policy=True,
                )
                try:
                    worker.submit("이 파일 열어줘", (100, 100))
                    result = poll_worker(worker)
                finally:
                    worker.close()
                self.assertEqual(result.status, expected_status)

    def test_strict_finder_desktop_image_requires_desktop_context(self):
        image = sa.AccessibilityNodeSemantics(
            ("AXImage",), ("Intro to DS",), (("AXEnabled", True),)
        )
        scroll = sa.AccessibilityNodeSemantics(
            ("AXScrollArea",), ("Desktop",)
        )
        window = sa.AccessibilityNodeSemantics(("AXWindow",), ("Desktop",))
        finder_desktop = sa.AccessibilitySemantics(
            "ok", ("AXImage", "AXScrollArea", "AXWindow"),
            ("Intro to DS", "Desktop"), 10, (image, scroll, window),
            "com.apple.finder",
        )
        chrome_image = sa.replace(
            finder_desktop,
            owner_bundle_id="com.google.Chrome",
        )

        self.assertTrue(
            sa.verify_accessibility_semantics(
                "Intro to DS 폴더 열어줘", 10, finder_desktop
            ).allowed
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "Intro to DS 폴더 열어줘", 10, chrome_image
            ).allowed
        )

    def test_relaxed_visual_fallback_never_masks_accessibility_denial(self):
        cases = {
            "permission_denied": "rejected",
            "not_found": "ready",
        }
        for status, expected_status in cases.items():
            with self.subTest(status=status):
                worker = sa.ScreenAssistantWorker(
                    FakePlanner(make_plan(message="Custom control")),
                    capture=FakeCapture(),
                    detector=FakeDetector(),
                    semantics_lookup=lambda point, value=status: (
                        sa.AccessibilitySemantics(value)
                    ),
                    relaxed_policy=True,
                )
                try:
                    worker.submit("커스텀 버튼 눌러줘", (100, 100))
                    result = poll_worker(worker)
                finally:
                    worker.close()
                self.assertEqual(result.status, expected_status)
                if status == "not_found":
                    self.assertIsNone(result.target_semantics)

    def test_relaxed_parsed_command_cannot_press_wrong_ax_target(self):
        delete_node = sa.AccessibilityNodeSemantics(
            ("AXButton",),
            ("Delete account",),
            (("AXEnabled", True),),
            identity_token=831,
            element_identity=FakeActionIdentity("delete"),
            actions=("AXPress",),
        )
        semantics = sa.AccessibilitySemantics(
            "ok", ("AXButton",), ("Delete account",), 10, (delete_node,)
        )
        candidate = sa.UiCandidate(
            "A00", (80, 80, 40, 40), (100.0, 100.0), (100.0, 100.0),
            "accessibility", delete_node.roles, delete_node.labels,
            delete_node.actions, semantics,
        )

        class Detector:
            def detect(self, captured):
                return (candidate,)

        for command in (
            "파일 첨부 버튼 눌러줘",
            "보고서.pdf 파일 열어줘",
        ):
            with self.subTest(command=command):
                worker = sa.ScreenAssistantWorker(
                    FakePlanner(make_plan(target_id="A00")),
                    capture=FakeCapture(), detector=Detector(),
                    relaxed_policy=True,
                )
                try:
                    worker.submit(command, (100, 100))
                    result = poll_worker(worker)
                finally:
                    worker.close()
                self.assertEqual(result.status, "rejected")

    def test_relaxed_named_file_requires_matching_verified_finder_name(self):
        for visible_name, expected_status in (
            ("보고서.pdf", "ready"),
            ("다른파일.pdf", "rejected"),
        ):
            with self.subTest(visible_name=visible_name):
                row = sa.AccessibilityNodeSemantics(
                    ("AXRow",),
                    (visible_name,),
                    (("AXEnabled", True),),
                    identity_token=841,
                    element_identity=FakeAccessibilityIdentity("row"),
                )
                outline = sa.AccessibilityNodeSemantics(
                    ("AXOutline",), ("Files",), identity_token=842,
                    element_identity=FakeAccessibilityIdentity("outline"),
                )
                window = sa.AccessibilityNodeSemantics(
                    ("AXWindow",), ("Downloads",), identity_token=843,
                    element_identity=FakeAccessibilityIdentity("window"),
                )
                semantics = sa.AccessibilitySemantics(
                    "ok", ("AXRow", "AXOutline", "AXWindow"),
                    (visible_name, "Files", "Downloads"), 10,
                    (row, outline, window), "com.apple.finder",
                )
                candidate = sa.UiCandidate(
                    "A00", (80, 80, 40, 40), (100.0, 100.0),
                    (100.0, 100.0), "accessibility", row.roles,
                    row.labels, (), semantics,
                )

                class Detector:
                    def detect(self, captured):
                        return (candidate,)

                worker = sa.ScreenAssistantWorker(
                    FakePlanner(make_plan(target_id="A00")),
                    capture=FakeCapture(), detector=Detector(),
                    relaxed_policy=True,
                )
                try:
                    worker.submit("보고서.pdf 파일 열어줘", (100, 100))
                    result = poll_worker(worker)
                finally:
                    worker.close()

                self.assertEqual(result.status, expected_status)
                if expected_status == "ready":
                    self.assertEqual(result.activation, "double_click")

    def test_visual_hit_retargeted_to_ax_parent_revalidates_as_same_target(self):
        captured_at = time.monotonic()
        original_capture = make_capture(captured_at=captured_at)
        target = sa.AccessibilityNodeSemantics(
            ("AXButton",),
            ("Attach files",),
            (("AXEnabled", True), ("AXSelected", False)),
            identity_token=901,
            element_identity=FakeAccessibilityIdentity("button"),
            actions=("AXPress",),
        )
        original_semantics = sa.AccessibilitySemantics(
            "ok", ("AXButton",), ("Attach files",), 10, (target,)
        )
        visual = sa.replace(
            make_candidate(original_capture),
            source="vision",
            roles=target.roles,
            labels=target.labels,
            actions=target.actions,
            semantics=original_semantics,
        )
        result = sa.ScreenAssistantResult(
            1, "ready", "Attach files", captured_at,
            sa.ScreenObservation(original_capture, (visual,), b"png"),
            make_plan(), visual, "파일 첨부 버튼 눌러줘",
            original_semantics, "click", "",
        )
        child = sa.AccessibilityNodeSemantics(
            ("AXStaticText",), ("Attach files",), identity_token=902,
            element_identity=FakeAccessibilityIdentity("label"),
        )
        fresh_target = sa.replace(
            target,
            element_identity=FakeAccessibilityIdentity("button"),
        )
        fresh_semantics = sa.AccessibilitySemantics(
            "ok", ("AXStaticText", "AXButton"), ("Attach files",), 10,
            (child, fresh_target),
        )
        capture_provider = mock.Mock()
        capture_provider.capture.return_value = make_capture(
            captured_at=time.monotonic(),
            image=original_capture.image_rgb.copy(),
        )
        capture_provider.window_identity_fn = lambda point: (10, 20)
        worker = sa.ScreenAssistantWorker(
            FakePlanner(), capture=capture_provider, detector=FakeDetector(),
            semantics_lookup=lambda point: fresh_semantics,
            hover_settle_seconds=0,
            relaxed_policy=True,
        )
        try:
            revalidated = worker.revalidate_before_action(result)
        finally:
            worker.close()

        self.assertEqual(revalidated.status, "ready")


class WorkerAndPolicyTests(unittest.TestCase):
    @staticmethod
    def relaxed_delete_semantics(*, status="ok", owner_pid=10, enabled=True,
                                 with_nodes=True, with_identity=True):
        nodes = ()
        if with_nodes:
            nodes = (
                sa.AccessibilityNodeSemantics(
                    ("AXButton",),
                    ("Delete account",),
                    (("AXEnabled", enabled),),
                    identity_token=701,
                    element_identity=(
                        FakeAccessibilityIdentity("delete")
                        if with_identity
                        else None
                    ),
                ),
            )
        return sa.AccessibilitySemantics(
            status,
            ("AXButton",),
            ("Delete account",),
            owner_pid,
            nodes,
        )

    def test_resolver_miss_uses_cursor_visual_before_full_screen(self):
        class ResolverMiss:
            def __init__(self):
                self.calls = 0

            def resolve(self, request):
                self.calls += 1
                return None

        class StagedCapture:
            def __init__(self):
                self.circle_calls = 0
                self.full_calls = 0
                self.window_identity_fn = lambda point: (10, 20)

            def capture(self, request_id, anchor, radius):
                self.circle_calls += 1
                return make_capture(
                    request_id=request_id,
                    anchor=anchor,
                    radius=radius,
                    origin=(anchor[0] - radius, anchor[1] - radius),
                    logical_size=(radius * 2, radius * 2),
                    captured_at=time.monotonic(),
                )

            def capture_full_screen(self, request_id, anchor):
                self.full_calls += 1
                return make_capture(
                    request_id=request_id,
                    anchor=anchor,
                    radius=500.0,
                    captured_at=time.monotonic(),
                    scope=sa.CAPTURE_SCOPE_PRIMARY_SCREEN,
                )

        class StagedPlanner:
            def __init__(self):
                self.calls = 0

            def plan(self, request, observation):
                self.calls += 1
                if self.calls == 1:
                    return make_plan(
                        request_id=request.request_id,
                        action="noop",
                        target_id="",
                    )
                return make_plan(request_id=request.request_id)

        resolver = ResolverMiss()
        capture = StagedCapture()
        planner = StagedPlanner()
        worker = sa.ScreenAssistantWorker(
            planner,
            capture=capture,
            detector=FakeDetector(),
            semantics_lookup=lambda point: sa.AccessibilitySemantics(
                "not_found"
            ),
            relaxed_policy=True,
            intent_resolver=resolver,
            allow_visual_fallback=True,
        )
        try:
            self.assertTrue(worker.submit(
                "파란 버튼 눌러줘",
                (100, 100),
                expected_window_identity=(10, 20),
            ).accepted)
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(result.status, "ready")
        self.assertEqual(resolver.calls, 1)
        self.assertEqual(planner.calls, 2)
        self.assertEqual(capture.circle_calls, 1)
        self.assertEqual(capture.full_calls, 1)
        self.assertEqual(
            result.diagnostics["capture_scope"],
            sa.CAPTURE_SCOPE_PRIMARY_SCREEN,
        )

    def test_resolver_miss_keeps_clear_cursor_visual_target_local(self):
        class ResolverMiss:
            def resolve(self, request):
                return None

        class StagedCapture:
            def __init__(self):
                self.circle_calls = 0
                self.full_calls = 0
                self.window_identity_fn = lambda point: (10, 20)

            def capture(self, request_id, anchor, radius):
                self.circle_calls += 1
                return make_capture(
                    request_id=request_id,
                    anchor=anchor,
                    radius=radius,
                    origin=(anchor[0] - radius, anchor[1] - radius),
                    logical_size=(radius * 2, radius * 2),
                    captured_at=time.monotonic(),
                )

            def capture_full_screen(self, request_id, anchor):
                self.full_calls += 1
                raise AssertionError("clear cursor target must stay local")

        capture = StagedCapture()
        worker = sa.ScreenAssistantWorker(
            FakePlanner(),
            capture=capture,
            detector=FakeDetector(),
            semantics_lookup=lambda point: sa.AccessibilitySemantics(
                "not_found"
            ),
            relaxed_policy=True,
            intent_resolver=ResolverMiss(),
            allow_visual_fallback=True,
        )
        try:
            worker.submit(
                "파란 버튼 눌러줘",
                (100, 100),
                expected_window_identity=(10, 20),
            )
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(result.status, "ready")
        self.assertEqual(capture.circle_calls, 1)
        self.assertEqual(capture.full_calls, 0)
        self.assertEqual(
            result.diagnostics["capture_scope"],
            sa.CAPTURE_SCOPE_CURSOR_CIRCLE,
        )

    def test_full_screen_result_revalidates_scope_and_frontmost_app(self):
        class ResolverMiss:
            def resolve(self, request):
                return None

        class StagedCapture:
            def __init__(self):
                self.circle_calls = 0
                self.full_calls = 0
                self.frontmost_pid = 10
                self.window_identity_fn = lambda point: (10, 20)

            def capture(self, request_id, anchor, radius):
                self.circle_calls += 1
                return make_capture(
                    request_id=request_id,
                    anchor=anchor,
                    radius=radius,
                    origin=(anchor[0] - radius, anchor[1] - radius),
                    logical_size=(radius * 2, radius * 2),
                    captured_at=time.monotonic(),
                )

            def capture_full_screen(self, request_id, anchor):
                self.full_calls += 1
                return make_capture(
                    request_id=request_id,
                    anchor=anchor,
                    radius=500.0,
                    captured_at=time.monotonic(),
                    frontmost_pid=self.frontmost_pid,
                    scope=sa.CAPTURE_SCOPE_PRIMARY_SCREEN,
                )

        class StagedPlanner:
            def __init__(self):
                self.calls = 0

            def plan(self, request, observation):
                self.calls += 1
                if self.calls == 1:
                    return make_plan(
                        request_id=request.request_id,
                        action="noop",
                        target_id="",
                    )
                return make_plan(request_id=request.request_id)

        capture = StagedCapture()
        worker = sa.ScreenAssistantWorker(
            StagedPlanner(),
            capture=capture,
            detector=FakeDetector(),
            semantics_lookup=lambda point: sa.AccessibilitySemantics(
                "not_found"
            ),
            hover_settle_seconds=0,
            relaxed_policy=True,
            intent_resolver=ResolverMiss(),
            allow_visual_fallback=True,
        )
        try:
            worker.submit(
                "파란 버튼 눌러줘",
                (100, 100),
                expected_window_identity=(10, 20),
            )
            result = poll_worker(worker)
            self.assertEqual(result.status, "ready")
            capture.frontmost_pid = 99
            revalidated = worker.revalidate_before_action(result)
        finally:
            worker.close()

        self.assertEqual(capture.circle_calls, 1)
        self.assertEqual(capture.full_calls, 2)
        self.assertEqual(revalidated.status, "rejected")
        self.assertIn("전면 앱 변경", revalidated.message)

    def test_relaxed_policy_skips_allowlist_but_keeps_ax_invariants(self):
        command = "계정 삭제 버튼 눌러줘"
        valid = self.relaxed_delete_semantics()
        self.assertTrue(sa.command_requires_confirmation(command))
        self.assertFalse(
            sa.command_requires_confirmation(command, relaxed_policy=True)
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(command, 10, valid).allowed
        )
        self.assertTrue(
            sa.verify_accessibility_semantics(
                command,
                10,
                valid,
                relaxed_policy=True,
            ).allowed
        )

        invalid_cases = (
            self.relaxed_delete_semantics(status="permission_denied"),
            self.relaxed_delete_semantics(owner_pid=999),
            self.relaxed_delete_semantics(with_nodes=False),
            self.relaxed_delete_semantics(with_identity=False),
            self.relaxed_delete_semantics(enabled=False),
        )
        for semantics in invalid_cases:
            with self.subTest(semantics=semantics):
                self.assertFalse(
                    sa.verify_accessibility_semantics(
                        command,
                        10,
                        semantics,
                        relaxed_policy=True,
                    ).allowed
                )

    def test_relaxed_worker_accepts_one_high_risk_visible_target(self):
        command = "계정 삭제 버튼 눌러줘"
        worker = sa.ScreenAssistantWorker(
            FakePlanner(make_plan(message="Delete account", risk="high")),
            radius=100,
            capture=FakeCapture(),
            detector=FakeDetector(),
            semantics_lookup=lambda point: self.relaxed_delete_semantics(),
            relaxed_policy=True,
        )
        try:
            self.assertTrue(worker.submit(command, (100, 100)).accepted)
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertTrue(worker.relaxed_policy)
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.command, command)
        self.assertEqual(result.candidate.candidate_id, "C01")

    def test_relaxed_worker_accepts_one_unlabeled_pressable_attachment_button(self):
        identity = FakeActionIdentity("plus-attachment")
        semantics = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            (),
            10,
            (
                sa.AccessibilityNodeSemantics(
                    ("AXButton",),
                    (),
                    (("AXEnabled", True),),
                    identity_token=811,
                    element_identity=identity,
                    actions=("AXPress",),
                ),
            ),
        )
        worker = sa.ScreenAssistantWorker(
            FakePlanner(make_plan(message="+ attachment", risk="low")),
            radius=100,
            capture=FakeCapture(),
            detector=FakeDetector(),
            semantics_lookup=lambda point: semantics,
            relaxed_policy=True,
        )
        try:
            self.assertTrue(
                worker.submit("파일 첨부 버튼 눌러줘", (100, 100)).accepted
            )
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(result.status, "ready")
        self.assertEqual(result.activation, "accessibility")
        self.assertEqual(result.accessibility_action, "AXPress")

    def test_unlabeled_attachment_exception_rejects_named_or_unidentified_button(self):
        intent = sa.parse_allowlisted_low_risk_intent("파일 첨부 버튼 눌러줘")
        for labels, identifiers, identity in (
            (("Delete attachment",), (), FakeActionIdentity("delete")),
            ((), ("delete-attachment",), FakeActionIdentity("delete")),
            ((), (), None),
        ):
            with self.subTest(labels=labels, identifiers=identifiers):
                semantics = sa.AccessibilitySemantics(
                    "ok",
                    ("AXButton",),
                    labels,
                    10,
                    (
                        sa.AccessibilityNodeSemantics(
                            ("AXButton",),
                            labels,
                            (("AXEnabled", True),),
                            identity_token=812,
                            identifiers=identifiers,
                            element_identity=identity,
                            actions=("AXPress",),
                        ),
                    ),
                )
                self.assertFalse(
                    sa._allows_relaxed_unlabeled_attachment_button(
                        intent, 10, semantics
                    )
                )

        child_labeled_semantics = sa.AccessibilitySemantics(
            "ok",
            ("AXImage", "AXButton"),
            ("Delete attachment",),
            10,
            (
                sa.AccessibilityNodeSemantics(
                    ("AXImage",),
                    ("Delete attachment",),
                    identity_token=813,
                    element_identity=FakeAccessibilityIdentity("delete-image"),
                ),
                sa.AccessibilityNodeSemantics(
                    ("AXButton",),
                    (),
                    (("AXEnabled", True),),
                    identity_token=814,
                    element_identity=FakeActionIdentity("delete-button"),
                    actions=("AXPress",),
                ),
            ),
        )
        self.assertFalse(
            sa._allows_relaxed_unlabeled_attachment_button(
                intent, 10, child_labeled_semantics
            )
        )

    def test_relaxed_worker_still_requires_window_identity(self):
        class MissingWindowCapture(FakeCapture):
            def capture(self, request_id, anchor, radius):
                return make_capture(
                    request_id=request_id,
                    anchor=anchor,
                    radius=radius,
                    window_identity=None,
                )

        worker = sa.ScreenAssistantWorker(
            FakePlanner(make_plan(message="Delete account", risk="high")),
            radius=100,
            capture=MissingWindowCapture(),
            detector=FakeDetector(),
            semantics_lookup=lambda point: self.relaxed_delete_semantics(),
            relaxed_policy=True,
        )
        try:
            worker.submit("계정 삭제 버튼 눌러줘", (100, 100))
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(result.status, "error")
        self.assertIn("창", result.message)

    def test_static_text_and_file_items_read_ax_value_but_buttons_do_not(self):
        self.assertIn(
            "AXValue",
            sa._accessibility_label_attributes(("AXStaticText",)),
        )
        self.assertIn(
            "AXValue",
            sa._accessibility_label_attributes(("AXCell",)),
        )
        self.assertNotIn(
            "AXValue",
            sa._accessibility_label_attributes(("AXButton",)),
        )

    def test_accessibility_identity_retain_release_and_exact_equality(self):
        libraries = mock.Mock()
        libraries.cf.CFRetain.side_effect = lambda reference: reference.value
        libraries.cf.CFEqual.side_effect = (
            lambda left, right: left.value == right.value
        )
        first = sa._AccessibilityElementIdentity(libraries, 101)
        same = sa._AccessibilityElementIdentity(libraries, 101)
        different = sa._AccessibilityElementIdentity(libraries, 202)

        self.assertTrue(first.same_element(same))
        self.assertFalse(first.same_element(different))
        first.close()
        first.close()
        same.close()
        different.close()

        self.assertEqual(libraries.cf.CFRetain.call_count, 3)
        self.assertEqual(libraries.release.call_count, 3)

    def test_worker_returns_one_ready_candidate_without_executing(self):
        worker = sa.ScreenAssistantWorker(
            FakePlanner(),
            radius=100,
            capture=FakeCapture(),
            detector=FakeDetector(),
            semantics_lookup=lambda point: sa.AccessibilitySemantics(
                "ok",
                ("AXButton",),
                ("Attach files",),
                10,
                (
                    sa.AccessibilityNodeSemantics(
                        ("AXButton",),
                        ("Attach files",),
                        identity_token=101,
                        element_identity=FakeAccessibilityIdentity("attach"),
                    ),
                ),
            ),
        )
        try:
            submitted = worker.submit("파일 첨부해줘", (100, 100))
            self.assertTrue(submitted.accepted)
            result = poll_worker(worker)
        finally:
            worker.close()
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.candidate.candidate_id, "C01")

    def test_worker_rejects_target_without_reliable_ax_identity(self):
        semantics = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Attach files",),
            10,
            (sa.AccessibilityNodeSemantics(
                ("AXButton",),
                ("Attach files",),
                identity_token=101,
            ),),
        )
        worker = sa.ScreenAssistantWorker(
            FakePlanner(),
            radius=100,
            capture=FakeCapture(),
            detector=FakeDetector(),
            semantics_lookup=lambda point: semantics,
        )
        try:
            self.assertTrue(worker.submit("파일 첨부해줘", (100, 100)).accepted)
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(result.status, "rejected")
        self.assertIn("identity", result.message)

    def test_accessibility_semantics_must_match_command_and_window_app(self):
        attachment = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Attach files",),
            10,
            (sa.AccessibilityNodeSemantics(
                ("AXButton",), ("Attach files",)
            ),),
        )
        self.assertTrue(
            sa.verify_accessibility_target(
                "파일 첨부 버튼 눌러줘",
                (120, 80),
                10,
                lookup=lambda point: attachment,
            ).allowed
        )
        delete_button = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Delete account",),
            10,
            (sa.AccessibilityNodeSemantics(
                ("AXButton",), ("Delete account",)
            ),),
        )
        self.assertFalse(
            sa.verify_accessibility_target(
                "메뉴 버튼 열어줘",
                (120, 80),
                10,
                lookup=lambda point: delete_button,
            ).allowed
        )
        misleading_delete = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Delete attachment",),
            10,
            (sa.AccessibilityNodeSemantics(
                ("AXButton",), ("Delete attachment",)
            ),),
        )
        self.assertFalse(
            sa.verify_accessibility_target(
                "파일 첨부 버튼 눌러줘",
                (120, 80),
                10,
                lookup=lambda point: misleading_delete,
            ).allowed
        )

        interactive_child = sa.AccessibilitySemantics(
            "ok",
            ("AXLink", "AXButton"),
            ("Download file", "Attach files"),
            10,
            (
                sa.AccessibilityNodeSemantics(
                    ("AXLink",), ("Download file",)
                ),
                sa.AccessibilityNodeSemantics(
                    ("AXButton",), ("Attach files",)
                ),
            ),
        )
        self.assertFalse(
            sa.verify_accessibility_target(
                "파일 첨부 버튼 눌러줘",
                (120, 80),
                10,
                lookup=lambda point: interactive_child,
            ).allowed
        )

        for command, labels in (
            ("설정 버튼 열어줘", ("Settings", "Save settings")),
            ("파일 첨부 버튼 눌러줘", ("Attachment", "Delete attachment")),
            ("메뉴 버튼 열어줘", ("Menu", "Close account")),
        ):
            with self.subTest(command=command, labels=labels):
                semantics = sa.AccessibilitySemantics(
                    "ok",
                    ("AXButton",),
                    labels,
                    10,
                    (sa.AccessibilityNodeSemantics(("AXButton",), labels),),
                )
                self.assertFalse(
                    sa.verify_accessibility_target(
                        command,
                        (120, 80),
                        10,
                        lookup=lambda point, value=semantics: value,
                    ).allowed
                )
        other_app = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Attach files",),
            999,
            (sa.AccessibilityNodeSemantics(
                ("AXButton",), ("Attach files",)
            ),),
        )
        self.assertFalse(
            sa.verify_accessibility_target(
                "파일첨부해줘",
                (120, 80),
                10,
                lookup=lambda point: other_app,
            ).allowed
        )

        for command, label in (
            ("뒤로 버튼 눌러줘", "Back Up Now"),
            ("파일 첨부 버튼 눌러줘", "Unattach File"),
            ("앞으로 버튼 눌러줘", "Next: Erase All Data"),
            ("설정 버튼 열어줘", "Save settings"),
            ("설정 버튼 열어줘", "Apply settings"),
            ("설정 버튼 열어줘", "Confirm settings"),
            ("파일 첨부 버튼 눌러줘", "Share attachment"),
            ("파일 첨부 버튼 눌러줘", "Archive attachment"),
            ("파일 첨부 버튼 눌러줘", "Attach files 删除账户"),
            ("설정 버튼 열어줘", "Settings 保存"),
            ("뒤로 버튼 눌러줘", "Back удалить"),
            ("파일 첨부 버튼 눌러줘", "Attach files 🗑️"),
        ):
            with self.subTest(command=command, label=label):
                semantics = sa.AccessibilitySemantics(
                    "ok",
                    ("AXButton",),
                    (label,),
                    10,
                    (sa.AccessibilityNodeSemantics(
                        ("AXButton",), (label,)
                    ),),
                )
                self.assertFalse(
                    sa.verify_accessibility_target(
                        command,
                        (120, 80),
                        10,
                        lookup=lambda point, value=semantics: value,
                    ).allowed
                )

        multilingual_menu = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Menu 删除账户",),
            10,
            (sa.AccessibilityNodeSemantics(
                ("AXButton",),
                ("Menu 删除账户",),
                (("AXExpanded", False),),
            ),),
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "메뉴 버튼 열어줘",
                10,
                multilingual_menu,
            ).allowed
        )
        plain_attachment = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Attach files",),
            10,
            (sa.AccessibilityNodeSemantics(
                ("AXButton",),
                ("Attach files",),
                identity_token=201,
            ),),
        )
        multilingual_attachment = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Attach files 删除账户",),
            10,
            (sa.AccessibilityNodeSemantics(
                ("AXButton",),
                ("Attach files 删除账户",),
                identity_token=202,
            ),),
        )
        self.assertNotEqual(
            sa._accessibility_fingerprint(plain_attachment),
            sa._accessibility_fingerprint(multilingual_attachment),
        )

        split_nodes = sa.AccessibilitySemantics(
            "ok",
            ("AXStaticText", "AXButton"),
            ("Attachments", "Archive Conversation"),
            10,
            (
                sa.AccessibilityNodeSemantics(
                    ("AXStaticText",), ("Attachments",)
                ),
                sa.AccessibilityNodeSemantics(
                    ("AXButton",), ("Archive Conversation",)
                ),
            ),
        )
        self.assertFalse(
            sa.verify_accessibility_target(
                "파일 첨부 버튼 눌러줘",
                (120, 80),
                10,
                lookup=lambda point: split_nodes,
            ).allowed
        )

    def test_file_picker_items_and_open_button_require_exact_ax_semantics(self):
        def file_item(
            name, *, enabled=True, pid=10, parent_role="AXCell", in_picker=True
        ):
            nodes = [
                sa.AccessibilityNodeSemantics(
                    ("AXStaticText",),
                    (name,),
                ),
                sa.AccessibilityNodeSemantics(
                    (parent_role,),
                    (),
                    (("AXEnabled", enabled),),
                ),
            ]
            if in_picker:
                nodes.extend((
                    sa.AccessibilityNodeSemantics(("AXOutline",), ()),
                    sa.AccessibilityNodeSemantics(("AXSheet",), ("Open",)),
                ))
            return sa.AccessibilitySemantics(
                "ok",
                ("AXStaticText", parent_role, "AXOutline", "AXSheet"),
                (name,),
                pid,
                tuple(nodes),
            )

        self.assertTrue(
            sa.verify_accessibility_semantics(
                "보고서.pdf 파일 선택해줘",
                10,
                file_item("보고서.pdf"),
            ).allowed
        )
        self.assertTrue(
            sa.verify_accessibility_semantics(
                "이 파일 선택해줘",
                10,
                file_item("사진 01.png"),
            ).allowed
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "보고서.pdf 파일 선택해줘",
                10,
                file_item("급여.xlsx"),
            ).allowed
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "이 파일 선택해줘",
                10,
                file_item("사진 01.png", enabled=False),
            ).allowed
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "이 파일 선택해줘",
                10,
                file_item("Delete account", parent_role="AXRow", in_picker=False),
            ).allowed
        )
        account_settings_sheet = sa.AccessibilitySemantics(
            "ok",
            ("AXStaticText", "AXRow", "AXTable", "AXSheet"),
            ("Delete account", "Account settings"),
            10,
            (
                sa.AccessibilityNodeSemantics(
                    ("AXStaticText",),
                    ("Delete account",),
                ),
                sa.AccessibilityNodeSemantics(("AXRow",), ()),
                sa.AccessibilityNodeSemantics(("AXTable",), ()),
                sa.AccessibilityNodeSemantics(
                    ("AXSheet",),
                    ("Account settings",),
                ),
            ),
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "이 파일 열어줘",
                10,
                account_settings_sheet,
            ).allowed
        )
        self.assertTrue(
            sa.verify_accessibility_semantics(
                "계정 삭제 파일 선택해줘",
                10,
                file_item("계정 삭제"),
            ).allowed
        )
        self.assertTrue(
            sa.verify_accessibility_semantics(
                "이 파일 열어줘",
                10,
                file_item("보고서.pdf"),
            ).allowed
        )
        finder_item = file_item("보고서.pdf", in_picker=False)
        finder_item = sa.AccessibilitySemantics(
            finder_item.status,
            finder_item.roles,
            finder_item.labels,
            finder_item.owner_pid,
            (
                *finder_item.nodes,
                sa.AccessibilityNodeSemantics(("AXOutline",), ("Files",)),
                sa.AccessibilityNodeSemantics(("AXWindow",), ("Downloads",)),
            ),
            "com.apple.finder",
        )
        self.assertTrue(
            sa.verify_accessibility_semantics(
                "보고서.pdf 열어줘",
                10,
                finder_item,
            ).allowed
        )
        non_finder_item = sa.AccessibilitySemantics(
            finder_item.status,
            finder_item.roles,
            finder_item.labels,
            finder_item.owner_pid,
            finder_item.nodes,
            "com.example.table-app",
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "보고서.pdf 열어줘",
                10,
                non_finder_item,
            ).allowed
        )
        for requested, actual in (
            ("report-final.pdf", "report_final.pdf"),
            ("보고서.pdf", "보고서pdf"),
            ("my  report.pdf", "my report.pdf"),
        ):
            with self.subTest(requested=requested, actual=actual):
                self.assertFalse(
                    sa.verify_accessibility_semantics(
                        f"{requested} 파일 선택해줘",
                        10,
                        file_item(actual),
                    ).allowed
                )
        # Matching text inside an ordinary button is not a file-list item and
        # must not borrow the new file-selection permission.
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "이 파일 선택해줘",
                10,
                file_item("사진 01.png", parent_role="AXButton"),
            ).allowed
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "이 파일 선택해줘",
                10,
                file_item("사진 01.png", pid=999),
            ).allowed
        )

        open_button = sa.AccessibilitySemantics(
            "ok",
            ("AXButton", "AXSheet"),
            ("Open", "Open"),
            10,
            (
                sa.AccessibilityNodeSemantics(
                    ("AXButton",),
                    ("Open",),
                    (("AXEnabled", True),),
                ),
                sa.AccessibilityNodeSemantics(("AXSheet",), ("Open",)),
            ),
        )
        self.assertTrue(
            sa.verify_accessibility_semantics(
                "열기 버튼 눌러줘",
                10,
                open_button,
            ).allowed
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "선택 버튼 눌러줘",
                10,
                open_button,
            ).allowed
        )
        open_outside_picker = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Open",),
            10,
            (sa.AccessibilityNodeSemantics(("AXButton",), ("Open",)),),
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "열기 버튼 눌러줘",
                10,
                open_outside_picker,
            ).allowed
        )
        choose_button = sa.AccessibilitySemantics(
            "ok",
            ("AXButton", "AXDialog"),
            ("Choose",),
            10,
            (
                sa.AccessibilityNodeSemantics(("AXButton",), ("Choose",)),
                sa.AccessibilityNodeSemantics(("AXDialog",), ("Choose File",)),
            ),
        )
        self.assertTrue(
            sa.verify_accessibility_semantics(
                "click the Choose button",
                10,
                choose_button,
            ).allowed
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "click the Open button",
                10,
                choose_button,
            ).allowed
        )
        save_button = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Save",),
            10,
            (sa.AccessibilityNodeSemantics(("AXButton",), ("Save",)),),
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "열기 버튼 눌러줘",
                10,
                save_button,
            ).allowed
        )
        upload_button = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Upload",),
            10,
            (sa.AccessibilityNodeSemantics(("AXButton",), ("Upload",)),),
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "선택한 파일 업로드해줘",
                10,
                upload_button,
            ).allowed
        )

    def test_worker_allows_one_file_row_click_with_reliable_identity(self):
        semantics = sa.AccessibilitySemantics(
            "ok",
            ("AXStaticText", "AXCell", "AXOutline", "AXSheet"),
            ("보고서.pdf", "Open"),
            10,
            (
                sa.AccessibilityNodeSemantics(
                    ("AXStaticText",),
                    ("보고서.pdf",),
                    identity_token=301,
                    element_identity=FakeAccessibilityIdentity("file-name"),
                ),
                sa.AccessibilityNodeSemantics(
                    ("AXCell",),
                    (),
                    (("AXEnabled", True),),
                    identity_token=302,
                    element_identity=FakeAccessibilityIdentity("file-cell"),
                ),
                sa.AccessibilityNodeSemantics(
                    ("AXOutline",),
                    (),
                    identity_token=303,
                    element_identity=FakeAccessibilityIdentity("file-list"),
                ),
                sa.AccessibilityNodeSemantics(
                    ("AXSheet",),
                    ("Open",),
                    identity_token=304,
                    element_identity=FakeAccessibilityIdentity("open-sheet"),
                ),
            ),
        )
        # The local exact command and AX checks, rather than the model's
        # advisory risk string, decide whether this visible local file is
        # selectable.  This also covers filenames containing action-like words.
        for model_risk in ("low", "high"):
            with self.subTest(model_risk=model_risk):
                worker = sa.ScreenAssistantWorker(
                    FakePlanner(make_plan(risk=model_risk)),
                    radius=100,
                    capture=FakeCapture(),
                    detector=FakeDetector(),
                    semantics_lookup=lambda point: semantics,
                )
                try:
                    self.assertTrue(
                        worker.submit(
                            "보고서.pdf 파일 선택해줘",
                            (100, 100),
                        ).accepted
                    )
                    result = poll_worker(worker)
                finally:
                    worker.close()

                self.assertEqual(result.status, "ready")
                self.assertEqual(result.candidate.candidate_id, "C01")

        # A deictic command is bound to C00, the synthetic candidate directly
        # under the cursor, rather than whichever nearby row the model picks.
        wrong_target_worker = sa.ScreenAssistantWorker(
            FakePlanner(make_plan(target_id="C01")),
            radius=100,
            capture=FakeCapture(),
            detector=FakeDetector(),
            semantics_lookup=lambda point: semantics,
        )
        try:
            wrong_target_worker.submit("이 파일 열어줘", (100, 100))
            wrong_target = poll_worker(wrong_target_worker)
        finally:
            wrong_target_worker.close()
        self.assertEqual(wrong_target.status, "rejected")

        class CursorCandidateDetector:
            def detect(self, capture):
                return (
                    sa.UiCandidate(
                        "C00",
                        (94, 94, 12, 12),
                        (100.0, 100.0),
                        capture.pixel_to_screen(100.0, 100.0),
                        "cursor",
                    ),
                )

        cursor_target_worker = sa.ScreenAssistantWorker(
            FakePlanner(make_plan(target_id="C00")),
            radius=100,
            capture=FakeCapture(),
            detector=CursorCandidateDetector(),
            semantics_lookup=lambda point: semantics,
        )
        try:
            cursor_target_worker.submit("이 파일 열어줘", (100, 100))
            cursor_target = poll_worker(cursor_target_worker)
        finally:
            cursor_target_worker.close()
        self.assertEqual(cursor_target.status, "ready")
        self.assertEqual(cursor_target.candidate.source, "cursor")

    def test_accessibility_state_blocks_disabled_and_wrong_direction_toggle(self):
        def sidebar(states):
            return sa.AccessibilitySemantics(
                "ok",
                ("AXButton",),
                ("Sidebar",),
                10,
                (
                    sa.AccessibilityNodeSemantics(
                        ("AXButton",),
                        ("Sidebar",),
                        states,
                    ),
                ),
            )

        self.assertTrue(
            sa.verify_accessibility_semantics(
                "사이드바 열어줘",
                10,
                sidebar((("AXEnabled", True), ("AXExpanded", False))),
            ).allowed
        )
        for states in (
            (("AXEnabled", True), ("AXExpanded", True)),
            (("AXEnabled", True),),
            (("AXEnabled", False), ("AXExpanded", False)),
        ):
            with self.subTest(states=states):
                self.assertFalse(
                    sa.verify_accessibility_semantics(
                        "사이드바 열어줘",
                        10,
                        sidebar(states),
                    ).allowed
                )

        # A generic press is not directional, but a disabled control is still
        # never executable.
        self.assertTrue(
            sa.verify_accessibility_semantics(
                "사이드바 버튼 눌러줘",
                10,
                sidebar((("AXEnabled", True),)),
            ).allowed
        )
        self.assertFalse(
            sa.verify_accessibility_semantics(
                "사이드바 버튼 눌러줘",
                10,
                sidebar((("AXEnabled", False),)),
            ).allowed
        )

        for command, label in (
            ("도움말 열어줘", "Help"),
            ("설정 메뉴 열어줘", "Settings"),
            ("파일첨부해줘", "Attach files"),
        ):
            with self.subTest(command=command, label=label):
                already_open = sa.AccessibilitySemantics(
                    "ok",
                    ("AXButton",),
                    (label,),
                    10,
                    (sa.AccessibilityNodeSemantics(
                        ("AXButton",),
                        (label,),
                        (("AXExpanded", True),),
                    ),),
                )
                self.assertFalse(
                    sa.verify_accessibility_semantics(
                        command,
                        10,
                        already_open,
                    ).allowed
                )

    def test_low_confidence_and_high_risk_never_become_ready(self):
        for plan in (
            make_plan(confidence=0.5),
            make_plan(risk="high"),
        ):
            with self.subTest(plan=plan):
                worker = sa.ScreenAssistantWorker(
                    FakePlanner(plan),
                    radius=100,
                    capture=FakeCapture(),
                    detector=FakeDetector(),
                )
                try:
                    worker.submit("파일 첨부 버튼 눌러", (100, 100))
                    result = poll_worker(worker)
                finally:
                    worker.close()
                self.assertEqual(result.status, "rejected")
                self.assertIsNone(result.candidate)

    def test_cancellation_discards_late_model_result(self):
        release = threading.Event()
        started = threading.Event()
        worker = sa.ScreenAssistantWorker(
            FakePlanner(wait_event=release, started=started),
            radius=100,
            capture=FakeCapture(),
            detector=FakeDetector(),
        )
        try:
            worker.submit("파일 첨부 버튼 눌러", (100, 100))
            self.assertTrue(started.wait(timeout=1.0))
            worker.cancel_current()
            self.assertFalse(worker.busy)
            self.assertFalse(
                worker.submit("파일 첨부 버튼 눌러", (100, 100)).accepted
            )
            release.set()
            result = poll_worker(worker)
        finally:
            worker.close()
        self.assertEqual(result.status, "cancelled")
        self.assertIsNone(result.candidate)

    def test_cancellation_during_widened_capture_skips_second_model_call(self):
        full_capture_started = threading.Event()
        release_full_capture = threading.Event()

        class ResolverMiss:
            def resolve(self, request):
                return None

        class StagedPlanner:
            def __init__(self):
                self.calls = 0

            def plan(self, request, observation):
                self.calls += 1
                if self.calls > 1:
                    raise AssertionError(
                        "cancelled request must not reach full-screen model"
                    )
                return make_plan(
                    request_id=request.request_id,
                    action="noop",
                    target_id="",
                )

            def cancel(self):
                pass

        class BlockingStagedCapture:
            def __init__(self):
                self.window_identity_fn = lambda point: (10, 20)

            def capture(self, request_id, anchor, radius):
                return make_capture(
                    request_id=request_id,
                    anchor=anchor,
                    radius=radius,
                    origin=(anchor[0] - radius, anchor[1] - radius),
                    logical_size=(radius * 2, radius * 2),
                    captured_at=time.monotonic(),
                )

            def capture_full_screen(self, request_id, anchor):
                full_capture_started.set()
                release_full_capture.wait(timeout=1.0)
                return make_capture(
                    request_id=request_id,
                    anchor=anchor,
                    radius=500.0,
                    captured_at=time.monotonic(),
                    scope=sa.CAPTURE_SCOPE_PRIMARY_SCREEN,
                )

        planner = StagedPlanner()
        worker = sa.ScreenAssistantWorker(
            planner,
            capture=BlockingStagedCapture(),
            detector=FakeDetector(),
            semantics_lookup=lambda point: sa.AccessibilitySemantics(
                "not_found"
            ),
            relaxed_policy=True,
            intent_resolver=ResolverMiss(),
            allow_visual_fallback=True,
        )
        try:
            worker.submit(
                "파란 버튼 눌러줘",
                (100, 100),
                expected_window_identity=(10, 20),
            )
            self.assertTrue(full_capture_started.wait(timeout=1.0))
            worker.cancel_current()
            release_full_capture.set()
            result = poll_worker(worker)
        finally:
            release_full_capture.set()
            worker.close()

        self.assertEqual(result.status, "cancelled")
        self.assertIsNone(result.candidate)
        self.assertEqual(planner.calls, 1)

    def test_observation_only_request_cannot_become_a_click(self):
        worker = sa.ScreenAssistantWorker(
            FakePlanner(),
            radius=100,
            capture=FakeCapture(),
            detector=FakeDetector(),
        )
        try:
            submitted = worker.submit("화면 명령 뭐가 보여", (100, 100))
            self.assertTrue(submitted.accepted)
            result = poll_worker(worker)
        finally:
            worker.close()

        self.assertEqual(result.status, "rejected")
        self.assertIsNone(result.candidate)

    def test_capture_or_model_failure_is_error_not_exception(self):
        worker = sa.ScreenAssistantWorker(
            FakePlanner(error=sa.ScreenAssistantError("model offline")),
            radius=100,
            capture=FakeCapture(),
            detector=FakeDetector(),
        )
        try:
            worker.submit("파일 첨부 버튼 눌러", (100, 100))
            result = poll_worker(worker)
        finally:
            worker.close()
        self.assertEqual(result.status, "error")
        self.assertIn("model offline", result.message)

    def test_high_risk_command_is_blocked_before_capture_and_model(self):
        capture = mock.Mock()
        planner = mock.Mock()
        worker = sa.ScreenAssistantWorker(
            planner,
            capture=capture,
            clock=time.monotonic,
        )
        try:
            submitted = worker.submit("파일을 선택해서 업로드해줘", (100, 100))
            self.assertTrue(submitted.accepted)
            result = poll_worker(worker)
            self.assertEqual(result.status, "clarify")
            capture.capture.assert_not_called()
            planner.plan.assert_not_called()
        finally:
            worker.close()

    def test_action_policy_rejects_stale_drifted_and_outside_results(self):
        capture = make_capture(captured_at=10.0)
        candidate = make_candidate(capture)
        observation = make_observation(capture, candidate)
        ready = sa.ScreenAssistantResult(
            1, "ready", "ok", 11.0, observation, make_plan(), candidate
        )
        allowed = sa.decide_screen_action(ready, 11.0, (100, 100), 5.0, 30.0)
        self.assertTrue(allowed.allowed)

        stale = sa.decide_screen_action(ready, 20.0, (100, 100), 5.0, 30.0)
        self.assertFalse(stale.allowed)
        drifted = sa.decide_screen_action(ready, 11.0, (150, 100), 5.0, 30.0)
        self.assertFalse(drifted.allowed)

        outside = sa.UiCandidate(
            "C01", (190, 90, 20, 20), (200, 100), (205, 100)
        )
        outside_result = sa.ScreenAssistantResult(
            1,
            "ready",
            "outside",
            11.0,
            make_observation(capture, outside),
            make_plan(),
            outside,
        )
        self.assertFalse(
            sa.decide_screen_action(
                outside_result, 11.0, (100, 100), 5.0, 30.0
            ).allowed
        )

    def test_click_snapshot_revalidation_rejects_window_or_pixel_change(self):
        image = np.full((200, 200, 3), 245, dtype=np.uint8)
        image[70:90, 110:130] = 20
        original = make_capture(image=image)
        candidate = make_candidate(original, center=(120.0, 80.0))
        unchanged = make_capture(image=original.image_rgb.copy())
        self.assertTrue(
            sa.compare_candidate_snapshot(original, candidate, unchanged).allowed
        )

        other_window = make_capture(
            image=original.image_rgb.copy(),
            window_identity=(99, 100),
        )
        self.assertFalse(
            sa.compare_candidate_snapshot(original, candidate, other_window).allowed
        )

        other_frontmost_app = make_capture(
            image=original.image_rgb.copy(),
            frontmost_pid=999,
        )
        self.assertFalse(
            sa.compare_candidate_snapshot(
                original, candidate, other_frontmost_app
            ).allowed
        )

        disappeared = original.image_rgb.copy()
        disappeared[70:90, 110:130] = 245
        changed = make_capture(image=disappeared)
        self.assertFalse(
            sa.compare_candidate_snapshot(original, candidate, changed).allowed
        )

    def test_revalidation_allows_color_only_hover_with_same_structure(self):
        before = np.full((200, 260, 3), 245, dtype=np.uint8)
        after = before.copy()
        cv2.rectangle(before, (90, 75), (170, 125), (125, 125, 125), -1)
        cv2.rectangle(after, (90, 75), (170, 125), (180, 95, 35), -1)
        for image in (before, after):
            cv2.rectangle(image, (90, 75), (170, 125), (30, 30, 30), 2)
            cv2.line(image, (124, 100), (136, 100), (250, 250, 250), 3)
            cv2.line(image, (130, 94), (130, 106), (250, 250, 250), 3)
        original = make_capture(
            size=(260, 200),
            anchor=(130, 100),
            radius=100,
            logical_size=(260, 200),
            image=before,
        )
        fresh = make_capture(
            size=(260, 200),
            anchor=(130, 100),
            radius=100,
            logical_size=(260, 200),
            image=after,
        )
        candidate = sa.UiCandidate(
            "C01", (90, 75, 81, 51), (130, 100), (130, 100)
        )

        self.assertTrue(
            sa.compare_candidate_snapshot(original, candidate, fresh).allowed
        )

    def test_tiled_revalidation_detects_small_label_change_on_large_button(self):
        before = np.full((300, 500, 3), 245, dtype=np.uint8)
        cv2.rectangle(before, (130, 110), (370, 190), (40, 40, 40), 2)
        cv2.putText(
            before, "SAVE", (210, 160), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (20, 20, 20), 2, cv2.LINE_AA,
        )
        after = before.copy()
        after[130:175, 190:340] = 245
        cv2.putText(
            after, "DELETE", (195, 160), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (20, 20, 20), 2, cv2.LINE_AA,
        )
        original = make_capture(
            size=(500, 300),
            anchor=(250, 150),
            radius=150,
            logical_size=(500, 300),
            image=before,
        )
        fresh = make_capture(
            size=(500, 300),
            anchor=(250, 150),
            radius=150,
            logical_size=(500, 300),
            image=after,
        )
        candidate = sa.UiCandidate(
            "C01", (130, 110, 240, 80), (250, 150), (250, 150)
        )

        self.assertFalse(
            sa.compare_candidate_snapshot(original, candidate, fresh).allowed
        )

    def test_edge_tiles_detect_label_switch_inside_unchanged_large_button(self):
        before = np.full((640, 640, 3), 245, dtype=np.uint8)
        after = before.copy()
        for image, label in ((before, "ATTACH"), (after, "DELETE")):
            cv2.rectangle(image, (179, 279), (460, 360), (210, 210, 210), -1)
            cv2.rectangle(image, (179, 279), (460, 360), (40, 40, 40), 2)
            (text_width, text_height), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                1,
            )
            cv2.putText(
                image,
                label,
                (320 - text_width // 2, 320 + text_height // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
        original = make_capture(
            size=(640, 640),
            anchor=(320, 320),
            radius=320,
            logical_size=(640, 640),
            image=before,
        )
        fresh = make_capture(
            size=(640, 640),
            anchor=(320, 320),
            radius=320,
            logical_size=(640, 640),
            image=after,
        )
        candidate = sa.UiCandidate(
            "C01", (179, 279, 281, 81), (319.5, 319.5), (319.5, 319.5)
        )

        self.assertFalse(
            sa.compare_candidate_snapshot(original, candidate, fresh).allowed
        )

    def test_cursor_candidate_revalidation_uses_enclosing_component(self):
        before = np.full((300, 500, 3), 245, dtype=np.uint8)
        cv2.rectangle(before, (130, 110), (370, 190), (40, 40, 40), 2)
        cv2.putText(
            before, "SAVE", (145, 160), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (20, 20, 20), 2, cv2.LINE_AA,
        )
        after = before.copy()
        after[130:175, 135:245] = 245
        cv2.putText(
            after, "DELETE", (140, 160), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (20, 20, 20), 2, cv2.LINE_AA,
        )
        original = make_capture(
            size=(500, 300), anchor=(250, 150), radius=150,
            logical_size=(500, 300), image=before,
            captured_at=time.monotonic(),
        )
        cursor_candidate = sa.UiCandidate(
            "C00", (241, 141, 18, 18), (250, 150), (250, 150), "cursor"
        )
        enclosing = sa.UiCandidate(
            "C01", (130, 110, 240, 80), (250, 150), (250, 150)
        )
        result = sa.ScreenAssistantResult(
            1,
            "ready",
            "ok",
            time.monotonic(),
            sa.ScreenObservation(original, (cursor_candidate, enclosing), b"png"),
            make_plan(target_id="C00"),
            cursor_candidate,
        )
        fresh = make_capture(
            size=(500, 300), anchor=(250, 150), radius=150,
            logical_size=(500, 300), image=after,
        )
        capture_provider = mock.Mock()
        capture_provider.capture.return_value = fresh
        worker = sa.ScreenAssistantWorker(
            FakePlanner(), capture=capture_provider, detector=FakeDetector()
        )
        try:
            revalidated = worker.revalidate_before_action(result)
        finally:
            worker.close()

        self.assertEqual(revalidated.status, "rejected")

    def test_worker_revalidation_turns_changed_ready_result_into_rejection(self):
        image = np.full((200, 200, 3), 245, dtype=np.uint8)
        image[70:90, 110:130] = 20
        original = make_capture(captured_at=time.monotonic(), image=image)
        candidate = make_candidate(original, center=(120.0, 80.0))
        observation = make_observation(original, candidate)
        result = sa.ScreenAssistantResult(
            1,
            "ready",
            "ok",
            time.monotonic(),
            observation,
            make_plan(),
            candidate,
        )
        changed_image = original.image_rgb.copy()
        changed_image[70:90, 110:130] = 245
        changed_capture = make_capture(
            captured_at=time.monotonic(),
            image=changed_image,
        )
        capture_provider = mock.Mock()
        capture_provider.capture.return_value = changed_capture
        worker = sa.ScreenAssistantWorker(
            FakePlanner(),
            capture=capture_provider,
            detector=FakeDetector(),
        )
        try:
            revalidated = worker.revalidate_before_action(result)
        finally:
            worker.close()

        self.assertEqual(revalidated.status, "rejected")
        self.assertIsNone(revalidated.candidate)

    def test_worker_revalidates_same_accessibility_fingerprint_after_hover(self):
        image = np.full((200, 200, 3), 245, dtype=np.uint8)
        image[70:90, 110:130] = 20
        original = make_capture(captured_at=time.monotonic(), image=image)
        candidate = make_candidate(original, center=(120.0, 80.0))
        observation = make_observation(original, candidate)
        semantics = sa.AccessibilitySemantics(
            "ok",
            ("AXButton",),
            ("Attach files", "button"),
            10,
            (sa.AccessibilityNodeSemantics(
                ("AXButton",),
                ("Attach files", "button"),
                (("AXEnabled", True), ("AXSelected", False)),
                identity_token=501,
                element_identity=FakeAccessibilityIdentity("original"),
            ),),
        )
        result = sa.ScreenAssistantResult(
            1,
            "ready",
            "ok",
            time.monotonic(),
            observation,
            make_plan(),
            candidate,
            "파일 첨부 버튼 눌러줘",
            semantics,
        )
        capture_provider = mock.Mock()
        capture_provider.capture.return_value = make_capture(
            captured_at=time.monotonic(),
            image=image.copy(),
        )
        capture_provider.window_identity_fn = lambda point: (10, 20)
        worker = sa.ScreenAssistantWorker(
            FakePlanner(),
            capture=capture_provider,
            detector=FakeDetector(),
            semantics_lookup=lambda point: semantics,
            hover_settle_seconds=0,
        )
        try:
            unchanged = worker.revalidate_before_action(result)
            changed_semantics = sa.AccessibilitySemantics(
                "ok",
                ("AXButton",),
                ("Delete attachment",),
                10,
                (sa.AccessibilityNodeSemantics(
                    ("AXButton",),
                    ("Delete attachment",),
                    identity_token=501,
                    element_identity=FakeAccessibilityIdentity("original"),
                ),),
            )
            worker.semantics_lookup = lambda point: changed_semantics
            changed = worker.revalidate_before_action(result)
            changed_state_semantics = sa.AccessibilitySemantics(
                "ok",
                ("AXButton",),
                ("Attach files", "button"),
                10,
                (sa.AccessibilityNodeSemantics(
                    ("AXButton",),
                    ("Attach files", "button"),
                    (("AXEnabled", True), ("AXSelected", True)),
                    identity_token=501,
                    element_identity=FakeAccessibilityIdentity("original"),
                ),),
            )
            worker.semantics_lookup = lambda point: changed_state_semantics
            changed_state = worker.revalidate_before_action(result)
            replaced_identity_semantics = sa.AccessibilitySemantics(
                "ok",
                ("AXButton",),
                ("Attach files", "button"),
                10,
                (sa.AccessibilityNodeSemantics(
                    ("AXButton",),
                    ("Attach files", "button"),
                    (("AXEnabled", True), ("AXSelected", False)),
                    # Deliberately collide on CFHash while representing a
                    # different AX object.  Exact CFEqual-style identity must
                    # still reject it.
                    identity_token=501,
                    element_identity=FakeAccessibilityIdentity("replacement"),
                ),),
            )
            worker.semantics_lookup = lambda point: replaced_identity_semantics
            changed_identity = worker.revalidate_before_action(result)
        finally:
            worker.close()

        self.assertEqual(unchanged.status, "ready")
        self.assertEqual(changed.status, "rejected")
        self.assertEqual(changed_state.status, "rejected")
        self.assertEqual(changed_identity.status, "rejected")

    def test_second_file_open_click_allows_only_selection_state_change(self):
        capture = make_capture(captured_at=time.monotonic())
        candidate = make_candidate(capture)

        def file_semantics(
            *,
            name="보고서.pdf",
            row_role="AXRow",
            enabled=True,
            selected=False,
            row_identity="file-row",
        ):
            nodes = (
                sa.AccessibilityNodeSemantics(
                    ("AXStaticText",),
                    (name,),
                    identity_token=601,
                    element_identity=FakeAccessibilityIdentity("file-label"),
                ),
                sa.AccessibilityNodeSemantics(
                    (row_role,),
                    (),
                    (("AXEnabled", enabled), ("AXSelected", selected)),
                    identity_token=602,
                    element_identity=FakeAccessibilityIdentity(row_identity),
                ),
                sa.AccessibilityNodeSemantics(
                    ("AXOutline",),
                    ("Files",),
                    identity_token=603,
                    element_identity=FakeAccessibilityIdentity("file-list"),
                ),
                sa.AccessibilityNodeSemantics(
                    ("AXWindow",),
                    ("Downloads",),
                    identity_token=604,
                    element_identity=FakeAccessibilityIdentity("finder-window"),
                ),
            )
            return sa.AccessibilitySemantics(
                "ok",
                ("AXStaticText", row_role, "AXOutline", "AXWindow"),
                (name, "Files", "Downloads"),
                10,
                nodes,
                "com.apple.finder",
            )

        original_semantics = file_semantics(selected=False)
        result = sa.ScreenAssistantResult(
            1,
            "ready",
            "보고서.pdf",
            time.monotonic(),
            make_observation(capture, candidate),
            make_plan(),
            candidate,
            "보고서.pdf 열어줘",
            original_semantics,
        )
        capture_provider = mock.Mock()
        capture_provider.window_identity_fn = lambda point: (10, 20)
        worker = sa.ScreenAssistantWorker(
            FakePlanner(),
            capture=capture_provider,
            detector=FakeDetector(),
            semantics_lookup=lambda point: file_semantics(selected=True),
            hover_settle_seconds=0,
        )
        try:
            selected = worker.revalidate_before_second_file_open_click(result)
            changed_cases = {
                "name": file_semantics(name="급여.xlsx", selected=True),
                "role": file_semantics(row_role="AXCell", selected=True),
                "disabled": file_semantics(enabled=False, selected=True),
                "identity": file_semantics(
                    selected=True,
                    row_identity="replacement-row",
                ),
                "not_selected": file_semantics(selected=False),
            }
            rejected = {}
            for case, semantics in changed_cases.items():
                worker.semantics_lookup = lambda point, value=semantics: value
                rejected[case] = worker.revalidate_before_second_file_open_click(
                    result
                )
            capture_provider.window_identity_fn = lambda point: (10, 999)
            rejected["window"] = (
                worker.revalidate_before_second_file_open_click(result)
            )
        finally:
            worker.close()

        self.assertEqual(selected.status, "ready")
        for case, checked in rejected.items():
            with self.subTest(case=case):
                self.assertEqual(checked.status, "rejected")
                self.assertIsNone(checked.candidate)


if __name__ == "__main__":
    unittest.main()
