import ctypes
import unittest
from unittest import mock

import screen_assistant as sa
import trajectory_assistant as trajectory


class VoiceWindowCommandParserTests(unittest.TestCase):
    def test_deictic_current_app_quit_phrases_are_deterministic(self):
        for command in (
            "현재 화면에 있는 프로그램 꺼줘",
            "지금 보고 있는 앱 종료해줘",
            "사용 중인 프로그램 닫아줘",
        ):
            with self.subTest(command=command):
                shortcut = sa.parse_voice_shortcut(command)
                self.assertEqual(
                    shortcut,
                    sa.VoiceShortcut(
                        sa.VoiceShortcutKind.QUIT_CURRENT_APP,
                        ("command", "q"),
                    ),
                )
                self.assertEqual(
                    sa.route_voice_text(command, assistant_enabled=True),
                    sa.VoiceRoute.SHORTCUT,
                )

    def test_deictic_current_app_quit_rejects_broad_or_ui_target_phrases(self):
        for command in (
            "현재 화면에 있는 모든 프로그램 꺼줘",
            "현재 화면에 있는 전체 앱 종료해줘",
            "현재 화면에 있는 종료 버튼 눌러줘",
            "사용 중인 프로그램 종료 버튼 눌러줘",
        ):
            with self.subTest(command=command):
                self.assertIsNone(sa.parse_voice_shortcut(command))

    def test_natural_named_and_deictic_folder_close_requests(self):
        cases = {
            "무제 폴더를 꺼 주라고": "무제폴더",
            "무제 폴더를 꺼 달라고": "무제폴더",
            "제 폴더 꺼줘": "제폴더",
        }

        for command, expected_target in cases.items():
            with self.subTest(command=command):
                shortcut = sa.parse_voice_shortcut(command)
                self.assertIsNotNone(shortcut)
                self.assertEqual(
                    shortcut.kind,
                    sa.VoiceShortcutKind.CLOSE_CURRENT_WINDOW,
                )
                self.assertEqual(shortcut.target, expected_target)
                self.assertEqual(
                    sa.route_voice_text(command, assistant_enabled=True),
                    sa.VoiceRoute.SHORTCUT,
                )

    def test_one_edit_asr_recovery_is_limited_to_complete_folder_titles(self):
        self.assertTrue(
            sa._voice_window_title_one_edit_match("제 폴더", "무제 폴더")
        )
        self.assertFalse(
            sa._voice_window_title_one_edit_match("제 폴더", "다운로드")
        )
        self.assertFalse(
            sa._voice_window_title_one_edit_match("ChatGPT", "ChatGTP")
        )

    def test_window_minimize_positive_phrases(self):
        cases = {
            "ChatGPT 어플 바탕화면으로 줄여줘": "chatgpt",
            "코덱스 바탕화면으로 내려줘": "코덱스",
            "Finder 창 최소화해 달라고": "finder",
            "현재 창 최소화해줘": "",
        }

        for command, expected_target in cases.items():
            with self.subTest(command=command):
                shortcut = sa.parse_voice_shortcut(command)
                self.assertIsNotNone(shortcut)
                self.assertEqual(
                    shortcut.kind,
                    sa.VoiceShortcutKind.MINIMIZE_WINDOW,
                )
                self.assertEqual(shortcut.target, expected_target)

    def test_window_minimize_rejects_broad_or_unrelated_phrases(self):
        for command in (
            "모든 앱 최소화해줘",
            "전체 창 바탕화면으로 내려줘",
            "전부 프로그램 독으로 내려줘",
            "바탕화면 보여줘",
            "ChatGPT 어플 설명해줘",
            "창 크기 줄여줘",
        ):
            with self.subTest(command=command):
                self.assertIsNone(sa.parse_voice_shortcut(command))


class _FakeCoreFoundation:
    @staticmethod
    def CFEqual(left, right):
        def pointer_value(value):
            if isinstance(value, ctypes.c_void_p):
                return value.value
            return int(value)

        return pointer_value(left) == pointer_value(right)


class _FakeAccessibilityAPI:
    def __init__(self):
        self.created_application_pids = []

    @staticmethod
    def AXIsProcessTrusted():
        return True

    def AXUIElementCreateApplication(self, pid):
        self.created_application_pids.append(int(pid))
        return 101


class _FakeAccessibilityLibraries:
    APPLICATION = 101
    WINDOW = 201
    MINIMIZE_BUTTON = 301

    def __init__(self):
        self.ax = _FakeAccessibilityAPI()
        self.cf = _FakeCoreFoundation()
        self.attribute_reads = []
        self.performed_actions = []
        self.released = []

    def set_messaging_timeout(self, element, seconds=0.25):
        del element, seconds

    def copy_attribute(self, element, attribute):
        key = (int(element), str(attribute))
        self.attribute_reads.append(key)
        values = {
            (self.APPLICATION, "AXMainWindow"): self.WINDOW,
            (self.WINDOW, "AXMinimizeButton"): self.MINIMIZE_BUTTON,
        }
        return values.get(key)

    @staticmethod
    def copy_element_array(element, attribute, limit):
        del element, attribute, limit
        return []

    def copy_string_attribute(self, element, attribute):
        values = {
            (self.WINDOW, "AXTitle"): "ChatGPT",
            (self.MINIMIZE_BUTTON, "AXRole"): "AXButton",
            (self.MINIMIZE_BUTTON, "AXSubrole"): "AXMinimizeButton",
        }
        return values.get((int(element), str(attribute)))

    def copy_boolean_attribute(self, element, attribute):
        values = {
            (self.WINDOW, "AXMinimized"): False,
            (self.MINIMIZE_BUTTON, "AXEnabled"): True,
        }
        return values.get((int(element), str(attribute)))

    def copy_action_names(self, element):
        if int(element) == self.MINIMIZE_BUTTON:
            return ("AXPress",)
        return ()

    def perform_action(self, element, action):
        self.performed_actions.append((int(element), str(action)))
        return 0

    def release(self, element):
        self.released.append(int(element))


class ApplicationWindowMinimizeTests(unittest.TestCase):
    def test_named_running_app_uses_only_ax_minimize_button_press(self):
        libraries = _FakeAccessibilityLibraries()
        running_records = (
            (900, "ChatGPT", "com.openai.chat"),
            (901, "Codex", "com.openai.codex"),
        )

        with (
            mock.patch.object(
                sa,
                "frontmost_application_pid",
                return_value=42,
            ) as frontmost_pid,
            mock.patch.object(
                sa,
                "_running_application_records",
                return_value=running_records,
            ) as records,
            mock.patch.object(
                sa,
                "_accessibility_libraries",
                return_value=libraries,
            ),
            mock.patch.object(
                sa.pyautogui,
                "moveTo",
                side_effect=AssertionError("coordinate move is forbidden"),
            ) as move_to,
            mock.patch.object(
                sa.pyautogui,
                "click",
                side_effect=AssertionError("coordinate click is forbidden"),
            ) as click,
        ):
            minimized, detail = sa.perform_application_window_minimize(
                42,
                "ChatGPT",
            )

        self.assertTrue(minimized)
        self.assertEqual(detail, "ChatGPT 최소화")
        self.assertEqual(
            libraries.ax.created_application_pids,
            [900],
        )
        self.assertIn(
            (
                _FakeAccessibilityLibraries.WINDOW,
                "AXMinimizeButton",
            ),
            libraries.attribute_reads,
        )
        self.assertEqual(
            libraries.performed_actions,
            [
                (
                    _FakeAccessibilityLibraries.MINIMIZE_BUTTON,
                    "AXPress",
                )
            ],
        )
        self.assertGreaterEqual(frontmost_pid.call_count, 2)
        records.assert_called_once_with()
        move_to.assert_not_called()
        click.assert_not_called()


class FinderActivationRegressionTests(unittest.TestCase):
    @staticmethod
    def finder_candidate(actions):
        node = sa.AccessibilityNodeSemantics(
            roles=("AXImage",),
            labels=("무제 폴더",),
            identity_token=71,
            actions=tuple(actions),
        )
        semantics = sa.AccessibilitySemantics(
            "ok",
            roles=node.roles,
            labels=node.labels,
            owner_pid=10,
            nodes=(node,),
            owner_bundle_id="com.apple.finder",
        )
        return sa.UiCandidate(
            candidate_id="A01",
            bbox_px=(80, 80, 40, 40),
            center_px=(100.0, 100.0),
            center_screen=(100.0, 100.0),
            source="accessibility",
            roles=node.roles,
            labels=node.labels,
            actions=tuple(actions),
            semantics=semantics,
        )

    def test_finder_axopen_only_falls_back_to_native_double_click(self):
        candidate = self.finder_candidate(("AXOpen",))

        self.assertEqual(
            sa.activation_for_candidate("무제 폴더 열어줘", candidate),
            ("double_click", ""),
        )

    def test_finder_axconfirm_remains_direct_accessibility_action(self):
        for actions in (("AXConfirm",), ("AXOpen", "AXConfirm")):
            with self.subTest(actions=actions):
                candidate = self.finder_candidate(actions)
                self.assertEqual(
                    sa.activation_for_candidate(
                        "무제 폴더 열어줘",
                        candidate,
                    ),
                    ("accessibility", "AXConfirm"),
                )


class TrajectoryVoiceIntentTests(unittest.TestCase):
    def test_play_command_is_not_reduced_to_generic_activation(self):
        parsed = trajectory.parse_short_command("YouTube 재생해줘")

        self.assertEqual(parsed.action, "play")
        self.assertEqual(parsed.normalized_target, "youtube")

    def test_playlist_open_prefers_terminal_open_action(self):
        parsed = trajectory.parse_short_command(
            "YouTube 재생 목록 열어줘"
        )

        self.assertEqual(parsed.action, "open")
        self.assertEqual(parsed.normalized_target, "youtube 재생 목록")


if __name__ == "__main__":
    unittest.main()
