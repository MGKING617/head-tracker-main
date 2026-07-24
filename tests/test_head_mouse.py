import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

import head_mouse
import screen_assistant as sa


def make_frame(
    control_point=(0.50, 0.50),
    face_center=(0.50, 0.50),
    bounding_box=(0.30, 0.20, 0.40, 0.50),
    *,
    left_eye=0.30,
    right_eye=0.30,
    mouth_roundness=0.25,
    mouth_width=0.40,
    left_brow_gap=0.10,
    right_brow_gap=0.10,
):
    return head_mouse.FaceGestureFrame(
        face_center=np.array(face_center, dtype=float),
        control_point=np.array(control_point, dtype=float),
        bounding_box=bounding_box,
        left_eye=left_eye,
        right_eye=right_eye,
        mouth_roundness=mouth_roundness,
        mouth_width=mouth_width,
        left_brow_gap=left_brow_gap,
        right_brow_gap=right_brow_gap,
    )


class FakeMouse:
    def __init__(self):
        self.position_value = (200, 100)
        self.moves = []
        self.clicks = 0
        self.click_points = []
        self.double_click_states = []
        self.downs = 0
        self.ups = 0
        self.scrolls = []

    def position(self):
        return self.position_value

    def move_to(self, x, y):
        self.moves.append((x, y))
        self.position_value = (x, y)
        return True

    def click(self):
        self.clicks += 1
        return True

    def click_at(self, x, y):
        self.clicks += 1
        self.click_points.append((x, y))
        self.position_value = (x, y)
        return True

    def double_click_phase_at(self, x, y, click_state):
        self.clicks += 1
        self.click_points.append((x, y))
        self.double_click_states.append(click_state)
        self.position_value = (x, y)
        return True

    def mouse_down(self):
        self.downs += 1

    def mouse_up(self):
        self.ups += 1

    def scroll(self, ticks):
        self.scrolls.append(ticks)


def make_pyautogui_mouse(stop_event):
    """Use a deterministic granted TCC boundary in PyAutoGUI unit tests."""
    return head_mouse.PyAutoGuiMouse(
        stop_event,
        post_event_access_check=lambda: True,
    )


def make_gestures(
    mouse=None,
    voice_enabled=True,
    profile_store=None,
    voice_eye_hold_seconds=head_mouse.DEFAULT_VOICE_EYE_HOLD_SECONDS,
):
    return head_mouse.GestureController(
        mouse or FakeMouse(),
        vertical_gain=1.0,
        down_gain=1.6,
        scroll_deadzone=0.012,
        face_loss_pause=2.0,
        voice_enabled=voice_enabled,
        profile_store=profile_store,
        voice_eye_hold_seconds=voice_eye_hold_seconds,
    )


def finish_initial_calibration(gestures, start=0.0):
    update = None
    for index in range(24):
        update = gestures.update(make_frame(), start + index / 30.0)
    if update.calibration_result is not None:
        cursor = head_mouse.CursorController(
            1920,
            1080,
            1.3,
            0.85,
            gestures.mouse,
            gestures.profile_store,
            1.0,
            1.6,
            0.010,
            0.008,
        )
        head_mouse.commit_calibration_profile(
            update.calibration_result,
            gestures.profile_store,
            gestures,
            cursor,
        )
    return update


class ComputerAgentCursorGateTests(unittest.TestCase):
    def test_cleanup_latch_and_property_errors_block_head_cursor(self):
        agent = mock.Mock()
        agent.cursor_output_paused = True
        self.assertTrue(head_mouse.computer_agent_blocks_cursor(agent))
        type(agent).cursor_output_paused = mock.PropertyMock(
            side_effect=RuntimeError("state unavailable")
        )
        self.assertTrue(head_mouse.computer_agent_blocks_cursor(agent))
        self.assertFalse(head_mouse.computer_agent_blocks_cursor(None))

    def test_gesture_side_effect_checks_live_agent_gate_before_click(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        gestures.triple_quick_blink.update = mock.Mock(
            return_value="click"
        )
        gate = mock.Mock(return_value=False)

        update = gestures.update(
            make_frame(),
            1.0,
            external_action_allowed=gate,
        )

        self.assertTrue(update.allow_external_actions)
        self.assertGreaterEqual(gate.call_count, 1)
        self.assertEqual(mouse.clicks, 0)
        self.assertNotIn("LEFT CLICK", update.events)


class PublicVoiceLogPrivacyTests(unittest.TestCase):
    def test_status_and_transcript_redact_common_secret_shapes(self):
        values = (
            "OTP 123456 입력 완료",
            "123456789",
            "4111 1111 1111 1111",
            "sk-test_abcdefghijklmnopqrstuvwxyz",
            "abcdefghijklmnopqrstuvwxyz012345",
        )
        for value in values:
            with self.subTest(value=value):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    head_mouse.print_voice_status("명령 완료", value)
                    head_mouse.print_voice_transcript(value)
                rendered = output.getvalue()
                self.assertNotIn(value, rendered)
                self.assertIn("민감 내용 숨김", rendered)

    def test_four_digit_year_remains_visible(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            head_mouse.print_voice_status("명령 완료", "2026 보고서 열기")
        self.assertIn("2026 보고서 열기", output.getvalue())


class ScreenSizeResolutionTests(unittest.TestCase):
    @staticmethod
    def _screen(width, height):
        screen = mock.Mock()
        screen.frame.return_value = mock.Mock(
            size=mock.Mock(width=width, height=height)
        )
        return screen

    def test_positive_pyautogui_primary_size_is_used(self):
        appkit = mock.Mock()
        with mock.patch.object(
            head_mouse.pyautogui, "size", return_value=(1920, 1080)
        ), mock.patch.object(head_mouse, "NSScreen", appkit):
            self.assertEqual(head_mouse.resolve_screen_size(), (1920, 1080))

        appkit.mainScreen.assert_not_called()

    def test_zero_primary_size_uses_appkit_logical_size(self):
        appkit_screen = self._screen(1512.0, 982.0)
        appkit = mock.Mock()
        appkit.mainScreen.return_value = appkit_screen
        with mock.patch.object(
            head_mouse.pyautogui, "size", return_value=(0, 0)
        ), mock.patch.object(head_mouse, "NSScreen", appkit):
            self.assertEqual(head_mouse.resolve_screen_size(), (1512, 982))

    def test_all_invalid_screen_sizes_fail_safe(self):
        invalid_screen = self._screen(0, float("nan"))
        appkit = mock.Mock()
        appkit.mainScreen.return_value = invalid_screen
        with mock.patch.object(
            head_mouse.pyautogui, "size", return_value=(0, 0)
        ), mock.patch.object(head_mouse, "NSScreen", appkit):
            with self.assertRaisesRegex(
                head_mouse.ScreenSizeUnavailable,
                "화면 크기 확인 실패 · 커서 제어 차단",
            ):
                head_mouse.resolve_screen_size()


class RuntimePathTests(unittest.TestCase):
    def test_packaged_runtime_state_uses_application_support(self):
        expected = Path(
            "/Users/test/Library/Application Support/HeadMouse"
        )
        with (
            mock.patch.object(
                head_mouse.sys,
                "frozen",
                True,
                create=True,
            ),
            mock.patch.object(
                head_mouse,
                "app_support_directory",
                return_value=expected,
            ) as app_support,
        ):
            state_directory = head_mouse.runtime_state_directory()

        self.assertEqual(state_directory, expected)
        app_support.assert_called_once_with()

    def test_source_runtime_state_stays_next_to_head_mouse_module(self):
        module_path = Path("/tmp/head-mouse-source/head_mouse.py")
        with (
            mock.patch.object(
                head_mouse.sys,
                "frozen",
                False,
                create=True,
            ),
            mock.patch.object(
                head_mouse,
                "__file__",
                str(module_path),
            ),
            mock.patch.object(
                head_mouse,
                "app_support_directory",
                side_effect=AssertionError(
                    "source mode must not use Application Support"
                ),
            ),
        ):
            state_directory = head_mouse.runtime_state_directory()

        self.assertEqual(state_directory, module_path.resolve().parent)


class DoctorTests(unittest.TestCase):
    def test_doctor_reports_ready_components_in_korean(self):
        args = head_mouse.parse_args(["--doctor", "--screen-assistant"])
        helper = mock.Mock()
        helper.is_file.return_value = True
        lines = []
        permissions = head_mouse.MacOSPermissionPreflight(
            screen_capture=True,
            accessibility=True,
            listen_events=True,
            post_events=True,
        )
        with mock.patch.object(head_mouse.os, "access", return_value=True):
            exit_code = head_mouse.run_doctor(
                args,
                permission_probe=lambda: permissions,
                ollama_probe=lambda url, model: (
                    True,
                    f"{model} · vision 준비",
                ),
                helper_path=helper,
                python_executable="/usr/bin/python3",
                output=lines.append,
            )

        self.assertEqual(exit_code, 0)
        report = "\n".join(lines)
        self.assertIn("[정보] Python 실행 파일: /usr/bin/python3", report)
        self.assertIn("[정상] 화면 기록: 허용", report)
        self.assertIn("[정상] 손쉬운 사용: 허용", report)
        self.assertIn("[정상] 입력 모니터링: 허용", report)
        self.assertIn("[정상] 마우스·키보드 입력 합성: 허용", report)
        self.assertIn("[정상] 음성 도우미:", report)
        self.assertIn("[정상] Ollama: qwen3-vl:4b · vision 준비", report)
        self.assertIn("[결과] 준비 완료", report)

    def test_doctor_reports_actionable_failures_and_unknown_api(self):
        args = head_mouse.parse_args(["--doctor", "--screen-assistant"])
        helper = mock.Mock()
        helper.is_file.return_value = False
        lines = []
        permissions = head_mouse.MacOSPermissionPreflight(
            screen_capture=False,
            accessibility=False,
            listen_events=None,
            post_events=False,
        )
        exit_code = head_mouse.run_doctor(
            args,
            permission_probe=lambda: permissions,
            ollama_probe=lambda url, model: (
                False,
                "Ollama 연결 실패",
            ),
            helper_path=helper,
            python_executable="/tmp/head-mouse-python",
            output=lines.append,
        )

        self.assertEqual(exit_code, 1)
        report = "\n".join(lines)
        self.assertIn("[조치 필요] 화면 기록: 허용 안 됨", report)
        self.assertIn("[조치 필요] 손쉬운 사용: 허용 안 됨", report)
        self.assertIn("[확인 불가] 입력 모니터링:", report)
        self.assertIn("[조치 필요] 마우스·키보드 입력 합성:", report)
        self.assertIn("[조치 필요] 음성 도우미:", report)
        self.assertIn("[조치 필요] Ollama: Ollama 연결 실패", report)
        self.assertIn("[결과] 조치 필요", report)

    def test_ax_only_doctor_does_not_require_screen_recording_or_ollama(self):
        args = head_mouse.parse_args(["--doctor", "--ax-intent-only"])
        helper = mock.Mock()
        helper.is_file.return_value = True
        lines = []
        permissions = head_mouse.MacOSPermissionPreflight(
            screen_capture=False,
            accessibility=True,
            listen_events=True,
            post_events=True,
        )
        ollama_probe = mock.Mock(side_effect=AssertionError("Ollama called"))
        with mock.patch.object(head_mouse.os, "access", return_value=True):
            exit_code = head_mouse.run_doctor(
                args,
                permission_probe=lambda: permissions,
                ollama_probe=ollama_probe,
                helper_path=helper,
                python_executable="/usr/bin/python3",
                output=lines.append,
            )
        self.assertEqual(exit_code, 0)
        report = "\n".join(lines)
        self.assertIn("화면 기록: AX 전용 모드에서는 불필요", report)
        self.assertIn("Ollama: AX 전용 모드에서는 불필요", report)
        ollama_probe.assert_not_called()

    def test_no_voice_doctor_keeps_text_command_agent_checks(self):
        args = head_mouse.parse_args(["--doctor", "--no-voice"])
        helper = mock.Mock(side_effect=AssertionError("helper inspected"))
        ollama_probe = mock.Mock(return_value=(True, "qwen3-vl:4b · vision"))
        lines = []
        exit_code = head_mouse.run_doctor(
            args,
            permission_probe=lambda: head_mouse.MacOSPermissionPreflight(
                True, True, True, True
            ),
            ollama_probe=ollama_probe,
            helper_path=helper,
            output=lines.append,
        )

        self.assertEqual(exit_code, 0)
        report = "\n".join(lines)
        self.assertIn("[정상] 화면 기록: 허용", report)
        self.assertIn("[정상] 손쉬운 사용: 허용", report)
        self.assertIn("--no-voice 모드에서는 불필요", report)
        self.assertIn("[정상] Ollama:", report)
        ollama_probe.assert_called_once()

    def test_screen_assistant_permission_warning_lists_only_denied_checks(self):
        warning = head_mouse.screen_assistant_permission_warning(
            head_mouse.MacOSPermissionPreflight(
                screen_capture=False,
                accessibility=True,
                listen_events=False,
                post_events=False,
            )
        )

        self.assertIsNotNone(warning)
        self.assertIn("화면 기록", warning)
        self.assertIn("손쉬운 사용(입력 합성)", warning)
        self.assertIn("입력 모니터링", warning)
        self.assertIn("--doctor", warning)

    def test_screen_assistant_permission_warning_is_none_when_ready(self):
        self.assertIsNone(
            head_mouse.screen_assistant_permission_warning(
                head_mouse.MacOSPermissionPreflight(True, True, True, True)
            )
        )

    def test_permission_request_deduplicates_accessibility_prompt(self):
        screen_request = mock.Mock()
        post_request = mock.Mock()
        listen_request = mock.Mock()
        requested = head_mouse.request_macos_control_permissions(
            head_mouse.MacOSPermissionPreflight(False, False, False, False),
            require_screen_capture=True,
            screen_request=screen_request,
            post_request=post_request,
            listen_request=listen_request,
        )

        self.assertEqual(
            requested,
            ("화면 기록", "손쉬운 사용", "입력 모니터링"),
        )
        screen_request.assert_called_once_with()
        post_request.assert_called_once_with()
        listen_request.assert_called_once_with()

    def test_runtime_permission_gate_requests_and_reports_denials(self):
        args = head_mouse.parse_args([])
        permissions = head_mouse.MacOSPermissionPreflight(
            screen_capture=False,
            accessibility=False,
            listen_events=False,
            post_events=False,
        )
        requester = mock.Mock(return_value=("손쉬운 사용", "입력 모니터링"))
        lines = []
        ready = head_mouse.ensure_runtime_control_permissions(
            args,
            permission_probe=lambda: permissions,
            permission_request=requester,
            output=lines.append,
            python_executable="/tmp/no-python-app/python",
        )

        self.assertFalse(ready)
        requester.assert_called_once_with(
            permissions,
            require_screen_capture=True,
            require_accessibility=True,
        )
        report = "\n".join(lines)
        self.assertIn("[권한 필요]", report)
        self.assertIn("손쉬운 사용(대상 확인)", report)
        self.assertIn("입력 모니터링(전역 비상키)", report)
        self.assertIn("화면 기록", report)
        self.assertIn("python -u head_mouse.py", report)

    def test_runtime_permission_gate_does_not_request_when_ready(self):
        args = head_mouse.parse_args([])
        requester = mock.Mock()
        ready = head_mouse.ensure_runtime_control_permissions(
            args,
            permission_probe=lambda: head_mouse.MacOSPermissionPreflight(
                True, True, True, True
            ),
            permission_request=requester,
        )

        self.assertTrue(ready)
        requester.assert_not_called()

    def test_main_doctor_bypasses_camera_initialization(self):
        with mock.patch.object(
            head_mouse, "run_doctor", return_value=7
        ) as doctor, mock.patch.object(head_mouse, "BuiltInCamera") as camera:
            exit_code = head_mouse.main(["--doctor"])

        self.assertEqual(exit_code, 7)
        doctor.assert_called_once()
        camera.assert_not_called()

    def test_main_permission_denial_bypasses_camera_initialization(self):
        instance_lock = mock.Mock()
        instance_lock.acquire_with_retry.return_value = True
        with (
            mock.patch.object(
                head_mouse,
                "ExclusiveProcessLock",
                return_value=instance_lock,
            ),
            mock.patch.object(
                head_mouse,
                "ensure_runtime_control_permissions",
                return_value=False,
            ) as permission_gate,
            mock.patch.object(head_mouse, "BuiltInCamera") as camera,
            mock.patch.object(head_mouse, "PyAutoGuiMouse") as mouse,
            mock.patch.object(
                head_mouse, "create_voice_dictation"
            ) as voice,
            mock.patch.object(
                head_mouse, "VisionGestureAnalyzer"
            ) as analyzer,
        ):
            exit_code = head_mouse.main([])

        self.assertEqual(exit_code, 2)
        permission_gate.assert_called_once()
        camera.assert_not_called()
        mouse.assert_not_called()
        voice.assert_not_called()
        analyzer.assert_not_called()
        instance_lock.close.assert_called_once_with()

    def test_ollama_doctor_probe_checks_vision_capability(self):
        client = mock.Mock()
        with mock.patch.object(
            head_mouse, "OllamaVisionClient", return_value=client
        ):
            ready, detail = head_mouse.check_ollama_vision_ready(
                "http://127.0.0.1:11434",
                "qwen3-vl:4b",
            )

        self.assertTrue(ready)
        self.assertIn("vision 준비", detail)
        client.begin_request.assert_called_once_with()
        client._ensure_vision_model.assert_called_once_with()


class CalibrationTests(unittest.TestCase):
    def test_median_of_24_control_points(self):
        frames = [make_frame((index / 100.0, index / 200.0)) for index in range(24)]
        center = head_mouse.median_control_point(frames)
        np.testing.assert_allclose(center, [0.115, 0.0575])

    def test_median_resists_one_large_outlier(self):
        frames = [make_frame((0.50, 0.50)) for _ in range(23)]
        frames.append(make_frame((1.0, 0.0)))
        np.testing.assert_allclose(head_mouse.median_control_point(frames), [0.50, 0.50])

    def test_23_samples_do_not_complete_calibration(self):
        accumulator = head_mouse.CalibrationAccumulator()
        result = None
        for _ in range(23):
            result = accumulator.add(make_frame())
        self.assertIsNone(result)
        self.assertEqual(accumulator.progress, 23)

    def test_24th_sample_commits_center_and_baseline_candidate(self):
        accumulator = head_mouse.CalibrationAccumulator()
        attempt = None
        for _ in range(24):
            attempt = accumulator.add(make_frame((0.48, 0.52)))
        self.assertIsNotNone(attempt)
        self.assertFalse(attempt.unstable)
        np.testing.assert_allclose(attempt.result.center, [0.48, 0.52])
        np.testing.assert_allclose(
            attempt.result.gesture_baseline,
            [0.30, 0.30, 0.25, 0.40, 0.10, 0.10],
        )

    def test_live_center_and_baseline_replace_as_one_shared_profile(self):
        mouse = FakeMouse()
        store = head_mouse.CalibrationProfileStore()
        old = head_mouse.CalibrationResult(
            np.array([0.40, 0.40]),
            np.array([0.20, 0.20, 0.20, 0.30, 0.08, 0.08]),
        )
        store.commit(old)
        gestures = make_gestures(mouse, profile_store=store)
        cursor = head_mouse.CursorController(
            1920, 1080, 1.8, 0.75, mouse, store, 1.0, 1.6, 0.007, 0.004
        )
        cursor.finish_profile_commit(old, cursor.prepare_profile_commit(old))

        update = None
        for _ in range(23):
            update = gestures.update(make_frame((0.52, 0.54)), 1.0)
        self.assertIs(store.active, old)
        self.assertIsNone(update.calibration_result)
        update = gestures.update(make_frame((0.52, 0.54)), 1.1)
        self.assertIs(store.active, old)
        self.assertIsNotNone(update.calibration_result)

        head_mouse.commit_calibration_profile(
            update.calibration_result, store, gestures, cursor
        )
        self.assertIs(store.active, update.calibration_result)
        self.assertIs(cursor.center, store.active.center)
        self.assertIs(gestures.baseline, store.active.gesture_baseline)
        self.assertTrue(gestures.armed)

    def test_failed_cursor_preparation_preserves_old_profile(self):
        class PositionFailureMouse(FakeMouse):
            def position(self):
                raise RuntimeError("position unavailable")

        mouse = PositionFailureMouse()
        store = head_mouse.CalibrationProfileStore()
        old = head_mouse.CalibrationResult(
            np.array([0.40, 0.40]),
            np.array([0.20, 0.20, 0.20, 0.30, 0.08, 0.08]),
        )
        candidate = head_mouse.CalibrationResult(
            np.array([0.55, 0.55]),
            np.array([0.30, 0.30, 0.25, 0.40, 0.10, 0.10]),
        )
        store.commit(old)
        gestures = make_gestures(mouse, profile_store=store)
        cursor = head_mouse.CursorController(
            1920, 1080, 1.8, 0.75, mouse, store, 1.0, 1.6, 0.007, 0.004
        )
        with self.assertRaises(RuntimeError):
            head_mouse.commit_calibration_profile(candidate, store, gestures, cursor)
        self.assertIs(store.active, old)

    def test_c_without_current_face_preserves_existing_center(self):
        mouse = FakeMouse()
        store = head_mouse.CalibrationProfileStore()
        existing = head_mouse.CalibrationResult(
            np.array([0.40, 0.60]),
            np.array([0.30, 0.30, 0.25, 0.40, 0.10, 0.10]),
        )
        store.commit(existing)
        cursor = head_mouse.CursorController(
            1920, 1080, 1.8, 0.75, mouse, store, 1.0, 1.6, 0.007, 0.004
        )
        before = cursor.center.copy()
        gestures = make_gestures(mouse, profile_store=store)
        self.assertFalse(gestures.start_calibration(False))
        np.testing.assert_array_equal(cursor.center, before)
        self.assertIn("face not found", gestures.status_message)

    def test_unstable_calibration_does_not_produce_center(self):
        accumulator = head_mouse.CalibrationAccumulator(max_central_range=0.01)
        attempt = None
        for index in range(24):
            attempt = accumulator.add(make_frame((0.40 + index * 0.005, 0.50)))
        self.assertTrue(attempt.unstable)
        self.assertIsNone(attempt.result)
        self.assertEqual(accumulator.progress, 0)

    def test_face_loss_during_recalibration_discards_partial_samples(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        existing_profile = gestures.profile_store.active
        self.assertTrue(gestures.start_calibration(True))
        for index in range(10):
            gestures.update(make_frame(), 1.0 + index / 30.0)
        self.assertEqual(gestures.calibration_progress, 10)

        gestures.face_missing(1.5)
        self.assertEqual(gestures.calibration_progress, 0)
        self.assertIs(gestures.profile_store.active, existing_profile)
        for index in range(17):
            update = gestures.update(make_frame(), 2.0 + index / 30.0)
        self.assertIsNone(update.calibration_result)
        self.assertIs(gestures.profile_store.active, existing_profile)


class FaceContinuityTests(unittest.TestCase):
    def test_fresh_newest_fifo_result_covers_stale_oldest_without_losing_edges(self):
        oldest = head_mouse.AnalysisResult(make_frame(), 9.70)
        newest = head_mouse.AnalysisResult(make_frame(), 9.96)
        self.assertTrue(
            head_mouse.newer_queued_face_is_fresh(
                oldest,
                newest,
                now=10.0,
                max_gap=0.25,
            )
        )
        self.assertFalse(
            head_mouse.newer_queued_face_is_fresh(
                oldest,
                head_mouse.AnalysisResult(None, 9.96),
                now=10.0,
                max_gap=0.25,
            )
        )

    def test_double_click_grace_defers_generic_expiry_but_not_new_face_loss(self):
        self.assertTrue(
            head_mouse.pending_double_click_grace_is_active(
                10.07,
                10.16,
                None,
                9.80,
                10.08,
            )
        )
        self.assertFalse(
            head_mouse.pending_double_click_grace_is_active(
                10.07,
                10.16,
                head_mouse.AnalysisResult(None, 10.06),
                9.80,
                10.08,
            )
        )

    def test_pending_newer_vision_result_overrides_cached_face_state(self):
        gate = head_mouse.FaceContinuityGate(max_gap=0.25)
        cached_frame = make_frame()
        gate.observe(10.0, 10.0, True)

        self.assertFalse(
            head_mouse.latest_available_face_is_fresh(
                cached_frame,
                gate,
                head_mouse.AnalysisResult(None, 10.05),
                10.06,
            )
        )
        self.assertTrue(
            head_mouse.latest_available_face_is_fresh(
                cached_frame,
                gate,
                head_mouse.AnalysisResult(make_frame(), 10.05),
                10.06,
            )
        )
        self.assertTrue(
            head_mouse.latest_available_face_is_fresh(
                cached_frame,
                gate,
                head_mouse.AnalysisResult(None, 9.90),
                10.06,
            )
        )
        self.assertFalse(
            head_mouse.latest_available_face_is_fresh(
                cached_frame,
                gate,
                head_mouse.AnalysisResult(make_frame(), 10.05),
                10.31,
            )
        )

    def test_fresh_face_expires_after_quarter_second_gap(self):
        gate = head_mouse.FaceContinuityGate(max_gap=0.25)
        self.assertFalse(gate.observe(10.0, 10.0, True))
        self.assertTrue(gate.is_fresh(10.25))
        self.assertTrue(gate.expire(10.251))
        self.assertFalse(gate.is_fresh(10.251))

    def test_successful_but_late_face_is_marked_stale(self):
        gate = head_mouse.FaceContinuityGate(max_gap=0.25)

        self.assertFalse(gate.observe(10.0, 10.251, True))

        self.assertTrue(gate.last_observation_stale)
        self.assertFalse(gate.face_valid)
        self.assertFalse(gate.is_fresh(10.251))

    def test_capture_gap_resets_primed_hold_before_reacquisition(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        raised_brows = make_frame(left_brow_gap=0.20, right_brow_gap=0.20)
        gate = head_mouse.FaceContinuityGate(max_gap=0.25)
        gate.observe(1.0, 1.0, True)
        gestures.update(raised_brows, 1.0)

        self.assertTrue(gate.observe(1.60, 1.60, True))
        gestures.face_missing(1.60)
        update = gestures.update(raised_brows, 1.60)

        self.assertEqual(update.events, [])
        self.assertEqual(mouse.downs, 0)
        self.assertEqual(gestures.control_state, gestures.RECOVERING)

    def test_stale_face_cannot_start_calibration(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        existing_profile = gestures.profile_store.active
        gate = head_mouse.FaceContinuityGate(max_gap=0.25)
        gate.observe(2.0, 2.0, True)

        self.assertFalse(gestures.start_calibration(gate.is_fresh(2.251)))
        self.assertIs(gestures.profile_store.active, existing_profile)

    def test_face_loss_resets_all_transient_gesture_state(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.mouth_hold.update(True, 1.0)
        gestures.brow_hold.update(True, 1.0)
        gestures.voice_eye_hold.update(True, 1.0)
        gestures.triple_quick_blink.count = 2
        gestures.triple_quick_blink.closed_since = 1.0
        gestures.triple_quick_blink.first_blink_duration = 0.10
        gestures.triple_quick_blink.open_gap_before_current = 0.12
        gestures.triple_quick_blink.last_sample_at = 1.0
        gestures.scroll_mode = True
        gestures.scroll_input.start(0.5)
        gestures.scroll_remainder = 0.7
        gestures.face_missing(1.2)

        for hold in (
            gestures.mouth_hold,
            gestures.brow_hold,
            gestures.voice_eye_hold,
        ):
            self.assertIsNone(hold.started_at)
            self.assertFalse(hold.fired)
        self.assertEqual(gestures.triple_quick_blink.count, 0)
        self.assertIsNone(gestures.triple_quick_blink.closed_since)
        self.assertIsNone(gestures.triple_quick_blink.first_blink_duration)
        self.assertIsNone(gestures.triple_quick_blink.open_gap_before_current)
        self.assertIsNone(gestures.triple_quick_blink.last_sample_at)
        self.assertFalse(gestures.scroll_mode)
        self.assertIsNone(gestures.scroll_input.anchor_y)
        self.assertEqual(gestures.scroll_remainder, 0.0)

    def test_face_loss_after_first_physical_click_cancels_pending_second(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse, voice_enabled=False)
        finish_initial_calibration(gestures)
        closed = make_frame(left_eye=0.10, right_eye=0.10)
        opened = make_frame()
        for closed_at, opened_at in ((1.00, 1.10), (1.22, 1.32)):
            gestures.update(closed, closed_at)
            gestures.update(opened, opened_at)
        self.assertTrue(gestures.click_sequence_pending)
        self.assertEqual(mouse.clicks, 1)

        gestures.face_missing(1.40)

        self.assertFalse(gestures.click_sequence_pending)
        self.assertIsNone(gestures.poll_pending_double_click(1.50, True))
        self.assertEqual(mouse.clicks, 1)

    def test_face_loss_releases_drag_exactly_once(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        gestures.drag_active = True
        gestures.face_missing(1.0)
        gestures.face_missing(1.5)
        gestures.release_drag("cleanup")
        self.assertEqual(mouse.ups, 1)
        self.assertFalse(gestures.drag_active)

    def test_first_reacquired_expressive_frame_emits_no_action(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        gestures.mouth_hold.update(True, 0.5)
        gestures.brow_hold.update(True, 0.5)
        gestures.voice_eye_hold.update(True, 0.5)
        gestures.triple_quick_blink.count = 2
        gestures.face_missing(1.0)
        expressive = make_frame(mouth_roundness=0.80)
        update = gestures.update(expressive, 1.1)
        self.assertEqual(update.events, [])
        self.assertEqual(mouse.clicks + mouse.downs + len(mouse.scrolls), 0)
        self.assertEqual(gestures.control_state, gestures.RECOVERING)

    def test_rearm_requires_12_consecutive_neutral_frames(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.face_missing(1.0)
        for index in range(11):
            update = gestures.update(make_frame(), 1.1 + index / 30.0)
            self.assertEqual(update.events, [])
            self.assertEqual(gestures.control_state, gestures.RECOVERING)
        update = gestures.update(make_frame(), 1.5)
        self.assertEqual(update.events, [])
        self.assertFalse(update.allow_external_actions)
        self.assertEqual(gestures.control_state, gestures.ACTIVE)
        next_update = gestures.update(make_frame(), 1.6)
        self.assertTrue(next_update.allow_external_actions)

    def test_non_neutral_recovery_frame_resets_streak(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.face_missing(1.0)
        for index in range(5):
            gestures.update(make_frame(), 1.1 + index / 30.0)
        gestures.update(make_frame(mouth_roundness=0.80), 1.3)
        self.assertEqual(gestures.recovery_valid_frames, 0)

    def test_recovery_requires_head_inside_movement_deadzone(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.face_missing(1.0)
        outside_cursor_deadzone = make_frame(control_point=(0.521, 0.507))

        for index in range(20):
            update = gestures.update(
                outside_cursor_deadzone, 1.1 + index / 30.0
            )
            self.assertFalse(update.allow_external_actions)
            self.assertEqual(gestures.recovery_valid_frames, 0)
            self.assertEqual(gestures.control_state, gestures.RECOVERING)
        self.assertIn("CENTER HEAD", gestures.status_message)

        for index in range(12):
            update = gestures.update(make_frame(), 2.0 + index / 30.0)
            self.assertFalse(update.allow_external_actions)
        self.assertEqual(gestures.control_state, gestures.ACTIVE)

    def test_partly_closed_eyes_do_not_count_as_neutral_recovery(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.face_missing(1.0)
        partly_closed = make_frame(left_eye=0.225, right_eye=0.225)
        for index in range(12):
            gestures.update(partly_closed, 1.1 + index / 30.0)
        self.assertEqual(gestures.recovery_valid_frames, 0)
        self.assertEqual(gestures.control_state, gestures.RECOVERING)

    def test_failed_drag_release_remains_retryable(self):
        class FailOnceMouse(FakeMouse):
            def mouse_up(self):
                self.ups += 1
                if self.ups == 1:
                    raise RuntimeError("temporary release failure")

        mouse = FailOnceMouse()
        gestures = make_gestures(mouse)
        gestures.drag_active = True
        with self.assertRaises(RuntimeError):
            gestures.release_drag()
        self.assertTrue(gestures.drag_active)

        gestures.release_drag()
        self.assertFalse(gestures.drag_active)
        self.assertEqual(mouse.ups, 2)

    def test_long_face_loss_enters_paused(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.face_missing(5.0)
        gestures.face_missing(6.999)
        self.assertNotEqual(gestures.control_state, gestures.PAUSED)
        gestures.face_missing(7.0)
        self.assertEqual(gestures.control_state, gestures.PAUSED)

    def test_tracking_delay_reason_survives_continuation(self):
        gestures = make_gestures()
        gestures.tracking_delayed(1.0)
        gestures.continue_tracking_unavailable(3.0)

        self.assertEqual(gestures.tracking_issue, gestures.TRACKING_DELAY)
        self.assertEqual(gestures.control_state, gestures.PAUSED)
        self.assertEqual(gestures.status_message, "PAUSED - TRACKING DELAY")

    def test_tracking_delay_is_used_by_resume_and_calibration_failures(self):
        gestures = make_gestures()
        gestures.tracking_delayed(1.0)

        self.assertFalse(gestures.request_resume(False))
        self.assertEqual(gestures.status_message, "Cannot resume: tracking delay")
        self.assertFalse(gestures.start_calibration(False))
        self.assertEqual(gestures.status_message, "Cannot calibrate: tracking delay")

    def test_request_resume_requires_fresh_face_and_full_recovery(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.face_missing(1.0)
        gestures.face_missing(3.0)
        self.assertEqual(gestures.control_state, gestures.PAUSED)
        self.assertFalse(gestures.request_resume(False))
        self.assertEqual(gestures.control_state, gestures.PAUSED)

        self.assertTrue(gestures.request_resume(True))
        for index in range(11):
            update = gestures.update(make_frame(), 3.1 + index / 30.0)
            self.assertFalse(update.allow_external_actions)
            self.assertFalse(gestures.armed)
        update = gestures.update(make_frame(), 3.5)
        self.assertFalse(update.allow_external_actions)
        self.assertTrue(gestures.armed)
        self.assertTrue(gestures.update(make_frame(), 3.6).allow_external_actions)


class VerticalInputTests(unittest.TestCase):
    def test_down_gain_applies_only_to_positive_screen_y(self):
        self.assertAlmostEqual(head_mouse.apply_vertical_gain(0.01, 1.3, 1.7), 0.0221)
        self.assertAlmostEqual(head_mouse.apply_vertical_gain(-0.01, 1.3, 1.7), -0.013)

    def test_down_gain_does_not_change_x(self):
        transformed = head_mouse.transform_cursor_delta(np.array([0.025, 0.01]), 1.0, 2.0)
        self.assertAlmostEqual(transformed[0], 0.025)
        self.assertAlmostEqual(transformed[1], 0.02)

    def test_activation_deadzone_starts_motion_only_above_boundary(self):
        hysteresis = head_mouse.AxisHysteresis(0.007, 0.004)
        self.assertEqual(hysteresis.filter(0.007), 0.0)
        self.assertAlmostEqual(hysteresis.filter(0.0071), 0.0071)
        self.assertTrue(hysteresis.active)

    def test_active_motion_continues_between_deadzone_boundaries(self):
        hysteresis = head_mouse.AxisHysteresis(0.007, 0.004)
        hysteresis.filter(0.008)
        self.assertAlmostEqual(hysteresis.filter(0.005), 0.005)
        self.assertTrue(hysteresis.active)

    def test_stop_deadzone_stops_motion(self):
        hysteresis = head_mouse.AxisHysteresis(0.007, 0.004)
        hysteresis.filter(0.008)
        self.assertEqual(hysteresis.filter(0.004), 0.0)
        self.assertFalse(hysteresis.active)

    def test_neutral_input_has_no_drift(self):
        hysteresis = head_mouse.AxisHysteresis(0.007, 0.004)
        for _ in range(20):
            self.assertEqual(hysteresis.filter(0.0), 0.0)
        self.assertFalse(hysteresis.active)

    def test_small_direction_reversal_must_reactivate(self):
        hysteresis = head_mouse.AxisHysteresis(0.007, 0.004)
        hysteresis.filter(0.008)
        self.assertEqual(hysteresis.filter(-0.005), 0.0)
        self.assertFalse(hysteresis.active)

    def test_cursor_acceleration_state_survives_hysteresis_band(self):
        mouse = FakeMouse()
        store = head_mouse.CalibrationProfileStore()
        profile = head_mouse.CalibrationResult(
            np.array([0.50, 0.50]),
            np.array([0.30, 0.30, 0.25, 0.40, 0.10, 0.10]),
        )
        cursor = head_mouse.CursorController(
            1920, 1080, 1.8, 0.75, mouse, store, 1.0, 1.0, 0.007, 0.004
        )
        prepared = cursor.prepare_profile_commit(profile)
        store.commit(profile)
        cursor.finish_profile_commit(profile, prepared)

        with mock.patch.object(head_mouse.time, "monotonic", side_effect=(1.0, 1.1)):
            cursor.move(np.array([0.50, 0.508]))
            started_at = cursor.motion_started_at[1]
            cursor.move(np.array([0.50, 0.505]))

        self.assertEqual(started_at, 1.0)
        self.assertEqual(cursor.motion_started_at[1], started_at)
        self.assertEqual(len(mouse.moves), 2)

    def test_cursor_down_gain_precedes_activation_deadzone(self):
        profile = head_mouse.CalibrationResult(
            np.array([0.50, 0.50]),
            np.array([0.30, 0.30, 0.25, 0.40, 0.10, 0.10]),
        )

        def configured_cursor():
            mouse = FakeMouse()
            store = head_mouse.CalibrationProfileStore()
            cursor = head_mouse.CursorController(
                1920, 1080, 1.8, 0.75, mouse, store, 1.0, 1.6, 0.007, 0.004
            )
            prepared = cursor.prepare_profile_commit(profile)
            store.commit(profile)
            cursor.finish_profile_commit(profile, prepared)
            return cursor

        down_cursor = configured_cursor()
        up_cursor = configured_cursor()
        with mock.patch.object(head_mouse.time, "monotonic", return_value=1.0):
            down_cursor.move(np.array([0.50, 0.505]))
            up_cursor.move(np.array([0.50, 0.495]))
        self.assertTrue(down_cursor.vertical_hysteresis.active)
        self.assertFalse(up_cursor.vertical_hysteresis.active)


class CursorTuningTests(unittest.TestCase):
    def configured_cursor(
        self,
        mouse=None,
        sensitivity=head_mouse.DEFAULT_CURSOR_SENSITIVITY,
    ):
        mouse = mouse or FakeMouse()
        store = head_mouse.CalibrationProfileStore()
        profile = head_mouse.CalibrationResult(
            np.array([0.50, 0.50]),
            np.array([0.30, 0.30, 0.25, 0.40, 0.10, 0.10]),
        )
        cursor = head_mouse.CursorController(
            1920,
            1080,
            sensitivity,
            head_mouse.DEFAULT_CURSOR_RESPONSE,
            mouse,
            store,
            1.0,
            1.6,
            0.010,
            0.008,
            horizontal_deadzone=0.020,
            horizontal_stop_deadzone=0.018,
            braking=1.0,
        )
        prepared = cursor.prepare_profile_commit(profile)
        store.commit(profile)
        cursor.finish_profile_commit(profile, prepared)
        return cursor, mouse

    def test_braking_response_applies_reduced_speed_immediately(self):
        self.assertEqual(
            head_mouse.apply_velocity_response(100.0, 20.0, 0.85, 1.0),
            20.0,
        )
        self.assertEqual(
            head_mouse.apply_velocity_response(0.0, 100.0, 0.85, 1.0),
            85.0,
        )

    def test_new_defaults_raise_speed_exactly_twenty_percent(self):
        self.assertAlmostEqual(
            head_mouse.DEFAULT_CURSOR_SENSITIVITY,
            head_mouse.PREVIOUS_CURSOR_SENSITIVITY * 1.20,
        )
        old_cursor, _ = self.configured_cursor(
            sensitivity=head_mouse.PREVIOUS_CURSOR_SENSITIVITY
        )
        new_cursor, _ = self.configured_cursor()
        with mock.patch.object(
            head_mouse.time,
            "monotonic",
            side_effect=(1.0, 2.0, 1.0, 2.0),
        ):
            old_cursor.move(np.array([0.62, 0.50]))
            old_cursor.move(np.array([0.62, 0.50]))
            new_cursor.move(np.array([0.62, 0.50]))
            new_cursor.move(np.array([0.62, 0.50]))
        self.assertAlmostEqual(
            new_cursor.velocity[0] / old_cursor.velocity[0],
            1.20,
            places=6,
        )

    def test_new_response_reaches_direction_target_faster(self):
        old_response = head_mouse.time_normalized_response(0.85, 1.0 / 30.0)
        new_response = head_mouse.time_normalized_response(
            head_mouse.DEFAULT_CURSOR_RESPONSE,
            1.0 / 30.0,
        )
        self.assertAlmostEqual(new_response, 0.90)
        self.assertGreater(new_response, old_response)
        self.assertAlmostEqual(head_mouse.DEFAULT_PRECISION_DELAY, 0.25 * 0.80)
        self.assertAlmostEqual(head_mouse.DEFAULT_ACCELERATION_TIME, 0.75 * 0.80)

    def test_adaptive_neutral_signal_requires_fixed_cap_and_stable_time(self):
        cursor, _ = self.configured_cursor()
        observed = []
        cursor.motion_observer = (
            lambda x, y, stable: observed.append((x, y, stable))
        )

        with mock.patch.object(
            head_mouse.time,
            "monotonic",
            side_effect=(10.0, 10.1, 10.2, 10.3, 10.7),
        ):
            cursor.move(np.array([0.503, 0.502]))
            cursor.move(np.array([0.503, 0.502]))
            cursor.move(np.array([0.503, 0.502]))
            cursor.move(np.array([0.503, 0.502]))
            # Still inside the configurable deadzone, but outside the fixed
            # neutral cap. It must never reinforce a larger learned deadzone.
            cursor.move(np.array([0.515, 0.502]))

        self.assertEqual(
            [sample[2] for sample in observed],
            [False, False, False, True, False],
        )
        self.assertAlmostEqual(observed[3][0], 0.0)
        self.assertAlmostEqual(observed[3][1], 0.0)

    def test_motion_observer_gets_aggregate_signal_and_peak_is_consumed_once(self):
        cursor, _ = self.configured_cursor()
        observed = []
        cursor.motion_observer = (
            lambda x, y, stable: observed.append((x, y, stable))
        )

        with mock.patch.object(head_mouse.time, "monotonic", return_value=10.0):
            cursor.move(np.array([0.54, 0.50]))

        self.assertEqual(len(observed), 1)
        self.assertFalse(observed[0][2])
        peak = cursor.consume_adaptive_motion_peak(now=10.1)
        self.assertIsNotNone(peak)
        self.assertAlmostEqual(peak[0], 0.04)
        self.assertAlmostEqual(peak[1], 0.0)
        self.assertIsNone(cursor.consume_adaptive_motion_peak(now=10.2))

    def test_stop_clears_peak_unless_double_click_phase_preserves_it(self):
        cursor, _ = self.configured_cursor()
        with mock.patch.object(head_mouse.time, "monotonic", return_value=10.0):
            cursor.move(np.array([0.54, 0.50]))
        cursor.stop(reacquire_position=True)
        self.assertIsNone(cursor.consume_adaptive_motion_peak(now=10.1))

        with mock.patch.object(head_mouse.time, "monotonic", return_value=11.0):
            cursor.move(np.array([0.54, 0.50]))
        cursor.stop(
            reacquire_position=True,
            preserve_adaptive_peak=True,
        )
        self.assertIsNotNone(cursor.consume_adaptive_motion_peak(now=11.1))

    def test_drag_motion_can_move_cursor_without_entering_adaptive_profile(self):
        cursor, _ = self.configured_cursor()
        observed = []
        cursor.motion_observer = (
            lambda x, y, stable: observed.append((x, y, stable))
        )
        with mock.patch.object(
            head_mouse.time,
            "monotonic",
            side_effect=(10.0, 10.1),
        ):
            cursor.move(np.array([0.54, 0.50]))
            cursor.move(
                np.array([0.56, 0.50]),
                observe_adaptation=False,
            )

        self.assertEqual(len(observed), 1)
        self.assertIsNone(cursor.consume_adaptive_motion_peak(now=10.2))

    def test_horizontal_start_and_stop_thresholds_are_close(self):
        cursor, _ = self.configured_cursor()
        with mock.patch.object(
            head_mouse.time, "monotonic", side_effect=(1.0, 1.1, 1.2, 1.3)
        ):
            cursor.move(np.array([0.5199, 0.50]))
            self.assertFalse(cursor.horizontal_hysteresis.active)
            self.assertEqual(cursor.velocity[0], 0.0)

            cursor.move(np.array([0.5201, 0.50]))
            self.assertTrue(cursor.horizontal_hysteresis.active)
            self.assertGreater(cursor.velocity[0], 0.0)

            cursor.move(np.array([0.5190, 0.50]))
            self.assertTrue(cursor.horizontal_hysteresis.active)
            cursor.move(np.array([0.5179, 0.50]))
            self.assertFalse(cursor.horizontal_hysteresis.active)
            self.assertEqual(cursor.velocity[0], 0.0)

    def test_sustained_offset_keeps_accelerating_until_capped(self):
        cursor, _ = self.configured_cursor()
        speeds = []
        with mock.patch.object(
            head_mouse.time,
            "monotonic",
            side_effect=(1.0, 1.4, 1.8, 2.2),
        ):
            for _ in range(4):
                cursor.move(np.array([0.5201, 0.50]))
                speeds.append(float(cursor.velocity[0]))
        self.assertTrue(all(next_ > current for current, next_ in zip(speeds, speeds[1:])))
        self.assertGreater(speeds[-1], 50.0)
        self.assertLessEqual(
            speeds[-1],
            cursor.screen_width * 0.33 * cursor.sensitivity,
        )

    def test_valid_low_fps_preserves_elapsed_cursor_acceleration(self):
        distances = {}
        final_speeds = {}
        for fps in (5, 30):
            cursor, _ = self.configured_cursor()
            samples = [1.0 + index / fps for index in range(2 * fps + 1)]
            with mock.patch.object(
                head_mouse.time, "monotonic", side_effect=samples
            ):
                for _ in samples:
                    cursor.move(np.array([0.56, 0.50]))
            distances[fps] = float(cursor.cursor[0] - 200.0)
            final_speeds[fps] = float(cursor.velocity[0])

        self.assertAlmostEqual(final_speeds[5], final_speeds[30], delta=1.0)
        self.assertAlmostEqual(
            distances[5], distances[30], delta=distances[30] * 0.10
        )

    def test_large_offset_can_still_reach_high_speed(self):
        cursor, _ = self.configured_cursor()
        with mock.patch.object(head_mouse.time, "monotonic", side_effect=(1.0, 2.1)):
            cursor.move(np.array([0.62, 0.50]))
            cursor.move(np.array([0.62, 0.50]))
        self.assertGreater(cursor.velocity[0], 700.0)

    def test_extremely_low_sensitivity_does_not_invert_speed_curve(self):
        tiny_cursor, _ = self.configured_cursor(sensitivity=0.01)
        large_cursor, _ = self.configured_cursor(sensitivity=0.01)
        with mock.patch.object(
            head_mouse.time, "monotonic", side_effect=(1.0, 2.1, 1.0, 2.1)
        ):
            tiny_cursor.move(np.array([0.5201, 0.50]))
            tiny_cursor.move(np.array([0.5201, 0.50]))
            large_cursor.move(np.array([0.62, 0.50]))
            large_cursor.move(np.array([0.62, 0.50]))

        self.assertGreaterEqual(large_cursor.velocity[0], tiny_cursor.velocity[0])
        self.assertLessEqual(large_cursor.velocity[0], 1920 * 0.33 * 0.01)

    def test_returning_to_deadzone_hard_stops_same_frame(self):
        cursor, _ = self.configured_cursor()
        with mock.patch.object(head_mouse.time, "monotonic", side_effect=(1.0, 2.1, 2.2)):
            cursor.move(np.array([0.62, 0.50]))
            cursor.move(np.array([0.62, 0.50]))
            before = cursor.cursor.copy()
            cursor.move(np.array([0.50, 0.50]))
        self.assertEqual(cursor.velocity[0], 0.0)
        self.assertEqual(cursor.motion_direction[0], 0.0)
        np.testing.assert_array_equal(cursor.cursor, before)

    def test_head_generated_corners_are_nudged_but_edges_remain_available(self):
        guarded = ((0, 0), (1919, 0), (0, 1079), (1919, 1079))
        cases = {
            (0.0, 0.0): (1, 1),
            (1919.0, 0.0): (1918, 1),
            (0.0, 1079.0): (1, 1078),
            (1919.0, 1079.0): (1918, 1078),
            (0.0, 500.0): (0, 500),
            (900.0, 0.0): (900, 0),
        }
        for position, expected in cases.items():
            with self.subTest(position=position):
                logical, target = head_mouse.clamp_synthesized_cursor_target(
                    np.array(position, dtype=float),
                    1920,
                    1080,
                    guarded,
                )
                self.assertEqual(target, expected)
                np.testing.assert_array_equal(
                    logical,
                    np.array(expected, dtype=float),
                )

    def test_clamped_head_motion_stays_active_and_reverses_from_corner(self):
        cursor, mouse = self.configured_cursor()
        cursor.cursor = np.array([0.0, 0.0])
        cursor.last_time = 0.9
        guarded = [(0, 0), (1919, 0), (0, 1079), (1919, 1079)]
        with (
            mock.patch.object(
                head_mouse.pyautogui,
                "FAILSAFE_POINTS",
                guarded,
            ),
            mock.patch.object(
                head_mouse.time,
                "monotonic",
                side_effect=(1.0, 1.1),
            ),
        ):
            cursor.move(np.array([0.38, 0.38]))
            self.assertEqual(mouse.moves[-1], (1, 1))
            self.assertIsNotNone(cursor.cursor)
            cursor.move(np.array([0.62, 0.62]))

        self.assertGreater(mouse.moves[-1][0], 1)
        self.assertGreater(mouse.moves[-1][1], 1)
        self.assertIsNotNone(cursor.cursor)

    def test_pause_rejection_reacquires_real_pointer_before_resume(self):
        gate = head_mouse.SafetyStopEvent()

        class GatedMouse(FakeMouse):
            def move_to(self, x, y):
                def commit_move():
                    self.position_value = (x, y)
                    self.moves.append((x, y))

                admitted, _ = head_mouse.run_if_not_stopped(gate, commit_move)
                return admitted

        mouse = GatedMouse()
        cursor, _ = self.configured_cursor(mouse)
        gate.request_pause_toggle()
        with mock.patch.object(head_mouse.time, "monotonic", return_value=1.1):
            cursor.move(np.array([0.62, 0.50]))

        self.assertEqual(mouse.position_value, (200, 100))
        self.assertEqual(mouse.moves, [])
        self.assertIsNone(cursor.cursor)
        np.testing.assert_array_equal(cursor.velocity, [0.0, 0.0])

        mouse.position_value = (850, 400)
        self.assertEqual(gate.consume_pause_toggles(), 1)
        self.assertTrue(gate.complete_pause_recovery())
        with mock.patch.object(head_mouse.time, "monotonic", return_value=1.2):
            cursor.move(np.array([0.50, 0.50]))

        np.testing.assert_array_equal(cursor.cursor, [850.0, 400.0])
        self.assertEqual(mouse.moves, [(850, 400)])

    def test_face_loss_stop_reacquires_pointer_moved_during_recovery(self):
        cursor, mouse = self.configured_cursor()
        with mock.patch.object(head_mouse.time, "monotonic", return_value=1.0):
            cursor.move(np.array([0.62, 0.50]))
        cursor.stop(reacquire_position=True)
        self.assertIsNone(cursor.cursor)

        mouse.position_value = (900, 500)
        with mock.patch.object(head_mouse.time, "monotonic", return_value=2.0):
            cursor.move(np.array([0.50, 0.50]))

        np.testing.assert_array_equal(cursor.cursor, [900.0, 500.0])
        self.assertEqual(mouse.moves[-1], (900, 500))


class ScrollAndPipelineTests(unittest.TestCase):
    def test_default_scroll_speed_is_exactly_thirty_percent_faster(self):
        for intensity in (0.0, 0.2, 0.6, 1.0):
            with self.subTest(intensity=intensity):
                old_speed = head_mouse.scroll_ticks_per_second(
                    intensity,
                    1.0,
                )
                new_speed = head_mouse.scroll_ticks_per_second(intensity)
                self.assertAlmostEqual(new_speed / old_speed, 1.30)

    def test_valid_low_fps_preserves_elapsed_scroll_distance(self):
        totals = {}
        for fps in (5, 30):
            mouse = FakeMouse()
            gestures = make_gestures(mouse)
            finish_initial_calibration(gestures)
            gestures.scroll_mode = True
            gestures.scroll_input.start(0.50)
            gestures.last_scroll_time = 1.0
            for index in range(1, 2 * fps + 1):
                gestures.update(
                    make_frame(control_point=(0.50, 0.58)),
                    1.0 + index / fps,
                )
            totals[fps] = sum(mouse.scrolls) + gestures.scroll_remainder

        self.assertAlmostEqual(totals[5], totals[30], places=6)

    def test_capture_callback_drops_frames_after_shared_stop(self):
        stop_event = head_mouse.SafetyStopEvent()
        slot = head_mouse.LatestFrameSlot()
        receiver = head_mouse.FrameReceiver.alloc().initWithQueue_stopEvent_(
            slot, stop_event
        )
        stop_event.set()
        with mock.patch.object(head_mouse, "CMSampleBufferGetImageBuffer") as get_buffer:
            receiver.captureOutput_didOutputSampleBuffer_fromConnection_(
                None, "sample", None
            )
        get_buffer.assert_not_called()
        self.assertEqual(slot.qsize(), 0)

    def test_scroll_uses_control_point_y_and_down_gain(self):
        scroll = head_mouse.ScrollInput(1.0, 1.6, 0.012)
        scroll.start(0.50)
        self.assertEqual(scroll.update(0.50), 0.0)
        self.assertAlmostEqual(scroll.update(0.51), 0.016)
        # A face-center value is deliberately not part of this API.

    def test_screen_down_scroll_emits_negative_ticks(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        gestures.scroll_mode = True
        gestures.scroll_input.start(0.50)
        gestures.last_scroll_time = 1.0

        gestures.update(make_frame(control_point=(0.50, 0.55)), 1.1)
        self.assertEqual(len(mouse.scrolls), 1)
        self.assertLess(mouse.scrolls[0], 0)
        gestures.update(make_frame(control_point=(0.50, 0.50)), 1.2)
        self.assertEqual(len(mouse.scrolls), 1)

    def test_latest_frame_slot_discards_old_item(self):
        slot = head_mouse.LatestFrameSlot()
        self.assertIsNone(slot.put_latest("old"))
        self.assertEqual(slot.put_latest("new"), "old")
        self.assertEqual(slot.qsize(), 1)
        self.assertEqual(slot.peek(), "new")
        self.assertEqual(slot.qsize(), 1)
        self.assertEqual(slot.get(timeout=0), "new")
        self.assertEqual(slot.qsize(), 0)

    def test_bounded_frame_queue_preserves_edges_and_drops_only_oldest(self):
        frames = head_mouse.BoundedFrameQueue(2)
        self.assertIsNone(frames.put_latest("open"))
        self.assertIsNone(frames.put_latest("closed"))
        self.assertEqual(frames.get(timeout=0), "open")
        self.assertEqual(frames.get(timeout=0), "closed")

        frames.put_latest("old")
        frames.put_latest("closed")
        self.assertEqual(frames.put_latest("open"), "old")
        self.assertEqual(frames.get(timeout=0), "closed")
        self.assertEqual(frames.get(timeout=0), "open")

    def test_four_timeouts_then_success_resets_counter(self):
        tracker = head_mouse.ConsecutiveTimeoutTracker(5)
        for _ in range(4):
            self.assertFalse(tracker.record_timeout())
        tracker.record_success()
        self.assertEqual(tracker.count, 0)
        self.assertFalse(tracker.record_timeout())

    def test_configured_timeout_count_is_fatal(self):
        tracker = head_mouse.ConsecutiveTimeoutTracker(5)
        for _ in range(4):
            tracker.record_timeout()
        self.assertTrue(tracker.record_timeout())
        self.assertEqual(tracker.count, 5)


class ScreenAssistantIntegrationTests(unittest.TestCase):
    def test_adaptive_target_distance_uses_target_rectangle_not_its_center(self):
        candidate = mock.Mock()
        candidate.screen_frame = (100.0, 100.0, 400.0, 300.0)
        candidate.center_screen = (300.0, 250.0)

        self.assertEqual(
            head_mouse.adaptive_target_distance((110.0, 120.0), candidate),
            0.0,
        )
        self.assertAlmostEqual(
            head_mouse.adaptive_target_distance((80.0, 70.0), candidate),
            np.hypot(20.0, 30.0),
        )

    def test_adaptive_target_distance_falls_back_to_candidate_center(self):
        candidate = mock.Mock()
        candidate.screen_frame = None
        candidate.center_screen = (130.0, 140.0)
        self.assertEqual(
            head_mouse.adaptive_target_distance((100.0, 100.0), candidate),
            50.0,
        )

    @staticmethod
    def result(captured_at=10.0, command=""):
        capture = sa.CircularCapture(
            request_id=1,
            captured_at=captured_at,
            anchor=(100.0, 100.0),
            radius=100.0,
            logical_origin=(0.0, 0.0),
            logical_size=(200.0, 200.0),
            image_rgb=np.zeros((200, 200, 3), dtype=np.uint8),
            window_identity=(10, 20),
        )
        candidate = sa.UiCandidate(
            "C01",
            (110, 70, 20, 20),
            (120.0, 80.0),
            (120.0, 80.0),
        )
        observation = sa.ScreenObservation(capture, (candidate,), b"png")
        plan = sa.ScreenActionPlan(
            1, "click", "C01", 0.95, "파일 첨부 버튼", "low"
        )
        return sa.ScreenAssistantResult(
            1,
            "ready",
            "파일 첨부 버튼",
            10.5,
            observation,
            plan,
            candidate,
            command,
        )

    def test_safe_result_executes_one_click_then_restores_tracking(self):
        class FakeCursor:
            def __init__(self):
                self.reacquire = []

            def stop(self, reacquire_position=False):
                self.reacquire.append(reacquire_position)

        mouse = FakeMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        cursor = FakeCursor()
        stop_event = head_mouse.SafetyStopEvent()

        event, detail, executed = head_mouse.execute_screen_assistant_result(
            self.result(),
            11.0,
            True,
            gestures,
            cursor,
            mouse,
            stop_event,
            5.0,
            30.0,
        )

        self.assertTrue(executed)
        self.assertEqual(event, "SCREEN CLICK")
        self.assertIn("첨부", detail)
        self.assertEqual(mouse.click_points, [(120, 80)])
        self.assertEqual(gestures.control_state, gestures.ACTIVE)
        self.assertTrue(gestures.armed)
        self.assertFalse(stop_event.external_actions_blocked())
        self.assertEqual(cursor.reacquire, [True])

    def test_coordinate_click_rejects_when_macos_post_event_access_is_denied(self):
        class DeniedMouse(FakeMouse):
            @staticmethod
            def post_event_access_allowed():
                return False

        mouse = DeniedMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)

        event, detail, executed = head_mouse.execute_screen_assistant_result(
            self.result(),
            11.0,
            True,
            gestures,
            mock.Mock(),
            mouse,
            head_mouse.SafetyStopEvent(),
            5.0,
            30.0,
        )

        self.assertFalse(executed)
        self.assertEqual(event, "SCREEN REJECTED")
        self.assertIn("입력 합성 권한 없음", detail)
        self.assertEqual(mouse.click_points, [])

    def test_accessibility_result_invokes_object_without_coordinate_click(self):
        class FakeCursor:
            def stop(self, reacquire_position=False):
                pass

        mouse = FakeMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        stop_event = head_mouse.SafetyStopEvent()
        result = sa.replace(
            self.result(),
            activation="accessibility",
            accessibility_action="AXPress",
        )
        executor = mock.Mock(return_value=mock.Mock(
            allowed=True,
            message="AXPress 실행",
        ))

        event, detail, executed = head_mouse.execute_screen_assistant_result(
            result,
            11.0,
            True,
            gestures,
            FakeCursor(),
            mouse,
            stop_event,
            5.0,
            30.0,
            after_move_validator=lambda value: value,
            accessibility_executor=executor,
        )

        self.assertTrue(executed)
        self.assertEqual(event, "SCREEN CLICK")
        self.assertIn("AX 동작 전송", detail)
        self.assertIn("결과 미확인", detail)
        self.assertEqual(mouse.click_points, [])
        self.assertEqual(mouse.moves, [])
        executor.assert_called_once_with(result)

    def test_cancelled_screen_result_cannot_bypass_tracking_recovery(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        gestures.tracking_delayed(10.0)
        gestures.update(make_frame(), 10.1)
        stop_event = head_mouse.SafetyStopEvent()

        event, _, executed = head_mouse.execute_screen_assistant_result(
            mock.Mock(status="cancelled", message="cancelled"),
            10.1,
            True,
            gestures,
            mock.Mock(),
            mouse,
            stop_event,
            5.0,
            30.0,
        )

        self.assertFalse(executed)
        self.assertEqual(event, "SCREEN CANCELLED")
        self.assertEqual(gestures.control_state, gestures.RECOVERING)
        self.assertEqual(gestures.recovery_valid_frames, 1)
        self.assertFalse(gestures.armed)
        self.assertTrue(stop_event.external_actions_blocked())

    def test_pause_gate_and_stale_result_both_block_click(self):
        for paused, now in ((True, 11.0), (False, 30.0)):
            with self.subTest(paused=paused, now=now):
                mouse = FakeMouse()
                mouse.position_value = (100, 100)
                gestures = make_gestures(mouse)
                finish_initial_calibration(gestures)
                stop_event = head_mouse.SafetyStopEvent()
                if paused:
                    stop_event.request_pause_toggle()

                event, _, executed = head_mouse.execute_screen_assistant_result(
                    self.result(),
                    now,
                    True,
                    gestures,
                    mock.Mock(),
                    mouse,
                    stop_event,
                    5.0,
                    30.0,
                )

                self.assertFalse(executed)
                self.assertEqual(event, "SCREEN REJECTED")
                self.assertEqual(mouse.click_points, [])

    def test_target_is_moved_to_then_revalidated_before_current_click(self):
        mouse = FakeMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        stop_event = head_mouse.SafetyStopEvent()
        order = []

        original_move = mouse.move_to
        original_click_at = mouse.click_at

        def move_to(x, y):
            order.append("move")
            return original_move(x, y)

        def validate(result):
            order.append("validate")
            self.assertEqual(mouse.position_value, (120, 80))
            return result

        def click_at(x, y):
            order.append("click")
            return original_click_at(x, y)

        mouse.move_to = move_to
        mouse.click_at = click_at
        event, _, executed = head_mouse.execute_screen_assistant_result(
            self.result(),
            11.0,
            True,
            gestures,
            mock.Mock(),
            mouse,
            stop_event,
            5.0,
            30.0,
            validate,
            lambda: False,
        )

        self.assertTrue(executed)
        self.assertEqual(event, "SCREEN CLICK")
        self.assertEqual(order, ["move", "validate", "click"])
        self.assertEqual(mouse.click_points, [(120, 80)])

    def test_final_local_stop_after_revalidation_blocks_click(self):
        mouse = FakeMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)

        event, _, executed = head_mouse.execute_screen_assistant_result(
            self.result(),
            11.0,
            True,
            gestures,
            mock.Mock(),
            mouse,
            head_mouse.SafetyStopEvent(),
            5.0,
            30.0,
            lambda result: result,
            lambda: True,
        )

        self.assertFalse(executed)
        self.assertEqual(event, "SCREEN REJECTED")
        self.assertEqual(mouse.clicks, 0)

    def test_rejected_revalidation_uses_latest_face_state_in_finally(self):
        mouse = FakeMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        stop_event = head_mouse.SafetyStopEvent()
        face = {"fresh": True}

        def reject_after_face_loss(result):
            face["fresh"] = False
            return mock.Mock(status="rejected", message="changed")

        event, _, executed = head_mouse.execute_screen_assistant_result(
            self.result(),
            11.0,
            True,
            gestures,
            mock.Mock(),
            mouse,
            stop_event,
            5.0,
            30.0,
            reject_after_face_loss,
            lambda: False,
            lambda: face["fresh"],
            lambda: 11.0,
        )

        self.assertFalse(executed)
        self.assertEqual(event, "SCREEN REJECTED")
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertEqual(gestures.control_state, gestures.RECOVERING)
        self.assertEqual(gestures.tracking_issue, gestures.TRACKING_DELAY)

    def test_face_or_result_expiring_during_revalidation_blocks_click(self):
        for final_face, final_time in ((False, 11.0), (True, 20.0)):
            with self.subTest(final_face=final_face, final_time=final_time):
                mouse = FakeMouse()
                mouse.position_value = (100, 100)
                gestures = make_gestures(mouse)
                finish_initial_calibration(gestures)

                event, _, executed = head_mouse.execute_screen_assistant_result(
                    self.result(),
                    11.0,
                    True,
                    gestures,
                    mock.Mock(),
                    mouse,
                    head_mouse.SafetyStopEvent(),
                    5.0,
                    30.0,
                    lambda result: result,
                    lambda: False,
                    lambda: final_face,
                    lambda: final_time,
                )

                self.assertFalse(executed)
                self.assertEqual(event, "SCREEN REJECTED")
                self.assertEqual(mouse.clicks, 0)

    def test_named_file_open_uses_two_separate_clicks_at_same_coordinate(self):
        mouse = FakeMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        waits = []
        between_click_validator = mock.Mock(side_effect=lambda result: result)

        event, detail, executed = head_mouse.execute_screen_assistant_result(
            self.result(command="보고서.pdf 열어줘"),
            11.0,
            True,
            gestures,
            mock.Mock(),
            mouse,
            head_mouse.SafetyStopEvent(),
            5.0,
            30.0,
            lambda result: result,
            lambda: False,
            lambda: True,
            lambda: 11.0,
            between_click_validator,
            waits.append,
        )

        self.assertTrue(executed)
        self.assertEqual(event, "SCREEN CLICK")
        self.assertIn("더블클릭 입력 전송", detail)
        self.assertIn("결과 미확인", detail)
        self.assertEqual(waits, [0.075])
        self.assertEqual(mouse.click_points, [(120, 80), (120, 80)])
        self.assertEqual(mouse.double_click_states, [1, 2])
        between_click_validator.assert_called_once()

    def test_file_open_rejects_when_first_native_click_phase_fails(self):
        class RejectingDoubleClickMouse(FakeMouse):
            def double_click_phase_at(self, x, y, click_state):
                self.double_click_states.append(click_state)
                return False

        mouse = RejectingDoubleClickMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        between_click_validator = mock.Mock()
        inter_click_wait = mock.Mock()

        event, _, executed = head_mouse.execute_screen_assistant_result(
            self.result(command="보고서.pdf 열어줘"),
            11.0,
            True,
            gestures,
            mock.Mock(),
            mouse,
            head_mouse.SafetyStopEvent(),
            5.0,
            30.0,
            lambda result: result,
            lambda: False,
            lambda: True,
            lambda: 11.0,
            between_click_validator,
            inter_click_wait,
        )

        self.assertFalse(executed)
        self.assertEqual(event, "SCREEN REJECTED")
        self.assertEqual(mouse.double_click_states, [1])
        between_click_validator.assert_not_called()
        inter_click_wait.assert_not_called()

    def test_file_select_and_dialog_open_button_stay_single_click(self):
        for command in ("보고서.pdf 선택해줘", "열기 버튼 눌러줘"):
            with self.subTest(command=command):
                mouse = FakeMouse()
                mouse.position_value = (100, 100)
                gestures = make_gestures(mouse)
                finish_initial_calibration(gestures)
                between_click_validator = mock.Mock()
                inter_click_wait = mock.Mock()

                _, _, executed = head_mouse.execute_screen_assistant_result(
                    self.result(command=command),
                    11.0,
                    True,
                    gestures,
                    mock.Mock(),
                    mouse,
                    head_mouse.SafetyStopEvent(),
                    5.0,
                    30.0,
                    lambda result: result,
                    lambda: False,
                    lambda: True,
                    lambda: 11.0,
                    between_click_validator,
                    inter_click_wait,
                )

                self.assertTrue(executed)
                self.assertEqual(mouse.click_points, [(120, 80)])
                self.assertEqual(mouse.double_click_states, [])
                between_click_validator.assert_not_called()
                inter_click_wait.assert_not_called()

    def test_deictic_file_open_uses_two_clicks_in_verified_context(self):
        mouse = FakeMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)

        event, detail, executed = head_mouse.execute_screen_assistant_result(
            self.result(command="이 파일 열어줘"),
            11.0,
            True,
            gestures,
            mock.Mock(),
            mouse,
            head_mouse.SafetyStopEvent(),
            5.0,
            30.0,
            lambda result: result,
            lambda: False,
            lambda: True,
            lambda: 11.0,
            lambda result: result,
            lambda seconds: None,
        )

        self.assertTrue(executed)
        self.assertEqual(event, "SCREEN CLICK")
        self.assertIn("더블클릭 입력 전송", detail)
        self.assertIn("결과 미확인", detail)
        self.assertEqual(mouse.click_points, [(120, 80), (120, 80)])
        self.assertEqual(mouse.double_click_states, [1, 2])

    def test_explicit_folder_open_activation_uses_verified_double_click(self):
        mouse = FakeMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        result = sa.replace(
            self.result(command="인트로투 DS 폴더 열어줘"),
            activation="double_click",
        )

        event, _, executed = head_mouse.execute_screen_assistant_result(
            result,
            11.0,
            True,
            gestures,
            mock.Mock(),
            mouse,
            head_mouse.SafetyStopEvent(),
            5.0,
            30.0,
            lambda value: value,
            lambda: False,
            lambda: True,
            lambda: 11.0,
            lambda value: value,
            lambda seconds: None,
        )

        self.assertTrue(executed)
        self.assertEqual(event, "SCREEN CLICK")
        self.assertEqual(mouse.click_points, [(120, 80), (120, 80)])
        self.assertEqual(mouse.double_click_states, [1, 2])

    def test_second_file_open_click_rechecks_pause_face_cursor_and_age(self):
        scenarios = ("pause", "face", "cursor", "age")
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                mouse = FakeMouse()
                mouse.position_value = (100, 100)
                gestures = make_gestures(mouse)
                finish_initial_calibration(gestures)
                stop_event = head_mouse.SafetyStopEvent()
                state = {"face": True, "now": 11.0}

                def mutate_after_first_click(_seconds):
                    if scenario == "pause":
                        stop_event.request_pause_toggle()
                    elif scenario == "face":
                        state["face"] = False
                    elif scenario == "cursor":
                        mouse.position_value = (130, 80)
                    elif scenario == "age":
                        state["now"] = 20.0

                event, _, executed = head_mouse.execute_screen_assistant_result(
                    self.result(command="보고서.pdf 열어줘"),
                    11.0,
                    True,
                    gestures,
                    mock.Mock(),
                    mouse,
                    stop_event,
                    5.0,
                    30.0,
                    lambda result: result,
                    lambda: False,
                    lambda: state["face"],
                    lambda: state["now"],
                    lambda result: result,
                    mutate_after_first_click,
                )

                self.assertFalse(executed)
                self.assertEqual(event, "SCREEN REJECTED")
                self.assertEqual(mouse.click_points, [(120, 80)])
                self.assertEqual(mouse.double_click_states, [1])
                if scenario == "face":
                    self.assertTrue(stop_event.external_actions_blocked())
                    self.assertEqual(
                        gestures.control_state,
                        gestures.RECOVERING,
                    )
                    self.assertEqual(
                        gestures.tracking_issue,
                        gestures.TRACKING_DELAY,
                    )

    def test_second_file_open_click_rejects_changed_ax_identity(self):
        mouse = FakeMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        changed = mock.Mock(status="rejected", message="AX identity changed")

        event, detail, executed = head_mouse.execute_screen_assistant_result(
            self.result(command="보고서.pdf 열어줘"),
            11.0,
            True,
            gestures,
            mock.Mock(),
            mouse,
            head_mouse.SafetyStopEvent(),
            5.0,
            30.0,
            lambda result: result,
            lambda: False,
            lambda: True,
            lambda: 11.0,
            lambda result: changed,
            lambda seconds: None,
        )

        self.assertFalse(executed)
        self.assertEqual(event, "SCREEN REJECTED")
        self.assertIn("identity", detail)
        self.assertEqual(mouse.click_points, [(120, 80)])
        self.assertEqual(mouse.double_click_states, [1])

    def test_second_file_open_click_rejects_expired_double_click_interval(self):
        mouse = FakeMouse()
        mouse.position_value = (100, 100)
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        click_times = iter((1.0, 1.60))

        event, detail, executed = head_mouse.execute_screen_assistant_result(
            self.result(command="보고서.pdf 열어줘"),
            11.0,
            True,
            gestures,
            mock.Mock(),
            mouse,
            head_mouse.SafetyStopEvent(),
            5.0,
            30.0,
            lambda result: result,
            lambda: False,
            lambda: True,
            lambda: 11.0,
            lambda result: result,
            lambda seconds: None,
            lambda: next(click_times),
            0.45,
        )

        self.assertFalse(executed)
        self.assertEqual(event, "SCREEN REJECTED")
        self.assertIn("검증 지연", detail)
        self.assertEqual(mouse.click_points, [(120, 80)])
        self.assertEqual(mouse.double_click_states, [1])


class VoiceCliAndCleanupTests(unittest.TestCase):
    def test_global_text_command_shortcut_requires_exact_modifiers(self):
        required = (
            head_mouse.kCGEventFlagMaskControl
            | head_mouse.kCGEventFlagMaskAlternate
        )
        self.assertTrue(head_mouse.is_text_command_shortcut(17, required))
        self.assertFalse(
            head_mouse.is_text_command_shortcut(
                17,
                required,
                autorepeat=True,
            )
        )
        self.assertFalse(
            head_mouse.is_text_command_shortcut(
                17,
                required | head_mouse.kCGEventFlagMaskShift,
            )
        )
        self.assertFalse(head_mouse.is_text_command_shortcut(49, required))

    def test_global_text_command_callback_queues_main_thread_request(self):
        stop_event = head_mouse.SafetyStopEvent()
        hotkey = head_mouse.EmergencyHotkey(stop_event)
        required = (
            head_mouse.kCGEventFlagMaskControl
            | head_mouse.kCGEventFlagMaskAlternate
        )
        with (
            mock.patch.object(
                head_mouse,
                "CGEventGetIntegerValueField",
                side_effect=(0, 17),
            ),
            mock.patch.object(
                head_mouse,
                "CGEventGetFlags",
                return_value=required,
            ),
        ):
            returned = hotkey._callback(
                None,
                head_mouse.kCGEventKeyDown,
                "event",
                None,
            )

        self.assertEqual(returned, "event")
        self.assertFalse(stop_event.is_set())
        self.assertFalse(stop_event.external_actions_blocked())
        self.assertEqual(stop_event.consume_text_command_requests(), 1)
        self.assertEqual(stop_event.consume_text_command_requests(), 0)

    def test_text_command_requests_are_coalesced_to_one_dialog(self):
        stop_event = head_mouse.SafetyStopEvent()

        stop_event.request_text_command()
        stop_event.request_text_command()

        self.assertEqual(stop_event.consume_text_command_requests(), 1)
        self.assertEqual(stop_event.consume_text_command_requests(), 0)

    def test_voice_helper_launches_bundle_through_launchservices(self):
        voice = head_mouse.VoiceDictation.__new__(head_mouse.VoiceDictation)
        voice.app = head_mouse.Path("/tmp/HeadMouseVoice.app")
        voice.helper = voice.app / "Contents" / "MacOS" / "HeadMouseVoice"
        launcher = mock.Mock()
        launcher.returncode = None
        with mock.patch.object(
            head_mouse.subprocess, "Popen", return_value=launcher
        ) as popen:
            process, output_path = voice._launch(["--authorize-only"])
        try:
            command = popen.call_args.args[0]
            self.assertEqual(command[:4], [
                "/usr/bin/open", "-n", "-W", str(voice.app)
            ])
            self.assertIn("--args", command)
            self.assertIn("--pid-output", command)
            self.assertNotEqual(command[0], str(voice.helper))
        finally:
            process._remove_pid_path()
            head_mouse.VoiceDictation._remove_output(output_path)

    def test_pause_gate_blocks_external_actions_without_stopping_workers(self):
        stop_event = head_mouse.SafetyStopEvent()
        stop_event.request_pause_toggle()
        action = mock.Mock(return_value="should not run")
        admitted, result = head_mouse.run_if_not_stopped(stop_event, action)
        self.assertFalse(admitted)
        self.assertIsNone(result)
        self.assertFalse(stop_event.is_set())
        self.assertTrue(stop_event.external_actions_blocked())
        action.assert_not_called()

    def test_pending_pause_toggle_prevents_early_gate_reopen(self):
        stop_event = head_mouse.SafetyStopEvent()
        stop_event.request_pause_toggle()
        self.assertFalse(stop_event.complete_pause_recovery())
        self.assertEqual(stop_event.consume_pause_toggles(), 1)
        self.assertTrue(stop_event.complete_pause_recovery())
        self.assertFalse(stop_event.external_actions_blocked())

    def test_exit_request_keeps_pause_gate_closed(self):
        stop_event = head_mouse.SafetyStopEvent()
        stop_event.request_pause_toggle()
        self.assertEqual(stop_event.consume_pause_toggles(), 1)
        stop_event.set()

        self.assertFalse(stop_event.complete_pause_recovery())
        self.assertTrue(stop_event.external_actions_blocked())

    def test_voice_finish_immediately_reopens_fresh_tracking_gate(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        cursor = mock.Mock()
        stop_event = head_mouse.SafetyStopEvent()
        stop_event.block_external_actions()

        self.assertTrue(
            head_mouse.finish_voice_interaction(
                10.0, True, gestures, cursor, stop_event
            )
        )
        cursor.stop.assert_called_once_with(reacquire_position=True)
        self.assertEqual(gestures.control_state, gestures.ACTIVE)
        self.assertTrue(gestures.armed)
        self.assertFalse(stop_event.external_actions_blocked())
        self.assertTrue(gestures.update(make_frame(), 10.1).allow_external_actions)
        self.assertEqual(gestures.voice_cooldown_until, 11.5)

    def test_voice_finish_does_not_override_manual_pause(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.request_manual_pause()
        cursor = mock.Mock()
        stop_event = head_mouse.SafetyStopEvent()
        stop_event.block_external_actions()

        self.assertFalse(
            head_mouse.finish_voice_interaction(
                10.0, True, gestures, cursor, stop_event
            )
        )
        self.assertTrue(gestures.manual_paused)
        self.assertEqual(gestures.control_state, gestures.MANUAL_PAUSED)
        self.assertTrue(stop_event.external_actions_blocked())

    def test_voice_finish_cannot_reopen_queued_global_pause(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        stop_event = head_mouse.SafetyStopEvent()
        stop_event.request_pause_toggle()

        with mock.patch.object(
            gestures,
            "resume_after_voice",
            wraps=gestures.resume_after_voice,
        ) as resume:
            self.assertFalse(
                head_mouse.finish_voice_interaction(
                    10.0, True, gestures, mock.Mock(), stop_event
                )
            )
        resume.assert_not_called()
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertEqual(stop_event.consume_pause_toggles(), 1)
        self.assertEqual(gestures.voice_cooldown_until, 11.5)

    def test_pending_corner_transition_prevents_voice_gate_reopen(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        stop_event = head_mouse.SafetyStopEvent()
        stop_event.begin_recoverable_transition()

        with mock.patch.object(
            gestures,
            "resume_after_voice",
            wraps=gestures.resume_after_voice,
        ) as resume:
            self.assertFalse(
                head_mouse.finish_voice_interaction(
                    10.0, True, gestures, mock.Mock(), stop_event
                )
            )

        resume.assert_not_called()
        self.assertTrue(stop_event.recoverable_transition_pending())
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertEqual(gestures.control_state, gestures.ACTIVE)

    def test_voice_finish_without_fresh_face_keeps_gate_closed(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        stop_event = head_mouse.SafetyStopEvent()

        self.assertFalse(
            head_mouse.finish_voice_interaction(
                10.0, False, gestures, mock.Mock(), stop_event
            )
        )
        self.assertEqual(gestures.control_state, gestures.RECOVERING)
        self.assertEqual(gestures.tracking_issue, gestures.TRACKING_DELAY)
        self.assertTrue(stop_event.external_actions_blocked())

    def test_running_voice_helper_has_a_python_side_deadline(self):
        voice = head_mouse.VoiceDictation.__new__(head_mouse.VoiceDictation)
        process = mock.Mock()
        process.poll.return_value = None
        output_path = mock.Mock()
        voice.process = process
        voice.output_path = output_path
        voice.started_at = 10.0
        voice.listening = True
        voice.cleanup_thread = None

        with mock.patch.object(voice, "_cancel_in_background") as cancel:
            self.assertIsNone(
                voice.poll(10.0 + voice.LISTEN_TIMEOUT_SECONDS)
            )
            result = voice.poll(10.001 + voice.LISTEN_TIMEOUT_SECONDS)

        self.assertEqual(result[0], "")
        self.assertIn("시간 초과", result[1])
        self.assertFalse(voice.listening)
        self.assertIsNone(voice.process)
        self.assertIsNone(voice.output_path)
        self.assertIsNone(voice.started_at)
        cancel.assert_called_once_with(process, output_path)

    def test_failed_timeout_cleanup_is_retained_and_retried_on_close(self):
        voice = head_mouse.VoiceDictation.__new__(head_mouse.VoiceDictation)
        detached_process = mock.Mock()
        detached_output = mock.Mock()
        voice.process = None
        voice.output_path = None
        voice.started_at = None
        voice.listening = False
        voice.authorization_process = None
        voice.authorization_output_path = None
        voice.cleanup_thread = None
        voice.cleanup_failed = False
        voice.cleanup_process = None
        voice.cleanup_output_path = None
        voice.cleanup_lock = threading.Lock()
        detached_attempts = 0

        def cancel(process, output_path):
            nonlocal detached_attempts
            if process is detached_process:
                detached_attempts += 1
                return detached_attempts >= 2
            return True

        with mock.patch.object(voice, "_cancel_independently", side_effect=cancel):
            voice._cancel_in_background(detached_process, detached_output)
            voice.cleanup_thread.join(timeout=1.0)
            self.assertTrue(voice.cleanup_failed)
            self.assertIs(voice.cleanup_process, detached_process)
            self.assertIs(voice.cleanup_output_path, detached_output)

            voice.cancel()

        self.assertEqual(detached_attempts, 2)
        self.assertFalse(voice.cleanup_failed)
        self.assertIsNone(voice.cleanup_process)
        self.assertIsNone(voice.cleanup_output_path)

    def test_background_thread_start_failure_uses_bounded_sync_cleanup(self):
        voice = head_mouse.VoiceDictation.__new__(head_mouse.VoiceDictation)
        voice.cleanup_thread = None
        voice.cleanup_failed = False
        voice.cleanup_process = None
        voice.cleanup_output_path = None
        voice.cleanup_lock = threading.Lock()
        process = mock.Mock()
        output_path = mock.Mock()

        with (
            mock.patch.object(
                head_mouse.threading.Thread,
                "start",
                side_effect=RuntimeError("thread unavailable"),
            ),
            mock.patch.object(
                voice, "_cancel_independently", return_value=True
            ) as cancel,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            voice._cancel_in_background(process, output_path)

        cancel.assert_called_once_with(process, output_path)
        self.assertFalse(voice.cleanup_failed)
        self.assertIsNone(voice.cleanup_process)
        self.assertIsNone(voice.cleanup_output_path)

    def test_manual_pause_releases_drag_and_resume_requires_recovery(self):
        class FakeCursor:
            def __init__(self):
                self.stops = 0
                self.reacquire_requests = 0

            def stop(self, reacquire_position=False):
                self.stops += 1
                self.reacquire_requests += int(reacquire_position)

        class FakeVoice:
            listening = False

            def cancel_listening(self):
                raise AssertionError("not listening")

        mouse = FakeMouse()
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        gestures.drag_active = True
        cursor = FakeCursor()
        voice = FakeVoice()
        gate = head_mouse.SafetyStopEvent()

        gate.request_pause_toggle()
        events = head_mouse.process_manual_pause_toggles(
            gate.consume_pause_toggles(), True, gestures, cursor, voice
        )
        self.assertEqual(events, ["CONTROL PAUSED"])
        self.assertTrue(gestures.manual_paused)
        self.assertFalse(gestures.armed)
        self.assertEqual(mouse.ups, 1)
        self.assertEqual(cursor.reacquire_requests, 1)
        self.assertTrue(gate.external_actions_blocked())
        self.assertEqual(
            gestures.update(make_frame(left_brow_gap=0.20, right_brow_gap=0.20), 1.0).events,
            [],
        )

        gate.request_pause_toggle()
        events = head_mouse.process_manual_pause_toggles(
            gate.consume_pause_toggles(), True, gestures, cursor, voice
        )
        self.assertEqual(events, ["RECOVERY STARTED"])
        self.assertEqual(cursor.reacquire_requests, 2)
        for index in range(11):
            update = gestures.update(make_frame(), 1.1 + index / 30.0)
            self.assertFalse(update.allow_external_actions)
            self.assertTrue(gate.external_actions_blocked())
        update = gestures.update(make_frame(), 1.5)
        self.assertFalse(update.allow_external_actions)
        self.assertEqual(gestures.control_state, gestures.ACTIVE)
        self.assertTrue(gate.complete_pause_recovery())
        self.assertFalse(gate.external_actions_blocked())
        self.assertTrue(gestures.update(make_frame(), 1.6).allow_external_actions)

    def test_manual_resume_without_fresh_face_stays_paused(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.request_manual_pause()
        events = head_mouse.process_manual_pause_toggles(
            1, False, gestures, mock.Mock(), mock.Mock(listening=False)
        )
        self.assertEqual(events, ["Cannot resume: face not found"])
        self.assertTrue(gestures.manual_paused)

    def test_fresh_face_clears_stale_manual_pause_status_without_actions(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse)
        gestures.request_manual_pause()
        gestures.face_missing(1.0)
        self.assertEqual(
            gestures.status_message, "MANUAL PAUSED - FACE NOT FOUND"
        )

        gestures.observe_face_without_actions()

        self.assertTrue(gestures.manual_paused)
        self.assertFalse(gestures.armed)
        self.assertIsNone(gestures.face_missing_since)
        self.assertIsNone(gestures.tracking_issue)
        self.assertEqual(gestures.status_message, gestures.MANUAL_PAUSED)
        self.assertEqual(mouse.clicks + mouse.downs + len(mouse.scrolls), 0)

    def test_manual_resume_reports_tracking_delay(self):
        gestures = make_gestures()
        gestures.request_manual_pause()
        gestures.tracking_delayed(1.0)

        events = head_mouse.process_manual_pause_toggles(
            1, False, gestures, mock.Mock(), mock.Mock(listening=False)
        )

        self.assertEqual(events, ["Cannot resume: tracking delay"])
        self.assertTrue(gestures.manual_paused)

    def test_two_fast_pause_toggles_are_not_lost(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gate = head_mouse.SafetyStopEvent()
        gate.request_pause_toggle()
        gate.request_pause_toggle()
        events = head_mouse.process_manual_pause_toggles(
            gate.consume_pause_toggles(),
            True,
            gestures,
            mock.Mock(),
            mock.Mock(listening=False),
        )
        self.assertEqual(events, ["CONTROL PAUSED", "RECOVERY STARTED"])
        self.assertFalse(gestures.manual_paused)
        self.assertEqual(gestures.control_state, gestures.RECOVERING)
        self.assertTrue(gate.external_actions_blocked())

    def test_repeated_local_p_is_idempotent_and_cannot_resume(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gate = head_mouse.SafetyStopEvent()
        cursor = mock.Mock()
        voice = mock.Mock(listening=False)

        first = head_mouse.process_local_pause_request(
            gate, True, gestures, cursor, voice
        )
        repeated = head_mouse.process_local_pause_request(
            gate, True, gestures, cursor, voice
        )

        self.assertEqual(first, ["CONTROL PAUSED"])
        self.assertEqual(repeated, ["CONTROL PAUSED - PRESS R TO RESUME"])
        self.assertTrue(gestures.manual_paused)
        self.assertTrue(gate.external_actions_blocked())
        self.assertEqual(gate.consume_pause_toggles(), 0)

    def test_voice_cancel_failure_still_enters_manual_pause(self):
        class FailingVoice:
            listening = True

            def __init__(self):
                self.cancel_attempts = 0

            def cancel_listening(self):
                self.cancel_attempts += 1
                raise RuntimeError("helper still running")

        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gate = head_mouse.SafetyStopEvent()
        voice = FailingVoice()
        gate.request_pause_toggle()

        with contextlib.redirect_stderr(io.StringIO()):
            events = head_mouse.process_manual_pause_toggles(
                gate.consume_pause_toggles(),
                True,
                gestures,
                mock.Mock(),
                voice,
            )

        self.assertEqual(events, ["CONTROL PAUSED - VOICE CLEANUP"])
        self.assertTrue(gestures.manual_paused)
        self.assertFalse(gestures.armed)
        self.assertTrue(gate.external_actions_blocked())
        self.assertEqual(voice.cancel_attempts, 1)

    def test_global_pause_shortcut_requests_toggle_without_exit(self):
        required = (
            head_mouse.kCGEventFlagMaskControl | head_mouse.kCGEventFlagMaskAlternate
        )
        self.assertTrue(head_mouse.is_pause_shortcut(49, required))
        self.assertFalse(head_mouse.is_pause_shortcut(49, required, autorepeat=True))
        self.assertFalse(head_mouse.is_pause_shortcut(53, required))

        stop_event = head_mouse.SafetyStopEvent()
        hotkey = head_mouse.EmergencyHotkey(stop_event)
        with (
            mock.patch.object(
                head_mouse, "CGEventGetIntegerValueField", side_effect=(0, 49)
            ),
            mock.patch.object(head_mouse, "CGEventGetFlags", return_value=required),
        ):
            hotkey._callback(None, head_mouse.kCGEventKeyDown, "event", None)
        self.assertFalse(stop_event.is_set())
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertEqual(stop_event.consume_pause_toggles(), 1)

    def test_atomic_stop_is_immediate_and_blocks_action_after_inflight_one(self):
        stop_event = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(stop_event)
        action_entered = threading.Event()
        allow_action_to_finish = threading.Event()

        def fake_click(*args, **kwargs):
            action_entered.set()
            self.assertTrue(allow_action_to_finish.wait(timeout=1.0))

        with mock.patch.object(head_mouse.pyautogui, "click", side_effect=fake_click) as click:
            action_thread = threading.Thread(target=mouse.click)
            action_thread.start()
            self.assertTrue(action_entered.wait(timeout=1.0))
            stop_thread = threading.Thread(target=stop_event.set)
            stop_thread.start()
            self.assertTrue(stop_event.wait(timeout=0.02))
            allow_action_to_finish.set()
            action_thread.join(timeout=1.0)
            stop_thread.join(timeout=1.0)
            self.assertFalse(action_thread.is_alive())
            self.assertFalse(stop_thread.is_alive())
            self.assertTrue(stop_event.is_set())
            mouse.click()
        self.assertEqual(click.call_count, 1)

    def test_stopped_mouse_boundary_blocks_new_actions_but_allows_release(self):
        stop_event = threading.Event()
        stop_event.set()
        mouse = make_pyautogui_mouse(stop_event)
        with (
            mock.patch.object(head_mouse.pyautogui, "moveTo") as move,
            mock.patch.object(head_mouse.pyautogui, "click") as click,
            mock.patch.object(head_mouse.pyautogui, "mouseDown") as mouse_down,
            mock.patch.object(head_mouse.pyautogui, "mouseUp") as mouse_up,
            mock.patch.object(head_mouse.pyautogui, "scroll") as scroll,
            mock.patch.object(head_mouse, "CGEventCreateMouseEvent") as create,
            mock.patch.object(head_mouse, "CGEventPost") as post,
        ):
            self.assertFalse(mouse.move_to(1, 2))
            mouse.click()
            self.assertFalse(mouse.click_at(3, 4))
            self.assertFalse(mouse.double_click_phase_at(3, 4, 1))
            mouse.mouse_down()
            mouse.scroll(3)
            mouse.mouse_up()
        move.assert_not_called()
        click.assert_not_called()
        mouse_down.assert_not_called()
        scroll.assert_not_called()
        create.assert_not_called()
        post.assert_not_called()
        mouse_up.assert_called_once()

    def test_denied_input_permission_blocks_every_new_pyautogui_action(self):
        mouse = head_mouse.PyAutoGuiMouse(
            head_mouse.SafetyStopEvent(),
            post_event_access_check=lambda: False,
        )
        with (
            mock.patch.object(head_mouse.pyautogui, "moveTo") as move,
            mock.patch.object(head_mouse.pyautogui, "click") as click,
            mock.patch.object(head_mouse.pyautogui, "mouseDown") as mouse_down,
            mock.patch.object(head_mouse.pyautogui, "scroll") as scroll,
            mock.patch.object(head_mouse.pyautogui, "keyDown") as key_down,
            mock.patch.object(head_mouse, "CGEventCreateMouseEvent") as create,
            mock.patch.object(head_mouse, "CGEventSetIntegerValueField") as set_field,
            mock.patch.object(head_mouse, "CGEventPost") as post,
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertFalse(mouse.move_to(1, 2))
            self.assertFalse(mouse.click())
            self.assertFalse(mouse.click_at(3, 4))
            self.assertFalse(mouse.double_click_phase_at(3, 4, 1))
            self.assertFalse(mouse.mouse_down())
            self.assertFalse(mouse.scroll(3))
            self.assertFalse(mouse.hotkey("command", "tab"))

        move.assert_not_called()
        click.assert_not_called()
        mouse_down.assert_not_called()
        scroll.assert_not_called()
        key_down.assert_not_called()
        create.assert_not_called()
        set_field.assert_not_called()
        post.assert_not_called()
        self.assertEqual(errors.getvalue().count("입력 권한 필요"), 1)

    def test_native_double_click_phases_set_click_state_without_mouse_move(self):
        mouse = make_pyautogui_mouse(head_mouse.SafetyStopEvent())
        down_one, up_one, down_two, up_two = (object() for _ in range(4))
        with (
            mock.patch.object(
                head_mouse,
                "CGEventCreateMouseEvent",
                side_effect=(down_one, up_one, down_two, up_two),
            ) as create,
            mock.patch.object(
                head_mouse, "CGEventSetIntegerValueField"
            ) as set_field,
            mock.patch.object(head_mouse, "CGEventPost") as post,
            mock.patch.object(head_mouse.pyautogui, "failSafeCheck") as fail_safe,
            mock.patch.object(head_mouse.pyautogui, "click") as click,
            mock.patch.object(head_mouse.pyautogui, "moveTo") as move,
        ):
            self.assertTrue(mouse.double_click_phase_at(12, 34, 1))
            self.assertTrue(mouse.double_click_phase_at(12, 34, 2))

        expected_point = (12.0, 34.0)
        self.assertEqual(
            create.call_args_list,
            [
                mock.call(
                    None,
                    head_mouse.kCGEventLeftMouseDown,
                    expected_point,
                    head_mouse.kCGMouseButtonLeft,
                ),
                mock.call(
                    None,
                    head_mouse.kCGEventLeftMouseUp,
                    expected_point,
                    head_mouse.kCGMouseButtonLeft,
                ),
                mock.call(
                    None,
                    head_mouse.kCGEventLeftMouseDown,
                    expected_point,
                    head_mouse.kCGMouseButtonLeft,
                ),
                mock.call(
                    None,
                    head_mouse.kCGEventLeftMouseUp,
                    expected_point,
                    head_mouse.kCGMouseButtonLeft,
                ),
            ],
        )
        self.assertEqual(
            set_field.call_args_list,
            [
                mock.call(down_one, head_mouse.kCGMouseEventClickState, 1),
                mock.call(up_one, head_mouse.kCGMouseEventClickState, 1),
                mock.call(down_two, head_mouse.kCGMouseEventClickState, 2),
                mock.call(up_two, head_mouse.kCGMouseEventClickState, 2),
            ],
        )
        self.assertEqual(
            post.call_args_list,
            [
                mock.call(head_mouse.kCGHIDEventTap, down_one),
                mock.call(head_mouse.kCGHIDEventTap, up_one),
                mock.call(head_mouse.kCGHIDEventTap, down_two),
                mock.call(head_mouse.kCGHIDEventTap, up_two),
            ],
        )
        self.assertEqual(fail_safe.call_count, 2)
        click.assert_not_called()
        move.assert_not_called()

    def test_native_double_click_phase_fails_closed_if_event_creation_fails(self):
        mouse = make_pyautogui_mouse(head_mouse.SafetyStopEvent())
        with (
            mock.patch.object(
                head_mouse,
                "CGEventCreateMouseEvent",
                side_effect=(object(), None),
            ),
            mock.patch.object(
                head_mouse, "CGEventSetIntegerValueField"
            ) as set_field,
            mock.patch.object(head_mouse, "CGEventPost") as post,
            mock.patch.object(head_mouse.pyautogui, "failSafeCheck"),
        ):
            self.assertFalse(mouse.double_click_phase_at(12, 34, 1))
        set_field.assert_not_called()
        post.assert_not_called()

        with self.assertRaises(ValueError):
            mouse.double_click_phase_at(12, 34, 3)

    def test_guarded_corner_target_stays_at_last_safe_position(self):
        stop_event = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(stop_event)
        safe = mock.Mock(x=410.0, y=305.0)
        with (
            mock.patch.object(head_mouse, "CGEventCreate", return_value="current"),
            mock.patch.object(head_mouse, "CGEventGetLocation", return_value=safe),
            mock.patch.object(
                head_mouse, "CGEventCreateMouseEvent", return_value="up"
            ),
            mock.patch.object(head_mouse, "CGEventPost"),
            mock.patch.object(head_mouse, "CGWarpMouseCursorPosition") as warp,
            mock.patch.object(head_mouse.pyautogui, "moveTo") as move,
        ):
            self.assertFalse(mouse.move_to(0, 0))

        move.assert_not_called()
        warp.assert_not_called()
        self.assertFalse(stop_event.is_set())
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertTrue(stop_event.recoverable_transition_pending())
        self.assertFalse(stop_event.complete_pause_recovery())
        notice = mouse.consume_corner_recovery()
        self.assertEqual(notice.restore_point, (410, 305))
        self.assertTrue(notice.position_ready)

    def test_runtime_corner_exception_warps_to_last_safe_position(self):
        stop_event = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(stop_event)
        safe = mock.Mock(x=410.0, y=305.0)
        corner = mock.Mock(x=0.0, y=0.0)
        fail_safe = head_mouse.pyautogui.FailSafeException("corner")
        with (
            mock.patch.object(head_mouse, "CGEventCreate", return_value="current"),
            mock.patch.object(
                head_mouse,
                "CGEventGetLocation",
                side_effect=(safe, corner),
            ),
            mock.patch.object(
                head_mouse, "CGEventCreateMouseEvent", return_value="up"
            ),
            mock.patch.object(head_mouse, "CGEventPost"),
            mock.patch.object(
                head_mouse, "CGWarpMouseCursorPosition", return_value=0
            ) as warp,
            mock.patch.object(head_mouse.pyautogui, "click", side_effect=fail_safe),
        ):
            self.assertFalse(mouse.click())

        warp.assert_called_once_with((410.0, 305.0))
        self.assertFalse(stop_event.is_set())
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertTrue(stop_event.recoverable_transition_pending())
        notice = mouse.consume_corner_recovery()
        self.assertEqual(notice.restore_point, (410, 305))

    def test_failed_native_button_release_never_warps_a_held_drag(self):
        stop_event = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(stop_event)
        mouse._last_safe_position = (410, 305)
        corner = mock.Mock(x=0.0, y=0.0)
        with (
            mock.patch.object(head_mouse, "CGEventCreate", return_value="current"),
            mock.patch.object(head_mouse, "CGEventGetLocation", return_value=corner),
            mock.patch.object(
                mouse, "_post_native_left_mouse_up", return_value=False
            ),
            mock.patch.object(head_mouse, "CGWarpMouseCursorPosition") as warp,
        ):
            notice = mouse._begin_corner_recovery()

        warp.assert_not_called()
        self.assertFalse(notice.mouse_button_released)
        self.assertFalse(notice.position_ready)
        self.assertFalse(stop_event.is_set())
        self.assertTrue(stop_event.external_actions_blocked())

    def test_negative_secondary_display_position_is_remembered_as_safe(self):
        mouse = make_pyautogui_mouse(head_mouse.SafetyStopEvent())
        with mock.patch.object(head_mouse.pyautogui, "FAILSAFE_POINTS", [(0, 0)]):
            mouse._remember_safe_position((-320, 240))
        self.assertEqual(mouse._last_safe_position, (-320, 240))

    def test_position_sampler_detects_physical_corner_without_mouse_action(self):
        stop_event = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(stop_event)
        mouse._last_safe_position = (320, 240)
        corner = mock.Mock(x=0.0, y=0.0)
        with (
            mock.patch.object(head_mouse, "CGEventCreate", return_value="current"),
            mock.patch.object(
                head_mouse,
                "CGEventGetLocation",
                side_effect=(corner, corner),
            ),
            mock.patch.object(
                mouse, "_post_native_left_mouse_up", return_value=True
            ),
            mock.patch.object(
                head_mouse, "CGWarpMouseCursorPosition", return_value=0
            ) as warp,
        ):
            self.assertEqual(mouse.sample_safe_position(), (0, 0))

        warp.assert_called_once_with((320.0, 240.0))
        self.assertTrue(mouse.corner_recovery_pending)
        self.assertTrue(stop_event.recoverable_transition_pending())
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertFalse(stop_event.is_set())

    def test_corner_without_safe_history_uses_screen_center(self):
        stop_event = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(stop_event)
        corner = mock.Mock(x=0.0, y=0.0)
        with (
            mock.patch.object(head_mouse, "CGEventCreate", return_value="current"),
            mock.patch.object(head_mouse, "CGEventGetLocation", return_value=corner),
            mock.patch.object(head_mouse.pyautogui, "size", return_value=(1000, 800)),
            mock.patch.object(
                head_mouse, "CGEventCreateMouseEvent", return_value="up"
            ),
            mock.patch.object(head_mouse, "CGEventPost"),
            mock.patch.object(
                head_mouse, "CGWarpMouseCursorPosition", return_value=0
            ) as warp,
        ):
            mouse._begin_corner_recovery()

        warp.assert_called_once_with((500.0, 400.0))
        notice = mouse.consume_corner_recovery()
        self.assertEqual(notice.restore_point, (500, 400))

    def test_missing_post_event_preflight_api_fails_closed(self):
        mouse = head_mouse.PyAutoGuiMouse(
            head_mouse.SafetyStopEvent(),
            post_event_access_check=42,
        )
        with (
            mock.patch.object(head_mouse.pyautogui, "click") as click,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertFalse(mouse.click())
        click.assert_not_called()

    def test_hotkey_presses_in_order_and_releases_modifiers_in_reverse(self):
        mouse = make_pyautogui_mouse(head_mouse.SafetyStopEvent())
        calls = []
        with (
            mock.patch.object(
                head_mouse.pyautogui,
                "keyDown",
                side_effect=lambda key, **kwargs: calls.append(("down", key)),
            ),
            mock.patch.object(
                head_mouse.pyautogui,
                "press",
                side_effect=lambda key, **kwargs: calls.append(("press", key)),
            ),
            mock.patch.object(
                head_mouse.pyautogui,
                "keyUp",
                side_effect=lambda key, **kwargs: calls.append(("up", key)),
            ),
        ):
            self.assertTrue(mouse.hotkey("command", "shift", "p"))
        self.assertEqual(
            calls,
            [
                ("down", "command"),
                ("down", "shift"),
                ("press", "p"),
                ("up", "shift"),
                ("up", "command"),
            ],
        )

    def test_hotkey_releases_modifier_when_base_key_fails(self):
        mouse = make_pyautogui_mouse(head_mouse.SafetyStopEvent())
        with (
            mock.patch.object(head_mouse.pyautogui, "keyDown") as key_down,
            mock.patch.object(
                head_mouse.pyautogui,
                "press",
                side_effect=RuntimeError("press failed"),
            ),
            mock.patch.object(head_mouse.pyautogui, "keyUp") as key_up,
        ):
            with self.assertRaisesRegex(RuntimeError, "press failed"):
                mouse.hotkey("command", "q")
        key_down.assert_called_once_with("command", _pause=False)
        key_up.assert_called_once_with("command", _pause=False)

    def test_hotkey_final_target_check_runs_inside_action_gate(self):
        mouse = make_pyautogui_mouse(head_mouse.SafetyStopEvent())
        with (
            mock.patch.object(head_mouse.pyautogui, "keyDown") as key_down,
            mock.patch.object(head_mouse.pyautogui, "press") as press,
        ):
            self.assertFalse(
                mouse.hotkey("command", "tab", final_check=lambda: False)
            )
        key_down.assert_not_called()
        press.assert_not_called()

    def test_emergency_stop_between_modifier_and_key_aborts_hotkey(self):
        gate = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(gate)

        def stop_after_modifier(*args, **kwargs):
            gate.set()

        with (
            mock.patch.object(
                head_mouse.pyautogui,
                "keyDown",
                side_effect=stop_after_modifier,
            ),
            mock.patch.object(head_mouse.pyautogui, "press") as press,
            mock.patch.object(head_mouse.pyautogui, "keyUp") as key_up,
        ):
            self.assertFalse(mouse.hotkey("command", "q"))
        press.assert_not_called()
        key_up.assert_called_once_with("command", _pause=False)

    def test_modifier_release_failure_uses_quartz_fallback_and_stops(self):
        gate = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(gate)
        with (
            mock.patch.object(head_mouse.pyautogui, "keyDown"),
            mock.patch.object(head_mouse.pyautogui, "press"),
            mock.patch.object(
                head_mouse.pyautogui,
                "keyUp",
                side_effect=(OSError("first"), OSError("retry")),
            ),
            mock.patch.object(
                head_mouse,
                "CGEventCreateKeyboardEvent",
                return_value="native-up",
            ) as create,
            mock.patch.object(head_mouse, "CGEventPost") as post,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertFalse(mouse.hotkey("command", "q"))
        create.assert_called_once_with(None, 55, False)
        post.assert_called_once_with(head_mouse.kCGHIDEventTap, "native-up")
        self.assertTrue(gate.is_set())

    def test_corner_modifier_release_failure_cannot_auto_resume(self):
        gate = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(gate)
        fail_safe = head_mouse.pyautogui.FailSafeException("corner")
        notice = head_mouse.CornerRecoveryNotice((200, 100), True, True)

        def begin_corner_recovery():
            gate.begin_recoverable_transition()
            return notice

        with (
            mock.patch.object(head_mouse.pyautogui, "keyDown"),
            mock.patch.object(head_mouse.pyautogui, "press"),
            mock.patch.object(
                head_mouse.pyautogui,
                "keyUp",
                side_effect=(fail_safe, fail_safe),
            ),
            mock.patch.object(
                head_mouse, "CGEventCreateKeyboardEvent", return_value=None
            ),
            mock.patch.object(
                mouse,
                "_begin_corner_recovery",
                side_effect=begin_corner_recovery,
            ) as begin_corner,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertFalse(mouse.hotkey("command", "q"))

        self.assertTrue(gate.is_set())
        self.assertTrue(gate.external_actions_blocked())
        begin_corner.assert_called_once_with()

    def test_voice_app_switch_requires_same_frontmost_app(self):
        gate = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(gate)
        shortcut = sa.parse_voice_shortcut("앱 전환해줘")
        self.assertIsNotNone(shortcut)
        with (
            mock.patch.object(
                mouse, "post_event_access_allowed", return_value=True
            ) as preflight,
            mock.patch.object(mouse, "hotkey", return_value=True) as hotkey,
        ):
            executed, detail = head_mouse.execute_voice_shortcut(
                shortcut,
                44,
                mouse,
                gate,
                frontmost_pid_fn=lambda: 44,
            )
        self.assertTrue(executed)
        self.assertEqual(detail, "앱 전환")
        preflight.assert_called_once_with()
        hotkey.assert_called_once()
        self.assertEqual(hotkey.call_args.args, ("command", "tab"))

        with mock.patch.object(mouse, "hotkey") as changed_hotkey:
            executed, detail = head_mouse.execute_voice_shortcut(
                shortcut,
                44,
                mouse,
                gate,
                frontmost_pid_fn=lambda: 55,
            )
        self.assertFalse(executed)
        self.assertEqual(detail, "대상 앱 변경")
        changed_hotkey.assert_not_called()

    def test_preview_focus_resolves_to_external_controllable_app(self):
        context = sa.WindowContext(
            identity=(44, 9001),
            anchor=(400.0, 300.0),
            bounds=(0.0, 0.0, 800.0, 600.0),
        )
        context_fn = mock.Mock(return_value=context)

        resolved = head_mouse.frontmost_pid_below_own_preview(
            123,
            123,
            (400.0, 300.0),
            (1920.0, 1080.0),
            lambda _point: (44, 9001),
            context_fn=context_fn,
        )

        self.assertEqual(resolved, 44)
        context_fn.assert_called_once()
        self.assertEqual(
            context_fn.call_args.kwargs["ignored_owner_pids"],
            (123,),
        )

    def test_internal_pid_recognizes_preview_and_voice_helper_only(self):
        helper = mock.Mock()
        helper.bundleIdentifier.return_value = (
            head_mouse.HEAD_MOUSE_VOICE_BUNDLE_ID
        )
        external = mock.Mock()
        external.bundleIdentifier.return_value = "com.example.external"

        self.assertTrue(
            head_mouse.is_internal_head_mouse_pid(
                123,
                123,
                application_lookup_fn=lambda pid: external,
            )
        )
        self.assertTrue(
            head_mouse.is_internal_head_mouse_pid(
                77,
                123,
                application_lookup_fn=lambda pid: helper,
            )
        )
        self.assertFalse(
            head_mouse.is_internal_head_mouse_pid(
                44,
                123,
                application_lookup_fn=lambda pid: external,
            )
        )

    def test_cursor_fallback_cannot_replace_frozen_destructive_app_pid(self):
        mismatched_context = sa.WindowContext(
            identity=(55, 9002),
            anchor=(700.0, 500.0),
            bounds=(500.0, 200.0, 800.0, 600.0),
        )

        frozen_pid, anchor, identity = (
            head_mouse.freeze_requested_frontmost_context(
                44,
                mismatched_context,
            )
        )

        self.assertEqual(frozen_pid, 44)
        self.assertIsNone(anchor)
        self.assertIsNone(identity)

        matching_context = sa.WindowContext(
            identity=(44, 9001),
            anchor=(400.0, 300.0),
            bounds=(0.0, 0.0, 800.0, 600.0),
        )
        self.assertEqual(
            head_mouse.freeze_requested_frontmost_context(
                44,
                matching_context,
            ),
            (44, (400.0, 300.0), (44, 9001)),
        )

    def test_voice_helper_focus_scans_behind_all_internal_windows(self):
        context = sa.WindowContext(
            identity=(44, 9001),
            anchor=(400.0, 300.0),
            bounds=(0.0, 0.0, 800.0, 600.0),
        )
        context_fn = mock.Mock(return_value=context)

        resolved = head_mouse.frontmost_pid_below_own_preview(
            77,
            123,
            (400.0, 300.0),
            (1920.0, 1080.0),
            lambda _point: (44, 9001),
            context_fn=context_fn,
            ignored_owner_pids=(123, 77),
        )

        self.assertEqual(resolved, 44)
        self.assertEqual(
            context_fn.call_args.kwargs["ignored_owner_pids"],
            (123, 77),
        )

    def test_voice_helper_scan_failure_returns_internal_pid_for_cache_filter(self):
        resolved = head_mouse.frontmost_pid_below_own_preview(
            77,
            123,
            (400.0, 300.0),
            (1920.0, 1080.0),
            lambda _point: None,
            context_fn=lambda *args, **kwargs: None,
            ignored_owner_pids=(123, 77),
        )
        self.assertEqual(resolved, 77)
        helper = mock.Mock()
        helper.bundleIdentifier.return_value = (
            head_mouse.HEAD_MOUSE_VOICE_BUNDLE_ID
        )
        self.assertTrue(
            head_mouse.is_internal_head_mouse_pid(
                resolved,
                123,
                application_lookup_fn=lambda pid: helper,
            )
        )

    def test_external_frontmost_pid_does_not_scan_behind_it(self):
        context_fn = mock.Mock()
        self.assertEqual(
            head_mouse.frontmost_pid_below_own_preview(
                44,
                123,
                (400.0, 300.0),
                (1920.0, 1080.0),
                lambda _point: (44, 9001),
                context_fn=context_fn,
            ),
            44,
        )
        context_fn.assert_not_called()

    def test_focus_restore_requires_actual_frontmost_process(self):
        gate = head_mouse.SafetyStopEvent()
        application = mock.Mock()
        application.activateWithOptions_.return_value = True

        restored = head_mouse.restore_frozen_application_focus(
            44,
            gate,
            manual_paused_fn=lambda: False,
            actual_frontmost_pid_fn=lambda: 999,
            application_lookup_fn=lambda _pid: application,
            timeout=0.0,
        )

        self.assertFalse(restored)
        application.activateWithOptions_.assert_called_once()

    def test_focus_restore_succeeds_only_after_real_focus_changes(self):
        gate = head_mouse.SafetyStopEvent()
        application = mock.Mock()
        application.activateWithOptions_.return_value = True
        pids = iter((999, 44))

        restored = head_mouse.restore_frozen_application_focus(
            44,
            gate,
            manual_paused_fn=lambda: False,
            actual_frontmost_pid_fn=lambda: next(pids),
            application_lookup_fn=lambda _pid: application,
            timeout=0.25,
        )

        self.assertTrue(restored)

    def test_focus_restore_waits_for_normal_delayed_appkit_activation(self):
        gate = head_mouse.SafetyStopEvent()
        application = mock.Mock()
        application.activateWithOptions_.return_value = True
        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        restored = head_mouse.restore_frozen_application_focus(
            44,
            gate,
            manual_paused_fn=lambda: False,
            actual_frontmost_pid_fn=lambda: (
                44 if clock[0] >= 0.30 else 999
            ),
            application_lookup_fn=lambda _pid: application,
            timeout=1.0,
            retry_interval=0.10,
            monotonic_fn=lambda: clock[0],
            sleep_fn=advance,
        )

        self.assertTrue(restored)
        self.assertGreaterEqual(
            application.activateWithOptions_.call_count,
            2,
        )

    def test_focus_restore_can_succeed_after_activation_returns_false(self):
        gate = head_mouse.SafetyStopEvent()
        application = mock.Mock()
        application.activateWithOptions_.return_value = False
        clock = [0.0]

        restored = head_mouse.restore_frozen_application_focus(
            44,
            gate,
            manual_paused_fn=lambda: False,
            actual_frontmost_pid_fn=lambda: (
                44 if clock[0] >= 0.04 else 999
            ),
            application_lookup_fn=lambda _pid: application,
            timeout=0.5,
            monotonic_fn=lambda: clock[0],
            sleep_fn=lambda seconds: clock.__setitem__(
                0,
                clock[0] + seconds,
            ),
        )

        self.assertTrue(restored)

    def test_restored_window_context_rebinds_only_same_frontmost_pid(self):
        context = mock.Mock()
        context.identity = (44, 9002)
        context.anchor = (500.0, 300.0)
        context_fn = mock.Mock(return_value=context)

        restored = head_mouse.restored_application_window_context(
            44,
            (400.0, 300.0),
            (1920.0, 1080.0),
            lambda _point: (44, 9002),
            current_frontmost_pid_fn=lambda: 44,
            context_fn=context_fn,
            ignored_owner_pids=(123,),
        )

        self.assertIs(restored, context)
        self.assertEqual(
            context_fn.call_args.kwargs["ignored_owner_pids"],
            (123,),
        )

        wrong_context = mock.Mock()
        wrong_context.identity = (55, 9003)
        self.assertIsNone(
            head_mouse.restored_application_window_context(
                44,
                (400.0, 300.0),
                (1920.0, 1080.0),
                lambda _point: (55, 9003),
                current_frontmost_pid_fn=lambda: 44,
                context_fn=lambda *_args, **_kwargs: wrong_context,
            )
        )

    def test_voice_agent_scroll_posts_real_bounded_scroll(self):
        gate = head_mouse.SafetyStopEvent()
        mouse = mock.Mock()
        mouse.post_event_access_allowed.return_value = True
        mouse.scroll.return_value = True
        decision = head_mouse.VoiceAgentDecision(
            head_mouse.VoiceAgentTool.SCROLL,
            direction="down",
            amount=2,
            confidence=1.0,
        )

        executed, detail = head_mouse.execute_voice_agent_decision(
            decision,
            44,
            mouse,
            gate,
            frontmost_pid_fn=lambda: 44,
        )

        self.assertTrue(executed)
        self.assertEqual(detail, "아래로 스크롤")
        mouse.scroll.assert_called_once_with(-12)

    def test_voice_agent_app_open_verifies_executor_result(self):
        gate = head_mouse.SafetyStopEvent()
        activate = mock.Mock(return_value=(True, "Terminal 열기"))
        decision = head_mouse.VoiceAgentDecision(
            head_mouse.VoiceAgentTool.ACTIVATE_APP,
            target="Terminal",
            confidence=1.0,
        )

        executed, detail = head_mouse.execute_voice_agent_decision(
            decision,
            None,
            mock.Mock(),
            gate,
            application_activate_fn=activate,
        )

        self.assertTrue(executed)
        self.assertEqual(detail, "Terminal 열기")
        activate.assert_called_once_with("Terminal")

    def test_voice_agent_web_search_opens_encoded_google_url(self):
        gate = head_mouse.SafetyStopEvent()
        open_web = mock.Mock(return_value=(True, "검색 열기"))
        decision = head_mouse.VoiceAgentDecision(
            head_mouse.VoiceAgentTool.WEB_SEARCH,
            query="선글라스 추천",
            browser="chrome",
            confidence=1.0,
        )

        executed, detail = head_mouse.execute_voice_agent_decision(
            decision,
            None,
            mock.Mock(),
            gate,
            web_open_fn=open_web,
        )

        self.assertTrue(executed)
        self.assertEqual(detail, "검색 열기")
        open_web.assert_called_once_with(
            "https://www.google.com/search?q=%EC%84%A0%EA%B8%80%EB%9D%BC%EC%8A%A4+%EC%B6%94%EC%B2%9C",
            "chrome",
        )

    def test_voice_agent_search_uses_explicit_provider_endpoint(self):
        gate = head_mouse.SafetyStopEvent()
        open_web = mock.Mock(return_value=(True, "검색 열기"))
        decision = head_mouse.parse_deterministic_voice_agent_decision(
            "네이버에 안녕 검색해줘"
        )

        executed, _detail = head_mouse.execute_voice_agent_decision(
            decision,
            None,
            mock.Mock(),
            gate,
            web_open_fn=open_web,
            preferred_search_engine="duckduckgo",
        )

        self.assertTrue(executed)
        opened_url, browser = open_web.call_args.args
        self.assertEqual(browser, "default")
        self.assertEqual(
            opened_url,
            "https://search.naver.com/search.naver?"
            "query=%EC%95%88%EB%85%95",
        )

    def test_unspecified_search_uses_learned_provider_without_changing_query(self):
        gate = head_mouse.SafetyStopEvent()
        open_web = mock.Mock(return_value=(True, "검색 열기"))
        decision = head_mouse.parse_deterministic_voice_agent_decision(
            "안녕 검색해줘"
        )
        self.assertEqual(decision.search_engine, "")

        executed, _detail = head_mouse.execute_voice_agent_decision(
            decision,
            None,
            mock.Mock(),
            gate,
            web_open_fn=open_web,
            preferred_search_engine="daum",
        )

        self.assertTrue(executed)
        opened_url, _browser = open_web.call_args.args
        self.assertEqual(
            opened_url,
            "https://search.daum.net/search?q=%EC%95%88%EB%85%95",
        )
        self.assertNotIn(
            "%EB%8B%A4%EC%9D%8C%EC%97%90",
            opened_url,
        )

    def test_unspecified_search_uses_newly_supported_learned_provider(self):
        gate = head_mouse.SafetyStopEvent()
        open_web = mock.Mock(return_value=(True, "검색 열기"))
        decision = head_mouse.parse_deterministic_voice_agent_decision(
            "안녕 검색해줘"
        )

        executed, _detail = head_mouse.execute_voice_agent_decision(
            decision,
            None,
            mock.Mock(),
            gate,
            web_open_fn=open_web,
            preferred_search_engine="bing",
        )

        self.assertTrue(executed)
        open_web.assert_called_once_with(
            "https://www.bing.com/search?q=%EC%95%88%EB%85%95",
            "default",
        )

    def test_spoken_google_prefix_is_not_put_into_search_query(self):
        gate = head_mouse.SafetyStopEvent()
        open_web = mock.Mock(return_value=(True, "검색 열기"))
        decision = head_mouse.parse_deterministic_voice_agent_decision(
            "Google에 선글라스 검색해줘"
        )

        self.assertIsNotNone(decision)
        executed, _detail = head_mouse.execute_voice_agent_decision(
            decision,
            None,
            mock.Mock(),
            gate,
            web_open_fn=open_web,
        )

        self.assertTrue(executed)
        opened_url, browser = open_web.call_args.args
        self.assertEqual(browser, "default")
        self.assertEqual(
            opened_url,
            "https://www.google.com/search?q=%EC%84%A0%EA%B8%80%EB%9D%BC%EC%8A%A4",
        )
        self.assertNotIn("Google", opened_url)

    def test_explicit_desktop_open_parser_is_exact_and_location_scoped(self):
        root = head_mouse.parse_desktop_open_intent("바탕화면 열어줘")
        folder = head_mouse.parse_desktop_open_intent(
            "바탕화면에서 무제 폴더 켜줘"
        )
        file_item = head_mouse.parse_desktop_open_intent(
            "데스크톱에 report.pdf 열어줘"
        )
        spoken_file = head_mouse.parse_desktop_open_intent(
            "바탕화면에서 무제파일 열어줘"
        )

        self.assertEqual(root, head_mouse.DesktopOpenIntent())
        self.assertIsNotNone(folder)
        self.assertEqual(folder.kind, "folder")
        self.assertIn("무제 폴더", folder.names)
        self.assertEqual(
            file_item,
            head_mouse.DesktopOpenIntent(("report.pdf",), "file"),
        )
        self.assertEqual(spoken_file.kind, "item")
        self.assertIn("무제파일", spoken_file.names)
        for text in (
            "무제 폴더 열어줘",
            "바탕화면에서 파일 삭제해줘",
            "바탕화면 전체 지워줘",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    head_mouse.parse_desktop_open_intent(text)
                )

    def test_english_desktop_commands_use_the_grounded_local_resolver(self):
        root = head_mouse.parse_desktop_open_intent("Open the Desktop")
        folder = head_mouse.parse_desktop_open_intent(
            "Open the Untitled folder on the desktop"
        )
        file_item = head_mouse.parse_desktop_open_intent(
            "Please open report.pdf from my Desktop"
        )
        reveal = head_mouse.parse_desktop_open_intent(
            "Find the quarterly report file on the Desktop"
        )
        location_first = head_mouse.parse_desktop_open_intent(
            "On the Desktop, open the Project folder please"
        )

        self.assertEqual(root, head_mouse.DesktopOpenIntent())
        self.assertEqual(folder.kind, "folder")
        self.assertEqual(folder.action, "open")
        self.assertIn("Untitled", folder.names)
        self.assertEqual(file_item.kind, "file")
        self.assertEqual(file_item.names, ("report.pdf",))
        self.assertEqual(reveal.kind, "item")
        self.assertEqual(reveal.action, "reveal")
        self.assertEqual(location_first.kind, "folder")
        self.assertIn("Project", location_first.names)

        for text in (
            "Delete report.pdf from the Desktop",
            "Open report.pdf from the Desktop then delete it",
            "Open a file",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    head_mouse.parse_desktop_open_intent(text)
                )

    def test_english_grounded_command_and_global_parsers_are_available(self):
        with tempfile.TemporaryDirectory() as temporary:
            desktop = Path(temporary)
            (desktop / "Untitled").mkdir()
            intent = head_mouse.resolve_desktop_command_intent(
                "Open the Untitled folder on the Desktop",
                desktop_dir=desktop,
            )
            self.assertIsNotNone(intent)
        self.assertEqual(
            head_mouse.parse_deterministic_voice_agent_decision(
                "Open Chrome"
            ).tool,
            head_mouse.VoiceAgentTool.ACTIVATE_APP,
        )
        self.assertEqual(
            head_mouse.parse_deterministic_voice_agent_decision(
                "Search Google for sunglasses"
            ).tool,
            head_mouse.VoiceAgentTool.WEB_SEARCH,
        )
        self.assertEqual(
            head_mouse.parse_deterministic_voice_agent_decision(
                "Open https://example.com"
            ).tool,
            head_mouse.VoiceAgentTool.OPEN_URL,
        )
        self.assertTrue(
            head_mouse.must_bypass_general_agent("Open the Desktop")
        )

    def test_compound_desktop_command_is_not_parsed_as_one_long_name(self):
        for text in (
            "바탕화면에서 무제 폴더 열고 그 안에서 보고서 파일 열어줘",
            "바탕화면에서 무제 폴더 열고 구글에 안녕 검색해줘",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    head_mouse.parse_desktop_open_intent(text)
                )
                self.assertIsNone(
                    head_mouse.parse_unscoped_desktop_folder_intent(text)
                )

    def test_local_compound_plan_supports_visible_file_then_web_search(self):
        plan = head_mouse.parse_local_compound_plan(
            "보고서.pdf 열고 네이버에 내용 검색해줘"
        )

        self.assertIsNotNone(plan)
        self.assertTrue(plan.requires_screen_action)
        first, final = plan.steps
        self.assertEqual(first.kind, "screen")
        self.assertEqual(first.command, "보고서.pdf 열어줘")
        self.assertEqual(final.kind, "agent")
        self.assertEqual(final.agent_decision.search_engine, "naver")
        self.assertEqual(final.agent_decision.query, "내용")

    def test_local_compound_plan_supports_grounded_desktop_then_search(self):
        with tempfile.TemporaryDirectory() as temporary:
            desktop = Path(temporary)
            (desktop / "무제 폴더").mkdir()

            plan = head_mouse.parse_local_compound_plan(
                "무제 폴더 열고 덕덕고에 안녕 검색해줘",
                desktop_dir=desktop,
            )

        self.assertIsNotNone(plan)
        self.assertFalse(plan.requires_screen_action)
        first, final = plan.steps
        self.assertEqual(first.kind, "desktop")
        self.assertEqual(first.desktop_intent.kind, "folder")
        self.assertEqual(final.agent_decision.search_engine, "duckduckgo")
        self.assertEqual(final.agent_decision.query, "안녕")

    def test_nested_screen_compound_stays_with_iterative_computer_agent(self):
        text = "무제 폴더 열고 그 안에서 보고서 파일 열어줘"

        self.assertIsNone(head_mouse.parse_local_compound_plan(text))
        self.assertFalse(head_mouse.prefer_local_voice_command(text))

    def test_browser_then_search_compound_is_one_target_independent_action(self):
        text = "크롬 열고 네이버에 안녕 검색해줘"

        decision = head_mouse.parse_deterministic_voice_agent_decision(text)
        self.assertEqual(decision.tool, head_mouse.VoiceAgentTool.WEB_SEARCH)
        self.assertEqual(decision.browser, "chrome")
        self.assertFalse(head_mouse.prefer_local_voice_command(text))
        self.assertTrue(head_mouse.text_command_runs_without_frozen_target(text))

    def test_compound_followup_tracks_choice_and_confirmation_request_ids(self):
        decision = head_mouse.parse_deterministic_voice_agent_decision(
            "네이버에 안녕 검색해줘"
        )
        pending = head_mouse.bind_compound_followup_submission(
            None,
            10,
            followup_decision=decision,
            source="voice",
        )

        pending = head_mouse.bind_compound_followup_submission(
            pending,
            11,
            prompt_reply=True,
        )
        pending, ready = head_mouse.consume_compound_followup_result(
            pending,
            10,
            True,
        )
        self.assertIsNone(ready)
        self.assertEqual(pending.request_id, 11)

        pending = head_mouse.bind_compound_followup_submission(
            pending,
            12,
            prompt_reply=True,
        )
        pending, ready = head_mouse.consume_compound_followup_result(
            pending,
            12,
            True,
        )
        self.assertIsNone(pending)
        self.assertIsNotNone(ready)
        self.assertEqual(ready.decision, decision)
        self.assertEqual(ready.source, "voice")

    def test_compound_followup_failure_cancel_and_timeout_never_run_next_step(self):
        decision = head_mouse.parse_deterministic_voice_agent_decision(
            "안녕 검색해줘"
        )
        pending = head_mouse.bind_compound_followup_submission(
            None,
            20,
            followup_decision=decision,
        )
        pending, ready = head_mouse.consume_compound_followup_result(
            pending,
            20,
            False,
        )
        self.assertIsNone(pending)
        self.assertIsNone(ready)

        pending = head_mouse.bind_compound_followup_submission(
            None,
            21,
            followup_decision=decision,
        )
        self.assertIsNone(
            head_mouse.discard_inactive_compound_followup(
                pending,
                screen_busy=False,
                prompt_pending=False,
            )
        )
        self.assertEqual(
            head_mouse.discard_inactive_compound_followup(
                pending,
                screen_busy=False,
                prompt_pending=True,
            ),
            pending,
        )

    def test_desktop_search_reveals_exact_item_without_web_or_screen_agent(self):
        with tempfile.TemporaryDirectory() as temporary:
            desktop = Path(temporary)
            folder = desktop / "무제 폴더"
            folder.mkdir()
            process = mock.Mock()
            process.wait.return_value = 0
            runner = mock.Mock(return_value=process)
            intent = head_mouse.resolve_desktop_command_intent(
                "바탕화면에 무제 폴더 검색해줘",
                desktop_dir=desktop,
            )

            self.assertIsNotNone(intent)
            self.assertEqual(intent.action, "reveal")
            executed, detail = head_mouse.perform_desktop_open(
                intent,
                desktop_dir=desktop,
                runner=runner,
            )

        self.assertTrue(executed)
        self.assertEqual(detail, "바탕화면 항목 표시")
        self.assertEqual(
            runner.call_args.args[0],
            ["/usr/bin/open", "-R", str(folder)],
        )
        self.assertNotIn("shell", runner.call_args.kwargs)

    def test_desktop_folder_repairs_bounded_speech_errors_against_real_items(self):
        with tempfile.TemporaryDirectory() as temporary:
            desktop = Path(temporary)
            untitled = desktop / "무제 폴더"
            algebra = desktop / "선형대수"
            untitled.mkdir()
            algebra.mkdir()

            misspoken = head_mouse.resolve_desktop_command_intent(
                "바탕화면에서 문제 풀도 열어줘",
                desktop_dir=desktop,
            )
            unscoped = head_mouse.resolve_desktop_command_intent(
                "선영 네스 폴더 열어줘",
                desktop_dir=desktop,
            )

            self.assertIsNotNone(misspoken)
            self.assertIsNotNone(unscoped)
            self.assertEqual(
                head_mouse.resolve_desktop_open_target(
                    misspoken,
                    desktop_dir=desktop,
                )[0],
                untitled,
            )
            self.assertEqual(
                head_mouse.resolve_desktop_open_target(
                    unscoped,
                    desktop_dir=desktop,
                )[0],
                algebra,
            )

    def test_unscoped_folder_is_not_claimed_without_one_grounded_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            desktop = Path(temporary)
            (desktop / "선형대수").mkdir()
            (desktop / "선형대사").mkdir()

            ambiguous = head_mouse.resolve_desktop_command_intent(
                "선영 네스 폴더 열어줘",
                desktop_dir=desktop,
            )

        self.assertIsNone(ambiguous)

    def test_desktop_open_resolves_one_exact_child_and_uses_launchservices(self):
        with tempfile.TemporaryDirectory() as temporary:
            desktop = Path(temporary)
            folder = desktop / "무제 폴더"
            folder.mkdir()
            process = mock.Mock()
            process.wait.return_value = 0
            runner = mock.Mock(return_value=process)
            intent = head_mouse.parse_desktop_open_intent(
                "바탕화면에 있는 무제 폴더 열어줘"
            )
            self.assertIsNotNone(intent)

            executed, detail = head_mouse.perform_desktop_open(
                intent,
                desktop_dir=desktop,
                runner=runner,
            )

        self.assertTrue(executed)
        self.assertEqual(detail, "바탕화면 항목 열기")
        self.assertEqual(
            runner.call_args.args[0],
            ["/usr/bin/open", str(folder)],
        )
        self.assertNotIn("shell", runner.call_args.kwargs)

    def test_spoken_file_role_can_resolve_one_folder_as_a_desktop_item(self):
        with tempfile.TemporaryDirectory() as temporary:
            desktop = Path(temporary)
            folder = desktop / "무제 폴더"
            folder.mkdir()
            intent = head_mouse.parse_desktop_open_intent(
                "바탕화면에서 무제파일 열어줘"
            )

            target, detail = head_mouse.resolve_desktop_open_target(
                intent,
                desktop_dir=desktop,
            )

        self.assertEqual(target, folder)
        self.assertEqual(detail, "")

    def test_spoken_file_role_uses_exact_stem_and_rejects_loose_folder_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            desktop = Path(temporary)
            report = desktop / "보고서.pdf"
            wrong_folder = desktop / "문제 폴더"
            report.write_text("test", encoding="utf-8")
            wrong_folder.mkdir()

            report_intent = head_mouse.parse_desktop_open_intent(
                "바탕화면에서 보고서 파일 열어줘"
            )
            wrong_intent = head_mouse.parse_desktop_open_intent(
                "바탕화면에서 무제파일 열어줘"
            )
            report_target, _ = head_mouse.resolve_desktop_open_target(
                report_intent,
                desktop_dir=desktop,
            )
            wrong_target, wrong_detail = (
                head_mouse.resolve_desktop_open_target(
                    wrong_intent,
                    desktop_dir=desktop,
                )
            )

        self.assertEqual(report_target, report)
        self.assertIsNone(wrong_target)
        self.assertIn(
            wrong_detail,
            {"바탕화면 항목 이름 불명확", "바탕화면 항목 없음"},
        )

    def test_spoken_file_role_prefers_one_real_file_and_rejects_duplicate_stems(self):
        with tempfile.TemporaryDirectory() as temporary:
            desktop = Path(temporary)
            report = desktop / "보고서.pdf"
            report.write_text("pdf", encoding="utf-8")
            (desktop / "보고서 폴더").mkdir()
            intent = head_mouse.parse_desktop_open_intent(
                "바탕화면에서 보고서 파일 열어줘"
            )

            target, detail = head_mouse.resolve_desktop_open_target(
                intent,
                desktop_dir=desktop,
            )
            (desktop / "보고서.docx").write_text(
                "docx",
                encoding="utf-8",
            )
            duplicate_target, duplicate_detail = (
                head_mouse.resolve_desktop_open_target(
                    intent,
                    desktop_dir=desktop,
                )
            )

        self.assertEqual(target, report)
        self.assertEqual(detail, "")
        self.assertIsNone(duplicate_target)
        self.assertEqual(
            duplicate_detail,
            "바탕화면 항목 이름 중복",
        )

    def test_desktop_open_never_fuzzily_opens_a_different_item(self):
        with tempfile.TemporaryDirectory() as temporary:
            desktop = Path(temporary)
            (desktop / "무제 폴더 백업").mkdir()
            intent = head_mouse.parse_desktop_open_intent(
                "바탕화면에 무제 폴더 열어줘"
            )
            self.assertIsNotNone(intent)

            target, detail = head_mouse.resolve_desktop_open_target(
                intent,
                desktop_dir=desktop,
            )

        self.assertIsNone(target)
        self.assertEqual(detail, "바탕화면 항목 없음")

    def test_voice_agent_web_open_uses_launchservices_without_shell(self):
        process = mock.Mock()
        process.wait.return_value = 0
        runner = mock.Mock(return_value=process)

        executed, detail = head_mouse.perform_voice_agent_web_open(
            "https://example.com/a?q=1",
            "safari",
            runner=runner,
        )

        self.assertTrue(executed)
        self.assertEqual(detail, "웹 주소 열기")
        self.assertEqual(
            runner.call_args.args[0],
            [
                "/usr/bin/open",
                "-a",
                "Safari",
                "https://example.com/a?q=1",
            ],
        )
        self.assertNotIn("shell", runner.call_args.kwargs)
        self.assertEqual(
            runner.call_args.kwargs,
            {
                "stdin": head_mouse.subprocess.DEVNULL,
                "stdout": head_mouse.subprocess.DEVNULL,
                "stderr": head_mouse.subprocess.DEVNULL,
            },
        )
        process.wait.assert_called_once_with(
            timeout=head_mouse._VOICE_AGENT_OPEN_PROBE_SECONDS
        )

    def test_voice_agent_web_open_detects_immediate_launch_failure(self):
        process = mock.Mock()
        process.wait.return_value = 1

        executed, detail = head_mouse.perform_voice_agent_web_open(
            "https://example.com/",
            runner=mock.Mock(return_value=process),
        )

        self.assertFalse(executed)
        self.assertEqual(detail, "브라우저 실행 실패")

    def test_voice_agent_web_open_returns_after_short_probe_and_reaps(self):
        process = mock.Mock()
        process.wait.side_effect = subprocess.TimeoutExpired(
            cmd=["/usr/bin/open"],
            timeout=head_mouse._VOICE_AGENT_OPEN_PROBE_SECONDS,
        )
        runner = mock.Mock(return_value=process)
        with mock.patch.object(head_mouse.threading, "Thread") as thread:
            executed, detail = head_mouse.perform_voice_agent_web_open(
                "https://example.com/",
                runner=runner,
            )

        self.assertTrue(executed)
        self.assertEqual(detail, "웹 주소 열기")
        process.wait.assert_called_once_with(
            timeout=head_mouse._VOICE_AGENT_OPEN_PROBE_SECONDS
        )
        self.assertEqual(
            thread.call_args.kwargs["target"],
            head_mouse._reap_voice_agent_open_process,
        )
        self.assertEqual(thread.call_args.kwargs["args"], (process,))
        self.assertTrue(thread.call_args.kwargs["daemon"])
        thread.return_value.start.assert_called_once_with()

    def test_voice_agent_web_result_is_not_reported_after_pause_gate_closes(self):
        gate = head_mouse.SafetyStopEvent()

        def open_then_pause(_url, _browser):
            gate.block_external_actions()
            return True, "검색 열기"

        decision = head_mouse.VoiceAgentDecision(
            head_mouse.VoiceAgentTool.WEB_SEARCH,
            query="선글라스",
            confidence=1.0,
        )
        executed, detail = head_mouse.execute_voice_agent_decision(
            decision,
            None,
            mock.Mock(),
            gate,
            web_open_fn=open_then_pause,
        )

        self.assertFalse(executed)
        self.assertEqual(detail, "제어 정지")

    def test_voice_agent_web_open_rejects_non_http_and_userinfo(self):
        runner = mock.Mock()
        for url in (
            "file:///tmp/test",
            "javascript:alert(1)",
            "https://user:secret@example.com/",
            "https://exa_mple.com/",
            "https://./",
            "https://example.com/path\\evil",
            "https://exam\u200bple.com/",
        ):
            with self.subTest(url=url):
                executed, detail = head_mouse.perform_voice_agent_web_open(
                    url,
                    runner=runner,
                )
                self.assertFalse(executed)
                self.assertEqual(detail, "웹 주소 오류")
        runner.assert_not_called()

    def test_voice_agent_web_search_rejects_invisible_or_oversized_query(self):
        for query in (
            "hello\nworld",
            "\u202eevil",
            "\u200b",
            "😀" * 169,
        ):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    head_mouse.voice_agent_web_search_url(query)
        self.assertTrue(
            head_mouse.voice_agent_web_search_url("😀" * 168).startswith(
                "https://www.google.com/search?q="
            )
        )

    def test_voice_agent_hotkey_keeps_frozen_target_binding(self):
        gate = head_mouse.SafetyStopEvent()
        mouse = mock.Mock()
        mouse.post_event_access_allowed.return_value = True
        mouse.hotkey.return_value = True
        decision = head_mouse.VoiceAgentDecision(
            head_mouse.VoiceAgentTool.HOTKEY,
            shortcut="new_tab",
            confidence=1.0,
        )

        executed, detail = head_mouse.execute_voice_agent_decision(
            decision,
            44,
            mouse,
            gate,
            frontmost_pid_fn=lambda: 44,
        )

        self.assertTrue(executed)
        self.assertEqual(detail, "새 탭")
        self.assertEqual(mouse.hotkey.call_args.args, ("command", "t"))
        self.assertTrue(mouse.hotkey.call_args.kwargs["final_check"]())

    def test_named_folder_close_uses_verified_ax_window_action(self):
        gate = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(gate)
        shortcut = sa.parse_voice_shortcut("무제 폴더 꺼줘")
        self.assertIsNotNone(shortcut)
        close_window = mock.Mock(return_value=(True, "무제 폴더 닫기"))

        executed, detail = head_mouse.execute_voice_shortcut(
            shortcut,
            44,
            mouse,
            gate,
            frontmost_pid_fn=lambda: 44,
            frontmost_window_close_fn=close_window,
        )

        self.assertTrue(executed)
        self.assertEqual(detail, "무제 폴더 닫기")
        close_window.assert_called_once_with(44, "무제폴더")

        changed_close = mock.Mock()
        executed, detail = head_mouse.execute_voice_shortcut(
            shortcut,
            44,
            mouse,
            gate,
            frontmost_pid_fn=lambda: 55,
            frontmost_window_close_fn=changed_close,
        )
        self.assertFalse(executed)
        self.assertEqual(detail, "대상 앱 변경")
        changed_close.assert_not_called()

    def test_voice_shortcut_rejects_when_macos_post_event_access_is_denied(self):
        gate = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(gate)
        shortcut = sa.parse_voice_shortcut("앱 전환해줘")
        self.assertIsNotNone(shortcut)
        with (
            mock.patch.object(
                mouse, "post_event_access_allowed", return_value=False
            ) as preflight,
            mock.patch.object(mouse, "hotkey") as hotkey,
        ):
            executed, detail = head_mouse.execute_voice_shortcut(
                shortcut,
                44,
                mouse,
                gate,
                frontmost_pid_fn=lambda: 44,
            )
        self.assertFalse(executed)
        self.assertEqual(detail, "손쉬운 사용 입력 합성 권한 없음")
        preflight.assert_called_once_with()
        hotkey.assert_not_called()

    def test_voice_head_mouse_quit_uses_cleanup_stop_path(self):
        gate = head_mouse.SafetyStopEvent()
        shortcut = sa.parse_voice_shortcut("헤드 마우스 종료해줘")
        self.assertIsNotNone(shortcut)
        executed, detail = head_mouse.execute_voice_shortcut(
            shortcut,
            None,
            make_pyautogui_mouse(gate),
            gate,
        )
        self.assertTrue(executed)
        self.assertEqual(detail, "헤드 마우스 종료")
        self.assertTrue(gate.is_set())

    def test_bare_program_quit_confirms_then_stops_head_mouse(self):
        shortcut = sa.parse_voice_shortcut("프로그램 종료 해 줘")
        self.assertEqual(
            shortcut,
            sa.VoiceShortcut(sa.VoiceShortcutKind.QUIT_HEAD_MOUSE),
        )
        pending = head_mouse.ConsequentialShortcutConfirmation(5.0)
        self.assertTrue(pending.offer(shortcut, 44, 10.0, own_pid=123))

        status, admitted, pid = pending.handle("확인", 999, 11.0)

        self.assertEqual((status, admitted, pid), ("ready", shortcut, None))
        gate = head_mouse.SafetyStopEvent()
        executed, detail = head_mouse.execute_voice_shortcut(
            admitted,
            pid,
            make_pyautogui_mouse(gate),
            gate,
        )
        self.assertTrue(executed)
        self.assertEqual(detail, "헤드 마우스 종료")
        self.assertTrue(gate.is_set())

    def test_current_app_quit_confirmation_requires_same_pid_and_confirm(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료해줘")
        self.assertIsNotNone(shortcut)
        pending = head_mouse.ConsequentialShortcutConfirmation(5.0)
        self.assertTrue(pending.offer(shortcut, 44, 10.0))
        self.assertTrue(pending.pending(14.99))
        status, admitted, pid = pending.handle("확인", 44, 14.99)
        self.assertEqual((status, admitted, pid), ("ready", shortcut, 44))
        self.assertFalse(pending.pending(15.0))

    def test_current_app_quit_confirmation_cancels_on_change_or_timeout(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료해줘")
        pending = head_mouse.ConsequentialShortcutConfirmation(5.0)
        self.assertTrue(pending.offer(shortcut, 44, 10.0))
        self.assertEqual(
            pending.handle("확인", 55, 11.0),
            ("target_changed", None, None),
        )
        self.assertTrue(pending.offer(shortcut, 44, 20.0))
        self.assertEqual(
            pending.handle("확인", 44, 25.0),
            ("expired", None, None),
        )
        self.assertTrue(pending.offer(shortcut, 44, 30.0))
        self.assertEqual(
            pending.handle("취소", 44, 31.0),
            ("cancelled", None, None),
        )
        self.assertTrue(pending.offer(shortcut, 44, 40.0))
        self.assertEqual(
            pending.handle("취소", 55, 41.0),
            ("cancelled", None, None),
        )

    def test_current_app_quit_offer_rejects_own_or_missing_pid(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료해줘")
        pending = head_mouse.ConsequentialShortcutConfirmation(5.0)
        self.assertFalse(
            pending.offer(shortcut, None, 10.0, own_pid=123)
        )
        self.assertFalse(
            pending.offer(shortcut, 123, 10.0, own_pid=123)
        )
        self.assertTrue(
            pending.offer(shortcut, 44, 10.0, own_pid=123)
        )

    def test_current_program_quit_maps_frontmost_preview_to_head_mouse(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료 해 줘")
        contextual, target_pid = head_mouse.contextualize_quit_shortcut(
            shortcut,
            None,
            123,
            123,
            internal_pid_fn=lambda pid: pid == 123,
        )

        self.assertEqual(
            contextual,
            sa.VoiceShortcut(sa.VoiceShortcutKind.QUIT_HEAD_MOUSE),
        )
        self.assertIsNone(target_pid)
        gate = head_mouse.SafetyStopEvent()
        restore = mock.Mock(return_value=False)
        executed, detail = head_mouse.execute_contextual_quit_shortcut(
            shortcut,
            None,
            123,
            123,
            make_pyautogui_mouse(gate),
            gate,
            own_pid=123,
            internal_pid_fn=lambda pid: pid == 123,
            restore_target_fn=restore,
            frontmost_pid_fn=lambda: 123,
        )

        self.assertTrue(executed)
        self.assertEqual(detail, "헤드 마우스 종료")
        self.assertTrue(gate.is_set())
        restore.assert_not_called()

    def test_current_program_quit_keeps_frozen_external_app(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료 해 줘")
        contextual, target_pid = head_mouse.contextualize_quit_shortcut(
            shortcut,
            44,
            44,
            123,
            internal_pid_fn=lambda pid: pid == 123,
        )

        self.assertIs(contextual, shortcut)
        self.assertEqual(target_pid, 44)

    def test_current_program_quit_executes_external_app_without_followup(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료 해 줘")
        gate = head_mouse.SafetyStopEvent()
        mouse = mock.Mock()
        mouse.post_event_access_allowed.return_value = True
        mouse.hotkey.return_value = True
        restore = mock.Mock(return_value=True)

        executed, detail = head_mouse.execute_contextual_quit_shortcut(
            shortcut,
            44,
            44,
            44,
            mouse,
            gate,
            own_pid=123,
            internal_pid_fn=lambda pid: pid == 123,
            restore_target_fn=restore,
            frontmost_pid_fn=lambda: 44,
        )

        self.assertTrue(executed)
        self.assertEqual(detail, "현재 앱 종료")
        self.assertFalse(gate.is_set())
        restore.assert_not_called()
        mouse.hotkey.assert_called_once()
        self.assertEqual(mouse.hotkey.call_args.args, ("command", "q"))

    def test_direct_current_app_quit_rejects_real_app_switch(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료 해 줘")
        gate = head_mouse.SafetyStopEvent()
        mouse = mock.Mock()
        restore = mock.Mock(return_value=True)

        executed, detail = head_mouse.execute_contextual_quit_shortcut(
            shortcut,
            44,
            44,
            55,
            mouse,
            gate,
            own_pid=123,
            internal_pid_fn=lambda pid: pid == 123,
            restore_target_fn=restore,
            frontmost_pid_fn=lambda: 55,
        )

        self.assertFalse(executed)
        self.assertEqual(detail, "대상 앱 변경")
        self.assertFalse(gate.is_set())
        restore.assert_not_called()
        mouse.hotkey.assert_not_called()

    def test_direct_current_app_quit_restores_speech_helper_focus(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료 해 줘")
        gate = head_mouse.SafetyStopEvent()
        mouse = mock.Mock()
        mouse.post_event_access_allowed.return_value = True
        mouse.hotkey.return_value = True
        restore = mock.Mock(return_value=True)

        executed, detail = head_mouse.execute_contextual_quit_shortcut(
            shortcut,
            44,
            44,
            124,
            mouse,
            gate,
            own_pid=123,
            internal_pid_fn=lambda pid: pid in {123, 124},
            restore_target_fn=restore,
            frontmost_pid_fn=lambda: 44,
        )

        self.assertTrue(executed)
        self.assertEqual(detail, "현재 앱 종료")
        self.assertFalse(gate.is_set())
        restore.assert_called_once_with(44)
        mouse.hotkey.assert_called_once()

    def test_direct_current_app_quit_rejects_missing_external_target(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료 해 줘")
        gate = head_mouse.SafetyStopEvent()
        mouse = mock.Mock()
        restore = mock.Mock(return_value=True)

        executed, detail = head_mouse.execute_contextual_quit_shortcut(
            shortcut,
            None,
            124,
            124,
            mouse,
            gate,
            own_pid=123,
            internal_pid_fn=lambda pid: pid in {123, 124},
            restore_target_fn=restore,
            frontmost_pid_fn=lambda: 124,
        )

        self.assertFalse(executed)
        self.assertEqual(detail, "대상 앱 확인 실패")
        self.assertFalse(gate.is_set())
        restore.assert_not_called()
        mouse.hotkey.assert_not_called()

    def test_direct_current_app_quit_rechecks_target_at_hotkey_post(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료 해 줘")
        gate = head_mouse.SafetyStopEvent()
        mouse = mock.Mock()
        mouse.post_event_access_allowed.return_value = True
        frontmost_pids = iter((44, 55, 55))

        def hotkey_with_final_check(*keys, final_check):
            self.assertEqual(keys, ("command", "q"))
            return bool(final_check())

        mouse.hotkey.side_effect = hotkey_with_final_check
        executed, detail = head_mouse.execute_contextual_quit_shortcut(
            shortcut,
            44,
            44,
            44,
            mouse,
            gate,
            own_pid=123,
            internal_pid_fn=lambda pid: pid == 123,
            restore_target_fn=lambda pid: True,
            frontmost_pid_fn=lambda: next(frontmost_pids),
        )

        self.assertFalse(executed)
        self.assertEqual(detail, "대상 앱 변경")
        self.assertFalse(gate.is_set())
        mouse.hotkey.assert_called_once()

    def test_current_app_executor_never_uses_own_pid_as_implicit_self_quit(self):
        gate = head_mouse.SafetyStopEvent()
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료 해 줘")
        mouse = make_pyautogui_mouse(gate)

        executed, detail = head_mouse.execute_voice_shortcut(
            shortcut,
            123,
            mouse,
            gate,
            frontmost_pid_fn=lambda: 123,
            own_pid=123,
        )

        self.assertFalse(executed)
        self.assertEqual(detail, "대상 앱 확인 실패")
        self.assertFalse(gate.is_set())

    def test_quit_confirmation_restores_only_internal_focus_theft(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료해줘")
        restore = mock.Mock(return_value=True)

        resolved = head_mouse.confirmation_frontmost_pid(
            shortcut,
            44,
            123,
            current_is_internal_fn=lambda pid: pid == 123,
            restore_target_fn=restore,
        )

        self.assertEqual(resolved, 44)
        restore.assert_called_once_with(44)

        restore.reset_mock()
        changed = head_mouse.confirmation_frontmost_pid(
            shortcut,
            44,
            55,
            current_is_internal_fn=lambda pid: pid == 123,
            restore_target_fn=restore,
        )
        self.assertEqual(changed, 55)
        restore.assert_not_called()

    def test_quit_confirmation_rejects_when_internal_focus_restore_fails(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료해줘")
        resolved = head_mouse.confirmation_frontmost_pid(
            shortcut,
            44,
            123,
            current_is_internal_fn=lambda pid: pid == 123,
            restore_target_fn=lambda pid: False,
        )
        self.assertEqual(resolved, 123)


    def test_pending_quit_confirmation_retains_frozen_command_context(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료해줘")
        pending = head_mouse.ConsequentialShortcutConfirmation(5.0)
        self.assertTrue(pending.offer(shortcut, 44, 10.0))

        self.assertTrue(
            head_mouse.frozen_command_context_is_in_use(
                pending, None, 11.0
            )
        )
        self.assertFalse(
            head_mouse.frozen_command_context_is_in_use(
                pending, None, 15.0
            )
        )

    def test_confirmation_state_read_does_not_delete_late_voice_reply(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료해줘")
        pending = head_mouse.ConsequentialShortcutConfirmation(12.0)
        self.assertTrue(pending.offer(shortcut, 44, 10.0))

        self.assertFalse(pending.pending(22.0))
        self.assertIs(pending.shortcut, shortcut)
        self.assertTrue(pending.expire(22.0))
        self.assertIsNone(pending.shortcut)

    def test_voice_confirmation_window_starts_when_microphone_is_ready(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료해줘")
        pending = head_mouse.ConsequentialShortcutConfirmation(12.0)
        self.assertTrue(pending.offer(shortcut, 44, 10.0))
        voice = mock.Mock(listening=True, command_ready=False)

        # A slow LaunchServices start cannot silently delete the offer.
        self.assertFalse(
            head_mouse.shortcut_followup_expired(pending, voice, 24.0)
        )
        self.assertFalse(pending.response_window_started)

        voice.command_ready = True
        self.assertFalse(
            head_mouse.shortcut_followup_expired(pending, voice, 24.0)
        )
        self.assertTrue(pending.response_window_started)
        self.assertEqual(pending.expires_at, 36.0)
        self.assertEqual(
            pending.handle("확인", 44, 35.99),
            ("ready", shortcut, 44),
        )

    def test_live_confirmation_result_is_not_deleted_at_deadline(self):
        shortcut = sa.parse_voice_shortcut("현재 프로그램 종료해줘")
        pending = head_mouse.ConsequentialShortcutConfirmation(12.0)
        self.assertTrue(pending.offer(shortcut, 44, 10.0))
        voice = mock.Mock(listening=True, command_ready=True)
        self.assertFalse(
            head_mouse.shortcut_followup_expired(pending, voice, 10.1)
        )

        # Even at the deadline, let voice.poll consume any completed result.
        self.assertFalse(
            head_mouse.shortcut_followup_expired(pending, voice, 22.1)
        )
        self.assertIs(pending.shortcut, shortcut)
        voice.listening = False
        self.assertTrue(
            head_mouse.shortcut_followup_expired(pending, voice, 22.1)
        )
        self.assertIsNone(pending.shortcut)

    def test_mouse_up_corner_failsafe_recovers_without_requesting_stop(self):
        stop_event = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(stop_event)
        mouse._last_safe_position = (250, 160)
        fail_safe = head_mouse.pyautogui.FailSafeException("corner")
        corner = mock.Mock(x=0.0, y=0.0)
        with (
            mock.patch.object(head_mouse.pyautogui, "mouseUp", side_effect=fail_safe),
            mock.patch.object(head_mouse, "CGEventCreate", return_value="current"),
            mock.patch.object(head_mouse, "CGEventGetLocation", return_value=corner),
            mock.patch.object(head_mouse, "CGEventCreateMouseEvent", return_value="up") as create,
            mock.patch.object(head_mouse, "CGEventPost") as post,
            mock.patch.object(
                head_mouse, "CGWarpMouseCursorPosition", return_value=0
            ) as warp,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            mouse.mouse_up()
        create.assert_called_once_with(
            None,
            head_mouse.kCGEventLeftMouseUp,
            (0.0, 0.0),
            head_mouse.kCGMouseButtonLeft,
        )
        post.assert_called_once_with(head_mouse.kCGHIDEventTap, "up")
        warp.assert_called_once_with((250.0, 160.0))
        self.assertFalse(stop_event.is_set())
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertTrue(stop_event.recoverable_transition_pending())
        notice = mouse.consume_corner_recovery()
        self.assertEqual(notice.restore_point, (250, 160))
        self.assertTrue(notice.position_ready)
        self.assertTrue(notice.mouse_button_released)

    def test_corner_notice_requires_neutral_frames_then_reopens_gate(self):
        stop_event = head_mouse.SafetyStopEvent()
        stop_event.begin_recoverable_transition()
        mouse = FakeMouse()
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        gestures.drag_active = True
        cursor = mock.Mock()
        voice = mock.Mock(listening=False)
        assistant = mock.Mock()
        notice = head_mouse.CornerRecoveryNotice(
            restore_point=(250, 160),
            position_ready=True,
            mouse_button_released=True,
        )

        event = head_mouse.process_corner_recovery(
            notice,
            gestures,
            cursor,
            stop_event,
            voice,
            assistant,
        )

        self.assertEqual(event, "CORNER RECOVERY")
        self.assertFalse(stop_event.is_set())
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertFalse(stop_event.recoverable_transition_pending())
        self.assertTrue(gestures.corner_recovery_active)
        self.assertFalse(gestures.manual_paused)
        self.assertFalse(gestures.drag_active)
        self.assertEqual(gestures.control_state, gestures.RECOVERING)
        cursor.stop.assert_called_once_with(reacquire_position=True)
        assistant.cancel_current.assert_called_once_with()

        outside_center = make_frame(control_point=(0.53, 0.50))
        for index in range(20):
            gestures.update(outside_center, 1.0 + index / 30.0)
        self.assertEqual(gestures.recovery_valid_frames, 0)
        self.assertTrue(stop_event.external_actions_blocked())

        for index in range(12):
            update = gestures.update(make_frame(), 2.0 + index / 30.0)
            self.assertFalse(update.allow_external_actions)
        self.assertEqual(gestures.control_state, gestures.ACTIVE)
        self.assertTrue(gestures.corner_recovery_active)
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertTrue(stop_event.complete_pause_recovery())
        gestures.finish_corner_recovery_gate()
        self.assertFalse(gestures.corner_recovery_active)
        self.assertFalse(stop_event.external_actions_blocked())

    def test_failed_corner_c_with_stale_face_keeps_manual_pause(self):
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.enter_corner_recovery(True, False)
        mouse = mock.Mock()
        mouse.pointer_outside_fail_safe.return_value = True

        self.assertTrue(
            head_mouse.prepare_corner_resume_position(gestures, mouse)
        )
        self.assertFalse(gestures.start_corner_calibration(False))
        self.assertTrue(gestures.manual_paused)
        self.assertTrue(gestures.corner_recovery_active)
        self.assertEqual(gestures.control_state, gestures.MANUAL_PAUSED)
        self.assertFalse(gestures.calibration_pending)

        self.assertTrue(gestures.start_corner_calibration(True))
        self.assertFalse(gestures.manual_paused)
        self.assertTrue(gestures.corner_recovery_active)
        self.assertEqual(gestures.control_state, gestures.CALIBRATING)
        self.assertTrue(gestures.calibration_pending)

    def test_global_corner_resume_rechecks_real_pointer(self):
        stop_event = head_mouse.SafetyStopEvent()
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.enter_corner_recovery(True, False)
        cursor = mock.Mock()
        voice = mock.Mock(listening=False)
        mouse = mock.Mock()
        mouse.pointer_outside_fail_safe.return_value = False

        events = head_mouse.process_corner_aware_pause_toggles(
            2, True, gestures, cursor, voice, mouse, stop_event
        )

        self.assertEqual(events, ["CORNER RECOVERY FAILED"])
        self.assertTrue(gestures.manual_paused)
        self.assertFalse(gestures.corner_position_ready)
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertFalse(stop_event.is_set())

        mouse.pointer_outside_fail_safe.return_value = True
        events = head_mouse.process_corner_aware_pause_toggles(
            1, True, gestures, cursor, voice, mouse, stop_event
        )
        self.assertEqual(events, ["RECOVERY STARTED"])
        self.assertFalse(gestures.manual_paused)
        self.assertTrue(gestures.corner_position_ready)
        self.assertEqual(gestures.control_state, gestures.RECOVERING)
        self.assertTrue(stop_event.external_actions_blocked())

    def test_corner_calibration_waits_for_voice_cleanup(self):
        stop_event = head_mouse.SafetyStopEvent()
        stop_event.block_external_actions()
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        gestures.enter_corner_recovery(True, True)
        gestures.request_manual_pause()
        voice = mock.Mock(listening=True)
        voice.cancel_listening.side_effect = RuntimeError("still running")
        cursor = mock.Mock()
        mouse = mock.Mock()
        mouse.pointer_outside_fail_safe.return_value = True

        with contextlib.redirect_stderr(io.StringIO()):
            started, event = head_mouse.process_calibration_request(
                True,
                gestures,
                cursor,
                voice,
                mouse,
                stop_event,
            )

        self.assertFalse(started)
        self.assertEqual(event, "CONTROL PAUSED - VOICE CLEANUP")
        self.assertTrue(gestures.manual_paused)
        self.assertTrue(gestures.corner_recovery_active)
        self.assertFalse(gestures.calibration_pending)
        self.assertTrue(stop_event.external_actions_blocked())
        voice.cancel_listening.assert_called_once_with()

    def test_failed_corner_warp_stays_paused_without_exit(self):
        stop_event = head_mouse.SafetyStopEvent()
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        notice = head_mouse.CornerRecoveryNotice(
            restore_point=(250, 160),
            position_ready=False,
            mouse_button_released=True,
        )

        event = head_mouse.process_corner_recovery(
            notice,
            gestures,
            mock.Mock(),
            stop_event,
            mock.Mock(listening=False),
        )

        self.assertEqual(event, "CORNER RECOVERY FAILED")
        self.assertFalse(stop_event.is_set())
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertTrue(gestures.manual_paused)
        self.assertTrue(gestures.corner_recovery_active)
        self.assertFalse(gestures.corner_position_ready)
        self.assertFalse(gestures.corner_input_release_failed)

    def test_corner_voice_cleanup_failure_requires_manual_recovery(self):
        stop_event = head_mouse.SafetyStopEvent()
        stop_event.begin_recoverable_transition()
        gestures = make_gestures()
        finish_initial_calibration(gestures)
        voice = mock.Mock(listening=True)
        voice.cancel_listening.side_effect = RuntimeError("still running")
        notice = head_mouse.CornerRecoveryNotice((250, 160), True, True)

        with contextlib.redirect_stderr(io.StringIO()):
            event = head_mouse.process_corner_recovery(
                notice,
                gestures,
                mock.Mock(),
                stop_event,
                voice,
            )

        self.assertEqual(event, "CORNER RECOVERY")
        self.assertTrue(gestures.manual_paused)
        self.assertEqual(gestures.control_state, gestures.MANUAL_PAUSED)
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertFalse(stop_event.recoverable_transition_pending())
        status = head_mouse.preview_status_card(
            gestures,
            voice_listening=True,
            face_visible=True,
        )
        self.assertEqual(status.title, "제어 정지")
        self.assertEqual(status.detail, "")

    def test_corner_drag_retry_failure_stays_alive_and_paused(self):
        class UnreleasableMouse(FakeMouse):
            def mouse_up(self):
                self.ups += 1
                raise RuntimeError("release unavailable")

        stop_event = head_mouse.SafetyStopEvent()
        stop_event.begin_recoverable_transition()
        mouse = UnreleasableMouse()
        gestures = make_gestures(mouse)
        finish_initial_calibration(gestures)
        gestures.drag_active = True
        notice = head_mouse.CornerRecoveryNotice((250, 160), False, False)

        with contextlib.redirect_stderr(io.StringIO()):
            event = head_mouse.process_corner_recovery(
                notice,
                gestures,
                mock.Mock(),
                stop_event,
                mock.Mock(listening=False),
            )

        self.assertEqual(event, "CORNER RECOVERY FAILED")
        self.assertFalse(stop_event.is_set())
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertTrue(gestures.manual_paused)
        self.assertTrue(gestures.drag_active)
        self.assertTrue(gestures.corner_recovery_active)
        self.assertFalse(gestures.corner_position_ready)
        self.assertTrue(gestures.corner_input_release_failed)

    def test_stopped_unicode_typing_posts_no_key_events(self):
        stop_event = threading.Event()
        stop_event.set()
        with mock.patch.object(head_mouse, "CGEventCreateKeyboardEvent") as create_event:
            completed = head_mouse.type_unicode_text("입력 금지", stop_event)
        self.assertFalse(completed)
        create_event.assert_not_called()

    def test_denied_unicode_typing_posts_no_key_events_or_success(self):
        with (
            mock.patch.object(head_mouse, "CGEventCreateKeyboardEvent") as create_event,
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            completed = head_mouse.type_unicode_text(
                "권한 없는 입력",
                post_event_access_check=lambda: False,
            )
        self.assertFalse(completed)
        create_event.assert_not_called()
        self.assertIn("입력 권한 필요", errors.getvalue())

    def test_voice_cancel_attempts_recognition_and_authorization_cleanup(self):
        voice = head_mouse.VoiceDictation.__new__(head_mouse.VoiceDictation)
        voice.process = mock.Mock()
        voice.output_path = mock.Mock()
        voice.authorization_process = mock.Mock()
        voice.authorization_output_path = mock.Mock()
        voice.listening = True
        with (
            mock.patch.object(
                voice,
                "_cancel_process",
                side_effect=(RuntimeError("first cleanup failed"), True),
            ) as cancel_process,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(RuntimeError):
                voice.cancel()
        self.assertEqual(cancel_process.call_count, 2)
        self.assertIsNotNone(voice.process)
        self.assertIsNone(voice.authorization_process)
        self.assertFalse(voice.listening)

    def test_voice_cancel_kills_helper_when_terminate_fails(self):
        process = mock.Mock()
        process.poll.return_value = None
        process.terminate.side_effect = OSError("terminate failed")
        output_path = mock.Mock()
        with contextlib.redirect_stderr(io.StringIO()):
            head_mouse.VoiceDictation._cancel_process(process, output_path)
        process.kill.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=1.0)
        output_path.unlink.assert_called_once_with(missing_ok=True)

    def test_voice_cancel_preserves_resources_when_kill_fails(self):
        voice = head_mouse.VoiceDictation.__new__(head_mouse.VoiceDictation)
        process = mock.Mock()
        process.poll.return_value = None
        process.terminate.side_effect = OSError("terminate failed")
        process.kill.side_effect = OSError("kill failed")
        output_path = mock.Mock()
        voice.process = process
        voice.output_path = output_path
        voice.authorization_process = None
        voice.authorization_output_path = None
        voice.listening = True

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(RuntimeError):
            voice.cancel()
        self.assertIs(voice.process, process)
        self.assertIs(voice.output_path, output_path)
        output_path.unlink.assert_not_called()

    def test_cancel_listening_failure_keeps_recovery_blocked(self):
        voice = head_mouse.VoiceDictation.__new__(head_mouse.VoiceDictation)
        process = mock.Mock()
        output_path = mock.Mock()
        voice.process = process
        voice.output_path = output_path
        voice.listening = True

        with (
            mock.patch.object(voice, "_cancel_independently", return_value=False),
            self.assertRaises(RuntimeError),
        ):
            voice.cancel_listening()

        self.assertIs(voice.process, process)
        self.assertIs(voice.output_path, output_path)
        self.assertTrue(voice.listening)

    def test_voice_result_file_is_removed_after_unexpected_communication_error(self):
        process = mock.Mock()
        process.communicate.side_effect = ValueError("unexpected state")
        output_path = mock.Mock()
        with self.assertRaises(ValueError):
            head_mouse.VoiceDictation._read_result(process, output_path)
        output_path.unlink.assert_called_once_with(missing_ok=True)

    def test_voice_helper_filesystem_error_disables_only_voice(self):
        with (
            mock.patch.object(
                head_mouse.Path, "is_file", side_effect=OSError("unreadable")
            ),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            voice = head_mouse.create_voice_dictation("ko-KR")
        self.assertIsInstance(voice, head_mouse.DisabledVoiceDictation)

    def test_hotkey_ready_timeout_falls_back_without_crashing(self):
        hotkey = head_mouse.EmergencyHotkey(threading.Event())
        fake_thread = mock.Mock()
        fake_thread.is_alive.side_effect = (True, False)
        hotkey._thread = fake_thread
        with (
            mock.patch.object(hotkey._ready, "wait", return_value=False),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertFalse(hotkey.start())
        fake_thread.start.assert_called_once_with()
        fake_thread.join.assert_called_once_with(timeout=1.0)
        self.assertTrue(hotkey._closing.is_set())
        self.assertIn("시간 초과", hotkey._error)

    def test_global_emergency_shortcut_requires_exact_primary_modifiers(self):
        required = (
            head_mouse.kCGEventFlagMaskControl | head_mouse.kCGEventFlagMaskAlternate
        )
        self.assertTrue(head_mouse.is_emergency_shortcut(53, required))
        self.assertFalse(head_mouse.is_emergency_shortcut(53, required, autorepeat=True))
        self.assertFalse(
            head_mouse.is_emergency_shortcut(
                53, required | head_mouse.kCGEventFlagMaskShift
            )
        )
        self.assertFalse(head_mouse.is_emergency_shortcut(12, required))

    def test_global_emergency_callback_sets_shared_stop_event(self):
        stop_event = threading.Event()
        hotkey = head_mouse.EmergencyHotkey(stop_event)
        required = (
            head_mouse.kCGEventFlagMaskControl
            | head_mouse.kCGEventFlagMaskAlternate
        )
        with (
            mock.patch.object(
                head_mouse,
                "CGEventGetIntegerValueField",
                side_effect=(0, 53),
            ),
            mock.patch.object(head_mouse, "CGEventGetFlags", return_value=required),
        ):
            returned = hotkey._callback(None, head_mouse.kCGEventKeyDown, "event", None)
        self.assertEqual(returned, "event")
        self.assertTrue(stop_event.is_set())

    def test_voice_unavailable_does_not_fail_basic_initialization(self):
        with mock.patch.object(
            head_mouse, "VoiceDictation", side_effect=head_mouse.VoiceUnavailableError("missing")
        ) as factory, contextlib.redirect_stderr(io.StringIO()):
            voice = head_mouse.create_voice_dictation("ko-KR")
        self.assertIsInstance(voice, head_mouse.DisabledVoiceDictation)
        factory.assert_called_once_with("ko-KR")

        with mock.patch.object(head_mouse, "VoiceDictation") as disabled_factory:
            voice = head_mouse.create_voice_dictation("ko-KR", disabled=True)
        self.assertIsInstance(voice, head_mouse.DisabledVoiceDictation)
        disabled_factory.assert_not_called()

    def test_programming_error_from_voice_factory_is_not_hidden(self):
        with mock.patch.object(head_mouse, "VoiceDictation", side_effect=ValueError("bug")):
            with self.assertRaises(ValueError):
                head_mouse.create_voice_dictation("ko-KR")

    def test_invalid_cli_combinations_are_rejected(self):
        invalid_argv = (
            ["--vertical-deadzone", "0.004", "--vertical-stop-deadzone", "0.004"],
            ["--horizontal-deadzone", "0.02", "--horizontal-stop-deadzone", "0.02"],
            ["--camera-timeout-retries", "0"],
            ["--down-gain", "-1"],
            ["--smoothing", "1.1"],
            ["--braking", "0"],
            ["--hold-acceleration-time", "0"],
            ["--precision-speed-fraction", "0.06"],
            ["--scroll-speed", "0"],
            ["--voice-hold-seconds", "0.49"],
            ["--voice-hold-seconds", "3.01"],
            ["--control-point-y-weight", "1.1"],
            ["--vertical-deadzone", "0.08"],
            ["--screen-radius", "39"],
            ["--screen-confidence", "1.1"],
            ["--screen-timeout", "0"],
            ["--screen-llm-url", "https://example.com"],
            ["--screen-assistant", "--ax-intent-only"],
            ["--ax-intent-only", "--no-screen-assistant"],
            ["--listen-on-start", "--no-voice"],
            ["--sens", "1.5"],
        )
        for argv in invalid_argv:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    head_mouse.parse_args(argv)
                self.assertEqual(caught.exception.code, 2)

    def test_cursor_tuning_defaults_prioritize_stable_stopping(self):
        args = head_mouse.parse_args([])
        self.assertAlmostEqual(args.sensitivity, 1.56)
        self.assertAlmostEqual(args.smoothing, 0.90)
        self.assertAlmostEqual(args.braking, 1.0)
        self.assertAlmostEqual(args.hold_acceleration_time, 1.20)
        self.assertAlmostEqual(args.precision_speed_fraction, 0.006)
        self.assertAlmostEqual(args.scroll_speed, 1.30)
        self.assertAlmostEqual(args.voice_hold_seconds, 0.55)
        self.assertAlmostEqual(args.horizontal_deadzone, 0.020)
        self.assertAlmostEqual(args.horizontal_stop_deadzone, 0.018)
        self.assertAlmostEqual(args.vertical_deadzone, 0.010)
        self.assertAlmostEqual(args.vertical_stop_deadzone, 0.008)
        self.assertTrue(args.screen_assistant)
        self.assertFalse(args.ax_intent_only)
        self.assertEqual(args.screen_model, "qwen3-vl:4b")
        self.assertAlmostEqual(args.screen_radius, args.intent_radius)
        self.assertAlmostEqual(args.intent_radius, 160.0)
        self.assertAlmostEqual(args.screen_confidence, 0.82)
        self.assertEqual(args.screen_policy, "relaxed")
        self.assertFalse(args.no_screen_overlay)
        self.assertFalse(args.no_user_adaptation)
        self.assertFalse(args.listen_on_start)
        self.assertEqual(
            head_mouse.Path(args.adaptation_profile),
            head_mouse.DEFAULT_PROFILE_PATH,
        )
        self.assertTrue(head_mouse.Path(args.interaction_log).is_absolute())
        self.assertEqual(
            head_mouse.route_voice_text(
                "파일 첨부 버튼 눌러줘", args.screen_assistant
            ),
            head_mouse.VoiceRoute.SCREEN_COMMAND,
        )

    def test_listen_on_start_is_an_explicit_opt_in(self):
        args = head_mouse.parse_args(["--listen-on-start", "--no-tutorial"])

        self.assertTrue(args.listen_on_start)
        self.assertTrue(args.no_tutorial)

    @staticmethod
    def make_adaptive_learner_with_motion_and_target_evidence():
        learner = head_mouse.AdaptiveLearner()
        for _ in range(learner.MIN_JITTER_SAMPLES):
            learner.observe_head_sample(
                0.008,
                0.004,
                active=True,
                stable_neutral=True,
            )
        for _ in range(learner.MIN_EXTENT_SAMPLES):
            learner.observe_head_sample(
                0.030,
                0.025,
                active=True,
                purposeful_success=True,
            )
            learner.observe_head_sample(
                -0.030,
                -0.040,
                active=True,
                purposeful_success=True,
            )
        for _ in range(learner.MIN_TARGET_DISTANCE_SAMPLES):
            learner.observe_target_distance(150.0, success=True)
        return learner

    def test_adaptive_startup_profile_updates_shared_runtime_arguments(self):
        args = head_mouse.parse_args([])
        learner = self.make_adaptive_learner_with_motion_and_target_evidence()

        head_mouse.apply_adaptive_startup_profile(args, learner)

        self.assertAlmostEqual(args.horizontal_deadzone, 0.021)
        self.assertAlmostEqual(args.vertical_deadzone, 0.011)
        self.assertLess(
            args.horizontal_stop_deadzone,
            args.horizontal_deadzone,
        )
        self.assertLess(args.vertical_stop_deadzone, args.vertical_deadzone)
        self.assertAlmostEqual(args.vertical_gain, 1.05)
        self.assertAlmostEqual(args.down_gain, 1.65)
        self.assertAlmostEqual(args.sensitivity, 1.61)
        self.assertAlmostEqual(args.intent_radius, 170.0)
        self.assertAlmostEqual(args.screen_radius, 170.0)

    def test_adaptive_startup_profile_preserves_explicit_user_overrides(self):
        args = head_mouse.parse_args(
            [
                "--horizontal-deadzone",
                "0.025",
                "--sensitivity",
                "1.70",
                "--intent-radius",
                "190",
                "--screen-radius",
                "210",
            ]
        )
        learner = self.make_adaptive_learner_with_motion_and_target_evidence()

        head_mouse.apply_adaptive_startup_profile(args, learner)

        self.assertAlmostEqual(args.horizontal_deadzone, 0.025)
        self.assertAlmostEqual(args.sensitivity, 1.70)
        self.assertAlmostEqual(args.intent_radius, 190.0)
        self.assertAlmostEqual(args.screen_radius, 210.0)

    def test_general_commands_use_agent_and_runtime_controls_bypass_it(self):
        agent_commands = (
            "현재 프로그램 종료해줘",
            "현재 Google 탭 하나만 꺼줘",
            "Google에 선글라스 검색해줘",
        )
        for command in agent_commands:
            with self.subTest(command=command):
                self.assertFalse(
                    head_mouse.prefer_local_voice_command(command)
                )

        for command in (
            "바탕화면에 무제 폴더 검색해줘",
            "바탕화면에서 문제 풀도 열어줘",
            "바탕화면에서 무제파일 열어줘",
        ):
            with (
                self.subTest(command=command),
                mock.patch.object(
                    head_mouse,
                    "resolve_desktop_command_intent",
                    return_value=head_mouse.DesktopOpenIntent(
                        ("target",),
                        "item",
                    ),
                ),
                mock.patch.object(
                    head_mouse,
                    "resolve_desktop_open_target",
                    return_value=(Path("/tmp/target"), ""),
                ),
            ):
                self.assertTrue(
                    head_mouse.prefer_local_voice_command(command)
                )

        with (
            mock.patch.object(
                head_mouse,
                "resolve_desktop_command_intent",
                return_value=head_mouse.DesktopOpenIntent(
                    ("missing",),
                    "item",
                ),
            ),
            mock.patch.object(
                head_mouse,
                "resolve_desktop_open_target",
                return_value=(None, "바탕화면 항목 없음"),
            ),
        ):
            self.assertFalse(
                head_mouse.prefer_local_voice_command(
                    "바탕화면에서 없는파일 열어줘"
                )
            )

        self.assertTrue(
            head_mouse.prefer_local_voice_command(
                "받아쓰기 테스트 문장"
            )
        )
        self.assertTrue(
            head_mouse.prefer_local_voice_command(
                "헤드 마우스 종료해줘"
            )
        )
        self.assertTrue(
            head_mouse.prefer_local_voice_command(
                "확인",
                shortcut_confirmation_pending=True,
            )
        )
        self.assertTrue(
            head_mouse.prefer_local_voice_command(
                "2번",
                screen_prompt_pending=True,
            )
        )
        self.assertFalse(
            head_mouse.prefer_local_voice_command(
                "구글에서 선글라스를 검색해서 첫 결과까지 열어줘"
            )
        )

    def test_agent_memory_context_is_coarse_and_content_free(self):
        self.assertEqual(
            head_mouse.coarse_agent_app_context("com.apple.finder"),
            head_mouse.AgentAppContext.FINDER,
        )
        self.assertEqual(
            head_mouse.coarse_agent_app_context("com.google.Chrome"),
            head_mouse.AgentAppContext.BROWSER,
        )
        self.assertEqual(
            head_mouse.coarse_agent_app_context("unknown.private.app"),
            head_mouse.AgentAppContext.OTHER,
        )
        weekday_morning = head_mouse.time.struct_time(
            (2026, 7, 24, 9, 30, 0, 4, 205, -1)
        )
        self.assertEqual(
            head_mouse.current_agent_time_bucket(weekday_morning),
            head_mouse.AgentTimeBucket.WEEKDAY_MORNING,
        )

    def test_verified_agent_actions_become_bounded_canonical_route(self):
        route = head_mouse.canonical_agent_route(
            ("click", "type", "keypress", "click", "web_search")
        )
        self.assertIsNotNone(route)
        intent, tools = route
        self.assertEqual(intent, head_mouse.AgentIntent.WEB_SEARCH)
        self.assertLessEqual(len(tools), 6)
        self.assertEqual(tools[0], head_mouse.AgentTool.SCREEN_OBSERVE)
        self.assertIn(head_mouse.AgentTool.SEARCH_URL, tools)
        self.assertIsNone(
            head_mouse.canonical_agent_route(("none", "wait", "unknown"))
        )
        open_route = head_mouse.canonical_agent_route(
            ("activate_app", "double_click")
        )
        self.assertEqual(
            open_route[0],
            head_mouse.AgentIntent.OPEN_ITEM,
        )

    def test_no_voice_keeps_text_agent_unless_explicitly_disabled(self):
        explicit = head_mouse.parse_args(["--no-screen-assistant"])
        no_voice = head_mouse.parse_args(["--no-voice"])
        no_voice_hybrid = head_mouse.parse_args(
            ["--screen-assistant", "--no-voice"]
        )
        no_voice_ax = head_mouse.parse_args(
            ["--ax-intent-only", "--no-voice"]
        )
        explicit_no_voice = head_mouse.parse_args(
            ["--no-screen-assistant", "--no-voice"]
        )

        self.assertFalse(explicit.screen_assistant)
        self.assertFalse(explicit.ax_intent_only)
        self.assertTrue(no_voice.screen_assistant)
        self.assertFalse(no_voice.ax_intent_only)
        self.assertTrue(no_voice_hybrid.screen_assistant)
        self.assertFalse(no_voice_hybrid.ax_intent_only)
        self.assertTrue(no_voice_ax.screen_assistant)
        self.assertTrue(no_voice_ax.ax_intent_only)
        self.assertFalse(explicit_no_voice.screen_assistant)
        self.assertFalse(explicit_no_voice.ax_intent_only)

    def test_help_lists_existing_and_new_options(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as caught:
            head_mouse.parse_args(["--help"])
        self.assertEqual(caught.exception.code, 0)
        help_text = output.getvalue()
        for option in (
            "--sensitivity",
            "--smoothing",
            "--braking",
            "--hold-acceleration-time",
            "--precision-speed-fraction",
            "--control-point-y-weight",
            "--vertical-gain",
            "--down-gain",
            "--vertical-deadzone",
            "--vertical-stop-deadzone",
            "--horizontal-deadzone",
            "--horizontal-stop-deadzone",
            "--scroll-deadzone",
            "--scroll-speed",
            "--wake-word",
            "--face-loss-pause",
            "--camera-timeout-retries",
            "--preview-fps",
            "--no-adaptive-response",
            "--no-user-adaptation",
            "--adaptation-profile",
            "--tutorial",
            "--language",
            "--screen-assistant",
            "--ax-intent-only",
            "--no-screen-assistant",
            "--screen-model",
            "--screen-llm-url",
            "--screen-radius",
            "--screen-policy",
            "--no-screen-overlay",
            "--no-status-overlay",
            "--screen-confidence",
            "--screen-timeout",
            "--screen-result-max-age",
            "--screen-cursor-drift",
            "--no-voice",
        ):
            self.assertIn(option, help_text)
        self.assertNotIn("--no-tutorial", help_text)

    def test_cleanup_is_idempotent_and_continues_after_error(self):
        class CounterResource:
            def __init__(self, method, fail=False):
                self.calls = 0
                setattr(self, method, self._call)
                self.fail = fail

            def _call(self, *args):
                self.calls += 1
                if self.fail:
                    raise RuntimeError("expected cleanup failure")

        stop_event = threading.Event()
        cleanup = head_mouse.IdempotentCleanup(stop_event)
        cleanup.gestures = CounterResource("release_drag")
        cleanup.voice = CounterResource("cancel", fail=True)
        cleanup.camera = CounterResource("close")
        cleanup.worker = CounterResource("close")
        cleanup.hotkey = CounterResource("close")
        cleanup.screen_assistant = CounterResource("close")
        cleanup.status_overlay = CounterResource("close")
        window_calls = []
        cleanup.destroy_windows = lambda: window_calls.append(True)
        with contextlib.redirect_stderr(io.StringIO()):
            cleanup.close()
            cleanup.close()
        self.assertTrue(stop_event.is_set())
        self.assertEqual(cleanup.gestures.calls, 1)
        self.assertEqual(cleanup.voice.calls, 4)
        self.assertEqual(cleanup.camera.calls, 1)
        self.assertEqual(cleanup.worker.calls, 1)
        self.assertEqual(cleanup.hotkey.calls, 1)
        self.assertEqual(cleanup.screen_assistant.calls, 1)
        self.assertEqual(cleanup.status_overlay.calls, 1)
        self.assertEqual(len(window_calls), 1)

    def test_cleanup_retries_a_failed_drag_release_immediately(self):
        class FailOnceGestures:
            def __init__(self):
                self.calls = 0

            def release_drag(self, reason):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("temporary release failure")

        cleanup = head_mouse.IdempotentCleanup(threading.Event())
        cleanup.gestures = FailOnceGestures()
        with contextlib.redirect_stderr(io.StringIO()):
            cleanup.close()
            cleanup.close()
        self.assertEqual(cleanup.gestures.calls, 2)


class ResponsivenessAndUxTests(unittest.TestCase):
    def test_target_independent_text_commands_skip_modal_focus_gate(self):
        for command in (
            "구글에서 선글라스 검색해줘",
            "터미널 열어줘",
            "바탕화면에서 무제 폴더 열어줘",
            "헤드 마우스 종료해줘",
        ):
            with self.subTest(command=command):
                self.assertTrue(
                    head_mouse.text_command_runs_without_frozen_target(
                        command
                    )
                )
        for command in (
            "아래로 스크롤해줘",
            "현재 탭 닫아줘",
            "파일 첨부 버튼 눌러줘",
        ):
            with self.subTest(command=command):
                self.assertFalse(
                    head_mouse.text_command_runs_without_frozen_target(
                        command
                    )
                )

    def test_pending_target_independent_text_is_ready_without_face(self):
        pending = head_mouse.PendingTextCommand(
            text="구글에서 선글라스 검색해줘",
            modal_closed_at=10.0,
            expires_at=25.0,
            requires_fresh_face=False,
        )
        self.assertEqual(
            head_mouse.pending_text_command_state(
                pending,
                now=10.1,
                gate_open=True,
                face_ready=False,
                capture_barrier_cleared=False,
            ),
            "ready",
        )

    def test_pending_target_bound_text_waits_for_post_modal_face(self):
        pending = head_mouse.PendingTextCommand(
            text="현재 탭 닫아줘",
            modal_closed_at=10.0,
            expires_at=25.0,
            requires_fresh_face=True,
        )
        self.assertEqual(
            head_mouse.pending_text_command_state(
                pending,
                now=10.1,
                gate_open=True,
                face_ready=True,
                capture_barrier_cleared=False,
            ),
            "wait",
        )
        self.assertEqual(
            head_mouse.pending_text_command_state(
                pending,
                now=10.2,
                gate_open=True,
                face_ready=True,
                capture_barrier_cleared=True,
            ),
            "ready",
        )

    def test_pending_text_rejects_closed_gate_and_expires(self):
        pending = head_mouse.PendingTextCommand(
            text="현재 탭 닫아줘",
            modal_closed_at=10.0,
            expires_at=25.0,
            requires_fresh_face=True,
        )
        self.assertEqual(
            head_mouse.pending_text_command_state(
                pending,
                now=10.1,
                gate_open=False,
                face_ready=True,
                capture_barrier_cleared=True,
            ),
            "rejected",
        )
        self.assertEqual(
            head_mouse.pending_text_command_state(
                pending,
                now=25.0,
                gate_open=True,
                face_ready=True,
                capture_barrier_cleared=True,
            ),
            "expired",
        )

    @staticmethod
    def _settle_head_for_gestures(gestures, start):
        update = None
        for index in range(8):
            update = gestures.update(make_frame(), start + index * 0.04)
        return update

    @staticmethod
    def _blink(
        detector, closed_at, opened_at
    ):
        detector.update(True, False, closed_at)
        return detector.update(False, True, opened_at)

    def test_three_quick_blinks_remain_single_click(self):
        detector = head_mouse.TripleQuickBlinkGesture()
        self.assertIsNone(self._blink(detector, 0.00, 0.10))
        self.assertIsNone(self._blink(detector, 0.32, 0.42))
        self.assertEqual(self._blink(detector, 0.64, 0.74), "click")

    def test_ultra_fast_pair_does_not_expose_debug_log(self):
        detector = head_mouse.TripleQuickBlinkGesture()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertIsNone(self._blink(detector, 0.00, 0.10))
            self.assertEqual(self._blink(detector, 0.22, 0.32), "double_click")
        self.assertEqual(output.getvalue(), "")

    def test_one_frame_30fps_blink_is_accepted(self):
        detector = head_mouse.TripleQuickBlinkGesture()
        frame = 1.0 / 30.0

        self.assertIsNone(self._blink(detector, 0.00, frame))
        self.assertEqual(detector.count, 1)
        self.assertEqual(
            self._blink(detector, frame + 0.10, frame * 2 + 0.10),
            "double_click",
        )
        self.assertEqual(detector.count, 0)

    def test_two_ultra_blinks_emit_double_on_second_reopen(self):
        detector = head_mouse.TripleQuickBlinkGesture()
        self.assertIsNone(self._blink(detector, 0.00, 0.10))
        self.assertEqual(
            self._blink(detector, 0.22, 0.32),
            "double_click",
        )
        self.assertEqual(detector.count, 0)

    def test_ultra_double_accepts_duration_and_open_gap_boundaries(self):
        detector = head_mouse.TripleQuickBlinkGesture()
        self.assertIsNone(self._blink(detector, 0.00, 0.32))
        self.assertEqual(
            self._blink(detector, 0.52, 0.84),
            "double_click",
        )

    def test_pair_over_ultra_open_gap_remains_triple_click_candidate(self):
        detector = head_mouse.TripleQuickBlinkGesture()
        self._blink(detector, 0.00, 0.10)
        self.assertIsNone(self._blink(detector, 0.301, 0.401))
        self.assertEqual(detector.count, 2)
        self.assertEqual(self._blink(detector, 0.62, 0.72), "click")

    def test_blink_over_ultra_duration_remains_triple_click_candidate(self):
        detector = head_mouse.TripleQuickBlinkGesture()
        self.assertIsNone(self._blink(detector, 0.00, 0.321))
        self.assertIsNone(self._blink(detector, 0.421, 0.521))
        self.assertEqual(detector.count, 2)
        self.assertEqual(self._blink(detector, 0.75, 0.85), "click")

    def test_frame_gap_resets_partial_blink_sequence(self):
        detector = head_mouse.TripleQuickBlinkGesture()
        self._blink(detector, 0.00, 1.0 / 30.0)
        self.assertEqual(detector.count, 1)

        self.assertIsNone(detector.update(False, True, 0.40))
        self.assertEqual(detector.count, 0)

    def test_nonfinite_or_backward_time_resets_partial_sequence(self):
        for invalid_time in (float("nan"), 1.09):
            with self.subTest(invalid_time=invalid_time):
                detector = head_mouse.TripleQuickBlinkGesture()
                self._blink(detector, 1.00, 1.10)
                self.assertEqual(detector.count, 1)

                self.assertIsNone(
                    detector.update(False, True, invalid_time)
                )
                self.assertEqual(detector.count, 0)

    def test_double_click_gesture_uses_distinct_mouse_action(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse, voice_enabled=False)
        finish_initial_calibration(gestures)
        closed = make_frame(left_eye=0.10, right_eye=0.10)
        opened = make_frame()
        for closed_at, opened_at in ((2.00, 2.10), (2.22, 2.32)):
            gestures.update(closed, closed_at)
            update = gestures.update(opened, opened_at)
        self.assertEqual(update.events, [])
        self.assertEqual(mouse.clicks, 1)
        self.assertTrue(gestures.click_sequence_pending)
        self.assertIsNone(gestures.poll_pending_double_click(2.389, True))
        self.assertTrue(gestures.poll_pending_double_click(2.391, True))
        self.assertFalse(gestures.click_sequence_pending)
        self.assertEqual(mouse.clicks, 2)
        self.assertEqual(mouse.click_points, [(200, 100), (200, 100)])
        self.assertEqual(mouse.double_click_states, [1, 2])

    def test_failed_first_native_phase_does_not_schedule_second_click(self):
        class RejectingDoubleClickMouse(FakeMouse):
            def double_click_phase_at(self, x, y, click_state):
                self.double_click_states.append(click_state)
                return False

        mouse = RejectingDoubleClickMouse()
        gestures = make_gestures(mouse, voice_enabled=False)
        finish_initial_calibration(gestures)
        closed = make_frame(left_eye=0.10, right_eye=0.10)
        opened = make_frame()
        for closed_at, opened_at in ((2.00, 2.10), (2.22, 2.32)):
            gestures.update(closed, closed_at)
            update = gestures.update(opened, opened_at)

        self.assertEqual(update.events, [])
        self.assertEqual(mouse.double_click_states, [1])
        self.assertIsNone(gestures.pending_second_click_at)
        self.assertIsNone(gestures.pending_double_click_point)
        self.assertFalse(gestures.click_sequence_pending)

    def test_vision_delay_does_not_collapse_physical_double_click_interval(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse, voice_enabled=False)
        finish_initial_calibration(gestures)
        closed = make_frame(left_eye=0.10, right_eye=0.10)
        opened = make_frame()
        gestures.update(closed, 2.00)
        gestures.update(opened, 2.10)
        gestures.update(closed, 2.22)

        action_clock = mock.Mock(return_value=3.40)
        gestures.update(opened, 2.32, action_clock=action_clock)

        action_clock.assert_called_once_with()
        self.assertEqual(mouse.clicks, 1)
        self.assertAlmostEqual(gestures.pending_second_click_at, 3.47)
        self.assertIsNone(gestures.poll_pending_double_click(3.46, True))
        self.assertTrue(gestures.poll_pending_double_click(3.48, True))
        self.assertEqual(mouse.clicks, 2)
        self.assertEqual(mouse.double_click_states, [1, 2])

    def test_hold_progress_is_read_only_and_clamped(self):
        hold = head_mouse.HoldGesture(2.0)
        self.assertEqual(hold.progress(1.0), 0.0)
        self.assertFalse(hold.update(True, 1.0))
        self.assertFalse(hold.update(True, 1.1))
        self.assertFalse(hold.update(True, 1.2))
        self.assertAlmostEqual(hold.progress(1.2), 0.1)
        self.assertEqual(hold.progress(1.451), 0.0)
        self.assertEqual(hold.started_at, 1.0)
        self.assertFalse(hold.fired)

    def test_hud_progress_uses_latest_confirmed_camera_sample(self):
        hold = head_mouse.HoldGesture(2.0)
        for sample_at in (1.0, 1.1, 1.2):
            hold.update(True, sample_at)

        self.assertAlmostEqual(
            head_mouse.hold_progress_for_display(hold, 1.40),
            0.10,
        )
        self.assertEqual(
            head_mouse.hold_progress_for_display(hold, 1.451),
            0.0,
        )

    def test_hold_gap_discards_old_progress_and_requires_new_samples(self):
        hold = head_mouse.HoldGesture(0.5)
        for sample_at in (1.0, 1.1, 1.2):
            self.assertFalse(hold.update(True, sample_at))

        self.assertFalse(hold.update(True, 1.6))
        self.assertEqual(hold.started_at, 1.6)
        for sample_at in (1.7, 1.8, 1.9, 2.0):
            self.assertFalse(hold.update(True, sample_at))
        self.assertTrue(hold.update(True, 2.11))

    def test_landmark_shape_ratio_is_invariant_to_head_roll(self):
        flat_mouth = np.array(
            [
                [-0.20, -0.05],
                [0.20, -0.05],
                [0.20, 0.05],
                [-0.20, 0.05],
            ]
        )
        angle = np.deg2rad(20.0)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        rolled = flat_mouth @ rotation.T
        face_horizontal = np.array([np.cos(angle), np.sin(angle)])

        axis_aligned_ratio = np.ptp(rolled[:, 1]) / np.ptp(rolled[:, 0])
        self.assertGreater(axis_aligned_ratio, 0.44)
        self.assertAlmostEqual(head_mouse._shape_ratio(flat_mouth), 0.25)
        self.assertAlmostEqual(
            head_mouse._shape_ratio(rolled, face_horizontal),
            head_mouse._shape_ratio(flat_mouth),
            places=12,
        )

    def test_face_axis_preserves_tall_o_width_and_height_after_roll(self):
        tall_o = np.array(
            [
                [-0.09, -0.27],
                [0.09, -0.27],
                [0.09, 0.27],
                [-0.09, 0.27],
            ]
        )
        angle = np.deg2rad(20.0)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        rolled_o = tall_o @ rotation.T
        left_eye = np.array([[-0.22, -0.01], [-0.18, 0.01]]) @ rotation.T
        right_eye = np.array([[0.18, -0.01], [0.22, 0.01]]) @ rotation.T
        face_horizontal = head_mouse._face_horizontal_axis(left_eye, right_eye)
        np.testing.assert_allclose(
            face_horizontal,
            [np.cos(angle), np.sin(angle)],
            atol=1e-12,
        )

        mouth_width, mouth_height = head_mouse._oriented_shape_extents(
            rolled_o, face_horizontal
        )
        self.assertAlmostEqual(mouth_width, 0.18, places=12)
        self.assertAlmostEqual(mouth_height, 0.54, places=12)

        gestures = make_gestures(voice_enabled=True)
        finish_initial_calibration(gestures)
        flags = gestures._gesture_flags(
            make_frame(
                mouth_roundness=mouth_height / mouth_width,
                mouth_width=mouth_width,
            )
        )
        self.assertTrue(flags["mouth_o"])
        self.assertFalse(flags["wide_smile"])

        wide_smile = np.array(
            [
                [-0.25, -0.04],
                [0.25, -0.04],
                [0.25, 0.04],
                [-0.25, 0.04],
            ]
        ) @ rotation.T
        smile_width, smile_height = head_mouse._oriented_shape_extents(
            wide_smile, face_horizontal
        )
        smile_flags = gestures._gesture_flags(
            make_frame(
                mouth_roundness=smile_height / smile_width,
                mouth_width=smile_width,
            )
        )
        self.assertFalse(smile_flags["mouth_o"])
        self.assertTrue(smile_flags["wide_smile"])

    def test_off_center_mouth_and_eye_hold_cannot_start_modes(self):
        cases = (
            ("mouth", False, {"mouth_roundness": 0.80}),
            ("eyes", True, {"left_eye": 0.10, "right_eye": 0.10}),
        )
        for name, voice_enabled, expression in cases:
            with self.subTest(name=name):
                gestures = make_gestures(voice_enabled=voice_enabled)
                finish_initial_calibration(gestures)
                events = []
                last_update = None
                for index in range(50):
                    last_update = gestures.update(
                        make_frame(
                            control_point=(0.60, 0.54),
                            face_center=(0.58, 0.53),
                            **expression,
                        ),
                        5.0 + index / 30.0,
                    )
                    events.extend(last_update.events)

                self.assertNotIn("SCROLL ON", events)
                self.assertNotIn("VOICE START", events)
                self.assertFalse(gestures.scroll_mode)
                self.assertIsNone(gestures.mouth_hold.started_at)
                self.assertIsNone(gestures.voice_eye_hold.started_at)
                self.assertTrue(last_update.allow_external_actions)

    def test_looking_up_that_inflates_brow_gap_cannot_toggle_drag(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse, voice_enabled=False)
        finish_initial_calibration(gestures)
        # Looking up moves the nose-derived pose away from the calibrated
        # center. Vision can simultaneously report a larger eye-to-brow gap
        # even though the user did not intentionally raise both eyebrows.
        looking_up = make_frame(
            control_point=(0.50, 0.46),
            face_center=(0.50, 0.50),
            left_brow_gap=0.16,
            right_brow_gap=0.16,
        )
        events = []

        for index in range(30):
            events.extend(
                gestures.update(looking_up, 5.0 + index / 30.0).events
            )

        self.assertNotIn("DRAG ON", events)
        self.assertEqual(mouse.downs, 0)
        self.assertFalse(gestures.drag_active)
        self.assertIsNone(gestures.brow_hold.started_at)

    def test_centered_intentional_brow_hold_still_toggles_drag(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse, voice_enabled=False)
        finish_initial_calibration(gestures)
        self._settle_head_for_gestures(gestures, 4.0)
        raised_brows = make_frame(
            left_brow_gap=0.16,
            right_brow_gap=0.16,
        )
        events = []

        for index in range(18):
            events.extend(
                gestures.update(raised_brows, 4.32 + index / 30.0).events
            )

        self.assertEqual(events, ["DRAG ON"])
        self.assertEqual(mouse.downs, 1)
        self.assertTrue(gestures.drag_active)

    def test_rapid_head_motion_inside_center_zone_blocks_voice(self):
        for motion_kind in ("translation", "pose", "scale"):
            with self.subTest(motion_kind=motion_kind):
                gestures = make_gestures(voice_enabled=True)
                finish_initial_calibration(gestures)
                self._settle_head_for_gestures(gestures, 4.0)
                events = []
                for index in range(50):
                    moving_x = (
                        0.47 if index % 2 == 0 else 0.53
                    ) if motion_kind != "scale" else 0.50
                    face_x = moving_x if motion_kind == "translation" else 0.50
                    bounding_box = (
                        (0.30, 0.20, 0.40, 0.50)
                        if index % 2 == 0 or motion_kind != "scale"
                        else (0.27, 0.16, 0.46, 0.58)
                    )
                    update = gestures.update(
                        make_frame(
                            control_point=(moving_x, 0.50),
                            face_center=(face_x, 0.50),
                            bounding_box=bounding_box,
                            left_eye=0.10,
                            right_eye=0.10,
                        ),
                        4.32 + index / 30.0,
                    )
                    events.extend(update.events)

                self.assertNotIn("VOICE START", events)
                self.assertIsNone(gestures.voice_eye_hold.started_at)

    def test_small_center_jitter_does_not_starve_intentional_eye_hold(self):
        gestures = make_gestures(voice_enabled=True)
        finish_initial_calibration(gestures)
        self._settle_head_for_gestures(gestures, 6.7)
        events = []
        for index in range(47):
            jitter = -0.001 if index % 2 == 0 else 0.001
            update = gestures.update(
                make_frame(
                    control_point=(0.50 + jitter, 0.50),
                    face_center=(0.50 + jitter, 0.50),
                    left_eye=0.10,
                    right_eye=0.10,
                ),
                7.0 + index / 30.0,
            )
            events.extend(update.events)

        self.assertEqual(events, ["VOICE START"])

    def test_large_head_move_resets_mouth_hold_then_centered_o_still_works(self):
        gestures = make_gestures(voice_enabled=False)
        finish_initial_calibration(gestures)
        self._settle_head_for_gestures(gestures, 2.0)
        mouth_o = make_frame(mouth_roundness=0.80)
        for index in range(16):
            self.assertEqual(
                gestures.update(mouth_o, 2.4 + index / 30.0).events,
                [],
            )
        self.assertIsNotNone(gestures.mouth_hold.started_at)

        moved = gestures.update(
            make_frame(
                control_point=(0.60, 0.54),
                face_center=(0.58, 0.53),
                mouth_roundness=0.80,
            ),
            3.0,
        )
        self.assertEqual(moved.events, [])
        self.assertIsNone(gestures.mouth_hold.started_at)

        self._settle_head_for_gestures(gestures, 3.1)
        for index in range(21):
            self.assertEqual(
                gestures.update(mouth_o, 3.5 + index / 30.0).events,
                [],
            )
        boundary = gestures.update(mouth_o, 4.2)
        self.assertEqual(boundary.events, ["SCROLL ON"])
        self.assertTrue(gestures.scroll_mode)

    def test_scroll_mode_does_not_start_without_input_permission(self):
        class DeniedMouse(FakeMouse):
            def post_event_access_allowed(self):
                return False

        gestures = make_gestures(DeniedMouse(), voice_enabled=False)
        finish_initial_calibration(gestures)
        self._settle_head_for_gestures(gestures, 3.1)
        mouth_o = make_frame(mouth_roundness=0.80)
        for index in range(21):
            gestures.update(mouth_o, 3.5 + index / 30.0)
        boundary = gestures.update(mouth_o, 4.2)
        self.assertEqual(boundary.events, ["INPUT PERMISSION REQUIRED"])
        self.assertFalse(gestures.scroll_mode)

    def test_failed_scroll_input_exits_scroll_mode(self):
        class RejectingScrollMouse(FakeMouse):
            def post_event_access_allowed(self):
                return True

            def scroll(self, ticks):
                return False

        mouse = RejectingScrollMouse()
        gestures = make_gestures(mouse, voice_enabled=False)
        finish_initial_calibration(gestures)
        gestures.scroll_mode = True
        gestures.scroll_input.start(0.50)
        gestures.last_scroll_time = 1.0

        update = gestures.update(
            make_frame(control_point=(0.50, 0.55)),
            1.1,
        )
        self.assertEqual(update.events, ["SCROLL OFF"])
        self.assertFalse(gestures.scroll_mode)

    def test_closed_eyes_start_voice_at_0_55_second_boundary_once(self):
        gestures = make_gestures(voice_enabled=True)
        finish_initial_calibration(gestures)
        closed_eyes = make_frame(left_eye=0.10, right_eye=0.10)
        self._settle_head_for_gestures(gestures, 9.6)

        self.assertAlmostEqual(
            gestures.voice_eye_hold.duration,
            head_mouse.GestureController.EYE_VOICE_HOLD_SECONDS,
        )
        self.assertAlmostEqual(
            head_mouse.GestureController.EYE_VOICE_HOLD_SECONDS, 0.55
        )
        for index in range(17):
            self.assertEqual(
                gestures.update(closed_eyes, 10.0 + index / 30.0).events,
                [],
            )
        boundary = gestures.update(closed_eyes, 10.55)
        self.assertEqual(boundary.events, ["VOICE START"])
        self.assertTrue(boundary.allow_external_actions)
        self.assertEqual(gestures.update(closed_eyes, 10.65).events, [])
        self.assertEqual(gestures.triple_quick_blink.count, 0)
        self.assertIsNone(gestures.triple_quick_blink.closed_since)
        self.assertIn(
            '"Hey Dongwoo" → 음성 · Ctrl+Opt+T → 텍스트',
            head_mouse.tutorial_guide_lines(True),
        )

    def test_wake_word_runtime_disables_long_eye_close_voice_trigger(self):
        gestures = make_gestures(voice_enabled=True)
        gestures.eye_voice_trigger_enabled = False
        finish_initial_calibration(gestures)
        self._settle_head_for_gestures(gestures, 9.6)
        closed_eyes = make_frame(left_eye=0.10, right_eye=0.10)

        events = []
        for index in range(45):
            events.extend(
                gestures.update(closed_eyes, 10.0 + index / 30.0).events
            )

        self.assertNotIn("VOICE START", events)
        self.assertIsNone(gestures.voice_eye_hold.started_at)

    def test_eye_hold_below_threshold_is_neither_voice_nor_click(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse, voice_enabled=True)
        finish_initial_calibration(gestures)
        self._settle_head_for_gestures(gestures, 9.6)
        closed_eyes = make_frame(left_eye=0.10, right_eye=0.10)
        for index in range(17):
            self.assertEqual(
                gestures.update(closed_eyes, 10.0 + index / 30.0).events,
                [],
            )
        opened = gestures.update(make_frame(), 10.54)
        self.assertEqual(opened.events, [])
        self.assertEqual(mouse.clicks, 0)
        self.assertIsNone(gestures.voice_eye_hold.started_at)
        self.assertEqual(gestures.triple_quick_blink.count, 0)

    def test_quick_blinks_keep_click_semantics_with_voice_enabled(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse, voice_enabled=True)
        finish_initial_calibration(gestures)
        closed_eyes = make_frame(left_eye=0.10, right_eye=0.10)
        opened_eyes = make_frame()
        events = []
        for closed_at, opened_at in (
            (2.00, 2.10),
            (2.32, 2.42),
            (2.64, 2.74),
        ):
            events.extend(gestures.update(closed_eyes, closed_at).events)
            events.extend(gestures.update(opened_eyes, opened_at).events)
        self.assertEqual(events, ["LEFT CLICK"])
        self.assertEqual(mouse.clicks, 1)
        self.assertNotIn("VOICE START", events)

    def test_prompt_followup_uses_the_same_eye_hold(self):
        gestures = make_gestures(voice_enabled=True)
        finish_initial_calibration(gestures)
        self._settle_head_for_gestures(gestures, 9.6)
        closed_eyes = make_frame(left_eye=0.10, right_eye=0.10)
        for index in range(17):
            self.assertEqual(
                gestures.update_voice_activation_only(
                    closed_eyes,
                    10.0 + index / 30.0,
                ).events,
                [],
            )
        update = gestures.update_voice_activation_only(closed_eyes, 10.55)
        self.assertEqual(update.events, ["VOICE START"])
        self.assertTrue(update.allow_external_actions)
        self.assertEqual(gestures.triple_quick_blink.count, 0)

    def test_custom_voice_hold_boundary_survives_detector_reset(self):
        gestures = make_gestures(
            voice_enabled=True,
            voice_eye_hold_seconds=0.60,
        )
        finish_initial_calibration(gestures)
        self._settle_head_for_gestures(gestures, 9.6)
        closed_eyes = make_frame(left_eye=0.10, right_eye=0.10)

        for index in range(18):
            self.assertEqual(
                gestures.update(closed_eyes, 10.0 + index / 30.0).events,
                [],
            )
        self.assertEqual(
            gestures.update(closed_eyes, 10.601).events,
            ["VOICE START"],
        )
        gestures._reset_gesture_detectors()
        self.assertAlmostEqual(gestures.voice_eye_hold.duration, 0.60)

    def test_voice_intent_preserves_scroll_until_helper_start_is_confirmed(self):
        gestures = make_gestures(voice_enabled=True)
        finish_initial_calibration(gestures)
        self._settle_head_for_gestures(gestures, 9.6)
        gestures.scroll_mode = True
        gestures.scroll_input.start(0.47)
        closed_eyes = make_frame(left_eye=0.10, right_eye=0.10)

        events = []
        for index in range(47):
            events.extend(
                gestures.update(closed_eyes, 10.0 + index / 30.0).events
            )
            if events:
                break

        self.assertEqual(events, ["VOICE START"])
        self.assertTrue(gestures.scroll_mode)
        self.assertEqual(gestures.scroll_input.anchor_y, 0.47)

        # A failed voice.start() calls voice_finished only. Scroll must survive.
        gestures.voice_finished(11.4)
        self.assertTrue(gestures.scroll_mode)
        self.assertEqual(gestures.scroll_input.anchor_y, 0.47)

        # Only a confirmed helper start commits the mutually exclusive mode.
        gestures.enter_voice_mode()
        self.assertFalse(gestures.scroll_mode)
        self.assertIsNone(gestures.scroll_input.anchor_y)

    def test_voice_mode_release_failure_pauses_and_cancels_listener(self):
        mouse = FakeMouse()
        mouse.mouse_up = mock.Mock(return_value=False)
        gestures = make_gestures(mouse=mouse, voice_enabled=True)
        gestures.drag_active = True
        gestures.scroll_mode = True
        gestures.scroll_input.start(0.47)
        voice = mock.Mock(listening=True, wake_monitoring=False)
        cursor = mock.Mock()
        stop_event = head_mouse.SafetyStopEvent()

        committed, message = head_mouse.commit_voice_mode_safely(
            gestures,
            voice,
            cursor,
            stop_event,
        )

        self.assertFalse(committed)
        self.assertIn("버튼 해제 실패", message)
        self.assertTrue(stop_event.external_actions_blocked())
        self.assertTrue(gestures.manual_paused)
        self.assertTrue(gestures.drag_active)
        self.assertFalse(gestures.scroll_mode)
        self.assertGreaterEqual(mouse.mouse_up.call_count, 1)
        voice.cancel_listening.assert_called_once_with()
        cursor.stop.assert_called_once_with(reacquire_position=True)

    def test_eyes_must_reopen_before_voice_can_retrigger(self):
        gestures = make_gestures(voice_enabled=True)
        finish_initial_calibration(gestures)
        self._settle_head_for_gestures(gestures, 9.6)
        closed_eyes = make_frame(left_eye=0.10, right_eye=0.10)

        first_events = []
        for index in range(47):
            first_events.extend(
                gestures.update(closed_eyes, 10.0 + index / 30.0).events
            )
            if first_events:
                break
        self.assertEqual(first_events, ["VOICE START"])
        gestures.voice_finished(11.6)

        repeated_events = []
        for index in range(100):
            repeated_events.extend(
                gestures.update(closed_eyes, 11.7 + index / 30.0).events
            )
        self.assertEqual(repeated_events, [])
        self.assertTrue(gestures.voice_eye_release_required)
        self.assertEqual(gestures.triple_quick_blink.count, 0)

        release_start = 11.7 + 100 / 30.0
        for index in range(9):
            gestures.update(make_frame(), release_start + index / 30.0)
        self.assertFalse(gestures.voice_eye_release_required)

        new_events = []
        new_eye_hold_start = release_start + 9 / 30.0
        for index in range(47):
            new_events.extend(
                gestures.update(
                    closed_eyes, new_eye_hold_start + index / 30.0
                ).events
            )
            if new_events:
                break
        self.assertEqual(new_events, ["VOICE START"])

    def test_preview_status_and_events_are_korean_at_display_boundary(self):
        gestures = make_gestures(voice_enabled=True)
        finish_initial_calibration(gestures)
        active = head_mouse.preview_status_card(gestures, False, True)
        self.assertEqual(active.title, "마우스 제어")

        gestures.scroll_mode = True
        scroll = head_mouse.preview_status_card(gestures, False, True)
        self.assertEqual(scroll.title, "스크롤")
        gestures.scroll_mode = False
        analyzing = head_mouse.preview_status_card(
            gestures,
            False,
            True,
            assistant_busy=True,
        )
        self.assertEqual(analyzing.title, "처리 중")
        confirmation = head_mouse.preview_status_card(
            gestures,
            False,
            True,
            assistant_busy=True,
            assistant_prompt="메시지 보내기 · 대상: 테스트 수신자",
        )
        self.assertEqual(confirmation.title, "실행 확인")
        self.assertEqual(
            confirmation.detail,
            "메시지 보내기 · 대상: 테스트 수신자",
        )
        gestures.request_manual_pause()
        paused = head_mouse.preview_status_card(gestures, False, True)
        self.assertEqual(paused.title, "제어 정지")
        self.assertEqual(paused.detail, "")
        cleaning_voice = head_mouse.preview_status_card(gestures, True, True)
        self.assertEqual(cleaning_voice.detail, "")

        corner_gestures = make_gestures()
        finish_initial_calibration(corner_gestures)
        corner_gestures.enter_corner_recovery(True, True)
        corner = head_mouse.preview_status_card(
            corner_gestures,
            False,
            True,
        )
        self.assertEqual(corner.title, "제어 대기")
        self.assertEqual(corner.detail, "")

        corner_gestures.corner_input_release_failed = True
        corner_gestures.corner_position_ready = False
        release_failed = head_mouse.preview_status_card(
            corner_gestures,
            False,
            True,
        )
        self.assertIn("입력 해제 실패", release_failed.title)
        self.assertEqual(release_failed.detail, "")
        corner_gestures.corner_input_release_failed = False
        corner_gestures.corner_position_ready = True

        corner_gestures.request_manual_pause()
        corner_paused = head_mouse.preview_status_card(
            corner_gestures,
            False,
            True,
        )
        self.assertEqual(corner_paused.detail, "")

        corner_gestures.tracking_issue = corner_gestures.TRACKING_DELAY
        corner_delayed = head_mouse.preview_status_card(
            corner_gestures,
            False,
            True,
        )
        self.assertEqual(corner_delayed.title, "제어 정지")
        self.assertEqual(corner_delayed.detail, "")

        self.assertEqual(
            head_mouse.event_caption_text("SCROLL ON"), "스크롤 켜짐"
        )
        self.assertEqual(
            head_mouse.event_caption_text("CONTROL PAUSED - VOICE CLEANUP"),
            "제어 정지",
        )
        self.assertEqual(
            head_mouse.event_caption_text("FRAME TIMEOUT 2/5"),
            "카메라 지연",
        )
        self.assertEqual(
            head_mouse.event_caption_text("CORNER RECOVERY"),
            "제어 정지",
        )
        self.assertEqual(
            head_mouse.event_caption_text("RECOVERING 7/12"),
            "",
        )
        self.assertIn(
            "초고속 깜빡임 2회  →  더블클릭",
            head_mouse.tutorial_guide_lines(True),
        )

    def test_visible_korean_copy_uses_short_action_labels(self):
        visible_copy = list(head_mouse.tutorial_guide_lines(True))
        visible_copy.extend(head_mouse.tutorial_guide_lines(False))
        visible_copy.extend(
            head_mouse.event_caption_text(event)
            for event in (
                "VOICE START",
                "LISTENING",
                "VOICE ERROR",
                "CONTROL PAUSED",
                "RECOVERING 0/12",
                "CALIBRATION STARTED",
                "Cannot resume: face not found",
                "Cannot calibrate: tracking delay",
                "SCREEN ANALYZING",
                "SCREEN CLARIFY",
                "SCREEN REJECTED",
                "DICTATION DONE",
            )
        )

        for event in (
            "번호 선택 대기",
            "실행 확인 대기",
            "선택 시간 만료",
            "앱 종료 확인 만료",
            "선택 음성 재시도 실패",
            "단축키 · 이전 앱",
            "단축키 취소 · 해석 실패",
        ):
            with self.subTest(event=event):
                self.assertTrue(head_mouse.event_caption_text(event))

        gestures = make_gestures(voice_enabled=True)
        finish_initial_calibration(gestures)
        for voice_listening, assistant_busy in (
            (False, False),
            (True, False),
            (False, True),
        ):
            status = head_mouse.preview_status_card(
                gestures,
                voice_listening,
                True,
                assistant_busy=assistant_busy,
            )
            visible_copy.extend((status.title, status.detail))

        gestures.scroll_mode = True
        status = head_mouse.preview_status_card(gestures, False, True)
        visible_copy.extend((status.title, status.detail))
        gestures.scroll_mode = False
        gestures.drag_active = True
        status = head_mouse.preview_status_card(gestures, False, True)
        visible_copy.extend((status.title, status.detail))
        gestures.request_manual_pause()
        status = head_mouse.preview_status_card(gestures, False, True)
        visible_copy.extend((status.title, status.detail))

        for text in visible_copy:
            with self.subTest(text=text):
                self.assertNotIn("습니다", text)
                self.assertNotIn("세요", text)
                self.assertNotIn("하면", text)
                self.assertNotIn("있으면", text)

    def test_fixed_status_overlay_reports_modes_and_wake_standby(self):
        gestures = make_gestures(voice_enabled=True)
        finish_initial_calibration(gestures)
        voice = mock.Mock(
            available=True,
            listening=False,
            wake_ready=True,
            wake_error=None,
        )

        idle = head_mouse.status_overlay_card(
            gestures,
            voice,
            face_visible=True,
            show_face_status=False,
            assistant_busy=False,
            assistant_prompt="",
            event_text="",
            show_event=False,
        )
        self.assertEqual(idle.title, "마우스 제어")
        self.assertEqual(idle.detail, '"Hey Dongwoo" 대기')

        clicked = head_mouse.status_overlay_card(
            gestures,
            voice,
            face_visible=True,
            show_face_status=False,
            assistant_busy=False,
            assistant_prompt="",
            event_text="LEFT CLICK",
            show_event=True,
        )
        self.assertEqual(clicked.title, "클릭")

        gestures.drag_active = True
        dragging = head_mouse.status_overlay_card(
            gestures,
            voice,
            face_visible=True,
            show_face_status=False,
            assistant_busy=False,
            assistant_prompt="",
            event_text="LEFT CLICK",
            show_event=True,
        )
        self.assertEqual(dragging.title, "드래그")
        self.assertIn("놓기", dragging.detail)

        gestures.drag_active = False
        gestures.scroll_mode = True
        scrolling = head_mouse.status_overlay_card(
            gestures,
            voice,
            face_visible=True,
            show_face_status=False,
            assistant_busy=False,
            assistant_prompt="",
            event_text="",
            show_event=False,
        )
        self.assertEqual(scrolling.title, "스크롤")

    def test_fixed_status_overlay_prioritizes_face_and_calibration_safety(self):
        voice = mock.Mock(
            available=True,
            listening=True,
            wake_ready=False,
            wake_error=None,
        )
        gestures = make_gestures(voice_enabled=True)
        calibrating = head_mouse.status_overlay_card(
            gestures,
            voice,
            face_visible=True,
            show_face_status=False,
            assistant_busy=False,
            assistant_prompt="",
            event_text="LEFT CLICK",
            show_event=True,
        )
        self.assertEqual(calibrating.title, "보정 중")
        self.assertEqual(calibrating.detail, "정면 유지 · 0/24")

        finish_initial_calibration(gestures)
        gestures.face_missing(10.0)
        missing = head_mouse.status_overlay_card(
            gestures,
            voice,
            face_visible=False,
            show_face_status=True,
            assistant_busy=False,
            assistant_prompt="",
            event_text="LEFT CLICK",
            show_event=True,
        )
        self.assertEqual(missing.title, "얼굴 없음")
        self.assertEqual(missing.detail, "카메라 정면")

    def test_tutorial_can_be_closed_and_reopened_without_space_key(self):
        tutorial = head_mouse.TutorialOverlay(True)
        self.assertEqual(tutorial.handle_key(13), "closed")
        self.assertFalse(tutorial.visible)
        self.assertIsNone(tutorial.handle_key(ord(" ")))
        self.assertEqual(tutorial.handle_key(ord("h")), "opened")
        self.assertTrue(tutorial.visible)

    def test_r_closes_tutorial_and_same_key_can_resume(self):
        tutorial = head_mouse.TutorialOverlay(True)
        gestures = make_gestures()
        gestures.request_manual_pause()
        gestures.observe_face_without_actions()

        action = tutorial.handle_key(ord("R"))
        events = head_mouse.process_manual_pause_toggles(
            1,
            True,
            gestures,
            mock.Mock(),
            mock.Mock(listening=False),
        )

        self.assertEqual(action, "closed_resume")
        self.assertFalse(tutorial.visible)
        self.assertEqual(events, ["RECOVERY STARTED"])
        self.assertFalse(gestures.manual_paused)
        self.assertEqual(gestures.control_state, gestures.CALIBRATING)

    def test_c_does_not_close_visible_tutorial(self):
        tutorial = head_mouse.TutorialOverlay(True)

        self.assertIsNone(tutorial.handle_key(ord("C")))
        self.assertTrue(tutorial.visible)

    def test_korean_tutorial_renders_as_right_panel_not_over_webcam(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse, voice_enabled=False)
        voice = head_mouse.DisabledVoiceDictation()
        source = np.full((480, 640, 3), 100, dtype=np.uint8)
        original = source.copy()
        with_tutorial = head_mouse.render_preview(
            source,
            None,
            gestures,
            voice,
            "DOUBLE CLICK",
            True,
            (480, 360),
            head_mouse.TutorialOverlay(True),
            1.0,
        )
        without_tutorial = head_mouse.render_preview(
            source,
            None,
            gestures,
            voice,
            "DOUBLE CLICK",
            True,
            (480, 360),
            head_mouse.TutorialOverlay(False),
            1.0,
        )
        self.assertEqual(with_tutorial.shape, (360, 883, 3))
        self.assertEqual(without_tutorial.shape, (360, 480, 3))
        np.testing.assert_array_equal(with_tutorial[:, :480], without_tutorial)
        np.testing.assert_array_equal(source, original)
        panel = with_tutorial[:, 480:]
        self.assertEqual(panel.dtype, np.uint8)
        self.assertGreater(float(np.std(panel)), 1.0)
        lines = head_mouse.tutorial_guide_lines(False)
        self.assertIn(
            "머리 중앙 고정  →  제스처 준비",
            lines,
        )
        self.assertIn("Ctrl+Opt+T  →  텍스트 명령", lines)
        self.assertEqual(
            head_mouse.event_caption_text("DOUBLE CLICK"), "더블클릭"
        )
        self.assertEqual(
            head_mouse.event_caption_text("텍스트 명령"), "명령 접수"
        )
        self.assertEqual(
            head_mouse.event_caption_text("AGENT ACTION"), "완료"
        )

    def test_tutorial_panel_expands_and_restores_preview_window(self):
        self.assertEqual(head_mouse.tutorial_panel_size((480, 360)), (403, 360))
        self.assertEqual(
            head_mouse.preview_window_size((480, 360), True),
            (883, 360),
        )
        self.assertEqual(
            head_mouse.preview_window_size((480, 360), False),
            (480, 360),
        )
        with mock.patch.object(head_mouse.cv2, "resizeWindow") as resized:
            self.assertEqual(
                head_mouse.resize_preview_window("preview", (480, 360), True),
                (883, 360),
            )
            self.assertEqual(
                head_mouse.resize_preview_window("preview", (480, 360), False),
                (480, 360),
            )
        self.assertEqual(
            resized.call_args_list,
            [
                mock.call("preview", 883, 360),
                mock.call("preview", 480, 360),
            ],
        )

    def test_tutorial_panel_render_is_cached(self):
        head_mouse.render_tutorial_panel.cache_clear()
        first = head_mouse.render_tutorial_panel(False, (403, 360))
        second = head_mouse.render_tutorial_panel(False, (403, 360))

        self.assertIs(first, second)
        self.assertEqual(first.shape, (360, 403, 3))

    def test_missing_korean_font_falls_back_with_tutorial_open(self):
        gestures = make_gestures(voice_enabled=False)
        voice = head_mouse.DisabledVoiceDictation()
        source = np.zeros((480, 640, 3), dtype=np.uint8)
        head_mouse.render_tutorial_panel.cache_clear()
        try:
            with mock.patch.object(
                head_mouse,
                "_korean_font",
                side_effect=RuntimeError("font missing"),
            ):
                rendered = head_mouse.render_preview(
                    source,
                    None,
                    gestures,
                    voice,
                    "",
                    False,
                    (480, 360),
                    head_mouse.TutorialOverlay(True),
                    1.0,
                )
        finally:
            head_mouse.render_tutorial_panel.cache_clear()

        self.assertEqual(rendered.shape, (360, 883, 3))
        self.assertEqual(rendered.dtype, np.uint8)
        self.assertGreater(float(np.std(rendered[:, 480:])), 1.0)

    def test_missing_korean_font_fallback_still_reports_scroll_mode(self):
        gestures = make_gestures(voice_enabled=False)
        finish_initial_calibration(gestures)
        gestures.scroll_mode = True
        voice = head_mouse.DisabledVoiceDictation()
        seen_text = []
        original_put_text = head_mouse.cv2.putText

        def record_text(image, text, *args, **kwargs):
            seen_text.append(text)
            return original_put_text(image, text, *args, **kwargs)

        with (
            mock.patch.object(
                head_mouse,
                "_korean_font",
                side_effect=RuntimeError("font missing"),
            ),
            mock.patch.object(
                head_mouse.cv2, "putText", side_effect=record_text
            ),
        ):
            head_mouse.render_preview(
                np.zeros((480, 640, 3), dtype=np.uint8),
                make_frame(),
                gestures,
                voice,
                "SCROLL ON",
                True,
                (480, 360),
                now=4.0,
            )

        self.assertEqual(seen_text, [])

    def test_missing_korean_font_fallback_reports_manual_corner_pause(self):
        gestures = make_gestures(voice_enabled=False)
        finish_initial_calibration(gestures)
        gestures.request_manual_pause()
        gestures.enter_corner_recovery(True, True)
        voice = head_mouse.DisabledVoiceDictation()
        seen_text = []
        original_put_text = head_mouse.cv2.putText

        def record_text(image, text, *args, **kwargs):
            seen_text.append(text)
            return original_put_text(image, text, *args, **kwargs)

        with (
            mock.patch.object(
                head_mouse,
                "_korean_font",
                side_effect=RuntimeError("font missing"),
            ),
            mock.patch.object(
                head_mouse.cv2, "putText", side_effect=record_text
            ),
        ):
            head_mouse.render_preview(
                np.zeros((480, 640, 3), dtype=np.uint8),
                make_frame(),
                gestures,
                voice,
                "CORNER RECOVERY",
                True,
                (480, 360),
                now=4.0,
            )

        self.assertEqual(seen_text, [])

    def test_safety_state_has_priority_over_listening_badge(self):
        gestures = make_gestures(voice_enabled=True)
        finish_initial_calibration(gestures)
        gestures.face_missing(2.0)

        status = head_mouse.preview_status_card(
            gestures,
            voice_listening=True,
            face_visible=False,
        )

        self.assertNotEqual(status.title, "음성 입력")
        self.assertIn("얼굴", status.title)

    def test_tutorial_preview_uniformly_fits_small_screens(self):
        content_size = head_mouse.preview_window_size((480, 360), True)
        for screen_size in ((640, 480), (320, 240)):
            with self.subTest(screen_size=screen_size):
                fitted = head_mouse.fit_preview_window_to_screen(
                    content_size, screen_size
                )
                position = head_mouse.preview_window_position(
                    screen_size, fitted
                )
                self.assertLessEqual(fitted[0], max(1, screen_size[0] - 40))
                self.assertLessEqual(fitted[1], max(1, screen_size[1] - 100))
                self.assertGreaterEqual(position[0], 0)
                self.assertGreaterEqual(position[1], 0)
                self.assertLessEqual(position[0] + fitted[0], screen_size[0])
                self.assertLessEqual(position[1] + fitted[1], screen_size[1])
                self.assertAlmostEqual(
                    fitted[0] / fitted[1],
                    content_size[0] / content_size[1],
                    delta=0.02,
                )
        self.assertEqual(
            head_mouse.fit_preview_window_to_screen(content_size, (1920, 1080)),
            content_size,
        )
        self.assertEqual(
            head_mouse.fit_preview_window_to_screen(content_size, (0, 0)),
            content_size,
        )
        self.assertEqual(
            head_mouse.preview_window_position((1920, 1080), content_size),
            (20, 650),
        )
        self.assertEqual(
            head_mouse.preview_window_position((0, 0), content_size),
            (20, 20),
        )

    def test_tutorial_uses_no_independent_highgui_window(self):
        self.assertFalse(hasattr(head_mouse, "TutorialWindowPresenter"))
        self.assertFalse(hasattr(head_mouse, "TUTORIAL_WINDOW_TITLE"))

    def test_adaptive_parameters_preserve_precision_and_speed_large_motion(self):
        small = head_mouse.motion_adaptive_parameters(0.02, 0.70, 0.25, 0.75)
        large = head_mouse.motion_adaptive_parameters(1.0, 0.70, 0.25, 0.75)
        self.assertLess(small[3], 0.001)
        self.assertEqual(large[0], 1.0)
        self.assertLess(large[1], small[1])
        self.assertGreater(large[3], 0.6)
        self.assertEqual(
            head_mouse.motion_adaptive_parameters(
                1.0, 0.70, 0.25, 0.75, enabled=False
            ),
            (0.70, 0.25, 0.75, 0.0),
        )

    def test_large_deliberate_motion_reacts_faster_than_fixed_profile(self):
        def configured(adaptive):
            mouse = FakeMouse()
            store = head_mouse.CalibrationProfileStore()
            profile = head_mouse.CalibrationResult(
                np.array([0.50, 0.50]),
                np.array([0.30, 0.30, 0.25, 0.40, 0.10, 0.10]),
            )
            cursor = head_mouse.CursorController(
                1920,
                1080,
                1.3,
                0.85,
                mouse,
                store,
                1.0,
                1.6,
                0.010,
                0.008,
                adaptive_response=adaptive,
            )
            prepared = cursor.prepare_profile_commit(profile)
            store.commit(profile)
            cursor.finish_profile_commit(profile, prepared)
            return cursor

        adaptive = configured(True)
        fixed = configured(False)
        with mock.patch.object(
            head_mouse.time, "monotonic", side_effect=(1.0, 1.0)
        ):
            adaptive.move(np.array([0.62, 0.50]))
            fixed.move(np.array([0.62, 0.50]))
        self.assertGreater(adaptive.velocity[0], fixed.velocity[0] * 10.0)

    def test_response_is_normalized_to_elapsed_time(self):
        half = head_mouse.time_normalized_response(0.85, 1.0 / 60.0)
        combined = 1.0 - (1.0 - half) ** 2
        self.assertAlmostEqual(combined, 0.85)
        self.assertEqual(head_mouse.time_normalized_response(1.0, 0.001), 1.0)

    def test_adaptive_velocity_is_consistent_across_frame_rates(self):
        def velocity_after_half_second(fps):
            mouse = FakeMouse()
            store = head_mouse.CalibrationProfileStore()
            profile = head_mouse.CalibrationResult(
                np.array([0.50, 0.50]),
                np.array([0.30, 0.30, 0.25, 0.40, 0.10, 0.10]),
            )
            cursor = head_mouse.CursorController(
                1920, 1080, 1.3, 0.85, mouse, store, 1.0, 1.6, 0.010, 0.008
            )
            prepared = cursor.prepare_profile_commit(profile)
            store.commit(profile)
            cursor.finish_profile_commit(profile, prepared)
            timestamps = [
                1.0 + index / fps for index in range(int(0.5 * fps) + 1)
            ]
            with mock.patch.object(
                head_mouse.time, "monotonic", side_effect=timestamps
            ):
                for _ in timestamps:
                    cursor.move(np.array([0.58, 0.50]))
            return float(cursor.velocity[0])

        velocities = [velocity_after_half_second(fps) for fps in (15, 30, 60)]
        self.assertLess(max(velocities) - min(velocities), max(velocities) * 0.10)

    def test_vision_result_is_published_before_slow_preview_copy(self):
        frames = head_mouse.LatestFrameSlot()
        stop_event = threading.Event()
        copy_started = threading.Event()
        allow_copy = threading.Event()
        expected = make_frame()

        class Analyzer:
            def analyze_pixel_buffer(self, pixel_buffer):
                return expected

        def slow_copy(pixel_buffer):
            copy_started.set()
            allow_copy.wait(timeout=1.0)
            return np.zeros((2, 2, 3), dtype=np.uint8)

        worker = head_mouse.VisionWorker(frames, Analyzer(), stop_event)
        with mock.patch.object(
            head_mouse.objc, "autorelease_pool", side_effect=contextlib.nullcontext
        ), mock.patch.object(head_mouse, "copy_pixel_buffer_bgr", side_effect=slow_copy):
            worker.start()
            frames.put_latest(head_mouse.CapturedFrame(time.monotonic(), object()))
            self.assertTrue(copy_started.wait(timeout=0.5))
            result = worker.get(timeout=0.1)
            self.assertIsNotNone(result)
            self.assertIs(result.gesture_frame, expected)
            self.assertFalse(allow_copy.is_set())
            allow_copy.set()
            worker.close()

    def test_preview_packet_keeps_frame_and_landmarks_timestamp_paired(self):
        frames = head_mouse.LatestFrameSlot()
        stop_event = threading.Event()
        expected = make_frame()
        captured_at = time.monotonic()

        class Analyzer:
            def analyze_pixel_buffer(self, pixel_buffer):
                return expected

        worker = head_mouse.VisionWorker(frames, Analyzer(), stop_event)
        with mock.patch.object(
            head_mouse.objc, "autorelease_pool", side_effect=contextlib.nullcontext
        ), mock.patch.object(
            head_mouse,
            "copy_pixel_buffer_bgr",
            return_value=np.zeros((2, 2, 3), dtype=np.uint8),
        ):
            worker.start()
            frames.put_latest(head_mouse.CapturedFrame(captured_at, object()))
            result = worker.get(timeout=0.5)
            packet = worker.preview_frames.get(timeout=0.5)
            self.assertIsNotNone(result)
            self.assertIsNotNone(packet)
            self.assertEqual(packet.captured_at, result.captured_at)
            self.assertIs(packet.gesture_frame, result.gesture_frame)
            worker.close()

    def test_preview_bbox_requires_fresh_preview_and_control_face(self):
        gate = head_mouse.FaceContinuityGate(max_gap=0.25)
        current = make_frame()
        preview = make_frame(control_point=(0.52, 0.48))
        gate.observe(10.0, 10.0, True)

        self.assertIs(
            head_mouse.control_aligned_preview_frame(
                preview, 10.0, current, gate, 10.10
            ),
            preview,
        )
        self.assertIsNone(
            head_mouse.control_aligned_preview_frame(
                preview, 10.0, None, gate, 10.10
            )
        )
        self.assertIsNone(
            head_mouse.control_aligned_preview_frame(
                preview, 10.0, current, gate, 10.251
            )
        )

        gate.observe(10.30, 10.30, True)
        self.assertIsNone(
            head_mouse.control_aligned_preview_frame(
                preview, 10.0, current, gate, 10.31
            )
        )

    def test_preview_thread_start_failure_can_still_close(self):
        worker = head_mouse.VisionWorker(
            head_mouse.LatestFrameSlot(), object(), threading.Event()
        )
        with mock.patch.object(
            worker._preview_thread, "start", side_effect=RuntimeError("start failed")
        ):
            with self.assertRaises(RuntimeError):
                worker.start()
        worker.close()

    def test_vision_thread_start_failure_closes_started_preview_thread(self):
        worker = head_mouse.VisionWorker(
            head_mouse.LatestFrameSlot(), object(), threading.Event()
        )
        with mock.patch.object(
            worker._thread, "start", side_effect=RuntimeError("start failed")
        ):
            with self.assertRaises(RuntimeError):
                worker.start()
        worker.close(join_timeout=0.5)

    def test_preview_warning_does_not_claim_face_is_missing(self):
        gestures = make_gestures(voice_enabled=False)
        voice = head_mouse.DisabledVoiceDictation()
        source = np.zeros((480, 640, 3), dtype=np.uint8)
        with_warning = head_mouse.render_preview(
            source,
            None,
            gestures,
            voice,
            "",
            False,
            (480, 360),
            preview_warning="Preview stale",
            show_face_status=False,
        )
        without_warning = head_mouse.render_preview(
            source,
            None,
            gestures,
            voice,
            "",
            False,
            (480, 360),
            show_face_status=False,
        )
        status = head_mouse.preview_status_card(
            gestures, False, False, show_face_status=False
        )
        self.assertNotIn("얼굴 없음", status.title)
        self.assertEqual(
            head_mouse.preview_warning_text("Preview stale"), "미리보기 지연"
        )
        self.assertFalse(np.array_equal(with_warning, without_warning))

    def test_pixel_buffer_lock_failure_never_unlocks(self):
        with mock.patch.object(
            head_mouse, "CVPixelBufferLockBaseAddress", return_value=-1
        ), mock.patch.object(
            head_mouse, "CVPixelBufferUnlockBaseAddress"
        ) as unlock:
            with self.assertRaises(RuntimeError):
                head_mouse.copy_pixel_buffer_bgr(object())
        unlock.assert_not_called()

    def test_new_cli_defaults_and_bounds(self):
        args = head_mouse.parse_args([])
        self.assertEqual(args.preview_fps, 15.0)
        self.assertFalse(args.no_adaptive_response)
        self.assertTrue(args.no_tutorial)
        self.assertFalse(
            head_mouse.parse_args(["--tutorial"]).no_tutorial
        )
        self.assertEqual(args.wake_word, "Hey Dongwoo")
        self.assertEqual(args.language, "en-US")
        self.assertAlmostEqual(args.hold_acceleration_time, 1.20)
        self.assertAlmostEqual(args.scroll_speed, 1.30)
        resized = head_mouse.parse_args(["--intent-radius", "180"])
        self.assertAlmostEqual(resized.screen_radius, 180.0)
        explicit_roi = head_mouse.parse_args(
            ["--intent-radius", "180", "--screen-radius", "200"]
        )
        self.assertAlmostEqual(explicit_roi.screen_radius, 200.0)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                head_mouse.parse_args(["--preview-fps", "61"])
            with self.assertRaises(SystemExit):
                head_mouse.parse_args(["--preview-fps", "0.5"])

    def test_second_double_click_rechecks_stop_gate(self):
        stop_event = head_mouse.SafetyStopEvent()
        mouse = make_pyautogui_mouse(stop_event)
        gestures = make_gestures(mouse, voice_enabled=False)
        gestures.pending_second_click_at = 1.0
        gestures.pending_double_click_point = (200, 100)
        with (
            mock.patch.object(mouse, "position", return_value=(200, 100)),
            mock.patch.object(head_mouse.pyautogui, "click") as click,
            mock.patch.object(head_mouse, "CGEventCreateMouseEvent") as create,
            mock.patch.object(
                head_mouse, "CGEventSetIntegerValueField"
            ) as set_field,
            mock.patch.object(head_mouse, "CGEventPost") as post,
        ):
            self.assertTrue(mouse.click())
            stop_event.block_external_actions()
            self.assertFalse(gestures.poll_pending_double_click(1.0, True))
        self.assertEqual(click.call_count, 1)
        create.assert_not_called()
        set_field.assert_not_called()
        post.assert_not_called()

    def test_pointer_drift_cancels_second_click(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse, voice_enabled=False)
        gestures.pending_second_click_at = 1.0
        gestures.pending_double_click_point = (200, 100)
        mouse.position_value = (208, 100)
        self.assertFalse(gestures.poll_pending_double_click(1.0, True))
        self.assertEqual(mouse.clicks, 0)

    def test_overdue_second_click_is_cancelled(self):
        mouse = FakeMouse()
        gestures = make_gestures(mouse, voice_enabled=False)
        gestures.pending_second_click_at = 1.0
        self.assertFalse(gestures.poll_pending_double_click(1.31, True))
        self.assertEqual(mouse.clicks, 0)

    def test_blocked_single_click_does_not_report_success(self):
        class RejectingMouse(FakeMouse):
            def click(self):
                return False

        gestures = make_gestures(RejectingMouse(), voice_enabled=False)
        finish_initial_calibration(gestures)
        closed = make_frame(left_eye=0.10, right_eye=0.10)
        opened = make_frame()
        update = None
        for closed_at, opened_at in (
            (2.00, 2.10), (2.32, 2.42), (2.64, 2.74)
        ):
            gestures.update(closed, closed_at)
            update = gestures.update(opened, opened_at)
        self.assertEqual(update.events, [])


if __name__ == "__main__":
    unittest.main()
