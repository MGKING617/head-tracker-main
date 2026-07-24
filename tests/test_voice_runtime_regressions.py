import contextlib
import io
import json
import signal
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import head_mouse


class LaunchServicesVoiceProcessRegressionTests(unittest.TestCase):
    def _paths(self, directory: str) -> tuple[Path, Path]:
        root = Path(directory)
        return root / "helper.pid", root / "result.json"

    def test_output_ready_completes_even_while_open_waiter_is_running(self):
        launcher = mock.Mock()
        launcher.poll.return_value = None

        with tempfile.TemporaryDirectory() as directory:
            pid_path, output_path = self._paths(directory)
            process = head_mouse.LaunchServicesVoiceProcess(
                launcher, pid_path, output_path
            )
            output_path.write_text(
                json.dumps({"text": "터미널 열어줘", "error": None}),
                encoding="utf-8",
            )

            self.assertEqual(process.poll(), 0)

    def test_early_open_exit_stays_pending_during_two_second_grace(self):
        launcher = mock.Mock()
        launcher.poll.return_value = 0
        clock = [100.0]

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            head_mouse.time, "monotonic", side_effect=lambda: clock[0]
        ):
            pid_path, output_path = self._paths(directory)
            process = head_mouse.LaunchServicesVoiceProcess(
                launcher, pid_path, output_path
            )

            self.assertIsNone(process.poll())
            clock[0] = 101.99
            self.assertIsNone(process.poll())
            clock[0] = 102.01
            self.assertEqual(process.poll(), 0)

    def test_live_helper_pid_keeps_process_pending_after_open_exits(self):
        launcher = mock.Mock()
        launcher.poll.return_value = 0
        clock = [100.0]

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            head_mouse.time, "monotonic", side_effect=lambda: clock[0]
        ), mock.patch.object(head_mouse.os, "kill", return_value=None) as kill:
            pid_path, output_path = self._paths(directory)
            pid_path.write_text("4242", encoding="utf-8")
            process = head_mouse.LaunchServicesVoiceProcess(
                launcher, pid_path, output_path
            )

            self.assertIsNone(process.poll())
            clock[0] = 103.0
            self.assertIsNone(process.poll())

        kill.assert_called_with(4242, 0)

    def test_terminate_waits_for_delayed_helper_pid_instead_of_orphaning_it(self):
        launcher = mock.Mock()
        launcher.returncode = None

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            head_mouse.os, "kill", return_value=None
        ) as kill:
            pid_path, output_path = self._paths(directory)
            process = head_mouse.LaunchServicesVoiceProcess(
                launcher, pid_path, output_path
            )
            process.CANCEL_PID_HANDSHAKE_SECONDS = 0.5
            writer = threading.Timer(
                0.05,
                lambda: pid_path.write_text("4242", encoding="utf-8"),
            )
            writer.start()
            try:
                process.terminate()
            finally:
                writer.join(timeout=1.0)

        kill.assert_called_once_with(4242, signal.SIGTERM)
        launcher.terminate.assert_not_called()


class VoiceResultRegressionTests(unittest.TestCase):
    @staticmethod
    def _finished_process(returncode: int = 0):
        process = mock.Mock()
        process.returncode = returncode
        process.communicate.return_value = (None, "")
        return process

    def test_read_result_returns_success_json(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "result.json"
            output_path.write_text(
                json.dumps({"text": "터미널 열어줘", "error": None}),
                encoding="utf-8",
            )

            text, error = head_mouse.VoiceDictation._read_result(
                self._finished_process(), output_path
            )

            self.assertEqual(text, "터미널 열어줘")
            self.assertIsNone(error)
            self.assertFalse(output_path.exists())

    def test_read_result_returns_helper_error_json(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "result.json"
            output_path.write_text(
                json.dumps({"text": "", "error": "음성 미인식"}),
                encoding="utf-8",
            )

            text, error = head_mouse.VoiceDictation._read_result(
                self._finished_process(6), output_path
            )

            self.assertEqual(text, "")
            self.assertEqual(error, "음성 미인식")
            self.assertFalse(output_path.exists())

    def test_read_result_reports_missing_result_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "missing.json"

            text, error = head_mouse.VoiceDictation._read_result(
                self._finished_process(), output_path
            )

            self.assertEqual(text, "")
            self.assertIsNotNone(error)
            self.assertIn("결과", error)

    def test_poll_announces_microphone_ready_once(self):
        process = mock.Mock()
        process.microphone_ready = True
        process.poll.return_value = None
        voice = head_mouse.VoiceDictation.__new__(head_mouse.VoiceDictation)
        voice.listening = True
        voice.process = process
        voice.output_path = mock.Mock()
        voice.started_at = 10.0
        voice.ready_announced = False

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertIsNone(voice.poll(10.1))
            self.assertIsNone(voice.poll(10.2))

        self.assertEqual(output.getvalue(), "[음성 입력] 듣는 중\n")
        self.assertTrue(voice.ready_announced)


class VoiceUserLogRegressionTests(unittest.TestCase):
    def tearDown(self):
        head_mouse.configure_debug_output(False)

    def test_transcript_is_printed_with_debug_disabled_or_enabled(self):
        for debug_enabled in (False, True):
            with self.subTest(debug_enabled=debug_enabled):
                head_mouse.configure_debug_output(debug_enabled)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    head_mouse.print_voice_transcript("터미널 열어줘")
                self.assertEqual(output.getvalue(), "[음성 인식] 터미널 열어줘\n")

    def test_transcript_control_characters_are_collapsed_to_spaces(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            head_mouse.print_voice_transcript(
                "\x00터미널\t열어줘\n다음\r\x07"
            )

        self.assertEqual(
            output.getvalue(),
            "[음성 인식] 터미널 열어줘 다음\n",
        )


class VoiceTrackingLossPolicyRegressionTests(unittest.TestCase):
    def test_recovering_does_not_cancel_but_paused_or_manual_pause_does(self):
        cases = (
            (head_mouse.GestureController.ACTIVE, False, False),
            (head_mouse.GestureController.RECOVERING, False, False),
            (head_mouse.GestureController.PAUSED, False, True),
            (head_mouse.GestureController.ACTIVE, True, True),
            (head_mouse.GestureController.MANUAL_PAUSED, True, True),
        )

        for control_state, manual_paused, expected in cases:
            with self.subTest(
                control_state=control_state,
                manual_paused=manual_paused,
            ):
                gestures = SimpleNamespace(
                    control_state=control_state,
                    manual_paused=manual_paused,
                    RECOVERING=head_mouse.GestureController.RECOVERING,
                    PAUSED=head_mouse.GestureController.PAUSED,
                )
                self.assertEqual(
                    head_mouse.voice_tracking_loss_requires_cancel(gestures),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
