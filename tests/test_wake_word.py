import threading
import unittest
from pathlib import Path
from unittest import mock

import head_mouse


class FakeProcess:
    def __init__(self, returncode=None, microphone_ready=True):
        self.returncode = returncode
        self.microphone_ready = microphone_ready

    def poll(self):
        return self.returncode


def make_voice() -> head_mouse.VoiceDictation:
    voice = head_mouse.VoiceDictation.__new__(head_mouse.VoiceDictation)
    voice.locale_identifier = "en-US"
    voice.available = True
    voice.listening = False
    voice.process = None
    voice.output_path = None
    voice.started_at = None
    voice.ready_announced = False
    voice.cleanup_thread = None
    voice.cleanup_failed = False
    voice.cleanup_process = None
    voice.cleanup_output_path = None
    voice.cleanup_lock = threading.Lock()
    voice.authorization_process = FakeProcess(0)
    voice.authorization_output_path = Path("/tmp/authorization.json")
    voice.authorization_checked = True
    voice.authorization_error = None
    voice.wake_word = "Hey Dongwoo"
    voice.wake_process = None
    voice.wake_output_path = None
    voice.wake_started_at = None
    voice.wake_retry_at = 0.0
    voice.wake_error = None
    return voice


class WakePhraseTests(unittest.TestCase):
    def test_default_english_wake_phrase_accepts_natural_variants_only(self):
        for value in (
            "Hey Dongwoo",
            "hey dong woo",
            "  HEY, DONGWOO!  ",
            "Hey Dong-woo",
        ):
            with self.subTest(value=value):
                self.assertTrue(
                    head_mouse.wake_word_matches(value, "Hey Dongwoo")
                )
        for value in (
            "hey",
            "dongwoo",
            "hey dong",
            "hey dongwoo start",
            "",
        ):
            with self.subTest(value=value):
                self.assertFalse(
                    head_mouse.wake_word_matches(value, "Hey Dongwoo")
                )

    def test_exact_spacing_and_punctuation_match_without_fuzzy_substrings(self):
        for value in ("동우야", "동우 야", "  동우야!  "):
            with self.subTest(value=value):
                self.assertTrue(
                    head_mouse.wake_word_matches(value, "동우야")
                )
        for value in ("동우", "자동우야", "동우야말로", ""):
            with self.subTest(value=value):
                self.assertFalse(
                    head_mouse.wake_word_matches(value, "동우야")
                )

    def test_configured_wake_word_is_short_printable_text(self):
        voice = make_voice()
        voice.configure_wake_word("  헤드 마우스  ")
        self.assertEqual(voice.wake_word, "헤드 마우스")
        for invalid in ("", "\n", "가" * 33):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                voice.configure_wake_word(invalid)


class StartupVoiceGateTests(unittest.TestCase):
    def test_waits_for_calibration_then_attempts_once(self):
        gate = head_mouse.StartupVoiceGate(pending=True)

        self.assertFalse(
            gate.should_attempt(
                1.0,
                voice_available=True,
                gestures_armed=False,
                voice_listening=False,
            )
        )
        self.assertTrue(
            gate.should_attempt(
                2.0,
                voice_available=True,
                gestures_armed=True,
                voice_listening=False,
            )
        )
        gate.complete()
        self.assertFalse(
            gate.should_attempt(
                3.0,
                voice_available=True,
                gestures_armed=True,
                voice_listening=False,
            )
        )

    def test_failed_start_retries_after_half_second(self):
        gate = head_mouse.StartupVoiceGate(pending=True)

        self.assertTrue(
            gate.should_attempt(
                5.0,
                voice_available=True,
                gestures_armed=True,
                voice_listening=False,
            )
        )
        self.assertFalse(
            gate.should_attempt(
                5.49,
                voice_available=True,
                gestures_armed=True,
                voice_listening=False,
            )
        )
        self.assertTrue(
            gate.should_attempt(
                5.50,
                voice_available=True,
                gestures_armed=True,
                voice_listening=False,
            )
        )

    def test_unavailable_voice_cancels_pending_start(self):
        gate = head_mouse.StartupVoiceGate(pending=True)

        self.assertFalse(
            gate.should_attempt(
                1.0,
                voice_available=False,
                gestures_armed=True,
                voice_listening=False,
            )
        )
        self.assertFalse(gate.pending)


class WakeWordLifecycleTests(unittest.TestCase):
    def test_wake_monitor_does_not_enter_command_listening(self):
        voice = make_voice()
        wake_process = FakeProcess(None)
        with (
            mock.patch.object(voice, "permission_message", return_value=None),
            mock.patch.object(
                voice,
                "_launch",
                return_value=(wake_process, Path("/tmp/wake.json")),
            ) as launch,
        ):
            started, _ = voice.arm_wake_word(10.0)

        self.assertTrue(started)
        self.assertTrue(voice.wake_monitoring)
        self.assertTrue(voice.wake_ready)
        self.assertFalse(voice.listening)
        self.assertIn("--wake-word", launch.call_args.args[0])
        self.assertIn("Hey Dongwoo", launch.call_args.args[0])
        self.assertIn("en-US", launch.call_args.args[0])

    def test_detected_wake_is_emitted_once_and_clears_monitor_process(self):
        voice = make_voice()
        voice.wake_process = FakeProcess(0)
        voice.wake_output_path = Path("/tmp/wake.json")
        voice.wake_started_at = 4.0
        with mock.patch.object(
            voice, "_read_result", return_value=("Hey Dongwoo", None)
        ) as read_result:
            first = voice.poll_wake_word(5.0)
            second = voice.poll_wake_word(5.1)

        self.assertEqual(first, head_mouse.WakeWordEvent(True))
        self.assertIsNone(second)
        self.assertFalse(voice.wake_monitoring)
        read_result.assert_called_once()

    def test_unrelated_speech_rearms_with_backoff_and_is_not_a_command(self):
        voice = make_voice()
        voice.wake_process = FakeProcess(0)
        voice.wake_output_path = Path("/tmp/wake.json")
        voice.wake_started_at = 4.0
        with mock.patch.object(
            voice, "_read_result", return_value=("", None)
        ):
            event = voice.poll_wake_word(5.0)

        self.assertEqual(event, head_mouse.WakeWordEvent(False))
        self.assertEqual(voice.wake_retry_at, 5.25)
        self.assertFalse(voice.listening)

    def test_command_listener_cannot_overlap_wake_listener(self):
        voice = make_voice()
        voice.wake_process = FakeProcess(None)
        voice.wake_output_path = Path("/tmp/wake.json")

        started, message = voice.start()

        self.assertFalse(started)
        self.assertIn("호출어", message)
        self.assertFalse(voice.listening)

    def test_confirmation_listener_uses_fast_helper_mode(self):
        voice = make_voice()
        process = FakeProcess(None, microphone_ready=True)
        with (
            mock.patch.object(voice, "permission_message", return_value=None),
            mock.patch.object(
                voice,
                "_launch",
                return_value=(process, Path("/tmp/confirmation.json")),
            ) as launch,
        ):
            started, _ = voice.start("confirmation")

        self.assertTrue(started)
        self.assertTrue(voice.command_ready)
        self.assertIn("--confirmation", launch.call_args.args[0])

    def test_launch_failure_uses_backoff_without_raising(self):
        voice = make_voice()
        with (
            mock.patch.object(voice, "permission_message", return_value=None),
            mock.patch.object(
                voice,
                "_launch",
                side_effect=head_mouse.VoiceUnavailableError(
                    "LaunchServices 일시 오류"
                ),
            ),
        ):
            started, message = voice.arm_wake_word(10.0)

        self.assertFalse(started)
        self.assertEqual(message, "LaunchServices 일시 오류")
        self.assertEqual(voice.wake_error, message)
        self.assertEqual(voice.wake_retry_at, 12.0)
        self.assertFalse(voice.wake_monitoring)

    def test_safety_cancel_stops_wake_monitor_even_when_not_dictating(self):
        voice = mock.Mock(
            listening=False,
            wake_monitoring=True,
        )
        voice.suspend_wake_word.return_value = True

        self.assertTrue(head_mouse.cancel_voice_for_safety(voice))
        voice.suspend_wake_word.assert_called_once_with()
        voice.cancel_listening.assert_not_called()


class WakeMonitorAdmissionTests(unittest.TestCase):
    def _allowed(self, **overrides):
        values = {
            "voice_available": True,
            "voice_listening": False,
            "text_command_pending": False,
            "tutorial_visible": False,
            "manual_paused": False,
            "external_actions_blocked": False,
            "gestures_armed": True,
            "interaction_pending": False,
            "screen_assistant_busy": False,
        }
        values.update(overrides)
        return head_mouse.wake_monitor_is_allowed(**values)

    def test_active_idle_state_allows_wake_monitor(self):
        self.assertTrue(self._allowed())

    def test_screen_analysis_blocks_rearm_race(self):
        self.assertFalse(self._allowed(screen_assistant_busy=True))

    def test_pending_prompt_can_listen_while_pointer_is_not_armed(self):
        self.assertTrue(
            self._allowed(
                gestures_armed=False,
                interaction_pending=True,
            )
        )

    def test_modal_and_pause_states_block_wake_monitor(self):
        for override in (
            {"voice_listening": True},
            {"text_command_pending": True},
            {"tutorial_visible": True},
            {"manual_paused": True},
            {"external_actions_blocked": True},
        ):
            with self.subTest(override=override):
                self.assertFalse(self._allowed(**override))


if __name__ == "__main__":
    unittest.main()
