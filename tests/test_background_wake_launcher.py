import plistlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import background_wake_launcher as launcher
from runtime_lock import ExclusiveProcessLock, process_lock_is_held
from tools import manage_background_wake as manager


class FakeProcess:
    def __init__(self, returncode=0):
        self.returncode = returncode
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode

    def communicate(self, timeout=None):
        return "", ""


class WakePhraseTests(unittest.TestCase):
    def test_default_english_wake_phrase_is_case_and_spacing_tolerant(self):
        for value in (
            "Hey Dongwoo",
            "hey dong woo",
            "HEY, DONGWOO!",
            "Hey Dong-woo",
        ):
            with self.subTest(value=value):
                self.assertTrue(
                    launcher.wake_word_matches(value, "Hey Dongwoo")
                )
        for value in ("hey", "dongwoo", "hey dongwoo now", ""):
            with self.subTest(value=value):
                self.assertFalse(
                    launcher.wake_word_matches(value, "Hey Dongwoo")
                )

    def test_wake_phrase_match_is_exact_after_spacing_and_punctuation(self):
        for value in ("동우야", "동우 야", " 동우야! "):
            with self.subTest(value=value):
                self.assertTrue(
                    launcher.wake_word_matches(value, "동우야")
                )
        for value in ("동우", "자동우야", "동우야 지금 실행", ""):
            with self.subTest(value=value):
                self.assertFalse(
                    launcher.wake_word_matches(value, "동우야")
                )

    def test_wake_word_rejects_blank_control_or_overlong_values(self):
        self.assertEqual(
            launcher.validate_wake_word("  동우야  "),
            "동우야",
        )
        for invalid in ("", "\n", "가" * 33):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                launcher.validate_wake_word(invalid)


class RuntimeLockTests(unittest.TestCase):
    def test_only_one_owner_can_hold_the_process_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "service.lock"
            first = ExclusiveProcessLock(path)
            second = ExclusiveProcessLock(path)
            self.assertTrue(first.acquire())
            self.assertTrue(process_lock_is_held(path))
            self.assertFalse(second.acquire())
            first.close()
            self.assertFalse(process_lock_is_held(path))
            self.assertTrue(second.acquire())
            second.close()

    def test_read_only_probe_preserves_the_last_owner_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "service.lock"
            owner = ExclusiveProcessLock(path)
            self.assertTrue(owner.acquire())
            owner.close()
            original = path.read_text(encoding="utf-8")

            self.assertFalse(process_lock_is_held(path))

            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_main_style_retry_outlasts_a_transient_probe_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "service.lock"
            probe = ExclusiveProcessLock(path)
            main = ExclusiveProcessLock(path)
            self.assertTrue(probe.acquire(write_identity=False))
            releaser = threading.Timer(0.04, probe.close)
            releaser.start()
            try:
                self.assertTrue(
                    main.acquire_with_retry(
                        wait_seconds=0.30,
                        retry_interval=0.01,
                    )
                )
            finally:
                releaser.join()
                main.close()


class LauncherCommandTests(unittest.TestCase):
    def test_default_wake_and_language_are_english_first(self):
        self.assertEqual(launcher.DEFAULT_WAKE_WORD, "Hey Dongwoo")
        self.assertEqual(launcher.DEFAULT_LANGUAGE, "en-US")

    def test_background_start_uses_venv_and_immediate_command_listening(self):
        paths = launcher.LauncherPaths.from_project(
            Path("/tmp/head mouse")
        )
        command = launcher.head_mouse_command(paths, "동우야", "ko-KR")

        self.assertEqual(
            command[:3],
            [
                str(paths.project_dir / ".venv" / "bin" / "python"),
                "-u",
                str(paths.project_dir / "head_mouse.py"),
            ],
        )
        self.assertIn("--no-tutorial", command)
        self.assertIn("--listen-on-start", command)
        self.assertEqual(command[-4:], ["--wake-word", "동우야", "--language", "ko-KR"])

    def test_supervisor_launches_once_after_authorize_and_exact_wake(self):
        paths = launcher.LauncherPaths.from_project(
            Path(__file__).resolve().parent.parent
        )
        stop_event = threading.Event()
        helper_outcomes = iter(
            (
                launcher.HelperOutcome(),
                launcher.HelperOutcome(text="동우야"),
                launcher.HelperOutcome(aborted=True),
            )
        )

        def fake_helper(*_args, **_kwargs):
            outcome = next(helper_outcomes)
            if outcome.aborted:
                stop_event.set()
            return outcome

        child = FakeProcess(0)
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                launcher,
                "wake_launcher_lock_path",
                return_value=Path(directory) / "wake.lock",
            ),
            mock.patch.object(
                launcher,
                "head_mouse_lock_path",
                return_value=Path(directory) / "main.lock",
            ),
            mock.patch.object(
                launcher,
                "process_lock_is_held",
                return_value=False,
            ),
            mock.patch.object(
                launcher,
                "run_voice_helper",
                side_effect=fake_helper,
            ),
            mock.patch.object(
                launcher,
                "launch_head_mouse",
                return_value=child,
            ) as launch_head_mouse,
        ):
            result = launcher.run_launcher(
                paths,
                "동우야",
                "ko-KR",
                stop_event,
            )

        self.assertEqual(result, 0)
        launch_head_mouse.assert_called_once_with(paths, "동우야", "ko-KR")

    def test_stopping_supervisor_terminates_only_its_live_child(self):
        child = FakeProcess(None)
        launcher._terminate_head_mouse_child(child)
        self.assertTrue(child.terminated)
        self.assertFalse(child.killed)


class VoiceHelperLifecycleTests(unittest.TestCase):
    def make_session(self, directory, returncode=None):
        paths = launcher.LauncherPaths(
            project_dir=Path(directory),
            python_executable=Path(directory) / "python",
            head_mouse_script=Path(directory) / "head_mouse.py",
            voice_app=Path(directory) / "HeadMouseVoice.app",
            state_dir=Path(directory),
        )
        process = FakeProcess(returncode)
        session = launcher.VoiceHelperSession(
            paths,
            ["--wake-word", "동우야"],
            runner=lambda *_args, **_kwargs: process,
        )
        return session, process

    def test_atomic_output_completes_even_while_open_waiter_is_alive(self):
        with tempfile.TemporaryDirectory() as directory:
            session, process = self.make_session(directory, None)
            session.output_path.write_text(
                '{"text":"동우야","error":null}',
                encoding="utf-8",
            )

            self.assertEqual(session._completion_status(), 0)
            self.assertIsNone(process.poll())
            session.terminate()

    def test_early_open_exit_waits_for_pid_or_result_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            session, _process = self.make_session(directory, 0)

            self.assertIsNone(session._completion_status())
            session.created_at = time.monotonic() - (
                launcher.LAUNCH_GRACE_SECONDS + 0.1
            )
            self.assertEqual(session._completion_status(), 0)
            session.terminate()

    def test_live_helper_pid_wins_over_early_open_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            session, _process = self.make_session(directory, 0)
            session.pid_path.write_text("43210", encoding="utf-8")
            with mock.patch.object(
                session,
                "_pid_is_alive",
                return_value=True,
            ):
                self.assertIsNone(session._completion_status())
            session.helper_pid = None
            session.pid_path.unlink(missing_ok=True)
            session.terminate()

    def test_abort_callback_error_stops_helper_instead_of_orphaning_it(self):
        with tempfile.TemporaryDirectory() as directory:
            session, _process = self.make_session(directory, None)
            with mock.patch.object(session, "terminate") as terminate:
                outcome = session.wait(
                    threading.Event(),
                    abort_if=lambda: (_ for _ in ()).throw(
                        OSError("lock unavailable")
                    ),
                    timeout=1.0,
                )

            self.assertIn("상태 확인 실패", outcome.error or "")
            terminate.assert_called_once_with()


class LaunchAgentPayloadTests(unittest.TestCase):
    def test_payload_uses_absolute_paths_and_aqua_user_session(self):
        project = Path("/Applications/Head Mouse")
        home = Path("/Users/tester")
        payload = manager.build_launch_agent_payload(project, home)

        self.assertEqual(payload["Label"], manager.LABEL)
        self.assertEqual(payload["LimitLoadToSessionType"], "Aqua")
        self.assertTrue(payload["RunAtLoad"])
        self.assertEqual(payload["KeepAlive"], {"SuccessfulExit": False})
        self.assertEqual(payload["Umask"], 0o077)
        self.assertEqual(
            payload["ProgramArguments"][0],
            "/Applications/Head Mouse/.venv/bin/python",
        )
        self.assertNotIn("~", " ".join(payload["ProgramArguments"]))
        self.assertEqual(payload["StandardOutPath"], "/dev/null")
        self.assertIn(
            "/Users/tester/Library/Logs/HeadMouse/wake-launcher.log",
            payload["ProgramArguments"],
        )
        self.assertEqual(
            payload["ProgramArguments"][-6:-2],
            ["--wake-word", "Hey Dongwoo", "--language", "en-US"],
        )

    def test_plist_writer_is_atomic_and_parseable(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "LaunchAgents" / "agent.plist"
            payload = manager.build_launch_agent_payload(
                Path("/tmp/project"),
                Path("/Users/tester"),
            )
            manager.write_launch_agent(destination, payload)

            with destination.open("rb") as handle:
                loaded = plistlib.load(handle)
            self.assertEqual(loaded, payload)
            self.assertEqual(destination.stat().st_mode & 0o777, 0o600)

    def test_service_target_is_scoped_to_current_gui_user(self):
        self.assertEqual(
            manager.service_target(501),
            f"gui/501/{manager.LABEL}",
        )
        self.assertEqual(manager.service_domain(501), "gui/501")

    def test_status_parser_uses_top_level_state_not_nested_coalitions(self):
        output = """
gui/501/example = {
\tstate = running
\tresource coalition = {
\t\tstate = active
\t}
}
"""
        self.assertEqual(manager.launchctl_state(output), "running")

    def test_install_settings_are_validated_before_launchd_changes(self):
        self.assertEqual(
            manager.validate_wake_settings("  동우야  ", "ko-KR"),
            ("동우야", "ko-KR"),
        )
        for wake_word, language in (
            ("", "ko-KR"),
            ("\n", "ko-KR"),
            ("가" * 33, "ko-KR"),
            ("--output", "ko-KR"),
            ("동우야", "not a locale"),
        ):
            with self.subTest(
                wake_word=wake_word,
                language=language,
            ), self.assertRaises(ValueError):
                manager.validate_wake_settings(wake_word, language)

    def test_bootout_ignores_only_missing_service(self):
        missing = mock.Mock(
            returncode=3,
            stdout="",
            stderr="Boot-out failed: 3: No such process",
        )
        denied = mock.Mock(
            returncode=1,
            stdout="",
            stderr="Operation not permitted",
        )
        with mock.patch.object(manager, "run_launchctl", return_value=missing):
            self.assertFalse(manager.bootout_existing())
        with (
            mock.patch.object(manager, "run_launchctl", return_value=denied),
            self.assertRaises(RuntimeError),
        ):
            manager.bootout_existing()

    def test_restart_reloads_existing_launch_agent(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            destination = manager.launch_agent_path(home)
            destination.parent.mkdir(parents=True)
            destination.write_text("<plist/>", encoding="utf-8")
            success = mock.Mock(returncode=0, stdout="", stderr="")
            with (
                mock.patch.object(manager, "service_is_loaded", return_value=True),
                mock.patch.object(manager, "bootout_existing") as bootout,
                mock.patch.object(
                    manager,
                    "bootstrap_service",
                    return_value=success,
                ) as bootstrap,
                mock.patch.object(
                    manager,
                    "run_launchctl",
                    return_value=success,
                ) as launchctl,
                mock.patch.object(manager, "wait_until_running", return_value=True),
            ):
                self.assertEqual(manager.restart(home), 0)

        bootout.assert_called_once_with()
        bootstrap.assert_called_once_with(destination)
        launchctl.assert_called_once_with(
            ["kickstart", manager.service_target()]
        )


if __name__ == "__main__":
    unittest.main()
