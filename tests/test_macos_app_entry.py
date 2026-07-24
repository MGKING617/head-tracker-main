import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import head_mouse
import macos_app_entry as app


class MacOSAppEntryTests(unittest.TestCase):
    def test_importing_entry_point_does_not_import_native_runtime(self):
        project_root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "assert 'head_mouse' not in sys.modules; "
                    "import macos_app_entry; "
                    "assert 'head_mouse' not in sys.modules"
                ),
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )

        self.assertEqual(
            completed.returncode,
            0,
            completed.stdout + completed.stderr,
        )

    def test_main_redirects_output_before_loading_native_runtime(self):
        events = []
        runtime = mock.Mock()
        runtime.main.return_value = 0
        with (
            mock.patch.object(
                app,
                "_redirect_gui_output",
                side_effect=lambda: events.append("redirect"),
            ),
            mock.patch.object(
                app,
                "_load_head_mouse",
                side_effect=lambda: (
                    events.append("load"),
                    runtime,
                )[1],
            ),
            mock.patch.object(
                app,
                "prepare_packaged_runtime",
                side_effect=lambda argv: (
                    events.append("prepare"),
                    argv,
                )[1],
            ),
        ):
            exit_code = app.main(["--no-voice"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(events, ["redirect", "load", "prepare"])
        runtime.main.assert_called_once_with(["--no-voice"])

    def test_local_model_prefers_requested_then_strongest_installed(self):
        installed = (
            "qwen3-vl:4b",
            "qwen3.6:latest",
            "qwen3-vl:8b-instruct",
        )
        self.assertEqual(
            app._select_local_model(installed, "qwen3-vl:4b"),
            "qwen3-vl:4b",
        )
        self.assertEqual(
            app._select_local_model(installed, "missing:model"),
            "qwen3.6:latest",
        )
        self.assertIsNone(app._select_local_model((), "qwen3.6:latest"))

    def test_assistant_fallback_does_not_override_explicit_mode(self):
        self.assertEqual(
            app._with_assistant_mode([], "--ax-intent-only"),
            ["--ax-intent-only"],
        )
        self.assertEqual(
            app._with_assistant_mode(
                ["--no-screen-assistant"],
                "--ax-intent-only",
            ),
            ["--no-screen-assistant"],
        )

    def test_packaged_runtime_falls_back_to_ax_without_ollama(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = app.Path(temporary)
            with (
                mock.patch.object(app, "APP_SUPPORT_DIR", root / "state"),
                mock.patch.object(
                    head_mouse,
                    "runtime_resource_directory",
                    return_value=root / "resources",
                ),
                mock.patch.object(app, "head_mouse", head_mouse),
                mock.patch.object(
                    app,
                    "_installed_ollama_models",
                    return_value=(),
                ),
                mock.patch.dict(
                    os.environ,
                    {"AGENT_BACKEND": "local"},
                    clear=True,
                ),
            ):
                prepared = app.prepare_packaged_runtime([])
                selected_backend = os.environ["AGENT_BACKEND"]

        self.assertEqual(selected_backend, "disabled")
        self.assertIn("--ax-intent-only", prepared)

    def test_packaged_runtime_uses_strongest_available_local_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = app.Path(temporary)
            with (
                mock.patch.object(app, "APP_SUPPORT_DIR", root / "state"),
                mock.patch.object(
                    head_mouse,
                    "runtime_resource_directory",
                    return_value=root / "resources",
                ),
                mock.patch.object(app, "head_mouse", head_mouse),
                mock.patch.object(
                    app,
                    "_installed_ollama_models",
                    return_value=(
                        "qwen3-vl:4b",
                        "qwen3.6:latest",
                    ),
                ),
                mock.patch.dict(
                    os.environ,
                    {
                        "AGENT_BACKEND": "local",
                        "LOCAL_AGENT_MODEL": "missing:model",
                    },
                    clear=True,
                ),
            ):
                prepared = app.prepare_packaged_runtime([])
                selected_backend = os.environ["AGENT_BACKEND"]
                selected_model = os.environ["LOCAL_AGENT_MODEL"]

        self.assertEqual(selected_backend, "local")
        self.assertEqual(selected_model, "qwen3.6:latest")
        self.assertEqual(
            prepared,
            ["--screen-model", "qwen3.6:latest"],
        )

    def test_redirect_gui_output_returns_false_when_log_dir_fails(self):
        directory = mock.Mock()
        directory.mkdir.side_effect = OSError("read-only")
        with (
            mock.patch.object(app, "APP_LOG_DIR", directory),
            mock.patch.object(app.os, "open") as open_log,
        ):
            redirected = app._redirect_gui_output()

        self.assertFalse(redirected)
        open_log.assert_not_called()

    def test_redirect_gui_output_returns_false_when_log_open_fails(self):
        directory = mock.Mock()
        with (
            mock.patch.object(app, "APP_LOG_DIR", directory),
            mock.patch.object(app.os, "chmod"),
            mock.patch.object(
                app.os,
                "open",
                side_effect=OSError("permission denied"),
            ),
        ):
            redirected = app._redirect_gui_output()

        self.assertFalse(redirected)
        directory.mkdir.assert_called_once_with(
            mode=0o700,
            parents=True,
            exist_ok=True,
        )

    def test_redirect_gui_output_closes_log_when_duplication_fails(self):
        directory = mock.Mock()
        with (
            mock.patch.object(app, "APP_LOG_DIR", directory),
            mock.patch.object(app.os, "chmod"),
            mock.patch.object(app.os, "open", return_value=9),
            mock.patch.object(
                app.os,
                "dup2",
                side_effect=OSError("bad descriptor"),
            ),
            mock.patch.object(app.os, "close") as close_descriptor,
        ):
            redirected = app._redirect_gui_output()

        self.assertFalse(redirected)
        close_descriptor.assert_called_once_with(9)

    def test_redirect_gui_output_ignores_chmod_failure(self):
        directory = mock.Mock()
        stdout_stream = mock.Mock()
        stderr_stream = mock.Mock()
        with (
            mock.patch.object(app, "APP_LOG_DIR", directory),
            mock.patch.object(
                app.os,
                "chmod",
                side_effect=OSError("unsupported"),
            ),
            mock.patch.object(app.os, "open", return_value=9),
            mock.patch.object(app.os, "dup2") as duplicate_to_standard,
            mock.patch.object(app.os, "dup", side_effect=(10, 11)),
            mock.patch.object(
                app.os,
                "fdopen",
                side_effect=(stdout_stream, stderr_stream),
            ),
            mock.patch.object(app.os, "close") as close_descriptor,
            mock.patch.object(app.sys, "stdout"),
            mock.patch.object(app.sys, "stderr"),
        ):
            redirected = app._redirect_gui_output()

        self.assertTrue(redirected)
        self.assertEqual(
            duplicate_to_standard.call_args_list,
            [mock.call(9, 1), mock.call(9, 2)],
        )
        close_descriptor.assert_called_once_with(9)


if __name__ == "__main__":
    unittest.main()
