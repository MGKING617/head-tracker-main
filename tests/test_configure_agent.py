from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from tools import configure_agent as config


class ConfigureAgentTests(unittest.TestCase):
    def test_local_profile_is_atomic_and_preserves_openai_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(
                "OPENAI_API_KEY=private-test-key\n"
                "AGENT_BACKEND=openai\n",
                encoding="utf-8",
            )
            args = SimpleNamespace(
                model="qwen3.6:latest",
                num_ctx=8192,
                num_predict=640,
                request_timeout=90,
                max_seconds=240,
                max_steps=16,
            )
            with mock.patch.object(config, "ENV_PATH", path):
                config.configure_local(args)
            values = config._values(config._read_lines(path))
            mode = path.stat().st_mode & 0o777

        self.assertEqual(values["AGENT_BACKEND"], "local")
        self.assertEqual(values["LOCAL_AGENT_MODEL"], "qwen3.6:latest")
        self.assertEqual(values["LOCAL_AGENT_NUM_CTX"], "8192")
        self.assertEqual(values["OPENAI_API_KEY"], "private-test-key")
        self.assertEqual(mode, 0o600)

    def test_openai_mode_uses_hidden_prompt_and_status_redacts_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            args = SimpleNamespace(
                model="gpt-5.6",
                reasoning_effort="high",
                request_timeout=90,
                max_seconds=240,
                max_steps=25,
            )
            output = io.StringIO()
            with (
                mock.patch.object(config, "ENV_PATH", path),
                mock.patch.object(config.os, "isatty", return_value=True),
                mock.patch.object(
                    config.getpass,
                    "getpass",
                    return_value="private-test-key",
                ),
            ):
                config.configure_openai(args)
                with redirect_stdout(output):
                    config.show_status()

            values = config._values(config._read_lines(path))

        self.assertEqual(values["AGENT_BACKEND"], "openai")
        self.assertEqual(values["OPENAI_REASONING_EFFORT"], "high")
        self.assertNotIn("private-test-key", output.getvalue())
        self.assertIn("OPENAI_API_KEY: 설정됨", output.getvalue())

    def test_update_rejects_symlink_env(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "real.env"
            target.write_text("AGENT_BACKEND=local\n", encoding="utf-8")
            link = root / ".env"
            link.symlink_to(target)
            with self.assertRaises(ValueError):
                config.update_environment(
                    link,
                    {"AGENT_BACKEND": "openai"},
                )


if __name__ == "__main__":
    unittest.main()
