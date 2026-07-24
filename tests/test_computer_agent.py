"""Contract and regression tests for the general computer-use agent.

These tests deliberately use only fake Responses API and computer adapters.
They must never capture or control the developer's real desktop.
"""

from __future__ import annotations

import base64
from collections import deque
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np

import computer_agent as agent


PNG_DATA_URL = "data:image/png;base64,iVBORw0KGgo="


def make_frame(digest: str = "screen-1") -> dict:
    return {
        "png_data_url": PNG_DATA_URL,
        "sha256": digest,
        "metadata": {
            "image_pixel_width": 1280,
            "image_pixel_height": 720,
            "captured_display_id": 1,
        },
    }


def make_visual_frame(image: np.ndarray, digest: str) -> dict:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise AssertionError("test PNG encode failed")
    height, width = image.shape[:2]
    return {
        "png_data_url": (
            "data:image/png;base64,"
            + base64.b64encode(encoded.tobytes()).decode("ascii")
        ),
        "sha256": digest,
        "metadata": {
            "image_pixel_width": width,
            "image_pixel_height": height,
            "captured_display_id": 1,
        },
    }


def make_config(log_path: Path, **overrides) -> agent.AgentConfig:
    values = {
        "enabled": True,
        "backend": "openai",
        "api_key": "test-key",
        "model": "test-computer-model",
        "max_steps": 12,
        "max_seconds": 10.0,
        "capture_max_width": 1600,
        "capture_max_height": 1000,
        "confirmation_timeout": 1.0,
        "request_timeout": 5.0,
        "log_level": "ERROR",
        "log_path": log_path,
        "dry_run": False,
        "coordinate_diagnostic": False,
    }
    values.update(overrides)
    return agent.AgentConfig(**values)


def make_task(transcript: str = "버튼 눌러줘", task_id: str = "task-test"):
    now = time.monotonic()
    return agent.AgentTask(
        task_id=task_id,
        transcript=transcript,
        source="text",
        created_at=now,
        deadline=now + 5.0,
    )


def wait_until(predicate, timeout: float = 2.0, message: str = "condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {message}")


class FakeComputer:
    """Minimal injected computer contract used by the production backend."""

    def __init__(self, frames=None, order=None):
        self.frames = deque(frames or [make_frame()])
        self.last_frame = self.frames[-1]
        self.order = order if order is not None else []
        self.actions = []
        self.release_count = 0

    def capture(self):
        self.order.append(("capture", None))
        if self.frames:
            self.last_frame = self.frames.popleft()
        return self.last_frame

    def execute_action(self, action, *, cancel_event, checkpoint):
        checkpoint()
        action_type = (
            action.get("type")
            if isinstance(action, dict)
            else getattr(action, "type", None)
        )
        self.order.append(("action", action_type))
        self.actions.append(action)
        return {"success": True}

    def release_all(self):
        self.order.append(("release", None))
        self.release_count += 1


class FakeResponses:
    def __init__(self, scripted, order=None):
        self.scripted = deque(scripted)
        self.calls = []
        self.order = order if order is not None else []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        self.order.append(("api", len(self.calls)))
        if not self.scripted:
            raise AssertionError("unexpected Responses API request")
        value = self.scripted.popleft()
        if isinstance(value, BaseException):
            raise value
        return value


class FakeClient:
    def __init__(self, scripted, order=None):
        self.responses = FakeResponses(scripted, order=order)


class BlockingResponses:
    def __init__(self):
        self.started = threading.Event()
        self.allow_return = threading.Event()

    def create(self, **kwargs):
        self.started.set()
        if not self.allow_return.wait(2.0):
            raise RuntimeError("blocking request test timed out")
        return {
            "id": "late-response",
            "status": "completed",
            "output": [],
            "output_text": "늦은 응답",
        }


class ImmediateBackend:
    def __init__(self, message="완료"):
        self.message = message
        self.started = []
        self.contexts = []
        self.release_count = 0

    def run(
        self,
        task,
        confirmation,
        *,
        state_callback,
        event_callback,
    ):
        self.started.append(task.transcript)
        self.contexts.append(dict(task.admission_context))
        return agent.AgentRunResult("completed", self.message, "done", 1)

    def release_inputs(self):
        self.release_count += 1


class NonCompletedBackend(ImmediateBackend):
    def __init__(self, status="blocked", message="대상 없음"):
        super().__init__(message)
        self.status = status

    def run(
        self,
        task,
        confirmation,
        *,
        state_callback,
        event_callback,
    ):
        self.started.append(task.transcript)
        return agent.AgentRunResult(self.status, self.message, None, 1)


class ClarifyThenCompleteBackend(ImmediateBackend):
    def __init__(self):
        super().__init__()
        self.continuations = []

    def run(
        self,
        task,
        confirmation,
        *,
        state_callback,
        event_callback,
    ):
        self.started.append(task.transcript)
        self.contexts.append(dict(task.admission_context))
        self.continuations.append(tuple(task.continuation_actions))
        if len(self.started) == 1:
            return agent.AgentRunResult(
                "clarify",
                "어느 폴더인가요?",
                None,
                1,
                ("click",),
            )
        return agent.AgentRunResult("completed", "완료", None, 2)


class BlockingBackend:
    def __init__(self):
        self.started = threading.Event()
        self.release_count = 0

    def run(
        self,
        task,
        confirmation,
        *,
        state_callback,
        event_callback,
    ):
        self.started.set()
        while True:
            task.checkpoint()
            time.sleep(0.005)

    def release_inputs(self):
        self.release_count += 1


class BlockingCleanupBackend:
    def __init__(self):
        self.cleanup_started = threading.Event()
        self.allow_cleanup = threading.Event()
        self.cleanup_finished = threading.Event()
        self.release_count = 0

    def run(
        self,
        task,
        confirmation,
        *,
        state_callback,
        event_callback,
    ):
        return agent.AgentRunResult("completed", "완료", "done", 1)

    def release_inputs(self):
        self.release_count += 1
        self.cleanup_started.set()
        if not self.allow_cleanup.wait(1.0):
            raise RuntimeError("cleanup test timed out")
        self.cleanup_finished.set()


class CleanupFailureBackend(ImmediateBackend):
    def __init__(self, failure):
        super().__init__()
        self.failure = failure

    def release_inputs(self):
        self.release_count += 1
        if isinstance(self.failure, BaseException):
            raise self.failure
        return self.failure


class AgentConfigTests(unittest.TestCase):
    def test_missing_backend_enables_private_local_agent(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = agent.AgentConfig.from_env(
                {"OPENAI_API_KEY": "must-not-enable-agent"},
                project_dir=temporary,
            )
        self.assertTrue(config.enabled)
        self.assertEqual(config.backend, "local")
        self.assertEqual(config.model, "qwen3-vl:4b")
        self.assertEqual(config.api_key, "")

    def test_openai_backend_requires_key_and_preserves_selected_provider(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = agent.AgentConfig.from_env(
                {
                    "AGENT_BACKEND": "openai",
                    "OPENAI_API_KEY": "secret",
                    "OPENAI_MODEL": "computer-model",
                },
                project_dir=temporary,
            )
            self.assertTrue(config.enabled)
            self.assertEqual(config.backend, "openai")
            self.assertEqual(config.model, "computer-model")
            with self.assertRaises(agent.AgentConfigurationError):
                agent.AgentConfig.from_env(
                    {
                        "AGENT_BACKEND": "openai",
                        "LOCAL_AGENT_URL": "http://localhost:1234",
                    },
                    project_dir=temporary,
                )

    def test_local_backend_is_supported_and_unknown_backend_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = agent.AgentConfig.from_env(
                {
                    "AGENT_BACKEND": "local",
                    "OPENAI_API_KEY": "must-not-fallback",
                    "LOCAL_AGENT_MODEL": "qwen-test",
                    "LOCAL_AGENT_URL": "http://127.0.0.1:11434",
                },
                project_dir=temporary,
            )
            self.assertTrue(config.enabled)
            self.assertEqual(config.backend, "local")
            self.assertEqual(config.model, "qwen-test")
            self.assertEqual(config.api_key, "")
            with self.assertRaises(agent.AgentConfigurationError):
                agent.AgentConfig.from_env(
                    {"AGENT_BACKEND": "automatic"},
                    project_dir=temporary,
                )

    def test_backend_quality_settings_are_validated(self):
        with tempfile.TemporaryDirectory() as temporary:
            local_config = agent.AgentConfig.from_env(
                {
                    "AGENT_BACKEND": "local",
                    "LOCAL_AGENT_NUM_CTX": "8192",
                    "LOCAL_AGENT_NUM_PREDICT": "640",
                },
                project_dir=temporary,
            )
            openai_config = agent.AgentConfig.from_env(
                {
                    "AGENT_BACKEND": "openai",
                    "OPENAI_API_KEY": "secret",
                    "OPENAI_REASONING_EFFORT": "high",
                },
                project_dir=temporary,
            )
        self.assertEqual(local_config.local_num_ctx, 8192)
        self.assertEqual(local_config.local_num_predict, 640)
        self.assertEqual(openai_config.openai_reasoning_effort, "high")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(agent.AgentConfigurationError):
                agent.AgentConfig.from_env(
                    {
                        "AGENT_BACKEND": "openai",
                        "OPENAI_API_KEY": "secret",
                        "OPENAI_REASONING_EFFORT": "maximum",
                    },
                    project_dir=temporary,
                )

    def test_agent_can_be_explicitly_disabled(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = agent.AgentConfig.from_env(
                {"AGENT_BACKEND": "disabled"},
                project_dir=temporary,
            )
        self.assertFalse(config.enabled)
        self.assertEqual(config.backend, "disabled")

    def test_generic_factory_dispatches_local_backend_with_callbacks(self):
        import ollama_computer_agent

        config = agent.AgentConfig(
            enabled=True,
            backend="local",
            model="qwen-test",
        )
        sentinel = object()
        semantic = object()
        route_result = object()
        with mock.patch.object(
            ollama_computer_agent,
            "create_ollama_agent_controller",
            return_value=sentinel,
        ) as factory:
            result = agent.create_computer_agent_controller(
                config,
                object(),
                semantic_tool_fn=semantic,
                route_result_fn=route_result,
            )
        self.assertIs(result, sentinel)
        self.assertIs(
            factory.call_args.kwargs["semantic_tool_fn"],
            semantic,
        )
        self.assertIs(
            factory.call_args.kwargs["route_result_fn"],
            route_result,
        )

    def test_generic_factory_forwards_semantic_tools_to_openai(self):
        config = agent.AgentConfig(
            enabled=True,
            backend="openai",
            api_key="secret",
            model="gpt-test",
        )
        sentinel = object()
        semantic = object()
        with mock.patch.object(
            agent,
            "create_openai_agent_controller",
            return_value=sentinel,
        ) as factory:
            result = agent.create_computer_agent_controller(
                config,
                object(),
                semantic_tool_fn=semantic,
            )
        self.assertIs(result, sentinel)
        self.assertIs(
            factory.call_args.kwargs["semantic_tool_fn"],
            semantic,
        )

    def test_dotenv_loads_missing_values_without_overriding_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            dotenv = Path(temporary) / ".env"
            dotenv.write_text(
                "OPENAI_API_KEY=from-file\n"
                "OPENAI_MODEL='from dotenv'\n"
                "export AGENT_BACKEND=openai\n",
                encoding="utf-8",
            )
            environment = {"OPENAI_API_KEY": "already-set"}
            loaded = agent.load_environment_file(dotenv, environ=environment)
        self.assertEqual(environment["OPENAI_API_KEY"], "already-set")
        self.assertEqual(environment["OPENAI_MODEL"], "from dotenv")
        self.assertEqual(environment["AGENT_BACKEND"], "openai")
        self.assertEqual(loaded, ("OPENAI_MODEL", "AGENT_BACKEND"))


class ControlPhraseTests(unittest.TestCase):
    def test_control_phrases_are_narrow_and_language_agnostic(self):
        self.assertEqual(agent.classify_control_phrase("멈춰 줘"), "cancel")
        self.assertEqual(agent.classify_control_phrase("CONFIRM"), "confirm")
        self.assertEqual(agent.classify_control_phrase("아니요"), "decline")
        self.assertIsNone(
            agent.classify_control_phrase("구글에서 선글라스 검색해줘")
        )

    def test_task_cancellation_interrupts_checkpoint(self):
        task = make_task()
        task.cancel()
        with self.assertRaises(agent.AgentCancelled):
            task.checkpoint()

    def test_target_bound_task_rejects_changed_pid_or_window(self):
        task = make_task()
        task.admission_context = {
            "target_bound": "1",
            "active_pid": "42",
            "active_window": "42:9",
        }
        self.assertTrue(
            agent.task_target_matches(
                task,
                {"active_pid": "42", "active_window": "42:9"},
            )
        )
        self.assertFalse(
            agent.task_target_matches(
                task,
                {"active_pid": "43", "active_window": "43:2"},
            )
        )

    def test_generic_risk_policy_covers_shell_and_sensitive_data(self):
        shell = agent.assess_task_risk(
            "터미널에서 rm -rf /tmp/test 실행해"
        )
        medical = agent.assess_task_risk(
            "내 진료 기록을 보험사 양식에 입력해"
        )
        self.assertIsNotNone(shell)
        self.assertEqual(shell.category, "shell_state_change")
        for command in (
            "rm -rf /tmp/test 실행해",
            "git reset --hard 해줘",
            "brew uninstall foo 해줘",
            "sudo chmod 777 /tmp/x",
        ):
            with self.subTest(command=command):
                assessment = agent.assess_task_risk(command)
                self.assertIsNotNone(assessment)
                self.assertEqual(
                    assessment.category,
                    "shell_state_change",
                )
        self.assertIsNotNone(medical)
        self.assertEqual(medical.category, "sensitive_data")
        self.assertIsNone(
            agent.assess_task_risk("터미널에서 pwd 명령을 실행해")
        )


class ConfirmationManagerTests(unittest.TestCase):
    def _start_request(self, manager, task):
        states = []
        events = []
        outcome = {}

        def worker():
            try:
                outcome["accepted"] = manager.request(
                    task,
                    kind="delete",
                    prompt="파일 삭제",
                    state_callback=states.append,
                    event_callback=lambda kind, text: events.append((kind, text)),
                )
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        wait_until(lambda: manager.pending, message="pending confirmation")
        return thread, states, events, outcome

    def test_confirmation_is_task_scoped_and_stale_responses_do_not_resolve(self):
        manager = agent.TaskConfirmationManager(timeout=1.0)
        task = make_task(task_id="task-a")
        thread, states, events, outcome = self._start_request(manager, task)

        wrong = manager.resolve("task-b", "확인")
        self.assertEqual(wrong.status, "stale")
        self.assertTrue(thread.is_alive())
        accepted = manager.resolve("task-a", "확인")
        self.assertEqual(accepted.status, "confirmed")
        thread.join(1.0)

        self.assertFalse(thread.is_alive())
        self.assertTrue(outcome["accepted"])
        self.assertEqual(
            states,
            [agent.AgentState.AWAITING_CONFIRMATION, agent.AgentState.RUNNING],
        )
        self.assertEqual(events[0][0], "confirmation_required")
        self.assertEqual(manager.resolve("task-a", "확인").status, "stale")

    def test_confirmation_expires_and_cannot_be_reused(self):
        now = [10.0]
        manager = agent.TaskConfirmationManager(
            timeout=0.1, clock=lambda: now[0]
        )
        task = make_task(task_id="task-expiring")
        thread, _states, _events, outcome = self._start_request(manager, task)
        now[0] = 10.2
        resolution = manager.resolve(task.task_id, "확인")
        self.assertEqual(resolution.status, "expired")
        thread.join(1.0)

        self.assertFalse(thread.is_alive())
        self.assertIsInstance(outcome.get("error"), agent.AgentCancelled)
        self.assertIsNone(manager.pending)
        self.assertEqual(manager.resolve(task.task_id, "확인").status, "stale")


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.log_path = Path(self.temporary.name) / "agent.jsonl"
        self.logger = agent.AgentJSONLLogger(self.log_path, "ERROR")
        self.controllers = []

    def tearDown(self):
        for controller in self.controllers:
            controller.close()
        self.temporary.cleanup()

    def controller(self, backend, **kwargs):
        controller = agent.ComputerAgentController(
            backend,
            make_config(self.log_path),
            self.logger,
            **kwargs,
        )
        self.controllers.append(controller)
        return controller

    def test_listening_running_and_completed_state_transitions(self):
        backend = ImmediateBackend()
        controller = self.controller(backend)
        self.assertTrue(controller.voice_listening_started())
        self.assertEqual(controller.state, agent.AgentState.LISTENING)

        submission = controller.submit("일반적인 명령", source="text")
        self.assertTrue(submission.accepted)
        wait_until(
            lambda: controller.current_task_id is None,
            message="task completion",
        )
        self.assertEqual(controller.state, agent.AgentState.COMPLETED)
        self.assertEqual(backend.started, ["일반적인 명령"])
        self.assertGreaterEqual(backend.release_count, 1)

    def test_noncompleted_backend_result_is_reported_as_error(self):
        backend = NonCompletedBackend("blocked", "대상 없음")
        controller = self.controller(backend)
        self.assertTrue(controller.submit("불가능한 명령").accepted)
        wait_until(
            lambda: controller.current_task_id is None,
            message="blocked task completion",
        )
        self.assertEqual(controller.state, agent.AgentState.ERROR)
        events = []
        while True:
            event = controller.poll()
            if event is None:
                break
            events.append(event)
        terminal = [event for event in events if event.kind == "error"]
        self.assertEqual(len(terminal), 1)
        self.assertIn("대상 없음", terminal[0].message)

    def test_protocol_details_are_kept_out_of_user_events(self):
        class ProtocolFailureBackend(ImmediateBackend):
            def run(
                self,
                task,
                confirmation,
                *,
                state_callback,
                event_callback,
            ):
                raise agent.AgentProtocolError(
                    "종료 상태에 숨은 동작 포함"
                )

        controller = self.controller(ProtocolFailureBackend())
        self.assertTrue(controller.submit("바탕화면 파일 열어줘").accepted)
        wait_until(
            lambda: controller.current_task_id is None,
            message="protocol failure",
        )
        events = []
        while True:
            event = controller.poll()
            if event is None:
                break
            events.append(event)
        terminal = [event for event in events if event.kind == "error"]

        self.assertEqual(len(terminal), 1)
        self.assertEqual(
            terminal[0].message,
            "모델 응답을 처리하지 못함",
        )
        self.assertNotIn("숨은 동작", terminal[0].message)
        logged = self.log_path.read_text(encoding="utf-8")
        self.assertIn("종료 상태에 숨은 동작 포함", logged)

    def test_submission_freezes_only_validated_target_context(self):
        backend = ImmediateBackend()
        controller = self.controller(backend)
        submission = controller.submit(
            "현재 창 닫아줘",
            context={
                "target_bound": "1",
                "active_pid": "42",
                "active_window": "42:900",
                "cursor_x": 123.4567,
                "cursor_y": 78,
                "cursor_radius": 160,
                "raw_title": "비밀 창 제목",
            },
        )
        self.assertTrue(submission.accepted)
        wait_until(
            lambda: controller.current_task_id is None,
            message="context task completion",
        )
        self.assertEqual(
            backend.contexts,
            [
                {
                    "target_bound": "1",
                    "active_pid": "42",
                    "active_window": "42:900",
                    "cursor_x": "123.457",
                    "cursor_y": "78.000",
                    "cursor_radius": "160.000",
                }
            ],
        )
        self.assertNotIn("raw_title", backend.contexts[0])

    def test_clarification_followup_preserves_goal_and_target_context(self):
        backend = ClarifyThenCompleteBackend()
        controller = self.controller(backend)
        self.assertTrue(
            controller.submit(
                "폴더 열어줘",
                context={
                    "target_bound": "1",
                    "active_pid": "42",
                    "active_window": "42:9",
                },
            ).accepted
        )
        wait_until(
            lambda: controller.current_task_id is None,
            message="clarification request",
        )
        self.assertTrue(controller.clarification_pending)
        first_events = []
        while True:
            event = controller.poll()
            if event is None:
                break
            first_events.append(event)
        self.assertTrue(
            any(
                event.kind == "clarification_required"
                and "어느 폴더" in event.message
                for event in first_events
            )
        )
        self.assertTrue(
            controller.submit(
                "바탕화면의 무제 폴더",
                context={
                    "target_bound": "0",
                    "active_pid": "99",
                },
            ).accepted
        )
        wait_until(
            lambda: controller.current_task_id is None,
            message="clarification completion",
        )
        self.assertIn("폴더 열어줘", backend.started[1])
        self.assertIn("어느 폴더", backend.started[1])
        self.assertIn("바탕화면의 무제 폴더", backend.started[1])
        self.assertEqual(backend.contexts[1]["active_pid"], "42")
        self.assertEqual(backend.continuations[1], ("click",))
        self.assertFalse(controller.clarification_pending)

    def test_single_flight_rejects_second_task_and_cancel_phrase_stops_first(self):
        backend = BlockingBackend()
        controller = self.controller(backend)
        first = controller.submit("첫 작업")
        self.assertTrue(first.accepted)
        self.assertTrue(backend.started.wait(1.0))

        second = controller.submit("둘째 작업")
        self.assertFalse(second.accepted)
        self.assertIn("실행 중", second.message)
        self.assertTrue(controller.begin_control_utterance())
        control = controller.handle_active_transcript("멈춰")
        self.assertEqual(control.status, "cancelled")
        wait_until(
            lambda: controller.current_task_id is None,
            message="cancel completion",
        )
        self.assertEqual(controller.state, agent.AgentState.COMPLETED)

    def test_unrelated_control_utterance_resumes_paused_task_without_new_submit(self):
        backend = BlockingBackend()
        controller = self.controller(backend)
        self.assertTrue(controller.submit("계속 실행할 작업").accepted)
        self.assertTrue(backend.started.wait(1.0))
        self.assertTrue(controller.begin_control_utterance())

        result = controller.handle_active_transcript("새 작업으로 바꿔")
        self.assertEqual(result.status, "ignored")
        self.assertEqual(backend.started.is_set(), True)
        self.assertTrue(controller.cancel_current())
        wait_until(
            lambda: controller.current_task_id is None,
            message="cancel completion",
        )

    def test_identical_completed_command_is_debounced(self):
        now = [100.0]
        backend = ImmediateBackend()
        controller = self.controller(
            backend, clock=lambda: now[0], debounce_seconds=1.5
        )
        self.assertTrue(controller.submit("같은 명령").accepted)
        wait_until(
            lambda: controller.current_task_id is None,
            message="first task completion",
        )
        duplicate = controller.submit("같은 명령")
        self.assertFalse(duplicate.accepted)
        self.assertIn("중복", duplicate.message)

        now[0] += 2.0
        self.assertTrue(controller.submit("같은 명령").accepted)
        wait_until(
            lambda: controller.current_task_id is None,
            message="second task completion",
        )
        self.assertEqual(backend.started, ["같은 명령", "같은 명령"])

    def test_cursor_stays_paused_and_terminal_event_waits_for_cleanup(self):
        backend = BlockingCleanupBackend()
        controller = self.controller(backend)

        self.assertTrue(controller.submit("정리 순서 확인").accepted)
        self.assertTrue(backend.cleanup_started.wait(1.0))
        self.assertEqual(controller.state, agent.AgentState.RUNNING)
        self.assertTrue(controller.cursor_output_paused)
        self.assertIsNotNone(controller.current_task_id)

        events_before_cleanup = []
        while True:
            event = controller.poll()
            if event is None:
                break
            events_before_cleanup.append(event.kind)
        self.assertNotIn("completed", events_before_cleanup)
        self.assertNotIn("error", events_before_cleanup)

        backend.allow_cleanup.set()
        self.assertTrue(backend.cleanup_finished.wait(1.0))
        wait_until(
            lambda: controller.current_task_id is None,
            message="cleanup completion",
        )
        self.assertEqual(controller.state, agent.AgentState.COMPLETED)
        self.assertFalse(controller.cursor_output_paused)

        events_after_cleanup = []
        while True:
            event = controller.poll()
            if event is None:
                break
            events_after_cleanup.append(event)
        completed = [
            event for event in events_after_cleanup
            if event.kind == "completed"
        ]
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0].state, agent.AgentState.COMPLETED)

    def test_cleanup_false_or_exception_latches_error_and_blocks_new_work(self):
        failures = (
            ("false", False),
            ("exception", RuntimeError("release failed")),
        )
        for label, failure in failures:
            with self.subTest(label=label):
                backend = CleanupFailureBackend(failure)
                controller = self.controller(backend)
                self.assertTrue(controller.submit(f"정리 실패 {label}").accepted)
                wait_until(
                    lambda: controller.current_task_id is None,
                    message=f"{label} cleanup failure",
                )

                self.assertEqual(controller.state, agent.AgentState.ERROR)
                self.assertTrue(controller.cursor_output_paused)
                self.assertFalse(controller.voice_listening_started())
                rejected = controller.submit(f"새 작업 {label}")
                self.assertFalse(rejected.accepted)
                self.assertIn("입력 해제 실패", rejected.message)

                events = []
                while True:
                    event = controller.poll()
                    if event is None:
                        break
                    events.append(event)
                cleanup_errors = [
                    event for event in events
                    if event.kind == "error"
                ]
                self.assertEqual(len(cleanup_errors), 1)
                self.assertEqual(
                    cleanup_errors[0].state,
                    agent.AgentState.ERROR,
                )
                self.assertNotIn(
                    "completed",
                    [event.kind for event in events],
                )

    def test_cancel_cannot_overwrite_atomically_finished_task_state(self):
        class TerminalBarrierLogger:
            def __init__(self):
                self.entered = threading.Event()
                self.release = threading.Event()

            def log(self, event, **fields):
                if (
                    event == "state_transition"
                    and fields.get("to_state")
                    == agent.AgentState.COMPLETED.value
                ):
                    self.entered.set()
                    self.release.wait(1.0)

        logger = TerminalBarrierLogger()
        backend = ImmediateBackend()
        controller = agent.ComputerAgentController(
            backend,
            make_config(self.log_path),
            logger,
            debounce_seconds=0.0,
        )
        self.controllers.append(controller)

        self.assertTrue(controller.submit("첫 작업").accepted)
        self.assertTrue(logger.entered.wait(1.0))
        self.assertIsNone(controller.current_task_id)
        self.assertFalse(controller.cancel_current("늦은 취소"))
        logger.release.set()

        self.assertEqual(controller.state, agent.AgentState.COMPLETED)
        self.assertTrue(controller.submit("다음 작업").accepted)
        wait_until(
            lambda: controller.current_task_id is None,
            message="second task completion after stale cancel",
        )


class OpenAIBackendTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.log_path = Path(self.temporary.name) / "agent.jsonl"
        self.logger = agent.AgentJSONLLogger(self.log_path, "ERROR")

    def tearDown(self):
        self.temporary.cleanup()

    def make_backend(self, scripted, *, frames=None, order=None, **config):
        client = FakeClient(scripted, order=order)
        computer = FakeComputer(frames=frames, order=order)
        backend = agent.OpenAIComputerUseBackend(
            make_config(self.log_path, **config),
            computer,
            self.logger,
            client=client,
        )
        return backend, client, computer

    def run_backend(self, backend, task=None, confirmation=None):
        states = []
        events = []
        result = backend.run(
            task or make_task(),
            confirmation or agent.TaskConfirmationManager(1.0),
            state_callback=states.append,
            event_callback=lambda kind, text: events.append((kind, text)),
        )
        return result, states, events

    def test_initial_request_is_grounded_by_real_screenshot_before_model_action(self):
        order = []
        backend, client, _computer = self.make_backend(
            [{"id": "response-final", "output": [], "output_text": "완료"}],
            frames=[make_frame("initial")],
            order=order,
        )
        task = make_task("구글에서 선글라스 검색해줘")

        result, _states, _events = self.run_backend(backend, task)

        self.assertEqual(result.status, "completed")
        self.assertEqual(order[0][0], "capture")
        initial_input = client.responses.calls[0]["input"]
        self.assertIsInstance(initial_input, list)
        content = initial_input[0]["content"]
        self.assertTrue(
            any(
                item.get("type") == "input_text"
                and item.get("text") == task.transcript
                for item in content
            )
        )
        self.assertTrue(
            any(
                item.get("type") == "input_image"
                and item.get("image_url") == PNG_DATA_URL
                for item in content
            )
        )
        self.assertEqual(
            client.responses.calls[0]["reasoning"],
            {"effort": "medium"},
        )

    def test_openai_uses_bound_semantic_search_tool_and_reobserves(self):
        client = FakeClient(
            [
                {
                    "id": "response-search",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "web_search",
                            "call_id": "search-one",
                            "arguments": json.dumps(
                                {
                                    "query": "선글라스",
                                    "browser": "default",
                                    "search_engine": "google",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                },
                {
                    "id": "response-done",
                    "output": [],
                    "output_text": "검색 완료",
                },
            ]
        )
        computer = FakeComputer(
            frames=[make_frame("before"), make_frame("after")]
        )
        semantic_calls = []

        def semantic_tool(plan, cancel_event):
            semantic_calls.append((plan, cancel_event))
            return True, "검색 열기"

        backend = agent.OpenAIComputerUseBackend(
            make_config(self.log_path),
            computer,
            self.logger,
            client=client,
            semantic_tool_fn=semantic_tool,
        )

        result, _states, _events = self.run_backend(
            backend,
            make_task("구글에서 선글라스 검색해줘"),
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(len(semantic_calls), 1)
        self.assertEqual(semantic_calls[0][0].query, "선글라스")
        self.assertEqual(computer.actions, [])
        continuation = client.responses.calls[1]
        self.assertEqual(
            continuation["input"][0]["type"],
            "function_call_output",
        )
        self.assertTrue(
            any(
                tool.get("name") == "web_search"
                for tool in client.responses.calls[0]["tools"]
            )
        )

    def test_openai_rejects_semantic_search_not_bound_to_user_command(self):
        client = FakeClient(
            [
                {
                    "id": "response-search",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "web_search",
                            "call_id": "search-unbound",
                            "arguments": json.dumps(
                                {
                                    "query": "Google 선글라스",
                                    "browser": "default",
                                    "search_engine": "google",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                }
            ]
        )
        semantic = mock.Mock(return_value=(True, "실행"))
        backend = agent.OpenAIComputerUseBackend(
            make_config(self.log_path),
            FakeComputer(),
            self.logger,
            client=client,
            semantic_tool_fn=semantic,
        )

        with self.assertRaises(agent.AgentProtocolError):
            self.run_backend(
                backend,
                make_task("구글에서 선글라스 검색해줘"),
            )
        semantic.assert_not_called()

    def test_animation_outside_click_target_does_not_cancel_action(self):
        before_image = np.zeros((300, 400, 3), dtype=np.uint8)
        animation_image = before_image.copy()
        animation_image[0:30, 0:30] = 255
        before = make_visual_frame(before_image, "before-animation")
        animated = make_visual_frame(animation_image, "animated")
        backend, _client, computer = self.make_backend(
            [
                {
                    "id": "response-click",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "click-center",
                            "actions": [
                                {
                                    "type": "click",
                                    "button": "left",
                                    "x": 200,
                                    "y": 150,
                                }
                            ],
                        }
                    ],
                },
                {
                    "id": "response-done",
                    "output": [],
                    "output_text": "완료",
                },
            ],
            frames=[before, animated, animated],
        )

        result, _states, _events = self.run_backend(backend)

        self.assertEqual(result.status, "completed")
        self.assertEqual(len(computer.actions), 1)

    def test_logs_keep_private_payloads_out_and_record_active_context(self):
        logger = agent.AgentJSONLLogger(self.log_path, "INFO")
        client = FakeClient(
            [
                {
                    "id": "response-final",
                    "output": [],
                    "output_text": "PRIVATE_MODEL_RESULT",
                }
            ]
        )
        computer = FakeComputer(frames=[make_frame("initial-private")])
        backend = agent.OpenAIComputerUseBackend(
            make_config(self.log_path, log_level="INFO"),
            computer,
            logger,
            client=client,
            context_fn=lambda: {
                "active_application": "com.example.safe",
                "active_window": "42:73",
            },
        )

        self.run_backend(
            backend,
            make_task("PRIVATE_USER_TRANSCRIPT"),
        )

        raw_log = self.log_path.read_text(encoding="utf-8")
        records = [
            json.loads(line)
            for line in raw_log.splitlines()
            if line.strip()
        ]
        self.assertNotIn("PRIVATE_USER_TRANSCRIPT", raw_log)
        self.assertNotIn("PRIVATE_MODEL_RESULT", raw_log)
        self.assertNotIn("data:image", raw_log)
        self.assertNotIn("base64", raw_log)
        self.assertTrue(
            any(
                record.get("active_application") == "com.example.safe"
                and record.get("active_window") == "42:73"
                for record in records
            )
        )
        self.assertEqual(self.log_path.stat().st_mode & 0o777, 0o600)

    def test_api_exception_text_cannot_leak_secrets_to_structured_log(self):
        logger = agent.AgentJSONLLogger(self.log_path, "INFO")
        client = FakeClient(
            [RuntimeError("password=SUPER_SECRET_OTP_123456")]
        )
        backend = agent.OpenAIComputerUseBackend(
            make_config(self.log_path, log_level="INFO"),
            FakeComputer(),
            logger,
            client=client,
        )

        with self.assertRaises(agent.AgentAPIRequestError):
            self.run_backend(backend)

        raw_log = self.log_path.read_text(encoding="utf-8")
        self.assertNotIn("SUPER_SECRET", raw_log)
        self.assertNotIn("123456", raw_log)
        self.assertNotIn("password=", raw_log)
        self.assertIn("RuntimeError", raw_log)

    def test_cancel_does_not_wait_for_blocked_http_request_timeout(self):
        responses = BlockingResponses()
        client = type(
            "BlockingClient",
            (),
            {"responses": responses},
        )()
        computer = FakeComputer()
        backend = agent.OpenAIComputerUseBackend(
            make_config(self.log_path),
            computer,
            self.logger,
            client=client,
        )
        controller = agent.ComputerAgentController(
            backend,
            make_config(self.log_path),
            self.logger,
        )
        self.addCleanup(controller.close)
        try:
            self.assertTrue(controller.submit("오래 걸리는 작업").accepted)
            self.assertTrue(responses.started.wait(1.0))
            started = time.monotonic()
            self.assertTrue(controller.cancel_current("테스트 취소"))
            wait_until(
                lambda: controller.current_task_id is None,
                timeout=0.7,
                message="prompt cancellation during HTTP",
            )
            self.assertLess(time.monotonic() - started, 0.7)
            self.assertEqual(controller.state, agent.AgentState.COMPLETED)
            self.assertFalse(controller.cursor_output_paused)
            self.assertGreaterEqual(computer.release_count, 1)
        finally:
            responses.allow_return.set()

    def test_installed_openai_sdk_accepts_the_ga_computer_request_shape(self):
        import httpx
        from openai import OpenAI

        requests = []

        def handle(request):
            body = json.loads(request.content.decode("utf-8"))
            requests.append(body)
            first_response = len(requests) == 1
            return httpx.Response(
                200,
                json={
                    "id": (
                        "resp-sdk-contract-1"
                        if first_response
                        else "resp-sdk-contract-2"
                    ),
                    "created_at": 1.0,
                    "model": "gpt-5.6",
                    "object": "response",
                    "output": (
                        [
                            {
                                "id": "computer-sdk-contract",
                                "call_id": "call-sdk-contract",
                                "pending_safety_checks": [],
                                "status": "completed",
                                "type": "computer_call",
                                "actions": [
                                    {
                                        "type": "move",
                                        "x": 40,
                                        "y": 30,
                                    }
                                ],
                            }
                        ]
                        if first_response
                        else [
                            {
                                "id": "message-sdk-contract",
                                "type": "message",
                                "role": "assistant",
                                "status": "completed",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": "완료",
                                        "annotations": [],
                                        "logprobs": [],
                                    }
                                ],
                            }
                        ]
                    ),
                    "parallel_tool_calls": False,
                    "status": "completed",
                    "tool_choice": "auto",
                    "tools": body["tools"],
                },
            )

        http_client = httpx.Client(
            transport=httpx.MockTransport(handle)
        )
        self.addCleanup(http_client.close)
        client = OpenAI(
            api_key="sdk-contract-key",
            base_url="https://sdk-contract.invalid/v1",
            http_client=http_client,
        )
        computer = FakeComputer(
            frames=[
                make_frame("sdk-contract-initial"),
                make_frame("sdk-contract-after"),
            ]
        )
        backend = agent.OpenAIComputerUseBackend(
            make_config(self.log_path),
            computer,
            self.logger,
            client=client,
        )

        result, _states, _events = self.run_backend(backend)

        self.assertEqual(result.status, "completed")
        self.assertEqual(requests[0]["model"], "test-computer-model")
        self.assertEqual(requests[0]["tools"][0], {"type": "computer"})
        self.assertEqual(
            requests[0]["tools"][1]["name"],
            "request_confirmation",
        )
        self.assertFalse(requests[0]["parallel_tool_calls"])
        content = requests[0]["input"][0]["content"]
        self.assertEqual(content[0]["type"], "input_text")
        self.assertEqual(content[1]["type"], "input_image")
        self.assertEqual(content[1]["detail"], "original")
        self.assertEqual(
            [
                action.get("type")
                if isinstance(action, dict)
                else getattr(action, "type", None)
                for action in computer.actions
            ],
            ["move"],
        )
        self.assertEqual(
            requests[1]["previous_response_id"],
            "resp-sdk-contract-1",
        )
        output = requests[1]["input"][0]
        self.assertEqual(output["type"], "computer_call_output")
        self.assertEqual(output["call_id"], "call-sdk-contract")
        self.assertEqual(
            output["output"]["type"],
            "computer_screenshot",
        )
        self.assertEqual(output["output"]["detail"], "original")

    def test_provider_failure_refusal_and_blank_completion_fail_closed(self):
        cases = (
            (
                "failed",
                {
                    "id": "response-failed",
                    "status": "failed",
                    "error": {
                        "code": "provider_error",
                        "message": "request failed",
                    },
                    "output": [],
                },
                agent.AgentProviderResponseError,
            ),
            (
                "incomplete",
                {
                    "id": "response-incomplete",
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [],
                },
                agent.AgentProviderResponseError,
            ),
            (
                "refusal",
                {
                    "id": "response-refusal",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "refusal",
                                    "refusal": "요청을 수행할 수 없음",
                                }
                            ],
                        }
                    ],
                },
                agent.AgentProviderResponseError,
            ),
            (
                "blank",
                {
                    "id": "response-blank",
                    "status": "completed",
                    "output": [],
                },
                agent.AgentProtocolError,
            ),
        )
        for label, response, expected in cases:
            with self.subTest(label=label):
                backend, client, computer = self.make_backend([response])
                with self.assertRaises(expected):
                    self.run_backend(backend)
                self.assertEqual(len(client.responses.calls), 1)
                self.assertEqual(computer.actions, [])

    def test_incomplete_computer_call_item_never_executes_partial_actions(self):
        backend, _client, computer = self.make_backend(
            [
                {
                    "id": "response-partial-call",
                    "status": "completed",
                    "output": [
                        {
                            "type": "computer_call",
                            "status": "incomplete",
                            "call_id": "computer-partial",
                            "actions": [{"type": "click", "x": 10, "y": 20}],
                        }
                    ],
                }
            ]
        )

        with self.assertRaises(agent.AgentProtocolError):
            self.run_backend(backend)
        self.assertEqual(computer.actions, [])

    def test_one_confirmation_grant_cannot_approve_two_risky_batches(self):
        backend, _client, computer = self.make_backend(
            [
                {
                    "id": "response-confirm",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "request_confirmation",
                            "call_id": "function-risk",
                            "arguments": json.dumps(
                                {
                                    "action": "첫 번째 메시지 보내기",
                                    "category": "external_communication",
                                    "target": "테스트 수신자",
                                    "data_description": "첫 메시지",
                                    "expected_action_json": json.dumps(
                                        {"type": "click", "x": 10, "y": 20}
                                    ),
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                },
                {
                    "id": "response-first-batch",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "computer-first",
                            "actions": [{"type": "click", "x": 10, "y": 20}],
                        }
                    ],
                },
                {
                    "id": "response-second-batch",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "computer-second",
                            "actions": [{"type": "click", "x": 30, "y": 40}],
                        }
                    ],
                },
                {
                    "id": "response-done",
                    "output": [],
                    "output_text": "완료",
                },
            ],
            frames=[
                make_frame("initial"),
                make_frame("initial"),
                make_frame("after-first"),
                make_frame("after-first"),
                make_frame("after-second"),
            ],
        )
        confirmation = agent.TaskConfirmationManager(1.0)
        task = make_task(
            "두 메시지를 보내줘",
            task_id="task-two-risky-batches",
        )
        outcome = {}

        def worker():
            try:
                outcome["result"] = self.run_backend(
                    backend, task, confirmation
                )[0]
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        first = wait_until(
            lambda: confirmation.pending,
            message="first exact confirmation",
        )
        self.assertEqual(first.kind, "external_communication")
        self.assertEqual(
            confirmation.resolve(task.task_id, "확인").status,
            "confirmed",
        )
        wait_until(
            lambda: len(computer.actions) == 1,
            message="first approved batch",
        )
        second = wait_until(
            lambda: (
                confirmation.pending
                if confirmation.pending is not None
                and confirmation.pending.confirmation_id
                != first.confirmation_id
                else None
            ),
            message="second exact confirmation",
        )
        self.assertIn("직전 동작", second.prompt)
        self.assertEqual(len(computer.actions), 1)
        self.assertEqual(
            confirmation.resolve(task.task_id, "확인").status,
            "confirmed",
        )
        thread.join(1.0)

        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", outcome)
        self.assertEqual(len(computer.actions), 2)

    def test_one_confirmation_cannot_approve_multiple_changes_in_one_batch(self):
        backend, _client, computer = self.make_backend(
            [
                {
                    "id": "response-confirm",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "request_confirmation",
                            "call_id": "function-one-delete",
                            "arguments": json.dumps(
                                {
                                    "action": "파일 A 삭제",
                                    "category": "delete",
                                    "target": "파일 A",
                                    "data_description": "",
                                    "expected_action_json": json.dumps(
                                        {"type": "click", "x": 10, "y": 20}
                                    ),
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                },
                {
                    "id": "response-overscoped-batch",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "computer-two-deletes",
                            "actions": [
                                {"type": "click", "x": 10, "y": 20},
                                {"type": "click", "x": 30, "y": 40},
                            ],
                        }
                    ],
                },
            ]
        )
        confirmation = agent.TaskConfirmationManager(1.0)
        task = make_task("정리 도와줘", task_id="task-one-action-scope")
        outcome = {}

        def worker():
            try:
                self.run_backend(backend, task, confirmation)
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        wait_until(
            lambda: confirmation.pending,
            message="single-action confirmation",
        )
        self.assertEqual(
            confirmation.resolve(task.task_id, "확인").status,
            "confirmed",
        )
        thread.join(1.0)

        self.assertFalse(thread.is_alive())
        self.assertIsInstance(
            outcome.get("error"),
            agent.AgentProtocolError,
        )
        self.assertEqual(computer.actions, [])

    def test_multi_action_order_previous_response_and_final_completion(self):
        backend, client, computer = self.make_backend(
            [
                {
                    "id": "response-1",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "computer-1",
                            "actions": [
                                {"type": "click", "x": 100, "y": 120},
                                {"type": "type", "text": "선글라스"},
                                {"type": "keypress", "keys": ["ENTER"]},
                            ],
                        }
                    ],
                },
                {
                    "id": "response-2",
                    "output": [],
                    "output_text": "검색 완료",
                },
            ],
            frames=[make_frame("after-actions")],
        )

        result, _states, _events = self.run_backend(backend)

        self.assertEqual(result.message, "검색 완료")
        self.assertEqual(
            [item["type"] for item in computer.actions],
            ["click", "type", "keypress"],
        )
        continuation = client.responses.calls[1]
        self.assertEqual(continuation["previous_response_id"], "response-1")
        self.assertEqual(
            continuation["input"][0]["type"], "computer_call_output"
        )
        self.assertEqual(
            continuation["input"][0]["call_id"], "computer-1"
        )
        self.assertEqual(
            continuation["input"][0]["output"]["image_url"], PNG_DATA_URL
        )
        self.assertGreaterEqual(computer.release_count, 1)

    def test_provider_safety_check_requires_confirmation_and_is_acknowledged(self):
        backend, client, computer = self.make_backend(
            [
                {
                    "id": "response-risk",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "computer-risk",
                            "actions": [{"type": "click", "x": 5, "y": 6}],
                            "pending_safety_checks": [
                                {
                                    "id": "check-1",
                                    "code": "external_side_effect",
                                    "message": "외부 동작",
                                }
                            ],
                        }
                    ],
                },
                {"id": "response-done", "output": [], "output_text": "완료"},
            ],
            frames=[
                make_frame("initial"),
                make_frame("initial"),
                make_frame("after-click"),
            ],
        )
        confirmation = agent.TaskConfirmationManager(1.0)
        task = make_task(task_id="task-provider-check")
        outcome = {}

        def worker():
            try:
                outcome["result"] = self.run_backend(
                    backend, task, confirmation
                )[0]
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        wait_until(lambda: confirmation.pending, message="provider check")
        self.assertEqual(
            confirmation.pending.kind, "provider_safety_check"
        )
        self.assertIn("실제 입력: 클릭 (5, 6)", confirmation.pending.prompt)
        self.assertIn("버튼 left", confirmation.pending.prompt)
        self.assertEqual(
            confirmation.resolve(task.task_id, "확인").status, "confirmed"
        )
        thread.join(1.0)

        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", outcome)
        self.assertEqual(len(computer.actions), 1)
        output = client.responses.calls[1]["input"][0]
        self.assertEqual(
            output["acknowledged_safety_checks"],
            [
                {
                    "id": "check-1",
                    "code": "external_side_effect",
                    "message": "외부 동작",
                }
            ],
        )

    def test_request_confirmation_function_is_task_scoped_and_returned_to_sdk(self):
        backend, client, _computer = self.make_backend(
            [
                {
                    "id": "response-confirm",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "request_confirmation",
                            "call_id": "function-1",
                            "arguments": json.dumps(
                                {
                                    "action": "메시지 보내기",
                                    "category": "external_communication",
                                    "target": "테스트 수신자",
                                    "data_description": "짧은 인사",
                                    "expected_action_json": json.dumps(
                                        {"type": "click", "x": 1, "y": 1}
                                    ),
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                },
                {
                    "id": "response-action",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "computer-1",
                            "actions": [{"type": "click", "x": 1, "y": 1}],
                        }
                    ],
                },
                {"id": "response-done", "output": [], "output_text": "완료"},
            ],
            frames=[
                make_frame("initial"),
                make_frame("initial"),
                make_frame("after-click"),
            ],
        )
        confirmation = agent.TaskConfirmationManager(1.0)
        backend.logger = agent.AgentJSONLLogger(self.log_path, "INFO")
        task = make_task("메시지를 준비해", task_id="task-function-check")
        outcome = {}

        def worker():
            try:
                outcome["result"] = self.run_backend(
                    backend, task, confirmation
                )[0]
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        pending = wait_until(
            lambda: confirmation.pending, message="function check"
        )
        self.assertIn("실제 입력: 클릭 (1, 1)", pending.prompt)
        self.assertEqual(
            confirmation.resolve("another-task", "확인").status, "stale"
        )
        self.assertEqual(
            confirmation.resolve(task.task_id, "확인").status, "confirmed"
        )
        thread.join(1.0)

        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", outcome)
        continuation = client.responses.calls[1]
        self.assertEqual(
            continuation["previous_response_id"], "response-confirm"
        )
        function_output = continuation["input"][0]
        self.assertEqual(function_output["type"], "function_call_output")
        self.assertEqual(function_output["call_id"], "function-1")
        self.assertTrue(json.loads(function_output["output"])["confirmed"])
        records = [
            json.loads(line)
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        requests = [
            record
            for record in records
            if record.get("event") == "confirmation_request"
        ]
        results = [
            record
            for record in records
            if record.get("event") == "confirmation_result"
        ]
        self.assertEqual(len(requests), 1)
        self.assertEqual(len(results), 1)
        self.assertEqual(
            requests[0]["confirmation_id"],
            results[0]["confirmation_id"],
        )

    def test_declined_function_confirmation_cannot_be_bypassed_by_model(self):
        backend, client, computer = self.make_backend(
            [
                {
                    "id": "response-confirm",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "request_confirmation",
                            "call_id": "function-delete",
                            "arguments": json.dumps(
                                {
                                    "action": "파일 삭제",
                                    "category": "delete",
                                    "target": "테스트 파일",
                                    "data_description": "",
                                    "expected_action_json": json.dumps(
                                        {"type": "click", "x": 5, "y": 6}
                                    ),
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                },
                {
                    "id": "response-ignored-after-decline",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "computer-delete",
                            "actions": [{"type": "click", "x": 5, "y": 6}],
                        }
                    ],
                },
            ]
        )
        confirmation = agent.TaskConfirmationManager(1.0)
        task = make_task("도와줘", task_id="task-decline")
        outcome = {}

        def worker():
            try:
                self.run_backend(backend, task, confirmation)
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        wait_until(
            lambda: confirmation.pending,
            message="declinable confirmation",
        )
        self.assertEqual(
            confirmation.resolve(task.task_id, "취소").status,
            "declined",
        )
        thread.join(1.0)

        self.assertFalse(thread.is_alive())
        self.assertIsInstance(outcome.get("error"), agent.AgentCancelled)
        self.assertEqual(len(client.responses.calls), 1)
        self.assertEqual(computer.actions, [])

    def test_malformed_and_unsupported_outputs_fail_closed(self):
        malformed_backend, _client, _computer = self.make_backend(
            [
                {
                    "id": "bad-computer",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "call-without-actions",
                        }
                    ],
                }
            ]
        )
        with self.assertRaises(agent.AgentProtocolError):
            self.run_backend(malformed_backend)

        unsupported_backend, _client, _computer = self.make_backend(
            [
                {
                    "id": "bad-function",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "arbitrary_shell",
                            "call_id": "unsupported",
                            "arguments": "{}",
                        }
                    ],
                }
            ]
        )
        with self.assertRaises(agent.AgentProtocolError):
            self.run_backend(unsupported_backend)

        missing_id_backend, _client, _computer = self.make_backend(
            [{"output": [], "output_text": "untrusted completion"}]
        )
        with self.assertRaises(agent.AgentProtocolError):
            self.run_backend(missing_id_backend)

    def test_repeated_unchanged_action_stops_before_a_fourth_attempt(self):
        repeated_call_responses = [
            {
                "id": f"response-{index}",
                "output": [
                    {
                        "type": "computer_call",
                        "call_id": f"call-{index}",
                        "actions": [{"type": "click", "x": 10, "y": 20}],
                    }
                ],
            }
            for index in range(1, 4)
        ]
        backend, client, computer = self.make_backend(
            repeated_call_responses,
            frames=[
                make_frame("unchanged"),
                make_frame("unchanged"),
                make_frame("unchanged"),
            ],
        )

        with self.assertRaises(agent.AgentRepeatedActionError):
            self.run_backend(backend)

        self.assertEqual(len(computer.actions), 3)
        self.assertEqual(len(client.responses.calls), 3)

    def test_continuation_api_failure_recovers_from_current_screen_once(self):
        backend, client, computer = self.make_backend(
            [
                {
                    "id": "response-before-failure",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "call-once",
                            "actions": [{"type": "click", "x": 30, "y": 40}],
                        }
                    ],
                },
                RuntimeError("temporary transport failure"),
                {
                    "id": "response-recovered",
                    "output": [],
                    "output_text": "복구 완료",
                },
            ],
            frames=[make_frame("state-after-click")],
        )

        result, _states, _events = self.run_backend(backend)

        self.assertEqual(result.message, "복구 완료")
        self.assertEqual(len(computer.actions), 1)
        self.assertEqual(len(client.responses.calls), 3)
        recovery = client.responses.calls[2]
        self.assertNotIn("previous_response_id", recovery)
        content = recovery["input"][0]["content"]
        self.assertTrue(
            any(
                item.get("type") == "input_image"
                and item.get("image_url") == PNG_DATA_URL
                for item in content
            )
        )
        self.assertTrue(
            any(
                item.get("type") == "input_text"
                and "Do not repeat" in item.get("text", "")
                for item in content
            )
        )

    def test_general_commands_are_forwarded_without_task_specific_macro_map(self):
        commands = (
            "구글에서 선글라스 검색해줘",
            "현재 문서의 두 번째 표를 확인해줘",
            "사진 편집기에서 밝기를 조금 올려줘",
        )
        for index, command in enumerate(commands):
            with self.subTest(command=command):
                backend, client, computer = self.make_backend(
                    [
                        {
                            "id": f"generic-{index}",
                            "output": [],
                            "output_text": "완료",
                        }
                    ]
                )
                result, _states, _events = self.run_backend(
                    backend, make_task(command, f"task-generic-{index}")
                )
                self.assertEqual(result.status, "completed")
                initial_input = client.responses.calls[0]["input"]
                if isinstance(initial_input, str):
                    forwarded_text = initial_input
                else:
                    forwarded_text = " ".join(
                        item.get("text", "")
                        for item in initial_input[0].get("content", [])
                        if item.get("type") == "input_text"
                    )
                self.assertEqual(forwarded_text, command)
                self.assertEqual(computer.actions, [])
                self.assertIsNone(agent.classify_control_phrase(command))

    def test_recovery_never_replays_an_already_executed_side_effect(self):
        backend, _client, computer = self.make_backend(
            [
                {
                    "id": "response-before-failure",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "call-first",
                            "actions": [{"type": "click", "x": 30, "y": 40}],
                        }
                    ],
                },
                RuntimeError("temporary transport failure"),
                {
                    "id": "response-recovery-replay",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "call-replay",
                            "actions": [
                                {"type": "move", "x": 30, "y": 40},
                                {
                                    "type": "click",
                                    "x": 30,
                                    "y": 40,
                                    "button": "left",
                                },
                            ],
                        }
                    ],
                },
            ],
            frames=[make_frame("stable-post-action")],
        )

        with self.assertRaises(agent.AgentRepeatedActionError):
            self.run_backend(backend)

        self.assertEqual(len(computer.actions), 1)
        self.assertEqual(computer.actions[0]["type"], "click")

    def test_confirmation_scope_rejects_a_different_model_action(self):
        backend, _client, computer = self.make_backend(
            [
                {
                    "id": "response-confirm",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "request_confirmation",
                            "call_id": "function-exact",
                            "arguments": json.dumps(
                                {
                                    "action": "버튼 클릭",
                                    "category": "other_risky_action",
                                    "target": "테스트 버튼",
                                    "data_description": "",
                                    "expected_action_json": json.dumps(
                                        {"type": "click", "x": 10, "y": 20}
                                    ),
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                },
                {
                    "id": "response-mismatch",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "computer-mismatch",
                            "actions": [{"type": "click", "x": 30, "y": 40}],
                        }
                    ],
                },
            ]
        )
        confirmation = agent.TaskConfirmationManager(1.0)
        task = make_task("도와줘", "task-exact-scope")
        outcome = {}

        def worker():
            try:
                self.run_backend(backend, task, confirmation)
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        wait_until(lambda: confirmation.pending, message="exact confirmation")
        confirmation.resolve(task.task_id, "확인")
        thread.join(1.0)

        self.assertIsInstance(outcome.get("error"), agent.AgentProtocolError)
        self.assertIn("불일치", str(outcome["error"]))
        self.assertEqual(computer.actions, [])

    def test_confirmation_scope_rejects_multiple_computer_calls(self):
        backend, _client, computer = self.make_backend(
            [
                {
                    "id": "response-confirm",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "request_confirmation",
                            "call_id": "function-one",
                            "arguments": json.dumps(
                                {
                                    "action": "첫 버튼 클릭",
                                    "category": "other_risky_action",
                                    "target": "첫 버튼",
                                    "data_description": "",
                                    "expected_action_json": json.dumps(
                                        {"type": "click", "x": 10, "y": 20}
                                    ),
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                },
                {
                    "id": "response-two-calls",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "computer-one",
                            "actions": [{"type": "click", "x": 10, "y": 20}],
                        },
                        {
                            "type": "computer_call",
                            "call_id": "computer-two",
                            "actions": [{"type": "click", "x": 30, "y": 40}],
                        },
                    ],
                },
            ]
        )
        confirmation = agent.TaskConfirmationManager(1.0)
        task = make_task("도와줘", "task-one-call-scope")
        outcome = {}

        def worker():
            try:
                self.run_backend(backend, task, confirmation)
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        wait_until(lambda: confirmation.pending, message="one call scope")
        confirmation.resolve(task.task_id, "확인")
        thread.join(1.0)

        self.assertIsInstance(outcome.get("error"), agent.AgentProtocolError)
        self.assertEqual(computer.actions, [])

    def test_sensitive_confirmation_prompt_hides_typed_value(self):
        backend, _client, _computer = self.make_backend([])
        secret = "SECRET_OTP_123456"
        category, prompt, _fingerprint = (
            backend._confirmation_prompt_from_call(
                {
                    "arguments": json.dumps(
                        {
                            "action": f"비밀번호 {secret} 입력",
                            "category": "sensitive_data",
                            "target": "로그인 양식",
                            "data_description": secret,
                            "expected_action_json": json.dumps(
                                {"type": "type", "text": secret}
                            ),
                        }
                    )
                }
            )
        )
        self.assertEqual(category, "sensitive_data")
        self.assertNotIn(secret, prompt)
        self.assertIn(f"{len(secret)}자", prompt)

    def test_confirmation_coordinates_and_year_are_not_misclassified_as_secret(self):
        backend, _client, _computer = self.make_backend([])
        category, prompt, _fingerprint = (
            backend._confirmation_prompt_from_call(
                {
                    "arguments": json.dumps(
                        {
                            "action": "Alice에게 2026 보고서 전송",
                            "category": "external_communication",
                            "target": "Alice",
                            "data_description": "2026 보고서",
                            "expected_action_json": json.dumps(
                                {
                                    "type": "click",
                                    "x": 1200,
                                    "y": 500,
                                }
                            ),
                        }
                    )
                }
            )
        )
        self.assertEqual(category, "external_communication")
        self.assertIn("Alice에게 2026 보고서 전송", prompt)
        self.assertIn("데이터: 2026 보고서", prompt)
        self.assertIn("클릭 (1200, 500)", prompt)

    def test_confirmation_fingerprint_normalizes_modifier_order(self):
        first = agent._confirmation_action_fingerprint(
            {
                "type": "click",
                "x": 10,
                "y": 20,
                "keys": ["SHIFT", "COMMAND"],
            }
        )
        second = agent._confirmation_action_fingerprint(
            {
                "type": "click",
                "x": 10,
                "y": 20,
                "modifiers": ["CMD", "SHIFT"],
            }
        )
        self.assertEqual(first, second)

    def test_confirmation_fails_closed_if_screen_changes_while_waiting(self):
        backend, _client, computer = self.make_backend(
            [
                {
                    "id": "response-confirm",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "request_confirmation",
                            "call_id": "function-screen",
                            "arguments": json.dumps(
                                {
                                    "action": "전송 버튼 클릭",
                                    "category": "external_communication",
                                    "target": "테스트 수신자",
                                    "data_description": "테스트 메시지",
                                    "expected_action_json": json.dumps(
                                        {"type": "click", "x": 10, "y": 20}
                                    ),
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ],
                },
                {
                    "id": "response-action",
                    "output": [
                        {
                            "type": "computer_call",
                            "call_id": "computer-screen",
                            "actions": [{"type": "click", "x": 10, "y": 20}],
                        }
                    ],
                },
            ],
            frames=[
                make_frame("screen-before"),
                make_frame("screen-after"),
            ],
        )
        confirmation = agent.TaskConfirmationManager(1.0)
        task = make_task("메시지 보내줘", "task-screen-binding")
        outcome = {}

        def worker():
            try:
                self.run_backend(backend, task, confirmation)
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        wait_until(lambda: confirmation.pending, message="screen confirmation")
        confirmation.resolve(task.task_id, "확인")
        thread.join(1.0)

        self.assertIsInstance(outcome.get("error"), agent.AgentProtocolError)
        self.assertIn("화면", str(outcome["error"]))
        self.assertEqual(computer.actions, [])

    def test_foreign_computer_cancellation_is_normalized(self):
        class CancelDuringCapture(FakeComputer):
            def capture(self, *, cancel_event, checkpoint):
                cancel_event.set()
                raise RuntimeError("foreign cancellation")

        computer = CancelDuringCapture()
        backend = agent.OpenAIComputerUseBackend(
            make_config(self.log_path),
            computer,
            self.logger,
            client=FakeClient([]),
        )
        with self.assertRaises(agent.AgentCancelled):
            self.run_backend(backend, make_task(task_id="task-capture-cancel"))

        class CancelledFalseResult(FakeComputer):
            def execute_action(
                self, action, *, cancel_event, checkpoint
            ):
                cancel_event.set()
                return {"success": False}

        computer = CancelledFalseResult()
        backend = agent.OpenAIComputerUseBackend(
            make_config(self.log_path),
            computer,
            self.logger,
            client=FakeClient(
                [
                    {
                        "id": "response-action",
                        "output": [
                            {
                                "type": "computer_call",
                                "call_id": "computer-cancelled",
                                "actions": [
                                    {"type": "click", "x": 10, "y": 20}
                                ],
                            }
                        ],
                    }
                ]
            ),
        )
        with self.assertRaises(agent.AgentCancelled):
            self.run_backend(backend, make_task(task_id="task-action-cancel"))
        self.assertEqual(computer.actions, [])

    def test_logs_do_not_store_transcript_hash_or_printable_keys(self):
        logger = agent.AgentJSONLLogger(self.log_path, "INFO")
        fields = logger.transcript_fields("123456")
        self.assertEqual(fields, {"transcript_length": 6})
        logger.log(
            "keypress_test",
            keys=["1", "A", "COMMAND", "ENTER"],
            **fields,
        )
        record = json.loads(
            self.log_path.read_text(encoding="utf-8").strip()
        )
        self.assertNotIn("transcript_digest", record)
        self.assertEqual(
            record["keys"],
            ["<text-key>", "<text-key>", "command", "enter"],
        )

    def test_agent_log_rotates_with_bounded_backup_count(self):
        logger = agent.AgentJSONLLogger(self.log_path, "INFO")
        logger._MAX_FILE_BYTES = 240
        for index in range(12):
            logger.log("rotation_test", step=index, result="ok")
        self.assertTrue(self.log_path.is_file())
        self.assertTrue(
            self.log_path.with_name(self.log_path.name + ".1").is_file()
        )
        self.assertFalse(
            self.log_path.with_name(self.log_path.name + ".3").exists()
        )
        for path in self.log_path.parent.glob("agent.jsonl*"):
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
