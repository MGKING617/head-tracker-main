"""Offline contract tests for the iterative local Ollama computer agent.

Every boundary is injected. These tests never contact Ollama, capture the real
screen, or generate real macOS input.
"""

from __future__ import annotations

import base64
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

import computer_agent as agent
import macos_computer as mc
import ollama_computer_agent as local


PNG_DATA_URL = (
    "data:image/png;base64,"
    + base64.b64encode(b"synthetic-png").decode("ascii")
)


def make_metadata(
    width: int = 1280,
    height: int = 720,
    *,
    origin: tuple[float, float] = (0.0, 0.0),
    scale_x: float = 1.0,
    scale_y: float = 1.0,
):
    return mc.ScreenshotMetadata(
        image_pixel_width=width,
        image_pixel_height=height,
        captured_display_id=1,
        captured_display_origin=origin,
        captured_display_width_in_points=float(width) * scale_x,
        captured_display_height_in_points=float(height) * scale_y,
        scale_x=scale_x,
        scale_y=scale_y,
        source_pixel_width=width,
        source_pixel_height=height,
    )


def make_frame(digest: str, width: int = 1280, height: int = 720):
    return mc.ScreenshotFrame(
        png_data_url=PNG_DATA_URL,
        sha256=digest,
        metadata=make_metadata(width, height),
        captured_at=time.monotonic(),
    )


def make_visual_frame(
    image: np.ndarray,
    digest: str,
    *,
    metadata=None,
):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise AssertionError("test PNG encode failed")
    height, width = image.shape[:2]
    return mc.ScreenshotFrame(
        png_data_url=(
            "data:image/png;base64,"
            + base64.b64encode(encoded.tobytes()).decode("ascii")
        ),
        sha256=digest,
        metadata=metadata or make_metadata(width, height),
        captured_at=time.monotonic(),
    )


def make_config(log_path: Path, **overrides) -> agent.AgentConfig:
    values = {
        "enabled": True,
        "backend": "local",
        "api_key": "",
        "model": "qwen3-vl:test",
        "max_steps": 8,
        "max_seconds": 5.0,
        "capture_max_width": 1600,
        "capture_max_height": 1000,
        "confirmation_timeout": 1.0,
        "request_timeout": 1.0,
        "log_level": "ERROR",
        "log_path": log_path,
        "dry_run": False,
        "coordinate_diagnostic": False,
    }
    values.update(overrides)
    return agent.AgentConfig(**values)


def make_task(
    transcript: str = "파일을 열고 웹에서 내용을 검색해줘",
    task_id: str = "task-local-test",
    lifetime: float = 3.0,
) -> agent.AgentTask:
    now = time.monotonic()
    return agent.AgentTask(
        task_id=task_id,
        transcript=transcript,
        source="text",
        created_at=now,
        deadline=now + lifetime,
    )


def neutral_plan(
    task_id: str,
    step: int,
    *,
    state: str = "act",
    action_type: str = "click",
    **updates,
):
    payload = {
        "request_id": task_id,
        "step": step,
        "state": state,
        "action_type": action_type,
        "x": 0,
        "y": 0,
        "has_position": False,
        "button": "left",
        "scroll_x": 0,
        "scroll_y": 0,
        "text": "",
        "keys": [],
        "path": [],
        "seconds": 0,
        "target": "",
        "query": "",
        "url": "",
        "browser": "",
        "search_engine": "",
        "confidence": 0.95,
        "evidence": "",
        "message": "",
        "expected_change": "required" if state == "act" else "none",
    }
    if action_type in {"click", "double_click", "move"}:
        payload.update(x=300, y=200, has_position=True)
        if action_type == "move":
            payload["expected_change"] = "none"
    elif action_type == "wait":
        payload.update(seconds=0.1, expected_change="none")
    elif action_type == "type":
        payload["text"] = "검색어"
    elif action_type == "keypress":
        payload["keys"] = ["command", "l"]
    elif action_type == "scroll":
        payload["scroll_y"] = 400
    elif action_type == "drag":
        payload["path"] = [
            {"x": 100, "y": 100},
            {"x": 200, "y": 200},
        ]
    elif action_type == "activate_app":
        payload["target"] = "Safari"
    elif action_type == "web_search":
        payload.update(
            query="선글라스",
            browser="chrome",
            search_engine="google",
        )
    elif action_type == "open_url":
        payload.update(url="https://example.com", browser="default")
    elif action_type == "none":
        payload.update(
            confidence=0.95,
            evidence="현재 화면에 요청 결과가 표시됨" if state == "done" else "",
            message="완료" if state == "done" else "진행 불가",
        )
    payload.update(updates)
    return payload


def completion_payload(
    task_id: str,
    step: int,
    *,
    satisfied: bool = True,
    confidence: float = 0.95,
):
    return {
        "request_id": task_id,
        "step": step,
        "satisfied": satisfied,
        "confidence": confidence,
        "evidence": "현재 화면에 최종 결과가 보임" if satisfied else "",
        "message": "요청 완료" if satisfied else "아직 완료되지 않음",
    }


class FakeOllamaClient:
    def __init__(self, responses=()):
        self.responses = deque(responses)
        self.calls = []
        self.begin_count = 0
        self.warm_count = 0
        self.cancel_count = 0
        self.started = threading.Event()
        self.block = False
        self.cancelled = threading.Event()

    def begin_request(self):
        self.begin_count += 1
        self.cancelled.clear()

    def warm_up(self):
        self.warm_count += 1
        return True

    def chat_structured(self, *, messages, schema, timeout):
        self.calls.append(
            {"messages": messages, "schema": schema, "timeout": timeout}
        )
        self.started.set()
        if self.block:
            self.cancelled.wait(2.0)
            if self.cancelled.is_set():
                raise RuntimeError("cancelled")
        if not self.responses:
            raise AssertionError("unexpected Ollama request")
        value = self.responses.popleft()
        if isinstance(value, BaseException):
            raise value
        return value

    def cancel(self):
        self.cancel_count += 1
        self.cancelled.set()


class FakeComputer:
    def __init__(self, captures, stabilized=()):
        self.captures = deque(captures)
        self.stabilized = deque(stabilized)
        self.actions = []
        self.order = []
        self.release_count = 0
        self.last_frame = captures[-1] if captures else None

    def capture(self, *, cancel_event=None, checkpoint=None):
        if checkpoint is not None:
            checkpoint()
        self.order.append("capture")
        if self.captures:
            self.last_frame = self.captures.popleft()
        if self.last_frame is None:
            raise AssertionError("no fake frame")
        return self.last_frame

    def execute_action(self, action, *, cancel_event, checkpoint):
        checkpoint()
        self.order.append("action")
        self.actions.append(action)
        return mc.ActionExecution(
            action_type=action["type"],
            executed=True,
            dry_run=False,
        )

    def stabilize(self, *, cancel_event=None, checkpoint=None):
        if checkpoint is not None:
            checkpoint()
        self.order.append("stabilize")
        if self.stabilized:
            self.last_frame = self.stabilized.popleft()
        if self.last_frame is None:
            raise AssertionError("no stabilized fake frame")
        return mc.StabilizationResult(
            frame=self.last_frame,
            stable=True,
            captures=2,
            difference_ratio=0.0,
        )

    def release_all(self):
        self.order.append("release")
        self.release_count += 1
        return True


class LocalPlanValidationTests(unittest.TestCase):
    def test_schema_and_validator_bind_one_action_to_task_step_and_screen(self):
        task_id = "task-schema"
        schema = local.local_plan_schema(task_id, 3)
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(
            schema,
            local.local_plan_schema("another-task", 99),
        )
        self.assertNotIn("enum", schema["properties"]["request_id"])
        self.assertIn(
            "web_search", schema["properties"]["action_type"]["enum"]
        )
        pending_schema = local.local_plan_schema(
            task_id,
            3,
            allow_done=False,
        )
        self.assertNotIn(
            "done",
            pending_schema["properties"]["state"]["enum"],
        )
        self.assertEqual(
            schema["properties"]["x"]["maximum"],
            999,
        )
        self.assertEqual(
            schema["properties"]["path"]["items"]["properties"]["y"][
                "maximum"
            ],
            999,
        )

        plan = local.validate_local_plan_payload(
            neutral_plan(task_id, 3, x=1279, y=719),
            request_id=task_id,
            step=3,
            metadata=make_metadata(),
        )
        self.assertEqual(plan.action_type, "click")
        self.assertEqual(
            plan.as_computer_action(),
            {"type": "click", "x": 1279.0, "y": 719.0, "button": "left"},
        )

        outside = neutral_plan(task_id, 3, x=1280)
        with self.assertRaises(agent.AgentProtocolError):
            local.validate_local_plan_payload(
                outside,
                request_id=task_id,
                step=3,
                metadata=make_metadata(),
            )

        hidden_second_action = neutral_plan(task_id, 3, text="몰래 입력")
        with self.assertRaises(agent.AgentProtocolError):
            local.validate_local_plan_payload(
                hidden_second_action,
                request_id=task_id,
                step=3,
                metadata=make_metadata(),
            )

    def test_validator_rejects_extra_fields_bad_terminal_and_bad_keys(self):
        task_id = "task-strict"
        extra = neutral_plan(task_id, 1)
        extra["extra"] = True
        with self.assertRaises(agent.AgentProtocolError):
            local.validate_local_plan_payload(
                extra,
                request_id=task_id,
                step=1,
                metadata=make_metadata(),
            )

        bad_done = neutral_plan(
            task_id,
            1,
            state="done",
            action_type="none",
            evidence="",
        )
        with self.assertRaises(agent.AgentProtocolError):
            local.validate_local_plan_payload(
                bad_done,
                request_id=task_id,
                step=1,
                metadata=make_metadata(),
            )

        bad_key = neutral_plan(
            task_id,
            1,
            action_type="keypress",
            keys=["command", "a", "b"],
        )
        with self.assertRaises(agent.AgentProtocolError):
            local.validate_local_plan_payload(
                bad_key,
                request_id=task_id,
                step=1,
                metadata=make_metadata(),
            )

    def test_terminal_adapter_removes_only_inert_action_field_residue(self):
        task_id = "task-terminal-residue"
        dirty_terminal = neutral_plan(
            task_id,
            1,
            state="blocked",
            action_type="none",
            target="무제파일",
            query="바탕화면에서 무제파일 열어줘",
            text="실행하지 않는 설명",
            x=900,
            has_position=True,
            expected_change="required",
            message="대상 확인 불가",
        )

        normalized = local.canonicalize_terminal_plan_payload(
            dirty_terminal
        )
        plan = local.validate_local_plan_payload(
            normalized,
            request_id=task_id,
            step=1,
            metadata=make_metadata(),
        )

        self.assertEqual(plan.state, "blocked")
        self.assertEqual(plan.action_type, "none")
        self.assertEqual(plan.target, "")
        self.assertEqual(plan.query, "")
        self.assertEqual(plan.text, "")
        self.assertEqual(plan.expected_change, "none")
        self.assertEqual(dirty_terminal["target"], "무제파일")

    def test_terminal_adapter_never_hides_an_executable_action(self):
        task_id = "task-terminal-action"
        hidden_click = neutral_plan(
            task_id,
            1,
            state="blocked",
            action_type="click",
        )

        self.assertIs(
            local.canonicalize_terminal_plan_payload(hidden_click),
            hidden_click,
        )
        with self.assertRaises(agent.AgentProtocolError):
            local.validate_local_plan_payload(
                hidden_click,
                request_id=task_id,
                step=1,
                metadata=make_metadata(),
            )

    def test_action_adapter_restores_conservative_change_requirement(self):
        task_id = "task-action-change"
        unguarded_click = neutral_plan(
            task_id,
            1,
            expected_change="none",
        )

        normalized = local.canonicalize_action_plan_payload(
            unguarded_click
        )
        plan = local.validate_local_plan_payload(
            normalized,
            request_id=task_id,
            step=1,
            metadata=make_metadata(),
        )

        self.assertEqual(plan.action_type, "click")
        self.assertEqual(plan.expected_change, "required")
        self.assertEqual(unguarded_click["expected_change"], "none")

    def test_semantic_tools_are_strict_and_expose_only_validated_arguments(self):
        task_id = "task-semantic-schema"
        plan = local.validate_local_plan_payload(
            neutral_plan(task_id, 1, action_type="web_search"),
            request_id=task_id,
            step=1,
            metadata=make_metadata(),
        )
        self.assertTrue(plan.is_semantic)
        self.assertEqual(
            plan.semantic_arguments(),
            {
                "query": "선글라스",
                "browser": "chrome",
                "search_engine": "google",
            },
        )

        credential_url = neutral_plan(
            task_id,
            1,
            action_type="open_url",
            url="https://user:secret@example.com/",
        )
        with self.assertRaises(agent.AgentProtocolError):
            local.validate_local_plan_payload(
                credential_url,
                request_id=task_id,
                step=1,
                metadata=make_metadata(),
            )

    def test_semantic_app_target_must_come_from_original_task(self):
        task_id = "task-app-binding"
        plan = local.validate_local_plan_payload(
            neutral_plan(
                task_id,
                1,
                action_type="activate_app",
                target="Safari",
            ),
            request_id=task_id,
            step=1,
            metadata=make_metadata(),
        )
        task = make_task(
            "터미널 열어줘",
            task_id=task_id,
        )

        with self.assertRaises(agent.AgentProtocolError):
            local._bind_semantic_plan_to_task(task, plan)


class OllamaBackendLoopTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.log_path = Path(self.temporary.name) / "agent.jsonl"

    def make_backend(
        self,
        computer,
        client,
        *,
        semantic_tool_fn=None,
        context_fn=None,
        route_result_fn=None,
        **config_overrides,
    ):
        config = make_config(self.log_path, **config_overrides)
        logger = agent.AgentJSONLLogger(self.log_path, "ERROR")
        return local.OllamaComputerUseBackend(
            config,
            computer,
            logger,
            client=client,
            semantic_tool_fn=semantic_tool_fn,
            context_fn=context_fn,
            route_result_fn=route_result_fn,
        )

    @staticmethod
    def run_backend(backend, task):
        events = []
        result = backend.run(
            task,
            agent.TaskConfirmationManager(1.0),
            state_callback=lambda state: events.append(("state", state)),
            event_callback=lambda kind, message: events.append((kind, message)),
        )
        return result, events

    def test_production_payload_bounds_large_model_context_and_output(self):
        task = make_task(task_id="task-options")

        class PostOnlyClient:
            def __init__(self):
                self.calls = []

            def begin_request(self):
                return None

            def _post(self, path, payload, timeout):
                self.calls.append((path, payload, timeout))
                return neutral_plan(task.task_id, 1)

        client = PostOnlyClient()
        backend = self.make_backend(
            FakeComputer([make_frame("options")]),
            client,
            local_num_ctx=8192,
            local_num_predict=640,
        )

        backend._call_cancellable(
            task,
            messages=[{"role": "user", "content": "test"}],
            schema=local.local_plan_schema(task.task_id, 1),
        )

        payload = client.calls[0][1]
        self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertEqual(payload["options"]["num_predict"], 640)
        self.assertEqual(payload["options"]["temperature"], 0)

    def test_observe_act_stabilize_reobserve_and_verify_completion(self):
        task = make_task(task_id="task-loop")
        before = make_frame("before")
        after = make_frame("after")
        computer = FakeComputer(
            [before, before, after],
            stabilized=[after],
        )
        client = FakeOllamaClient(
            [
                neutral_plan(task.task_id, 1, x=400, y=300),
                neutral_plan(
                    task.task_id,
                    2,
                    state="done",
                    action_type="none",
                ),
                completion_payload(task.task_id, 2),
            ]
        )
        route_results = []
        backend = self.make_backend(
            computer,
            client,
            context_fn=lambda: {
                "active_application": "com.apple.Safari",
                "active_window": "9:44",
                "planner_hints": {
                    "preferred_browser": "chrome",
                    "preferred_search_engine": "naver",
                },
            },
            route_result_fn=lambda actions, success, context: (
                route_results.append((actions, success, context))
            ),
        )

        result, events = self.run_backend(backend, task)

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.steps, 2)
        self.assertEqual(len(computer.actions), 1)
        self.assertEqual(computer.actions[0]["type"], "click")
        self.assertEqual(
            computer.order[:5],
            ["capture", "capture", "action", "stabilize", "capture"],
        )
        self.assertEqual(len(client.calls), 3)
        self.assertIn(
            "trusted_agent_state_json=",
            client.calls[0]["messages"][1]["content"],
        )
        self.assertIn(
            '"preference_hints": {"preferred_browser": "chrome", '
            '"preferred_search_engine": "naver"}',
            client.calls[0]["messages"][1]["content"],
        )
        self.assertIn(
            "trusted_verification_state_json=",
            client.calls[2]["messages"][1]["content"],
        )
        self.assertEqual(events[0][0], "running")
        self.assertGreaterEqual(computer.release_count, 1)
        self.assertEqual(
            route_results,
            [
                (
                    ("click",),
                    True,
                    {
                        "active_application": "com.apple.Safari",
                        "active_window": "9:44",
                    },
                )
            ],
        )

    def test_pre_action_screen_change_discards_action_and_replans(self):
        task = make_task(
            "현재 화면 상태가 목표와 같은지 확인",
            task_id="task-stale",
        )
        original = make_frame("original")
        changed = make_frame("changed")
        computer = FakeComputer([original, changed, changed])
        client = FakeOllamaClient(
            [
                neutral_plan(task.task_id, 1),
                neutral_plan(
                    task.task_id,
                    2,
                    state="done",
                    action_type="none",
                ),
                completion_payload(task.task_id, 2),
            ]
        )
        backend = self.make_backend(computer, client)

        result, _ = self.run_backend(backend, task)

        self.assertEqual(result.status, "completed")
        self.assertEqual(computer.actions, [])
        second_state = client.calls[1]["messages"][1]["content"]
        self.assertIn("stale_observation_replanned", second_state)

    def test_repeated_identical_unchanged_action_is_blocked(self):
        task = make_task(task_id="task-unchanged")
        unchanged = make_frame("same")
        computer = FakeComputer(
            [unchanged, unchanged, unchanged],
            stabilized=[unchanged, unchanged],
        )
        client = FakeOllamaClient(
            [
                neutral_plan(task.task_id, 1),
                neutral_plan(task.task_id, 2),
            ]
        )
        route_results = []
        backend = self.make_backend(
            computer,
            client,
            route_result_fn=lambda actions, success, context: (
                route_results.append((actions, success, context))
            ),
        )

        with self.assertRaises(agent.AgentRepeatedActionError):
            self.run_backend(backend, task)

        self.assertEqual(len(computer.actions), 2)
        self.assertGreaterEqual(computer.release_count, 1)
        self.assertEqual(route_results[0][0], ("click", "click"))
        self.assertFalse(route_results[0][1])

    def test_completion_claim_requires_independent_verifier(self):
        task = make_task(
            "현재 화면 상태가 목표와 같은지 확인",
            task_id="task-verify",
        )
        frame = make_frame("screen")
        computer = FakeComputer([frame, frame])
        client = FakeOllamaClient(
            [
                neutral_plan(
                    task.task_id,
                    1,
                    state="done",
                    action_type="none",
                ),
                completion_payload(
                    task.task_id,
                    1,
                    satisfied=False,
                    confidence=0.9,
                ),
                neutral_plan(
                    task.task_id,
                    2,
                    state="blocked",
                    action_type="none",
                    message="아직 결과가 보이지 않음",
                ),
            ]
        )
        backend = self.make_backend(computer, client)

        result, _ = self.run_backend(backend, task)

        self.assertEqual(result.status, "blocked")
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(computer.actions, [])

    def test_validated_high_level_semantic_action_uses_callback_once(self):
        task = make_task(
            "구글에서 선글라스 검색해줘",
            task_id="task-semantic",
        )
        before = make_frame("before-search")
        after = make_frame("after-search")
        computer = FakeComputer(
            [before, before, after],
            stabilized=[after],
        )
        client = FakeOllamaClient(
            [
                neutral_plan(
                    task.task_id,
                    1,
                    action_type="web_search",
                    browser="default",
                ),
                neutral_plan(
                    task.task_id,
                    2,
                    state="done",
                    action_type="none",
                ),
                completion_payload(task.task_id, 2),
            ]
        )
        semantic_calls = []

        def semantic_tool(plan, cancel_event):
            semantic_calls.append((plan, cancel_event))
            return True, "검색 열기"

        backend = self.make_backend(
            computer,
            client,
            semantic_tool_fn=semantic_tool,
        )

        result, _ = self.run_backend(backend, task)

        self.assertEqual(result.status, "completed")
        self.assertEqual(len(semantic_calls), 1)
        self.assertEqual(semantic_calls[0][0].action_type, "web_search")
        self.assertEqual(
            semantic_calls[0][0].semantic_arguments()["query"], "선글라스"
        )
        self.assertIs(semantic_calls[0][1], task.cancel_event)
        self.assertEqual(computer.actions, [])

    def test_invalid_model_coordinate_never_reaches_input_boundary(self):
        task = make_task(task_id="task-invalid")
        frame = make_frame("frame")
        computer = FakeComputer([frame])
        client = FakeOllamaClient(
            [neutral_plan(task.task_id, 1, x=5000)]
        )
        backend = self.make_backend(computer, client)

        with self.assertRaises(agent.AgentProtocolError):
            self.run_backend(backend, task)

        self.assertEqual(computer.actions, [])
        self.assertGreaterEqual(computer.release_count, 1)

    def test_cursor_scope_crop_is_tried_first_and_coordinates_translate(self):
        task = make_task(task_id="task-cursor")
        task.admission_context = {
            "cursor_x": "200",
            "cursor_y": "150",
            "cursor_radius": "50",
        }
        image = np.zeros((300, 400, 3), dtype=np.uint8)
        frame = make_visual_frame(image, "visual")
        computer = FakeComputer([frame])
        plan_payload = neutral_plan(
            task.task_id,
            1,
            x=200,
            y=300,
        )
        client = FakeOllamaClient([plan_payload])
        backend = self.make_backend(computer, client)
        observation = backend._capture(task)

        plan = backend._plan(
            task,
            observation,
            (),
            1,
            cursor_scope=True,
        )

        state = client.calls[0]["messages"][1]["content"]
        self.assertIn('"observation_scope": "cursor_region"', state)
        self.assertIn('"coordinate_grid_width": 1000', state)
        self.assertIn('"source_image_width": 100', state)
        self.assertEqual((plan.x, plan.y), (170.0, 130.0))

    def test_model_grid_scales_points_and_drag_paths_to_image_pixels(self):
        click = local.validate_local_plan_payload(
            neutral_plan(
                "task-grid-click",
                1,
                x=500,
                y=500,
            ),
            request_id="task-grid-click",
            step=1,
            metadata=make_metadata(1000, 1000),
        )
        drag = local.validate_local_plan_payload(
            neutral_plan(
                "task-grid-drag",
                1,
                action_type="drag",
                path=[
                    {"x": 100, "y": 200},
                    {"x": 900, "y": 800},
                ],
            ),
            request_id="task-grid-drag",
            step=1,
            metadata=make_metadata(1000, 1000),
        )
        planner_image = local._PlannerImage(
            "synthetic",
            800,
            500,
        )

        pixel_click = local._scale_model_plan_to_pixels(
            click,
            planner_image,
        )
        pixel_drag = local._scale_model_plan_to_pixels(
            drag,
            planner_image,
        )

        self.assertEqual((pixel_click.x, pixel_click.y), (400.0, 250.0))
        self.assertEqual(
            pixel_drag.path,
            ((80.0, 100.0), (720.0, 400.0)),
        )

    def test_backend_plan_canonicalizes_inert_terminal_residue(self):
        task = make_task(task_id="task-terminal-backend")
        frame = make_frame("frame")
        computer = FakeComputer([frame])
        dirty = neutral_plan(
            task.task_id,
            1,
            state="blocked",
            action_type="none",
            target="무제파일",
            query=task.transcript,
            x=700,
            has_position=True,
            expected_change="required",
            message="대상 없음",
        )
        client = FakeOllamaClient([dirty])
        backend = self.make_backend(computer, client)
        observation = backend._capture(task)

        plan = backend._plan(task, observation, (), 1)

        self.assertEqual(plan.state, "blocked")
        self.assertEqual(plan.action_type, "none")
        self.assertEqual(plan.target, "")
        self.assertEqual(plan.query, "")
        self.assertEqual(computer.actions, [])

    def test_backend_rejects_done_before_an_imperative_action(self):
        task = make_task(
            "Click the visible button once.",
            task_id="task-premature-done",
        )
        frame = make_frame("frame")
        computer = FakeComputer([frame])
        client = FakeOllamaClient(
            [
                neutral_plan(
                    task.task_id,
                    1,
                    state="done",
                    action_type="none",
                )
            ]
        )
        backend = self.make_backend(computer, client)
        observation = backend._capture(task)

        with self.assertRaises(agent.AgentProtocolError):
            backend._plan(task, observation, (), 1)

        self.assertNotIn(
            "done",
            client.calls[0]["schema"]["properties"]["state"]["enum"],
        )
        self.assertEqual(computer.actions, [])

    def test_cursor_scope_uses_inverse_retina_scale(self):
        task = make_task(task_id="task-retina-cursor")
        task.admission_context = {
            "cursor_x": "200",
            "cursor_y": "150",
            "cursor_radius": "50",
        }
        image = np.zeros((600, 800, 3), dtype=np.uint8)
        metadata = make_metadata(
            800,
            600,
            scale_x=0.5,
            scale_y=0.5,
        )
        frame = make_visual_frame(
            image,
            "retina",
            metadata=metadata,
        )

        planner_image = local._planner_image(
            task,
            frame,
            cursor_scope=True,
        )

        self.assertEqual(planner_image.scope, "cursor_region")
        self.assertEqual(
            (planner_image.origin_x, planner_image.origin_y),
            (300, 200),
        )
        self.assertEqual(
            (planner_image.width, planner_image.height),
            (200, 200),
        )

    def test_missing_live_window_identity_is_not_same_target(self):
        self.assertFalse(
            local._same_active_identity(
                {
                    "active_pid": "42",
                    "active_window": "42:9",
                },
                {"active_pid": "42"},
            )
        )

    def test_keyboard_input_requires_same_focused_element(self):
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        frame = make_visual_frame(image, "focus")
        self.assertTrue(
            local._focused_input_target_is_stable(
                {"focused_element": "42:100:AXTextField"},
                {"focused_element": "42:100:AXTextField"},
                frame,
                frame,
            )
        )
        self.assertFalse(
            local._focused_input_target_is_stable(
                {"focused_element": "42:100:AXTextField"},
                {"focused_element": "42:200:AXTextField"},
                frame,
                frame,
            )
        )

    def test_dynamic_pixels_outside_target_preserve_guard_but_count_progress(self):
        before_image = np.zeros((180, 320, 3), dtype=np.uint8)
        after_image = before_image.copy()
        after_image[10:80, 220:310] = 255
        before = make_visual_frame(before_image, "before")
        after = make_visual_frame(after_image, "after")
        plan = local.validate_local_plan_payload(
            neutral_plan("task-dynamic", 1, x=60, y=90),
            request_id="task-dynamic",
            step=1,
            metadata=before.metadata,
        )

        self.assertTrue(
            local._target_region_is_stable(plan, before, after)
        )
        self.assertTrue(
            local._meaningful_visual_change(
                plan, before, after, {}, {}
            )
        )

        target_changed_image = before_image.copy()
        target_changed_image[55:125, 25:95] = 255
        target_changed = make_visual_frame(
            target_changed_image, "target-changed"
        )
        self.assertFalse(
            local._target_region_is_stable(
                plan, before, target_changed
            )
        )
        self.assertTrue(
            local._meaningful_visual_change(
                plan, before, target_changed, {}, {}
            )
        )

    def test_full_screen_fallback_does_not_discard_terminal_plan(self):
        task = make_task(
            "현재 화면 상태가 목표와 같은지 확인",
            task_id="task-crop-fallback",
        )
        task.admission_context = {
            "cursor_x": "200",
            "cursor_y": "150",
            "cursor_radius": "50",
        }
        # Synthetic PNG bytes cannot be cropped, so _planner_image correctly
        # falls back to the full screen.
        frame = make_frame("same")
        computer = FakeComputer([frame, frame])
        client = FakeOllamaClient(
            [
                neutral_plan(
                    task.task_id,
                    1,
                    state="done",
                    action_type="none",
                ),
                completion_payload(task.task_id, 1),
            ]
        )
        backend = self.make_backend(computer, client)

        result, _ = self.run_backend(backend, task)

        self.assertEqual(result.status, "completed")
        self.assertEqual(len(client.calls), 2)
        state = client.calls[0]["messages"][1]["content"]
        self.assertIn('"observation_scope": "full_screen"', state)

    def test_clarification_does_not_learn_an_unfinished_route_as_failure(self):
        task = make_task(task_id="task-clarify-route")
        before = make_frame("before")
        after = make_frame("after")
        computer = FakeComputer(
            [before, before],
            stabilized=[after],
        )
        client = FakeOllamaClient(
            [
                neutral_plan(task.task_id, 1),
                neutral_plan(
                    task.task_id,
                    2,
                    state="clarify",
                    action_type="none",
                    message="어느 항목을 선택할까요?",
                ),
            ]
        )
        route_results = []
        backend = self.make_backend(
            computer,
            client,
            route_result_fn=lambda actions, success, context: (
                route_results.append((actions, success, context))
            ),
        )

        result, _ = self.run_backend(backend, task)

        self.assertEqual(result.status, "clarify")
        self.assertEqual(route_results, [])

    def test_changed_final_frame_is_reverified_before_completion(self):
        task = make_task(
            "현재 화면 상태가 목표와 같은지 확인",
            task_id="task-final-reverify",
        )
        verified_image = np.zeros((180, 320, 3), dtype=np.uint8)
        regressed_image = np.full((180, 320, 3), 255, dtype=np.uint8)
        verified = make_visual_frame(verified_image, "verified")
        regressed = make_visual_frame(regressed_image, "regressed")
        computer = FakeComputer([verified, regressed])
        client = FakeOllamaClient(
            [
                neutral_plan(
                    task.task_id,
                    1,
                    state="done",
                    action_type="none",
                ),
                completion_payload(task.task_id, 1),
                completion_payload(
                    task.task_id,
                    1,
                    satisfied=False,
                    confidence=0.95,
                ),
                neutral_plan(
                    task.task_id,
                    2,
                    state="blocked",
                    action_type="none",
                    message="완료 화면이 사라짐",
                ),
            ]
        )
        backend = self.make_backend(computer, client)

        result, _ = self.run_backend(backend, task)

        self.assertEqual(result.status, "blocked")
        self.assertEqual(len(client.calls), 4)

    def test_task_cancel_interrupts_blocked_ollama_and_closes_client(self):
        task = make_task(task_id="task-cancel")
        frame = make_frame("frame")
        computer = FakeComputer([frame])
        client = FakeOllamaClient()
        client.block = True
        backend = self.make_backend(computer, client)
        outcome = {}

        def run():
            try:
                self.run_backend(backend, task)
            except BaseException as exc:
                outcome["error"] = exc

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(client.started.wait(1.0))
        task.cancel()
        worker.join(2.0)

        self.assertFalse(worker.is_alive())
        self.assertIsInstance(outcome.get("error"), agent.AgentCancelled)
        self.assertGreaterEqual(client.cancel_count, 1)
        self.assertGreaterEqual(computer.release_count, 1)

    def test_task_deadline_interrupts_blocked_ollama(self):
        task = make_task(task_id="task-deadline", lifetime=0.08)
        frame = make_frame("frame")
        computer = FakeComputer([frame])
        client = FakeOllamaClient()
        client.block = True
        backend = self.make_backend(computer, client)

        with self.assertRaises(agent.AgentTaskTimeout):
            self.run_backend(backend, task)

        self.assertGreaterEqual(client.cancel_count, 1)
        self.assertGreaterEqual(computer.release_count, 1)

    def test_structured_ollama_envelope_is_strictly_parsed(self):
        task = make_task(task_id="task-envelope")
        frame = make_frame("frame")
        computer = FakeComputer([frame])
        malformed = (
            '{"request_id":"task-envelope","request_id":"other",'
            '"step":1}'
        )
        client = FakeOllamaClient(
            [{"message": {"content": malformed}}]
        )
        backend = self.make_backend(computer, client)

        with self.assertRaises(agent.AgentProtocolError):
            self.run_backend(backend, task)

        self.assertEqual(computer.actions, [])


if __name__ == "__main__":
    unittest.main()
