import base64
import threading
import unittest
from dataclasses import dataclass

import cv2
import numpy as np

import computer_agent as agent
import macos_computer as mc


class FakeMouse:
    def __init__(self):
        self.events = []
        self.permission = True
        self.fail_click = False
        self.fail_press = False
        self.fail_mouse_up_once = False

    def post_event_access_allowed(self):
        return self.permission

    def move_to(self, x, y):
        self.events.append(("move", x, y))
        return True

    def click_at(self, x, y):
        self.events.append(("click", x, y))
        return not self.fail_click

    def click_at_button(self, x, y, button):
        if button == "left":
            return self.click_at(x, y)
        self.events.append(("click", x, y, button))
        return not self.fail_click

    def double_click_phase_at(self, x, y, click_state):
        self.events.append(("double", x, y, click_state))
        return True

    def mouse_down(self):
        self.events.append(("down",))
        return True

    def mouse_up(self):
        self.events.append(("up",))
        if self.fail_mouse_up_once:
            self.fail_mouse_up_once = False
            return False
        return True

    def scroll(self, ticks):
        self.events.append(("scroll", ticks))
        return True

    def press_key(self, key):
        self.events.append(("press", key))
        return not self.fail_press


class MutableDisplay:
    def __init__(self, geometry):
        self.geometry = geometry
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.geometry


def geometry(
    display_id=7,
    origin=(0.0, 0.0),
    width_points=160.0,
    height_points=90.0,
):
    return mc.DisplayGeometry(
        display_id=display_id,
        origin_x=origin[0],
        origin_y=origin[1],
        width_points=width_points,
        height_points=height_points,
    )


def png_rgb(frame):
    prefix, encoded = frame.png_data_url.split(",", 1)
    assert prefix == "data:image/png;base64"
    array = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    bgr = cv2.imdecode(array, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class MacOSComputerTests(unittest.TestCase):
    def make_computer(
        self,
        *,
        image=None,
        display=None,
        mouse=None,
        dry_run=False,
        max_image_size=(1600, 1000),
        stabilize_after_action=False,
        sleep_fn=None,
        type_text_fn=None,
        key_down_fn=None,
        key_up_fn=None,
        key_press_fn=None,
        **kwargs,
    ):
        source = (
            np.zeros((90, 160, 3), dtype=np.uint8)
            if image is None
            else image
        )
        display = display or MutableDisplay(geometry())
        mouse = mouse or FakeMouse()
        key_events = []
        typed = []
        sleeps = []

        def type_text(text, stop_event=None):
            typed.append((text, stop_event))
            return True

        computer = mc.MacOSComputer(
            mouse=mouse,
            screenshot_fn=lambda: source.copy(),
            type_text_fn=type_text_fn or type_text,
            display_info_fn=display,
            max_image_size=max_image_size,
            dry_run=dry_run,
            stabilize_after_action=stabilize_after_action,
            sleep_fn=sleep_fn or (lambda seconds: sleeps.append(seconds)),
            key_down_fn=key_down_fn
            or (lambda key: key_events.append(("down", key))),
            key_up_fn=key_up_fn
            or (lambda key: key_events.append(("up", key))),
            key_press_fn=key_press_fn
            or (lambda key: key_events.append(("press", key))),
            **kwargs,
        )
        return computer, mouse, display, key_events, typed, sleeps

    def test_capture_returns_real_lossless_png_and_redacts_repr(self):
        image = np.array(
            [
                [[255, 0, 0], [0, 255, 0]],
                [[0, 0, 255], [19, 29, 39]],
            ],
            dtype=np.uint8,
        )
        display = MutableDisplay(
            geometry(width_points=100.0, height_points=50.0)
        )
        computer, _, _, _, _, _ = self.make_computer(
            image=image,
            display=display,
            max_image_size=None,
        )

        frame = computer.capture()

        self.assertTrue(frame.png_data_url.startswith("data:image/png;base64,"))
        self.assertEqual(len(frame.sha256), 64)
        np.testing.assert_array_equal(png_rgb(frame), image)
        self.assertNotIn(base64.b64encode(image.tobytes()).decode(), repr(frame))
        self.assertIn("<redacted>", repr(frame))
        self.assertEqual(frame.as_computer_screenshot()["image_url"], frame.data_url)
        self.assertIs(computer.last_frame, frame)
        self.assertEqual(display.calls, 2)

    def test_capture_downscales_with_aspect_ratio_and_actual_scales(self):
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        display = MutableDisplay(
            geometry(
                origin=(-1280.0, 40.0),
                width_points=1280.0,
                height_points=720.0,
            )
        )
        computer, _, _, _, _, _ = self.make_computer(
            image=image,
            display=display,
            max_image_size=(160, 100),
        )

        metadata = computer.capture().metadata

        self.assertEqual(
            (metadata.image_pixel_width, metadata.image_pixel_height),
            (160, 90),
        )
        self.assertEqual(
            (metadata.source_pixel_width, metadata.source_pixel_height),
            (320, 180),
        )
        self.assertEqual(metadata.captured_display_origin, (-1280.0, 40.0))
        self.assertEqual(metadata.scale_x, 8.0)
        self.assertEqual(metadata.scale_y, 8.0)
        self.assertNotEqual(metadata.scale_x, 2.0)

    def test_capture_does_not_upscale(self):
        computer, _, _, _, _, _ = self.make_computer(
            image=np.zeros((20, 30, 3), dtype=np.uint8),
            display=MutableDisplay(
                geometry(width_points=300, height_points=200)
            ),
        )

        metadata = computer.capture().metadata

        self.assertEqual(
            (metadata.image_pixel_width, metadata.image_pixel_height),
            (30, 20),
        )

    def test_capture_rejects_display_change_during_capture(self):
        first = geometry(display_id=1)
        second = geometry(display_id=2)
        values = iter((first, second))
        computer, _, _, _, _, _ = self.make_computer(
            display=lambda: next(values)
        )

        with self.assertRaises(mc.DisplayChangedError):
            computer.capture()

    def test_capture_rejects_empty_or_non_uint8_image(self):
        for image in (
            np.empty((0, 0, 3), dtype=np.uint8),
            np.zeros((10, 10, 3), dtype=np.float32),
        ):
            with self.subTest(dtype=image.dtype, shape=image.shape):
                computer, _, _, _, _, _ = self.make_computer(image=image)
                with self.assertRaises(mc.ScreenCaptureError):
                    computer.capture()

    def test_pixel_to_logical_maps_center_and_all_four_corners(self):
        metadata = mc.ScreenshotMetadata(
            image_pixel_width=200,
            image_pixel_height=100,
            captured_display_id=9,
            captured_display_origin=(-200.0, 50.0),
            captured_display_width_in_points=100.0,
            captured_display_height_in_points=200.0,
            scale_x=0.5,
            scale_y=2.0,
            source_pixel_width=400,
            source_pixel_height=200,
        )

        expected = {
            (0, 0): (-200.0, 50.0),
            (199, 0): (-100.5, 50.0),
            (0, 99): (-200.0, 248.0),
            (199, 99): (-100.5, 248.0),
            (100, 50): (-150.0, 150.0),
        }
        for point, logical in expected.items():
            with self.subTest(point=point):
                self.assertEqual(mc.pixel_to_logical(metadata, *point), logical)
        for point in ((-1, 0), (200, 0), (0, -1), (0, 100)):
            with self.subTest(outside=point):
                with self.assertRaises(mc.CoordinateError):
                    mc.pixel_to_logical(metadata, *point)

    def test_click_maps_pixels_to_global_logical_points(self):
        display = MutableDisplay(
            geometry(
                origin=(-200.0, 50.0),
                width_points=100.0,
                height_points=200.0,
            )
        )
        computer, mouse, _, _, _, _ = self.make_computer(display=display)
        computer.capture()

        result = computer.execute_action(
            {"type": "click", "x": 80, "y": 45, "button": "left"}
        )

        self.assertEqual(result.logical_points, ((-150, 150),))
        self.assertEqual(mouse.events, [("click", -150, 150)])
        self.assertTrue(result.executed)

    def test_coordinate_action_requires_capture_and_current_display(self):
        display = MutableDisplay(geometry())
        computer, mouse, _, _, _, _ = self.make_computer(display=display)
        with self.assertRaises(mc.CoordinateError):
            computer.move(1, 1)
        self.assertEqual(mouse.events, [])

        computer.capture()
        display.geometry = geometry(display_id=99)
        with self.assertRaises(mc.DisplayChangedError):
            computer.click(1, 1)
        self.assertEqual(mouse.events, [])

    def test_typed_action_attributes_are_supported(self):
        @dataclass
        class MoveAction:
            type: str
            x: int
            y: int

        computer, mouse, _, _, _, _ = self.make_computer()
        computer.capture()

        result = computer.execute_action(MoveAction("move", 40, 30))

        self.assertEqual(result.action_type, "move")
        self.assertEqual(mouse.events, [("move", 40, 30)])

    def test_double_click_uses_native_click_states(self):
        computer, mouse, _, _, _, sleeps = self.make_computer(
            double_click_interval=0.04,
            cancellation_poll_interval=0.05,
        )
        computer.capture()

        result = computer.double_click(12, 34)

        self.assertTrue(result.executed)
        self.assertEqual(
            mouse.events,
            [
                ("double", 12, 34, 1),
                ("double", 12, 34, 2),
            ],
        )
        self.assertAlmostEqual(sum(sleeps), 0.04)

    def test_double_click_checks_cancellation_before_second_phase(self):
        stop = threading.Event()

        def stop_during_interval(_seconds):
            stop.set()

        computer, mouse, _, _, _, _ = self.make_computer(
            sleep_fn=stop_during_interval,
            double_click_interval=0.04,
        )
        computer.capture()

        with self.assertRaises(mc.ComputerCancelledError):
            computer.double_click(12, 34, cancel_event=stop)

        self.assertEqual(mouse.events, [("double", 12, 34, 1)])

    def test_non_left_double_click_is_rejected_before_input(self):
        computer, mouse, _, _, _, _ = self.make_computer()
        computer.capture()

        with self.assertRaises(mc.ActionValidationError):
            computer.double_click(12, 34, button="right")

        self.assertEqual(mouse.events, [])

    def test_drag_validates_complete_path_before_input(self):
        computer, mouse, _, _, _, _ = self.make_computer()
        computer.capture()

        with self.assertRaises(mc.CoordinateError):
            computer.drag(
                [{"x": 10, "y": 10}, {"x": 999, "y": 20}]
            )

        self.assertEqual(mouse.events, [])

    def test_non_left_drag_is_rejected_before_input(self):
        computer, mouse, _, _, _, _ = self.make_computer()
        computer.capture()

        with self.assertRaises(mc.ActionValidationError):
            computer.drag(
                [{"x": 10, "y": 10}, {"x": 20, "y": 20}],
                button="middle",
            )

        self.assertEqual(mouse.events, [])

    def test_drag_releases_button_when_cancelled_between_points(self):
        stop = threading.Event()

        class CancellingMouse(FakeMouse):
            def move_to(self, x, y):
                result = super().move_to(x, y)
                if len([event for event in self.events if event[0] == "move"]) == 2:
                    stop.set()
                return result

        mouse = CancellingMouse()
        computer, _, _, _, _, _ = self.make_computer(mouse=mouse)
        computer.capture()

        with self.assertRaises(mc.ComputerCancelledError):
            computer.drag(
                [(10, 10), (20, 20), (30, 30)],
                cancel_event=stop,
            )

        self.assertEqual(
            mouse.events,
            [
                ("move", 10, 10),
                ("down",),
                ("move", 20, 20),
                ("up",),
            ],
        )
        self.assertTrue(computer.release_all())

    def test_drag_retries_release_in_outer_cleanup_after_failure(self):
        mouse = FakeMouse()
        mouse.fail_mouse_up_once = True
        computer, _, _, _, _, _ = self.make_computer(mouse=mouse)
        computer.capture()

        with self.assertRaises(mc.ActionExecutionError):
            computer.drag([(1, 1), (2, 2)])

        self.assertEqual(mouse.events[-2:], [("up",), ("up",)])
        self.assertTrue(computer.release_all())

    def test_modifier_click_releases_key_after_input_failure(self):
        mouse = FakeMouse()
        mouse.fail_click = True
        key_events = []
        computer, _, _, _, _, _ = self.make_computer(
            mouse=mouse,
            key_down_fn=lambda key: key_events.append(("down", key)),
            key_up_fn=lambda key: key_events.append(("up", key)),
        )
        computer.capture()

        with self.assertRaises(mc.ActionExecutionError):
            computer.execute_action(
                {
                    "type": "click",
                    "x": 10,
                    "y": 10,
                    "keys": ["CMD", "SHIFT"],
                }
            )

        self.assertEqual(
            key_events,
            [
                ("down", "command"),
                ("down", "shift"),
                ("up", "shift"),
                ("up", "command"),
            ],
        )
        self.assertTrue(computer.release_all())

    def test_keypress_normalizes_aliases_and_releases_modifiers(self):
        computer, mouse, _, key_events, _, _ = self.make_computer()

        result = computer.keypress(["META", "ALT", "ARROWLEFT"])

        self.assertTrue(result.executed)
        self.assertEqual(
            key_events,
            [
                ("down", "command"),
                ("down", "option"),
                ("up", "option"),
                ("up", "command"),
            ],
        )
        self.assertEqual(mouse.events, [("press", "left")])
        self.assertEqual(mc.MacOSComputer.normalize_key("F12"), "f12")
        with self.assertRaises(mc.ActionValidationError):
            computer.keypress(["CMD", "A", "B"])

    def test_keypress_cleanup_runs_when_key_boundary_fails(self):
        mouse = FakeMouse()
        mouse.fail_press = True
        computer, _, _, key_events, _, _ = self.make_computer(mouse=mouse)

        with self.assertRaises(mc.ActionExecutionError):
            computer.keypress("CTRL+ENTER")

        self.assertEqual(
            key_events,
            [("down", "ctrl"), ("up", "ctrl")],
        )

    def test_unicode_type_uses_injected_existing_boundary(self):
        stop = threading.Event()
        computer, _, _, _, typed, _ = self.make_computer()

        result = computer.type_text("한글 입력", cancel_event=stop)

        self.assertTrue(result.executed)
        self.assertEqual(typed, [("한글 입력", stop)])
        self.assertEqual(result.detail, "5 characters")

    def test_scroll_clamps_delta_and_supports_horizontal_with_shift(self):
        computer, mouse, _, key_events, _, _ = self.make_computer(
            max_scroll_delta=160,
            scroll_pixels_per_tick=80,
        )
        computer.capture()

        result = computer.execute_action(
            {
                "type": "scroll",
                "x": 20,
                "y": 30,
                "scroll_y": 9999,
                "scroll_x": -90,
            }
        )

        self.assertTrue(result.executed)
        self.assertEqual(
            mouse.events,
            [
                ("move", 20, 30),
                ("scroll", -2),
                ("scroll", 1),
            ],
        )
        self.assertEqual(
            key_events,
            [("down", "shift"), ("up", "shift")],
        )

    def test_wait_is_bounded_and_cancellable(self):
        computer, _, _, _, _, sleeps = self.make_computer(
            max_wait_seconds=0.12,
            cancellation_poll_interval=0.05,
        )

        result = computer.wait(99)

        self.assertTrue(result.executed)
        self.assertAlmostEqual(sum(sleeps), 0.12)
        self.assertEqual(result.detail, "0.120s")

        stop = threading.Event()
        later_sleeps = []

        def stop_after_first(seconds):
            later_sleeps.append(seconds)
            stop.set()

        cancelled, _, _, _, _, _ = self.make_computer(
            sleep_fn=stop_after_first,
            max_wait_seconds=1,
        )
        with self.assertRaises(mc.ComputerCancelledError):
            cancelled.wait(1, cancel_event=stop)
        self.assertEqual(len(later_sleeps), 1)

    def test_dry_run_validates_but_generates_no_input_or_sleep(self):
        computer, mouse, _, key_events, typed, sleeps = self.make_computer(
            dry_run=True
        )
        computer.capture()

        results = (
            computer.click(10, 10),
            computer.drag([(10, 10), (20, 20)]),
            computer.scroll(100),
            computer.type_text("비밀 아님"),
            computer.keypress("CMD+A"),
            computer.wait(1),
        )

        self.assertTrue(all(result.dry_run for result in results))
        self.assertTrue(all(not result.executed for result in results))
        self.assertEqual(mouse.events, [])
        self.assertEqual(key_events, [])
        self.assertEqual(typed, [])
        self.assertEqual(sleeps, [])
        with self.assertRaises(mc.CoordinateError):
            computer.click(500, 10)

    def test_checkpoint_false_cancels_before_input(self):
        computer, mouse, _, _, _, _ = self.make_computer()
        computer.capture()

        with self.assertRaises(mc.ComputerCancelledError):
            computer.click(10, 10, checkpoint=lambda: False)

        self.assertEqual(mouse.events, [])

    def test_screenshot_action_returns_frame(self):
        computer, _, _, _, _, _ = self.make_computer()

        result = computer.execute_action({"type": "screenshot"})

        self.assertTrue(result.executed)
        self.assertEqual(result.action_type, "screenshot")
        self.assertIsNotNone(result.screenshot)
        self.assertTrue(result.screenshot.png_data_url.startswith("data:image/png"))

    def test_execute_actions_preserves_model_batch_order(self):
        computer, mouse, _, _, _, _ = self.make_computer()
        computer.capture()

        results = computer.execute_actions(
            [
                {"type": "move", "x": 1, "y": 2},
                {"type": "click", "x": 3, "y": 4},
                {"type": "keypress", "keys": ["ENTER"]},
            ]
        )

        self.assertEqual(
            mouse.events,
            [
                ("move", 1, 2),
                ("click", 3, 4),
                ("press", "enter"),
            ],
        )
        self.assertEqual(
            [result.action_type for result in results],
            ["move", "click", "keypress"],
        )

    def test_stabilize_stops_after_two_identical_real_frames(self):
        computer, _, _, _, _, sleeps = self.make_computer(
            stability_timeout=0.4,
            stability_interval=0.1,
            stability_required_frames=2,
        )

        result = computer.stabilize()

        self.assertTrue(result.stable)
        self.assertEqual(result.captures, 2)
        self.assertEqual(result.difference_ratio, 0.0)
        self.assertAlmostEqual(sum(sleeps), 0.1)
        self.assertIs(computer.last_frame, result.frame)

    def test_stabilize_is_bounded_when_every_frame_changes(self):
        counter = {"value": 0}

        def changing_capture():
            counter["value"] += 1
            return np.full(
                (10, 10, 3),
                counter["value"] * 40,
                dtype=np.uint8,
            )

        sleeps = []
        computer = mc.MacOSComputer(
            mouse=FakeMouse(),
            screenshot_fn=changing_capture,
            type_text_fn=lambda text, stop_event=None: True,
            display_info_fn=lambda: geometry(
                width_points=10,
                height_points=10,
            ),
            key_down_fn=lambda key: None,
            key_up_fn=lambda key: None,
            key_press_fn=lambda key: None,
            sleep_fn=lambda seconds: sleeps.append(seconds),
            clock=lambda: 0.0,
            stabilize_after_action=False,
            stability_timeout=0.2,
            stability_interval=0.1,
        )

        result = computer.wait_for_stable_screen()

        self.assertFalse(result.stable)
        self.assertEqual(result.captures, 3)
        self.assertAlmostEqual(sum(sleeps), 0.2)

    def test_constructor_limit_and_action_validation_fail_closed(self):
        with self.assertRaises(ValueError):
            self.make_computer(max_image_size=(0, 10))
        computer, _, _, _, _, _ = self.make_computer()
        computer.capture()
        invalid_actions = (
            {"type": "click", "x": 1, "y": 1, "button": "back"},
            {"type": "drag", "path": [(1, 1)]},
            {"type": "scroll", "scroll_y": 0, "scroll_x": 0},
            {"type": "keypress", "keys": ["CAPSLOCK"]},
            {"type": "type", "text": ""},
            {"type": "invented"},
        )
        for action in invalid_actions:
            with self.subTest(action=action["type"]):
                with self.assertRaises(
                    (mc.ActionValidationError, mc.CoordinateError)
                ):
                    computer.execute_action(action)

    def test_task_cancel_wins_before_irreversible_input_boundary(self):
        class BarrierCancellation(agent.TaskCancellationEvent):
            def __init__(self):
                super().__init__()
                self.boundary_reached = threading.Event()
                self.continue_boundary = threading.Event()

            def run_if_clear(self, action):
                self.boundary_reached.set()
                self.continue_boundary.wait(1.0)
                return super().run_if_clear(action)

        computer, mouse, _, _, _, _ = self.make_computer()
        computer.capture()
        cancellation = BarrierCancellation()
        outcome = {}

        def worker():
            try:
                computer.execute_action(
                    {"type": "click", "x": 10, "y": 20},
                    cancel_event=cancellation,
                )
            except BaseException as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        self.assertTrue(cancellation.boundary_reached.wait(1.0))
        cancellation.set()
        cancellation.continue_boundary.set()
        thread.join(1.0)

        self.assertFalse(thread.is_alive())
        self.assertIsInstance(
            outcome.get("error"), mc.ComputerCancelledError
        )
        self.assertEqual(mouse.events, [])


if __name__ == "__main__":
    unittest.main()
