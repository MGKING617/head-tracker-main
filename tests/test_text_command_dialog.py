import importlib
import threading
import unittest
from unittest import mock

import text_command_dialog as dialog


class FakeBackend:
    def __init__(self, response=None, error=None, before_return=None):
        self.response = response
        self.error = error
        self.before_return = before_return
        self.calls = []

    def run_modal(self, spec, cancel_requested=None):
        self.calls.append((spec, cancel_requested))
        if self.error is not None:
            raise self.error
        if self.before_return is not None:
            self.before_return()
        return self.response


class TextCommandDialogTests(unittest.TestCase):
    def test_accept_returns_trimmed_command_and_korean_spec(self):
        backend = FakeBackend(
            dialog.TextCommandDialogResponse(True, "  파일 열어줘  ")
        )

        result = dialog.show_text_command_dialog(backend)

        self.assertEqual(result, "파일 열어줘")
        self.assertEqual(len(backend.calls), 1)
        spec, cancel_requested = backend.calls[0]
        self.assertIsNone(cancel_requested)
        self.assertEqual(spec.title, "텍스트 명령")
        self.assertEqual(spec.execute_label, "실행")
        self.assertEqual(spec.cancel_label, "취소")
        self.assertEqual(spec.max_length, 500)

    def test_cancel_and_blank_input_return_none(self):
        cases = (
            dialog.TextCommandDialogResponse(False, "무시"),
            dialog.TextCommandDialogResponse(True, ""),
            dialog.TextCommandDialogResponse(True, " \n\t "),
            dialog.TextCommandDialogResponse(True, None),
        )
        for response in cases:
            with self.subTest(response=response):
                self.assertIsNone(
                    dialog.show_text_command_dialog(FakeBackend(response))
                )

    def test_accepted_command_is_capped_at_500_characters_after_trim(self):
        backend = FakeBackend(
            dialog.TextCommandDialogResponse(True, "  " + "가" * 520 + "  ")
        )

        result = dialog.show_text_command_dialog(backend)

        self.assertEqual(result, "가" * 500)
        self.assertEqual(len(result), dialog.MAX_COMMAND_LENGTH)

    def test_backend_exception_returns_none(self):
        backend = FakeBackend(error=RuntimeError("modal failed"))

        self.assertIsNone(dialog.show_text_command_dialog(backend))
        self.assertEqual(len(backend.calls), 1)

    def test_injected_backend_does_not_import_appkit(self):
        backend = FakeBackend(
            dialog.TextCommandDialogResponse(True, "테스트")
        )
        with mock.patch.object(
            importlib,
            "import_module",
            side_effect=AssertionError("AppKit must stay lazy"),
        ):
            result = dialog.show_text_command_dialog(backend)

        self.assertEqual(result, "테스트")

    def test_missing_appkit_returns_none(self):
        real_import = importlib.import_module

        def import_without_appkit(name, *args, **kwargs):
            if name == "AppKit":
                raise ImportError("AppKit unavailable")
            return real_import(name, *args, **kwargs)

        with mock.patch.object(
            importlib,
            "import_module",
            side_effect=import_without_appkit,
        ):
            self.assertIsNone(dialog.show_text_command_dialog())

    def test_non_main_thread_returns_none_without_showing_backend(self):
        backend = FakeBackend(
            dialog.TextCommandDialogResponse(True, "실행")
        )
        result = []

        worker = threading.Thread(
            target=lambda: result.append(
                dialog.show_text_command_dialog(backend)
            )
        )
        worker.start()
        worker.join(timeout=1.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [None])
        self.assertEqual(backend.calls, [])

    def test_pre_cancel_and_predicate_error_do_not_show_backend(self):
        for predicate in (
            lambda: True,
            lambda: (_ for _ in ()).throw(RuntimeError("gate failed")),
        ):
            backend = FakeBackend(
                dialog.TextCommandDialogResponse(True, "실행")
            )
            with self.subTest(predicate=predicate):
                self.assertIsNone(
                    dialog.show_text_command_dialog(
                        backend,
                        cancel_requested=predicate,
                    )
                )
                self.assertEqual(backend.calls, [])

    def test_cancel_race_after_accept_discards_command(self):
        cancelled = {"value": False}
        backend = FakeBackend(
            dialog.TextCommandDialogResponse(True, "실행"),
            before_return=lambda: cancelled.__setitem__("value", True),
        )

        result = dialog.show_text_command_dialog(
            backend,
            cancel_requested=lambda: cancelled["value"],
        )

        self.assertIsNone(result)
        self.assertEqual(len(backend.calls), 1)
        self.assertIsNotNone(backend.calls[0][1])

    def test_appkit_watchdog_aborts_modal_and_hides_window(self):
        cancelled = {"value": False}

        class FakeTimer:
            def __init__(self, callback):
                self.callback = callback
                self.invalidations = 0

            def invalidate(self):
                self.invalidations += 1

        class FakeTimerClass:
            timer = None

            @classmethod
            def timerWithTimeInterval_repeats_block_(
                cls, _interval, _repeats, callback
            ):
                cls.timer = FakeTimer(callback)
                return cls.timer

        class FakeRunLoop:
            additions = []

            @classmethod
            def currentRunLoop(cls):
                return cls

            @classmethod
            def addTimer_forMode_(cls, timer, mode):
                cls.additions.append((timer, mode))

        class FakeApplication:
            aborts = 0

            @classmethod
            def sharedApplication(cls):
                return cls

            @classmethod
            def activateIgnoringOtherApps_(cls, _value):
                return None

            @classmethod
            def abortModal(cls):
                cls.aborts += 1

        class FakeWindow:
            def __init__(self):
                self.hidden = 0

            def setInitialFirstResponder_(self, _field):
                return None

            def orderOut_(self, _sender):
                self.hidden += 1

        class FakeField:
            @classmethod
            def alloc(cls):
                return cls()

            def initWithFrame_(self, _frame):
                return self

            def setStringValue_(self, value):
                self.value = value

            def setPlaceholderString_(self, _value):
                return None

            def setEditable_(self, _value):
                return None

            def setSelectable_(self, _value):
                return None

            def cell(self):
                return None

            def stringValue(self):
                return "실행"

        window = FakeWindow()

        class FakeAlert:
            @classmethod
            def alloc(cls):
                return cls()

            def init(self):
                return self

            def setMessageText_(self, _value):
                return None

            def addButtonWithTitle_(self, _value):
                return None

            def setAccessoryView_(self, _value):
                return None

            def window(self):
                return window

            def runModal(self):
                cancelled["value"] = True
                FakeTimerClass.timer.callback(FakeTimerClass.timer)
                return 1000

        appkit = type(
            "FakeAppKit",
            (),
            {
                "NSAlert": FakeAlert,
                "NSTextField": FakeField,
                "NSApplication": FakeApplication,
                "NSTimer": FakeTimerClass,
                "NSRunLoop": FakeRunLoop,
                "NSModalPanelRunLoopMode": "modal",
                "NSAlertFirstButtonReturn": 1000,
            },
        )
        backend = dialog._AppKitTextCommandDialogBackend(appkit)

        response = backend.run_modal(
            dialog.TextCommandDialogSpec(),
            cancel_requested=lambda: cancelled["value"],
        )

        self.assertFalse(response.accepted)
        self.assertEqual(FakeApplication.aborts, 1)
        self.assertEqual(FakeRunLoop.additions[0][1], "modal")
        self.assertGreaterEqual(FakeTimerClass.timer.invalidations, 1)
        self.assertEqual(window.hidden, 1)


if __name__ == "__main__":
    unittest.main()
