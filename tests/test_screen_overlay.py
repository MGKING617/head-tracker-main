import math
import unittest
from unittest import mock

import screen_overlay as overlay


class PrimaryOverlayFrameTests(unittest.TestCase):
    @unittest.skipUnless(overlay.APPKIT_AVAILABLE, "macOS AppKit required")
    def test_native_overlay_level_sits_above_popup_menus(self):
        self.assertGreaterEqual(
            int(
                overlay.CGWindowLevelForKey(
                    overlay.kCGOverlayWindowLevelKey
                )
            ),
            102,
        )

    def test_center_anchor_converts_top_left_y_to_appkit_y(self):
        frame = overlay.primary_overlay_frame(
            (756, 491),
            320,
            (0, 0, 1512, 982),
            padding=12,
        )
        self.assertEqual(frame, (424.0, 159.0, 664.0, 664.0))

    def test_nonzero_appkit_screen_origin_is_preserved(self):
        frame = overlay.primary_overlay_frame(
            (100, 50),
            40,
            (-200, 80, 800, 600),
            padding=10,
        )
        self.assertEqual(frame, (-150.0, 580.0, 100.0, 100.0))

    def test_primary_edges_are_supported_without_clamping_circle(self):
        top_left = overlay.primary_overlay_frame(
            (0, 0), 40, (0, 0, 100, 80), padding=5
        )
        bottom_right = overlay.primary_overlay_frame(
            (99.999, 79.999), 40, (0, 0, 100, 80), padding=5
        )
        self.assertEqual(top_left, (-45.0, 35.0, 90.0, 90.0))
        self.assertAlmostEqual(bottom_right[0], 54.999)
        self.assertAlmostEqual(bottom_right[1], -44.999)

    def test_secondary_or_invalid_anchor_is_rejected(self):
        screen = (0, 0, 100, 80)
        for anchor in (
            (-1, 10),
            (100, 10),
            (10, -1),
            (10, 80),
            (math.nan, 10),
            (10, math.inf),
            ("bad", 10),
        ):
            with self.subTest(anchor=anchor):
                self.assertIsNone(
                    overlay.primary_overlay_frame(anchor, 40, screen)
                )

    def test_bad_geometry_configuration_raises(self):
        with self.assertRaises(ValueError):
            overlay.primary_overlay_frame((10, 10), 0, (0, 0, 100, 80))
        with self.assertRaises(ValueError):
            overlay.primary_overlay_frame((10, 10), 40, (0, 0, 0, 80))
        with self.assertRaises(ValueError):
            overlay.primary_overlay_frame(
                (10, 10), 40, (0, 0, 100, 80), padding=-1
            )


class CandidateOverlayGeometryTests(unittest.TestCase):
    def test_candidate_frame_converts_top_left_screen_to_panel_appkit(self):
        candidate = overlay.OverlayCandidate(1, (20, 10, 30, 20), "저장")
        frame = overlay.candidate_panel_frame(
            candidate,
            (50, 40),
            40,
            (0, 0, 100, 80),
            padding=5,
        )
        self.assertEqual(frame, (15.0, 55.0, 30.0, 20.0))

    def test_candidate_frame_preserves_nonzero_appkit_screen_origin(self):
        candidate = overlay.OverlayCandidate(1, (90, 40, 20, 20), "검색")
        frame = overlay.candidate_panel_frame(
            candidate,
            (100, 50),
            40,
            (-200, 80, 800, 600),
            padding=10,
        )
        self.assertEqual(frame, (40.0, 40.0, 20.0, 20.0))

    def test_candidate_frame_is_clipped_to_single_panel(self):
        candidate = overlay.OverlayCandidate(1, (90, 70, 30, 20), "가장자리")
        frame = overlay.candidate_panel_frame(
            candidate,
            (50, 40),
            40,
            (0, 0, 100, 80),
            padding=5,
        )
        self.assertEqual(frame, (85.0, 0.0, 5.0, 15.0))

    def test_candidate_outside_panel_is_not_renderable(self):
        candidate = overlay.OverlayCandidate(1, (200, 200, 20, 20), "밖")
        self.assertIsNone(
            overlay.candidate_panel_frame(
                candidate,
                (50, 40),
                40,
                (0, 0, 100, 80),
                padding=5,
            )
        )

    def test_public_candidate_sanitizes_and_bounds_label(self):
        candidate = overlay.OverlayCandidate(
            1,
            (1, 2, 3, 4),
            "  저장\n\t버튼 " + "가" * 40,
        )
        self.assertNotIn("\n", candidate.label)
        self.assertNotIn("\t", candidate.label)
        self.assertLessEqual(len(candidate.label), 28)
        self.assertEqual(candidate.bbox_screen, (1.0, 2.0, 3.0, 4.0))

    def test_public_candidate_rejects_invalid_number_or_bbox(self):
        for number in (0, 4, True, 1.0):
            with self.subTest(number=number), self.assertRaises(ValueError):
                overlay.OverlayCandidate(number, (1, 2, 3, 4), "후보")
        for bbox in (
            (1, 2, 0, 4),
            (1, 2, -1, 4),
            (1, 2, math.nan, 4),
            (1, 2, 3),
        ):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                overlay.OverlayCandidate(1, bbox, "후보")

    def test_candidate_presentation_marks_only_top_item_recommended(self):
        candidates = (
            overlay.OverlayCandidate(1, (20, 10, 20, 20), "저장"),
            overlay.OverlayCandidate(2, (50, 25, 20, 20), "공유"),
            overlay.OverlayCandidate(3, (35, 50, 20, 20), "닫기"),
        )
        presentation = overlay.overlay_presentation(
            candidates,
            (50, 40),
            40,
            (0, 0, 100, 80),
            padding=5,
        )
        self.assertEqual(presentation.mode, overlay.OverlayMode.CANDIDATES)
        self.assertEqual(
            [item.number for item in presentation.candidates],
            [1, 2, 3],
        )
        self.assertEqual(
            [item.recommended for item in presentation.candidates],
            [True, False, False],
        )
        self.assertEqual(presentation.prompt, "번호 선택 · 1 / 2 / 3")

    def test_confirmation_presentation_has_one_bound_target(self):
        presentation = overlay.overlay_presentation(
            (overlay.OverlayCandidate(1, (40, 30, 20, 20), "삭제"),),
            (50, 40),
            40,
            (0, 0, 100, 80),
            padding=5,
            confirmation=True,
            prompt="삭제 실행?  확인 / 취소",
        )
        self.assertEqual(presentation.mode, overlay.OverlayMode.CONFIRMATION)
        self.assertFalse(presentation.candidates[0].recommended)
        self.assertEqual(presentation.prompt, "삭제 실행? 확인 / 취소")

    def test_presentation_rejects_unstable_number_mapping_and_outside_item(self):
        with self.assertRaises(ValueError):
            overlay.overlay_presentation(
                (
                    overlay.OverlayCandidate(1, (20, 10, 20, 20), "하나"),
                    overlay.OverlayCandidate(3, (40, 30, 20, 20), "셋"),
                ),
                (50, 40),
                40,
                (0, 0, 100, 80),
                padding=5,
            )
        with self.assertRaises(ValueError):
            overlay.overlay_presentation(
                (overlay.OverlayCandidate(1, (200, 200, 20, 20), "밖"),),
                (50, 40),
                40,
                (0, 0, 100, 80),
                padding=5,
            )


class FakeBackend:
    def __init__(self, side, padding, *, fail_move=False, fail_presentation=False):
        self.side = side
        self.padding = padding
        self.fail_move = fail_move
        self.fail_presentation = fail_presentation
        self._window_number = 77
        self.window_number_reads = 0
        self.frames = []
        self.presentations = []
        self.show_count = 0
        self.hide_count = 0
        self.close_count = 0

    @property
    def window_number(self):
        self.window_number_reads += 1
        return self._window_number

    def set_frame(self, frame):
        if self.fail_move:
            raise RuntimeError("move failed")
        self.frames.append(frame)

    def set_presentation(self, presentation):
        if self.fail_presentation:
            raise RuntimeError("presentation failed")
        self.presentations.append(presentation)

    def show(self):
        self.show_count += 1

    def hide(self):
        self.hide_count += 1

    def close(self):
        self.close_count += 1


class ScreenRadiusOverlayLifecycleTests(unittest.TestCase):
    def make_overlay(self, *, fail_move=False, fail_presentation=False):
        created = []

        def factory(side, padding):
            backend = FakeBackend(
                side,
                padding,
                fail_move=fail_move,
                fail_presentation=fail_presentation,
            )
            created.append(backend)
            return backend

        instance = overlay.ScreenRadiusOverlay(
            40,
            screen_frame=(0, 0, 100, 80),
            padding=5,
            backend_factory=factory,
        )
        return instance, created[0]

    def test_update_is_caller_driven_and_window_number_is_exposed(self):
        instance, backend = self.make_overlay()
        self.assertTrue(instance.available)
        self.assertFalse(instance.visible)
        self.assertEqual(instance.window_number, 77)
        self.assertEqual(instance.window_number, 77)
        self.assertEqual(backend.window_number_reads, 1)
        self.assertEqual((backend.side, backend.padding), (90.0, 5.0))

        self.assertTrue(instance.update((20, 10)))
        self.assertEqual(backend.frames, [(-25.0, 25.0, 90.0, 90.0)])
        self.assertEqual(
            backend.presentations[-1].mode,
            overlay.OverlayMode.RADIUS,
        )
        self.assertEqual(backend.show_count, 1)
        self.assertTrue(instance.visible)

        # No timer or cursor polling moves the panel between explicit calls.
        self.assertEqual(len(backend.frames), 1)
        self.assertTrue(instance.update((30, 10)))
        self.assertEqual(len(backend.frames), 2)
        self.assertEqual(backend.show_count, 1)

    def test_outside_primary_hides_and_reentry_shows(self):
        instance, backend = self.make_overlay()
        self.assertTrue(instance.update((20, 10)))
        self.assertFalse(instance.update((150, 10)))
        self.assertEqual(backend.hide_count, 1)
        self.assertFalse(instance.visible)

        self.assertTrue(instance.update((30, 10)))
        self.assertEqual(backend.show_count, 2)
        self.assertTrue(instance.visible)

    def test_hide_and_close_are_idempotent(self):
        instance, backend = self.make_overlay()
        instance.update((20, 10))
        instance.hide()
        instance.hide()
        self.assertEqual(backend.hide_count, 1)

        instance.update((20, 10))
        instance.close()
        instance.close()
        self.assertEqual(backend.hide_count, 2)
        self.assertEqual(backend.close_count, 1)
        self.assertFalse(instance.available)
        self.assertIsNone(instance.window_number)
        self.assertFalse(instance.update((20, 10)))

    def test_backend_failure_degrades_to_unavailable_and_closes(self):
        instance, backend = self.make_overlay(fail_move=True)
        self.assertFalse(instance.update((20, 10)))
        self.assertFalse(instance.available)
        self.assertEqual(backend.close_count, 1)
        self.assertIn("move failed", instance.error)

    def test_candidate_and_confirmation_modes_reuse_same_visible_panel(self):
        instance, backend = self.make_overlay()
        candidates = (
            overlay.OverlayCandidate(1, (20, 10, 20, 20), "저장"),
            overlay.OverlayCandidate(2, (50, 25, 20, 20), "공유"),
            overlay.OverlayCandidate(3, (35, 50, 20, 20), "닫기"),
        )
        self.assertTrue(instance.show_candidates((50, 40), candidates))
        self.assertEqual(instance.window_number, 77)
        self.assertEqual(backend.show_count, 1)
        self.assertEqual(instance.presentation.mode, overlay.OverlayMode.CANDIDATES)
        self.assertEqual(backend.presentations[-1], instance.presentation)

        self.assertTrue(
            instance.show_confirmation(
                (50, 40),
                overlay.OverlayCandidate(1, (40, 30, 20, 20), "삭제"),
            )
        )
        self.assertEqual(instance.window_number, 77)
        self.assertEqual(backend.show_count, 1)
        self.assertEqual(instance.presentation.mode, overlay.OverlayMode.CONFIRMATION)

    def test_prompt_has_no_internal_ttl_and_clears_only_on_caller_request(self):
        instance, backend = self.make_overlay()
        self.assertTrue(
            instance.show_candidates(
                (50, 40),
                (overlay.OverlayCandidate(1, (40, 30, 20, 20), "저장"),),
            )
        )
        prompt_state = instance.presentation
        self.assertEqual(instance.presentation, prompt_state)
        self.assertEqual(len(backend.presentations), 1)

        self.assertTrue(instance.clear_prompt())
        self.assertEqual(instance.presentation.mode, overlay.OverlayMode.RADIUS)
        self.assertEqual(backend.show_count, 1)
        self.assertEqual(backend.hide_count, 0)

    def test_invalid_candidate_prompt_fails_closed_and_hides_visible_panel(self):
        instance, backend = self.make_overlay()
        self.assertTrue(instance.update((50, 40)))
        malformed_numbers = (
            overlay.OverlayCandidate(1, (20, 10, 20, 20), "하나"),
            overlay.OverlayCandidate(3, (40, 30, 20, 20), "셋"),
        )
        self.assertFalse(instance.show_candidates((50, 40), malformed_numbers))
        self.assertFalse(instance.visible)
        self.assertEqual(backend.hide_count, 1)
        self.assertIn("ordered consecutively", instance.error)

    def test_presentation_backend_failure_closes_overlay(self):
        instance, backend = self.make_overlay(fail_presentation=True)
        self.assertFalse(instance.update((20, 10)))
        self.assertFalse(instance.available)
        self.assertEqual(backend.close_count, 1)
        self.assertIn("presentation failed", instance.error)

    def test_missing_appkit_is_gracefully_unavailable_without_gui(self):
        with (
            mock.patch.object(overlay, "APPKIT_AVAILABLE", False),
            mock.patch.object(
                overlay, "APPKIT_IMPORT_ERROR", ImportError("no AppKit")
            ),
        ):
            instance = overlay.ScreenRadiusOverlay(40)
        self.assertFalse(instance.available)
        self.assertFalse(instance.visible)
        self.assertIsNone(instance.window_number)
        self.assertIn("no AppKit", instance.error)
        instance.hide()
        instance.close()
        instance.close()


class StatusOverlayGeometryTests(unittest.TestCase):
    def test_top_right_frame_uses_visible_screen_coordinates(self):
        self.assertEqual(
            overlay.top_right_status_frame(
                (0, 0, 1000, 800),
                (300, 76),
                margin=16,
            ),
            (684.0, 708.0, 300.0, 76.0),
        )
        self.assertEqual(
            overlay.top_right_status_frame(
                (-200, 80, 800, 600),
                (300, 76),
                margin=20,
            ),
            (280.0, 584.0, 300.0, 76.0),
        )

    def test_small_screen_fits_panel_inside_visible_frame(self):
        frame = overlay.top_right_status_frame(
            (0, 0, 220, 90),
            (300, 76),
            margin=8,
        )
        self.assertEqual(frame, (8.0, 8.0, 204.0, 74.0))

    def test_status_copy_is_bounded_and_control_char_free(self):
        presentation = overlay.StatusOverlayPresentation(
            "  드래그\n모드  " + "가" * 40,
            "  눈썹\t0.5초  " + "나" * 100,
            (255, 92, 102),
        )
        self.assertNotIn("\n", presentation.title)
        self.assertNotIn("\t", presentation.detail)
        self.assertLessEqual(len(presentation.title), 28)
        self.assertLessEqual(len(presentation.detail), 72)
        with self.assertRaises(ValueError):
            overlay.StatusOverlayPresentation("상태", accent_rgb=(1, 2, 300))


class FakeStatusBackend:
    def __init__(self, frame):
        self.frames = [frame]
        self.presentations = []
        self.show_count = 0
        self.close_count = 0
        self.window_number = 91

    def set_frame(self, frame):
        self.frames.append(frame)

    def set_presentation(self, presentation):
        self.presentations.append(presentation)

    def show(self):
        self.show_count += 1

    def close(self):
        self.close_count += 1


class StatusOverlayLifecycleTests(unittest.TestCase):
    def test_same_state_redraw_is_skipped_and_panel_stays_front(self):
        created = []

        def factory(frame):
            backend = FakeStatusBackend(frame)
            created.append(backend)
            return backend

        instance = overlay.TopRightStatusOverlay(
            screen_frame=(0, 0, 1000, 800),
            backend_factory=factory,
        )
        backend = created[0]
        state = overlay.StatusOverlayPresentation(
            "마우스 제어",
            '"Hey Dongwoo" 대기',
        )

        self.assertTrue(instance.update(state))
        self.assertTrue(instance.update(state))
        self.assertEqual(backend.show_count, 1)
        self.assertEqual(backend.presentations, [state])
        self.assertEqual(instance.window_number, 91)
        self.assertTrue(instance.visible)

        changed = overlay.StatusOverlayPresentation(
            "스크롤",
            "입 O 0.7초 · 종료",
            (255, 184, 76),
        )
        self.assertTrue(instance.update(changed))
        self.assertEqual(backend.presentations, [state, changed])

        instance.close()
        instance.close()
        self.assertEqual(backend.close_count, 1)
        self.assertFalse(instance.available)

    def test_backend_failure_degrades_without_raising(self):
        class BrokenBackend(FakeStatusBackend):
            def set_presentation(self, presentation):
                raise RuntimeError("draw failed")

        instance = overlay.TopRightStatusOverlay(
            screen_frame=(0, 0, 1000, 800),
            backend_factory=BrokenBackend,
        )
        self.assertFalse(
            instance.update(overlay.StatusOverlayPresentation("마우스 제어"))
        )
        self.assertFalse(instance.available)
        self.assertIn("draw failed", instance.error)


if __name__ == "__main__":
    unittest.main()
