import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

import adaptive_profile as ap


class AdaptiveProfileStoreTests(unittest.TestCase):
    def make_path(self, directory: str) -> Path:
        return Path(directory) / "HeadMouse" / "adaptive-profile-v1.json"

    def test_atomic_round_trip_is_private_and_fixed_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_path(directory)
            store = ap.AdaptiveProfileStore(path)
            profile = ap.AdaptiveProfile()
            profile.search_engine_successes["naver"] = 7
            profile.target_distance_counts[3] = 4
            profile.action_outcomes["web_search"] = [7, 1]

            store.save(profile)

            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
            self.assertLess(path.stat().st_size, ap.PROFILE_MAX_BYTES)
            self.assertEqual(
                list(path.parent.glob(".adaptive-profile-*.tmp")),
                [],
            )
            loaded = store.load()
            self.assertEqual(loaded.search_engine_successes["naver"], 7)
            self.assertEqual(loaded.target_distance_counts[3], 4)
            self.assertEqual(loaded.action_outcomes["web_search"], [7, 1])
            self.assertIsNone(store.last_error)

            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(
                set(payload["search_engine_successes"]),
                set(ap.SUPPORTED_SEARCH_ENGINES),
            )
            self.assertNotIn("command", payload)
            self.assertNotIn("transcript", payload)
            self.assertNotIn("coordinates", payload)

    def test_flush_writes_only_when_dirty(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ap.AdaptiveProfileStore(self.make_path(directory))
            learner = ap.AdaptiveLearner.from_store(store)

            self.assertFalse(learner.flush())
            self.assertTrue(
                learner.record_search_engine(
                    "naver",
                    explicit=True,
                    success=True,
                )
            )
            self.assertTrue(learner.flush())
            self.assertFalse(learner.close())
            self.assertEqual(
                store.load().search_engine_successes["naver"],
                1,
            )

    def test_corrupt_unknown_or_unsafe_profile_fails_closed(self):
        cases = (
            b"{not-json",
            json.dumps(
                {
                    **ap.AdaptiveProfile().to_payload(),
                    "raw_transcript": "private",
                }
            ).encode("utf-8"),
        )
        for encoded in cases:
            with self.subTest(encoded=encoded[:12]):
                with tempfile.TemporaryDirectory() as directory:
                    path = self.make_path(directory)
                    path.parent.mkdir(mode=0o700)
                    path.write_bytes(encoded)
                    os.chmod(path, 0o600)
                    store = ap.AdaptiveProfileStore(path)
                    loaded = store.load()
                    self.assertEqual(
                        loaded.search_engine_successes,
                        {
                            engine: 0
                            for engine in ap.SUPPORTED_SEARCH_ENGINES
                        },
                    )
                    self.assertIsNotNone(store.last_error)

        with tempfile.TemporaryDirectory() as directory:
            path = self.make_path(directory)
            path.parent.mkdir(mode=0o700)
            path.write_text(
                json.dumps(ap.AdaptiveProfile().to_payload()),
                encoding="utf-8",
            )
            os.chmod(path, 0o644)
            store = ap.AdaptiveProfileStore(path)
            store.load()
            self.assertIsInstance(
                store.last_error,
                ap.AdaptiveProfileSecurityError,
            )

    def test_symlink_target_is_never_loaded_or_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = self.make_path(directory)
            path.parent.mkdir(mode=0o700)
            outside = base / "outside.json"
            outside.write_text("untouched", encoding="utf-8")
            path.symlink_to(outside)
            store = ap.AdaptiveProfileStore(path)

            loaded = store.load()
            self.assertIsInstance(
                store.last_error,
                ap.AdaptiveProfileSecurityError,
            )
            self.assertEqual(
                sum(loaded.search_engine_successes.values()),
                0,
            )
            with self.assertRaises(ap.AdaptiveProfileSecurityError):
                store.save(ap.AdaptiveProfile())
            self.assertEqual(outside.read_text(encoding="utf-8"), "untouched")

    def test_oversize_and_bad_counter_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_path(directory)
            path.parent.mkdir(mode=0o700)
            path.write_bytes(b"x" * 1025)
            os.chmod(path, 0o600)
            store = ap.AdaptiveProfileStore(path, max_bytes=1024)
            store.load()
            self.assertIsInstance(store.last_error, ap.AdaptiveProfileError)

        payload = ap.AdaptiveProfile().to_payload()
        payload["search_engine_successes"]["google"] = True
        with self.assertRaises(ap.AdaptiveProfileError):
            ap.AdaptiveProfile.from_payload(payload)

    def test_legacy_four_engine_profile_migrates_without_losing_counts(self):
        payload = ap.AdaptiveProfile().to_payload()
        payload["search_engine_successes"] = {
            "google": 3,
            "naver": 7,
            "daum": 2,
            "duckduckgo": 1,
        }

        migrated = ap.AdaptiveProfile.from_payload(payload)

        self.assertEqual(migrated.search_engine_successes["naver"], 7)
        self.assertEqual(migrated.search_engine_successes["bing"], 0)
        self.assertEqual(
            set(migrated.search_engine_successes),
            set(ap.SUPPORTED_SEARCH_ENGINES),
        )

    def test_partial_or_unknown_engine_catalog_fails_closed(self):
        for engine_counts in (
            {
                engine: 0
                for engine in ap.SUPPORTED_SEARCH_ENGINES[:-1]
            },
            {
                **{
                    engine: 0
                    for engine in ap.SUPPORTED_SEARCH_ENGINES
                },
                "unknown": 1,
            },
        ):
            with self.subTest(keys=tuple(engine_counts)):
                payload = ap.AdaptiveProfile().to_payload()
                payload["search_engine_successes"] = engine_counts
                with self.assertRaises(ap.AdaptiveProfileError):
                    ap.AdaptiveProfile.from_payload(payload)


class SearchPreferenceTests(unittest.TestCase):
    def test_preference_requires_five_explicit_successes_and_seventy_percent(self):
        learner = ap.AdaptiveLearner()
        for _ in range(4):
            learner.record_search_engine(
                "naver",
                explicit=True,
                success=True,
            )
        self.assertEqual(
            learner.preferred_search_engine("duckduckgo"),
            "duckduckgo",
        )

        learner.record_search_engine(
            "naver",
            explicit=True,
            success=True,
        )
        self.assertEqual(learner.preferred_search_engine(), "naver")

        for _ in range(2):
            learner.record_search_engine(
                "google",
                explicit=True,
                success=True,
            )
        self.assertEqual(
            learner.preferred_search_engine("duckduckgo"),
            "naver",
        )
        learner.record_search_engine(
            "google",
            explicit=True,
            success=True,
        )
        self.assertEqual(
            learner.preferred_search_engine("duckduckgo"),
            "duckduckgo",
        )

    def test_new_provider_can_be_learned_as_default(self):
        for engine in ap.SUPPORTED_SEARCH_ENGINES:
            with self.subTest(engine=engine):
                learner = ap.AdaptiveLearner()
                for _ in range(5):
                    learner.record_search_engine(
                        engine,
                        explicit=True,
                        success=True,
                    )

                self.assertEqual(
                    learner.preferred_search_engine(),
                    engine,
                )

    def test_implicit_failed_and_unknown_searches_are_not_learned(self):
        learner = ap.AdaptiveLearner()
        self.assertFalse(
            learner.record_search_engine(
                "naver",
                explicit=False,
                success=True,
            )
        )
        self.assertFalse(
            learner.record_search_engine(
                "naver",
                explicit=True,
                success=False,
            )
        )
        self.assertFalse(
            learner.record_search_engine(
                "private engine phrase",
                explicit=True,
                success=True,
            )
        )
        self.assertEqual(
            sum(learner.profile.search_engine_successes.values()),
            0,
        )

    def test_public_learning_flags_require_exact_booleans(self):
        learner = ap.AdaptiveLearner()

        self.assertFalse(
            learner.record_search_engine(
                "naver",
                explicit="false",
                success=True,
            )
        )
        self.assertFalse(
            learner.record_search_engine(
                "naver",
                explicit=True,
                success="false",
            )
        )
        self.assertFalse(
            learner.observe_target_distance(40, success="false")
        )
        self.assertFalse(
            learner.observe_neutral_head_jitter(
                0.002,
                0.002,
                stable="false",
            )
        )
        self.assertFalse(
            learner.observe_successful_head_extent(
                0.02,
                0.02,
                success="false",
            )
        )
        self.assertFalse(
            learner.observe_head_sample(
                0.002,
                0.002,
                active="false",
                stable_neutral=True,
            )
        )
        self.assertFalse(
            learner.observe_head_sample(
                0.002,
                0.002,
                active=True,
                stable_neutral="false",
            )
        )
        self.assertFalse(
            learner.observe_head_sample(
                0.02,
                0.02,
                active=True,
                purposeful_success="false",
            )
        )
        self.assertEqual(
            sum(learner.profile.search_engine_successes.values()),
            0,
        )
        self.assertEqual(
            sum(learner.profile.target_distance_counts),
            0,
        )
        self.assertEqual(sum(learner.profile.head_jitter_x_counts), 0)
        self.assertEqual(
            sum(
                sum(counts)
                for counts in learner.profile.head_extent_counts.values()
            ),
            0,
        )

    def test_search_counter_and_session_are_bounded(self):
        profile = ap.AdaptiveProfile()
        profile.search_engine_successes["naver"] = ap.MAX_COUNTER
        profile.search_engine_successes["google"] = 10
        learner = ap.AdaptiveLearner(profile)
        learner.record_search_engine(
            "naver",
            explicit=True,
            success=True,
        )
        self.assertEqual(
            profile.search_engine_successes["naver"],
            ap.MAX_COUNTER // 2 + 1,
        )
        self.assertEqual(profile.search_engine_successes["google"], 5)

        fresh = ap.AdaptiveLearner()
        accepted = sum(
            fresh.record_search_engine(
                "google",
                explicit=True,
                success=True,
            )
            for _ in range(ap.AdaptiveLearner.MAX_SESSION_SEARCH_EVENTS + 20)
        )
        self.assertEqual(
            accepted,
            ap.AdaptiveLearner.MAX_SESSION_SEARCH_EVENTS,
        )


class TargetDistanceTests(unittest.TestCase):
    def test_radius_uses_successful_target_p90_with_ten_pixel_step(self):
        learner = ap.AdaptiveLearner()
        for _ in range(10):
            self.assertTrue(
                learner.observe_target_distance(150, success=True)
            )
        self.assertFalse(
            learner.observe_target_distance(480, success=False)
        )
        self.assertFalse(
            learner.observe_target_distance(float("nan"), success=True)
        )

        first = learner.recommended_intent_radius(160)
        for _ in range(learner.MIN_TARGET_DISTANCE_SAMPLES):
            learner.observe_target_distance(150, success=True)
        second = learner.recommended_intent_radius(160)
        self.assertEqual(first, 170)
        self.assertEqual(second, 180)

    def test_radius_requires_evidence_and_stays_in_absolute_bounds(self):
        learner = ap.AdaptiveLearner()
        for _ in range(9):
            learner.observe_target_distance(10, success=True)
        self.assertEqual(learner.recommended_intent_radius(160), 160)
        learner.observe_target_distance(10, success=True)
        self.assertEqual(learner.recommended_intent_radius(160), 150)
        self.assertEqual(learner.recommended_intent_radius(10), 120)
        self.assertEqual(learner.recommended_intent_radius(999), 210)

    def test_radius_accumulates_steps_from_persisted_evidence_epochs(self):
        learner = ap.AdaptiveLearner()
        for _ in range(3 * ap.AdaptiveLearner.MIN_TARGET_DISTANCE_SAMPLES):
            learner.observe_target_distance(240, success=True)

        reloaded = ap.AdaptiveLearner(
            ap.AdaptiveProfile.from_payload(learner.profile.to_payload())
        )

        self.assertEqual(reloaded.recommended_intent_radius(160), 190)

    def test_radius_recommendation_caps_change_from_one_profile_load(self):
        profile = ap.AdaptiveProfile()
        profile.target_distance_counts[-1] = 4_096
        learner = ap.AdaptiveLearner(profile)

        self.assertEqual(learner.recommended_intent_radius(160), 200)
        self.assertEqual(
            learner.recommended_intent_radius(160, max_step=999),
            200,
        )
        self.assertEqual(
            learner.recommended_intent_radius(
                160,
                max_step=float("nan"),
            ),
            160,
        )

    def test_target_history_half_decays_before_new_evidence(self):
        profile = ap.AdaptiveProfile()
        profile.target_distance_counts[-1] = (
            ap.MAX_TARGET_DISTANCE_EVIDENCE
        )
        learner = ap.AdaptiveLearner(profile)

        self.assertTrue(learner.observe_target_distance(10, success=True))

        self.assertEqual(profile.target_distance_counts[-1], 128)
        self.assertEqual(profile.target_distance_counts[0], 1)
        self.assertEqual(sum(profile.target_distance_counts), 129)


class MotionLearningTests(unittest.TestCase):
    def populate_motion_evidence(self, learner: ap.AdaptiveLearner) -> None:
        for _ in range(ap.AdaptiveLearner.MIN_JITTER_SAMPLES):
            learner.observe_head_sample(
                0.008,
                0.004,
                active=True,
                stable_neutral=True,
            )
        for _ in range(ap.AdaptiveLearner.MIN_EXTENT_SAMPLES):
            learner.observe_head_sample(
                0.030,
                0.025,
                active=True,
                purposeful_success=True,
            )
            learner.observe_head_sample(
                -0.030,
                -0.040,
                active=True,
                purposeful_success=True,
            )

    def test_jitter_and_extent_produce_small_bounded_steps(self):
        learner = ap.AdaptiveLearner()
        self.populate_motion_evidence(learner)

        tuning = learner.motion_tuning()

        self.assertEqual(tuning.horizontal_deadzone, 0.021)
        self.assertEqual(tuning.vertical_deadzone, 0.011)
        self.assertLess(
            tuning.horizontal_stop_deadzone,
            tuning.horizontal_deadzone,
        )
        self.assertLess(
            tuning.vertical_stop_deadzone,
            tuning.vertical_deadzone,
        )
        self.assertEqual(tuning.vertical_gain, 1.05)
        self.assertEqual(tuning.down_gain, 1.65)
        self.assertEqual(tuning.sensitivity, 1.61)

    def test_low_jitter_never_lowers_deadzone_automatically(self):
        learner = ap.AdaptiveLearner()
        for _ in range(ap.AdaptiveLearner.MIN_JITTER_SAMPLES):
            learner.observe_neutral_head_jitter(
                0.001,
                0.001,
                stable=True,
            )

        tuning = learner.motion_tuning(
            horizontal_deadzone=0.020,
            vertical_deadzone=0.010,
        )

        self.assertEqual(tuning.horizontal_deadzone, 0.020)
        self.assertEqual(tuning.vertical_deadzone, 0.010)

    def test_deadzone_steps_accumulate_with_jitter_evidence_epochs(self):
        learner = ap.AdaptiveLearner()
        for _ in range(3 * ap.AdaptiveLearner.MIN_JITTER_SAMPLES):
            learner.observe_neutral_head_jitter(
                0.008,
                0.004,
                stable=True,
            )

        reloaded = ap.AdaptiveLearner(
            ap.AdaptiveProfile.from_payload(learner.profile.to_payload())
        )
        tuning = reloaded.motion_tuning(
            horizontal_deadzone=0.020,
            vertical_deadzone=0.010,
        )

        self.assertEqual(tuning.horizontal_deadzone, 0.023)
        self.assertEqual(tuning.vertical_deadzone, 0.012)

    def test_motion_gain_steps_accumulate_with_extent_evidence_epochs(self):
        horizontal = ap.AdaptiveLearner()
        up = ap.AdaptiveLearner()
        down = ap.AdaptiveLearner()
        for _ in range(3 * ap.AdaptiveLearner.MIN_EXTENT_SAMPLES):
            horizontal.observe_successful_head_extent(
                0.020,
                0.0,
                success=True,
            )
            up.observe_successful_head_extent(
                0.0,
                -0.020,
                success=True,
            )
            down.observe_successful_head_extent(
                0.0,
                0.020,
                success=True,
            )

        self.assertEqual(horizontal.motion_tuning().sensitivity, 1.71)
        self.assertEqual(up.motion_tuning().vertical_gain, 1.15)
        self.assertEqual(down.motion_tuning().down_gain, 1.75)

    def test_motion_recommendations_cap_effective_evidence_epochs(self):
        profile = ap.AdaptiveProfile()
        profile.head_jitter_x_counts[-1] = 4_096
        profile.head_jitter_y_counts[-1] = 4_096
        profile.head_extent_counts["left"][-1] = 4_096
        profile.head_extent_counts["right"][-1] = 4_096
        profile.head_extent_counts["up"][0] = 4_096
        profile.head_extent_counts["down"][0] = 4_096

        tuning = ap.AdaptiveLearner(profile).motion_tuning()

        self.assertEqual(tuning.horizontal_deadzone, 0.024)
        self.assertEqual(tuning.vertical_deadzone, 0.014)
        self.assertEqual(tuning.sensitivity, 1.36)
        self.assertEqual(tuning.vertical_gain, 1.20)
        self.assertEqual(tuning.down_gain, 1.80)

    def test_motion_histories_half_decay_before_new_evidence(self):
        profile = ap.AdaptiveProfile()
        profile.head_jitter_x_counts[-1] = ap.MAX_HEAD_JITTER_EVIDENCE
        profile.head_jitter_y_counts[-1] = ap.MAX_HEAD_JITTER_EVIDENCE
        profile.head_extent_counts["right"][-1] = (
            ap.MAX_HEAD_EXTENT_EVIDENCE
        )
        learner = ap.AdaptiveLearner(profile)

        self.assertTrue(
            learner.observe_neutral_head_jitter(
                0.001,
                0.001,
                stable=True,
            )
        )
        self.assertTrue(
            learner.observe_successful_head_extent(
                0.005,
                0.0,
                success=True,
            )
        )

        self.assertEqual(profile.head_jitter_x_counts[-1], 1_024)
        self.assertEqual(profile.head_jitter_x_counts[0], 1)
        self.assertEqual(profile.head_jitter_y_counts[-1], 1_024)
        self.assertEqual(profile.head_jitter_y_counts[0], 1)
        self.assertEqual(profile.head_extent_counts["right"][-1], 256)
        self.assertEqual(profile.head_extent_counts["right"][0], 1)

    def test_motion_observations_require_active_stable_or_successful_state(self):
        learner = ap.AdaptiveLearner()
        self.assertFalse(
            learner.observe_head_sample(
                0.01,
                0.01,
                active=False,
                stable_neutral=True,
                purposeful_success=True,
            )
        )
        self.assertFalse(
            learner.observe_head_sample(
                0.01,
                0.01,
                active=True,
            )
        )
        self.assertFalse(
            learner.observe_neutral_head_jitter(
                0.01,
                0.01,
                stable=False,
            )
        )
        self.assertFalse(
            learner.observe_successful_head_extent(
                0.1,
                0.1,
                success=False,
            )
        )
        self.assertFalse(
            learner.observe_successful_head_extent(
                "not a number",
                0.1,
                success=True,
            )
        )
        self.assertEqual(sum(learner.profile.head_jitter_x_counts), 0)
        self.assertTrue(
            all(
                sum(counts) == 0
                for counts in learner.profile.head_extent_counts.values()
            )
        )

    def test_motion_tuning_never_crosses_absolute_bounds(self):
        learner = ap.AdaptiveLearner()
        for _ in range(ap.AdaptiveLearner.MIN_JITTER_SAMPLES):
            learner.observe_neutral_head_jitter(
                100,
                100,
                stable=True,
            )
        for _ in range(ap.AdaptiveLearner.MIN_EXTENT_SAMPLES):
            learner.observe_successful_head_extent(
                0.00001,
                0.00001,
                success=True,
            )

        tuning = learner.motion_tuning(
            horizontal_deadzone=0.032,
            vertical_deadzone=0.018,
            vertical_gain=1.30,
            down_gain=2.20,
            sensitivity=1.90,
        )
        self.assertTrue(0.016 <= tuning.horizontal_deadzone <= 0.032)
        self.assertTrue(0.007 <= tuning.vertical_deadzone <= 0.018)
        self.assertTrue(0.85 <= tuning.vertical_gain <= 1.30)
        self.assertTrue(1.30 <= tuning.down_gain <= 2.20)
        self.assertTrue(1.30 <= tuning.sensitivity <= 1.90)


class UsageAggregateTests(unittest.TestCase):
    def test_only_allowlisted_action_and_source_categories_are_stored(self):
        learner = ap.AdaptiveLearner()
        self.assertTrue(
            learner.observe_action(
                "web_search",
                "voice",
                success=True,
            )
        )
        self.assertTrue(
            learner.observe_action(
                "drag",
                "head",
                success=False,
            )
        )
        self.assertFalse(
            learner.observe_action(
                "opened /Users/name/secret.txt",
                "voice",
                success=True,
            )
        )
        self.assertFalse(
            learner.observe_action(
                "click",
                "private transcript",
                success=True,
            )
        )
        self.assertEqual(
            learner.profile.action_outcomes["web_search"],
            [1, 0],
        )
        self.assertEqual(learner.profile.action_outcomes["drag"], [0, 1])
        self.assertEqual(learner.profile.source_outcomes["voice"], [1, 0])
        self.assertEqual(learner.profile.source_outcomes["head"], [0, 1])

        serialized = json.dumps(
            learner.profile.to_payload(),
            ensure_ascii=False,
        )
        self.assertNotIn("secret", serialized)
        self.assertNotIn("/Users", serialized)
        self.assertNotIn("private transcript", serialized)

    def test_snapshot_exposes_only_bounded_runtime_values(self):
        learner = ap.AdaptiveLearner()
        snapshot = learner.snapshot(
            fallback_search_engine="duckduckgo",
            intent_radius=160,
            horizontal_deadzone=0.020,
            vertical_deadzone=0.010,
            vertical_gain=1.0,
            down_gain=1.6,
            sensitivity=1.56,
        )
        self.assertEqual(snapshot.search_engine, "duckduckgo")
        self.assertEqual(snapshot.intent_radius, 160)
        self.assertEqual(snapshot.motion.horizontal_deadzone, 0.020)
        self.assertEqual(snapshot.motion.vertical_deadzone, 0.010)

    def test_planner_hints_require_reliable_allowlisted_evidence(self):
        learner = ap.AdaptiveLearner()
        for _ in range(4):
            self.assertTrue(
                learner.observe_action(
                    "web_search",
                    "agent",
                    success=True,
                )
            )
        hints = learner.planner_hints()
        self.assertEqual(hints["default_search_engine"], "google")
        self.assertEqual(
            hints["reliable_actions"][0]["action"],
            "web_search",
        )
        self.assertEqual(
            hints["reliable_sources"][0]["source"],
            "agent",
        )
        serialized = json.dumps(hints, ensure_ascii=False)
        self.assertNotIn("/Users", serialized)
        self.assertLess(len(serialized.encode("utf-8")), 2048)


if __name__ == "__main__":
    unittest.main()
