import itertools
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

import agent_memory as am


def canonical_event(
    intent=am.AgentIntent.WEB_SEARCH,
    tools=(am.AgentTool.SEARCH_URL,),
    *,
    success=True,
    verified=True,
    app_context=am.AgentAppContext.UNKNOWN,
    time_bucket=am.AgentTimeBucket.ANY,
):
    return am.CanonicalAgentEvent(
        intent=intent,
        tools=tools,
        success=success,
        verified=verified,
        app_context=app_context,
        time_bucket=time_bucket,
    )


def route_combinations():
    for intent, app_context, time_bucket, tool in itertools.product(
        tuple(am.AgentIntent),
        tuple(am.AgentAppContext),
        tuple(am.AgentTimeBucket),
        tuple(am.AgentTool),
    ):
        yield intent, app_context, time_bucket, (tool,)


class CanonicalBoundaryTests(unittest.TestCase):
    def test_event_accepts_only_fixed_enums_and_no_arguments(self):
        event = canonical_event(
            app_context=am.AgentAppContext.BROWSER,
            time_bucket=am.AgentTimeBucket.WEEKDAY_MORNING,
        )
        self.assertEqual(event.intent, am.AgentIntent.WEB_SEARCH)
        self.assertEqual(event.tools, (am.AgentTool.SEARCH_URL,))
        self.assertEqual(
            set(event.__dataclass_fields__),
            {
                "intent",
                "tools",
                "success",
                "verified",
                "app_context",
                "time_bucket",
            },
        )

        invalid = (
            dict(intent="web_search"),
            dict(tools=("search_url",)),
            dict(tools=[am.AgentTool.SEARCH_URL]),
            dict(success=1),
            dict(verified=1),
            dict(app_context="browser"),
            dict(time_bucket="weekday_morning"),
        )
        for override in invalid:
            with self.subTest(override=override):
                values = {
                    "intent": am.AgentIntent.WEB_SEARCH,
                    "tools": (am.AgentTool.SEARCH_URL,),
                    "success": True,
                    "verified": True,
                    "app_context": am.AgentAppContext.UNKNOWN,
                    "time_bucket": am.AgentTimeBucket.ANY,
                    **override,
                }
                with self.assertRaises((TypeError, ValueError)):
                    am.CanonicalAgentEvent(**values)

    def test_empty_or_oversized_tool_path_is_rejected(self):
        for tools in (
            (),
            tuple(am.AgentTool)[: am.MAX_ROUTE_STEPS + 1],
        ):
            with self.subTest(tools=tools):
                with self.assertRaises(ValueError):
                    canonical_event(tools=tools)

    def test_profile_schema_rejects_raw_or_unknown_fields(self):
        payload = am.AgentMemoryProfile().to_payload()
        payload["transcript"] = "private command"
        with self.assertRaises(am.AgentMemoryError):
            am.AgentMemoryProfile.from_payload(payload)

        route = am.RouteStats(
            am.AgentIntent.OPEN_ITEM,
            (am.AgentTool.FINDER_OPEN,),
        ).to_payload()
        route["query"] = "secret-file.pdf"
        payload = am.AgentMemoryProfile(
            routes=[
                am.RouteStats(
                    am.AgentIntent.OPEN_ITEM,
                    (am.AgentTool.FINDER_OPEN,),
                )
            ]
        ).to_payload()
        payload["routes"][0] = route
        with self.assertRaises(am.AgentMemoryError):
            am.AgentMemoryProfile.from_payload(payload)

    def test_payload_contains_no_content_or_exact_time_fields(self):
        learner = am.AgentMemoryLearner()
        learner.observe(
            canonical_event(
                intent=am.AgentIntent.OPEN_ITEM,
                tools=(
                    am.AgentTool.SCREEN_OBSERVE,
                    am.AgentTool.ACCESSIBILITY_ACTION,
                ),
                app_context=am.AgentAppContext.FINDER,
                time_bucket=am.AgentTimeBucket.WEEKEND_AFTERNOON,
            )
        )
        payload = learner.profile.to_payload()
        serialized = json.dumps(payload, ensure_ascii=False)
        forbidden = (
            "transcript",
            "query",
            "filename",
            "file_name",
            "window_title",
            "url",
            "coordinate",
            "timestamp",
            "/Users/",
        )
        for token in forbidden:
            self.assertNotIn(token, serialized)


class LearnerTests(unittest.TestCase):
    def test_only_verified_events_are_aggregated(self):
        learner = am.AgentMemoryLearner()
        self.assertFalse(
            learner.observe(canonical_event(success=True, verified=False))
        )
        self.assertEqual(learner.profile.routes, [])
        self.assertFalse(learner.dirty)

        self.assertTrue(
            learner.observe(canonical_event(success=False, verified=True))
        )
        self.assertEqual(len(learner.profile.routes), 1)
        self.assertEqual(learner.profile.routes[0].successes, 0)
        self.assertEqual(learner.profile.routes[0].failures, 1)

    def test_repeated_route_aggregates_and_decays_at_evidence_bound(self):
        learner = am.AgentMemoryLearner()
        event = canonical_event()
        for _ in range(am.MAX_ROUTE_EVIDENCE):
            self.assertTrue(learner.observe(event))
        route = learner.profile.routes[0]
        self.assertEqual(route.successes, am.MAX_ROUTE_EVIDENCE)

        self.assertTrue(learner.observe(event))
        self.assertEqual(route.successes, am.MAX_ROUTE_EVIDENCE // 2 + 1)
        self.assertEqual(route.failures, 0)
        self.assertLessEqual(route.evidence, am.MAX_ROUTE_EVIDENCE)

    def test_capacity_evicts_weakest_oldest_route(self):
        learner = am.AgentMemoryLearner()
        combinations = iter(route_combinations())
        first = next(combinations)
        weak_event = canonical_event(
            intent=first[0],
            app_context=first[1],
            time_bucket=first[2],
            tools=first[3],
            success=False,
        )
        learner.observe(weak_event)
        weak_key = learner.profile.routes[0].key

        while len(learner.profile.routes) < am.MAX_ROUTES:
            intent, app_context, time_bucket, tools = next(combinations)
            event = canonical_event(
                intent=intent,
                tools=tools,
                app_context=app_context,
                time_bucket=time_bucket,
            )
            if (
                event.intent.value,
                event.app_context.value,
                event.time_bucket.value,
                tuple(tool.value for tool in event.tools),
            ) == weak_key:
                continue
            learner.observe(event)

        intent, app_context, time_bucket, tools = next(combinations)
        learner.observe(
            canonical_event(
                intent=intent,
                tools=tools,
                app_context=app_context,
                time_bucket=time_bucket,
            )
        )

        self.assertEqual(len(learner.profile.routes), am.MAX_ROUTES)
        self.assertNotIn(weak_key, {route.key for route in learner.profile.routes})

    def test_planner_hints_are_confident_contextual_distinct_and_bounded(self):
        learner = am.AgentMemoryLearner()
        context = {
            "app_context": am.AgentAppContext.BROWSER,
            "time_bucket": am.AgentTimeBucket.WEEKDAY_MORNING,
        }
        paths = (
            (am.AgentTool.SEARCH_URL,),
            (am.AgentTool.BROWSER_OPEN, am.AgentTool.SEARCH_URL),
            (am.AgentTool.COMPUTER_USE,),
            (
                am.AgentTool.SCREEN_OBSERVE,
                am.AgentTool.POINTER_CLICK,
                am.AgentTool.TEXT_INPUT,
            ),
        )
        for index, tools in enumerate(paths):
            for _ in range(3 + index):
                learner.observe(canonical_event(tools=tools, **context))

        # A generic route with more evidence must not outrank an exact-context
        # route merely because it is older or more frequent.
        generic_path = (
            am.AgentTool.APPKIT_ACTIVATE,
            am.AgentTool.SEARCH_URL,
        )
        for _ in range(10):
            learner.observe(canonical_event(tools=generic_path))

        hints = learner.planner_hints(
            am.AgentIntent.WEB_SEARCH,
            **context,
        )
        self.assertEqual(len(hints), am.MAX_PLANNER_HINTS)
        self.assertLessEqual(
            len(hints.to_json().encode("utf-8")),
            am.MAX_PLANNER_HINT_BYTES,
        )
        self.assertTrue(
            all(hint.context_specificity == 2 for hint in hints)
        )
        self.assertEqual(len({hint.tools for hint in hints}), len(hints))
        self.assertEqual(
            set(hints.to_payload()),
            {"routes"},
        )

    def test_low_evidence_and_low_success_routes_are_not_hints(self):
        learner = am.AgentMemoryLearner()
        learner.observe(canonical_event(success=True))
        self.assertEqual(
            len(learner.planner_hints(am.AgentIntent.WEB_SEARCH)),
            0,
        )
        learner.observe(canonical_event(success=False))
        learner.observe(canonical_event(success=False))
        learner.observe(canonical_event(success=True))
        self.assertEqual(
            len(learner.planner_hints(am.AgentIntent.WEB_SEARCH)),
            0,
        )

    def test_duplicate_tool_paths_are_collapsed_to_best_context(self):
        learner = am.AgentMemoryLearner()
        tools = (am.AgentTool.SEARCH_URL,)
        for _ in range(3):
            learner.observe(canonical_event(tools=tools))
            learner.observe(
                canonical_event(
                    tools=tools,
                    app_context=am.AgentAppContext.BROWSER,
                )
            )
        hints = learner.planner_hints(
            am.AgentIntent.WEB_SEARCH,
            app_context=am.AgentAppContext.BROWSER,
        )
        self.assertEqual(len(hints), 1)
        self.assertEqual(hints.routes[0].context_specificity, 1)

    def test_context_hints_can_span_intents_without_user_content(self):
        learner = am.AgentMemoryLearner()
        for intent, tools in (
            (am.AgentIntent.WEB_SEARCH, (am.AgentTool.SEARCH_URL,)),
            (am.AgentIntent.ACTIVATE_APP, (am.AgentTool.APPKIT_ACTIVATE,)),
        ):
            for _ in range(3):
                learner.record_route(
                    intent,
                    tools,
                    success=True,
                    verified=True,
                    app_context=am.AgentAppContext.BROWSER,
                )
        hints = learner.planner_hints_for_context(
            app_context=am.AgentAppContext.BROWSER,
        )
        self.assertEqual(
            {hint.intent for hint in hints},
            {am.AgentIntent.WEB_SEARCH, am.AgentIntent.ACTIVATE_APP},
        )
        self.assertLessEqual(
            len(hints.to_json().encode("utf-8")),
            am.MAX_PLANNER_HINT_BYTES,
        )

    def test_flush_only_writes_dirty_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "HeadMouse" / "agent-memory-v1.json"
            store = am.AgentMemoryStore(path)
            learner = am.AgentMemoryLearner.from_store(store)
            self.assertFalse(learner.flush())
            learner.observe(canonical_event())
            self.assertTrue(learner.flush())
            self.assertFalse(learner.close())
            self.assertEqual(store.load().routes[0].successes, 1)


class ProfileValidationTests(unittest.TestCase):
    def test_duplicate_routes_and_unknown_enums_fail_closed(self):
        route = am.RouteStats(
            am.AgentIntent.WEB_SEARCH,
            (am.AgentTool.SEARCH_URL,),
        ).to_payload()
        payload = {
            "schema_version": am.MEMORY_SCHEMA_VERSION,
            "epoch": 0,
            "routes": [route, dict(route)],
        }
        with self.assertRaises(am.AgentMemoryError):
            am.AgentMemoryProfile.from_payload(payload)

        for field, value in (
            ("intent", "invented_intent"),
            ("app_context", "private-app-name"),
            ("time_bucket", "2026-07-24T12:34:56"),
        ):
            bad_route = dict(route)
            bad_route[field] = value
            payload["routes"] = [bad_route]
            with self.subTest(field=field):
                with self.assertRaises(am.AgentMemoryError):
                    am.AgentMemoryProfile.from_payload(payload)

    def test_full_capacity_profile_remains_below_64_kib(self):
        routes = []
        for intent, app_context, time_bucket, tools in itertools.islice(
            route_combinations(),
            am.MAX_ROUTES,
        ):
            routes.append(
                am.RouteStats(
                    intent=intent,
                    tools=(
                        tools[0],
                        am.AgentTool.SCREEN_OBSERVE,
                        am.AgentTool.ACCESSIBILITY_ACTION,
                        am.AgentTool.POINTER_CLICK,
                        am.AgentTool.WAIT,
                        am.AgentTool.COMPUTER_USE,
                    ),
                    app_context=app_context,
                    time_bucket=time_bucket,
                    successes=am.MAX_COUNTER,
                    failures=am.MAX_COUNTER,
                    last_epoch=am.MAX_COUNTER,
                )
            )
        profile = am.AgentMemoryProfile(epoch=am.MAX_COUNTER, routes=routes)
        encoded = (
            json.dumps(
                profile.to_payload(),
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        self.assertLessEqual(len(encoded), am.MEMORY_MAX_BYTES)
        self.assertEqual(
            len(am.AgentMemoryProfile.from_payload(profile.to_payload()).routes),
            am.MAX_ROUTES,
        )

    def test_counter_epoch_and_route_count_bounds_are_enforced(self):
        base = am.AgentMemoryProfile().to_payload()
        for epoch in (True, -1, am.MAX_COUNTER + 1):
            payload = dict(base, epoch=epoch)
            with self.subTest(epoch=epoch):
                with self.assertRaises(am.AgentMemoryError):
                    am.AgentMemoryProfile.from_payload(payload)

        route = am.RouteStats(
            am.AgentIntent.WEB_SEARCH,
            (am.AgentTool.SEARCH_URL,),
        ).to_payload()
        base["routes"] = [
            {
                **route,
                "time_bucket": bucket.value,
                "app_context": app.value,
            }
            for app, bucket in itertools.islice(
                itertools.product(
                    tuple(am.AgentAppContext),
                    tuple(am.AgentTimeBucket),
                ),
                am.MAX_ROUTES + 1,
            )
        ]
        with self.assertRaises(am.AgentMemoryError):
            am.AgentMemoryProfile.from_payload(base)


class PrivateStoreTests(unittest.TestCase):
    def make_path(self, directory):
        return Path(directory) / "HeadMouse" / "agent-memory-v1.json"

    def test_atomic_round_trip_uses_private_modes_and_no_temp_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_path(directory)
            store = am.AgentMemoryStore(path)
            learner = am.AgentMemoryLearner(store=store)
            for _ in range(3):
                learner.observe(canonical_event())

            self.assertTrue(learner.flush())

            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
            self.assertLessEqual(path.stat().st_size, am.MEMORY_MAX_BYTES)
            self.assertEqual(
                list(path.parent.glob(".agent-memory-*.tmp")),
                [],
            )
            loaded = store.load()
            self.assertEqual(loaded.routes[0].successes, 3)
            self.assertIsNone(store.last_error)

    def test_corrupt_unknown_oversized_or_permissive_memory_fails_closed(self):
        cases = (
            b"{not-json",
            json.dumps(
                {
                    **am.AgentMemoryProfile().to_payload(),
                    "command": "private",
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
                    store = am.AgentMemoryStore(path)
                    self.assertEqual(store.load().routes, [])
                    self.assertIsNotNone(store.last_error)

        with tempfile.TemporaryDirectory() as directory:
            path = self.make_path(directory)
            path.parent.mkdir(mode=0o700)
            path.write_bytes(b"x" * 1025)
            os.chmod(path, 0o600)
            store = am.AgentMemoryStore(path, max_bytes=1024)
            self.assertEqual(store.load().routes, [])
            self.assertIsInstance(store.last_error, am.AgentMemoryError)

        with tempfile.TemporaryDirectory() as directory:
            path = self.make_path(directory)
            path.parent.mkdir(mode=0o700)
            path.write_text(
                json.dumps(am.AgentMemoryProfile().to_payload()),
                encoding="utf-8",
            )
            os.chmod(path, 0o644)
            store = am.AgentMemoryStore(path)
            self.assertEqual(store.load().routes, [])
            self.assertIsInstance(
                store.last_error,
                am.AgentMemorySecurityError,
            )

    def test_symlink_target_is_never_loaded_or_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path = self.make_path(directory)
            path.parent.mkdir(mode=0o700)
            outside = base / "outside.json"
            outside.write_text("untouched", encoding="utf-8")
            path.symlink_to(outside)
            store = am.AgentMemoryStore(path)

            self.assertEqual(store.load().routes, [])
            self.assertIsInstance(
                store.last_error,
                am.AgentMemorySecurityError,
            )
            with self.assertRaises(am.AgentMemorySecurityError):
                store.save(am.AgentMemoryProfile())
            self.assertEqual(outside.read_text(encoding="utf-8"), "untouched")

    def test_symlink_or_permissive_parent_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            real_parent = base / "real"
            real_parent.mkdir(mode=0o700)
            linked_parent = base / "HeadMouse"
            linked_parent.symlink_to(real_parent, target_is_directory=True)
            store = am.AgentMemoryStore(linked_parent / "memory.json")
            with self.assertRaises(am.AgentMemorySecurityError):
                store.save(am.AgentMemoryProfile())

        with tempfile.TemporaryDirectory() as directory:
            path = self.make_path(directory)
            path.parent.mkdir(mode=0o755)
            os.chmod(path.parent, 0o755)
            store = am.AgentMemoryStore(path)
            with self.assertRaises(am.AgentMemorySecurityError):
                store.save(am.AgentMemoryProfile())


if __name__ == "__main__":
    unittest.main()
