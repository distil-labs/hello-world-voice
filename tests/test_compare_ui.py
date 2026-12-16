"""Tests for the 3-way side-by-side comparison UI (/compare) and parallel lane API."""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import json
import os
import tempfile
import threading
import types
import unittest
from unittest import mock
import urllib.error
import urllib.request

import web_app

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


class _FakeStream:
    def __init__(self, events, before_yield=None):
        self._events = events
        self._before_yield = before_yield

    def __enter__(self):
        if self._before_yield is not None:
            self._before_yield()
        return iter(self._events)

    def __exit__(self, *exc):
        return False


def _chunk(*, content=None, tool_calls=None, finish_reason=None, model="fake-model"):
    delta = types.SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = types.SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return types.SimpleNamespace(model=model, choices=[choice], metadata={})


def _tool_delta(index, call_id, name, arguments):
    fn = types.SimpleNamespace(name=name, arguments=arguments)
    return types.SimpleNamespace(index=index, id=call_id, function=fn)


class _ScriptedModel:
    def __init__(self, rounds, *, before_stream=None, raise_on_stream=None):
        self.model = "fake-model"
        self.role = "student"
        self.slm_id = None
        self.backend = "openai"
        self.response_model = "fake-model"
        self.refuse_fallback = False
        self._rounds = list(rounds)
        self._before_stream = before_stream
        self._raise_on_stream = raise_on_stream
        self.seen_messages = []

    def stream(self, messages, *, allow_tools):
        self.seen_messages.append((list(messages), allow_tools))
        if self._raise_on_stream is not None:
            raise self._raise_on_stream
        return _FakeStream(self._rounds.pop(0), before_yield=self._before_stream)

    def close(self):
        pass


class CompareUiTests(unittest.TestCase):
    def _start_compare(self, models_by_lane: dict):
        primary_store = web_app.ReservationStore()
        primary_model = _ScriptedModel([])
        lane_entries = {
            lane_id: (model_obj, web_app.ReservationStore())
            for lane_id, model_obj in models_by_lane.items()
        }
        compare_lanes = web_app.CompareLanes(lane_entries)
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            web_app.handler_for(primary_store, primary_model, compare_lanes=compare_lanes),
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        self.addCleanup(compare_lanes.close)
        return f"http://127.0.0.1:{server.server_port}", compare_lanes

    def test_compare_configs_supports_three_lanes_partial_lanes_and_loopback(self):
        args = argparse.Namespace(backend="openai")
        env = {
            "RECEPTIONIST_BASE_MODEL": "qwen3.5:4b",
            "RECEPTIONIST_BASE_BASE_URL": "http://127.0.0.1:11434/v1",
            "RECEPTIONIST_BASELINE_MODEL": "luna-ep",
            "RECEPTIONIST_SMALL_MODEL": "sft-ep",
            "RECEPTIONIST_API_KEY": "secret",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            cfgs = web_app.compare_configs(args)
        self.assertEqual(list(cfgs), ["base", "baseline", "small"])
        self.assertEqual(cfgs["base"]["role"], "student")
        self.assertEqual(cfgs["baseline"]["role"], "teacher")
        self.assertEqual(cfgs["small"]["role"], "student")

        # Loopback base lane with global API key file must NOT receive hosted key.
        with tempfile.NamedTemporaryFile("w", delete=False) as kf:
            kf.write('{"secret": "hosted-secret"}\n')
            key_path = kf.name
        self.addCleanup(lambda: os.path.exists(key_path) and os.unlink(key_path))
        for loopback_url in ("http://127.0.0.2:11434/v1", "http://localhost.:11434/v1"):
            loopback_with_global = {
                "RECEPTIONIST_BASE_MODEL": "qwen3.5:4b",
                "RECEPTIONIST_BASE_BASE_URL": loopback_url,
                "RECEPTIONIST_API_KEY_FILE": key_path,
            }
            with mock.patch.dict(os.environ, loopback_with_global, clear=True):
                cfgs = web_app.compare_configs(args)
            self.assertEqual(cfgs["base"]["api_key"], "local")
            self.assertNotIn("api_key_file", cfgs["base"])

        with mock.patch.dict(
            os.environ,
            {
                "RECEPTIONIST_BASELINE_MODEL": "luna-ep",
                "RECEPTIONIST_SMALL_MODEL": "local-small",
                "RECEPTIONIST_SMALL_BASE_URL": "http://127.0.0.2:11434/v1",
                "RECEPTIONIST_API_KEY_FILE": key_path,
            },
            clear=True,
        ):
            p_cfgs = web_app.preset_configs(args)
            c_cfgs = web_app.compare_configs(args)
        self.assertEqual(p_cfgs["small"]["api_key"], "local")
        self.assertEqual(c_cfgs["small"]["api_key"], "local")
        self.assertEqual(p_cfgs["baseline"]["api_key_file"], key_path)

        loopback_with_global = {
            "RECEPTIONIST_BASE_MODEL": "qwen3.5:4b",
            "RECEPTIONIST_BASE_BASE_URL": "http://127.0.0.2:11434/v1",
            "RECEPTIONIST_API_KEY_FILE": key_path,
        }

        # Partial startup (loopback base only, or base + one hosted lane) builds cleanly and hides private model IDs.
        for partial_env in (
            loopback_with_global,
            {
                **loopback_with_global,
                "RECEPTIONIST_SMALL_MODEL": "secret-endpoint-id",
                "RECEPTIONIST_SMALL_LABEL": "Trained small model",
                "RECEPTIONIST_BACKEND": "openai",
            },
        ):
            with mock.patch.dict(os.environ, partial_env, clear=True), mock.patch.object(
                web_app, "ChatModel", side_effect=lambda cfg: _ScriptedModel([])
            ):
                partial_args = argparse.Namespace(config=None, model=None, role=None, backend="openai")
                p_store, primary_model, cmp_lanes = web_app.build_runtime(partial_args)
                try:
                    self.assertTrue(cmp_lanes.get("base").configured)
                    self.assertIsNotNone(primary_model)
                    server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.handler_for(p_store, primary_model, compare_lanes=cmp_lanes))
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    try:
                        status = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/status").read())
                        self.assertIsNone(status["model"])
                        self.assertTrue(status.get("label"))
                    finally:
                        server.shutdown()
                        server.server_close()
                finally:
                    cmp_lanes.close()
                    primary_model.close()

        # Omitting base yields only baseline + small without failing.
        two_lanes = {
            "RECEPTIONIST_BASELINE_MODEL": "luna-ep",
            "RECEPTIONIST_SMALL_MODEL": "sft-ep",
            "RECEPTIONIST_API_KEY": "secret",
        }
        with mock.patch.dict(os.environ, two_lanes, clear=True):
            cfgs = web_app.compare_configs(args)
        self.assertEqual(list(cfgs), ["baseline", "small"])

    def test_compare_html_and_status_preserve_classic_root_and_hide_secrets(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            base_url, _ = self._start_compare(
                {
                    "baseline": _ScriptedModel([]),
                    "small": _ScriptedModel([]),
                }
            )
            status = json.loads(urllib.request.urlopen(f"{base_url}/api/compare/status").read())
        root_html = urllib.request.urlopen(f"{base_url}/").read().decode("utf-8")
        self.assertIn("Bistro Verbena · Receptionist", root_html)
        self.assertIn("/compare", root_html)

        compare_html = urllib.request.urlopen(f"{base_url}/compare").read().decode("utf-8")
        self.assertIn("3-Way Model Comparison", compare_html)

        self.assertEqual([lane["id"] for lane in status["lanes"]], ["base", "baseline", "small"])
        self.assertFalse(status["lanes"][0]["configured"])
        self.assertTrue(status["lanes"][1]["configured"])
        self.assertTrue(status["lanes"][2]["configured"])
        # Generic defaults when label env vars are unset; configured labels when set.
        self.assertEqual(
            [lane["label"] for lane in status["lanes"]],
            ["Base model", "Hosted baseline", "Trained small model"],
        )
        for lane in status["lanes"]:
            self.assertNotIn("model", lane)
            self.assertNotIn("api_key", lane)

        with mock.patch.dict(
            os.environ,
            {
                "RECEPTIONIST_BASE_LABEL": "Qwen3.5-4B (Base)",
                "RECEPTIONIST_BASELINE_LABEL": "GPT-6 Luna",
                "RECEPTIONIST_SMALL_LABEL": "Qwen3.5-4B (Distil SFT)",
            },
            clear=True,
        ):
            labeled_url, _ = self._start_compare({"baseline": _ScriptedModel([])})
        labeled_status = json.loads(urllib.request.urlopen(f"{labeled_url}/api/compare/status").read())
        self.assertEqual(
            [lane["label"] for lane in labeled_status["lanes"]],
            ["Qwen3.5-4B (Base)", "GPT-6 Luna", "Qwen3.5-4B (Distil SFT)"],
        )

    def test_parallel_compare_chat_runs_concurrently_with_isolated_books(self):
        barrier = threading.Barrier(2, timeout=5)
        small_waited = False

        def wait_small_once():
            nonlocal small_waited
            if not small_waited:
                small_waited = True
                barrier.wait()

        booking_args = json.dumps(
            {
                "guest_name": "Sam Lee",
                "phone": "555-0199",
                "date": "2026-05-20",
                "time": "19:00",
                "party_size": 4,
            }
        )
        # Only the small lane creates a reservation; baseline just replies with text.
        baseline_model = _ScriptedModel(
            [[_chunk(content="Luna reply", finish_reason="stop")]],
            before_stream=barrier.wait,
        )
        small_model = _ScriptedModel(
            [
                [_chunk(tool_calls=[_tool_delta(0, "c1", "create_reservation", booking_args)], finish_reason="tool_calls")],
                [_chunk(content="Booked for Sam Lee.", finish_reason="stop")],
            ],
            before_stream=wait_small_once,
        )
        base_url, lanes = self._start_compare({"baseline": baseline_model, "small": small_model})
        status = json.loads(urllib.request.urlopen(f"{base_url}/api/compare/status").read())
        gens = {lane["id"]: lane["generation"] for lane in status["lanes"]}

        results = {}
        errors = []

        def call_lane(lane_id, text):
            try:
                payload = json.dumps(
                    {
                        "lane": lane_id,
                        "messages": [{"role": "user", "content": text}],
                        "generation": gens[lane_id],
                    }
                ).encode()
                req = urllib.request.Request(
                    f"{base_url}/api/compare/chat",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    results[lane_id] = [json.loads(line) for line in resp.read().splitlines()]
            except BaseException as exc:
                errors.append((lane_id, exc))

        t1 = threading.Thread(target=call_lane, args=("baseline", "Hi"))
        t2 = threading.Thread(target=call_lane, args=("small", "Book"))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertEqual(results["baseline"][-1]["type"], "done")
        self.assertEqual(results["small"][-1]["type"], "done")
        self.assertIsNotNone(results["baseline"][-1]["total_ms"])
        self.assertIsNotNone(results["small"][-1]["first_token_ms"])

        # Books stayed completely isolated across lanes.
        baseline_book = lanes.get("baseline").store.snapshot()["reservations"]
        small_book = lanes.get("small").store.snapshot()["reservations"]
        self.assertEqual(len(baseline_book), 2)
        self.assertEqual(len(small_book), 3)

    def test_independent_followup_error_isolation_and_resets(self):
        base_model = _ScriptedModel([], raise_on_stream=RuntimeError("base offline"))
        baseline_model = _ScriptedModel(
            [
                [_chunk(content="Luna 1", finish_reason="stop")],
                [_chunk(content="Luna 2", finish_reason="stop")],
            ]
        )
        small_model = _ScriptedModel(
            [
                [_chunk(content="SFT 1", finish_reason="stop")],
            ]
        )
        base_url, _ = self._start_compare(
            {"base": base_model, "baseline": baseline_model, "small": small_model}
        )

        def post_json(path, data):
            req = urllib.request.Request(
                f"{base_url}{path}",
                data=json.dumps(data).encode(),
                headers={"Content-Type": "application/json"},
            )
            return json.loads(urllib.request.urlopen(req).read())

        def post_ndjson(data):
            req = urllib.request.Request(
                f"{base_url}/api/compare/chat",
                data=json.dumps(data).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req) as resp:
                return resp.headers["X-Conversation-Generation"], [
                    json.loads(line) for line in resp.read().splitlines()
                ]

        status = json.loads(urllib.request.urlopen(f"{base_url}/api/compare/status").read())
        gens = {lane["id"]: lane["generation"] for lane in status["lanes"]}

        # Base errors cleanly without impacting baseline or small.
        _, base_events = post_ndjson(
            {"lane": "base", "messages": [{"role": "user", "content": "hi"}], "generation": gens["base"]}
        )
        self.assertEqual(base_events[-1]["type"], "error")

        gen_b, ev_b1 = post_ndjson(
            {"lane": "baseline", "messages": [{"role": "user", "content": "hi"}], "generation": gens["baseline"]}
        )
        self.assertEqual(ev_b1[0]["text"], "Luna 1")

        # Independent follow-up only in baseline.
        gen_b2, ev_b2 = post_ndjson(
            {
                "lane": "baseline",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "Luna 1"},
                    {"role": "user", "content": "follow up"},
                ],
                "generation": gen_b,
            }
        )
        self.assertEqual(ev_b2[0]["text"], "Luna 2")
        self.assertEqual(len(baseline_model.seen_messages[1][0]), 4)  # system + 3 turns
        self.assertEqual(len(small_model.seen_messages), 0)

        # Stale / missing generation is rejected on chat and reset without mutating lanes.
        with self.assertRaises(urllib.error.HTTPError) as exc:
            post_json("/api/compare/reset", {})
        self.assertEqual(exc.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as exc:
            post_json("/api/compare/reset", {"lane": "all", "generations": {"base": "stale", "baseline": gen_b2, "small": gens["small"]}})
        self.assertEqual(exc.exception.code, 409)

        # Reset single lane leaves others intact; reset all checks all generations atomically.
        r_one = post_json("/api/compare/reset", {"lane": "baseline", "generation": gen_b2})
        self.assertNotEqual(r_one["generation"], gen_b2)
        refreshed = json.loads(urllib.request.urlopen(f"{base_url}/api/compare/status").read())
        refreshed_gens = {lane["id"]: lane["generation"] for lane in refreshed["lanes"] if lane["configured"]}
        r_all = post_json("/api/compare/reset", {"lane": "all", "generations": refreshed_gens})
        self.assertEqual(set(r_all["lanes"]), {"base", "baseline", "small"})
        self.assertEqual(r_all["errors"], {})

    @unittest.skipUnless(sync_playwright, "Playwright is not installed")
    def test_browser_three_way_broadcast_independent_followup_and_latency(self):
        base_model = _ScriptedModel(
            [[_chunk(content="Base guess without tools.", finish_reason="stop")]]
        )
        baseline_model = _ScriptedModel(
            [[_chunk(content="Luna checked availability for May 20.", finish_reason="stop")]]
        )
        small_model = _ScriptedModel(
            [
                [_chunk(content="SFT checked availability for May 20.", finish_reason="stop")],
                [_chunk(content="SFT follow-up confirmed.", finish_reason="stop")],
            ]
        )
        base_url, _ = self._start_compare(
            {"base": base_model, "baseline": baseline_model, "small": small_model}
        )
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page_errors = []
            page.on("pageerror", page_errors.append)

            page.goto(f"{base_url}/compare")
            for lane_id in ("base", "baseline", "small"):
                page.locator(f'.lane[data-lane="{lane_id}"] [data-lane-status]', has_text="Ready").wait_for()

            # Broadcast once to all 3 models simultaneously.
            page.locator("#broadcast-input").fill("Table for 4 on May 20 at 19:00?")
            page.locator("#broadcast-send").click()

            page.locator('.lane[data-lane="base"]').get_by_text("Base guess without tools.").wait_for()
            page.locator('.lane[data-lane="baseline"]').get_by_text("Luna checked availability for May 20.").wait_for()
            page.locator('.lane[data-lane="small"]').get_by_text("SFT checked availability for May 20.").wait_for()

            # Wait for completed latency pill (Total ... ms) next to each assistant answer.
            for lane_id in ("base", "baseline", "small"):
                pill_loc = page.locator(f'.lane[data-lane="{lane_id}"] .latency-pill:not(.live)').first
                pill_loc.wait_for()
                pill = pill_loc.inner_text()
                self.assertIn("Total", pill)
                self.assertIn("ms", pill)

            # Independent follow-up only in the small lane.
            small_input = page.locator('.lane[data-lane="small"] [data-lane-input]')
            small_input.fill("Yes, confirm please.")
            page.locator('.lane[data-lane="small"] [data-lane-send]').click()
            page.locator('.lane[data-lane="small"]').get_by_text("SFT follow-up confirmed.").wait_for()
            page.locator('.lane[data-lane="small"] .latency-pill:not(.live)').nth(1).wait_for()
            self.assertEqual(page.locator('.lane[data-lane="small"] .message').count(), 4)
            self.assertEqual(page.locator('.lane[data-lane="baseline"] .message').count(), 2)

            # Reset all 3 lanes cleanly.
            page.locator("#reset-all").click()
            page.get_by_text("All lanes and reservation books reset.").wait_for()
            self.assertEqual(page.locator('.lane[data-lane="small"] .message').count(), 0)
            self.assertEqual(page_errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
