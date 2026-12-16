"""Deterministic tests for the Bistro Verbena local web chat server."""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import json
import os
import socket
import threading
import time
import tempfile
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
    def __init__(self, events):
        self._events = events

    def __enter__(self):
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


class _FakeModel:
    def __init__(self, rounds):
        self.model = "fake-model"
        self.role = "student"
        self.slm_id = "slm-test-1234"
        self.response_model = "fake-model"
        self.refuse_fallback = True
        self._rounds = list(rounds)
        self.seen_messages = []

    def stream(self, messages, *, allow_tools):
        self.seen_messages.append((list(messages), allow_tools))
        return _FakeStream(self._rounds.pop(0))


class _FakeLiveKitRunner:
    def __init__(self, store):
        self.model = "fake-livekit-model"
        self.role = "student"
        self.slm_id = "slm-lk-1234"
        self.backend = "livekit"
        self._store = store
        self.seen_inputs = []
        self.reset_calls = 0

    def run_turn(self, user_text):
        self.seen_inputs.append(user_text)
        result, tool_ms, state = self._store.execute("lookup_reservation", {"guest_name": "Alex Rivera"})
        return [
            {
                "type": "tool",
                "name": "lookup_reservation",
                "arguments": {"guest_name": "Alex Rivera"},
                "result": result,
                "tool_ms": tool_ms,
                "state": state,
            },
            {"type": "token", "text": "Found VB-1042 for Alex Rivera."},
            {"type": "done", "first_token_ms": 120.0, "total_ms": 150.0, "finish_reason": "stop", "state": state},
        ]

    def reset(self):
        self.reset_calls += 1
        return self._store.reset()


class WebAppTests(unittest.TestCase):
    @unittest.skipUnless(sync_playwright, "Playwright is not installed")
    def test_browser_recovers_after_preset_mode_changes(self):
        base, _ = self._start(_FakeModel([]))
        status = {"generation": "old", "presets": ["baseline", "small"], "selected": "baseline",
                  "backend": "openai", "model": "fake", "role": "student", "tools": [],
                  "state": {"capacity_per_slot": 8, "reservations": []}, "conversation_active": False}
        requests = []
        def route_request(route):
            if route.request.url.endswith("/api/status"):
                route.fulfill(json=status)
            elif route.request.url.endswith("/api/reset"):
                body = route.request.post_data_json
                requests.append(body)
                if body["generation"] != status["generation"] or body["preset"] != status.get("selected"):
                    route.fulfill(status=409, json={"error": "stale"})
                else:
                    route.fulfill(json={"generation": status["generation"], "state": status["state"]})
            else:
                route.continue_()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page()
            page.route("**/api/**", route_request)
            page.goto(base)
            page.locator("#preset-label").wait_for(state="visible")
            status.pop("presets")
            status.pop("selected")
            status["generation"] = "single"
            page.locator("#reset").click()
            page.get_by_text("Conversation changed in another tab. Reset again to continue.").wait_for()
            self.assertTrue(page.locator("#preset-label").is_hidden())
            page.locator("#reset").click()
            page.get_by_text("Conversation and reservation book reset.").wait_for()
            self.assertIsNone(requests[-1]["preset"])
            status.update(generation="new", presets=["baseline", "small"], selected="small")
            page.locator("#reset").click()
            page.get_by_text("Conversation changed in another tab. Reset again to continue.").wait_for()
            self.assertTrue(page.locator("#preset-label").is_visible())
            page.locator("#reset").click()
            page.get_by_text("Conversation and reservation book reset.").wait_for()
            self.assertEqual(requests[-1]["preset"], "small")
            browser.close()

    def test_empty_final_reply_requires_recovery_only_when_needed(self):
        args = {"guest_name": "Test", "phone": "555-0199", "date": "2026-05-16", "time": "19:30", "party_size": 2}
        call = _tool_delta(0, "call", "create_reservation", json.dumps(args))
        class EmptyLiveKit(_FakeModel):
            def run_turn(self, text):
                return [{"type": "token", "text": " "}, {"type": "done"}]
        for model, required in [
            (_FakeModel([[_chunk(content="  ", finish_reason="stop")]]), False),
            (_FakeModel([[_chunk(tool_calls=[call], finish_reason="tool_calls")],
                         [_chunk(content=" ", finish_reason="stop")]]), True),
            (EmptyLiveKit([]), True),
        ]:
            with self.subTest(required=required, model=type(model).__name__):
                base, _ = self._start(model)
                data = json.dumps({"messages": [{"role": "user", "content": "book"}]}).encode()
                events = [json.loads(line) for line in urllib.request.urlopen(urllib.request.Request(base + "/api/chat", data=data)).read().splitlines()]
                self.assertEqual(events[-1]["type"], "error")
                self.assertEqual(events[-1]["reset_required"], required)
                self.assertNotIn("done", [event["type"] for event in events])
                status = json.loads(urllib.request.urlopen(base + "/api/status").read())
                self.assertEqual(status["conversation_active"], required)

    def test_status_activity_tracks_chat_not_reset_or_switch(self):
        store = web_app.ReservationStore()
        models = web_app.PresetModels({"baseline": _FakeModel([[_chunk(content="hello", finish_reason="stop")]]),
                                       "small": _FakeModel([])}, store)
        base, _ = self._start(models, store)
        def status():
            return json.loads(urllib.request.urlopen(base + "/api/status").read())
        def post(path, data):
            return json.loads(urllib.request.urlopen(urllib.request.Request(base + path, data=json.dumps(data).encode())).read())
        initial = status()
        self.assertFalse(initial["conversation_active"])
        reset = post("/api/reset", {"generation": initial["generation"], "preset": "baseline"})
        self.assertFalse(status()["conversation_active"])
        switched = post("/api/preset", {"generation": reset["generation"], "expected_preset": "baseline", "preset": "small"})
        self.assertFalse(status()["conversation_active"])
        switched = post("/api/preset", {"generation": switched["generation"], "expected_preset": "small", "preset": "baseline"})
        data = {"generation": switched["generation"], "preset": "baseline", "messages": [{"role": "user", "content": "hi"}]}
        urllib.request.urlopen(urllib.request.Request(base + "/api/chat", data=json.dumps(data).encode())).read()
        self.assertTrue(status()["conversation_active"])
        post("/api/reset", {"generation": status()["generation"], "preset": "baseline"})
        self.assertFalse(status()["conversation_active"])

    def _version(self, base, number):
        status = json.loads(urllib.request.urlopen(base + "/api/status").read())
        return status["generation"].rsplit(":", 1)[0] + ":" + str(number)

    def _start(self, model, store=None):
        store = store or web_app.ReservationStore()
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.handler_for(store, model))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        return f"http://127.0.0.1:{server.server_port}", store

    def test_failed_turn_recovery_and_truncated_mutation(self):
        args = {"guest_name": "Test", "phone": "555-0199", "date": "2026-05-16", "time": "19:30", "party_size": 2}
        call = _tool_delta(0, "call", "create_reservation", json.dumps(args))
        model = _FakeModel([[_chunk(tool_calls=[call], finish_reason="length")],
                            [_chunk(content="retry succeeded", finish_reason="stop")]])
        base, store = self._start(model)
        before = store.snapshot()
        def chat(generation):
            data = json.dumps({"generation": generation, "messages": [{"role": "user", "content": "book"}]}).encode()
            response = urllib.request.urlopen(urllib.request.Request(base + "/api/chat", data=data))
            return response.headers["X-Conversation-Generation"], [json.loads(line) for line in response.read().splitlines()]
        token, events = chat(self._version(base, 0))
        self.assertEqual(events[-1]["type"], "error")
        self.assertFalse(events[-1]["reset_required"])
        self.assertEqual(store.snapshot(), before)
        _, events = chat(token)
        self.assertEqual(events[-1]["finish_reason"], "stop")
        self.assertEqual(store.snapshot(), before)

    def test_tool_calls_disallowed_in_last_round(self):
        args = {"guest_name": "Test", "phone": "555-0199", "date": "2026-05-16", "time": "19:30", "party_size": 2}
        call = _tool_delta(0, "call", "create_reservation", json.dumps(args))
        store = web_app.ReservationStore()
        model = _FakeModel([[_chunk(tool_calls=[call], finish_reason="tool_calls")]])
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.handler_for(store, model, max_tool_rounds=1))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        before = store.snapshot()
        data = json.dumps({"messages": [{"role": "user", "content": "book"}]}).encode()
        events = [json.loads(line) for line in urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{server.server_port}/api/chat", data=data)).read().splitlines()]
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(store.snapshot(), before)

    def test_failure_after_mutation_or_in_livekit_requires_reset(self):
        args = {"guest_name": "Test", "phone": "555-0199", "date": "2026-05-16", "time": "19:30", "party_size": 2}
        call = _tool_delta(0, "call", "create_reservation", json.dumps(args))
        class FailingLiveKit(_FakeModel):
            def run_turn(self, text):
                raise RuntimeError("unknown session state")
        for model in (_FakeModel([[_chunk(tool_calls=[call], finish_reason="tool_calls")],
                                  [_chunk(content="incomplete", finish_reason="length")]]),
                      FailingLiveKit([])):
            base, _ = self._start(model)
            data = json.dumps({"messages": [{"role": "user", "content": "book"}]}).encode()
            events = [json.loads(line) for line in urllib.request.urlopen(urllib.request.Request(base + "/api/chat", data=data)).read().splitlines()]
            self.assertEqual(events[-1]["type"], "error")
            self.assertTrue(events[-1]["reset_required"])

    def test_server_instance_rejects_old_generation(self):
        first, _ = self._start(_FakeModel([]))
        second, store = self._start(_FakeModel([]))
        def reset(base, generation):
            return json.loads(urllib.request.urlopen(urllib.request.Request(base + "/api/reset", data=json.dumps({"generation": generation}).encode())).read())
        old = reset(first, self._version(first, 0))["generation"]
        current = reset(second, self._version(second, 0))["generation"]
        self.assertNotEqual(old, current)
        before = store.snapshot()
        with self.assertRaises(urllib.error.HTTPError) as error:
            reset(second, old)
        self.assertEqual(error.exception.code, 409)
        self.assertEqual(store.snapshot(), before)

    def test_invalid_key_secrets_and_preset_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "key.json")
            for secret in (None, 42, False, "", "  "):
                with open(path, "w") as handle:
                    json.dump({"secret": secret}, handle)
                with self.assertRaises(ValueError):
                    web_app.load_api_key({"api_key_file": path})
        env = {"RECEPTIONIST_BASELINE_MODEL": "one", "RECEPTIONIST_SMALL_MODEL": "two", "RECEPTIONIST_SMALL_MODEL_ROLE": "invalid"}
        with mock.patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
            web_app.preset_configs(argparse.Namespace(backend="openai"))

    def test_status_and_html_served(self):
        base, _ = self._start(_FakeModel([]))
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        self.assertIn("Bistro Verbena", html)
        status = json.loads(urllib.request.urlopen(f"{base}/api/status").read())
        self.assertEqual(status["model"], "fake-model")
        self.assertEqual(len(status["tools"]), 4)
        self.assertIn("VB-1042", status["state"]["reservations"])

    def test_chat_executes_tool_updates_state_and_resets(self):
        rounds = [
            [
                _chunk(
                    tool_calls=[
                        _tool_delta(
                            0,
                            "call_1",
                            "create_reservation",
                            json.dumps(
                                {
                                    "guest_name": "Samira Patel",
                                    "phone": "555-0199",
                                    "date": "2026-05-16",
                                    "time": "19:30",
                                    "party_size": 4,
                                    "notes": "peanut allergy",
                                }
                            ),
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [
                _chunk(content="You're all set for 4 on Saturday at 19:30. ", finish_reason=None),
                _chunk(content="We noted the peanut allergy.", finish_reason="stop"),
            ],
        ]
        model = _FakeModel(rounds)
        base, store = self._start(model)
        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"generation": self._version(base, 0), "messages": [{"role": "user", "content": "Yes, book it!"}]}).encode(),
            headers={"Content-Type": "application/json", "Origin": base},
            method="POST",
        )
        lines = [json.loads(line) for line in urllib.request.urlopen(req).read().decode().splitlines()]
        types_seen = [ev["type"] for ev in lines]
        self.assertEqual(types_seen, ["tool", "token", "token", "done"])
        self.assertEqual(lines[0]["name"], "create_reservation")
        self.assertEqual(lines[0]["result"]["guest_name"], "Samira Patel")
        self.assertEqual(len(store.snapshot()["reservations"]), 3)

        reset_req = urllib.request.Request(f"{base}/api/reset", data=b"", headers={"Origin": base}, method="POST")
        reset_data = json.loads(urllib.request.urlopen(reset_req).read())
        self.assertEqual(len(reset_data["state"]["reservations"]), 2)

    def test_rejects_foreign_origin(self):
        base, _ = self._start(_FakeModel([]))
        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json", "Origin": "http://evil.example"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 403)

    def test_accepts_localhost_host_and_origin(self):
        base, _ = self._start(_FakeModel([]))
        port = base.rsplit(":", 1)[1]
        localhost_base = f"http://localhost:{port}"
        ok_req = urllib.request.Request(
            f"{base}/api/reset",
            data=b"",
            headers={"Host": f"localhost:{port}", "Origin": localhost_base},
            method="POST",
        )
        ok_data = json.loads(urllib.request.urlopen(ok_req).read())
        self.assertEqual(len(ok_data["state"]["reservations"]), 2)

        bad_req = urllib.request.Request(
            f"{base}/api/reset",
            data=b"",
            headers={"Host": f"localhost:{port}", "Origin": "http://evil.example"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(bad_req)
        self.assertEqual(ctx.exception.code, 403)

    def test_livekit_runner_status_chat_and_reset(self):
        store = web_app.ReservationStore()
        runner = _FakeLiveKitRunner(store)
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.handler_for(store, runner))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        base = f"http://127.0.0.1:{server.server_port}"

        status = json.loads(urllib.request.urlopen(f"{base}/api/status").read())
        self.assertEqual(status["backend"], "livekit")

        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"generation": self._version(base, 0), "messages": [{"role": "user", "content": "Lookup Alex"}]}).encode(),
            headers={"Content-Type": "application/json", "Origin": base},
            method="POST",
        )
        events = [json.loads(line) for line in urllib.request.urlopen(req).read().decode().splitlines()]
        self.assertEqual([ev["type"] for ev in events], ["tool", "token", "done"])
        self.assertEqual(events[0]["result"]["reservations"][0]["confirmation_id"], "VB-1042")
        self.assertEqual(runner.seen_inputs, ["Lookup Alex"])

        reset_req = urllib.request.Request(f"{base}/api/reset", data=b"", headers={"Origin": base}, method="POST")
        urllib.request.urlopen(reset_req).read()
        self.assertEqual(runner.reset_calls, 1)

    def test_presets_select_model_reset_state_and_hide_configuration(self):
        store = web_app.ReservationStore()
        baseline = _FakeModel([[_chunk(content="baseline", finish_reason="stop")]])
        small = _FakeModel([[_chunk(content="small", finish_reason="stop")]])
        models = web_app.PresetModels({"baseline": baseline, "small": small}, store)
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.handler_for(store, models))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        base = f"http://127.0.0.1:{server.server_port}"
        status = json.loads(urllib.request.urlopen(base + "/api/status").read())
        self.assertEqual(status["presets"], ["baseline", "small"])
        self.assertIsNone(status["model"])
        store.execute("create_reservation", {"guest_name": "Test", "phone": "555-0199", "date": "2026-05-16", "time": "19:30", "party_size": 2})
        request = urllib.request.Request(base + "/api/preset", data=json.dumps({"preset":"small","expected_preset":"baseline","generation": self._version(base, 0)}).encode(), headers={"Origin": base, "Content-Type": "application/json"})
        result = json.loads(urllib.request.urlopen(request).read())
        self.assertEqual(result["selected"], "small")
        self.assertEqual(len(result["state"]["reservations"]), 2)
        request = urllib.request.Request(base + "/api/chat", data=json.dumps({"generation": self._version(base, 1),"preset":"small","messages":[{"role":"user","content":"hello"}]}).encode(), headers={"Origin": base, "Content-Type": "application/json"})
        events = [json.loads(line) for line in urllib.request.urlopen(request).read().splitlines()]
        self.assertEqual(events[0]["text"], "small")
        self.assertFalse(baseline.seen_messages)
        request = urllib.request.Request(base + "/api/preset", data=json.dumps({"preset":"unknown","expected_preset":"small","generation": self._version(base, 2)}).encode(), headers={"Origin": base})
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        self.assertEqual(error.exception.code, 400)
        self.assertEqual(models.selected, "small")

    def test_switch_cannot_reset_book_during_another_tabs_turn(self):
        entered, release = threading.Event(), threading.Event()
        class BlockingModel(_FakeModel):
            def stream(self, messages, *, allow_tools):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("test release timed out")
                return super().stream(messages, allow_tools=allow_tools)
        store = web_app.ReservationStore()
        models = web_app.PresetModels({
            "baseline": BlockingModel([[_chunk(content="ready", finish_reason="stop")]]),
            "small": _FakeModel([]),
        }, store)
        server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.handler_for(store, models))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(release.set)
        base = f"http://127.0.0.1:{server.server_port}"
        initial = self._version(base, 0)
        request = urllib.request.Request(base + "/api/chat", data=json.dumps({"generation": initial,"preset":"baseline","messages":[{"role":"user","content":"hi"}]}).encode(), headers={"Content-Type":"application/json"})
        errors = []
        def chat():
            try:
                urllib.request.urlopen(request).read()
            except Exception as exc:
                errors.append(exc)
        worker = threading.Thread(target=chat)
        worker.start()
        self.assertTrue(entered.wait(3))
        switch = urllib.request.Request(base + "/api/preset", data=json.dumps({"preset":"small","expected_preset":"baseline","generation": initial}).encode(), headers={"Content-Type":"application/json"})
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(switch)
        self.assertEqual(error.exception.code, 409)
        self.assertEqual(models.selected, "baseline")
        release.set()
        worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertFalse(errors)
        with self.assertRaises(urllib.error.HTTPError) as stale:
            urllib.request.urlopen(switch)
        self.assertEqual(json.loads(stale.exception.read())["error"], "stale")
        switch.data = json.dumps({'preset': 'small', 'expected_preset': 'baseline', 'generation': self._version(base, 1)}).encode()
        # A response body can arrive just before its handler releases the lock.
        deadline = time.monotonic() + 2
        while True:
            try:
                result = json.loads(urllib.request.urlopen(switch).read())
                break
            except urllib.error.HTTPError as error:
                if (error.code != 409 or json.loads(error.read()).get("error") != "busy"
                        or time.monotonic() >= deadline):
                    raise
                time.sleep(0.01)
        self.assertEqual(result["selected"], "small")

    def test_stale_tabs_are_rejected_after_switch_and_chat(self):
        store = web_app.ReservationStore()
        models = web_app.PresetModels({"baseline": _FakeModel([]), "small": _FakeModel([])}, store)
        base, _ = self._start(models, store)
        def post(path, body):
            return urllib.request.urlopen(urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}))
        status = json.loads(urllib.request.urlopen(base + "/api/status").read())
        post("/api/preset", {"preset": "small", "expected_preset": "baseline", "generation": self._version(base, 0)}).read()
        stale = {"generation": status["generation"], "preset": "baseline", "messages": [{"role": "user", "content": "hello"}]}
        with self.assertRaises(urllib.error.HTTPError) as error:
            post("/api/chat", stale)
        self.assertEqual(error.exception.code, 409)
        self.assertFalse(models.current.seen_messages)
        current = json.loads(urllib.request.urlopen(base + "/api/status").read())
        self.assertEqual(current["selected"], "small")
        self.assertNotEqual(current["generation"], status["generation"])

    def test_failed_switch_preserves_selection_and_book(self):
        store = web_app.ReservationStore()
        class FailingModel(_FakeModel):
            def reset(self):
                raise RuntimeError("private endpoint")
        models = web_app.PresetModels({"baseline": _FakeModel([]), "small": FailingModel([])}, store)
        base, _ = self._start(models, store)
        before = store.snapshot()
        request = urllib.request.Request(base + "/api/preset", data=json.dumps({"preset":"small","expected_preset":"baseline","generation": self._version(base, 0)}).encode(), headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        self.assertEqual(error.exception.code, 500)
        self.assertNotIn(b"private endpoint", error.exception.read())
        self.assertEqual(models.selected, "baseline")
        self.assertEqual(store.snapshot(), before)

    def test_livekit_failed_start_keeps_active_session_and_state(self):
        import asyncio
        store = web_app.ReservationStore()
        original_state = store._state
        class Session:
            def __init__(self, **kwargs):
                self.closed = False
            async def start(self, **kwargs):
                raise RuntimeError("startup failed")
            async def aclose(self):
                self.closed = True
        class Harness:
            PROMPT = "test"
            @staticmethod
            def make_llm(*args, **kwargs): return None
            @staticmethod
            def make_tools(state): return []
        runner = web_app.LiveKitChatRunner.__new__(web_app.LiveKitChatRunner)
        runner._store = store
        runner._lock = threading.Lock()
        runner._session = object()
        previous = runner._session
        runner._AgentSession = Session
        runner._Agent = lambda **kwargs: None
        runner._lk_harness = Harness
        runner._client = None
        runner.model = "test"
        runner.role = "student"
        runner._submit = asyncio.run
        with self.assertRaises(RuntimeError):
            runner.reset()
        self.assertIs(runner._session, previous)
        self.assertIs(store._state, original_state)

    def test_stale_reset_and_switch_preserve_current_book(self):
        store = web_app.ReservationStore()
        models = web_app.PresetModels({"baseline": _FakeModel([]), "small": _FakeModel([])}, store)
        base, _ = self._start(models, store)
        def post(path, body):
            return urllib.request.urlopen(urllib.request.Request(base + path, data=json.dumps(body).encode()))
        result = json.loads(post("/api/preset", {"preset": "small", "expected_preset": "baseline", "generation": self._version(base, 0)}).read())
        self.assertEqual(result["selected"], "small")
        store.execute("create_reservation", {"guest_name": "Test", "phone": "555-0199", "date": "2026-05-16", "time": "19:30", "party_size": 2})
        before = store.snapshot()
        for path, body in [("/api/reset", {"generation": self._version(base, 0), "preset": "baseline"}),
                           ("/api/preset", {"generation": 0, "expected_preset": "baseline", "preset": "baseline"})]:
            with self.assertRaises(urllib.error.HTTPError) as error:
                post(path, body)
            self.assertEqual(json.loads(error.exception.read())["error"], "stale")
            self.assertEqual(store.snapshot(), before)
            self.assertEqual(models.selected, "small")
        result = json.loads(post("/api/reset", {"generation": result["generation"], "preset": "small"}).read())
        self.assertEqual(result["selected"], "small")
        self.assertEqual(len(result["state"]["reservations"]), 2)

    def test_status_rejects_foreign_host_and_origin(self):
        base, _ = self._start(_FakeModel([]))
        for headers in ({"Host": "evil.example"}, {"Origin": "http://evil.example"}):
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(urllib.request.Request(base + "/api/status", headers=headers))
            self.assertEqual(error.exception.code, 403)

    def test_incomplete_request_does_not_hold_operation_lock(self):
        base, _ = self._start(_FakeModel([]))
        port = int(base.rsplit(":", 1)[1])
        with socket.create_connection(("127.0.0.1", port)) as sock:
            sock.sendall(f"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 100\r\n\r\n{{".encode())
            request = urllib.request.Request(base + "/api/reset", data=b"")
            result = json.loads(urllib.request.urlopen(request, timeout=2).read())
            self.assertTrue(result["generation"].endswith(":1"))
            sock.shutdown(socket.SHUT_WR)
            sock.recv(4096)

    def test_livekit_reset_publishes_without_waiting_for_old_cleanup(self):
        import asyncio
        import time
        store = web_app.ReservationStore()
        class Session:
            def __init__(self, **kwargs): self.state = None
            async def start(self, agent, **kwargs): self.state = agent
            async def aclose(self): await asyncio.sleep(10)
        class Harness:
            PROMPT = "test"
            @staticmethod
            def make_llm(*args, **kwargs): return None
            @staticmethod
            def make_tools(state): return state
        runner = web_app.LiveKitChatRunner.__new__(web_app.LiveKitChatRunner)
        runner._asyncio = asyncio
        runner._loop = asyncio.new_event_loop()
        thread = threading.Thread(target=runner._loop.run_forever, daemon=True)
        thread.start()
        runner._store, runner._lock = store, threading.Lock()
        runner._session = Session()
        runner._AgentSession = Session
        runner._Agent = lambda instructions, tools: tools
        runner._lk_harness, runner._client = Harness, None
        runner.model, runner.role = "test", "student"
        old = runner._session
        try:
            start = time.monotonic()
            runner.reset()
            self.assertLess(time.monotonic() - start, 2)
            self.assertIsNot(runner._session, old)
            self.assertIs(runner._session.state, store._state)
        finally:
            async def cleanup():
                for task in asyncio.all_tasks():
                    if task is not asyncio.current_task(): task.cancel()
                await asyncio.sleep(0)
            asyncio.run_coroutine_threadsafe(cleanup(), runner._loop).result(2)
            runner._loop.call_soon_threadsafe(runner._loop.stop)
            thread.join(2)
            runner._loop.close()

    def test_timed_out_livekit_start_cannot_publish_late_session(self):
        import asyncio
        import concurrent.futures
        import time
        store = web_app.ReservationStore()
        class Session:
            def __init__(self, **kwargs): pass
            async def start(self, **kwargs):
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    pass  # Simulate a dependency that suppresses cancellation.
            async def aclose(self): pass
        class Harness:
            PROMPT = "test"
            @staticmethod
            def make_llm(*args, **kwargs): return None
            @staticmethod
            def make_tools(state): return state
        runner = web_app.LiveKitChatRunner.__new__(web_app.LiveKitChatRunner)
        runner._asyncio = asyncio
        runner._loop = asyncio.new_event_loop()
        thread = threading.Thread(target=runner._loop.run_forever, daemon=True)
        thread.start()
        runner._store, runner._lock = store, threading.Lock()
        runner._session = object()
        original_session, original_state = runner._session, store._state
        runner._AgentSession, runner._Agent = Session, lambda **kwargs: None
        runner._lk_harness, runner._client = Harness, None
        runner.model, runner.role = "test", "student"
        def timeout_submit(coro):
            future = asyncio.run_coroutine_threadsafe(coro, runner._loop)
            try:
                return future.result(timeout=0.05)
            except BaseException:
                future.cancel()
                raise
        runner._submit = timeout_submit
        try:
            with self.assertRaises(concurrent.futures.TimeoutError): runner.reset()
            time.sleep(0.1)
            self.assertIs(runner._session, original_session)
            self.assertIs(store._state, original_state)
        finally:
            runner._loop.call_soon_threadsafe(runner._loop.stop)
            thread.join(2)
            runner._loop.close()

    def test_valid_stop_terminated_tool_call_is_supported(self):
        call = _tool_delta(0, "call", "check_availability", json.dumps({"date": "2026-05-16", "time": "19:00", "party_size": 2}))
        base, _ = self._start(_FakeModel([[_chunk(tool_calls=[call], finish_reason="stop")], [_chunk(content="Available.", finish_reason="stop")]]))
        request = urllib.request.Request(base + "/api/chat", data=b'{"messages":[{"role":"user","content":"check"}]}')
        events = [json.loads(line) for line in urllib.request.urlopen(request).read().splitlines()]
        self.assertIn("tool", [e["type"] for e in events])
        self.assertEqual(events[-1]["type"], "done")

    def test_public_labels_are_configurable_without_exposing_model_ids(self):
        env = {"RECEPTIONIST_BASELINE_LABEL": "Reference service", "RECEPTIONIST_SMALL_LABEL": "My trained model"}
        with mock.patch.dict(os.environ, env):
            store = web_app.ReservationStore()
            models = web_app.PresetModels({"baseline": _FakeModel([]), "small": _FakeModel([])}, store)
        base, _ = self._start(models, store)
        status = json.loads(urllib.request.urlopen(base + "/api/status").read())
        self.assertEqual(status["preset_labels"], {"baseline": "Reference service", "small": "My trained model"})
        self.assertIsNone(status["model"])
        with mock.patch.dict(os.environ, {}, clear=True):
            generic = web_app.PresetModels({"baseline": _FakeModel([]), "small": _FakeModel([])}, store)
        self.assertNotEqual(generic.labels, models.labels)
        self.assertNotIn("GPT-6 Luna", generic.labels.values())

    def test_preset_endpoint_identity(self):
        args = argparse.Namespace(backend="openai")
        env = {"RECEPTIONIST_BASELINE_MODEL": "same", "RECEPTIONIST_SMALL_MODEL": "same", "RECEPTIONIST_BASELINE_BASE_URL": "https://example.test/v1/", "RECEPTIONIST_SMALL_BASE_URL": "https://example.test/v1"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ValueError):
                web_app.preset_configs(args)
            os.environ["RECEPTIONIST_SMALL_BASE_URL"] = "https://other.test/v1"
            self.assertEqual(len(web_app.preset_configs(args)), 2)

    def test_legacy_messages_only_chat_remains_compatible(self):
        base, _ = self._start(_FakeModel([[_chunk(content="legacy reply", finish_reason="stop")]]))
        request = urllib.request.Request(base + "/api/chat", data=b'{"messages":[{"role":"user","content":"hello"}]}', headers={"Content-Type":"application/json"})
        events = [json.loads(line) for line in urllib.request.urlopen(request).read().splitlines()]
        self.assertEqual(events[0]["text"], "legacy reply")

    def test_preset_config_is_opt_in_and_requires_both(self):
        args = argparse.Namespace(backend="openai")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(web_app.preset_configs(args), {})
        with mock.patch.dict(os.environ, {"RECEPTIONIST_BASELINE_MODEL": "one"}, clear=True):
            with self.assertRaises(ValueError):
                web_app.preset_configs(args)
        env = {"RECEPTIONIST_BASELINE_MODEL": "one", "RECEPTIONIST_SMALL_MODEL": "two", "RECEPTIONIST_API_KEY": "secret"}
        with mock.patch.dict(os.environ, env, clear=True):
            configs = web_app.preset_configs(args)
            self.assertEqual(configs["baseline"]["role"], "teacher")
            self.assertEqual(configs["small"]["role"], "student")
            self.assertEqual(configs["small"]["api_key"], "secret")

    def test_resolve_config_backend_auto_and_explicit(self):
        env = {"RECEPTIONIST_MODEL": "verbena-endpoint"}
        ns = lambda backend=None: argparse.Namespace(config=None, model=None, role=None, backend=backend)
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("importlib.util.find_spec", return_value=object()):
                self.assertEqual(web_app.resolve_config(ns())["backend"], "livekit")
                self.assertEqual(web_app.resolve_config(ns("openai"))["backend"], "openai")
            with mock.patch("importlib.util.find_spec", return_value=None):
                self.assertEqual(web_app.resolve_config(ns())["backend"], "openai")
                self.assertEqual(web_app.resolve_config(ns("livekit"))["backend"], "livekit")


if __name__ == "__main__":
    unittest.main()
