"""Tests for the live heavy-DB + SQLite WAL HTTP UI server (heavy_db_app.py)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import heavy_db_app


class _FakeStreamChunk:
    def __init__(self, *, content=None, tool_calls=None):
        delta = SimpleNamespace(content=content, tool_calls=tool_calls)
        self.choices = [SimpleNamespace(delta=delta)]


class _FakeToolCallDelta:
    def __init__(self, index: int, *, call_id: str | None = None, name: str | None = None, arguments: str | None = None):
        self.index = index
        self.id = call_id
        self.function = SimpleNamespace(name=name, arguments=arguments)


class _FakeCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        messages = kwargs["messages"]
        last = messages[-1]
        if last["role"] == "user":
            if "confirm" in last["content"].lower():
                return iter([
                    _FakeStreamChunk(
                        tool_calls=[
                            _FakeToolCallDelta(
                                0,
                                call_id="call_create",
                                name="create_reservation",
                                arguments=json.dumps({
                                    "guest_name": "Sam Lee",
                                    "phone": "415-555-0199",
                                    "date": "2026-05-20",
                                    "time": "19:00",
                                    "party_size": 4,
                                    "notes": "Peanut allergy. Shared kitchen disclaimer given.",
                                }),
                            )
                        ]
                    )
                ])
            return iter([
                _FakeStreamChunk(
                    tool_calls=[
                        _FakeToolCallDelta(
                            0,
                            call_id="call_avail",
                            name="check_availability",
                            arguments=json.dumps({"date": "2026-05-20", "time": "19:00", "party_size": 4}),
                        )
                    ]
                )
            ])
        tool_payload = json.loads(last["content"])
        if "confirmation_id" in tool_payload:
            return iter([_FakeStreamChunk(content=f"Confirmed ({tool_payload['confirmation_id']}).")])
        return iter([_FakeStreamChunk(content="Available on May 20 at 19:00. Should I confirm?")])


class _FakeLLMClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_FakeCompletions())


class HeavyDbAppTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "bistro_test.sqlite"
        self.server, self.state = heavy_db_app.create_app_server(
            self.db_path,
            port=0,
            llm_client=_FakeLLMClient(),
            model_name="openai.gpt-6-luna",
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.state.stop_backend()
        self.tmpdir.cleanup()

    def _get(self, path: str) -> tuple[int, bytes]:
        with urlopen(f"{self.base_url}{path}", timeout=5) as resp:
            return resp.status, resp.read()

    def _post_json(self, path: str, payload: dict | None = None, *, headers: dict | None = None) -> tuple[int, str]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else b""
        req = Request(f"{self.base_url}{path}", data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        with urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")

    def test_serves_tufte_html_and_masked_sqlite_state(self):
        status, body = self._get("/")
        self.assertEqual(status, 200)
        html = body.decode("utf-8")
        self.assertIn("GPT-6 Luna &amp; Stateful SQLite Backend", html)
        self.assertIn("notification_outbox", html)

        st_code, raw = self._get("/api/state")
        self.assertEqual(st_code, 200)
        st = json.loads(raw.decode("utf-8"))
        self.assertTrue(st["backend_running"])
        self.assertEqual(st["journal_mode"], "wal")
        self.assertEqual(st["row_counts"], {"settings": 2, "guests": 2, "reservations": 2, "audit_log": 1, "notification_outbox": 0})
        phones = {r["phone_masked"] for r in st["tables"]["reservations"]}
        self.assertEqual(phones, {"***-0142", "***-0188"})

    def test_rejects_foreign_origin_and_malformed_content_length(self):
        with self.assertRaises(HTTPError) as ctx:
            self._post_json("/api/reset", headers={"Origin": "https://evil.example"})
        self.assertEqual(ctx.exception.code, 403)

        with self.assertRaises(HTTPError) as ctx_len:
            req = Request(f"{self.base_url}/api/reset", data=b"{}", method="POST")
            req.add_header("Content-Length", "+2")
            urlopen(req, timeout=5)
        self.assertEqual(ctx_len.exception.code, 400)

    def test_live_chat_commits_sqlite_and_toggle_stops_rest_backend(self):
        # Turn 1: check availability
        code, ndjson_1 = self._post_json(
            "/api/chat",
            {"messages": [{"role": "user", "content": "Table for 4 on May 20 at 19:00?"}]},
        )
        self.assertEqual(code, 200)
        events_1 = [json.loads(line) for line in ndjson_1.strip().splitlines()]
        tool_evs_1 = [e for e in events_1 if e["type"] == "tool"]
        self.assertEqual(len(tool_evs_1), 1)
        self.assertIn("GET /v1/availability", tool_evs_1[0]["http"])
        self.assertTrue(tool_evs_1[0]["ok"])

        # Turn 2: confirm reservation -> writes SQLite reservations + guests + audit_log + notification_outbox
        _, ndjson_2 = self._post_json(
            "/api/chat",
            {
                "messages": [
                    {"role": "user", "content": "Table for 4 on May 20 at 19:00?"},
                    {"role": "assistant", "content": "Available on May 20 at 19:00. Should I confirm?"},
                    {"role": "user", "content": "Yes, confirm please."},
                ]
            },
        )
        events_2 = [json.loads(line) for line in ndjson_2.strip().splitlines()]
        tool_evs_2 = [e for e in events_2 if e["type"] == "tool"]
        self.assertEqual(tool_evs_2[0]["http"], "POST /v1/reservations")
        cid = tool_evs_2[0]["result"]["confirmation_id"]
        done_db = [e for e in events_2 if e["type"] == "done"][-1]["db"]
        self.assertEqual(done_db["row_counts"], {"settings": 2, "guests": 3, "reservations": 3, "audit_log": 2, "notification_outbox": 1})
        outbox = done_db["tables"]["notification_outbox"][0]
        self.assertEqual(outbox["confirmation_id"], cid)
        self.assertEqual(outbox["recipient_phone_masked"], "***-0199")
        self.assertEqual(outbox["status"], "queued")

        # Stop backend -> tool returns BackendAPIError, toggle back keeps persisted rows
        _, raw_stopped = self._post_json("/api/backend/toggle")
        self.assertFalse(json.loads(raw_stopped)["backend_running"])

        _, ndjson_err = self._post_json(
            "/api/chat",
            {"messages": [{"role": "user", "content": "Check availability"}]},
        )
        tool_err = [json.loads(l) for l in ndjson_err.strip().splitlines() if '"tool"' in l][0]
        self.assertFalse(tool_err["ok"])
        self.assertEqual(tool_err["result"]["error"], "backend_unavailable")

        _, raw_restarted = self._post_json("/api/backend/toggle")
        restarted = json.loads(raw_restarted)
        self.assertTrue(restarted["backend_running"])
        self.assertEqual(restarted["row_counts"]["reservations"], 3)

        # Reset reseeds back to 2 rows
        _, raw_reset = self._post_json("/api/reset")
        self.assertEqual(json.loads(raw_reset)["row_counts"]["reservations"], 2)


if __name__ == "__main__":
    unittest.main()
