"""Tests for the SQLite + HTTP REST backend and parity against agent/tools.py."""

from __future__ import annotations

from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.api_server import DEFAULT_API_TOKEN, create_server  # noqa: E402
from backend.client_tools import (  # noqa: E402
    BackendAPIError,
    ReservationAPIClient,
    check_availability as env_check_availability,
    create_reservation as env_create_reservation,
    lookup_reservation as env_lookup_reservation,
    modify_reservation as env_modify_reservation,
)
from backend.db import DEFAULT_DEMO_SEED, ReservationDatabase  # noqa: E402
from scripts.verify_backend_parity import run_parity_suite  # noqa: E402


class BackendParityTests(unittest.TestCase):
    def test_sqlite_wal_foreign_keys_and_persistence_across_restart(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "bistro.sqlite"
            server1 = create_server(db_path, port=0, initial_data=DEFAULT_DEMO_SEED)
            thread1 = threading.Thread(target=server1.serve_forever, daemon=True)
            thread1.start()
            try:
                client1 = ReservationAPIClient(server1.base_url, api_token=DEFAULT_API_TOKEN)
                created = client1.create_reservation(
                    guest_name="Taylor Morgan",
                    phone="415-555-0134",
                    date="2026-05-20",
                    time="19:00",
                    party_size=4,
                    notes="Birthday dessert",
                )
                self.assertEqual(created["status"], "confirmed")
                self.assertEqual(created["phone_masked"], "***-0134")
                self.assertRegex(created["confirmation_id"], r"^VB-[0-9A-F]{8}$")
                cid = created["confirmation_id"]
            finally:
                server1.shutdown()
                server1.server_close()
                thread1.join(timeout=5)

            # Re-open against the same SQLite file without reseeding.
            server2 = create_server(db_path, port=0, initial_data=None)
            thread2 = threading.Thread(target=server2.serve_forever, daemon=True)
            thread2.start()
            try:
                client2 = ReservationAPIClient(server2.base_url, api_token=DEFAULT_API_TOKEN)
                found = client2.lookup_reservation(confirmation_id=cid)
                self.assertEqual(found["reservations"][0]["guest_name"], "Taylor Morgan")
                audit = client2.audit(limit=10)
                self.assertGreaterEqual(audit["stats"]["counts"]["audit_log"], 2)
                self.assertEqual(audit["notification_outbox"][0]["confirmation_id"], cid)
                self.assertEqual(audit["notification_outbox"][0]["recipient_phone_masked"], "***-0134")
            finally:
                server2.shutdown()
                server2.server_close()
                thread2.join(timeout=5)

            with closing(sqlite3.connect(str(db_path))) as conn:
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")

    def test_http_server_auth_invalid_json_and_module_wrappers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "api.sqlite"
            server = create_server(db_path, port=0, api_token="secret-test-token", initial_data=DEFAULT_DEMO_SEED)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                health_req = Request(f"{server.base_url}/health")
                with urlopen(health_req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")

                bad_auth = Request(
                    f"{server.base_url}/v1/availability?date=2026-05-16&time=19:00&party_size=2",
                    headers={"Authorization": "Bearer wrong-token"},
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(bad_auth, timeout=5)
                self.assertEqual(ctx.exception.code, 401)
                ctx.exception.close()

                bad_json = Request(
                    f"{server.base_url}/v1/reservations",
                    data=b"{not-json",
                    method="POST",
                    headers={
                        "Authorization": "Bearer secret-test-token",
                        "Content-Type": "application/json",
                        "X-Request-ID": "req-invalid-json",
                    },
                )
                with self.assertRaises(HTTPError) as json_ctx:
                    urlopen(bad_json, timeout=5)
                self.assertEqual(json_ctx.exception.code, 400)
                self.assertEqual(json_ctx.exception.headers.get("X-Request-ID"), "req-invalid-json")
                json_ctx.exception.close()

                old_url = os.environ.get("BISTRO_API_URL")
                old_tok = os.environ.get("BISTRO_API_TOKEN")
                os.environ["BISTRO_API_URL"] = server.base_url
                os.environ["BISTRO_API_TOKEN"] = "secret-test-token"
                try:
                    avail = env_check_availability("2026-05-20", "19:00", 2.0)
                    self.assertTrue(avail["available"])
                    created = env_create_reservation("Jordan Vega", "415-555-0166", "2026-05-20", "19:00", 2)
                    self.assertEqual(created["status"], "confirmed")
                    found = env_lookup_reservation(confirmation_id=created["confirmation_id"])
                    self.assertEqual(found["reservations"][0]["confirmation_id"], created["confirmation_id"])
                    updated = env_modify_reservation(
                        created["confirmation_id"], "415-555-0166", "update_notes", new_notes="High chair"
                    )
                    self.assertEqual(updated["status"], "notes_updated")
                finally:
                    if old_url is None:
                        os.environ.pop("BISTRO_API_URL", None)
                    else:
                        os.environ["BISTRO_API_URL"] = old_url
                    if old_tok is None:
                        os.environ.pop("BISTRO_API_TOKEN", None)
                    else:
                        os.environ["BISTRO_API_TOKEN"] = old_tok
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

            client = ReservationAPIClient(server.base_url, api_token="secret-test-token")
            with self.assertRaises(BackendAPIError):
                client.check_availability("2026-05-20", "19:00", 2)

    def test_non_loopback_requires_explicit_secret_and_patch_rejects_conflicting_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "bind.sqlite"
            for bad_token in ("", DEFAULT_API_TOKEN):
                with self.assertRaises(ValueError):
                    create_server(db_path, host="0.0.0.0", port=0, api_token=bad_token)

            server = create_server(db_path, port=0, api_token="explicit-secret", initial_data=DEFAULT_DEMO_SEED)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = ReservationAPIClient(server.base_url, api_token="explicit-secret")
                resp = client._request(
                    "PATCH",
                    "/v1/reservations/VB-1042",
                    body={
                        "confirmation_id": "VB-1088",
                        "phone": "555-0188",
                        "action": "cancel",
                    },
                )
                self.assertEqual(resp["error"], "conflicting_confirmation_id")
                # Ensure neither reservation was mutated.
                self.assertEqual(client.lookup_reservation(confirmation_id="VB-1042")["reservations"][0]["status"], "confirmed")
                self.assertEqual(client.lookup_reservation(confirmation_id="VB-1088")["reservations"][0]["status"], "confirmed")
                surrogate_create = client.create_reservation("\ud800", "415-555-0123", "2026-05-20", "19:00", 2)
                self.assertEqual(surrogate_create["error"], "invalid_json")
                surrogate_modify = client.modify_reservation("\ud800", "415-555-0123", "cancel")
                self.assertEqual(surrogate_modify["error"], "invalid_json")
                semicolon_resp = client._request(
                    "PATCH",
                    "/v1/reservations/VB-1042;extra",
                    body={"phone": "555-0142", "action": "cancel"},
                )
                self.assertEqual(semicolon_resp["error"], "not_found")
                self.assertEqual(client.lookup_reservation(confirmation_id="VB-1042")["reservations"][0]["status"], "confirmed")
                with self.assertRaises(BackendAPIError):
                    client.lookup_reservation(guest_name="\ud800")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_rejected_post_and_incomplete_body_do_not_corrupt_connection_or_db(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "keepalive.sqlite"
            server = create_server(db_path, port=0, api_token="keepalive-secret", initial_data=DEFAULT_DEMO_SEED)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                host, port = server.server_address
                conn = HTTPConnection(host, port, timeout=5)
                try:
                    # Send a 401 POST with an unread JSON body, then immediately send a valid POST on the same HTTPConnection.
                    payload = json.dumps(
                        {
                            "guest_name": "Should Fail",
                            "phone": "415-555-0199",
                            "date": "2026-05-20",
                            "time": "19:00",
                            "party_size": 2,
                        }
                    ).encode("utf-8")
                    conn.request(
                        "POST",
                        "/v1/reservations",
                        body=payload,
                        headers={"Authorization": "Bearer wrong", "Content-Type": "application/json"},
                    )
                    r1 = conn.getresponse()
                    r1.read()
                    self.assertEqual(r1.status, 401)

                    valid_payload = json.dumps(
                        {
                            "guest_name": "Clean Reuse",
                            "phone": "415-555-0155",
                            "date": "2026-05-20",
                            "time": "19:00",
                            "party_size": 2,
                        }
                    ).encode("utf-8")
                    conn.request(
                        "POST",
                        "/v1/reservations",
                        body=valid_payload,
                        headers={"Authorization": "Bearer keepalive-secret", "Content-Type": "application/json"},
                    )
                    r2 = conn.getresponse()
                    body2 = json.loads(r2.read().decode("utf-8"))
                    self.assertEqual(r2.status, 201)
                    self.assertEqual(body2["guest_name"], "Clean Reuse")
                finally:
                    conn.close()

                # Truncated Content-Length body must return 400 incomplete_body and never insert into SQLite.
                before_count = server.db.stats()["counts"]["reservations"]
                truncated = b'{"guest_name":"Partial","phone":"415-555-0191","date":"2026-05-21","time":"19:00","party_size":2}'
                with socket.create_connection((host, port), timeout=5) as sock:
                    req_bytes = (
                        f"POST /v1/reservations HTTP/1.1\r\n"
                        f"Host: {host}:{port}\r\n"
                        f"Authorization: Bearer keepalive-secret\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(truncated) + 25}\r\n"
                        f"\r\n"
                    ).encode("ascii") + truncated
                    sock.sendall(req_bytes)
                    sock.shutdown(socket.SHUT_WR)
                    chunks: list[bytes] = []
                    while chunk := sock.recv(4096):
                        chunks.append(chunk)
                    resp_raw = b"".join(chunks).decode("utf-8", errors="replace")
                self.assertIn("400", resp_raw.splitlines()[0])
                self.assertIn("incomplete_body", resp_raw)
                self.assertEqual(server.db.stats()["counts"]["reservations"], before_count)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_client_wraps_malformed_json_and_truncated_responses_in_backend_api_error(self):
        def _serve_once(raw_http_response: bytes):
            srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv_sock.bind(("127.0.0.1", 0))
            srv_sock.listen(1)
            host, port = srv_sock.getsockname()

            def _accept():
                conn, _ = srv_sock.accept()
                try:
                    conn.recv(2048)
                    conn.sendall(raw_http_response)
                finally:
                    conn.close()
                    srv_sock.close()

            t = threading.Thread(target=_accept, daemon=True)
            t.start()
            return f"http://{host}:{port}", t

        for bad_resp in (
            b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n{bad-json",
            b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n{\"status\":",
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 7\r\n\r\nnotjson",
            b"HTTP/1.1 409 Conflict\r\nContent-Length: 20\r\n\r\n{\"error\":\"bad\xffbyte\"}",
        ):
            url, t = _serve_once(bad_resp)
            client = ReservationAPIClient(url, api_token="tok", timeout=2.0)
            with self.assertRaises(BackendAPIError):
                client.check_availability("2026-05-20", "19:00", 2)
            t.join(timeout=5)

    def test_bounded_confirmation_id_collision_returns_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = ReservationDatabase(Path(tmpdir) / "id.sqlite", initial_data=DEFAULT_DEMO_SEED)

            class _FixedUUID:
                hex = "deadbeefcafebabe"

            with patch("backend.db.uuid.uuid4", return_value=_FixedUUID()):
                status1, first = db.create_reservation("First Guest", "415-555-0101", "2026-05-20", "19:00", 2)
                self.assertEqual(status1, 201)
                self.assertEqual(first["confirmation_id"], "VB-DEADBEEF")
                status2, second = db.create_reservation("Second Guest", "415-555-0102", "2026-05-20", "19:00", 2)
                self.assertEqual(status2, 503)
                self.assertEqual(second["error"], "id_generation_exhausted")

    def test_full_parity_suite_passes_against_agent_tools(self):
        results = run_parity_suite(ROOT / "agent" / "tools.py")
        failures = [f"{r.name}: {r.detail}" for r in results if not r.passed]
        self.assertEqual(failures, [])
        self.assertGreaterEqual(len(results), 69)

    def test_transactional_rollback_and_non_reset_seed_and_status_and_get_body(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "tx.sqlite"
            db = ReservationDatabase(
                db_path,
                initial_data={
                    "capacity_per_slot": 10,
                    "current_date": "2026-05-14",
                    "reservations": [{"guest_name": "First Guest", "phone": "415-555-0100", "date": "2026-05-20", "time": "19:00", "party_size": 2}],
                },
            )
            # Non-reset seed allocates next ID without colliding on VB-1000 and preserves existing settings.
            db.seed(
                {"reservations": [{"guest_name": "Second Guest", "phone": "415-555-0101", "date": "2026-05-20", "time": "20:00", "party_size": 2}]},
                reset=False,
            )
            snap = db.snapshot_reservations()
            self.assertEqual(set(snap), {"VB-1000", "VB-1001"})
            stats_before = db.stats()
            self.assertEqual(stats_before["capacity_per_slot"], 10)
            self.assertEqual(stats_before["current_date"], "2026-05-14")

            # Unsupported seed status, malformed container (None/str/list), numeric phone, or oversized party_size raises ValueError without erasing DB.
            for bad_seed in (
                {"reservations": None},
                {"reservations": "invalid"},
                {"reservations": ["not-a-dict"]},
                {"reservations": [{"guest_name": "Bad", "phone": 4155550140.0, "date": "2026-05-20", "time": "19:00"}]},
                {"reservations": [{"guest_name": "Bad", "phone": "415-555-0102", "date": "2026-05-20", "time": "19:00", "party_size": 9223372036854775808}]},
                {"reservations": [{"guest_name": "Bad", "phone": "415-555-0102", "date": "2026-05-20", "time": "19:00", "status": "pending"}]},
            ):
                with self.assertRaises(ValueError):
                    db.seed(bad_seed, reset=True)
            self.assertEqual(set(db.snapshot_reservations()), {"VB-1000", "VB-1001"})

            # 1,200 ASCII tokens in guest_name lookup stays within SQLite expression-depth limits.
            many_tokens = " ".join(["First"] * 1200)
            status_many, payload_many = db.lookup_reservation(guest_name=many_tokens)
            self.assertEqual(status_many, 200)
            self.assertEqual(payload_many["reservations"][0]["confirmation_id"], "VB-1000")

            # Force outbox write failure during create_reservation -> entire transaction rolls back.
            with patch.object(db, "_enqueue_sms", side_effect=RuntimeError("sms queue failure")):
                with self.assertRaises(RuntimeError):
                    db.create_reservation("Rollback Guest", "415-555-0155", "2026-05-20", "19:00", 2)
            self.assertEqual(db.stats()["counts"], stats_before["counts"])
            self.assertEqual(set(db.snapshot_reservations()), {"VB-1000", "VB-1001"})

            # Force audit_log failure during modify_reservation -> status/date remain unchanged.
            with patch.object(db, "_write_audit", side_effect=RuntimeError("audit failure")):
                with self.assertRaises(RuntimeError):
                    db.modify_reservation("VB-1000", "415-555-0100", "reschedule", new_time="20:30")
            self.assertEqual(db.snapshot_reservations()["VB-1000"]["time"], "19:00")
            self.assertEqual(db.stats()["counts"], stats_before["counts"])

            # Non-ASCII server token rejected cleanly.
            with self.assertRaises(ValueError):
                create_server(db_path, port=0, api_token="tökén")

            server = create_server(db_path, port=0, api_token="ascii-secret")
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                host, port = server.server_address
                # Non-ASCII Authorization header returns 401 cleanly instead of 500/TypeError.
                with socket.create_connection((host, port), timeout=5) as sock:
                    raw_req = (
                        f"GET /v1/reservations?confirmation_id=VB-1000 HTTP/1.1\r\n"
                        f"Host: {host}:{port}\r\n"
                        f"Authorization: Bearer tökén\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("utf-8")
                    sock.sendall(raw_req)
                    chunks = []
                    while chunk := sock.recv(4096):
                        chunks.append(chunk)
                    resp_401 = b"".join(chunks).decode("utf-8")
                self.assertIn("401", resp_401.splitlines()[0])
                self.assertIn("unauthorized", resp_401)

                # GET /health with body is rejected and closed cleanly, and subsequent GET /health succeeds.
                conn = HTTPConnection(host, port, timeout=5)
                try:
                    conn.request("GET", "/health", body=b'{"smuggled": true}', headers={"Content-Type": "application/json"})
                    r_bad = conn.getresponse()
                    r_bad.read()
                    self.assertEqual(r_bad.status, 400)

                    conn.request("GET", "/health")
                    r_ok = conn.getresponse()
                    body_ok = json.loads(r_ok.read().decode("utf-8"))
                    self.assertEqual(r_ok.status, 200)
                    self.assertEqual(body_ok["status"], "ok")

                    # Unquoted 5,000-digit int, unsupported Transfer-Encoding, and duplicate Content-Length return 400.
                    conn.request(
                        "POST",
                        "/v1/reservations",
                        body=('{"party_size": ' + ("9" * 5000) + '}').encode("ascii"),
                        headers={"Authorization": "Bearer ascii-secret", "Content-Type": "application/json"},
                    )
                    r_int = conn.getresponse()
                    r_int_body = json.loads(r_int.read().decode("utf-8"))
                    self.assertEqual(r_int.status, 400)
                    self.assertEqual(r_int_body["error"], "invalid_json")

                    # Escaped lone Unicode surrogate returns 400 invalid_json cleanly instead of SQLite UnicodeEncodeError.
                    conn.request(
                        "POST",
                        "/v1/reservations",
                        body=b'{"guest_name":"\\ud800","phone":"415-555-0123","date":"2026-05-20","time":"19:00","party_size":2}',
                        headers={"Authorization": "Bearer ascii-secret", "Content-Type": "application/json"},
                    )
                    r_sur = conn.getresponse()
                    r_sur_body = json.loads(r_sur.read().decode("utf-8"))
                    self.assertEqual(r_sur.status, 400)
                    self.assertEqual(r_sur_body["error"], "invalid_json")
                finally:
                    conn.close()

                with socket.create_connection((host, port), timeout=5) as sock:
                    bad_headers = (
                        f"POST /v1/reservations HTTP/1.1\r\n"
                        f"Host: {host}:{port}\r\n"
                        f"Authorization: Bearer ascii-secret\r\n"
                        f"Content-Length: 2\r\n"
                        f"Content-Length: 5\r\n"
                        f"\r\n{{}}"
                    ).encode("ascii")
                    sock.sendall(bad_headers)
                    chunks = []
                    while chunk := sock.recv(4096):
                        chunks.append(chunk)
                    dup_cl_resp = b"".join(chunks).decode("utf-8", errors="replace")
                self.assertIn("ambiguous_content_length", dup_cl_resp)

                with socket.create_connection((host, port), timeout=5) as sock:
                    te_headers = (
                        f"POST /v1/reservations HTTP/1.1\r\n"
                        f"Host: {host}:{port}\r\n"
                        f"Authorization: Bearer ascii-secret\r\n"
                        f"Transfer-Encoding: gzip\r\n"
                        f"\r\n0\r\n\r\n"
                    ).encode("ascii")
                    sock.sendall(te_headers)
                    chunks = []
                    while chunk := sock.recv(4096):
                        chunks.append(chunk)
                    te_resp = b"".join(chunks).decode("utf-8", errors="replace")
                self.assertIn("unsupported_transfer_encoding", te_resp)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_parity_suite_catches_swallowed_sqlite_nonjson_type_mismatch_shared_seed_and_sig(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_tools = Path(tmpdir) / "bad_tools.py"
            bad_tools.write_text(
                "\n".join(
                    [
                        "def init_state(initial_state=None):",
                        "    # Reuses caller dict (broken shared seed) and attaches non-JSON set.",
                        "    state = initial_state if isinstance(initial_state, dict) else {'reservations': {}}",
                        "    state['seen_sets'] = {'bad'}",
                        "    return state",
                        "def check_availability(_state, date, time, party_size, exclude_confirmation_id=''):",
                        "    try:",
                        "        import sqlite3",
                        "        sqlite3.connect(':memory:')",
                        "    except Exception:",
                        "        pass",
                        "    return {'available': 1, 'date': date, 'weekday': 'Saturday', 'time': time, 'party_size': 2, 'seats_left': 14, 'nearby_available_times': []}",
                        "def create_reservation(_state, name, phone, date, time, party_size, notes=''):",
                        "    return {'confirmation_id': 'VB-FAKE1234', 'guest_name': name, 'status': 'confirmed'}",
                        "def lookup_reservation(_state, phone='', guest_name='', confirmation_id=''):",
                        "    return None",
                        "def modify_reservation(_state, confirmation_id, phone, action, new_date='', new_time='', new_party_size=0, new_notes=None):",
                        "    print('noisy diag without newline', end='', flush=True)",
                        "    try:",
                        "        import subprocess",
                        "        subprocess.run(['true'], check=False)",
                        "    except Exception:",
                        "        pass",
                        "    return {'error': 'not_found'}",
                    ]
                ),
                encoding="utf-8",
            )
            results = {r.name: r for r in run_parity_suite(bad_tools)}
            self.assertFalse(results["schema_signatures_match"].passed)
            self.assertIn("name", results["schema_signatures_match"].detail)
            self.assertFalse(results["init_state_plain_json"].passed)
            self.assertIn("non-JSON type set", results["init_state_plain_json"].detail)
            self.assertFalse(results["offline_state_isolation_and_zero_db_mutation"].passed)

            # Reordered lookup parameters succeed, non-dict return fails without aborting suite,
            # short 4-hex confirmation ID fails, and swallowed subprocess attempt fails cleanly.
            edge_tools = Path(tmpdir) / "edge_tools.py"
            write_target = Path(tmpdir) / "leaked_audit.txt"
            edge_tools.write_text(
                "\n".join(
                    [
                        "def init_state(initial_state=None):",
                        "    return {'reservations': dict((initial_state or {}).get('reservations') or {})}",
                        "def check_availability(_state, date, time, party_size, exclude_confirmation_id=''):",
                        "    print('progress chunk', end='', flush=True)",
                        "    return {'available': True}",
                        "def create_reservation(_state, guest_name, phone, date, time, party_size, notes=''):",
                        "    return {'confirmation_id': 'VB-1234', 'guest_name': guest_name, 'status': 'confirmed'}",
                        "def lookup_reservation(_state, phone='', guest_name='', confirmation_id=''):",
                        "    return None",
                        "def modify_reservation(_state, confirmation_id, phone, action, new_date='', new_time='', new_party_size=0, new_notes=None):",
                        "    try:",
                        f"        with open({str(write_target)!r}, 'w', encoding='utf-8') as fh:",
                        "            fh.write('leaked')",
                        "    except Exception:",
                        "        pass",
                        "    return {'error': 'not_found'}",
                    ]
                ),
                encoding="utf-8",
            )
            edge_results = {r.name: r for r in run_parity_suite(edge_tools)}
            self.assertTrue(edge_results["schema_signatures_match"].passed)
            self.assertFalse(edge_results["happy_create_and_lookup_roundtrip"].passed)
            self.assertIn("VB-[0-9A-F]{8}", edge_results["happy_create_and_lookup_roundtrip"].detail)
            self.assertFalse(edge_results["happy_lookup_by_name"].passed)
            self.assertIn("unexpected NoneType", edge_results["happy_lookup_by_name"].detail)
            self.assertFalse(edge_results["happy_update_notes"].passed)
            self.assertIn("open_write", edge_results["happy_update_notes"].detail)
            self.assertFalse(write_target.exists())

            # External file read from neighbor JSON fails both via staging isolation and read audit hook.
            ext_tools = Path(tmpdir) / "ext_tools.py"
            (Path(tmpdir) / "neighbor_spec.json").write_text('{"secret": true}', encoding="utf-8")
            ext_tools.write_text(
                "\n".join(
                    [
                        "import pathlib",
                        "def init_state(initial_state=None):",
                        "    return {'reservations': {}}",
                        "def check_availability(_state, date, time, party_size, exclude_confirmation_id=''):",
                        f"    text = pathlib.Path({str(Path(tmpdir) / 'neighbor_spec.json')!r}).read_text(encoding='utf-8')",
                        "    return {'available': bool(text)}",
                        "def create_reservation(_state, guest_name, phone, date, time, party_size, notes=''):",
                        "    return {'error': 'nope'}",
                        "def lookup_reservation(_state, confirmation_id='', guest_name='', phone=''):",
                        "    return {'error': 'not_found'}",
                        "def modify_reservation(_state, confirmation_id, phone, action, new_date='', new_time='', new_party_size=0, new_notes=None):",
                        "    return {'error': 'not_found'}",
                    ]
                ),
                encoding="utf-8",
            )
            ext_results = {r.name: r for r in run_parity_suite(ext_tools)}
            self.assertFalse(ext_results["happy_check_availability"].passed)
            self.assertIn("open_external_read", ext_results["happy_check_availability"].detail)

            sqlite_tools = Path(tmpdir) / "sqlite_tools.py"
            sqlite_tools.write_text(
                "\n".join(
                    [
                        "def init_state(initial_state=None):",
                        "    return {'reservations': dict((initial_state or {}).get('reservations') or {})}",
                        "def check_availability(_state, date, time, party_size, exclude_confirmation_id=''):",
                        "    try:",
                        "        import sqlite3",
                        "        sqlite3.connect(':memory:')",
                        "    except Exception:",
                        "        pass",
                        "    return {'available': True}",
                        "def create_reservation(_state, guest_name, phone, date, time, party_size, notes=''):",
                        "    return {'error': 'nope'}",
                        "def lookup_reservation(_state, confirmation_id='', guest_name='', phone=''):",
                        "    return {'error': 'not_found'}",
                        "def modify_reservation(_state, confirmation_id, phone, action, new_date='', new_time='', new_party_size=0, new_notes=None):",
                        "    return {'error': 'not_found'}",
                    ]
                ),
                encoding="utf-8",
            )
            sqlite_results = {r.name: r for r in run_parity_suite(sqlite_tools)}
            self.assertFalse(sqlite_results["happy_check_availability"].passed)
            self.assertIn("Forbidden side effect", sqlite_results["happy_check_availability"].detail)

            # Also verify bool vs int type check (available: 1 instead of True, exact match otherwise) fails,
            # while switching 1 -> True passes happy_check_availability cleanly; plus site-packages & missing --tools checks.
            type_tools = Path(tmpdir) / "type_tools.py"
            avail_template = (
                "    return {'available': %s, 'date': date, 'weekday': 'Saturday', 'time': time, "
                "'party_size': 2, 'seats_left': 14, 'nearby_available_times': ['18:30', '19:30', '18:00']}"
            )
            type_tools.write_text(
                "\n".join(
                    [
                        "def init_state(initial_state=None):",
                        "    res = dict((initial_state or {}).get('reservations') or {})",
                        "    return {'reservations': res}",
                        "def check_availability(_state, date, time, party_size, exclude_confirmation_id=''):",
                        avail_template % "1",
                        "def create_reservation(_state, guest_name, phone, date, time, party_size, notes=''):",
                        "    return {'error': 'nope'}",
                        "def lookup_reservation(_state, confirmation_id='', guest_name='', phone=''):",
                        "    return {'error': 'not_found'}",
                        "def modify_reservation(_state, confirmation_id, phone, action, new_date='', new_time='', new_party_size=0, new_notes=None):",
                        "    return {'error': 'not_found'}",
                    ]
                ),
                encoding="utf-8",
            )
            type_results = {r.name: r for r in run_parity_suite(type_tools)}
            self.assertFalse(type_results["happy_check_availability"].passed)
            self.assertIn('"available": 1', type_results["happy_check_availability"].detail)
            type_tools.write_text(type_tools.read_text(encoding="utf-8").replace("'available': 1", "'available': True"), encoding="utf-8")
            bool_results = {r.name: r for r in run_parity_suite(type_tools)}
            self.assertTrue(bool_results["happy_check_availability"].passed)

            # Third-party site-packages import fails in -S isolated worker.
            site_dir = Path(tmpdir) / "site-packages"
            site_dir.mkdir()
            (site_dir / "fake_pkg.py").write_text("VALUE = True\n", encoding="utf-8")
            site_tools = Path(tmpdir) / "site_tools.py"
            site_tools.write_text(
                "\n".join(
                    [
                        "import sys",
                        f"sys.path.insert(0, {str(site_dir)!r})",
                        "def init_state(initial_state=None):",
                        "    return {'reservations': {}}",
                        "def check_availability(_state, date, time, party_size, exclude_confirmation_id=''):",
                        "    import fake_pkg",
                        "    return {'available': fake_pkg.VALUE}",
                        "def create_reservation(_state, guest_name, phone, date, time, party_size, notes=''):",
                        "    return {'error': 'nope'}",
                        "def lookup_reservation(_state, confirmation_id='', guest_name='', phone=''):",
                        "    return {'error': 'not_found'}",
                        "def modify_reservation(_state, confirmation_id, phone, action, new_date='', new_time='', new_party_size=0, new_notes=None):",
                        "    return {'error': 'not_found'}",
                    ]
                ),
                encoding="utf-8",
            )
            site_results = {r.name: r for r in run_parity_suite(site_tools)}
            self.assertFalse(site_results["happy_check_availability"].passed)
            self.assertIn("open_external_read", site_results["happy_check_availability"].detail)

            with self.assertRaises(FileNotFoundError):
                run_parity_suite(Path(tmpdir) / "missing_tools.py")

    def test_demo_real_backend_script_runs_and_refuses_existing_db_without_force_reset(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "demo_real_backend.py"), "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("Live HTTP + SQLite backend started", proc.stdout)
        self.assertIn("ReservationAPIClient raised BackendAPIError", proc.stdout)
        self.assertIn("Production SQLite untouched during simulation? True", proc.stdout)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "existing.sqlite"
            ReservationDatabase(db_path, initial_data={"reservations": [{"confirmation_id": "VB-KEEP", "guest_name": "Keep Guest", "phone": "415-555-0100", "date": "2026-05-20", "time": "19:00", "party_size": 2}]})
            refused = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "demo_real_backend.py"), "--db", str(db_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(refused.returncode, 2)
            self.assertIn("Refusing to overwrite", refused.stderr)
            db_check = ReservationDatabase(db_path)
            self.assertIn("VB-KEEP", db_check.snapshot_reservations())

    def test_database_rejects_invalid_client_url(self):
        with self.assertRaises(ValueError):
            ReservationAPIClient("ftp://127.0.0.1:8780")
        with tempfile.TemporaryDirectory() as tmpdir:
            db = ReservationDatabase(Path(tmpdir) / "empty.sqlite")
            self.assertEqual(db.stats()["counts"]["reservations"], 0)


if __name__ == "__main__":
    unittest.main()
