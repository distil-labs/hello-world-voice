"""Interactive Bistro Verbena UI wiring GPT-6 Luna live to the SQLite WAL + HTTP backend.

Serves `web/heavy_db.html` on localhost (`--port`, default 8768) alongside the real
authenticated HTTP REST server (`backend/api_server.py`) backed by SQLite WAL
(`backend/db.py`). Each tool call executes over Bearer HTTP and updates the live
`reservations`, `audit_log`, `notification_outbox`, `guests`, and `settings` views.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.api_server import DEFAULT_API_TOKEN, create_server  # noqa: E402
from backend.client_tools import BackendAPIError, ReservationAPIClient  # noqa: E402
from backend.db import DEFAULT_DEMO_SEED  # noqa: E402

MAX_JSON_BODY_BYTES = 262_144


def load_api_key(key_file: str | None = None, direct_key: str | None = None) -> str:
    """Resolve an API key from a file or direct value without exposing secrets."""
    if key_file:
        raw = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            secret = str(json.loads(raw)["secret"]).strip()
            if not secret:
                raise ValueError("API key secret must be nonempty")
            return secret
        if not raw:
            raise ValueError("API key file is empty")
        return raw
    if direct_key and str(direct_key).strip():
        return str(direct_key).strip()
    raise ValueError(
        "Set RECEPTIONIST_API_KEY_FILE (or RECEPTIONIST_API_KEY / RECEPTIONIST_BASELINE_API_KEY_FILE)"
    )


def mask_phone(phone: str) -> str:
    """Return a privacy-safe ***-XXXX mask for UI table display."""
    digits = "".join(ch for ch in str(phone or "") if ch.isdigit())
    return f"***-{digits[-4:]}" if len(digits) >= 4 else "***"


def resolve_llm_settings(model_override: str | None = None) -> tuple[Any, str]:
    """Create the OpenAI-compatible client and target model name from environment variables."""
    from openai import OpenAI

    model_name = (
        model_override
        or os.environ.get("RECEPTIONIST_BASELINE_MODEL")
        or os.environ.get("RECEPTIONIST_MODEL")
    )
    if not model_name:
        raise ValueError("Set RECEPTIONIST_BASELINE_MODEL (or RECEPTIONIST_MODEL / --model)")

    base_url = (
        os.environ.get("RECEPTIONIST_BASELINE_BASE_URL")
        or os.environ.get("RECEPTIONIST_BASE_URL")
        or "https://inference.distillabs.ai/v1"
    )
    key_file = os.environ.get("RECEPTIONIST_BASELINE_API_KEY_FILE") or os.environ.get("RECEPTIONIST_API_KEY_FILE")
    direct_key = os.environ.get("RECEPTIONIST_BASELINE_API_KEY") or os.environ.get("RECEPTIONIST_API_KEY")
    api_key = load_api_key(key_file, direct_key)
    return OpenAI(base_url=base_url, api_key=api_key, timeout=60.0), str(model_name)


def _route_for_tool(name: str, args: dict[str, Any]) -> str:
    """Return the REST method + path corresponding to one reservation tool call."""
    if name == "check_availability":
        date = args.get("date", "")
        tm = args.get("time", "")
        party = args.get("party_size", "")
        return f"GET /v1/availability?date={date}&time={tm}&party_size={party}"
    if name == "create_reservation":
        return "POST /v1/reservations"
    if name == "lookup_reservation":
        return "GET /v1/reservations"
    if name == "modify_reservation":
        cid = args.get("confirmation_id", "<id>")
        return f"PATCH /v1/reservations/{cid}"
    raise ValueError(f"Unsupported tool: {name}")


class LiveHeavyBackendState:
    """Thread-safe controller owning the SQLite WAL + HTTP REST backend and LLM client."""

    def __init__(
        self,
        db_path: Path,
        *,
        llm_client: Any = None,
        model_name: str | None = None,
    ):
        """Initialize the SQLite + HTTP REST backend and model configuration."""
        self.db_path = Path(db_path)
        self.lock = threading.Lock()
        self.chat_lock = threading.Lock()
        contract = json.loads((ROOT / "agent" / "job_description.json").read_text(encoding="utf-8"))
        self.system_prompt: str = contract["task_description"]
        self.tools_schema: list[dict[str, Any]] = contract["tools"]

        if llm_client is not None:
            self.client_llm = llm_client
            self.model_name = model_name or "openai.gpt-6-luna"
        else:
            self.client_llm, self.model_name = resolve_llm_settings(model_override=model_name)

        self.backend_server = None
        self.backend_client: ReservationAPIClient | None = None
        self.backend_url = ""
        self.last_backend_error = ""
        self._start_backend(seed=True)

    def _start_backend(self, *, seed: bool) -> None:
        if self.backend_server is not None:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if seed:
            for suffix in ("", "-wal", "-shm"):
                p = Path(f"{self.db_path}{suffix}")
                if p.exists():
                    p.unlink()
        srv = create_server(
            self.db_path,
            host="127.0.0.1",
            port=0,
            api_token=DEFAULT_API_TOKEN,
            initial_data=DEFAULT_DEMO_SEED if seed else None,
        )
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.backend_server = srv
        self.backend_url = srv.base_url
        self.backend_client = ReservationAPIClient(srv.base_url, api_token=DEFAULT_API_TOKEN, timeout=10.0)
        self.last_backend_error = ""

    def stop_backend(self) -> None:
        """Stop the live HTTP REST server cleanly to demonstrate transport failure."""
        with self.lock:
            srv = self.backend_server
            self.backend_server = None
        if srv is not None:
            srv.shutdown()
            srv.server_close()

    def start_backend(self) -> None:
        """Restart the HTTP REST server against the existing SQLite database."""
        with self.lock:
            self._start_backend(seed=False)

    def reset_db(self) -> None:
        """Stop and reseed the SQLite WAL database back to DEFAULT_DEMO_SEED."""
        self.stop_backend()
        with self.lock:
            self._start_backend(seed=True)

    def snapshot_db(self) -> dict[str, Any]:
        """Query the SQLite WAL database directly and return masked UI table rows."""
        with self.lock:
            running = self.backend_server is not None
            url = self.backend_url
            last_err = self.last_backend_error

        row_counts: dict[str, int] = {}
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0])
            for tbl in ("settings", "guests", "reservations", "audit_log", "notification_outbox"):
                row_counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])

            res_rows = []
            for row in conn.execute(
                """
                SELECT r.confirmation_id, g.guest_name, r.date, r.time, r.party_size,
                       r.notes, r.status, g.phone_raw
                FROM reservations r
                JOIN guests g ON r.guest_id = g.id
                ORDER BY r.date, r.time, r.confirmation_id
                """
            ).fetchall():
                item = dict(row)
                item["phone_masked"] = mask_phone(item.pop("phone_raw"))
                res_rows.append(item)

            guest_rows = [
                {
                    "id": r["id"],
                    "guest_name": r["guest_name"],
                    "phone_masked": mask_phone(r["phone_raw"]),
                    "created_at": r["created_at"],
                }
                for r in conn.execute("SELECT id, guest_name, phone_raw, created_at FROM guests ORDER BY id").fetchall()
            ]
            audit_rows = [
                {
                    "id": r["id"],
                    "created_at": r["created_at"],
                    "request_id": r["request_id"],
                    "action": r["action"],
                    "confirmation_id": r["confirmation_id"],
                    "outcome": r["outcome"],
                    "details": json.loads(r["details_json"]),
                }
                for r in conn.execute(
                    "SELECT id, created_at, request_id, action, confirmation_id, outcome, details_json "
                    "FROM audit_log ORDER BY id"
                ).fetchall()
            ]
            outbox_rows = [
                {
                    "id": r["id"],
                    "created_at": r["created_at"],
                    "channel": r["channel"],
                    "recipient_phone_masked": mask_phone(r["recipient_phone"]),
                    "confirmation_id": r["confirmation_id"],
                    "template": r["template"],
                    "payload": json.loads(r["payload_json"]),
                    "status": r["status"],
                }
                for r in conn.execute(
                    "SELECT id, created_at, channel, recipient_phone, confirmation_id, "
                    "template, payload_json, status FROM notification_outbox ORDER BY id"
                ).fetchall()
            ]
            settings_rows = [
                dict(r) for r in conn.execute("SELECT key, value, updated_at FROM settings ORDER BY key").fetchall()
            ]

        db_bytes = sum(
            p.stat().st_size for suffix in ("", "-wal", "-shm") if (p := Path(f"{self.db_path}{suffix}")).exists()
        )
        return {
            "model_label": self.model_name,
            "backend_running": running,
            "backend_url": url,
            "last_backend_error": last_err,
            "journal_mode": journal_mode,
            "db_bytes": db_bytes,
            "row_counts": row_counts,
            "tables": {
                "reservations": res_rows,
                "guests": guest_rows,
                "audit_log": audit_rows,
                "notification_outbox": outbox_rows,
                "settings": settings_rows,
            },
        }

    def execute_http_tool(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], str, float, int | str, bool]:
        """Run one tool call through ReservationAPIClient over Bearer HTTP."""
        with self.lock:
            client = self.backend_client
        assert client is not None
        route = _route_for_tool(name, args)
        dispatch = {
            "check_availability": client.check_availability,
            "create_reservation": client.create_reservation,
            "lookup_reservation": client.lookup_reservation,
            "modify_reservation": client.modify_reservation,
        }

        t0 = time.perf_counter()
        try:
            result = dispatch[name](**args)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self.lock:
                self.last_backend_error = ""
            if "error" in result:
                conflict = result["error"] in ("slot_full", "duplicate_reservation", "reservation_already_cancelled")
                http_status: int | str = 409 if conflict else 400
            elif name == "create_reservation":
                http_status = "201 Created"
            else:
                http_status = "200 OK"
            return result, route, ms, http_status, True
        except BackendAPIError as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            msg = str(exc)
            with self.lock:
                self.last_backend_error = msg
            return {"error": "backend_unavailable", "message": msg}, route, ms, "ERR", False


def _is_valid_content_length(raw: str | None) -> int | None:
    """Validate HTTP Content-Length header as nonempty ASCII digits within the size bound."""
    if raw is None:
        return 0
    stripped = raw.strip()
    if not stripped or not stripped.isdigit() or not stripped.isascii():
        return None
    length = int(stripped)
    if length < 0 or length > MAX_JSON_BODY_BYTES:
        return None
    return length


def make_handler(state: LiveHeavyBackendState):
    """Build an HTTP handler class bound to one LiveHeavyBackendState controller."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _check_origin(self) -> bool:
            port = self.server.server_port
            host = self.headers.get("Host")
            if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                return False
            origin = self.headers.get("Origin")
            return origin in (None, f"http://{host}")

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            self._send_bytes(json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", status)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send_bytes((ROOT / "web" / "heavy_db.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                if not self._check_origin():
                    self.send_error(403)
                    return
                self._send_json(state.snapshot_db())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if not self._check_origin():
                self.send_error(403)
                return
            length = _is_valid_content_length(self.headers.get("Content-Length"))
            if length is None:
                self._send_json({"error": "invalid_content_length"}, 400)
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                self._send_json({"error": "invalid_json"}, 400)
                return

            if self.path == "/api/reset":
                state.reset_db()
                self._send_json(state.snapshot_db())
                return
            if self.path == "/api/backend/toggle":
                if state.backend_server is not None:
                    state.stop_backend()
                else:
                    state.start_backend()
                self._send_json(state.snapshot_db())
                return
            if self.path != "/api/chat":
                self.send_error(404)
                return

            with state.chat_lock:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()

                def emit(ev: dict[str, Any]) -> None:
                    self.wfile.write((json.dumps(ev) + "\n").encode("utf-8"))
                    self.wfile.flush()

                t0 = time.perf_counter()
                messages: list[dict[str, Any]] = [{"role": "system", "content": state.system_prompt}]
                for m in body.get("messages", []):
                    if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                        messages.append({"role": m["role"], "content": m["content"]})

                tool_count = 0
                try:
                    for _ in range(6):
                        stream = state.client_llm.chat.completions.create(
                            model=state.model_name,
                            messages=messages,
                            tools=state.tools_schema,
                            tool_choice="auto",
                            stream=True,
                            reasoning_effort="none",
                            max_tokens=1024,
                        )
                        parts: list[str] = []
                        tool_acc: dict[int, dict[str, Any]] = {}
                        for chunk in stream:
                            if not chunk.choices:
                                continue
                            delta = chunk.choices[0].delta
                            if getattr(delta, "content", None):
                                parts.append(delta.content)
                                emit({"type": "token", "text": delta.content})
                            for tc in getattr(delta, "tool_calls", None) or []:
                                slot = tool_acc.setdefault(
                                    tc.index,
                                    {
                                        "id": tc.id or f"call_{tc.index}",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if tc.id:
                                    slot["id"] = tc.id
                                if tc.function and tc.function.name:
                                    slot["function"]["name"] += tc.function.name
                                if tc.function and tc.function.arguments:
                                    slot["function"]["arguments"] += tc.function.arguments

                        ordered = [tool_acc[k] for k in sorted(tool_acc)]
                        text = "".join(parts)
                        msg_entry: dict[str, Any] = {"role": "assistant", "content": text or None}
                        if ordered:
                            msg_entry["tool_calls"] = ordered
                        messages.append(msg_entry)

                        if not ordered:
                            break

                        for tc in ordered:
                            tool_count += 1
                            fn_name = tc["function"]["name"]
                            fn_args = json.loads(tc["function"]["arguments"] or "{}")
                            result, route, ms, http_status, ok = state.execute_http_tool(fn_name, fn_args)
                            emit({
                                "type": "tool",
                                "name": fn_name,
                                "http": route,
                                "tool_ms": ms,
                                "http_status": http_status,
                                "ok": ok,
                                "arguments": fn_args,
                                "result": result,
                                "db": state.snapshot_db(),
                            })
                            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result)})

                    emit({
                        "type": "done",
                        "tool_count": tool_count,
                        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "db": state.snapshot_db(),
                    })
                except Exception as exc:
                    emit({"type": "error", "message": str(exc)})

    return Handler


def create_app_server(
    db_path: str | Path,
    *,
    port: int = 0,
    llm_client: Any = None,
    model_name: str | None = None,
) -> tuple[ThreadingHTTPServer, LiveHeavyBackendState]:
    """Create the heavy-DB UI HTTP server and its LiveHeavyBackendState controller."""
    state = LiveHeavyBackendState(Path(db_path), llm_client=llm_client, model_name=model_name)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    return server, state


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint starting the live heavy-DB + Luna UI server."""
    parser = argparse.ArgumentParser(description="Run the live Luna + heavy SQLite WAL & HTTP UI.")
    parser.add_argument("--port", type=int, default=8768, help="Loopback UI port (default: 8768).")
    parser.add_argument(
        "--db",
        default=".demo-secrets/bistro_verbena_ui.sqlite",
        help="SQLite database path (default: .demo-secrets/bistro_verbena_ui.sqlite).",
    )
    parser.add_argument("--model", default=None, help="Optional override model/endpoint name.")
    args = parser.parse_args(argv)

    server, state = create_app_server(ROOT / args.db, port=args.port, model_name=args.model)
    print(
        f"Live Luna + Heavy SQLite UI: http://127.0.0.1:{server.server_port}/ (backend={state.backend_url})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop_backend()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
