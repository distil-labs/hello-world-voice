"""Authenticated HTTP REST API server backed by ReservationDatabase."""

from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import socket
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit
import uuid

from backend.db import DEFAULT_DEMO_SEED, ReservationDatabase

DEFAULT_API_TOKEN = "bistro-verbena-local-dev-token"
MAX_BODY_BYTES = 65536
BODY_READ_TIMEOUT_SECONDS = 5.0


def _validate_utf8_strings(value: Any) -> None:
    """Reject lone Unicode surrogates in parsed JSON keys/values before SQLite writes."""
    stack = [value]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            cur.encode("utf-8")
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str):
                    k.encode("utf-8")
                stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)


def is_loopback_host(host: str) -> bool:
    """Return True when host refers to loopback (localhost or a loopback IP)."""
    cleaned = str(host or "").strip().rstrip(".").lower()
    if not cleaned:
        return False
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_server_binding(host: str, api_token: str) -> str:
    """Reject empty, non-ASCII, or shared default credentials on non-loopback listeners."""
    token = str(api_token or "")
    if not token or not token.isascii() or "\r" in token or "\n" in token:
        raise ValueError("api_token must be a nonempty ASCII string without control characters")
    if not is_loopback_host(host) and hmac.compare_digest(token, DEFAULT_API_TOKEN):
        raise ValueError(
            "Non-loopback ReservationAPIServer requires an explicit non-default api_token"
        )
    return token


class ReservationAPIServer(ThreadingHTTPServer):
    """Threaded HTTP REST server for Bistro Verbena backed by SQLite."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        db: ReservationDatabase,
        *,
        api_token: str = DEFAULT_API_TOKEN,
    ):
        host = str(server_address[0])
        self.api_token = validate_server_binding(host, api_token)
        self.db = db
        super().__init__(server_address, ReservationAPIHandler)

    @property
    def base_url(self) -> str:
        """Return the bound HTTP base URL for local clients."""
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"


class ReservationAPIHandler(BaseHTTPRequestHandler):
    """HTTP request handler exposing REST endpoints with bearer auth and request IDs."""

    server: ReservationAPIServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def _request_id(self) -> str:
        incoming = str(self.headers.get("X-Request-ID") or "").strip()
        return incoming or f"req-{uuid.uuid4().hex[:12]}"

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        request_id: str,
        close: bool = False,
    ) -> None:
        if close:
            self.close_connection = True
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Request-ID", request_id)
        if close:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _require_auth(self, request_id: str, *, close_on_fail: bool = False) -> bool:
        header = str(self.headers.get("Authorization") or "")
        if not header.startswith("Bearer "):
            self._send_json(
                401,
                {"error": "unauthorized", "message": "Missing Bearer token."},
                request_id=request_id,
                close=close_on_fail,
            )
            return False
        token = header[len("Bearer ") :]
        if not token.isascii() or not hmac.compare_digest(token, self.server.api_token):
            self._send_json(
                401,
                {"error": "unauthorized", "message": "Invalid Bearer token."},
                request_id=request_id,
                close=close_on_fail,
            )
            return False
        return True

    def _read_exact(self, length: int) -> bytes:
        chunks: list[bytes] = []
        remaining = length
        prev_timeout = self.connection.gettimeout()
        self.connection.settimeout(BODY_READ_TIMEOUT_SECONDS)
        try:
            while remaining > 0:
                chunk = self.rfile.read(remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
        finally:
            self.connection.settimeout(prev_timeout)
        return b"".join(chunks)

    def _has_body_framing(self) -> bool:
        return bool(
            (self.headers.get_all("Transfer-Encoding") or [])
            or (self.headers.get_all("Content-Length") or [])
        )

    def _read_json_body(self, request_id: str) -> dict[str, Any] | None:
        if self.headers.get_all("Transfer-Encoding"):
            self._send_json(
                400,
                {"error": "unsupported_transfer_encoding"},
                request_id=request_id,
                close=True,
            )
            return None
        raw_lengths = self.headers.get_all("Content-Length") or []
        if len(raw_lengths) > 1:
            self._send_json(
                400,
                {"error": "ambiguous_content_length"},
                request_id=request_id,
                close=True,
            )
            return None
        raw_len = raw_lengths[0] if raw_lengths else None
        if raw_len is None:
            length = 0
        else:
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(
                    400,
                    {"error": "invalid_content_length"},
                    request_id=request_id,
                    close=True,
                )
                return None
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_json(
                413,
                {"error": "payload_too_large"},
                request_id=request_id,
                close=True,
            )
            return None
        try:
            raw = self._read_exact(length) if length else b"{}"
        except (TimeoutError, socket.timeout, OSError):
            self._send_json(
                408,
                {"error": "request_timeout"},
                request_id=request_id,
                close=True,
            )
            return None
        if length and len(raw) != length:
            self._send_json(
                400,
                {"error": "incomplete_body"},
                request_id=request_id,
                close=True,
            )
            return None
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
            self._send_json(400, {"error": "invalid_json"}, request_id=request_id, close=True)
            return None
        if not isinstance(data, dict):
            self._send_json(400, {"error": "invalid_json"}, request_id=request_id, close=True)
            return None
        try:
            _validate_utf8_strings(data)
        except (UnicodeEncodeError, RecursionError):
            self._send_json(400, {"error": "invalid_json"}, request_id=request_id, close=True)
            return None
        return data

    def do_GET(self) -> None:
        request_id = self._request_id()
        if self.headers.get_all("Transfer-Encoding"):
            self._send_json(
                400,
                {"error": "get_body_not_supported"},
                request_id=request_id,
                close=True,
            )
            return
        raw_lengths = self.headers.get_all("Content-Length") or []
        if len(raw_lengths) > 1:
            self._send_json(
                400,
                {"error": "get_body_not_supported"},
                request_id=request_id,
                close=True,
            )
            return
        if raw_lengths:
            try:
                content_len = int(raw_lengths[0])
            except ValueError:
                content_len = -1
            if content_len != 0:
                self._send_json(
                    400,
                    {"error": "get_body_not_supported"},
                    request_id=request_id,
                    close=True,
                )
                return

        parsed = urlsplit(self.path)
        path = parsed.path

        if path == "/health":
            stats = self.server.db.stats()
            self._send_json(
                200,
                {
                    "status": "ok",
                    "backend": "sqlite+http",
                    "db_path": self.server.db.db_path.name,
                    "stats": stats,
                },
                request_id=request_id,
            )
            return

        if not self._require_auth(request_id):
            return

        query = {k: vals[0] for k, vals in parse_qs(parsed.query, keep_blank_values=True).items()}

        if path == "/v1/availability":
            status, payload = self.server.db.check_availability(
                date=query.get("date", ""),
                time=query.get("time", ""),
                party_size=query.get("party_size", ""),
                exclude_confirmation_id=query.get("exclude_confirmation_id", ""),
                request_id=request_id,
                actor="http_api",
            )
            self._send_json(status, payload, request_id=request_id)
            return

        if path == "/v1/reservations":
            status, payload = self.server.db.lookup_reservation(
                confirmation_id=query.get("confirmation_id", ""),
                guest_name=query.get("guest_name", ""),
                phone=query.get("phone", ""),
                request_id=request_id,
                actor="http_api",
            )
            self._send_json(status, payload, request_id=request_id)
            return

        if path == "/v1/audit":
            try:
                limit = int(query.get("limit", "50"))
            except ValueError:
                limit = 50
            self._send_json(200, self.server.db.audit_summary(limit=limit), request_id=request_id)
            return

        self._send_json(404, {"error": "not_found"}, request_id=request_id)

    def do_POST(self) -> None:
        request_id = self._request_id()
        has_body = self._has_body_framing()
        if not self._require_auth(request_id, close_on_fail=has_body):
            return
        parsed = urlsplit(self.path)
        if parsed.path != "/v1/reservations":
            self._send_json(404, {"error": "not_found"}, request_id=request_id, close=has_body)
            return
        body = self._read_json_body(request_id)
        if body is None:
            return
        status, payload = self.server.db.create_reservation(
            guest_name=body.get("guest_name", ""),
            phone=body.get("phone", ""),
            date=body.get("date", ""),
            time=body.get("time", ""),
            party_size=body.get("party_size", 0),
            notes=body.get("notes", ""),
            request_id=request_id,
            actor="http_api",
        )
        self._send_json(status, payload, request_id=request_id)

    def do_PATCH(self) -> None:
        request_id = self._request_id()
        has_body = self._has_body_framing()
        if not self._require_auth(request_id, close_on_fail=has_body):
            return
        parsed = urlsplit(self.path)
        path = parsed.path
        if path != "/v1/reservations" and not path.startswith("/v1/reservations/"):
            self._send_json(404, {"error": "not_found"}, request_id=request_id, close=has_body)
            return
        body = self._read_json_body(request_id)
        if body is None:
            return

        path_cid = ""
        if path.startswith("/v1/reservations/"):
            path_cid = unquote(path[len("/v1/reservations/") :]).strip()
        body_raw_cid = body.get("confirmation_id")
        body_cid = "" if body_raw_cid is None else str(body_raw_cid).strip()
        if path_cid and body_cid and path_cid.upper() != body_cid.upper():
            self._send_json(
                400,
                {
                    "error": "conflicting_confirmation_id",
                    "message": "URL confirmation_id does not match request body confirmation_id.",
                },
                request_id=request_id,
            )
            return
        confirmation_id = body_cid or path_cid

        status, payload = self.server.db.modify_reservation(
            confirmation_id=confirmation_id,
            phone=body.get("phone", ""),
            action=body.get("action", ""),
            new_date=body.get("new_date", ""),
            new_time=body.get("new_time", ""),
            new_party_size=body.get("new_party_size", 0),
            new_notes=body.get("new_notes"),
            request_id=request_id,
            actor="http_api",
        )
        self._send_json(status, payload, request_id=request_id)


def create_server(
    db_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    api_token: str = DEFAULT_API_TOKEN,
    initial_data: dict | None = None,
) -> ReservationAPIServer:
    """Create a configured ReservationAPIServer bound to host:port."""
    validated_token = validate_server_binding(host, api_token)
    db = ReservationDatabase(db_path, initial_data=initial_data)
    return ReservationAPIServer((host, port), db, api_token=validated_token)


def main(argv: list[str] | None = None) -> int:
    """Run the Bistro Verbena SQLite + HTTP API server from the command line."""
    parser = argparse.ArgumentParser(description="Run the Bistro Verbena SQLite + HTTP REST backend.")
    parser.add_argument(
        "--db",
        default=".demo-secrets/bistro_verbena.sqlite",
        help="Path to SQLite database file (default: .demo-secrets/bistro_verbena.sqlite).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8780, help="Bind port (default: 8780).")
    parser.add_argument(
        "--token",
        default=DEFAULT_API_TOKEN,
        help="Bearer token for /v1/* endpoints (must be set explicitly when binding non-loopback hosts).",
    )
    parser.add_argument("--seed", action="store_true", help="Reset and seed demo reservations on startup.")
    args = parser.parse_args(argv)

    server = create_server(
        Path(args.db),
        host=args.host,
        port=args.port,
        api_token=args.token,
        initial_data=DEFAULT_DEMO_SEED if args.seed else None,
    )
    print(f"Bistro Verbena backend listening on {server.base_url} (db={server.db.db_path})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
