"""Production HTTP client wrappers for the Bistro Verbena receptionist tools."""

from __future__ import annotations

from http.client import HTTPException
import json
import math
import os
import socket
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen
import uuid

from backend.api_server import DEFAULT_API_TOKEN

DOMAIN_ERROR_STATUSES = {400, 403, 404, 409, 422}


class BackendAPIError(RuntimeError):
    """Raised when the HTTP reservation backend is unreachable, unauthenticated, or fails."""

    def __init__(self, message: str, *, status: int | None = None, payload: dict | None = None):
        super().__init__(message)
        self.status = status
        self.payload = payload


def _serialize_query_party_size(value: Any) -> str:
    """Preserve finite integral floats as integer strings over HTTP query params."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value)


class ReservationAPIClient:
    """Synchronous HTTP REST client talking to the Bistro Verbena backend server."""

    def __init__(self, base_url: str, api_token: str = DEFAULT_API_TOKEN, timeout: float = 10.0):
        parsed = urlparse(str(base_url or "").strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Unsupported backend base URL: {base_url!r}")
        self.base_url = str(base_url).rstrip("/")
        self.api_token = str(api_token or "")
        self.timeout = float(timeout)

    def _request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        require_auth: bool = True,
    ) -> dict[str, Any]:
        try:
            url = f"{self.base_url}{path}"
            if query:
                url = f"{url}?{urlencode(query)}"
            headers = {
                "Accept": "application/json",
                "X-Request-ID": f"cli-{uuid.uuid4().hex[:10]}",
            }
            if require_auth:
                headers["Authorization"] = f"Bearer {self.api_token}"
            data: bytes | None = None
            if body is not None:
                # Escape lone surrogates with ensure_ascii=True so the server can return its
                # structured 400 invalid_json error instead of failing on UTF-8 encode here.
                data = json.dumps(body, ensure_ascii=True).encode("ascii")
                headers["Content-Type"] = "application/json; charset=utf-8"

            req = Request(url, data=data, method=method, headers=headers)
            with urlopen(req, timeout=self.timeout) as resp:
                status = resp.status
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise BackendAPIError("Backend returned non-object JSON", status=status)
                return parsed
        except HTTPError as exc:
            try:
                raw_err = exc.read().decode("utf-8")
                parsed_err = json.loads(raw_err)
            except (
                OSError,
                HTTPException,
                TimeoutError,
                socket.timeout,
                UnicodeDecodeError,
                json.JSONDecodeError,
                ValueError,
                RecursionError,
            ) as err_exc:
                raise BackendAPIError(
                    f"Backend HTTP {exc.code} unreadable response: {err_exc}",
                    status=exc.code,
                ) from err_exc
            if exc.code in DOMAIN_ERROR_STATUSES and isinstance(parsed_err, dict):
                return parsed_err
            raise BackendAPIError(
                f"Backend HTTP {exc.code}: {raw_err}",
                status=exc.code,
                payload=parsed_err if isinstance(parsed_err, dict) else None,
            ) from exc
        except (
            URLError,
            HTTPException,
            TimeoutError,
            socket.timeout,
            OSError,
            UnicodeEncodeError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValueError,
            TypeError,
            RecursionError,
        ) as exc:
            raise BackendAPIError(f"Backend transport or protocol failure at {self.base_url}: {exc}") from exc

    def health(self) -> dict[str, Any]:
        """Check backend /health without requiring Bearer auth."""
        return self._request("GET", "/health", require_auth=False)

    def audit(self, limit: int = 50) -> dict[str, Any]:
        """Fetch recent audit log and masked SMS outbox rows."""
        return self._request("GET", "/v1/audit", query={"limit": int(limit)})

    def check_availability(
        self,
        date: str,
        time: str,
        party_size: Any,
        exclude_confirmation_id: str = "",
    ) -> dict[str, Any]:
        """Query GET /v1/availability for seat capacity and alternatives."""
        query: dict[str, Any] = {
            "date": str(date),
            "time": str(time),
            "party_size": _serialize_query_party_size(party_size),
        }
        if exclude_confirmation_id:
            query["exclude_confirmation_id"] = str(exclude_confirmation_id)
        return self._request("GET", "/v1/availability", query=query)

    def create_reservation(
        self,
        guest_name: str,
        phone: str,
        date: str,
        time: str,
        party_size: Any,
        notes: str = "",
    ) -> dict[str, Any]:
        """Call POST /v1/reservations to create a persisted reservation."""
        return self._request(
            "POST",
            "/v1/reservations",
            body={
                "guest_name": guest_name,
                "phone": phone,
                "date": date,
                "time": time,
                "party_size": party_size,
                "notes": notes,
            },
        )

    def lookup_reservation(
        self,
        confirmation_id: str = "",
        guest_name: str = "",
        phone: Any = "",
    ) -> dict[str, Any]:
        """Call GET /v1/reservations to search by ID or guest name."""
        if phone is not None and not isinstance(phone, str):
            return {
                "error": "phone_required",
                "message": "Do not pass a masked phone number; omit phone or pass the guest's full phone number.",
            }
        query: dict[str, Any] = {}
        if confirmation_id:
            query["confirmation_id"] = str(confirmation_id)
        if guest_name:
            query["guest_name"] = str(guest_name)
        if phone:
            query["phone"] = phone
        return self._request("GET", "/v1/reservations", query=query)

    def modify_reservation(
        self,
        confirmation_id: str,
        phone: str,
        action: str,
        new_date: str = "",
        new_time: str = "",
        new_party_size: Any = 0,
        new_notes: str | None = None,
    ) -> dict[str, Any]:
        """Call PATCH /v1/reservations/<id> to reschedule, update notes, or cancel."""
        cid = confirmation_id.strip() if isinstance(confirmation_id, str) else ""
        if cid and "/" not in cid:
            try:
                cid.encode("utf-8")
                path = f"/v1/reservations/{quote(cid, safe='')}"
            except UnicodeEncodeError:
                path = "/v1/reservations"
        else:
            path = "/v1/reservations"
        body: dict[str, Any] = {
            "confirmation_id": confirmation_id,
            "phone": phone,
            "action": action,
            "new_date": new_date,
            "new_time": new_time,
            "new_party_size": new_party_size,
        }
        if new_notes is not None:
            body["new_notes"] = new_notes
        return self._request("PATCH", path, body=body)


def _env_client() -> ReservationAPIClient:
    base_url = os.environ.get("BISTRO_API_URL", "http://127.0.0.1:8780")
    token = os.environ.get("BISTRO_API_TOKEN", DEFAULT_API_TOKEN)
    return ReservationAPIClient(base_url, api_token=token)


def check_availability(
    date: str,
    time: str,
    party_size: Any,
    exclude_confirmation_id: str = "",
) -> dict[str, Any]:
    """Module-level production tool wrapper calling the configured HTTP API."""
    return _env_client().check_availability(
        date=date,
        time=time,
        party_size=party_size,
        exclude_confirmation_id=exclude_confirmation_id,
    )


def create_reservation(
    guest_name: str,
    phone: str,
    date: str,
    time: str,
    party_size: Any,
    notes: str = "",
) -> dict[str, Any]:
    """Module-level production tool wrapper calling the configured HTTP API."""
    return _env_client().create_reservation(
        guest_name=guest_name,
        phone=phone,
        date=date,
        time=time,
        party_size=party_size,
        notes=notes,
    )


def lookup_reservation(
    confirmation_id: str = "",
    guest_name: str = "",
    phone: str = "",
) -> dict[str, Any]:
    """Module-level production tool wrapper calling the configured HTTP API."""
    return _env_client().lookup_reservation(
        confirmation_id=confirmation_id,
        guest_name=guest_name,
        phone=phone,
    )


def modify_reservation(
    confirmation_id: str,
    phone: str,
    action: str,
    new_date: str = "",
    new_time: str = "",
    new_party_size: Any = 0,
    new_notes: str | None = None,
) -> dict[str, Any]:
    """Module-level production tool wrapper calling the configured HTTP API."""
    return _env_client().modify_reservation(
        confirmation_id=confirmation_id,
        phone=phone,
        action=action,
        new_date=new_date,
        new_time=new_time,
        new_party_size=new_party_size,
        new_notes=new_notes,
    )
