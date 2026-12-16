"""SQLite-backed relational persistence and business rules for Bistro Verbena."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import copy
import datetime
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
import uuid

SLOTS = ("17:00", "17:30", "18:00", "18:30", "19:00", "19:30", "20:00", "20:30", "21:00")
VALID_STATUSES = {"confirmed", "cancelled"}
DEFAULT_CAPACITY = 16
MAX_PARTY_SIZE = 8
MAX_SEED_PARTY_SIZE = 10000
MAX_SEED_CAPACITY = 100000
EVENTS_EMAIL = "events@bistroverbena.example"
DEFAULT_CURRENT_DATE = "2026-05-12"

DEFAULT_DEMO_SEED = {
    "capacity_per_slot": 16,
    "current_date": DEFAULT_CURRENT_DATE,
    "reservations": {
        "VB-1042": {
            "confirmation_id": "VB-1042",
            "guest_name": "Alex Rivera",
            "phone": "555-0142",
            "date": "2026-05-16",
            "time": "19:00",
            "party_size": 2,
            "notes": "",
            "status": "confirmed",
        },
        "VB-1088": {
            "confirmation_id": "VB-1088",
            "guest_name": "Maya Chen",
            "phone": "555-0188",
            "date": "2026-05-15",
            "time": "18:30",
            "party_size": 3,
            "notes": "",
            "status": "confirmed",
        },
    },
}

_PHONE_EXT_RE = re.compile(r"(?:ext\.?|extension|x)\s*\d+\s*$", re.IGNORECASE)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS guests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guest_name TEXT NOT NULL,
    phone_raw TEXT NOT NULL,
    phone_canonical TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reservations (
    confirmation_id TEXT PRIMARY KEY,
    guest_id INTEGER NOT NULL REFERENCES guests(id),
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    party_size INTEGER NOT NULL CHECK (party_size > 0),
    notes TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('confirmed', 'cancelled')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    request_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    confirmation_id TEXT NOT NULL DEFAULT '',
    outcome TEXT NOT NULL,
    details_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notification_outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    channel TEXT NOT NULL,
    recipient_phone TEXT NOT NULL,
    confirmation_id TEXT NOT NULL,
    template TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued'
);

CREATE INDEX IF NOT EXISTS idx_reservations_slot_status
    ON reservations (date, time, status);
CREATE INDEX IF NOT EXISTS idx_guests_name
    ON guests (guest_name);
CREATE INDEX IF NOT EXISTS idx_reservations_guest_id
    ON reservations (guest_id);
"""


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def _phone_digits(phone: str) -> str:
    cleaned = _PHONE_EXT_RE.sub("", str(phone or "").strip())
    return "".join(ch for ch in cleaned if ch.isdigit())


def _validate_phone(phone: str) -> str | None:
    digits = _phone_digits(phone)
    base = _PHONE_EXT_RE.sub("", str(phone or "").strip())
    if not re.fullmatch(r"\+?[0-9() .-]+", base) or not (7 <= len(digits) <= 15):
        return "Invalid phone number. Provide a contact number with at least 7 digits."
    return None


def _canonical_phone_digits(phone: str) -> str:
    if _validate_phone(phone):
        return ""
    digits = _phone_digits(phone)
    return digits[1:] if len(digits) in (8, 11) and digits.startswith("1") else digits


def _phones_match(a: str, b: str) -> bool:
    da, db = _canonical_phone_digits(a), _canonical_phone_digits(b)
    if not da or not db:
        return False
    if da == db:
        return True
    if {len(da), len(db)} == {7, 10}:
        longer, shorter = (da, db) if len(da) == 10 else (db, da)
        return longer.endswith(shorter)
    return False


def _coerce_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else None
    if isinstance(value, str):
        s = value.strip()
        if len(s) <= 64 and re.fullmatch(r"[+-]?\d+", s):
            try:
                return int(s)
            except ValueError:
                return None
    return None


def _normalize_date(raw: object) -> str:
    s = str(raw or "").strip()
    if m := re.fullmatch(r"(\d{4})/(\d{2})/(\d{2})", s):
        s = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    try:
        return datetime.date.fromisoformat(s).isoformat()
    except ValueError:
        return s


def _normalize_time(raw: object) -> str:
    s = str(raw or "").strip()
    if m := re.fullmatch(r"(\d{1,2}):(\d{2})(?::00)?", s):
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    if m := re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\.?", s, flags=re.IGNORECASE):
        hour = int(m.group(1))
        minute = int(m.group(2) or "0")
        ampm = m.group(3).lower()
        if 1 <= hour <= 12 and 0 <= minute <= 59:
            if ampm == "a":
                hour = 0 if hour == 12 else hour
            else:
                hour = 12 if hour == 12 else hour + 12
            return f"{hour:02d}:{minute:02d}"
    return s


def _mask_phone(phone: str) -> str:
    digits = _phone_digits(phone)
    return f"***-{digits[-4:]}" if len(digits) >= 4 else "***"


def _weekday_for(date_str: str) -> str:
    try:
        return datetime.date.fromisoformat(str(date_str)).strftime("%A")
    except ValueError:
        return ""


def _slot_minutes(time_str: str) -> int:
    hour, minute = time_str.split(":")
    return int(hour) * 60 + int(minute)


def _validate_slot(
    date: str,
    time: str,
    party_size: object,
    current_date: str = DEFAULT_CURRENT_DATE,
) -> str | None:
    size = _coerce_int(party_size)
    if size is None or size < 1:
        return "party_size must be a positive integer."
    if size > MAX_PARTY_SIZE:
        return f"Parties of 9 or more cannot be booked automatically. Contact {EVENTS_EMAIL}."
    date_n = _normalize_date(date)
    time_n = _normalize_time(time)
    try:
        parsed_date = datetime.date.fromisoformat(date_n)
    except ValueError:
        return "Invalid date format. Use YYYY-MM-DD."
    try:
        today = datetime.date.fromisoformat(str(current_date or DEFAULT_CURRENT_DATE))
    except ValueError:
        today = datetime.date.fromisoformat(DEFAULT_CURRENT_DATE)
    if parsed_date < today:
        return f"Cannot book a date in the past. Today is {today.isoformat()}."
    if parsed_date.weekday() == 0:
        return "Bistro Verbena is closed on Mondays. Dinner service is Tuesday-Sunday, 17:00-22:00 (last seating 21:00)."
    if time_n not in SLOTS:
        return "Outside seating hours. Available seating times are 17:00 to 21:00 in 30-minute intervals (closed 22:00)."
    return None


def _public_record(row: sqlite3.Row | dict) -> dict:
    rec = dict(row)
    out = {
        "confirmation_id": str(rec["confirmation_id"]),
        "guest_name": str(rec["guest_name"]),
        "date": str(rec["date"]),
        "time": str(rec["time"]),
        "party_size": int(rec["party_size"]),
        "notes": str(rec.get("notes", "")),
        "status": str(rec["status"]),
        "phone_masked": _mask_phone(str(rec.get("phone_raw", rec.get("phone", "")))),
    }
    weekday = _weekday_for(out["date"])
    if weekday:
        out["weekday"] = weekday
    return out


class ReservationDatabase:
    """Thread-safe SQLite repository with audit logging and SMS outbox side effects."""

    def __init__(self, db_path: str | Path, initial_data: dict | None = None):
        """Initialize schema on disk and optionally seed initial restaurant state."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect(write=False) as conn:
            conn.executescript(_SCHEMA_SQL)
        with self._connect(write=True) as conn:
            existing_cap = conn.execute(
                "SELECT value FROM settings WHERE key = 'capacity_per_slot'"
            ).fetchone()
            if existing_cap is None and initial_data is None:
                now = _utc_now()
                conn.execute(
                    "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("capacity_per_slot", str(DEFAULT_CAPACITY), now),
                )
                conn.execute(
                    "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("current_date", DEFAULT_CURRENT_DATE, now),
                )
        if initial_data is not None:
            self.seed(initial_data, reset=True)

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA busy_timeout = 5000")
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if write and conn.in_transaction:
                conn.execute("COMMIT")
        except BaseException:
            if write and conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _get_settings(self, conn: sqlite3.Connection) -> tuple[int, str]:
        rows = {
            row["key"]: row["value"]
            for row in conn.execute("SELECT key, value FROM settings").fetchall()
        }
        try:
            cap = max(1, int(rows.get("capacity_per_slot", DEFAULT_CAPACITY)))
        except (TypeError, ValueError):
            cap = DEFAULT_CAPACITY
        current_date = str(rows.get("current_date") or DEFAULT_CURRENT_DATE).strip() or DEFAULT_CURRENT_DATE
        return cap, current_date

    def _seats_booked(
        self,
        conn: sqlite3.Connection,
        date: str,
        time: str,
        exclude_id: str | None = None,
    ) -> int:
        if exclude_id:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(party_size), 0) AS total
                FROM reservations
                WHERE status = 'confirmed' AND date = ? AND time = ? AND confirmation_id != ?
                """,
                (date, time, exclude_id),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(party_size), 0) AS total
                FROM reservations
                WHERE status = 'confirmed' AND date = ? AND time = ?
                """,
                (date, time),
            ).fetchone()
        return int(row["total"]) if row is not None else 0

    def _nearby_times(
        self,
        conn: sqlite3.Connection,
        cap: int,
        date: str,
        time: str,
        party_size: int,
        exclude_id: str | None = None,
    ) -> list[str]:
        target = _slot_minutes(time)
        candidates = [
            slot
            for slot in SLOTS
            if slot != time
            and (cap - self._seats_booked(conn, date, slot, exclude_id=exclude_id)) >= party_size
        ]
        candidates.sort(key=lambda slot: (abs(_slot_minutes(slot) - target), slot))
        return candidates[:3]

    def _write_audit(
        self,
        conn: sqlite3.Connection,
        *,
        request_id: str,
        actor: str,
        action: str,
        confirmation_id: str,
        outcome: str,
        details: dict,
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_log
                (created_at, request_id, actor, action, confirmation_id, outcome, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _utc_now(),
                str(request_id or ""),
                str(actor or "api"),
                action,
                str(confirmation_id or ""),
                outcome,
                json.dumps(details, sort_keys=True),
            ),
        )

    def _enqueue_sms(
        self,
        conn: sqlite3.Connection,
        *,
        phone: str,
        confirmation_id: str,
        template: str,
        payload: dict,
    ) -> None:
        conn.execute(
            """
            INSERT INTO notification_outbox
                (created_at, channel, recipient_phone, confirmation_id, template, payload_json, status)
            VALUES (?, 'sms', ?, ?, ?, ?, 'queued')
            """,
            (
                _utc_now(),
                str(phone or ""),
                confirmation_id,
                template,
                json.dumps(payload, sort_keys=True),
            ),
        )

    def seed(self, initial_data: dict | None, *, reset: bool = True) -> dict:
        """Load initial capacity, reference date, guests, and reservations into SQLite."""
        if initial_data is not None and not isinstance(initial_data, dict):
            raise ValueError("initial_data must be a dict or None")
        raw = copy.deepcopy(initial_data) if isinstance(initial_data, dict) else {}
        has_cap = "capacity_per_slot" in raw
        cap = raw.get("capacity_per_slot", DEFAULT_CAPACITY)
        try:
            cap = max(1, min(int(cap), MAX_SEED_CAPACITY))
        except (TypeError, ValueError):
            cap = DEFAULT_CAPACITY
        has_current_date = isinstance(raw.get("current_date"), str) and bool(raw["current_date"].strip())
        current_date = raw["current_date"].strip() if has_current_date else DEFAULT_CURRENT_DATE

        if "reservations" in raw:
            raw_res = raw["reservations"]
            if not isinstance(raw_res, (dict, list)):
                raise ValueError("Initial reservations must be a dict or list")
        else:
            raw_res = {}
        items = list(raw_res.values()) if isinstance(raw_res, dict) else list(raw_res)
        for rec in items:
            if not isinstance(rec, dict):
                raise ValueError("Each initial reservation must be a dict")
        explicit = [
            str(rec["confirmation_id"]).strip().upper()
            for rec in items
            if str(rec.get("confirmation_id") or "").strip()
        ]
        if len(explicit) != len(set(explicit)):
            raise ValueError("Duplicate confirmation_id in initial reservations")

        validated_items: list[dict] = []
        for rec in items:
            size = _coerce_int(rec.get("party_size", 2))
            if size is None or size <= 0 or size > MAX_SEED_PARTY_SIZE:
                raise ValueError(f"Initial party_size must be an integer between 1 and {MAX_SEED_PARTY_SIZE}")
            if "phone" in rec and rec["phone"] is not None and not isinstance(rec["phone"], str):
                raise ValueError("Initial reservation phone must be a string or None")
            raw_status = rec.get("status", "confirmed")
            if not isinstance(raw_status, str) or raw_status.strip().lower() not in VALID_STATUSES:
                raise ValueError("Initial reservation status must be 'confirmed' or 'cancelled'")
            phone_raw = str(rec.get("phone", ""))
            validated_items.append(
                {
                    "explicit_cid": str(rec.get("confirmation_id") or "").strip().upper(),
                    "guest_name": str(rec.get("guest_name", "")),
                    "phone_raw": phone_raw,
                    "phone_canonical": _canonical_phone_digits(phone_raw),
                    "date": _normalize_date(rec.get("date", "")),
                    "time": _normalize_time(rec.get("time", "")),
                    "party_size": size,
                    "notes": str(rec.get("notes", "")),
                    "status": raw_status.strip().lower(),
                }
            )

        with self._lock, self._connect(write=True) as conn:
            now = _utc_now()
            if reset:
                conn.execute("DELETE FROM notification_outbox")
                conn.execute("DELETE FROM audit_log")
                conn.execute("DELETE FROM reservations")
                conn.execute("DELETE FROM guests")
                conn.execute("DELETE FROM settings")
                existing_ids: set[str] = set()
            else:
                existing_ids = {
                    str(r["confirmation_id"]).strip().upper()
                    for r in conn.execute("SELECT confirmation_id FROM reservations").fetchall()
                }
                if existing_ids & set(explicit):
                    raise ValueError("Duplicate confirmation_id in initial reservations")

            reserved = set(explicit) | existing_ids
            next_id = 1000
            prepared: list[dict] = []
            for item in validated_items:
                if item["explicit_cid"]:
                    cid = item["explicit_cid"]
                else:
                    while f"VB-{next_id:04d}" in reserved:
                        next_id += 1
                    cid = f"VB-{next_id:04d}"
                    reserved.add(cid)
                    next_id += 1
                prepared.append({**item, "confirmation_id": cid})

            if reset or has_cap:
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES ('capacity_per_slot', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (str(cap), now),
                )
            if reset or has_current_date:
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES ('current_date', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (current_date, now),
                )
            effective_cap, _ = self._get_settings(conn)
            for rec in prepared:
                cur = conn.execute(
                    """
                    INSERT INTO guests (guest_name, phone_raw, phone_canonical, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (rec["guest_name"], rec["phone_raw"], rec["phone_canonical"], now, now),
                )
                guest_id = cur.lastrowid
                conn.execute(
                    """
                    INSERT INTO reservations
                        (confirmation_id, guest_id, date, time, party_size, notes, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec["confirmation_id"],
                        guest_id,
                        rec["date"],
                        rec["time"],
                        rec["party_size"],
                        rec["notes"],
                        rec["status"],
                        now,
                        now,
                    ),
                )
            self._write_audit(
                conn,
                request_id="",
                actor="seed",
                action="seed",
                confirmation_id="",
                outcome="seeded",
                details={"reservation_count": len(prepared), "capacity_per_slot": effective_cap, "reset": reset},
            )
        return self.stats()

    def stats(self) -> dict:
        """Return current table counts and settings from SQLite."""
        with self._lock, self._connect(write=False) as conn:
            cap, current_date = self._get_settings(conn)
            counts = {}
            for table in ("guests", "reservations", "audit_log", "notification_outbox"):
                row = conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()
                counts[table] = int(row["c"]) if row is not None else 0
            confirmed_row = conn.execute(
                "SELECT COUNT(*) AS c FROM reservations WHERE status = 'confirmed'"
            ).fetchone()
        return {
            "capacity_per_slot": cap,
            "current_date": current_date,
            "confirmed_reservations": int(confirmed_row["c"]) if confirmed_row else 0,
            "counts": counts,
        }

    def audit_summary(self, limit: int = 50) -> dict:
        """Return recent audit_log and masked notification_outbox rows."""
        capped = max(1, min(200, int(limit)))
        with self._lock, self._connect(write=False) as conn:
            audit_rows = [
                {
                    "id": int(r["id"]),
                    "created_at": r["created_at"],
                    "request_id": r["request_id"],
                    "actor": r["actor"],
                    "action": r["action"],
                    "confirmation_id": r["confirmation_id"],
                    "outcome": r["outcome"],
                    "details": json.loads(r["details_json"]),
                }
                for r in conn.execute(
                    """
                    SELECT id, created_at, request_id, actor, action, confirmation_id, outcome, details_json
                    FROM audit_log
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (capped,),
                ).fetchall()
            ]
            outbox_rows = [
                {
                    "id": int(r["id"]),
                    "created_at": r["created_at"],
                    "channel": r["channel"],
                    "recipient_phone_masked": _mask_phone(r["recipient_phone"]),
                    "confirmation_id": r["confirmation_id"],
                    "template": r["template"],
                    "payload": json.loads(r["payload_json"]),
                    "status": r["status"],
                }
                for r in conn.execute(
                    """
                    SELECT id, created_at, channel, recipient_phone, confirmation_id, template, payload_json, status
                    FROM notification_outbox
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (capped,),
                ).fetchall()
            ]
        return {
            "stats": self.stats(),
            "audit_log": audit_rows,
            "notification_outbox": outbox_rows,
        }

    def snapshot_reservations(self) -> dict[str, dict]:
        """Return full reservation rows indexed by confirmation_id with masked phones."""
        with self._lock, self._connect(write=False) as conn:
            rows = conn.execute(
                """
                SELECT r.confirmation_id, g.guest_name, g.phone_raw,
                       r.date, r.time, r.party_size, r.notes, r.status
                FROM reservations r
                JOIN guests g ON g.id = r.guest_id
                ORDER BY r.confirmation_id
                """
            ).fetchall()
        return {str(row["confirmation_id"]): _public_record(row) for row in rows}

    def check_availability(
        self,
        date: str,
        time: str,
        party_size: object,
        exclude_confirmation_id: str = "",
        *,
        request_id: str = "",
        actor: str = "api",
    ) -> tuple[int, dict]:
        """Check remaining seating capacity for a slot and suggest nearby times."""
        with self._lock, self._connect(write=False) as conn:
            cap, current_date = self._get_settings(conn)
            date_n = _normalize_date(date)
            time_n = _normalize_time(time)
            size_n = _coerce_int(party_size)
            err = _validate_slot(date_n, time_n, size_n, current_date=current_date)
            if err or size_n is None:
                return 422, {
                    "available": False,
                    "error": err or "party_size must be a positive integer.",
                }
            exclude_id = str(exclude_confirmation_id or "").strip().upper() or None
            seats_left = max(0, cap - self._seats_booked(conn, date_n, time_n, exclude_id=exclude_id))
            return 200, {
                "available": seats_left >= size_n,
                "date": date_n,
                "weekday": datetime.date.fromisoformat(date_n).strftime("%A"),
                "time": time_n,
                "party_size": size_n,
                "seats_left": seats_left,
                "nearby_available_times": self._nearby_times(
                    conn, cap, date_n, time_n, size_n, exclude_id=exclude_id
                ),
            }

    def create_reservation(
        self,
        guest_name: str,
        phone: str,
        date: str,
        time: str,
        party_size: object,
        notes: str = "",
        *,
        request_id: str = "",
        actor: str = "api",
    ) -> tuple[int, dict]:
        """Create a guest + reservation row, write an audit row, and queue an SMS outbox row."""
        if not isinstance(guest_name, str) or not guest_name.strip():
            return 422, {"error": "guest_name is required."}
        if not isinstance(phone, str):
            return 422, {"error": "Invalid phone number. Provide a contact number with at least 7 digits."}
        if notes is not None and not isinstance(notes, str):
            return 422, {"error": "notes must be a string."}
        err_phone = _validate_phone(phone)
        if err_phone:
            return 422, {"error": err_phone}

        date_n = _normalize_date(date)
        time_n = _normalize_time(time)
        size_n = _coerce_int(party_size)

        with self._lock, self._connect(write=True) as conn:
            cap, current_date = self._get_settings(conn)
            err = _validate_slot(date_n, time_n, size_n, current_date=current_date)
            if err or size_n is None:
                return 422, {"error": err or "party_size must be a positive integer."}

            existing_rows = conn.execute(
                """
                SELECT r.confirmation_id, g.phone_raw
                FROM reservations r
                JOIN guests g ON g.id = r.guest_id
                WHERE r.status = 'confirmed' AND r.date = ? AND r.time = ?
                """,
                (date_n, time_n),
            ).fetchall()
            for existing in existing_rows:
                if _phones_match(phone, existing["phone_raw"]):
                    return 409, {
                        "error": "duplicate_reservation",
                        "message": "A confirmed reservation may already exist for this phone number at that time.",
                    }

            seats_left = max(0, cap - self._seats_booked(conn, date_n, time_n))
            if seats_left < size_n:
                return 409, {
                    "error": "slot_full",
                    "seats_left": seats_left,
                    "nearby_available_times": self._nearby_times(conn, cap, date_n, time_n, size_n),
                }

            cid = f"VB-{uuid.uuid4().hex[:8].upper()}"
            attempts = 0
            while conn.execute(
                "SELECT 1 FROM reservations WHERE confirmation_id = ?", (cid,)
            ).fetchone():
                attempts += 1
                if attempts >= 128:
                    return 503, {
                        "error": "id_generation_exhausted",
                        "message": "Unable to allocate a unique confirmation_id.",
                    }
                cid = f"VB-{uuid.uuid4().hex[:8].upper()}"

            now = _utc_now()
            clean_name = str(guest_name).strip()
            clean_phone = str(phone).strip()
            clean_notes = "" if notes is None else notes.strip()
            cur = conn.execute(
                """
                INSERT INTO guests (guest_name, phone_raw, phone_canonical, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_name, clean_phone, _canonical_phone_digits(clean_phone), now, now),
            )
            guest_id = cur.lastrowid
            conn.execute(
                """
                INSERT INTO reservations
                    (confirmation_id, guest_id, date, time, party_size, notes, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 'confirmed', ?, ?)
                """,
                (cid, guest_id, date_n, time_n, size_n, clean_notes, now, now),
            )
            record = _public_record(
                {
                    "confirmation_id": cid,
                    "guest_name": clean_name,
                    "phone_raw": clean_phone,
                    "date": date_n,
                    "time": time_n,
                    "party_size": size_n,
                    "notes": clean_notes,
                    "status": "confirmed",
                }
            )
            self._write_audit(
                conn,
                request_id=request_id,
                actor=actor,
                action="create_reservation",
                confirmation_id=cid,
                outcome="confirmed",
                details={"date": date_n, "time": time_n, "party_size": size_n},
            )
            self._enqueue_sms(
                conn,
                phone=clean_phone,
                confirmation_id=cid,
                template="reservation_confirmed",
                payload={"date": date_n, "time": time_n, "party_size": size_n},
            )
            return 201, record

    def lookup_reservation(
        self,
        confirmation_id: str = "",
        guest_name: str = "",
        phone: str = "",
        *,
        request_id: str = "",
        actor: str = "api",
    ) -> tuple[int, dict]:
        """Look up reservations by confirmation ID or prefix-matched guest name."""
        cid = str(confirmation_id or "").strip().upper()
        name = " ".join(str(guest_name or "").strip().lower().split())
        if phone is not None and not isinstance(phone, str):
            return 422, {
                "error": "phone_required",
                "message": "Do not pass a masked phone number; omit phone or pass the guest's full phone number.",
            }
        raw_phone = phone.strip() if isinstance(phone, str) else ""
        if raw_phone and _validate_phone(raw_phone):
            return 422, {
                "error": "phone_required",
                "message": "Do not pass a masked phone number; omit phone or pass the guest's full phone number.",
            }
        phone_digits = _phone_digits(raw_phone)
        if not cid and not name:
            return 422, {"error": "Provide confirmation_id or guest_name."}

        with self._lock, self._connect(write=False) as conn:
            if cid:
                row = conn.execute(
                    """
                    SELECT r.confirmation_id, g.guest_name, g.phone_raw,
                           r.date, r.time, r.party_size, r.notes, r.status
                    FROM reservations r
                    JOIN guests g ON g.id = r.guest_id
                    WHERE r.confirmation_id = ?
                    """,
                    (cid,),
                ).fetchone()
                if row is None:
                    return 404, {"error": "not_found"}
                return 200, {"reservations": [_public_record(row)]}

            if len(name) < 2:
                return 422, {"error": "Provide at least 2 characters for guest_name."}

            query_tokens = name.split()
            if (
                all(qt.isascii() for qt in query_tokens)
                and len(query_tokens) <= 16
                and all(len(qt) <= 128 for qt in query_tokens)
            ):
                clauses: list[str] = []
                params: list[str] = []
                for qt in query_tokens:
                    escaped = qt.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                    clauses.append("LOWER(g.guest_name) LIKE ? ESCAPE '\\'")
                    params.append(f"%{escaped}%")
                # Always include non-ASCII guest names (where UTF-8 byte length differs from char count)
                # because SQLite LOWER() is ASCII-only while Python lookup lowercasing is full Unicode.
                where_sql = (
                    " WHERE ("
                    + " AND ".join(clauses)
                    + " OR length(CAST(g.guest_name AS BLOB)) != length(g.guest_name))"
                )
                rows = conn.execute(
                    f"""
                    SELECT r.confirmation_id, g.guest_name, g.phone_raw,
                           r.date, r.time, r.party_size, r.notes, r.status
                    FROM reservations r
                    JOIN guests g ON g.id = r.guest_id
                    {where_sql}
                    """,
                    params,
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT r.confirmation_id, g.guest_name, g.phone_raw,
                           r.date, r.time, r.party_size, r.notes, r.status
                    FROM reservations r
                    JOIN guests g ON g.id = r.guest_id
                    """
                ).fetchall()
        matches: list[dict] = []
        for row in rows:
            rec = dict(row)
            guest_tokens = str(rec.get("guest_name", "")).lower().split()
            if all(any(gt.startswith(qt) for gt in guest_tokens) for qt in query_tokens):
                if phone_digits and not _phones_match(rec.get("phone_raw", ""), raw_phone):
                    continue
                matches.append(rec)

        if not matches:
            return 404, {"error": "not_found"}

        distinct_guests = {
            (str(r.get("guest_name", "")).strip().lower(), _canonical_phone_digits(r.get("phone_raw", "")))
            for r in matches
        }
        if len(distinct_guests) > 1 or (
            len(matches) > 1 and any(_validate_phone(r.get("phone_raw", "")) for r in matches)
        ):
            return 409, {
                "error": "ambiguous_lookup",
                "match_count": len(matches),
                "message": (
                    "Multiple guests match that name. Ask for the guest's full name, "
                    "phone number, or confirmation ID before sharing reservation details."
                ),
            }

        matches.sort(
            key=lambda r: (
                0 if r.get("status") == "confirmed" else 1,
                r.get("date", ""),
                r.get("time", ""),
                r.get("confirmation_id", ""),
            )
        )
        return 200, {"reservations": [_public_record(r) for r in matches]}

    def modify_reservation(
        self,
        confirmation_id: str,
        phone: str,
        action: str,
        new_date: str = "",
        new_time: str = "",
        new_party_size: object = 0,
        new_notes: str | None = None,
        *,
        request_id: str = "",
        actor: str = "api",
    ) -> tuple[int, dict]:
        """Verify guest phone and update or cancel an existing reservation transactionally."""
        cid = str(confirmation_id or "").strip().upper()
        with self._lock, self._connect(write=True) as conn:
            row = conn.execute(
                """
                SELECT r.confirmation_id, r.guest_id, g.guest_name, g.phone_raw,
                       r.date, r.time, r.party_size, r.notes, r.status
                FROM reservations r
                JOIN guests g ON g.id = r.guest_id
                WHERE r.confirmation_id = ?
                """,
                (cid,),
            ).fetchone()
            if row is None:
                return 404, {"error": "not_found"}

            rec = dict(row)
            stored_phone = str(rec.get("phone_raw", ""))
            if "*" in stored_phone or _validate_phone(stored_phone):
                return 409, {
                    "error": "phone_unverifiable",
                    "message": "The phone number on file cannot be verified; contact the restaurant for assistance.",
                }

            raw_phone = phone.strip() if isinstance(phone, str) else ""
            if (
                not raw_phone
                or not re.fullmatch(r"\+?[0-9() .-]+", _PHONE_EXT_RE.sub("", raw_phone))
                or not _phone_digits(raw_phone)
            ):
                return 422, {
                    "error": "phone_required",
                    "message": (
                        "No full phone number was supplied. Ask the guest for their full contact phone number on file "
                        "before calling modify_reservation (never pass a blank or masked phone like ***-0142, and do not "
                        "tell the guest their phone did not match)."
                    ),
                }

            err_phone = _validate_phone(raw_phone)
            if (
                err_phone
                or not _phones_match(raw_phone, stored_phone)
                or (len(_phone_digits(stored_phone)) >= 10 and len(_phone_digits(raw_phone)) < 10)
            ):
                return 403, {
                    "error": "phone_mismatch",
                    "message": "Provided phone number does not match the reservation on file.",
                }

            if rec.get("status") == "cancelled":
                return 409, {
                    "error": "reservation_already_cancelled",
                    "reservation": _public_record(rec),
                }

            now = _utc_now()
            if action == "cancel":
                conn.execute(
                    "UPDATE reservations SET status = 'cancelled', updated_at = ? WHERE confirmation_id = ?",
                    (now, cid),
                )
                rec["status"] = "cancelled"
                self._write_audit(
                    conn,
                    request_id=request_id,
                    actor=actor,
                    action="cancel_reservation",
                    confirmation_id=cid,
                    outcome="cancelled",
                    details={},
                )
                self._enqueue_sms(
                    conn,
                    phone=stored_phone,
                    confirmation_id=cid,
                    template="reservation_cancelled",
                    payload={"date": rec["date"], "time": rec["time"]},
                )
                return 200, {"status": "cancelled", "reservation": _public_record(rec)}

            norm_new_date = _normalize_date(new_date) if new_date else ""
            norm_new_time = _normalize_time(new_time) if new_time else ""
            if isinstance(new_party_size, bool):
                return 422, {"error": "party_size must be a positive integer."}

            parsed_new_size: int | None = None
            if new_party_size not in (None, "", 0):
                parsed_new_size = _coerce_int(new_party_size)
                if parsed_new_size is None or parsed_new_size < 1:
                    return 422, {"error": "party_size must be a positive integer."}

            if action == "update_notes":
                if (
                    (norm_new_date and norm_new_date != rec["date"])
                    or (norm_new_time and norm_new_time != rec["time"])
                    or (parsed_new_size is not None and parsed_new_size != int(rec["party_size"]))
                ):
                    return 422, {"error": "Use action='reschedule' to change date, time, or party_size."}
                if (
                    new_notes is None
                    or not isinstance(new_notes, str)
                    or not new_notes.strip()
                    or new_notes.strip() == rec.get("notes", "")
                ):
                    return 422, {
                        "error": "no_changes_requested",
                        "message": "Specify non-empty updated notes text in new_notes.",
                    }
                updated_notes = new_notes.strip()
                conn.execute(
                    "UPDATE reservations SET notes = ?, updated_at = ? WHERE confirmation_id = ?",
                    (updated_notes, now, cid),
                )
                rec["notes"] = updated_notes
                self._write_audit(
                    conn,
                    request_id=request_id,
                    actor=actor,
                    action="update_notes",
                    confirmation_id=cid,
                    outcome="notes_updated",
                    details={"notes": updated_notes},
                )
                return 200, {"status": "notes_updated", "reservation": _public_record(rec)}

            if action != "reschedule":
                return 422, {"error": "action must be 'reschedule', 'update_notes', or 'cancel'."}
            if new_notes is not None and not isinstance(new_notes, str):
                return 422, {"error": "new_notes must be a string."}

            target_date = norm_new_date or rec["date"]
            target_time = norm_new_time or rec["time"]
            target_size = parsed_new_size if parsed_new_size is not None else int(rec["party_size"])
            target_notes = rec.get("notes", "") if new_notes is None else new_notes.strip()

            if (target_date, target_time, target_size, target_notes) == (
                rec["date"],
                rec["time"],
                int(rec["party_size"]),
                rec.get("notes", ""),
            ):
                return 422, {
                    "error": "no_changes_requested",
                    "message": "Specify a new date, time, party size, or notes to update.",
                }

            cap, current_date = self._get_settings(conn)
            err = _validate_slot(target_date, target_time, target_size, current_date=current_date)
            if err:
                return 422, {"error": err}

            other_rows = conn.execute(
                """
                SELECT r.confirmation_id, g.phone_raw
                FROM reservations r
                JOIN guests g ON g.id = r.guest_id
                WHERE r.confirmation_id != ? AND r.status = 'confirmed' AND r.date = ? AND r.time = ?
                """,
                (cid, target_date, target_time),
            ).fetchall()
            for existing in other_rows:
                if _phones_match(raw_phone, existing["phone_raw"]):
                    return 409, {
                        "error": "duplicate_reservation",
                        "message": "A confirmed reservation already exists for this phone number at that time.",
                    }

            seats_left = max(0, cap - self._seats_booked(conn, target_date, target_time, exclude_id=cid))
            if seats_left < target_size:
                return 409, {
                    "error": "slot_full",
                    "seats_left": seats_left,
                    "nearby_available_times": self._nearby_times(
                        conn, cap, target_date, target_time, target_size, exclude_id=cid
                    ),
                }

            conn.execute(
                """
                UPDATE reservations
                SET date = ?, time = ?, party_size = ?, notes = ?, updated_at = ?
                WHERE confirmation_id = ?
                """,
                (target_date, target_time, target_size, target_notes, now, cid),
            )
            rec["date"] = target_date
            rec["time"] = target_time
            rec["party_size"] = target_size
            rec["notes"] = target_notes
            self._write_audit(
                conn,
                request_id=request_id,
                actor=actor,
                action="reschedule_reservation",
                confirmation_id=cid,
                outcome="rescheduled",
                details={
                    "date": target_date,
                    "time": target_time,
                    "party_size": target_size,
                    "notes": target_notes,
                },
            )
            self._enqueue_sms(
                conn,
                phone=stored_phone,
                confirmation_id=cid,
                template="reservation_rescheduled",
                payload={"date": target_date, "time": target_time, "party_size": target_size},
            )
            return 200, {"status": "rescheduled", "reservation": _public_record(rec)}
