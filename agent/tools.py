"""Bistro Verbena reservation tools — pure stdlib, shared by Distil and LiveKit."""

from __future__ import annotations

import copy
import datetime
import math
import re
import uuid

SLOTS = ("17:00", "17:30", "18:00", "18:30", "19:00", "19:30", "20:00", "20:30", "21:00")
VALID_STATUSES = {"confirmed", "cancelled"}
DEFAULT_CAPACITY = 16
MAX_PARTY_SIZE = 8
MAX_SEED_PARTY_SIZE = 10000
MAX_SEED_CAPACITY = 100000
EVENTS_EMAIL = "events@bistroverbena.example"
DEFAULT_CURRENT_DATE = "2026-05-12"


def init_state(initial_state: dict | None) -> dict:
    """Build clean plain-JSON dialogue state from a rollout spec's initial_state."""
    if initial_state is not None and not isinstance(initial_state, dict):
        raise ValueError("initial_state must be a dict or None")
    raw = copy.deepcopy(initial_state) if isinstance(initial_state, dict) else {}
    cap = raw.get("capacity_per_slot", DEFAULT_CAPACITY)
    try:
        cap = max(1, min(int(cap), MAX_SEED_CAPACITY))
    except (TypeError, ValueError):
        cap = DEFAULT_CAPACITY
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
    explicit = [str(rec["confirmation_id"]).strip().upper() for rec in items
                if str(rec.get("confirmation_id") or "").strip()]
    if len(explicit) != len(set(explicit)):
        raise ValueError("Duplicate confirmation_id in initial reservations")
    reserved = set(explicit)
    reservations: dict[str, dict] = {}
    next_id = 1000
    for rec in items:
        if str(rec.get("confirmation_id") or "").strip():
            cid = str(rec["confirmation_id"]).strip().upper()
        else:
            while f"VB-{next_id:04d}" in reserved:
                next_id += 1
            cid = f"VB-{next_id:04d}"
            reserved.add(cid)
            next_id += 1
        size = _coerce_int(rec.get("party_size", 2))
        if size is None or size <= 0 or size > MAX_SEED_PARTY_SIZE:
            raise ValueError(f"Initial party_size must be an integer between 1 and {MAX_SEED_PARTY_SIZE}")
        if "phone" in rec and rec["phone"] is not None and not isinstance(rec["phone"], str):
            raise ValueError("Initial reservation phone must be a string or None")
        raw_status = rec.get("status", "confirmed")
        if not isinstance(raw_status, str) or raw_status.strip().lower() not in VALID_STATUSES:
            raise ValueError("Initial reservation status must be 'confirmed' or 'cancelled'")
        reservations[cid] = {
            "confirmation_id": cid,
            "guest_name": str(rec.get("guest_name", "")),
            "phone": str(rec.get("phone", "")),
            "date": _normalize_date(rec.get("date", "")),
            "time": _normalize_time(rec.get("time", "")),
            "party_size": size,
            "notes": str(rec.get("notes", "")),
            "status": raw_status.strip().lower(),
        }
    state: dict = {"capacity_per_slot": cap, "reservations": reservations}
    if isinstance(raw.get("current_date"), str) and raw["current_date"].strip():
        state["current_date"] = raw["current_date"].strip()
    return state


_PHONE_EXT_RE = re.compile(r"(?:ext\.?|extension|x)\s*\d+\s*$", re.IGNORECASE)


def _phone_digits(phone: str) -> str:
    cleaned = _PHONE_EXT_RE.sub("", str(phone or "").strip())
    return "".join(ch for ch in cleaned if ch.isdigit())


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


def _normalize_date(raw: str) -> str:
    s = str(raw or "").strip()
    if m := re.fullmatch(r"(\d{4})/(\d{2})/(\d{2})", s):
        s = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    try:
        return datetime.date.fromisoformat(s).isoformat()
    except ValueError:
        return s


def _normalize_time(raw: str) -> str:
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


def _validate_phone(phone: str) -> str | None:
    digits = _phone_digits(phone)
    base = _PHONE_EXT_RE.sub("", str(phone or "").strip())
    if not re.fullmatch(r"\+?[0-9() .-]+", base) or not (7 <= len(digits) <= 15):
        return "Invalid phone number. Provide a contact number with at least 7 digits."
    return None


def _mask_phone(phone: str) -> str:
    digits = _phone_digits(phone)
    return f"***-{digits[-4:]}" if len(digits) >= 4 else "***"


def _weekday_for(date_str: str) -> str:
    try:
        return datetime.date.fromisoformat(str(date_str)).strftime("%A")
    except ValueError:
        return ""


def _public_record(rec: dict) -> dict:
    out = dict(rec)
    phone = out.pop("phone", "")
    out["phone_masked"] = _mask_phone(phone)
    weekday = _weekday_for(out.get("date", ""))
    if weekday:
        out["weekday"] = weekday
    return out


def _slot_minutes(time_str: str) -> int:
    hour, minute = time_str.split(":")
    return int(hour) * 60 + int(minute)


def _validate_slot(
    date: str,
    time: str,
    party_size: int | object,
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


def _seats_booked(_state: dict, date: str, time: str, exclude_id: str | None = None) -> int:
    total = 0
    for cid, rec in _state["reservations"].items():
        if cid == exclude_id or rec.get("status") != "confirmed":
            continue
        if rec.get("date") == date and rec.get("time") == time:
            total += int(rec.get("party_size", 0))
    return total


def _nearby_times(_state: dict, date: str, time: str, party_size: int, exclude_id: str | None = None) -> list[str]:
    cap = _state["capacity_per_slot"]
    target = _slot_minutes(time)
    candidates = [
        s for s in SLOTS
        if s != time and (cap - _seats_booked(_state, date, s, exclude_id=exclude_id)) >= party_size
    ]
    candidates.sort(key=lambda s: (abs(_slot_minutes(s) - target), s))
    return candidates[:3]


def check_availability(
    _state: dict,
    date: str,
    time: str,
    party_size: int,
    exclude_confirmation_id: str = "",
) -> dict:
    """Check open seats for a date/time/party size and return nearby alternatives."""
    current_date = _state.get("current_date") or DEFAULT_CURRENT_DATE
    date_n = _normalize_date(date)
    time_n = _normalize_time(time)
    size_n = _coerce_int(party_size)
    err = _validate_slot(date_n, time_n, size_n, current_date=current_date)
    if err or size_n is None:
        return {"available": False, "error": err or "party_size must be a positive integer."}
    exclude_id = str(exclude_confirmation_id or "").strip().upper() or None
    seats_left = max(0, _state["capacity_per_slot"] - _seats_booked(_state, date_n, time_n, exclude_id=exclude_id))
    return {
        "available": seats_left >= size_n,
        "date": date_n,
        "weekday": datetime.date.fromisoformat(date_n).strftime("%A"),
        "time": time_n,
        "party_size": size_n,
        "seats_left": seats_left,
        "nearby_available_times": _nearby_times(_state, date_n, time_n, size_n, exclude_id=exclude_id),
    }


def _has_invalid_utf8(*values: object) -> bool:
    for val in values:
        if isinstance(val, str):
            try:
                val.encode("utf-8")
            except UnicodeEncodeError:
                return True
    return False


def create_reservation(
    _state: dict,
    guest_name: str,
    phone: str,
    date: str,
    time: str,
    party_size: int,
    notes: str = "",
) -> dict:
    """Validate constraints, store a new confirmed booking, and return its confirmation ID."""
    if _has_invalid_utf8(guest_name, phone, date, time, notes):
        return {"error": "invalid_json"}
    if not isinstance(guest_name, str) or not guest_name.strip():
        return {"error": "guest_name is required."}
    if not isinstance(phone, str):
        return {"error": "Invalid phone number. Provide a contact number with at least 7 digits."}
    if notes is not None and not isinstance(notes, str):
        return {"error": "notes must be a string."}
    err_phone = _validate_phone(phone)
    if err_phone:
        return {"error": err_phone}
    current_date = _state.get("current_date") or DEFAULT_CURRENT_DATE
    date_n = _normalize_date(date)
    time_n = _normalize_time(time)
    size_n = _coerce_int(party_size)
    err = _validate_slot(date_n, time_n, size_n, current_date=current_date)
    if err or size_n is None:
        return {"error": err or "party_size must be a positive integer."}
    for existing in _state["reservations"].values():
        if (
            existing.get("status") == "confirmed"
            and existing.get("date") == date_n
            and existing.get("time") == time_n
            and _phones_match(phone, existing.get("phone", ""))
        ):
            return {
                "error": "duplicate_reservation",
                "message": "A confirmed reservation may already exist for this phone number at that time.",
            }
    seats_left = max(0, _state["capacity_per_slot"] - _seats_booked(_state, date_n, time_n))
    if seats_left < size_n:
        return {
            "error": "slot_full",
            "seats_left": seats_left,
            "nearby_available_times": _nearby_times(_state, date_n, time_n, size_n),
        }
    cid = f"VB-{uuid.uuid4().hex[:8].upper()}"
    while cid in _state["reservations"]:
        cid = f"VB-{uuid.uuid4().hex[:8].upper()}"
    record = {
        "confirmation_id": cid,
        "guest_name": str(guest_name).strip(),
        "phone": str(phone).strip(),
        "date": date_n,
        "time": time_n,
        "party_size": size_n,
        "notes": "" if notes is None else notes.strip(),
        "status": "confirmed",
    }
    _state["reservations"][cid] = record
    return _public_record(record)


def lookup_reservation(_state: dict, confirmation_id: str = "", guest_name: str = "", phone: str = "") -> dict:
    """Look up reservation(s) by confirmation_id or guest_name (with optional phone disambiguation)."""
    cid = str(confirmation_id or "").strip().upper()
    name = " ".join(str(guest_name or "").strip().lower().split())
    raw_phone = phone.strip() if isinstance(phone, str) else ""
    if phone is not None and not isinstance(phone, str):
        return {
            "error": "phone_required",
            "message": "Do not pass a masked phone number; omit phone or pass the guest's full phone number.",
        }
    if raw_phone and _validate_phone(raw_phone):
        return {
            "error": "phone_required",
            "message": "Do not pass a masked phone number; omit phone or pass the guest's full phone number.",
        }
    phone_digits = _phone_digits(raw_phone)
    if not cid and not name:
        return {"error": "Provide confirmation_id or guest_name."}
    if cid:
        rec = _state["reservations"].get(cid)
        return {"reservations": [_public_record(rec)]} if rec else {"error": "not_found"}
    if len(name) < 2:
        return {"error": "Provide at least 2 characters for guest_name."}
    query_tokens = name.split()
    matches = []
    for r in _state["reservations"].values():
        guest_tokens = r.get("guest_name", "").lower().split()
        if all(any(gt.startswith(qt) for gt in guest_tokens) for qt in query_tokens):
            if phone_digits and not _phones_match(r.get("phone", ""), raw_phone):
                continue
            matches.append(r)
    if not matches:
        return {"error": "not_found"}
    distinct_guests = {
        (r.get("guest_name", "").strip().lower(), _canonical_phone_digits(r.get("phone", "")))
        for r in matches
    }
    if len(distinct_guests) > 1 or (len(matches) > 1 and any(_validate_phone(r.get("phone", "")) for r in matches)):
        return {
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
    return {"reservations": [_public_record(r) for r in matches]}


def modify_reservation(
    _state: dict,
    confirmation_id: str,
    phone: str,
    action: str,
    new_date: str = "",
    new_time: str = "",
    new_party_size: int = 0,
    new_notes: str | None = None,
) -> dict:
    """Verify guest phone and reschedule, update notes, or cancel an existing reservation in place."""
    if _has_invalid_utf8(confirmation_id, phone, action, new_date, new_time, new_notes):
        return {"error": "invalid_json"}
    cid = str(confirmation_id or "").strip().upper()
    rec = _state["reservations"].get(cid)
    if not rec:
        return {"error": "not_found"}
    stored_phone = rec.get("phone", "")
    if "*" in str(stored_phone) or _validate_phone(stored_phone):
        return {"error": "phone_unverifiable", "message": "The phone number on file cannot be verified; contact the restaurant for assistance."}
    raw_phone = phone.strip() if isinstance(phone, str) else ""
    if not raw_phone or not re.fullmatch(r"\+?[0-9() .-]+", _PHONE_EXT_RE.sub("", raw_phone)) or not _phone_digits(raw_phone):
        return {
            "error": "phone_required",
            "message": (
                "No full phone number was supplied. Ask the guest for their full contact phone number on file "
                "before calling modify_reservation (never pass a blank or masked phone like ***-0142, and do not "
                "tell the guest their phone did not match)."
            ),
        }
    err_phone = _validate_phone(raw_phone)
    if err_phone or not _phones_match(raw_phone, stored_phone) or (len(_phone_digits(stored_phone)) >= 10 and len(_phone_digits(raw_phone)) < 10):
        return {
            "error": "phone_mismatch",
            "message": "Provided phone number does not match the reservation on file.",
        }
    if rec.get("status") == "cancelled":
        return {"error": "reservation_already_cancelled", "reservation": _public_record(rec)}
    if action == "cancel":
        rec["status"] = "cancelled"
        return {"status": "cancelled", "reservation": _public_record(rec)}
    norm_new_date = _normalize_date(new_date) if new_date else ""
    norm_new_time = _normalize_time(new_time) if new_time else ""
    if isinstance(new_party_size, bool):
        return {"error": "party_size must be a positive integer."}
    parsed_new_size: int | None = None
    if new_party_size not in (None, "", 0):
        parsed_new_size = _coerce_int(new_party_size)
        if parsed_new_size is None or parsed_new_size < 1:
            return {"error": "party_size must be a positive integer."}
    if action == "update_notes":
        if (
            (norm_new_date and norm_new_date != rec["date"])
            or (norm_new_time and norm_new_time != rec["time"])
            or (parsed_new_size is not None and parsed_new_size != int(rec["party_size"]))
        ):
            return {"error": "Use action='reschedule' to change date, time, or party_size."}
        if (
            new_notes is None
            or not isinstance(new_notes, str)
            or not new_notes.strip()
            or new_notes.strip() == rec.get("notes", "")
        ):
            return {
                "error": "no_changes_requested",
                "message": "Specify non-empty updated notes text in new_notes.",
            }
        rec["notes"] = new_notes.strip()
        return {"status": "notes_updated", "reservation": _public_record(rec)}
    if action != "reschedule":
        return {"error": "action must be 'reschedule', 'update_notes', or 'cancel'."}
    if new_notes is not None and not isinstance(new_notes, str):
        return {"error": "new_notes must be a string."}
    target_date = norm_new_date or rec["date"]
    target_time = norm_new_time or rec["time"]
    target_size = parsed_new_size if parsed_new_size is not None else int(rec["party_size"])
    target_notes = rec.get("notes", "") if new_notes is None else new_notes.strip()
    if (target_date, target_time, target_size, target_notes) == (
        rec["date"],
        rec["time"],
        rec["party_size"],
        rec.get("notes", ""),
    ):
        return {
            "error": "no_changes_requested",
            "message": "Specify a new date, time, party size, or notes to update.",
        }
    current_date = _state.get("current_date") or DEFAULT_CURRENT_DATE
    err = _validate_slot(target_date, target_time, target_size, current_date=current_date)
    if err:
        return {"error": err}
    for existing_id, existing in _state["reservations"].items():
        if (existing_id != cid and existing.get("status") == "confirmed"
                and existing.get("date") == target_date and existing.get("time") == target_time
                and _phones_match(raw_phone, existing.get("phone", ""))):
            return {"error": "duplicate_reservation",
                    "message": "A confirmed reservation already exists for this phone number at that time."}
    seats_left = max(0, _state["capacity_per_slot"] - _seats_booked(_state, target_date, target_time, exclude_id=cid))
    if seats_left < target_size:
        return {
            "error": "slot_full",
            "seats_left": seats_left,
            "nearby_available_times": _nearby_times(_state, target_date, target_time, target_size, exclude_id=cid),
        }
    rec["date"] = target_date
    rec["time"] = target_time
    rec["party_size"] = target_size
    rec["notes"] = target_notes
    return {"status": "rescheduled", "reservation": _public_record(rec)}
