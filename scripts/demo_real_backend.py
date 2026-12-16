#!/usr/bin/env python3
"""Demonstrate the SQLite + HTTP REST backend vs. the offline simulated agent/tools.py."""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.api_server import DEFAULT_API_TOKEN, create_server  # noqa: E402
from backend.client_tools import BackendAPIError, ReservationAPIClient  # noqa: E402
from backend.db import DEFAULT_DEMO_SEED  # noqa: E402


def _load_simulated_tools(tools_path: Path):
    spec = importlib.util.spec_from_file_location("simulated_agent_tools", tools_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load simulated tools module from {tools_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _db_digest(db_path: Path) -> str:
    h = hashlib.sha256()
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        h.update(suffix.encode("utf-8"))
        if p.exists():
            h.update(p.read_bytes())
        else:
            h.update(b"<missing>")
    return h.hexdigest()


def run_demo(*, db_path: Path | None = None, port: int = 0, force_reset: bool = False) -> dict:
    """Run the end-to-end live backend + stopped-server offline mock demonstration."""
    if db_path is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            return run_demo(
                db_path=Path(tmpdir) / "bistro_prod.sqlite",
                port=port,
                force_reset=True,
            )

    db_path = Path(db_path)
    if db_path.exists() and db_path.stat().st_size > 0 and not force_reset:
        raise FileExistsError(
            f"Refusing to overwrite existing database at {db_path}; pass --force-reset to reseed it."
        )

    server = create_server(
        db_path,
        host="127.0.0.1",
        port=port,
        api_token=DEFAULT_API_TOKEN,
        initial_data=DEFAULT_DEMO_SEED,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    client = ReservationAPIClient(server.base_url, api_token=DEFAULT_API_TOKEN)
    try:
        print(f"1. Live HTTP + SQLite backend started at {server.base_url} (db={db_path})")
        avail = client.check_availability("2026-05-20", "19:00", 2)
        created = client.create_reservation(
            guest_name="Sam Lee",
            phone="415-555-0199",
            date="2026-05-20",
            time="19:00",
            party_size=2,
            notes="Window table if available",
        )
        cid = created["confirmation_id"]
        looked_up = client.lookup_reservation(confirmation_id=cid)
        rescheduled = client.modify_reservation(
            confirmation_id=cid,
            phone="415-555-0199",
            action="reschedule",
            new_time="19:30",
        )
        audit = client.audit(limit=10)
        print(f"   - check_availability -> available={avail['available']} seats_left={avail['seats_left']}")
        print(f"   - create_reservation -> {cid} ({created['date']} {created['time']}, phone={created['phone_masked']})")
        print(f"   - lookup_reservation -> found {len(looked_up['reservations'])} record(s)")
        print(f"   - modify_reservation -> {rescheduled['status']} to {rescheduled['reservation']['time']}")
        print(
            "   - SQLite side effects -> "
            f"guests={audit['stats']['counts']['guests']}, "
            f"reservations={audit['stats']['counts']['reservations']}, "
            f"audit_log={audit['stats']['counts']['audit_log']}, "
            f"notification_outbox={audit['stats']['counts']['notification_outbox']}"
        )

        with closing(sqlite3.connect(str(db_path))) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT r.confirmation_id, g.guest_name, r.date, r.time, r.party_size, r.status
                FROM reservations r
                JOIN guests g ON g.id = r.guest_id
                ORDER BY r.confirmation_id
                """
            ).fetchall()
            print("   - Persisted SQLite reservations:")
            for row in rows:
                print("    ", dict(row))
            print("   - Notification outbox (recipient_phone stored for delivery, masked in audit display):")
            for item in audit["notification_outbox"]:
                print(
                    "    ",
                    {
                        "confirmation_id": item["confirmation_id"],
                        "template": item["template"],
                        "recipient_phone_masked": item["recipient_phone_masked"],
                        "status": item["status"],
                    },
                )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    digest_before = _db_digest(db_path)

    print("\n2. HTTP backend stopped -> production client fails:")
    try:
        client.check_availability("2026-05-20", "19:00", 2)
    except BackendAPIError as exc:
        backend_error_msg = str(exc)
        print(f"   - ReservationAPIClient raised BackendAPIError: {backend_error_msg}")
    else:
        raise RuntimeError("Expected BackendAPIError after server shutdown")

    print("\n3. Offline Distil simulation tools (agent/tools.py) with backend stopped:")
    tools_mod = _load_simulated_tools(ROOT / "agent" / "tools.py")
    sim_a = tools_mod.init_state(DEFAULT_DEMO_SEED)
    sim_b = tools_mod.init_state(DEFAULT_DEMO_SEED)
    sim_created = tools_mod.create_reservation(
        sim_a,
        guest_name="Isolated Guest",
        phone="415-555-0133",
        date="2026-05-21",
        time="19:00",
        party_size=2,
    )
    sim_cid = sim_created["confirmation_id"]
    leaked_into_b = sim_cid in sim_b["reservations"]
    digest_after = _db_digest(db_path)
    db_unchanged = digest_before == digest_after
    print(f"   - Conversation A created {sim_cid} offline; visible in Conversation B? {leaked_into_b}")
    print(f"   - Production SQLite untouched during simulation? {db_unchanged}")

    return {
        "confirmation_id": cid,
        "audit_counts": audit["stats"]["counts"],
        "backend_error": backend_error_msg,
        "sim_confirmation_id": sim_cid,
        "leaked_into_b": leaked_into_b,
        "db_unchanged": db_unchanged,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=None, help="Optional SQLite file path (default: temp file).")
    parser.add_argument("--port", type=int, default=0, help="HTTP port (default: ephemeral).")
    parser.add_argument(
        "--force-reset",
        action="store_true",
        help="Allow clearing and reseeding an existing non-empty --db file.",
    )
    parser.add_argument("--json", action="store_true", help="Also emit JSON summary at the end.")
    args = parser.parse_args(argv)
    try:
        summary = run_demo(db_path=args.db, port=args.port, force_reset=args.force_reset)
    except FileExistsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(summary, indent=2))
    return 0 if (not summary["leaked_into_b"] and summary["db_unchanged"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
