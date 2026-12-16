"""Deterministic unit tests for Bistro Verbena tools, specs, and config."""

from __future__ import annotations

import inspect
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

import tools  # noqa: E402


class TestBistroTools(unittest.TestCase):
    def test_init_state_defaults_and_list_normalization(self) -> None:
        st = tools.init_state({})
        self.assertEqual(st, {"capacity_per_slot": 16, "reservations": {}})
        st_date = tools.init_state({"capacity_per_slot": 16, "reservations": {}, "current_date": "2026-05-14"})
        self.assertEqual(st_date["current_date"], "2026-05-14")
        st_list = tools.init_state(
            {
                "capacity_per_slot": 10,
                "reservations": [
                    {
                        "confirmation_id": "vb-2001",
                        "guest_name": "Ada",
                        "phone": "555-0100",
                        "date": "2026-05-16",
                        "time": "19:00",
                        "party_size": 4,
                    }
                ],
            }
        )
        self.assertEqual(st_list["capacity_per_slot"], 10)
        self.assertIn("VB-2001", st_list["reservations"])
        self.assertEqual(st_list["reservations"]["VB-2001"]["status"], "confirmed")

    def test_happy_path_check_and_create(self) -> None:
        st = tools.init_state({"capacity_per_slot": 16, "reservations": {}})
        avail = tools.check_availability(st, "2026-05-16", "19:00", 4)
        self.assertTrue(avail["available"])
        self.assertEqual(avail["weekday"], "Saturday")
        self.assertEqual(avail["seats_left"], 16)
        created = tools.create_reservation(st, "Jordan Lee", "555-0141", "2026-05-16", "19:00", 4, "window")
        self.assertEqual(created["status"], "confirmed")
        self.assertTrue(created["confirmation_id"].startswith("VB-"))
        self.assertIn(created["confirmation_id"], st["reservations"])
        avail_after = tools.check_availability(st, "2026-05-16", "19:00", 4)
        self.assertEqual(avail_after["seats_left"], 12)

    def test_slot_full_returns_nearby_times(self) -> None:
        st = tools.init_state(
            {
                "capacity_per_slot": 8,
                "reservations": {
                    "VB-1001": {
                        "confirmation_id": "VB-1001",
                        "guest_name": "Elena Rostova",
                        "phone": "555-0101",
                        "date": "2026-05-16",
                        "time": "19:00",
                        "party_size": 8,
                        "status": "confirmed",
                    }
                },
            }
        )
        avail = tools.check_availability(st, "2026-05-16", "19:00", 4)
        self.assertFalse(avail["available"])
        self.assertEqual(avail["seats_left"], 0)
        self.assertIn("18:30", avail["nearby_available_times"])
        self.assertIn("19:30", avail["nearby_available_times"])
        err = tools.create_reservation(st, "Marcus Vance", "555-0102", "2026-05-16", "19:00", 4)
        self.assertEqual(err["error"], "slot_full")

    def test_closed_monday_outside_hours_past_dates_and_large_party(self) -> None:
        st = tools.init_state({})
        mon = tools.check_availability(st, "2026-05-18", "19:00", 2)
        self.assertFalse(mon["available"])
        self.assertIn("Monday", mon["error"])

        late = tools.check_availability(st, "2026-05-15", "21:30", 2)
        self.assertFalse(late["available"])
        self.assertIn("21:00", late["error"])

        early = tools.check_availability(st, "2026-05-15", "14:00", 2)
        self.assertFalse(early["available"])

        big = tools.check_availability(st, "2026-05-16", "19:00", 10)
        self.assertFalse(big["available"])
        self.assertIn("events@bistroverbena.example", big["error"])

        for past in ("2024-05-16", "2025-05-16"):
            past_avail = tools.check_availability(st, past, "19:00", 2)
            self.assertFalse(past_avail["available"])
            self.assertIn("past", past_avail["error"])
            past_create = tools.create_reservation(st, "Jordan Lee", "555-0141", past, "19:00", 2)
            self.assertIn("past", past_create["error"])

    def test_phone_validation_on_create_and_masking_on_lookup(self) -> None:
        st = tools.init_state(
            {
                "capacity_per_slot": 16,
                "reservations": {
                    "VB-1042": {
                        "confirmation_id": "VB-1042",
                        "guest_name": "Alex Rivera",
                        "phone": "555-0142",
                        "date": "2026-05-16",
                        "time": "19:00",
                        "party_size": 2,
                        "status": "confirmed",
                    },
                    "VB-1088": {
                        "confirmation_id": "VB-1088",
                        "guest_name": "Maya Chen",
                        "phone": "555-0188",
                        "date": "2026-05-15",
                        "time": "18:30",
                        "party_size": 3,
                        "status": "confirmed",
                    },
                },
            }
        )
        for bad_phone in ("01234", "555", "x", ""):
            err = tools.create_reservation(st, "Jordan Lee", bad_phone, "2026-05-16", "19:00", 2)
            self.assertIn("Invalid phone", err["error"])

        too_short = tools.lookup_reservation(st, guest_name="a")
        self.assertIn("at least 2", too_short["error"])

        # Substring "er" inside "Rivera" shouldn't match prefix lookup
        mid_sub = tools.lookup_reservation(st, guest_name="er")
        self.assertEqual(mid_sub["error"], "not_found")

        found = tools.lookup_reservation(st, guest_name="alex")
        self.assertEqual(len(found["reservations"]), 1)
        rec = found["reservations"][0]
        self.assertNotIn("phone", rec)
        self.assertEqual(rec["phone_masked"], "***-0142")

    def test_ambiguous_lookup_phone_disambiguation_and_status_ordering(self) -> None:
        st = tools.init_state(
            {
                "capacity_per_slot": 16,
                "reservations": {
                    "VB-1060": {
                        "confirmation_id": "VB-1060",
                        "guest_name": "Alex Rivera",
                        "phone": "555-0142",
                        "date": "2026-05-17",
                        "time": "20:00",
                        "party_size": 2,
                        "status": "cancelled",
                    },
                    "VB-1042": {
                        "confirmation_id": "VB-1042",
                        "guest_name": "Alex Rivera",
                        "phone": "555-0142",
                        "date": "2026-05-16",
                        "time": "19:00",
                        "party_size": 2,
                        "status": "confirmed",
                    },
                    "VB-1055": {
                        "confirmation_id": "VB-1055",
                        "guest_name": "Alex Mercer",
                        "phone": "555-0155",
                        "date": "2026-05-16",
                        "time": "20:00",
                        "party_size": 3,
                        "status": "confirmed",
                    },
                },
            }
        )
        amb = tools.lookup_reservation(st, guest_name="Alex")
        self.assertEqual(amb["error"], "ambiguous_lookup")
        self.assertEqual(amb["match_count"], 3)
        self.assertNotIn("reservations", amb)

        by_full = tools.lookup_reservation(st, guest_name="Alex Rivera")
        self.assertEqual([r["confirmation_id"] for r in by_full["reservations"]], ["VB-1042", "VB-1060"])

        by_phone = tools.lookup_reservation(st, guest_name="Alex", phone="555-0142")
        self.assertEqual([r["confirmation_id"] for r in by_phone["reservations"]], ["VB-1042", "VB-1060"])

        wrong_phone = tools.lookup_reservation(st, guest_name="Alex", phone="555-9999")
        self.assertEqual(wrong_phone["error"], "not_found")

    def test_exclude_confirmation_id_for_resize(self) -> None:
        st = tools.init_state(
            {
                "capacity_per_slot": 16,
                "reservations": {
                    "VB-1042": {
                        "confirmation_id": "VB-1042",
                        "guest_name": "Alex Rivera",
                        "phone": "555-0142",
                        "date": "2026-05-16",
                        "time": "19:00",
                        "party_size": 2,
                        "status": "confirmed",
                    },
                    "VB-1099": {
                        "confirmation_id": "VB-1099",
                        "guest_name": "Priya Nair",
                        "phone": "555-0199",
                        "date": "2026-05-16",
                        "time": "19:00",
                        "party_size": 12,
                        "status": "confirmed",
                    },
                },
            }
        )
        # Slot has 14 booked (2 seats left). Without exclude_confirmation_id, 4 seats fails.
        no_ex = tools.check_availability(st, "2026-05-16", "19:00", 4)
        self.assertFalse(no_ex["available"])
        self.assertEqual(no_ex["seats_left"], 2)

        # Excluding VB-1042 frees its 2 held seats -> 4 seats available.
        with_ex = tools.check_availability(st, "2026-05-16", "19:00", 4, exclude_confirmation_id="VB-1042")
        self.assertTrue(with_ex["available"])
        self.assertEqual(with_ex["seats_left"], 4)

    def test_lookup_reschedule_phone_verification_notes_and_cancel(self) -> None:
        st = tools.init_state(
            {
                "capacity_per_slot": 16,
                "reservations": {
                    "VB-1042": {
                        "confirmation_id": "VB-1042",
                        "guest_name": "Alex Rivera",
                        "phone": "555-0142",
                        "date": "2026-05-16",
                        "time": "19:00",
                        "party_size": 2,
                        "notes": "window seat",
                        "status": "confirmed",
                    }
                },
            }
        )
        found = tools.lookup_reservation(st, guest_name="alex")
        self.assertEqual(len(found["reservations"]), 1)
        self.assertEqual(found["reservations"][0]["confirmation_id"], "VB-1042")
        self.assertEqual(found["reservations"][0]["weekday"], "Saturday")

        masked_lookup = tools.lookup_reservation(st, guest_name="alex", phone="***-0142")
        self.assertEqual(masked_lookup["error"], "phone_required")

        miss = tools.lookup_reservation(st, confirmation_id="VB-9999")
        self.assertEqual(miss["error"], "not_found")

        # Blank/masked/non-digit phone returns phone_required without falsely alleging mismatch
        for missing_phone in ("", "   ", "***-0142", "555-***-0142", "unknown"):
            req = tools.modify_reservation(st, "VB-1042", missing_phone, "reschedule", new_party_size=4)
            self.assertEqual(req["error"], "phone_required", f"Expected phone_required for {missing_phone!r}")

        # Wrong phone blocked without mutating state
        for action in ("reschedule", "cancel"):
            bad = tools.modify_reservation(st, "VB-1042", "01234", action, new_party_size=4)
            self.assertEqual(bad["error"], "phone_mismatch")
        self.assertEqual(st["reservations"]["VB-1042"]["party_size"], 2)
        self.assertEqual(st["reservations"]["VB-1042"]["status"], "confirmed")

        # No-op reschedule rejected
        noop = tools.modify_reservation(st, "VB-1042", "555-0142", "reschedule")
        self.assertEqual(noop["error"], "no_changes_requested")

        # Reschedule preserves existing notes when new_notes omitted
        resched = tools.modify_reservation(st, "VB-1042", "5550142", "reschedule", new_time="20:00")
        self.assertEqual(resched["status"], "rescheduled")
        self.assertEqual(resched["reservation"]["phone_masked"], "***-0142")
        self.assertNotIn("phone", resched["reservation"])
        self.assertEqual(st["reservations"]["VB-1042"]["time"], "20:00")
        self.assertEqual(st["reservations"]["VB-1042"]["notes"], "window seat")

        # Update notes alone succeeds via action="update_notes" without touching slot
        wrong_update = tools.modify_reservation(st, "VB-1042", "01234", "update_notes", new_notes="nut allergy")
        self.assertEqual(wrong_update["error"], "phone_mismatch")
        slot_on_notes = tools.modify_reservation(
            st, "VB-1042", "555-0142", "update_notes", new_time="19:00", new_notes="nut allergy"
        )
        self.assertIn("reschedule", slot_on_notes["error"])
        noop_notes = tools.modify_reservation(st, "VB-1042", "555-0142", "update_notes", new_notes="window seat")
        self.assertEqual(noop_notes["error"], "no_changes_requested")
        none_notes = tools.modify_reservation(st, "VB-1042", "555-0142", "update_notes")
        self.assertEqual(none_notes["error"], "no_changes_requested")

        # Update notes via update_notes allows echoed unchanged slot fields
        noted = tools.modify_reservation(
            st,
            "VB-1042",
            "555-0142",
            "update_notes",
            new_date="2026-05-16",
            new_time="20:00",
            new_party_size=2,
            new_notes="window seat; nut allergy",
        )
        self.assertEqual(noted["status"], "notes_updated")
        self.assertEqual(noted["reservation"]["phone_masked"], "***-0142")
        self.assertEqual(noted["reservation"]["weekday"], "Saturday")
        self.assertNotIn("phone", noted["reservation"])
        self.assertEqual(st["reservations"]["VB-1042"]["notes"], "window seat; nut allergy")
        self.assertEqual(st["reservations"]["VB-1042"]["time"], "20:00")

        # Update notes via reschedule remains backwards-compatible
        noted2 = tools.modify_reservation(st, "VB-1042", "555-0142", "reschedule", new_notes="nut allergy")
        self.assertEqual(noted2["status"], "rescheduled")
        self.assertEqual(st["reservations"]["VB-1042"]["notes"], "nut allergy")

        cancelled = tools.modify_reservation(st, "VB-1042", "555-0142", "cancel")
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(st["reservations"]["VB-1042"]["status"], "cancelled")

        again = tools.modify_reservation(st, "VB-1042", "555-0142", "cancel")
        self.assertEqual(again["error"], "reservation_already_cancelled")

    def test_v6_section_a_hardening(self) -> None:
        st = tools.init_state(
            {
                "capacity_per_slot": 16,
                "reservations": {
                    "VB-1042": {
                        "confirmation_id": "VB-1042",
                        "guest_name": "Alex Rivera",
                        "phone": "555-0142",
                        "date": "2026-05-16",
                        "time": "19:00",
                        "party_size": 2,
                        "notes": "Patio preferred",
                        "status": "confirmed",
                    },
                    "VB-2042": {
                        "confirmation_id": "VB-2042",
                        "guest_name": "Blair Kim",
                        "phone": "415-555-0142",
                        "date": "2026-05-17",
                        "time": "18:00",
                        "party_size": 2,
                        "notes": "",
                        "status": "confirmed",
                    },
                },
            }
        )

        # create_reservation masks phone and blocks active duplicate at same (phone, date, time)
        created = tools.create_reservation(st, "Jordan Lee", "555-0141", " 2026/05/16 ", "7:00 PM", "4")
        self.assertNotIn("phone", created)
        self.assertEqual(created["phone_masked"], "***-0141")
        self.assertEqual((created["date"], created["time"], created["party_size"]), ("2026-05-16", "19:00", 4))

        dup = tools.create_reservation(st, "Jordan Lee", "+1-555-0141", "2026-05-16", "19:00:00", 4)
        self.assertEqual(dup["error"], "duplicate_reservation")
        self.assertNotIn("existing_reservation", dup)

        # Cancelling frees the same slot for a brand-new reservation with the same phone
        cancelled = tools.modify_reservation(st, created["confirmation_id"], "+1-555-0141", "cancel")
        self.assertEqual(cancelled["status"], "cancelled")
        rebooked = tools.create_reservation(st, "Jordan Lee", "555-0141", "2026-05-16", "19:00", 2)
        self.assertEqual(rebooked["status"], "confirmed")

        # Coercion and date/time normalization across check_availability / modify_reservation
        avail = tools.check_availability(st, "2026/05/16", "7:30pm", "4")
        self.assertTrue(avail["available"])
        self.assertEqual((avail["date"], avail["time"], avail["party_size"]), ("2026-05-16", "19:30", 4))
        for bad_size in (True, 2.5, "abc", 0):
            bad_av = tools.check_availability(st, "2026-05-16", "19:30", bad_size)  # type: ignore[arg-type]
            self.assertFalse(bad_av["available"])
            bad_mod = tools.modify_reservation(st, "VB-1042", "555-0142", "reschedule", new_party_size=bad_size)  # type: ignore[arg-type]
            if bad_size != 0:
                self.assertIn("error", bad_mod)

        # Phone extension + country/area-code matching vs strict mismatch
        ext_res = tools.create_reservation(st, "Pat Diaz", "555-014-2000 x123456", "2026-05-15", "18:30", 2)
        self.assertEqual(ext_res["status"], "confirmed")
        self.assertEqual(
            tools.modify_reservation(st, ext_res["confirmation_id"], "555-014-2000", "update_notes", new_notes="Corner")["status"],
            "notes_updated",
        )
        self.assertEqual(
            tools.modify_reservation(st, "VB-1042", "+1-555-0142", "update_notes", new_notes="Patio preferred; nut allergy")["status"],
            "notes_updated",
        )
        self.assertEqual(
            tools.modify_reservation(st, "VB-1042", "(415) 555-0142", "update_notes", new_notes="Patio preferred; nut allergy; booth")["status"],
            "notes_updated",
        )
        self.assertEqual(
            tools.modify_reservation(st, "VB-1042", "555-0199", "cancel")["error"],
            "phone_mismatch",
        )
        self.assertEqual(
            tools.modify_reservation(st, "VB-2042", "212-555-0142", "cancel")["error"],
            "phone_mismatch",
        )

        # update_notes rejects empty/whitespace new_notes and keeps prior notes
        for blank in ("", "   "):
            err = tools.modify_reservation(st, "VB-1042", "555-0142", "update_notes", new_notes=blank)
            self.assertEqual(err["error"], "no_changes_requested")
        self.assertIn("Patio preferred", st["reservations"]["VB-1042"]["notes"])

    def test_all_test_specs_and_contract_match(self) -> None:
        jd = json.loads((ROOT / "agent" / "job_description.json").read_text(encoding="utf-8"))
        tool_names = [t["function"]["name"] for t in jd["tools"]]
        self.assertEqual(
            tool_names,
            [
                "check_availability",
                "create_reservation",
                "lookup_reservation",
                "modify_reservation",
            ],
        )
        for entry in jd["tools"]:
            fn_spec = entry["function"]
            fn = getattr(tools, fn_spec["name"])
            self.assertTrue(callable(fn))
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            self.assertEqual(params[0].name, "_state")
            schema_props = set(fn_spec["parameters"]["properties"])
            fn_params = {p.name for p in params[1:]}
            self.assertEqual(schema_props, fn_params)
            fn_required = {p.name for p in params[1:] if p.default is inspect.Parameter.empty}
            self.assertEqual(set(fn_spec["parameters"]["required"]), fn_required)

        specs = [
            json.loads(line)
            for line in (ROOT / "agent" / "test_rollout_specs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(specs), 30)
        for spec in specs:
            self.assertEqual(spec["assistant_spec"]["system_prompt"], jd["task_description"])
            self.assertEqual(spec["user_spec"]["task_specific_user_instructions"], jd["task_description"])
            self.assertIn("###STOP###", spec["user_spec"]["general_user_instructions"])
            st = tools.init_state(spec["environment_spec"]["initial_state"])
            # Must round-trip as plain JSON without error
            roundtrip = json.loads(json.dumps(st))
            self.assertEqual(roundtrip, st)

        cfg_text = (ROOT / "agent" / "config.yaml").read_text(encoding="utf-8")
        self.assertIn("validation_max_total_length: 30000", cfg_text)
        self.assertNotIn("validation_max_total_length: 150000", cfg_text)
        self.assertIn("rollout_rl:", cfg_text)
        self.assertIn("method: adaptive", cfg_text)

    def test_seed_train_jsonl_covers_all_tools_and_contract(self) -> None:
        import re

        jd = json.loads((ROOT / "agent" / "job_description.json").read_text(encoding="utf-8"))
        train_lines = [
            line
            for line in (ROOT / "agent" / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreaterEqual(len(train_lines), 2)
        called_tools: set[str] = set()
        for line in train_lines:
            row = json.loads(line)
            self.assertEqual(row["messages"][0]["content"], jd["task_description"])
            self.assertEqual(row["tools"], jd["tools"])
            for msg in row["messages"]:
                for tc in msg.get("tool_calls") or []:
                    called_tools.add(tc["function"]["name"])
            for phone in re.findall(r"\b\d{3}-\d{3}-\d{4}\b", line):
                self.assertIn("-555-", phone)
        self.assertEqual(
            called_tools,
            {"check_availability", "create_reservation", "lookup_reservation", "modify_reservation"},
        )


if __name__ == "__main__":
    unittest.main()
