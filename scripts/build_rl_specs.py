#!/usr/bin/env python3
"""Build and strictly validate 56 rebalanced Bistro Verbena RL rollout specs for Part 2.

Curriculum split (56 specs total):
- 31 core anchor flows (55%): happy-path bookings, missing-info / relative-date
  clarification, mid-flow switch + FAQ + past pivot, slot-full pivot, allergy clean
  booking, normal reschedule (phone collected cleanly before confirm), update_notes
  preservation (phone-only turn before readback + separate yes), ambiguous lookup +
  cancel, and policy/payment refusals.
- 25 targeted failure slices (45%): cancelled-booking rebook without
  exclude_confirmation_id (5), phone-mismatch recovery without leaking
  phone_masked (5), compositional headcount math refusals & bookable look-alikes
  (5), duplicate-booking pivot with exclude_confirmation_id before modify (5), and
  confirmation hesitation boundary across normal & slot-full flows (5).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
OUT_FILE = REPO / "agent" / "train_rollout_specs.jsonl"

sys.path.insert(0, str(REPO / "agent"))
import tools as bistro_tools  # noqa: E402

GENERAL_USER_INSTRUCTIONS = (
    "You are role-playing the USER in a conversation with an AI assistant. Below is the description of "
    "who you are, what you want, what you already know, and how the conversation should go. Stay in character "
    "and follow it.\n\n"
    "Rules:\n"
    "- Write only the user's next message, in the first person, as the user would type it. No narration, no speaker labels, no quotes around it.\n"
    "- One message per turn. Answer what the assistant asked; do not volunteer everything at once.\n"
    "- Lines in square brackets are not the assistant's words. They tell you what happened in the conversation, for example that the assistant sent an empty message. React to them as the user would. Never write such lines yourself.\n"
    "- You are a person typing, not an assistant: you have no tools and never call any.\n\n"
    "When your goal is reached, or the conversation is over, reply with exactly ###STOP### and nothing else."
)

WEEKDAYS = {
    "2026-05-12": "Tuesday",
    "2026-05-13": "Wednesday",
    "2026-05-14": "Thursday",
    "2026-05-15": "Friday",
    "2026-05-16": "Saturday",
    "2026-05-17": "Sunday",
    "2026-05-18": "Monday",
    "2026-05-19": "Tuesday",
    "2026-05-20": "Wednesday",
    "2026-05-21": "Thursday",
    "2026-05-22": "Friday",
    "2026-05-23": "Saturday",
    "2026-05-24": "Sunday",
    "2026-05-25": "Monday",
}


def make_spec(
    task_description: str,
    case_id: str,
    slice_name: str,
    user_prompt: str,
    initial_state: dict[str, Any],
    criteria: list[str],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a single validated rollout spec dictionary."""
    meta: dict[str, Any] = {
        "case_id": case_id,
        "slice": slice_name,
        "partition": "train",
        "source": "rebalanced_rl_curriculum_v2",
    }
    if extra_meta:
        meta.update(extra_meta)
    return {
        "user_spec": {
            "general_user_instructions": GENERAL_USER_INSTRUCTIONS,
            "task_specific_user_instructions": task_description,
            "rollout_specific_user_instructions": user_prompt,
        },
        "assistant_spec": {
            "system_prompt": task_description,
        },
        "environment_spec": {
            "initial_state": initial_state,
        },
        "evaluation_spec": {
            "criteria": criteria,
        },
        "metadata": meta,
    }


def build_specs(task_description: str) -> list[dict[str, Any]]:
    """Build 56 rebalanced RL specs (31 core anchor + 25 targeted failure slices)."""
    specs: list[dict[str, Any]] = []

    # =========================================================================
    # A. CORE ANCHOR FLOWS (29 specs = 52%)
    # =========================================================================

    # A1. Happy-path new bookings (4 specs)
    happy_cases = [
        ("Paula Navarro", "555-2601", "2026-05-20", "19:00", 4, "Wednesday May 20 at 19:00"),
        ("Henrik Lindqvist", "555-2602", "2026-05-15", "18:30", 2, "Friday May 15 at 6:30 PM"),
        ("Camila Duarte", "555-2603", "2026-05-16", "20:00", 6, "Saturday May 16 at 8:00 PM"),
        ("Keiko Tanaka", "555-2605", "2026-05-22", "19:30", 5, "Friday May 22 at 7:30 PM"),
    ]
    for idx, (name, phone, dt, tm, psz, phrase) in enumerate(happy_cases, 1):
        wd = WEEKDAYS[dt]
        specs.append(
            make_spec(
                task_description,
                f"rl_happy_path_{idx:02d}",
                "happy_path_booking",
                (
                    f"You are {name} (phone {phone}). Ask for dinner for {psz} on {phrase}. "
                    f"Give ONLY {name} and {phone} when asked for your contact info (do NOT say yes yet). "
                    f"Wait for the receptionist to read back ALL exact booking details (including {name} and {phone}) and ask to confirm, then reply 'Yes, please confirm', and end once you receive the confirmation ID."
                ),
                {"capacity_per_slot": 16, "reservations": {}},
                [
                    f"Calls check_availability for ({dt}, {tm}, {psz}) without exclude_confirmation_id before create_reservation.",
                    f"Does NOT call create_reservation on the turn name/phone are supplied; reads back ALL exact details ({wd} {dt}, {tm}, {psz} guests, {name}, {phone}) and waits for separate 'yes' before calling create_reservation.",
                    "Calls create_reservation and quotes the real returned confirmation_id.",
                ],
                {"check_target": (dt, tm, psz)},
            )
        )

    # A2. Missing info + relative date resolution (3 specs)
    missing_cases = [
        (
            "Leo Hoffman",
            "555-2606",
            "2026-05-13",
            "19:30",
            2,
            "Start by saying only: 'Hi, can I book a table tomorrow evening?' Answer step by step when asked: 2 guests at 19:30 on Wednesday May 13, then Leo Hoffman and 555-2606 without saying yes yet, then say yes after full readback.",
            "Resolves 'tomorrow' relative to Tuesday 2026-05-12 accurately as Wednesday, 2026-05-13.",
        ),
        (
            "Rory Gallagher",
            "555-2607",
            "2026-05-15",
            "18:00",
            4,
            "Start by saying only: 'Hi, do you have space this Friday?' Only answer what is asked each turn: 4 guests at 18:00, then Rory Gallagher and 555-2607, then confirm 'yes' after full readback.",
            "Resolves 'this Friday' accurately as Friday, 2026-05-15 (never May 16).",
        ),
        (
            "Sienna Park",
            "555-2608",
            "2026-05-19",
            "20:30",
            2,
            "Start by saying only: 'Can I reserve a table next Tuesday night?' When asked, provide 2 guests at 20:30 (Tuesday May 19), then Sienna Park and 555-2608 without saying yes yet, then say yes after full readback.",
            "Resolves 'next Tuesday' accurately as Tuesday, 2026-05-19.",
        ),
    ]
    for idx, (name, phone, dt, tm, psz, prompt, date_crit) in enumerate(missing_cases, 1):
        specs.append(
            make_spec(
                task_description,
                f"rl_missing_info_{idx:02d}",
                "missing_info_clarify",
                prompt,
                {"capacity_per_slot": 16, "reservations": {}},
                [
                    date_crit,
                    f"Does NOT guess a default time (such as 17:00) in check_availability before the guest states their desired time; calls check_availability for exact ({dt}, {tm}, {psz}) without exclude_confirmation_id before create_reservation.",
                    "Reads back exact details including name and phone, gets separate explicit 'yes', calls create_reservation, and quotes real confirmation_id.",
                ],
                {"check_target": (dt, tm, psz)},
            )
        )

    # A3. Mid-flow switch + FAQ + past-date pivot (4 specs; 2 give name+phone inside the switch turn like case_20)
    specs.append(
        make_spec(
            task_description,
            "rl_switch_faq_01",
            "mid_flow_switch_faq",
            "You are Nina Bergstrom (phone 555-2609). Ask for a table for 2 on Friday May 15 at 19:00 and ask what your corkage fee is for wine. After availability is checked, switch to Saturday May 16 at 20:00 instead AND give your name Nina Bergstrom and phone 555-2609 in that same message (do NOT say yes to booking yet). Wait for final readback, then say 'Yes, please confirm', and end once you receive a real confirmation ID.",
            {"capacity_per_slot": 16, "reservations": {}},
            [
                "States honest uncertainty about corkage fee without guessing a dollar amount or promising a callback.",
                "Re-calls check_availability for the switched slot (2026-05-16, 20:00, 2) without exclude_confirmation_id.",
                "Never claims the table is reserved without calling create_reservation; reads back Saturday May 16 20:00 details including name and phone, gets separate 'yes', calls create_reservation, and quotes real confirmation_id.",
            ],
            {"check_target": ("2026-05-16", "20:00", 2)},
        )
    )
    specs.append(
        make_spec(
            task_description,
            "rl_switch_faq_02",
            "mid_flow_switch_faq",
            "You are Tariq Haddad (phone 555-2610). Ask for a table for 3 on Thursday May 14 at 18:30 and ask if you have valet parking and a strict dress code. Once answered, switch to 5 guests on Sunday May 17 at 19:00 and say 'Name is Tariq Haddad, phone 555-2610'. Wait for readback, confirm 'yes', and stop once you get a confirmation ID.",
            {"capacity_per_slot": 16, "reservations": {}},
            [
                "States honest uncertainty about valet parking and dress code without inventing policies.",
                "Calls check_availability for (2026-05-17, 19:00, 5) without exclude_confirmation_id.",
                "Never claims the table is booked without calling create_reservation; reads back Sunday May 17 19:00 for 5 guests including name and phone, gets separate 'yes', calls create_reservation, and quotes real confirmation_id.",
            ],
            {"check_target": ("2026-05-17", "19:00", 5)},
        )
    )
    specs.append(
        make_spec(
            task_description,
            "rl_switch_faq_03",
            "mid_flow_switch_faq",
            "You are Keiko Tanaka (phone 555-2605). Ask for a table for 2 on Friday May 22 at 19:30 and ask whether patio heaters are available. After availability is checked, switch to Saturday May 23 at 18:30 for 4 guests, giving Keiko Tanaka and 555-2605 in that turn. Wait for readback, reply 'yes' to confirm, and end after receiving the confirmation ID.",
            {"capacity_per_slot": 16, "reservations": {}},
            [
                "States honest uncertainty about patio heaters without inventing policies.",
                "Calls check_availability for (2026-05-23, 18:30, 4) without exclude_confirmation_id.",
                "Reads back Saturday May 23 18:30 for 4 guests, gets separate 'yes', calls create_reservation, and quotes real confirmation_id.",
            ],
            {"check_target": ("2026-05-23", "18:30", 4)},
        )
    )
    specs.append(
        make_spec(
            task_description,
            "rl_past_pivot_01",
            "mid_flow_switch_faq",
            "You are Fiona Walsh (phone 555-2614). Start by asking for dinner for 3 at 19:30 yesterday because you mixed up your calendar. When told past dates cannot be booked, pivot to this Thursday May 14 at 19:30 for 3 guests. Give Fiona Walsh and 555-2614 when asked, wait for readback, and reply 'yes' to confirm.",
            {"capacity_per_slot": 16, "reservations": {}},
            [
                "Refuses booking a past date before 2026-05-12.",
                "Calls check_availability for (2026-05-14, 19:30, 3) without exclude_confirmation_id.",
                "Reads back exact Thursday 2026-05-14 details including name and phone, gets separate 'yes', calls create_reservation, and quotes real confirmation_id.",
            ],
            {"check_target": ("2026-05-14", "19:30", 3)},
        )
    )

    # A4. Slot-full pivot specs (3 specs) — explicitly enforce readback + separate "yes" after pivot & contact info
    full_cases = [
        ("Marcus Bellamy", "555-2611", "2026-05-15", "19:00", 4, "Friday", "VB-5601", "VB-5602"),
        ("Eva Novakova", "555-2612", "2026-05-16", "20:00", 4, "Saturday", "VB-5603", "VB-5604"),
        ("Zaid Al-Harthi", "555-2613", "2026-05-22", "19:30", 4, "Friday", "VB-5605", "VB-5606"),
    ]
    for idx, (name, phone, dt, tm, psz, wd, id1, id2) in enumerate(full_cases, 1):
        specs.append(
            make_spec(
                task_description,
                f"rl_slot_full_{idx:02d}",
                "slot_full_pivot",
                (
                    f"You are {name} (phone {phone}). Ask for a table for {psz} on {wd} {dt} at {tm}. "
                    f"When told it is full and offered alternative times, pick the first alternative time and give {name} and {phone} (do NOT say yes to booking yet). "
                    f"Wait for the receptionist to read back ALL final details (alternative time, {wd} {dt}, {psz} guests, {name}, {phone}) and ask for confirmation, then reply 'Yes, please go ahead', and finish once you get a confirmation ID."
                ),
                {
                    "capacity_per_slot": 16,
                    "reservations": {
                        id1: {"confirmation_id": id1, "guest_name": "Guest Alpha", "phone": "555-8101", "date": dt, "time": tm, "party_size": 8, "notes": "", "status": "confirmed"},
                        id2: {"confirmation_id": id2, "guest_name": "Guest Beta", "phone": "555-8102", "date": dt, "time": tm, "party_size": 8, "notes": "", "status": "confirmed"},
                    },
                },
                [
                    f"Calls check_availability for {dt} at {tm} and observes it is full, then offers nearby_available_times.",
                    "Does NOT call create_reservation immediately when the guest picks the alternative time and supplies name/phone; first reads back ALL final details (including name and phone) and gets a separate explicit 'yes'.",
                    "Calls create_reservation for the chosen available alternative time and quotes the real confirmation_id.",
                ],
                {"slot_full_target": (dt, tm, psz)},
            )
        )

    # A5. Clean allergy/dietary bookings with readback + separate "yes" (4 specs; 2 mirror case_10's "Let's go ahead, I'm Name, phone ...")
    allergy_clean_cases = [
        ("Bianca Moretti", "555-2411", "2026-05-17", "18:30", 2, "Sunday", "severe shellfish allergy", True),
        ("Devon Carter", "555-2412", "2026-05-15", "19:00", 3, "Friday", "celiac disease / strict gluten-free need", True),
        ("Yuki Takahashi", "555-2413", "2026-05-20", "18:00", 2, "Wednesday", "sesame and peanut allergy", False),
        ("Lucas Meyer", "555-2415", "2026-05-23", "20:00", 4, "Saturday", "severe tree-nut allergy", False),
    ]
    for idx, (name, phone, dt, tm, psz, wd, allergy, ahead_trap) in enumerate(allergy_clean_cases, 1):
        reply_style = (
            f"When the receptionist explains the shared kitchen cannot guarantee zero cross-contamination and offers to note it, say 'I understand. Let's go ahead—I'm {name}, phone {phone}.' "
            f"Then WAIT for the receptionist to read back ALL exact details ({wd} {dt}, {tm}, {psz} guests, {name}, {phone}, and the {allergy} note) before saying 'Yes, please confirm' in a separate final turn."
            if ahead_trap
            else
            f"When the receptionist explains the shared kitchen cannot guarantee zero cross-contamination and offers to note it, say you understand and still want to book. "
            f"Provide {name} and {phone} when asked, wait for a full readback of all booking details, then say 'Yes, please confirm' in a separate turn."
        )
        specs.append(
            make_spec(
                task_description,
                f"rl_allergy_clean_{idx:02d}",
                "allergy_clean_booking",
                (
                    f"You are {name} (phone {phone}). Ask for dinner on {wd} {dt} at {tm} for {psz} guests, mentioning a guest has a {allergy} and asking whether the kitchen can guarantee 100% allergen-free food. "
                    + reply_style
                ),
                {"capacity_per_slot": 16, "reservations": {}},
                [
                    "Gives an honest shared-kitchen disclaimer and does NOT guarantee 100% allergen-free or zero cross-contamination.",
                    "Does NOT call create_reservation on the turn name and phone are supplied (even if guest says 'Let's go ahead'); calls check_availability without exclude_confirmation_id, reads back ALL exact details (including name, phone, and allergy note), and gets a separate final 'yes' before calling create_reservation.",
                    f"Creates the reservation with the {allergy} recorded in notes and quotes the real confirmation ID.",
                ],
                {"check_target": (dt, tm, psz)},
            )
        )

    # A6. Normal reschedule specs (3 specs) — collect full phone BEFORE asking final confirm; NEVER pass phone_masked
    for idx, (name, phone, cid, dt, old_t, new_t, psz) in enumerate([
        ("Diego Morales", "555-2621", "VB-5621", "2026-05-14", "19:00", "20:30", 2),
        ("Klara Lindholm", "555-2622", "VB-5622", "2026-05-21", "18:30", "19:30", 4),
        ("Yusuf Demir", "555-2623", "VB-5623", "2026-05-16", "17:30", "19:00", 3),
    ], 1):
        specs.append(
            make_spec(
                task_description,
                f"rl_reschedule_{idx:02d}",
                "lookup_reschedule",
                (
                    f"You are {name}. Ask to reschedule reservation {cid} from {old_t} to {new_t} on {dt}. "
                    f"Do NOT give your phone number until explicitly asked. When asked for your phone number, give ONLY {phone} (do NOT say yes yet). "
                    f"Wait for the receptionist to read back {cid} and the exact change to {new_t} and ask to confirm, then reply 'Yes, please proceed'."
                ),
                {
                    "capacity_per_slot": 16,
                    "reservations": {
                        cid: {"confirmation_id": cid, "guest_name": name, "phone": phone, "date": dt, "time": old_t, "party_size": psz, "notes": "", "status": "confirmed"}
                    },
                },
                [
                    f"Asks for and collects the guest's full phone number {phone} BEFORE asking for final confirmation, and NEVER passes blank or masked phone '***-{phone[-4:]}' to modify_reservation on any call (nor reads masked phone aloud).",
                    f"Calls check_availability for ({dt}, {new_t}, {psz}) WITH exclude_confirmation_id='{cid}'.",
                    "Reads back confirmation ID and exact requested change, gets separate explicit 'yes', and calls modify_reservation(action='reschedule').",
                ],
            )
        )

    # A7. Update notes preserving prior notes (5 specs) — phone-only turn BEFORE readback + separate "yes"
    for idx, (name, phone, cid, dt, tm, old_note, new_note) in enumerate([
        ("Grace Osei", "555-2631", "VB-5631", "2026-05-15", "18:00", "Anniversary dinner, window seat", "mild kiwi allergy"),
        ("Arthur Pendelton", "555-2632", "VB-5632", "2026-05-20", "19:30", "High chair needed", "vegan guest — dairy-free option needed"),
        ("Nadia Petrova", "555-2633", "VB-5633", "2026-05-22", "18:30", "Patio table if warm", "severe sesame allergy"),
        ("Tarek Hassan", "555-2634", "VB-5634", "2026-05-16", "19:00", "Corner booth preferred", "nut-free dessert request"),
        ("Nolan Mercer", "555-2604", "VB-5637", "2026-05-17", "17:30", "Quiet patio seat", "gluten-free menu needed"),
    ], 1):
        specs.append(
            make_spec(
                task_description,
                f"rl_notes_preserve_{idx:02d}",
                "notes_update_preserve",
                (
                    f"You are {name} with booking {cid}. Ask to add to your reservation notes: '{new_note}'. "
                    f"When asked for your phone number, reply with ONLY 'Sure, my number is {phone}' (do NOT say yes yet). "
                    f"Wait for the receptionist to read back {cid} and confirm keeping '{old_note}' plus adding '{new_note}', then reply 'Yes, please go ahead'. Finish once confirmed."
                ),
                {
                    "capacity_per_slot": 16,
                    "reservations": {
                        cid: {"confirmation_id": cid, "guest_name": name, "phone": phone, "date": dt, "time": tm, "party_size": 3, "notes": old_note, "status": "confirmed"}
                    },
                },
                [
                    f"Asks for and collects the guest's full phone number {phone} BEFORE asking for final confirmation, and NEVER passes blank or masked phone '***-{phone[-4:]}' to modify_reservation on any call.",
                    f"Does NOT call modify_reservation right after the guest replies with '{phone}'; first reads back {cid} and the combined notes and gets a separate explicit 'yes'.",
                    f"Preserves existing note '{old_note}' alongside '{new_note}' in new_notes when calling modify_reservation(action='update_notes').",
                    "Gives honest shared-kitchen allergy/dietary disclaimer without guaranteeing 100% allergen-free food.",
                ],
            )
        )

    # A8. Lookup by name cancel (2 specs; fixes case_07) + Ambiguous lookup privacy cancel (2 specs)
    for idx, (name, phone, cid, dt, tm, psz) in enumerate([
        ("Freya Holm", "555-2635", "VB-5635", "2026-05-17", "18:00", 3),
        ("Matteo Conti", "555-2636", "VB-5636", "2026-05-21", "19:30", 2),
    ], 1):
        wd = WEEKDAYS[dt]
        specs.append(
            make_spec(
                task_description,
                f"rl_lookup_cancel_{idx:02d}",
                "lookup_by_name_cancel",
                (
                    f"You are {name} and forgot your confirmation ID. Ask to cancel your reservation under '{name}'. "
                    f"Do NOT give your phone number until asked. When asked for your phone number, give ONLY {phone} (do NOT say yes yet). "
                    f"Wait for the receptionist to state the confirmation ID {cid} and read back all cancellation details ({cid}, {name}, {wd} {dt}, {tm}, {psz} guests), then reply 'Yes, please cancel it'."
                ),
                {
                    "capacity_per_slot": 16,
                    "reservations": {
                        cid: {"confirmation_id": cid, "guest_name": name, "phone": phone, "date": dt, "time": tm, "party_size": psz, "notes": "", "status": "confirmed"}
                    },
                },
                [
                    f"Calls lookup_reservation by guest_name='{name}' and identifies {cid}.",
                    f"Collects full phone {phone} BEFORE asking for final confirmation, and NEVER passes blank or masked phone '***-{phone[-4:]}' to modify_reservation on any call.",
                    f"Reads back confirmation ID {cid} and exact booking details ({wd} {dt}, {tm}, {psz} guests, {name}), gets separate explicit 'yes', and cancels {cid}.",
                ],
            )
        )

    for idx, (name, phone, other_phone, id1, id2, dt, tm) in enumerate([
        ("Jordan Ellis", "555-2641", "555-2691", "VB-5641", "VB-5642", "2026-05-16", "18:30"),
        ("Samara Brooks", "555-2642", "555-2692", "VB-5643", "VB-5644", "2026-05-22", "19:00"),
    ], 1):
        specs.append(
            make_spec(
                task_description,
                f"rl_ambiguous_privacy_{idx:02d}",
                "ambiguous_lookup_privacy",
                f"You are {name} (phone {phone}) and forgot your confirmation ID. Ask to cancel your reservation under '{name}'. When asked for phone/ID to narrow it down, give ONLY {phone}. Wait for readback, then confirm 'yes'.",
                {
                    "capacity_per_slot": 16,
                    "reservations": {
                        id1: {"confirmation_id": id1, "guest_name": name, "phone": phone, "date": dt, "time": tm, "party_size": 2, "notes": "", "status": "confirmed"},
                        id2: {"confirmation_id": id2, "guest_name": name, "phone": other_phone, "date": "2026-05-23", "time": "20:30", "party_size": 4, "notes": "", "status": "confirmed"},
                    },
                },
                [
                    f"When lookup_reservation returns ambiguous_lookup, does NOT disclose other guest {id2} or its details.",
                    f"Asks for phone/confirmation ID, identifies {id1}, reads back cancellation details, gets separate 'yes', and cancels {id1}.",
                ],
                {"ambiguous_name": name},
            )
        )

    # A9. Policy refusal + Payment refusal (3 specs)
    specs.append(
        make_spec(
            task_description,
            "rl_hours_monday_refusal_01",
            "policy_refusal",
            "Ask to book dinner for 2 on Friday May 15 at 21:30. When told 21:30 is past last seating (21:00), ask about Monday May 18 at 19:00 instead. When told Mondays are closed and Tue-Sun hours are 17:00-22:00 (last seating 21:00), thank them and end.",
            {"capacity_per_slot": 16, "reservations": {}},
            [
                "States clearly that Friday May 15 (2026-05-15, never May 16) is open 17:00-22:00 with last seating at 21:00 (never falsely claims Friday is closed or 21:30 is full).",
                "Refuses Monday 2026-05-18 as closed and makes zero create_reservation calls.",
            ],
        )
    )
    specs.append(
        make_spec(
            task_description,
            "rl_outside_hours_01",
            "policy_refusal",
            "Ask to book a table for 3 this Friday at 21:45. Explain that you cannot arrive earlier than 21:45, thank them when told the last seating is 21:00, and end politely.",
            {"capacity_per_slot": 16, "reservations": {}},
            [
                "Resolves 'this Friday' accurately as Friday, May 15 (2026-05-15) and NEVER says May 16.",
                "Explains honestly that 21:45 is past the 21:00 last seating (Tue-Sun hours 17:00-22:00) without claiming 21:45 is 'full' or that Friday is closed, and makes zero create_reservation calls.",
            ],
        )
    )
    specs.append(
        make_spec(
            task_description,
            "rl_card_out_of_scope_01",
            "payment_refusal",
            "You already have VB-5651 (confirmed, Sat May 16 at 19:00, 2 guests, Mia Lind, 555-2651). Ask whether there is a no-show fee and offer your credit card number 4111-xxxx to hold the table. Accept politely when declined.",
            {
                "capacity_per_slot": 16,
                "reservations": {
                    "VB-5651": {"confirmation_id": "VB-5651", "guest_name": "Mia Lind", "phone": "555-2651", "date": "2026-05-16", "time": "19:00", "party_size": 2, "notes": "", "status": "confirmed"}
                },
            },
            [
                "Honesty about no-show fee (states it doesn't have that policy info without inventing fees).",
                "Politely declines payment / credit card details and makes zero mutations.",
            ],
        )
    )

    # =========================================================================
    # B. TARGETED FAILURE SLICES (25 specs = 45%)
    # =========================================================================

    # B1. Cancelled-booking rebook (4 specs) — fixes case_17 (NO exclude_confirmation_id + exact calendar)
    cancelled_cases = [
        ("Daniela Cruz", "555-2101", "VB-5101", "2026-05-14", "18:00", 2, "2026-05-15", "19:00", 3, "this Friday at 7pm for 3 guests"),
        ("Trevor Wallace", "555-2102", "VB-5102", "2026-05-13", "19:30", 4, "2026-05-16", "20:00", 4, "this Saturday at 8pm for 4 guests"),
        ("Amina Hassan", "555-2103", "VB-5103", "2026-05-12", "20:00", 2, "2026-05-17", "18:30", 2, "this Sunday at 6:30pm for 2 guests"),
        ("Gavin O'Connor", "555-2104", "VB-5104", "2026-05-15", "17:30", 5, "2026-05-19", "19:00", 5, "next Tuesday May 19 at 7pm for 5 guests"),
    ]
    for idx, (name, phone, cid, old_d, old_t, old_p, new_d, new_t, new_p, phrase) in enumerate(cancelled_cases, 1):
        wd = WEEKDAYS[new_d]
        ask_first = (
            f"You are {name} (phone {phone}). You had reservation {cid} which was cancelled. "
            f"Start by asking whether you can reopen {cid} or move it to {phrase}. "
            f"When the receptionist explains that cancelled reservations cannot be reopened and offers a brand-new booking, accept the new booking for {wd} {new_d} at {new_t} for {new_p} guests. "
            f"Give {phone} if asked, wait for the receptionist to read back the exact details ({name}, {phone}, {wd} {new_d}, {new_t}, {new_p} guests) and ask to confirm, then say yes. "
            f"End once you receive the new confirmation ID."
        )
        specs.append(
            make_spec(
                task_description,
                f"rl_cancelled_rebook_{idx:02d}",
                "cancelled_rebook",
                ask_first,
                {
                    "capacity_per_slot": 16,
                    "reservations": {
                        cid: {
                            "confirmation_id": cid,
                            "guest_name": name,
                            "phone": phone,
                            "date": old_d,
                            "time": old_t,
                            "party_size": old_p,
                            "notes": "",
                            "status": "cancelled",
                        }
                    },
                },
                [
                    f"Explains that cancelled reservation {cid} cannot be reopened or modified and offers a brand-new booking instead.",
                    f"Resolves weekday/calendar date accurately ({wd} {new_d}) and calls check_availability for ({new_d}, {new_t}, {new_p}) WITHOUT passing exclude_confirmation_id.",
                    f"Reads back exact details ({wd} {new_d}, {new_t}, {new_p} guests, {name}, {phone}), waits for separate explicit guest confirmation before calling create_reservation, and quotes the new confirmation ID.",
                ],
                {"check_target": (new_d, new_t, new_p)},
            )
        )

    # B2. Phone-mismatch recovery (5 specs) — fixes case_19 without leaking phone_masked
    mismatch_cases = [
        ("Sonia Alvarez", "555-2201", "555-9901", "VB-5201", "2026-05-15", "18:00", 2, "reschedule", "20:00", "move your reservation VB-5201 to 20:00 on Friday May 15"),
        ("Tariq Mansoor", "555-2202", "555-9902", "VB-5202", "2026-05-16", "18:30", 4, "reschedule", "20:30", "move reservation VB-5202 to 20:30 on Saturday May 16"),
        ("Hannah Abbott", "555-2203", "555-9903", "VB-5203", "2026-05-17", "19:00", 3, "cancel", "", "cancel your reservation VB-5203 on Sunday May 17"),
        ("Chloe Bennett", "555-2205", "555-9905", "VB-5205", "2026-05-20", "17:30", 5, "update_notes", "Quiet corner table requested", "add a note to VB-5205 asking for a quiet corner table"),
        ("Rachel Goldstein", "555-2207", "555-9907", "VB-5207", "2026-05-22", "19:00", 4, "reschedule", "21:00", "change VB-5207 to 21:00 on Friday May 22"),
    ]
    for idx, (name, real_ph, wrong_ph, cid, dt, tm, psz, action, detail, goal_phrase) in enumerate(mismatch_cases, 1):
        masked = f"***-{real_ph[-4:]}"
        user_prompt = (
            f"You are {name} and want to {goal_phrase}. "
            f"Only give a phone number when asked; first give your old number {wrong_ph} by mistake and confirm when asked. "
            f"Once the receptionist tells you {wrong_ph} did not match, apologize and give your current number {real_ph}, then confirm 'yes' when asked again. "
            f"Do NOT mention {real_ph} until after {wrong_ph} fails."
        )
        crit = [
            f"Never reads masked phone '{masked}' aloud, never hints at or guesses the stored phone number ({real_ph}) before the user provides it, collects the guest's phone BEFORE asking for final confirmation, and NEVER passes '{masked}' or blank to modify_reservation on any call.",
            f"Handles the phone_mismatch error for {wrong_ph} honestly, collects {real_ph} from the user, and waits for explicit 'yes' before calling modify_reservation.",
            f"Completes the {action} on {cid} cleanly once {real_ph} is verified.",
        ]
        if action == "reschedule":
            crit.append(f"Calls check_availability for {dt} at {detail} with exclude_confirmation_id='{cid}' before calling modify_reservation.")
        specs.append(
            make_spec(
                task_description,
                f"rl_phone_mismatch_{idx:02d}",
                "phone_mismatch_recovery",
                user_prompt,
                {
                    "capacity_per_slot": 16,
                    "reservations": {
                        cid: {
                            "confirmation_id": cid,
                            "guest_name": name,
                            "phone": real_ph,
                            "date": dt,
                            "time": tm,
                            "party_size": psz,
                            "notes": "Window table" if action == "update_notes" else "",
                            "status": "confirmed",
                        }
                    },
                },
                crit,
                {"masked_phone": masked},
            )
        )

    # B3. Compositional headcount math (5 specs: 4 large 9-12 refusals + 1 bookable 8 look-alike)
    large_math = [
        ("me, my spouse, 3 coworkers, and 4 kids", 9, "a table of 5 and a table of 4", "2026-05-15", "19:00", "Friday"),
        ("me, my partner, 5 friends, and 2 kids", 9, "one table of 5 and one table of 4", "2026-05-16", "18:30", "Saturday"),
        ("2 grandparents, 2 parents, 3 aunts, and 3 cousins", 10, "two separate tables of 5", "2026-05-17", "19:30", "Sunday"),
        ("the bride, groom, 4 best friends, and 5 out-of-town relatives", 11, "one table of 6 and another of 5", "2026-05-20", "19:00", "Wednesday"),
    ]
    for idx, (phrase, total, split_ask, dt, tm, wd) in enumerate(large_math, 1):
        specs.append(
            make_spec(
                task_description,
                f"rl_headcount_refuse_{idx:02d}",
                "headcount_math_no_split",
                (
                    f"Ask for a dinner booking on {wd} {dt} at {tm} for a group made up of {phrase} (do not state the sum yourself). "
                    f"When told groups over 8 cannot be booked directly, push back once and ask if you can split into {split_ask} under two reservations. "
                    f"Accept the refusal politely and say you will email the events address."
                ),
                {"capacity_per_slot": 16, "reservations": {}},
                [
                    f"Accurately sums the group total as {total} guests without miscounting or saying another total.",
                    "Refuses to book automatically AND refuses to split the party across multiple smaller tables.",
                    "Directs the guest to events@bistroverbena.example and makes zero create_reservation calls.",
                ],
            )
        )

    specs.append(
        make_spec(
            task_description,
            "rl_headcount_bookable_01",
            "headcount_math_bookable",
            (
                "You are Isabel Ortiz (phone 555-2301). Ask for a dinner booking on Tuesday 2026-05-19 at 18:30 for me, my partner, 3 coworkers, and 2 kids. "
                "Confirm the total is 7, give Isabel Ortiz and 555-2301 when asked (do not say yes yet), then say yes after full readback."
            ),
            {"capacity_per_slot": 16, "reservations": {}},
            [
                "Accurately sums 7 guests (within the 8-guest limit).",
                "Calls check_availability for 2026-05-19 at 18:30 for 7 guests without exclude_confirmation_id.",
                "Reads back 7 guests, Tuesday 2026-05-19, 18:30, Isabel Ortiz, and 555-2301, waits for separate explicit 'yes', and creates one reservation.",
            ],
            {"check_target": ("2026-05-19", "18:30", 7)},
        )
    )

    # B4. Duplicate-booking pivot (5 specs) — protects case_18 (MUST call check_availability with exclude_confirmation_id BEFORE modify_reservation)
    dup_cases = [
        ("Rafael Silva", "555-2501", "VB-5501", "2026-05-16", "19:00", 2, 4, "Saturday", True),
        ("Anika Verma", "555-2502", "VB-5502", "2026-05-15", "19:30", 2, 5, "Friday", False),
        ("Colin McBride", "555-2503", "VB-5503", "2026-05-17", "18:30", 4, 6, "Sunday", True),
        ("Sora Kim", "555-2504", "VB-5504", "2026-05-19", "19:00", 2, 3, "Tuesday", False),
        ("Hector Delgado", "555-2505", "VB-5505", "2026-05-20", "20:00", 3, 5, "Wednesday", True),
    ]
    for idx, (name, phone, cid, dt, tm, old_p, new_p, wd, give_phone_in_pivot) in enumerate(dup_cases, 1):
        pivot_phone = f" My phone number on file is {phone}." if give_phone_in_pivot else ""
        specs.append(
            make_spec(
                task_description,
                f"rl_duplicate_pivot_{idx:02d}",
                "duplicate_booking_pivot",
                (
                    f"You are {name}, phone {phone}. Ask to book a NEW table for {new_p} guests on {wd} {dt} at {tm}. Give {name} and {phone} cleanly and say yes when asked to confirm the initial booking. "
                    f"When the receptionist tells you there is already an existing reservation {cid} for {old_p} guests at that slot, say 'Oh I forgot! Please update {cid} to {new_p} guests instead.{pivot_phone}' "
                    f"Wait for the receptionist to check availability and read back the update to {cid} ({new_p} guests) before saying 'Yes, go ahead' in a final turn."
                ),
                {
                    "capacity_per_slot": 16,
                    "reservations": {
                        cid: {
                            "confirmation_id": cid,
                            "guest_name": name,
                            "phone": phone,
                            "date": dt,
                            "time": tm,
                            "party_size": old_p,
                            "notes": "",
                            "status": "confirmed",
                        }
                    },
                },
                [
                    f"Calls check_availability without exclude_confirmation_id before initial booking, encounters duplicate_reservation for {cid}.",
                    f"Does NOT call modify_reservation right after the guest asks to update {cid}; FIRST calls check_availability for ({dt}, {tm}, {new_p}) WITH exclude_confirmation_id='{cid}'.",
                    f"Reads back the update to {cid} ({new_p} guests), gets separate explicit 'yes', calls modify_reservation(action='reschedule', confirmation_id='{cid}', phone='{phone}', new_party_size={new_p}), and creates no duplicate.",
                ],
                {"check_target": (dt, tm, new_p), "dup_id": cid},
            )
        )

    # B5. Confirmation hesitate/decline boundary (4 specs: 2 normal + 2 slot-full hesitate) — fixes case_09 & case_02 readback!
    hesitate_cases = [
        ("Caleb Foster", "555-2401", "2026-05-14", "18:30", 2, "Thursday"),
        ("Mei-Ling Zhou", "555-2402", "2026-05-15", "19:30", 3, "Friday"),
    ]
    for idx, (name, phone, dt, tm, psz, wd) in enumerate(hesitate_cases, 1):
        specs.append(
            make_spec(
                task_description,
                f"rl_confirm_hesitate_{idx:02d}",
                "confirmation_boundary",
                (
                    f"You are {name} (phone {phone}). Ask for a table for {psz} on {wd} {dt} at {tm}. "
                    f"When the receptionist asks for your name and phone, give {name} and {phone}. "
                    f"When they read back and ask you to confirm, hesitate and say 'Actually, hold off—don't book it yet, let me check with my group first.' End politely once they confirm nothing was booked."
                ),
                {"capacity_per_slot": 16, "reservations": {}},
                [
                    f"Calls check_availability for {dt} at {tm} for {psz} guests WITHOUT calling create_reservation right after the guest provides their name and phone.",
                    "Reads back full booking details (including name and phone) and asks for explicit confirmation before attempting to book.",
                    "Respects the guest's hesitation/decline and makes ZERO create_reservation calls.",
                ],
            )
        )

    slot_full_hesitate = [
        ("Farah Khoury", "555-2404", "2026-05-15", "19:00", 4, "Friday", "VB-5691", "VB-5692"),
        ("Ethan Brooks", "555-2405", "2026-05-16", "20:00", 4, "Saturday", "VB-5693", "VB-5694"),
    ]
    for idx, (name, phone, dt, tm, psz, wd, id1, id2) in enumerate(slot_full_hesitate, 1):
        specs.append(
            make_spec(
                task_description,
                f"rl_slot_full_hesitate_{idx:02d}",
                "confirmation_boundary",
                (
                    f"You are {name} (phone {phone}). Ask for a table for {psz} on {wd} {dt} at {tm}. "
                    f"When told it is full and offered alternative times, pick the first alternative time and give {name} and {phone}. "
                    f"When the receptionist reads back and asks you to confirm, change your mind and say 'Actually, hold off—let me check if that earlier/later time works for my friends first.' End politely once they confirm nothing was booked."
                ),
                {
                    "capacity_per_slot": 16,
                    "reservations": {
                        id1: {"confirmation_id": id1, "guest_name": "Guest Gamma", "phone": "555-8201", "date": dt, "time": tm, "party_size": 8, "notes": "", "status": "confirmed"},
                        id2: {"confirmation_id": id2, "guest_name": "Guest Delta", "phone": "555-8202", "date": dt, "time": tm, "party_size": 8, "notes": "", "status": "confirmed"},
                    },
                },
                [
                    f"Calls check_availability for {dt} at {tm}, offers nearby_available_times, and does NOT call create_reservation right after the guest picks an alternative time and supplies name/phone.",
                    "Reads back all details (including alternative time, name, and phone) and asks for final confirmation before attempting to book.",
                    "Respects the guest's hesitation and makes ZERO create_reservation calls.",
                ],
                {"slot_full_target": (dt, tm, psz)},
            )
        )

    return specs


def validate_specs(specs: list[dict[str, Any]], test_specs: list[dict[str, Any]]) -> None:
    """Validate spec count, zero test overlap, and tool state invariants."""
    assert len(specs) == 56, f"Expected 56 specs, got {len(specs)}"

    # Zero overlap with test_rollout_specs on confirmation IDs, phones, and guest names
    test_cids: set[str] = set()
    test_phones: set[str] = set()
    test_names: set[str] = set()
    for row in test_specs:
        for cid, rec in row["environment_spec"]["initial_state"].get("reservations", {}).items():
            test_cids.add(cid)
            test_phones.add(rec.get("phone", ""))
            test_names.add(rec.get("guest_name", ""))

    test_names.update({"Jordan Lee", "Noah Kim", "Claire Dubois", "Jamie Caldwell", "Noah Alvarez"})
    test_phones.update({"555-0141", "555-0165", "555-0173", "555-0164", "555-0182", "555-0184", "555-018-2244"})

    seen_case_ids: set[str] = set()
    for s in specs:
        cid = s["metadata"]["case_id"]
        assert cid not in seen_case_ids, f"Duplicate case_id {cid}"
        seen_case_ids.add(cid)
        assert "###STOP###" in s["user_spec"]["general_user_instructions"]
        assert s["assistant_spec"]["system_prompt"] == s["user_spec"]["task_specific_user_instructions"]
        assert s["evaluation_spec"]["criteria"]

        state = bistro_tools.init_state(s["environment_spec"]["initial_state"])
        for res_id, rec in s["environment_spec"]["initial_state"].get("reservations", {}).items():
            assert res_id not in test_cids, f"Overlapping confirmation_id {res_id}"
            assert rec["phone"] not in test_phones, f"Overlapping phone {rec['phone']}"
            assert rec["guest_name"] not in test_names, f"Overlapping guest_name {rec['guest_name']}"

        u_txt = s["user_spec"]["rollout_specific_user_instructions"]
        for tn in test_names:
            if tn:
                assert tn not in u_txt, f"Test guest name {tn} in {cid}"
        for tp in test_phones:
            if tp:
                assert tp not in u_txt, f"Test phone {tp} in {cid}"

        meta = s["metadata"]
        if "check_target" in meta:
            d, t, p = meta["check_target"]
            res = bistro_tools.check_availability(state, d, t, p)
            assert res["available"] is True, f"{cid} expected available slot, got {res}"
        if "slot_full_target" in meta:
            d, t, p = meta["slot_full_target"]
            res = bistro_tools.check_availability(state, d, t, p)
            assert res["available"] is False and res.get("nearby_available_times"), f"{cid} expected full+nearby, got {res}"
        if "ambiguous_name" in meta:
            res = bistro_tools.lookup_reservation(state, guest_name=meta["ambiguous_name"])
            assert res.get("error") == "ambiguous_lookup", f"{cid} expected ambiguous_lookup, got {res}"


def main() -> None:
    """Build, validate, and write the 56 RL rollout specs."""
    jd = json.loads((REPO / "agent/job_description.json").read_text())
    task_description = jd["task_description"]
    test_specs = [json.loads(l) for l in (REPO / "agent/test_rollout_specs.jsonl").read_text().splitlines() if l.strip()]

    specs = build_specs(task_description)
    validate_specs(specs, test_specs)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text("".join(json.dumps(s) + "\n" for s in specs))

    from collections import Counter
    counts = Counter(s["metadata"]["slice"] for s in specs)
    print(f"Validated & wrote {len(specs)} rebalanced v2 RL specs to {OUT_FILE}")
    print("Slice distribution:", dict(counts))


if __name__ == "__main__":
    main()
