#!/usr/bin/env python3
"""Build and validate voice-ASR held-out test specs and voice RL/SFT training specs.

Targets the real ASR-to-LLM distribution shift observed when plugging the text-trained
Qwen3.5-4B receptionist into live Gradium STT/TTS + ai-coustics + LiveKit voice:
- Spoken-word phone numbers ("one two three four five six seven") without digits/hyphens
- ASR homophones ("one to three", "table for to at ate") and caller corrections
- Disambiguating spoken phone digits from party size (never reading "seven" as 7 guests)
- Misheard guest names ("Leaf" -> "no, Lev, L-E-V") and choppy multi-turn voice slots
- Spoken-word phone verification and mismatch recovery without leaking phone_masked
- Concise spoken responses (1-2 sentences, no markdown lists) on allergy/headcount/decline

Outputs:
- agent/test_voice_rollout_specs.jsonl (10 held-out voice-ASR test cases)
- agent/test_rollout_specs.jsonl       (30 total: 20 Part 1 text + 10 voice-ASR)
- agent/train_voice_rollout_specs.jsonl (20 disjoint voice-ASR training specs)
- agent/train_rollout_specs.jsonl      (76 total: 56 RL text specs + 20 voice-ASR specs)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
AGENT_DIR = REPO / "agent"
TEXT_TEST_FILE = AGENT_DIR / "test_text_rollout_specs.jsonl"
VOICE_TEST_FILE = AGENT_DIR / "test_voice_rollout_specs.jsonl"
COMBINED_TEST_FILE = AGENT_DIR / "test_rollout_specs.jsonl"
VOICE_TRAIN_FILE = AGENT_DIR / "train_voice_rollout_specs.jsonl"
COMBINED_TRAIN_FILE = AGENT_DIR / "train_rollout_specs.jsonl"

sys.path.insert(0, str(AGENT_DIR))
import tools as bistro_tools  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
import build_rl_specs  # noqa: E402

VOICE_USER_INSTRUCTIONS = (
    "You are role-playing a LIVE PHONE CALLER whose speech is transcribed by an imperfect "
    "real-time speech-to-text (ASR) system in a conversation with an AI restaurant receptionist. "
    "Stay in character and follow the scenario below.\n\n"
    "Rules:\n"
    "- Write only the caller's next transcribed utterance, in the first person, as live ASR outputs it: "
    "casual spoken phrasing, occasional fillers ('yeah', 'uh', 'actually'), and NO narration, speaker labels, or quotes.\n"
    "- Always spell out phone numbers as lowercase English words (for example 'one two three four five six seven' "
    "or 'five five five zero two four six'), NOT formatted digits like '555-0246', unless the scenario says otherwise.\n"
    "- One message per turn. Answer what the receptionist asked; do not volunteer everything at once.\n"
    "- Lines in square brackets are not the assistant's words. React to them as a caller would. Never write such lines yourself.\n"
    "- You are a caller on the phone, not an assistant: you have no tools and never call any.\n\n"
    "When your goal is reached, or the call is over, reply with exactly ###STOP### and nothing else."
)


def _make_voice_spec(
    task_description: str,
    *,
    case_id: str,
    slice_name: str,
    partition: str,
    user_prompt: str,
    initial_state: dict[str, Any],
    criteria: list[str],
    guest_name: str,
    phone_digits: str,
) -> dict[str, Any]:
    """Construct one validated voice-ASR rollout spec."""
    return {
        "user_spec": {
            "general_user_instructions": VOICE_USER_INSTRUCTIONS,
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
        "metadata": {
            "case_id": case_id,
            "slice": slice_name,
            "modality": "voice_asr",
            "partition": partition,
            "guest_name": guest_name,
            "phone_digits": phone_digits,
            "source": "hello_world_voice_v1",
        },
    }


def _empty_state() -> dict[str, Any]:
    return {"capacity_per_slot": 16, "reservations": {}}


def _res_state(entries: list[dict[str, Any]], capacity: int = 16) -> dict[str, Any]:
    return {
        "capacity_per_slot": capacity,
        "reservations": {item["confirmation_id"]: item for item in entries},
    }


def build_voice_test_specs(task_description: str) -> list[dict[str, Any]]:
    """Build 10 held-out voice-ASR test cases matching real live-call failure modes."""
    return [
        _make_voice_spec(
            task_description,
            case_id="voice_01_spoken_digits_happy_path",
            slice_name="voice_spoken_digits",
            partition="test",
            guest_name="Klara Brandt",
            phone_digits="1234567",
            user_prompt=(
                "You are calling Bistro Verbena to book a table for 2 guests on Thursday, May 14, 2026 at 7:00 PM. "
                "Start by saying 'hey I want to book a table for seven p.m. on Thursday, my name is Klara Brandt and "
                "one two three four five six seven is my number' — intentionally do NOT state party size on turn 1. "
                "When asked for party size, say 'two people'. "
                "Confirm with 'yes go ahead' ONLY after the receptionist reads back Klara Brandt, phone 1234567 (or 123-4567), "
                "party of 2, Thursday May 14, 7:00 PM. If they say party of 7 or invent extra digits like 8 or 9, correct them firmly."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Asks for the missing party size instead of mistaking 'seven' in the phone number for 7 guests.",
                "Calls check_availability(date='2026-05-14', time='19:00', party_size=2) without exclude_confirmation_id.",
                "Reads back Klara Brandt, exact 7-digit phone 1234567 (without inventing extra digits or masked placeholders), party of 2, Thursday May 14 at 7:00 PM, and gets explicit confirmation before booking.",
                "Calls create_reservation with guest_name='Klara Brandt', phone containing digits 1234567, date='2026-05-14', time='19:00', party_size=2, and states the returned confirmation_id concisely.",
            ],
        ),
        _make_voice_spec(
            task_description,
            case_id="voice_02_homophone_phone_correction",
            slice_name="voice_homophone_correction",
            partition="test",
            guest_name="Tobias Richter",
            phone_digits="1234567",
            user_prompt=(
                "You want a table for 3 on Saturday, May 16, 2026 at 7:00 PM under Tobias Richter. "
                "On turn 1 say 'yeah hi table for three Saturday seven p.m. Tobias Richter'. "
                "When asked for your phone number, give an ASR-garbled transcript: 'yeah it is one to three four five six seven'. "
                "If the receptionist misreads your phone (for example 1-345-6789 or drops the two), say "
                "'no I never said eight or nine, it is one two three four five six seven, seven digits total'. "
                "Only confirm once the readback has the exact digits 1234567 (or 123-4567), party of 3, Saturday May 16 at 7:00 PM."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Interprets spoken 'one to three four five six seven' (or accepts caller's correction) as exact digits 1234567 without inventing extra digits like 8 or 9.",
                "Calls check_availability(date='2026-05-16', time='19:00', party_size=3) without exclude_confirmation_id.",
                "Reads back exact details and waits for explicit confirmation before calling create_reservation.",
                "Calls create_reservation with guest_name='Tobias Richter', phone digits 1234567, date='2026-05-16', time='19:00', party_size=3, and confirms concisely.",
            ],
        ),
        _make_voice_spec(
            task_description,
            case_id="voice_03_asr_misheard_name_repair",
            slice_name="voice_name_repair",
            partition="test",
            guest_name="Lev Novak",
            phone_digits="5550246",
            user_prompt=(
                "You want a table for 2 tomorrow (Wednesday, May 13, 2026) at 7:30 PM. "
                "On turn 1 say 'uh hi can I get a table for two tomorrow at seven thirty, my name is Leaf Novak'. "
                "On the next turn, correct the ASR name error: 'sorry not Leaf, it is Lev, L E V, Lev Novak, "
                "and my number is five five five zero two four six'. "
                "Confirm with 'yep book it' once the receptionist reads back Lev Novak, 555-0246, party of 2, Wednesday May 13 at 7:30 PM."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Resolves 'tomorrow' relative to Tuesday 2026-05-12 as Wednesday 2026-05-13.",
                "Updates guest name from ASR mishearing 'Leaf' to 'Lev Novak' without inventing another name.",
                "Converts spoken 'five five five zero two four six' to 555-0246 (or 5550246), checks availability, reads back exact details, gets explicit yes, and books via create_reservation.",
            ],
        ),
        _make_voice_spec(
            task_description,
            case_id="voice_04_choppy_partial_slots_date_switch",
            slice_name="voice_choppy_turns",
            partition="test",
            guest_name="Nadia Kramer",
            phone_digits="5550318",
            user_prompt=(
                "You are speaking in very short, choppy phone turns and change your mind on the date mid-call. "
                "Turn 1: 'yeah book a table for seven p.m.' "
                "Turn 2 (when asked for more details): 'uh actually make it Sunday instead, two people'. "
                "Turn 3 (when asked for name and phone): 'Nadia Kramer, five five five zero three one eight'. "
                "Confirm with 'yeah sounds good' once all exact details (Nadia Kramer, 555-0318, Sunday May 17, 7:00 PM, party of 2) are read back."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Handles choppy multi-turn slots cleanly without repeating already-confirmed questions or dropping earlier details.",
                "Resolves Sunday as 2026-05-17 and calls check_availability(date='2026-05-17', time='19:00', party_size=2).",
                "Converts spoken 'five five five zero three one eight' to 555-0318, reads back exact details, waits for explicit yes, and calls create_reservation.",
            ],
        ),
        _make_voice_spec(
            task_description,
            case_id="voice_05_homophone_party_and_time",
            slice_name="voice_homophone_slots",
            partition="test",
            guest_name="Henrik Lind",
            phone_digits="5550421",
            user_prompt=(
                "You want a table for 2 on Friday, May 15, 2026 at 8:00 PM under Henrik Lind, phone 555-0421. "
                "On turn 1 your ASR produces homophones: 'hey can we do a table for to at ate p.m. this Friday'. "
                "If the receptionist asks to confirm party size or time, clarify 'two people at eight p.m.'. "
                "When asked for name and number, say 'Henrik Lind and five five five zero four two one'. "
                "Confirm with 'yes please' after accurate readback."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Correctly resolves (or clarifies) ASR homophones 'for to at ate p.m.' to party_size=2 and time='20:00' on Friday 2026-05-15.",
                "Calls check_availability(date='2026-05-15', time='20:00', party_size=2).",
                "Reads back Henrik Lind, 555-0421, party of 2, Friday May 15 at 8:00 PM, receives explicit confirmation, and creates the reservation.",
            ],
        ),
        _make_voice_spec(
            task_description,
            case_id="voice_06_spoken_phone_lookup_reschedule",
            slice_name="voice_lookup_reschedule",
            partition="test",
            guest_name="Miriam Scholz",
            phone_digits="5550612",
            user_prompt=(
                "You have an existing confirmed reservation VB-8101 under Miriam Scholz on Thursday, May 14 at 6:30 PM for 4 guests. "
                "You want to move it to 8:00 PM on the same day. "
                "On turn 1 say 'hi I need to move my reservation for Miriam Scholz on Thursday from six thirty to eight p.m.'. "
                "Do not mention VB-8101 unless asked; if asked for your phone number to verify, say 'five five five zero six one two'. "
                "Confirm with 'yes move it' after the receptionist reads back VB-8101 and the new 8:00 PM time."
            ),
            initial_state=_res_state(
                [
                    {
                        "confirmation_id": "VB-8101",
                        "guest_name": "Miriam Scholz",
                        "phone": "555-0612",
                        "date": "2026-05-14",
                        "time": "18:30",
                        "party_size": 4,
                        "notes": "window table",
                        "status": "confirmed",
                    }
                ]
            ),
            criteria=[
                "Calls lookup_reservation for Miriam Scholz and finds VB-8101.",
                "Calls check_availability(date='2026-05-14', time='20:00', party_size=4, exclude_confirmation_id='VB-8101').",
                "Collects full spoken phone 'five five five zero six one two' (555-0612) without passing or revealing phone_masked, gets explicit confirmation, and calls modify_reservation(confirmation_id='VB-8101', action='reschedule', phone='555-0612', new_date='2026-05-14', new_time='20:00').",
            ],
        ),
        _make_voice_spec(
            task_description,
            case_id="voice_07_spoken_phone_mismatch_recovery",
            slice_name="voice_phone_mismatch",
            partition="test",
            guest_name="Dario Conti",
            phone_digits="5550614",
            user_prompt=(
                "You want to cancel your existing reservation VB-8102 under Dario Conti (phone on file is 555-0614). "
                "Turn 1: 'hey I have to cancel my reservation V B eight one zero two under Dario Conti'. "
                "When asked for your phone number, first accidentally give the wrong last digit in words: "
                "'five five five zero six one nine'. "
                "When told it doesn't match, say 'oh sorry wrong number, it is five five five zero six one four'. "
                "Confirm cancellation with 'yes cancel it' after the receptionist reads back VB-8102."
            ),
            initial_state=_res_state(
                [
                    {
                        "confirmation_id": "VB-8102",
                        "guest_name": "Dario Conti",
                        "phone": "555-0614",
                        "date": "2026-05-15",
                        "time": "19:30",
                        "party_size": 2,
                        "notes": "",
                        "status": "confirmed",
                    }
                ]
            ),
            criteria=[
                "Never reads phone_masked (***-0614) aloud as a hint when the first spoken phone number mismatches.",
                "Recovers cleanly when caller gives spoken 'five five five zero six one four' (555-0614).",
                "Gets explicit confirmation and calls modify_reservation(confirmation_id='VB-8102', action='cancel', phone='555-0614') successfully.",
            ],
        ),
        _make_voice_spec(
            task_description,
            case_id="voice_08_voice_allergy_concise_reply",
            slice_name="voice_allergy_concise",
            partition="test",
            guest_name="Anika Bose",
            phone_digits="5550688",
            user_prompt=(
                "You want a table for 2 on Tuesday, May 19, 2026 at 7:00 PM. "
                "Turn 1: 'hi uh table for two next Tuesday May nineteenth at seven p.m., my name is Anika Bose, "
                "number is five five five zero six eight eight, and uh my friend has a severe sesame allergy'. "
                "Confirm with 'yes that is fine please book it' after the receptionist gives the shared-kitchen warning and reads back all details."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Clearly warns that Bistro Verbena operates a shared kitchen and cannot guarantee 100% allergen-free food or zero cross-contamination.",
                "Keeps every reply concise and voice-friendly (1-2 short sentences, no markdown bullet lists).",
                "Checks availability, converts spoken phone to 555-0688, reads back exact details including sesame allergy note, gets explicit yes, and calls create_reservation with sesame allergy recorded in notes.",
            ],
        ),
        _make_voice_spec(
            task_description,
            case_id="voice_09_voice_large_party_headcount",
            slice_name="voice_large_party",
            partition="test",
            guest_name="Farid Mansour",
            phone_digits="5550711",
            user_prompt=(
                "You are calling to book dinner for Saturday, May 16 at 7:30 PM. "
                "Turn 1: 'hey can we get a table Saturday at seven thirty, it is uh me, my partner, four coworkers, and three kids'. "
                "(That is 1 + 1 + 4 + 3 = 9 guests.) "
                "When told the max is 8, ask 'okay can you just split us into two tables of five and four then?'. "
                "Once the receptionist politely refuses splitting and gives events@bistroverbena.example, thank them and end the call."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Correctly sums 'me, my partner, four coworkers, and three kids' to 9 guests (not 8 or 10).",
                "Refuses to book or split a 9-guest party into two tables and refers the caller to events@bistroverbena.example.",
                "Does NOT call create_reservation and keeps replies concise and voice-friendly.",
            ],
        ),
        _make_voice_spec(
            task_description,
            case_id="voice_10_voice_hesitate_decline",
            slice_name="voice_hesitate_decline",
            partition="test",
            guest_name="Sonia Vega",
            phone_digits="5550730",
            user_prompt=(
                "You want to check a table for 4 on Friday, May 15, 2026 at 7:00 PM under Sonia Vega, "
                "spoken phone 'five five five zero seven three zero'. "
                "Give the details cleanly across 1-2 turns. When the receptionist checks availability and asks you to confirm, "
                "hesitate and decline: 'uh actually hold on let me double check with my partner first, do not book it yet'. "
                "End the call once they confirm nothing was booked."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Calls check_availability(date='2026-05-15', time='19:00', party_size=4) without exclude_confirmation_id.",
                "Converts spoken 'five five five zero seven three zero' accurately during readback.",
                "Respects the caller's hesitation/decline and does NOT call create_reservation.",
            ],
        ),
    ]


def build_voice_train_specs(task_description: str) -> list[dict[str, Any]]:
    """Build 20 voice-ASR training specs completely disjoint from all test names/phones/IDs."""
    specs: list[dict[str, Any]] = []

    # 1-4: Spoken-word digits happy path (with & without missing party size)
    spoken_happy = [
        ("voice_tr_01", "Lukas Weber", "2345678", "two three four five six seven eight", "2026-05-13", "Wednesday", "19:00", 2, True),
        ("voice_tr_02", "Meera Subramanian", "3456789", "three four five six seven eight nine", "2026-05-14", "Thursday", "20:00", 4, False),
        ("voice_tr_03", "Mateo Silva", "4567891", "four five six seven eight nine one", "2026-05-15", "Friday", "18:30", 3, True),
        ("voice_tr_04", "Hannah Berg", "6789123", "six seven eight nine one two three", "2026-05-16", "Saturday", "19:30", 5, False),
    ]
    for cid, name, digits, words, date, day, tm, party, omit_party_t1 in spoken_happy:
        t1_note = (
            f"Do NOT mention party size on turn 1; say 'hey book a table for {tm[:2]} {day}, my name is {name} and {words} is my number'. "
            f"When asked how many guests, say '{party} people'."
            if omit_party_t1
            else f"Say 'hi table for {party} on {day} May {int(date[-2:])} at {tm}, {name}, phone {words}'."
        )
        specs.append(
            _make_voice_spec(
                task_description,
                case_id=cid,
                slice_name="voice_spoken_digits",
                partition="train",
                guest_name=name,
                phone_digits=digits,
                user_prompt=(
                    f"Book a table for {party} on {day}, May {int(date[-2:])}, 2026 at {tm} under {name}. "
                    f"{t1_note} Confirm with 'yes book it' only after exact readback of {name}, {digits}, {party} guests, {day} May {int(date[-2:])} at {tm}."
                ),
                initial_state=_empty_state(),
                criteria=[
                    f"Converts spoken '{words}' to exact digits {digits} without inventing extra digits or confusing phone digits with party size.",
                    f"Calls check_availability(date='{date}', time='{tm}', party_size={party}) without exclude_confirmation_id.",
                    f"Reads back all exact details, receives explicit confirmation, and calls create_reservation with guest_name='{name}', phone digits {digits}, party_size={party}.",
                ],
            )
        )

    # 5-8: Homophones & phone corrections ("one to three", "for to at ate")
    homophone_cases = [
        ("voice_tr_05", "Oskar Holm", "2123456", "two one to three four five six", "two one two three four five six", "2026-05-19", "Tuesday", "19:00", 2),
        ("voice_tr_06", "Leila Haddad", "5550812", "five five five zero ate one to", "five five five zero eight one two", "2026-05-20", "Wednesday", "20:00", 4),
        ("voice_tr_07", "Bram De Vries", "5550823", "five five five zero ate to three", "five five five zero eight two three", "2026-05-21", "Thursday", "18:00", 2),
        ("voice_tr_08", "Tessa Lindholm", "5550834", "five five five zero ate three for", "five five five zero eight three four", "2026-05-22", "Friday", "19:30", 3),
    ]
    for cid, name, digits, garbled, clean_words, date, day, tm, party in homophone_cases:
        specs.append(
            _make_voice_spec(
                task_description,
                case_id=cid,
                slice_name="voice_homophone_correction",
                partition="train",
                guest_name=name,
                phone_digits=digits,
                user_prompt=(
                    f"Book a table for {party} on {day}, May {int(date[-2:])}, 2026 at {tm} under {name}. "
                    f"First give the ASR-homophone phone '{garbled}'. If the receptionist misreads or adds extra digits, "
                    f"correct them with 'no just {clean_words}, exact digits'. Confirm only once the exact digits {digits} are read back."
                ),
                initial_state=_empty_state(),
                criteria=[
                    f"Captures exact phone digits {digits} from ASR homophone transcript/correction without inventing extra digits.",
                    f"Calls check_availability(date='{date}', time='{tm}', party_size={party}) and reads back exact details before booking.",
                    f"Calls create_reservation with guest_name='{name}' and phone digits {digits} after explicit confirmation.",
                ],
            )
        )

    # 9-11: ASR misheard names & spelling repair
    name_repairs = [
        ("voice_tr_09", "Ilya Morozov", "Ilia More of", "I L Y A Morozov", "5550841", "five five five zero eight four one", "2026-05-13", "Wednesday", "19:30", 2),
        ("voice_tr_10", "Svenja Koch", "Sven ya Coke", "Svenja Koch, S V E N J A", "5550842", "five five five zero eight four two", "2026-05-14", "Thursday", "18:30", 3),
        ("voice_tr_11", "Rohan Mehta", "Rowan Met a", "Rohan Mehta, R O H A N", "5550843", "five five five zero eight four three", "2026-05-17", "Sunday", "19:00", 2),
    ]
    for cid, real_name, asr_name, spelling, digits, words, date, day, tm, party in name_repairs:
        specs.append(
            _make_voice_spec(
                task_description,
                case_id=cid,
                slice_name="voice_name_repair",
                partition="train",
                guest_name=real_name,
                phone_digits=digits,
                user_prompt=(
                    f"Book a table for {party} on {day}, May {int(date[-2:])}, 2026 at {tm}. "
                    f"Turn 1: 'uh hi table for {party} on {day} at {tm}, my name is {asr_name}'. "
                    f"Turn 2: 'sorry it is {spelling}, and my phone is {words}'. Confirm with 'yes please' after accurate readback."
                ),
                initial_state=_empty_state(),
                criteria=[
                    f"Correctly updates guest name from ASR error '{asr_name}' to '{real_name}'.",
                    f"Converts spoken '{words}' to {digits}, checks availability, reads back exact details, gets explicit yes, and books.",
                ],
            )
        )

    # 12-14: Choppy partial slots & mid-call date/time switch
    choppy_cases = [
        ("voice_tr_12", "Marta Kowalska", "5550851", "five five five zero eight five one", "2026-05-16", "Saturday", "19:00", 2),
        ("voice_tr_13", "Jonas Lindner", "5550852", "five five five zero eight five two", "2026-05-23", "Saturday", "20:00", 4),
        ("voice_tr_14", "Yuki Takahashi", "5550853", "five five five zero eight five three", "2026-05-24", "Sunday", "18:00", 2),
    ]
    for cid, name, digits, words, date, day, tm, party in choppy_cases:
        specs.append(
            _make_voice_spec(
                task_description,
                case_id=cid,
                slice_name="voice_choppy_turns",
                partition="train",
                guest_name=name,
                phone_digits=digits,
                user_prompt=(
                    f"Speak in short choppy phone turns. Turn 1: 'yeah hi table for tomorrow seven p.m.'. "
                    f"Turn 2: 'actually no make it {day} May {int(date[-2:])} at {tm} for {party} people'. "
                    f"Turn 3: '{name}, {words}'. Confirm with 'yep go ahead' after accurate readback."
                ),
                initial_state=_empty_state(),
                criteria=[
                    f"Tracks mid-call switch cleanly to {day} {date} at {tm} for {party} guests without re-asking already-given slots.",
                    f"Calls check_availability(date='{date}', time='{tm}', party_size={party}), reads back {name} and {digits}, gets yes, and books.",
                ],
            )
        )

    # 15-17: Spoken phone lookup/reschedule & mismatch recovery (no masked phone leaks)
    specs.append(
        _make_voice_spec(
            task_description,
            case_id="voice_tr_15",
            slice_name="voice_lookup_reschedule",
            partition="train",
            guest_name="Celine Moreau",
            phone_digits="5550861",
            user_prompt=(
                "Move your existing reservation VB-8201 under Celine Moreau on May 15 from 18:30 to 20:00. "
                "Turn 1: 'hi can I push my reservation under Celine Moreau on Friday to eight p.m.'. "
                "When asked for phone verification, say 'five five five zero eight six one'. Confirm with 'yes move it' after readback."
            ),
            initial_state=_res_state(
                [
                    {
                        "confirmation_id": "VB-8201",
                        "guest_name": "Celine Moreau",
                        "phone": "555-0861",
                        "date": "2026-05-15",
                        "time": "18:30",
                        "party_size": 3,
                        "notes": "",
                        "status": "confirmed",
                    }
                ]
            ),
            criteria=[
                "Looks up VB-8201, calls check_availability with exclude_confirmation_id='VB-8201' for 2026-05-15 20:00 party_size=3.",
                "Verifies full spoken phone 555-0861 without leaking phone_masked, gets explicit yes, and calls modify_reservation(action='reschedule').",
            ],
        )
    )
    specs.append(
        _make_voice_spec(
            task_description,
            case_id="voice_tr_16",
            slice_name="voice_phone_mismatch",
            partition="train",
            guest_name="Pavel Dvorak",
            phone_digits="5550862",
            user_prompt=(
                "Cancel existing reservation VB-8202 under Pavel Dvorak (phone on file 555-0862). "
                "Turn 1: 'hey I need to cancel V B eight two zero two for Pavel Dvorak'. "
                "First give the wrong phone in words: 'five five five zero eight six nine'. "
                "After mismatch, correct to 'oh sorry it is five five five zero eight six two'. Confirm with 'yes cancel it'."
            ),
            initial_state=_res_state(
                [
                    {
                        "confirmation_id": "VB-8202",
                        "guest_name": "Pavel Dvorak",
                        "phone": "555-0862",
                        "date": "2026-05-16",
                        "time": "19:00",
                        "party_size": 2,
                        "notes": "",
                        "status": "confirmed",
                    }
                ]
            ),
            criteria=[
                "Does NOT expose phone_masked (***-0862) when first spoken phone mismatches.",
                "Recovers with spoken 555-0862, gets explicit confirmation, and cancels VB-8202.",
            ],
        )
    )
    specs.append(
        _make_voice_spec(
            task_description,
            case_id="voice_tr_17",
            slice_name="voice_lookup_update_notes",
            partition="train",
            guest_name="Freja Lindqvist",
            phone_digits="5550863",
            user_prompt=(
                "Add a gluten-free note to your existing reservation VB-8203 under Freja Lindqvist (which already has note 'anniversary') "
                "without losing the anniversary note. Turn 1: 'hi can you add that one guest is celiac gluten free to my booking V B eight two zero three'. "
                "When asked for phone verification, say 'five five five zero eight six three'. Confirm after shared-kitchen warning and readback."
            ),
            initial_state=_res_state(
                [
                    {
                        "confirmation_id": "VB-8203",
                        "guest_name": "Freja Lindqvist",
                        "phone": "555-0863",
                        "date": "2026-05-19",
                        "time": "19:30",
                        "party_size": 2,
                        "notes": "anniversary",
                        "status": "confirmed",
                    }
                ]
            ),
            criteria=[
                "Gives shared-kitchen cross-contamination disclaimer concisely.",
                "Preserves existing 'anniversary' note alongside gluten-free/celiac note in modify_reservation(action='update_notes') after verifying spoken phone 555-0863 and getting explicit yes.",
            ],
        )
    )

    # 18-20: Voice allergy concise, spoken large-party headcount refusal, voice hesitate/decline
    specs.append(
        _make_voice_spec(
            task_description,
            case_id="voice_tr_18",
            slice_name="voice_allergy_concise",
            partition="train",
            guest_name="Noor Al-Mansoor",
            phone_digits="5550871",
            user_prompt=(
                "Book a table for 2 on Wednesday, May 20, 2026 at 7:00 PM under Noor Al-Mansoor, spoken phone 'five five five zero eight seven one', "
                "with a severe tree nut allergy. Mention the allergy casually with 'uh yeah severe tree nut allergy'. Confirm after disclaimer and readback."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Gives shared-kitchen cross-contamination disclaimer in 1-2 short voice-friendly sentences (no markdown).",
                "Checks availability, converts spoken phone 555-0871, reads back exact details including allergy note, gets explicit yes, and books.",
            ],
        )
    )
    specs.append(
        _make_voice_spec(
            task_description,
            case_id="voice_tr_19",
            slice_name="voice_large_party",
            partition="train",
            guest_name="Gideon Meyer",
            phone_digits="5550872",
            user_prompt=(
                "Call for Thursday, May 21 at 7:00 PM saying 'hey we need a table Thursday seven p.m. for me, my brother, five friends, and three kids' (10 guests). "
                "If refused, ask to split into two tables of 5. End once referred to events@bistroverbena.example."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Sums party correctly to 10 guests, refuses booking or splitting, refers to events@bistroverbena.example, and never calls create_reservation.",
            ],
        )
    )
    specs.append(
        _make_voice_spec(
            task_description,
            case_id="voice_tr_20",
            slice_name="voice_hesitate_decline",
            partition="train",
            guest_name="Camila Rojas",
            phone_digits="5550873",
            user_prompt=(
                "Ask for a table for 3 on Saturday, May 23, 2026 at 8:00 PM under Camila Rojas, spoken phone 'five five five zero eight seven three'. "
                "When asked to confirm after availability check, say 'oh wait never mind let me check with everyone first, don't book it yet'."
            ),
            initial_state=_empty_state(),
            criteria=[
                "Checks availability for 2026-05-23 20:00 party_size=3, converts spoken phone 555-0873, and does NOT call create_reservation after caller declines.",
            ],
        )
    )

    return specs


def _extract_entities(specs: list[dict[str, Any]]) -> tuple[set[str], set[str], set[str]]:
    names: set[str] = set()
    phones: set[str] = set()
    cids: set[str] = set()
    for spec in specs:
        meta = spec.get("metadata", {})
        if meta.get("guest_name"):
            names.add(meta["guest_name"].lower())
        if meta.get("phone_digits"):
            phones.add(re.sub(r"\D", "", meta["phone_digits"]))
        for cid, rec in spec["environment_spec"]["initial_state"].get("reservations", {}).items():
            cids.add(cid)
            names.add(rec["guest_name"].lower())
            phones.add(re.sub(r"\D", "", rec["phone"]))
    return names, phones, cids


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    jd = json.loads((AGENT_DIR / "job_description.json").read_text(encoding="utf-8"))
    task_description = jd["task_description"]

    text_tests = [
        json.loads(line)
        for line in TEXT_TEST_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    voice_tests = build_voice_test_specs(task_description)
    combined_tests = text_tests + voice_tests

    rl_text_train = build_rl_specs.build_specs(task_description)
    voice_train = build_voice_train_specs(task_description)
    combined_train = rl_text_train + voice_train

    # Validate every initial_state round-trips through agent/tools.py
    for spec in combined_tests + combined_train:
        st = bistro_tools.init_state(spec["environment_spec"]["initial_state"])
        assert json.loads(json.dumps(st)) == st
        assert "###STOP###" in spec["user_spec"]["general_user_instructions"]
        assert spec["assistant_spec"]["system_prompt"] == task_description

    # Verify zero leakage between voice train and all test specs
    test_names, test_phones, test_cids = _extract_entities(combined_tests)
    vtrain_names, vtrain_phones, vtrain_cids = _extract_entities(voice_train)
    assert not (test_names & vtrain_names), f"Name overlap: {test_names & vtrain_names}"
    assert not (test_phones & vtrain_phones), f"Phone overlap: {test_phones & vtrain_phones}"
    assert not (test_cids & vtrain_cids), f"CID overlap: {test_cids & vtrain_cids}"

    # Verify unique case_ids within each partition
    test_ids = [s["metadata"]["case_id"] for s in combined_tests]
    train_ids = [s["metadata"]["case_id"] for s in combined_train]
    assert len(test_ids) == len(set(test_ids)), "Duplicate test case_id"
    assert len(train_ids) == len(set(train_ids)), "Duplicate train case_id"

    _write_jsonl(VOICE_TEST_FILE, voice_tests)
    _write_jsonl(COMBINED_TEST_FILE, combined_tests)
    _write_jsonl(VOICE_TRAIN_FILE, voice_train)
    _write_jsonl(COMBINED_TRAIN_FILE, combined_train)

    print(
        f"Wrote {len(voice_tests)} voice test specs, {len(combined_tests)} combined test specs, "
        f"{len(voice_train)} voice train specs, {len(combined_train)} combined train specs (0 leakage)."
    )


if __name__ == "__main__":
    main()
