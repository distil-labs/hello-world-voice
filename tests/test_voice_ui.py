"""Unit tests for the single-page 3-way live voice comparison UI."""

from __future__ import annotations

import json
import pickle
import threading
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import voice_ui


class TurnMetricsTrackerTests(unittest.TestCase):
    def test_pipeline_e2e_and_averages_from_livekit_metrics(self):
        tracker = voice_ui.TurnMetricsTracker("small")

        llm_snap = tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.42, cancelled=False, speech_id="sp-1")
        )
        self.assertIsNotNone(llm_snap)
        self.assertEqual(llm_snap["llm_ttft_ms"], 420)
        self.assertIsNone(llm_snap["e2e_ms"])

        tts_snap = tracker.record_metrics(
            SimpleNamespace(type="tts_metrics", ttfb=0.165, cancelled=False, speech_id="sp-1")
        )
        self.assertEqual(tts_snap["tts_ttfb_ms"], 165)
        self.assertIsNone(tts_snap["e2e_ms"])

        eou_snap = tracker.record_metrics(
            SimpleNamespace(
                type="eou_metrics",
                end_of_utterance_delay=0.815,
                transcription_delay=0.31,
                speech_id="sp-1",
            )
        )
        self.assertEqual(eou_snap["e2e_ms"], 1400)
        self.assertEqual(eou_snap["turn_count"], 1)

        tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.38, cancelled=False, speech_id="sp-2")
        )
        tracker.record_metrics(
            SimpleNamespace(type="tts_metrics", ttfb=0.155, cancelled=False, speech_id="sp-2")
        )
        second = tracker.record_metrics(
            SimpleNamespace(
                type="eou_metrics",
                end_of_utterance_delay=0.665,
                speech_id="sp-2",
            )
        )
        self.assertEqual(second["e2e_ms"], 1200)
        self.assertEqual(second["avg_llm_ttft_ms"], 400)
        self.assertEqual(second["avg_tts_ttfb_ms"], 160)
        self.assertEqual(second["avg_e2e_ms"], 1300)
        self.assertEqual(second["p95_llm_ttft_ms"], 420)
        self.assertEqual(second["p95_tts_ttfb_ms"], 165)
        self.assertEqual(second["p95_e2e_ms"], 1400)
        self.assertEqual(second["turn_count"], 2)

    def test_p95_captures_tail_latency_beyond_latest(self):
        tracker = voice_ui.TurnMetricsTracker("small")
        for idx, (ttft, ttfb, eou) in enumerate(
            [(0.20, 0.10, 0.30), (1.20, 0.25, 0.90), (0.21, 0.11, 0.31), (0.22, 0.12, 0.32)],
            start=1,
        ):
            sid = f"sp-{idx}"
            tracker.record_metrics(SimpleNamespace(type="llm_metrics", ttft=ttft, cancelled=False, speech_id=sid))
            tracker.record_metrics(SimpleNamespace(type="tts_metrics", ttfb=ttfb, cancelled=False, speech_id=sid))
            snap = tracker.record_metrics(
                SimpleNamespace(type="eou_metrics", end_of_utterance_delay=eou, speech_id=sid)
            )
        self.assertEqual(snap["llm_ttft_ms"], 220)
        self.assertEqual(snap["p95_llm_ttft_ms"], 1200)
        self.assertEqual(snap["tts_ttfb_ms"], 120)
        self.assertEqual(snap["p95_tts_ttfb_ms"], 250)
        self.assertEqual(snap["e2e_ms"], 660)
        self.assertEqual(snap["p95_e2e_ms"], 2350)

    def test_attach_session_handlers_emits_single_final_caller_bubble(self):
        class FakeSession:
            def __init__(self) -> None:
                self.handlers: dict[str, Any] = {}

            def on(self, event_name: str):
                def _decorator(fn):
                    self.handlers[event_name] = fn
                    return fn

                return _decorator

        session = FakeSession()
        tracker = voice_ui.TurnMetricsTracker("small")
        events: list[dict[str, Any]] = []
        voice_ui.attach_session_handlers(session, "small", tracker, {"reservations": {}}, events.append)

        session.handlers["user_input_transcribed"](
            SimpleNamespace(transcript="Table", is_final=False, item_id=None)
        )
        session.handlers["user_input_transcribed"](
            SimpleNamespace(transcript="Table for two", is_final=True, item_id=None)
        )
        session.handlers["conversation_item_added"](
            SimpleNamespace(
                item=SimpleNamespace(role="user", text_content="Table for two", id="item_1", interrupted=False)
            )
        )

        self.assertIsNotNone(tracker._pending_user_end_ts)
        user_events = [e for e in events if e.get("type") == "transcript" and e.get("role") == "user"]
        self.assertEqual(len(user_events), 3)
        self.assertFalse(user_events[0]["is_final"])
        self.assertFalse(user_events[1]["is_final"])
        self.assertTrue(user_events[2]["is_final"])
        self.assertEqual(user_events[2]["item_id"], "item_1")

    def test_wall_clock_e2e_fallback_and_ignores_cancelled_or_negative(self):
        tracker = voice_ui.TurnMetricsTracker("baseline")
        self.assertIsNone(
            tracker.record_metrics(
                SimpleNamespace(type="llm_metrics", ttft=0.9, cancelled=True, speech_id="sp-x")
            )
        )
        self.assertIsNone(
            tracker.record_metrics(
                SimpleNamespace(type="llm_metrics", ttft=-0.5, cancelled=False, speech_id="sp-x")
            )
        )
        tracker.record_user_speech_end(100.0)
        tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.51, cancelled=False, speech_id="sp-3")
        )
        snap = tracker.record_agent_speaking(101.25)
        self.assertIsNotNone(snap)
        self.assertEqual(snap["e2e_ms"], 1250)
        self.assertEqual(snap["llm_ttft_ms"], 510)
        self.assertEqual(snap["turn_count"], 1)

    def test_late_is_final_does_not_overwrite_vad_speech_end(self):
        class FakeSession:
            def __init__(self) -> None:
                self.handlers: dict[str, Any] = {}

            def on(self, event_name: str):
                def _decorator(fn):
                    self.handlers[event_name] = fn
                    return fn

                return _decorator

        session = FakeSession()
        tracker = voice_ui.TurnMetricsTracker("small")
        voice_ui.attach_session_handlers(session, "small", tracker, {"reservations": {}}, lambda _: None)

        session.handlers["user_state_changed"](
            SimpleNamespace(old_state="listening", new_state="speaking")
        )
        session.handlers["user_state_changed"](
            SimpleNamespace(old_state="speaking", new_state="listening")
        )
        vad_ts = tracker._pending_user_end_ts
        self.assertIsNotNone(vad_ts)

        session.handlers["user_input_transcribed"](
            SimpleNamespace(transcript="May nineteen", is_final=True, item_id=None)
        )
        self.assertEqual(tracker._pending_user_end_ts, vad_ts)

    def test_pipeline_e2e_replaces_provisional_wall_clock_without_double_counting(self):
        tracker = voice_ui.TurnMetricsTracker("small")
        tracker.record_user_speech_start()
        tracker.record_user_speech_end(100.0)
        provisional = tracker.record_agent_speaking(100.35)
        self.assertIsNotNone(provisional)
        self.assertEqual(provisional["e2e_ms"], 350)
        self.assertEqual(provisional["turn_count"], 1)

        tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.42, cancelled=False, speech_id="sp-next")
        )
        tracker.record_metrics(
            SimpleNamespace(type="tts_metrics", ttfb=0.165, cancelled=False, speech_id="sp-next")
        )
        final = tracker.record_metrics(
            SimpleNamespace(type="eou_metrics", end_of_utterance_delay=0.815, speech_id="sp-next")
        )
        self.assertIsNotNone(final)
        self.assertEqual(final["e2e_ms"], 1400)
        self.assertEqual(final["e2e_history"], [1400])
        self.assertEqual(final["turn_count"], 1)

    def test_wall_clock_fallback_never_reports_e2e_below_observed_ttft(self):
        tracker = voice_ui.TurnMetricsTracker("baseline")
        tracker.record_user_speech_start()
        tracker.record_user_speech_end(200.0)
        tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.90, cancelled=False, speech_id="sp-preempt")
        )
        snap = tracker.record_agent_speaking(200.40)
        self.assertIsNotNone(snap)
        self.assertGreaterEqual(snap["e2e_ms"], 900)

    def test_wall_clock_floor_updates_when_llm_metrics_arrive_after_agent_speaking(self):
        tracker = voice_ui.TurnMetricsTracker("small")
        tracker.record_user_speech_start()
        tracker.record_user_speech_end(100.0)
        provisional = tracker.record_agent_speaking(100.35)
        self.assertEqual(provisional["e2e_ms"], 350)

        after_llm = tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.62, cancelled=False, speech_id="sp-late")
        )
        self.assertIsNotNone(after_llm)
        self.assertEqual(after_llm["e2e_ms"], 620)
        self.assertEqual(after_llm["e2e_history"], [620])

    def test_discarded_preemptive_llm_metrics_with_cancelled_false_do_not_pollute_averages(self):
        tracker = voice_ui.TurnMetricsTracker("small")
        preempt_handle = SimpleNamespace(id="sp-preempt", scheduled=False, interrupted=False)
        tracker.register_speech_handle("sp-preempt", preempt_handle)

        # Speculative LLM finished streaming before cancellation, so cancelled=False.
        self.assertIsNone(
            tracker.record_metrics(
                SimpleNamespace(type="llm_metrics", ttft=1.45, duration=1.9, cancelled=False, speech_id="sp-preempt")
            )
        )
        preempt_handle.interrupted = True
        self.assertIsNone(
            tracker.record_metrics(
                SimpleNamespace(type="tts_metrics", ttfb=0.22, cancelled=False, speech_id="sp-preempt")
            )
        )
        self.assertEqual(tracker.llm_ttft_history, [])
        self.assertEqual(tracker.tts_ttfb_history, [])

        real_handle = SimpleNamespace(id="sp-real", scheduled=True, interrupted=False)
        tracker.register_speech_handle("sp-real", real_handle)
        tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.25, duration=0.5, cancelled=False, speech_id="sp-real")
        )
        tracker.record_metrics(
            SimpleNamespace(type="tts_metrics", ttfb=0.15, cancelled=False, speech_id="sp-real")
        )
        snap = tracker.record_metrics(
            SimpleNamespace(type="eou_metrics", end_of_utterance_delay=0.60, speech_id="sp-real")
        )
        self.assertEqual(snap["llm_ttft_history"], [250])
        self.assertEqual(snap["avg_llm_ttft_ms"], 250)
        self.assertEqual(tracker.tts_ttfb_history, [150])
        self.assertEqual(snap["tts_ttfb_ms"], 150)
        self.assertEqual(snap["e2e_ms"], 1000)
        self.assertEqual(snap["turn_count"], 1)

    def test_adopted_preemptive_generation_promotes_buffered_metrics_once(self):
        tracker = voice_ui.TurnMetricsTracker("small")
        preempt_handle = SimpleNamespace(id="sp-adopt", scheduled=False, interrupted=False)
        tracker.register_speech_handle("sp-adopt", preempt_handle)

        # Buffered while speculative.
        self.assertIsNone(
            tracker.record_metrics(
                SimpleNamespace(type="llm_metrics", ttft=0.24, duration=0.55, cancelled=False, speech_id="sp-adopt")
            )
        )
        self.assertEqual(tracker.llm_ttft_history, [])

        preempt_handle.scheduled = True
        tracker.record_metrics(
            SimpleNamespace(type="tts_metrics", ttfb=0.16, cancelled=False, speech_id="sp-adopt")
        )
        snap = tracker.record_metrics(
            SimpleNamespace(type="eou_metrics", end_of_utterance_delay=0.70, speech_id="sp-adopt")
        )
        self.assertEqual(snap["llm_ttft_history"], [240])
        self.assertEqual(tracker.tts_ttfb_history, [160])
        self.assertEqual(snap["tts_ttfb_ms"], 160)
        self.assertEqual(snap["e2e_ms"], 1100)
        self.assertEqual(snap["turn_count"], 1)

    def test_pipeline_tool_turn_without_livekit_e2e_includes_call1_duration_and_call2_ttft(self):
        tracker = voice_ui.TurnMetricsTracker("baseline")
        tracker.record_metrics(
            SimpleNamespace(type="eou_metrics", end_of_utterance_delay=0.60, speech_id="sp-tool")
        )
        tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.33, duration=0.84, cancelled=False, speech_id="sp-tool")
        )
        tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.25, duration=0.68, cancelled=False, speech_id="sp-tool")
        )
        snap = tracker.record_metrics(
            SimpleNamespace(type="tts_metrics", ttfb=0.16, cancelled=False, speech_id="sp-tool")
        )
        self.assertEqual(snap["llm_ttft_history"], [330])
        self.assertEqual(snap["e2e_ms"], 600 + 840 + 250 + 160)
        self.assertEqual(snap["turn_count"], 1)

    def test_greeting_filler_tool_turn_and_livekit_e2e_with_preemptive_overlap(self):
        class FakeSession:
            def __init__(self) -> None:
                self.handlers: dict[str, Any] = {}
                self.current_speech: Any = None
                self._early_assistant_metrics: dict[str, Any] | None = None

            def on(self, event_name: str):
                def _decorator(fn):
                    self.handlers[event_name] = fn
                    return fn

                return _decorator

        session = FakeSession()
        tracker = voice_ui.TurnMetricsTracker("small")
        events: list[dict[str, Any]] = []
        voice_ui.attach_session_handlers(session, "small", tracker, {"reservations": {}}, events.append)

        # 1. Greeting via session.say must be ignored for metrics and marked turn_reply=False.
        greet = SimpleNamespace(id="sp-greet", scheduled=True, interrupted=False)
        session.current_speech = greet
        session.handlers["speech_created"](SimpleNamespace(source="say", speech_handle=greet))
        session.handlers["agent_state_changed"](SimpleNamespace(new_state="speaking"))
        session.handlers["conversation_item_added"](
            SimpleNamespace(
                item=SimpleNamespace(
                    role="assistant",
                    text_content="Hello, thank you for calling Bistro Verbena!",
                    id="msg-greet",
                    interrupted=False,
                    metrics={"tts_node_ttfb": 0.105},
                )
            )
        )
        session.handlers["metrics_collected"](
            SimpleNamespace(metrics=SimpleNamespace(type="tts_metrics", ttfb=0.105, cancelled=False, speech_id="sp-greet"))
        )
        self.assertEqual(tracker.tts_ttfb_history, [])
        self.assertEqual(tracker.turn_count, 0)
        greet_ev = [e for e in events if e.get("type") == "transcript" and e.get("role") == "assistant"][-1]
        self.assertFalse(greet_ev["turn_reply"])

        # 2. User turn with tool call + spoken filler + LiveKit e2e_latency.
        session.handlers["user_state_changed"](SimpleNamespace(old_state="listening", new_state="speaking"))
        session.handlers["user_state_changed"](SimpleNamespace(old_state="speaking", new_state="listening"))
        turn_handle = SimpleNamespace(id="sp-turn1", scheduled=True, interrupted=False)
        session.handlers["speech_created"](SimpleNamespace(source="generate_reply", speech_handle=turn_handle))
        session.handlers["metrics_collected"](
            SimpleNamespace(metrics=SimpleNamespace(type="eou_metrics", end_of_utterance_delay=0.65, speech_id="sp-turn1"))
        )
        session.handlers["metrics_collected"](
            SimpleNamespace(metrics=SimpleNamespace(type="llm_metrics", ttft=0.33, duration=0.84, cancelled=False, speech_id="sp-turn1"))
        )

        # Tool filler via session.say must NOT record wall E2E or pollute tts_ttfb_history.
        filler = SimpleNamespace(id="sp-filler", scheduled=True, interrupted=False)
        session.current_speech = filler
        session.handlers["speech_created"](SimpleNamespace(source="say", speech_handle=filler))
        session.handlers["agent_state_changed"](SimpleNamespace(new_state="speaking"))
        session.handlers["metrics_collected"](
            SimpleNamespace(metrics=SimpleNamespace(type="tts_metrics", ttfb=0.18, cancelled=False, speech_id="sp-filler"))
        )
        self.assertEqual(tracker.turn_count, 0)
        self.assertEqual(tracker.tts_ttfb_history, [])

        # Real Call 2 answer starts speaking with LiveKit's exact early e2e_latency.
        session.current_speech = turn_handle
        session._early_assistant_metrics = {"e2e_latency": 1.42}
        session.handlers["agent_state_changed"](SimpleNamespace(new_state="speaking"))
        session.handlers["metrics_collected"](
            SimpleNamespace(metrics=SimpleNamespace(type="llm_metrics", ttft=0.25, duration=0.68, cancelled=False, speech_id="sp-turn1"))
        )
        session.handlers["metrics_collected"](
            SimpleNamespace(metrics=SimpleNamespace(type="tts_metrics", ttfb=0.16, cancelled=False, speech_id="sp-turn1"))
        )
        session.handlers["conversation_item_added"](
            SimpleNamespace(
                item=SimpleNamespace(
                    role="assistant",
                    text_content="Tuesday, May 19th at 7:00 PM is available.",
                    id="msg-turn1",
                    interrupted=False,
                    metrics={"e2e_latency": 1.42, "llm_node_ttft": 0.25, "tts_node_ttfb": 0.16},
                )
            )
        )

        snap = tracker.snapshot()
        self.assertEqual(snap["turn_count"], 1)
        self.assertEqual(snap["llm_ttft_history"], [330])
        self.assertEqual(tracker.tts_ttfb_history, [160])
        self.assertEqual(snap["tts_ttfb_ms"], 160)
        self.assertEqual(snap["e2e_history"], [1420])
        reply_ev = [e for e in events if e.get("type") == "transcript" and e.get("item_id") == "msg-turn1"][-1]
        self.assertTrue(reply_ev["turn_reply"])
        self.assertEqual(reply_ev["llm_ttft_ms"], 330)
        self.assertEqual(reply_ev["e2e_ms"], 1420)

    def test_livekit_early_e2e_on_preemptive_turn_is_not_overwritten_by_eou_sum(self):
        tracker = voice_ui.TurnMetricsTracker("small")
        handle = SimpleNamespace(id="sp-pre", scheduled=True, interrupted=False)
        tracker.register_speech_handle("sp-pre", handle)
        snap1 = tracker.record_agent_speaking(livekit_e2e_ms=760, speech_id="sp-pre")
        self.assertEqual(snap1["e2e_ms"], 760)
        tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.25, duration=0.50, cancelled=False, speech_id="sp-pre")
        )
        tracker.record_metrics(
            SimpleNamespace(type="tts_metrics", ttfb=0.18, cancelled=False, speech_id="sp-pre")
        )
        snap2 = tracker.record_metrics(
            SimpleNamespace(type="eou_metrics", end_of_utterance_delay=0.65, speech_id="sp-pre")
        )
        self.assertEqual(snap2["e2e_ms"], 760)
        self.assertEqual(snap2["e2e_history"], [760])
        self.assertEqual(snap2["turn_count"], 1)

    def test_stt_eou_llm_tts_split_and_llm_call_events(self):
        tracker = voice_ui.TurnMetricsTracker("baseline")
        tracker.record_metrics(
            SimpleNamespace(
                type="llm_metrics",
                label="verbena-v6-luna",
                ttft=1.78,
                duration=1.84,
                prompt_tokens=620,
                prompt_cached_tokens=512,
                completion_tokens=48,
                reasoning_tokens=37,
                tokens_per_second=26.1,
                cancelled=False,
                speech_id="sp-t1",
            )
        )
        tracker.record_metrics(
            SimpleNamespace(
                type="llm_metrics",
                label="verbena-v6-luna",
                ttft=1.77,
                duration=1.83,
                prompt_tokens=710,
                prompt_cached_tokens=600,
                completion_tokens=32,
                reasoning_tokens=38,
                tokens_per_second=17.5,
                cancelled=False,
                speech_id="sp-t1",
            )
        )
        tracker.record_metrics(
            SimpleNamespace(type="tts_metrics", ttfb=0.11, cancelled=False, speech_id="sp-t1")
        )
        snap = tracker.record_metrics(
            SimpleNamespace(
                type="eou_metrics",
                end_of_utterance_delay=0.64,
                transcription_delay=0.29,
                speech_id="sp-t1",
            )
        )
        self.assertEqual(snap["eou_ms"], 640)
        self.assertEqual(snap["stt_ms"], 290)
        self.assertEqual(snap["llm_ttft_ms"], 1780)
        self.assertEqual(snap["llm_duration_ms"], 3670)
        self.assertEqual(snap["tts_ttfb_ms"], 110)
        self.assertEqual(
            snap["turn_breakdown"],
            {
                "stt_ms": 290,
                "eou_ms": 640,
                "llm_ttft_ms": 1780,
                "llm_duration_ms": 3670,
                "tts_ttfb_ms": 110,
                "e2e_ms": 4360,
            },
        )
        events = tracker.pop_llm_call_events()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["call_index"], 1)
        self.assertEqual(events[0]["reasoning_tokens"], 37)
        self.assertEqual(events[0]["prompt_cached_tokens"], 512)
        self.assertEqual(events[0]["tokens_per_second"], 26.1)
        self.assertEqual(events[1]["call_index"], 2)
        self.assertEqual(tracker.pop_llm_call_events(), [])

    def test_preemptive_llm_call_events_buffered_and_dropped_or_promoted(self):
        tracker = voice_ui.TurnMetricsTracker("small")
        discarded = SimpleNamespace(id="sp-drop", scheduled=False, interrupted=False)
        tracker.register_speech_handle("sp-drop", discarded)
        tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.25, duration=0.45, cancelled=False, speech_id="sp-drop")
        )
        self.assertEqual(tracker.pop_llm_call_events(), [])
        discarded.interrupted = True
        self.assertIsNone(
            tracker.record_metrics(
                SimpleNamespace(type="tts_metrics", ttfb=0.14, cancelled=False, speech_id="sp-drop")
            )
        )
        self.assertEqual(tracker.pop_llm_call_events(), [])

        adopted = SimpleNamespace(id="sp-keep", scheduled=False, interrupted=False)
        tracker.register_speech_handle("sp-keep", adopted)
        tracker.record_metrics(
            SimpleNamespace(type="llm_metrics", ttft=0.24, duration=0.41, cancelled=False, speech_id="sp-keep")
        )
        self.assertEqual(tracker.pop_llm_call_events(), [])
        adopted.scheduled = True
        tracker.record_metrics(
            SimpleNamespace(
                type="eou_metrics",
                end_of_utterance_delay=0.61,
                transcription_delay=0.18,
                speech_id="sp-keep",
            )
        )
        events = tracker.pop_llm_call_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["ttft_ms"], 240)
        self.assertEqual(events[0]["duration_ms"], 410)

    def test_attach_session_handlers_publishes_llm_calls_tool_error_and_breakdown(self):
        class FakeSession:
            def __init__(self) -> None:
                self.handlers: dict[str, Any] = {}
                self.current_speech = None
                self._early_assistant_metrics = None

            def on(self, event_name: str):
                def _decorator(fn):
                    self.handlers[event_name] = fn
                    return fn

                return _decorator

        session = FakeSession()
        tracker = voice_ui.TurnMetricsTracker("small")
        events: list[dict[str, Any]] = []
        voice_ui.attach_session_handlers(session, "small", tracker, {"reservations": {}}, events.append)

        handle = SimpleNamespace(id="sp-1", scheduled=True, interrupted=False)
        session.current_speech = handle
        session.handlers["speech_created"](SimpleNamespace(source="generate_reply", speech_handle=handle))
        session.handlers["metrics_collected"](
            SimpleNamespace(
                metrics=SimpleNamespace(
                    type="llm_metrics",
                    ttft=0.28,
                    duration=0.62,
                    completion_tokens=22,
                    reasoning_tokens=0,
                    tokens_per_second=35.5,
                    cancelled=False,
                    speech_id="sp-1",
                )
            )
        )
        session.handlers["function_tools_executed"](
            SimpleNamespace(
                function_calls=[
                    SimpleNamespace(name="check_availability", call_id="c1", arguments='{"date":"2026-05-18"}')
                ],
                function_call_outputs=[
                    SimpleNamespace(output='{"error":"closed Monday"}', is_error=True)
                ],
            )
        )
        session.handlers["metrics_collected"](
            SimpleNamespace(
                metrics=SimpleNamespace(type="tts_metrics", ttfb=0.17, cancelled=False, speech_id="sp-1")
            )
        )
        session.handlers["metrics_collected"](
            SimpleNamespace(
                metrics=SimpleNamespace(
                    type="eou_metrics",
                    end_of_utterance_delay=0.60,
                    transcription_delay=0.21,
                    speech_id="sp-1",
                )
            )
        )
        session.handlers["conversation_item_added"](
            SimpleNamespace(
                item=SimpleNamespace(
                    role="assistant",
                    text_content="We're closed on Mondays.",
                    id="a-1",
                    interrupted=False,
                    metrics={"e2e_latency": 0.99, "llm_node_ttft": 0.28},
                )
            )
        )

        llm_ev = [e for e in events if e.get("type") == "llm_call"]
        self.assertEqual(len(llm_ev), 1)
        self.assertEqual(llm_ev[0]["duration_ms"], 620)
        tool_ev = [e for e in events if e.get("type") == "tool"][0]
        self.assertTrue(tool_ev["calls"][0]["is_error"])
        self.assertEqual(tool_ev["calls"][0]["call_id"], "c1")
        reply_ev = [e for e in events if e.get("type") == "transcript" and e.get("role") == "assistant"][0]
        self.assertEqual(reply_ev["eou_ms"], 600)
        self.assertEqual(reply_ev["stt_ms"], 210)
        self.assertEqual(reply_ev["llm_duration_ms"], 620)
        self.assertEqual(reply_ev["tts_ttfb_ms"], 170)
        self.assertEqual(reply_ev["e2e_ms"], 990)


class VoiceLaneConfigTests(unittest.TestCase):
    def test_resolves_three_lanes_and_redacts_secrets_in_public_status(self):
        env = {
            "RECEPTIONIST_BASE_URL": "https://inference.distillabs.ai/v1",
            "RECEPTIONIST_API_KEY": "secret-distil-key",
            "RECEPTIONIST_BASE_MODEL": "verbena-base-live",
            "RECEPTIONIST_BASE_LABEL": "Qwen3.5 4B Base",
            "RECEPTIONIST_BASELINE_MODEL": "verbena-v6-luna",
            "RECEPTIONIST_BASELINE_LABEL": "GPT-6 Luna",
            "RECEPTIONIST_SMALL_MODEL": "voice-qwen4b-rl",
            "RECEPTIONIST_SMALL_LABEL": "Trained Qwen3.5-4B",
            "LIVEKIT_URL": "wss://example.livekit.cloud",
            "LIVEKIT_API_KEY": "lk_api_key_public",
            "LIVEKIT_API_SECRET": "lk_super_secret_value_should_never_leak",
            "GRADIUM_API_KEY": "gd_secret_value_should_never_leak",
        }
        lanes = voice_ui.resolve_voice_lanes(env)
        self.assertEqual(tuple(lanes.keys()), ("base", "baseline", "small"))
        self.assertEqual(lanes["base"]["role"], "student")
        self.assertEqual(lanes["baseline"]["role"], "teacher")
        self.assertEqual(lanes["small"]["role"], "student")

        status = voice_ui.public_lane_status(lanes, env, worker_running=True)
        encoded = json.dumps(status)
        self.assertTrue(status["voice_ready"])
        self.assertTrue(status["worker_running"])
        self.assertNotIn("secret-distil-key", encoded)
        self.assertNotIn("lk_super_secret_value_should_never_leak", encoded)
        self.assertNotIn("gd_secret_value_should_never_leak", encoded)
        self.assertEqual([item["model"] for item in status["lanes"]], [
            "verbena-base-live",
            "verbena-v6-luna",
            "voice-qwen4b-rl",
        ])

    def test_worker_entrypoint_is_picklable_for_macos_spawn(self):
        restored = pickle.loads(pickle.dumps(voice_ui.voice_entrypoint))
        self.assertIs(restored, voice_ui.voice_entrypoint)

    def test_single_model_fallback_maps_to_small_lane(self):
        env = {
            "RECEPTIONIST_BASE_URL": "http://127.0.0.1:11434/v1",
            "RECEPTIONIST_MODEL": "qwen3.5:4b",
        }
        lanes = voice_ui.resolve_voice_lanes(env)
        self.assertEqual(tuple(lanes.keys()), ("small",))
        self.assertEqual(lanes["small"]["api_key"], "local")
        self.assertEqual(lanes["small"]["model"], "qwen3.5:4b")


class VoiceSessionHttpTests(unittest.TestCase):
    def _start_server(self, env: dict[str, str], *, worker_running: bool = True):
        lanes = voice_ui.resolve_voice_lanes(env)
        server = voice_ui.ThreadingHTTPServer(
            ("127.0.0.1", 0),
            voice_ui.create_http_handler(lanes, env, worker_running=worker_running),
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread

    def test_serves_single_page_status_and_mints_lane_token(self):
        env = {
            "RECEPTIONIST_BASE_URL": "https://inference.distillabs.ai/v1",
            "RECEPTIONIST_API_KEY": "secret-distil-key",
            "RECEPTIONIST_BASELINE_MODEL": "verbena-v6-luna",
            "RECEPTIONIST_SMALL_MODEL": "voice-qwen4b-rl",
            "LIVEKIT_URL": "wss://example.livekit.cloud",
            "LIVEKIT_API_KEY": "lk_dev_key",
            "LIVEKIT_API_SECRET": "test-livekit-secret-with-at-least-32-bytes",
            "GRADIUM_API_KEY": "gd_test_key",
        }
        server, thread = self._start_server(env)
        base_url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(f"{base_url}/") as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("3-Way Live Voice Compare", html)
            self.assertEqual(html.count("LLM TTFT (p95)"), 3)
            self.assertEqual(html.count("E2E Latency (p95)"), 3)
            self.assertEqual(html.count("STT / EOU (p95)"), 3)
            self.assertEqual(html.count("TTS TTFB (p95)"), 3)
            self.assertIn("appendLlmCall", html)
            self.assertIn("Start voice call", html)
            self.assertIn("Reservation book", html)
            self.assertIn("msg.turn_reply !== false", html)
            self.assertIn("lane.turnMetrics", html)

            with urlopen(f"{base_url}/api/status") as resp:
                status = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(status["voice_ready"])
            self.assertEqual(len(status["lanes"]), 3)
            self.assertFalse(status["lanes"][0]["configured"])
            self.assertTrue(status["lanes"][1]["configured"])
            self.assertTrue(status["lanes"][2]["configured"])

            req = Request(
                f"{base_url}/api/session",
                data=json.dumps({"lane": "small"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req) as resp:
                session = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(session["url"], "wss://example.livekit.cloud")
            self.assertEqual(session["lane"], "small")
            self.assertEqual(session["model"], "voice-qwen4b-rl")
            self.assertTrue(session["room"].startswith("bistro-voice-small-"))
            self.assertTrue(session["token"])

            # Verify dispatch metadata encoded in JWT claims
            from livekit import api as lk_api

            grants = lk_api.TokenVerifier(
                env["LIVEKIT_API_KEY"], env["LIVEKIT_API_SECRET"]
            ).verify(session["token"])
            self.assertEqual(grants.room_config.agents[0].agent_name, voice_ui.AGENT_NAME)
            self.assertEqual(
                json.loads(grants.room_config.agents[0].metadata),
                {"lane": "small"},
            )

            # Reject foreign origin and unconfigured lane
            foreign_req = Request(
                f"{base_url}/api/session",
                data=json.dumps({"lane": "small"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as err:
                urlopen(foreign_req)
            self.assertEqual(err.exception.code, 403)

            bad_lane_req = Request(
                f"{base_url}/api/session",
                data=json.dumps({"lane": "base"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as err:
                urlopen(bad_lane_req)
            self.assertEqual(err.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_serves_blind_ab_voice_ui_without_metrics_or_tools(self):
        env = {
            "RECEPTIONIST_BASE_URL": "https://inference.distillabs.ai/v1",
            "RECEPTIONIST_API_KEY": "secret-distil-key",
            "RECEPTIONIST_BASELINE_MODEL": "verbena-v6-luna",
            "RECEPTIONIST_SMALL_MODEL": "voice-qwen4b-rl",
            "LIVEKIT_URL": "wss://example.livekit.cloud",
            "LIVEKIT_API_KEY": "lk_dev_key",
            "LIVEKIT_API_SECRET": "test-livekit-secret-with-at-least-32-bytes",
            "GRADIUM_API_KEY": "gd_test_key",
        }
        server, thread = self._start_server(env)
        base_url = f"http://127.0.0.1:{server.server_port}"
        try:
            for path in ("/blind", "/blind?order=4b-first"):
                with urlopen(f"{base_url}{path}") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("text/html", resp.headers.get("Content-Type", ""))
                    html = resp.read().decode("utf-8")
                self.assertIn("Model A", html)
                self.assertIn("Model B", html)
                self.assertIn("Reveal", html)
                self.assertNotIn("tool-card", html)
                self.assertNotIn("Reservation book", html)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
