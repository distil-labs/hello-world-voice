"""Single-page 3-way live voice comparison server and LiveKit worker.

Lets users talk directly over browser WebRTC (Gradium EU STT/TTS +
ai-coustics QUAIL_VF_S + LiveKit) to Base, Luna, and Trained Qwen3.5-4B
from one page, streaming live transcripts, tool calls, reservation state,
LLM TTFT, TTS TTFB, and E2E turn latency per model lane.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
from typing import Any

import livekit_agent as lk_harness
import web_app

ROOT = Path(__file__).resolve().parent
AGENT_NAME = "bistro-voice-compare"
DATA_TOPIC = "voice_ui"
LANE_ORDER: tuple[str, ...] = ("base", "baseline", "small")
DEFAULT_LANE_LABELS: dict[str, str] = {
    "base": "Qwen3.5-4B Base",
    "baseline": "GPT-6 Luna",
    "small": "Qwen3.5-4B Voice SFT+RL",
}
DEFAULT_LANE_ROLES: dict[str, str] = {
    "base": "student",
    "baseline": "teacher",
    "small": "student",
}
REQUIRED_VOICE_ENV: tuple[str, ...] = (
    "LIVEKIT_URL",
    "LIVEKIT_API_KEY",
    "LIVEKIT_API_SECRET",
    "GRADIUM_API_KEY",
)


def _metric_val(metric: Any, attr: str, default: Any = None) -> Any:
    """Read an attribute or mapping key from a LiveKit metric object."""
    if isinstance(metric, Mapping):
        return metric.get(attr, default)
    return getattr(metric, attr, default)


def _metric_type(metric: Any) -> str:
    """Return normalized LiveKit metric type string."""
    raw = _metric_val(metric, "type")
    if isinstance(raw, str) and raw:
        return raw
    return type(metric).__name__.lower()


def _to_ms(seconds: Any) -> int | None:
    """Convert non-negative seconds to rounded milliseconds."""
    if seconds is None or isinstance(seconds, bool):
        return None
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        return None
    if val < 0:
        return None
    return round(val * 1000)


def _percentile_ms(values: list[int], q: float = 0.95) -> int | None:
    """Return the nearest-rank percentile of integer millisecond samples."""
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


class TurnMetricsTracker:
    """Aggregate LLM TTFT, TTS TTFB, and E2E turn latency per voice lane."""

    def __init__(self, lane: str) -> None:
        self.lane = lane
        self._turns: dict[str, dict[str, Any]] = {}
        self._ignored_speech_ids: set[str] = set()
        self._speech_handles: dict[str, Any] = {}
        self._committed_speech_ids: set[str] = set()
        self._last_speech_id: str | None = None
        self._pending_user_end_ts: float | None = None
        self._pending_wall_index: int | None = None
        self._current_turn_started = False
        self._ready_llm_calls: list[dict[str, Any]] = []
        self.latest_stt_ms: int | None = None
        self.latest_eou_ms: int | None = None
        self.latest_llm_ttft_ms: int | None = None
        self.latest_llm_duration_ms: int | None = None
        self.latest_tts_ttfb_ms: int | None = None
        self.latest_e2e_ms: int | None = None
        self.stt_history: list[int] = []
        self.eou_history: list[int] = []
        self.llm_ttft_history: list[int] = []
        self.llm_duration_history: list[int] = []
        self.tts_ttfb_history: list[int] = []
        self.e2e_history: list[int] = []
        self.turn_count = 0

    def pop_llm_call_events(self) -> list[dict[str, Any]]:
        """Drain committed per-call LLM telemetry payloads ready to publish."""
        events = list(self._ready_llm_calls)
        self._ready_llm_calls.clear()
        return events

    def ignore_speech(self, speech_id: str | None) -> None:
        """Mark non-turn speech (greeting or tool filler from session.say) as ignored."""
        if not speech_id:
            return
        self._ignored_speech_ids.add(speech_id)
        self._turns.pop(speech_id, None)
        self._speech_handles.pop(speech_id, None)
        self._committed_speech_ids.discard(speech_id)

    def register_speech_handle(self, speech_id: str | None, handle: Any) -> None:
        """Track a generate_reply SpeechHandle so unscheduled preemptives stay buffered."""
        if not speech_id or handle is None:
            return
        self._speech_handles[speech_id] = handle
        if getattr(handle, "scheduled", False):
            self._committed_speech_ids.add(speech_id)

    def is_ignored_speech(self, speech_id: str | None) -> bool:
        """Return True when speech_id belongs to a greeting or tool-filler utterance."""
        return bool(speech_id and speech_id in self._ignored_speech_ids)

    def _is_discarded_preemptive(self, speech_id: str | None) -> bool:
        if not speech_id or speech_id in self._committed_speech_ids:
            return False
        handle = self._speech_handles.get(speech_id)
        if handle is None:
            return False
        return bool(
            getattr(handle, "interrupted", False) and not getattr(handle, "scheduled", False)
        )

    def _is_committed_speech(self, speech_id: str | None) -> bool:
        if not speech_id or speech_id in self._committed_speech_ids:
            return True
        handle = self._speech_handles.get(speech_id)
        if handle is None:
            return True
        if getattr(handle, "scheduled", False):
            self._committed_speech_ids.add(speech_id)
            return True
        return False

    def _turn_slot(self, speech_id: str | None, *, update_last: bool = True) -> dict[str, Any]:
        key = speech_id or self._last_speech_id or "__latest__"
        if update_last:
            self._last_speech_id = key
        is_new = key not in self._turns
        slot = self._turns.setdefault(
            key,
            {
                "e2e_source": None,
                "e2e_history_index": None,
                "ttft_history_index": None,
                "llm_dur_history_index": None,
                "ttfb_history_index": None,
                "eou_history_index": None,
                "stt_history_index": None,
                "llm_ttft_calls": [],
                "llm_duration_calls": [],
                "llm_call_events": [],
            },
        )
        if is_new and update_last:
            self._current_turn_started = False
            if self._pending_wall_index is not None:
                slot["e2e_source"] = "wall"
                slot["e2e_history_index"] = self._pending_wall_index
                self._pending_wall_index = None
        return slot

    def _sync_llm_duration(self, slot: dict[str, Any]) -> None:
        total_dur = slot.get("llm_duration_ms")
        if total_dur is None:
            return
        self.latest_llm_duration_ms = total_dur
        idx = slot.get("llm_dur_history_index")
        if idx is not None and 0 <= idx < len(self.llm_duration_history):
            self.llm_duration_history[idx] = total_dur
        else:
            self.llm_duration_history.append(total_dur)
            slot["llm_dur_history_index"] = len(self.llm_duration_history) - 1

    def _flush_slot_llm_calls(self, slot: dict[str, Any]) -> None:
        for entry in slot.get("llm_call_events") or ():
            if not entry["emitted"]:
                entry["emitted"] = True
                self._ready_llm_calls.append(entry["payload"])

    def _build_llm_call_payload(
        self,
        speech_id: str | None,
        call_index: int,
        metric: Any,
        ttft_ms: int,
        dur_ms: int,
    ) -> dict[str, Any]:
        tps_raw = _metric_val(metric, "tokens_per_second", None)
        tps = None
        if tps_raw is not None and not isinstance(tps_raw, bool):
            try:
                tps = round(float(tps_raw), 1)
            except (TypeError, ValueError):
                tps = None
        return {
            "type": "llm_call",
            "lane": self.lane,
            "speech_id": speech_id,
            "call_index": call_index,
            "label": str(_metric_val(metric, "label", "") or ""),
            "ttft_ms": ttft_ms,
            "duration_ms": dur_ms,
            "prompt_tokens": int(_metric_val(metric, "prompt_tokens", 0) or 0),
            "prompt_cached_tokens": int(_metric_val(metric, "prompt_cached_tokens", 0) or 0),
            "completion_tokens": int(_metric_val(metric, "completion_tokens", 0) or 0),
            "reasoning_tokens": int(_metric_val(metric, "reasoning_tokens", 0) or 0),
            "tokens_per_second": tps,
        }

    def _commit_slot(self, speech_id: str | None) -> bool:
        """Promote buffered LLM/TTS metrics once a speculative handle is adopted."""
        if not speech_id:
            return False
        self._committed_speech_ids.add(speech_id)
        slot = self._turns.get(speech_id)
        if slot is None:
            return False
        self._last_speech_id = speech_id
        self._current_turn_started = False
        if self._pending_wall_index is not None and slot.get("e2e_history_index") is None:
            slot["e2e_source"] = "wall"
            slot["e2e_history_index"] = self._pending_wall_index
            self._pending_wall_index = None
        promoted = False
        if slot.get("llm_ttft_ms") is not None and slot.get("ttft_history_index") is None:
            ttft_ms = slot["llm_ttft_ms"]
            self.latest_llm_ttft_ms = ttft_ms
            self.llm_ttft_history.append(ttft_ms)
            slot["ttft_history_index"] = len(self.llm_ttft_history) - 1
            promoted = True
        if slot.get("llm_duration_ms") is not None:
            if slot.get("llm_dur_history_index") is None:
                promoted = True
            self._sync_llm_duration(slot)
        if slot.get("llm_call_events"):
            self._flush_slot_llm_calls(slot)
        if slot.get("tts_ttfb_ms") is not None and slot.get("ttfb_history_index") is None:
            ttfb_ms = slot["tts_ttfb_ms"]
            self.latest_tts_ttfb_ms = ttfb_ms
            self.tts_ttfb_history.append(ttfb_ms)
            slot["ttfb_history_index"] = len(self.tts_ttfb_history) - 1
            promoted = True
        return promoted

    def _enforce_wall_floor(self, slot: dict[str, Any]) -> None:
        if slot.get("e2e_source") != "wall":
            return
        wall_idx = slot.get("e2e_history_index")
        if wall_idx is None or not (0 <= wall_idx < len(self.e2e_history)):
            return
        observed_floor = (slot.get("llm_ttft_ms") or 0) + (slot.get("tts_ttfb_ms") or 0)
        if observed_floor > self.e2e_history[wall_idx]:
            self.e2e_history[wall_idx] = observed_floor
            if wall_idx == len(self.e2e_history) - 1:
                self.latest_e2e_ms = observed_floor

    def _finalize_pipeline_e2e(self, slot: dict[str, Any]) -> bool:
        if slot.get("e2e_source") == "livekit":
            return False
        eou = slot.get("eou_delay_ms")
        ttft_calls: list[int] = slot.get("llm_ttft_calls") or []
        dur_calls: list[int] = slot.get("llm_duration_calls") or []
        ttft = slot.get("llm_ttft_ms")
        ttfb = slot.get("tts_ttfb_ms")
        if eou is not None and ttft is not None and ttfb is not None:
            if len(ttft_calls) > 1 and len(dur_calls) == len(ttft_calls):
                llm_total = sum(dur_calls[:-1]) + ttft_calls[-1]
            else:
                llm_total = ttft
            e2e = eou + llm_total + ttfb
            wall_idx = slot.get("e2e_history_index")
            if wall_idx is None:
                wall_idx = self._pending_wall_index
            if wall_idx is not None and 0 <= wall_idx < len(self.e2e_history):
                changed = self.e2e_history[wall_idx] != e2e or slot.get("e2e_source") != "pipeline"
                self.e2e_history[wall_idx] = e2e
                if wall_idx == len(self.e2e_history) - 1:
                    self.latest_e2e_ms = e2e
            else:
                self._record_e2e(e2e)
                wall_idx = len(self.e2e_history) - 1
                changed = True
            slot["e2e_source"] = "pipeline"
            slot["e2e_history_index"] = wall_idx
            self._pending_wall_index = None
            self._pending_user_end_ts = None
            self._current_turn_started = False
            return changed
        return False

    def _record_e2e(self, e2e_ms: int) -> None:
        self.latest_e2e_ms = e2e_ms
        self.e2e_history.append(e2e_ms)
        self.turn_count += 1

    def record_user_speech_start(self) -> None:
        """Reset per-turn pending timers when a caller begins a new utterance."""
        self._pending_user_end_ts = None
        self._pending_wall_index = None
        self._current_turn_started = True

    def record_user_speech_end(
        self, ts: float | None = None, *, preserve_existing: bool = False
    ) -> None:
        """Mark the timestamp when the caller finished speaking."""
        if preserve_existing and self._pending_user_end_ts is not None:
            return
        self._pending_user_end_ts = time.monotonic() if ts is None else ts

    def record_livekit_e2e(
        self, e2e_ms: int | None, *, speech_id: str | None = None
    ) -> dict[str, Any] | None:
        """Record authoritative wall-clock TTFA measured by LiveKit for a committed turn."""
        if e2e_ms is None or e2e_ms < 0:
            return None
        key = speech_id or self._last_speech_id
        slot = self._turns.get(key) if key else None
        if slot is None and self._pending_wall_index is None and not self._current_turn_started:
            slot = self._turn_slot(key)
        idx = slot.get("e2e_history_index") if slot is not None else self._pending_wall_index
        if idx is not None and 0 <= idx < len(self.e2e_history):
            changed = (
                self.e2e_history[idx] != e2e_ms
                or (slot is not None and slot.get("e2e_source") != "livekit")
            )
            self.e2e_history[idx] = e2e_ms
            if idx == len(self.e2e_history) - 1:
                self.latest_e2e_ms = e2e_ms
        else:
            self._record_e2e(e2e_ms)
            idx = len(self.e2e_history) - 1
            changed = True
        if slot is not None:
            slot["e2e_source"] = "livekit"
            slot["e2e_history_index"] = idx
        self._pending_wall_index = None
        self._pending_user_end_ts = None
        self._current_turn_started = False
        return self.snapshot() if changed else None

    def record_agent_speaking(
        self,
        ts: float | None = None,
        *,
        livekit_e2e_ms: int | None = None,
        speech_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Record turn E2E latency when the agent starts speaking a reply."""
        if self.is_ignored_speech(speech_id):
            return None
        if livekit_e2e_ms is not None and livekit_e2e_ms >= 0:
            if speech_id:
                self._committed_speech_ids.add(speech_id)
                self._turn_slot(speech_id)
            return self.record_livekit_e2e(livekit_e2e_ms, speech_id=speech_id)
        if self._pending_user_end_ts is None:
            return None
        now = time.monotonic() if ts is None else ts
        e2e_ms = max(0, round((now - self._pending_user_end_ts) * 1000))
        self._pending_user_end_ts = None
        active_key = speech_id or (
            None
            if self._current_turn_started or not self._last_speech_id
            else self._last_speech_id
        )
        active_slot = self._turns.get(active_key) if active_key else None
        if active_slot is not None:
            if active_slot.get("e2e_source") is not None:
                return None
            observed_floor = (active_slot.get("llm_ttft_ms") or 0) + (
                active_slot.get("tts_ttfb_ms") or 0
            )
            e2e_ms = max(e2e_ms, observed_floor)
        self._record_e2e(e2e_ms)
        wall_idx = len(self.e2e_history) - 1
        self._pending_wall_index = wall_idx
        if active_slot is not None:
            active_slot["e2e_source"] = "wall"
            active_slot["e2e_history_index"] = wall_idx
            self._pending_wall_index = None
        return self.snapshot()

    def record_metrics(self, metric: Any) -> dict[str, Any] | None:
        """Ingest one LiveKit metrics_collected item and return updated snapshot."""
        if _metric_val(metric, "cancelled", False):
            speech_id = _metric_val(metric, "speech_id")
            if self._is_discarded_preemptive(speech_id):
                self._turns.pop(speech_id, None)
            return None
        mtype = _metric_type(metric)
        speech_id = _metric_val(metric, "speech_id")
        if self.is_ignored_speech(speech_id):
            return None
        if self._is_discarded_preemptive(speech_id):
            self._turns.pop(speech_id, None)
            return None

        committed = self._is_committed_speech(speech_id)
        updated = False

        if mtype == "llm_metrics" or mtype == "llmmetrics":
            ttft_ms = _to_ms(_metric_val(metric, "ttft"))
            if ttft_ms is not None:
                dur_ms = _to_ms(_metric_val(metric, "duration"))
                eff_dur_ms = dur_ms if dur_ms is not None else ttft_ms
                slot = self._turn_slot(speech_id, update_last=committed)
                slot["llm_ttft_calls"].append(ttft_ms)
                slot["llm_duration_calls"].append(eff_dur_ms)
                slot["llm_duration_ms"] = sum(slot["llm_duration_calls"])
                slot.setdefault("llm_ttft_ms", ttft_ms)
                call_idx = len(slot["llm_ttft_calls"])
                call_payload = self._build_llm_call_payload(
                    speech_id, call_idx, metric, ttft_ms, eff_dur_ms
                )
                slot["llm_call_events"].append({"payload": call_payload, "emitted": False})
                if committed:
                    if slot.get("ttft_history_index") is None:
                        self.latest_llm_ttft_ms = ttft_ms
                        self.llm_ttft_history.append(ttft_ms)
                        slot["ttft_history_index"] = len(self.llm_ttft_history) - 1
                    self._sync_llm_duration(slot)
                    self._flush_slot_llm_calls(slot)
                    self._enforce_wall_floor(slot)
                    self._finalize_pipeline_e2e(slot)
                    updated = True
        elif mtype == "stt_metrics" or mtype == "sttmetrics":
            if not bool(_metric_val(metric, "streamed", False)):
                stt_dur_ms = _to_ms(_metric_val(metric, "duration"))
                if stt_dur_ms is not None and stt_dur_ms > 0:
                    self.latest_stt_ms = stt_dur_ms
                    self.stt_history.append(stt_dur_ms)
                    updated = True
        elif mtype == "tts_metrics" or mtype == "ttsmetrics":
            ttfb_ms = _to_ms(_metric_val(metric, "ttfb"))
            if ttfb_ms is not None:
                slot = self._turn_slot(speech_id, update_last=committed)
                slot.setdefault("tts_ttfb_ms", ttfb_ms)
                if committed:
                    if slot.get("ttfb_history_index") is None:
                        self.latest_tts_ttfb_ms = ttfb_ms
                        self.tts_ttfb_history.append(ttfb_ms)
                        slot["ttfb_history_index"] = len(self.tts_ttfb_history) - 1
                    self._enforce_wall_floor(slot)
                    self._finalize_pipeline_e2e(slot)
                    updated = True
        elif mtype == "eou_metrics" or mtype == "eoumetrics":
            eou_ms = _to_ms(_metric_val(metric, "end_of_utterance_delay"))
            stt_ms = _to_ms(_metric_val(metric, "transcription_delay"))
            if eou_ms is not None:
                if speech_id:
                    self._committed_speech_ids.add(speech_id)
                slot = self._turn_slot(speech_id, update_last=True)
                self._commit_slot(speech_id)
                slot["eou_delay_ms"] = eou_ms
                self.latest_eou_ms = eou_ms
                eou_idx = slot.get("eou_history_index")
                if eou_idx is not None and 0 <= eou_idx < len(self.eou_history):
                    self.eou_history[eou_idx] = eou_ms
                else:
                    self.eou_history.append(eou_ms)
                    slot["eou_history_index"] = len(self.eou_history) - 1
                if stt_ms is not None:
                    slot["stt_delay_ms"] = stt_ms
                    self.latest_stt_ms = stt_ms
                    stt_idx = slot.get("stt_history_index")
                    if stt_idx is not None and 0 <= stt_idx < len(self.stt_history):
                        self.stt_history[stt_idx] = stt_ms
                    else:
                        self.stt_history.append(stt_ms)
                        slot["stt_history_index"] = len(self.stt_history) - 1
                self._finalize_pipeline_e2e(slot)
                updated = True

        return self.snapshot() if updated else None

    def latest_turn_breakdown(self) -> dict[str, int | None]:
        """Return per-stage ms breakdown for the latest committed turn."""
        slot = self._turns.get(self._last_speech_id) if self._last_speech_id else None
        return {
            "stt_ms": slot.get("stt_delay_ms") if slot else self.latest_stt_ms,
            "eou_ms": slot.get("eou_delay_ms") if slot else self.latest_eou_ms,
            "llm_ttft_ms": slot.get("llm_ttft_ms") if slot else self.latest_llm_ttft_ms,
            "llm_duration_ms": (
                slot.get("llm_duration_ms") if slot else self.latest_llm_duration_ms
            ),
            "tts_ttfb_ms": slot.get("tts_ttfb_ms") if slot else self.latest_tts_ttfb_ms,
            "e2e_ms": self.latest_e2e_ms,
        }

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable latency summary for the browser UI."""
        avg_stt = (
            round(sum(self.stt_history) / len(self.stt_history))
            if self.stt_history
            else None
        )
        avg_eou = (
            round(sum(self.eou_history) / len(self.eou_history))
            if self.eou_history
            else None
        )
        avg_ttft = (
            round(sum(self.llm_ttft_history) / len(self.llm_ttft_history))
            if self.llm_ttft_history
            else None
        )
        avg_llm_dur = (
            round(sum(self.llm_duration_history) / len(self.llm_duration_history))
            if self.llm_duration_history
            else None
        )
        avg_e2e = (
            round(sum(self.e2e_history) / len(self.e2e_history))
            if self.e2e_history
            else None
        )
        avg_ttfb = (
            round(sum(self.tts_ttfb_history) / len(self.tts_ttfb_history))
            if self.tts_ttfb_history
            else None
        )
        return {
            "type": "metrics",
            "lane": self.lane,
            "stt_ms": self.latest_stt_ms,
            "eou_ms": self.latest_eou_ms,
            "llm_ttft_ms": self.latest_llm_ttft_ms,
            "llm_duration_ms": self.latest_llm_duration_ms,
            "e2e_ms": self.latest_e2e_ms,
            "tts_ttfb_ms": self.latest_tts_ttfb_ms,
            "avg_stt_ms": avg_stt,
            "avg_eou_ms": avg_eou,
            "avg_llm_ttft_ms": avg_ttft,
            "avg_llm_duration_ms": avg_llm_dur,
            "avg_e2e_ms": avg_e2e,
            "avg_tts_ttfb_ms": avg_ttfb,
            "p95_stt_ms": _percentile_ms(self.stt_history, 0.95),
            "p95_eou_ms": _percentile_ms(self.eou_history, 0.95),
            "p95_llm_ttft_ms": _percentile_ms(self.llm_ttft_history, 0.95),
            "p95_llm_duration_ms": _percentile_ms(self.llm_duration_history, 0.95),
            "p95_e2e_ms": _percentile_ms(self.e2e_history, 0.95),
            "p95_tts_ttfb_ms": _percentile_ms(self.tts_ttfb_history, 0.95),
            "turn_count": self.turn_count,
            "turn_breakdown": self.latest_turn_breakdown(),
            "stt_history": list(self.stt_history[-20:]),
            "eou_history": list(self.eou_history[-20:]),
            "llm_ttft_history": list(self.llm_ttft_history[-20:]),
            "tts_ttfb_history": list(self.tts_ttfb_history[-20:]),
            "e2e_history": list(self.e2e_history[-20:]),
        }


def _build_lane_entry(
    lane_id: str,
    prefix: str,
    default_role: str,
    env: Mapping[str, str],
) -> dict[str, Any]:
    model = (env.get(prefix + "MODEL") or "").strip()
    base_url = (
        env.get(prefix + "BASE_URL")
        or env.get("RECEPTIONIST_BASE_URL")
        or "https://inference.distillabs.ai/v1"
    ).strip()
    role = (env.get(prefix + "MODEL_ROLE") or default_role).strip()
    if role not in ("teacher", "student"):
        raise ValueError(f"Invalid role {role!r} for lane {lane_id!r}")
    label = (env.get(prefix + "LABEL") or DEFAULT_LANE_LABELS[lane_id]).strip()

    config: dict[str, Any] = {
        "lane": lane_id,
        "label": label,
        "model": model,
        "base_url": base_url,
        "role": role,
    }
    for suffix, key in (("API_KEY_FILE", "api_key_file"), ("API_KEY", "api_key")):
        val = (env.get(prefix + suffix) or "").strip()
        if val:
            config[key] = val
    if not config.get("api_key_file") and not config.get("api_key"):
        if web_app._is_loopback_http_url(base_url):
            config["api_key"] = "local"
        elif (env.get("RECEPTIONIST_API_KEY_FILE") or "").strip():
            config["api_key_file"] = env["RECEPTIONIST_API_KEY_FILE"].strip()
        elif (env.get("RECEPTIONIST_API_KEY") or "").strip():
            config["api_key"] = env["RECEPTIONIST_API_KEY"].strip()
    return config


def resolve_voice_lanes(env: Mapping[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """Resolve Base, Luna, and Trained model lane configs without exposing secrets."""
    source = os.environ if env is None else env
    lanes: dict[str, dict[str, Any]] = {}
    for lane_id in LANE_ORDER:
        prefix = f"RECEPTIONIST_{lane_id.upper()}_"
        if (source.get(prefix + "MODEL") or "").strip():
            lanes[lane_id] = _build_lane_entry(
                lane_id, prefix, DEFAULT_LANE_ROLES[lane_id], source
            )
    if not lanes and (source.get("RECEPTIONIST_MODEL") or "").strip():
        lanes["small"] = _build_lane_entry(
            "small", "RECEPTIONIST_", "student", source
        )
    return lanes


def missing_voice_env_vars(env: Mapping[str, str] | None = None) -> list[str]:
    """Return any missing required LiveKit or Gradium environment variables."""
    source = os.environ if env is None else env
    return [name for name in REQUIRED_VOICE_ENV if not (source.get(name) or "").strip()]


def public_lane_status(
    lanes: Mapping[str, Mapping[str, Any]],
    env: Mapping[str, str] | None = None,
    *,
    worker_running: bool = False,
) -> dict[str, Any]:
    """Build sanitized status payload safe to expose to localhost browser clients."""
    source = os.environ if env is None else env
    missing = missing_voice_env_vars(source)
    noise_enabled = lk_harness._env_flag(source, "RECEPTIONIST_NOISE_CANCELLATION", default=True)
    aic_model = (source.get("RECEPTIONIST_AIC_MODEL") or lk_harness.DEFAULT_AIC_MODEL).strip()
    public_lanes = []
    for lane_id in LANE_ORDER:
        cfg = lanes.get(lane_id)
        if cfg:
            public_lanes.append(
                {
                    "lane": lane_id,
                    "label": cfg["label"],
                    "model": cfg["model"],
                    "role": cfg["role"],
                    "configured": True,
                }
            )
        else:
            public_lanes.append(
                {
                    "lane": lane_id,
                    "label": (source.get(f"RECEPTIONIST_{lane_id.upper()}_LABEL") or DEFAULT_LANE_LABELS[lane_id]).strip(),
                    "model": None,
                    "role": DEFAULT_LANE_ROLES[lane_id],
                    "configured": False,
                }
            )
    return {
        "lanes": public_lanes,
        "voice_ready": not missing,
        "missing_voice_env": missing,
        "worker_running": worker_running,
        "agent_name": AGENT_NAME,
        "stt": "Gradium EU",
        "tts": "Gradium EU",
        "noise_cancellation": f"ai-coustics ({aic_model})" if noise_enabled else "disabled",
    }


def mint_voice_session(
    lane_id: str,
    lanes: Mapping[str, Mapping[str, Any]],
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Mint a short-lived LiveKit room token dispatching the requested model lane."""
    if lane_id not in LANE_ORDER:
        raise ValueError(f"Unknown lane: {lane_id!r}")
    if lane_id not in lanes:
        raise ValueError(f"Lane {lane_id!r} is not configured")

    source = os.environ if env is None else env
    missing = missing_voice_env_vars(source)
    if missing:
        raise RuntimeError(f"Missing required voice environment variables: {', '.join(missing)}")

    from livekit import api

    cfg = lanes[lane_id]
    room_name = f"bistro-voice-{lane_id}-{secrets.token_hex(4)}"
    identity = f"caller-{secrets.token_hex(4)}"
    token = (
        api.AccessToken(source["LIVEKIT_API_KEY"].strip(), source["LIVEKIT_API_SECRET"].strip())
        .with_identity(identity)
        .with_name("Caller")
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
        .with_room_config(
            api.RoomConfiguration(
                agents=[
                    api.RoomAgentDispatch(
                        agent_name=AGENT_NAME,
                        metadata=json.dumps({"lane": lane_id}),
                    )
                ]
            )
        )
        .to_jwt()
    )
    return {
        "url": source["LIVEKIT_URL"].strip(),
        "token": token,
        "room": room_name,
        "lane": lane_id,
        "label": cfg["label"],
        "model": cfg["model"],
        "role": cfg["role"],
    }


def create_http_handler(
    lanes: Mapping[str, Mapping[str, Any]],
    env: Mapping[str, str] | None = None,
    *,
    worker_running: bool = False,
):
    """Create loopback-only HTTP handler serving web/voice.html and session minting."""
    source = os.environ if env is None else env

    class VoiceCompareHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            """Suppress HTTP request logging to keep transcripts and tokens private."""

        def _check_origin(self) -> bool:
            port = self.server.server_port
            allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = self.headers.get("Host")
            if host not in allowed_hosts:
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

        def do_GET(self) -> None:
            if not self._check_origin():
                self.send_error(403)
                return
            route = self.path.split("?", 1)[0]
            if route == "/":
                body = (ROOT / "web" / "voice.html").read_bytes()
                self._send_bytes(body, "text/html; charset=utf-8")
            elif route == "/blind":
                body = (ROOT / "web" / "voice_blind.html").read_bytes()
                self._send_bytes(body, "text/html; charset=utf-8")
            elif route == "/api/status":
                payload = public_lane_status(lanes, source, worker_running=worker_running)
                self._send_bytes(json.dumps(payload).encode("utf-8"), "application/json")
            elif route == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if not self._check_origin():
                self.send_error(403)
                return
            if self.path != "/api/session":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 4096:
                    raise ValueError("Invalid body length")
                self.connection.settimeout(5)
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError("Short request read")
                request = json.loads(raw)
                if not isinstance(request, dict):
                    raise ValueError("JSON object expected")
                lane_id = str(request.get("lane") or "").strip()
            except (ValueError, TypeError, OSError):
                self.send_error(400, "Invalid session request")
                return
            finally:
                self.connection.settimeout(None)

            try:
                session_payload = mint_voice_session(lane_id, lanes, source)
            except ValueError as exc:
                self._send_bytes(
                    json.dumps({"error": str(exc)}).encode("utf-8"),
                    "application/json",
                    status=400,
                )
                return
            except RuntimeError as exc:
                self._send_bytes(
                    json.dumps({"error": str(exc)}).encode("utf-8"),
                    "application/json",
                    status=503,
                )
                return
            self._send_bytes(json.dumps(session_payload).encode("utf-8"), "application/json")

    return VoiceCompareHandler


def attach_session_handlers(
    session: Any,
    lane_id: str,
    tracker: TurnMetricsTracker,
    state: dict[str, Any],
    publish: Any,
) -> None:
    """Attach LiveKit AgentSession callbacks so transcripts, tools, and metrics flow to UI."""
    last_early_id: int | None = None

    @session.on("speech_created")
    def _on_speech_created(ev: Any) -> None:
        handle = getattr(ev, "speech_handle", None)
        speech_id = getattr(handle, "id", None)
        if not speech_id:
            return
        if getattr(ev, "source", None) == "say":
            tracker.ignore_speech(speech_id)
        else:
            tracker.register_speech_handle(speech_id, handle)

    @session.on("user_state_changed")
    def _on_user_state(ev: Any) -> None:
        old_state = getattr(ev, "old_state", None)
        new_state = getattr(ev, "new_state", None)
        if new_state == "speaking":
            tracker.record_user_speech_start()
        elif old_state == "speaking" and new_state != "speaking":
            tracker.record_user_speech_end()
        publish({"type": "state", "lane": lane_id, "user_state": new_state})

    @session.on("agent_state_changed")
    def _on_agent_state(ev: Any) -> None:
        nonlocal last_early_id
        new_state = getattr(ev, "new_state", None)
        publish({"type": "state", "lane": lane_id, "agent_state": new_state})
        if new_state == "speaking":
            current_speech = getattr(session, "current_speech", None)
            speech_id = getattr(current_speech, "id", None)
            if tracker.is_ignored_speech(speech_id):
                return
            livekit_e2e_ms: int | None = None
            early = getattr(session, "_early_assistant_metrics", None)
            if isinstance(early, Mapping) and id(early) != last_early_id:
                last_early_id = id(early)
                livekit_e2e_ms = _to_ms(early.get("e2e_latency"))
            metrics_payload = tracker.record_agent_speaking(
                livekit_e2e_ms=livekit_e2e_ms, speech_id=speech_id
            )
            if metrics_payload is not None:
                publish(metrics_payload)

    @session.on("user_input_transcribed")
    def _on_user_transcript(ev: Any) -> None:
        text = (getattr(ev, "transcript", "") or "").strip()
        if not text:
            return
        if bool(getattr(ev, "is_final", False)):
            tracker.record_user_speech_end(preserve_existing=True)
        # Keep STT transcripts as live previews; conversation_item_added commits the canonical Caller bubble.
        publish(
            {
                "type": "transcript",
                "lane": lane_id,
                "role": "user",
                "text": text,
                "is_final": False,
                "item_id": getattr(ev, "item_id", None),
            }
        )

    @session.on("conversation_item_added")
    def _on_item_added(ev: Any) -> None:
        item = getattr(ev, "item", None)
        role = getattr(item, "role", None)
        if role not in ("user", "assistant"):
            return
        text = (getattr(item, "text_content", "") or "").strip()
        if not text:
            return
        payload: dict[str, Any] = {
            "type": "transcript",
            "lane": lane_id,
            "role": role,
            "text": text,
            "is_final": True,
            "item_id": getattr(item, "id", None),
            "interrupted": bool(getattr(item, "interrupted", False)),
        }
        if role == "assistant":
            item_metrics = getattr(item, "metrics", None)
            lk_e2e_ms = (
                _to_ms(item_metrics.get("e2e_latency"))
                if isinstance(item_metrics, Mapping)
                else None
            )
            lk_ttft_ms = (
                _to_ms(item_metrics.get("llm_node_ttft"))
                if isinstance(item_metrics, Mapping)
                else None
            )
            is_turn_reply = bool(
                lk_e2e_ms is not None
                or lk_ttft_ms is not None
                or tracker.turn_count > 0
                or tracker.latest_llm_ttft_ms is not None
                or tracker.latest_e2e_ms is not None
                or tracker._pending_user_end_ts is not None
            )
            if lk_e2e_ms is not None:
                metrics_payload = tracker.record_livekit_e2e(lk_e2e_ms)
                if metrics_payload is not None:
                    publish(metrics_payload)
            payload["turn_reply"] = is_turn_reply
            if is_turn_reply:
                bd = tracker.latest_turn_breakdown()
                payload["stt_ms"] = bd["stt_ms"]
                payload["eou_ms"] = bd["eou_ms"]
                payload["llm_ttft_ms"] = (
                    bd["llm_ttft_ms"] if bd["llm_ttft_ms"] is not None else lk_ttft_ms
                )
                payload["llm_duration_ms"] = bd["llm_duration_ms"]
                payload["tts_ttfb_ms"] = bd["tts_ttfb_ms"]
                payload["e2e_ms"] = (
                    lk_e2e_ms if lk_e2e_ms is not None else tracker.latest_e2e_ms
                )
        publish(payload)

    @session.on("function_tools_executed")
    def _on_tools_executed(ev: Any) -> None:
        calls_out = []
        fn_calls = getattr(ev, "function_calls", ()) or ()
        fn_outputs = getattr(ev, "function_call_outputs", ()) or ()
        for idx, call in enumerate(fn_calls):
            raw_args = getattr(call, "arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                parsed_args = raw_args
            out_payload: Any = None
            out_obj = fn_outputs[idx] if idx < len(fn_outputs) else None
            if out_obj is not None:
                raw_out = getattr(out_obj, "output", None)
                try:
                    out_payload = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
                except json.JSONDecodeError:
                    out_payload = raw_out
            is_error = bool(getattr(out_obj, "is_error", False)) or (
                isinstance(out_payload, dict) and bool(out_payload.get("error"))
            )
            calls_out.append(
                {
                    "name": getattr(call, "name", "tool"),
                    "call_id": getattr(call, "call_id", None),
                    "arguments": parsed_args,
                    "output": out_payload,
                    "is_error": is_error,
                }
            )
        publish(
            {
                "type": "tool",
                "lane": lane_id,
                "calls": calls_out,
                "book": copy.deepcopy(state),
            }
        )

    @session.on("metrics_collected")
    def _on_metrics(ev: Any) -> None:
        payload = tracker.record_metrics(getattr(ev, "metrics", None))
        for llm_event in tracker.pop_llm_call_events():
            publish(llm_event)
        if payload is not None:
            publish(payload)


async def voice_entrypoint(ctx: Any) -> None:
    """LiveKit worker entrypoint dispatching an isolated session for one model lane."""
    from livekit.agents import AgentSession
    from openai import AsyncOpenAI

    meta_raw = getattr(ctx.job, "metadata", "") or "{}"
    try:
        job_meta = json.loads(meta_raw)
    except json.JSONDecodeError:
        job_meta = {}
    lane_id = str(job_meta.get("lane") or "small").strip()

    lanes = resolve_voice_lanes(os.environ)
    if lane_id not in lanes:
        raise ValueError(f"Requested voice lane {lane_id!r} is not configured")
    cfg = lanes[lane_id]

    client = AsyncOpenAI(
        base_url=cfg["base_url"],
        api_key=web_app.load_api_key(cfg),
    )
    model = lk_harness.make_llm(cfg["model"], client, role=cfg["role"])
    voice_kwargs, room_options = lk_harness.build_voice_options(
        {**os.environ, "RECEPTIONIST_VOICE": "1"}
    )
    voice_fillers = lk_harness._env_flag(
        os.environ, "RECEPTIONIST_VOICE_FILLERS", default=True
    )
    state = lk_harness.TOOLS_MOD.init_state(lk_harness.DEFAULT_INITIAL_STATE)
    agent = lk_harness.VoiceReceptionistAgent(
        instructions=lk_harness.PROMPT,
        tools=lk_harness.make_tools(state, voice_fillers=voice_fillers),
    )
    session = AgentSession(max_tool_steps=8, llm=model, **voice_kwargs)
    tracker = TurnMetricsTracker(lane_id)
    loop = asyncio.get_running_loop()

    def publish(payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        async def _send() -> None:
            local = getattr(ctx.room, "local_participant", None)
            if local is not None:
                await local.publish_data(encoded, reliable=True, topic=DATA_TOPIC)

        loop.create_task(_send())

    attach_session_handlers(session, lane_id, tracker, state, publish)

    if voice_kwargs.get("user_away_timeout") is not None:
        lk_harness.attach_idle_disconnect(
            session,
            ctx,
            on_idle=lambda: publish(
                {
                    "type": "state",
                    "lane": lane_id,
                    "agent_state": "idle",
                    "user_state": "away",
                }
            ),
        )

    async def _close() -> None:
        await client.close()

    ctx.add_shutdown_callback(_close)

    start_kwargs: dict[str, Any] = {"agent": agent, "room": ctx.room, "record": False}
    if room_options is not None:
        start_kwargs["room_options"] = room_options
    try:
        await session.start(**start_kwargs)
        publish(
            {
                "type": "meta",
                "lane": lane_id,
                "label": cfg["label"],
                "model": cfg["model"],
                "role": cfg["role"],
                "book": copy.deepcopy(state),
            }
        )
        await session.say(lk_harness.VOICE_GREETING_TEXT, allow_interruptions=True)
    except BaseException:
        await client.close()
        raise


def _build_worker_server():
    """Construct the dedicated LiveKit AgentServer routing rooms by job metadata."""
    from livekit.agents import AgentServer

    server = AgentServer()
    server.rtc_session(voice_entrypoint, agent_name=AGENT_NAME)
    return server


def run_worker() -> None:
    """Run the dedicated LiveKit Agents dev worker handling all 3 lanes."""
    from livekit.agents import cli

    server = _build_worker_server()
    sys.argv = [sys.argv[0], "dev"]
    cli.run_app(server)


def main() -> None:
    """CLI entrypoint for the 3-way live voice compare UI server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767, help="Loopback port (default: 8767)")
    parser.add_argument(
        "--no-worker",
        action="store_true",
        help="Serve the HTTP UI without spawning the LiveKit agent worker subprocess",
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Run only the LiveKit worker process (used internally by main UI)",
    )
    args = parser.parse_args()

    if args.worker:
        run_worker()
        return

    lanes = resolve_voice_lanes(os.environ)
    missing = missing_voice_env_vars(os.environ)
    worker_proc: subprocess.Popen[bytes] | None = None

    if not args.no_worker and not missing and lanes:
        worker_proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            cwd=str(ROOT),
        )

    handler_cls = create_http_handler(
        lanes, os.environ, worker_running=worker_proc is not None
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_cls)
    configured = ", ".join(
        f"{lane_id}={lanes[lane_id]['model']}" for lane_id in LANE_ORDER if lane_id in lanes
    ) or "none"
    print(
        f"Bistro Verbena Voice Compare UI: http://127.0.0.1:{server.server_port}/ "
        f"(lanes: {configured}, worker={'on' if worker_proc else 'off'})",
        flush=True,
    )

    def _stop_worker() -> None:
        if worker_proc is None or worker_proc.poll() is not None:
            return
        worker_proc.send_signal(signal.SIGINT)
        try:
            worker_proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            worker_proc.terminate()
            try:
                worker_proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                worker_proc.kill()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        _stop_worker()


if __name__ == "__main__":
    main()
