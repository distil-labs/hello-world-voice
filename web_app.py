"""Bistro Verbena local web chat UI: stdlib tools.py + streamed Distil/OpenAI replies.

Shares agent/job_description.json and agent/tools.py verbatim with Distil rollouts
and livekit_agent.py. Supports either:
  1. A Distil SLM connection JSON with model_client.py (same format as laptop_app.py),
  2. A direct OpenAI-compatible JSON (base_url, model, api_key_file, role), or
  3. Environment variables RECEPTIONIST_BASE_URL, RECEPTIONIST_API_KEY (or
     RECEPTIONIST_API_KEY_FILE), RECEPTIONIST_MODEL, RECEPTIONIST_MODEL_ROLE.
"""

from __future__ import annotations

import argparse
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import ipaddress
import json
import os
import secrets
from pathlib import Path
import threading
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
CONTRACT = json.loads((ROOT / "agent" / "job_description.json").read_text(encoding="utf-8"))
PROMPT = CONTRACT["task_description"]
TOOL_SCHEMAS = CONTRACT["tools"]
ALLOWED_TOOLS = {entry["function"]["name"] for entry in TOOL_SCHEMAS}

_SPEC = importlib.util.spec_from_file_location("bistro_web_tools", ROOT / "agent" / "tools.py")
assert _SPEC and _SPEC.loader
TOOLS_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(TOOLS_MOD)

DEFAULT_INITIAL_STATE = {
    "capacity_per_slot": 16,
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


def model_messages(history: list[dict]) -> list[dict]:
    """Validate browser history and prepend the server-owned Bistro Verbena prompt."""
    if not isinstance(history, list) or not history:
        raise ValueError("A conversation is required")
    for item in history:
        if (
            not isinstance(item, dict)
            or item.get("role") not in ("user", "assistant")
            or not isinstance(item.get("content"), str)
        ):
            raise ValueError("Conversation must contain user/assistant text messages")
    if history[-1]["role"] != "user" or not history[-1]["content"].strip():
        raise ValueError("The latest message must be a nonempty message")
    messages = [{"role": "system", "content": PROMPT}]
    messages.extend({"role": item["role"], "content": item["content"]} for item in history)
    return messages


def load_api_key(config: dict) -> str:
    """Resolve an API key from api_key_file or api_key without logging secrets."""
    if config.get("api_key_file"):
        raw = Path(config["api_key_file"]).expanduser().read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            secret = json.loads(raw)["secret"]
            if not isinstance(secret, str) or not secret.strip():
                raise ValueError("API key secret must be a nonempty string")
            return secret.strip()
        return raw
    if config.get("api_key"):
        return str(config["api_key"])
    raise ValueError("Provide api_key_file or api_key in config/env")


class ChatModel:
    """Stream completions via a downloaded Distil model_client.py or direct OpenAI client."""

    def __init__(self, config: dict):
        from openai import OpenAI

        key = load_api_key(config)
        self.model = str(config["model"])
        self.slm_id = config.get("slm_id")
        self.role = str(config.get("role") or ("student" if config.get("model_client") else "teacher"))
        self.max_tokens = int(config.get("max_tokens", 4096))
        self.response_model = config.get("response_model")
        self.refuse_fallback = bool(config.get("refuse_fallback", bool(config.get("model_client"))))
        self.module = None
        self.adapter = None

        if config.get("model_client"):
            spec = importlib.util.spec_from_file_location("distil_model_client", config["model_client"])
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.module = module
            self.adapter = module.DistilLabsLLM(self.model, config["base_url"], key)
            self.client = self.adapter.client
            if self.response_model is None:
                self.response_model = self.model
        else:
            self.client = OpenAI(base_url=config["base_url"], api_key=key)

    def stream(self, messages: list[dict], *, allow_tools: bool):
        """Stream one assistant turn with Bistro Verbena's 4 tool schemas."""
        if self.module is not None:
            response_kwargs = (
                {"response_format": self.module.RESPONSE_FORMAT}
                if getattr(self.module, "RESPONSE_FORMAT", None)
                else {}
            )
            tools = getattr(self.module, "TOOLS", None) or TOOL_SCHEMAS
            return self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                tools=tools,
                tool_choice="auto" if allow_tools else "none",
                parallel_tool_calls=False,
                max_tokens=self.max_tokens,
                **self.module.SAMPLING,
                **response_kwargs,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                    **self.module.EXTRA_SAMPLING,
                },
            )

        kwargs: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto" if allow_tools else "none",
            "parallel_tool_calls": False,
            "temperature": 0.7,
            "max_tokens": self.max_tokens,
        }
        if self.role == "teacher":
            kwargs["reasoning_effort"] = "low"
        elif self.role == "student":
            kwargs["top_p"] = 0.8
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False},
                "top_k": 20,
            }
        return self.client.chat.completions.create(**kwargs)

    def close(self) -> None:
        self.client.close()


class LiveKitChatRunner:
    """Run real LiveKit Agents 1.9.1 sessions backed by a Distil or OpenAI model."""

    def __init__(self, config: dict, store: "ReservationStore"):
        import asyncio
        import livekit_agent as lk_harness
        from livekit.agents import Agent, AgentSession
        from openai import AsyncOpenAI

        self._asyncio = asyncio
        self._lk_harness = lk_harness
        self._Agent = Agent
        self._AgentSession = AgentSession
        self._AsyncOpenAI = AsyncOpenAI

        self._config = dict(config)
        self._store = store
        self.model = str(config["model"])
        self.role = str(config.get("role") or "student")
        self.slm_id = config.get("slm_id")
        self.backend = "livekit"
        self._lock = threading.Lock()
        self._client = None
        self._session = None

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._submit(self._init_client_and_session(store._state))

    def _run_loop(self) -> None:
        self._asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _submit(self, coro):
        future = self._asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=200)
        except BaseException:
            future.cancel()
            raise

    async def _init_client_and_session(self, state: dict) -> None:
        key = load_api_key(self._config)
        self._client = self._AsyncOpenAI(base_url=self._config["base_url"], api_key=key)
        self._session = await self._start_session(state)

    async def _start_session(self, state: dict) -> None:
        llm = self._lk_harness.make_llm(self.model, self._client, role=self.role)
        session = self._AgentSession(llm=llm, max_tool_steps=8)
        agent = self._Agent(instructions=self._lk_harness.PROMPT, tools=self._lk_harness.make_tools(state))
        try:
            await session.start(agent=agent, record=False)
            if self._asyncio.current_task().cancelling():
                raise self._asyncio.CancelledError()
        except BaseException:
            await session.aclose()
            raise
        return session

    async def _discard_session(self, session) -> None:
        try:
            await self._asyncio.wait_for(session.aclose(), timeout=5)
        except Exception:
            pass

    async def _close_session(self) -> None:
        if self._session is not None:
            await self._session.aclose()
            self._session = None

    @staticmethod
    def _parse_json(raw) -> dict:
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                return {"raw": raw}
        return {}

    def run_turn(self, user_text: str) -> list[dict]:
        """Run one user turn through LiveKit AgentSession and return NDJSON events."""
        with self._lock:
            started = time.perf_counter()

            async def _exec():
                return await self._asyncio.wait_for(self._session.run(user_input=user_text), timeout=180)

            res = self._submit(_exec())
            events: list[dict] = []
            pending_calls: dict[str, dict] = {}
            first_token_ms = None

            for ev in res.events:
                item = ev.item.model_dump(mode="json") if hasattr(ev.item, "model_dump") else dict(ev.item)
                if ev.type == "function_call":
                    call_id = str(item.get("call_id") or "")
                    pending_calls[call_id] = {
                        "name": str(item.get("name") or ""),
                        "arguments": self._parse_json(item.get("arguments")),
                        "created_at": item.get("created_at"),
                    }
                elif ev.type == "function_call_output":
                    call_id = str(item.get("call_id") or "")
                    call = pending_calls.pop(call_id, None) or {}
                    call_ts = call.get("created_at")
                    out_ts = item.get("created_at")
                    if isinstance(call_ts, (int, float)) and isinstance(out_ts, (int, float)):
                        tool_ms = round(max(0.0, (out_ts - call_ts) * 1000), 2)
                    else:
                        tool_ms = 0.0
                    events.append(
                        {
                            "type": "tool",
                            "name": str(call.get("name") or item.get("name") or ""),
                            "arguments": call.get("arguments") or {},
                            "result": self._parse_json(item.get("output")),
                            "tool_ms": tool_ms,
                            "state": self._store.snapshot(),
                        }
                    )
                elif ev.type == "message" and item.get("role") == "assistant":
                    metrics = item.get("metrics") or {}
                    ttft = metrics.get("llm_node_ttft") if isinstance(metrics, dict) else None
                    if first_token_ms is None and isinstance(ttft, (int, float)):
                        first_token_ms = round(float(ttft) * 1000, 1)
                    raw_content = item.get("content") or ""
                    if isinstance(raw_content, list):
                        text = "".join(str(part) for part in raw_content)
                    else:
                        text = str(raw_content)
                    if text:
                        events.append({"type": "token", "text": text})

            events.append(
                {
                    "type": "done",
                    "first_token_ms": first_token_ms,
                    "total_ms": round((time.perf_counter() - started) * 1000, 1),
                    "finish_reason": "stop",
                    "state": self._store.snapshot(),
                }
            )
            return events

    def reset(self) -> dict:
        with self._lock:
            state = TOOLS_MOD.init_state(self._store._initial)
            session = self._submit(self._start_session(state))
            with self._store._lock:
                previous = self._session
                self._session = session
                self._store._state = state
            if previous is not None:
                self._asyncio.run_coroutine_threadsafe(self._discard_session(previous), self._loop)
            return copy.deepcopy(state)

    def close(self) -> None:
        async def _shutdown() -> None:
            await self._close_session()
            if self._client is not None:
                await self._client.close()
                self._client = None

        with self._lock:
            try:
                self._submit(_shutdown())
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout=5)


class ReservationStore:
    """Thread-safe wrapper around Bistro Verbena's stdlib tools.py dialogue state."""

    def __init__(self, initial_state: dict | None = None):
        self._initial = copy.deepcopy(initial_state if initial_state is not None else DEFAULT_INITIAL_STATE)
        self._lock = threading.Lock()
        self._state = TOOLS_MOD.init_state(self._initial)

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._state)

    def reset(self) -> dict:
        with self._lock:
            self._state = TOOLS_MOD.init_state(self._initial)
            return copy.deepcopy(self._state)

    def execute(self, name: str, arguments: dict) -> tuple[dict, float, dict]:
        if name not in ALLOWED_TOOLS:
            raise ValueError(f"Unknown tool: {name}")
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        fn = getattr(TOOLS_MOD, name)
        with self._lock:
            started = time.perf_counter()
            try:
                result = fn(self._state, **arguments)
            except TypeError as exc:
                result = {"error": f"Invalid arguments: {exc}"}
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            return result, elapsed_ms, copy.deepcopy(self._state)


class PresetModels:
    """Two configured models with an explicit reset on selection."""

    default_labels = {"baseline": "Hosted baseline", "small": "Trained small model"}

    def __init__(self, models: dict, store: ReservationStore):
        self.models = models
        self.store = store
        # The demo environment supplies GPT-6 Luna and Qwen3.5-4B (Distil SFT).
        self.labels = {name: os.environ.get(f"RECEPTIONIST_{name.upper()}_LABEL", self.default_labels[name])
                       for name in models}
        self.selected = "baseline"

    @property
    def current(self):
        return self.models[self.selected]

    def select(self, name: str) -> dict:
        if name not in self.models:
            raise ValueError("Unknown preset")
        target = self.models[name]
        state = target.reset() if hasattr(target, "reset") else self.store.reset()
        self.selected = name
        return state

    def reset(self) -> dict:
        model = self.current
        return model.reset() if hasattr(model, "reset") else self.store.reset()

    def close(self):
        for model in self.models.values():
            model.close()


class CompareLane:
    """One independent conversation lane (own model, reservation store, lock, and generation)."""

    def __init__(self, lane_id: str, label: str, model=None, store: ReservationStore | None = None):
        self.lane_id = lane_id
        self.label = label
        self.model = model
        self.store = store or ReservationStore()
        self.lock = threading.Lock()
        self.generation = 0
        self.conversation_active = False
        self.instance = secrets.token_hex(16)

    @property
    def configured(self) -> bool:
        return self.model is not None

    def version(self) -> str:
        return f"{self.instance}:{self.generation}"

    def status_dict(self) -> dict:
        return {
            "id": self.lane_id,
            "label": self.label,
            "configured": self.configured,
            "backend": getattr(self.model, "backend", "openai") if self.model is not None else None,
            "state": self.store.snapshot(),
            "generation": self.version(),
            "conversation_active": self.conversation_active,
        }

    def reset(self) -> dict:
        state = self.model.reset() if self.model is not None and hasattr(self.model, "reset") else self.store.reset()
        self.generation += 1
        self.conversation_active = False
        return state

    def close(self) -> None:
        if self.model is not None:
            self.model.close()


class CompareLanes:
    """Three independent comparison lanes: base, baseline (Luna), and small (trained SFT)."""

    ORDER = ("base", "baseline", "small")
    DEFAULT_LABELS = {
        "base": "Base model",
        "baseline": "Hosted baseline",
        "small": "Trained small model",
    }

    def __init__(self, models: dict[str, tuple[object, ReservationStore]] | None = None):
        models = models or {}
        self.lanes: dict[str, CompareLane] = {}
        for lane_id in self.ORDER:
            label = os.environ.get(f"RECEPTIONIST_{lane_id.upper()}_LABEL") or self.DEFAULT_LABELS[lane_id]
            entry = models.get(lane_id)
            if entry is not None:
                model_obj, lane_store = entry
                self.lanes[lane_id] = CompareLane(lane_id, label, model_obj, lane_store)
            else:
                self.lanes[lane_id] = CompareLane(lane_id, label, None, ReservationStore())

    def get(self, lane_id: str) -> CompareLane:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        return self.lanes[lane_id]

    def ordered(self) -> list[CompareLane]:
        return [self.lanes[lane_id] for lane_id in self.ORDER]

    def close(self) -> None:
        for lane in self.ordered():
            lane.close()


def _stream_chat_turn(active, store: ReservationStore, history: list[dict], messages: list[dict], emit, *, max_tool_rounds: int) -> bool:
    """Run one assistant turn, streaming NDJSON events. Returns True if store or stateful session changed."""
    if hasattr(active, "run_turn"):
        final_text = ""
        for ev in active.run_turn(history[-1]["content"]):
            if ev["type"] == "tool":
                final_text = ""
            elif ev["type"] == "token":
                final_text += ev.get("text", "")
            elif ev["type"] == "done" and not final_text.strip():
                raise ValueError("Empty final model response")
            emit(ev)
        return True

    started = time.perf_counter()
    first_token_ms = None
    finish_reason = None
    for round_number in range(max_tool_rounds):
        calls: dict[int, dict] = {}
        finish_reason = None
        text = ""
        allow_tools = round_number < max_tool_rounds - 1
        with active.stream(messages, allow_tools=allow_tools) as stream:
            for event in stream:
                expected_model = getattr(active, "response_model", None)
                if expected_model and getattr(event, "model", None) and event.model != expected_model:
                    raise ValueError("Unexpected model identity")
                if (
                    getattr(active, "refuse_fallback", False)
                    and (getattr(event, "metadata", None) or {}).get("source") == "fallback"
                ):
                    raise ValueError("Fallback response refused")
                if not event.choices:
                    continue
                choice = event.choices[0]
                for delta in choice.delta.tool_calls or []:
                    call = calls.setdefault(
                        delta.index,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if delta.id:
                        call["id"] = delta.id
                    if delta.function:
                        call["function"]["name"] += delta.function.name or ""
                        call["function"]["arguments"] += delta.function.arguments or ""
                if choice.delta.content:
                    text += choice.delta.content
                    if first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - started) * 1000, 1)
                    emit({"type": "token", "text": choice.delta.content})
                if choice.finish_reason:
                    finish_reason = choice.finish_reason

        if finish_reason not in (("tool_calls", "stop") if calls else ("stop",)):
            raise ValueError("Incomplete or failed model response")
        if calls and not allow_tools:
            raise ValueError("Unexpected tool calls")
        if not calls:
            if not text.strip():
                raise ValueError("Empty final model response")
            break

        ordered_calls = [calls[idx] for idx in sorted(calls)]
        for idx, call in enumerate(ordered_calls):
            if not call["id"]:
                call["id"] = f"call_{round_number}_{idx}"
        messages.append(
            {
                "role": "assistant",
                "content": text or None,
                "tool_calls": ordered_calls,
            }
        )
        for call in ordered_calls:
            name = call["function"]["name"]
            raw_args = call["function"]["arguments"] or "{}"
            arguments = json.loads(raw_args)
            result, tool_ms, new_state = store.execute(name, arguments)
            emit(
                {
                    "type": "tool",
                    "name": name,
                    "arguments": arguments,
                    "result": result,
                    "tool_ms": tool_ms,
                    "state": new_state,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    emit(
        {
            "type": "done",
            "first_token_ms": first_token_ms,
            "total_ms": round((time.perf_counter() - started) * 1000, 1),
            "finish_reason": finish_reason,
            "state": store.snapshot(),
        }
    )
    return False


def handler_for(store: ReservationStore, model, *, compare_lanes: CompareLanes | None = None, max_tool_rounds: int = 6):
    """Create loopback-only HTTP handlers keeping credentials server-side."""

    # One shared reservation book and model session serve all browser tabs on /.
    operation_lock = threading.Lock()
    generation = 0
    conversation_active = False
    instance = secrets.token_hex(16)
    lanes = compare_lanes if compare_lanes is not None else CompareLanes({})

    def version():
        return f"{instance}:{generation}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            """Avoid writing conversation text to access logs."""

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

        def do_GET(self):
            if self.path == "/":
                body = (ROOT / "web" / "index.html").read_bytes()
                self._send_bytes(body, "text/html; charset=utf-8")
            elif self.path == "/compare":
                body = (ROOT / "web" / "compare.html").read_bytes()
                self._send_bytes(body, "text/html; charset=utf-8")
            elif self.path == "/api/status":
                if not self._check_origin():
                    self.send_error(403)
                    return
                with operation_lock:
                    self._status()
            elif self.path == "/api/compare/status":
                if not self._check_origin():
                    self.send_error(403)
                    return
                self._compare_status()
            else:
                self.send_error(404)

        def _status(self):
            active = model.current if isinstance(model, PresetModels) else model
            payload = {
                "model": active.model,
                "role": getattr(active, "role", "student"),
                "slm_id": getattr(active, "slm_id", None),
                "backend": getattr(active, "backend", "openai"),
                "tools": [entry["function"]["name"] for entry in TOOL_SCHEMAS],
                "state": store.snapshot(),
                "generation": version(),
                "conversation_active": conversation_active,
            }
            if isinstance(model, PresetModels):
                payload.update(presets=["baseline", "small"], selected=model.selected, preset_labels=model.labels)
                # Endpoint identifiers and roles are private runtime configuration.
                payload.update(model=None, role=None, slm_id=None)
            elif getattr(active, "public_label", None):
                payload.update(label=active.public_label, model=None, role=None, slm_id=None)
            self._send_bytes(json.dumps(payload).encode(), "application/json")

        def _compare_status(self):
            lane_payloads = []
            for lane in lanes.ordered():
                with lane.lock:
                    lane_payloads.append(lane.status_dict())
            payload = {
                "lanes": lane_payloads,
                "tools": [entry["function"]["name"] for entry in TOOL_SCHEMAS],
            }
            self._send_bytes(json.dumps(payload).encode(), "application/json")

        def do_POST(self):
            if not self._check_origin():
                self.send_error(403)
                return
            if self.path not in ("/api/chat", "/api/reset", "/api/preset", "/api/compare/chat", "/api/compare/reset"):
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                limit = 1_000_000 if self.path in ("/api/chat", "/api/compare/chat") else 1024
                if size < 0 or size > limit or (size == 0 and self.path not in ("/api/reset", "/api/compare/reset")):
                    raise ValueError()
                self.connection.settimeout(5)
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError()
                request = json.loads(body) if body else {}
                if not isinstance(request, dict):
                    raise ValueError()
            except (ValueError, TypeError, OSError):
                self.send_error(400, "Invalid request")
                return
            finally:
                self.connection.settimeout(None)

            if self.path == "/api/compare/chat":
                self._compare_chat(request)
                return
            if self.path == "/api/compare/reset":
                self._compare_reset(request)
                return

            if not operation_lock.acquire(blocking=False):
                self._send_bytes(b'{"error":"busy"}', "application/json", 409)
                return
            try:
                self._post_operation(request)
            finally:
                operation_lock.release()

        def _compare_chat(self, request: dict) -> None:
            lane_id = request.get("lane")
            try:
                lane = lanes.get(str(lane_id))
            except KeyError:
                self.send_error(400, "Unknown lane")
                return
            if not lane.configured:
                self.send_error(400, "Lane not configured")
                return
            try:
                history = request["messages"]
                messages = model_messages(history)
            except (ValueError, KeyError, TypeError):
                self.send_error(400, "Invalid conversation")
                return

            if not lane.lock.acquire(blocking=False):
                self._send_bytes(b'{"error":"busy"}', "application/json", 409)
                return
            try:
                if request.get("generation") != lane.version():
                    self._send_bytes(b'{"error":"stale"}', "application/json", 409)
                    return
                lane.generation += 1
                previous_activity = lane.conversation_active
                lane.conversation_active = True
                self.send_response(200)
                self.send_header("X-Conversation-Generation", lane.version())
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()

                before = lane.store.snapshot()
                try:
                    _stream_chat_turn(lane.model, lane.store, history, messages, self.emit, max_tool_rounds=max_tool_rounds)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as error:
                    reset_required = hasattr(lane.model, "run_turn") or lane.store.snapshot() != before
                    if not reset_required:
                        lane.conversation_active = previous_activity
                    self.emit(
                        {
                            "type": "error",
                            "message": f"Request failed ({type(error).__name__}).",
                            "reset_required": reset_required,
                        }
                    )
            finally:
                lane.lock.release()

        def _compare_reset(self, request: dict) -> None:
            if "lane" not in request:
                self.send_error(400, "Reset target is required")
                return
            target = request["lane"]
            if target == "all":
                expected_gens = request.get("generations")
                if not isinstance(expected_gens, dict):
                    self.send_error(400, "Lane generations are required")
                    return
                acquired: list[CompareLane] = []
                try:
                    for lane in lanes.ordered():
                        if not lane.lock.acquire(blocking=False):
                            self._send_bytes(b'{"error":"busy"}', "application/json", 409)
                            return
                        acquired.append(lane)
                    for lane in acquired:
                        if lane.configured and expected_gens.get(lane.lane_id) != lane.version():
                            self._send_bytes(b'{"error":"stale"}', "application/json", 409)
                            return
                    reset_lanes = {}
                    errors = {}
                    for lane in acquired:
                        try:
                            state = lane.reset()
                            reset_lanes[lane.lane_id] = {
                                "ok": True,
                                "configured": lane.configured,
                                "state": state,
                                "generation": lane.version(),
                            }
                        except Exception:
                            errors[lane.lane_id] = "Could not reset lane"
                            reset_lanes[lane.lane_id] = {
                                "ok": False,
                                "configured": lane.configured,
                                "state": lane.store.snapshot(),
                                "generation": lane.version(),
                                "error": "Could not reset lane",
                            }
                    if errors and all(not info["ok"] for info in reset_lanes.values() if info["configured"]):
                        self.send_error(500, "Could not reset lanes")
                        return
                    self._send_bytes(json.dumps({"lanes": reset_lanes, "errors": errors}).encode(), "application/json")
                finally:
                    for lane in reversed(acquired):
                        lane.lock.release()
                return

            try:
                lane = lanes.get(str(target))
            except KeyError:
                self.send_error(400, "Unknown lane")
                return
            if not lane.lock.acquire(blocking=False):
                self._send_bytes(b'{"error":"busy"}', "application/json", 409)
                return
            try:
                if request.get("generation") != lane.version():
                    self._send_bytes(b'{"error":"stale"}', "application/json", 409)
                    return
                try:
                    state = lane.reset()
                except Exception:
                    self.send_error(500, "Could not reset lane")
                    return
                self._send_bytes(
                    json.dumps({"lane": lane.lane_id, "state": state, "generation": lane.version()}).encode(),
                    "application/json",
                )
            finally:
                lane.lock.release()

        def _post_operation(self, request):
            nonlocal generation, conversation_active
            selection = model.selected if isinstance(model, PresetModels) else None
            tracks_generation = isinstance(model, PresetModels) or "generation" in request
            expected = request.get("expected_preset" if self.path == "/api/preset" else "preset")
            if (tracks_generation and request.get("generation") != version()) or expected != selection:
                self._send_bytes(b'{"error":"stale"}', "application/json", 409)
                return
            if self.path == "/api/preset" and isinstance(model, PresetModels):
                try:
                    selected = request["preset"]
                    state = model.select(selected)
                except (ValueError, KeyError, TypeError):
                    self.send_error(400, "Invalid preset")
                    return
                except Exception:
                    self.send_error(500, "Could not switch models")
                    return
                generation += 1
                conversation_active = False
                self._send_bytes(json.dumps({"selected": selected, "state": state, "generation": version()}).encode(), "application/json")
                return
            if self.path == "/api/reset":
                try:
                    state = model.reset() if hasattr(model, "reset") else store.reset()
                except Exception:
                    self.send_error(500, "Could not reset session")
                    return
                generation += 1
                conversation_active = False
                self._send_bytes(json.dumps({"selected": selection, "state": state, "generation": version()}).encode(), "application/json")
                return
            if self.path != "/api/chat":
                self.send_error(404)
                return
            try:
                history = request["messages"]
                messages = model_messages(history)
            except (ValueError, KeyError, TypeError):
                self.send_error(400, "Invalid conversation")
                return

            generation += 1
            previous_activity = conversation_active
            conversation_active = True
            self.send_response(200)
            self.send_header("X-Conversation-Generation", version())
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            active = model.current if isinstance(model, PresetModels) else model
            before = store.snapshot()
            try:
                _stream_chat_turn(active, store, history, messages, self.emit, max_tool_rounds=max_tool_rounds)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as error:
                reset_required = hasattr(active, "run_turn") or store.snapshot() != before
                if not reset_required:
                    conversation_active = previous_activity
                self.emit({"type": "error", "message": f"Request failed ({type(error).__name__}).",
                           "reset_required": reset_required})

        def emit(self, event: dict) -> None:
            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

    return Handler


def _default_backend() -> str:
    """Use the stateful LiveKit runner automatically when livekit-agents is installed."""
    if importlib.util.find_spec("livekit") is not None and importlib.util.find_spec("livekit.agents") is not None:
        return "livekit"
    return "openai"


def resolve_config(args: argparse.Namespace) -> dict:
    """Build runtime model config from --config JSON and/or environment variables."""
    if args.config:
        config = json.loads(args.config.expanduser().read_text(encoding="utf-8"))
    else:
        config = {
            "base_url": os.environ.get("RECEPTIONIST_BASE_URL", "https://inference.distillabs.ai/v1"),
            "model": os.environ["RECEPTIONIST_MODEL"],
            "role": os.environ.get("RECEPTIONIST_MODEL_ROLE", "student"),
        }
        if os.environ.get("RECEPTIONIST_API_KEY_FILE"):
            config["api_key_file"] = os.environ["RECEPTIONIST_API_KEY_FILE"]
        elif os.environ.get("RECEPTIONIST_API_KEY"):
            config["api_key"] = os.environ["RECEPTIONIST_API_KEY"]
        if os.environ.get("RECEPTIONIST_MODEL_CLIENT"):
            config["model_client"] = os.environ["RECEPTIONIST_MODEL_CLIENT"]
        if os.environ.get("RECEPTIONIST_SLM_ID"):
            config["slm_id"] = os.environ["RECEPTIONIST_SLM_ID"]
    if args.model:
        config["model"] = args.model
    if args.role:
        config["role"] = args.role
    if args.backend:
        config["backend"] = args.backend
    elif "backend" not in config:
        config["backend"] = os.environ.get("RECEPTIONIST_BACKEND", "auto")
    if config["backend"] == "auto":
        config["backend"] = _default_backend()
    return config


def _is_loopback_http_url(url: str) -> bool:
    """Return True only when an HTTP(S) URL targets a loopback host."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _build_lane_config(name: str, default_role: str, args: argparse.Namespace, *, allow_loopback_no_key: bool = False) -> dict:
    """Resolve one named model configuration from environment variables."""
    prefix = f"RECEPTIONIST_{name.upper()}_"
    config = {
        "model": os.environ[prefix + "MODEL"],
        "base_url": os.environ.get(prefix + "BASE_URL", os.environ.get("RECEPTIONIST_BASE_URL", "https://inference.distillabs.ai/v1")),
        "role": os.environ.get(prefix + "MODEL_ROLE", default_role),
        "backend": args.backend or os.environ.get("RECEPTIONIST_BACKEND", "auto"),
    }
    if config["role"] not in ("teacher", "student"):
        raise ValueError("Preset model role must be teacher or student")
    for suffix, key in (("API_KEY_FILE", "api_key_file"), ("API_KEY", "api_key"),
                        ("MODEL_CLIENT", "model_client"), ("SLM_ID", "slm_id")):
        value = os.environ.get(prefix + suffix)
        if value:
            config[key] = value
    if not config.get("api_key_file") and not config.get("api_key"):
        if allow_loopback_no_key and _is_loopback_http_url(config["base_url"]):
            config["api_key"] = "local"
        elif os.environ.get("RECEPTIONIST_API_KEY_FILE"):
            config["api_key_file"] = os.environ["RECEPTIONIST_API_KEY_FILE"]
        elif os.environ.get("RECEPTIONIST_API_KEY"):
            config["api_key"] = os.environ["RECEPTIONIST_API_KEY"]
    if config["backend"] == "auto":
        config["backend"] = _default_backend()
    if config["backend"] not in ("openai", "livekit"):
        raise ValueError("Preset backend must be openai, livekit, or auto")
    return config


def preset_configs(args: argparse.Namespace) -> dict:
    """Return both opt-in preset configs, or no presets for legacy mode."""
    names = ("baseline", "small")
    present = [bool(os.environ.get(f"RECEPTIONIST_{name.upper()}_MODEL")) for name in names]
    if not any(present):
        return {}
    if not all(present):
        raise ValueError("Configure both baseline and small preset models")
    configs = {
        name: _build_lane_config(name, "teacher" if name == "baseline" else "student", args, allow_loopback_no_key=True)
        for name in names
    }
    if (configs["baseline"]["model"] == configs["small"]["model"] and
            configs["baseline"]["base_url"].rstrip("/") == configs["small"]["base_url"].rstrip("/")):
        raise ValueError("Preset models must use distinct endpoints")
    return configs


def compare_configs(args: argparse.Namespace) -> dict:
    """Return configured comparison lane configs (base, baseline, small), omitting unconfigured lanes."""
    defaults = {"base": "student", "baseline": "teacher", "small": "student"}
    configs = {}
    for name in CompareLanes.ORDER:
        if os.environ.get(f"RECEPTIONIST_{name.upper()}_MODEL"):
            configs[name] = _build_lane_config(name, defaults[name], args, allow_loopback_no_key=True)
    return configs


def build_runtime(args: argparse.Namespace):
    """Construct primary single-chat model, store, and independent 3-way compare lanes."""
    store = ReservationStore()
    use_env_presets = not args.config and not args.model and not args.role
    cmp_configs = compare_configs(args) if use_env_presets else {}
    has_both_presets = bool(os.environ.get("RECEPTIONIST_BASELINE_MODEL") and os.environ.get("RECEPTIONIST_SMALL_MODEL"))
    configs = preset_configs(args) if (use_env_presets and (has_both_presets or not cmp_configs)) else {}

    def make_model(config, target_store):
        return LiveKitChatRunner(config, target_store) if config["backend"] == "livekit" else ChatModel(config)

    if configs:
        model = PresetModels({name: make_model(config, store) for name, config in configs.items()}, store)
    elif use_env_presets and cmp_configs and not os.environ.get("RECEPTIONIST_MODEL"):
        first_lane, primary_cfg = next(iter(cmp_configs.items()))
        model = make_model(primary_cfg, store)
        model.public_label = os.environ.get(f"RECEPTIONIST_{first_lane.upper()}_LABEL") or CompareLanes.DEFAULT_LABELS[first_lane]
    else:
        model = make_model(resolve_config(args), store)

    lane_entries = {}
    for name, config in cmp_configs.items():
        lane_store = ReservationStore()
        lane_entries[name] = (make_model(config, lane_store), lane_store)
    compare_lanes = CompareLanes(lane_entries)
    return store, model, compare_lanes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Private connection JSON file")
    parser.add_argument("--model", help="Override endpoint or model name")
    parser.add_argument("--role", choices=("student", "teacher"), help="Override sampling profile")
    parser.add_argument(
        "--backend",
        choices=("auto", "livekit", "openai"),
        help="Runtime backend: auto (LiveKit if installed, else OpenAI), livekit, or openai (default: auto)",
    )
    parser.add_argument("--port", default=8766, type=int, help="Loopback port (default: 8766)")
    args = parser.parse_args()

    store, model, compare_lanes = build_runtime(args)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(store, model, compare_lanes=compare_lanes))
    summary_mode = (
        f"preset={model.selected}"
        if isinstance(model, PresetModels)
        else (
            f"label={model.public_label}, backend={getattr(model, 'backend', 'openai')}"
            if getattr(model, "public_label", None)
            else f"model={model.model}, role={model.role}, backend={getattr(model, 'backend', 'openai')}"
        )
    )
    print(
        f"Bistro Verbena UI: http://127.0.0.1:{server.server_port} "
        f"(compare: http://127.0.0.1:{server.server_port}/compare, {summary_mode})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        compare_lanes.close()
        model.close()


if __name__ == "__main__":
    main()
