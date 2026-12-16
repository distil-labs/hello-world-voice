"""LiveKit Agents receptionist harness sharing agent/tools.py and job_description.json verbatim.

Run locally in text mode against a Distil inference endpoint (no LiveKit Cloud key needed):
  RECEPTIONIST_BASE_URL=https://inference.distillabs.ai/v1 \
  RECEPTIONIST_API_KEY=<distil-api-key> \
  RECEPTIONIST_MODEL=<endpoint-unique-name> \
  python3 livekit_agent.py console --text
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
from collections.abc import AsyncIterable, AsyncIterator, Callable, Mapping
from pathlib import Path

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    ModelSettings,
    RunContext,
    function_tool,
    room_io,
)
from livekit.plugins import openai
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent
CONTRACT = json.loads((ROOT / "agent" / "job_description.json").read_text(encoding="utf-8"))
PROMPT = CONTRACT["task_description"]
TOOL_SCHEMAS = CONTRACT["tools"]

_SPEC = importlib.util.spec_from_file_location("bistro_tools", ROOT / "agent" / "tools.py")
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


VOICE_TOOL_FILLERS = {
    "check_availability": "One moment, let me check availability.",
    "create_reservation": "One moment, I'll book that now.",
    "lookup_reservation": "One moment, let me pull that up.",
    "modify_reservation": "One moment, I'll update that now.",
}


def make_tools(state: dict, *, voice_fillers: bool = False) -> list:
    """Bind all Distil tool schemas verbatim to one session's live state."""
    bound = []
    spoken_turns: set[object] = set()
    for entry in TOOL_SCHEMAS:
        schema = copy.deepcopy(entry["function"])
        tool_name = schema["name"]
        fn = getattr(TOOLS_MOD, tool_name)
        filler = VOICE_TOOL_FILLERS.get(tool_name) if voice_fillers else None

        def _make_handler(tool_fn, tool_filler):
            async def _handler(raw_arguments: dict[str, object], context: RunContext) -> str:
                session = getattr(context, "session", None)
                if tool_filler and session is not None:
                    speech_handle = getattr(context, "speech_handle", None)
                    turn_key = (
                        getattr(speech_handle, "id", None)
                        if speech_handle is not None
                        else None
                    )
                    if turn_key is None or turn_key not in spoken_turns:
                        if turn_key is not None:
                            spoken_turns.add(turn_key)
                        session.say(
                            tool_filler, allow_interruptions=True, add_to_chat_ctx=False
                        )
                return json.dumps(tool_fn(state, **raw_arguments), ensure_ascii=False)

            return _handler

        bound.append(function_tool(_make_handler(fn, filler), raw_schema=schema))
    return bound


def make_llm(model: str, client: AsyncOpenAI, role: str = "student") -> openai.LLM:
    """Build an OpenAI-compatible LiveKit LLM pointing at a Distil endpoint or teacher."""
    options: dict[str, object] = {
        "temperature": 0.7,
        "max_completion_tokens": 4096,
        "parallel_tool_calls": False,
        "_strict_tool_schema": False,
    }
    if role == "teacher":
        options["reasoning_effort"] = "low"
    elif role == "student":
        options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}
        options["top_p"] = 0.8
    else:
        raise ValueError("RECEPTIONIST_MODEL_ROLE must be 'student' or 'teacher'")
    return openai.LLM(model=model, client=client, **options)


DEFAULT_GRADIUM_STT_ENDPOINT = "wss://eu.api.gradium.ai/api/speech/asr"
DEFAULT_GRADIUM_TTS_ENDPOINT = "wss://eu.api.gradium.ai/api/speech/tts"
DEFAULT_GRADIUM_VOICE_ID = "4SZHfMpw-p46Ywgs"
DEFAULT_GRADIUM_VAD_BUCKET = 2
DEFAULT_GRADIUM_VAD_THRESHOLD = 0.9
DEFAULT_GRADIUM_VAD_CONFIRM_STEPS = 4
DEFAULT_GRADIUM_VAD_START_THRESHOLD = 0.3
DEFAULT_ENDPOINTING_MIN_DELAY = 0.6
DEFAULT_AIC_MODEL = "QUAIL_VF_S"
DEFAULT_IDLE_TIMEOUT = 120.0
VOICE_GREETING_TEXT = (
    "Hello, thank you for calling Bistro Verbena! How can I help you today?"
)

_DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}
_CONFIRMATION_ID_RE = re.compile(r"\bVB-[A-Z0-9]{4,8}\b")
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9:])(?:\+[ ]?)?(?:\(\d{2,4}\)[ .-]?)?\d+(?:[ .-]\d+)*(?![A-Za-z0-9:])"
)
_ISO_DATE_RE = re.compile(r"^(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$")
_TRAILING_INCOMPLETE_RE = re.compile(
    r"(?:(?<![A-Za-z])(?:V|VB|VB-[A-Za-z0-9]*)|(?<![A-Za-z0-9:])[+(]?\d[\d .()-]*)$"
)


def _spell_digits(digits: str) -> str:
    """Spell each ASCII digit individually as an English word."""
    return " ".join(_DIGIT_WORDS[ch] for ch in digits)


def _group_ungrouped_digits(digits: str) -> list[str]:
    """Split an ungrouped phone number into natural spoken digit groups."""
    n = len(digits)
    if n == 7:
        return [digits[:3], digits[3:]]
    if n == 10:
        return [digits[:3], digits[3:6], digits[6:]]
    if n == 11 and digits.startswith("1"):
        return [digits[:1], digits[1:4], digits[4:7], digits[7:]]
    groups: list[str] = []
    i = 0
    while i < n:
        if n - i == 4 and n % 3 == 1:
            groups.append(digits[i:])
            break
        groups.append(digits[i : i + 3])
        i += 3
    return groups


def _format_confirmation_id(match: re.Match[str]) -> str:
    """Format a confirmation code like VB-03B8 for clear character-by-character TTS."""
    suffix = match.group(0).split("-", 1)[1]
    spoken_chars = " ".join(_DIGIT_WORDS.get(ch, ch) for ch in suffix)
    return f"V B, {spoken_chars}"


def _format_phone_match(match: re.Match[str]) -> str:
    """Format a phone number into digit words so TTS does not read it as a cardinal number."""
    raw = match.group(0)
    if _ISO_DATE_RE.match(raw):
        return raw
    digit_groups = re.findall(r"\d+", raw)
    total_digits = sum(len(g) for g in digit_groups)
    if total_digits < 6 or total_digits > 15:
        return raw
    if len(digit_groups) == 1:
        digit_groups = _group_ungrouped_digits(digit_groups[0])
    spoken = ", ".join(_spell_digits(group) for group in digit_groups)
    if raw.lstrip().startswith("+"):
        return f"plus {spoken}"
    return spoken


def format_spoken_numbers(text: str) -> str:
    """Rewrite confirmation IDs and phone numbers into digit-by-digit TTS phrasing."""
    text = _CONFIRMATION_ID_RE.sub(_format_confirmation_id, text)
    return _PHONE_RE.sub(_format_phone_match, text)


async def format_tts_stream(text: AsyncIterable[str]) -> AsyncIterator[str]:
    """Buffer partial trailing number/ID tokens across chunks before TTS formatting."""
    buf = ""
    async for chunk in text:
        if not chunk:
            continue
        buf += chunk
        match = _TRAILING_INCOMPLETE_RE.search(buf)
        if match:
            ready = buf[: match.start()]
            buf = buf[match.start() :]
        else:
            ready = buf
            buf = ""
        if ready:
            yield format_spoken_numbers(ready)
    if buf:
        yield format_spoken_numbers(buf)


class VoiceReceptionistAgent(Agent):
    """Voice receptionist that normalizes phone numbers and IDs only in synthesized audio."""

    def tts_node(
        self, text: AsyncIterable[str], model_settings: ModelSettings
    ):
        """Transform streamed LLM text for TTS without altering chat history or transcripts."""
        return Agent.default.tts_node(self, format_tts_stream(text), model_settings)


def _env_flag(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    """Parse a boolean environment flag using common truthy/falsy spellings."""
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def resolve_idle_timeout(env: Mapping[str, str] | None = None) -> float | None:
    """Return user_away_timeout in seconds, or None when disabled (<= 0)."""
    source = os.environ if env is None else env
    raw = (source.get("RECEPTIONIST_IDLE_TIMEOUT") or "").strip()
    timeout = float(raw) if raw else DEFAULT_IDLE_TIMEOUT
    return None if timeout <= 0 else timeout


def attach_idle_disconnect(
    session: object,
    ctx: object,
    *,
    on_idle: Callable[[], None] | None = None,
) -> None:
    """Close the voice session and LiveKit room when the caller goes idle ('away')."""

    @session.on("user_state_changed")
    def _on_user_away(ev: object) -> None:
        if getattr(ev, "new_state", None) != "away":
            return
        if on_idle is not None:
            on_idle()
        session.shutdown(drain=False)
        ctx.shutdown(reason="idle timeout")


def build_voice_options(
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, object], room_io.RoomOptions | None]:
    """Build optional Gradium STT/TTS and ai-coustics voice pipeline options.

    Uses Gradium's built-in semantic VAD for turn detection (avoiding a second
    competing VAD that commits turns before Gradium flushes trailing words) and
    keeps ai-coustics for on-device noise cancellation.

    Parameters:
        env: Environment mapping to read voice flags and credentials from.
            Defaults to ``os.environ``.

    Returns:
        A ``(session_kwargs, room_options)`` pair. When ``RECEPTIONIST_VOICE`` is
        unset or falsy, returns ``({}, None)`` without importing voice plugins.

    Raises:
        RuntimeError: If voice mode is enabled but optional voice plugins are not
            installed.
        ValueError: If ``RECEPTIONIST_AIC_MODEL`` names an unknown enhancer model.
    """
    source = os.environ if env is None else env
    if not _env_flag(source, "RECEPTIONIST_VOICE", default=False):
        return {}, None

    try:
        from livekit.plugins import gradium
    except ImportError as exc:
        raise RuntimeError(
            "Voice mode requires optional voice plugins. Install them with: "
            "pip install -r requirements-voice.txt"
        ) from exc

    vad_bucket_raw = (source.get("GRADIUM_VAD_BUCKET") or "").strip()
    vad_bucket = int(vad_bucket_raw) if vad_bucket_raw else DEFAULT_GRADIUM_VAD_BUCKET
    vad_threshold_raw = (source.get("GRADIUM_VAD_THRESHOLD") or "").strip()
    vad_threshold = float(vad_threshold_raw) if vad_threshold_raw else DEFAULT_GRADIUM_VAD_THRESHOLD
    vad_confirm_raw = (source.get("GRADIUM_VAD_CONFIRM_STEPS") or "").strip()
    vad_confirm_steps = (
        int(vad_confirm_raw) if vad_confirm_raw else DEFAULT_GRADIUM_VAD_CONFIRM_STEPS
    )
    endpointing_raw = (source.get("RECEPTIONIST_ENDPOINTING_MIN_DELAY") or "").strip()
    endpointing_min_delay = (
        float(endpointing_raw) if endpointing_raw else DEFAULT_ENDPOINTING_MIN_DELAY
    )

    stt = gradium.STT(
        api_key=source.get("GRADIUM_API_KEY") or None,
        model_endpoint=source.get("GRADIUM_STT_ENDPOINT") or DEFAULT_GRADIUM_STT_ENDPOINT,
        model_name="default",
        language=source.get("GRADIUM_LANGUAGE") or "en",
        vad_bucket=vad_bucket,
        vad_threshold=vad_threshold,
        vad_confirm_steps=vad_confirm_steps,
        vad_start_threshold=DEFAULT_GRADIUM_VAD_START_THRESHOLD,
        preflight_trigger="vad_trip",
    )
    tts = gradium.TTS(
        api_key=source.get("GRADIUM_API_KEY") or None,
        model_endpoint=source.get("GRADIUM_TTS_ENDPOINT") or DEFAULT_GRADIUM_TTS_ENDPOINT,
        model_name="default",
        voice_id=source.get("GRADIUM_VOICE_ID") or DEFAULT_GRADIUM_VOICE_ID,
    )
    session_kwargs: dict[str, object] = {
        "stt": stt,
        "tts": tts,
        "user_away_timeout": resolve_idle_timeout(source),
        "turn_handling": {
            "turn_detection": "stt",
            "endpointing": {"min_delay": endpointing_min_delay},
            "interruption": {"enabled": True, "min_words": 0},
            "preemptive_generation": {"enabled": True, "preemptive_tts": True},
        },
    }
    room_kwargs: dict[str, object] = {
        "close_on_disconnect": True,
        "delete_room_on_close": True,
    }

    if _env_flag(source, "RECEPTIONIST_NOISE_CANCELLATION", default=True):
        try:
            from livekit.plugins import ai_coustics
        except ImportError as exc:
            raise RuntimeError(
                "ai-coustics noise cancellation requires livekit-plugins-ai-coustics. "
                "Install with: pip install -r requirements-voice.txt "
                "(or set RECEPTIONIST_NOISE_CANCELLATION=0)."
            ) from exc

        model_key = (source.get("RECEPTIONIST_AIC_MODEL") or DEFAULT_AIC_MODEL).strip().upper()
        try:
            enhancer_model = getattr(ai_coustics.EnhancerModel, model_key)
        except AttributeError as exc:
            valid = ", ".join(m.name for m in ai_coustics.EnhancerModel)
            raise ValueError(
                f"Unknown RECEPTIONIST_AIC_MODEL={model_key!r}; expected one of: {valid}"
            ) from exc

        enhancer_kwargs: dict[str, object] = {"model": enhancer_model}
        license_key = (source.get("AI_COUSTICS_API_KEY") or "").strip()
        if license_key:
            enhancer_kwargs["auth"] = ai_coustics.Auth.ai_coustics_api(license_key=license_key)

        enhancer = ai_coustics.audio_enhancement(**enhancer_kwargs)
        room_kwargs["audio_input"] = room_io.AudioInputOptions(noise_cancellation=enhancer)

    room_options = room_io.RoomOptions(**room_kwargs)
    return session_kwargs, room_options


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    """Start a Bistro Verbena session (text console by default, or voice with RECEPTIONIST_VOICE=1)."""
    preset = os.environ.get("RECEPTIONIST_PRESET")
    if preset:
        if preset not in ("baseline", "small"):
            raise ValueError("RECEPTIONIST_PRESET must be baseline or small")
        from argparse import Namespace
        from web_app import load_api_key, preset_configs
        config = preset_configs(Namespace(backend=None))[preset]
        client = AsyncOpenAI(base_url=config["base_url"], api_key=load_api_key(config))
        role = config["role"]
        model_name = config["model"]
    else:
        client = AsyncOpenAI(
            base_url=os.environ["RECEPTIONIST_BASE_URL"],
            api_key=os.environ["RECEPTIONIST_API_KEY"],
        )
        role = os.environ.get("RECEPTIONIST_MODEL_ROLE", "student")
        model_name = os.environ["RECEPTIONIST_MODEL"]
    model = make_llm(model_name, client, role=role)
    voice_kwargs, room_options = build_voice_options(os.environ)
    voice_fillers = bool(voice_kwargs) and _env_flag(
        os.environ, "RECEPTIONIST_VOICE_FILLERS", default=True
    )
    session = AgentSession(max_tool_steps=8, llm=model, **voice_kwargs)
    if voice_kwargs and voice_kwargs.get("user_away_timeout") is not None:
        attach_idle_disconnect(session, ctx)
    agent_cls = VoiceReceptionistAgent if voice_kwargs else Agent
    agent = agent_cls(
        instructions=PROMPT,
        tools=make_tools(TOOLS_MOD.init_state(DEFAULT_INITIAL_STATE), voice_fillers=voice_fillers),
    )
    try:
        if voice_kwargs:
            start_kwargs: dict[str, object] = {"agent": agent, "room": ctx.room, "record": False}
            if room_options is not None:
                start_kwargs["room_options"] = room_options
            await session.start(**start_kwargs)
            await session.say(VOICE_GREETING_TEXT, allow_interruptions=True)
        else:
            await session.start(agent=agent, record=False)
    except BaseException:
        await client.close()
        raise

    async def _close() -> None:
        await client.close()

    ctx.add_shutdown_callback(_close)


def _allow_headless_text_console() -> None:
    """Skip LiveKit's audio-device validation for a device-free text console.

    The legacy console validates devices before entering text mode, which imports
    PortAudio even when no audio device is requested. Keep SDK validation for
    audio mode and explicitly selected devices.
    """
    from livekit.agents.cli._legacy import AgentsConsole

    validate = AgentsConsole._validate_device_or_raise

    def validate_if_needed(self, *, input_device, output_device):
        if self.console_mode == "text" and input_device is None and output_device is None:
            return
        return validate(self, input_device=input_device, output_device=output_device)

    AgentsConsole._validate_device_or_raise = validate_if_needed


if __name__ == "__main__":
    _allow_headless_text_console()
    from livekit.agents import cli

    cli.run_app(server)
