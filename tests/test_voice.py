"""Unit tests for optional Gradium + ai-coustics voice pipeline configuration."""

import importlib.util
import unittest

HAS_LIVEKIT = importlib.util.find_spec("livekit") is not None
HAS_VOICE_PLUGINS = (
    HAS_LIVEKIT
    and importlib.util.find_spec("livekit.plugins.gradium") is not None
    and importlib.util.find_spec("livekit.plugins.ai_coustics") is not None
)


@unittest.skipUnless(HAS_LIVEKIT, "LiveKit is optional")
class VoiceDefaultModeTests(unittest.TestCase):
    def test_text_default_returns_empty_options_without_voice_plugins(self):
        import livekit_agent

        session_kwargs, room_options = livekit_agent.build_voice_options({})
        self.assertEqual(session_kwargs, {})
        self.assertIsNone(room_options)

    def test_explicit_zero_keeps_voice_disabled(self):
        import livekit_agent

        session_kwargs, room_options = livekit_agent.build_voice_options(
            {"RECEPTIONIST_VOICE": "0", "GRADIUM_API_KEY": "unused"}
        )
        self.assertEqual(session_kwargs, {})
        self.assertIsNone(room_options)


@unittest.skipUnless(HAS_VOICE_PLUGINS, "Optional voice plugins are not installed")
class VoicePluginConfigTests(unittest.TestCase):
    def test_voice_mode_wires_gradium_and_ai_coustics_with_livekit_cloud_auth(self):
        import livekit_agent
        from livekit.plugins import gradium

        session_kwargs, room_options = livekit_agent.build_voice_options(
            {"RECEPTIONIST_VOICE": "1", "GRADIUM_API_KEY": "test-key"}
        )
        self.assertIsInstance(session_kwargs["stt"], gradium.STT)
        self.assertIsInstance(session_kwargs["tts"], gradium.TTS)
        self.assertNotIn("vad", session_kwargs)
        self.assertEqual(session_kwargs["stt"]._opts.vad_bucket, 2)
        self.assertEqual(session_kwargs["stt"]._opts.vad_threshold, 0.9)
        self.assertEqual(session_kwargs["stt"]._opts.vad_confirm_steps, 4)
        self.assertEqual(session_kwargs["turn_handling"]["turn_detection"], "stt")
        self.assertEqual(session_kwargs["turn_handling"]["endpointing"]["min_delay"], 0.6)
        self.assertTrue(session_kwargs["turn_handling"]["interruption"]["enabled"])
        self.assertTrue(session_kwargs["turn_handling"]["preemptive_generation"]["enabled"])
        self.assertTrue(session_kwargs["turn_handling"]["preemptive_generation"]["preemptive_tts"])
        self.assertIsNotNone(room_options)
        self.assertIsNotNone(room_options.audio_input.noise_cancellation)

    def test_voice_mode_supports_explicit_ai_coustics_license_key(self):
        import livekit_agent

        session_kwargs, room_options = livekit_agent.build_voice_options(
            {
                "RECEPTIONIST_VOICE": "true",
                "GRADIUM_API_KEY": "test-key",
                "AI_COUSTICS_API_KEY": "test-aic-license",
                "RECEPTIONIST_AIC_MODEL": "QUAIL_L",
                "GRADIUM_VAD_BUCKET": "0",
                "GRADIUM_VAD_THRESHOLD": "0.5",
                "GRADIUM_VAD_CONFIRM_STEPS": "0",
                "RECEPTIONIST_ENDPOINTING_MIN_DELAY": "0.3",
            }
        )
        self.assertEqual(session_kwargs["stt"]._opts.vad_bucket, 0)
        self.assertEqual(session_kwargs["stt"]._opts.vad_threshold, 0.5)
        self.assertEqual(session_kwargs["stt"]._opts.vad_confirm_steps, 0)
        self.assertEqual(session_kwargs["turn_handling"]["endpointing"]["min_delay"], 0.3)
        self.assertIsNotNone(room_options)
        self.assertIsNotNone(room_options.audio_input.noise_cancellation)

    def test_noise_cancellation_can_be_disabled(self):
        import livekit_agent
        from livekit.agents import NOT_GIVEN

        session_kwargs, room_options = livekit_agent.build_voice_options(
            {
                "RECEPTIONIST_VOICE": "1",
                "GRADIUM_API_KEY": "test-key",
                "RECEPTIONIST_NOISE_CANCELLATION": "0",
            }
        )
        self.assertNotIn("vad", session_kwargs)
        self.assertEqual(session_kwargs["user_away_timeout"], 120.0)
        self.assertIsNotNone(room_options)
        self.assertIs(room_options.audio_input, NOT_GIVEN)
        self.assertTrue(room_options.close_on_disconnect)
        self.assertTrue(room_options.delete_room_on_close)

    def test_idle_timeout_config_and_away_disconnect_hook(self):
        import livekit_agent
        from types import SimpleNamespace

        kw_custom, ro_custom = livekit_agent.build_voice_options(
            {
                "RECEPTIONIST_VOICE": "1",
                "GRADIUM_API_KEY": "test-key",
                "RECEPTIONIST_NOISE_CANCELLATION": "0",
                "RECEPTIONIST_IDLE_TIMEOUT": "45",
            }
        )
        self.assertEqual(kw_custom["user_away_timeout"], 45.0)
        self.assertTrue(ro_custom.delete_room_on_close)

        kw_disabled, _ = livekit_agent.build_voice_options(
            {
                "RECEPTIONIST_VOICE": "1",
                "GRADIUM_API_KEY": "test-key",
                "RECEPTIONIST_NOISE_CANCELLATION": "0",
                "RECEPTIONIST_IDLE_TIMEOUT": "0",
            }
        )
        self.assertIsNone(kw_disabled["user_away_timeout"])

        handlers = {}
        events = []

        class FakeSession:
            def on(self, name):
                def _wrap(fn):
                    handlers[name] = fn
                    return fn

                return _wrap

            def shutdown(self, *, drain=True):
                events.append(("session.shutdown", drain))

        class FakeCtx:
            def shutdown(self, *, reason=""):
                events.append(("ctx.shutdown", reason))

        livekit_agent.attach_idle_disconnect(
            FakeSession(),
            FakeCtx(),
            on_idle=lambda: events.append(("on_idle",)),
        )
        handlers["user_state_changed"](SimpleNamespace(new_state="listening"))
        self.assertEqual(events, [])
        handlers["user_state_changed"](SimpleNamespace(new_state="away"))
        self.assertEqual(
            events,
            [("on_idle",), ("session.shutdown", False), ("ctx.shutdown", "idle timeout")],
        )

    def test_invalid_ai_coustics_model_raises_value_error(self):
        import livekit_agent

        with self.assertRaises(ValueError):
            livekit_agent.build_voice_options(
                {
                    "RECEPTIONIST_VOICE": "1",
                    "GRADIUM_API_KEY": "test-key",
                    "RECEPTIONIST_AIC_MODEL": "NOT_A_REAL_MODEL",
                }
            )

    def test_voice_tool_fillers_speak_without_polluting_chat_context(self):
        import asyncio
        from types import SimpleNamespace
        import livekit_agent

        calls = []

        class FakeSession:
            def say(self, text, **kwargs):
                calls.append((text, kwargs))

        state = livekit_agent.TOOLS_MOD.init_state(livekit_agent.DEFAULT_INITIAL_STATE)
        tools = livekit_agent.make_tools(state, voice_fillers=True)
        check_tool = next(t for t in tools if t.info.name == "check_availability")
        create_tool = next(t for t in tools if t.info.name == "create_reservation")
        turn_1_ctx = SimpleNamespace(
            session=FakeSession(), speech_handle=SimpleNamespace(id="speech_1")
        )
        result = asyncio.run(
            check_tool(
                {"date": "2026-05-20", "time": "19:00", "party_size": 2},
                turn_1_ctx,
            )
        )
        self.assertIn('"available": true', result)
        # Second chained tool in the same speech turn must not play a second filler.
        asyncio.run(
            create_tool(
                {
                    "guest_name": "Samira Patel",
                    "phone": "555-0199",
                    "date": "2026-05-20",
                    "time": "19:00",
                    "party_size": 2,
                },
                turn_1_ctx,
            )
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], livekit_agent.VOICE_TOOL_FILLERS["check_availability"])
        self.assertFalse(calls[0][1]["add_to_chat_ctx"])

        # A new speech turn may play a filler again.
        turn_2_ctx = SimpleNamespace(
            session=FakeSession(), speech_handle=SimpleNamespace(id="speech_2")
        )
        asyncio.run(
            check_tool(
                {"date": "2026-05-20", "time": "19:00", "party_size": 2},
                turn_2_ctx,
            )
        )
        self.assertEqual(len(calls), 2)

        text_tools = livekit_agent.make_tools(state, voice_fillers=False)
        text_check = next(t for t in text_tools if t.info.name == "check_availability")
        calls.clear()
        asyncio.run(
            text_check(
                {"date": "2026-05-20", "time": "19:00", "party_size": 2},
                turn_1_ctx,
            )
        )
        self.assertEqual(calls, [])

    def test_format_spoken_numbers_spells_phones_and_ids_digit_by_digit(self):
        import livekit_agent

        self.assertEqual(
            livekit_agent.format_spoken_numbers("Phone 1234567."),
            "Phone one two three, four five six seven.",
        )
        self.assertEqual(
            livekit_agent.format_spoken_numbers("with contact number 1234567890—shall I book it?"),
            "with contact number one two three, four five six, seven eight nine zero—shall I book it?",
        )
        self.assertEqual(
            livekit_agent.format_spoken_numbers("Reach us at 555-0142 or (415) 555-0142."),
            "Reach us at five five five, zero one four two or four one five, five five five, zero one four two.",
        )
        self.assertEqual(
            livekit_agent.format_spoken_numbers("Call +1 415-555-0142."),
            "Call plus one, four one five, five five five, zero one four two.",
        )
        self.assertEqual(
            livekit_agent.format_spoken_numbers("Your ID is VB-03B8."),
            "Your ID is V B, zero three B eight.",
        )
        # Non-phone numbers, times, and ISO dates stay untouched.
        self.assertEqual(
            livekit_agent.format_spoken_numbers(
                "Table for 2 guests on 2026-05-14 (May 12) at 7:00 p.m."
            ),
            "Table for 2 guests on 2026-05-14 (May 12) at 7:00 p.m.",
        )

    def test_format_tts_stream_handles_split_number_and_id_chunks(self):
        import asyncio
        import livekit_agent

        async def _collect(chunks):
            async def _gen():
                for ch in chunks:
                    yield ch

            out = []
            async for piece in livekit_agent.format_tts_stream(_gen()):
                out.append(piece)
            return "".join(out)

        self.assertEqual(
            asyncio.run(_collect(["with number ", "1234", "5678", "90", "—shall I book it?"])),
            "with number one two three, four five six, seven eight nine zero—shall I book it?",
        )
        self.assertEqual(
            asyncio.run(_collect(["ID is ", "VB", "-", "03B8", "."])),
            "ID is V B, zero three B eight.",
        )


if __name__ == "__main__":
    unittest.main()
