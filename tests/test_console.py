"""Checks for LiveKit's headless text-console compatibility workaround."""

import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("livekit"), "LiveKit is optional")
class ConsoleValidationTests(unittest.TestCase):
    def test_only_device_free_text_mode_skips_audio_validation(self):
        import livekit_agent
        from livekit.agents.cli._legacy import AgentsConsole

        with patch.object(AgentsConsole, "_validate_device_or_raise", autospec=True) as original:
            livekit_agent._allow_headless_text_console()
            console = AgentsConsole.get_instance()
            console.console_mode = "text"
            console._validate_device_or_raise(input_device=None, output_device=None)
            original.assert_not_called()

            console._validate_device_or_raise(input_device="mic", output_device=None)
            original.assert_called_once_with(console, input_device="mic", output_device=None)
            original.reset_mock()

            console.console_mode = "audio"
            console._validate_device_or_raise(input_device=None, output_device=None)
            original.assert_called_once_with(console, input_device=None, output_device=None)


if __name__ == "__main__":
    unittest.main()
