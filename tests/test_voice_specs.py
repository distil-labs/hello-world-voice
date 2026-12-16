"""Unit tests for voice-ASR rollout specs and train/test leakage prevention."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "agent"


class VoiceRolloutSpecsTests(unittest.TestCase):
    def test_combined_and_slice_spec_counts_and_zero_leakage(self):
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        import build_voice_specs

        text_tests = [
            json.loads(line)
            for line in (AGENT_DIR / "test_text_rollout_specs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        voice_tests = [
            json.loads(line)
            for line in (AGENT_DIR / "test_voice_rollout_specs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        combined_tests = [
            json.loads(line)
            for line in (AGENT_DIR / "test_rollout_specs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        voice_train = [
            json.loads(line)
            for line in (AGENT_DIR / "train_voice_rollout_specs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        combined_train = [
            json.loads(line)
            for line in (AGENT_DIR / "train_rollout_specs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        self.assertEqual(len(text_tests), 20)
        self.assertEqual(len(voice_tests), 10)
        self.assertEqual(len(combined_tests), 30)
        self.assertEqual(len(voice_train), 20)
        self.assertEqual(len(combined_train), 76)

        test_names, test_phones, test_cids = build_voice_specs._extract_entities(combined_tests)
        vtrain_names, vtrain_phones, vtrain_cids = build_voice_specs._extract_entities(voice_train)
        self.assertFalse(test_names & vtrain_names)
        self.assertFalse(test_phones & vtrain_phones)
        self.assertFalse(test_cids & vtrain_cids)

        for spec in voice_tests + voice_train:
            self.assertEqual(spec["metadata"]["modality"], "voice_asr")
            self.assertIn("spell out phone numbers", spec["user_spec"]["general_user_instructions"])
            self.assertIn("###STOP###", spec["user_spec"]["general_user_instructions"])


if __name__ == "__main__":
    unittest.main()
