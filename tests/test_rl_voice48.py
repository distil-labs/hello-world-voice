"""Unit tests for the 48-spec voice-weighted RL builder and CLI configs."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - system python3 fallback
    yaml = None

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "agent"
CONFIGS_DIR = ROOT / "configs"

sys.path.insert(0, str(ROOT / "scripts"))
import build_rl_voice48  # noqa: E402
import build_voice_specs  # noqa: E402


class RlVoice48BuilderTests(unittest.TestCase):
    def test_build_dataset_outputs_exact_48_specs_and_support_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "rl-voice48"
            summary = build_rl_voice48.build_dataset(
                AGENT_DIR,
                CONFIGS_DIR / "rl_voice48.yaml",
                out_dir,
            )

            self.assertEqual(summary["total_specs"], 48)
            self.assertEqual(summary["text_specs"], 28)
            self.assertEqual(summary["voice_specs"], 20)

            for filename in (
                "train_rollout_specs.jsonl",
                "train.jsonl",
                "tools.py",
                "job_description.json",
                "test_rollout_specs.jsonl",
                "config.yaml",
            ):
                self.assertTrue((out_dir / filename).is_file(), f"Missing {filename}")

            built_specs = build_rl_voice48.load_jsonl_specs(
                out_dir / "train_rollout_specs.jsonl"
            )
            self.assertEqual(len(built_specs), 48)

            text_specs = [
                spec
                for spec in built_specs
                if spec.get("metadata", {}).get("modality") != "voice_asr"
            ]
            voice_specs = [
                spec
                for spec in built_specs
                if spec.get("metadata", {}).get("modality") == "voice_asr"
            ]
            self.assertEqual(len(text_specs), 28)
            self.assertEqual(len(voice_specs), 20)
            self.assertEqual(
                tuple(spec["metadata"]["case_id"] for spec in text_specs),
                build_rl_voice48.TEXT_ANCHOR_CASE_IDS,
            )

            test_specs = build_rl_voice48.load_jsonl_specs(
                AGENT_DIR / "test_rollout_specs.jsonl"
            )
            test_names, test_phones, test_cids = build_voice_specs._extract_entities(
                test_specs
            )
            rl_names, rl_phones, rl_cids = build_voice_specs._extract_entities(
                built_specs
            )
            self.assertFalse(test_names & rl_names)
            self.assertFalse(test_phones & rl_phones)
            self.assertFalse(test_cids & rl_cids)


@unittest.skipUnless(yaml is not None, "PyYAML not installed")
class ReproConfigTests(unittest.TestCase):
    def _load_config(self, filename: str) -> dict:
        return yaml.safe_load((CONFIGS_DIR / filename).read_text(encoding="utf-8"))

    def test_common_invariants_across_all_repro_configs(self):
        for filename in (
            "sft_voice.yaml",
            "sft_voice_50usd.yaml",
            "sft_train.yaml",
            "rl_voice48.yaml",
        ):
            cfg = self._load_config(filename)
            self.assertIs(cfg["base"]["enable_thinking"], False, filename)
            self.assertIs(cfg["tuning"]["use_qlora"], False, filename)
            self.assertEqual(cfg["tuning"]["rlvr_dataset_size"], 0, filename)
            self.assertEqual(cfg["rollouts"]["max_total_turns"], 16, filename)

    def test_sft_voice_configs(self):
        for filename, expected_target in (
            ("sft_voice.yaml", 16),
            ("sft_voice_50usd.yaml", 10),
        ):
            cfg = self._load_config(filename)
            self.assertEqual(cfg["synthgen"]["train_generation_target"], expected_target)
            instructions = cfg["rollouts"]["general_user_simulator_instructions"]
            self.assertIn("LIVE PHONE CALLER", instructions)
            self.assertNotIn("###STOP###", instructions)

    def test_sft_train_config(self):
        cfg = self._load_config("sft_train.yaml")
        self.assertIs(cfg["base"]["should_expand_dataset"], False)
        self.assertNotIn("general_user_simulator_instructions", cfg["rollouts"])

    def test_rl_voice48_config(self):
        cfg = self._load_config("rl_voice48.yaml")
        rl_cfg = cfg["rollout_rl"]
        self.assertAlmostEqual(rl_cfg["learning_rate"], 2.5e-6)
        self.assertEqual(rl_cfg["num_train_epochs"], 1)
        self.assertEqual(rl_cfg["num_generations"], 8)
        self.assertNotIn("general_user_simulator_instructions", cfg["rollouts"])
        reward_fn = rl_cfg["llm_reward_function"]
        for score_tag in (
            "<score>1.0</score>",
            "<score>0.25</score>",
            "<score>0.1</score>",
            "<score>0.0</score>",
        ):
            self.assertIn(score_tag, reward_fn)


if __name__ == "__main__":
    unittest.main()
