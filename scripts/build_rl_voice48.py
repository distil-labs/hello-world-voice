#!/usr/bin/env python3
"""Build the deterministic 48-spec voice-weighted Rollout RL dataset.

Combines 28 curated text replay anchors from `agent/train_rollout_specs.jsonl`
with all 20 voice-ASR training specs (total 48 specs, ~42% voice-weighted)
and packages the resulting upload directory with `configs/rl_voice48.yaml`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

TEXT_ANCHOR_CASE_IDS: tuple[str, ...] = (
    "rl_happy_path_01",
    "rl_happy_path_02",
    "rl_happy_path_03",
    "rl_missing_info_01",
    "rl_missing_info_02",
    "rl_slot_full_01",
    "rl_slot_full_02",
    "rl_allergy_clean_01",
    "rl_allergy_clean_03",
    "rl_reschedule_01",
    "rl_reschedule_02",
    "rl_reschedule_03",
    "rl_notes_preserve_01",
    "rl_notes_preserve_02",
    "rl_notes_preserve_03",
    "rl_notes_preserve_04",
    "rl_lookup_cancel_01",
    "rl_lookup_cancel_02",
    "rl_ambiguous_privacy_01",
    "rl_hours_monday_refusal_01",
    "rl_card_out_of_scope_01",
    "rl_cancelled_rebook_01",
    "rl_phone_mismatch_01",
    "rl_phone_mismatch_02",
    "rl_headcount_refuse_01",
    "rl_headcount_refuse_02",
    "rl_duplicate_pivot_01",
    "rl_confirm_hesitate_01",
)

EXPECTED_TOTAL_SPECS = 48
EXPECTED_VOICE_SPECS = 20

REQUIRED_AGENT_FILES: tuple[str, ...] = (
    "tools.py",
    "job_description.json",
    "test_rollout_specs.jsonl",
    # Including `train.jsonl` gives Distil's token pricer actual conversation
    # lengths (~4.1k tok/spec -> ~$3.44) instead of falling back to the
    # conservative default estimate (~9.6k tok/spec -> $8.05).
    "train.jsonl",
)

OPTIONAL_AGENT_FILES: tuple[str, ...] = ("turn_by_turn_train.jsonl",)


def load_jsonl_specs(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL rollout specs from ``path``."""
    specs: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            specs.append(json.loads(line))
    return specs


def select_voice48_specs(all_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the 28 text anchor specs and all 20 voice-ASR specs in order."""
    by_case_id: dict[str, dict[str, Any]] = {}
    voice_specs: list[dict[str, Any]] = []
    for spec in all_specs:
        meta = spec.get("metadata", {})
        case_id = meta.get("case_id")
        if case_id:
            if case_id in by_case_id:
                raise ValueError(f"Duplicate case_id in source specs: {case_id}")
            by_case_id[case_id] = spec
        if meta.get("modality") == "voice_asr":
            voice_specs.append(spec)

    missing_ids = [cid for cid in TEXT_ANCHOR_CASE_IDS if cid not in by_case_id]
    if missing_ids:
        raise ValueError(f"Missing text anchor case_ids: {missing_ids}")

    text_specs = [by_case_id[cid] for cid in TEXT_ANCHOR_CASE_IDS]
    if len(voice_specs) != EXPECTED_VOICE_SPECS:
        raise ValueError(
            f"Expected {EXPECTED_VOICE_SPECS} voice_asr specs, found {len(voice_specs)}"
        )

    selected = text_specs + voice_specs
    if len(selected) != EXPECTED_TOTAL_SPECS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_SPECS} total specs, got {len(selected)}"
        )
    return selected


def write_jsonl_specs(path: Path, specs: list[dict[str, Any]]) -> None:
    """Write rollout specs as UTF-8 JSONL."""
    content = "\n".join(json.dumps(spec, ensure_ascii=False) for spec in specs) + "\n"
    path.write_text(content, encoding="utf-8")


def copy_support_files(agent_dir: Path, config_path: Path, out_dir: Path) -> None:
    """Copy required agent artifacts, optional SFT trace data, and RL config."""
    for filename in REQUIRED_AGENT_FILES:
        src = agent_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"Required agent file missing: {src}")
        shutil.copy2(src, out_dir / filename)

    for filename in OPTIONAL_AGENT_FILES:
        src = agent_dir / filename
        if src.is_file():
            shutil.copy2(src, out_dir / filename)

    if not config_path.is_file():
        raise FileNotFoundError(f"RL config file missing: {config_path}")
    shutil.copy2(config_path, out_dir / "config.yaml")


def build_dataset(agent_dir: Path, config_path: Path, out_dir: Path) -> dict[str, Any]:
    """Assemble the 48-spec RL upload folder and return summary counts."""
    specs_path = agent_dir / "train_rollout_specs.jsonl"
    if not specs_path.is_file():
        raise FileNotFoundError(f"Training rollout specs missing: {specs_path}")

    all_specs = load_jsonl_specs(specs_path)
    selected_specs = select_voice48_specs(all_specs)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl_specs(out_dir / "train_rollout_specs.jsonl", selected_specs)
    copy_support_files(agent_dir, config_path, out_dir)

    voice_count = sum(
        1
        for spec in selected_specs
        if spec.get("metadata", {}).get("modality") == "voice_asr"
    )
    return {
        "out_dir": out_dir,
        "total_specs": len(selected_specs),
        "text_specs": len(selected_specs) - voice_count,
        "voice_specs": voice_count,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building the 48-spec RL upload directory."""
    parser = argparse.ArgumentParser(
        description="Build the deterministic 48-spec voice-weighted RL dataset."
    )
    parser.add_argument(
        "--agent-dir",
        type=Path,
        default=REPO / "agent",
        help="Path to the source agent directory (default: agent/).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO / "configs" / "rl_voice48.yaml",
        help="Path to the RL YAML config (default: configs/rl_voice48.yaml).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "work" / "rl-voice48",
        help="Output upload directory (default: work/rl-voice48).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    summary = build_dataset(args.agent_dir, args.config, args.out)
    print(
        f"Built {summary['total_specs']} RL specs "
        f"({summary['text_specs']} text + {summary['voice_specs']} voice_asr) "
        f"in {summary['out_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
