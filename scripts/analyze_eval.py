#!/usr/bin/env python3
"""Compare candidate rollout evaluation predictions against a baseline (default: SFT 4c4cf01a)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_scores(path: Path) -> dict[str, dict]:
    """Load rollout prediction rows keyed by spec metadata ``case_id``."""
    rows: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        case_id = row["rollout"]["spec"]["metadata"]["case_id"]
        rows[case_id] = row
    return rows


def mcnemar_exact_p(b: int, c: int) -> float:
    """Compute two-sided exact McNemar p-value from discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_delta_ci(diffs: list[float]) -> tuple[float, float, float]:
    """Return mean paired difference and 95% normal-approximation confidence interval."""
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / max(1, n - 1)
    se = math.sqrt(var / n)
    return mean, mean - 1.96 * se, mean + 1.96 * se


def compare_evals(cand_path: Path, baseline_path: Path, label: str) -> None:
    """Print summary pass rate, paired delta vs baseline, McNemar p-value, and per-case flips."""
    baseline = load_scores(baseline_path)
    cand = load_scores(cand_path)

    all_cids = sorted(set(baseline) | set(cand))
    n = len(cand)
    passed = sum(int(r["rollout-goal-reached"]) for r in cand.values())
    p_hat = passed / n
    se = math.sqrt(p_hat * (1.0 - p_hat) / n)

    base_passed = sum(int(r["rollout-goal-reached"]) for r in baseline.values())
    base_rate = base_passed / len(baseline)

    b = 0  # baseline=1, cand=0
    c = 0  # baseline=0, cand=1
    diffs: list[float] = []
    flips_up: list[str] = []
    flips_down: list[str] = []
    still_fail: list[str] = []

    for cid in all_cids:
        b_val = int(baseline[cid]["rollout-goal-reached"]) if cid in baseline else 0
        c_val = int(cand[cid]["rollout-goal-reached"]) if cid in cand else 0
        diffs.append(c_val - b_val)
        if b_val == 1 and c_val == 0:
            b += 1
            flips_down.append(cid)
        elif b_val == 0 and c_val == 1:
            c += 1
            flips_up.append(cid)
        elif b_val == 0 and c_val == 0:
            still_fail.append(cid)

    delta, ci_lo, ci_hi = paired_delta_ci(diffs)
    pval = mcnemar_exact_p(b, c)

    print(f"=== {label} ({cand_path.name}) ===")
    print(f"Score: {passed}/{n} ({p_hat * 100:.1f}% ± {se * 100:.1f}%)")
    print(
        f"Paired delta vs baseline ({base_passed}/{len(baseline)} = {base_rate * 100:.1f}%): "
        f"{delta * 100:+.1f} pts (95% CI [{ci_lo * 100:+.1f}, {ci_hi * 100:+.1f}] pts)"
    )
    print(f"Discordant pairs: +{c} fixed / -{b} regressed | exact McNemar p = {pval:.4f}")
    print(f"Fixed vs baseline: {flips_up}")
    print(f"Regressed vs baseline: {flips_down}")
    print(f"Still failing (both 0): {still_fail}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Compare candidate rollout predictions JSONL against a baseline JSONL."
    )
    parser.add_argument("candidate", type=Path, help="Path to candidate predictions JSONL")
    parser.add_argument(
        "label",
        nargs="?",
        default=None,
        help="Optional label for report output (defaults to candidate filename stem)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Path to baseline predictions JSONL (default: preds_sft_4c4cf01a.jsonl next to candidate)",
    )
    return parser.parse_args()


def main() -> None:
    """Run CLI comparison."""
    args = parse_args()
    cand_path = args.candidate
    baseline_path = args.baseline or (cand_path.parent / "preds_sft_4c4cf01a.jsonl")
    label = args.label or cand_path.stem
    compare_evals(cand_path, baseline_path, label)


if __name__ == "__main__":
    main()
