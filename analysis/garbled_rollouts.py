"""Share of training rollouts (%) that contain garbled text, per 10-step window (seed 0 / seed 1), from the saved
rollouts <run>/rollouts/<step>.jsonl.

    python analysis/garbled_rollouts.py --out-dir $OUT_DIR

A rollout counts as garbled if some 600-character window (stride 200) contains at least four of seven scripts. This
is a heuristic, not a manual label.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from configs import CONFIGS, SEED1

SCRIPTS = tuple(re.compile(f"[{lo}-{hi}]") for lo, hi in (
    ("一", "鿿"),  # Chinese characters
    ("぀", "ヿ"),  # Japanese kana
    ("가", "힯"),  # Hangul
    ("฀", "๿"),  # Thai
    ("֐", "׿"),  # Hebrew
    ("؀", "ۿ"),  # Arabic
    ("Ѐ", "ӿ"),  # Cyrillic
))
WINDOW_CHARS, STRIDE_CHARS, MIN_SCRIPTS = 600, 200, 4
STEP_WINDOWS = ((1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60))


def is_garbled(text: str) -> bool:
    starts = range(0, max(1, len(text) - WINDOW_CHARS + 1), STRIDE_CHARS)
    return any(sum(bool(s.search(text[a:a + WINDOW_CHARS])) for s in SCRIPTS) >= MIN_SCRIPTS for a in starts)


def garbled_share(rollout_dir: Path, first: int, last: int) -> float | None:
    """Percentage over steps first..last; None if any of their files is missing."""
    paths = [rollout_dir / f"{step}.jsonl" for step in range(first, last + 1)]
    if not all(p.exists() for p in paths):
        return None
    flags = [is_garbled(json.loads(line)["output"])
             for p in paths for line in p.read_text(encoding="utf-8").split("\n") if line.strip()]
    return 100 * sum(flags) / len(flags)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    if not args.out_dir.is_dir():
        raise SystemExit(f"{args.out_dir} is not a directory")
    print("| Configuration | Budget | " + " | ".join(f"{a}-{b}" for a, b in STEP_WINDOWS) + " |")
    print("|---|---|" + "---|" * len(STEP_WINDOWS))
    for label, budget, run in CONFIGS:
        cells = []
        for first, last in STEP_WINDOWS:
            shares = [garbled_share(args.out_dir / r / "rollouts", first, last) for r in (run, run + SEED1)]
            cells.append(" / ".join("-" if s is None else f"{s:.0f}" for s in shares))
        print(f"| {label} | {budget} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
