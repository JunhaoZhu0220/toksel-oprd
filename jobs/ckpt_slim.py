"""Keep the HF weights of every saved checkpoint, but the full training state only of the newest ones.

    python jobs/ckpt_slim.py --ckpt-dir <run>/checkpoints [--keep-full 2] [--keep-hf-every 1] [--interval 300] [--once]
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path


def slim_once(ckpt_dir: Path, keep_full: int, keep_hf_every: int = 1) -> list[int]:
    """Slim every finished checkpoint but the newest keep_full (deleting those whose step is not a multiple of
    keep_hf_every); return the steps slimmed or deleted now."""
    latest_file = ckpt_dir / "latest_checkpointed_iteration.txt"
    if not latest_file.exists():
        return []
    latest = int(latest_file.read_text().strip())
    done = sorted(int(d.name.rsplit("_", 1)[1]) for d in ckpt_dir.glob("global_step_*")
                  if int(d.name.rsplit("_", 1)[1]) <= latest)
    slimmed = []
    for step in done[:-keep_full] if keep_full > 0 else done:
        d = ckpt_dir / f"global_step_{step}"
        if keep_hf_every > 1 and step % keep_hf_every != 0 and step != latest:
            shutil.rmtree(d)  # a resume-only checkpoint, superseded by newer ones
            slimmed.append(step)
            continue
        if (d / "SLIM").exists() or not (d / "actor" / "huggingface" / "config.json").exists():
            continue  # already slim, or no HF weights to keep (never delete the only copy)
        for f in (d / "actor").iterdir():
            if f.name != "huggingface":
                shutil.rmtree(f) if f.is_dir() else f.unlink()
        (d / "SLIM").write_text("training state removed by jobs/ckpt_slim.py; actor/huggingface kept\n")
        slimmed.append(step)
    return slimmed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--keep-full", type=int, default=2)
    ap.add_argument("--keep-hf-every", type=int, default=1)
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    while True:
        if a.keep_full < 1:
            raise SystemExit("--keep-full must be >= 1: resuming needs the newest full checkpoint")
        if slimmed := slim_once(a.ckpt_dir, a.keep_full, a.keep_hf_every):
            print(f"{time.strftime('%H:%M:%S')} slimmed {slimmed}", flush=True)
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
