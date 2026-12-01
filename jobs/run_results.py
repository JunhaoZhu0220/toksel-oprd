"""One run's Avg@16 next to the student and the teacher: <run>/results.md and the run's wandb summary."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

# validation data_source in the logs -> benchmark; the 83-problem AIMO validation set is logged as AMC23
BENCHMARKS = {"AIME24": "AIME 2024", "AIME25": "AIME 2025", "AMC23": "AMC"}
REPORTED = {  # OPRD paper, Table 2, Avg@16 (%)
    "Teacher, reported by OPRD": (50.8, 35.6, 79.5),
    "Student, reported by OPRD": (32.9, 21.9, 62.2),
    "OPRD-Vanilla, reported by OPRD": (49.8, 34.6, 79.1),
}
STEP_LINE = re.compile(r" - Step (\d+): (.*)$")
METRIC = re.compile(r"'val-core/([^/']+)/acc/mean@16': (?:np\.float64\()?([0-9.eE+-]+)")


def log_path(out_dir: Path, run: str) -> Path:
    return out_dir / run / "logs" / "terminal" / f"{run}.log"


def read_validation(log_file: Path) -> dict[int, dict[str, float]]:
    """{step: {benchmark: Avg@16 in %}} for every step that has all three benchmarks."""
    if not log_file.exists():
        return {}
    out: dict[int, dict[str, float]] = {}
    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        m = STEP_LINE.search(line)
        if not m:
            continue
        values = {BENCHMARKS[k]: 100 * float(v) for k, v in METRIC.findall(m.group(2)) if k in BENCHMARKS}
        if len(values) == len(BENCHMARKS):
            # a step logged again after a requeue keeps the last value
            out[int(m.group(1))] = {name: values[name] for name in BENCHMARKS.values()}
    return out


def collect(out_dir: Path, name: str, mode: str, baseline_name: str) -> tuple[list[list], dict[str, float]]:
    rows = [[label, *scores] for label, scores in REPORTED.items()]
    summary: dict[str, float] = {}
    for who in ("teacher", "student"):
        vals = read_validation(log_path(out_dir, f"{baseline_name}-val_{who}"))
        if vals:
            scores = vals[max(vals)]
            rows.append([f"{who.capitalize()}, our evaluation", *(round(v, 1) for v in scores.values())])
            summary.update({f"baseline/{who}/{k}": v for k, v in scores.items()})
    vals = read_validation(log_path(out_dir, name)) if mode == "final" else {}
    if vals:
        last = max(vals)
        rows.append([f"{name}, step {last}", *(round(v, 1) for v in vals[last].values())])
        summary.update({f"final/step{last}/{k}": v for k, v in vals[last].items()})
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baselines", "final"])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--baseline-name", help="run whose val_only baselines to read (default: --name)")
    args = parser.parse_args()

    columns = ["model", *BENCHMARKS.values()]
    rows, summary = collect(args.out_dir, args.name, args.mode, args.baseline_name or args.name)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    table_md = "\n".join(lines)
    print(table_md)
    (args.out_dir / args.name).mkdir(parents=True, exist_ok=True)
    (args.out_dir / args.name / "results.md").write_text(f"Avg@16 (%), {args.mode}\n\n{table_md}\n")
    if args.no_wandb:
        return

    import wandb

    run = wandb.init(
        entity=os.environ.get("WANDB_ENTITY"),
        project=os.environ.get("WANDB_PROJECT"),
        id=args.name,
        name=args.name,
        resume="allow",
    )
    run.log({f"results/{args.mode}": wandb.Table(columns=columns, data=rows)})
    run.summary.update(summary)
    run.finish()


if __name__ == "__main__":
    main()
