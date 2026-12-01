"""The report's main table from the run logs: Avg@16 (%) as mean +- half-range over seeds 0 and 1, and gap closed (%).

    python analysis/results_table.py --out-dir $OUT_DIR [--step 60] [--csv val.csv]

Reads the in-training validations and, for steps without one, the offline evaluations (<run>-val_step<s>). Cells
whose runs are missing stay empty. --csv also writes every validation of every run (the learning curves).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
from configs import CONFIGS, SEED1  # noqa: E402
from run_results import BENCHMARKS, log_path, read_validation  # noqa: E402

BENCHES = tuple(BENCHMARKS.values())
Scores = dict[str, float]


def run_scores(out_dir: Path, run: str) -> dict[int, tuple[str, Scores]]:
    """{step: (source, scores)} of one run."""
    offline = {}
    for d in out_dir.glob(f"{run}-val_step*"):
        vals = read_validation(log_path(out_dir, d.name))
        if vals:
            offline[int(d.name.rsplit("val_step", 1)[1])] = ("offline", vals[max(vals)])
    # step 0 is the untrained student, which the student baseline covers
    training = {s: ("training", v) for s, v in read_validation(log_path(out_dir, run)).items() if s > 0}
    return {**offline, **training}


def baseline(out_dir: Path, name: str, who: str) -> Scores | None:
    vals = read_validation(log_path(out_dir, f"{name}-val_{who}"))
    return vals[max(vals)] if vals else None


def cell(values: list[float], student: float | None, teacher: float | None) -> str:
    if not values:
        return ""
    mean = sum(values) / len(values)
    text = f"{mean:.1f}"
    if len(values) == 2:
        text += f" ± {abs(values[0] - values[1]) / 2:.1f}"
    if student is not None and teacher is not None:
        text += f" ({100 * (mean - student) / (teacher - student):.0f})"
    return text


def table(out_dir: Path, scores: dict[str, dict[int, tuple[str, Scores]]], step: int, baselines: str,
          reproduction: str) -> str:
    student, teacher = (baseline(out_dir, baselines, who) for who in ("student", "teacher"))
    lines = [f"Avg@16 (%) at step {step}, gap closed (%) in parentheses; one seed only where there is no ±", "",
             "| Configuration | Budget | " + " | ".join(BENCHES) + " |", "|---|---|" + "---|" * len(BENCHES)]
    for label, ref in (("Student (step 0)", student), ("Teacher", teacher)):
        if ref:
            lines.append(f"| {label} | | " + " | ".join(f"{ref[b]:.1f}" for b in BENCHES) + " |")

    def row(label: str, budget: str, seeds: list[Scores]) -> str:
        cells = [cell([s[b] for s in seeds], student and student[b], teacher and teacher[b]) for b in BENCHES]
        return f"| {label} | {budget} | " + " | ".join(cells) + " |"

    repro = read_validation(log_path(out_dir, reproduction))
    if repro:
        lines.append(row(f"OPRD, reproduced ({max(repro)} steps)", "K=2000", [repro[max(repro)]]))
    for label, budget, run in CONFIGS:
        seeds = [scores[r][step][1] for r in (run, run + SEED1) if step in scores[r]]
        lines.append(row(label, budget, seeds))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--step", type=int, default=60)
    ap.add_argument("--baselines", default="toksel-baselines", help="run name of the student/teacher baselines")
    ap.add_argument("--reproduction", default="oprd-suffix-k2000", help="run name of the 500-step reproduction")
    ap.add_argument("--csv", type=Path, help="also write every validation of every run")
    args = ap.parse_args()
    if not args.out_dir.is_dir():
        raise SystemExit(f"{args.out_dir} is not a directory")
    scores = {r: run_scores(args.out_dir, r) for _, _, run in CONFIGS for r in (run, run + SEED1)}
    print(table(args.out_dir, scores, args.step, args.baselines, args.reproduction))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run", "step", "source", *BENCHES])
            writer.writerows([run, step, source, *(f"{vals[b]:.2f}" for b in BENCHES)]
                             for run, steps in scores.items() for step, (source, vals) in sorted(steps.items()))


if __name__ == "__main__":
    main()
