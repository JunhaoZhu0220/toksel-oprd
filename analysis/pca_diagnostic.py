"""How much of the student-teacher hidden-state gap each projection keeps.

    python analysis/pca_diagnostic.py --teacher T --student S --fit-rollouts FIT.jsonl --heldout-rollouts HELD.jsonl
        --out-dir DIR [--ranks 8,16,18,32,64,128,140,256] [--r-max 256] [--seed 0] [--limit N] [--bases F ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "token_selection"))
import projection_basis as pb  # noqa: E402

MAX_LEN = 18432  # max prompt 2,048 + max response 16,384, as in training
DEFAULT_RANKS = (8, 16, 18, 32, 64, 128, 140, 256)
ORACLE = "oracle"  # measured only: the held-out gap moment's own top eigenvectors (no basis file)


def load_rollouts(path: str, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def tokenize_rollout(tokenizer, row: dict, max_len: int = MAX_LEN) -> tuple[list[int], range, bool]:
    """Prompt ids (with BOS) + response ids, the response positions, and whether the response was cut to max_len."""
    prompt = tokenizer(row["input"], add_special_tokens=True).input_ids
    response = tokenizer(row["output"], add_special_tokens=False).input_ids
    room = max(max_len - len(prompt), 0)
    truncated = len(response) > room
    response = response[:room]
    return prompt + response, range(len(prompt), len(prompt) + len(response)), truncated


@torch.no_grad()
def response_states(model, ids: list[int], positions: range, layers: list[int]) -> torch.Tensor:
    """float32 hidden states (L, n, D) of hidden_states[l] for l in layers at the response positions."""
    device = next(model.parameters()).device
    body = getattr(model, "model", model)  # the decoder stack: no LM head, no logits
    out = body(input_ids=torch.tensor([ids], device=device), output_hidden_states=True, use_cache=False)
    return torch.stack([out.hidden_states[l][0, positions.start:positions.stop].float() for l in layers])


def accumulate(teacher, student, tokenizer, rows: list[dict], layers: list[int], d: int) -> tuple:
    """Teacher-state and gap moments over the rollouts, plus counts."""
    teacher_acc, gap_acc = pb.MomentAccumulator(len(layers), d), pb.MomentAccumulator(len(layers), d)
    stats = {"rollouts": 0, "positions": 0, "truncated": 0, "empty": 0}
    for row in rows:
        ids, positions, truncated = tokenize_rollout(tokenizer, row)
        stats["truncated"] += int(truncated)
        if len(positions) == 0:
            stats["empty"] += 1
            continue
        h_t = response_states(teacher, ids, positions, layers)
        h_s = response_states(student, ids, positions, layers)
        teacher_acc.update(h_t)
        gap_acc.update(h_s - h_t)
        stats["rollouts"] += 1
        stats["positions"] += len(positions)
    return teacher_acc, gap_acc, stats


def fit_and_save(teacher_acc, gap_acc, out_dir: str, r_max: int, seed: int, layers: list[int], source: dict) -> list:
    """Fit the three bases, save them, and return their file paths."""
    os.makedirs(out_dir, exist_ok=True)
    pca, pca_vals = pb.top_eigvecs(teacher_acc.covariance(), r_max)
    gap, gap_vals = pb.top_eigvecs(gap_acc.second_moment(), r_max)
    rand = pb.random_orthonormal(len(layers), teacher_acc.d, r_max, seed)
    specs = {
        "teacher_pca": dict(basis=pca, eigvals=pca_vals, mean=teacher_acc.mean(), seed=None),
        "gap_pca": dict(basis=gap, eigvals=gap_vals, mean=None, seed=None),
        "random": dict(basis=rand, eigvals=None, mean=None, seed=seed),
    }
    paths = []
    for kind, spec in specs.items():
        path = os.path.join(out_dir, f"basis_{kind}.pt")
        pb.save_basis(path, kind=kind, layers=layers, source=source, **spec)
        paths.append(path)
    return paths


def measure(bases: dict, teacher_acc, gap_acc, ranks: list[int], layers: list[int]) -> list[dict]:
    """Per kind, r and layer: the share of held-out gap energy and teacher variance kept, plus the layer's total gap
    energy and teacher variance (the weights of the pooled share). Adds ORACLE: the top eigenvectors of the held-out
    gap moment itself, the most any r-dimensional projection can keep there."""
    gap_moment, teacher_cov = gap_acc.second_moment(), teacher_acc.covariance()
    gap_energy = torch.diagonal(gap_moment, dim1=-2, dim2=-1).sum(-1).tolist()
    teacher_var = torch.diagonal(teacher_cov, dim1=-2, dim2=-1).sum(-1).tolist()
    oracle, _ = pb.top_eigvecs(gap_moment, max(ranks))
    rows = []
    for kind, basis in {**bases, ORACLE: oracle}.items():
        for r in ranks:
            if r > basis.shape[-1]:
                raise ValueError(f"rank {r} exceeds the {kind} basis width {basis.shape[-1]}")
            sub = basis[..., :r]
            gap = pb.energy_fraction(sub, gap_moment).tolist()
            var = pb.energy_fraction(sub, teacher_cov).tolist()
            rows += [{"kind": kind, "r": r, "layer": layer, "gap_fraction": g, "teacher_var_fraction": v,
                      "gap_energy": e, "teacher_var": t}
                     for layer, g, v, e, t in zip(layers, gap, var, gap_energy, teacher_var)]
    return rows


def pooled_share(rows: list[dict], kind: str, r: int) -> float:
    """Gap-energy-weighted share over layers, sum_l f_l E_l / sum_l E_l: the share of the uniform layer mean of
    per-layer MSE (the training loss) that the projection keeps. NaN layers are left out."""
    sel = [row for row in rows if row["kind"] == kind and row["r"] == r and not math.isnan(row["gap_fraction"])]
    total = sum(row["gap_energy"] for row in sel)
    return sum(row["gap_fraction"] * row["gap_energy"] for row in sel) / total if total > 0 else math.nan


def summarize(rows: list[dict], ranks: list[int], d: int, fit_stats: dict | None, held_stats: dict) -> str:
    kinds = list(dict.fromkeys(row["kind"] for row in rows))
    lines = ["Share of held-out gap energy kept, %: layer mean / pooled (weighted by each layer's gap energy, i.e.",
             "the share of the training loss). oracle = the best any r-dim projection can do on this data.", "",
             "| r | " + " | ".join(kinds) + " | r/D | teacher_pca min-max over layers | teacher_pca teacher-var kept |",
             "|---" * (len(kinds) + 4) + "|"]
    for r in ranks:
        cells, spread, var_kept = [], "", ""
        for kind in kinds:
            sel = [row for row in rows if row["kind"] == kind and row["r"] == r]
            finite = [row["gap_fraction"] for row in sel if not math.isnan(row["gap_fraction"])]
            mean = sum(finite) / len(finite) if finite else math.nan
            cells.append(f"{100 * mean:.2f} / {100 * pooled_share(rows, kind, r):.2f}")
            if kind == "teacher_pca" and finite:
                spread = f"{100 * min(finite):.2f}-{100 * max(finite):.2f}"
                tv = [row["teacher_var_fraction"] for row in sel if not math.isnan(row["teacher_var_fraction"])]
                var_kept = f"{100 * sum(tv) / len(tv):.2f}" if tv else "nan"
        lines.append(f"| {r} | " + " | ".join(cells) + f" | {100 * r / d:.2f} | {spread} | {var_kept} |")
    lines += ["", f"held-out: {held_stats}"]
    if fit_stats is not None:
        lines.append(f"fitting: {fit_stats}")
    return "\n".join(lines) + "\n"


def write_outputs(out_dir: str, rows: list[dict], summary: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "diagnostic.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["kind", "r", "layer", "gap_fraction", "teacher_var_fraction",
                                                "gap_energy", "teacher_var"])
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write(summary)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--teacher", required=True)
    p.add_argument("--student", required=True)
    p.add_argument("--fit-rollouts", required=True)
    p.add_argument("--heldout-rollouts", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ranks", default=",".join(map(str, DEFAULT_RANKS)))
    p.add_argument("--r-max", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--bases", nargs="+", default=None)
    return p.parse_args(argv)


def load_model(path: str, device: torch.device):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(device).eval()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ranks = [int(r) for r in args.ranks.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.student)
    teacher, student = load_model(args.teacher, device), load_model(args.student, device)
    layers = list(range(1, teacher.config.num_hidden_layers + 1))
    d = teacher.config.hidden_size

    fit_stats = None
    paths = args.bases
    if paths is None:
        t_fit, g_fit, fit_stats = accumulate(teacher, student, tokenizer,
                                             load_rollouts(args.fit_rollouts, args.limit), layers, d)
        source = {"teacher": args.teacher, "student": args.student, "fit_rollouts": args.fit_rollouts,
                  "heldout_rollouts": args.heldout_rollouts, "n_fit_positions": fit_stats["positions"]}
        paths = fit_and_save(t_fit, g_fit, args.out_dir, args.r_max, args.seed, layers, source)
        print(f"fitted and saved {paths} ({fit_stats}, {time.time() - start:.0f}s)", flush=True)
    loaded = [pb.load_basis(path) for path in paths]  # measure exactly what was saved
    bases = {payload["kind"]: payload["basis"] for payload in loaded}

    t_held, g_held, held_stats = accumulate(teacher, student, tokenizer,
                                            load_rollouts(args.heldout_rollouts, args.limit), layers, d)
    rows = measure(bases, t_held, g_held, ranks, layers)
    summary = summarize(rows, ranks, d, fit_stats, held_stats)
    write_outputs(args.out_dir, rows, summary)
    print(summary, flush=True)
    print(f"done in {time.time() - start:.0f}s; wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
