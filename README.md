# Where to Distill: Token Selection in On-Policy Representation Distillation

Junhao Zhu, Xinqi Xie, Kangrui Yu. Final project for CSE 8803: Deep Learning for Text, Georgia Tech, Fall 2026.

This is the code for our report.

## Overview

**OPRD** (on-policy representation distillation) trains a **student** on its own rollouts by matching a **teacher**'s
hidden states at every layer. By default it supervises the last K = 2,000 tokens of each response. We keep its loss,
layers, optimizer and data fixed and study two other ways to spend the supervision budget:

- **Selecting fewer tokens** (K = 512), with position rules (suffix, prefix, random, stride) or content rules (teacher
  entropy, and the student-teacher gap measured by MSE or cosine distance).
- **Supervising all tokens in fewer dimensions**: hidden states projected onto a fixed 140-dimensional subspace per
  layer (teacher PCA, gap PCA or random projection), at about the same budget.

Together with OPRD's default suffix K = 2,000, that makes 11 configurations, each trained with seeds 0 and 1 (22 runs):
60 steps, 32 prompts per step and 2 rollouts per prompt. The student is DeepSeek-R1-Distill-Qwen-1.5B and the teacher
is JustRL-DeepSeek-1.5B.

### Headline result

With about a quarter of the default token budget, random selection performs comparably to OPRD's default suffix.
Avg@16 (%) at step 60, mean ± half-range over two seeds:

| Configuration | Budget | AIME 2024 | AIME 2025 | AMC |
|---|---|---|---|---|
| Student (step 0) | | 30.0 | 21.9 | 60.9 |
| Teacher | | 54.0 | 36.9 | 83.7 |
| Suffix (OPRD's default) | K=2,000 | 43.1 ± 2.7 | 34.7 ± 0.7 | 78.9 ± 0.3 |
| **Random** | **K=512** | **49.4 ± 1.5** | **33.5 ± 2.1** | **77.8 ± 0.0** |

The commands are in [Reproduce the headline result](#reproduce-the-headline-result); all other results are in
[Results](#results).

## Method

OPD matches next-token distributions, whereas OPRD matches the hidden states of every layer at each supervised token:

<img src="assets/opd_vs_oprd.svg" alt="What OPD and OPRD match at one rollout token" width="100%">

Every configuration uses OPRD's plain-MSE loss over all 28 layers. Only what is supervised changes:

<img src="assets/selection_rules.svg" alt="Where OPRD spends its supervision, and the selection rules" width="100%">

Position rules depend only on the response length. Content rules score every position on the teacher worker, which
sends the selection along with the teacher states. The settings read by `jobs/oprd_suffix.slurm`:

| Setting | Variable | Values |
|---|---|---|
| Rule | `REP_DISTILLATION_POSITIONS` | `last_k` (suffix), `first_k` (prefix), `random_k`, `stride_k`, `entropy_k`, `gap_k`, `all` |
| Budget K | `REP_DISTILLATION_LAST_K` (`REP_DISTILLATION_FIRST_K` for `first_k`) | `512`, `2000` |
| Gap distance | `TOKSEL_GAP_METRIC` | `mse` (default), `cos` |
| Projection | `TOKSEL_PROJ_FILE`, `TOKSEL_PROJ_RANK` | basis file and rank r, with `REP_DISTILLATION_POSITIONS=all` |
| Seed | `TOKSEL_SEED` | unset (seed 0), `1` |

## Repository layout

| Path | Contents |
|---|---|
| `jobs/` | `oprd_suffix.slurm` (a training run, the baselines, or offline evaluation), `pca_diagnostic.slurm` (projection bases), `prepare_oprd_src.sh` (builds the patched OPRD), `make_train_set.py` (training set) |
| `token_selection/` | The selection rules (`positions.py`), the projection (`projection_basis.py`), the edits to OPRD (`apply_patch.py`) and their unit checks |
| `analysis/` | `results_table.py` (main table), `garbled_rollouts.py` (garbled text), `pca_diagnostic.py` and `make_random_basis.py` (projection bases) |
| `oprd/` | The unmodified OPRD code: `verl/verl`, the launchers, and the training and test data |
| `env/` | Pinned package versions |

Nothing in `oprd/` is edited in place: each job copies it to `<run>/oprd_src`, applies our edits there, prints the
full diff to its log and runs the unit checks before it starts.

## Setup

### Environment

Linux with Slurm and NVIDIA GPUs (CUDA 12.8). From the directory that holds this README:

```bash
conda create -n toksel-oprd python=3.12 -y && conda activate toksel-oprd
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/flash_attn-2.8.1+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install -r env/requirements-lock.txt
```

Set these in every shell; `jobs/env.sh` reads them:

```bash
export TOKSEL_ROOT=/path/to/this/directory    # the directory that holds this README
export OUT_DIR=$TOKSEL_ROOT/outputs           # checkpoints, rollouts and run logs
export HF_HOME=/path/to/huggingface/cache     # will hold both models
export CONDA_BASE=/path/to/miniconda3         # the directory that contains bin/activate
export TOKSEL_ENV=toksel-oprd                 # conda environment, name or path
export WANDB_MODE=offline                     # or run `wandb login` once and leave this unset
```

The jobs pass no account or partition; if your cluster needs them, set `SBATCH_ACCOUNT` and `SBATCH_PARTITION`.
Without Slurm, a job script runs directly once four of its variables are set, for example
`cd $TOKSEL_ROOT/jobs && SLURM_SUBMIT_DIR=$PWD SLURM_JOB_ID=1 SLURM_JOB_NAME=<run name> CUDA_VISIBLE_DEVICES=0 bash oprd_suffix.slurm`.

### Models

Both models are public and stay outside this package. Download the revisions that `jobs/env.sh` expects:

```bash
huggingface-cli download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562
huggingface-cli download hbx/JustRL-DeepSeek-1.5B --revision 0637e4096c789c67f9eecbe8355e0bdeddede1c2
```

### Data

All data comes with the package (3.6 MB, `oprd/datasets/`, the files OPRD ships), so nothing needs to be downloaded:
DAPO-Math-17K for training, and AIME 2024 (30 problems), AIME 2025 (30) and AMC (the 83-problem AIMO validation set,
which OPRD's logs label `AMC23`) for evaluation. One command builds the training set, which leaves out the 30 problems
that overlap with MATH-500 or an evaluation set:

```bash
cd "$TOKSEL_ROOT" && source jobs/env.sh && activate_env
python jobs/make_train_set.py dapo "$OUT_DIR/data/dapo_train_no_test.parquet"   # prints: ... 17887 kept
```

### Check the build

Optional; runs on a CPU in about 3 minutes and ends with `unit checks passed`:

```bash
cd "$TOKSEL_ROOT" && source jobs/env.sh && activate_env && source jobs/prepare_oprd_src.sh
prepare_oprd_src "$OUT_DIR/buildcheck/oprd_src" > "$OUT_DIR/buildcheck.log"
check_oprd_src "$OUT_DIR/buildcheck/oprd_src" "$STUDENT_MODEL_PATH"
```

### Checkpoints

The four step-60 students behind the headline result are on the Hugging Face Hub, 3.6 GB each. They are the training
checkpoints converted from fp32 to bf16, the precision in which the evaluation samples.

| Checkpoint | Run | AIME 2024 | AIME 2025 | AMC |
|---|---|---|---|---|
| [toksel-oprd-random-k512-seed0](https://huggingface.co/mikezhu/toksel-oprd-random-k512-seed0) | `toksel-random-k512-b32-g1-s60` | 47.9 | 31.5 | 77.7 |
| [toksel-oprd-random-k512-seed1](https://huggingface.co/mikezhu/toksel-oprd-random-k512-seed1) | `toksel-random-k512-b32-g1-s60-seed1` | 50.8 | 35.6 | 77.8 |
| [toksel-oprd-suffix-k2000-seed0](https://huggingface.co/mikezhu/toksel-oprd-suffix-k2000-seed0) | `toksel-suffix-k2000-b32-g1-s60` | 45.8 | 35.4 | 79.2 |
| [toksel-oprd-suffix-k2000-seed1](https://huggingface.co/mikezhu/toksel-oprd-suffix-k2000-seed1) | `toksel-suffix-k2000-b32-g1-s60-seed1` | 40.4 | 34.0 | 78.6 |

Download them to where the evaluation looks for a run's checkpoints:

```bash
export HF_HUB_OFFLINE=0   # jobs/env.sh turns downloads off
for c in random-k512 suffix-k2000; do
  for s in 0 1; do
    run=toksel-$c-b32-g1-s60; [ $s = 1 ] && run=$run-seed1
    huggingface-cli download mikezhu/toksel-oprd-$c-seed$s \
      --local-dir "$OUT_DIR/$run/checkpoints/global_step_60/actor/huggingface"
  done
done
```

To retrain these runs instead, skip this step. The other runs' checkpoints are not hosted; training writes each one to
`$OUT_DIR/<run>/checkpoints/global_step_60/actor/huggingface`.

## Reproduce the results

Run these in one bash shell, with the variables from [Setup](#setup) set. The job name is the run name, and seed 1 appends
`-seed1`. A resubmitted run resumes from its last checkpoint.

```bash
mkdir -p "$TOKSEL_ROOT/logs" && cd "$TOKSEL_ROOT/jobs"
export TRAIN_SET=dapo_no_test TOTAL_TRAINING_STEPS=60 MINI_BATCH_SIZE=32 TEST_FREQ=20 BASELINE_NAME=toksel-baselines
export RM_MAX_TOKEN_LEN=18432 ACTOR_MAX_TOKEN_LEN=18432 SAVE_FREQ=5 KEEP_HF_CHECKPOINTS=1 KEEP_HF_EVERY=10

submit() {       # submit <run> [VAR=value ...]: one training run on one GPU
  local run=$1; shift
  env "$@" sbatch --gres=gpu:1 --cpus-per-task=16 --mem=320G --export=ALL --job-name="$run" oprd_suffix.slurm
}
both_seeds() {   # both_seeds <run> VAR=value ...
  submit "$@"
  local run=$1; shift
  submit "$run-seed1" "$@" TOKSEL_SEED=1
}
evaluate() {     # evaluate <job name> "<run>@<step>,<step>;<run>@<step>": offline evaluation of saved checkpoints
  EVAL_SPECS=$2 ROLLOUT_GPU_MEM=0.6 sbatch --gres=gpu:1 --cpus-per-task=8 --mem=160G --time=04:00:00 --export=ALL \
    --job-name="$1" oprd_suffix.slurm
}
```

### Reproduce the headline result

First evaluate the untrained student and the teacher (4 GPUs; add `--gres=gpu:1` to use one). Wait for this job: every
later run reuses its scores.

```bash
sbatch --job-name=toksel-baselines --export=ALL,BASELINES_ONLY=1 oprd_suffix.slurm
```

Then either evaluate the released [checkpoints](#checkpoints):

```bash
evaluate toksel-eval-random "toksel-random-k512-b32-g1-s60@60;toksel-random-k512-b32-g1-s60-seed1@60"
evaluate toksel-eval-suffix "toksel-suffix-k2000-b32-g1-s60@60;toksel-suffix-k2000-b32-g1-s60-seed1@60"
```

or train random K = 512 and OPRD's default suffix K = 2,000 from scratch, two seeds each (4 runs). They validate at
steps 20, 40 and 60:

```bash
both_seeds toksel-random-k512-b32-g1-s60  REP_DISTILLATION_POSITIONS=random_k REP_DISTILLATION_LAST_K=512
both_seeds toksel-suffix-k2000-b32-g1-s60 REP_DISTILLATION_POSITIONS=last_k   REP_DISTILLATION_LAST_K=2000
```

When they have finished, print the table (the `Random` and `Suffix (OPRD)` rows; runs not trained yet are empty):

```bash
cd "$TOKSEL_ROOT" && source jobs/env.sh && activate_env
python analysis/results_table.py --out-dir "$OUT_DIR"
```

Rollouts and evaluations are sampled, so a rerun will not match to the decimal. The half-ranges show how much two seeds
differ.

### The other token-selection runs

12 runs:

```bash
cd "$TOKSEL_ROOT/jobs"
both_seeds toksel-suffix-k512-b32-g1-s60  REP_DISTILLATION_POSITIONS=last_k    REP_DISTILLATION_LAST_K=512
both_seeds toksel-prefix-k512-b32-g1-s60  REP_DISTILLATION_POSITIONS=first_k   REP_DISTILLATION_FIRST_K=512
both_seeds toksel-stride-k512-b32-g1-s60  REP_DISTILLATION_POSITIONS=stride_k  REP_DISTILLATION_LAST_K=512
both_seeds toksel-entropy-k512-b32-g1-s60 REP_DISTILLATION_POSITIONS=entropy_k REP_DISTILLATION_LAST_K=512
both_seeds toksel-gapmse-k512-b32-g1-s60  REP_DISTILLATION_POSITIONS=gap_k     REP_DISTILLATION_LAST_K=512 TOKSEL_GAP_METRIC=mse
both_seeds toksel-gapcos-k512-b32-g1-s60  REP_DISTILLATION_POSITIONS=gap_k     REP_DISTILLATION_LAST_K=512 TOKSEL_GAP_METRIC=cos
```

### The projection runs

6 runs. The PCA bases are fitted on the 64 step-1 rollouts of the random K = 512 seed-0 run, which the untrained
student samples, and the gap energy each basis keeps is measured on those of seed 1. So both random runs must have been
trained here.

```bash
cd "$TOKSEL_ROOT/jobs" && sbatch pca_diagnostic.slurm   # bases and gap energy: $OUT_DIR/projections/bases
```

When that job has finished:

```bash
cd "$TOKSEL_ROOT/jobs" && source ./env.sh && activate_env && P=$OUT_DIR/projections/bases
python ../analysis/make_random_basis.py --like $P/basis_random.pt --seed 1 --out $P/basis_random_seed1.pt
PROJ="REP_DISTILLATION_POSITIONS=all TOKSEL_PROJ_RANK=140 TEST_FREQ=-1"
both_seeds toksel-tpca-r140-b32-g1-s60   $PROJ TOKSEL_PROJ_FILE=$P/basis_teacher_pca.pt
both_seeds toksel-gpca-r140-b32-g1-s60   $PROJ TOKSEL_PROJ_FILE=$P/basis_gap_pca.pt
submit toksel-rproj-r140-b32-g1-s60       $PROJ TOKSEL_PROJ_FILE=$P/basis_random.pt
submit toksel-rproj-r140-b32-g1-s60-seed1 $PROJ TOKSEL_PROJ_FILE=$P/basis_random_seed1.pt TOKSEL_SEED=1
```

These runs do not validate during training (`TEST_FREQ=-1`). Evaluate their step-60 checkpoints afterwards:

```bash
for c in tpca gpca rproj; do
  evaluate toksel-eval-$c "toksel-$c-r140-b32-g1-s60@60;toksel-$c-r140-b32-g1-s60-seed1@60"
done
```

`results_table.py` then prints all 11 rows.

### The 500-step OPRD reproduction

With no settings, the job script runs OPRD's original recipe: suffix K = 2,000, 500 steps, 8 prompts per step, the full
DAPO-Math-17K file, 4 GPUs. Submit it from a new shell in which only the [Setup](#setup) variables are set:

```bash
cd "$TOKSEL_ROOT/jobs" && BASELINE_NAME=toksel-baselines sbatch --export=ALL oprd_suffix.slurm
```

### The other numbers

| Result | How to get it |
|---|---|
| Accuracy, gap closed and per-seed values | `python analysis/results_table.py --out-dir "$OUT_DIR" --csv val.csv`; `val.csv` has every run and step |
| Accuracy at steps 10, 30 and 50 | `evaluate toksel-eval-<rule> "<run>@10,30,50"` for each run, then the same command |
| Gap energy kept by each basis | `$OUT_DIR/projections/bases/summary.md`, written by `pca_diagnostic.slurm` |
| Garbled text | `python analysis/garbled_rollouts.py --out-dir "$OUT_DIR"` |
| Training dynamics | Per-step metrics in `$OUT_DIR/<run>/logs/terminal/<run>.log`: `rollout/acc`, `response_length/mean`, `response_length/clip_ratio`, `rep/teacher_repr_norm/max`, `actor/grad_norm` |
| What the content rules select | In the same logs: `rep/entropy_k_sel_entropy`, `rep/entropy_k_all_entropy`, `rep/gap_k_sel_gap`, `rep/gap_k_all_gap`, `rep/gap_k_sel_relpos` |

## Results

All numbers below are from the report. Avg@16 (%) at step 60: mean ± half-range over seeds 0 and 1, with the gap closed
between student and teacher (%) in parentheses and the best mean in bold. The OPRD rows use OPRD's recipe (500 steps,
8 prompts per step).

| Configuration | Budget | AIME 2024 | AIME 2025 | AMC |
|---|---|---|---|---|
| Student (step 0) | | 30.0 | 21.9 | 60.9 |
| Teacher | | 54.0 | 36.9 | 83.7 |
| OPRD, reported | K=2,000 | 49.8 | 34.6 | 79.1 |
| OPRD, reproduced (500 steps) | K=2,000 | 50.2 (84) | 34.0 (81) | 80.2 (85) |
| *Position rules* | | | | |
| Suffix | K=512 | 43.6 ± 2.6 (57) | 31.2 ± 0.2 (62) | 77.6 ± 1.0 (73) |
| Prefix | K=512 | 46.7 ± 0.4 (70) | 33.2 ± 0.1 (76) | 77.2 ± 0.1 (72) |
| Random | K=512 | **49.4** ± 1.5 (81) | 33.5 ± 2.1 (78) | 77.8 ± 0.0 (74) |
| Stride | K=512 | 47.3 ± 0.2 (72) | 34.5 ± 0.7 (84) | 77.7 ± 0.3 (74) |
| *Content rules* | | | | |
| Teacher entropy | K=512 | 37.5 ± 0.8 (31) | 28.9 ± 0.3 (46) | 72.9 ± 1.4 (53) |
| Gap (MSE) | K=512 | 45.3 ± 0.5 (64) | 34.2 ± 0.2 (82) | **79.3** ± 0.8 (81) |
| Gap (cosine) | K=512 | 43.8 ± 0.8 (57) | 34.4 ± 0.8 (83) | 78.8 ± 0.2 (79) |
| *Baseline* | | | | |
| Suffix (OPRD) | K=2,000 | 43.1 ± 2.7 (55) | **34.7** ± 0.7 (85) | 78.9 ± 0.3 (79) |
| *All tokens, 140 of 1,536 dimensions* | | | | |
| Teacher PCA | r=140 | 44.0 ± 0.2 (58) | 33.1 ± 1.0 (75) | 78.4 ± 0.7 (77) |
| Gap PCA | r=140 | 45.4 ± 2.1 (64) | 31.0 ± 0.4 (61) | 79.1 ± 0.4 (80) |
| Random projection | r=140 | 43.0 ± 0.1 (54) | 32.9 ± 0.8 (74) | 78.5 ± 0.4 (77) |

Both seeds of every configuration (dashed line: our 500-step reproduction):

<img src="assets/step60.svg" alt="Step-60 Avg@16 of every configuration" width="100%">

**Accuracy over training.** Averaged over two seeds, K = 512 unless noted. Most of the gain arrives by step 30; after
that, random keeps rising on AIME 2024 and teacher entropy declines.

<img src="assets/accuracy_over_training.svg" alt="Avg@16 over training" width="100%">

**Projection.** The three bases keep very different shares of the held-out student-teacher gap energy (random 9.2%,
teacher PCA 58.8%, gap PCA 72.4%), yet their accuracies differ little (circle: random, triangle: teacher PCA, square: gap
PCA; bars span both seeds).

<img src="assets/projection.svg" alt="Gap energy kept by each basis, and step-60 accuracy" width="100%">

**Why teacher entropy fails.** Its accuracy drops after step 40, alongside longer and lower-quality rollouts:

<img src="assets/entropy_dynamics.svg" alt="Training dynamics of teacher-entropy and random selection" width="100%">

About 90% of its rollouts then contain garbled text that mixes many languages. Share of training rollouts with garbled text (%), by
training step, seed 0 / seed 1:

| Configuration | Budget | 1-10 | 11-20 | 21-30 | 31-40 | 41-50 | 51-60 |
|---|---|---|---|---|---|---|---|
| Suffix | K=512 | 0 / 0 | 7 / 0 | 18 / 4 | 26 / 18 | 28 / 21 | 24 / 20 |
| Prefix | K=512 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Random | K=512 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 2 / 3 |
| Stride | K=512 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 2 |
| Teacher entropy | K=512 | 0 / 0 | 0 / 0 | 7 / 1 | 58 / 32 | 95 / 94 | 84 / 83 |
| Gap (MSE) | K=512 | 0 / 0 | 2 / 2 | 15 / 13 | 31 / 28 | 31 / 25 | 26 / 26 |
| Gap (cosine) | K=512 | 0 / 0 | 5 / 1 | 23 / 11 | 31 / 24 | 30 / 24 | 27 / 23 |
| Suffix (OPRD) | K=2,000 | 0 / 0 | 0 / 0 | 8 / 1 | 20 / 8 | 21 / 14 | 26 / 23 |
| Teacher PCA | r=140 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 9 / 3 |
| Gap PCA | r=140 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 4 / 5 |
| Random projection | r=140 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 2 | 11 / 4 |

## Acknowledgments

This project builds on [OPRD](https://github.com/ShenzhiYang2000/OPRD), [OPD](https://github.com/thunlp/OPD) and
[verl](https://github.com/verl-project/verl). We thank the authors for releasing their code.
