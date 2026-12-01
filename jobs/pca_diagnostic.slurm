#!/bin/bash
#SBATCH --job-name=toksel-pca-diag
#SBATCH --output=../logs/%x_%j.out
#SBATCH --error=../logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
# Fit the teacher-PCA, gap-PCA and random bases on the seed-0 random K=512 run's step-1 rollouts, measure the gap
# energy they keep on seed 1's, and write both to $OUT_DIR/projections/bases. Submit from jobs/.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./env.sh  # with the ./: a bare name is looked up on PATH first
activate_env
python ../analysis/pca_diagnostic.py \
  --teacher "$TEACHER_MODEL_PATH" \
  --student "$STUDENT_MODEL_PATH" \
  --fit-rollouts "$OUT_DIR/toksel-random-k512-b32-g1-s60/rollouts/1.jsonl" \
  --heldout-rollouts "$OUT_DIR/toksel-random-k512-b32-g1-s60-seed1/rollouts/1.jsonl" \
  --out-dir "$OUT_DIR/projections/bases"
