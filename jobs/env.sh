# Environment for the TokSel-OPRD jobs (sourced by jobs/*.slurm). Every variable keeps a value already exported in
# the environment, so override any of them before submitting (sbatch --export=ALL).

export TOKSEL_ROOT=${TOKSEL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # this package's root
export TOKSEL_ENV=${TOKSEL_ENV:-toksel-oprd}  # conda env, name or path
export CONDA_BASE=${CONDA_BASE:-$HOME/miniconda3}  # conda install holding bin/activate
export OUT_DIR=${OUT_DIR:-$TOKSEL_ROOT/outputs}

# Unmodified OPRD source, branch OPRD-Bridge at a63236c: the included oprd/ or a git clone.
export UPSTREAM=${UPSTREAM:-$TOKSEL_ROOT/oprd}
export OPRD_COMMIT=${OPRD_COMMIT:-a63236c}

# Teacher JustRL-DeepSeek-1.5B and student DeepSeek-R1-Distill-Qwen-1.5B at the pinned revisions, from the HF cache.
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_OFFLINE=1
export STUDENT_MODEL_PATH=${STUDENT_MODEL_PATH:-$HF_HOME/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562}
export TEACHER_MODEL_PATH=${TEACHER_MODEL_PATH:-$HF_HOME/hub/models--hbx--JustRL-DeepSeek-1.5B/snapshots/0637e4096c789c67f9eecbe8355e0bdeddede1c2}

# wandb logs to the logged-in account's default entity unless WANDB_ENTITY is exported.
export WANDB_PROJECT=${WANDB_PROJECT:-TokSel-OPRD}
export PYTHONUNBUFFERED=1

activate_env() {
  # shellcheck disable=SC1091
  source "$CONDA_BASE/bin/activate" "$TOKSEL_ENV"
}
