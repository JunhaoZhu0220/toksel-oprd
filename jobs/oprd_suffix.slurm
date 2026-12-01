#!/bin/bash
#SBATCH --job-name=oprd-suffix-k2000
#SBATCH --output=../logs/%x_%j.out
#SBATCH --error=../logs/%x_%j.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=450G
#SBATCH --time=48:00:00
# One run, the student/teacher baselines (BASELINES_ONLY=1), or offline evaluation (EVAL_SPECS). Submit from jobs/:
# sbatch --export=ALL oprd_suffix.slurm; settings come from the environment (see the README). With none set it runs
# OPRD's original recipe: suffix K=2000, 500 steps, 8 prompts per step.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/.."
source jobs/env.sh
source jobs/prepare_oprd_src.sh
activate_env
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
N_GPUS_PER_NODE=$(tr ',' '\n' <<< "${CUDA_VISIBLE_DEVICES:?}" | grep -c .)
export N_GPUS_PER_NODE
echo "job $SLURM_JOB_ID run ${RUN_NAME:-$SLURM_JOB_NAME} rollout_gpu_mem=${ROLLOUT_GPU_MEM:-0.8} restart_count=${SLURM_RESTART_COUNT:-0} gpus=$N_GPUS_PER_NODE steps=${TOTAL_TRAINING_STEPS:-500} prompts_per_step=${MINI_BATCH_SIZE:-8} rm_micro_batch=${RM_MICRO_BATCH:-24} test_freq=${TEST_FREQ:-20} train=${TRAIN_SET:-dapo} positions=${REP_DISTILLATION_POSITIONS:-last_k} last_k=${REP_DISTILLATION_LAST_K:-2000} first_k=${REP_DISTILLATION_FIRST_K:-2000} baselines=${BASELINE_NAME:-own} seed=${TOKSEL_SEED:-unset} proj=${TOKSEL_PROJ_FILE:+$(basename "$TOKSEL_PROJ_FILE")@$TOKSEL_PROJ_RANK}"

# RUN_NAME, if set, names the run; otherwise it is the job name.
RUN_NAME=${RUN_NAME:-$SLURM_JOB_NAME}
BASELINE_NAME=${BASELINE_NAME:-$RUN_NAME}
SRC=$OUT_DIR/$RUN_NAME/oprd_src
case "${TRAIN_SET:-dapo}" in
  dapo) ;;
  dapo_no_test)
    export TRAIN_DATASET=$OUT_DIR/data/dapo_train_no_test.parquet
    [ -f "$TRAIN_DATASET" ] || python jobs/make_train_set.py dapo "$TRAIN_DATASET" ;;
  *) echo "unknown TRAIN_SET $TRAIN_SET" >&2; exit 1 ;;
esac
test -f "$STUDENT_MODEL_PATH/config.json"
test -f "$TEACHER_MODEL_PATH/config.json"
prepare_oprd_src "$SRC"
check_oprd_src "$SRC" "$STUDENT_MODEL_PATH"

# Shared by every launcher run below.
export TEST_FILE='["../datasets/test_data/AIME25/test.parquet", "../datasets/test_data/AIMO/test.parquet", "../datasets/test_data/AIME24/test.parquet"]'
export ACTOR_UPDATE_MEM_PROFILE=1 IS_PLOT=False
unset LR_SCHEDULER
# Slurm sets ROCR_VISIBLE_DEVICES next to CUDA_VISIBLE_DEVICES; verl's workers refuse to start with both.
unset ROCR_VISIBLE_DEVICES

# run_oprd <name> <actor model> [hydra overrides]: one launcher run with its own outputs.
run_oprd() {
  local name=$1 actor=$2
  shift 2
  mkdir -p "$OUT_DIR/$name"
  (
    cd "$SRC/verl"
    export PYTHONPATH=$PWD
    export ACTOR_MODEL_PATH=$actor REWARD_MODEL_PATH=$TEACHER_MODEL_PATH
    export PROJECT_PATH=$OUT_DIR/$name CKPT_PATH=$OUT_DIR/$name/checkpoints
    export EXPERIMENT_NAME=$name PROJECT_NAME=$WANDB_PROJECT
    bash "$SRC/rep_distillation.sh" "$@"
  )
}

for who in student teacher; do
  name=$BASELINE_NAME-val_$who
  [ -f "$OUT_DIR/$name/.done" ] && { echo "$name already done"; continue; }
  model=$STUDENT_MODEL_PATH
  [ "$who" = teacher ] && model=$TEACHER_MODEL_PATH
  run_oprd "$name" "$model" trainer.val_before_train=True trainer.val_only=True "trainer.logger=[console]"
  touch "$OUT_DIR/$name/.done"
done

# EVAL_OF=<run> EVAL_STEPS=10,30,50, or EVAL_SPECS="<run>@10,30,50;<run2>@10": validate saved HF checkpoints
# offline as runs <run>-val_step<s>, then exit without training.
if [ -n "${EVAL_OF:-}" ] && [ -z "${EVAL_SPECS:-}" ]; then
  EVAL_SPECS="$EVAL_OF@${EVAL_STEPS:?}"
fi
if [ -n "${EVAL_SPECS:-}" ]; then
  for spec in ${EVAL_SPECS//;/ }; do
    of=${spec%@*} steps=${spec#*@}
    [ -n "$of" ] && [ "$steps" != "$spec" ] || { echo "bad EVAL_SPECS entry $spec (want <run>@<step>,<step>)" >&2; exit 1; }
    [ "$of" != "$RUN_NAME" ] || { echo "the evaluated run $of must differ from RUN_NAME" >&2; exit 1; }
    for s in ${steps//,/ }; do
      name=$of-val_step$s
      [ -f "$OUT_DIR/$name/.done" ] && { echo "$name already done"; continue; }
      model=$OUT_DIR/$of/checkpoints/global_step_$s/actor/huggingface
      test -f "$model/config.json" || { echo "no HF weights at $model" >&2; exit 1; }
      echo "toksel-eval $of step $s from $model"
      run_oprd "$name" "$model" trainer.val_before_train=True trainer.val_only=True "trainer.logger=[console]"
      touch "$OUT_DIR/$name/.done"
    done
  done
  exit 0
fi
# The baseline table goes to results.md only; wandb gets it with the final results, after training.
python jobs/run_results.py baselines --out-dir "$OUT_DIR" --name "$RUN_NAME" --baseline-name "$BASELINE_NAME" --no-wandb
if [ "${BASELINES_ONLY:-0}" = 1 ]; then
  exit 0
fi
export WANDB_RUN_ID=$RUN_NAME WANDB_RESUME=allow

# KEEP_HF_CHECKPOINTS=1: a checkpoint every SAVE_FREQ (default 20) steps, none rotated away; the HF weights of all
# are kept and the full training state of the newest 2 (jobs/ckpt_slim.py), so intermediate students stay available.
CKPT_DIR=$OUT_DIR/$RUN_NAME/checkpoints
if [ "${KEEP_HF_CHECKPOINTS:-0}" = 1 ]; then
  export SAVE_FREQ=${SAVE_FREQ:-20} MAX_CKPT_KEEP=null
  mkdir -p "$OUT_DIR/$RUN_NAME"
  python jobs/ckpt_slim.py --ckpt-dir "$CKPT_DIR" --keep-full 2 ${KEEP_HF_EVERY:+--keep-hf-every $KEEP_HF_EVERY} \
    >> "$OUT_DIR/$RUN_NAME/ckpt_slim.log" 2>&1 &
  slim_pid=$!
# verl rotates only the checkpoints its own process saved, so those left by an earlier (preempted)
# attempt are pruned here; the one latest_checkpointed_iteration.txt names is kept.
elif [ -f "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
  latest=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt")
  for d in $(ls -d "$CKPT_DIR"/global_step_* 2>/dev/null \
      | awk -F'global_step_' '{print $NF, $0}' | sort -n | head -n -2 | cut -d' ' -f2-); do
    [ "$d" = "$CKPT_DIR/global_step_$latest" ] && continue
    echo "pruning old checkpoint $d"
    rm -rf "$d"
  done
fi

run_oprd "$RUN_NAME" "$STUDENT_MODEL_PATH" trainer.rollout_data_dir="$OUT_DIR/$RUN_NAME/rollouts"
if [ -n "${slim_pid:-}" ]; then
  kill "$slim_pid" 2>/dev/null || true
  python jobs/ckpt_slim.py --ckpt-dir "$CKPT_DIR" --keep-full 2 ${KEEP_HF_EVERY:+--keep-hf-every $KEEP_HF_EVERY} --once \
    >> "$OUT_DIR/$RUN_NAME/ckpt_slim.log" 2>&1
fi
python jobs/run_results.py final --out-dir "$OUT_DIR" --name "$RUN_NAME" --baseline-name "$BASELINE_NAME"
