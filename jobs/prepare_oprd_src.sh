# prepare_oprd_src <dir>: copy pristine OPRD ($UPSTREAM) to <dir>, apply the plain-MSE loss edit,
# token_selection/apply_patch.py and jobs/patches/, and print the full diff against upstream. Sourced by jobs/*.slurm.
OPRD_JOBS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# check_upstream: $UPSTREAM must be unmodified OPRD at $OPRD_COMMIT. Either the included oprd/ (its
# UPSTREAM_COMMIT and every file in its MANIFEST.sha256) or a git clone (HEAD and no modified tracked files).
# Sets UPSTREAM_REV, the short hash printed with the diff.
check_upstream() {
  if [ -d "$UPSTREAM/.git" ]; then
    git -C "$UPSTREAM" log --oneline -1
    [ "$(git -C "$UPSTREAM" rev-parse HEAD)" = "$(git -C "$UPSTREAM" rev-parse -q --verify "$OPRD_COMMIT^{commit}")" ] \
      || { echo "upstream clone is not at $OPRD_COMMIT" >&2; return 1; }
    test -z "$(git -C "$UPSTREAM" status --short --untracked-files=no)" \
      || { echo "upstream clone has modified tracked files" >&2; return 1; }
    UPSTREAM_REV=$(git -C "$UPSTREAM" rev-parse --short HEAD)
  else
    local rev sha
    rev=$(cat "$UPSTREAM/UPSTREAM_COMMIT" 2>/dev/null) \
      || { echo "$UPSTREAM is neither a git clone of OPRD nor oprd/" >&2; return 1; }
    case "$rev" in
      "$OPRD_COMMIT"*) ;;
      *) echo "oprd/ is at ${rev:-?}, not $OPRD_COMMIT" >&2; return 1 ;;
    esac
    if command -v sha256sum >/dev/null; then sha=(sha256sum); else sha=(shasum -a 256); fi
    (cd "$UPSTREAM" && "${sha[@]}" -c --quiet MANIFEST.sha256) \
      || { echo "oprd/ differs from its MANIFEST.sha256" >&2; return 1; }
    UPSTREAM_REV=${rev:0:7}
    echo "OPRD source $UPSTREAM_REV (oprd/), MANIFEST.sha256 verified"
  fi
}

prepare_oprd_src() {
  local src=$1 launcher repdist workers trainer
  check_upstream || return 1
  mkdir -p "$src"
  rsync -a --delete "$UPSTREAM/verl/" "$src/verl/"
  cp "$UPSTREAM/rep_distillation.sh" "$UPSTREAM/on_policy_distillation.sh" "$src/"
  ln -sfn "$UPSTREAM/datasets" "$src/datasets"

  repdist=$src/verl/verl/utils/rep_distillation.py
  # Only inside normalized_mse_loss: normalized_cosine_similarity (the logged metric) has the same lines.
  sed -i '/^def normalized_mse_loss(/,/^def normalized_cosine_similarity(/ {
    s|^    student_norm = F.normalize(student_repr, p=2, dim=-1)$|    # student_norm = F.normalize(student_repr, p=2, dim=-1)|
    s|^    teacher_norm = F.normalize(teacher_repr.detach(), p=2, dim=-1)$|    # teacher_norm = F.normalize(teacher_repr.detach(), p=2, dim=-1)|
    s|^    # student_norm = student_repr$|    student_norm = student_repr|
    s|^    # teacher_norm = teacher_repr.detach()$|    teacher_norm = teacher_repr.detach()|
  }' "$repdist"
  workers=$src/verl/verl/workers/fsdp_workers.py
  sed -i 's/if len(set(repr_shapes)) > 1:/if len({s[1:] for s in repr_shapes}) > 1:/' "$workers"

  cp "$TOKSEL_ROOT/jobs/patches/toksel_rollout_log.py" "$src/verl/verl/utils/toksel_rollout_log.py"
  trainer=$src/verl/verl/trainer/ppo/ray_trainer.py
  [ "$(grep -c '^                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)$' "$trainer")" = 1 ]
  sed -i '/^                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)$/a\
                        from verl.utils.toksel_rollout_log import toksel_rollout_log  # TokSel-OPRD, logging only\
                        metrics.update(toksel_rollout_log(self.tokenizer, batch, self.global_steps))' "$trainer"

  launcher=$src/on_policy_distillation.sh
  sed -i \
    -e 's|^export ACTOR_UPDATE_MEM_PROFILE=0$|export ACTOR_UPDATE_MEM_PROFILE=${ACTOR_UPDATE_MEM_PROFILE:-0}|' \
    -e "s|^export PROJECT_NAME='OnPolicyDistillation' # TODO\$|export PROJECT_NAME=\${PROJECT_NAME:-OnPolicyDistillation}|" \
    -e 's|^export ACTOR_MODEL_PATH=${MODEL_DIR}/Qwen3-1.7B-Base$|export ACTOR_MODEL_PATH=${ACTOR_MODEL_PATH:-${MODEL_DIR}/Qwen3-1.7B-Base}|' \
    -e 's|^export REWARD_MODEL_PATH=${MODEL_DIR}/Qwen3-4B$|export REWARD_MODEL_PATH=${REWARD_MODEL_PATH:-${MODEL_DIR}/Qwen3-4B}|' \
    -e 's|^export CKPT_PATH=\(.*\)$|export CKPT_PATH=${CKPT_PATH:-\1}|' \
    -e 's|^export EXPERIMENT_NAME=\(.*\)$|export EXPERIMENT_NAME=${EXPERIMENT_NAME:-\1}|' \
    -e 's|^python3 -m verl.trainer.main_ppo \\$|exec python3 -m verl.trainer.main_ppo \\|' \
    -e "s|^    trainer.logger=\['console'\] \\\\\$|    trainer.logger=['console','wandb'] \\\\|" \
    -e 's|^    trainer.n_gpus_per_node=8 \\$|    trainer.n_gpus_per_node=${N_GPUS_PER_NODE:-4} \\|' \
    -e 's|^    trainer.save_freq=200 \\$|    trainer.save_freq=${SAVE_FREQ:-50} trainer.max_actor_ckpt_to_keep=${MAX_CKPT_KEEP:-2} actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model] \\|' \
    -e 's|^    trainer.test_freq=2 \\$|    trainer.test_freq=${TEST_FREQ:-20} \\|' \
    -e 's|^    trainer.total_epochs=1 \\$|    trainer.total_epochs=1 trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-500} \\|' \
    -e 's|^export TRAIN_DATASET=../datasets/dapo-math-17k.parquet$|export TRAIN_DATASET=${TRAIN_DATASET:-../datasets/dapo-math-17k.parquet}|' \
    -e 's|^    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \\$|    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_MAX_TOKEN_LEN:-$PPO_MAX_TOKEN_LEN_PER_GPU} \\|' \
    -e 's|^    reward_model.micro_batch_size_per_gpu=24 \\$|    reward_model.micro_batch_size_per_gpu=${RM_MICRO_BATCH:-24} ${RM_MAX_TOKEN_LEN:+reward_model.forward_max_token_len_per_gpu=$RM_MAX_TOKEN_LEN} \\|' \
    -e 's|^    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \\$|    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM:-0.8} ${ROLLOUT_KV_CACHE_BYTES:++actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=$ROLLOUT_KV_CACHE_BYTES} \\|' \
    -e 's|^    trainer.is_plot=$IS_PLOT \\$|    trainer.is_plot=$IS_PLOT "$@"|' \
    -e "s|^ray stop --force\$|source $OPRD_JOBS_DIR/private_ray.sh|" \
    -e 's|^ray start --head$|private_ray_start|' \
    "$launcher"

  if grep -ns '^ray \(stop\|start\)' "$launcher" "$src/rep_distillation.sh"; then
    echo "prepare_oprd_src: a launcher still runs the global ray stop/start" >&2
    return 1
  fi

  # The selection rules and the projection, on the teacher worker, the actor (which registers itself for gap_k) and
  # the driver.
  python "$TOKSEL_ROOT/token_selection/apply_patch.py" "$src"
  # Release PyTorch's cache after the teacher forward and the actor update.
  python "$TOKSEL_ROOT/jobs/patches/memory_patch.py" "$src"

  echo "differences from upstream $UPSTREAM_REV:"
  diff -r "$UPSTREAM/verl" "$src/verl" || true
  diff "$UPSTREAM/on_policy_distillation.sh" "$launcher" || true
  diff "$UPSTREAM/rep_distillation.sh" "$src/rep_distillation.sh"

  # Every edit must have applied; a silent miss would train or log something else.
  local want n
  [ "$(sed -n '/^def normalized_mse_loss(/,/^def normalized_cosine_similarity(/p' "$repdist" \
      | grep -c 'F.normalize')" = 2 ]  # both commented out, not removed
  [ "$(sed -n '/^def normalized_mse_loss(/,/^def normalized_cosine_similarity(/p' "$repdist" \
      | grep -c '^    # .*F.normalize')" = 2 ]
  [ "$(sed -n '/^def normalized_cosine_similarity(/,/^def /p' "$repdist" | grep -c '^    student_norm = F.normalize')" = 1 ]
  grep -q 'if len({s\[1:\] for s in repr_shapes}) > 1:' "$workers"
  [ "$(grep -c 'metrics.update(toksel_rollout_log(self.tokenizer, batch, self.global_steps))' "$trainer")" = 1 ]
  python -m py_compile "$trainer" "$src/verl/verl/utils/toksel_rollout_log.py"
  for want in 'ACTOR_UPDATE_MEM_PROFILE:-0' 'PROJECT_NAME:-OnPolicyDistillation' 'ACTOR_MODEL_PATH:-' \
      'REWARD_MODEL_PATH:-' 'CKPT_PATH:-' 'EXPERIMENT_NAME:-' '^exec python3 -m verl.trainer.main_ppo' \
      "trainer.logger=\['console','wandb'\]" 'trainer.n_gpus_per_node=${N_GPUS_PER_NODE:-4} ' \
      "^source $OPRD_JOBS_DIR/private_ray.sh\$" '^private_ray_start$' \
      'trainer.save_freq=${SAVE_FREQ:-50} trainer.max_actor_ckpt_to_keep=${MAX_CKPT_KEEP:-2} ' \
      'save_contents=\[model,optimizer,extra,hf_model\]' 'trainer.test_freq=${TEST_FREQ:-20} ' \
      'trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-500} ' 'trainer.is_plot=$IS_PLOT "$@"$' \
      '^export TRAIN_DATASET=${TRAIN_DATASET:-../datasets/dapo-math-17k.parquet}$' \
      'reward_model.micro_batch_size_per_gpu=${RM_MICRO_BATCH:-24} ' \
      'forward_max_token_len_per_gpu=$RM_MAX_TOKEN_LEN} ' \
      'ppo_max_token_len_per_gpu=${ACTOR_MAX_TOKEN_LEN:-$PPO_MAX_TOKEN_LEN_PER_GPU} ' \
      'rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM:-0.8} ' \
      'kv_cache_memory_bytes=$ROLLOUT_KV_CACHE_BYTES} '; do
    n=$(grep -c -- "$want" "$launcher" || true)
    [ "$n" -ge 1 ] || { echo "launcher edit missing: $want" >&2; return 1; }
  done
}

# check_oprd_src <dir> <tokenizer dir>: import the patched verl, check the plain-MSE loss and the rollout logging,
# then run token_selection/check.py.
check_oprd_src() {
  (cd "$1/verl" && PYTHONPATH=$PWD TOKENIZER_DIR=$2 python - <<'EOF'
import os
from types import SimpleNamespace

import numpy as np
import torch
import verl
from transformers import AutoTokenizer
from verl.utils.toksel_rollout_log import toksel_rollout_log
from verl.utils.rep_distillation import normalized_cosine_similarity, normalized_mse_loss

h = torch.randn(2, 5, 8)
mse, cos = normalized_mse_loss(h, 2 * h).item(), normalized_cosine_similarity(h, 2 * h).item()
print(f"verl loaded from {verl.__file__}; mse(h, 2h)={mse:.4f} cos(h, 2h)={cos:.4f}")
assert "/oprd_src/" in verl.__file__, "patched copy not on the path"
assert mse > 0.1 and abs(cos - 1) < 1e-5, "rep loss still normalized, or the cosine metric changed"

tok = AutoTokenizer.from_pretrained(os.environ["TOKENIZER_DIR"])
texts = ["So the answer is \\boxed{34}.", "I think it is \\boxed{7}.", "no final answer"]
ids = [tok(t, add_special_tokens=False).input_ids for t in texts]
width = max(map(len, ids))
responses = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x in ids])
mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids])
prompts = torch.tensor([tok("What is 3 + 31?", add_special_tokens=False).input_ids] * 3)
batch = SimpleNamespace(
    batch={"prompts": prompts, "responses": responses, "attention_mask": torch.cat([torch.ones_like(prompts), mask], 1)},
    non_tensor_batch={"reward_model": np.array([{"ground_truth": "34"}] * 3, dtype=object)},
)
metrics = toksel_rollout_log(tok, batch, step=1)
print("rollout logging check:", metrics)
assert abs(metrics["rollout/acc"] - 1 / 3) < 1e-6 and abs(metrics["rollout/has_boxed"] - 2 / 3) < 1e-6
EOF
  )
  (cd "$1/verl" && PYTHONPATH=$PWD python "$TOKSEL_ROOT/token_selection/check.py")
}
