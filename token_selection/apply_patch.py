"""Add TokSel-OPRD's selection rules and projection to a prepared OPRD source tree.

    python token_selection/apply_patch.py <oprd_src dir>
"""

from __future__ import annotations

import py_compile
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from positions import env_seed  # noqa: E402  (TOKSEL_SEED, parsed as every process parses it)

KS = '("first_k", "last_k")'
KS_NEW = '("first_k", "last_k", "random_k", "stride_k")'
KS_ALL = '("first_k", "last_k", "random_k", "stride_k", "entropy_k", "gap_k")'
MASK_RULES = '("random_k", "stride_k")'  # positions a fixed function of (valid length, K), from toksel_positions
TEACHER_RULES = '("entropy_k", "gap_k")'  # positions picked on the teacher worker, shipped as toksel_position_mask
MASK_ARG = 'toksel_position_mask=None if toksel_selection is None else toksel_selection["toksel_position_mask"],\n'
# The outlier guard's statistic: L2 norms of the distilled layers' hidden states (the rep loss's hidden_states
# indices), (tokens, L); stacked from output.hidden_states, packed or padded.
NORMS = ("torch.stack(\n"
         "{i}    [{squeeze}(output.hidden_states[i]).float().norm(dim=-1)\n"
         "{i}     for i in get_rep_distillation_hidden_state_indices(len(output.hidden_states), rep_distillation_layers)],\n"
         "{i}    dim=-1,\n"
         "{i})")


def replace(path: Path, old: str, new: str, count: int = 1) -> None:
    s = path.read_text()
    if s.count(old) != count:
        raise SystemExit(f"apply_patch: anchor found {s.count(old)} times in {path}, need {count}: {old[:70]!r}")
    path.write_text(s.replace(old, new))


def patch_rep_distillation(path: Path) -> None:
    replace(path,
            'RepDistillationPositions = Literal["last", "all", "last_k", "first_k"]\n'
            'VALID_REP_DISTILLATION_POSITIONS = ("last", "all", "last_k", "first_k")\n',
            'RepDistillationPositions = Literal["last", "all", "last_k", "first_k", "random_k", "stride_k", '
            '"entropy_k", "gap_k"]\n'
            'VALID_REP_DISTILLATION_POSITIONS = ("last", "all", "last_k", "first_k", "random_k", "stride_k", '
            '"entropy_k", "gap_k")'
            '  # TokSel-OPRD\n')
    anchor = ("    last_valid = response_mask.long().sum(dim=1, keepdim=True)\n\n"
              "    if positions == \"first_k\":\n")
    replace(path, anchor,
            "    if positions == \"random_k\":  # TokSel-OPRD (verl/utils/toksel_positions.py); K is last_k\n"
            "        from verl.utils.toksel_positions import random_position_mask\n\n"
            "        return random_position_mask(response_mask, last_k)\n"
            "    if positions == \"stride_k\":  # TokSel-OPRD: K evenly spaced positions; K is last_k\n"
            "        from verl.utils.toksel_positions import stride_position_mask\n\n"
            "        return stride_position_mask(response_mask, last_k)\n"
            f"    if positions in {TEACHER_RULES}:  # TokSel-OPRD: picked by the teacher worker from its forward\n"
            "        raise ValueError(\n"
            "            f\"{positions} positions come from the teacher worker (toksel_position_mask), not from response_mask\"\n"
            "        )\n\n" + anchor)
    anchor = '    """Compact ``(B, T, D)`` to selected response tokens only."""\n'
    replace(path, anchor,
            anchor
            + f"    if positions in {MASK_RULES}:  # TokSel-OPRD: the mask's positions in order, width K = last_k\n"
            "        from verl.utils.toksel_positions import compact_by_mask\n\n"
            "        return compact_by_mask(repr, position_mask, get_compact_distillation_width(last_k))\n")
    anchor = ('    raise ValueError(f"build_compact_rep_distillation_position_mask does not support '
              'positions={positions!r}")\n')
    replace(path, anchor,
            f"    if positions in {MASK_RULES}:  # TokSel-OPRD\n"
            "        position_mask = build_rep_distillation_position_mask(\n"
            "            response_mask, positions, last_k=last_k, first_k=first_k\n"
            "        )\n"
            "        return _compact_single_layer_position_mask(\n"
            "            response_mask, position_mask, positions, last_k, first_k\n"
            "        )\n" + anchor)
    # entropy_k: the teacher worker passes its selection to both extraction functions.
    for docstring in ('    """Extract teacher hidden repr for storage.\n',
                      '    """Build stacked response hidden repr from an HF ``hidden_states`` tuple."""\n'):
        replace(path, "    compact: bool = True,\n) -> torch.Tensor:\n" + docstring,
                "    compact: bool = True,\n"
                "    toksel_position_mask: torch.Tensor | None = None,  # TokSel-OPRD entropy_k\n"
                ") -> torch.Tensor:\n" + docstring)
    # Teacher-side compaction, single- and multi-layer.
    replace(path, f"    if compact and positions in {KS}:\n",
            f"    if compact and positions in {TEACHER_RULES} and toksel_position_mask is not None:\n"
            "        # TokSel-OPRD entropy_k / gap_k: the teacher worker's selection, width K = last_k. Without a mask (the\n"
            "        # actor) the per-token repr is returned; the actor compacts it at the loss with the shipped mask.\n"
            "        from verl.utils.toksel_positions import compact_selected\n\n"
            "        repr, _ = compact_selected(repr, toksel_position_mask, last_k)\n"
            f"    if compact and positions in {KS_NEW}:\n", count=2)


def patch_workers(path: Path) -> None:
    """entropy_k on the teacher worker: RewardModelWorker._forward_micro_batch and compute_rm_score."""
    anchor = ("        rep_distillation_first_k: int = 50,\n    ):\n"
              "        from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input\n")
    replace(path, anchor, anchor.replace(
        "    ):\n",
        "        toksel_entropy_k_max_norm: float = 0.0,  # TokSel-OPRD entropy_k outlier guard (0 = off)\n"
        "        toksel_gap_metric: str = \"mse\",  # TokSel-OPRD gap_k: mse or cos\n    ):\n"))
    anchor = ("            teacher_last_hidden_repr = None\n"
              "            response_mask = micro_batch.get(\"response_mask\") if return_last_hidden_repr else None\n")
    replace(path, anchor, anchor
            + "            # TokSel-OPRD entropy_k (verl/utils/toksel_positions.py): the teacher picks the K positions from its\n"
            "            # own next-token entropies, drops outlier rollouts (toksel_entropy_k_max_norm) and returns the\n"
            "            # batch tensors of entropy_k_outputs (a dict) as a 10th output. gap_k: the K positions where the\n"
            "            # colocated student's states are farthest from the teacher's (gap_k_outputs, the same 10th output).\n"
            "            toksel_entropy_k = return_last_hidden_repr and rep_distillation_positions == \"entropy_k\"\n"
            "            toksel_gap_k = return_last_hidden_repr and rep_distillation_positions == \"gap_k\"\n"
            "            toksel_entropy_rmpad = None\n"
            "            toksel_selection = None\n")
    # Remove-padding forward: entropy of every packed token, after the temperature division, before log probs.
    anchor = ("                    if compute_entropy:\n"
              "                        local_entropy_rmpad = self._compute_entropy_safe(logits_rmpad) # (total_nnz,)\n")
    replace(path, anchor, anchor
            + "                    if toksel_entropy_k:  # TokSel-OPRD entropy_k: float32, chunked\n"
            "                        from verl.utils.toksel_positions import chunked_entropy\n\n"
            "                        toksel_entropy_rmpad = chunked_entropy(logits_rmpad)  # (total_nnz,), local under sp\n")
    anchor = ("                if return_last_hidden_repr:\n"
              "                    from verl.utils.rep_distillation import (\n"
              "                        _squeeze_hidden_rmpad,\n"
              "                        extract_teacher_response_hidden_repr,\n"
              "                        hidden_states_tuple_to_response_repr,\n"
              "                    )\n\n")
    replace(path, anchor, anchor
            + "                    if toksel_entropy_k:  # TokSel-OPRD entropy_k: back to (B, S) like the hidden states\n"
            "                        from verl.utils.rep_distillation import get_rep_distillation_hidden_state_indices\n"
            "                        from verl.utils.toksel_positions import (\n"
            "                            entropy_k_outputs,\n"
            "                            entropy_k_select_rmpad,\n"
            "                            norm_max_rmpad,\n"
            "                        )\n\n"
            "                        if toksel_entropy_rmpad is None:\n"
            "                            raise RuntimeError(\"entropy_k: no teacher entropies (logits not computed)\")\n"
            "                        toksel_norms_rmpad = "
            + NORMS.format(i=" " * 24, squeeze="_squeeze_hidden_rmpad") + "  # (total_nnz, L)\n"
            "                        if self.use_ulysses_sp:\n"
            "                            toksel_entropy_rmpad = gather_outputs_and_unpad(\n"
            "                                toksel_entropy_rmpad.unsqueeze(-1),\n"
            "                                gather_dim=0,\n"
            "                                unpad_dim=0,\n"
            "                                padding_size=pad_size,\n"
            "                                group=None,\n"
            "                            ).squeeze(-1)\n"
            "                            toksel_norms_rmpad = gather_outputs_and_unpad(\n"
            "                                toksel_norms_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size, group=None\n"
            "                            )\n"
            "                        toksel_selection = entropy_k_outputs(\n"
            "                            *entropy_k_select_rmpad(\n"
            "                                toksel_entropy_rmpad, indices, batch_size, seqlen, response_mask, rep_distillation_last_k\n"
            "                            ),\n"
            "                            norm_max_rmpad(toksel_norms_rmpad, indices, batch_size, seqlen, response_mask),\n"
            "                            toksel_entropy_k_max_norm,\n"
            "                        )\n"
            "                    if toksel_gap_k:  # TokSel-OPRD gap_k: the colocated student on this packed micro batch\n"
            "                        from verl.utils.toksel_positions import gap_k_outputs, gap_k_scores_rmpad\n\n"
            "                        if self.use_ulysses_sp:\n"
            "                            raise RuntimeError(\"gap_k does not support Ulysses sequence parallelism\")\n"
            "                        toksel_selection = gap_k_outputs(\n"
            "                            *gap_k_scores_rmpad(\n"
            "                                output.hidden_states, input_ids_rmpad, position_ids_rmpad, indices, batch_size,\n"
            "                                seqlen, response_mask, rep_distillation_layers, toksel_gap_metric,\n"
            "                            ),\n"
            "                            response_mask,\n"
            "                            rep_distillation_last_k,\n"
            "                            toksel_gap_metric,\n"
            "                        )\n\n")
    replace(path,
            "                            last_k=rep_distillation_last_k,\n"
            "                            first_k=rep_distillation_first_k,\n"
            "                        )\n"
            "                    else:\n",
            "                            last_k=rep_distillation_last_k,\n"
            "                            first_k=rep_distillation_first_k,\n"
            "                            " + MASK_ARG
            + "                        )\n"
            "                    else:\n")
    replace(path,
            "                            \"last\",\n"
            "                            last_k=rep_distillation_last_k,\n"
            "                            first_k=rep_distillation_first_k,\n"
            "                        )\n"
            "                    del output\n",
            "                            \"last\",\n"
            "                            last_k=rep_distillation_last_k,\n"
            "                            first_k=rep_distillation_first_k,\n"
            "                            " + MASK_ARG
            + "                        )\n"
            "                    del output\n")
    # Padded forward: the logits at the hidden states' own indices, read before rm_logits_resp.div_ changes
    # [-R-1:-1] in place.
    anchor = "                    rm_logits_resp = rm_logits_resp.div_(teacher_temperature)\n"
    replace(path, anchor,
            "                    if toksel_entropy_k:  # TokSel-OPRD entropy_k: logits at [-R:] (not [-R-1:-1]), before\n"
            "                        # the in-place temperature division below, which touches only [-R-1:-1]\n"
            "                        from verl.utils.rep_distillation import get_rep_distillation_hidden_state_indices\n"
            "                        from verl.utils.toksel_positions import (\n"
            "                            chunked_entropy,\n"
            "                            entropy_k_outputs,\n"
            "                            entropy_k_select,\n"
            "                            norm_max_over_response,\n"
            "                        )\n\n"
            "                        toksel_selection = entropy_k_outputs(\n"
            "                            *entropy_k_select(\n"
            "                                chunked_entropy(rm_output_logits[:, -response_length:, :], temperature=teacher_temperature),\n"
            "                                response_mask,\n"
            "                                rep_distillation_last_k,\n"
            "                            ),\n"
            "                            norm_max_over_response(\n"
            "                                " + NORMS.format(i=" " * 32, squeeze="") + ",  # (B, S, L)\n"
            "                                response_mask,\n"
            "                            ),\n"
            "                            toksel_entropy_k_max_norm,\n"
            "                        )\n" + anchor)
    anchor = ("                if return_last_hidden_repr:\n"
              "                    from verl.utils.rep_distillation import extract_teacher_response_hidden_repr\n\n"
              "                    teacher_hidden = (\n")
    replace(path, anchor, anchor.replace(
        "                    teacher_hidden = (\n",
        "                    if toksel_gap_k:  # TokSel-OPRD gap_k: the colocated student on this padded micro batch\n"
        "                        from verl.utils.toksel_positions import gap_k_outputs, gap_k_scores_padded\n\n"
        "                        toksel_selection = gap_k_outputs(\n"
        "                            *gap_k_scores_padded(\n"
        "                                output.hidden_states, input_ids, attention_mask, position_ids, response_mask,\n"
        "                                rep_distillation_layers, toksel_gap_metric,\n"
        "                            ),\n"
        "                            response_mask,\n"
        "                            rep_distillation_last_k,\n"
        "                            toksel_gap_metric,\n"
        "                        )\n"
        "                    teacher_hidden = (\n"))
    replace(path,
            "                        rep_distillation_layers,\n"
            "                        last_k=rep_distillation_last_k,\n"
            "                        first_k=rep_distillation_first_k,\n"
            "                    )\n"
            "                    del output\n",
            "                        rep_distillation_layers,\n"
            "                        last_k=rep_distillation_last_k,\n"
            "                        first_k=rep_distillation_first_k,\n"
            "                        " + MASK_ARG
            + "                    )\n"
            "                    del output\n")
    replace(path,
            "                teacher_last_hidden_repr,\n            )\n\n    def _extract_teacher_attn_rows(",
            "                teacher_last_hidden_repr,\n"
            "                toksel_selection,  # TokSel-OPRD entropy_k / gap_k: the rule's output tensors, or None\n"
            "            )\n\n    def _extract_teacher_attn_rows(")

    # compute_rm_score: the guard's tau and the gap metric from this worker's own config
    # (reward_model.toksel_entropy_k_max_norm / toksel_gap_metric, set by the launcher from TOKSEL_ENTROPY_K_MAX_NORM /
    # TOKSEL_GAP_METRIC), so they reach the Ray worker with the config, not the environment.
    anchor = ('        rep_distillation_first_k = int(data.meta_info.get("rep_distillation_first_k", 50))\n'
              '        use_att_distillation = data.meta_info.get("use_att_distillation", False)\n')
    replace(path, anchor, anchor
            + "        toksel_entropy_k_max_norm = 0.0  # TokSel-OPRD entropy_k outlier guard (verl/utils/toksel_positions.py)\n"
            "        if use_rep_distillation and rep_distillation_positions == \"entropy_k\":\n"
            "            from verl.utils.toksel_positions import resolve_max_norm\n\n"
            "            toksel_entropy_k_max_norm = resolve_max_norm(self.config.get(\"toksel_entropy_k_max_norm\", None))\n"
            "        toksel_gap_metric = \"mse\"  # TokSel-OPRD gap_k\n"
            "        if use_rep_distillation and rep_distillation_positions == \"gap_k\":\n"
            "            from verl.utils.toksel_positions import resolve_gap_metric\n\n"
            "            toksel_gap_metric = resolve_gap_metric(self.config.get(\"toksel_gap_metric\", None))\n"
            "        from verl.utils.toksel_positions import check_seed  # TokSel-OPRD TOKSEL_SEED: the driver's seed\n\n"
            "        check_seed(\n"
            "            data.meta_info,\n"
            "            \"compute_rm_score\",\n"
            "            required=use_rep_distillation and rep_distillation_positions == \"random_k\",\n"
            "        )\n")
    replace(path,
            "                    rep_distillation_first_k=rep_distillation_first_k,\n"
            "                )\n"
            "                output_logp.append(teacher_logp_batch)\n",
            "                    rep_distillation_first_k=rep_distillation_first_k,\n"
            "                    toksel_entropy_k_max_norm=toksel_entropy_k_max_norm,  # TokSel-OPRD\n"
            "                    toksel_gap_metric=toksel_gap_metric,  # TokSel-OPRD\n"
            "                )\n"
            "                output_logp.append(teacher_logp_batch)\n")
    # The selection follows teacher_last_hidden_repr through concatenation and re-ordering.
    anchor = "            output_teacher_attn_rows = []\n"
    replace(path, anchor, anchor
            + "            output_toksel_selection = []  # TokSel-OPRD entropy_k: entropy_k_outputs' tensors per micro batch\n")
    replace(path,
            "                    teacher_last_hidden_repr_batch,\n                ) = self._forward_micro_batch(",
            "                    teacher_last_hidden_repr_batch,\n"
            "                    toksel_selection_batch,\n"
            "                ) = self._forward_micro_batch(")
    anchor = ("                if use_rep_distillation:\n"
              "                    if teacher_last_hidden_repr_batch is None:\n")
    replace(path, anchor,
            f"                if use_rep_distillation and rep_distillation_positions in {TEACHER_RULES}:  # TokSel-OPRD\n"
            "                    if toksel_selection_batch is None:\n"
            "                        raise RuntimeError(\n"
            "                            f\"{rep_distillation_positions}: the teacher forward returned no position selection\"\n"
            "                        )\n"
            "                    output_toksel_selection.append(\n"
            "                        {key: value.detach().float().cpu() for key, value in toksel_selection_batch.items()}\n"
            "                    )\n"
            + anchor)
    anchor = "                teacher_last_hidden_repr = torch.cat(output_teacher_last_hidden_repr, dim=0)\n"
    replace(path, anchor, anchor
            + "\n"
            "            # TokSel-OPRD entropy_k: concatenated, and re-ordered below, exactly like teacher_last_hidden_repr.\n"
            "            toksel_outputs = {}\n"
            "            if len(output_toksel_selection) > 0:\n"
            "                toksel_outputs = {\n"
            "                    key: torch.cat([part[key] for part in output_toksel_selection], dim=0)\n"
            "                    for key in output_toksel_selection[0]\n"
            "                }\n"
            "                if teacher_last_hidden_repr is None or any(\n"
            "                    value.size(0) != teacher_last_hidden_repr.size(0) for value in toksel_outputs.values()\n"
            "                ):\n"
            "                    raise RuntimeError(\"entropy_k: position masks and teacher reprs cover different samples\")\n")
    anchor = ("                    teacher_last_hidden_repr = restore_dynamic_batch(\n"
              "                        teacher_last_hidden_repr.contiguous(), dynamic_batch_idx_list\n"
              "                    )\n")
    replace(path, anchor, anchor
            + "                toksel_outputs = {  # TokSel-OPRD entropy_k: the reprs' re-ordering\n"
            "                    key: restore_dynamic_batch(value.contiguous(), dynamic_batch_idx_list)\n"
            "                    for key, value in toksel_outputs.items()\n"
            "                }\n")
    anchor = '                tensors["teacher_last_hidden_repr"] = teacher_last_hidden_repr\n'
    replace(path, anchor, anchor
            + "            tensors.update(toksel_outputs)  # TokSel-OPRD entropy_k: into the training batch with the reprs\n")

    # gap_k: the actor worker registers itself, so a teacher worker colocated in the same WorkerDict process can run
    # the student's FSDP module (verl/utils/toksel_positions.py: colocated_student).
    anchor = ("            self.actor = DataParallelPPOActor(\n"
              "                config=actor_cfg, actor_module=self.actor_module_fsdp, actor_optimizer=self.actor_optimizer\n"
              "            )\n")
    replace(path, anchor, anchor
            + "            from verl.utils.toksel_positions import register_student_worker  # TokSel-OPRD gap_k\n\n"
            "            register_student_worker(self)\n")

    # TOKSEL_SEED: the CUDA seed of vLLM's sampling stream (rollout_mode() switches to gen_random_states), moved by the
    # rollout seed; seed 0 gives upstream's gen_dp_rank + 1000.
    replace(path,
            "        get_torch_device().manual_seed(gen_dp_rank + 1000)  # make sure all tp ranks have the same random states\n",
            "        from verl.utils.toksel_positions import rollout_gen_seed  # TokSel-OPRD TOKSEL_SEED\n\n"
            "        # make sure all tp ranks have the same random states\n"
            "        get_torch_device().manual_seed(rollout_gen_seed(gen_dp_rank, self.config.rollout.get(\"seed\", 0)))\n")


def patch_launcher(path: Path) -> None:
    """The entropy_k guard's tau, from the environment into the teacher worker's config. The override is added only
    when TOKSEL_ENTROPY_K_MAX_NORM is set, so every other run's Hydra config stays exactly upstream's; without the key
    compute_rm_score uses the default (ENTROPY_K_MAX_NORM in positions.py)."""
    anchor = "    reward_model.model.use_remove_padding=True \\\n"
    replace(path, anchor, anchor
            + "    ${TOKSEL_ENTROPY_K_MAX_NORM:++reward_model.toksel_entropy_k_max_norm=$TOKSEL_ENTROPY_K_MAX_NORM} \\\n"
            "    ${TOKSEL_GAP_METRIC:++reward_model.toksel_gap_metric=$TOKSEL_GAP_METRIC} \\\n")
    # TOKSEL_SEED: decided here, at prepare time, so an unseeded run's launcher keeps exactly its old text. The value
    # is written into the line; the driver checks it against its own TOKSEL_SEED (seed_meta).
    seed = env_seed()
    if seed is not None:
        replace(path, SHUFFLE_LINE, seeded_shuffle_line(seed))


SHUFFLE_LINE = "    data.shuffle=False \\\n"


def seeded_shuffle_line(seed: int) -> str:
    return f"    data.shuffle=True data.seed={seed} +actor_rollout_ref.rollout.seed={seed} \\\n"


def patch_rollout_config(path: Path) -> None:
    """TOKSEL_SEED: RolloutConfig has no seed field, so verl's omega_conf_to_dataclass would refuse the launcher's
    +actor_rollout_ref.rollout.seed; vllm_rollout_spmd already passes config.get("seed", 0) to vLLM."""
    anchor = "    over_sample_rate: float = 0.0\n"
    replace(path, anchor, anchor
            + "\n"
            "    # TokSel-OPRD TOKSEL_SEED: vLLM's engine seed and the offset of its sampling stream (fsdp_workers\n"
            "    # _build_rollout); the launcher sets it only when TOKSEL_SEED is set.\n"
            "    seed: int = 0\n")


def patch_trainer(path: Path) -> None:
    """TOKSEL_SEED on the driver: check the config and the checkpoint at the start of fit, then send the seed with the
    batch to compute_rm_score and update_actor."""
    anchor = "        self._load_checkpoint()\n"
    replace(path, anchor, anchor
            + "        # TokSel-OPRD TOKSEL_SEED: the config must carry the driver's seed, a resumed checkpoint must be of it\n"
            "        from verl.utils.toksel_positions import check_resume_seed, seed_meta\n\n"
            "        toksel_seed = seed_meta(self.config)\n"
            "        check_resume_seed(self.config.trainer.default_local_dir, toksel_seed, resumed=self.global_steps > 0)\n"
            "        print(f\"TokSel-OPRD: TOKSEL_SEED={toksel_seed}\")\n")
    anchor = ('                            batch.meta_info["rep_distillation_layers"] = (\n'
              '                                self.config.actor_rollout_ref.actor.get("rep_distillation_layers", "last")\n'
              '                            )\n')
    replace(path, anchor, anchor
            + "                            # TokSel-OPRD TOKSEL_SEED (fit's start): checked by compute_rm_score and update_policy\n"
            "                            batch.meta_info[\"toksel_seed\"] = toksel_seed\n")


def patch_actor(path: Path) -> None:
    anchor = ("        if use_rep_distillation:\n"
              "            select_keys.append(\"teacher_last_hidden_repr\")\n")
    replace(path, anchor, anchor
            + f"            if rep_distillation_positions in {TEACHER_RULES}:  # TokSel-OPRD: the teacher's selection\n"
            "                select_keys.append(\"toksel_position_mask\")\n")
    anchor = ('        multi_layer_rep = rep_distillation_layers != "last"\n'
              "\n"
              "        select_keys = [\n")
    replace(path, anchor, anchor.replace(
        "\n\n",
        "\n"
        "        # TokSel-OPRD TOKSEL_SEED: this process's seed must be the driver's (random_k draws with it)\n"
        "        from verl.utils.toksel_positions import check_seed\n\n"
        "        check_seed(\n"
        "            data.meta_info,\n"
        "            \"update_policy\",\n"
        "            required=use_rep_distillation and rep_distillation_positions == \"random_k\",\n"
        "        )\n\n"))
    replace(path,
            f"                            elif rep_distillation_positions in {KS}:\n",
            f"                            elif rep_distillation_positions in {TEACHER_RULES}:  # TokSel-OPRD\n"
            "                                # The student's per-token states at the teacher's positions (toksel_position_mask).\n"
            "                                from verl.utils.toksel_positions import compact_selected\n\n"
            "                                student_repr, position_mask = compact_selected(\n"
            "                                    student_repr, model_inputs[\"toksel_position_mask\"], rep_distillation_last_k\n"
            "                                )\n"
            "                                if student_repr.shape != teacher_repr.shape:\n"
            "                                    raise ValueError(\n"
            "                                        f\"{rep_distillation_positions}: student repr {tuple(student_repr.shape)} \"\n"
            "                                        f\"does not match teacher repr {tuple(teacher_repr.shape)}\"\n"
            "                                    )\n"
            f"                            elif rep_distillation_positions in {KS_NEW}:  # TokSel-OPRD\n")


def patch_metrics(path: Path) -> None:
    replace(path,
            f"    if rep_positions in {KS}:\n"
            "        from verl.utils.rep_distillation import build_compact_rep_distillation_position_mask\n\n"
            "        compact_mask = build_compact_rep_distillation_position_mask(\n"
            "            batch.batch[\"response_mask\"],\n"
            "            rep_positions,\n"
            "            batch.meta_info.get(\"rep_distillation_last_k\", 32),\n"
            "            batch.meta_info.get(\"rep_distillation_first_k\", 50),\n"
            "        )\n",
            f"    if rep_positions in {KS_ALL}:  # TokSel-OPRD\n"
            "        from verl.utils.rep_distillation import build_compact_rep_distillation_position_mask\n\n"
            f"        if rep_positions in {TEACHER_RULES}:  # the teacher worker's selection, compacted like its reprs\n"
            "            from verl.utils.toksel_positions import compact_position_mask\n\n"
            "            compact_mask = compact_position_mask(\n"
            "                batch.batch[\"toksel_position_mask\"], batch.meta_info.get(\"rep_distillation_last_k\", 32)\n"
            "            )\n"
            "        else:\n"
            "            compact_mask = build_compact_rep_distillation_position_mask(\n"
            "                batch.batch[\"response_mask\"],\n"
            "                rep_positions,\n"
            "                batch.meta_info.get(\"rep_distillation_last_k\", 32),\n"
            "                batch.meta_info.get(\"rep_distillation_first_k\", 50),\n"
            "            )\n")
    replace(path, f"    if rep_positions in {KS}:\n        metrics[\"rep/compact_token_len\"]",
            f"    if rep_positions in {KS_ALL}:  # TokSel-OPRD\n        metrics[\"rep/compact_token_len\"]")
    anchor = '    if batch.meta_info.get("rep_distillation_positions") == "first_k":\n'
    replace(path, anchor,
            '    if batch.meta_info.get("rep_distillation_positions") == "random_k":  # TokSel-OPRD\n'
            '        metrics["rep/random_k"] = batch.meta_info.get("rep_distillation_last_k", 32)\n'
            '    if batch.meta_info.get("rep_distillation_positions") == "stride_k":  # TokSel-OPRD\n'
            '        metrics["rep/stride_k"] = batch.meta_info.get("rep_distillation_last_k", 32)\n'
            '    if batch.meta_info.get("rep_distillation_positions") == "entropy_k":  # TokSel-OPRD\n'
            '        from verl.utils.toksel_positions import entropy_k_metrics\n\n'
            '        metrics.update(entropy_k_metrics(batch.batch, batch.meta_info.get("rep_distillation_last_k", 32)))\n'
            '    if batch.meta_info.get("rep_distillation_positions") == "gap_k":  # TokSel-OPRD\n'
            '        from verl.utils.toksel_positions import gap_k_metrics\n\n'
            '        metrics.update(gap_k_metrics(batch.batch, batch.meta_info.get("rep_distillation_last_k", 32)))\n'
            '    if batch.meta_info.get("toksel_seed") is not None:  # TokSel-OPRD TOKSEL_SEED, the driver\'s\n'
            '        metrics["rep/toksel_seed"] = batch.meta_info["toksel_seed"]\n'
            + anchor)
    # entropy_k with every rollout dropped by the guard selects nothing: the raw teacher norm metrics would reduce
    # over an empty tensor (mean NaN, max raises), so they report 0 instead.
    anchor = ("            teacher_norm = torch.masked_select(teacher_repr.norm(dim=-1), compact_mask.bool())\n"
              "    elif teacher_repr.dim() == 4 or (\n")
    replace(path, anchor, anchor.replace(
        "    elif",
        "        if rep_positions == \"entropy_k\" and teacher_norm.numel() == 0:  # TokSel-OPRD: all rollouts dropped\n"
        "            teacher_norm = teacher_repr.new_zeros(1)\n"
        "    elif"))


PROJECT_HELPER = '''

def _toksel_project(repr: torch.Tensor, hidden_index: int, positions: str, layers: str) -> torch.Tensor:
    """TokSel-OPRD PCA all-token supervision (verl/utils/toksel_projection.py): with TOKSEL_PROJ_FILE /
    TOKSEL_PROJ_RANK set, project one distilled layer's per-token repr onto its basis row (sqrt(r/D) scaled, float32),
    on the teacher worker before shipping and on the actor before the loss. Unset: the repr unchanged."""
    from verl.utils.toksel_projection import env_projection, project_layer

    proj = env_projection()
    if proj is None:
        return repr
    if positions != "all" or layers != "all":
        raise ValueError(
            f"the TokSel projection needs rep_distillation_positions and layers 'all', got {positions!r}, {layers!r}"
        )
    return project_layer(repr, hidden_index, proj)
'''


def patch_projection(repdist: Path, workers: Path, actor: Path, metrics: Path, trainer: Path) -> None:
    """All-token projection: project every distilled layer's
    per-token repr onto a fixed basis in both multi-layer extraction paths, check the configuration on the driver, and
    have both workers compare their projection with the driver's (sent in meta_info like TOKSEL_SEED)."""
    replace(repdist,
            "            _extract_single_layer_response_repr(hidden_states[idx].float(), response_mask, positions)\n"
            "            for idx in layer_indices\n",
            "            _toksel_project(  # TokSel-OPRD projection (unset: unchanged)\n"
            "                _extract_single_layer_response_repr(hidden_states[idx].float(), response_mask, positions),\n"
            "                idx, positions, layers,\n"
            "            )\n"
            "            for idx in layer_indices\n")
    replace(repdist,
            "        layer_reprs.append(\n"
            "            _extract_single_layer_response_repr(layer_hidden.float(), response_mask, positions)\n"
            "        )\n",
            "        layer_reprs.append(\n"
            "            _toksel_project(  # TokSel-OPRD projection (unset: unchanged)\n"
            "                _extract_single_layer_response_repr(layer_hidden.float(), response_mask, positions),\n"
            "                idx, positions, layers,\n"
            "            )\n"
            "        )\n")
    repdist.write_text(repdist.read_text() + PROJECT_HELPER)
    for path, where in ((workers, "compute_rm_score"), (actor, "update_policy")):
        anchor = ("        check_seed(\n"
                  "            data.meta_info,\n"
                  f"            \"{where}\",\n"
                  "            required=use_rep_distillation and rep_distillation_positions == \"random_k\",\n"
                  "        )\n")
        replace(path, anchor, anchor
                + "        from verl.utils.toksel_projection import check_projection_meta  # TokSel-OPRD: the driver's\n\n"
                f"        check_projection_meta(data.meta_info.get(\"toksel_proj\"), \"{where}\")\n")
    anchor = "        print(f\"TokSel-OPRD: TOKSEL_SEED={toksel_seed}\")\n"
    replace(trainer, anchor, anchor
            + "        # TokSel-OPRD projection (TOKSEL_PROJ_FILE / TOKSEL_PROJ_RANK): every position of every layer\n"
            "        from verl.utils.toksel_projection import check_projection_config, env_projection, projection_meta\n\n"
            "        toksel_proj = projection_meta(env_projection())\n"
            "        check_projection_config(\n"
            "            self.config.actor_rollout_ref.actor.get(\"rep_distillation_positions\", \"last\"),\n"
            "            self.config.actor_rollout_ref.actor.get(\"rep_distillation_layers\", \"last\"),\n"
            "        )\n"
            "        print(f\"TokSel-OPRD: TOKSEL_PROJ={toksel_proj}\")\n")
    anchor = "                            batch.meta_info[\"toksel_seed\"] = toksel_seed\n"
    replace(trainer, anchor, anchor
            + "                            batch.meta_info[\"toksel_proj\"] = toksel_proj  # TokSel-OPRD, checked by both workers\n")
    anchor = '        metrics["rep/toksel_seed"] = batch.meta_info["toksel_seed"]\n'
    replace(metrics, anchor, anchor
            + '    if batch.meta_info.get("toksel_proj") is not None:  # TokSel-OPRD projection\n'
            '        metrics["rep/toksel_proj_rank"] = batch.meta_info["toksel_proj"]["rank"]\n')


def main(src: Path) -> None:
    verl = src / "verl" / "verl"
    repdist = verl / "utils" / "rep_distillation.py"
    workers = verl / "workers" / "fsdp_workers.py"
    actor = verl / "workers" / "actor" / "dp_actor.py"
    metrics = verl / "trainer" / "ppo" / "metric_utils.py"
    trainer = verl / "trainer" / "ppo" / "ray_trainer.py"
    rollout_config = verl / "workers" / "config" / "rollout.py"
    module = verl / "utils" / "toksel_positions.py"
    projection_module = verl / "utils" / "toksel_projection.py"
    launcher = src / "on_policy_distillation.sh"
    shutil.copyfile(HERE / "positions.py", module)
    shutil.copyfile(HERE / "projection_basis.py", projection_module)
    patch_rep_distillation(repdist)
    patch_workers(workers)
    patch_actor(actor)
    patch_metrics(metrics)
    patch_trainer(trainer)
    patch_rollout_config(rollout_config)
    patch_launcher(launcher)
    patch_projection(repdist, workers, actor, metrics, trainer)
    for path in (repdist, workers, actor, metrics, trainer, rollout_config, module, projection_module):
        py_compile.compile(str(path), doraise=True)
    print(f"apply_patch: TokSel-OPRD position rules (random_k, stride_k, entropy_k with its outlier guard, gap_k), "
          f"TOKSEL_SEED (here {env_seed()}) and the TOKSEL_PROJ_* all-token projection added to {src}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
