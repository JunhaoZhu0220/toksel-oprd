"""TokSel-OPRD's selection rules beyond upstream's first_k / last_k: random_k, stride_k, entropy_k and gap_k."""

from __future__ import annotations

import hashlib
import math
import os
import re
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

RANDOM_K = "random_k"
SALT = 20261104  # fixed: every process must draw the same positions

TOKSEL_SEED_ENV = "TOKSEL_SEED"
TOKSEL_SEED_MAX = 2**31 - 1  # vLLM's start-up seeding passes it to numpy, which takes < 2**32
TOKSEL_SEED_KEY = "toksel_seed"  # batch.meta_info key: the driver's seed (None when unset)
GEN_SEED_STRIDE = 100_000  # rollout_gen_seed: seed s moves every dp rank's stream by s x this (dp ranks < 99,000)
TOKSEL_SEED_MARKER = "toksel_seed.txt"  # in the checkpoint directory: the seed the run was started with

ENTROPY_K = "entropy_k"
# Rows of logits per entropy chunk. Each chunk needs about four chunk x vocab float32 buffers, ~0.6 GB each for
# 1,024 rows and Qwen2's 151,936-token vocabulary; upstream's _compute_entropy_safe takes 4,096 rows.
ENTROPY_CHUNK_ROWS = 1024
# The tau of the guarded entropy_k run; the guard is off unless TOKSEL_ENTROPY_K_MAX_NORM is set.
GUARDED_RUN_MAX_NORM = 1500.0
ENTROPY_K_MAX_NORM = 0.0  # default tau: guard off


def random_k_seed(n: int, k: int, seed: int | None) -> int:
    """The generator seed of random_k's draw for valid length n. TOKSEL_SEED unset: SALT + 1,000,003 n + 7,919 k;
    set: 63 bits of a BLAKE2b hash of (SALT, seed, n, k), the same in every process."""
    if seed is None:
        return SALT + 1_000_003 * n + 7_919 * k
    digest = hashlib.blake2b(f"toksel-random_k:{SALT}:{seed}:{n}:{k}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") >> 1


@lru_cache(maxsize=65536)
def random_indices(n: int, k: int, seed: int | None = None) -> tuple[int, ...]:
    """Sorted positions in [0, n): all of them if n <= k, else k drawn uniformly without replacement."""
    if k <= 0 or n <= 0:
        return ()
    if n <= k:
        return tuple(range(n))
    gen = torch.Generator().manual_seed(random_k_seed(n, k, seed))
    return tuple(sorted(torch.randperm(n, generator=gen)[:k].tolist()))


def random_position_mask(response_mask: torch.Tensor, k: int) -> torch.Tensor:
    """(B, T) float mask with min(k, n_b) ones per row, at random_indices(n_b, k, this process's TOKSEL_SEED)."""
    seed = env_seed()
    response_mask = response_mask.float()
    mask = torch.zeros_like(response_mask)
    for b, n in enumerate(response_mask.long().sum(dim=1).tolist()):
        idx = random_indices(int(n), int(k), seed)
        if idx:
            mask[b, torch.tensor(idx, device=mask.device)] = 1.0
    return mask * response_mask


def env_seed() -> int | None:
    """This process's TOKSEL_SEED: None when unset or empty, else a decimal integer in [1, TOKSEL_SEED_MAX] (no sign,
    spaces or leading zeros, so the launcher's Hydra value and this one are the same text)."""
    raw = os.environ.get(TOKSEL_SEED_ENV, "")
    if raw == "":
        return None
    if not re.fullmatch(r"[1-9][0-9]*", raw) or int(raw) > TOKSEL_SEED_MAX:
        raise ValueError(f"{TOKSEL_SEED_ENV} must be an integer in [1, {TOKSEL_SEED_MAX}] or unset, got {raw!r}")
    return int(raw)


def check_seed(meta_info: dict, where: str, required: bool) -> int | None:
    """Compare this process's TOKSEL_SEED with the driver's (meta_info["toksel_seed"]); fail on a mismatch, and when
    the driver sent none although required (random_k, whose positions depend on it). Returns the seed."""
    mine = env_seed()
    if TOKSEL_SEED_KEY not in meta_info:
        if required:
            raise RuntimeError(f"TOKSEL_SEED check in {where}: the driver sent no meta_info[{TOKSEL_SEED_KEY!r}]")
        return mine
    driver = meta_info[TOKSEL_SEED_KEY]
    if driver != mine:
        raise RuntimeError(
            f"TOKSEL_SEED mismatch in {where} (pid {os.getpid()}): the driver's is {driver!r}, this process's "
            f"{mine!r}; random_k would draw other positions here than on the driver"
        )
    return mine


def seed_meta(config) -> int | None:
    """The driver's TOKSEL_SEED, for batch.meta_info, after checking that the trainer config carries it: set, the
    launcher's actor_rollout_ref.rollout.seed, data.seed and data.shuffle=True; unset, no rollout seed (or 0)."""
    seed = env_seed()
    rollout_seed = config.actor_rollout_ref.rollout.get("seed", 0)
    data_seed, shuffle = config.data.get("seed", None), config.data.get("shuffle", None)
    if seed is None:
        if rollout_seed not in (0, None):
            raise RuntimeError(f"TOKSEL_SEED is unset but actor_rollout_ref.rollout.seed={rollout_seed!r}")
    elif not (rollout_seed == seed and data_seed == seed and shuffle is True):
        raise RuntimeError(
            f"TOKSEL_SEED={seed} but the config has actor_rollout_ref.rollout.seed={rollout_seed!r}, "
            f"data.seed={data_seed!r}, data.shuffle={shuffle!r} (the launcher sets all three)"
        )
    return seed


def rollout_gen_seed(gen_dp_rank: int, rollout_seed) -> int:
    """The CUDA seed of vLLM's sampling stream on rollout dp rank gen_dp_rank (fsdp_workers _build_rollout):
    upstream's gen_dp_rank + 1000 for rollout seed 0 (TOKSEL_SEED unset), + GEN_SEED_STRIDE x seed otherwise. The
    config's seed (actor_rollout_ref.rollout.seed) must be this process's TOKSEL_SEED."""
    rollout_seed = int(rollout_seed or 0)
    if rollout_seed != (env_seed() or 0):
        raise RuntimeError(
            f"actor_rollout_ref.rollout.seed={rollout_seed} but this process's TOKSEL_SEED is {env_seed()!r} "
            f"(pid {os.getpid()})"
        )
    if not 0 <= gen_dp_rank < GEN_SEED_STRIDE - 1000:
        raise ValueError(f"rollout dp rank {gen_dp_rank} out of range for GEN_SEED_STRIDE")
    return gen_dp_rank + 1000 + GEN_SEED_STRIDE * rollout_seed


def check_resume_seed(ckpt_dir: str, seed: int | None, resumed: bool) -> None:
    """Refuse to resume a checkpoint written under another TOKSEL_SEED (its data order and rollout seed differ). The
    seed a run was started with is kept in <ckpt_dir>/toksel_seed.txt ("none" = unset); a run without the file (from
    before the seed existed) counts as unset. Written when the run starts from scratch."""
    marker = Path(ckpt_dir) / TOKSEL_SEED_MARKER
    mine = "none" if seed is None else str(seed)
    if resumed:
        theirs = marker.read_text().strip() if marker.exists() else "none"
        if theirs != mine:
            raise RuntimeError(
                f"{ckpt_dir} holds a checkpoint of a run with TOKSEL_SEED={theirs}; this one has {mine}"
            )
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(mine + "\n")


STRIDE_K = "stride_k"


@lru_cache(maxsize=65536)
def stride_indices(n: int, k: int) -> tuple[int, ...]:
    """Sorted positions in [0, n): all of them if n <= k, else the floor of the middle of each of k equal segments.
    With n > k the unrounded positions are n/k > 1 apart, so the floors are distinct and increasing, and the last
    is < n; with n >= 2k each floor lies inside its own segment."""
    if k <= 0 or n <= 0:
        return ()
    if n <= k:
        return tuple(range(n))
    return tuple((2 * i + 1) * n // (2 * k) for i in range(k))


def stride_position_mask(response_mask: torch.Tensor, k: int) -> torch.Tensor:
    """(B, T) float mask with min(k, n_b) ones per row, at stride_indices(n_b, k)."""
    response_mask = response_mask.float()
    mask = torch.zeros_like(response_mask)
    for b, n in enumerate(response_mask.long().sum(dim=1).tolist()):
        idx = stride_indices(int(n), int(k))
        if idx:
            mask[b, torch.tensor(idx, device=mask.device)] = 1.0
    return mask * response_mask


def compact_by_mask(
    repr: torch.Tensor, position_mask: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, T, D) -> (B, k, D): the positions where position_mask is 1, in order, zero-padded to width k.
    Returns the compact repr and its (B, k) mask, like upstream's _compact_single_layer_response_repr."""
    batch_size, hidden_dim = repr.size(0), repr.size(-1)
    if k <= 0:
        return repr.new_zeros(batch_size, 0, hidden_dim), position_mask.new_zeros(batch_size, 0)
    chunks, masks = [], []
    for b in range(batch_size):
        idx = position_mask[b].nonzero(as_tuple=True)[0][:k]
        chunk, chunk_mask = repr[b, idx, :], position_mask[b, idx]
        pad = k - idx.numel()
        chunks.append(F.pad(chunk, (0, 0, 0, pad)).unsqueeze(0))
        masks.append(F.pad(chunk_mask, (0, pad)).unsqueeze(0))
    return torch.cat(chunks, dim=0), torch.cat(masks, dim=0)


# --- entropy_k -------------------------------------------------------------------------------------------------


def _entropy_rows(logits: torch.Tensor, temperature: float, chunk_size: int) -> torch.Tensor:
    out = torch.empty(logits.size(0), dtype=torch.float32, device=logits.device)
    for start in range(0, logits.size(0), chunk_size):
        z = logits[start : start + chunk_size].float()
        if temperature != 1.0:
            z = z / temperature
        log_p = torch.log_softmax(z, dim=-1)
        out[start : start + chunk_size] = -(log_p.exp() * log_p).sum(dim=-1)
    return out


def chunked_entropy(
    logits: torch.Tensor, temperature: float = 1.0, chunk_size: int = ENTROPY_CHUNK_ROWS
) -> torch.Tensor:
    """Float32 entropy of softmax(logits / temperature) over the last dim: (N, V) -> (N,), (B, T, V) -> (B, T)."""
    if temperature <= 0:
        raise ValueError(f"chunked_entropy: temperature must be positive, got {temperature}")
    with torch.autocast(device_type=logits.device.type, enabled=False):
        if logits.dim() == 2:
            return _entropy_rows(logits, temperature, chunk_size)
        if logits.dim() == 3:
            if logits.size(0) == 0:
                return logits.new_zeros(logits.shape[:2], dtype=torch.float32)
            return torch.stack([_entropy_rows(row, temperature, chunk_size) for row in logits])
    raise ValueError(f"chunked_entropy expects (N, V) or (B, T, V) logits, got {tuple(logits.shape)}")


def top_k_position_mask(
    scores: torch.Tensor, response_mask: torch.Tensor, k: int, *, exclude_last: bool, rule: str
) -> torch.Tensor:
    """(B, T) float mask of the k highest scores (B, T) per row over the valid positions 0..n-1 (0..n-2 with
    exclude_last), ties to the lower index; every valid position when n <= k. Raises on a response mask that is not
    left-aligned or a NaN candidate score."""
    if scores.shape != response_mask.shape or response_mask.dim() != 2:
        raise ValueError(f"{rule}: scores {tuple(scores.shape)} and response mask "
                         f"{tuple(response_mask.shape)} must be the same (B, T)")
    valid = response_mask.float()
    k = int(k)
    if k <= 0:
        return torch.zeros_like(valid)
    n = valid.long().sum(dim=1, keepdim=True)
    pos = torch.arange(valid.size(1), device=valid.device).unsqueeze(0)
    if not torch.equal(valid.bool(), pos < n):
        raise ValueError(f"{rule}: response_mask is not left-aligned (valid tokens first, then padding)")
    candidate = pos < (n - 1 if exclude_last else n)
    scores = scores.float().masked_fill(~candidate, float("-inf"))
    if torch.isnan(scores).any():
        raise ValueError(f"{rule}: NaN score at a response position")
    # A stable descending sort keeps equal scores in index order, so ties go to the lower index.
    order = torch.sort(scores, dim=1, descending=True, stable=True).indices[:, :k]
    top = torch.zeros_like(valid).scatter(1, order, 1.0) * candidate.float()
    return torch.where(n > k, top, valid)


def entropy_position_mask(entropy: torch.Tensor, response_mask: torch.Tensor, k: int) -> torch.Tensor:
    """(B, T) float mask of the entropy_k positions, given entropy (B, T) at the response positions."""
    return top_k_position_mask(entropy, response_mask, k, exclude_last=True, rule="entropy_k")


def entropy_k_select(
    full_entropy: torch.Tensor, response_mask: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher-side selection from the next-token entropy at every sequence index."""
    response_len = response_mask.size(1)
    if full_entropy.dim() != 2 or full_entropy.size(0) != response_mask.size(0) or full_entropy.size(1) < response_len:
        raise ValueError(f"entropy_k: full-sequence entropy {tuple(full_entropy.shape)} does not fit response mask "
                         f"{tuple(response_mask.shape)}")
    valid = response_mask.bool()
    entropy = torch.where(valid, full_entropy[:, -response_len:].float(), torch.zeros((), device=valid.device))
    return entropy_position_mask(entropy, response_mask, k), entropy


def entropy_k_select_rmpad(
    entropy_rmpad: torch.Tensor,
    indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
    response_mask: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """entropy_k_select for the packed (remove-padding) forward: entropy_rmpad (total_nnz,) is scattered back to
    (B, S) with the forward's unpad indices (pad_input, as the hidden states are), then selected."""
    from verl.utils.attention_utils import pad_input

    full = pad_input(hidden_states=entropy_rmpad.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen)
    return entropy_k_select(full.squeeze(-1), response_mask, k)


def compact_selected(
    repr: torch.Tensor, position_mask: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, T, D) -> (B, k, D) or (B, L, T, D) -> (B, L, k, D): the states where position_mask (B, T) is 1, in
    ascending order, zero-padded to width k, plus the (B, k) compact mask. compact_by_mask for one or all layers."""
    k = max(int(k), 0)
    if repr.dim() not in (3, 4) or position_mask.dim() != 2 or repr.size(0) != position_mask.size(0) \
            or repr.size(-2) != position_mask.size(1):
        raise ValueError(f"entropy_k: cannot compact repr {tuple(repr.shape)} with position mask "
                         f"{tuple(position_mask.shape)}; expected per-token (B, [L,] T, D) and (B, T)")
    batch_size = repr.size(0)
    if batch_size == 0 or k == 0:
        shape = (batch_size, *repr.shape[1:-2], k, repr.size(-1))
        return repr.new_zeros(shape), position_mask.new_zeros(batch_size, k)
    if int(position_mask.sum(dim=1).max().item()) > k:
        raise ValueError(f"entropy_k: a row selects more than K={k} positions")
    chunks, masks = [], []
    for b in range(batch_size):
        idx = position_mask[b].nonzero(as_tuple=True)[0]
        pad = k - idx.numel()
        chunks.append(F.pad(repr[b].index_select(-2, idx), (0, 0, 0, pad)))
        masks.append(F.pad(position_mask[b, idx], (0, pad)))
    return torch.stack(chunks), torch.stack(masks)


def compact_position_mask(position_mask: torch.Tensor, k: int) -> torch.Tensor:
    """(B, T) -> (B, k): the mask that goes with compact_selected(..., position_mask, k)."""
    return compact_selected(position_mask.unsqueeze(-1), position_mask, k)[1]


def resolve_max_norm(value: object) -> float:
    """The guard's tau from reward_model.toksel_entropy_k_max_norm: None (unset) -> ENTROPY_K_MAX_NORM, 0 -> off."""
    if value is None:
        return ENTROPY_K_MAX_NORM
    tau = float(value)
    if not math.isfinite(tau) or tau < 0:
        raise ValueError(f"toksel_entropy_k_max_norm must be a finite number >= 0 (0 = guard off), got {value!r}")
    return tau


def norm_max_over_response(layer_norms: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """(B, S, L) or (B, S) hidden-state L2 norms at every sequence index (response segment last) -> (B,) float32: the
    max over the layers and the valid response positions, 0 for an empty response. Prompt and padding never count."""
    if layer_norms.dim() == 3:
        layer_norms = layer_norms.amax(dim=-1)
    response_len = response_mask.size(1)
    if layer_norms.dim() != 2 or layer_norms.size(0) != response_mask.size(0) or layer_norms.size(1) < response_len:
        raise ValueError(f"entropy_k guard: norms {tuple(layer_norms.shape)} do not fit response mask "
                         f"{tuple(response_mask.shape)}")
    if response_len == 0:
        return layer_norms.new_zeros(layer_norms.size(0), dtype=torch.float32)
    zero = torch.zeros((), device=layer_norms.device)
    return torch.where(response_mask.bool(), layer_norms[:, -response_len:].float(), zero).amax(dim=1)


def norm_max_rmpad(
    norms_rmpad: torch.Tensor, indices: torch.Tensor, batch_size: int, seqlen: int, response_mask: torch.Tensor
) -> torch.Tensor:
    """norm_max_over_response for the packed forward: norms_rmpad (total_nnz, L) scattered back with the unpad
    indices (pad_input, as the hidden states are)."""
    from verl.utils.attention_utils import pad_input

    if norms_rmpad.dim() == 1:
        norms_rmpad = norms_rmpad.unsqueeze(-1)
    full = pad_input(hidden_states=norms_rmpad, indices=indices, batch=batch_size, seqlen=seqlen)
    return norm_max_over_response(full, response_mask)


def entropy_k_outputs(
    position_mask: torch.Tensor, entropy: torch.Tensor, norm_max: torch.Tensor, max_norm: float
) -> dict[str, torch.Tensor]:
    """The teacher worker's entropy_k batch tensors for one micro batch, with the outlier guard applied: a rollout
    whose norm_max exceeds max_norm (> 0; NaN counts as exceeding) gets an all-zero selection. max_norm = 0: no drop."""
    if max_norm > 0:
        dropped = ~(norm_max <= max_norm)
    else:
        dropped = torch.zeros_like(norm_max, dtype=torch.bool)
    return {
        "toksel_position_mask": position_mask * (~dropped).unsqueeze(1).to(position_mask.dtype),
        "toksel_entropy": entropy,
        "toksel_norm_max": norm_max.float(),
        "toksel_dropped": dropped.float(),
        "toksel_norm_tau": torch.full_like(norm_max, float(max_norm), dtype=torch.float32),
    }


# --- gap_k ---------------------------------------------------------------------------------------------------

GAP_K = "gap_k"
GAP_METRICS = ("mse", "cos")
GAP_METRIC = "mse"  # default of reward_model.toksel_gap_metric (env TOKSEL_GAP_METRIC)


def resolve_gap_metric(value: object) -> str:
    """The gap metric from reward_model.toksel_gap_metric: None (unset) -> GAP_METRIC, else mse or cos."""
    metric = GAP_METRIC if value is None else str(value)
    if metric not in GAP_METRICS:
        raise ValueError(f"toksel_gap_metric must be one of {GAP_METRICS}, got {value!r}")
    return metric


def layer_distance(student: torch.Tensor, teacher: torch.Tensor, metric: str) -> torch.Tensor:
    """(..., D) states -> (...) float32 distance per position: mse = mean over D of (h_S - h_T)^2, cos =
    1 - cosine(h_S, h_T)."""
    if metric not in GAP_METRICS:
        raise ValueError(f"gap_k: unknown metric {metric!r}")
    if student.shape != teacher.shape:
        raise ValueError(f"gap_k: student state {tuple(student.shape)} != teacher state {tuple(teacher.shape)}")
    s, t = student.float(), teacher.float()
    if metric == "mse":
        return (s - t).pow_(2).mean(dim=-1)
    return 1.0 - F.cosine_similarity(s, t, dim=-1, eps=1e-8)


def gap_scores(
    student_hidden: tuple[torch.Tensor, ...], teacher_hidden: tuple[torch.Tensor, ...], layers: str, metric: str
) -> torch.Tensor:
    """e per position: the mean over the distilled layers (get_rep_distillation_hidden_state_indices(..., layers), the
    rep loss's indices) of layer_distance, float32, accumulated one layer at a time; the hidden states' layout without
    D. Both tuples are HF hidden_states of equally deep, equally wide models."""
    from verl.utils.rep_distillation import get_rep_distillation_hidden_state_indices

    if len(student_hidden) != len(teacher_hidden):
        raise ValueError(f"gap_k: the student has {len(student_hidden)} hidden states, the teacher "
                         f"{len(teacher_hidden)}; gap_k needs models of the same depth")
    indices = get_rep_distillation_hidden_state_indices(len(teacher_hidden), layers)
    total = None
    with torch.autocast(device_type=teacher_hidden[0].device.type, enabled=False):
        for i in indices:
            d = layer_distance(student_hidden[i], teacher_hidden[i], metric)
            total = d if total is None else total.add_(d)
    return total / len(indices)


_STUDENT: dict[str, object] = {}  # this process's actor worker (ActorRolloutRefWorker), for gap_k


def register_student_worker(worker: object) -> None:
    """Called by ActorRolloutRefWorker.init_model (actor role): a teacher worker colocated in this process can then
    run the student (gap_k)."""
    _STUDENT["worker"] = worker


def colocated_student(device: torch.device) -> torch.nn.Module:
    """The student's FSDP module from the actor worker registered in this process; fails loudly when gap_k cannot run
    it here."""
    worker = _STUDENT.get("worker")
    if worker is None:
        raise RuntimeError("gap_k: no actor worker in this process. The teacher (reward model) must be colocated with "
                           "the actor: same resource pool (reward_model.enable_resource_pool=False), one WorkerDict "
                           "per GPU")
    if getattr(worker, "_is_offload_param", False):
        raise RuntimeError("gap_k: the actor's parameters are offloaded to the CPU (actor fsdp_config.param_offload); "
                           "gap_k runs the student on the teacher's GPU and needs them there")
    world_size = getattr(worker, "world_size", 1)
    if world_size != 1 or getattr(worker, "ulysses_sequence_parallel_size", 1) != 1:
        raise RuntimeError(f"gap_k: the student's FSDP world size is {world_size} (Ulysses size "
                           f"{getattr(worker, 'ulysses_sequence_parallel_size', 1)}); the teacher can drive the "
                           "student's forward only when both are 1")
    module = worker.actor_module_fsdp
    param = next(module.parameters())
    if param.device.type != torch.device(device).type:
        raise RuntimeError(f"gap_k: the student's parameters are on {param.device}, the teacher runs on {device}")
    return module


def student_hidden_states(device: torch.device, **inputs) -> tuple[torch.Tensor, ...]:
    """The colocated student's HF hidden_states for the given model inputs (packed: input_ids (1, nnz),
    attention_mask None, position_ids; padded: (B, S) inputs), as the actor's rep forward calls the model
    (use_cache=False, output_hidden_states=True), under the caller's no_grad and autocast; eval mode for the call
    (no gradient checkpointing), and logits for the last position only."""
    module = colocated_student(device)
    was_training = module.training
    module.eval()
    try:
        output = module(**inputs, use_cache=False, output_hidden_states=True, logits_to_keep=1)
    finally:
        module.train(was_training)
    return output.hidden_states


def gap_k_scores_rmpad(
    teacher_hidden: tuple[torch.Tensor, ...],
    input_ids_rmpad: torch.Tensor,
    position_ids_rmpad: torch.Tensor,
    indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
    response_mask: torch.Tensor,
    layers: str,
    metric: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed forward: the student on the teacher's packed micro batch; returns the (B, R) float32 scores and the
    teacher's (B, R) last-layer norms, 0 outside the valid tokens. The student's states are freed on return."""
    from verl.utils.attention_utils import pad_input

    student_hidden = student_hidden_states(input_ids_rmpad.device, input_ids=input_ids_rmpad, attention_mask=None,
                                           position_ids=position_ids_rmpad)
    scores_rmpad = gap_scores(student_hidden, teacher_hidden, layers, metric).reshape(-1, 1)
    del student_hidden
    norms_rmpad = teacher_hidden[-1].float().norm(dim=-1).reshape(-1, 1)
    response_len, valid = response_mask.size(1), response_mask.to(torch.float32)
    scores = pad_input(hidden_states=scores_rmpad, indices=indices, batch=batch_size, seqlen=seqlen)
    norms = pad_input(hidden_states=norms_rmpad, indices=indices, batch=batch_size, seqlen=seqlen)
    return scores.squeeze(-1)[:, -response_len:] * valid, norms.squeeze(-1)[:, -response_len:] * valid


def gap_k_scores_padded(
    teacher_hidden: tuple[torch.Tensor, ...],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    response_mask: torch.Tensor,
    layers: str,
    metric: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Padded forward: as gap_k_scores_rmpad, the states sliced to the response segment [:, -R:] first."""
    student_hidden = student_hidden_states(input_ids.device, input_ids=input_ids, attention_mask=attention_mask,
                                           position_ids=position_ids)
    response_len, valid = response_mask.size(1), response_mask.to(torch.float32)
    scores = gap_scores(tuple(h[:, -response_len:] for h in student_hidden),
                        tuple(h[:, -response_len:] for h in teacher_hidden), layers, metric)
    del student_hidden
    return scores * valid, teacher_hidden[-1][:, -response_len:].float().norm(dim=-1) * valid


def gap_k_outputs(
    scores: torch.Tensor, teacher_norm: torch.Tensor, response_mask: torch.Tensor, k: int, metric: str
) -> dict[str, torch.Tensor]:
    """The teacher worker's gap_k batch tensors for one micro batch: the selection and, for the driver's metrics,
    the (B, R) scores, the teacher's (B, R) last-layer norms and the metric flag."""
    return {
        "toksel_position_mask": top_k_position_mask(scores, response_mask, k, exclude_last=False, rule="gap_k"),
        "toksel_gap": scores.float(),
        "toksel_teacher_norm": teacher_norm.float(),
        "toksel_gap_is_cos": torch.full((response_mask.size(0),), float(metric == "cos"), dtype=torch.float32,
                                        device=response_mask.device),
    }


def gap_k_metrics(tensors, k: int) -> dict[str, float]:
    """Driver-side logging from the merged batch: K, the metric, the token-mean score and teacher last-layer norm
    over the selected and over all valid positions, and the mean relative position t/n of the selected ones."""
    sel, valid = tensors["toksel_position_mask"].float(), tensors["response_mask"].float()
    scores, norms = tensors["toksel_gap"].float(), tensors["toksel_teacher_norm"].float()
    n_sel, n_valid = sel.sum().clamp(min=1), valid.sum().clamp(min=1)
    n = valid.sum(dim=1, keepdim=True).clamp(min=1)
    relpos = torch.arange(valid.size(1), device=valid.device, dtype=torch.float32).unsqueeze(0) / n
    return {
        "rep/gap_k": k,
        "rep/gap_k_metric_is_cos": float(tensors["toksel_gap_is_cos"].float().max()) if sel.size(0) else 0.0,
        "rep/gap_k_sel_gap": float((scores * sel).sum() / n_sel),
        "rep/gap_k_all_gap": float((scores * valid).sum() / n_valid),
        "rep/gap_k_sel_relpos": float((relpos * sel).sum() / n_sel),
        "rep/gap_k_sel_teacher_norm": float((norms * sel).sum() / n_sel),
        "rep/gap_k_all_teacher_norm": float((norms * valid).sum() / n_valid),
    }


def entropy_k_metrics(tensors, k: int) -> dict[str, float]:
    """Driver-side logging from the merged batch: K; the token-mean teacher entropy over the selected and over all
    valid positions (dropped rollouts count in the latter only); the guard: rollouts dropped this step, the max of
    toksel_norm_max over all rollouts and over the kept ones, and the tau the teacher worker used (0 = off)."""
    sel, valid = tensors["toksel_position_mask"].float(), tensors["response_mask"].float()
    entropy = tensors["toksel_entropy"].float()
    metrics = {
        "rep/entropy_k": k,
        "rep/entropy_k_sel_entropy": float((entropy * sel).sum() / sel.sum().clamp(min=1)),
        "rep/entropy_k_all_entropy": float((entropy * valid).sum() / valid.sum().clamp(min=1)),
    }
    if "toksel_norm_max" in tensors.keys():
        norm_max, dropped = tensors["toksel_norm_max"].float(), tensors["toksel_dropped"].bool()
        kept = norm_max[~dropped]
        metrics["rep/entropy_k_dropped"] = float(dropped.sum())
        metrics["rep/entropy_k_norm_max_all"] = float(norm_max.max()) if norm_max.numel() else 0.0
        metrics["rep/entropy_k_norm_max_kept"] = float(kept.max()) if kept.numel() else 0.0
        metrics["rep/entropy_k_max_norm"] = float(tensors["toksel_norm_tau"].float().max()) if norm_max.numel() else 0.0
    return metrics
