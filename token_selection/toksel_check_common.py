"""Shared pieces of TokSel-OPRD's CPU checks (the entry point is token_selection/check.py): the sizes of the fake
batches, the fake models and rollouts, the upstream loaders, and the drivers of the patched teacher worker and actor."""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import math
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

L, D, K, PROMPT = 3, 4, 5, 2
LENGTHS = [9, 3, 12, 5]  # one row shorter than K, one equal to K
T = max(LENGTHS) + 2  # padded response width
# run_actor's per-layer rep loss d_l of every micro batch (one list entry per micro batch, like actor/rep_loss),
# recomputed from the states update_policy hands to the loss (rep_loss_spy). Upstream logs no per-layer loss.
LAYER_D = "check/layer_d/{:02d}"


def load_upstream() -> object:
    path = Path(os.environ["UPSTREAM"]) / "verl" / "verl" / "utils" / "rep_distillation.py"
    spec = importlib.util.spec_from_file_location("upstream_rep_distillation", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fake_batch() -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    response_mask = left_aligned(LENGTHS, T)
    torch.manual_seed(0)
    hidden = tuple(torch.randn(len(LENGTHS), PROMPT + T, D) for _ in range(L + 1))  # embeddings + L blocks
    return response_mask, hidden


def left_aligned(lengths: list[int], width: int) -> torch.Tensor:
    mask = torch.zeros(len(lengths), width)
    for b, n in enumerate(lengths):
        mask[b, :n] = 1
    return mask


def mask_rows(mask: torch.Tensor) -> list[list[int]]:
    return [row.nonzero(as_tuple=True)[0].tolist() for row in mask]


def expect_value_error(fn, what: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{what} was accepted")


def use_padding_functions_on_cpu() -> None:
    """verl.utils.attention_utils dispatches pad_input / unpad_input to flash-attn's bert_padding on CUDA (NPU has
    its own) and has no CPU branch. Those functions are plain torch, so this process routes the dispatcher to them:
    the packed-layout code paths below then run exactly the functions the jobs run on the GPU."""
    import verl.utils.attention_utils as attention_utils
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input

    attention_utils._get_attention_functions = lambda: (index_first_axis, pad_input, rearrange, unpad_input)


def ref_entropy_k(entropy: list[float], n: int, k: int) -> list[int]:
    """The definition in plain Python: 0..n-1 if n <= k, else the k highest of 0..n-2, ties to the lower index."""
    if k <= 0 or n <= 0:
        return []
    if n <= k:
        return list(range(n))
    return sorted(sorted(range(n - 1), key=lambda t: (-entropy[t], t))[:k])


def ref_entropy(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    z = logits.double() / temperature
    return -(z.softmax(dim=-1) * z.log_softmax(dim=-1)).sum(dim=-1)


def check_driver_metrics(metrics: dict, teacher: torch.Tensor, mask: torch.Tensor, entropy: torch.Tensor,
                         response_mask: torch.Tensor, tensors=None) -> None:
    counts = mask.sum(dim=1)
    assert metrics["rep/entropy_k"] == K and metrics["rep/compact_token_len"] == K, metrics
    assert abs(metrics["rep/valid_response_tokens_mean"] - counts.mean().item()) < 1e-6, metrics
    assert metrics["rep/valid_response_tokens_max"] == counts.max().item(), metrics
    sel = [entropy[b, i].item() for b, idx in enumerate(mask_rows(mask)) for i in idx]
    valid = [entropy[b, i].item() for b, n in enumerate(response_mask.long().sum(dim=1).tolist()) for i in range(n)]
    assert abs(metrics["rep/entropy_k_sel_entropy"] - sum(sel) / max(len(sel), 1)) < 1e-5, metrics
    assert abs(metrics["rep/entropy_k_all_entropy"] - sum(valid) / len(valid)) < 1e-5, metrics
    norms = [teacher[b, :, j].norm(dim=-1).mean().item() for b, idx in enumerate(mask_rows(mask)) for j in range(len(idx))]
    assert abs(metrics["rep/raw_teacher_repr_norm_mean"] - sum(norms) / max(len(norms), 1)) < 1e-4, metrics
    assert all(math.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))), metrics
    if tensors is not None:  # the guard's metrics
        norm_max, dropped = tensors["toksel_norm_max"], tensors["toksel_dropped"].bool()
        assert metrics["rep/entropy_k_dropped"] == dropped.sum().item(), metrics
        assert metrics["rep/entropy_k_norm_max_all"] == norm_max.max().item(), metrics
        assert metrics["rep/entropy_k_norm_max_kept"] == (norm_max[~dropped].max().item() if (~dropped).any() else 0)
        assert metrics["rep/entropy_k_max_norm"] == tensors["toksel_norm_tau"].max().item(), metrics


# --- the patched teacher worker and actor, with fake models ---------------------------------------------------

P_W, R_W = 3, 14  # prompt and response widths of the worker checks
PROMPT_LENS = [3, 2, 3, 1, 2, 3]
RESP_LENS = [14, 3, 9, 5, 6, 11]  # no padding, n < K, n = K, n = K + 1, n > K
MAX_TOKENS = P_W + R_W  # dynamic micro batches of at most one full sequence: 4 of them, re-ordered
VOCAB_IN, VOCAB_OUT = 40, 50
# The guard checks: token POISON has an outlier state in layer POISON_LAYER only (norm ~ POISON_SCALE); every other
# fake state has a norm below 10, far under GUARD_TAU.
POISON, POISON_LAYER, POISON_SCALE, GUARD_TAU = VOCAB_IN - 1, 2, 1000.0, 100.0


class FakeLM(torch.nn.Module):
    """Stands in for an HF causal LM. A token's logits and hidden states are fixed random functions of its
    (token id, position id), so the packed and the padded layouts give every token the same values. offset[l] is
    added to layer l (the student's offset from the teacher); bias is the one trainable parameter."""

    def __init__(self, offset: torch.Tensor | None = None) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(1234)
        self.layers = L
        self.tok_logits = 3 * torch.randn(VOCAB_IN, VOCAB_OUT, generator=g)
        self.pos_logits = 3 * torch.randn(64, VOCAB_OUT, generator=g)
        self.tok_h = torch.randn(L + 1, VOCAB_IN, D, generator=g)
        self.tok_h[POISON_LAYER, POISON] *= POISON_SCALE
        self.pos_h = torch.randn(L + 1, 64, D, generator=g)
        self.offset = torch.zeros(L + 1, D) if offset is None else offset
        self.bias = torch.nn.Parameter(torch.zeros(L + 1, D))

    def logits_at(self, ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.tok_logits[ids] + self.pos_logits[pos]

    def hidden_at(self, layer: int, ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.tok_h[layer][ids] + self.pos_h[layer][pos] + self.offset[layer] + self.bias[layer]

    def forward(self, input_ids, attention_mask=None, position_ids=None, output_hidden_states=False, **_):
        hidden = tuple(self.hidden_at(layer, input_ids, position_ids) for layer in range(self.layers + 1))
        return SimpleNamespace(logits=self.logits_at(input_ids, position_ids), hidden_states=hidden)


def fake_rollout(poison_response: tuple[int, ...] = (), poison_prompt: tuple[int, ...] = ()) -> dict[str, torch.Tensor]:
    """The fake batch; rows in poison_response get token POISON at response position 1, rows in poison_prompt as
    their last prompt token (which the guard must ignore)."""
    g = torch.Generator().manual_seed(7)
    attention = torch.zeros(len(RESP_LENS), P_W + R_W, dtype=torch.long)
    for b, (p, n) in enumerate(zip(PROMPT_LENS, RESP_LENS)):
        attention[b, P_W - p:P_W] = 1
        attention[b, P_W:P_W + n] = 1
    input_ids = torch.randint(1, POISON, attention.shape, generator=g) * attention  # pad id 0
    for b in poison_response:
        input_ids[b, P_W + 1] = POISON
    for b in poison_prompt:
        input_ids[b, P_W - 1] = POISON
    position_ids = (attention.cumsum(dim=-1) - 1).clamp(min=0)
    return {"input_ids": input_ids, "attention_mask": attention, "position_ids": position_ids,
            "responses": input_ids[:, P_W:], "response_mask": attention[:, P_W:]}


def reference_norm_max(model: FakeLM, rollout: dict, layers: str) -> torch.Tensor:
    """The guard's statistic from the definition: per rollout, the max over the distilled layers (hidden_states 1..L,
    or L alone for layers=last) and the valid response positions of the hidden state's L2 norm."""
    out = []
    for b, n in enumerate(RESP_LENS):
        ids, pos = rollout["input_ids"][b, P_W:P_W + n], rollout["position_ids"][b, P_W:P_W + n]
        out.append(max(model.hidden_at(layer, ids, pos).detach().norm(dim=-1).max()
                       for layer in (range(1, L + 1) if layers == "all" else [L])))
    return torch.stack(out)


def reference_selection(model: FakeLM, rollout: dict, temperature: float,
                        shift: int = 0) -> tuple[list[list[int]], torch.Tensor]:
    """Positions and entropies from the definition: the logits at sequence index P + t score response position t
    (shift=1: index P + t - 1, upstream's teacher_entropy slice [-R-1:-1], for the control)."""
    start = P_W - shift
    ids, pos = rollout["input_ids"][:, start:start + R_W], rollout["position_ids"][:, start:start + R_W]
    entropy = ref_entropy(model.logits_at(ids, pos), temperature) * rollout["response_mask"]
    return [ref_entropy_k(entropy[b].tolist(), n, K) for b, n in enumerate(RESP_LENS)], entropy


def load_upstream_workers() -> types.ModuleType:
    """Pristine fsdp_workers.py plus prepare_oprd_src's one sed (the shape check of unequal dynamic micro batches)."""
    path = Path(os.environ["UPSTREAM"]) / "verl" / "verl" / "workers" / "fsdp_workers.py"
    code, old = path.read_text(), "if len(set(repr_shapes)) > 1:"
    assert code.count(old) == 1 and "toksel" not in code, "UPSTREAM must be unmodified OPRD"
    module = types.ModuleType("upstream_fsdp_workers")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(code.replace(old, "if len({s[1:] for s in repr_shapes}) > 1:"), str(path), "exec"), module.__dict__)
    return module


def cpu_logprobs(logits: torch.Tensor, labels: torch.Tensor, inplace_backward: bool = True) -> torch.Tensor:
    return torch.log_softmax(logits.float(), dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)


@contextlib.contextmanager
def cpu_log_probs():
    """The log probs go through flash-attn's Triton kernel when it is installed; use torch here. The teacher worker
    reads verl_F.logprobs_from_logits, dp_actor its own imported name, so both are swapped."""
    import verl.utils.torch_functional as verl_F

    modules = [verl_F] + [m for m in [sys.modules.get("verl.workers.actor.dp_actor")] if m is not None]
    saved = [module.logprobs_from_logits for module in modules]
    for module in modules:
        module.logprobs_from_logits = cpu_logprobs
    try:
        yield
    finally:
        for module, fn in zip(modules, saved):
            module.logprobs_from_logits = fn


@contextlib.contextmanager
def no_cache_release(workers: types.ModuleType):
    """jobs/patches/memory_patch.py ends compute_rm_score with aggressive_empty_cache, which reads the device's memory
    statistics (torch.cpu has none); on the CPU there is no cache to release, so the call is skipped."""
    saved = getattr(workers, "aggressive_empty_cache", None)
    if saved is not None:
        workers.aggressive_empty_cache = lambda *args, **kwargs: None
    try:
        yield
    finally:
        if saved is not None:
            workers.aggressive_empty_cache = saved


def set_attrs(obj: object, **attrs) -> None:
    for name, value in attrs.items():
        if isinstance(getattr(type(obj), name, None), property):
            setattr(obj, "_" + name, value)  # e.g. Worker.rank / world_size read _rank / _world_size
        else:
            setattr(obj, name, value)


ABSENT = object()  # run_teacher: leave reward_model.toksel_entropy_k_max_norm / toksel_gap_metric out of the config
FROM_ENV = object()  # run_teacher's toksel_seed: what the driver sends, this process's TOKSEL_SEED


def run_teacher(workers: types.ModuleType, rollout: dict, *, positions: str, layers: str, remove_padding: bool,
                dynamic: bool, temperature: float = 1.0, max_norm: object = ABSENT, gap_metric: object = ABSENT,
                micro_batch_size: int = 2, toksel_seed: object = FROM_ENV, toksel_proj: object = FROM_ENV):
    """The patched (or upstream) RewardModelWorker.compute_rm_score on a fake teacher, rollout's tensors as the
    batch; micro_batch_size is reward_model.micro_batch_size_per_gpu (RM_MICRO_BATCH) when not dynamic."""
    from verl.utils.toksel_positions import env_seed
    from omegaconf import OmegaConf
    from verl import DataProto

    config = {"use_dynamic_bsz": dynamic, "forward_max_token_len_per_gpu": MAX_TOKENS,
              "micro_batch_size_per_gpu": micro_batch_size}
    if max_norm is not ABSENT:
        config["toksel_entropy_k_max_norm"] = max_norm  # as the launcher sets it (None = null)
    if gap_metric is not ABSENT:
        config["toksel_gap_metric"] = gap_metric
    worker = object.__new__(workers.RewardModelWorker)
    set_attrs(worker, use_remove_padding=remove_padding, use_ulysses_sp=False, ulysses_sequence_parallel_size=1,
              use_fused_kernels=False, reward_module=FakeLM(), ulysses_sharding_manager=contextlib.nullcontext(),
              _do_switch_chat_template=False, world_size=1, rank=0, config=OmegaConf.create(config))
    meta = {"use_rep_distillation": True, "rep_distillation_positions": positions, "rep_distillation_layers": layers,
            "rep_distillation_last_k": K, "rep_distillation_first_k": K - 1, "compute_teacher_entropy": False,
            "log_prob_top_k": 0, "teacher_temperature": temperature, "global_steps": 1}
    if toksel_seed is not ABSENT:
        meta["toksel_seed"] = env_seed() if toksel_seed is FROM_ENV else toksel_seed
    if toksel_proj is not ABSENT:
        from verl.utils.toksel_projection import env_projection, projection_meta

        meta["toksel_proj"] = projection_meta(env_projection()) if toksel_proj is FROM_ENV else toksel_proj
    data = DataProto.from_dict(tensors={k: v.clone() for k, v in rollout.items()}, meta_info=meta)
    with cpu_log_probs(), no_cache_release(workers):
        return inspect.unwrap(workers.RewardModelWorker.compute_rm_score)(worker, data)


def raw_update_policy():
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    fn = DataParallelPPOActor.update_policy
    if hasattr(fn, "__wrapped__"):
        return inspect.unwrap(fn)
    for cell in fn.__closure__ or ():  # GPUMemoryLogger wraps it without functools.wraps
        if inspect.isfunction(cell.cell_contents) and cell.cell_contents.__name__ == "update_policy":
            return cell.cell_contents
    raise AssertionError("cannot find the undecorated update_policy")


def plain_layer_mse(student: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor | None) -> list[float]:
    """d_l from the definition, in float64: per layer of (B, L, T, D) states, the token-mean over the mask of
    mean_dim (s - t)^2 (0 for an empty mask)."""
    per_token = (student.detach().double() - teacher.detach().double()).pow(2).mean(dim=-1)  # (B, L, T)
    weight = (torch.ones_like(per_token[:, 0]) if mask is None else mask.double()).unsqueeze(1)  # (B, 1, T)
    return ((per_token * weight).sum(dim=(0, 2)) / weight.sum().clamp_min(1.0)).tolist()


@contextlib.contextmanager
def rep_loss_spy(records: list):
    """Wraps dp_actor's multi_layer_normalized_mse_loss, the rep loss's one call site in update_policy. Each call
    appends (plain_layer_mse of the states and mask it got, the loss it returned); the loss itself is unchanged."""
    from verl.workers.actor import dp_actor

    real = dp_actor.multi_layer_normalized_mse_loss

    def spy(student_repr, teacher_repr, position_mask=None, loss_agg_mode="token-mean", num_layers=None):
        loss = real(student_repr, teacher_repr, position_mask=position_mask, loss_agg_mode=loss_agg_mode,
                    num_layers=num_layers)
        assert loss_agg_mode == "token-mean" and num_layers == L, (loss_agg_mode, num_layers)
        assert student_repr.dim() == 4 and student_repr.shape == teacher_repr.shape, (student_repr.shape,
                                                                                      teacher_repr.shape)
        records.append((plain_layer_mse(student_repr, teacher_repr, position_mask), loss.item()))
        return loss

    dp_actor.multi_layer_normalized_mse_loss = spy
    try:
        yield
    finally:
        dp_actor.multi_layer_normalized_mse_loss = real


def run_actor(batch, offset: torch.Tensor, *, positions: str, remove_padding: bool, dynamic: bool) -> dict:
    """The patched update_policy with a fake student (the teacher's states plus offset). Returns its metrics plus
    LAYER_D; every micro batch's rep loss must be the mean over the layers of their plain MSE d_l."""
    from omegaconf import OmegaConf
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    student = FakeLM(offset)
    actor = object.__new__(DataParallelPPOActor)
    set_attrs(actor, actor_module=student, actor_optimizer=torch.optim.SGD(student.parameters(), lr=0.0),
              use_remove_padding=remove_padding, use_fused_kernels=False, ulysses_sequence_parallel_size=1,
              use_ulysses_sp=False, device_name="cpu", rep_projector=None, _rep_projector_in_optimizer=False,
              low_rank_projector=None, _low_rank_projector_in_optimizer=False, residual_low_rank_projector=None,
              _residual_low_rank_projector_in_optimizer=False,
              config=OmegaConf.create({
                  "use_rep_distillation": True, "rep_distillation_only": True, "rep_distillation_coef": 1.0,
                  "rep_distillation_positions": positions, "rep_distillation_layers": "all",
                  "rep_distillation_last_k": K, "rep_distillation_first_k": K - 1, "rep_projector_mode": "full",
                  "use_att_distillation": False, "use_kl_loss": False, "entropy_coeff": 0.0,
                  "loss_agg_mode": "token-mean", "ppo_epochs": 1,
                  "ppo_mini_batch_size": len(RESP_LENS), "ppo_micro_batch_size_per_gpu": 2,
                  "use_dynamic_bsz": dynamic, "ppo_max_token_len_per_gpu": MAX_TOKENS, "grad_clip": 1.0,
                  "ulysses_sequence_parallel_size": 1}))
    records = []
    with rep_loss_spy(records):
        metrics = raw_update_policy()(actor, batch)
    assert len(records) == len(metrics["actor/rep_loss"]), ("rep loss calls != micro batches", len(records),
                                                            metrics["actor/rep_loss"])
    for d, loss in records:
        assert math.isclose(loss, sum(d) / len(d), rel_tol=1e-6, abs_tol=1e-6), ("loss != mean_l d_l", loss, d)
    return {**metrics, **{LAYER_D.format(layer + 1): [d[layer] for d, _ in records] for layer in range(L)}}
