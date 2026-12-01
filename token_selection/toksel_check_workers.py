"""Checks of the patched teacher worker and the teacher -> batch -> actor data path for random_k, stride_k and
entropy_k (the entry point is token_selection/check.py, TOKSEL_FULL_CHECK=1): fake models, CPU, minutes."""

from __future__ import annotations

import math
import types

import torch
from verl.trainer.ppo.metric_utils import compute_rep_distillation_metrics
from verl.utils import toksel_positions as tp

from toksel_check_common import (
    D,
    GUARD_TAU,
    K,
    L,
    LAYER_D,
    MAX_TOKENS,
    P_W,
    POISON_SCALE,
    PROMPT_LENS,
    R_W,
    RESP_LENS,
    VOCAB_OUT,
    FakeLM,
    check_driver_metrics,
    fake_rollout,
    reference_norm_max,
    reference_selection,
    run_actor,
    run_teacher,
)

def check_teacher_worker(workers: types.ModuleType, upstream_workers: types.ModuleType) -> None:
    from tensordict import TensorDict
    from verl.utils.seqlen_balancing import rearrange_micro_batches

    rollout = fake_rollout()
    _, parts = rearrange_micro_batches(TensorDict(rollout, batch_size=[len(RESP_LENS)]), max_token_len=MAX_TOKENS)
    order = [i for part in parts for i in part]
    assert len(parts) > 1 and order != sorted(order), "dynamic micro batches must re-order the samples"
    teacher = FakeLM()
    x = 4 * torch.randn(9, VOCAB_OUT)
    upstream_entropy = workers.RewardModelWorker._compute_entropy_safe(None, x, chunk_size=4)
    assert torch.allclose(tp.chunked_entropy(x, chunk_size=4), upstream_entropy, atol=1e-5), "not upstream's entropy"
    runs = 0
    for temperature in (1.0, 2.0):
        selected, entropy = reference_selection(teacher, rollout, temperature)
        shifted = reference_selection(teacher, rollout, temperature, shift=1)[0]
        assert shifted != selected, "the fake rollout does not tell [:, -R:] from [:, -R-1:-1]"
        want_mask = torch.zeros(len(RESP_LENS), R_W)
        for b, idx in enumerate(selected):
            want_mask[b, idx] = 1
        for remove_padding in (True, False):
            for dynamic in (False, True):
                for layers in ("all", "last"):
                    out = run_teacher(workers, rollout, positions="entropy_k", layers=layers,
                                      remove_padding=remove_padding, dynamic=dynamic, temperature=temperature)
                    where = f"remove_padding={remove_padding} dynamic={dynamic} layers={layers} T={temperature}"
                    assert torch.equal(out.batch["toksel_position_mask"], want_mask), where
                    assert torch.allclose(out.batch["toksel_entropy"], entropy.float(), atol=1e-5), where
                    # No reward_model.toksel_entropy_k_max_norm in the config: the default tau, nothing dropped.
                    assert torch.allclose(out.batch["toksel_norm_max"], reference_norm_max(teacher, rollout, layers),
                                          atol=1e-5), where
                    assert not out.batch["toksel_dropped"].any(), where
                    assert torch.equal(out.batch["toksel_norm_tau"],
                                       torch.full((len(RESP_LENS),), tp.ENTROPY_K_MAX_NORM)), where
                    repr_ = out.batch["teacher_last_hidden_repr"]
                    assert repr_.shape == ((len(RESP_LENS), L, K, D) if layers == "all" else (len(RESP_LENS), K, D))
                    for b, idx in enumerate(selected):
                        ids = rollout["input_ids"][b, P_W + torch.tensor(idx, dtype=torch.long)]
                        pos = rollout["position_ids"][b, P_W + torch.tensor(idx, dtype=torch.long)]
                        for j, layer in enumerate(range(1, L + 1) if layers == "all" else [L]):
                            got = repr_[b, j] if layers == "all" else repr_[b]
                            assert torch.equal(got[:len(idx)], teacher.hidden_at(layer, ids, pos).detach()), where
                            assert not got[len(idx):].any(), where
                    runs += 1
    guard_runs = check_teacher_worker_guard(workers, teacher)
    # The other modes: the patched worker returns exactly what upstream's does, and nothing more, also for a rollout
    # with an outlier state.
    poisoned = fake_rollout(poison_response=(1, 4), poison_prompt=(2,))
    for batch_rollout in (rollout, poisoned):
        for positions in ("last_k", "first_k", "all", "last"):
            for remove_padding in (True, False):
                for dynamic in (False, True):
                    for layers in ("all", "last"):
                        kw = dict(positions=positions, layers=layers, remove_padding=remove_padding, dynamic=dynamic)
                        mine = run_teacher(workers, batch_rollout, **kw, max_norm=GUARD_TAU)
                        theirs = run_teacher(upstream_workers, batch_rollout, **kw)
                        assert sorted(mine.batch.keys()) == sorted(theirs.batch.keys()), (kw, mine.batch.keys())
                        for key in theirs.batch.keys():
                            assert torch.equal(mine.batch[key], theirs.batch[key]), (kw, key)
    print(f"teacher worker check: compute_rm_score with a fake teacher ({runs} entropy_k runs: padded/packed, plain/"
          "dynamic micro batches, one layer/all, temperature 1/2) ships the reference mask, the entropies and the "
          f"states there; the outlier guard ({guard_runs} runs) drops exactly the rollouts over tau; last_k, "
          "first_k, all, last identical to upstream's worker, with and without outliers")


def check_teacher_worker_guard(workers: types.ModuleType, teacher: FakeLM) -> int:
    """Rows 1 and 4 have an outlier state in layer POISON_LAYER at a response position, row 2 in its prompt."""
    rollout = fake_rollout(poison_response=(1, 4), poison_prompt=(2,))
    selected = reference_selection(teacher, rollout, 1.0)[0]
    runs = 0
    for remove_padding in (True, False):
        for dynamic in (False, True):
            for layers in ("all", "last"):
                where = f"guard remove_padding={remove_padding} dynamic={dynamic} layers={layers}"
                kw = dict(positions="entropy_k", layers=layers, remove_padding=remove_padding, dynamic=dynamic)
                norm_max = reference_norm_max(teacher, rollout, layers)
                # The poison counts only in the distilled layers and only at response positions.
                want_dropped = {1, 4} if layers == "all" else set()
                assert {b for b in range(len(RESP_LENS)) if norm_max[b] > GUARD_TAU} == want_dropped, (where, norm_max)
                for max_norm in (GUARD_TAU, "100", 0.0, 0):
                    out = run_teacher(workers, rollout, **kw, max_norm=max_norm)
                    dropped = want_dropped if float(max_norm) > 0 else set()
                    want_mask = torch.zeros(len(RESP_LENS), R_W)
                    for b, idx in enumerate(selected):
                        if b not in dropped:
                            want_mask[b, idx] = 1
                    assert torch.equal(out.batch["toksel_position_mask"], want_mask), (where, max_norm)
                    assert out.batch["toksel_dropped"].tolist() == [float(b in dropped) for b in range(len(RESP_LENS))]
                    assert torch.allclose(out.batch["toksel_norm_max"], norm_max, atol=1e-3), (where, max_norm)
                    assert torch.equal(out.batch["toksel_norm_tau"], torch.full((len(RESP_LENS),), float(max_norm)))
                    repr_ = out.batch["teacher_last_hidden_repr"]
                    for b in dropped:
                        assert not repr_[b].any(), (where, "a dropped rollout ships no states")
                    runs += 1
                if layers == "all":
                    # Threshold edge, on the worker's own (float32) statistic: norm_max == tau is kept, and the next
                    # float32 below it as tau drops the rollout.
                    edge32 = run_teacher(workers, rollout, **kw, max_norm=0.0).batch["toksel_norm_max"][4]
                    edge = float(edge32)
                    lower = float(torch.nextafter(edge32, torch.zeros_like(edge32)))
                    at = run_teacher(workers, rollout, **kw, max_norm=edge).batch["toksel_dropped"]
                    below = run_teacher(workers, rollout, **kw, max_norm=lower).batch["toksel_dropped"]
                    assert at[4] == 0 and below[4] == 1, (where, edge, at, below)
                    runs += 2
    for bad in (-1.0, float("inf"), "nan"):
        try:
            run_teacher(workers, rollout, positions="entropy_k", layers="all", remove_padding=True, dynamic=False,
                        max_norm=bad)
        except ValueError:
            continue
        raise AssertionError(f"toksel_entropy_k_max_norm={bad!r} accepted")
    null = run_teacher(workers, rollout, positions="entropy_k", layers="all", remove_padding=True, dynamic=False,
                       max_norm=None)  # the launcher's null: the default tau
    assert torch.equal(null.batch["toksel_norm_tau"], torch.full((len(RESP_LENS),), tp.ENTROPY_K_MAX_NORM))
    return runs


def check_data_path(workers: types.ModuleType) -> None:
    """compute_rm_score -> batch.union -> update_policy and the driver metrics. The student's states are the
    teacher's plus offset[l] at every token, so where both sides use the same tokens each micro batch's per-layer
    loss d_l is exactly mean(offset[l]^2); any misaligned row moves it."""
    from verl import DataProto

    rollout = fake_rollout()
    offset = torch.randn(L + 1, D, generator=torch.Generator().manual_seed(5))
    want = (offset[1:] ** 2).mean(dim=-1)  # d_l for layers 1..L
    runs = 0
    for positions in ("entropy_k", "last_k", "random_k", "stride_k"):
        for remove_padding in (True, False):
            for dynamic in (False, True):
                teacher_out = run_teacher(workers, rollout, positions=positions, layers="all",
                                          remove_padding=remove_padding, dynamic=dynamic)
                meta = {"temperature": 1.0, "rep_distillation_positions": positions,
                        "rep_distillation_layers": "all", "rep_distillation_last_k": K,
                        "rep_distillation_first_k": K - 1, "toksel_seed": tp.env_seed()}
                batch = DataProto.from_dict(tensors={k: v.clone() for k, v in rollout.items()}, meta_info=meta)
                batch = batch.union(teacher_out)
                metrics = run_actor(batch, offset, positions=positions, remove_padding=remove_padding,
                                    dynamic=dynamic)
                where = f"{positions} remove_padding={remove_padding} dynamic={dynamic}"
                micro = len(metrics["actor/rep_loss"])
                assert micro == (math.ceil(sum(PROMPT_LENS + RESP_LENS) / MAX_TOKENS) if dynamic else 3), (where, micro)
                for layer in range(L):
                    d = metrics[LAYER_D.format(layer + 1)]
                    assert all(abs(v - want[layer].item()) < 1e-5 for v in d), (where, layer, d, want)
                assert abs(sum(metrics["actor/rep_loss"]) - want.mean().item()) < 1e-5, (where, metrics)
                if positions == "entropy_k":
                    check_driver_metrics(compute_rep_distillation_metrics(batch),
                                         batch.batch["teacher_last_hidden_repr"], batch.batch["toksel_position_mask"],
                                         batch.batch["toksel_entropy"], batch.batch["response_mask"])
                    # A wrong mask (one selected position moved, in every row with a free candidate) must change
                    # the loss.
                    wrong = batch.batch["toksel_position_mask"].clone()
                    for b, n in enumerate(RESP_LENS):
                        if n > K + 1:
                            free = [t for t in range(n - 1) if wrong[b, t] == 0]
                            first = wrong[b].nonzero(as_tuple=True)[0][0]
                            wrong[b, first], wrong[b, free[0]] = 0.0, 1.0
                    batch.batch["toksel_position_mask"] = wrong
                    bad = run_actor(batch, offset, positions=positions, remove_padding=remove_padding,
                                    dynamic=dynamic)
                    assert any(abs(v - want[0].item()) > 1e-3 for v in bad[LAYER_D.format(1)]), (where, "wrong mask")
                runs += 1
    print(f"data path check: teacher worker -> batch.union -> update_policy ({runs} runs: entropy_k, last_k, random_k, stride_k;"
          " padded/packed; plain/dynamic micro batches) gives the exact rep loss in every micro batch, a wrong "
          "entropy_k mask does not, driver metrics on the merged batch OK")


def check_data_path_guard(workers: types.ModuleType) -> None:
    """The guard through the whole path: one micro batch whose rollouts are all dropped and one partly dropped give
    a finite loss, zero for the dropped rows, the exact d_l for the kept ones; the driver metrics count the drops."""
    from tensordict import TensorDict
    from verl import DataProto
    from verl.utils.seqlen_balancing import rearrange_micro_batches

    offset = torch.randn(L + 1, D, generator=torch.Generator().manual_seed(5))
    want = (offset[1:] ** 2).mean(dim=-1)
    clean = fake_rollout()
    _, parts = rearrange_micro_batches(TensorDict(clean, batch_size=[len(RESP_LENS)]), max_token_len=MAX_TOKENS)
    runs = 0
    for remove_padding in (True, False):
        for dynamic in (False, True):
            # The actor's micro batches: the same partition as rearrange_micro_batches here (dynamic) or pairs.
            micro = [list(p) for p in parts] if dynamic else [[0, 1], [2, 3], [4, 5]]
            all_dropped = micro[0]
            partly = next((m for m in micro[1:] if len(m) > 1), [])  # one row of another micro batch, if any
            dropped = sorted(all_dropped + partly[:1])
            rollout = fake_rollout(poison_response=tuple(dropped))
            teacher_out = run_teacher(workers, rollout, positions="entropy_k", layers="all",
                                      remove_padding=remove_padding, dynamic=dynamic, max_norm=GUARD_TAU)
            assert teacher_out.batch["toksel_dropped"].nonzero().flatten().tolist() == dropped
            meta = {"temperature": 1.0, "rep_distillation_positions": "entropy_k", "rep_distillation_layers": "all",
                    "rep_distillation_last_k": K, "rep_distillation_first_k": K - 1}
            batch = DataProto.from_dict(tensors={k: v.clone() for k, v in rollout.items()}, meta_info=meta)
            batch = batch.union(teacher_out)
            metrics = run_actor(batch, offset, positions="entropy_k", remove_padding=remove_padding, dynamic=dynamic)
            where = f"guard data path remove_padding={remove_padding} dynamic={dynamic}"
            assert len(metrics["actor/rep_loss"]) == len(micro), (where, metrics["actor/rep_loss"])
            assert all(math.isfinite(v) for key, values in metrics.items() for v in values
                       if isinstance(v, (int, float))), (where, metrics)
            assert metrics["actor/rep_loss"][0] == 0.0, (where, "an all-dropped micro batch contributes nothing")
            for layer in range(L):
                d = metrics[LAYER_D.format(layer + 1)]
                assert d[0] == 0.0 and all(abs(v - want[layer].item()) < 1e-5 for v in d[1:]), (where, layer, d)
            driver = compute_rep_distillation_metrics(batch)
            check_driver_metrics(driver, batch.batch["teacher_last_hidden_repr"], batch.batch["toksel_position_mask"],
                                 batch.batch["toksel_entropy"], batch.batch["response_mask"], batch.batch)
            assert driver["rep/entropy_k_dropped"] == len(dropped) and driver["rep/entropy_k_max_norm"] == GUARD_TAU
            assert driver["rep/entropy_k_norm_max_all"] > POISON_SCALE / 2 > GUARD_TAU > driver["rep/entropy_k_norm_max_kept"]
            runs += 1
    print(f"guard data path check ({runs} runs: padded/packed, plain/dynamic micro batches): an all-dropped and a "
          "partly dropped micro batch give a finite loss, zero for dropped rows, exact for kept ones; driver metrics OK")
