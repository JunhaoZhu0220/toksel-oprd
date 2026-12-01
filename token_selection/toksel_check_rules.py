"""Unit checks of TokSel-OPRD's position rules (the entry point is token_selection/check.py): random_k, stride_k,
entropy_k with its guard, and the other modes against pristine upstream. CPU, a few seconds."""

from __future__ import annotations

import math
import random
from types import SimpleNamespace

import torch
from verl.trainer.ppo.metric_utils import compute_rep_distillation_metrics
from verl.utils import rep_distillation as rd
from verl.utils import toksel_positions as tp
from verl.utils.toksel_positions import random_indices, stride_indices

from toksel_check_common import (
    D,
    K,
    L,
    LENGTHS,
    PROMPT,
    T,
    check_driver_metrics,
    expect_value_error,
    left_aligned,
    load_upstream,
    mask_rows,
    ref_entropy,
    ref_entropy_k,
)

def check_draw() -> None:
    for n in (0, 1, K - 1, K, K + 1, 50, 4_000):
        idx = random_indices(n, K)
        assert len(idx) == min(n, K) and len(set(idx)) == len(idx) and list(idx) == sorted(idx), (n, idx)
        assert all(0 <= i < n for i in idx), (n, idx)
        assert random_indices.__wrapped__(n, K) == idx, "draw is not deterministic"
    assert random_indices(4_000, K) != random_indices(4_001, K), "different lengths should draw differently"
    rel = [i / n for n in range(2_000, 10_000, 7) for i in random_indices(n, 64)]
    mean, tail = sum(rel) / len(rel), sum(r >= 0.75 for r in rel) / len(rel)
    assert abs(mean - 0.5) < 0.01 and abs(tail - 0.25) < 0.01, (mean, tail)
    print(f"random_k draw check: counts, range, determinism OK; mean relative position {mean:.3f}, "
          f"share in the last quarter {tail:.3f}")


def check_stride() -> None:
    assert stride_indices(10, 4) == (1, 3, 6, 8) and stride_indices(4_000, 4) == (500, 1_500, 2_500, 3_500)
    for n in (0, 1, K - 1, K, K + 1, 50, 4_000, 4_001):
        for k in (1, K, 64, 512):
            idx = stride_indices(n, k)
            assert len(idx) == min(n, k) and list(idx) == sorted(set(idx)), (n, k, idx)
            assert all(0 <= i < n for i in idx), (n, k, idx)
            if n >= 2 * k:  # one position in each of the k equal segments [i n / k, (i + 1) n / k)
                assert all(i * n <= t * k < (i + 1) * n for i, t in enumerate(idx)), (n, k, idx)
    assert stride_indices(6, 5) == (0, 1, 3, 4, 5)  # k < n < 2k: distinct and increasing, not one per segment
    print("stride_k check: counts, range, one position per equal segment OK")


def check_teacher_actor_match(response_mask: torch.Tensor, hidden: tuple[torch.Tensor, ...],
                              rule: str = "random_k") -> None:
    """random_k or stride_k: a fixed function of (valid length, K), the same on both sides."""
    indices = random_indices if rule == "random_k" else stride_indices
    mask = rd.build_rep_distillation_position_mask(response_mask, rule, last_k=K)
    for b, n in enumerate(LENGTHS):
        want = torch.zeros(T)
        want[list(indices(n, K))] = 1
        assert torch.equal(mask[b], want), (b, mask[b], want)

    teacher = rd.extract_teacher_response_hidden_repr(hidden, response_mask, rule, "all", last_k=K)
    teacher_rmpad_path = rd.hidden_states_tuple_to_response_repr(hidden, response_mask, rule, "all", last_k=K)
    full = rd.hidden_states_tuple_to_response_repr(hidden, response_mask, rule, "all", last_k=K, compact=False)
    student, _ = rd.compact_response_repr_by_positions(full, response_mask, rule, last_k=K)
    compact_mask = rd.build_compact_rep_distillation_position_mask(response_mask, rule, last_k=K)
    assert teacher.shape == (len(LENGTHS), L, K, D), teacher.shape
    assert torch.equal(teacher, teacher_rmpad_path) and torch.equal(teacher, student)
    for b, n in enumerate(LENGTHS):
        idx = list(indices(n, K))
        for layer in range(L):
            assert torch.equal(teacher[b, layer, :len(idx)], hidden[layer + 1][b, PROMPT + torch.tensor(idx)])
            assert not teacher[b, layer, len(idx):].any(), "padding slots must be zero"
        assert compact_mask[b].tolist() == [1.0] * len(idx) + [0.0] * (K - len(idx)), compact_mask[b]

    # The rep loss on the compact tensors is the token-mean of the per-token MSE over the drawn positions.
    other = tuple(h + 0.1 * torch.randn_like(h) for h in hidden)
    s = rd.hidden_states_tuple_to_response_repr(other, response_mask, rule, "all", last_k=K)
    loss = rd.multi_layer_normalized_mse_loss(s, teacher, position_mask=compact_mask, num_layers=L)
    per_layer = []
    for layer in range(L):
        terms = [((other[layer + 1][b, PROMPT + i] - hidden[layer + 1][b, PROMPT + i]) ** 2).mean()
                 for b, n in enumerate(LENGTHS) for i in indices(n, K)]
        per_layer.append(torch.stack(terms).mean())
    want = torch.stack(per_layer).mean()
    assert torch.allclose(loss, want, atol=1e-6), (loss, want)

    batch = SimpleNamespace(
        batch={"teacher_last_hidden_repr": teacher, "response_mask": response_mask},
        meta_info={"rep_distillation_positions": rule, "rep_distillation_layers": "all",
                   "rep_distillation_last_k": K},
    )
    metrics = compute_rep_distillation_metrics(batch)
    assert metrics[f"rep/{rule}"] == K and metrics["rep/compact_token_len"] == K, metrics
    want_tokens = sum(min(n, K) for n in LENGTHS) / len(LENGTHS)
    assert abs(metrics["rep/valid_response_tokens_mean"] - want_tokens) < 1e-6, metrics
    print(f"{rule} teacher/actor check: same positions and states on both sides, compact mask, loss and driver "
          "metrics OK")


def check_entropy_selection() -> None:
    k, width = 3, 8
    big = 50.0  # padding entropies, larger than any valid one: must never be picked
    cases = [  # (entropies of positions 0..7, n, expected positions)
        ([0.1, 0.9, 0.3, 0.8, 0.2, 0.95, big, big], 6, [1, 2, 3]),  # last valid (0.95) left out
        ([0.5, 0.5, 0.2, 0.5, 0.5, 0.1, 0.9, big], 7, [0, 1, 3]),  # four-way tie at 0.5: lowest indices
        ([0.2, 0.1, 0.3, big, big, big, big, big], 3, [0, 1, 2]),  # n < K: all, the last one included
        ([0.2, 0.1, 0.3, 0.0, big, big, big, big], 3, [0, 1, 2]),  # n = K: all
        ([0.0, 0.0, 0.0, 9.0, big, big, big, big], 4, [0, 1, 2]),  # n = K + 1: all but the (highest) last one
        ([big] * width, 0, []),  # empty response
        ([3.0, 1.0, 2.0, 0.0, 4.0, 1.0, 2.0, 9.0], 8, [0, 2, 4]),  # no padding; tie 2.0 at 2 and 6 -> 2
        ([1.0] * width, 8, [0, 1, 2]),  # all equal
    ]
    entropy = torch.tensor([c[0] for c in cases])
    response_mask = left_aligned([c[1] for c in cases], width)
    mask = tp.entropy_position_mask(entropy, response_mask, k)
    assert mask.dtype == torch.float32 and mask.shape == (len(cases), width)
    for row, (values, n, want) in zip(mask_rows(mask), cases):
        assert row == want == ref_entropy_k(values, n, k), (values, n, row, want)
    assert not mask.sum(dim=1).gt(k).any() and torch.equal(mask * response_mask, mask)
    assert not tp.entropy_position_mask(entropy, response_mask, 0).any(), "K = 0 selects nothing"
    assert torch.equal(tp.entropy_position_mask(entropy, response_mask, width + 3), response_mask), "K >= T: all valid"
    # Integer masks (verl's response_mask is int64) give the same float mask.
    assert torch.equal(tp.entropy_position_mask(entropy, response_mask.long(), k), mask)

    # NaN: refused at a candidate, ignored in padding and at the last valid position.
    bad = entropy.clone()
    bad[0, 2] = float("nan")
    expect_value_error(lambda: tp.entropy_position_mask(bad, response_mask, k), "a NaN candidate entropy")
    ok = entropy.clone()
    ok[0, 7], ok[0, 5] = float("nan"), float("nan")
    assert torch.equal(tp.entropy_position_mask(ok, response_mask, k), mask)
    holes = response_mask.clone()
    holes[0, 2] = 0
    expect_value_error(lambda: tp.entropy_position_mask(entropy, holes, k), "a response mask with a hole")
    expect_value_error(lambda: tp.entropy_position_mask(entropy[:, :5], response_mask, k), "mismatched shapes")

    # Random rows with many ties (entropies on a 0.1 grid) against the plain-Python definition.
    rng = random.Random(0)
    for k in (1, 5, 17):
        rows = [(rng.randint(0, 40), [round(rng.random(), 1) for _ in range(40)]) for _ in range(300)]
        entropy = torch.tensor([values for _, values in rows])
        response_mask = left_aligned([n for n, _ in rows], 40)
        got = mask_rows(tp.entropy_position_mask(entropy, response_mask, k))
        assert got == [ref_entropy_k(values, n, k) for n, values in rows], k
    print("entropy_k selection check: top K, last position left out, n <= K, ties, padding, NaN and mask refusals, "
          "900 random rows OK")


def check_chunked_entropy() -> None:
    torch.manual_seed(1)
    x = 4 * torch.randn(37, 50)
    for chunk in (1, 7, 37, 1024):
        assert torch.allclose(tp.chunked_entropy(x, chunk_size=chunk), ref_entropy(x).float(), atol=1e-5), chunk
    assert torch.allclose(tp.chunked_entropy(x, temperature=2.0, chunk_size=5), ref_entropy(x, 2.0).float(),
                          atol=1e-5)
    assert abs(tp.chunked_entropy(torch.zeros(1, 50)).item() - math.log(50)) < 1e-5, "uniform: log V"
    y = 4 * torch.randn(3, 11, 50)
    before = y.clone()
    view = y[:, -6:, :]  # non-contiguous, as rm_output_logits[:, -R:, :]
    got = tp.chunked_entropy(view, chunk_size=4)
    got_t = tp.chunked_entropy(view, temperature=2.0, chunk_size=4)
    assert got.shape == (3, 6) and got.dtype == torch.float32
    assert torch.allclose(got, ref_entropy(view).float(), atol=1e-5)
    assert torch.allclose(got_t, ref_entropy(view, 2.0).float(), atol=1e-5)
    assert torch.equal(y, before), "chunked_entropy must not modify the logits"
    yb = y.bfloat16()
    got_bf16 = tp.chunked_entropy(yb[:, -6:], temperature=0.7, chunk_size=4)
    assert got_bf16.dtype == torch.float32
    assert torch.allclose(got_bf16, ref_entropy(yb[:, -6:].float(), 0.7).float(), atol=1e-5), "bf16 in, float32 math"
    plain = tp.chunked_entropy(yb)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        under = tp.chunked_entropy(yb)
    assert torch.equal(plain, under), "the teacher's autocast must not change the entropy"
    expect_value_error(lambda: tp.chunked_entropy(x, temperature=0.0), "temperature 0")
    print("chunked_entropy check: float32 entropy with chunks, views, bf16, temperature and autocast OK")


def check_entropy_alignment() -> None:
    torch.manual_seed(2)
    prompt_lens, seqlen = [2, 1, 2, 0], PROMPT + T
    response_mask = left_aligned(LENGTHS, T)
    full = torch.rand(len(LENGTHS), seqlen)  # the teacher's next-token entropy at every sequence index
    mask, entropy = tp.entropy_k_select(full, response_mask, K)
    for b, n in enumerate(LENGTHS):
        assert mask_rows(mask)[b] == ref_entropy_k(full[b, PROMPT:].tolist(), n, K), b
        assert torch.equal(entropy[b, :n], full[b, PROMPT:PROMPT + n]) and not entropy[b, n:].any(), b
    # The slice matters: upstream's teacher_entropy slice [-R-1:-1] would pick other positions here.
    shifted = [ref_entropy_k(full[b, PROMPT - 1:-1].tolist(), n, K) for b, n in enumerate(LENGTHS)]
    assert shifted != mask_rows(mask), "the test does not tell [:, -R:] from [:, -R-1:-1]"

    # Packed (remove-padding) forward: the attended tokens only, scattered back with the unpad indices.
    from verl.utils.attention_utils import unpad_input

    prompt_mask = torch.stack([torch.arange(PROMPT) >= PROMPT - p for p in prompt_lens]).float()
    attention = torch.cat([prompt_mask, response_mask], dim=1).long()
    _, indices, *_ = unpad_input(full.unsqueeze(-1), attention)
    packed = full.reshape(-1)[indices]
    mask_packed, entropy_packed = tp.entropy_k_select_rmpad(packed, indices, len(LENGTHS), seqlen, response_mask, K)
    assert torch.equal(mask_packed, mask) and torch.equal(entropy_packed, entropy)
    expect_value_error(lambda: tp.entropy_k_select(full[:, :5], response_mask, K), "entropies shorter than R")
    print("entropy_k alignment check: position t scored at index S-R+t, padded and packed layouts OK")


def check_entropy_k_teacher_actor_match(response_mask: torch.Tensor, hidden: tuple[torch.Tensor, ...]) -> None:
    torch.manual_seed(3)
    batch_size = len(LENGTHS)
    mask, entropy = tp.entropy_k_select(torch.rand(batch_size, PROMPT + T), response_mask, K)
    selected = mask_rows(mask)

    teacher = rd.extract_teacher_response_hidden_repr(hidden, response_mask, "entropy_k", "all", last_k=K,
                                                      toksel_position_mask=mask)
    teacher_rmpad_path = rd.hidden_states_tuple_to_response_repr(hidden, response_mask, "entropy_k", "all", last_k=K,
                                                                 toksel_position_mask=mask)
    # The actor has no mask at the forward: per-token states, compacted at the loss with the shipped mask.
    full = rd.hidden_states_tuple_to_response_repr(hidden, response_mask, "entropy_k", "all", last_k=K)
    assert torch.equal(full, rd.hidden_states_tuple_to_response_repr(hidden, response_mask, "all", "all"))
    student, compact_mask = tp.compact_selected(full, mask, K)
    assert teacher.shape == (batch_size, L, K, D), teacher.shape
    assert torch.equal(teacher, teacher_rmpad_path) and torch.equal(teacher, student)
    for b, idx in enumerate(selected):
        for layer in range(L):
            assert torch.equal(teacher[b, layer, :len(idx)], hidden[layer + 1][b, PROMPT + torch.tensor(idx)])
            assert not teacher[b, layer, len(idx):].any(), "padding slots must be zero"
            assert torch.equal(student[:, layer], tp.compact_by_mask(full[:, layer], mask, K)[0])
        assert compact_mask[b].tolist() == [1.0] * len(idx) + [0.0] * (K - len(idx)), compact_mask[b]
    assert torch.equal(compact_mask, tp.compact_position_mask(mask, K))

    last = hidden[-1].float()  # one layer (rep_distillation_layers=last)
    teacher_last = rd.extract_teacher_response_hidden_repr(last, response_mask, "entropy_k", "last", last_k=K,
                                                           toksel_position_mask=mask)
    student_last, _ = tp.compact_selected(
        rd.extract_teacher_response_hidden_repr(last, response_mask, "entropy_k", "last", last_k=K), mask, K)
    assert teacher_last.shape == (batch_size, K, D) and torch.equal(teacher_last, student_last)
    assert torch.equal(teacher_last, teacher[:, -1])

    expect_value_error(lambda: rd.build_rep_distillation_position_mask(response_mask, "entropy_k", last_k=K),
                       "entropy_k positions from response_mask alone")
    expect_value_error(lambda: rd.compact_response_repr_by_positions(full, response_mask, "entropy_k", last_k=K),
                       "entropy_k compaction without the teacher's mask")
    expect_value_error(lambda: tp.compact_selected(teacher, mask, K), "compacting an already compact repr")
    expect_value_error(lambda: tp.compact_selected(full, response_mask, K), "a mask with more than K positions")

    # The rep loss on the compact tensors is the token-mean of the per-token MSE over the selected positions.
    other = tuple(h + 0.1 * torch.randn_like(h) for h in hidden)
    s, _ = tp.compact_selected(
        rd.hidden_states_tuple_to_response_repr(other, response_mask, "entropy_k", "all", last_k=K), mask, K)
    loss = rd.multi_layer_normalized_mse_loss(s, teacher, position_mask=compact_mask, num_layers=L)
    want = torch.stack([
        torch.stack([((other[layer + 1][b, PROMPT + i] - hidden[layer + 1][b, PROMPT + i]) ** 2).mean()
                     for b, idx in enumerate(selected) for i in idx]).mean()
        for layer in range(L)]).mean()
    assert torch.allclose(loss, want, atol=1e-6), (loss, want)

    batch = SimpleNamespace(
        batch={"teacher_last_hidden_repr": teacher, "response_mask": response_mask, "toksel_position_mask": mask,
               "toksel_entropy": entropy},
        meta_info={"rep_distillation_positions": "entropy_k", "rep_distillation_layers": "all",
                   "rep_distillation_last_k": K},
    )
    check_driver_metrics(compute_rep_distillation_metrics(batch), teacher, mask, entropy, response_mask)
    print("entropy_k teacher/actor check: the teacher's states at its positions = the actor's compaction with the "
          "same mask (one layer and all), compact mask, refusals, loss and driver metrics OK")


def check_entropy_k_guard(response_mask: torch.Tensor, hidden: tuple[torch.Tensor, ...]) -> None:
    from verl.utils.attention_utils import unpad_input

    # tau from the config: unset -> the default, 0 -> off, bad values refused.
    assert tp.resolve_max_norm(None) == tp.ENTROPY_K_MAX_NORM == 0.0  # off by default
    assert tp.resolve_max_norm(0) == 0.0 and tp.resolve_max_norm("1e4") == 1e4 and tp.resolve_max_norm(750) == 750.0
    for bad in (-1, float("inf"), "nan"):
        expect_value_error(lambda: tp.resolve_max_norm(bad), f"max norm {bad!r}")

    # The statistic: max over layers and valid response positions; prompt and padding never count.
    batch_size, seqlen = len(LENGTHS), PROMPT + T
    norms = torch.rand(batch_size, seqlen, L)
    norms[:, :PROMPT] = 1e6  # prompt
    for b, n in enumerate(LENGTHS):
        norms[b, PROMPT + n:] = 1e6  # padding
    norms[0, PROMPT + 4, 2] = 7.0  # row 0: its outlier in layer 3
    norms[3, PROMPT + LENGTHS[3] - 1, 0] = 9.0  # row 3: at its last valid position (EOS), layer 1
    got = tp.norm_max_over_response(norms, response_mask)
    want = torch.stack([norms[b, PROMPT:PROMPT + n].amax() for b, n in enumerate(LENGTHS)])
    assert torch.equal(got, want) and got[0] == 7.0 and got[3] == 9.0, (got, want)
    want_one = torch.stack([norms[b, PROMPT:PROMPT + n, 1].amax() for b, n in enumerate(LENGTHS)])
    assert torch.equal(tp.norm_max_over_response(norms[..., 1], response_mask), want_one), "one layer, (B, S)"
    attention = torch.cat([torch.ones(batch_size, PROMPT), response_mask], dim=1).long()
    _, indices, *_ = unpad_input(norms, attention)
    packed = norms.reshape(-1, L)[indices]
    assert torch.equal(tp.norm_max_rmpad(packed, indices, batch_size, seqlen, response_mask), want), "packed != padded"
    assert torch.equal(tp.norm_max_over_response(norms, torch.zeros(batch_size, T)), torch.zeros(batch_size))

    # The drop: norm_max > tau (NaN too) empties the row; == tau is kept; tau = 0 changes nothing.
    torch.manual_seed(4)
    mask, entropy = tp.entropy_k_select(torch.rand(batch_size, seqlen), response_mask, K)
    norm_max = torch.tensor([5.0, 100.0, 100.5, float("nan")])
    out = tp.entropy_k_outputs(mask, entropy, norm_max, 100.0)
    assert out["toksel_dropped"].tolist() == [0.0, 0.0, 1.0, 1.0], out["toksel_dropped"]
    assert torch.equal(out["toksel_position_mask"][:2], mask[:2]) and not out["toksel_position_mask"][2:].any()
    assert out["toksel_norm_tau"].tolist() == [100.0] * 4 and out["toksel_entropy"] is entropy
    off = tp.entropy_k_outputs(mask, entropy, norm_max, 0.0)
    assert torch.equal(off["toksel_position_mask"], mask) and not off["toksel_dropped"].any(), "guard off must not drop"
    assert sorted(out) == ["toksel_dropped", "toksel_entropy", "toksel_norm_max", "toksel_norm_tau",
                           "toksel_position_mask"]

    # Dropped rows in the loss: finite, the token-mean over the kept rows only, zero gradient for the dropped ones;
    # a micro batch with every row dropped gives 0 and a zero gradient, and finite rep metrics.
    guarded = out["toksel_position_mask"]
    teacher, compact_mask = tp.compact_selected(
        rd.hidden_states_tuple_to_response_repr(hidden, response_mask, "entropy_k", "all", last_k=K), guarded, K)
    other = tuple((h + 0.1 * torch.randn_like(h)).requires_grad_() for h in hidden)
    student, _ = tp.compact_selected(
        rd.hidden_states_tuple_to_response_repr(other, response_mask, "entropy_k", "all", last_k=K), guarded, K)
    loss = rd.multi_layer_normalized_mse_loss(student, teacher, position_mask=compact_mask, num_layers=L)
    kept = rd.multi_layer_normalized_mse_loss(student[:2], teacher[:2], position_mask=compact_mask[:2], num_layers=L)
    assert compact_mask[2:].sum() == 0 and compact_mask[:2].sum() > 0
    assert torch.isfinite(loss) and torch.allclose(loss, kept, atol=1e-6), (loss, kept)
    loss.backward()
    for layer in range(1, L + 1):
        grad = other[layer].grad
        assert torch.isfinite(grad).all() and not grad[2:].any(), "dropped rows must get no gradient"
    for s, t, m in ((student[2:], teacher[2:], compact_mask[2:]), (student, teacher, compact_mask)):
        metrics = rd.compute_rep_alignment_metrics(s, t, position_mask=m, num_layers=L)
        assert all(math.isfinite(v) for v in metrics.values()), metrics
    empty = rd.multi_layer_normalized_mse_loss(student[2:], teacher[2:], position_mask=compact_mask[2:], num_layers=L)
    assert empty.item() == 0.0, empty
    for h in other:
        h.grad = None
    empty_s, _ = tp.compact_selected(
        rd.hidden_states_tuple_to_response_repr(other, response_mask, "entropy_k", "all", last_k=K)[2:], guarded[2:], K)
    rd.multi_layer_normalized_mse_loss(empty_s, teacher[2:], position_mask=compact_mask[2:], num_layers=L).backward()
    assert all(h.grad is None or not h.grad.any() for h in other), "an all-dropped micro batch must give no gradient"

    # The driver with every rollout dropped: finite metrics, no reduction over an empty selection.
    nothing = torch.zeros_like(mask)
    tensors = {"teacher_last_hidden_repr": torch.zeros(batch_size, L, K, D), "response_mask": response_mask,
               "toksel_position_mask": nothing, "toksel_entropy": entropy, "toksel_norm_max": torch.full((batch_size,), 1e4),
               "toksel_dropped": torch.ones(batch_size), "toksel_norm_tau": torch.full((batch_size,), 100.0)}
    batch = SimpleNamespace(batch=tensors, meta_info={"rep_distillation_positions": "entropy_k",
                                                      "rep_distillation_layers": "all", "rep_distillation_last_k": K})
    metrics = compute_rep_distillation_metrics(batch)
    check_driver_metrics(metrics, tensors["teacher_last_hidden_repr"], nothing, entropy, response_mask, tensors)
    assert metrics["rep/entropy_k_dropped"] == batch_size and metrics["rep/raw_teacher_repr_norm_max"] == 0.0
    print("entropy_k guard check: tau from the config, the norm statistic (layers, response positions only, packed "
          "= padded), drop rule and edge, guard off unchanged, finite zero loss and gradient for dropped rows and an "
          "all-dropped micro batch (loss and rep metrics), driver metrics with every rollout dropped OK")


def check_other_modes_unchanged(response_mask: torch.Tensor, hidden: tuple[torch.Tensor, ...]) -> None:
    up = load_upstream()
    assert "random_k" not in up.VALID_REP_DISTILLATION_POSITIONS, "UPSTREAM must be unmodified OPRD"
    full = rd.hidden_states_tuple_to_response_repr(hidden, response_mask, "all", "all", compact=False)
    for pos in ("first_k", "last_k", "all", "last"):
        for kw in ({"last_k": K, "first_k": K - 2}, {"last_k": 2, "first_k": 7}):
            assert torch.equal(rd.build_rep_distillation_position_mask(response_mask, pos, **kw),
                               up.build_rep_distillation_position_mask(response_mask, pos, **kw)), pos
            for layers in ("all", "last"):
                hs = hidden if layers == "all" else hidden[-1].float()
                assert torch.equal(rd.extract_teacher_response_hidden_repr(hs, response_mask, pos, layers, **kw),
                                   up.extract_teacher_response_hidden_repr(hs, response_mask, pos, layers, **kw))
                assert torch.equal(rd.hidden_states_tuple_to_response_repr(hidden, response_mask, pos, layers, **kw),
                                   up.hidden_states_tuple_to_response_repr(hidden, response_mask, pos, layers, **kw))
            mine, mine_mask = rd.compact_response_repr_by_positions(full, response_mask, pos, **kw)
            theirs, their_mask = up.compact_response_repr_by_positions(full, response_mask, pos, **kw)
            assert torch.equal(mine, theirs) and (mine_mask is None) == (their_mask is None), pos
            if mine_mask is not None:
                assert torch.equal(mine_mask, their_mask), pos
            if pos in ("first_k", "last_k"):
                assert torch.equal(rd.build_compact_rep_distillation_position_mask(response_mask, pos, **kw),
                                   up.build_compact_rep_distillation_position_mask(response_mask, pos, **kw)), pos
    print("other position modes check: first_k, last_k, all, last identical to upstream in rep_distillation.py")
