"""gap_k checks of TokSel-OPRD (the entry point is token_selection/check.py)."""

from __future__ import annotations

import contextlib
import math
import random
import types
from types import SimpleNamespace

import torch
from verl.trainer.ppo.metric_utils import compute_rep_distillation_metrics
from verl.utils import rep_distillation as rd
from verl.utils import toksel_positions as tp

from toksel_check_common import (
    ABSENT,
    D,
    K,
    L,
    LAYER_D,
    LENGTHS,
    MAX_TOKENS,
    P_W,
    PROMPT,
    R_W,
    RESP_LENS,
    T,
    FakeLM,
    expect_value_error,
    fake_rollout,
    left_aligned,
    load_upstream,
    mask_rows,
    run_actor,
    run_teacher,
    set_attrs,
)

GAP_KEYS = ["toksel_gap", "toksel_gap_is_cos", "toksel_position_mask", "toksel_teacher_norm"]


def ref_gap_k(scores: list[float], n: int, k: int) -> list[int]:
    """The definition in plain Python: 0..n-1 if n <= k, else the k highest of 0..n-1, ties to the lower index."""
    if k <= 0 or n <= 0:
        return []
    if n <= k:
        return list(range(n))
    return sorted(sorted(range(n), key=lambda t: (-scores[t], t))[:k])


def ref_distance(student: torch.Tensor, teacher: torch.Tensor, metric: str) -> torch.Tensor:
    """float64: mse = mean over D of (h_S - h_T)^2, cos = 1 - cosine(h_S, h_T)."""
    s, t = student.double(), teacher.double()
    if metric == "mse":
        return ((s - t) ** 2).mean(dim=-1)
    return 1 - (s * t).sum(dim=-1) / (s.norm(dim=-1) * t.norm(dim=-1)).clamp(min=1e-16)


def distilled_layers(layers: str) -> list[int]:
    return list(range(1, L + 1)) if layers == "all" else [L]


class PerturbedLM(FakeLM):
    """A student: the teacher's tables plus token-dependent noise in every layer, so the gap differs per position
    and per layer. It records the training flag of every forward."""

    def __init__(self, seed: int, scale: float = 0.7) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.tok_h = self.tok_h + scale * torch.randn(self.tok_h.shape, generator=g)
        self.modes: list[bool] = []

    def forward(self, *args, **kwargs):
        self.modes.append(self.training)
        return super().forward(*args, **kwargs)


def reference_gap(student: FakeLM, teacher: FakeLM, rollout: dict, layers: str,
                  metric: str) -> tuple[list[list[int]], torch.Tensor, torch.Tensor]:
    """From the definition, in float64: the selection, the (B, R) scores e_t (the mean over the distilled layers of
    the distance at the response position's own index) and the teacher's (B, R) last-layer norms."""
    scores, norms = torch.zeros(len(RESP_LENS), R_W, dtype=torch.float64), torch.zeros(len(RESP_LENS), R_W,
                                                                                       dtype=torch.float64)
    for b, n in enumerate(RESP_LENS):
        ids, pos = rollout["input_ids"][b, P_W:P_W + n], rollout["position_ids"][b, P_W:P_W + n]
        per_layer = [ref_distance(student.hidden_at(layer, ids, pos).detach(), teacher.hidden_at(layer, ids, pos)
                                  .detach(), metric) for layer in distilled_layers(layers)]
        scores[b, :n] = torch.stack(per_layer).mean(dim=0)
        norms[b, :n] = teacher.hidden_at(L, ids, pos).detach().double().norm(dim=-1)
    return [ref_gap_k(scores[b].tolist(), n, K) for b, n in enumerate(RESP_LENS)], scores, norms


@contextlib.contextmanager
def registered_student(module: torch.nn.Module, **attrs):
    """Register a stand-in actor worker in this process, as ActorRolloutRefWorker.init_model does."""
    worker = SimpleNamespace(actor_module_fsdp=module, _is_offload_param=False, world_size=1,
                             ulysses_sequence_parallel_size=1, **attrs)
    saved = dict(tp._STUDENT)
    tp.register_student_worker(worker)
    try:
        yield worker
    finally:
        tp._STUDENT.clear()
        tp._STUDENT.update(saved)


def packed_inputs(rollout: dict, rows: list[int]) -> dict:
    """The teacher worker's packed inputs of a micro batch made of rows (as _forward_micro_batch builds them)."""
    from verl.utils.attention_utils import index_first_axis, rearrange, unpad_input

    input_ids, attention = rollout["input_ids"][rows], rollout["attention_mask"][rows]
    position_ids = rollout["position_ids"][rows]
    input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention)
    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."),
                                          indices).transpose(0, 1)
    return {"input_ids_rmpad": input_ids_rmpad.transpose(0, 1), "position_ids_rmpad": position_ids_rmpad,
            "indices": indices, "batch_size": len(rows), "seqlen": input_ids.size(1),
            "response_mask": rollout["response_mask"][rows]}


# --- unit checks ----------------------------------------------------------------------------------------------


def check_gap_selection() -> None:
    k, width = 3, 8
    big = 50.0  # padding scores, larger than any valid one: must never be picked
    cases = [  # (scores of positions 0..7, n, expected positions)
        ([0.1, 0.9, 0.3, 0.8, 0.2, 0.95, big, big], 6, [1, 3, 5]),  # the last valid position counts (unlike entropy_k)
        ([0.5, 0.5, 0.2, 0.5, 0.5, 0.1, 0.9, big], 7, [0, 1, 6]),  # four-way tie at 0.5: the lowest indices
        ([0.2, 0.1, 0.3, big, big, big, big, big], 3, [0, 1, 2]),  # n = K: all
        ([0.2, 0.1, big, big, big, big, big, big], 2, [0, 1]),  # n < K: all
        ([0.0, 0.0, 0.0, 9.0, big, big, big, big], 4, [0, 1, 3]),  # n = K + 1: the last valid is the top one
        ([big] * width, 0, []),  # empty response
        ([3.0, 1.0, 2.0, 0.0, 4.0, 1.0, 2.0, 9.0], 8, [0, 4, 7]),  # no padding
        ([1.0] * width, 8, [0, 1, 2]),  # all equal
    ]
    scores = torch.tensor([c[0] for c in cases])
    response_mask = left_aligned([c[1] for c in cases], width)
    select = lambda s, m, kk: tp.top_k_position_mask(s, m, kk, exclude_last=False, rule="gap_k")  # noqa: E731
    mask = select(scores, response_mask, k)
    assert mask.dtype == torch.float32 and mask.shape == (len(cases), width)
    for row, (values, n, want) in zip(mask_rows(mask), cases):
        assert row == want == ref_gap_k(values, n, k), (values, n, row, want)
    assert not mask.sum(dim=1).gt(k).any() and torch.equal(mask * response_mask, mask)
    assert not select(scores, response_mask, 0).any(), "K = 0 selects nothing"
    assert torch.equal(select(scores, response_mask, width + 3), response_mask), "K >= T: all valid"
    assert torch.equal(select(scores, response_mask.long(), k), mask), "integer response masks"
    # entropy_k is the same helper with the last valid position excluded: the first case differs there.
    assert mask_rows(tp.entropy_position_mask(scores, response_mask, k))[0] == [1, 2, 3]
    bad = scores.clone()
    bad[0, 5] = float("nan")  # the last valid position is a candidate for gap_k
    expect_value_error(lambda: select(bad, response_mask, k), "a NaN candidate score")
    holes = response_mask.clone()
    holes[0, 2] = 0
    expect_value_error(lambda: select(scores, holes, k), "a response mask with a hole")
    rng = random.Random(1)
    for kk in (1, 5, 17):
        rows = [(rng.randint(0, 40), [round(rng.random(), 1) for _ in range(40)]) for _ in range(300)]
        got = mask_rows(select(torch.tensor([v for _, v in rows]), left_aligned([n for n, _ in rows], 40), kk))
        assert got == [ref_gap_k(values, n, kk) for n, values in rows], kk
    assert tp.resolve_gap_metric(None) == tp.GAP_METRIC == "mse" and tp.resolve_gap_metric("cos") == "cos"
    for bad_metric in ("MSE", "l1", 1):
        expect_value_error(lambda: tp.resolve_gap_metric(bad_metric), f"gap metric {bad_metric!r}")
    print("gap_k selection check: top K over all valid positions, ties, n <= K, padding, refusals, 900 random rows, "
          "metric resolution OK")


def check_gap_scores(hidden: tuple[torch.Tensor, ...]) -> None:
    """layer_distance and gap_scores against float64; the mse term is the rep loss's, the cos term OPRD's."""
    torch.manual_seed(5)
    student = tuple(h + 0.5 * torch.randn_like(h) for h in hidden)
    for metric in tp.GAP_METRICS:
        for layers in ("all", "last"):
            got = tp.gap_scores(student, hidden, layers, metric)
            want = torch.stack([ref_distance(student[i], hidden[i], metric) for i in distilled_layers(layers)])
            assert got.dtype == torch.float32 and got.shape == hidden[0].shape[:2], (metric, layers)
            assert torch.allclose(got, want.mean(dim=0).float(), atol=1e-5), (metric, layers)
        bf16 = tuple(h.bfloat16() for h in student)  # bf16 states: the distance is still float32 math
        want = torch.stack([ref_distance(bf16[i].float(), hidden[i], metric) for i in distilled_layers("all")])
        assert torch.allclose(tp.gap_scores(bf16, hidden, "all", metric), want.mean(dim=0).float(), atol=1e-5)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            under = tp.gap_scores(student, hidden, "all", metric)
        assert torch.equal(under, tp.gap_scores(student, hidden, "all", metric)), "autocast must not apply"
    # mse: e at one position is the plain-MSE multi-layer rep loss there; cos: 1 - cos = (D / 2) x upstream OPRD's
    # normalized per-token MSE (the mean over D of the squared difference of the L2-normalized states).
    up = load_upstream()
    s4 = torch.stack([student[i][:, PROMPT:] for i in distilled_layers("all")], dim=1)  # (B, L, T, D)
    t4 = torch.stack([hidden[i][:, PROMPT:] for i in distilled_layers("all")], dim=1)
    one = torch.zeros(s4.size(0), s4.size(2))
    one[1, 2] = 1
    e_mse = tp.gap_scores(student, hidden, "all", "mse")[1, PROMPT + 2]
    loss = rd.multi_layer_normalized_mse_loss(s4, t4, position_mask=one, num_layers=L)
    assert torch.allclose(loss, e_mse, atol=1e-6), (loss, e_mse)
    e_cos = tp.gap_scores(student, hidden, "all", "cos")[1, PROMPT + 2]
    normalized = up.multi_layer_normalized_mse_loss(s4, t4, position_mask=one, num_layers=L)
    assert torch.allclose(e_cos, normalized * D / 2, atol=1e-5), (e_cos, normalized * D / 2)
    expect_value_error(lambda: tp.layer_distance(student[1], hidden[1], "l1"), "an unknown metric")
    expect_value_error(lambda: tp.layer_distance(student[1][:, :3], hidden[1], "mse"), "mismatched states")
    expect_value_error(lambda: tp.gap_scores(student[:-1], hidden, "all", "mse"), "models of different depth")
    print("gap_k score check: per-layer mse and cos and their layer mean (one layer or all) vs float64, bf16 states, "
          "autocast; mse = the plain-MSE rep loss at a position, cos = D/2 x OPRD's normalized MSE OK")


def check_gap_student_forward() -> None:
    """The in-process student on the teacher's micro batches: the same states as the actor's own rep forward
    (rep_distillation.forward_response_hidden_repr), packed and padded, plain and dynamic micro batches; the scores
    equal the float64 reference; the student's training flag restored; the refusals."""
    from tensordict import TensorDict
    from verl.utils.attention_utils import pad_input
    from verl.utils.seqlen_balancing import rearrange_micro_batches

    rollout, teacher, student = fake_rollout(), FakeLM(), PerturbedLM(11)
    student.train()
    response_mask = rollout["response_mask"]
    valid = response_mask.bool()
    with torch.no_grad():
        actor_states = {rmpad: rd.forward_response_hidden_repr(
            student, rollout["input_ids"], rollout["attention_mask"], rollout["position_ids"], response_mask,
            use_remove_padding=rmpad, positions="all", layers="all") for rmpad in (True, False)}  # (B, L, R, D)
    student.modes.clear()  # the actor's forward above ran in training mode
    assert torch.equal(actor_states[True][valid.unsqueeze(1).expand(-1, L, -1)],
                       actor_states[False][valid.unsqueeze(1).expand(-1, L, -1)])
    _, dynamic_parts = rearrange_micro_batches(TensorDict(rollout, batch_size=[len(RESP_LENS)]),
                                               max_token_len=MAX_TOKENS)
    splits = {"rm_micro_batch=1": [[b] for b in range(len(RESP_LENS))],
              "rm_micro_batch=2": [[0, 1], [2, 3], [4, 5]], "dynamic": [list(p) for p in dynamic_parts]}
    runs = 0
    with registered_student(student), torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        for name, parts in splits.items():
            for packed in (True, False):
                states = torch.zeros(len(RESP_LENS), L, R_W, D)
                for rows in parts:
                    if packed:
                        inp = packed_inputs(rollout, rows)
                        hs = tp.student_hidden_states(torch.device("cpu"), input_ids=inp["input_ids_rmpad"],
                                                      attention_mask=None, position_ids=inp["position_ids_rmpad"])
                        for j, layer in enumerate(distilled_layers("all")):
                            full = pad_input(hidden_states=hs[layer].squeeze(0), indices=inp["indices"],
                                             batch=len(rows), seqlen=inp["seqlen"])
                            states[rows, j] = full[:, -R_W:]
                    else:
                        hs = tp.student_hidden_states(
                            torch.device("cpu"), input_ids=rollout["input_ids"][rows],
                            attention_mask=rollout["attention_mask"][rows], position_ids=rollout["position_ids"][rows])
                        for j, layer in enumerate(distilled_layers("all")):
                            states[rows, j] = hs[layer][:, -R_W:]
                mask4 = valid.unsqueeze(1).unsqueeze(-1).expand_as(states)
                assert torch.equal(states[mask4], actor_states[packed][mask4]), (name, packed)
                assert student.training and student.modes and not any(student.modes), "eval in, training flag kept"
                student.modes.clear()
                # The scores of those micro batches, packed and padded, against the float64 reference.
                for metric in tp.GAP_METRICS:
                    for layers in ("all", "last"):
                        _, want, want_norms = reference_gap(student, teacher, rollout, layers, metric)
                        got, got_norms = torch.zeros(len(RESP_LENS), R_W), torch.zeros(len(RESP_LENS), R_W)
                        for rows in parts:
                            if packed:
                                inp = packed_inputs(rollout, rows)
                                t_hidden = teacher(input_ids=inp["input_ids_rmpad"],
                                                   position_ids=inp["position_ids_rmpad"]).hidden_states
                                got[rows], got_norms[rows] = tp.gap_k_scores_rmpad(
                                    t_hidden, inp["input_ids_rmpad"], inp["position_ids_rmpad"], inp["indices"],
                                    inp["batch_size"], inp["seqlen"], inp["response_mask"], layers, metric)
                            else:
                                ids, att = rollout["input_ids"][rows], rollout["attention_mask"][rows]
                                pos = rollout["position_ids"][rows]
                                t_hidden = teacher(input_ids=ids, attention_mask=att, position_ids=pos).hidden_states
                                got[rows], got_norms[rows] = tp.gap_k_scores_padded(
                                    t_hidden, ids, att, pos, response_mask[rows], layers, metric)
                        assert torch.allclose(got, want.float(), atol=1e-5), (name, packed, metric, layers)
                        assert torch.allclose(got_norms, want_norms.float(), atol=1e-4), (name, packed, metric)
                runs += 1
    # Refusals: not colocated, offloaded parameters, a world or Ulysses size above 1.
    tp._STUDENT.clear()
    for worker_attrs, what in ((None, "no actor worker in the process"),
                               ({"_is_offload_param": True}, "offloaded actor parameters"),
                               ({"world_size": 2}, "an FSDP world size of 2"),
                               ({"ulysses_sequence_parallel_size": 2}, "a Ulysses size of 2")):
        def call() -> None:
            tp.student_hidden_states(torch.device("cpu"), input_ids=rollout["input_ids"][:1],
                                     attention_mask=rollout["attention_mask"][:1],
                                     position_ids=rollout["position_ids"][:1])
        if worker_attrs is None:
            raised = False
            try:
                call()
            except RuntimeError:
                raised = True
            assert raised, f"{what} accepted"
            continue
        with registered_student(student) as worker:
            for key, value in worker_attrs.items():
                setattr(worker, key, value)
            try:
                call()
            except RuntimeError:
                continue
            raise AssertionError(f"{what} accepted")
    print(f"gap_k student forward check ({runs} layouts: RM_MICRO_BATCH 1 / 2 / dynamic micro batches, packed and "
          "padded): the in-process student's states = the actor's rep forward, scores = float64 reference for mse "
          "and cos, one layer or all; eval for the call and the training flag restored; not colocated, offloaded, "
          "world size or Ulysses size 2 refused OK")


def check_gap_driver_metrics(metrics: dict, tensors: dict, k: int = K) -> None:
    mask, response_mask = tensors["toksel_position_mask"], tensors["response_mask"]
    gap, norm = tensors["toksel_gap"], tensors["toksel_teacher_norm"]
    rows, lengths = mask_rows(mask), response_mask.long().sum(dim=1).tolist()
    sel = [(b, t) for b, idx in enumerate(rows) for t in idx]
    valid = [(b, t) for b, n in enumerate(lengths) for t in range(n)]
    mean = lambda pairs, x: sum(x[b, t].item() for b, t in pairs) / max(len(pairs), 1)  # noqa: E731
    assert metrics["rep/gap_k"] == k and metrics["rep/compact_token_len"] == k, metrics
    assert metrics["rep/gap_k_metric_is_cos"] == tensors["toksel_gap_is_cos"].max().item(), metrics
    assert abs(metrics["rep/gap_k_sel_gap"] - mean(sel, gap)) < 1e-5, metrics
    assert abs(metrics["rep/gap_k_all_gap"] - mean(valid, gap)) < 1e-5, metrics
    assert abs(metrics["rep/gap_k_sel_teacher_norm"] - mean(sel, norm)) < 1e-4, metrics
    assert abs(metrics["rep/gap_k_all_teacher_norm"] - mean(valid, norm)) < 1e-4, metrics
    relpos = sum(t / lengths[b] for b, t in sel) / max(len(sel), 1)
    assert abs(metrics["rep/gap_k_sel_relpos"] - relpos) < 1e-5, metrics
    counts = mask.sum(dim=1)
    assert abs(metrics["rep/valid_response_tokens_mean"] - counts.mean().item()) < 1e-6, metrics
    assert metrics["rep/valid_response_tokens_max"] == counts.max().item(), metrics
    assert all(math.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))), metrics
    assert not any(key.startswith("rep/entropy_k") for key in metrics), "no entropy_k metrics for gap_k"


def check_gap_teacher_actor_match(response_mask: torch.Tensor, hidden: tuple[torch.Tensor, ...]) -> None:
    torch.manual_seed(7)
    batch_size = len(LENGTHS)
    student_hidden = tuple(h + torch.randn_like(h) for h in hidden)
    for metric in tp.GAP_METRICS:
        scores = tp.gap_scores(tuple(h[:, -T:] for h in student_hidden), tuple(h[:, -T:] for h in hidden), "all",
                               metric) * response_mask
        norms = hidden[-1][:, -T:].norm(dim=-1) * response_mask
        out = tp.gap_k_outputs(scores, norms, response_mask, K, metric)
        assert sorted(out) == GAP_KEYS, sorted(out)
        assert mask_rows(out["toksel_position_mask"]) == [ref_gap_k(scores[b].tolist(), n, K)
                                                          for b, n in enumerate(LENGTHS)], metric
        assert out["toksel_gap_is_cos"].tolist() == [float(metric == "cos")] * batch_size, metric
        assert torch.equal(out["toksel_gap"], scores) and torch.equal(out["toksel_teacher_norm"], norms)
    mask = out["toksel_position_mask"]  # cos
    selected = mask_rows(mask)
    assert any(idx and idx != list(range(len(idx))) for idx in selected), "a trivial selection would prove little"

    teacher = rd.extract_teacher_response_hidden_repr(hidden, response_mask, "gap_k", "all", last_k=K,
                                                      toksel_position_mask=mask)
    teacher_rmpad_path = rd.hidden_states_tuple_to_response_repr(hidden, response_mask, "gap_k", "all", last_k=K,
                                                                 toksel_position_mask=mask)
    full = rd.hidden_states_tuple_to_response_repr(hidden, response_mask, "gap_k", "all", last_k=K)  # the actor
    assert torch.equal(full, rd.hidden_states_tuple_to_response_repr(hidden, response_mask, "all", "all"))
    student, compact_mask = tp.compact_selected(full, mask, K)
    assert teacher.shape == (batch_size, L, K, D), teacher.shape
    assert torch.equal(teacher, teacher_rmpad_path) and torch.equal(teacher, student)
    for b, idx in enumerate(selected):
        for layer in range(L):
            assert torch.equal(teacher[b, layer, :len(idx)], hidden[layer + 1][b, PROMPT + torch.tensor(idx)])
            assert not teacher[b, layer, len(idx):].any(), "padding slots must be zero"
        assert compact_mask[b].tolist() == [1.0] * len(idx) + [0.0] * (K - len(idx)), compact_mask[b]
    assert torch.equal(compact_mask, tp.compact_position_mask(mask, K))
    last = hidden[-1].float()  # one layer (rep_distillation_layers=last)
    teacher_one = rd.extract_teacher_response_hidden_repr(last, response_mask, "gap_k", "last", last_k=K,
                                                          toksel_position_mask=mask)
    student_one, _ = tp.compact_selected(
        rd.extract_teacher_response_hidden_repr(last, response_mask, "gap_k", "last", last_k=K), mask, K)
    assert teacher_one.shape == (batch_size, K, D) and torch.equal(teacher_one, student_one)
    assert torch.equal(teacher_one, teacher[:, -1])
    expect_value_error(lambda: rd.build_rep_distillation_position_mask(response_mask, "gap_k", last_k=K),
                       "gap_k positions from response_mask alone")
    expect_value_error(lambda: rd.compact_response_repr_by_positions(full, response_mask, "gap_k", last_k=K),
                       "gap_k compaction without the teacher's mask")

    # The rep loss on the compact tensors is the token-mean of the per-token MSE over the selected positions.
    other = tuple(h + 0.1 * torch.randn_like(h) for h in hidden)
    s, _ = tp.compact_selected(
        rd.hidden_states_tuple_to_response_repr(other, response_mask, "gap_k", "all", last_k=K), mask, K)
    loss = rd.multi_layer_normalized_mse_loss(s, teacher, position_mask=compact_mask, num_layers=L)
    want = torch.stack([
        torch.stack([((other[layer + 1][b, PROMPT + i] - hidden[layer + 1][b, PROMPT + i]) ** 2).mean()
                     for b, idx in enumerate(selected) for i in idx]).mean()
        for layer in range(L)]).mean()
    assert torch.allclose(loss, want, atol=1e-6), (loss, want)

    tensors = {"teacher_last_hidden_repr": teacher, "response_mask": response_mask, **out}
    batch = SimpleNamespace(batch=tensors, meta_info={"rep_distillation_positions": "gap_k",
                                                      "rep_distillation_layers": "all", "rep_distillation_last_k": K})
    check_gap_driver_metrics(compute_rep_distillation_metrics(batch), tensors)
    print("gap_k teacher/actor check: the teacher's states at its positions = the actor's compaction with the same "
          "mask (one layer and all), compact mask, refusals, loss and driver metrics (incl. relpos) OK")


# --- the patched teacher worker and data path (TOKSEL_FULL_CHECK=1) ----------------------------------------------


def make_student_actor(student: torch.nn.Module, *, remove_padding: bool, layers: str = "all"):
    """A DataParallelPPOActor around a fake student, for its own rep forward (_forward_response_hidden_repr)."""
    from omegaconf import OmegaConf
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    actor = object.__new__(DataParallelPPOActor)
    set_attrs(actor, actor_module=student, actor_optimizer=None, use_remove_padding=remove_padding,
              use_fused_kernels=False, ulysses_sequence_parallel_size=1, use_ulysses_sp=False, device_name="cpu",
              config=OmegaConf.create({"rep_distillation_positions": "gap_k", "rep_distillation_layers": layers,
                                       "rep_distillation_last_k": K, "rep_distillation_first_k": K - 1,
                                       "ulysses_sequence_parallel_size": 1}))
    return actor


def check_gap_actor_rep_forward() -> None:
    """The states the teacher worker gets from the student = DataParallelPPOActor's own rep forward (what
    update_policy's rep loss sees), packed and padded."""
    from verl.utils.attention_utils import pad_input

    rollout, student = fake_rollout(), PerturbedLM(12)
    valid = rollout["response_mask"].bool()
    for remove_padding in (True, False):
        actor = make_student_actor(student, remove_padding=remove_padding)
        with torch.no_grad():
            own = actor._forward_response_hidden_repr({k: v.clone() for k, v in rollout.items()})  # (B, L, R, D)
        assert own.shape == (len(RESP_LENS), L, R_W, D), own.shape
        with registered_student(student), torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            if remove_padding:
                inp = packed_inputs(rollout, list(range(len(RESP_LENS))))
                hs = tp.student_hidden_states(torch.device("cpu"), input_ids=inp["input_ids_rmpad"],
                                              attention_mask=None, position_ids=inp["position_ids_rmpad"])
                states = torch.stack([pad_input(hidden_states=hs[i].squeeze(0), indices=inp["indices"],
                                                batch=inp["batch_size"], seqlen=inp["seqlen"])[:, -R_W:]
                                      for i in distilled_layers("all")], dim=1)
            else:
                hs = tp.student_hidden_states(torch.device("cpu"), input_ids=rollout["input_ids"],
                                              attention_mask=rollout["attention_mask"],
                                              position_ids=rollout["position_ids"])
                states = torch.stack([hs[i][:, -R_W:] for i in distilled_layers("all")], dim=1)
        mask4 = valid.unsqueeze(1).unsqueeze(-1).expand_as(states)
        assert torch.equal(states[mask4], own[mask4]), remove_padding
    print("gap_k actor rep-forward check: the in-process student states = DataParallelPPOActor._forward_response_"
          "hidden_repr (update_policy's rep forward), packed and padded OK")


def check_gap_teacher_worker(workers: types.ModuleType, upstream_workers: types.ModuleType) -> None:
    rollout, teacher, student = fake_rollout(), FakeLM(), PerturbedLM(9)
    runs = 0
    with registered_student(student):
        for gap_metric, metric in ((ABSENT, "mse"), ("mse", "mse"), ("cos", "cos")):
            for layers in ("all", "last"):
                selected, scores, norms = reference_gap(student, teacher, rollout, layers, metric)
                assert any(idx and idx != list(range(len(idx))) for idx in selected), (metric, "trivial selection")
                for remove_padding in (True, False):
                    for micro, dynamic in ((1, False), (2, False), (2, True)):
                        where = (f"gap_k metric={metric} layers={layers} remove_padding={remove_padding} "
                                 f"rm_micro_batch={micro} dynamic={dynamic}")
                        out = run_teacher(workers, rollout, positions="gap_k", layers=layers,
                                          remove_padding=remove_padding, dynamic=dynamic, gap_metric=gap_metric,
                                          micro_batch_size=micro)
                        assert sorted(k for k in out.batch.keys() if k.startswith("toksel")) == GAP_KEYS, where
                        assert mask_rows(out.batch["toksel_position_mask"]) == selected, where
                        assert torch.allclose(out.batch["toksel_gap"], scores.float(), atol=1e-4), where
                        assert torch.allclose(out.batch["toksel_teacher_norm"], norms.float(), atol=1e-4), where
                        assert out.batch["toksel_gap_is_cos"].tolist() == [float(metric == "cos")] * len(RESP_LENS)
                        repr_ = out.batch["teacher_last_hidden_repr"]
                        assert repr_.shape == ((len(RESP_LENS), L, K, D) if layers == "all"
                                               else (len(RESP_LENS), K, D)), where
                        for b, idx in enumerate(selected):
                            ids = rollout["input_ids"][b, P_W + torch.tensor(idx, dtype=torch.long)]
                            pos = rollout["position_ids"][b, P_W + torch.tensor(idx, dtype=torch.long)]
                            for j, layer in enumerate(distilled_layers(layers)):
                                got = repr_[b, j] if layers == "all" else repr_[b]
                                assert torch.equal(got[:len(idx)], teacher.hidden_at(layer, ids, pos).detach()), where
                                assert not got[len(idx):].any(), where
                        runs += 1
        expect_value_error(lambda: run_teacher(workers, rollout, positions="gap_k", layers="all", remove_padding=True,
                                               dynamic=False, gap_metric="l1"), "toksel_gap_metric=l1")
        # The other modes, with a student registered in the process: identical to upstream's worker, the student unused.
        student.modes.clear()
        for positions in ("last_k", "first_k", "all", "last"):
            for remove_padding in (True, False):
                for dynamic in (False, True):
                    kw = dict(positions=positions, layers="all", remove_padding=remove_padding, dynamic=dynamic)
                    mine = run_teacher(workers, rollout, **kw, gap_metric="cos")
                    theirs = run_teacher(upstream_workers, rollout, **kw)
                    assert sorted(mine.batch.keys()) == sorted(theirs.batch.keys()), (kw, mine.batch.keys())
                    for key in theirs.batch.keys():
                        assert torch.equal(mine.batch[key], theirs.batch[key]), (kw, key)
        for positions in ("entropy_k", "random_k", "stride_k"):
            out = run_teacher(workers, rollout, positions=positions, layers="all", remove_padding=True, dynamic=True)
            assert "toksel_gap" not in out.batch.keys(), positions
        assert not student.modes, "only gap_k may run the student"
    try:  # not colocated: no actor worker registered in the process
        run_teacher(workers, rollout, positions="gap_k", layers="all", remove_padding=True, dynamic=False)
    except RuntimeError as err:
        assert "colocated" in str(err), err
    else:
        raise AssertionError("gap_k ran without a colocated student")
    print(f"gap_k teacher worker check: compute_rm_score with a fake teacher and a registered fake student ({runs} "
          "runs: default/mse/cos, one layer/all, packed/padded, RM_MICRO_BATCH 1/2 and dynamic) ships the reference "
          "mask, scores, norms and the states there; a bad metric and a missing student are refused; the other "
          "modes stay identical to upstream and never run the student")


def check_gap_data_path(workers: types.ModuleType) -> None:
    """compute_rm_score (student registered) -> batch.union -> update_policy and the driver metrics. The student is
    the teacher plus offset[l] at every token, so each micro batch's per-layer loss d_l is exactly mean(offset[l]^2)
    whatever the selection; the mask must be the top K of the shipped scores."""
    from verl import DataProto

    rollout = fake_rollout()
    offset = torch.randn(L + 1, D, generator=torch.Generator().manual_seed(5))
    want = (offset[1:] ** 2).mean(dim=-1)
    runs = 0
    with registered_student(FakeLM(offset)):
        for metric in tp.GAP_METRICS:
            for remove_padding in (True, False):
                for micro, dynamic in ((1, False), (2, False), (2, True)):
                    where = f"gap_k data path metric={metric} remove_padding={remove_padding} micro={micro} {dynamic}"
                    teacher_out = run_teacher(workers, rollout, positions="gap_k", layers="all",
                                              remove_padding=remove_padding, dynamic=dynamic, gap_metric=metric,
                                              micro_batch_size=micro)
                    gap, mask = teacher_out.batch["toksel_gap"], teacher_out.batch["toksel_position_mask"]
                    assert mask_rows(mask) == [ref_gap_k(gap[b].tolist(), n, K) for b, n in enumerate(RESP_LENS)]
                    if metric == "mse":  # e_t = mean_l mean(offset_l^2) at every position, up to float rounding
                        assert torch.allclose(gap[rollout["response_mask"].bool()], want.mean().expand(sum(RESP_LENS)),
                                              atol=1e-4), where
                    meta = {"temperature": 1.0, "rep_distillation_positions": "gap_k",
                            "rep_distillation_layers": "all", "rep_distillation_last_k": K,
                            "rep_distillation_first_k": K - 1}
                    batch = DataProto.from_dict(tensors={k: v.clone() for k, v in rollout.items()}, meta_info=meta)
                    batch = batch.union(teacher_out)
                    metrics = run_actor(batch, offset, positions="gap_k", remove_padding=remove_padding,
                                        dynamic=dynamic)
                    for layer in range(L):
                        d = metrics[LAYER_D.format(layer + 1)]
                        assert all(abs(v - want[layer].item()) < 1e-5 for v in d), (where, layer, d, want)
                    assert abs(sum(metrics["actor/rep_loss"]) - want.mean().item()) < 1e-5, (where, metrics)
                    check_gap_driver_metrics(compute_rep_distillation_metrics(batch), batch.batch)
                    if metric == "cos" and remove_padding and dynamic:
                        # A wrong mask (one selected position moved, where a free one exists) must change the loss.
                        wrong = mask.clone()
                        for b, n in enumerate(RESP_LENS):
                            if n > K:
                                free = [t for t in range(n) if wrong[b, t] == 0]
                                first = wrong[b].nonzero(as_tuple=True)[0][0]
                                wrong[b, first], wrong[b, free[0]] = 0.0, 1.0
                        batch.batch["toksel_position_mask"] = wrong
                        bad = run_actor(batch, offset, positions="gap_k", remove_padding=remove_padding,
                                        dynamic=dynamic)
                        assert any(abs(v - want[0].item()) > 1e-3 for v in bad[LAYER_D.format(1)]), (where, "wrong")
                    runs += 1
    print(f"gap_k data path check ({runs} runs: mse/cos, packed/padded, RM_MICRO_BATCH 1/2 and dynamic): the teacher's "
          "mask is the top K of its scores, update_policy gives the exact rep loss in every micro batch, driver "
          "metrics on the merged batch; a wrong mask does not")
