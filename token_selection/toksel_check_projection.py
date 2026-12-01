"""Checks of the PCA all-token projection in a patched OPRD tree; called from token_selection/check.py."""

from __future__ import annotations

import contextlib
import os
import tempfile
import types
from pathlib import Path

import torch

from toksel_check_common import (
    D, K, L, LAYER_D, expect_value_error, fake_rollout, load_upstream, run_actor, run_teacher,
)

RANK, R_MAX = 2, 3


@contextlib.contextmanager
def projection_env(rank: int | None = RANK):
    """A temporary basis file over layers 1..L of width D, set (or unset, rank None) in this process's env."""
    from verl.utils import toksel_projection as tproj

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "basis.pt")
        tproj.save_basis(path, kind="random", basis=tproj.random_orthonormal(L, D, R_MAX, seed=4), eigvals=None,
                         mean=None, layers=list(range(1, L + 1)), source={"check": True}, seed=4)
        saved = {k: os.environ.get(k) for k in (tproj.ENV_FILE, tproj.ENV_RANK)}
        if rank is None:
            os.environ.pop(tproj.ENV_FILE, None)
            os.environ.pop(tproj.ENV_RANK, None)
        else:
            os.environ[tproj.ENV_FILE], os.environ[tproj.ENV_RANK] = path, str(rank)
        try:
            yield path
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def check_projection_unset_unchanged(response_mask: torch.Tensor, hidden: tuple) -> None:
    from verl.utils import rep_distillation as rd

    up = load_upstream()
    with projection_env(rank=None):
        for fn in ("extract_teacher_response_hidden_repr", "hidden_states_tuple_to_response_repr"):
            mine = getattr(rd, fn)(hidden, response_mask, "all", "all")
            theirs = getattr(up, fn)(hidden, response_mask, "all", "all")
            assert torch.equal(mine, theirs), fn
    print("ok projection unset: patched multi-layer extraction equals upstream's exactly")


def check_projection_extract(response_mask: torch.Tensor, hidden: tuple) -> None:
    from verl.utils import rep_distillation as rd
    from verl.utils import toksel_projection as tproj

    with projection_env(rank=None):
        plain = {fn: getattr(rd, fn)(hidden, response_mask, "all", "all")
                 for fn in ("extract_teacher_response_hidden_repr", "hidden_states_tuple_to_response_repr")}
    with projection_env():
        proj = tproj.env_projection()
        for fn, base in plain.items():
            got = getattr(rd, fn)(hidden, response_mask, "all", "all")
            want = torch.stack([tproj.project_layer(base[:, i], i + 1, proj) for i in range(L)], dim=1)
            assert got.shape == (base.shape[0], L, base.shape[2], RANK), (fn, got.shape)
            assert torch.allclose(got, want, atol=1e-6), fn
            expect_value_error(lambda: getattr(rd, fn)(hidden, response_mask, "last_k", "all", last_k=K),
                               f"{fn} with the projection and positions last_k")
            expect_value_error(lambda: getattr(rd, fn)(hidden, response_mask, "all", "even"),
                               f"{fn} with the projection and layers even")
    print("ok projection set: each layer projected with its own basis row, (B, L, T, rank); last_k and layers=even "
          "refused")


def check_projection_loss(response_mask: torch.Tensor, hidden: tuple) -> None:
    from verl.utils import rep_distillation as rd
    from verl.utils import toksel_projection as tproj

    g = torch.Generator().manual_seed(11)
    student_hidden = tuple(h + torch.randn(h.shape, generator=g) for h in hidden)
    with projection_env():
        proj = tproj.env_projection()
        t = rd.extract_teacher_response_hidden_repr(hidden, response_mask, "all", "all")
        s = rd.extract_teacher_response_hidden_repr(student_hidden, response_mask, "all", "all")
        loss = rd.multi_layer_normalized_mse_loss(s, t, position_mask=response_mask.float(),
                                                  loss_agg_mode="token-mean", num_layers=L)
        per_layer = []
        for i in range(L):
            hs = student_hidden[i + 1][:, -response_mask.shape[1]:].double()
            ht = hidden[i + 1][:, -response_mask.shape[1]:].double()
            term = torch.einsum("btd,dr->btr", hs - ht, proj.basis[i].double()).pow(2).sum(-1) / D
            per_layer.append((term * response_mask).sum() / response_mask.sum())
        want = torch.stack(per_layer).mean()
    assert torch.allclose(loss.double(), want, rtol=1e-5), (loss, want)
    print("ok projection loss: plain-MSE rep loss on projected reprs = layer mean of token-mean (1/D)||B^T(hS-hT)||^2")


def check_projection_driver_and_sources(src: Path) -> None:
    from verl.utils import toksel_projection as tproj

    with projection_env(rank=None):
        tproj.check_projection_config("last_k", "last")  # nothing to check without a projection
    with projection_env():
        tproj.check_projection_config("all", "all")
        expect_value_error(lambda: tproj.check_projection_config("last_k", "all"), "projection with last_k")
        expect_value_error(lambda: tproj.check_projection_config("all", "last"), "projection with layers last")
    verl = src / "verl"
    want = {
        verl / "trainer" / "ppo" / "ray_trainer.py": ["check_projection_config(", 'batch.meta_info["toksel_proj"]'],
        verl / "workers" / "fsdp_workers.py": ['check_projection_meta(data.meta_info.get("toksel_proj"), "compute_rm_score")'],
        verl / "workers" / "actor" / "dp_actor.py": ['check_projection_meta(data.meta_info.get("toksel_proj"), "update_policy")'],
        verl / "trainer" / "ppo" / "metric_utils.py": ['metrics["rep/toksel_proj_rank"]'],
        verl / "utils" / "rep_distillation.py": ["def _toksel_project(", "_toksel_project("],
    }
    for path, needles in want.items():
        text = path.read_text()
        for needle in needles:
            assert needle in text, f"{path.name} lacks {needle!r}"
    rd_text = (verl / "utils" / "rep_distillation.py").read_text()
    assert rd_text.count("_toksel_project(") == 3, "expected the definition plus two call sites"
    print("ok projection driver: config check (positions and layers must be all) and the inserted lines in the "
          "patched trainer, workers, actor, metrics and rep_distillation")


def check_projection_data_path(workers: types.ModuleType) -> None:
    from verl import DataProto
    from verl.utils import toksel_projection as tproj

    rollout = fake_rollout()
    offset = torch.randn(L + 1, D, generator=torch.Generator().manual_seed(5))
    runs = 0
    with projection_env():
        proj = tproj.env_projection()
        meta_proj = tproj.projection_meta(proj)
        want = torch.stack([torch.einsum("d,dr->r", offset[i + 1].double(), proj.basis[i].double()).pow(2).sum() / D
                            for i in range(L)])
        for remove_padding in (True, False):
            for dynamic in (False, True):
                teacher_out = run_teacher(workers, rollout, positions="all", layers="all",
                                          remove_padding=remove_padding, dynamic=dynamic, toksel_proj=meta_proj)
                where = f"all+projection remove_padding={remove_padding} dynamic={dynamic}"
                shipped = teacher_out.batch["teacher_last_hidden_repr"]
                assert shipped.shape[1:2] == (L,) and shipped.shape[-1] == RANK, (where, shipped.shape)
                meta = {"temperature": 1.0, "rep_distillation_positions": "all", "rep_distillation_layers": "all",
                        "rep_distillation_last_k": K, "rep_distillation_first_k": K - 1, "toksel_proj": meta_proj}
                batch = DataProto.from_dict(tensors={k: v.clone() for k, v in rollout.items()}, meta_info=meta)
                batch = batch.union(teacher_out)
                metrics = run_actor(batch, offset, positions="all", remove_padding=remove_padding, dynamic=dynamic)
                for layer in range(L):
                    d = metrics[LAYER_D.format(layer + 1)]
                    assert all(abs(v - want[layer].item()) < 1e-5 for v in d), (where, layer, d, want)
                assert abs(sum(metrics["actor/rep_loss"]) - want.mean().item()) < 1e-5, (where, metrics)
                runs += 1
        other = dict(meta_proj, rank=RANK + 1)
        try:
            run_teacher(workers, rollout, positions="all", layers="all", remove_padding=True, dynamic=False,
                        toksel_proj=other)
        except RuntimeError as err:
            assert "compute_rm_score" in str(err), err
        else:
            raise AssertionError("compute_rm_score accepted another rank than its own")
    print(f"ok projection data path: teacher worker -> batch.union -> update_policy ({runs} runs, packed/padded, "
          "plain/dynamic) gives the exact projected per-layer loss; a driver rank other than the worker's fails")
