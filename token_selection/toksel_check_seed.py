"""Checks of TOKSEL_SEED (definition in positions.py; the entry point is token_selection/check.py)."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch
from omegaconf import OmegaConf
from verl.utils import rep_distillation as rd
from verl.utils import toksel_positions as tp

from toksel_check_common import (
    ABSENT,
    D,
    K,
    L,
    LENGTHS,
    PROMPT,
    T,
    left_aligned,
    mask_rows,
)

HERE = Path(__file__).resolve().parent

# random_k's draws before TOKSEL_SEED existed (positions.py before the seed was added): sha256 over
# repr((n, random_indices(n, k))) for these n. Unset, the draws must still be exactly these.
GOLDEN = (
    (64, range(0, 8001, 7), "755fc10f7beb8abe452291e014c1f7dffe6b3010109f69344e3b067d7dab5ebd"),
    (512, range(0, 20001, 61), "e785835f1bca0d1884a5b06052a70fadd3269139d432654d611c36e8e9599470"),
    (2000, range(0, 20001, 211), "0c2269253899575f5c38efafbc82918e8f66088a3173b202cb54cb40f8a35e5c"),
)
GOLDEN_EXAMPLES = {(10, 4): (3, 6, 7, 9), (4000, 8): (154, 584, 760, 1354, 1889, 3084, 3225, 3622)}


@contextlib.contextmanager
def with_seed(value: str | None):
    """TOKSEL_SEED=value in this process's environment (None = unset) for the block."""
    saved = os.environ.get(tp.TOKSEL_SEED_ENV)
    if value is None:
        os.environ.pop(tp.TOKSEL_SEED_ENV, None)
    else:
        os.environ[tp.TOKSEL_SEED_ENV] = value
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(tp.TOKSEL_SEED_ENV, None)
        else:
            os.environ[tp.TOKSEL_SEED_ENV] = saved


def expect_error(fn, error: type[BaseException], what: str, match: str = "") -> None:
    try:
        fn()
    except error as e:
        assert match in str(e), (what, str(e))
        return
    raise AssertionError(f"{what}: no {error.__name__}")


def draws_digest(k: int, ns, seed: int | None) -> str:
    h = hashlib.sha256()
    for n in ns:
        h.update(repr((n, tp.random_indices(n, k, seed))).encode())
    return h.hexdigest()


def check_seed_parse() -> None:
    with with_seed(None):
        assert tp.env_seed() is None
    with with_seed(""):
        assert tp.env_seed() is None
    for good in ("1", "7", "123456", str(tp.TOKSEL_SEED_MAX)):
        with with_seed(good):
            assert tp.env_seed() == int(good)
    for bad in ("0", "-1", "01", "+1", " 1", "1 ", "1.0", "1e3", "1_0", "abc", str(tp.TOKSEL_SEED_MAX + 1)):
        with with_seed(bad):
            expect_error(tp.env_seed, ValueError, f"TOKSEL_SEED={bad!r}")
    print("TOKSEL_SEED parsing check: unset/empty = None, 1..2^31-1 accepted, 0 / signs / spaces / leading zeros / "
          "non-integers refused")


def check_seed_draws(hidden: tuple[torch.Tensor, ...]) -> None:
    # Unset: exactly the draws from before TOKSEL_SEED.
    for k, ns, want in GOLDEN:
        assert draws_digest(k, ns, None) == want, f"unseeded random_k draws changed (k={k})"
    for (n, k), want in GOLDEN_EXAMPLES.items():
        assert tp.random_indices(n, k) == tp.random_indices(n, k, None) == want, (n, k)
    response_mask = left_aligned(LENGTHS, T)
    with with_seed(None):
        unseeded = tp.random_position_mask(response_mask, K)
    assert mask_rows(unseeded) == [list(tp.random_indices(n, K)) for n in LENGTHS]

    # Seeded: valid, deterministic, uniform, different from unseeded and between seeds.
    for seed in (1, 2, 99):
        for n in (0, 1, K - 1, K, K + 1, 50, 4_000):
            idx = tp.random_indices(n, K, seed)
            assert len(idx) == min(n, K) and list(idx) == sorted(set(idx)) and all(0 <= i < n for i in idx), (n, idx)
            assert tp.random_indices.__wrapped__(n, K, seed) == idx, "seeded draw is not deterministic"
        rel = [i / n for n in range(2_000, 10_000, 7) for i in tp.random_indices(n, 64, seed)]
        mean, tail = sum(rel) / len(rel), sum(r >= 0.75 for r in rel) / len(rel)
        assert abs(mean - 0.5) < 0.01 and abs(tail - 0.25) < 0.01, (seed, mean, tail)
    for k in (64, 512):
        ns = range(2 * k, 2 * k + 3_000, 13)  # n close to k could draw the same set by chance
        same_as_unseeded = sum(tp.random_indices(n, k, 1) == tp.random_indices(n, k) for n in ns)
        same_across_seeds = sum(tp.random_indices(n, k, 1) == tp.random_indices(n, k, 2) for n in ns)
        assert same_as_unseeded == 0 and same_across_seeds == 0, (k, same_as_unseeded, same_across_seeds)
        overlap = sum(len(set(tp.random_indices(n, k, 1)) & set(tp.random_indices(n, k))) for n in ns)
        expected = sum(k * k / n for n in ns)  # two independent uniform draws share k^2/n positions on average
        assert abs(overlap / expected - 1) < 0.05, (k, overlap, expected)
    with with_seed("1"):
        seeded = tp.random_position_mask(response_mask, K)
    assert mask_rows(seeded) == [list(tp.random_indices(n, K, 1)) for n in LENGTHS]
    assert not torch.equal(seeded, unseeded), "seed 1 picks the same positions as unseeded on the check batch"

    # stride_k ignores the seed; the teacher's extraction and the actor's compaction draw the same seeded positions.
    with with_seed(None):
        stride_unset = rd.build_rep_distillation_position_mask(response_mask, "stride_k", last_k=K)
        teacher_unseeded = rd.extract_teacher_response_hidden_repr(hidden, response_mask, "random_k", "all", last_k=K)
    for seed in ("1", "3"):
        with with_seed(seed):
            assert torch.equal(rd.build_rep_distillation_position_mask(response_mask, "stride_k", last_k=K),
                               stride_unset)
            teacher = rd.extract_teacher_response_hidden_repr(hidden, response_mask, "random_k", "all", last_k=K)
            packed_path = rd.hidden_states_tuple_to_response_repr(hidden, response_mask, "random_k", "all", last_k=K)
            full = rd.hidden_states_tuple_to_response_repr(hidden, response_mask, "random_k", "all", last_k=K,
                                                           compact=False)
            student, _ = rd.compact_response_repr_by_positions(full, response_mask, "random_k", last_k=K)
        assert torch.equal(teacher, packed_path) and torch.equal(teacher, student), seed
        for b, n in enumerate(LENGTHS):
            idx = torch.tensor(tp.random_indices(n, K, int(seed)))
            for layer in range(L):
                assert torch.equal(teacher[b, layer, :len(idx)], hidden[layer + 1][b, PROMPT + idx]), (seed, b)
        assert not torch.equal(teacher, teacher_unseeded), seed
    print("TOKSEL_SEED random_k check: unseeded draws = the golden draws from before the seed; seeded draws valid, "
          "deterministic, uniform, never equal to unseeded or "
          "another seed's (overlap at chance); teacher extraction = actor compaction under a seed; stride_k unchanged")


def check_seed_fresh_process() -> None:
    """The seeded draws in a fresh process with another Python hash seed (the draw must not use Python's hash, which
    is randomized per process): what a Ray worker started elsewhere computes. The module is loaded from its file, as
    verl would (without verl's slow package import)."""
    code = ("import hashlib, importlib.util, sys; "
            "spec = importlib.util.spec_from_file_location('tp', sys.argv[1]); tp = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(tp); "
            "digest = lambda s: hashlib.sha256(b''.join(repr((n, tp.random_indices(n, 512, s))).encode() "
            "for n in range(0, 20001, 61))).hexdigest(); "
            "print(digest(tp.env_seed()), digest(2))")
    env = {**os.environ, "TOKSEL_SEED": "1", "PYTHONHASHSEED": "12345"}
    out = subprocess.run([sys.executable, "-c", code, tp.__file__], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    want = [draws_digest(512, range(0, 20001, 61), seed) for seed in (1, 2)]
    assert out.stdout.split() == want, (out.stdout, want)
    print("TOKSEL_SEED fresh-process check: seeds 1 (from TOKSEL_SEED) and 2 draw the same random_k positions in a new "
          "process with another Python hash seed")


def check_seed_channel() -> None:
    # check_seed: the worker's own seed against the driver's.
    with with_seed(None):
        assert tp.check_seed({}, "w", required=False) is None
        assert tp.check_seed({"toksel_seed": None}, "w", required=True) is None
        expect_error(lambda: tp.check_seed({}, "w", required=True), RuntimeError, "no seed, required", "sent no")
        expect_error(lambda: tp.check_seed({"toksel_seed": 1}, "w", required=False), RuntimeError,
                     "driver 1, worker unset", "mismatch")
    with with_seed("1"):
        assert tp.check_seed({"toksel_seed": 1}, "w", required=True) == 1
        assert tp.check_seed({}, "w", required=False) == 1
        for driver in (None, 2, "1"):
            expect_error(lambda: tp.check_seed({"toksel_seed": driver}, "w", required=False), RuntimeError,
                         f"driver {driver!r}, worker 1", "mismatch")
        expect_error(lambda: tp.check_seed({}, "w", required=True), RuntimeError, "no seed, required", "sent no")

    # seed_meta: the driver's config must carry its seed.
    def config(rollout_seed=ABSENT, data_seed=None, shuffle=False):
        rollout = {} if rollout_seed is ABSENT else {"seed": rollout_seed}
        return OmegaConf.create({"actor_rollout_ref": {"rollout": rollout},
                                 "data": {"seed": data_seed, "shuffle": shuffle}})

    with with_seed(None):
        assert tp.seed_meta(config()) is None and tp.seed_meta(config(rollout_seed=0)) is None
        expect_error(lambda: tp.seed_meta(config(rollout_seed=1)), RuntimeError, "unset env, rollout seed 1")
    with with_seed("5"):
        assert tp.seed_meta(config(rollout_seed=5, data_seed=5, shuffle=True)) == 5
        for bad in (config(), config(rollout_seed=5, data_seed=5, shuffle=False),
                    config(rollout_seed=4, data_seed=5, shuffle=True), config(rollout_seed=5, data_seed=None,
                                                                              shuffle=True)):
            expect_error(lambda: tp.seed_meta(bad), RuntimeError, f"env 5, config {OmegaConf.to_container(bad)}")

    # rollout_gen_seed: upstream's gen_dp_rank + 1000 without a seed, disjoint streams per seed.
    with with_seed(None):
        assert [tp.rollout_gen_seed(dp, 0) for dp in range(4)] == [1000, 1001, 1002, 1003]
        assert tp.rollout_gen_seed(2, None) == 1002
        expect_error(lambda: tp.rollout_gen_seed(0, 1), RuntimeError, "config seed 1, env unset")
    streams = set()
    for seed in (None, "1", "2", "3"):
        with with_seed(seed):
            streams |= {tp.rollout_gen_seed(dp, int(seed or 0)) for dp in range(8)}
    assert len(streams) == 32 and max(streams) == 3 * tp.GEN_SEED_STRIDE + 1007, sorted(streams)
    with with_seed("1"):
        assert tp.rollout_gen_seed(0, 1) == 101_000
        expect_error(lambda: tp.rollout_gen_seed(0, 0), RuntimeError, "config seed 0, env 1")
        expect_error(lambda: tp.rollout_gen_seed(0, 2), RuntimeError, "config seed 2, env 1")

    # check_resume_seed: a checkpoint of another seed is refused.
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "checkpoints"
        tp.check_resume_seed(str(ckpt), None, resumed=True)  # a run from before the marker: unset
        expect_error(lambda: tp.check_resume_seed(str(ckpt), 1, resumed=True), RuntimeError, "no marker, seed 1")
        tp.check_resume_seed(str(ckpt), 1, resumed=False)
        assert (ckpt / tp.TOKSEL_SEED_MARKER).read_text() == "1\n"
        tp.check_resume_seed(str(ckpt), 1, resumed=True)
        for other in (None, 2):
            expect_error(lambda: tp.check_resume_seed(str(ckpt), other, resumed=True), RuntimeError,
                         f"marker 1, seed {other}")
        tp.check_resume_seed(str(ckpt), None, resumed=False)  # started again from scratch: the marker follows
        assert (ckpt / tp.TOKSEL_SEED_MARKER).read_text() == "none\n"
        tp.check_resume_seed(str(ckpt), None, resumed=True)
    print("TOKSEL_SEED channel check: check_seed (match, mismatch, missing), seed_meta (config vs env), "
          "rollout_gen_seed (upstream's 1000 + dp rank unseeded, disjoint streams per seed, config vs env), "
          "check_resume_seed OK")


def load_apply_patch() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("toksel_apply_patch", HERE / "apply_patch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launcher_args(text: str) -> list[str]:
    """The arguments the launcher passes to main_ppo, expanded by bash (unset variables expand to nothing)."""
    lines = text.splitlines(keepends=True)
    start = [i for i, line in enumerate(lines) if re.fullmatch(r"(exec )?python3 -m verl\.trainer\.main_ppo \\\n", line)]
    assert len(start) == 1, start
    end = start[0]
    while lines[end].endswith("\\\n"):
        end += 1
    block = re.sub(r"^(exec )?python3 -m verl\.trainer\.main_ppo", "printf '%s\\n'", "".join(lines[start[0]:end + 1]))
    # The block's one arithmetic expansion, $((MINI_BATCH_SIZE * PARALLEL_SIZE)), needs numbers.
    env = {"PATH": os.environ["PATH"], "MINI_BATCH_SIZE": "8", "PARALLEL_SIZE": "1"}
    out = subprocess.run(["bash", "-c", block], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and not out.stderr, out.stderr
    return out.stdout.splitlines()


def check_seed_launcher() -> None:
    patch = load_apply_patch()
    upstream_text = (Path(os.environ["UPSTREAM"]) / "on_policy_distillation.sh").read_text()
    texts = {}
    with tempfile.TemporaryDirectory() as tmp:
        for seed in (None, "4", "1234"):
            path = Path(tmp) / f"launcher_{seed}.sh"
            path.write_text(upstream_text)
            with with_seed(seed):
                patch.patch_launcher(path)
            texts[seed] = path.read_text()
        for bad in ("0", "x"):
            path.write_text(upstream_text)
            with with_seed(bad):
                expect_error(lambda: patch.patch_launcher(path), ValueError, f"TOKSEL_SEED={bad!r} at prepare time")
    # Unset: the launcher is the one from before TOKSEL_SEED (upstream plus the two TokSel knob lines), byte for byte.
    knobs = ("    ${TOKSEL_ENTROPY_K_MAX_NORM:++reward_model.toksel_entropy_k_max_norm=$TOKSEL_ENTROPY_K_MAX_NORM} \\\n"
             "    ${TOKSEL_GAP_METRIC:++reward_model.toksel_gap_metric=$TOKSEL_GAP_METRIC} \\\n")
    assert texts[None].count(knobs) == 1 and texts[None].replace(knobs, "") == upstream_text
    assert upstream_text.count(patch.SHUFFLE_LINE) == 1
    for seed in ("4", "1234"):
        assert texts[seed] == texts[None].replace(patch.SHUFFLE_LINE, patch.seeded_shuffle_line(int(seed)))
    # Expanded: unset gives upstream's arguments exactly; a seed replaces data.shuffle=False by its three overrides
    # (the value is in the file, so the expansion does not depend on TOKSEL_SEED at launch time).
    upstream_args, unset_args = launcher_args(upstream_text), launcher_args(texts[None])
    assert unset_args == upstream_args and upstream_args.count("data.shuffle=False") == 1, unset_args
    i = upstream_args.index("data.shuffle=False")
    for seed in ("4", "1234"):
        want = upstream_args[:i] + ["data.shuffle=True", f"data.seed={seed}",
                                    f"+actor_rollout_ref.rollout.seed={seed}"] + upstream_args[i + 1:]
        assert launcher_args(texts[seed]) == want, launcher_args(texts[seed])
    print(f"TOKSEL_SEED launcher check: unset = the launcher before the seed byte for byte, and {len(upstream_args)} "
          "arguments identical to upstream's; TOKSEL_SEED=4 / 1234 replace only data.shuffle=False by data.shuffle=True "
          "data.seed=<s> +actor_rollout_ref.rollout.seed=<s>; bad values fail at prepare time")


def compose_trainer_config(overrides: list[str]):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    import verl

    config_dir = str(Path(verl.__file__).resolve().parent / "trainer" / "config")
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        return compose(config_name="ppo_trainer", overrides=["actor_rollout_ref.rollout.name=vllm", *overrides])


def load_upstream_rollout_config() -> types.ModuleType:
    path = Path(os.environ["UPSTREAM"]) / "verl" / "verl" / "workers" / "config" / "rollout.py"
    spec = importlib.util.spec_from_file_location("upstream_rollout_config", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_seed_config() -> None:
    from hydra.errors import ConfigCompositionException
    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.config import RolloutConfig

    patch = load_apply_patch()
    seeded_overrides = patch.seeded_shuffle_line(5).strip(" \\\n").split(" ")
    unset = compose_trainer_config(["data.shuffle=False"])
    seeded = compose_trainer_config(seeded_overrides)
    assert "seed" not in unset.actor_rollout_ref.rollout and unset.data.seed is None and unset.data.shuffle is False
    assert seeded.actor_rollout_ref.rollout.seed == 5 and seeded.data.seed == 5 and seeded.data.shuffle is True
    unset_rollout = omega_conf_to_dataclass(unset.actor_rollout_ref.rollout)
    seeded_rollout = omega_conf_to_dataclass(seeded.actor_rollout_ref.rollout)
    assert isinstance(seeded_rollout, RolloutConfig) and seeded_rollout.seed == 5 and unset_rollout.seed == 0
    assert seeded_rollout.get("seed", 0) == 5 and unset_rollout.get("seed", 0) == 0  # vllm_rollout_spmd's read
    # The + is needed (rollout.yaml has no seed), and upstream's RolloutConfig refuses the key.
    expect_error(lambda: compose_trainer_config(["actor_rollout_ref.rollout.seed=5"]), ConfigCompositionException,
                 "rollout.seed without +")
    upstream = load_upstream_rollout_config()
    expect_error(lambda: upstream.RolloutConfig(name="vllm", seed=5), TypeError, "upstream RolloutConfig(seed=5)")
    with with_seed(None):
        assert tp.seed_meta(unset) is None
        expect_error(lambda: tp.seed_meta(seeded), RuntimeError, "seeded config, env unset")
    with with_seed("5"):
        assert tp.seed_meta(seeded) == 5
        expect_error(lambda: tp.seed_meta(unset), RuntimeError, "unset config, env 5")
    with with_seed("6"):
        expect_error(lambda: tp.seed_meta(seeded), RuntimeError, "config 5, env 6")
    print("TOKSEL_SEED config check: Hydra takes the launcher's overrides (the + is required), the patched "
          "RolloutConfig carries seed (0 when unset; upstream's refuses it), seed_meta accepts only the matching env")


def collate_ids(batch: list) -> list:
    return list(batch)


def check_seed_sampler() -> None:
    """main_ppo.create_rl_sampler as the trainer builds it, and StatefulDataLoader's resume with the trainer's
    loader settings (drop_last, a sampler, workers) and its checkpoint (state_dict -> torch.save -> load_state_dict
    into a new loader with a new sampler, as a restarted job builds them)."""
    from torchdata.stateful_dataloader import StatefulDataLoader
    from verl.trainer.main_ppo import create_rl_sampler

    data = list(range(100))  # 12 batches of 8 per epoch, 4 dropped

    def sampler(shuffle: bool, seed: int | None):
        return create_rl_sampler(OmegaConf.create({"sampler": None, "shuffle": shuffle, "seed": seed}), data)

    sequential = list(sampler(False, None))
    first, again, other = list(sampler(True, 1)), list(sampler(True, 1)), list(sampler(True, 2))
    assert sequential == data and sorted(first) == data
    assert first == again and first != sequential and first != other, "seeded order not reproducible or not shuffled"

    def loader(shuffle: bool, seed: int | None, workers: int):
        return StatefulDataLoader(dataset=data, batch_size=8, num_workers=workers, drop_last=True,
                                  collate_fn=collate_ids, sampler=sampler(shuffle, seed))

    results = []
    for shuffle, seed in ((True, 1), (False, None)):
        for workers in (0, 2):
            it = loader(shuffle, seed, workers)
            whole = [b for _ in range(2) for b in it]  # two epochs of one loader, uninterrupted
            assert len(whole) == 24
            if shuffle:
                assert whole[:12] != whole[12:], "both epochs in the same order"
            for stop in (1, 5, 11, 12, 13, 17):
                part, it = [], loader(shuffle, seed, workers)
                state = None
                for _ in range(2):
                    for b in it:
                        part.append(b)
                        if len(part) == stop:
                            state = it.state_dict()
                            break
                    if state is not None:
                        break
                buffer = io.BytesIO()
                torch.save(state, buffer)
                buffer.seek(0)
                resumed = loader(shuffle, seed, workers)
                resumed.load_state_dict(torch.load(buffer, weights_only=False))
                rest = [b for b in resumed]  # the rest of the epoch the checkpoint was in
                ok_epoch = part + rest == whole[:len(part) + len(rest)] and len(part + rest) in (12, 24)
                results.append((shuffle, workers, stop, len(rest), ok_epoch))
                assert ok_epoch or stop > 12, (shuffle, workers, stop, part + rest, whole)
    bad = [r for r in results if not r[4]]
    print("TOKSEL_SEED sampler check: create_rl_sampler's seeded order is reproducible, differs from the sequential "
          "order and from seed 2; StatefulDataLoader resumes the position exactly inside the first epoch (stops at "
          "batch 1, 5, 11, 12 of 12; 0 and 2 workers; shuffled and sequential). "
          + ("Second epoch also exact." if not bad else f"Resumed inside the second epoch (stop, workers, shuffle): "
             f"{[(r[2], r[1], r[0]) for r in bad]} do not continue the uninterrupted order (the new sampler's "
             "generator starts again at the first epoch's permutation; a run of 60 x 32 or 500 x 8 prompts never "
             "leaves DAPO-Math-17k's first epoch)"))


def check_seed_data_path(workers: types.ModuleType) -> None:
    """The patched compute_rm_score -> batch.union -> update_policy with random_k under a seed: the same seeded
    positions on both sides (the exact loss), other positions than unseeded; and the failures on a mismatch."""
    import math

    from verl import DataProto
    from verl.trainer.ppo.metric_utils import compute_rep_distillation_metrics

    from toksel_check_common import (
        LAYER_D, MAX_TOKENS, PROMPT_LENS, RESP_LENS, fake_rollout, run_actor, run_teacher,
    )

    rollout = fake_rollout()
    offset = torch.randn(L + 1, D, generator=torch.Generator().manual_seed(5))
    want = (offset[1:] ** 2).mean(dim=-1)

    def merged(teacher_out, toksel_seed):
        meta = {"temperature": 1.0, "rep_distillation_positions": "random_k", "rep_distillation_layers": "all",
                "rep_distillation_last_k": K, "rep_distillation_first_k": K - 1}
        if toksel_seed is not ABSENT:
            meta["toksel_seed"] = toksel_seed
        batch = DataProto.from_dict(tensors={k: v.clone() for k, v in rollout.items()}, meta_info=meta)
        return batch.union(teacher_out)

    runs = 0
    for remove_padding in (True, False):
        for dynamic in (False, True):
            kw = dict(positions="random_k", layers="all", remove_padding=remove_padding, dynamic=dynamic)
            where = f"remove_padding={remove_padding} dynamic={dynamic}"
            with with_seed(None):
                unseeded = run_teacher(workers, rollout, **kw).batch["teacher_last_hidden_repr"]
            with with_seed("7"):
                teacher_out = run_teacher(workers, rollout, **kw)
                batch = merged(teacher_out, 7)
                metrics = run_actor(batch, offset, positions="random_k", remove_padding=remove_padding,
                                    dynamic=dynamic)
                driver = compute_rep_distillation_metrics(batch)
            reprs = teacher_out.batch["teacher_last_hidden_repr"]
            assert not torch.equal(reprs, unseeded), (where, "seed 7 shipped the unseeded positions")
            micro = len(metrics["actor/rep_loss"])
            assert micro == (math.ceil(sum(PROMPT_LENS + RESP_LENS) / MAX_TOKENS) if dynamic else 3), (where, micro)
            for layer in range(L):
                d = metrics[LAYER_D.format(layer + 1)]
                assert all(abs(v - want[layer].item()) < 1e-5 for v in d), (where, layer, d, want)
            assert driver["rep/toksel_seed"] == 7 and driver["rep/random_k"] == K, driver
            # Mismatches fail loudly: on the teacher worker and on the actor.
            with with_seed("7"):
                expect_error(lambda: run_teacher(workers, rollout, **kw, toksel_seed=8), RuntimeError,
                             f"{where}: teacher env 7, driver 8", "mismatch")
                expect_error(lambda: run_teacher(workers, rollout, **kw, toksel_seed=None), RuntimeError,
                             f"{where}: teacher env 7, driver unset", "mismatch")
                expect_error(lambda: run_teacher(workers, rollout, **kw, toksel_seed=ABSENT), RuntimeError,
                             f"{where}: teacher, random_k without the driver's seed", "sent no")
                expect_error(lambda: run_actor(merged(teacher_out, ABSENT), offset, positions="random_k",
                                               remove_padding=remove_padding, dynamic=dynamic), RuntimeError,
                             f"{where}: actor, random_k without the driver's seed", "sent no")
            with with_seed("8"):
                expect_error(lambda: run_actor(batch, offset, positions="random_k", remove_padding=remove_padding,
                                               dynamic=dynamic), RuntimeError, f"{where}: actor env 8, driver 7",
                             "mismatch")
            with with_seed(None):
                expect_error(lambda: run_teacher(workers, rollout, **kw, toksel_seed=7), RuntimeError,
                             f"{where}: teacher env unset, driver 7", "mismatch")
                # Rules without randomness do not need the driver's seed (a driver from before the patch).
                run_teacher(workers, rollout, positions="last_k", layers="all", remove_padding=remove_padding,
                            dynamic=dynamic, toksel_seed=ABSENT)
                assert "rep/toksel_seed" not in compute_rep_distillation_metrics(merged(teacher_out, None))
            runs += 1
    print(f"TOKSEL_SEED data path check ({runs} runs, packed/padded, plain/dynamic): with TOKSEL_SEED=7 the teacher "
          "worker ships other positions than unseeded and update_policy gives the exact rep loss (same seeded "
          "positions), rep/toksel_seed logged; a seed mismatch or a missing seed fails on the teacher worker and on "
          "the actor")


def check_seed_patched_sources() -> None:
    """The edits that only a GPU job runs: present once each in the patched tree."""
    import verl
    from verl.workers.config import RolloutConfig

    root = Path(verl.__file__).resolve().parent
    edits = {
        "workers/fsdp_workers.py": ("manual_seed(rollout_gen_seed(gen_dp_rank, self.config.rollout.get(\"seed\", 0)))",
                                    "\"compute_rm_score\",\n"),
        "workers/actor/dp_actor.py": ("\"update_policy\",\n",),
        "trainer/ppo/ray_trainer.py": ("toksel_seed = seed_meta(self.config)\n",
                                       "check_resume_seed(self.config.trainer.default_local_dir, toksel_seed, "
                                       "resumed=self.global_steps > 0)\n",
                                       "batch.meta_info[\"toksel_seed\"] = toksel_seed\n"),
    }
    for rel, snippets in edits.items():
        text = (root / rel).read_text()
        for snippet in snippets:
            assert text.count(snippet) == 1, (rel, snippet)
    assert "manual_seed(gen_dp_rank + 1000)" not in (root / "workers/fsdp_workers.py").read_text()
    assert RolloutConfig.__dataclass_fields__["seed"].default == 0
    print("TOKSEL_SEED patched sources check: rollout seed, worker / actor / driver checks and the seed field present")
