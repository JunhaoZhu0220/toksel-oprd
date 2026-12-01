"""CPU self-check of TokSel-OPRD's selection rules inside a patched OPRD source tree.

    cd <oprd_src>/verl && PYTHONPATH=$PWD UPSTREAM=<unmodified OPRD> python <repository>/token_selection/check.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # a CPU check, also when check_oprd_src runs it on a GPU node

import torch  # noqa: E402
import verl  # noqa: E402

import toksel_check_gap as gap  # noqa: E402
import toksel_check_projection as proj  # noqa: E402
import toksel_check_rules as rules  # noqa: E402
import toksel_check_seed as seed  # noqa: E402
from toksel_check_common import fake_batch, load_upstream_workers, use_padding_functions_on_cpu  # noqa: E402
from verl.utils import toksel_positions as tp  # noqa: E402


def main() -> None:
    assert "/oprd_src/" in verl.__file__, f"patched copy not on the path: verl from {verl.__file__}"
    assert not torch.cuda.is_available(), "the check must run on the CPU"
    use_padding_functions_on_cpu()
    # TOKSEL_SEED: the job's own value must parse (as every process of the run parses it); the checks below run
    # without it and set their own (toksel_check_seed.with_seed).
    job_seed = tp.env_seed()
    os.environ.pop(tp.TOKSEL_SEED_ENV, None)
    # TOKSEL_PROJ_FILE / TOKSEL_PROJ_RANK: likewise the job's projection must load (as every process of the run loads
    # it); the checks below run without it and set their own (toksel_check_projection.projection_env). Job starts run
    # this file with the run's environment.
    from verl.utils import toksel_projection as tproj

    job_proj = tproj.projection_meta(tproj.env_projection())
    os.environ.pop(tproj.ENV_FILE, None)
    os.environ.pop(tproj.ENV_RANK, None)
    response_mask, hidden = fake_batch()
    rules.check_draw()
    rules.check_stride()
    rules.check_teacher_actor_match(response_mask, hidden, "random_k")
    rules.check_teacher_actor_match(response_mask, hidden, "stride_k")
    rules.check_entropy_selection()
    rules.check_chunked_entropy()
    rules.check_entropy_alignment()
    rules.check_entropy_k_teacher_actor_match(response_mask, hidden)
    rules.check_entropy_k_guard(response_mask, hidden)
    gap.check_gap_selection()
    gap.check_gap_scores(hidden)
    gap.check_gap_student_forward()
    gap.check_gap_teacher_actor_match(response_mask, hidden)
    rules.check_other_modes_unchanged(response_mask, hidden)
    seed.check_seed_parse()
    seed.check_seed_draws(hidden)
    seed.check_seed_channel()
    seed.check_seed_launcher()
    seed.check_seed_patched_sources()
    proj.check_projection_unset_unchanged(response_mask, hidden)
    proj.check_projection_extract(response_mask, hidden)
    proj.check_projection_loss(response_mask, hidden)
    proj.check_projection_driver_and_sources(Path(verl.__file__).parents[1])
    print(f"token_selection/check.py: this job's TOKSEL_SEED is {job_seed}, its projection {job_proj}")

    if os.environ.get("TOKSEL_FULL_CHECK") != "1":
        print("token_selection/check.py: unit checks passed (TOKSEL_FULL_CHECK=1 adds the worker and data-path checks)")
        return
    import toksel_check_workers as workers_checks
    from verl.workers import fsdp_workers

    upstream_workers = load_upstream_workers()
    workers_checks.check_teacher_worker(fsdp_workers, upstream_workers)
    workers_checks.check_data_path(fsdp_workers)
    workers_checks.check_data_path_guard(fsdp_workers)
    gap.check_gap_actor_rep_forward()
    gap.check_gap_teacher_worker(fsdp_workers, upstream_workers)
    gap.check_gap_data_path(fsdp_workers)
    seed.check_seed_fresh_process()
    seed.check_seed_config()
    seed.check_seed_sampler()
    seed.check_seed_data_path(fsdp_workers)
    proj.check_projection_data_path(fsdp_workers)


if __name__ == "__main__":
    main()
