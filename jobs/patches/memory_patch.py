"""Return the CUDA cache to the GPU after the teacher forward and the actor update.

    python jobs/patches/memory_patch.py <oprd_src dir>
"""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

CALL = "aggressive_empty_cache(force_sync=True)  # TokSel-OPRD (memory_patch.py)\n"
EDITS = (
    # update_actor: after its metrics are packed, before the optional offload and the return.
    ('            output = DataProto(meta_info={"metrics": metrics})\n',
     '            output = DataProto(meta_info={"metrics": metrics})\n            ' + CALL),
    # compute_rm_score: before its return.
    ("        # Keep on GPU to avoid expensive CPU-GPU transfer for large top-k data\n"
     "        # output = output.to(\"cpu\")\n"
     "        return output\n",
     "        # Keep on GPU to avoid expensive CPU-GPU transfer for large top-k data\n"
     "        # output = output.to(\"cpu\")\n"
     "        " + CALL +
     "        return output\n"),
)


def main(src: Path) -> None:
    path = src / "verl" / "verl" / "workers" / "fsdp_workers.py"
    text = path.read_text()
    if "from verl.utils.memory_utils import aggressive_empty_cache" not in text:
        raise SystemExit(f"memory_patch: {path} does not import aggressive_empty_cache")
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"memory_patch: anchor found {text.count(old)} times in {path}, need 1: {old[:60]!r}")
        text = text.replace(old, new)
    path.write_text(text)
    py_compile.compile(str(path), doraise=True)
    print(f"memory_patch: cache released after compute_rm_score and update_actor in {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
