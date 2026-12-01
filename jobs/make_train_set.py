"""DAPO-Math-17k without the problems that repeat a test problem (jobs/oprd_suffix.slurm TRAIN_SET=dapo_no_test).

    python jobs/make_train_set.py dapo <out.parquet>
"""

import os
import re
import sys
from pathlib import Path

import pandas as pd

DATASETS = Path(os.environ["UPSTREAM"]) / "datasets"
SOURCES = {"dapo": DATASETS / "dapo-math-17k.parquet"}
TESTS = ["MATH-500", "AIME24", "AIME25", "AIMO"]


def key(prompt) -> str:
    text = str(prompt[0]["content"])
    text = re.sub(r"Please reason step by step.*$", "", text, flags=re.S)  # MATH and test prompts
    text = re.sub(r"^Solve the following math problem step by step\..*?\n\n", "", text, flags=re.S)  # DAPO
    text = re.sub(r"Remember to put your answer.*$", "", text, flags=re.S)  # DAPO
    return re.sub(r"\s+", " ", text).strip().lower()[:200]


def main(source: str, out: str) -> None:
    train = pd.read_parquet(SOURCES[source])
    seen = {key(p) for t in TESTS for p in pd.read_parquet(DATASETS / "test_data" / t / "test.parquet")["prompt"]}
    keep = train[[key(p) not in seen for p in train["prompt"]]]
    print(f"{source}: {len(train)} problems, {len(train) - len(keep)} also in {'/'.join(TESTS)} removed, "
          f"{len(keep)} kept")
    tmp = Path(f"{out}.tmp{os.getpid()}")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    keep.reset_index(drop=True).to_parquet(tmp)
    os.replace(tmp, out)  # atomic, so jobs starting together never read a partial file


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
