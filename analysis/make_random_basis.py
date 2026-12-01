"""Write a random orthonormal basis file shaped like another one, with another seed: the seed-1 random-projection
arm draws its own basis, as random_k draws other positions under another TOKSEL_SEED.

    python analysis/make_random_basis.py --like DIR/basis_random.pt --seed 1 --out DIR/basis_random_seed1.pt
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "token_selection"))
import projection_basis as pb  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--like", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; refusing to overwrite a basis file")
    like = pb.load_basis(args.like)
    n_layers, d, r_max = like["basis"].shape
    basis = pb.random_orthonormal(n_layers, d, r_max, args.seed)
    digest = pb.save_basis(args.out, kind="random", basis=basis, eigvals=None, mean=None, layers=like["layers"],
                           source={"like": args.like, "seed": args.seed}, seed=args.seed)
    print(f"wrote {args.out}: random, seed {args.seed}, {n_layers} x {d} x {r_max}, sha256 {digest}")


if __name__ == "__main__":
    main()
