"""The 11 configurations of the report, in its table order. Seed 1's run appends SEED1 to the run name."""

from __future__ import annotations

SEED1 = "-seed1"
CONFIGS = (  # (label, budget, seed-0 run name)
    ("Suffix", "K=512", "toksel-suffix-k512-b32-g1-s60"),
    ("Prefix", "K=512", "toksel-prefix-k512-b32-g1-s60"),
    ("Random", "K=512", "toksel-random-k512-b32-g1-s60"),
    ("Stride", "K=512", "toksel-stride-k512-b32-g1-s60"),
    ("Teacher entropy", "K=512", "toksel-entropy-k512-b32-g1-s60"),
    ("Gap (MSE)", "K=512", "toksel-gapmse-k512-b32-g1-s60"),
    ("Gap (cosine)", "K=512", "toksel-gapcos-k512-b32-g1-s60"),
    ("Suffix (OPRD)", "K=2000", "toksel-suffix-k2000-b32-g1-s60"),
    ("Teacher PCA", "r=140", "toksel-tpca-r140-b32-g1-s60"),
    ("Gap PCA", "r=140", "toksel-gpca-r140-b32-g1-s60"),
    ("Random projection", "r=140", "toksel-rproj-r140-b32-g1-s60"),
)
