"""Benchmark suites: seeded synthetic episodes and RCAEval RE1/RE2."""

from __future__ import annotations

from ewat.bench.runner import Suite
from ewat.synthetic.generator import FAULT_TYPES, HARMLESS_DRIFTS, SCENARIOS, generate_episode

TRAIN_SEED0, DEV_SEED0, HELDOUT_SEED0 = 10_000, 20_000, 0
# Chosen on dev: fewer training episodes than the synthetic set, longer runs did not help.
RCAEVAL_TRAIN_ITERS = 800


def synthetic(n_train: int = 60, n_dev: int = 20, n_heldout: int = 50) -> Suite:
    def make(seed0: int, n: int):
        return [generate_episode(s, seed0 + i) for s in SCENARIOS for i in range(n)]

    return Suite(
        name="synthetic",
        train=make(TRAIN_SEED0, n_train),
        dev=make(DEV_SEED0, n_dev),
        heldout=make(HELDOUT_SEED0, n_heldout),
        harmless=tuple(HARMLESS_DRIFTS),
        faults=tuple(FAULT_TYPES),
        note=(
            f"generated; train seeds {TRAIN_SEED0}+, dev seeds {DEV_SEED0}+, "
            f"held-out seeds {HELDOUT_SEED0}..{HELDOUT_SEED0 + n_heldout - 1} per scenario"
        ),
    )


def rcaeval(groups: list[str] | None = None, root=None) -> list[Suite]:
    """One suite per RCAEval group (each has its own services)."""
    from ewat.datasets import harmless as h
    from ewat.datasets import rcaeval as r

    out = []
    for g in groups or r.GROUPS:
        parts = h.split_cases(r.load_group(g, root))
        faults = tuple(f for f in h.FAULTS if any(c.fault == f for c in parts["train"]))
        out.append(
            Suite(
                name=g,
                train=h.episodes(parts["train"]),
                dev=h.episodes(parts["dev"]),
                heldout=h.episodes(parts["heldout"]),
                harmless=tuple(h.HARMLESS),
                faults=faults,
                note="faults: RCAEval cases; harmless drift: constructed from their normal periods",
                config={"train_iters": RCAEVAL_TRAIN_ITERS},
            )
        )
    return out
