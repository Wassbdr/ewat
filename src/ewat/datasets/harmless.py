"""Harmless-drift episodes CONSTRUCTED from RCAEval normal periods.

RCAEval has no labelled harmless change, so these episodes are built, not
observed. What is real: every value before the change comes from the
pre-injection period of one RCAEval case (measured on the running system).
What is constructed:

* the period is extended by its own mirror image (``x[0..L-1]`` then
  ``x[L-1..0]``) so the episode is long enough; no fault data is used;
* from ``drift_start`` on, one documented transform is applied:

``drift_diurnal_load``
    Load swing on every service, ``load × (1 + a·sin²(π·t/p))`` with
    ``|a|`` in 0.3-0.6 (up or down) and ``p`` 1.5-3 times the remaining
    length. cpu follows with exponent 0.8, diskio and socket 0.5, error
    counts 1.0; mem moves by 4 % and latency by 5 % of the load change.
``drift_rolling_deploy``
    Services restart one after another (2-3 steps apart). Per service: mem
    falls to 55-70 % and refills in 4 steps, cpu is 1.5-2.5x for two steps,
    latency 1.3-1.8x for one step; then cpu, mem and latency settle within
    ±10 % of the old level.
``drift_config_change``
    Level shift on 1-3 services, no transient: mem ±10-25 %, cpu ±10-20 %,
    socket ±20-40 %.

Fault episodes are the RCAEval cases unchanged (resampled to 10 s).
"""

from __future__ import annotations

import numpy as np

from ewat.datasets.rcaeval import FEATURES, STEP_SECONDS, Case
from ewat.synthetic.generator import Episode

HARMLESS = ["drift_diurnal_load", "drift_rolling_deploy", "drift_config_change"]
FAULTS = ["cpu", "mem", "disk", "delay", "loss", "socket"]
MAX_STEPS = 72  # at most 12 min of normal period and 12 min of fault per episode

_F = {f: i for i, f in enumerate(FEATURES)}
_LAT = (_F["latency"], _F["latency50"])


def fault_episode(case: Case) -> Episode:
    lo = max(0, case.inject_step - MAX_STEPS)
    hi = min(case.signal.shape[0], case.inject_step + MAX_STEPS)
    x = case.signal[lo:hi]
    k = case.inject_step - lo
    return Episode(
        signal=x,
        adjacency=None,
        phase=np.array(["normal"] * k + ["fault"] * (len(x) - k)),
        scenario=case.fault,
        seed=case.rep,
        drift_start=k,
        fault_start=k,
        target=case.service,
        params={"case": case.name},
        drift_kind="",
        step_seconds=STEP_SECONDS,
        source=case.group,
    )


def harmless_episode(case: Case, kind: str, seed: int = 0) -> Episode:
    if kind not in HARMLESS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {HARMLESS}")
    rng = np.random.default_rng([seed, case.rep, HARMLESS.index(kind), _stable(case.name)])
    normal = case.signal[max(0, case.inject_step - MAX_STEPS) : case.inject_step]
    x = np.concatenate([normal, normal[::-1]]).astype(np.float64)
    T, n, _ = x.shape
    L = len(normal)
    start = int(rng.integers(max(L // 2, 18), L - 3))
    t = np.arange(T)
    after = (t >= start).astype(np.float64)
    params: dict = {"case": case.name, "constructed": True}

    if kind == "drift_diurnal_load":
        amp = float(rng.uniform(0.3, 0.6)) * float(rng.choice([-1.0, 1.0]))
        period = float(rng.uniform(1.5, 3.0)) * (T - start)
        load = 1.0 + amp * np.sin(np.pi * np.clip(t - start + 1, 0, None) / period) ** 2
        g = load[:, None]
        x[..., _F["load"]] *= g
        x[..., _F["error"]] *= g
        x[..., _F["cpu"]] *= g**0.8
        x[..., _F["diskio"]] *= g**0.5
        x[..., _F["socket"]] *= g**0.5
        x[..., _F["mem"]] *= 1.0 + 0.04 * (g - 1.0)
        for j in _LAT:
            x[..., j] *= 1.0 + 0.05 * (g - 1.0)
        params.update(amplitude=amp, period_steps=period)
    elif kind == "drift_rolling_deploy":
        gap = int(rng.integers(2, 4))
        for rank, k in enumerate(rng.permutation(n)):
            t0 = start + rank * gap
            if t0 >= T:
                break
            on = (t >= t0).astype(np.float64)
            refill = np.clip((t - t0) / 4.0, 0.0, 1.0)
            new, drop = float(rng.uniform(0.9, 1.1)), float(rng.uniform(0.55, 0.70))
            x[:, k, _F["mem"]] *= 1.0 + on * (drop + (new - drop) * refill - 1.0)
            warm = ((t >= t0) & (t < t0 + 2)).astype(np.float64)
            x[:, k, _F["cpu"]] *= 1.0 + warm * float(rng.uniform(0.5, 1.5))
            x[:, k, _F["cpu"]] *= 1.0 + on * float(rng.uniform(-0.1, 0.1))
            blip = (t == t0).astype(np.float64) * float(rng.uniform(0.3, 0.8))
            settle = on * float(rng.uniform(-0.1, 0.1))
            for j in _LAT:
                x[:, k, j] *= 1.0 + blip + settle
        params.update(gap_steps=gap)
    else:
        changed = rng.choice(n, size=int(rng.integers(1, 4)), replace=False)
        for k in changed:
            for f, lo, hi in (("mem", 0.10, 0.25), ("cpu", 0.10, 0.20), ("socket", 0.20, 0.40)):
                sign = float(rng.choice([-1.0, 1.0]))
                x[:, k, _F[f]] *= 1.0 + after * float(rng.uniform(lo, hi)) * sign
        params.update(services=[case.services[k] for k in changed])

    return Episode(
        signal=x.astype(np.float32),
        adjacency=None,
        phase=np.array(["normal"] * start + ["drift"] * (T - start)),
        scenario=kind,
        seed=case.rep,
        drift_start=start,
        fault_start=None,
        target=None,
        params=params,
        drift_kind=kind,
        step_seconds=STEP_SECONDS,
        source=case.group,
    )


def _stable(name: str) -> int:
    return sum((i + 1) * ord(c) for i, c in enumerate(name)) % (2**31)


# Split by injection run (the trailing index of a case name): the same
# (service, fault) pair appears in every part, measured in a different run.
SPLIT = {
    "re1": {"train": (1, 2), "dev": (3,), "heldout": (4, 5)},
    "re2": {"train": (1,), "dev": (2,), "heldout": (3,)},
}


def split_cases(cases: list[Case]) -> dict[str, list[Case]]:
    out: dict[str, list[Case]] = {"train": [], "dev": [], "heldout": []}
    for c in cases:
        for part, reps in SPLIT[c.group[:3]].items():
            if c.rep in reps:
                out[part].append(c)
    return out


def episodes(cases: list[Case]) -> list[Episode]:
    """Each case gives its fault episode and one constructed episode per harmless kind."""
    out = [fault_episode(c) for c in cases]
    out += [harmless_episode(c, k) for c in cases for k in HARMLESS]
    return out
