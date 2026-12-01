"""Training episodes from your own normal metrics (``ewat fit``).

Input: a normal period exported with :mod:`ewat.io.prometheus`, shape
``(T, services, 8)``. It is cut into slices; each slice gives

* one harmless episode per kind, built with the transforms of
  :mod:`ewat.datasets.harmless` (constructed, documented there);
* one fault episode per template below, unless you pass recorded incidents.

Fault templates (CONSTRUCTED, a starting point until you have incidents), all
on one service picked at random, from the onset to the end of the episode:

``latency``   latency and latency50 x 2-4
``error``     error rate + 5-20 % of the service load, latency x 1.1-1.5
``cpu``       cpu x 1.8-3, latency x 1.2-1.6
``mem_leak``  mem grows linearly to +40-80 % at the end of the episode

A recorded incident is an export plus the step where it starts and its type;
it is used as is, like the RCAEval cases in the benchmark.
"""

from __future__ import annotations

import numpy as np

from ewat.datasets import harmless as h
from ewat.datasets.rcaeval import FEATURES, Case
from ewat.synthetic.generator import Episode

TEMPLATES = ["latency", "error", "cpu", "mem_leak"]
_F = {f: i for i, f in enumerate(FEATURES)}


def _case(signal: np.ndarray, services: list[str], i: int) -> Case:
    return Case(
        name=f"own_{i}",
        group="own",
        service="",
        fault="",
        rep=i,
        signal=signal,
        services=services,
        inject_step=len(signal),
    )


def constructed_fault(
    normal: np.ndarray, kind: str, seed: int, step_seconds: float, services: list[str]
) -> Episode:
    if kind not in TEMPLATES:
        raise ValueError(f"unknown template {kind!r}; expected one of {TEMPLATES}")
    rng = np.random.default_rng([seed, TEMPLATES.index(kind)])
    x = np.concatenate([normal, normal[::-1]]).astype(np.float64)
    T, n, _ = x.shape
    start = len(normal)
    k = int(rng.integers(n))
    on = (np.arange(T) >= start).astype(np.float64)
    if kind == "latency":
        g = float(rng.uniform(2.0, 4.0))
        for f in ("latency", "latency50"):
            x[:, k, _F[f]] *= 1.0 + on * (g - 1.0)
    elif kind == "error":
        load = np.nan_to_num(x[:, k, _F["load"]])
        base = np.nan_to_num(x[:, k, _F["error"]])
        x[:, k, _F["error"]] = base + on * float(rng.uniform(0.05, 0.20)) * np.maximum(load, 1e-3)
        x[:, k, _F["latency"]] *= 1.0 + on * float(rng.uniform(0.1, 0.5))
    elif kind == "cpu":
        x[:, k, _F["cpu"]] *= 1.0 + on * float(rng.uniform(0.8, 2.0))
        x[:, k, _F["latency"]] *= 1.0 + on * float(rng.uniform(0.2, 0.6))
    else:
        ramp = np.clip((np.arange(T) - start) / max(T - start, 1), 0.0, 1.0)
        x[:, k, _F["mem"]] *= 1.0 + ramp * float(rng.uniform(0.4, 0.8))
    return Episode(
        signal=x.astype(np.float32),
        adjacency=None,
        phase=np.array(["normal"] * start + ["fault"] * (T - start)),
        scenario=kind,
        seed=seed,
        drift_start=start,
        fault_start=start,
        target=services[k],
        params={"constructed": True},
        drift_kind="",
        step_seconds=step_seconds,
        source="own",
    )


def incident_episode(
    signal: np.ndarray, fault_step: int, kind: str, step_seconds: float, max_steps: int = 72
) -> Episode:
    """A recorded incident, unchanged, cut around its start."""
    lo, hi = max(0, fault_step - max_steps), min(len(signal), fault_step + max_steps)
    k = fault_step - lo
    return Episode(
        signal=signal[lo:hi].astype(np.float32),
        adjacency=None,
        phase=np.array(["normal"] * k + ["fault"] * (hi - lo - k)),
        scenario=kind,
        seed=0,
        drift_start=k,
        fault_start=k,
        target=None,
        params={"constructed": False},
        drift_kind="",
        step_seconds=step_seconds,
        source="own",
    )


def episodes(
    normal: np.ndarray,
    services: list[str],
    step_seconds: float,
    incidents: list[Episode] | None = None,
    slice_steps: int = 48,
    stride: int = 24,
) -> tuple[list[Episode], tuple[str, ...]]:
    """Episodes and fault names for ``EarlyWarningPipeline.fit``."""
    if normal.ndim != 3 or normal.shape[2] != len(FEATURES):
        raise ValueError(f"expected (T, services, {len(FEATURES)}), got {normal.shape}")
    if len(normal) < slice_steps:
        raise ValueError(f"need at least {slice_steps} normal steps, got {len(normal)}")
    out: list[Episode] = []
    for i, lo in enumerate(range(0, len(normal) - slice_steps + 1, stride)):
        part = normal[lo : lo + slice_steps]
        case = _case(part, services, i)
        for kind in h.HARMLESS:
            e = h.harmless_episode(case, kind)
            e.step_seconds, e.source = step_seconds, "own"
            out.append(e)
        if not incidents:
            out += [constructed_fault(part, k, i, step_seconds, services) for k in TEMPLATES]
    if incidents:
        out += incidents
        faults = tuple(dict.fromkeys(e.scenario for e in incidents))
    else:
        faults = tuple(TEMPLATES)
    return out, faults
