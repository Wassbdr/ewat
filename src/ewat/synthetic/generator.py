"""Seeded generator of synthetic microservice episodes.

An episode is a signal ``S(t) ∈ ℝ^{T×6×17}`` (the v4 feature schema of
:mod:`telemetry.feature_names`, 30 s per step) over the six canonical
Online Boutique services, plus a dynamic call-graph adjacency
``A(t) ∈ ℝ^{T×6×6×3}`` (volume, latency, error channels).

Each episode has up to three phases:

1. ``normal``: stationary load with AR(1) noise;
2. ``drift``: one harmless change out of :data:`HARMLESS_DRIFTS`
   (traffic ramp, diurnal load swing, rolling deploy, config change);
3. ``fault``: one of :data:`FAULT_TYPES` injected on one random service
   (never the load generator), on top of the drifted state.

``drift_*`` episodes stop after phase 2: they contain no fault and must not
raise an alert. In a fault episode the preceding harmless drift is drawn at
random among the four kinds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from telemetry import feature_names as fn

SERVICES: list[str] = [
    "frontend",
    "recommendation",
    "cart",
    "ad",
    "product-catalog",
    "load-generator",
]
# caller → callee
CALL_GRAPH: list[tuple[str, str]] = [
    ("load-generator", "frontend"),
    ("frontend", "recommendation"),
    ("frontend", "cart"),
    ("frontend", "ad"),
    ("frontend", "product-catalog"),
    ("recommendation", "product-catalog"),
]

BENIGN_DRIFT = "drift_traffic_ramp"
HARMLESS_DRIFTS: list[str] = [
    BENIGN_DRIFT,
    "drift_diurnal_load",
    "drift_rolling_deploy",
    "drift_config_change",
]
FAULT_TYPES: list[str] = [
    "fail_slow_latency",
    "intermittent_error",
    "cpu_starvation",
    "resource_leak",
    "disk_pressure",
    "packet_loss",
]
SCENARIOS: list[str] = [*HARMLESS_DRIFTS, *FAULT_TYPES]
# Round-1 benchmark (one harmless drift, four fault types), kept reproducible.
SCENARIOS_V1: list[str] = [BENIGN_DRIFT, *FAULT_TYPES[:4]]

# RNG stream of each scenario (round-1 scenarios keep their round-1 stream)
_SCENARIO_KEY = {s: i for i, s in enumerate(SCENARIOS_V1)}
_SCENARIO_KEY.update({s: 10 + i for i, s in enumerate(SCENARIOS) if s not in SCENARIOS_V1})

STEP_SECONDS = 30.0
N_FEAT = fn.SIGNAL_DIM

_IDX = {s: i for i, s in enumerate(SERVICES)}
_LOADGEN = _IDX["load-generator"]
_FRONTEND = _IDX["frontend"]


@dataclass
class Episode:
    """One synthetic episode and its ground truth."""

    signal: np.ndarray  # (T, N, F) float32, raw units
    adjacency: np.ndarray | None  # (T, N, N, 3) float32; None = no call graph
    phase: np.ndarray  # (T,) str: normal | drift | fault
    scenario: str
    seed: int
    drift_start: int
    fault_start: int | None
    target: str | None
    params: dict = field(default_factory=dict)
    drift_kind: str = "drift_traffic_ramp"  # harmless drift between drift_start and the fault
    step_seconds: float = 30.0
    source: str = "synthetic"

    @property
    def fault_type(self) -> str | None:
        return None if self.fault_start is None else self.scenario

    @property
    def T(self) -> int:  # noqa: N802
        return int(self.signal.shape[0])


def _baseline(rng: np.random.Generator) -> np.ndarray:
    """Per-service steady-state value of every feature, shape (N, 17)."""
    n = len(SERVICES)
    b = np.empty((n, N_FEAT))
    b[:, fn.M_CPU_UTIL] = rng.uniform(0.15, 0.35, n)
    b[:, fn.M_RAM_UTIL] = rng.uniform(0.30, 0.50, n)
    b[:, fn.M_LATENCY_P99] = rng.uniform(0.05, 0.20, n)
    b[:, fn.M_ERROR_RATE] = rng.uniform(0.001, 0.004, n)
    b[:, fn.M_NET_SAT] = rng.uniform(0.15, 0.35, n)
    b[:, fn.M_DISK_IO] = rng.uniform(40.0, 120.0, n)
    b[:, fn.M_QUEUE_DEPTH] = rng.uniform(2.0, 6.0, n)
    b[:, fn.T_SPAN_DUR_P99] = b[:, fn.M_LATENCY_P99] * rng.uniform(0.8, 0.95, n)
    b[:, fn.T_ABNORMAL_RATE] = rng.uniform(0.001, 0.004, n)
    b[:, fn.T_TRACE_DEPTH] = rng.uniform(3.0, 5.0, n)
    b[:, fn.T_FAN_OUT] = rng.uniform(1.5, 3.0, n)
    b[:, fn.T_RETRY_RATE] = rng.uniform(0.002, 0.006, n)
    b[:, fn.T_LATENCY_CV] = rng.uniform(0.25, 0.45, n)
    b[:, fn.L_ERROR_RATE] = rng.uniform(0.002, 0.006, n)
    b[:, fn.L_WARN_RATE] = rng.uniform(0.01, 0.03, n)
    b[:, fn.L_SEMANTIC_ANOMALY] = rng.uniform(0.05, 0.15, n)
    b[:, fn.L_LEXICAL_ENTROPY] = rng.uniform(4.0, 5.0, n)
    return b


def _ar1_noise(rng: np.random.Generator, shape: tuple[int, ...], phi: float = 0.6) -> np.ndarray:
    """Unit-variance AR(1) noise along axis 0."""
    eps = rng.standard_normal(shape)
    out = np.empty(shape)
    out[0] = eps[0]
    scale = np.sqrt(1.0 - phi**2)
    for t in range(1, shape[0]):
        out[t] = phi * out[t - 1] + scale * eps[t]
    return out


def _ramp(T: int, start: int, length: int) -> np.ndarray:
    """0 before ``start``, linear 0→1 over ``length`` steps, then 1."""
    t = np.arange(T, dtype=np.float64)
    return np.clip((t - start + 1) / max(length, 1), 0.0, 1.0)


def _rolling_deploy(x: np.ndarray, rng: np.random.Generator, start: int) -> None:
    """Pods restart one service after another, then run a slightly different build.

    Per service: RAM falls to 55-70 % of its level and refills in 4 steps, CPU
    is 1.5-2.5x for two steps (warm-up), latency 1.3-1.8x for one step. After
    the restart CPU, RAM and latency settle within ±10 % of the old level.
    """
    T, n, _ = x.shape
    gap = int(rng.integers(2, 4))
    for rank, k in enumerate(rng.permutation(n)):
        t0 = start + rank * gap
        if t0 >= T:
            break
        after = (np.arange(T) >= t0).astype(np.float64)
        refill = np.clip((np.arange(T) - t0) / 4.0, 0.0, 1.0)
        ram_new = float(rng.uniform(0.9, 1.1))
        ram_drop = float(rng.uniform(0.55, 0.70))
        x[:, k, fn.M_RAM_UTIL] *= 1.0 + after * ((ram_drop + (ram_new - ram_drop) * refill) - 1.0)
        warm = ((np.arange(T) >= t0) & (np.arange(T) < t0 + 2)).astype(np.float64)
        x[:, k, fn.M_CPU_UTIL] *= 1.0 + warm * float(rng.uniform(0.5, 1.5))
        x[:, k, fn.M_CPU_UTIL] *= 1.0 + after * float(rng.uniform(-0.1, 0.1))
        blip = (np.arange(T) == t0).astype(np.float64) * float(rng.uniform(0.3, 0.8))
        settle = after * float(rng.uniform(-0.1, 0.1))
        for j in (fn.M_LATENCY_P99, fn.T_SPAN_DUR_P99):
            x[:, k, j] *= 1.0 + blip + settle


def _config_change(x: np.ndarray, rng: np.random.Generator, start: int) -> None:
    """A setting changes on 1-3 services: level shift, no transient.

    RAM ±10-25 % (cache or heap size), CPU ±10-20 %, queue depth ±20-40 %
    (pool size), warning log rate ±30-60 % (log level).
    """
    T, n, _ = x.shape
    after = (np.arange(T) >= start).astype(np.float64)
    for k in rng.choice(n, size=int(rng.integers(1, 4)), replace=False):
        for j, lo, hi in (
            (fn.M_RAM_UTIL, 0.10, 0.25),
            (fn.M_CPU_UTIL, 0.10, 0.20),
            (fn.M_QUEUE_DEPTH, 0.20, 0.40),
            (fn.L_WARN_RATE, 0.30, 0.60),
        ):
            x[:, k, j] *= 1.0 + after * float(rng.uniform(lo, hi)) * float(rng.choice([-1.0, 1.0]))


def _adjacency(x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Dynamic call-graph adjacency from the generated metrics."""
    T, n, _ = x.shape
    adj = np.zeros((T, n, n, 3))
    for caller, callee in CALL_GRAPH:
        i, j = _IDX[caller], _IDX[callee]
        vol = x[:, j, fn.M_NET_SAT] / base[j, fn.M_NET_SAT]
        lat = x[:, j, fn.M_LATENCY_P99] / base[j, fn.M_LATENCY_P99]
        err = 1.0 + 50.0 * x[:, j, fn.M_ERROR_RATE]
        for c, v in enumerate((vol, lat, err)):
            v = np.clip(v, 0.0, 10.0)
            adj[:, i, j, c] = v
            adj[:, j, i, c] = v
    return adj


def generate_episode(
    scenario: str,
    seed: int,
    *,
    n_normal: int | None = None,
    n_drift: int | None = None,
    n_fault: int = 30,
    noise: float = 0.05,
    drift_kind: str | None = None,
) -> Episode:
    """Generate one episode.

    Parameters
    ----------
    scenario:
        One of :data:`SCENARIOS`.
    seed:
        Seed of the episode; the same ``(scenario, seed)`` always yields the
        same arrays.
    n_normal, n_drift:
        Phase lengths in steps. Drawn from ``[35, 45]`` and ``[30, 40]`` when
        ``None``.
    n_fault:
        Length of the fault phase (also appended, fault-free, to
        ``drift_traffic_ramp`` episodes so every episode has the same shape).
    noise:
        Relative standard deviation of the AR(1) measurement noise.
    drift_kind:
        Harmless drift of phase 2. ``None`` draws one at random for fault
        episodes; ``drift_*`` scenarios always use their own kind.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    rng = np.random.default_rng([seed, _SCENARIO_KEY[scenario]])
    has_fault = scenario not in HARMLESS_DRIFTS
    if not has_fault:
        drift_kind = scenario
    elif drift_kind is None:
        pick = np.random.default_rng([seed, _SCENARIO_KEY[scenario], 1])
        drift_kind = HARMLESS_DRIFTS[int(pick.integers(len(HARMLESS_DRIFTS)))]
    elif drift_kind not in HARMLESS_DRIFTS:
        raise ValueError(f"unknown drift_kind {drift_kind!r}; expected one of {HARMLESS_DRIFTS}")
    n_normal = int(rng.integers(35, 46)) if n_normal is None else n_normal
    n_drift = int(rng.integers(30, 41)) if n_drift is None else n_drift
    T = n_normal + n_drift + n_fault
    n = len(SERVICES)
    drift_start = n_normal
    fault_start = n_normal + n_drift

    base = _baseline(rng)
    x = np.broadcast_to(base, (T, n, N_FEAT)).copy()

    # ---- Phase 2: harmless drift -----------------------------------------
    # The ramp parameters are always drawn so that a given (scenario, seed)
    # keeps the same baseline and fault parameters whatever the drift kind.
    load_gain = float(rng.uniform(1.4, 2.2))
    ramp_len = int(rng.integers(4, 9))
    drng = np.random.default_rng([seed, _SCENARIO_KEY[scenario], 2])
    load = np.ones(T)
    if drift_kind == BENIGN_DRIFT:
        load = 1.0 + (load_gain - 1.0) * _ramp(T, drift_start, ramp_len)
    elif drift_kind == "drift_diurnal_load":
        # slow swing of the load, up or down, over the whole drift phase
        amp = float(drng.uniform(0.3, 0.6)) * float(drng.choice([-1.0, 1.0]))
        period = float(drng.uniform(1.5, 3.0)) * n_drift
        tt = np.clip(np.arange(T) - drift_start + 1, 0, None)
        load = 1.0 + amp * np.sin(np.pi * tt / period) ** 2
    elif drift_kind == "drift_rolling_deploy":
        _rolling_deploy(x, drng, drift_start)
    elif drift_kind == "drift_config_change":
        _config_change(x, drng, drift_start)
    L = load[:, None]
    x[..., fn.M_CPU_UTIL] *= L**0.8
    x[..., fn.M_NET_SAT] *= L
    x[..., fn.M_QUEUE_DEPTH] *= L
    x[..., fn.M_DISK_IO] *= L**0.5
    x[..., fn.M_RAM_UTIL] += 0.04 * (L - 1.0)
    x[..., fn.M_LATENCY_P99] *= 1.0 + 0.05 * (L - 1.0)
    x[..., fn.T_SPAN_DUR_P99] *= 1.0 + 0.05 * (L - 1.0)

    # ---- Phase 3: fault on one service ------------------------------------
    params: dict = {"drift_kind": drift_kind}
    if drift_kind == BENIGN_DRIFT:
        params.update(load_gain=load_gain, ramp_len=ramp_len)
    target: str | None = None
    if has_fault:
        candidates = [i for i in range(n) if i != _LOADGEN]
        k = int(rng.choice(candidates))
        target = SERVICES[k]
        onset = _ramp(T, fault_start, 2)
        up = _FRONTEND if k != _FRONTEND else None  # caller that sees propagation

        if scenario == "fail_slow_latency":
            m = float(rng.uniform(2.5, 5.0))
            f = 1.0 + (m - 1.0) * onset
            for j in (fn.M_LATENCY_P99, fn.T_SPAN_DUR_P99):
                x[:, k, j] *= f
            x[:, k, fn.T_LATENCY_CV] += 0.35 * onset
            x[:, k, fn.M_QUEUE_DEPTH] *= 1.0 + 0.5 * onset
            if up is not None:
                x[:, up, fn.M_LATENCY_P99] *= 1.0 + 0.3 * (m - 1.0) * onset
                x[:, up, fn.T_SPAN_DUR_P99] *= 1.0 + 0.3 * (m - 1.0) * onset
            params["latency_factor"] = m
        elif scenario == "intermittent_error":
            e = float(rng.uniform(0.06, 0.20))
            x[:, k, fn.M_ERROR_RATE] += e * onset
            x[:, k, fn.T_ABNORMAL_RATE] += e * onset
            x[:, k, fn.L_ERROR_RATE] += 0.7 * e * onset
            x[:, k, fn.T_RETRY_RATE] += 0.4 * e * onset
            x[:, k, fn.L_SEMANTIC_ANOMALY] += 0.15 * onset
            if up is not None:
                x[:, up, fn.M_ERROR_RATE] += 0.3 * e * onset
                x[:, up, fn.T_RETRY_RATE] += 0.2 * e * onset
            params["error_rate"] = e
        elif scenario == "cpu_starvation":
            c = float(rng.uniform(0.85, 0.97))
            x[:, k, fn.M_CPU_UTIL] += (c - x[:, k, fn.M_CPU_UTIL]) * onset
            lat = float(rng.uniform(1.4, 2.0))
            x[:, k, fn.M_LATENCY_P99] *= 1.0 + (lat - 1.0) * onset
            x[:, k, fn.T_SPAN_DUR_P99] *= 1.0 + (lat - 1.0) * onset
            x[:, k, fn.M_QUEUE_DEPTH] *= 1.0 + float(rng.uniform(1.0, 2.0)) * onset
            x[:, k, fn.T_LATENCY_CV] += 0.15 * onset
            params["cpu_level"] = c
        elif scenario == "resource_leak":
            slope = float(rng.uniform(0.012, 0.022))
            steps = np.clip(np.arange(T) - fault_start + 1, 0, None).astype(np.float64)
            x[:, k, fn.M_RAM_UTIL] = np.minimum(x[:, k, fn.M_RAM_UTIL] + slope * steps, 0.98)
            pressure = np.clip(x[:, k, fn.M_RAM_UTIL] - 0.75, 0.0, None) / 0.23
            x[:, k, fn.L_WARN_RATE] += 0.05 * pressure
            x[:, k, fn.M_CPU_UTIL] *= 1.0 + 0.4 * pressure
            x[:, k, fn.M_LATENCY_P99] *= 1.0 + 0.6 * pressure
            params["leak_per_step"] = slope
        elif scenario == "disk_pressure":
            d = float(rng.uniform(3.0, 6.0))
            x[:, k, fn.M_DISK_IO] *= 1.0 + (d - 1.0) * onset
            lat = float(rng.uniform(1.3, 1.8))
            x[:, k, fn.M_LATENCY_P99] *= 1.0 + (lat - 1.0) * onset
            x[:, k, fn.T_SPAN_DUR_P99] *= 1.0 + (lat - 1.0) * onset
            x[:, k, fn.M_QUEUE_DEPTH] *= 1.0 + 0.5 * onset
            x[:, k, fn.T_LATENCY_CV] += 0.10 * onset
            params["disk_factor"] = d
        elif scenario == "packet_loss":
            loss = float(rng.uniform(0.05, 0.15))
            x[:, k, fn.T_RETRY_RATE] += loss * onset
            x[:, k, fn.M_NET_SAT] *= 1.0 - 2.0 * loss * onset
            lat = float(rng.uniform(1.5, 2.5))
            x[:, k, fn.M_LATENCY_P99] *= 1.0 + (lat - 1.0) * onset
            x[:, k, fn.T_SPAN_DUR_P99] *= 1.0 + (lat - 1.0) * onset
            x[:, k, fn.T_LATENCY_CV] += 0.40 * onset
            x[:, k, fn.M_ERROR_RATE] += 0.2 * loss * onset
            if up is not None:
                x[:, up, fn.T_RETRY_RATE] += 0.3 * loss * onset
            params["loss_rate"] = loss

    # ---- Measurement noise (multiplicative AR(1)) -------------------------
    x *= 1.0 + noise * _ar1_noise(rng, x.shape)
    x = np.clip(x, 0.0, None)
    for j in (fn.M_CPU_UTIL, fn.M_RAM_UTIL):
        x[..., j] = np.clip(x[..., j], 0.0, 1.0)

    phase = np.array(["normal"] * n_normal + ["drift"] * n_drift + ["fault"] * n_fault)
    if not has_fault:
        phase[fault_start:] = "drift"

    return Episode(
        signal=x.astype(np.float32),
        adjacency=_adjacency(x, base).astype(np.float32),
        phase=phase,
        scenario=scenario,
        seed=seed,
        drift_start=drift_start,
        fault_start=fault_start if has_fault else None,
        target=target,
        params=params,
        drift_kind=drift_kind,
    )


def call_graph_adjacency(signal: np.ndarray, n_ref: int = 10) -> np.ndarray:
    """Adjacency for a metrics window that came without one.

    Uses the synthetic call graph and the median of the first ``n_ref`` steps
    as baseline. Only meaningful for the six canonical services.
    """
    x = np.nan_to_num(np.asarray(signal, dtype=np.float64))
    base = np.maximum(np.median(x[:n_ref], axis=0), 1e-6)
    return _adjacency(x, base).astype(np.float32)
