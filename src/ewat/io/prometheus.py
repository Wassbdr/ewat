"""Export a ``(steps, services, features)`` signal from the Prometheus HTTP API.

One PromQL query per feature; each query must return one series per service,
told apart by one label (``service`` by default). Only the standard library is
used (``/api/v1/query_range``).

The feature names are the ones of the public benchmark, in this order:
``cpu, mem, load, latency, latency50, error, diskio, socket``. A feature you
do not collect can be left out: its column is NaN and ewat ignores it.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ewat.datasets.rcaeval import FEATURES

# Starting point for cAdvisor + an Istio/OpenTelemetry-style request metric.
# Adapt metric and label names to your setup.
EXAMPLE_QUERIES = {
    "label": "service",
    "queries": {
        "cpu": 'sum by (service) (rate(container_cpu_usage_seconds_total{namespace="shop"}[1m]))',
        "mem": 'sum by (service) (container_memory_working_set_bytes{namespace="shop"})',
        "load": 'sum by (service) (rate(http_server_requests_total{namespace="shop"}[1m]))',
        "latency": "histogram_quantile(0.9, sum by (service, le) "
        '(rate(http_server_request_duration_seconds_bucket{namespace="shop"}[1m])))',
        "latency50": "histogram_quantile(0.5, sum by (service, le) "
        '(rate(http_server_request_duration_seconds_bucket{namespace="shop"}[1m])))',
        "error": 'sum by (service) (rate(http_server_requests_total{namespace="shop",'
        'code=~"5.."}[1m]))',
    },
}


@dataclass
class Export:
    signal: np.ndarray  # (T, N, F), NaN where Prometheus has no sample
    services: list[str]
    features: list[str]
    start: float
    step_seconds: float

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            signal=self.signal.astype(np.float32),
            services=np.array(self.services),
            features=np.array(self.features),
            start=self.start,
            step_seconds=self.step_seconds,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> Export:
        with np.load(path, allow_pickle=False) as z:
            return cls(
                signal=z["signal"],
                services=[str(s) for s in z["services"]],
                features=[str(f) for f in z["features"]],
                start=float(z["start"]),
                step_seconds=float(z["step_seconds"]),
            )


def query_range(
    url: str, promql: str, start: float, end: float, step: float, timeout: float = 60.0
) -> list[dict]:
    """``/api/v1/query_range`` → the ``result`` list of a matrix response."""
    q = urllib.parse.urlencode({"query": promql, "start": start, "end": end, "step": step})
    with urllib.request.urlopen(f"{url.rstrip('/')}/api/v1/query_range?{q}", timeout=timeout) as r:
        body = json.load(r)
    if body.get("status") != "success":
        raise RuntimeError(f"Prometheus error for {promql!r}: {body.get('error', body)}")
    return body["data"]["result"]


def to_signal(
    results: dict[str, list[dict]], start: float, end: float, step: float, label: str = "service"
) -> Export:
    """Align the per-feature matrices on one time grid and one service list."""
    unknown = sorted(set(results) - set(FEATURES))
    if unknown:
        raise ValueError(f"unknown features {unknown}; expected a subset of {FEATURES}")
    n_steps = int((end - start) // step) + 1
    services = sorted(
        {s["metric"][label] for series in results.values() for s in series if label in s["metric"]}
    )
    if not services:
        raise ValueError(f"no series carries the label {label!r}")
    signal = np.full((n_steps, len(services), len(FEATURES)), np.nan, dtype=np.float64)
    for feature, series in results.items():
        f = FEATURES.index(feature)
        for s in series:
            if label not in s["metric"]:
                continue
            n = services.index(s["metric"][label])
            for ts, value in s["values"]:
                t = int(round((float(ts) - start) / step))
                if 0 <= t < n_steps:
                    signal[t, n, f] = float(value)
    return Export(signal, services, list(FEATURES), float(start), float(step))


def export(
    url: str, queries: dict[str, str], start: float, end: float, step: float, label: str = "service"
) -> Export:
    results = {f: query_range(url, q, start, end, step) for f, q in queries.items()}
    return to_signal(results, start, end, step, label)
