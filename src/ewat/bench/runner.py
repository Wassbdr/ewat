"""Dev / held-out comparison of ewat with the reference detectors.

Protocol, identical for every method:

1. ``train``: ewat fits its typer and gate; references that need normal data
   (MMD kernel width, PyOD models) fit on the normal rows of the same episodes.
2. ``dev``: one operating point per method, the one that maximises
   ``detection rate - false-alarm rate`` on dev episodes (ties: fewer alarms).
   References tune their alarm threshold; ewat tunes ``min_type_prob`` and
   ``confirm_steps``.
3. ``heldout``: frozen, evaluated once. Confidence intervals are bootstrap
   percentiles over held-out episodes, with every seed of a resampled
   episode kept together.

Outcome of an episode: harmless episode, any alarm is a false alarm. Fault
episode, an alarm before the injection is a false alarm (and the fault counts
as missed), an alarm at or after it is a detection with a delay.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ewat.bench.detectors import OPTIONAL, REFERENCES, Windows, first_alarm
from ewat.early_warning.pipeline import (
    EarlyWarningPipeline,
    PipelineConfig,
    scale_floor,
    tune_alarm,
)
from ewat.synthetic.generator import Episode


@dataclass
class Suite:
    name: str
    train: list[Episode]
    dev: list[Episode]
    heldout: list[Episode]
    harmless: tuple[str, ...]
    faults: tuple[str, ...]
    note: str = ""
    config: dict = field(default_factory=dict)


def outcome(e: Episode, alarm: int | None) -> dict:
    out = {"scenario": e.scenario, "fault": e.fault_start is not None, "alarm_step": alarm}
    if e.fault_start is None:
        out.update(false_alarm=alarm is not None, detected=None, delay_s=None)
    else:
        early = alarm is not None and alarm < e.fault_start
        hit = alarm is not None and not early
        delay = (alarm - e.fault_start) * e.step_seconds if hit else None
        out.update(false_alarm=early, detected=hit, delay_s=delay)
    return out


def youden(outcomes: list[dict]) -> float:
    det = [o["detected"] for o in outcomes if o["fault"]]
    fa = [o["false_alarm"] for o in outcomes if not o["fault"]]
    return float(np.mean(det)) - float(np.mean(fa))


def pick_threshold(scores: list[np.ndarray], episodes: list[Episode], confirm: int) -> float:
    """Threshold with the best dev ``detection - false alarm``; ties go to the highest."""
    pool = np.concatenate([s[np.isfinite(s)] for s in scores])
    cands = np.unique(np.quantile(pool, np.linspace(0.0, 1.0, 201)))
    best, best_j = float(cands[-1]), -np.inf
    for thr in cands:
        j = youden([outcome(e, first_alarm(s, thr, confirm)) for e, s in zip(episodes, scores)])
        if j >= best_j:
            best, best_j = float(thr), j
    return best


def run_ewat(suite: Suite, seed: int, log=print) -> tuple[list[dict], dict]:
    cfg = PipelineConfig(seed=seed, harmless=suite.harmless, faults=suite.faults, **suite.config)
    t0 = time.perf_counter()
    pipe = EarlyWarningPipeline.fit(suite.train, cfg)
    fit_s = time.perf_counter() - t0
    best, best_j = tune_alarm(pipe, suite.dev)
    rows, lat = [], []
    for i, e in enumerate(suite.heldout):
        alarm, kind, ms = _alert(pipe, e)
        lat.extend(ms)
        o = outcome(e, alarm)
        o.update(episode=i, type_correct=(kind == e.scenario) if o["detected"] else None)
        rows.append(o)
    info = {
        "min_type_prob": best[0],
        "confirm_steps": best[1],
        "epsilon": pipe.epsilon,
        "dev_j": best_j,
        "fit_s": fit_s,
        "step_ms": float(np.median(lat)),
    }
    log(f"  ewat seed {seed}: dev J {best_j:.3f} at {best}, fit {fit_s:.0f} s")
    return rows, info


def _alert(pipe: EarlyWarningPipeline, e: Episode):
    r = pipe.run(e.signal, e.adjacency)
    a = r.first_alert
    return (a.t if a else None), (a.alert_type if a else None), r.array("latency_ms").tolist()


def run_reference(name: str, suite: Suite, seed: int, w: Windows) -> tuple[list[dict], dict]:
    """Fit, pick the dev operating point, score held-out once.

    Each reference is tried with and without ewat's scale floor (when the
    reference reads the shared normalised signal); the variant with the better
    dev score is kept, so the floor never counts against a reference.
    """
    floor = scale_floor(suite.train, PipelineConfig(window_ref=w.window_ref, **suite.config))
    best = None
    for fl in (None, floor) if floor is not None and name not in OWN_SCALE else (None,):
        det = {**REFERENCES, **OPTIONAL}[name](w, seed=seed, floor=fl).fit(suite.train)
        dev_scores = [det.scores(e) for e in suite.dev]
        thr = pick_threshold(dev_scores, suite.dev, w.confirm_steps)
        j = youden(
            [
                outcome(e, first_alarm(s, thr, w.confirm_steps))
                for e, s in zip(suite.dev, dev_scores)
            ]
        )
        if best is None or j > best[0]:
            best = (j, det, thr, fl is not None)
    j, det, thr, floored = best
    rows, steps = [], 0
    t0 = time.perf_counter()
    for i, e in enumerate(suite.heldout):
        o = outcome(e, first_alarm(det.scores(e), thr, w.confirm_steps))
        o.update(episode=i, type_correct=None)
        rows.append(o)
        steps += e.T
    step_ms = (time.perf_counter() - t0) * 1e3 / max(steps, 1)
    return rows, {"threshold": thr, "dev_j": j, "scale_floor": floored, "step_ms": step_ms}


OWN_SCALE = {"nsigma", "baro"}  # RCAEval scoring rules, on the raw signal
SEEDED = {"ewat", "mmd", "iforest", "merlion_ae"}  # the other references are deterministic


def compare(
    suites: list[Suite],
    seeds: list[int],
    methods: list[str] | None = None,
    log=print,
) -> dict:
    """Run every method on every suite. Returns per-episode rows and settings."""
    methods = methods or ["ewat", *REFERENCES]
    rows: list[dict] = []
    settings: dict = {}
    for suite in suites:
        log(
            f"{suite.name}: {len(suite.train)} train / {len(suite.dev)} dev / "
            f"{len(suite.heldout)} held-out episodes"
        )
        for m in methods:
            for seed in seeds if m in SEEDED else seeds[:1]:
                if m == "ewat":
                    w = Windows()
                    rs, info = run_ewat(suite, seed, log)
                else:
                    w = Windows()
                    rs, info = run_reference(m, suite, seed, w)
                settings[f"{suite.name}/{m}/{seed}"] = info
                for s in [seed] if m in SEEDED else seeds:
                    rows += [{**r, "method": m, "seed": s, "suite": suite.name} for r in rs]
            log(f"  {m}: done")
    return {"rows": rows, "settings": settings, "seeds": seeds, "methods": methods}


def summarise(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Rates and delays per method with 95 % bootstrap intervals over episodes."""
    out = {}
    for m in dict.fromkeys(r["method"] for r in rows):
        mine = [r for r in rows if r["method"] == m]
        groups: dict[tuple, list[dict]] = {}
        for r in mine:
            groups.setdefault((r["suite"], r["episode"]), []).append(r)
        harmless = [g for g in groups.values() if not g[0]["fault"]]
        faults = [g for g in groups.values() if g[0]["fault"]]
        fa = np.array([np.mean([r["false_alarm"] for r in g]) for g in harmless])
        det = np.array([np.mean([r["detected"] for r in g]) for g in faults])
        early = np.array([np.mean([r["false_alarm"] for r in g]) for g in faults])
        delays = [[r["delay_s"] for r in g if r["detected"]] for g in faults]
        typed = [r["type_correct"] for r in mine if r["type_correct"] is not None]
        rng = np.random.default_rng(seed)

        def boot(stat, n):
            vals = [stat(rng.integers(0, n, n)) for _ in range(n_boot)]
            vals = [v for v in vals if v is not None]
            return [float(x) for x in np.percentile(vals, [2.5, 97.5])] if vals else None

        def delay_stat(q):
            def f(idx):
                pooled = [d for i in idx for d in delays[i]]
                return float(np.percentile(pooled, q)) if pooled else None

            return f

        everything = np.arange(len(faults))
        out[m] = {
            "harmless_episodes": len(harmless),
            "fault_episodes": len(faults),
            "false_alarm_rate": float(fa.mean()),
            "false_alarm_ci": boot(lambda i: fa[i].mean(), len(fa)),
            "detection_rate": float(det.mean()),
            "detection_ci": boot(lambda i: det[i].mean(), len(det)),
            "early_alarm_rate": float(early.mean()),
            "median_delay_s": delay_stat(50)(everything),
            "median_delay_ci": boot(delay_stat(50), len(faults)),
            "p90_delay_s": delay_stat(90)(everything),
            "p90_delay_ci": boot(delay_stat(90), len(faults)),
            "type_accuracy": float(np.mean(typed)) if typed else None,
        }
    return out


def per_scenario(rows: list[dict], method: str = "ewat") -> dict:
    out = {}
    mine = [r for r in rows if r["method"] == method]
    for s in dict.fromkeys(r["scenario"] for r in mine):
        rs = [r for r in mine if r["scenario"] == s]
        if rs[0]["fault"]:
            d = [r["delay_s"] for r in rs if r["detected"]]
            out[s] = {
                "episodes": len(rs),
                "detection_rate": float(np.mean([r["detected"] for r in rs])),
                "median_delay_s": float(np.median(d)) if d else None,
            }
        else:
            out[s] = {
                "episodes": len(rs),
                "false_alarm_rate": float(np.mean([r["false_alarm"] for r in rs])),
            }
    return out


def table(summary: dict) -> str:
    def pct(v, ci):
        return f"{100 * v:.1f} % [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"

    def sec(v, ci):
        return "n/a" if v is None else f"{v:.0f} s [{ci[0]:.0f}, {ci[1]:.0f}]"

    lines = [
        "| method | false alarms on harmless drift | faults detected | median delay | p90 delay |",
        "|---|---|---|---|---|",
    ]
    for m, s in summary.items():
        lines.append(
            f"| {m} | {pct(s['false_alarm_rate'], s['false_alarm_ci'])} "
            f"| {pct(s['detection_rate'], s['detection_ci'])} "
            f"| {sec(s['median_delay_s'], s['median_delay_ci'])} "
            f"| {sec(s['p90_delay_s'], s['p90_delay_ci'])} |"
        )
    return "\n".join(lines)
