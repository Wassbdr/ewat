"""`ewat` command line.

Synthetic demo (no data needed):
  ewat demo                      one synthetic episode end to end + poster
  ewat benchmark --episodes 50   seeded synthetic benchmark → JSON
  ewat predict window.json       metrics window → drift, fault type, latency
  ewat serve                     FastAPI on :8000

Public comparison with the reference detectors (extra: bench):
  ewat data rcaeval              download RCAEval RE1/RE2, verify checksums
  ewat compare --suite all       dev / held-out comparison → JSON + table

Your own metrics:
  ewat export-prometheus ...     Prometheus → normal.npz
  ewat fit --normal normal.npz   train on your normal period
  ewat replay recent.npz         replay an export, print the alerts
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_BAR = "█"


def _bar(x: float, width: int = 24) -> str:
    n = int(min(x, 3.0) / 3.0 * width)
    return (_BAR * n).ljust(width)


def cmd_train(a) -> int:
    from ewat.early_warning.workflow import train

    train(Path(a.model))
    return 0


def cmd_demo(a) -> int:
    from ewat.early_warning.plot import plot_timeline
    from ewat.early_warning.workflow import first_alert_outcome, get_pipeline
    from ewat.synthetic import generate_episode

    pipe = get_pipeline(Path(a.model), retrain=a.retrain)
    e = generate_episode(a.scenario, a.seed)
    print(
        f"\nSYNTHETIC episode '{e.scenario}' seed={e.seed}: "
        f"{e.signal.shape[1]} services × {e.signal.shape[2]} features, "
        f"{len(e.phase)} steps of 30 s  (fault target: {e.target})"
    )
    print(
        f"phases: normal 0..{e.drift_start - 1} · harmless drift {e.drift_start}.."
        f"{(e.fault_start or len(e.phase)) - 1} · fault {e.fault_start}..{len(e.phase) - 1}\n"
    )
    t0 = time.perf_counter()
    run = pipe.run(e.signal, e.adjacency)
    wall = time.perf_counter() - t0
    shown_phase = None
    for s in run.steps:
        ph = e.phase[s.t]
        interesting = s.regime not in ("warmup", "normal") or ph != shown_phase or s.t % 10 == 0
        if not interesting or (s.regime == "warmup" and s.t > 0):
            continue
        shown_phase = ph
        score = s.mmd2 / s.epsilon
        typ = f"{s.predicted} p={s.probability:.2f}" if s.predicted else ""
        flag = "  ◀ ALERT" if s.alert and s is run.first_alert else ""
        print(f"t={s.t:3d} {ph:6s} MMD²/ε={score:5.2f} {_bar(score)} {s.regime:12s} {typ}{flag}")
        if a.delay:
            time.sleep(a.delay)
        if s.alert and s is run.first_alert:
            break
    out = first_alert_outcome(e, run)
    per_phase = {}
    for ph in ("normal", "drift", "fault"):
        alerts = [s for s in run.steps if e.phase[s.t] == ph and s.alert]
        per_phase[ph] = "ALERT " + str(alerts[0].alert_type) if alerts else "no alert"
    print("\nper phase:", " | ".join(f"{k}: {v}" for k, v in per_phase.items()))
    if out.get("detected"):
        print(
            f"fault detected {out['delay_steps'] * 30} s after onset, type = {out['alert_type']} "
            f"(truth: {e.scenario})"
        )
    lat = run.array("latency_ms")
    print(
        f"processed {len(run.steps)} steps: {wall * 1000:.0f} ms total, "
        f"{np.median(lat):.2f} ms/step median (CPU)"
    )
    if a.out:
        rec = {
            "synthetic": True,
            **out,
            "per_phase": per_phase,
            "epsilon": pipe.epsilon,
            "mmd2": run.array("mmd2").tolist(),
            "regime": run.array("regime").tolist(),
            "phase": e.phase.tolist(),
            "median_step_latency_ms": float(np.median(lat)),
        }
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rec, indent=1))
    if a.plot:
        print("chart →", plot_timeline(e, run, a.plot))
    return 0


def cmd_benchmark(a) -> int:
    from ewat.early_warning.workflow import benchmark, get_pipeline

    pipe = get_pipeline(Path(a.model), retrain=a.retrain)
    t0 = time.perf_counter()
    res = benchmark(pipe, n_per_scenario=a.episodes, seed0=a.seed0)
    res["setup"]["wall_s"] = round(time.perf_counter() - t0, 1)
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    print(
        f"SYNTHETIC benchmark: {res['setup']['episodes']} episodes, "
        f"seeds {res['setup']['eval_seeds']}"
    )
    print(
        f"  false-alarm rate (harmless drift only) : {pct(res['false_alarm_rate_drift_only'])}"
        f"   (MMD-only baseline: {pct(res['mmd_only_false_alarm_rate_drift_only'])})"
    )
    print(f"  fault detection rate                   : {pct(res['detection_rate'])}")
    print(
        f"  median / p90 detection delay           : "
        f"{res['median_delay_s']} s / {res['p90_delay_s']} s"
    )
    print(f"  fault-type accuracy (detected faults)  : {pct(res['type_accuracy'])}")
    for k, v in res["per_type"].items():
        print(
            f"    {k:20s} detected {pct(v['detection_rate']):>6s}"
            f"  type acc {pct(v['type_accuracy']):>6s}"
            f"  median delay {v['median_delay_s']} s"
        )
    lat = res["step_latency_ms"]
    print(
        f"  per-step latency p50/p95: {lat['p50']:.2f} / {lat['p95']:.2f} ms"
        f"  ({res['setup']['hardware']})"
    )
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print("→", a.out)
    return 0


def cmd_predict(a) -> int:
    from ewat.early_warning.serve import WindowRequest, predict

    raw = json.loads(Path(a.window).read_text() if a.window != "-" else sys.stdin.read())
    print(predict(WindowRequest(**raw)).model_dump_json(indent=1))
    return 0


def cmd_example_window(a) -> int:
    from ewat.synthetic import generate_episode

    e = generate_episode(a.scenario, a.seed)
    end = (e.fault_start or e.drift_start) + a.after
    json.dump({"signal": np.round(e.signal[:end], 5).tolist()}, sys.stdout)
    return 0


def cmd_serve(a) -> int:
    import uvicorn

    uvicorn.run("ewat.early_warning.serve:app", host=a.host, port=a.port)
    return 0


def cmd_data(a) -> int:
    from ewat.datasets import rcaeval

    if a.from_dir:
        root = rcaeval.prepare_from_dir(Path(a.from_dir))
    else:
        root = rcaeval.prepare(rcaeval.download())
    print(f"RCAEval RE1/RE2 ready in {root} (doi:{rcaeval.DOI}, sha256 {rcaeval.ARCHIVE_SHA256})")
    return 0


def cmd_compare(a) -> int:
    try:
        from ewat.bench import report, runner, suites
    except ImportError as exc:
        print(f"ewat compare needs the bench extra: pip install 'ewat[bench]' ({exc})")
        return 2

    if a.merge:
        out = report.merge([json.loads(Path(f).read_text()) for f in a.merge])
        if a.drop_rows:
            out.pop("rows")
        return _write_compare(out, a.out)
    todo = []
    if a.suite in ("synthetic", "all"):
        todo.append(suites.synthetic(n_heldout=a.episodes))
    if a.suite in ("rcaeval", "all"):
        todo += suites.rcaeval(a.groups)
    res = runner.compare(todo, a.seeds, methods=a.methods)
    return _write_compare(report.build(res, report.meta(todo)), a.out)


def _write_compare(out: dict, path: str | None) -> int:
    from ewat.bench import report

    print(report.markdown(out))
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(out, separators=(",", ":")))
        print("→", path)
    return 0


def cmd_export_prometheus(a) -> int:
    from ewat.io import prometheus

    if a.print_example:
        print(json.dumps(prometheus.EXAMPLE_QUERIES, indent=1))
        return 0
    if not (a.url and a.queries and a.start is not None and a.end is not None and a.out):
        print("needs --url, --queries, --start, --end and --out (or --print-example)")
        return 2
    spec = json.loads(Path(a.queries).read_text())
    exp = prometheus.export(
        a.url, spec["queries"], a.start, a.end, a.step, spec.get("label", "service")
    )
    exp.save(a.out)
    t, n, _ = exp.signal.shape
    missing = [f for i, f in enumerate(exp.features) if np.isnan(exp.signal[..., i]).all()]
    print(f"{a.out}: {t} steps of {a.step:g} s, {n} services {exp.services}")
    if missing:
        print(f"no data for: {', '.join(missing)} (ignored by ewat)")
    return 0


def cmd_fit(a) -> int:
    from ewat.datasets import own
    from ewat.early_warning.pipeline import EarlyWarningPipeline, PipelineConfig, tune_alarm
    from ewat.io.prometheus import Export

    normal = Export.load(a.normal)
    incidents = []
    for item in json.loads(Path(a.incidents).read_text()) if a.incidents else []:
        exp = Export.load(item["file"])
        incidents.append(
            own.incident_episode(exp.signal, item["fault_step"], item["type"], exp.step_seconds)
        )
    eps, faults = own.episodes(normal.signal, normal.services, normal.step_seconds, incidents)
    # a quarter of the episodes only sets the alarm settings
    order = np.random.default_rng(a.seed).permutation(len(eps))
    n_dev = max(len(eps) // 4, 1)
    dev = [eps[i] for i in order[:n_dev]]
    train = [eps[i] for i in order[n_dev:]]
    cfg = PipelineConfig(
        seed=a.seed, harmless=tuple(own.h.HARMLESS), faults=faults, train_iters=a.iters
    )
    t0 = time.perf_counter()
    pipe = EarlyWarningPipeline.fit(train, cfg)
    (prob, confirm), dev_j = tune_alarm(pipe, dev)
    pipe.save(a.model)
    kind = "recorded incidents" if incidents else "constructed fault templates"
    print(
        f"{len(train)} training and {len(dev)} dev episodes from {len(normal.signal)} normal steps "
        f"({kind}: {', '.join(faults)})"
    )
    print(
        f"fitted in {time.perf_counter() - t0:.0f} s; min_type_prob={prob}, "
        f"confirm_steps={confirm}, dev detection - false alarms = {dev_j:.2f} → {a.model}"
    )
    return 0


def cmd_replay(a) -> int:
    from ewat.early_warning.pipeline import EarlyWarningPipeline
    from ewat.io.prometheus import Export

    pipe = EarlyWarningPipeline.load(a.model)
    exp = Export.load(a.signal)
    run = pipe.run(exp.signal)
    shown = None
    for s in run.steps:
        if s.regime != shown and s.regime != "warmup":
            typ = f" {s.predicted} p={s.probability:.2f}" if s.predicted else ""
            print(f"t={s.t:4d} (+{s.t * exp.step_seconds:.0f} s) {s.regime}{typ}")
            shown = s.regime
    first = run.first_alert
    if first:
        print(f"ALERT at step {first.t} (+{first.t * exp.step_seconds:.0f} s): {first.alert_type}")
    else:
        print(f"no alert over {len(run.steps)} steps")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps([s.to_dict() for s in run.steps], indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    from ewat.early_warning.workflow import DEFAULT_MODEL

    ap = argparse.ArgumentParser(
        prog="ewat", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="model path (trained on synthetic data if absent)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("train", help="train the typer on seeded synthetic episodes").set_defaults(
        fn=cmd_train
    )

    d = sub.add_parser("demo", help="replay one synthetic episode end to end")
    d.add_argument("--scenario", default="fail_slow_latency")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", help="write the run as JSON")
    d.add_argument("--plot", help="write the timeline PNG")
    d.add_argument("--delay", type=float, default=0.0, help="pause between printed steps (s)")
    d.add_argument("--retrain", action="store_true")
    d.set_defaults(fn=cmd_demo)

    b = sub.add_parser("benchmark", help="seeded synthetic benchmark")
    b.add_argument("--episodes", type=int, default=50, help="episodes per scenario")
    b.add_argument("--seed0", type=int, default=0)
    b.add_argument("--out")
    b.add_argument("--retrain", action="store_true")
    b.set_defaults(fn=cmd_benchmark)

    p = sub.add_parser("predict", help="metrics window JSON → drift, fault type, latency")
    p.add_argument("window", help="JSON file with {'signal': [T][6][17]} or '-' for stdin")
    p.set_defaults(fn=cmd_predict)

    w = sub.add_parser("example-window", help="print a synthetic metrics window as JSON")
    w.add_argument("--scenario", default="fail_slow_latency")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--after", type=int, default=8, help="steps after the fault onset")
    w.set_defaults(fn=cmd_example_window)

    s = sub.add_parser("serve", help="FastAPI endpoint POST /predict")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    dt = sub.add_parser("data", help="download and prepare a public dataset")
    dt.add_argument("name", choices=["rcaeval"])
    dt.add_argument("--from-dir", help="already extracted RCAEval data/ directory")
    dt.set_defaults(fn=cmd_data)

    c = sub.add_parser("compare", help="ewat vs reference detectors, dev / held-out split")
    c.add_argument("--suite", choices=["synthetic", "rcaeval", "all"], default="synthetic")
    c.add_argument("--groups", nargs="*", help="RCAEval groups (default: all six)")
    c.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    c.add_argument("--methods", nargs="*", help="default: ewat and every reference")
    c.add_argument("--episodes", type=int, default=50, help="synthetic held-out per scenario")
    c.add_argument("--merge", nargs="+", help="join the JSON of earlier runs instead of running")
    c.add_argument("--drop-rows", action="store_true", help="with --merge: summaries only")
    c.add_argument("--out")
    c.set_defaults(fn=cmd_compare)

    x = sub.add_parser("export-prometheus", help="Prometheus range queries → signal .npz")
    x.add_argument("--url", help="Prometheus base URL, e.g. http://localhost:9090")
    x.add_argument(
        "--queries", help="JSON file: {'label': 'service', 'queries': {feature: promql}}"
    )
    x.add_argument("--start", type=float, help="unix seconds")
    x.add_argument("--end", type=float, help="unix seconds")
    x.add_argument("--step", type=float, default=30.0, help="seconds")
    x.add_argument("--out")
    x.add_argument("--print-example", action="store_true", help="print a queries file and exit")
    x.set_defaults(fn=cmd_export_prometheus)

    f = sub.add_parser(
        "fit", help="train on your own normal period (see docs/tutorial_prometheus.md)"
    )
    f.add_argument("--normal", required=True, help=".npz from export-prometheus, no incident in it")
    f.add_argument("--incidents", help="JSON list of {'file', 'fault_step', 'type'}")
    f.add_argument("--iters", type=int, default=1500)
    f.add_argument("--seed", type=int, default=0)
    f.set_defaults(fn=cmd_fit)

    r = sub.add_parser("replay", help="replay an export through a fitted model")
    r.add_argument("signal", help=".npz from export-prometheus")
    r.add_argument("--out", help="write every step as JSON")
    r.set_defaults(fn=cmd_replay)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
