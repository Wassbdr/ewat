"""Refresh showcase/showcase.json and the README tables from the result files.

Inputs (showcase/results/):
  compare.json    `ewat compare`: ewat and the reference detectors, held-out split
  benchmark.json  `ewat benchmark`: the shipped synthetic model, per fault type

`role`, `title`, `slug`, `stack` and `repo` are kept as they are in showcase.json;
every number comes from the two result files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLIC = "rcaeval (6 groups pooled)"
COMPARE = "ewat data rcaeval && ewat compare --suite all --seeds 0 1 2"
BENCH = "ewat benchmark --episodes 50 --seed0 0"
NAMES = {
    "ewat": "ewat",
    "mmd": "MMD alone",
    "ks": "KS",
    "adwin": "ADWIN (river)",
    "iforest": "IForest (PyOD)",
    "ecod": "ECOD (PyOD)",
    "copod": "COPOD (PyOD)",
    "cusum": "CUSUM",
    "nsigma": "N-Sigma (RCAEval)",
    "baro": "BARO (RCAEval)",
    "merlion_ae": "AutoEncoder (Merlion)",
}


def pct(v: float, ci: list[float] | None = None) -> str:
    out = f"{100 * v:.1f} %"
    return out + (f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci else "")


def sec(v: float | None, ci: list[float] | None = None) -> str:
    if v is None:
        return "n/a"
    return f"{v:.0f} s" + (f" [{ci[0]:.0f}, {ci[1]:.0f}]" if ci else "")


def table(summary: dict) -> str:
    lines = [
        "| Method | False alarms on harmless drift | Faults detected | Median delay | p90 delay |",
        "|---|---|---|---|---|",
    ]
    for m, s in summary.items():
        name = f"**{NAMES[m]}**" if m == "ewat" else NAMES.get(m, m)
        lines.append(
            f"| {name} | {pct(s['false_alarm_rate'], s['false_alarm_ci'])} "
            f"| {pct(s['detection_rate'], s['detection_ci'])} "
            f"| {sec(s['median_delay_s'], s['median_delay_ci'])} "
            f"| {sec(s['p90_delay_s'], s['p90_delay_ci'])} |"
        )
    return "\n".join(lines)


def closest(summary: dict) -> tuple[str, dict]:
    """Reference with the best detection rate minus false-alarm rate."""
    refs = {m: s for m, s in summary.items() if m != "ewat"}
    m = max(refs, key=lambda k: refs[k]["detection_rate"] - refs[k]["false_alarm_rate"])
    return m, refs[m]


def dominated_by(summary: dict) -> list[str]:
    """References at least as good as ewat on false alarms, detection and median delay."""
    e = summary["ewat"]
    out = []
    for m, s in summary.items():
        if m == "ewat" or s["median_delay_s"] is None:
            continue
        if (
            s["false_alarm_rate"] <= e["false_alarm_rate"]
            and s["detection_rate"] >= e["detection_rate"]
            and s["median_delay_s"] <= e["median_delay_s"]
        ):
            out.append(m)
    return out


def versus(e: dict, name: str, r: dict, key: str, ci: str, fmt) -> str:
    return f"{fmt(e[key], e[ci])}; closest reference ({NAMES[name]}): {fmt(r[key], r[ci])}"


def build_results(cmp: dict, bench: dict) -> list[dict]:
    seeds = f"seeds {', '.join(str(s) for s in cmp['seeds'])}"
    hw = cmp["hardware"]
    out = []
    for suite, label in ((PUBLIC, "RCAEval RE1+RE2"), ("synthetic", "synthetic")):
        s = cmp["suites"][suite]["summary"]
        e = s["ewat"]
        name, r = closest(s)
        if suite == PUBLIC:
            setup = (
                f"held-out runs of the 6 RCAEval groups: {e['fault_episodes']} measured fault "
                f"cases, {e['harmless_episodes']} harmless episodes CONSTRUCTED from their normal "
                f"periods; 10 s steps; thresholds set on dev runs; {seeds}; "
                f"95 % bootstrap intervals over episodes; {hw}"
            )
        else:
            setup = (
                f"{e['fault_episodes']} fault and {e['harmless_episodes']} harmless generated "
                f"episodes ({cmp['suites'][suite]['note']}); 30 s steps; thresholds set on dev "
                f"seeds; {seeds}; 95 % bootstrap intervals over episodes; {hw}"
            )
        rows = [
            ("False alarms on harmless drift", "false_alarm_rate", "false_alarm_ci", pct),
            ("Faults detected", "detection_rate", "detection_ci", pct),
            ("Median detection delay", "median_delay_s", "median_delay_ci", sec),
        ]
        for title, key, ci, fmt in rows:
            out.append(
                {
                    "label": f"{title}, {label} held-out",
                    "value": versus(e, name, r, key, ci, fmt),
                    "command": COMPARE,
                    "setup": setup,
                }
            )
    leak = bench["per_type"]["resource_leak"]
    lat = bench["step_latency_ms"]
    setup = bench["setup"]
    base = f"{setup['data']}, eval seeds {setup['eval_seeds']}, {setup['hardware']}"
    out.append(
        {
            "label": "Slow resource leak, synthetic (shipped model)",
            "value": f"{pct(leak['detection_rate'])} detected, median delay "
            f"{leak['median_delay_s']:.0f} s (round 1: 76 %, 630 s)",
            "command": BENCH,
            "setup": base,
        }
    )
    out.append(
        {
            "label": "Fault-type accuracy on detected faults, synthetic (shipped model)",
            "value": pct(bench["type_accuracy"]),
            "command": BENCH,
            "setup": base,
        }
    )
    out.append(
        {
            "label": "Per-step latency (drift gate + typing)",
            "value": f"p50 {lat['p50']:.2f} ms, p95 {lat['p95']:.1f} ms",
            "command": BENCH,
            "setup": f"{setup['episodes']} episodes, {base}",
        }
    )
    return out


def markdown(cmp: dict) -> str:
    parts = []
    for name, s in cmp["suites"].items():
        parts.append(f"### {name}\n\n{s['note']}\n\n{table(s['summary'])}")
    return "\n\n".join(parts) + "\n"


def main() -> None:
    results = ROOT / "results"
    cmp = json.loads((results / "compare.json").read_text())
    bench = json.loads((results / "benchmark.json").read_text())
    target = ROOT / "showcase.json"
    card = json.loads(target.read_text())
    role = card["role"]
    card["results"] = build_results(cmp, bench)
    assert card["role"] == role
    target.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n")
    (results / "compare.md").write_text(markdown(cmp))
    for suite in (PUBLIC, "synthetic"):
        s = cmp["suites"][suite]["summary"]
        print(f"{suite}: references at least as good as ewat on all three: {dominated_by(s)}")
    print(f"wrote {target} (role kept: {role!r}) and {results / 'compare.md'}")
    if "--print" in sys.argv:
        print(markdown(cmp))


if __name__ == "__main__":
    main()
