"""Turn the rows of :func:`ewat.bench.runner.compare` into a results file and tables."""

from __future__ import annotations

import os
import platform

from ewat.bench.runner import Suite, per_scenario, summarise, table

PUBLIC = "rcaeval (6 groups pooled)"


def hardware() -> str:
    cpu = platform.processor() or platform.machine()
    return f"{cpu}, {os.cpu_count()} CPU threads, no GPU"


def meta(suites: list[Suite]) -> dict:
    return {
        s.name: {
            "note": s.note,
            "episodes": {"train": len(s.train), "dev": len(s.dev), "heldout": len(s.heldout)},
        }
        for s in suites
    }


def build(res: dict, suites: dict, n_boot: int = 2000) -> dict:
    """Per-suite and pooled summaries with 95 % bootstrap intervals.

    ``res`` comes from :func:`ewat.bench.runner.compare`, ``suites`` from
    :func:`meta`. The per-episode rows are kept so that runs can be merged.
    """
    rows = res["rows"]
    out: dict = {
        "protocol": (
            "fit on train, one operating point per method chosen on dev "
            "(max detection rate - false-alarm rate), held-out scored once; "
            "95 % bootstrap intervals over held-out episodes, seeds of an episode kept together"
        ),
        "seeds": res["seeds"],
        "methods": res["methods"],
        "hardware": hardware(),
        "suites": {},
        "settings": res["settings"],
    }
    for name, info in suites.items():
        mine = [r for r in rows if r["suite"] == name]
        out["suites"][name] = {
            **info,
            "summary": summarise(mine, n_boot),
            "ewat_per_scenario": per_scenario(mine),
        }
    public = [r for r in rows if r["suite"] != "synthetic"]
    if len({r["suite"] for r in public}) > 1:
        out["suites"][PUBLIC] = {
            "note": "every RCAEval group, each method fitted and tuned per group",
            "summary": summarise(public, n_boot),
            "ewat_per_scenario": per_scenario(public),
        }
    out["rows"] = rows
    return out


def merge(parts: list[dict], n_boot: int = 2000) -> dict:
    """Join the outputs of separate ``ewat compare`` runs (one per suite)."""
    res = {
        "rows": [r for p in parts for r in p["rows"]],
        "settings": {k: v for p in parts for k, v in p["settings"].items()},
        "seeds": parts[0]["seeds"],
        "methods": list(dict.fromkeys(m for p in parts for m in p["methods"])),
    }
    suites = {
        name: {k: v for k, v in s.items() if k in ("note", "episodes")}
        for p in parts
        for name, s in p["suites"].items()
        if name != PUBLIC
    }
    return build(res, suites, n_boot)


def markdown(out: dict) -> str:
    parts = []
    for name, s in out["suites"].items():
        parts.append(f"### {name}\n\n{s['note']}\n\n{table(s['summary'])}")
    return "\n\n".join(parts)
