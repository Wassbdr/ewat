"""RCAEval RE1 and RE2 (Pham et al., MIT licence) as early-warning episodes.

Source: the authors' Figshare release ``RCAEval-v2.zip``
(doi:10.6084/m9.figshare.31048672.v2, 4.46 GB, a gzip-compressed tar despite
its name). The archive is checked against the MD5 published by Figshare and a
SHA-256 pinned here, then read as a stream: only ``metrics.json`` and
``inject_time.txt`` of the RE1/RE2 cases are parsed, resampled to
``STEP_SECONDS`` and cached as one small ``.npz`` per case.

A case is one fault injection: a normal period, then the fault from
``inject_time`` on. Six groups: ``re1ob``, ``re1ss``, ``re1tt`` (125 cases
each, faults cpu/mem/disk/delay/loss) and ``re2ob``, ``re2ss``, ``re2tt``
(90 cases each, same faults plus socket), on Online Boutique, Sock Shop and
Train Ticket.

Per-service features (``FEATURES``): cpu, mem, load, latency (p90 when the
case has percentiles), latency50, error, diskio, socket. A metric a service
does not export is NaN and becomes 0 after normalisation.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARCHIVE_URL = "https://ndownloader.figshare.com/files/71725531"
ARCHIVE_NAME = "RCAEval-v2.zip"
ARCHIVE_BYTES = 4_462_049_390
ARCHIVE_MD5 = "53bcd2afeec448b9bc7d8ffe9c3f9fd4"
ARCHIVE_SHA256 = "ab41dbc65701395363246be92c4a9355bb27460a6895f6834d907812fd295404"
DOI = "10.6084/m9.figshare.31048672.v2"

STEP_SECONDS = 10.0
GROUPS = ["re1ob", "re1ss", "re1tt", "re2ob", "re2ss", "re2tt"]
FEATURES = ["cpu", "mem", "load", "latency", "latency50", "error", "diskio", "socket"]
_SUFFIX = {
    "cpu": "cpu",
    "mem": "mem",
    "load": "load",
    "workload": "load",
    "latency": "latency",
    "latency-90": "latency",
    "latency-50": "latency50",
    "error": "error",
    "diskio": "diskio",
    "socket": "socket",
}
_CASE = re.compile(r"(re[12](?:ob|ss|tt))_(.+)_([a-z]+)_(\d+)$")


def default_root() -> Path:
    return Path(os.environ.get("EWAT_DATA", Path.home() / ".cache" / "ewat")) / "rcaeval"


@dataclass
class Case:
    """One RCAEval fault injection, resampled."""

    name: str
    group: str
    service: str  # root-cause service
    fault: str  # cpu | mem | disk | delay | loss | socket
    rep: int
    signal: np.ndarray  # (T, N, len(FEATURES)) float32, NaN where a metric is missing
    services: list[str]
    inject_step: int  # first step of the fault


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def download(root: Path | None = None) -> Path:
    """Download the archive (resumable) and verify both checksums."""
    root = Path(root or default_root())
    root.mkdir(parents=True, exist_ok=True)
    path = root / ARCHIVE_NAME
    have = path.stat().st_size if path.exists() else 0
    if have < ARCHIVE_BYTES:
        req = urllib.request.Request(ARCHIVE_URL, headers={"Range": f"bytes={have}-"})
        with urllib.request.urlopen(req) as r, open(path, "ab" if have else "wb") as f:
            while chunk := r.read(1 << 22):
                f.write(chunk)
    md5, sha = _digest(path, "md5"), _digest(path, "sha256")
    if md5 != ARCHIVE_MD5 or sha != ARCHIVE_SHA256:
        raise RuntimeError(f"{path}: checksum mismatch (md5 {md5}, sha256 {sha})")
    return path


def _resample(metrics: dict, inject: int) -> tuple[list[str], np.ndarray, int]:
    """1 s series → mean per ``STEP_SECONDS`` bin, bins aligned on the injection."""
    keys = sorted(k for k, v in metrics.items() if v and "_" in k)
    lo = min(metrics[k][0][0] for k in keys)
    hi = max(metrics[k][-1][0] for k in keys)
    step = int(STEP_SECONDS)
    first = -((inject - lo) // step)  # bin index of the first full bin, ≤ 0
    n_bins = (hi - inject) // step - first
    out = np.full((n_bins, len(keys)), np.nan, dtype=np.float32)
    for j, k in enumerate(keys):
        arr = np.asarray(metrics[k], dtype=np.float64)
        idx = np.floor((arr[:, 0] - inject) / step).astype(int) - first
        ok = (idx >= 0) & (idx < n_bins) & np.isfinite(arr[:, 1])
        if not ok.any():
            continue
        s = np.bincount(idx[ok], weights=arr[ok, 1], minlength=n_bins)
        c = np.bincount(idx[ok], minlength=n_bins)
        out[c > 0, j] = (s[c > 0] / c[c > 0]).astype(np.float32)
    return keys, out, -first


def prepare(archive: Path | None = None, root: Path | None = None) -> Path:
    """Stream the archive once and write ``cases/<name>.npz``. Idempotent."""
    root = Path(root or default_root())
    out = root / "cases"
    done = root / "cases.done"
    if done.exists():
        return out
    archive = Path(archive) if archive else download(root)
    out.mkdir(parents=True, exist_ok=True)
    inject: dict[str, int] = {}
    pending: dict[str, dict] = {}

    def flush(name: str) -> None:
        keys, table, step = _resample(pending.pop(name), inject[name])
        np.savez_compressed(out / f"{name}.npz", keys=np.array(keys), table=table, inject=step)

    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if len(parts) != 3 or not _CASE.match(parts[1]) or parts[2].startswith("._"):
                continue
            name = parts[1]
            if parts[2] == "inject_time.txt":
                inject[name] = int(tar.extractfile(member).read().strip())
            elif parts[2] == "metrics.json":
                pending[name] = json.load(tar.extractfile(member))
            if name in inject and name in pending:
                flush(name)
    if pending:
        raise RuntimeError(f"cases without inject_time: {sorted(pending)[:5]}")
    done.write_text(f"{len(list(out.glob('*.npz')))} cases from {ARCHIVE_SHA256}\n")
    return out


def prepare_from_dir(src: Path, root: Path | None = None) -> Path:
    """Same as :func:`prepare`, from an already extracted ``data/`` directory."""
    root = Path(root or default_root())
    out = root / "cases"
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(Path(src).iterdir()):
        if not _CASE.match(d.name) or (out / f"{d.name}.npz").exists():
            continue
        inject = int((d / "inject_time.txt").read_text().strip())
        keys, table, step = _resample(json.loads((d / "metrics.json").read_text()), inject)
        np.savez_compressed(out / f"{d.name}.npz", keys=np.array(keys), table=table, inject=step)
    (root / "cases.done").write_text(f"{len(list(out.glob('*.npz')))} cases\n")
    return out


def load_group(group: str, root: Path | None = None) -> list[Case]:
    """All cases of one group on a common (service, feature) grid."""
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; expected one of {GROUPS}")
    cases_dir = prepare(root=root)
    raw = []
    for p in sorted(cases_dir.glob(f"{group}_*.npz")):
        with np.load(p) as z:
            raw.append((p.stem, [str(k) for k in z["keys"]], z["table"], int(z["inject"])))
    split = {}
    for _, keys, _, _ in raw:
        for k in keys:
            svc, _, suffix = k.rpartition("_")
            if suffix in _SUFFIX:
                split[k] = (svc, FEATURES.index(_SUFFIX[suffix]))
    services = sorted({s for s, _ in split.values()})
    s_idx = {s: i for i, s in enumerate(services)}
    cases = []
    for name, keys, table, inject in raw:
        g, service, fault, rep = _CASE.match(name).groups()
        sig = np.full((table.shape[0], len(services), len(FEATURES)), np.nan, dtype=np.float32)
        for j, k in enumerate(keys):
            if k in split:
                s, f = split[k]
                sig[:, s_idx[s], f] = table[:, j]
        cases.append(Case(name, g, service, fault, int(rep), sig, services, inject))
    return cases
