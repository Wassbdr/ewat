import json

import numpy as np
import pytest

from ewat.datasets import harmless as h
from ewat.datasets import own, rcaeval
from ewat.io import prometheus


def _write_case(root, group, name, n_rows=120, inject=60):
    d = root / group.upper().replace("OB", "-OB") / name / "1"
    d.mkdir(parents=True)
    return d


def _case(rep=1, fault="cpu", steps=150, n=3, seed=0):
    rng = np.random.default_rng(seed)
    signal = rng.normal(1.0, 0.05, size=(steps, n, len(rcaeval.FEATURES))).astype(np.float32)
    signal[..., 7] = np.nan
    return rcaeval.Case(
        name=f"re2ob_svc_{fault}_{rep}",
        group="re2ob",
        service="svc",
        fault=fault,
        rep=rep,
        signal=signal,
        services=["a", "b", "svc"],
        inject_step=75,
    )


def test_checksums_are_pinned():
    assert len(rcaeval.ARCHIVE_SHA256) == 64 and len(rcaeval.ARCHIVE_MD5) == 32
    assert rcaeval.ARCHIVE_URL.startswith("https://ndownloader.figshare.com/")


def test_download_rejects_a_wrong_archive(tmp_path, monkeypatch):
    root = tmp_path / "rcaeval"
    root.mkdir()
    (root / rcaeval.ARCHIVE_NAME).write_bytes(b"not the archive")
    monkeypatch.setattr(rcaeval, "ARCHIVE_BYTES", len(b"not the archive"))
    with pytest.raises(Exception, match="(?i)checksum|md5|sha"):
        rcaeval.download(root)


def test_fault_episode_is_the_measured_case():
    c = _case()
    e = h.fault_episode(c)
    lo = c.inject_step - e.fault_start
    np.testing.assert_array_equal(e.signal, c.signal[lo : lo + len(e.signal)])
    assert e.scenario == "cpu" and e.phase[e.fault_start] == "fault"
    assert "constructed" not in e.params


@pytest.mark.parametrize("kind", h.HARMLESS)
def test_harmless_episode_is_constructed_from_the_normal_period(kind):
    c = _case()
    e = h.harmless_episode(c, kind)
    normal = c.signal[c.inject_step - len(e.signal) // 2 : c.inject_step]
    assert e.params["constructed"] is True and e.fault_start is None
    # before the change: the measured normal period, untouched
    np.testing.assert_allclose(e.signal[: e.drift_start], normal[: e.drift_start], rtol=1e-6)
    # after it: something moved, and no post-injection value was used
    assert not np.allclose(
        np.nan_to_num(e.signal[e.drift_start :]),
        np.nan_to_num(np.concatenate([normal, normal[::-1]])[e.drift_start :]),
    )
    again = h.harmless_episode(c, kind)
    np.testing.assert_array_equal(np.nan_to_num(e.signal), np.nan_to_num(again.signal))


def test_split_keeps_runs_apart():
    cases = [_case(rep=r) for r in (1, 2, 3)]
    parts = h.split_cases(cases)
    assert [c.rep for c in parts["train"]] == [1]
    assert [c.rep for c in parts["dev"]] == [2]
    assert [c.rep for c in parts["heldout"]] == [3]


def test_own_episodes_and_templates():
    c = _case(steps=200)
    eps, faults = own.episodes(c.signal, c.services, 30.0)
    assert faults == tuple(own.TEMPLATES)
    assert {e.scenario for e in eps} == set(h.HARMLESS) | set(own.TEMPLATES)
    leak = next(e for e in eps if e.scenario == "mem_leak")
    assert leak.params["constructed"] and leak.step_seconds == 30.0


def test_prometheus_matrix_to_signal():
    def series(svc, vals, t0=1000.0, step=30.0):
        values = [[t0 + i * step, str(v)] for i, v in enumerate(vals)]
        return {"metric": {"service": svc}, "values": values}

    res = {"cpu": [series("a", [1, 2, 3]), series("b", [4, 5])], "mem": [series("a", [7, 8, 9])]}
    exp = prometheus.to_signal(res, 1000.0, 1060.0, 30.0)
    assert exp.signal.shape == (3, 2, 8) and exp.services == ["a", "b"]
    assert exp.signal[:, 0, 0].tolist() == [1, 2, 3]
    assert np.isnan(exp.signal[2, 1, 0]) and np.isnan(exp.signal[..., 2]).all()
    with pytest.raises(ValueError):
        prometheus.to_signal({"nope": []}, 0, 60, 30)


def test_export_roundtrip(tmp_path):
    exp = prometheus.Export(np.ones((4, 2, 8)), ["a", "b"], list(rcaeval.FEATURES), 10.0, 30.0)
    back = prometheus.Export.load(exp.save(tmp_path / "x.npz"))
    assert back.services == ["a", "b"] and back.step_seconds == 30.0
    assert json.dumps(prometheus.EXAMPLE_QUERIES)
