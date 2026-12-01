import numpy as np
import pytest

from ewat.bench import runner
from ewat.bench.detectors import REFERENCES, Windows, first_alarm
from ewat.synthetic import generate_episode

pytest.importorskip("river")
pytest.importorskip("pyod")


def _suite(n=2):
    def make(seed0):
        scen = ["drift_traffic_ramp", "fail_slow_latency"]
        return [generate_episode(s, seed0 + i) for s in scen for i in range(n)]

    return runner.Suite(
        "tiny",
        make(100),
        make(200),
        make(0),
        ("drift_traffic_ramp",),
        ("fail_slow_latency",),
    )


def test_first_alarm_needs_consecutive_steps():
    s = np.array([np.nan, 0, 2, 0, 2, 2, 0])
    assert first_alarm(s, 1.0, 2) == 5
    assert first_alarm(s, 3.0, 2) is None


def test_outcome_rules():
    harmless = generate_episode("drift_traffic_ramp", 0)
    fault = generate_episode("fail_slow_latency", 0)
    assert runner.outcome(harmless, 30)["false_alarm"] is True
    assert runner.outcome(harmless, None)["false_alarm"] is False
    early = runner.outcome(fault, fault.fault_start - 1)
    assert early["false_alarm"] and not early["detected"]
    hit = runner.outcome(fault, fault.fault_start + 2)
    assert hit["detected"] and hit["delay_s"] == 2 * fault.step_seconds


@pytest.mark.parametrize("name", list(REFERENCES))
def test_reference_scores_and_threshold(name):
    suite = _suite()
    rows, info = runner.run_reference(name, suite, 0, Windows())
    assert len(rows) == len(suite.heldout) and np.isfinite(info["threshold"])
    det = REFERENCES[name](Windows()).fit(suite.train)
    s = det.scores(suite.heldout[0])
    assert s.shape == (suite.heldout[0].T,) and np.isnan(s[: Windows().window_ref]).all()


def test_summary_intervals_contain_the_estimate():
    rows = []
    for i in range(40):
        fault = i % 2 == 0
        for seed in (0, 1):
            rows.append(
                {
                    "method": "m",
                    "suite": "s",
                    "episode": i,
                    "seed": seed,
                    "scenario": "f" if fault else "h",
                    "fault": fault,
                    "false_alarm": (not fault) and i % 8 == 1,
                    "detected": (i % 4 == 0) if fault else None,
                    "delay_s": 60.0 if fault and i % 4 == 0 else None,
                    "type_correct": None,
                }
            )
    s = runner.summarise(rows, n_boot=200)["m"]
    assert s["harmless_episodes"] == 20 and s["fault_episodes"] == 20
    assert s["detection_rate"] == 0.5 and s["false_alarm_rate"] == 0.25
    lo, hi = s["detection_ci"]
    assert lo <= 0.5 <= hi and hi - lo > 0.1
    assert s["median_delay_s"] == 60.0
    assert "| m |" in runner.table({"m": s})
