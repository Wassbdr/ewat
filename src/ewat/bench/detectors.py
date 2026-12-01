"""Reference detectors, all fed the same windows as ewat.

Every detector sees the episode step by step through the same lens: values
normalised against the first ``window_ref`` steps (``pipeline.normalise``), a
fixed reference window (those steps) and a sliding current window of
``window_cur`` steps. Each returns one score per step (NaN while warming up);
an alarm is raised after ``confirm_steps`` consecutive steps at or above a
threshold chosen on the dev split (:func:`ewat.bench.runner.pick_threshold`).

``nsigma`` and ``baro`` use the scoring rules of the RCAEval detectors of the
same name (z-score against mean/std, and against median/IQR, of the normal
period), applied per step instead of once per case. ``adwin`` (river) and
``cusum`` are streaming change detectors run on every (service, metric)
series. The PyOD models are fitted on the normal rows of the dev split.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass

import numpy as np

from ewat.drift import RFFKernel
from ewat.early_warning.pipeline import normalise
from ewat.synthetic.generator import Episode


@dataclass
class Windows:
    window_ref: int = 10
    window_cur: int = 5
    confirm_steps: int = 2

    @property
    def warm(self) -> int:
        return self.window_ref + self.window_cur - 1


def flat(e: Episode, w: Windows, floor: np.ndarray | None = None) -> np.ndarray:
    z = normalise(e.signal, w.window_ref, floor)
    return z.reshape(len(z), -1)


def normal_rows(
    episodes: list[Episode],
    w: Windows,
    cap: int = 4000,
    seed: int = 0,
    floor: np.ndarray | None = None,
) -> np.ndarray:
    rows = np.concatenate([flat(e, w, floor)[w.window_ref : e.drift_start] for e in episodes])
    if len(rows) > cap:
        rows = rows[np.random.default_rng(seed).choice(len(rows), cap, replace=False)]
    return rows


class Reference:
    """Base class: ``fit`` on dev episodes, then ``scores`` per episode."""

    name = "reference"

    def __init__(
        self, windows: Windows | None = None, seed: int = 0, floor: np.ndarray | None = None
    ):
        self.w = windows or Windows()
        self.seed = seed
        self.floor = floor  # ewat's scale floor; the runner keeps it only if it helps on dev

    def fit(self, episodes: list[Episode]) -> Reference:
        return self

    def scores(self, e: Episode) -> np.ndarray:
        raise NotImplementedError

    def _sliding(self, x: np.ndarray, fn) -> np.ndarray:
        w = self.w
        out = np.full(len(x), np.nan)
        ref = x[: w.window_ref]
        for t in range(w.warm, len(x)):
            out[t] = fn(ref, x[t - w.window_cur + 1 : t + 1])
        return out


class MMDOnly(Reference):
    """The ewat gate alone: MMD² with random Fourier features, no typing."""

    name = "mmd"

    def __init__(self, windows=None, seed=0, floor=None, rff_dim=256, sigma_scale=0.5):
        super().__init__(windows, seed, floor)
        self.rff_dim, self.sigma_scale = rff_dim, sigma_scale

    def fit(self, episodes):
        rows = normal_rows(episodes, self.w, seed=self.seed, floor=self.floor)
        sigma = RFFKernel(rff_dim=self.rff_dim, seed=self.seed).fit_sigma(rows).sigma
        self.kernel = RFFKernel(
            sigma=self.sigma_scale * sigma, rff_dim=self.rff_dim, seed=self.seed
        )
        return self

    def scores(self, e):
        return self._sliding(flat(e, self.w, self.floor), self.kernel.mmd_squared)


class KS(Reference):
    """Two-sample Kolmogorov-Smirnov statistic per series, averaged over series."""

    name = "ks"

    @staticmethod
    def _stat(ref: np.ndarray, cur: np.ndarray) -> float:
        pts = np.concatenate([ref, cur])  # (n+m, D)
        f_ref = (ref[None] <= pts[:, None]).mean(axis=1)
        f_cur = (cur[None] <= pts[:, None]).mean(axis=1)
        return float(np.abs(f_ref - f_cur).max(axis=0).mean())

    def scores(self, e):
        return self._sliding(flat(e, self.w, self.floor), self._stat)


class NSigma(Reference):
    """RCAEval N-Sigma score: max over series of |x - mean| / std of the normal window."""

    name = "nsigma"

    def scores(self, e):
        x = np.nan_to_num(np.asarray(e.signal, dtype=np.float64).reshape(e.T, -1))
        ref = x[: self.w.window_ref]
        mu, sd = ref.mean(axis=0), ref.std(axis=0)
        return self._window_max(np.abs(x - mu) / np.maximum(sd, 1e-6 + 0.01 * np.abs(mu)))

    def _window_max(self, dev: np.ndarray) -> np.ndarray:
        w = self.w
        out = np.full(len(dev), np.nan)
        for t in range(w.warm, len(dev)):
            out[t] = dev[t - w.window_cur + 1 : t + 1].mean(axis=0).max()
        return out


class BARO(NSigma):
    """RCAEval BARO RobustScorer: max over series of |x - median| / IQR of the normal window."""

    name = "baro"

    def scores(self, e):
        x = np.nan_to_num(np.asarray(e.signal, dtype=np.float64).reshape(e.T, -1))
        ref = x[: self.w.window_ref]
        med = np.median(ref, axis=0)
        iqr = np.subtract(*np.percentile(ref, [75, 25], axis=0))
        return self._window_max(np.abs(x - med) / np.maximum(iqr, 1e-6 + 0.01 * np.abs(med)))


class CUSUM(Reference):
    """Two-sided CUSUM (slack ``k``) on every normalised series; score = largest sum."""

    name = "cusum"

    def __init__(self, windows=None, seed=0, floor=None, k: float = 0.5):
        super().__init__(windows, seed, floor)
        self.k = k

    def scores(self, e):
        z = flat(e, self.w, self.floor)
        up, dn = np.zeros(z.shape[1]), np.zeros(z.shape[1])
        out = np.full(len(z), np.nan)
        for t in range(self.w.window_ref, len(z)):
            up = np.maximum(0.0, up + z[t] - self.k)
            dn = np.maximum(0.0, dn - z[t] - self.k)
            if t >= self.w.warm:
                out[t] = max(up.max(), dn.max())
        return out


class ADWIN(Reference):
    """river ADWIN on every series, at several ``delta``.

    Score at step t = strictest level (index in ``DELTAS``, 1-based) at which
    at least one series changed within the last ``window_cur`` steps, else 0.
    """

    name = "adwin"
    DELTAS = (0.2, 0.002, 1e-5, 1e-9)  # 0.002 is the river default

    def scores(self, e):
        from river.drift import ADWIN as RiverADWIN  # noqa: N811

        z = flat(e, self.w, self.floor)
        live = np.flatnonzero(z.std(axis=0) > 0)
        level = np.zeros(len(z))
        for rank, delta in enumerate(self.DELTAS, start=1):
            hit = np.zeros(len(z), dtype=bool)
            for d in live:
                det = RiverADWIN(delta=delta, clock=1, grace_period=self.w.window_ref)
                for t, v in enumerate(z[:, d]):
                    det.update(float(v))
                    if det.drift_detected:
                        hit[t] = True
            for t in np.flatnonzero(hit):
                level[t : t + self.w.window_cur] = rank
        level[: self.w.warm] = np.nan
        return level


class _PyOD(Reference):
    """PyOD model fitted on dev normal rows; score = mean outlier score of the current window."""

    def _model(self):
        raise NotImplementedError

    def fit(self, episodes):
        self.model = self._model().fit(
            normal_rows(episodes, self.w, seed=self.seed, floor=self.floor)
        )
        return self

    def scores(self, e):
        z = flat(e, self.w, self.floor)
        s = self.model.decision_function(z)
        out = np.full(len(z), np.nan)
        c = np.cumsum(np.concatenate([[0.0], s]))
        wc = self.w.window_cur
        out[self.w.warm :] = (c[self.w.warm + 1 :] - c[self.w.warm + 1 - wc : -wc]) / wc
        return out


class IForest(_PyOD):
    name = "iforest"

    def _model(self):
        from pyod.models.iforest import IForest as Model

        return Model(n_estimators=100, random_state=self.seed)


class ECOD(_PyOD):
    name = "ecod"

    def _model(self):
        from pyod.models.ecod import ECOD as Model  # noqa: N811

        return Model()


class COPOD(_PyOD):
    name = "copod"

    def _model(self):
        from pyod.models.copod import COPOD as Model  # noqa: N811

        return Model()


class MerlionAE(Reference):
    """Merlion ``AutoEncoder`` anomaly detector (raw anomaly score, no Merlion post-rule).

    Fitted on the normal rows of the training episodes, laid end to end on a
    regular time index; score = mean reconstruction score of the current window.
    Needs ``salesforce-merlion``, which pins numpy < 2 (extra: ``merlion``).
    """

    name = "merlion_ae"

    def _series(self, z: np.ndarray):
        import pandas as pd
        from merlion.utils import TimeSeries

        index = pd.date_range("2020-01-01", periods=len(z), freq="10s")
        cols = [f"x{i}" for i in range(z.shape[1])]
        return TimeSeries.from_pd(pd.DataFrame(z, index=index, columns=cols))

    def fit(self, episodes):
        import torch
        from merlion.models.anomaly.autoencoder import AutoEncoder, AutoEncoderConfig

        torch.manual_seed(self.seed)
        rows = normal_rows(episodes, self.w, seed=self.seed, floor=self.floor)
        self.model = AutoEncoder(AutoEncoderConfig(num_epochs=20, enable_calibrator=False))
        with contextlib.redirect_stdout(io.StringIO()):  # Merlion prints a progress bar
            self.model.train(self._series(rows))
        return self

    def scores(self, e):
        z = flat(e, self.w, self.floor)
        s = self.model.get_anomaly_score(self._series(z)).to_pd().to_numpy().ravel()
        s = np.concatenate([np.full(len(z) - len(s), s[0] if len(s) else 0.0), s])
        out = np.full(len(z), np.nan)
        c = np.cumsum(np.concatenate([[0.0], s]))
        wc = self.w.window_cur
        out[self.w.warm :] = (c[self.w.warm + 1 :] - c[self.w.warm + 1 - wc : -wc]) / wc
        return out


REFERENCES: dict[str, type[Reference]] = {
    c.name: c for c in (MMDOnly, KS, ADWIN, IForest, ECOD, COPOD, CUSUM, NSigma, BARO)
}
# Run on request (``--methods merlion_ae``): Merlion needs its own environment.
OPTIONAL: dict[str, type[Reference]] = {MerlionAE.name: MerlionAE}


def first_alarm(scores: np.ndarray, threshold: float, confirm: int) -> int | None:
    """First step that ends ``confirm`` consecutive scores at or above ``threshold``."""
    above = np.nan_to_num(scores, nan=-np.inf) >= threshold
    run = 0
    for t, a in enumerate(above):
        run = run + 1 if a else 0
        if run >= confirm:
            return t
    return None
