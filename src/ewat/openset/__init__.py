"""EWAT open-set recognition module.

Adds an "unknown" class to a closed-set 15-way classifier so the pipeline can
flag inputs whose scenario was not seen at training time, rather than
mis-classifying them as the closest known scenario.

Two complementary detectors:

- :class:`OpenMax` (Bendale & Boult 2016) — Weibull tail of per-class distances.
- :class:`MahalanobisOOD` (Lee et al. 2018) — Tied Gaussian + shrinkage.
  Step 9 fix 9.2 (audit 2026-05-26): alternative for cases where per-class
  Weibull is unreliable on small samples.
"""

from importlib import import_module

# Resolved on first access, so importing one submodule does not pull the
# dependencies of the others (pandas, scikit-learn, scipy are optional).
_LAZY = {
    "OpenMax": "ewat.openset.openmax",
    "MahalanobisOOD": "ewat.openset.mahalanobis",
}

__all__ = [
    "OpenMax",
    "MahalanobisOOD",
]


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
