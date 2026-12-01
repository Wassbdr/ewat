"""telemetry — EWAT signal extraction package.

Extracts S(t) ∈ ℝ^{N×17} = [M(t) | T(t) | L(t)] from live cluster telemetry.

    from telemetry.signal_builder import SignalBuilder, SignalSnapshot
"""

from importlib import import_module

# Resolved on first access, so importing one submodule does not pull the
# dependencies of the others (pandas, scikit-learn, scipy are optional).
_LAZY = {
    "SignalBuilder": "telemetry.signal_builder",
    "SignalSnapshot": "telemetry.signal_builder",
}

__all__ = [
    "SignalBuilder",
    "SignalSnapshot",
]


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
