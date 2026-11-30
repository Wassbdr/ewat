"""Spatio-temporal encoders (STGCN, STGAT) and the episode dataset."""

from importlib import import_module

# Resolved on first access, so importing one submodule does not pull the
# dependencies of the others (pandas, scikit-learn, scipy are optional).
_LAZY = {
    "STGCNEncoder": "ewat.encoder.stgcn",
    "STGATEncoder": "ewat.encoder.stgat",
    "EpisodeDataset": "ewat.encoder.dataset",
    "collate_episodes": "ewat.encoder.dataset",
    "build_encoder": "ewat.encoder.factory",
}

__all__ = [
    "STGCNEncoder",
    "STGATEncoder",
    "EpisodeDataset",
    "collate_episodes",
    "build_encoder",
]


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
