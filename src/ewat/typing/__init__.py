"""Siamese fault typing: projection head, contrastive loss, pair sampling, clustering."""

from importlib import import_module

# Resolved on first access, so importing one submodule does not pull the
# dependencies of the others (pandas, scikit-learn, scipy are optional).
_LAZY = {
    "SiameseTyper": "ewat.typing.siamese",
    "ProjectionHead": "ewat.typing.siamese",
    "ContrastiveLoss": "ewat.typing.siamese",
    "EpisodePairSampler": "ewat.typing.pairs",
    "cluster_embeddings": "ewat.typing.clustering",
    "ClusterResult": "ewat.typing.clustering",
    "compare_linkages": "ewat.typing.clustering",
}

__all__ = [
    "SiameseTyper",
    "ProjectionHead",
    "ContrastiveLoss",
    "EpisodePairSampler",
    "cluster_embeddings",
    "ClusterResult",
    "compare_linkages",
]


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
