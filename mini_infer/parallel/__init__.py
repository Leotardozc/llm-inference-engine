"""mini_infer.parallel — 分布式扩展：TP、EP、Replica、PP。"""

from .pp_engine import PPEngine
from .replica_engine import ReplicaEngine

__all__ = ["ReplicaEngine", "PPEngine"]


def __getattr__(name: str):
    # ep_engine.py is git-ignored, so a fresh clone does not have it.
    # Load it on first use, so the other engines work without it.
    if name == "EPEngine":
        from .ep_engine import EPEngine

        return EPEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
