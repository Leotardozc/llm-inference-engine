"""mini_infer.modeling — 模型执行器、量化、MLA、MoE。"""

from importlib import import_module

from .mla_attention import (
    MLAAttentionAbsorbed,
    MLAAttentionLatentCache,
    MLAAttentionNaive,
)
from .model_runner import ModelRunner
from .quantization import QuantLinear, QuantMode, quantize_model

# The MoE modules are git-ignored, so a fresh clone does not have them.
# Load them on first use, so the rest of the package works without them.
_LAZY_IMPORTS = {
    "MoELayer": ".moe_layer",
    "EPMoELayer": ".moe_layer",
    "shard_moe_state_dict": ".moe_layer",
    "SyntheticMoEConfig": ".moe_model",
    "SyntheticMoEModel": ".moe_model",
}

__all__ = [
    "ModelRunner",
    "QuantLinear", "QuantMode", "quantize_model",
    "MLAAttentionNaive", "MLAAttentionLatentCache", "MLAAttentionAbsorbed",
]


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        value = getattr(import_module(_LAZY_IMPORTS[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
