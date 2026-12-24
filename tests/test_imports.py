"""The package must import from a fresh clone, where the MoE modules are missing."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "mini_infer.modeling",
        "mini_infer.modeling.model_runner",
        "mini_infer.parallel",
        "mini_infer.runtime.engine",
        "mini_infer.runtime.async_engine",
        "mini_infer.serving.server",
    ],
)
def test_module_imports(module: str):
    importlib.import_module(module)
