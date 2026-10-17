import importlib

import pytest

MODULES = [
    "dllm_planners",
    "dllm_planners.models",
    "dllm_planners.decoding",
    "dllm_planners.decoding.planners",
    "dllm_planners.tokenization",
    "dllm_planners.trace",
    "dllm_planners.data",
    "dllm_planners.metrics",
    "dllm_planners.analysis",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    assert importlib.import_module(name) is not None
