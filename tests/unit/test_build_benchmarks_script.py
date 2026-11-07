"""`scripts/build_benchmarks.py build` without access to a gated benchmark (no network)."""

import importlib.util
from pathlib import Path

import pytest

from dllm_planners.data import benchmarks as bm

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_benchmarks.py"


@pytest.fixture
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("build_benchmarks_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def no_access():
        raise bm.GatedAccessError("openlanguagedata/flores_plus is gated ...")

    monkeypatch.setitem(bm.BUILDERS, "flores-plus-devtest", no_access)
    return module


@pytest.mark.parametrize("check", [True, False])
def test_default_names_skip_the_gated_benchmark_with_a_warning(script, capsys, check):
    assert script.cmd_build(["flores-plus-devtest"], check=check, explicit=False) == 0
    out = capsys.readouterr().out
    assert "SKIPPED, NOT" in out and "openlanguagedata/flores_plus" in out


def test_named_gated_benchmark_fails_with_the_message(script, capsys):
    assert script.cmd_build(["flores-plus-devtest"], check=True, explicit=True) == 1
    assert "openlanguagedata/flores_plus" in capsys.readouterr().err
