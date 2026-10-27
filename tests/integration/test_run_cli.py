import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run.py"
spec = importlib.util.spec_from_file_location("run_cli", SCRIPT)
run_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cli)

BASE = ["--model", "fast-dllm-v2-1.5b"]
PROMPT = ["--prompt", "hi"]


def parse(*extra):
    parser = run_cli.build_parser()
    has_source = "--prompt-file" in extra
    args = parser.parse_args([*BASE, *([] if has_source else PROMPT), *extra])
    run_cli.validate_args(parser, args)
    return args


def rejects(capsys, *extra):
    with pytest.raises(SystemExit) as exc:
        parse(*extra)
    assert exc.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("n", ["0", "16", "33", "100", "-32"])
def test_max_new_tokens_must_be_a_positive_multiple_of_32(capsys, n):
    assert "multiple of 32" in rejects(capsys, "--tau", "0.9", "--max-new-tokens", n)


def test_valid_max_new_tokens_pass():
    assert parse("--tau", "0.9", "--max-new-tokens", "64").max_new_tokens == 64


@pytest.mark.parametrize("tau", ["nan", "inf", "-inf"])
def test_tau_must_be_finite(capsys, tau):
    assert "finite" in rejects(capsys, f"--tau={tau}")


@pytest.mark.parametrize("tau", ["1.0", "1.5", "0", "-0.5"])
def test_any_finite_tau_is_accepted(tau):
    assert parse("--tau", tau).tau == float(tau)


def test_k_must_be_at_least_one(capsys):
    assert ">= 1" in rejects(capsys, "--planner", "topk", "--k", "0")


def test_inapplicable_arguments_are_rejected(capsys):
    assert "--k does not apply" in rejects(capsys, "--tau", "0.9", "--k", "2")
    assert "--tau does not apply" in rejects(
        capsys, "--planner", "topk", "--k", "2", "--tau", "0.9"
    )


def test_missing_prompt_file_is_rejected(capsys, tmp_path):
    err = rejects(capsys, "--tau", "0.9", "--prompt-file", str(tmp_path / "nope.txt"))
    assert "not found" in err


def test_run_id_gets_a_suffix_on_collision(tmp_path):
    assert run_cli.unique_run_id(tmp_path, "r") == "r"
    (tmp_path / "r").mkdir()
    assert run_cli.unique_run_id(tmp_path, "r") == "r-2"
    (tmp_path / "r-2").mkdir()
    assert run_cli.unique_run_id(tmp_path, "r") == "r-3"


def test_every_registry_model_has_a_profile():
    # AR entries (paradigm: autoregressive) get their run path in a later task of the AR plan.
    registry = run_cli.load_registry()
    dllm_keys = {k for k, e in registry.items() if e.get("paradigm") != "autoregressive"}
    assert dllm_keys == set(run_cli.PROFILES)


def test_fast_dllm_v2_sizes_share_one_profile():
    assert run_cli.PROFILES["fast-dllm-v2-7b"] is run_cli.PROFILES["fast-dllm-v2-1.5b"]
