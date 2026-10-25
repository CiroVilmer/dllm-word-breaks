"""CPU checks of scripts/run.py for Dream-7B-Instruct: argument rules, profile, regime, sampling."""

import importlib.util
from pathlib import Path

import pytest

from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models import dream
from dllm_planners.models.fake import FakeAdapter

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run.py"
spec = importlib.util.spec_from_file_location("run_cli_dream", SCRIPT)
run_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cli)

DREAM = ["--model", "dream-7b-instruct", "--prompt", "hi", "--planner", "topk"]
LLADA = ["--model", "llada-8b-instruct", "--prompt", "hi"]


def parse(*extra, base=DREAM):
    parser = run_cli.build_parser()
    args = parser.parse_args([*base, *extra])
    run_cli.validate_args(parser, args)
    return args


def rejects(capsys, *extra, base=DREAM):
    with pytest.raises(SystemExit) as exc:
        parse(*extra, base=base)
    assert exc.value.code == 2
    return capsys.readouterr().err


def test_defaults_are_the_authors_eval_recipe():
    args = parse("--steps", "128", "--max-new-tokens", "128")
    profile = run_cli.PROFILES["dream-7b-instruct"]
    assert profile.loader_kwargs(args) == {
        "alg": "entropy",
        "temperature": 0.1,
        "top_p": 0.9,
        "top_k": 50,
    }
    assert profile.sampling(args) == {"temperature": 0.1, "top_p": 0.9, "seed": 0}


def test_flags_reach_the_loader_and_the_manifest():
    args = parse(
        "--steps", "64", "--max-new-tokens", "128", "--alg", "maskgit_plus",
        "--temperature", "0", "--top-p", "1.0", "--seed", "3",
    )  # fmt: skip
    profile = run_cli.PROFILES["dream-7b-instruct"]
    assert profile.loader_kwargs(args) == {
        "alg": "maskgit_plus",
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 50,
    }
    assert profile.sampling(args) == {"temperature": 0.0, "top_p": 1.0, "seed": 3}
    regime = profile.regime(args)
    assert regime["alg"] == "maskgit_plus" and regime["steps"] == 64
    assert regime["eps"] == 1e-3
    assert regime["top_k"] == 50  # the official default when top_k is not passed


def test_topk_steps_builds_the_dream_schedule():
    args = parse("--steps", "256", "--max-new-tokens", "128")
    info = run_cli.build_cli_planner(args).describe()
    assert info["name"] == "top-k-schedule-dream x co-reveal"
    assert info["count"]["params"] == {"steps": 256, "n_masked": 128, "eps": 1e-3}


def test_profile_windows_and_stop():
    args = parse("--steps", "128", "--max-new-tokens", "128")
    profile = run_cli.PROFILES["dream-7b-instruct"]
    assert isinstance(run_cli.build_windows(profile, args), SingleWindow)
    adapter = FakeAdapter(stop_ids=dream.STOP_IDS)
    stop = profile.make_stop(adapter)
    assert stop == StopPolicy(dream.STOP_IDS, adapter.spec.mask_id, early_exit=False)


def test_dream_needs_steps(capsys):
    assert "--steps" in rejects(capsys, "--max-new-tokens", "128")


@pytest.mark.parametrize("extra", [("--k", "2"), ("--block-size", "32")])
def test_dream_rejects_other_planners_and_blocks(capsys, extra):
    rejects(capsys, "--max-new-tokens", "128", *extra)


def test_dream_rejects_threshold(capsys):
    base = ["--model", "dream-7b-instruct", "--prompt", "hi"]
    assert "--planner topk --steps" in rejects(capsys, "--tau", "0.9", base=base)


def test_dream_rejects_long_context(capsys):
    assert "2048" in rejects(capsys, "--steps", "64", "--max-new-tokens", "2100")
    assert run_cli.check_dream_context(100, 1948) is None
    assert "2048" in run_cli.check_dream_context(101, 1948)


@pytest.mark.parametrize(
    "extra", [("--alg", "origin"), ("--temperature", "-1"), ("--top-p", "0"), ("--top-p", "1.5")]
)
def test_dream_rejects_bad_sampling(capsys, extra):
    rejects(capsys, "--steps", "64", "--max-new-tokens", "64", *extra)


@pytest.mark.parametrize(
    "flag", [("--alg", "entropy"), ("--temperature", "0.1"), ("--top-p", "0.9")]
)
def test_sampling_flags_only_apply_to_dream(capsys, flag):
    extra = ("--planner", "topk", "--steps", "128", "--max-new-tokens", "128", *flag)
    assert flag[0] in rejects(capsys, *extra, base=LLADA)
