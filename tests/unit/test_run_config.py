"""CPU checks of dllm_planners.runs: RunConfig validation and defaults, shared by the CLI."""

import importlib.util
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from dllm_planners.runs import RunConfig, resolve_defaults, validate_config

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run.py"
spec = importlib.util.spec_from_file_location("run_cli_config", SCRIPT)
run_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cli)

V2 = "fast-dllm-v2-1.5b"
QWEN = "qwen3-0.6b-mdlm"
LLADA = "llada-8b-instruct"
DREAM = "dream-7b-instruct"

# (model, config fields, CLI flags, the message today's parser.error prints)
CASES = [
    (
        V2,
        {"tau": 0.9, "max_new_tokens": 33},
        ["--tau", "0.9", "--max-new-tokens", "33"],
        "--max-new-tokens must be a multiple of 32 and >= 32 (the v2 loop decodes whole blocks), "
        "got 33",
    ),
    (V2, {"tau": float("nan")}, ["--tau=nan"], "--tau must be finite, got nan"),
    (
        V2,
        {"tau": 0.9, "k": 2},
        ["--tau", "0.9", "--k", "2"],
        "--k does not apply to --planner threshold (use --tau)",
    ),
    (
        V2,
        {"planner": "topk", "k": 2, "tau": 0.9},
        ["--planner", "topk", "--k", "2", "--tau", "0.9"],
        "--tau does not apply to --planner topk (use --k)",
    ),
    (V2, {"planner": "topk", "k": 0}, ["--planner", "topk", "--k", "0"], "--k must be >= 1, got 0"),
    (
        V2,
        {"planner": "topk", "steps": 4},
        ["--planner", "topk", "--steps", "4"],
        "--steps does not apply to fast-dllm-v2-1.5b (it has no step schedule)",
    ),
    (
        V2,
        {"tau": 0.9, "block_size": 16},
        ["--tau", "0.9", "--block-size", "16"],
        "--block-size does not apply to fast-dllm-v2-1.5b (its block size is fixed)",
    ),
    (QWEN, {"planner": "topk"}, ["--planner", "topk"], "--planner topk needs --k or --steps"),
    (
        QWEN,
        {"planner": "topk", "steps": 4, "k": 2},
        ["--planner", "topk", "--steps", "4", "--k", "2"],
        "--steps and --k are mutually exclusive",
    ),
    (
        QWEN,
        {"tau": 0.9, "steps": 4},
        ["--tau", "0.9", "--steps", "4"],
        "--steps only applies to --planner topk",
    ),
    (
        QWEN,
        {"planner": "topk", "steps": 0},
        ["--planner", "topk", "--steps", "0"],
        "--steps must be >= 1, got 0",
    ),
    (
        QWEN,
        {"tau": 0.9, "block_size": 0},
        ["--tau", "0.9", "--block-size", "0"],
        "--block-size must be >= 1, got 0",
    ),
    (
        QWEN,
        {"tau": 0.9, "no_eos_suppress": True},
        ["--tau", "0.9", "--no-eos-suppress"],
        "--no-eos-suppress does not apply to qwen3-0.6b-mdlm",
    ),
    (
        LLADA,
        {"planner": "topk", "steps": 0},
        ["--planner", "topk", "--steps", "0"],
        "--steps must be >= 1, got 0",
    ),
    (
        LLADA,
        {"planner": "topk", "steps": 100, "max_new_tokens": 100},
        ["--planner", "topk", "--steps", "100", "--max-new-tokens", "100"],
        "--max-new-tokens must be a multiple of --block-size (32) for LLaDA",
    ),
    (
        LLADA,
        {"planner": "topk", "steps": 6},
        ["--planner", "topk", "--steps", "6"],
        "--steps must be a multiple of the number of blocks (4) for LLaDA",
    ),
    (
        LLADA,
        {"planner": "topk", "steps": 48},
        ["--planner", "topk", "--steps", "48"],
        "--steps must split each block evenly for LLaDA: 12 steps per block of 32 tokens",
    ),
    (
        LLADA,
        {"planner": "topk", "steps": 128, "top_p": 0.9},
        ["--planner", "topk", "--steps", "128", "--top-p", "0.9"],
        "--top-p does not apply to llada-8b-instruct",
    ),
    (
        DREAM,
        {"tau": 0.9},
        ["--tau", "0.9"],
        "Dream needs --planner topk --steps N (its official schedule)",
    ),
    (
        DREAM,
        {"planner": "topk", "steps": 64, "max_new_tokens": 2100},
        ["--planner", "topk", "--steps", "64", "--max-new-tokens", "2100"],
        "--max-new-tokens must be in [1, 2048], got 2100",
    ),
    (
        DREAM,
        {"planner": "topk", "steps": 64, "temperature": -1.0},
        ["--planner", "topk", "--steps", "64", "--temperature", "-1"],
        "--temperature must be finite and >= 0, got -1.0",
    ),
    (
        DREAM,
        {"planner": "topk", "steps": 64, "top_p": 1.5},
        ["--planner", "topk", "--steps", "64", "--top-p", "1.5"],
        "--top-p must be in (0, 1], got 1.5",
    ),
    (
        DREAM,
        {"planner": "topk", "steps": 64, "block_size": 32},
        ["--planner", "topk", "--steps", "64", "--block-size", "32"],
        "--block-size does not apply to dream-7b-instruct (its block size is fixed)",
    ),
]


def cli_error(capsys, model, flags):
    parser = run_cli.build_parser()
    args = parser.parse_args(["--model", model, "--prompt", "hi", *flags])
    with pytest.raises(SystemExit) as exc:
        run_cli.validate_args(parser, args)
    assert exc.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("model,fields,flags,message", CASES)
def test_validate_config_matches_cli_errors(capsys, model, fields, flags, message):
    problems = validate_config(RunConfig(model=model, **fields))
    assert problems[0] == message
    assert f"error: {message}" in cli_error(capsys, model, flags)


@pytest.mark.parametrize(
    "cfg",
    [
        RunConfig(model=V2, tau=0.9, max_new_tokens=64),
        RunConfig(model=QWEN, planner="topk", steps=50, max_new_tokens=96),
        RunConfig(model=LLADA, planner="topk", steps=128),
        RunConfig(model=DREAM, planner="topk", steps=128),
    ],
)
def test_valid_configs_have_no_problems(cfg):
    assert validate_config(cfg) == []


def test_resolve_defaults_fills_blocks_and_dream_sampling_only_where_they_apply():
    assert resolve_defaults(RunConfig(model=QWEN, tau=0.9)).block_size == 32
    assert resolve_defaults(RunConfig(model=QWEN, tau=0.9, block_size=64)).block_size == 64
    assert resolve_defaults(RunConfig(model=V2, tau=0.9)).block_size is None
    dream = resolve_defaults(RunConfig(model=DREAM, planner="topk", steps=8, top_p=0.5))
    assert (dream.alg, dream.temperature, dream.top_p) == ("entropy", 0.1, 0.5)
    llada = resolve_defaults(RunConfig(model=LLADA, planner="topk", steps=8))
    assert (llada.alg, llada.temperature, llada.top_p) == (None, None, None)


def test_run_config_is_frozen():
    cfg = RunConfig(model=QWEN)
    with pytest.raises(FrozenInstanceError):
        cfg.steps = 4  # type: ignore[misc]
