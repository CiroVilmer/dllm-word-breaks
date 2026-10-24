"""CPU checks of scripts/run.py for LLaDA-8B-Instruct: argument rules, profile, regime."""

import importlib.util
from pathlib import Path

import pytest

from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import GenerationBlocks
from dllm_planners.models import llada
from dllm_planners.models.fake import FakeAdapter

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run.py"
spec = importlib.util.spec_from_file_location("run_cli_llada", SCRIPT)
run_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cli)

LLADA = ["--model", "llada-8b-instruct", "--prompt", "hi"]
QWEN = ["--model", "qwen3-0.6b-mdlm", "--prompt", "hi"]
V2 = ["--model", "fast-dllm-v2-1.5b", "--prompt", "hi"]


def parse(*extra, base=LLADA):
    parser = run_cli.build_parser()
    args = parser.parse_args([*base, *extra])
    run_cli.validate_args(parser, args)
    return args


def rejects(capsys, *extra, base=LLADA):
    with pytest.raises(SystemExit) as exc:
        parse(*extra, base=base)
    assert exc.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize(
    "new,block,steps", [(128, 32, 128), (128, 32, 64), (256, 32, 256), (64, 64, 16)]
)
def test_even_splits_are_accepted(new, block, steps):
    args = parse(
        "--planner", "topk", "--steps", str(steps), "--max-new-tokens", str(new),
        "--block-size", str(block),
    )  # fmt: skip
    assert args.steps == steps


@pytest.mark.parametrize(
    "new,block,steps,why",
    [
        (100, 32, 100, "multiple of --block-size"),  # max_new not a multiple of the block
        (128, 32, 6, "multiple of the number of blocks"),  # 6 steps over 4 blocks
        (128, 32, 48, "split each block evenly"),  # 12 steps per block of 32
        (128, 32, 256, "split each block evenly"),  # 64 steps per block: empty steps
    ],
)
def test_llada_rejects_uneven_steps(capsys, new, block, steps, why):
    err = rejects(
        capsys, "--planner", "topk", "--steps", str(steps), "--max-new-tokens", str(new),
        "--block-size", str(block),
    )  # fmt: skip
    assert why in err


def test_qwen3_keeps_accepting_uneven_steps():
    args = parse("--planner", "topk", "--steps", "50", "--max-new-tokens", "96", base=QWEN)
    assert args.steps == 50


def test_block_size_defaults_to_32_and_uses_generation_blocks():
    args = parse("--planner", "topk", "--steps", "128", "--max-new-tokens", "128")
    assert args.block_size == 32
    windows = run_cli.build_windows(run_cli.PROFILES["llada-8b-instruct"], args)
    assert isinstance(windows, GenerationBlocks)


def test_profile_stop_policy_has_no_early_exit():
    profile = run_cli.PROFILES["llada-8b-instruct"]
    adapter = FakeAdapter(stop_ids=llada.STOP_IDS)
    stop = profile.make_stop(adapter)
    assert stop == StopPolicy(llada.STOP_IDS, adapter.spec.mask_id, early_exit=False)
    assert profile.chat_kwargs == {}


def test_eos_suppression_is_on_by_default_and_recorded():
    args = parse("--planner", "topk", "--steps", "128", "--max-new-tokens", "128")
    profile = run_cli.PROFILES["llada-8b-instruct"]
    assert profile.loader_kwargs(args) == {"eos_suppress": True}
    regime = profile.regime(args)
    assert regime["begin_suppress_ids"] == list(llada.DEFAULT_BEGIN_SUPPRESS)
    assert regime["n_blocks"] == 4 and regime["steps"] == 128


def test_no_eos_suppress_flag():
    args = parse(
        "--planner", "topk", "--steps", "128", "--max-new-tokens", "128", "--no-eos-suppress"
    )
    profile = run_cli.PROFILES["llada-8b-instruct"]
    assert profile.loader_kwargs(args) == {"eos_suppress": False}
    assert profile.regime(args)["begin_suppress_ids"] == []


@pytest.mark.parametrize("base", [QWEN, V2])
def test_no_eos_suppress_only_applies_to_llada(capsys, base):
    extra = ("--tau", "0.9", "--no-eos-suppress")
    assert "--no-eos-suppress" in rejects(capsys, *extra, base=base)
