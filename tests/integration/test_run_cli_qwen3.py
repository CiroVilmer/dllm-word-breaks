import importlib.util
from pathlib import Path

import pytest
import torch

from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks, GenerationBlocks, SingleWindow
from dllm_planners.models.fake import FakeAdapter

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run.py"
spec = importlib.util.spec_from_file_location("run_cli_qwen3", SCRIPT)
run_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cli)

QWEN = ["--model", "qwen3-0.6b-mdlm", "--prompt", "hi"]
V2 = ["--model", "fast-dllm-v2-1.5b", "--prompt", "hi"]


def parse(*extra, base=QWEN):
    parser = run_cli.build_parser()
    args = parser.parse_args([*base, *extra])
    run_cli.validate_args(parser, args)
    return args


def rejects(capsys, *extra, base=QWEN):
    with pytest.raises(SystemExit) as exc:
        parse(*extra, base=base)
    assert exc.value.code == 2
    return capsys.readouterr().err


def test_topk_with_steps_builds_the_official_schedule_planner():
    args = parse("--planner", "topk", "--steps", "8", "--max-new-tokens", "16")
    info = run_cli.build_cli_planner(args).describe()
    assert info["name"] == "top-k-schedule x co-reveal"
    assert info["count"]["params"]["n_masked"] == 16
    assert info["count"]["params"]["steps"] == 8
    assert sum(info["count"]["params"]["schedule"]) == 16


def test_topk_with_k_and_threshold_still_work_for_this_model():
    topk = run_cli.build_cli_planner(parse("--planner", "topk", "--k", "3"))
    assert topk.describe()["count"] == {"rule": "top-k", "params": {"k": 3}}
    threshold = run_cli.build_cli_planner(parse("--tau", "0.9"))
    assert threshold.describe()["count"]["rule"] == "threshold"


@pytest.mark.parametrize("n", ["1", "33", "100", "256"])
def test_any_positive_max_new_tokens_is_accepted(n):
    args = parse("--planner", "topk", "--steps", "4", "--max-new-tokens", n)
    assert args.max_new_tokens == int(n)


@pytest.mark.parametrize("n", ["0", "-5"])
def test_max_new_tokens_must_be_positive(capsys, n):
    err = rejects(capsys, "--planner", "topk", "--steps", "4", "--max-new-tokens", n)
    assert "--max-new-tokens must be >= 1" in err


def test_topk_needs_k_or_steps(capsys):
    assert "needs --k or --steps" in rejects(capsys, "--planner", "topk")


def test_steps_and_k_are_mutually_exclusive(capsys):
    err = rejects(capsys, "--planner", "topk", "--steps", "4", "--k", "2")
    assert "mutually exclusive" in err


def test_steps_needs_the_topk_planner(capsys):
    assert "only applies to --planner topk" in rejects(capsys, "--tau", "0.9", "--steps", "4")


def test_steps_must_be_positive(capsys):
    assert "--steps must be >= 1" in rejects(capsys, "--planner", "topk", "--steps", "0")


def test_steps_does_not_apply_to_fast_dllm_v2(capsys):
    err = rejects(capsys, "--planner", "topk", "--steps", "4", base=V2)
    assert "does not apply to fast-dllm-v2-1.5b" in err


def test_fast_dllm_v2_keeps_its_32_multiple_rule(capsys):
    err = rejects(capsys, "--tau", "0.9", "--max-new-tokens", "33", base=V2)
    assert "multiple of 32" in err


def test_profiles_pick_windows_stop_and_regime_per_model():
    qwen, v2 = run_cli.PROFILES["qwen3-0.6b-mdlm"], run_cli.PROFILES["fast-dllm-v2-1.5b"]
    assert isinstance(qwen.make_windows(), SingleWindow)
    assert isinstance(v2.make_windows(), AbsoluteAlignedBlocks)
    adapter = FakeAdapter(stop_ids=(30,))
    mask_id = adapter.spec.mask_id
    assert qwen.make_stop(adapter) == StopPolicy((30,), mask_id, early_exit=False)
    assert v2.make_stop(adapter) == StopPolicy((30,), mask_id)
    args = parse("--planner", "topk", "--steps", "8", "--max-new-tokens", "16")
    regime = qwen.regime(args)
    assert regime["block_size"] == regime["window_size"] == regime["max_new_tokens"] == 16
    assert regime["steps"] == 8 and regime["cache_mode"].startswith("none")
    assert v2.regime(parse("--tau", "0.9", base=V2))["block_size"] == 32


class RecordingTokenizer:
    def __init__(self):
        self.kwargs = {}

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return "text"

    def __call__(self, text, **_kwargs):
        return type("Encoding", (), {"input_ids": torch.tensor([[1, 2, 3]])})()


def test_chat_template_kwargs_reach_the_tokenizer_only_for_this_model():
    device = torch.device("cpu")
    tok = RecordingTokenizer()
    qwen_kwargs = run_cli.PROFILES["qwen3-0.6b-mdlm"].chat_kwargs
    run_cli.encode_prompt(tok, "hi", True, device, qwen_kwargs)
    assert tok.kwargs["enable_thinking"] is False
    tok = RecordingTokenizer()
    run_cli.encode_prompt(
        tok, "hi", True, device, run_cli.PROFILES["fast-dllm-v2-1.5b"].chat_kwargs
    )
    assert "enable_thinking" not in tok.kwargs


def test_run_slug_names_the_steps():
    args = parse("--planner", "topk", "--steps", "64")
    assert run_cli.run_slug(args) == "qwen3-0.6b-mdlm-topk-steps64"
    assert run_cli.run_slug(parse("--tau", "0.9")) == "qwen3-0.6b-mdlm-threshold-0.9"


def test_block_size_defaults_to_32_for_qwen3_only():
    assert parse("--tau", "0.9").block_size == 32
    assert parse("--tau", "0.9", "--block-size", "64").block_size == 64
    assert parse("--tau", "0.9", base=V2).block_size is None


def test_default_blocks_split_the_canvas_by_32():
    args = parse("--planner", "topk", "--steps", "128", "--max-new-tokens", "128")
    qwen = run_cli.PROFILES["qwen3-0.6b-mdlm"]
    assert run_cli.build_windows(qwen, args) == GenerationBlocks(32)
    params = run_cli.build_cli_planner(args).describe()["count"]["params"]
    assert params["block_size"] == 32 and params["steps_per_block"] == 32
    regime = qwen.regime(args)
    assert (regime["block_size"], regime["window_size"], regime["n_blocks"]) == (32, 32, 4)
    assert regime["steps"] == 128 and regime["max_new_tokens"] == 128


@pytest.mark.parametrize("block", ["128", "256"])
def test_block_size_covering_the_canvas_is_the_old_single_block(block):
    args = parse(
        "--planner", "topk", "--steps", "8", "--max-new-tokens", "128", "--block-size", block
    )
    qwen = run_cli.PROFILES["qwen3-0.6b-mdlm"]
    assert isinstance(run_cli.build_windows(qwen, args), SingleWindow)
    assert "block_size" not in run_cli.build_cli_planner(args).describe()["count"]["params"]
    regime = qwen.regime(args)
    assert regime["block_size"] == regime["window_size"] == 128 and regime["n_blocks"] == 1


def test_a_short_canvas_with_the_default_block_is_one_block():
    args = parse("--planner", "topk", "--steps", "8", "--max-new-tokens", "16")
    qwen = run_cli.PROFILES["qwen3-0.6b-mdlm"]
    assert isinstance(run_cli.build_windows(qwen, args), SingleWindow)
    assert qwen.regime(args)["block_size"] == 16


def test_block_size_needs_no_divisibility():
    args = parse(
        "--planner", "topk", "--steps", "50", "--max-new-tokens", "100", "--block-size", "30"
    )
    assert run_cli.build_windows(run_cli.PROFILES["qwen3-0.6b-mdlm"], args) == GenerationBlocks(30)
    params = run_cli.build_cli_planner(args).describe()["count"]["params"]
    assert params["steps_per_block"] == 13 and len(params["block_schedules"]) == 4


def test_block_size_works_with_the_other_planners():
    for extra in (["--tau", "0.9"], ["--planner", "topk", "--k", "2"]):
        args = parse(*extra, "--block-size", "16", "--max-new-tokens", "64")
        qwen = run_cli.PROFILES["qwen3-0.6b-mdlm"]
        assert run_cli.build_windows(qwen, args) == GenerationBlocks(16)
        run_cli.build_cli_planner(args)


@pytest.mark.parametrize("n", ["0", "-4"])
def test_block_size_must_be_positive(capsys, n):
    assert "--block-size must be >= 1" in rejects(capsys, "--tau", "0.9", "--block-size", n)


def test_block_size_does_not_apply_to_fast_dllm_v2(capsys):
    err = rejects(capsys, "--tau", "0.9", "--block-size", "16", base=V2)
    assert "--block-size does not apply to fast-dllm-v2-1.5b" in err


def test_fast_dllm_v2_windows_are_untouched_by_the_block_flag_logic():
    v2 = run_cli.PROFILES["fast-dllm-v2-1.5b"]
    assert isinstance(
        run_cli.build_windows(v2, parse("--tau", "0.9", base=V2)), AbsoluteAlignedBlocks
    )


def test_threshold_with_block_size_only_changes_the_windows():
    # threshold under blocks is Fast-dLLM-v1-style: tau per step, candidates from the current block
    qwen = run_cli.PROFILES["qwen3-0.6b-mdlm"]
    blocks = parse("--tau", "0.9", "--block-size", "16", "--max-new-tokens", "64")
    single = parse("--tau", "0.9", "--block-size", "64", "--max-new-tokens", "64")
    assert run_cli.build_windows(qwen, blocks) == GenerationBlocks(16)
    assert isinstance(run_cli.build_windows(qwen, single), SingleWindow)
    count = run_cli.build_cli_planner(blocks).describe()["count"]
    assert count == run_cli.build_cli_planner(single).describe()["count"]
    assert count == {"rule": "threshold", "params": {"tau": 0.9}}
    assert qwen.regime(blocks)["n_blocks"] == 4


def test_block_size_help_says_what_it_does_with_threshold(capsys):
    with pytest.raises(SystemExit):
        run_cli.build_parser().parse_args(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--planner threshold" in help_text and "current block" in help_text
