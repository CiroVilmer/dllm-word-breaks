"""CPU checks of scripts/explore_qwen3_mdlm.py: grid, prompt builders and summaries, no weights."""

import importlib.util
import sys
from pathlib import Path

import pytest

from dllm_planners.models.registry import get_entry

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "explore_qwen3_mdlm.py"
spec = importlib.util.spec_from_file_location("explore_qwen3_mdlm", SCRIPT)
explore = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = explore  # dataclasses resolves string annotations through it
spec.loader.exec_module(explore)

ENTRY = get_entry("qwen3-0.6b-mdlm")
MASK_ID = ENTRY["mask_token_id"]


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            ENTRY["hf_id"], revision=ENTRY["revision"], local_files_only=True
        )
    except OSError as err:
        pytest.skip(f"tokenizer snapshot not in the local HF cache: {err}")


@pytest.mark.parametrize("builder", [explore.quick_grid, explore.full_grid])
def test_every_setup_is_runnable_by_the_official_sampler(builder):
    for run in builder():
        assert 1 <= run.block_size <= run.max_new_tokens
        assert run.steps >= run.num_blocks
        assert run.prompt_format in explore.PROMPT_FORMATS
        assert run.eos in explore.EOS_VARIANTS


def test_full_grid_has_no_repeated_setup_and_contains_the_quick_one():
    full = explore.full_grid()
    keys = [(r.prompt_format, r.max_new_tokens, r.block_size, r.steps, r.eos) for r in full]
    assert len(keys) == len(set(keys))
    quick = {
        (r.prompt_format, r.max_new_tokens, r.block_size, r.steps, r.eos)
        for r in explore.quick_grid()
    }
    assert quick <= set(keys)


def test_grid_covers_the_authors_recipes_and_the_failing_baseline():
    shapes = {(r.max_new_tokens, r.block_size, r.steps) for r in explore.full_grid()}
    assert {(128, 32, 128), (256, 64, 256), (256, 256, 256), (128, 128, 128)} <= shapes


def test_forwards_follow_the_samplers_per_block_step_budget():
    run = explore.RunSpec("x", "ours", 128, 32, 64)  # 4 blocks, 16 steps each
    assert run.forwards == 64
    assert explore.RunSpec("x", "ours", 128, 128, 128).forwards == 128
    assert explore.estimate_forwards([run], 4) == 256


def test_analyze_generation_counts_content_and_padding():
    gen = [10, 11, explore.STOP_ID, explore.EOT_ID, explore.EOT_ID, MASK_ID]
    outcome, kept = explore.analyze_generation(gen, MASK_ID)
    assert kept == [10, 11]
    assert (outcome.content_tokens, outcome.endoftext, outcome.masks_left) == (2, 2, 1)
    assert outcome.stopped


def test_analyze_generation_without_stop_keeps_everything_but_padding():
    outcome, kept = explore.analyze_generation([5, explore.EOT_ID, 6], MASK_ID)
    assert kept == [5, explore.EOT_ID, 6]
    assert outcome.content_tokens == 2
    assert not outcome.stopped


def test_summary_table_averages_per_setup():
    base = {"label": "a", "prompt_format": "ours", "max_new_tokens": 8, "block_size": 8}
    base |= {"steps": 8, "eos": "none", "endoftext": 0, "secs": 1.0}
    rows = [{**base, "content_tokens": 2}, {**base, "content_tokens": 4}]
    assert "| 3.0 | 0.0 | 1.0" in explore.summary_table(rows)


def test_prompt_formats_differ_as_documented(tok):
    question = "Why is the sky blue?"
    ours = explore.build_prompt_ids(tok, "ours", question)
    with_system = explore.build_prompt_ids(tok, "card_system", question)
    no_think = explore.build_prompt_ids(tok, "no_think_block", question)
    assert tok.decode(ours).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert tok.decode(no_think).endswith("<|im_start|>assistant\n")
    assert tok.decode(with_system).startswith("<|im_start|>system\nYou are a helpful AI assistant.")
    assert len(with_system) > len(ours) > len(no_think)


@pytest.mark.parametrize("question", explore.PROMPTS)
def test_ours_is_token_identical_to_the_authors_chat_path(tok, question):
    assert explore.build_prompt_ids(tok, "ours", question) == explore.authors_prompt_ids(
        tok, question
    )


def test_stop_and_padding_ids_match_the_tokenizer(tok):
    assert tok.convert_tokens_to_ids(explore.EOT_TOKEN) == explore.EOT_ID
    assert tok.eos_token_id == explore.STOP_ID
