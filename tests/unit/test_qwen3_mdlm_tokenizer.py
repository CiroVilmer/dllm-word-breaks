"""Tokenizer-only checks (no weights) of the ids and chat template the adapter relies on."""

import pytest

from dllm_planners.models import qwen3_mdlm
from dllm_planners.models.registry import get_entry

ENTRY = get_entry("qwen3-0.6b-mdlm")


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            ENTRY["hf_id"], revision=ENTRY["revision"], local_files_only=True
        )
    except OSError as err:
        pytest.skip(f"tokenizer snapshot not in the local HF cache: {err}")


def test_registry_entry_matches_the_adapter_constants():
    assert ENTRY["mask_token_id"] == 151669
    assert ENTRY["loader"] == "AutoModelForMaskedLM"
    assert ENTRY["paradigm"] == "full-diffusion"
    assert len(ENTRY["revision"]) == 40


def test_mask_and_stop_ids_are_the_ones_the_loader_verifies(tok):
    assert tok.convert_ids_to_tokens(ENTRY["mask_token_id"]) == qwen3_mdlm.MASK_TOKEN
    assert tok.mask_token_id == ENTRY["mask_token_id"]
    assert tok.convert_tokens_to_ids(qwen3_mdlm.STOP_TOKEN) == qwen3_mdlm.STOP_TOKEN_ID
    assert tok.eos_token_id == qwen3_mdlm.STOP_TOKEN_ID


def test_enable_thinking_false_adds_the_empty_think_block(tok):
    messages = [{"role": "user", "content": "Hola"}]
    plain = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    quiet = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **qwen3_mdlm.CHAT_TEMPLATE_KWARGS
    )
    assert plain.endswith("<|im_start|>assistant\n")
    assert quiet == plain + "<think>\n\n</think>\n\n"
