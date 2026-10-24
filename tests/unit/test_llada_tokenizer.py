"""Tokenizer-only checks (no weights) of the LLaDA ids and chat template the adapter relies on."""

import pytest

from dllm_planners.models import llada
from dllm_planners.models.registry import get_entry

ENTRY = get_entry("llada-8b-instruct")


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
    assert ENTRY["hf_id"] == "GSAI-ML/LLaDA-8B-Instruct"
    assert ENTRY["revision"] == "08b83a6feb34df1a6011b80c3c00c7563e963b07"
    assert ENTRY["mask_token_id"] == llada.MASK_ID
    assert ENTRY["loader"] == "AutoModel"
    assert ENTRY["paradigm"] == "full-diffusion"
    assert ENTRY["trust_remote_code"] is True


def test_the_loader_check_accepts_the_real_tokenizer(tok):
    llada.check_tokenizer(tok, ENTRY["mask_token_id"])
    assert tok.mask_token_id is None  # why the check goes through the token string


def test_the_loader_check_rejects_a_wrong_mask_id(tok):
    with pytest.raises(ValueError, match="mdm_mask"):
        llada.check_tokenizer(tok, ENTRY["mask_token_id"] + 1)


def test_the_chat_prompt_has_exactly_one_bos(tok):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": "Hola"}], tokenize=False, add_generation_prompt=True
    )
    ids = tok(rendered, add_special_tokens=False).input_ids  # as scripts/run.py encodes it
    assert ids.count(tok.bos_token_id) == 1
    assert ids[0] == tok.bos_token_id
    assert rendered.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
