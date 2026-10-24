"""Tokenizer-only checks (no weights) of the Dream ids and chat template the adapter relies on."""

import pytest

from dllm_planners.models import dream
from dllm_planners.models.registry import get_entry

ENTRY = get_entry("dream-7b-instruct")


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            ENTRY["hf_id"], revision=ENTRY["revision"], trust_remote_code=True,
            local_files_only=True,
        )  # fmt: skip
    except OSError as err:
        pytest.skip(f"tokenizer snapshot not in the local HF cache: {err}")


def test_registry_entry_matches_the_adapter_constants():
    assert ENTRY["hf_id"] == "Dream-org/Dream-v0-Instruct-7B"
    assert ENTRY["revision"] == "05334cb9faaf763692dcf9d8737c642be2b2a6ae"
    assert ENTRY["mask_token_id"] == dream.MASK_ID
    assert ENTRY["loader"] == "AutoModel"
    assert ENTRY["paradigm"] == "full-diffusion"


def test_the_loader_check_accepts_the_real_tokenizer(tok):
    dream.check_tokenizer(tok, ENTRY["mask_token_id"])
    assert tok.eos_token_id == dream.EOS_ID


def test_the_loader_check_rejects_a_wrong_mask_id(tok):
    with pytest.raises(ValueError, match="mask"):
        dream.check_tokenizer(tok, ENTRY["mask_token_id"] + 1)


def test_the_chat_prompt_ends_with_the_assistant_turn(tok):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": "Hola"}], tokenize=False, add_generation_prompt=True
    )
    assert rendered.endswith("<|im_start|>assistant\n")
    ids = tok(rendered, add_special_tokens=False).input_ids  # as scripts/run.py encodes it
    assert dream.MASK_ID not in ids


def test_the_tokenizer_is_slow_and_has_no_offsets(tok):
    # vault/50-maps/open-questions.md: word boundaries cannot come from offset_mapping for Dream.
    assert tok.is_fast is False
    with pytest.raises(NotImplementedError):
        tok("Hola mundo", return_offsets_mapping=True)
