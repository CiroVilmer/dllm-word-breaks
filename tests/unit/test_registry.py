import pytest

from dllm_planners.models.registry import get_entry, load_registry


def test_registry_lists_the_pinned_models():
    registry = load_registry()
    assert "fast-dllm-v2-1.5b" in registry
    entry = get_entry("fast-dllm-v2-1.5b")
    assert entry["hf_id"] == "Efficient-Large-Model/Fast_dLLM_v2_1.5B"
    assert len(entry["revision"]) == 40
    assert entry["mask_token_id"] == 151665


def test_unknown_model_lists_the_known_keys():
    with pytest.raises(KeyError, match="fast-dllm-v2-1.5b"):
        get_entry("nope")


def test_fast_dllm_v2_7b_entry():
    entry = get_entry("fast-dllm-v2-7b")
    assert entry["hf_id"] == "Efficient-Large-Model/Fast_dLLM_v2_7B"
    assert entry["revision"] == "0661abf5f9f0ee338970d091052a26c8efa51974"
    assert entry["mask_token_id"] == 151665
    assert entry["paradigm"] == "block-diffusion"
    assert entry["loader"] == "AutoModelForCausalLM"
    assert entry["trust_remote_code"] is True
