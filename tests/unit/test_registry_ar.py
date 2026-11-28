from dllm_planners.models.registry import get_entry, load_registry

NOTE = "vault/10-research/investigations/2026-10-27-ar-baselines-harness.md"
SHAS = {
    "qwen3-0.6b-ar": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "qwen2.5-1.5b-instruct-ar": (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    ),
    "qwen2.5-7b-instruct-ar": (
        "Qwen/Qwen2.5-7B-Instruct",
        "a09a35458c702b33eeacc393d103063234e8bc28",
    ),
    "llama-3-8b-instruct-ar": (
        "meta-llama/Meta-Llama-3-8B-Instruct",
        "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
    ),
}
PAIRS = {
    "qwen3-0.6b-ar": {"qwen3-0.6b-mdlm": {"stop_ids": [151645], "prompt": "dllm-ids"}},
    "qwen2.5-1.5b-instruct-ar": {"fast-dllm-v2-1.5b": {"stop_ids": [151645], "prompt": "dllm-ids"}},
    "qwen2.5-7b-instruct-ar": {
        "fast-dllm-v2-7b": {"stop_ids": [151645], "prompt": "dllm-ids"},
        "dream-7b-instruct": {"stop_ids": [151645, 151643], "prompt": "dllm-ids"},
    },
    "llama-3-8b-instruct-ar": {
        "llada-8b-instruct": {"stop_ids": [128009, 128001], "prompt": "own-template"}
    },
}


def test_ar_entries_pinned_to_commit_shas():
    for key, (hf_id, sha) in SHAS.items():
        entry = get_entry(key)
        assert entry["hf_id"] == hf_id
        assert entry["revision"] == sha
        assert len(sha) == 40


def test_ar_entries_have_pairs_and_no_mask():
    registry = load_registry()
    for key, pairs in PAIRS.items():
        entry = registry[key]
        assert entry["paradigm"] == "autoregressive"
        assert entry["loader"] == "AutoModelForCausalLM"
        assert entry["trust_remote_code"] is False
        assert entry["mask_token_id"] is None
        assert entry["default_dtype"] == "auto"
        assert entry["note"] == NOTE
        assert entry["pairs"] == pairs
        for dllm_key in entry["pairs"]:
            assert dllm_key in registry
            assert registry[dllm_key]["paradigm"] != "autoregressive"


def test_llama_entry_gated():
    registry = load_registry()
    assert registry["llama-3-8b-instruct-ar"]["gated"] is True
    for key in SHAS:
        if key != "llama-3-8b-instruct-ar":
            assert "gated" not in registry[key]
    for key, entry in registry.items():
        if not key.endswith("-ar"):
            assert "gated" not in entry


def test_same_weights_ar_key_may_use_remote_code():
    e = get_entry("nemotron-labs-diffusion-3b-ar")
    assert e["paradigm"] == "autoregressive" and e["trust_remote_code"] is True
    assert e["same_weights_as"] == "nemotron-labs-diffusion-3b"
    d = get_entry("nemotron-labs-diffusion-3b")
    assert (d["hf_id"], d["revision"]) == (e["hf_id"], e["revision"])
    assert e["pairs"] == {"nemotron-labs-diffusion-3b": {"stop_ids": [11], "prompt": "dllm-ids"}}


def test_nemotron_dllm_entry():
    e = get_entry("nemotron-labs-diffusion-3b")
    assert e["hf_id"] == "nvidia/Nemotron-Labs-Diffusion-3B"
    assert e["revision"] == "0d51902da1f8869f83413ce642fab402fa5641e0"
    assert e["mask_token_id"] == 100
    assert e["paradigm"] == "block-diffusion"
    assert e["loader"] == "AutoModel" and e["trust_remote_code"] is True
    assert e["default_dtype"] == "bfloat16"
