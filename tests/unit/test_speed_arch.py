"""Architecture dims parsed from stored copies of the real config.json files (pinned revisions of
configs/models.yaml, copied 2026-11-02 into tests/unit/data/model_configs/; no download here)."""

import json
from pathlib import Path

import pytest

from dllm_planners.models.registry import load_registry
from dllm_planners.speed.arch import ArchDims, dims_from_config

DATA = Path(__file__).parent / "data"
CONFIGS = DATA / "model_configs"
PARAMS = {
    k: v
    for k, v in json.loads((DATA / "safetensors_params.json").read_text("utf-8")).items()
    if not k.startswith("_")
}


def load(key: str) -> ArchDims:
    return dims_from_config(json.loads((CONFIGS / f"{key}.json").read_text("utf-8")))


def test_every_registry_model_has_a_fixture():
    """Every base model has its config fixture; an adapter key (`adapter_of`, a LoRA over its
    base's weights) has its base's architecture, so it needs none of its own."""
    registry = load_registry()
    bases = {k for k, e in registry.items() if "adapter_of" not in e}
    assert {p.stem for p in CONFIGS.glob("*.json")} == bases
    assert {e["adapter_of"] for e in registry.values() if "adapter_of" in e} <= bases


@pytest.mark.parametrize(
    "key,layers,d,heads,kv,hd,dff,vocab,tied,qkv_bias",
    [
        ("fast-dllm-v2-7b", 28, 3584, 28, 4, 128, 18944, 152064, False, True),
        ("qwen2.5-7b-instruct-ar", 28, 3584, 28, 4, 128, 18944, 152064, False, True),
        ("dream-7b-instruct", 28, 3584, 28, 4, 128, 18944, 152064, False, True),
        ("fast-dllm-v2-1.5b", 28, 1536, 12, 2, 128, 8960, 151936, True, True),
        ("qwen2.5-1.5b-instruct-ar", 28, 1536, 12, 2, 128, 8960, 151936, True, True),
        ("llama-3-8b-instruct-ar", 32, 4096, 32, 8, 128, 14336, 128256, False, False),
        ("llada-8b-instruct", 32, 4096, 32, 32, 128, 12288, 126464, False, False),
        ("qwen3-0.6b-ar", 28, 1024, 16, 8, 128, 3072, 151936, True, False),
        ("qwen3-0.6b-mdlm", 28, 1024, 16, 8, 128, 3072, 151936, True, False),
    ],
)
def test_dims(key, layers, d, heads, kv, hd, dff, vocab, tied, qkv_bias):
    dims = load(key)
    assert (dims.n_layers, dims.d_model, dims.n_heads, dims.n_kv_heads) == (layers, d, heads, kv)
    assert (dims.head_dim, dims.d_ff, dims.vocab_size) == (hd, dff, vocab)
    assert dims.tied_embeddings is tied
    assert dims.qkv_bias is qkv_bias
    assert dims.mlp_gated is True
    assert dims.o_bias is False and dims.mlp_bias is False


def test_qwen3_query_width_differs_from_hidden():
    dims = load("qwen3-0.6b-ar")
    assert dims.d_q == 2048 != dims.d_model
    assert dims.d_kv == 1024
    assert dims.qk_norm is True


@pytest.mark.parametrize("key", sorted(PARAMS))
def test_param_count_matches_the_safetensors_headers(key):
    dims = load(key)
    stored = PARAMS[key]
    if key.startswith("qwen3-0.6b"):
        # Tied embeddings, yet the checkpoint stores lm_head.weight too: exactly V x d more.
        assert dims.params + dims.vocab_size * dims.d_model == stored
    else:
        assert dims.params == stored


def test_llada_keys_are_mapped_from_its_own_config():
    dims = load("llada-8b-instruct")
    assert dims.family == "llada"
    # head_dim = d_model / n_heads, KV heads = effective_n_kv_heads, LM head = embedding_size
    assert dims.d_kv == 4096
    assert dims.embedding_rows == 126464


def test_llada_rejects_what_the_parser_does_not_model():
    raw = json.loads((CONFIGS / "llada-8b-instruct.json").read_text("utf-8"))
    for change in ({"block_type": "sequential"}, {"activation_type": "swiglu"}):
        with pytest.raises(ValueError):
            dims_from_config({**raw, **change})


@pytest.mark.parametrize(
    "key,change",
    [
        ("qwen2.5-7b-instruct-ar", {"use_sliding_window": True}),
        ("fast-dllm-v2-7b", {"layer_types": ["full_attention", "sliding_attention"]}),
        ("qwen3-0.6b-mdlm", {"layer_types": ["linear_attention"]}),
    ],
)
def test_non_full_attention_layers_raise(key, change):
    raw = json.loads((CONFIGS / f"{key}.json").read_text("utf-8"))
    with pytest.raises(ValueError, match="attention"):
        dims_from_config({**raw, **change})


def test_unknown_family_raises():
    with pytest.raises(ValueError, match="model_type"):
        dims_from_config({"model_type": "nemotron-diffusion"})


def test_parameter_split():
    dims = load("llama-3-8b-instruct-ar")
    assert dims.params == dims.non_embedding_params + dims.embedding_params + dims.lm_head_params
    assert dims.lm_head_params == 128256 * 4096
    tied = load("qwen2.5-1.5b-instruct-ar")
    assert tied.lm_head_params == 0  # tied: the LM head is the embedding matrix
