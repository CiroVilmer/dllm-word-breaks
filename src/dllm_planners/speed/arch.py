"""Architecture dims of a registry model, read from its `config.json` at the pinned revision
(config only, no weights). Research note:
vault/10-research/investigations/2026-11-02-analytic-forward-cost.md.

One parser per config family, chosen by `model_type`; adding a family is one more parser in
`PARSERS` (Nemotron-Labs-Diffusion: `_nemotron_labs_diffusion`). A parser raises on any config
feature it does not model instead of guessing. Parameter counts match the safetensors headers of
every registry model exactly [measured: tests/unit/test_speed_arch.py], except that the
Qwen3-0.6B checkpoints store `lm_head.weight` although their embeddings are tied (`params` counts
unique parameters).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dllm_planners.models.registry import ROOT, get_entry


@dataclass(frozen=True)
class ArchDims:
    """What the per-forward cost formulas need. `vocab_size` is the LM-head width (rows of the
    output matrix); `embedding_rows` the rows of the input embedding (equal for every registry
    model). With `tied_embeddings` the LM head is the embedding matrix."""

    family: str
    n_layers: int
    d_model: int
    n_heads: int  # query heads
    n_kv_heads: int
    head_dim: int
    d_ff: int  # MLP intermediate size
    mlp_gated: bool  # gate, up and down matrices (SwiGLU-style) instead of up and down
    vocab_size: int
    embedding_rows: int
    tied_embeddings: bool
    qkv_bias: bool
    o_bias: bool
    mlp_bias: bool
    qk_norm: bool  # per-head RMSNorm on q and k (Qwen3), head_dim weights each

    @property
    def d_q(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def d_kv(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def layer_matmul_params(self) -> int:
        """Weights of the matmuls of one layer: Q, K, V, O and the MLP (P_l of the note)."""
        d = self.d_model
        mlp = (3 if self.mlp_gated else 2) * d * self.d_ff
        return 2 * d * self.d_q + 2 * d * self.d_kv + mlp

    @property
    def layer_params(self) -> int:
        """All parameters of one layer: matmuls, biases and the two RMSNorm weights."""
        bias = 0
        if self.qkv_bias:
            bias += self.d_q + 2 * self.d_kv
        if self.o_bias:
            bias += self.d_model
        if self.mlp_bias:
            bias += (2 if self.mlp_gated else 1) * self.d_ff + self.d_model
        qk_norm = 2 * self.head_dim if self.qk_norm else 0
        return self.layer_matmul_params + bias + 2 * self.d_model + qk_norm

    @property
    def non_embedding_params(self) -> int:
        """Layers plus the final norm (no input embedding, no LM head)."""
        return self.n_layers * self.layer_params + self.d_model

    @property
    def embedding_params(self) -> int:
        return self.embedding_rows * self.d_model

    @property
    def lm_head_params(self) -> int:
        """Separate LM-head parameters; 0 when tied to the embedding."""
        return 0 if self.tied_embeddings else self.vocab_size * self.d_model

    @property
    def params(self) -> int:
        """Unique parameters (tied matrices counted once)."""
        return self.non_embedding_params + self.embedding_params + self.lm_head_params


def _require(config: Mapping[str, Any], *keys: str) -> None:
    missing = [k for k in keys if config.get(k) is None]
    if missing:
        raise ValueError(f"config of model_type {config.get('model_type')!r} lacks {missing}")


def _check_silu(config: Mapping[str, Any], key: str) -> None:
    act = config.get(key, "silu")
    if act != "silu":
        raise ValueError(f"{key}={act!r}: only the gated SiLU MLP is modelled")


def _check_full_attention(config: Mapping[str, Any]) -> None:
    """Every layer must attend to the whole context: a sliding-window or hybrid layer would make
    the attention FLOPs and KV traffic wrong."""
    if config.get("use_sliding_window"):
        raise ValueError("use_sliding_window=true: sliding-window attention is not modelled")
    other = {t for t in config.get("layer_types") or () if t != "full_attention"}
    if other:
        raise ValueError(f"layer_types {sorted(other)}: only full_attention layers are modelled")


def _qwen2(config: Mapping[str, Any]) -> ArchDims:
    """Qwen2 and its descendants: Qwen2.5, Fast-dLLM v2 (`Fast_dLLM_Qwen`), Dream (`Dream`).
    Q/K/V have biases and O does not (the Qwen2 attention; the 7B checkpoints store q/k/v
    biases only [measured: weight names of model.safetensors.index.json])."""
    _require(config, "num_hidden_layers", "hidden_size", "num_attention_heads", "intermediate_size")
    _check_silu(config, "hidden_act")
    _check_full_attention(config)
    d, heads = config["hidden_size"], config["num_attention_heads"]
    return ArchDims(
        family="qwen2",
        n_layers=config["num_hidden_layers"],
        d_model=d,
        n_heads=heads,
        n_kv_heads=config.get("num_key_value_heads") or heads,
        head_dim=config.get("head_dim") or d // heads,
        d_ff=config["intermediate_size"],
        mlp_gated=True,
        vocab_size=config["vocab_size"],
        embedding_rows=config["vocab_size"],
        tied_embeddings=bool(config.get("tie_word_embeddings", False)),
        qkv_bias=True,
        o_bias=False,
        mlp_bias=False,
        qk_norm=False,
    )


def _llama_like(config: Mapping[str, Any], *, family: str, qk_norm: bool) -> ArchDims:
    """Llama and Qwen3: `attention_bias` covers Q, K, V and O; `mlp_bias` the MLP."""
    _require(config, "num_hidden_layers", "hidden_size", "num_attention_heads", "intermediate_size")
    _check_silu(config, "hidden_act")
    _check_full_attention(config)
    d, heads = config["hidden_size"], config["num_attention_heads"]
    attn_bias = bool(config.get("attention_bias", False))
    return ArchDims(
        family=family,
        n_layers=config["num_hidden_layers"],
        d_model=d,
        n_heads=heads,
        n_kv_heads=config.get("num_key_value_heads") or heads,
        head_dim=config.get("head_dim") or d // heads,
        d_ff=config["intermediate_size"],
        mlp_gated=True,
        vocab_size=config["vocab_size"],
        embedding_rows=config["vocab_size"],
        tied_embeddings=bool(config.get("tie_word_embeddings", False)),
        qkv_bias=attn_bias,
        o_bias=attn_bias,
        mlp_bias=bool(config.get("mlp_bias", False)),
        qk_norm=qk_norm,
    )


def _llada(config: Mapping[str, Any]) -> ArchDims:
    """LLaDA's OLMo-style config, mapped from its remote code at GSAI-ML/LLaDA-8B-Instruct
    08b83a6 (read 2026-11-02): `LLaDALlamaBlock` (modeling_llada.py L836-872) has q/k/v of width
    d_model and `effective_n_kv_heads * head_dim` with head_dim = d_model // n_heads, bias
    `include_bias | include_qkv_bias`; `ff_proj` and `up_proj` d_model -> hidden_size and
    `ff_out` hidden_size * act.output_multiplier -> d_model (L530-532, L562-567), with
    hidden_size = `mlp_hidden_size or mlp_ratio * d_model` and output_multiplier 1.0 for silu
    (L470-473); `attn_out` d_model -> d_model; the LM head `transformer.ff_out` is d_model ->
    `embedding_size or vocab_size` when not `weight_tying` (L1083-1092);
    `effective_n_kv_heads` in configuration_llada.py L366-378."""
    _require(config, "n_layers", "d_model", "n_heads")
    if config.get("block_type") != "llama":
        raise ValueError(f"block_type={config.get('block_type')!r}: only 'llama' is modelled")
    if config.get("activation_type") != "silu":
        raise ValueError(f"activation_type={config.get('activation_type')!r}: only silu")
    if config.get("attention_layer_norm") or config.get("alibi") or not config.get("rope", True):
        raise ValueError("attention layer norm, ALiBi or no RoPE are not modelled")
    if config.get("layer_norm_type") != "rms" or config.get("bias_for_layer_norm"):
        raise ValueError("only RMSNorm without bias is modelled")
    d, heads = config["d_model"], config["n_heads"]
    n_kv, mqa = config.get("n_kv_heads"), config.get("multi_query_attention")
    if n_kv is None:
        n_kv = 1 if mqa else heads
    elif mqa is not None and n_kv != (1 if mqa else heads):
        raise ValueError(f"n_kv_heads={n_kv} contradicts multi_query_attention={mqa}")
    rows = config.get("embedding_size") or config["vocab_size"]
    bias = bool(config.get("include_bias", False))
    return ArchDims(
        family="llada",
        n_layers=config["n_layers"],
        d_model=d,
        n_heads=heads,
        n_kv_heads=n_kv,
        head_dim=d // heads,
        d_ff=config.get("mlp_hidden_size") or config["mlp_ratio"] * d,
        mlp_gated=True,
        vocab_size=rows,
        embedding_rows=rows,
        tied_embeddings=bool(config.get("weight_tying", False)),
        qkv_bias=bias or bool(config.get("include_qkv_bias", False)),
        o_bias=bias,
        mlp_bias=bias,
        qk_norm=False,
    )


def _nemotron_labs_diffusion(config: Mapping[str, Any]) -> ArchDims:
    """Nemotron-Labs-Diffusion (`model_type: nemotron_labs_diffusion`): a Ministral3 encoder plus
    one LM head, `diffusion_head`, used in both modes [sourced: modeling_nemotron_labs_diffusion.py
    and modeling_ministral.py of nvidia/Nemotron-Labs-Diffusion-3B @ 0d51902d, read 2026-11-28:
    `NemotronLabsDiffusionModel.__init__` builds `Ministral3Model` and `diffusion_head =
    nn.Linear(hidden, vocab, bias=False)` (L181-182); `Ministral3Attention` has q/k/v/o without
    bias and no q/k norm (L122-125); `Ministral3MLP` gate/up/down without bias (L205-207); two
    RMSNorms per layer and a final one]. So Llama-like dims with no biases and no q/k norm. Only
    `dlm_paradigm` 'bidirectional' (the pinned config) is modelled: 'block_diff' swaps in another
    attention class (L172-173). The parameter count equals the safetensors headers' (3831659520)
    [measured: tests/unit/test_speed_arch.py, tests/unit/data/safetensors_params.json]."""
    paradigm = config.get("dlm_paradigm", "bidirectional")
    if paradigm != "bidirectional":
        raise ValueError(f"dlm_paradigm={paradigm!r}: only 'bidirectional' is modelled")
    if config.get("sliding_window"):
        raise ValueError("sliding_window set: sliding-window attention is not modelled")
    return _llama_like(config, family="nemotron_labs_diffusion", qk_norm=False)


PARSERS: dict[str, Callable[[Mapping[str, Any]], ArchDims]] = {
    "qwen2": _qwen2,
    "Fast_dLLM_Qwen": _qwen2,
    "Dream": _qwen2,
    "qwen3": lambda c: _llama_like(c, family="qwen3", qk_norm=True),
    "a2d-qwen3": lambda c: _llama_like(c, family="qwen3", qk_norm=True),
    "llama": lambda c: _llama_like(c, family="llama", qk_norm=False),
    "llada": _llada,
    "nemotron_labs_diffusion": _nemotron_labs_diffusion,
}


def dims_from_config(config: Mapping[str, Any]) -> ArchDims:
    """Dims from a parsed `config.json` (or `PretrainedConfig.to_dict()`)."""
    model_type = config.get("model_type")
    if model_type not in PARSERS:
        raise ValueError(f"no dims parser for model_type {model_type!r}; known: {sorted(PARSERS)}")
    return PARSERS[model_type](config)


def fetch_config(key: str, *, local_files_only: bool | None = None) -> dict[str, Any]:
    """`config.json` of registry model `key` at its pinned revision (config only). Loads the repo's
    `.env` first (HF cache location and token), as the scripts do; `.env` only takes effect if
    huggingface_hub was not imported earlier in the process. `local_files_only=None` tries the
    cache first and then the Hub."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    from huggingface_hub import hf_hub_download

    entry = get_entry(key)

    def get(offline: bool) -> Path:
        return Path(
            hf_hub_download(
                entry["hf_id"],
                "config.json",
                revision=entry["revision"],
                local_files_only=offline,
            )
        )

    if local_files_only is None:
        try:
            path = get(True)
        except Exception:  # not cached yet (huggingface_hub raises several types here)
            path = get(False)
    else:
        path = get(local_files_only)
    return json.loads(path.read_text(encoding="utf-8"))


def load_dims(key: str, *, local_files_only: bool | None = None) -> ArchDims:
    """Dims of registry model `key` from its pinned `config.json`."""
    return dims_from_config(fetch_config(key, local_files_only=local_files_only))
