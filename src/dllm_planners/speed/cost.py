"""Analytic cost of one forward and of one sample, computed post hoc from the trace (`steps.jsonl`
`cost` rows: `q_tokens`, `n_ctx`, `n_logit_pos`, and the row's `role`). Pure CPU code; it never
loads a model. Research note (derivation, sources, what is measured):
vault/10-research/investigations/2026-11-02-analytic-forward-cost.md.

FLOPs (matmuls only, as `torch.utils.flop_counter.FlopCounterMode` counts them), per forward of B
sequences of q query tokens attending to n = n_ctx keys, with l = n_logit_pos LM-head rows. Exact
against the counter on CPU, tiny random models [measured: tests/unit/test_speed_flops_counter.py
(HF Qwen2, Qwen3, Llama, eager); tests/integration/test_speed_cost_trace.py (AR adapter + loop,
eager; Fast-dLLM v2 real remote code, SDPA MATH backend); tests/integration/
test_speed_cost_canvas.py (LLaDA, Dream, Qwen3 MDLM real remote code, SDPA MATH backend)]. The
counter misses attention under the default CPU SDPA kernel, not under the MATH backend.
    linear    = 2 B q L P_l,  P_l = 2 d d_q + 2 d d_kv + 3 d d_ff (gated MLP; 2 d d_ff if not)
    attention = 4 B q n d_q L  (QK^T and AV; GQA does not reduce it)
    lm_head   = 2 B l d V
    rope      = q d_h          (HF rotary `inv_freq @ position_ids`, once per forward; the default
                               position_ids have batch 1, so it does not scale with B; negligible.
                               0 for LLaDA: its rotary table is cached, not a per-forward matmul)
Biases, norms, activations and softmax are left out (not matmuls).

Bytes (each element `bytes_per_param` bytes; components kept apart):
    weights     non-embedding params + LM-head matrix (V d) + the B q gathered embedding rows,
                read once per forward
    kv_read     K/V of earlier forwards read by attention: 2 L d_kv B kv_read_tokens
    kv_write    K/V left in the persistent cache:          2 L d_kv B kv_write_tokens
    kv_copy     the `torch.cat` copy of the old cache (read + rewrite):
                2 * 2 L d_kv B kv_copy_tokens
    activations [hypothesis] every unfused op reads its inputs and writes its output once in HBM,
                fused attention (no materialized scores), plus the logits write (B l V)
`ai_core` = FLOPs / (weights + kv_read + kv_write); `ai_all` adds kv_copy and activations.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dllm_planners.decoding.types import ROLE_COMMIT, ROLE_DECODE, ROLE_PREFILL
from dllm_planners.speed.arch import ArchDims
from dllm_planners.trace.io import read_result, read_steps

# Families whose rotary embedding does no per-forward matmul [measured: LLaDA real remote code,
# tiny config, CPU: the counter was exactly d_h * q below the HF-style count].
NO_ROPE_MATMUL_FAMILIES = frozenset({"llada"})


@dataclass(frozen=True)
class FlopsBreakdown:
    linear: int = 0
    attention: int = 0
    lm_head: int = 0
    rope: int = 0

    @property
    def total(self) -> int:
        return self.linear + self.attention + self.lm_head + self.rope

    def __add__(self, other: FlopsBreakdown) -> FlopsBreakdown:
        return FlopsBreakdown(
            self.linear + other.linear,
            self.attention + other.attention,
            self.lm_head + other.lm_head,
            self.rope + other.rope,
        )


@dataclass(frozen=True)
class BytesBreakdown:
    weights: float = 0
    kv_read: float = 0
    kv_write: float = 0
    kv_copy: float = 0
    activations: float = 0

    @property
    def core(self) -> float:
        """Weights and logical KV traffic: no implementation copy, no activations."""
        return self.weights + self.kv_read + self.kv_write

    @property
    def total(self) -> float:
        return self.core + self.kv_copy + self.activations

    def __add__(self, other: BytesBreakdown) -> BytesBreakdown:
        return BytesBreakdown(
            self.weights + other.weights,
            self.kv_read + other.kv_read,
            self.kv_write + other.kv_write,
            self.kv_copy + other.kv_copy,
            self.activations + other.activations,
        )


def _ratio(num: float, den: float) -> float | None:
    return None if den <= 0 else num / den


@dataclass(frozen=True)
class ForwardCostEstimate:
    flops: FlopsBreakdown
    bytes: BytesBreakdown

    @property
    def ai_core(self) -> float:
        return self.flops.total / self.bytes.core

    @property
    def ai_all(self) -> float:
        return self.flops.total / self.bytes.total


def _activation_elements_per_token(dims: ArchDims) -> int:
    """Elements read + written per query token and layer under the simple model of the module
    docstring [hypothesis]: 2 RMSNorms (4d), Q/K/V input reads (3d) and outputs (d_q + 2 d_kv),
    RoPE on q and k (2 (d_q + d_kv)), fused attention reading q and this forward's K/V and writing
    its output (2 d_q + 2 d_kv), O (d_q + d), 2 residual adds (6d), MLP: gated reads 2d, writes
    2 d_ff, act*mul 3 d_ff, down d_ff + d; not gated reads d, writes d_ff, act 2 d_ff, down
    d_ff + d."""
    d, d_q, d_kv, d_ff = dims.d_model, dims.d_q, dims.d_kv, dims.d_ff
    attn = 4 * d + 3 * d + (d_q + 2 * d_kv) + 2 * (d_q + d_kv) + (2 * d_q + 2 * d_kv) + (d_q + d)
    mlp = (2 * d + 6 * d_ff + d) if dims.mlp_gated else (d + 4 * d_ff + d)
    return attn + 6 * d + mlp


def forward_cost(
    dims: ArchDims,
    q_tokens: int,
    n_ctx: int,
    n_logit_pos: int,
    *,
    batch: int = 1,
    kv_read_tokens: int = 0,
    kv_write_tokens: int = 0,
    kv_copy_tokens: int = 0,
    bytes_per_param: float = 2,
) -> ForwardCostEstimate:
    """Analytic FLOPs and bytes of one forward (formulas in the module docstring). Token counts
    are per sequence; `batch` sequences share the weight read. `bytes_per_param` is also the
    element size of the KV cache and the activations (2 for bf16/fp16)."""
    if batch < 1 or q_tokens < 1:
        raise ValueError(f"batch and q_tokens must be >= 1, got {batch}, {q_tokens}")
    if n_ctx < q_tokens:
        raise ValueError(f"n_ctx ({n_ctx}) < q_tokens ({q_tokens})")
    if not 0 <= n_logit_pos <= q_tokens:
        raise ValueError(f"n_logit_pos ({n_logit_pos}) must be in [0, q_tokens={q_tokens}]")
    cached = n_ctx - q_tokens
    if not (0 <= kv_read_tokens <= cached and 0 <= kv_copy_tokens <= cached):
        raise ValueError(f"KV read/copy tokens must be in [0, n_ctx - q_tokens = {cached}]")
    if not 0 <= kv_write_tokens <= q_tokens:
        raise ValueError(f"kv_write_tokens ({kv_write_tokens}) must be in [0, {q_tokens}]")
    b, q, n, n_l = batch, q_tokens, n_ctx, dims.n_layers
    flops = FlopsBreakdown(
        linear=2 * b * q * n_l * dims.layer_matmul_params,
        attention=4 * b * q * n * dims.d_q * n_l,
        lm_head=2 * b * n_logit_pos * dims.d_model * dims.vocab_size,
        # HF default position_ids have batch 1, so no factor B; LLaDA caches its rotary table
        # (modeling_llada.py L363-395, an einsum outer product computed once), so no matmul
        rope=0 if dims.family in NO_ROPE_MATMUL_FAMILIES else q * dims.head_dim,
    )
    kv_per_token = 2 * n_l * dims.d_kv * b * bytes_per_param
    weights = dims.non_embedding_params + dims.vocab_size * dims.d_model + b * q * dims.d_model
    act = b * (q * (n_l * _activation_elements_per_token(dims) + 3 * dims.d_model))
    act += b * n_logit_pos * dims.vocab_size  # logits written
    return ForwardCostEstimate(
        flops=flops,
        bytes=BytesBreakdown(
            weights=weights * bytes_per_param,
            kv_read=kv_read_tokens * kv_per_token,
            kv_write=kv_write_tokens * kv_per_token,
            kv_copy=2 * kv_copy_tokens * kv_per_token,
            activations=act * bytes_per_param,
        ),
    )


# --- KV traffic per family and role (what each adapter does; table and file:line in the note) ---

KV_AR_DYNAMIC_CACHE = "ar-dynamic-cache"  # models/ar.py: HF DynamicCache, prefill + 1-token decodes
KV_FAST_DLLM_V2 = "fast-dllm-v2-prefix-cache"  # models/fast_dllm_v2.py: prefix cache, block feeds
KV_NO_CACHE = "no-cache"  # models/mdlm.py (LLaDA, Qwen3 MDLM): whole canvas every forward
KV_DREAM = "dream-throwaway-cache"  # models/dream.py: whole canvas, K/V written to a new cache
# models/nemotron.py, models/nemotron_batch.py: the K/V of the prompt and of committed blocks is
# kept; the 32-position block is recomputed at every denoise forward against it
KV_NEMOTRON = "nemotron-prefix-cache"


@dataclass(frozen=True)
class KVTraffic:
    read: int  # cached positions attention reads
    write: int  # positions appended to the cache
    copy: int  # cached positions `torch.cat` reads and rewrites


def kv_traffic(policy: str, role: str, *, q_tokens: int, n_ctx: int) -> KVTraffic:
    """Positions of KV read, written and copied by one forward, from its role and shape.
    c = n_ctx - q_tokens are the positions cached before the forward.

    - AR (`DynamicCache`, transformers 4.57.6 cache_utils.py L119-120 `torch.cat`): prefill writes
      the prompt (models/ar.py L160, L164); decode feeds 1 token, reads c, writes 1, copies c
      (L178, L190).
    - Fast-dLLM v2: prefill writes the usable prompt (fast_dllm_v2.py L128-139,
      `update_past_key_values=True`); decode feeds the whole block, reads c and writes nothing,
      but the remote code concatenates the cache into a temporary (L146-152, L172; modeling.py
      L229-231); commit feeds the block again, reads c, writes q, copies c (L181-194; modeling.py
      L226-228).
    - Nemotron-Labs-Diffusion (diffusion key): the same shape as Fast-dLLM v2. Prefill (causal,
      `use_cache=True`) writes the prompt; a denoise forward feeds the block of 32 with
      `use_cache=False`, so the remote attention concatenates the cache into temporaries
      (`torch.cat([old_k, key_states])`, read c, copy c) and writes nothing; the commit feeds the
      block with `use_cache=True` (DynamicCache `update`: read c, write q, copy c) [sourced:
      modeling_ministral.py of nvidia/Nemotron-Labs-Diffusion-3B @ 0d51902d L154-162, read
      2026-11-28; the adapters' calls: models/nemotron.py `forward_window` / `after_window`,
      models/nemotron_batch.py `_diffusion`]. The AR key uses `ar-dynamic-cache`.
    - No cache (LLaDA, Qwen3 MDLM; mdlm.py L97-99, L120): nothing.
    - Dream: nothing read, the whole canvas written to a throwaway DynamicCache (dream.py L204;
      modeling_dream.py L650, L667-668, L401-403) [measured: tests/unit/test_speed_kv_dream.py].
    """
    c = n_ctx - q_tokens
    table: dict[tuple[str, str], KVTraffic] = {
        (KV_AR_DYNAMIC_CACHE, ROLE_PREFILL): KVTraffic(0, q_tokens, 0),
        (KV_AR_DYNAMIC_CACHE, ROLE_DECODE): KVTraffic(c, q_tokens, c),
        (KV_FAST_DLLM_V2, ROLE_PREFILL): KVTraffic(0, q_tokens, 0),
        (KV_FAST_DLLM_V2, ROLE_DECODE): KVTraffic(c, 0, c),
        (KV_FAST_DLLM_V2, ROLE_COMMIT): KVTraffic(c, q_tokens, c),
        (KV_NEMOTRON, ROLE_PREFILL): KVTraffic(0, q_tokens, 0),
        (KV_NEMOTRON, ROLE_DECODE): KVTraffic(c, 0, c),
        (KV_NEMOTRON, ROLE_COMMIT): KVTraffic(c, q_tokens, c),
        (KV_NO_CACHE, ROLE_DECODE): KVTraffic(0, 0, 0),
        (KV_DREAM, ROLE_DECODE): KVTraffic(0, q_tokens, 0),
    }
    if (policy, role) not in table:
        raise ValueError(f"policy {policy!r} records no {role!r} forwards")
    if policy in (KV_NO_CACHE, KV_DREAM) and c != 0:
        raise ValueError(
            f"{policy!r} forwards see the whole canvas; got n_ctx {n_ctx} > q {q_tokens}"
        )
    return table[(policy, role)]


# The dLLMs of configs/models.yaml; AR entries (`paradigm: autoregressive`) all use DynamicCache.
# A new dLLM must be added here on purpose (its cache use read from its adapter and remote code).
DLLM_KV_POLICIES = {
    "fast-dllm-v2-1.5b": KV_FAST_DLLM_V2,
    "fast-dllm-v2-7b": KV_FAST_DLLM_V2,
    "qwen3-0.6b-mdlm": KV_NO_CACHE,
    "llada-8b-instruct": KV_NO_CACHE,
    "dream-7b-instruct": KV_DREAM,
    "nemotron-labs-diffusion-3b": KV_NEMOTRON,
}


def kv_policy_for(key: str, *, paradigm: str | None = None) -> str:
    """KV policy of a registry model. `paradigm` defaults to the registry's. An adapter key
    (registry `adapter_of`) has its base's policy: a LoRA adapter does not change cache use
    (its extra matmuls are not costed here). The registry is read only for a key not listed."""
    if key in DLLM_KV_POLICIES:
        return DLLM_KV_POLICIES[key]
    if paradigm != "autoregressive":
        from dllm_planners.models.registry import get_entry, resolve_base

        base = resolve_base(key)
        if base in DLLM_KV_POLICIES:
            return DLLM_KV_POLICIES[base]
        if paradigm is None:
            paradigm = get_entry(key)["paradigm"]
    if paradigm == "autoregressive":
        return KV_AR_DYNAMIC_CACHE
    raise KeyError(f"no KV policy for dLLM {key!r}; add it to DLLM_KV_POLICIES")


def step_cost(
    dims: ArchDims,
    policy: str,
    row: Mapping[str, Any],
    *,
    batch: int = 1,
    bytes_per_param: float = 2,
) -> ForwardCostEstimate:
    """Cost of the forward of one `steps.jsonl` row."""
    c = row["cost"]
    q, n, n_logit = int(c["q_tokens"]), int(c["n_ctx"]), int(c["n_logit_pos"])
    kv = kv_traffic(policy, row["role"], q_tokens=q, n_ctx=n)
    return forward_cost(
        dims,
        q,
        n,
        n_logit,
        batch=batch,
        kv_read_tokens=kv.read,
        kv_write_tokens=kv.write,
        kv_copy_tokens=kv.copy,
        bytes_per_param=bytes_per_param,
    )


# --- per sample ---


@dataclass(frozen=True)
class RoleCost:
    n_forwards: int = 0
    flops: FlopsBreakdown = field(default_factory=FlopsBreakdown)
    bytes: BytesBreakdown = field(default_factory=BytesBreakdown)

    def add(self, est: ForwardCostEstimate) -> RoleCost:
        return RoleCost(self.n_forwards + 1, self.flops + est.flops, self.bytes + est.bytes)


@dataclass(frozen=True)
class SampleCost:
    """Analytic totals of one sample. Token counts:
    - `n_content`: output tokens before the first stop token (the `n_kept` of
      analysis/aggregate.py);
    - `n_generated`: `result.json` `output_ids` (cut after the first stop, stop included), so it
      is `n_content + 1` whenever the sample stopped on a stop token, also for LLaDA / Dream;
    - `n_revealed`: distinct positions revealed in the steps (`chosen`), which for full-canvas
      models includes the positions after the stop that the decode also filled.
    The spec's "content and raw" (02-metrics.md §1.3, as for TPF) map to
    `flops_per_content_token` and `flops_per_revealed_token`; `flops_per_generated_token` is
    neither for full-canvas models. Ratios (per token, per word, AI) are None when their
    denominator is 0 (or no word count)."""

    n_forwards: int
    flops: FlopsBreakdown
    bytes: BytesBreakdown
    by_role: dict[str, RoleCost]
    n_content: int
    n_generated: int
    n_revealed: int
    n_words: int | None

    @property
    def ai_core(self) -> float | None:
        return _ratio(self.flops.total, self.bytes.core)

    @property
    def ai_all(self) -> float | None:
        return _ratio(self.flops.total, self.bytes.total)

    @property
    def flops_per_content_token(self) -> float | None:
        return _ratio(self.flops.total, self.n_content)

    @property
    def flops_per_generated_token(self) -> float | None:
        return _ratio(self.flops.total, self.n_generated)

    @property
    def flops_per_revealed_token(self) -> float | None:
        return _ratio(self.flops.total, self.n_revealed)

    @property
    def flops_per_word(self) -> float | None:
        return None if self.n_words is None else _ratio(self.flops.total, self.n_words)


def n_content_tokens(output_ids: Sequence[int], stop_ids: Iterable[int]) -> int:
    stops = set(stop_ids)
    return next((i for i, tok in enumerate(output_ids) if tok in stops), len(output_ids))


def sample_cost(
    steps: Sequence[Mapping[str, Any]],
    result: Mapping[str, Any],
    dims: ArchDims,
    policy: str,
    stop_ids: Iterable[int],
    *,
    n_words: int | None = None,
    batch: int = 1,
    bytes_per_param: float = 2,
) -> SampleCost:
    """Totals over the forwards of one sample (`steps.jsonl` rows and `result.json`). `stop_ids`
    is the run's stop set (`manifest.model.stop_ids`); `n_words` the output word count, from the
    word-counting code elsewhere (None: no FLOPs per word)."""
    by_role: dict[str, RoleCost] = {}
    for row in steps:
        est = step_cost(dims, policy, row, batch=batch, bytes_per_param=bytes_per_param)
        by_role[row["role"]] = by_role.get(row["role"], RoleCost()).add(est)
    flops, nbytes = FlopsBreakdown(), BytesBreakdown()
    for role_cost in by_role.values():
        flops, nbytes = flops + role_cost.flops, nbytes + role_cost.bytes
    output_ids = list(result["output_ids"])
    return SampleCost(
        n_forwards=len(steps),
        flops=flops,
        bytes=nbytes,
        by_role=by_role,
        n_content=n_content_tokens(output_ids, stop_ids),
        n_generated=len(output_ids),
        n_revealed=len({pos for row in steps for pos in row["chosen"]}),
        n_words=n_words,
    )


def read_sample_cost(
    sample_dir: Path,
    dims: ArchDims,
    policy: str,
    stop_ids: Iterable[int],
    **kwargs: Any,
) -> SampleCost:
    """`sample_cost` over a sample directory written by the harness (`trace/io.py`)."""
    return sample_cost(
        read_steps(sample_dir), read_result(sample_dir), dims, policy, stop_ids, **kwargs
    )
