"""Acceptance tests of a PEFT LoRA adapter on the REAL Nemotron-Labs-Diffusion-3B weights (bf16,
CUDA), the exactness tests of the Spanish fine-tune design (vault/10-research/investigations/
2026-12-01-nemotron-spanish-finetune-design.md §6.1):
- X1: with the adapter loaded, AR mode gives exactly M0's tokens (B = 1 on the first 16 prompts,
  B = 32 on all 32 as one real batch) and the LoRA layers are never called;
- X2: with the adapter loaded but forced off (`adapter_forced_off` around the whole decode), PARD
  gives exactly M0's tokens at B = 1 and B = 32, and hooks on every `lora_A` count zero calls;
- X4: the Task 6 checks on real weights, bf16, train mode: cache leak, prefix-only reference,
  prefix sensitivity, the partial last block on the decoder's own canvas, the teacher index (the
  AR logit at j - 1 teaches j), the teacher pass with zero LoRA calls and the student block with
  exactly one call per LoRA layer. The partial-block logit delta is judged on a second, fp32
  load (bf16 kernel noise between the decoder's and the student's caches reached 2.625 at S1;
  see FP32_CROSS_PATH_ATOL) and only recorded in bf16;
- reload: the adapter saved and reloaded onto a FRESH base load has the same LoRA tensors as its
  file and as the original, the same denoise logits and PARD tokens, and passes X1 and X2 at B = 1;
- the adapter, when enabled, changes PARD's denoise logits (a silently disabled or zero adapter
  fails), and in enabled PARD decodes (B = 1 and B = 32) every denoise forward calls each LoRA
  layer exactly once while no causal forward (prefill, commit) calls any.
X1 and X2 also run a positive control: a denoise forward with the adapter enabled must call the
LoRA layers, so identity is never explained by an adapter that is not there.

Adapters under test:
- default (stage S1): a random NONZERO LoRA, r = 32, alpha = 64, dropout 0, the 7 targets of every
  encoder layer (the trainer's config), A from PEFT's seeded init, B drawn N(0, LORA_B_STD) with a
  seeded generator (PEFT's default B = 0 would make every identity test pass trivially). It is
  saved with `save_embedding_layers=False` and every test loads it through `attach_adapter` onto a
  fresh base load; the reload test compares against the in-memory original;
- `FT_ADAPTER_KEYS=k1,k2` (registry keys, before evaluation): the trained adapters, through the
  production loader (`verify_adapter_entry`, then `load_nemotron`, which runs `attach_adapter`
  with the fingerprint check and `step.json` for `*-ft-*` keys). The reload test compares a second
  fresh load against the first.
- `FT_REQUIRE_KEYS=1`: a missing or empty `FT_ADAPTER_KEYS` fails every test (no fallback to the
  random adapter), and so does a missing GPU or missing weights (no skip: a skipped gate is not a
  passed gate).
- `FT_RECORD=<path>`: one JSON, written atomically (temp file + `os.replace`) twice: at module
  setup a stub (`status: running`, start time, git SHA and dirty flag, model revision, GPU,
  versions) that replaces any earlier record, so a crash cannot leave a stale passing one; at
  teardown, even when tests fail, the final record (`status: complete`, each adapter's key, path,
  registry and loaded fingerprint and step, every test's outcome with X1 and X2 per adapter and
  batch size and the mismatching item ids, peak memory per phase, `expected_tests` and
  `all_passed`, true only when every expected test passed). A reader must require
  `status == "complete"` and `all_passed`.

Settings are the evaluation's (configs/experiments/nemo-a-mgsm.yaml and the ft-es specs): bf16,
greedy, PARD = threshold-prefix tau 0.9 in blocks of 32, max_new_tokens 512. Prompts: the first 32
Spanish items of datasets/mgsm-cot-0shot-v1-main.jsonl in the bench's deterministic order
(`select_items`), encoded as a bench cell encodes them. Only the X4 partial-block decode uses
max_new_tokens 64 (two blocks: it only needs noisy canvases, as the CPU oracle does).

One model is resident at a time (about 8 GB of bf16 weights [hypothesis: ~4B parameters x 2
bytes]; X4's fp32 load peaked at 14.9 GiB at S1 [measured]); M0's tokens are computed once, first,
and kept on the CPU. The tests never bind a model
in their own frame (per-label work runs in `run_*` helpers) and `outcome` clears the locals of
finished frames on an exception, so the session's reference is the only one when it switches
adapters; the record keeps the allocated memory just before each load as evidence.

HUMAN RUNS THIS (S1 on the lab 4090 or the L4; again with FT_ADAPTER_KEYS before evaluation):
  uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py -v -s
First GPU run: S1, 2026-12-03, L4, random adapter, at 54c6cba (before the fp32 partial-block
check): 6 of 7 passed; X4's partial block failed in bf16 at 2.625 > 2.5, and the same check gave
2.2e-4 in fp32 [measured: vault/30-experiments/2026-12-03-ft-es-smoke.md; not reviewed by a
human]. The fp32 judgement of that check has NOT RUN on a GPU yet. The tolerances below are our
choice; the CPU oracles (tests/oracle/test_nemotron_tiny_lora.py and
tests/oracle/test_ft_passes_tiny.py) back the equalities on tiny models.
"""

from __future__ import annotations

import gc
import json
import math
import os
import traceback
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import torch

from dllm_planners.analysis import nemotron_smoke as S
from dllm_planners.analysis.ar_gate import first_divergence
from dllm_planners.data.io import read_dataset
from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import OneSlotWindow, PromptAlignedBlocks
from dllm_planners.models.nemotron import (
    BLOCK,
    MASK_ID,
    PAD_ID,
    STOP_ID,
    NemotronAdapter,
    diffusion_mode,
    load_nemotron,
)
from dllm_planners.models.nemotron_ar import NemotronARAdapter
from dllm_planners.models.nemotron_attention import padded_attention
from dllm_planners.models.nemotron_batch import decode_batch_nemotron
from dllm_planners.models.nemotron_lora import (
    ADAPTER_SCOPE,
    LORA_TARGETS,
    adapter_fingerprint,
    adapter_forced_off,
    adapter_info,
    attach_adapter,
    import_peft,
    lora_layers,
    verify_adapter_entry,
)
from dllm_planners.models.registry import get_entry, is_adapter_key, resolve_base
from dllm_planners.training.layout import pack_batch
from dllm_planners.training.masks import draw, student_input
from dllm_planners.training.passes import cropped_cache, student_block, teacher_pass

pytestmark = pytest.mark.gpu

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets" / S.DATASETS["mgsm"]
LANG = "es"
N_PROMPTS = 32  # one real B = 32 batch
N_B1 = 16  # the first 16 at B = 1
MAX_NEW = 512  # the evaluation's max_new_tokens (a multiple of 32)
X4_MAX_NEW = 2 * BLOCK  # X4's partial-block decode only (see the module doc)
TAU = S.TAU  # 0.9, PARD
N_PROBE = 4  # PARD prompts of the reload probe
N_LOGIT_PROBE = 2  # prompts whose first denoise block's logits the reload probe keeps

LORA_R = 32
LORA_ALPHA = 64
LORA_SEED = 0
# std of the random B: with A at PEFT's kaiming init the update is a few percent of each base
# projection's output [hypothesis: back-of-envelope, not measured], enough to move the logits
# without the model collapsing to one token.
LORA_B_STD = 0.02
RANDOM_LABEL = f"random-r{LORA_R}-seed{LORA_SEED}"

# Tolerances, OUR CHOICE (first GPU values from S1 noted per constant), max |delta logit| over the
# compared block x vocab:
# - SAME_PATH_ATOL: two forwards of the same computation on the same shapes, where only tokens
#   the compared positions cannot see changed (the leak check, row independence, the reload).
#   Expected bit-identical [hypothesis]; a leak moves the logits by order 1 or more.
SAME_PATH_ATOL = 1e-2
# - CROSS_PATH_ATOL: the student vs a prefix-only harness forward that builds its cache another
#   way, in bf16 (X4's `prefix_only_delta`). bf16 noise between equivalent paths reached 1.64 on
#   the smoke (masked vs stock attention, real weights, L4, 2026-11-28 [measured:
#   tests/gpu/test_nemotron_gpu.py docstring]); `prefix_only_delta` was 0.69 at S1 [measured:
#   vault/30-experiments/2026-12-03-ft-es-smoke.md]. The same-path leak check above is the
#   strict one.
CROSS_PATH_ATOL = 2.5
# - FP32_CROSS_PATH_ATOL: X4's partial-block check (the training student vs the decoder's own
#   denoise forwards, whose caches come from its incremental prefill and commits) is judged in
#   fp32. In bf16 the two paths differ by kernel noise alone: max 2.625 (median 0.68 over 91
#   forward x row maxima) at S1, where fp32 gave 2.2e-4 on the same check [measured:
#   vault/30-experiments/2026-12-03-ft-es-smoke.md, L4, random adapter, one prompt pair; not
#   reviewed by a human]. A bf16 tolerance loose enough to pass that noise could hide a real
#   crop or position error, so bf16's delta is recorded and never judged, as the padding check of
#   analysis/nemotron_smoke does (Ciro, 2026-12-03). OUR CHOICE: 1e-2, ~45x the fp32 measurement.
FP32_CROSS_PATH_ATOL = 1e-2
# - MOVE_MIN: the least change that counts as "the logits moved" (prefix sensitivity, adapter
#   on vs forced off). Above SAME_PATH_ATOL by a wide margin.
MOVE_MIN = 0.1
# Teacher index (X4): agreement of argmax(teacher AR logits) with M0's own greedy AR tokens. Not
# 1.0: the teacher is one padded bf16 forward over the whole sequence, M0 decoded token by token
# at B = 1, so near ties can flip [hypothesis]. An off-by-one index agrees only where the text
# repeats a token, expected far below [hypothesis]. Both numbers are OUR CHOICE.
TEACHER_ALIGN_MIN = 0.9
TEACHER_ALIGN_MARGIN = 0.5  # aligned minus each of the +-1 shifts


# --------------------------------------------------------------------------------------------
# environment and record


def requested_keys() -> list[str]:
    raw = os.environ.get("FT_ADAPTER_KEYS", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


def keys_required() -> bool:
    return os.environ.get("FT_REQUIRE_KEYS", "") == "1"


def unavailable(reason: str) -> None:
    """Skip, or fail under FT_REQUIRE_KEYS=1 (the pre-evaluation gate must not pass by skipping)."""
    if keys_required():
        pytest.fail(f"FT_REQUIRE_KEYS=1 and {reason}")
    pytest.skip(reason)


# record key -> test function: a record is `all_passed` only when every one of them passed
EXPECTED_TESTS = {
    "x1": "test_x1_ar_mode_identical_with_adapter",
    "x2": "test_x2_pard_identical_when_forced_off",
    "x4": "test_x4_no_leak_and_prefix_sensitivity_bf16",
    "reload": "test_reload_roundtrip_on_fresh_base",
    "changes": "test_adapter_changes_pard_when_enabled",
}


def write_record(rec: dict[str, Any]) -> None:
    """Write FT_RECORD atomically (temp file in the same directory, then `os.replace`)."""
    path = os.environ.get("FT_RECORD")
    if not path:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec, indent=2, sort_keys=True, default=str), "utf-8")
    os.replace(tmp, out)


def provenance() -> dict[str, Any]:
    """Git SHA and dirty flag, the base model's pinned revision, GPU and versions."""
    from importlib import metadata

    from dllm_planners.trace.manifest import git_info, hardware_info, version_info

    try:
        peft_version = metadata.version("peft")
    except metadata.PackageNotFoundError:
        peft_version = None
    entry = get_entry(S.DLLM_KEY)
    return {
        "git": git_info(),
        "model": {"key": S.DLLM_KEY, "hf_id": entry["hf_id"], "revision": entry["revision"]},
        "hardware": hardware_info(),
        "versions": {**version_info(), "peft": peft_version},
    }


@pytest.fixture(scope="module", autouse=True)
def record() -> Iterator[dict[str, Any]]:
    """The FT_RECORD JSON. At setup a stub (`status: running`, start time, provenance) replaces
    any earlier record, so a crash or a module that never runs cannot leave a stale passing one;
    at teardown the final record (`status: complete`, outcomes, `all_passed`) replaces the stub.
    Both writes are atomic."""
    rec: dict[str, Any] = {
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "module": "tests/gpu/test_ft_adapter_gpu.py",
        "expected_tests": dict(EXPECTED_TESTS),
        "all_passed": False,
        "adapter_keys": requested_keys(),
        "require_keys": keys_required(),
        "mode": "trained" if requested_keys() else "random",
        "settings": {
            "dtype": "bfloat16",
            "max_new_tokens": MAX_NEW,
            "pard": {"kind": "threshold-prefix", "tau": TAU, "block": BLOCK},
            "dataset": str(DATASET.relative_to(ROOT)),
            "lang": LANG,
            "n_prompts": N_PROMPTS,
            "n_b1": N_B1,
        },
        "adapters": {},
        "peak_allocated_gib": {},  # per phase: "m0" and each adapter label
        "tests": {},
    }
    try:
        rec["provenance"] = provenance()
    except Exception as err:  # never lose the stub over a provenance failure; record it
        rec["provenance_error"] = f"{type(err).__name__}: {err}"
    write_record(rec)
    try:
        yield rec
    finally:
        rec["status"] = "complete"
        rec["finished_at"] = datetime.now(UTC).isoformat()
        rec["all_passed"] = all(
            rec["tests"].get(key, {}).get("status") == "passed" for key in EXPECTED_TESTS
        )
        write_record(rec)


@contextmanager
def outcome(rec: dict[str, Any], name: str) -> Iterator[dict[str, Any]]:
    """`rec["tests"][name]`, with `status` running -> passed | failed | error. On an exception the
    locals of the finished frames in its traceback are cleared (`traceback.clear_frames`): pytest
    keeps the traceback, and a frame holding a model would keep it resident beside the next one.
    The tests never bind a model in their own (still running) frame; per-label work runs in
    helper functions."""
    entry: dict[str, Any] = {"status": "running"}
    rec["tests"][name] = entry
    try:
        yield entry
    except AssertionError as err:
        entry["status"] = "failed"
        entry["message"] = str(err)[:2000]
        traceback.clear_frames(err.__traceback__)
        raise
    except BaseException as err:  # also pytest's fail / skip outcomes
        entry["status"] = f"error: {type(err).__name__}"
        entry["message"] = str(err)[:2000]
        traceback.clear_frames(err.__traceback__)
        raise
    else:
        entry["status"] = "passed"


# --------------------------------------------------------------------------------------------
# helpers


def release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LoraCalls:
    """Counts forward calls of every `lora_A` module of the model (a disabled LoRA layer never
    calls `lora_A`: nemotron_lora module doc), and splits them per model forward: every forward
    (the full model or the encoder alone, as the AR path calls it) enters encoder layer 0 once,
    so a pre-hook there opens a new forward and records its mode (layer 0's `diffusion_lm`, as
    the CPU oracle's `LoraSpy` does). `per_forward()` gives (bidirectional, lora calls) pairs."""

    def __init__(self, model: Any) -> None:
        self.n = 0
        self.handles = [
            mod.register_forward_pre_hook(self._pre)
            for layer in lora_layers(model)
            for mod in layer.lora_A.values()
        ]
        if not self.handles:
            raise AssertionError("the model holds no LoRA layer to hook")
        self.layer0_attn = model.encoder.layers[0].self_attn
        self.starts: list[tuple[bool, int]] = []  # (mode, self.n when the forward began)
        self.handles.append(model.encoder.layers[0].register_forward_pre_hook(self._forward))

    def _pre(self, *_: Any) -> None:
        self.n += 1

    def _forward(self, *_: Any) -> None:
        self.starts.append((bool(self.layer0_attn.diffusion_lm), self.n))

    def mark(self) -> int:
        """The index of the next forward (slice `per_forward()[mark:]` for a later phase)."""
        return len(self.starts)

    def per_forward(self) -> list[tuple[bool, int]]:
        ends = [n for _, n in self.starts[1:]] + [self.n]
        return [(mode, end - n) for (mode, n), end in zip(self.starts, ends, strict=True)]

    def close(self) -> None:
        for h in self.handles:
            h.remove()


def forward_profile(forwards: list[tuple[bool, int]], n_lora: int) -> dict[str, Any]:
    """Counts of causal and bidirectional forwards, and how many break the adapter scope: a
    causal forward with any LoRA call, a bidirectional one without exactly `n_lora` calls (one
    per LoRA layer)."""
    causal = [c for mode, c in forwards if not mode]
    bidir = [c for mode, c in forwards if mode]
    return {
        "n_causal": len(causal),
        "n_bidirectional": len(bidir),
        "causal_with_lora": sum(c != 0 for c in causal),
        "bidirectional_not_n_lora": sum(c != n_lora for c in bidir),
        "lora_calls": sum(causal) + sum(bidir),
    }


def scope_ok(profile: dict[str, Any]) -> bool:
    """Both kinds of forward ran, and none broke the adapter scope."""
    return (
        profile["n_causal"] > 0
        and profile["n_bidirectional"] > 0
        and profile["causal_with_lora"] == 0
        and profile["bidirectional_not_n_lora"] == 0
    )


@contextmanager
def lora_calls(model: Any) -> Iterator[LoraCalls]:
    spy = LoraCalls(model)
    try:
        yield spy
    finally:
        spy.close()


def check_lora_layout(model: Any) -> int:
    """The trainer's scope: LoRA on the 7 targets of every encoder layer and nowhere else.
    Returns the number of LoRA layers (7 x layers)."""
    ids = {id(m) for m in lora_layers(model)}
    names = [n for n, m in model.named_modules() if id(m) in ids]
    n_layers = len(model.encoder.layers)
    expected = {
        f"encoder.layers.{i}.{part}.{t}"
        for i in range(n_layers)
        for part, targets in (("self_attn", LORA_TARGETS[:4]), ("mlp", LORA_TARGETS[4:]))
        for t in targets
    }
    assert set(names) == expected and len(names) == len(expected), (
        f"LoRA layers differ from the 7 targets x {n_layers} encoder layers: "
        f"extra {sorted(set(names) - expected)[:3]}, missing {sorted(expected - set(names))[:3]}"
    )
    return len(names)


def lora_tensors(model: Any) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if ".lora_" in n}


def file_tensor_name(name: str) -> str:
    """Saved name `base_model.model.X.lora_A.weight` -> in-model `X.lora_A.default.weight`."""
    prefix = "base_model.model."
    assert name.startswith(prefix) and name.endswith(".weight"), name
    return name[len(prefix) : -len(".weight")] + ".default.weight"


def device_of(model: Any) -> torch.device:
    return next(model.parameters()).device


def pard_b1(model: Any, ids: list[int]) -> tuple[int, ...]:
    adapter = NemotronAdapter(model, max_new_tokens=MAX_NEW)
    stop = StopPolicy(stop_ids=(STOP_ID,), mask_id=MASK_ID)
    planner = build_planner("threshold-prefix", tau=TAU)
    prompt = torch.tensor(ids, device=device_of(model))
    with torch.no_grad():
        res = decode(adapter, planner, PromptAlignedBlocks(BLOCK), stop, prompt, MAX_NEW)
    return tuple(res.output_ids)


def pard_b32(model: Any, prompts: list[list[int]]) -> list[tuple[int, ...]]:
    planner = build_planner("threshold-prefix", tau=TAU)
    with torch.no_grad():
        res = decode_batch_nemotron(model, prompts, MAX_NEW, mode="diffusion", planner=planner)
    return [tuple(r.output_ids) for r in res.rows]


def ar_b1(model: Any, ids: list[int], stop_ids: tuple[int, ...]) -> tuple[int, ...]:
    adapter = NemotronARAdapter(model, stop_ids=stop_ids)
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=adapter.spec.mask_id, early_exit=True)
    prompt = torch.tensor(ids, device=device_of(model))
    with torch.no_grad():
        res = decode(adapter, build_planner("top-k", k=1), OneSlotWindow(), stop, prompt, MAX_NEW)
    return tuple(res.output_ids)


def ar_b32(
    model: Any, prompts: list[list[int]], stop_ids: tuple[int, ...]
) -> list[tuple[int, ...]]:
    with torch.no_grad():
        res = decode_batch_nemotron(model, prompts, MAX_NEW, mode="ar", stop_ids=stop_ids)
    return [tuple(r.output_ids) for r in res.rows]


def denoise_logits(model: Any, ids: list[int], *, forced_off: bool = False) -> torch.Tensor:
    """`[32, V]` float CPU logits of the first denoise forward after the prompt, as
    `NemotronAdapter` runs it: causal prefill (cache kept), the forced first token + 31 masks fed
    against a copy of the cache with diffusion on. `forced_off`: inside `adapter_forced_off`."""
    dev = device_of(model)
    prompt = torch.tensor([ids], device=dev)
    with torch.no_grad():
        with diffusion_mode(model, on=False):
            out = model(prompt, use_cache=True, use_causal_mask=True)
        first = int(out.logits[0, -1].argmax())
        block = torch.tensor([[first] + [MASK_ID] * (BLOCK - 1)], device=dev)
        cache = cropped_cache(out.past_key_values, len(ids))
        del out
        with adapter_forced_off(model) if forced_off else nullcontext():
            with diffusion_mode(model, on=True):
                logits = model(block, past_key_values=cache, use_cache=False).logits[0]
    return logits.float().cpu()


def max_delta(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max())


def compare(
    item_ids: list[str], want: list[tuple[int, ...]], got: list[tuple[int, ...]]
) -> dict[str, Any]:
    bad = [
        {"id": i, "first_divergence": first_divergence(w, g)}
        for i, w, g in zip(item_ids, want, got, strict=True)
        if w != g
    ]
    return {"n": len(want), "n_identical": len(want) - len(bad), "mismatches": bad}


# --------------------------------------------------------------------------------------------
# the session: M0 references, the adapters, one resident model


@dataclass
class Probe:
    """What the reload test compares: LoRA tensors, first-block denoise logits, PARD tokens."""

    lora: dict[str, torch.Tensor]
    logits: list[torch.Tensor]
    pard: list[tuple[int, ...]]


class Session:
    def __init__(self, rec: dict[str, Any], tmp_dir: Path) -> None:
        self.rec = rec
        self.tmp_dir = tmp_dir
        self.model: Any = None
        self.label: str | None = None
        self.dtype: torch.dtype = torch.bfloat16  # of the resident model
        self.sources: dict[str, dict[str, Any]] = {}  # label -> {key, entry, root}
        self.probes: dict[str, Probe] = {}
        self.refs: dict[str, list[tuple[int, ...]]] = {}

        if not torch.cuda.is_available():
            unavailable("CUDA is not available")
        reason = S.weights_in_cache(get_entry(S.DLLM_KEY))
        if reason is not None:
            unavailable(f"{S.DLLM_KEY} weights are not in the local HF cache: {reason}")
        keys = requested_keys()
        if keys_required() and not keys:
            pytest.fail("FT_REQUIRE_KEYS=1 but FT_ADAPTER_KEYS is missing or empty")
        if len(set(keys)) != len(keys):
            pytest.fail(f"FT_ADAPTER_KEYS repeats a key: {keys}")
        for key in keys:  # fail before any GPU work
            if not is_adapter_key(key) or resolve_base(key) != S.DLLM_KEY:
                pytest.fail(f"{key} is not an adapter key over {S.DLLM_KEY} in the registry")
            verify_adapter_entry(key)  # on-disk fingerprint vs registry, step.json for -ft-
        torch.cuda.reset_peak_memory_stats()

        loaded = S.load_real()  # the base, bf16, with the id checks; the same loader as the bench
        self.tokenizer = loaded.tokenizer
        self.ar_stop_ids = loaded.ar_stop_ids
        pool, sha = read_dataset(DATASET)
        items = S.pick(pool, LANG, N_PROMPTS)
        assert len(items) == N_PROMPTS and all(i.lang == LANG for i in items)
        self.item_ids = [i.id for i in items]
        self.ids = [S.encode_item(loaded, i) for i in items]
        assert len({tuple(p) for p in self.ids}) == N_PROMPTS, "the 32 prompts are not distinct"
        rec["settings"]["dataset_sha256"] = sha
        rec["settings"]["item_ids"] = self.item_ids
        rec["settings"]["ar_stop_ids"] = list(self.ar_stop_ids)

        base = loaded.model
        assert not lora_layers(base), "the base load already holds LoRA layers"
        self.refs = {  # M0, the base without any adapter
            "ar_b1": [ar_b1(base, p, self.ar_stop_ids) for p in self.ids[:N_B1]],
            "ar_b32": ar_b32(base, self.ids, self.ar_stop_ids),
            "pard_b1": [pard_b1(base, p) for p in self.ids[:N_B1]],
            "pard_b32": pard_b32(base, self.ids),
        }
        if keys:
            for key in keys:
                self.sources[key] = {"key": key}
        else:
            self._make_random(base)
        del base, loaded
        self._note_peak("m0")  # the base, M0's decodes and (random mode) the LoRA creation
        release()
        torch.cuda.reset_peak_memory_stats()

    def _note_peak(self, phase: str) -> None:
        """Record the peak allocated memory since the last reset under `phase` (the max over
        every residency of that phase). The caller resets the counter only AFTER releasing the
        outgoing model: a reset while it is still allocated would start the next phase's peak at
        its size (an fp32 load would show up in the next bf16 phase)."""
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        table = self.rec["peak_allocated_gib"]
        table[phase] = max(peak, table.get(phase, 0.0))

    def _make_random(self, base: Any) -> None:
        """The random nonzero LoRA on the resident base: probe it in memory, save it, register it
        as a source that tests load with `attach_adapter` onto a fresh base."""
        peft = import_peft()
        cfg = peft.LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=0.0,
            target_modules=list(LORA_TARGETS),
            bias="none",
        )
        torch.manual_seed(LORA_SEED)
        wrapper = peft.get_peft_model(base, cfg)
        bare = wrapper.get_base_model()
        check_lora_layout(bare)
        gen = torch.Generator().manual_seed(LORA_SEED)
        with torch.no_grad():
            for name, param in sorted(bare.named_parameters(), key=lambda kv: kv[0]):
                if ".lora_B." in name:
                    noise = torch.randn(tuple(param.shape), generator=gen) * LORA_B_STD
                    param.copy_(noise.to(param.dtype))
        wrapper.eval()
        assert all(
            float(p.detach().abs().max()) > 0 for n, p in bare.named_parameters() if ".lora_B." in n
        )
        self.probes[RANDOM_LABEL] = self._probe(bare)
        out = self.tmp_dir / RANDOM_LABEL
        wrapper.save_pretrained(str(out), save_embedding_layers=False)
        entry = {"path": str(out), "fingerprint": adapter_fingerprint(out), "scope": ADAPTER_SCOPE}
        self.sources[RANDOM_LABEL] = {"key": None, "entry": entry, "root": self.tmp_dir}
        del wrapper, bare

    def _probe(self, model: Any) -> Probe:
        return Probe(
            lora=lora_tensors(model),
            logits=[denoise_logits(model, p) for p in self.ids[:N_LOGIT_PROBE]],
            pard=[pard_b1(model, p) for p in self.ids[:N_PROBE]],
        )

    def labels(self) -> list[str]:
        """Every adapter label, the resident one first (fewer loads)."""
        labels = list(self.sources)
        if self.label in labels:
            labels.remove(self.label)
            labels.insert(0, self.label)
        return labels

    def _phase(self) -> str:
        """The peak-memory phase of the resident model: its label, suffixed for fp32."""
        assert self.label is not None
        return self.label if self.dtype == torch.bfloat16 else f"{self.label}@fp32"

    def adapted(
        self, label: str, *, fresh: bool = False, dtype: torch.dtype = torch.bfloat16
    ) -> Any:
        """The model with adapter `label` in `dtype` (bf16, the evaluation's, unless X4's fp32
        check asks otherwise), loaded onto a fresh base unless it is resident in that dtype
        (always a fresh load with `fresh`). The first bf16 load of a trained key records its
        probe; an fp32 load records neither a probe nor the adapter entry."""
        if self.label == label and self.dtype == dtype and not fresh:
            return self.model
        if self.label is not None:
            self._note_peak(self._phase())
        self.model, self.label = None, None
        release()
        torch.cuda.reset_peak_memory_stats()  # after the release (see `_note_peak`)
        # nothing else may hold a model now: the tests never keep one across labels or dtypes
        # (see `outcome` and `run_x4`), so the allocator should be near empty before the next load
        self.rec.setdefault("allocated_before_load_gib", []).append(
            {
                "label": label if dtype == torch.bfloat16 else f"{label}@fp32",
                "gib": round(torch.cuda.memory_allocated() / 2**30, 2),
            }
        )
        src = self.sources[label]
        if src["key"] is None:
            model, _tok = load_nemotron(get_entry(S.DLLM_KEY), dtype, device="cuda")
            model = attach_adapter(model, src["entry"], root=src["root"]).eval()
            want = src["entry"]["fingerprint"]
            path = src["entry"]["path"]
        else:
            entry = get_entry(src["key"])
            model, _tok = load_nemotron(entry, dtype, device="cuda")  # production path
            want = entry["adapter"]["fingerprint"]
            path = entry["adapter"]["path"]
        info = adapter_info(model)
        assert info is not None and info["fingerprint"] == want, (label, info, want)
        assert info["scope"] == ADAPTER_SCOPE
        n_lora = check_lora_layout(model)
        if dtype == torch.bfloat16:
            self.rec["adapters"][label] = {
                "key": src["key"],
                "path": path,
                "registry_fingerprint": want,
                "loaded_fingerprint": info["fingerprint"],
                "step": info["step"],
                "n_lora_layers": n_lora,
            }
        self.model, self.label, self.dtype = model, label, dtype
        if dtype == torch.bfloat16 and label not in self.probes:
            self.probes[label] = self._probe(model)
        return model

    def close(self) -> None:
        if self.label is not None:
            self._note_peak(self._phase())
        self.model, self.label = None, None
        release()
        torch.cuda.reset_peak_memory_stats()


@pytest.fixture(scope="module")
def session(record, tmp_path_factory) -> Iterator[Session]:
    try:
        s = Session(record, tmp_path_factory.mktemp("ft-adapters"))
    except BaseException as err:
        record["session_error"] = f"{type(err).__name__}: {err}"[:2000]
        traceback.clear_frames(err.__traceback__)  # do not keep the base load alive
        raise
    try:
        yield s
    finally:
        s.close()
        print(f"\npeak_allocated_gib={record['peak_allocated_gib']}")


# --------------------------------------------------------------------------------------------
# X1, X2 bodies (also run by the reload test)


def run_x1(s: Session, model: Any, sizes: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with lora_calls(model) as spy:
        if "b1" in sizes:
            got = [ar_b1(model, p, s.ar_stop_ids) for p in s.ids[:N_B1]]
            out["b1"] = compare(s.item_ids[:N_B1], s.refs["ar_b1"], got)
        if "b32" in sizes:
            out["b32"] = compare(s.item_ids, s.refs["ar_b32"], ar_b32(model, s.ids, s.ar_stop_ids))
        out["lora_calls_ar"] = spy.n
        before = spy.n
        denoise_logits(model, s.ids[0])  # positive control: the adapter is live in diffusion
        out["lora_calls_control"] = spy.n - before
    out["pass"] = (
        all(not out[k]["mismatches"] for k in sizes)
        and out["lora_calls_ar"] == 0
        and out["lora_calls_control"] > 0
    )
    return out


def run_x2(s: Session, model: Any, sizes: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with lora_calls(model) as spy:
        with adapter_forced_off(model):  # one force-off around every decode of the check
            if "b1" in sizes:
                got = [pard_b1(model, p) for p in s.ids[:N_B1]]
                out["b1"] = compare(s.item_ids[:N_B1], s.refs["pard_b1"], got)
            if "b32" in sizes:
                out["b32"] = compare(s.item_ids, s.refs["pard_b32"], pard_b32(model, s.ids))
        out["lora_calls_forced_off"] = spy.n
        before = spy.n
        denoise_logits(model, s.ids[0])  # positive control: off the force, the adapter runs
        out["lora_calls_control"] = spy.n - before
    out["pass"] = (
        all(not out[k]["mismatches"] for k in sizes)
        and out["lora_calls_forced_off"] == 0
        and out["lora_calls_control"] > 0
    )
    return out


def failures(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {label: r for label, r in results.items() if not r["pass"]}


# --------------------------------------------------------------------------------------------
# the tests


def test_x1_ar_mode_identical_with_adapter(session, record):
    """X1: AR mode with the adapter loaded = M0's tokens, B = 1 (first 16) and B = 32 (all 32)."""
    with outcome(record, "x1") as rec:
        for label in session.labels():
            rec[label] = run_x1(session, session.adapted(label), ("b1", "b32"))
            print(f"X1 {label}: {rec[label]}")
        bad = failures({k: v for k, v in rec.items() if isinstance(v, dict)})
        assert not bad, f"X1 failed: {bad}"


def test_x2_pard_identical_when_forced_off(session, record):
    """X2: PARD with the adapter loaded and forced off for the whole decode = M0's tokens, B = 1
    and B = 32; the LoRA hooks see zero calls meanwhile (and some calls in the control)."""
    with outcome(record, "x2") as rec:
        for label in session.labels():
            rec[label] = run_x2(session, session.adapted(label), ("b1", "b32"))
            print(f"X2 {label}: {rec[label]}")
        bad = failures({k: v for k, v in rec.items() if isinstance(v, dict)})
        assert not bad, f"X2 failed: {bad}"


@dataclass
class Ex:
    id: str
    prompt_ids: list[int]
    target_ids: list[int]


def x4_examples(s: Session) -> list[Ex]:
    """Two real MGSM rows for the leak checks, shorter prompt first (left-padded): targets from
    M0's AR outputs cut to 44 and 69 tokens + EOS (blocks 0-1 and 0-2, partial last blocks), as
    the CPU oracle's shapes. Needs outputs of >= 69 tokens with no stop or mask inside."""
    usable = []
    for item_id, ids, out in zip(s.item_ids, s.ids, s.refs["ar_b1"], strict=False):
        gen = list(out[len(ids) :])
        if len(gen) >= 69 and not {STOP_ID, MASK_ID, *s.ar_stop_ids} & set(gen[:69]):
            usable.append((item_id, ids, gen))
    pair = next(
        ((a, b) for a in usable for b in usable if len(a[1]) < len(b[1])),
        None,
    )
    assert pair is not None, "no two usable M0 outputs with different prompt lengths"
    (ia, pa, ga), (ib, pb, gb) = pair
    return [Ex(ia, pa, ga[:44] + [STOP_ID]), Ex(ib, pb, gb[:69] + [STOP_ID])]


def block_input_for(batch: Any, b: int) -> torch.Tensor:
    """The arm's real student input (Task 5) plus slot 5 masked in every row (as the oracle)."""
    d = draw(batch, arm="m2", seed=0, epoch=0)
    x = student_input(batch, d, b).clone()
    x[:, 5] = MASK_ID
    return x


def teacher_index(batch: Any, teacher: Any) -> dict[str, float]:
    """The teacher index on real weights (design §6.1 X4: the AR logit at j - 1 teaches j). The X4
    targets are M0's own greedy AR outputs, so `argmax(ar_logits[r, t]) == target[r, t]` on
    nearly every real slot (t before the appended EOS) at the stated alignment; at shifts of -1
    (`== target[t - 1]`) and +1 (`== target[t + 1]`) agreement is only chance repetition.
    Returns the three agreement rates over both rows."""
    pred = teacher.ar_logits.argmax(dim=-1).cpu()  # [B, T]
    hits = {"aligned": [0, 0], "shift_minus1": [0, 0], "shift_plus1": [0, 0]}
    for r in range(pred.shape[0]):
        tgt = batch.target[r].flatten()
        eos = int((tgt == batch.eos_id).nonzero()[0])  # the appended EOS: real slots are < eos
        p, t = pred[r, :eos], tgt[:eos]
        for name, a, c in (
            ("aligned", p, t),
            ("shift_minus1", p[1:], t[:-1]),
            ("shift_plus1", p[:-1], t[1:]),
        ):
            hits[name][0] += int((a == c).sum())
            hits[name][1] += int(a.numel())
    return {f"teacher_index_{k}": ok / max(n, 1) for k, (ok, n) in hits.items()}


def prefix_only_reference(m: Any, batch: Any, b: int, block_input: torch.Tensor) -> torch.Tensor:
    """A harness forward that receives only the prefix: causal pass over the first P + 32·b
    columns (diffusion off, cache kept), then the block's denoise forward against that cache, as
    `nemotron_batch._diffusion` runs it."""
    dev = device_of(m)
    end = batch.prompt_len + BLOCK * b
    with padded_attention(m) as set_keep, torch.no_grad():
        set_keep(batch.keep[:, :end].to(dev))
        with diffusion_mode(m, False):
            out = m(
                batch.input_ids[:, :end].to(dev),
                position_ids=batch.position_ids[:, :end].to(dev),
                use_cache=True,
                use_causal_mask=True,
            )
        cache = out.past_key_values
        del out
        set_keep(batch.keep[:, : end + BLOCK].to(dev))
        with diffusion_mode(m, True):
            ref = m(
                block_input.to(dev),
                past_key_values=cache,
                use_cache=False,
                position_ids=batch.position_ids[:, end : end + BLOCK].to(dev),
            )
    return ref.logits


def other_token(tok: int) -> int:
    """A different ordinary token (ids below 1000 are special in this tokenizer [hypothesis])."""
    return 2000 if tok != 2000 else 2001


class DenoiseSpy:
    """Every diffusion-mode forward of the model: the block fed, its cache length, its logits
    (bf16, CPU)."""

    def __init__(self, m: Any) -> None:
        self.m = m
        self.calls: list[tuple[torch.Tensor, int, torch.Tensor]] = []
        self.handle = m.register_forward_hook(self.hook, with_kwargs=True)

    def hook(self, module, args, kwargs, out) -> None:
        if not self.m.encoder.layers[0].self_attn.diffusion_lm:
            return
        block = args[0] if args else kwargs["input_ids"]
        n_ctx = int(kwargs["past_key_values"].get_seq_length())
        self.calls.append((block.detach().cpu().clone(), n_ctx, out.logits.detach().cpu().clone()))

    def close(self) -> None:
        self.handle.remove()


def x4_leak_and_prefix(s: Session, m: Any) -> dict[str, Any]:
    """The oracle's leak, prefix-only reference and prefix-sensitivity checks, train mode."""
    batch = pack_batch(x4_examples(s), pad_id=PAD_ID)
    assert not bool(batch.keep[0, 0]), "row 0 is not left-padded"
    b = 1
    x = block_input_for(batch, b)
    res: dict[str, Any] = {"rows": batch.example_ids, "block": b}
    n_lora = check_lora_layout(m)
    m.train()
    try:
        assert m.training
        with lora_calls(m) as spy:
            teacher = teacher_pass(m, batch)
            res["teacher_lora_calls"] = spy.n  # the teacher is the base model: adapter off
            before = spy.n
            with torch.no_grad():
                base = student_block(m, batch, teacher, b, x).float()
            res["student_lora_calls"] = spy.n - before  # live in train mode: one per LoRA layer
        res["n_lora_layers"] = n_lora
        res.update(teacher_index(batch, teacher))

        # clean tokens of block b and later changed, the noisy input fixed
        start = batch.prompt_len + BLOCK * b
        changed = batch.input_ids.clone()
        changed[:, start:] = torch.where(
            changed[:, start:] == 2000, torch.tensor(2001), torch.tensor(2000)
        )
        batch2 = replace(batch, input_ids=changed)
        teacher2 = teacher_pass(m, batch2)
        # every layer's keys and values: deep layers mix positions through attention, so a
        # teacher whose causal mask let the prefix see later tokens shows here (layer 0 alone
        # depends only on each position's own token and could not fail)
        pairs = [
            (t1, t2)
            for l1, l2 in zip(teacher.cache.layers, teacher2.cache.layers, strict=True)
            for t1, t2 in ((l1.keys, l2.keys), (l1.values, l2.values))
        ]
        res["teacher_saw_change"] = max(
            max_delta(a[:, :, start:], c[:, :, start:]) for a, c in pairs
        )
        res["teacher_prefix_delta"] = max(
            max_delta(a[:, :, :start], c[:, :, :start]) for a, c in pairs
        )
        last = teacher.cache.layers[-1]
        last2 = teacher2.cache.layers[-1]
        res["teacher_prefix_delta_last_layer"] = max(
            max_delta(last.keys[:, :, :start], last2.keys[:, :, :start]),
            max_delta(last.values[:, :, :start], last2.values[:, :, :start]),
        )
        del pairs, last, last2
        with torch.no_grad():
            after = student_block(m, batch2, teacher2, b, x).float()
        res["leak_delta"] = max_delta(after, base)
        del after, teacher2

        ref = prefix_only_reference(m, batch, b, x).float()
        res["prefix_only_delta"] = max_delta(base, ref)
        del ref, teacher

        # a prompt token of row 0 (its last real one): row 0 moves, row 1 does not
        ids = batch.input_ids.clone()
        col = batch.prompt_len - 1
        ids[0, col] = other_token(int(ids[0, col]))
        moved = replace(batch, input_ids=ids)
        with torch.no_grad():
            got = student_block(m, moved, teacher_pass(m, moved), b, x).float()
        res["prompt_change_own_row"] = max_delta(got[0], base[0])
        res["prompt_change_other_row"] = max_delta(got[1], base[1])

        # a clean token of block 0 (slot 3) of row 1: row 1 moves, row 0 does not
        ids = batch.input_ids.clone()
        col = batch.prompt_len + 3
        ids[1, col] = other_token(int(ids[1, col]))
        moved = replace(batch, input_ids=ids)
        with torch.no_grad():
            got = student_block(m, moved, teacher_pass(m, moved), b, x).float()
        res["block0_change_own_row"] = max_delta(got[1], base[1])
        res["block0_change_other_row"] = max_delta(got[0], base[0])
        del got, base
    finally:
        m.eval()
        release()
    res["pass"] = (
        res["teacher_lora_calls"] == 0
        and res["student_lora_calls"] == n_lora
        and res["teacher_index_aligned"] >= TEACHER_ALIGN_MIN
        and res["teacher_index_aligned"] - res["teacher_index_shift_minus1"] >= TEACHER_ALIGN_MARGIN
        and res["teacher_index_aligned"] - res["teacher_index_shift_plus1"] >= TEACHER_ALIGN_MARGIN
        and res["teacher_saw_change"] > 0
        and res["teacher_prefix_delta"] <= SAME_PATH_ATOL
        and res["leak_delta"] <= SAME_PATH_ATOL
        and res["prefix_only_delta"] <= CROSS_PATH_ATOL
        and res["prompt_change_own_row"] > MOVE_MIN
        and res["prompt_change_other_row"] <= SAME_PATH_ATOL
        and res["block0_change_own_row"] > MOVE_MIN
        and res["block0_change_other_row"] <= SAME_PATH_ATOL
    )
    return res


def x4_partial_block(s: Session, m: Any, *, atol: float | None) -> dict[str, Any]:
    """The oracle's partial-block canvas check: the batched decoder (PARD, left padding, adapter
    live) decodes two prompts with an artificial stop that row 0 first emits mid block 1, so its
    last block is partial; the training canvas rebuilds each denoise input and the student (train
    mode) gives the decoder's logits on every forward the row ran before its stop. `atol` judges
    the worst |delta logit|; None records it unjudged (bf16: see FP32_CROSS_PATH_ATOL), while the
    exact checks (canvas rebuilt, partial block seen, both rows compared) are judged either way."""
    pa, pb = sorted(s.ids[:N_B1], key=len)[0], sorted(s.ids[:N_B1], key=len)[-1]
    assert len(pa) < len(pb)
    prompts = [pa, pb]
    planner = build_planner("threshold-prefix", tau=TAU)
    never = (int(m.config.vocab_size) + 5,)
    with torch.no_grad():
        free = decode_batch_nemotron(
            m, prompts, X4_MAX_NEW, mode="diffusion", planner=planner, stop_ids=never
        )
    out0 = list(free.rows[0].output_ids[len(pa) :])
    out1 = list(free.rows[1].output_ids[len(pb) :])
    assert len(out0) == len(out1) == X4_MAX_NEW
    assert MASK_ID not in out0 + out1
    # k in (32, 62]: row 0 then holds k + 1 in [34, 63] tokens, so block 1 is partial (k = 63
    # would fill block 1 and fail the partial-block assertion below)
    stop = next(
        (
            t
            for k, t in enumerate(out0)
            if BLOCK < k < 2 * BLOCK - 1 and t not in out0[:k] and t not in out1 and t != MASK_ID
        ),
        None,
    )
    assert stop is not None, "no usable stop token in row 0's block 1"

    spy = DenoiseSpy(m)
    try:
        with torch.no_grad():
            run = decode_batch_nemotron(
                m,
                prompts,
                X4_MAX_NEW,
                mode="diffusion",
                planner=build_planner("threshold-prefix", tau=TAU),
                stop_ids=(stop,),
            )
    finally:
        spy.close()
    tgt0 = list(run.rows[0].output_ids[len(pa) :])
    tgt1 = list(run.rows[1].output_ids[len(pb) :])
    res: dict[str, Any] = {"stop": stop, "len_row0": len(tgt0), "n_forwards": len(spy.calls)}
    assert tgt0[-1] == stop and BLOCK < len(tgt0) < 2 * BLOCK, "row 0's last block is not partial"
    assert tgt1 == out1, "row 1 changed with the stop set (rows are not independent)"
    assert spy.calls

    batch = pack_batch(
        [Ex("r0", pa, tgt0), Ex("r1", pb, tgt1 + [stop])], pad_id=PAD_ID, eos_id=stop
    )
    width = batch.prompt_len
    assert width == len(pb) and not bool(batch.keep[0, 0])
    worst = 0.0
    nonfinite: list[dict[str, int]] = []  # max() would skip a NaN delta silently
    compared = {0: 0, 1: 0}
    partial_seen = False
    rebuilt_ok = True
    m.train()
    try:
        teacher = teacher_pass(m, batch)
        for k, (block, n_ctx, logits) in enumerate(spy.calls):
            b, rem = divmod(n_ctx - width, BLOCK)
            assert rem == 0
            with torch.no_grad():
                got = student_block(m, batch, teacher, b, block).float().cpu()
            for r in (0, 1):
                if stop in block[r].tolist():
                    continue  # the row's stop is revealed: done, its logits are never read
                masked = block[r] == MASK_ID
                rebuilt = batch.canvas[r, b].masked_fill(masked, MASK_ID)
                rebuilt_ok &= bool(torch.equal(rebuilt, block[r]))
                delta = max_delta(got[r], logits[r])
                if math.isfinite(delta):
                    worst = max(worst, delta)
                else:  # recorded by location; the max below stays over finite deltas only
                    nonfinite.append({"forward": k, "row": r})
                compared[r] += 1
                partial_seen |= r == 0 and b == 1
        del teacher
    finally:
        m.eval()
        release()
    res.update(
        dtype=str(m.get_input_embeddings().weight.dtype),  # the base's (LoRA tensors may differ)
        canvas_rebuilt=rebuilt_ok,
        # None when any delta is NaN or inf (json.dumps would write the non-standard Infinity)
        student_vs_decoder_delta=None if nonfinite else worst,
        atol=atol,
        nonfinite=nonfinite,
        compared=compared,
        partial_seen=partial_seen,
    )
    res["pass"] = (
        rebuilt_ok
        # judged in both dtypes: the bf16 rule (recorded, not judged) is about kernel noise in the
        # size of the delta, and a NaN or inf logit is never noise (bf16 trains and evaluates)
        and not nonfinite
        and (atol is None or worst <= atol)
        and compared[0] > 0
        and compared[1] > 0
        and partial_seen
    )
    return res


def run_x4(s: Session, label: str, res: dict[str, Any]) -> None:
    """X4 in bf16, then the partial-block check again on a fresh fp32 load, where its tolerance
    is judged. Each finished phase goes into `res` (the record's entry) before the next starts,
    so an error in the fp32 load or decode keeps the bf16 results. No model is bound in this
    frame: the bf16 load must be released before the fp32 one, since both do not fit on the card
    (peaks 7.6 and 14.9 GiB at S1 [measured: vault/30-experiments/2026-12-03-ft-es-smoke.md])."""
    res["leak_and_prefix"] = x4_leak_and_prefix(s, s.adapted(label))
    res["partial_block_bf16"] = x4_partial_block(s, s.adapted(label), atol=None)
    res["partial_block"] = x4_partial_block(
        s, s.adapted(label, dtype=torch.float32), atol=FP32_CROSS_PATH_ATOL
    )
    res["pass"] = all(v["pass"] for k, v in res.items() if k != "pass")


def test_x4_no_leak_and_prefix_sensitivity_bf16(session, record):
    """X4 on real weights, bf16, train mode: changing the clean tokens of the evaluated and later
    blocks leaves the student logits unchanged and equal to a prefix-only harness forward;
    changing a prefix token moves them; the partial last block rebuilt from the decoder's own
    noisy canvas gives the decoder's logits (that last delta judged in fp32, recorded in bf16;
    the name keeps "bf16" because the gate's record names this test)."""
    with outcome(record, "x4") as rec:
        for label in session.labels():
            rec[label] = {}
            run_x4(session, label, rec[label])
            print(f"X4 {label}: {rec[label]}")
        bad = failures({k: v for k, v in rec.items() if isinstance(v, dict)})
        assert not bad, f"X4 failed: {bad}"


def run_reload(s: Session, label: str) -> dict[str, Any]:
    from safetensors.torch import load_file

    s.adapted(label)  # the original probe exists (trained: recorded at first load)
    orig = s.probes[label]
    model = s.adapted(label, fresh=True)
    path = Path(s.rec["adapters"][label]["path"])
    path = path if path.is_absolute() else ROOT / path
    on_file = {
        file_tensor_name(n): t
        for n, t in load_file(str(path / "adapter_model.safetensors")).items()
    }
    now = lora_tensors(model)
    r: dict[str, Any] = {
        "n_tensors": len(now),
        "names_match_file": set(on_file) == set(now),
        "names_match_original": set(orig.lora) == set(now),
    }
    r["tensors_equal_file"] = r["names_match_file"] and all(
        torch.equal(now[n].float(), on_file[n].float()) for n in now
    )
    r["tensors_equal_original"] = r["names_match_original"] and all(
        torch.equal(now[n].float(), orig.lora[n].float()) for n in now
    )
    del on_file, now
    r["logits_delta"] = max(
        max_delta(denoise_logits(model, p), want)
        for p, want in zip(s.ids[:N_LOGIT_PROBE], orig.logits, strict=True)
    )
    r["pard"] = compare(
        s.item_ids[:N_PROBE], orig.pard, [pard_b1(model, p) for p in s.ids[:N_PROBE]]
    )
    r["x1_b1"] = run_x1(s, model, ("b1",))
    r["x2_b1"] = run_x2(s, model, ("b1",))
    r["pass"] = (
        r["tensors_equal_file"]
        and r["tensors_equal_original"]
        and r["logits_delta"] <= SAME_PATH_ATOL
        and not r["pard"]["mismatches"]
        and r["x1_b1"]["pass"]
        and r["x2_b1"]["pass"]
    )
    return r


def test_reload_roundtrip_on_fresh_base(session, record):
    """The adapter reloaded onto a fresh base load: LoRA tensors equal to its file and to the
    original (random: the in-memory adapter before saving; trained: the first load), the same
    denoise logits and PARD tokens, and X1 and X2 at B = 1 on the reloaded model."""
    with outcome(record, "reload") as rec:
        for label in session.labels():
            rec[label] = run_reload(session, label)
            print(f"reload {label}: {rec[label]}")
        bad = failures({k: v for k, v in rec.items() if isinstance(v, dict)})
        assert not bad, f"reload roundtrip failed: {bad}"


def run_changes(s: Session, label: str) -> dict[str, Any]:
    m = s.adapted(label)
    n_lora = check_lora_layout(m)
    deltas = []
    with lora_calls(m) as spy:
        for p in s.ids[:N_PROBE]:
            before = spy.n
            off = denoise_logits(m, p, forced_off=True)
            calls_off = spy.n - before
            on = denoise_logits(m, p)
            calls_on = spy.n - before - calls_off
            deltas.append(
                {"delta": max_delta(on, off), "calls_off": calls_off, "calls_on": calls_on}
            )
        mark = spy.mark()
        got_b1 = [pard_b1(m, p) for p in s.ids[:N_B1]]
        mark_b32 = spy.mark()
        got_b32 = pard_b32(m, s.ids)
        forwards = spy.per_forward()
    r: dict[str, Any] = {
        "logits": deltas,
        "n_lora_layers": n_lora,
        # every forward of the enabled PARD decodes: the causal prefill and commits without any
        # LoRA call, every denoise forward with exactly one call per LoRA layer
        "pard_b1_forwards": forward_profile(forwards[mark:mark_b32], n_lora),
        "pard_b32_forwards": forward_profile(forwards[mark_b32:], n_lora),
        "pard_b1_vs_m0": compare(s.item_ids[:N_B1], s.refs["pard_b1"], got_b1),  # recorded only
        "pard_b32_vs_m0": compare(s.item_ids, s.refs["pard_b32"], got_b32),  # recorded only
    }
    r["pass"] = (
        all(d["delta"] > MOVE_MIN for d in deltas)
        and all(d["calls_off"] == 0 and d["calls_on"] == n_lora for d in deltas)
        and scope_ok(r["pard_b1_forwards"])
        and scope_ok(r["pard_b32_forwards"])
    )
    return r


def test_adapter_changes_pard_when_enabled(session, record):
    """Enabled, the adapter changes PARD's denoise logits (vs forced off on the same model), and
    in the enabled PARD decodes at B = 1 and B = 32 every denoise forward calls each LoRA layer
    exactly once while no causal forward (prefill, commit) calls any; forced off, zero calls. A
    silently disabled, missing or zero adapter fails here, and so does one that leaks into the
    causal forwards. PARD tokens vs M0 are recorded, not asserted."""
    with outcome(record, "changes") as rec:
        for label in session.labels():
            rec[label] = run_changes(session, label)
            print(f"changes {label}: {rec[label]}")
        bad = failures({k: v for k, v in rec.items() if isinstance(v, dict)})
        assert not bad, f"the adapter does not change PARD when enabled: {bad}"
