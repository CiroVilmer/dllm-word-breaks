"""The Nemotron-Labs-Diffusion-3B smoke (design §6, E2; plan Task 10): parity, padding, memory,
quality, agreement and saturation, written to `<out>/sections/<name>.json`, `<out>/raw/*.jsonl.gz`
and rebuilt into `<out>/report.json` and `<out>/report.md`. CLI: `scripts/nemotron_smoke.py`.

It calls the model layer directly, not the bench (`bench.py` is wired in parallel, plan Task 5):
the B = 1 loop (`decoding.loop.decode` with `NemotronAdapter` / `NemotronARAdapter` and the
profiles' windows and stop policies, the bench's loop engine) and the left-padded batched decoder
(`models.nemotron_batch.decode_batch_nemotron`). Prompts are built as a bench cell builds them
(`runs.config.encode_prompt` with the diffusion profile's chat kwargs; the AR key's pair says
`dllm-ids`, so both modes read the same ids), items are chosen with `bench.spec.select_items`
per language, and MGSM is scored with the bench scorer (`scoring.quality.score_cell`); FLORES+
corpus chrF++ comes from `scoring.flores.score_flores`, the function `score_cell` calls.

Every number this module writes is measured by the smoke run that wrote it; nothing here is a
result before a human reads the report. Token comparisons stop at each row's first stop token
(`<|im_end|>` = 11, included), never past it.

`--stub` runs every section on CPU with a tiny random-weight model built from the REAL remote
code of the pinned revision (config and code from the local HF cache, no weights) and the real
tokenizer; the tiny model's vocabulary is 512, so prompt ids >= 512 are folded into [200, 512)
(`_fold`). Stub numbers check the mechanics only, never quality or memory.
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import random
import statistics
import time
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch

from dllm_planners.analysis.aggregate import bootstrap_replicates, percentile_ci
from dllm_planners.analysis.ar_gate import first_divergence
from dllm_planners.analysis.batch_agreement import agreement
from dllm_planners.bench.spec import select_items
from dllm_planners.data.io import read_dataset
from dllm_planners.data.schema import DatasetItem
from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.models.ar import ar_pair
from dllm_planners.models.nemotron import (
    BLOCK,
    MASK_ID,
    MASK_TOKEN,
    PAD_ID,
    STOP_ID,
    STOP_TOKEN,
    NemotronAdapter,
    diffusion_mode,
)
from dllm_planners.models.nemotron_ar import NemotronARAdapter
from dllm_planners.models.nemotron_attention import padded_attention
from dllm_planners.models.nemotron_batch import (
    bucket_by_length,
    decode_batch_nemotron,
    row_positions,
)
from dllm_planners.models.nemotron_parity import NativeThreshold
from dllm_planners.models.registry import get_entry

SECTIONS = ("parity", "padding", "memory", "quality", "agreement", "saturation")  # run order
DLLM_KEY = "nemotron-labs-diffusion-3b"
AR_KEY = "nemotron-labs-diffusion-3b-ar"
TAU = 0.9  # PARD (threshold-prefix) and the native-rule parity planner
TOPK_K = 2
PAD_LENGTHS = (1, 13, 64)
LANGS = ("es", "en")
N_RESAMPLES = 10_000
STUB_VOCAB = 512

# Max |delta logit| allowed, IN FP32 ON THE REAL WEIGHTS, between the prompt after left padding
# and the same prompt alone through the same masked SDPA call (N = 0), at the real positions.
# OUR CHOICE, not a sourced number. A pad key leaking into attention, or shifted RoPE positions,
# moves logits by order 1 [hypothesis: from the size of attention outputs]. fp32 kernel noise is
# orders of magnitude smaller [hypothesis; the tiny-model CPU oracle holds to 1e-4]. In bf16 the
# max over positions x vocab cannot separate the two: on the real weights (L4, 2026-11-28) the
# bf16 kernel-only deltas, masked N = 0 vs stock with no padding at all, were already 0.25-1.64
# [measured: GPU test run, merged head 954c54f], so bf16 deltas are reported, never judged.
PAD_LOGIT_TOL_FP32 = 1e-2

DATASETS = {
    "mgsm": "mgsm-cot-0shot-v1-main.jsonl",
    "mgsm11": "mgsm11-cot-0shot-v1-main.jsonl",
    "flores": "flores-plus-devtest-v1-main.jsonl",  # gated: under <datasets>/gated/
}
# saturation cells: (dataset, item lang); FLORES lang es = en->es, en = es->en
SATURATION_CELLS = (
    ("mgsm", "es"),
    ("mgsm", "en"),
    ("mgsm11", "sw"),
    ("flores", "es"),
    ("flores", "en"),
)
FLORES_DIRECTION = {"es": "en-es", "en": "es-en"}

Scorer = Callable[[Mapping[str, DatasetItem], Mapping[str, str]], dict[str, Any]]


# --------------------------------------------------------------------------------------------
# configuration


@dataclass(frozen=True)
class SmokeConfig:
    out_dir: Path
    datasets_dir: Path
    stub: bool = False
    sections: tuple[str, ...] = SECTIONS
    batch_sizes: tuple[int, ...] = (16, 32, 64)
    quality_batch: int | None = None
    seed: int = 0
    max_new_tokens: int = 512
    # the saturation cells on FLORES+ use the FLORES specs' budget (configs/experiments/
    # nemo-a-flores.yaml), not the MGSM one
    flores_max_new_tokens: int = 128
    n_parity: int = 32  # half es, half en
    n_padding: int = 8
    n_agreement: int = 64  # half es, half en; a subset of the quality items
    n_quality: int = 100  # per language
    n_saturation: int = 50  # per cell
    pad_lengths: tuple[int, ...] = PAD_LENGTHS

    @property
    def gated_dir(self) -> Path:
        return self.datasets_dir / "gated"


STUB_SIZES = {
    "batch_sizes": (2, 4),
    "max_new_tokens": 64,
    "n_parity": 4,
    "n_padding": 2,
    "n_agreement": 4,
    "n_quality": 3,
    "n_saturation": 2,
    "flores_max_new_tokens": 64,
}


def stub_config(cfg: SmokeConfig, **explicit: Any) -> SmokeConfig:
    """The stub's tiny sizes, except the fields passed explicitly."""
    sizes = {k: v for k, v in STUB_SIZES.items() if explicit.get(k) is None}
    return replace(cfg, stub=True, **sizes)


# --------------------------------------------------------------------------------------------
# model, tokenizer and prompts


@dataclass
class Loaded:
    model: Any
    tokenizer: Any
    device: torch.device
    dtype: torch.dtype
    revision: str
    ar_stop_ids: tuple[int, ...]
    stub: bool

    @property
    def vocab_size(self) -> int:
        return int(self.model.config.vocab_size)

    def fold(self, ids: Sequence[int]) -> list[int]:
        return _fold(ids) if self.stub else list(ids)


def _fold(ids: Sequence[int]) -> list[int]:
    """Stub only: real token ids folded into the tiny vocabulary (ids < 512 kept)."""
    return [i if i < STUB_VOCAB else 200 + (i - 200) % (STUB_VOCAB - 200) for i in ids]


def _check_pair() -> tuple[int, ...]:
    dllm, ar = get_entry(DLLM_KEY), get_entry(AR_KEY)
    if ar.get("same_weights_as") != DLLM_KEY or (ar["hf_id"], ar["revision"]) != (
        dllm["hf_id"],
        dllm["revision"],
    ):
        raise ValueError(f"{AR_KEY} does not share the weights of {DLLM_KEY} in the registry")
    pair = ar_pair(ar, DLLM_KEY)
    if pair.prompt != "dllm-ids":
        raise ValueError(f"{AR_KEY} pair prompt is {pair.prompt!r}, the smoke assumes dllm-ids")
    return pair.stop_ids


def _check_tokenizer(tokenizer: Any) -> None:
    if tokenizer.convert_ids_to_tokens(MASK_ID) != MASK_TOKEN:
        raise ValueError(f"id {MASK_ID} is not {MASK_TOKEN!r} in this tokenizer")
    if tokenizer.convert_tokens_to_ids(STOP_TOKEN) != STOP_ID:
        raise ValueError(f"{STOP_TOKEN!r} is not id {STOP_ID} in this tokenizer")


def weights_in_cache(entry: Mapping[str, Any]) -> str | None:
    """None when the pinned snapshot with every safetensors shard is in the local HF cache, else
    the reason it is not (the smoke never downloads)."""
    from huggingface_hub import snapshot_download

    try:
        path = Path(
            snapshot_download(entry["hf_id"], revision=entry["revision"], local_files_only=True)
        )
    except Exception as err:  # any failure means "not usable locally"
        return f"snapshot not in the local HF cache ({type(err).__name__}: {err})"
    index = path / "model.safetensors.index.json"
    if index.exists():
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        missing = sorted(s for s in shards if not (path / s).exists())
        return f"missing shards {missing}" if missing else None
    return None if list(path.glob("*.safetensors")) else "no *.safetensors in the snapshot"


def load_real() -> Loaded:
    """bf16 weights on CUDA from the local HF cache (the lead downloads them first with
    `scripts/download_models.py`); fails with a clear message otherwise."""
    from dllm_planners.models.nemotron import load_nemotron_adapter

    entry = get_entry(DLLM_KEY)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; use --stub for the CPU check")
    reason = weights_in_cache(entry)
    if reason is not None:
        raise SystemExit(
            f"{DLLM_KEY} weights are not in the local HF cache: {reason}. Download them first: "
            f"uv run python scripts/download_models.py {DLLM_KEY}"
        )
    stop_ids = _check_pair()
    single, tokenizer = load_nemotron_adapter(
        entry, torch.bfloat16, device="cuda", max_new_tokens=BLOCK
    )
    return Loaded(
        single.model,
        tokenizer,
        torch.device("cuda"),
        torch.bfloat16,
        entry["revision"],
        stop_ids,
        stub=False,
    )


STUB_SHRINK = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": STUB_VOCAB,
}


def load_stub() -> Loaded:
    """The tiny random-weight model from the real remote code (config and code of the pinned
    revision from the local HF cache) and the real tokenizer, fp32 on CPU. The head is scaled so
    confidences spread over (0, 1), and the mask id is never the argmax (as the oracle tests)."""
    import transformers

    entry = get_entry(DLLM_KEY)
    pinned = {"revision": entry["revision"], "trust_remote_code": True}
    config = transformers.AutoConfig.from_pretrained(
        entry["hf_id"], local_files_only=True, **pinned
    )
    for name, value in STUB_SHRINK.items():
        setattr(config, name, value)
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[: STUB_SHRINK["num_hidden_layers"]]
    torch.manual_seed(0)
    model = transformers.AutoModel.from_config(
        config, trust_remote_code=True, code_revision=entry["revision"], dtype=torch.float32
    ).eval()
    with torch.no_grad():
        model.diffusion_head.weight.mul_(40.0)
        model.diffusion_head.weight[MASK_ID].zero_()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        entry["hf_id"], local_files_only=True, **pinned
    )
    _check_tokenizer(tokenizer)
    return Loaded(
        model,
        tokenizer,
        torch.device("cpu"),
        torch.float32,
        entry["revision"],
        _check_pair(),
        stub=True,
    )


def seed_all(seed: int) -> None:
    """Python, numpy (when installed) and torch; greedy decoding draws nothing, but lm-eval
    reseeds the process, so every section starts from the recorded seed."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pools(cfg: SmokeConfig) -> tuple[dict[str, list[DatasetItem]], dict[str, str]]:
    """The datasets by name, and their sha256; a missing FLORES+ (gated) is tolerated only in
    stub mode (its cells are skipped)."""
    pools: dict[str, list[DatasetItem]] = {}
    shas: dict[str, str] = {}
    for name, file in DATASETS.items():
        path = (cfg.gated_dir if name == "flores" else cfg.datasets_dir) / file
        if not path.exists():
            if name == "flores" and cfg.stub:
                continue
            raise SystemExit(f"dataset missing: {path}")
        pools[name], shas[name] = read_dataset(path)
    return pools, shas


def encode_item(loaded: Loaded, item: DatasetItem) -> list[int]:
    """The prompt ids a bench cell feeds: `runs.config.encode_prompt` with the diffusion
    profile's chat kwargs (the AR key's pair is `dllm-ids`: the same ids); folded in stub mode."""
    from dllm_planners.runs.config import encode_prompt
    from dllm_planners.runs.profiles import PROFILES

    ids = encode_prompt(
        loaded.tokenizer, item.text, item.chat, torch.device("cpu"), PROFILES[DLLM_KEY].chat_kwargs
    )
    return loaded.fold(ids.tolist())


def pick(pool: Sequence[DatasetItem], lang: str, n: int) -> list[DatasetItem]:
    """`select_items` (the bench's deterministic choice) over the pool's items of one language."""
    return list(select_items([i for i in pool if i.lang == lang], n))


def pick_langs(pool: Sequence[DatasetItem], n_total: int) -> list[DatasetItem]:
    half = n_total // 2
    return [item for lang in LANGS for item in pick(pool, lang, half)]


# --------------------------------------------------------------------------------------------
# decoding


def until_stop(gen: Sequence[int], stop_ids: Iterable[int]) -> list[int]:
    """Generated ids up to and including the first stop id."""
    stops = set(stop_ids)
    out: list[int] = []
    for tok in gen:
        out.append(int(tok))
        if tok in stops:
            break
    return out


DECODERS = ("pard", "ar", "topk2")


def planner_for(decoder: str) -> Any:
    if decoder == "pard":
        return build_planner("threshold-prefix", tau=TAU)
    if decoder == "topk2":
        return build_planner("top-k", k=TOPK_K)
    if decoder == "native":
        return NativeThreshold(TAU)
    return None


def mode_of(decoder: str) -> str:
    return "ar" if decoder == "ar" else "diffusion"


@dataclass
class Row:
    item_id: str
    lang: str
    prompt_len: int
    gen: list[int]  # up to and including the first stop
    nfe: int
    nfe_by_role: dict[str, int]
    stopped_by: str
    n_generated: int

    def raw(
        self, run: str, tokenizer: Any, *, text: bool = True, batch: tuple[str, int] | None = None
    ) -> dict[str, Any]:
        out = {
            "run": run,
            "item_id": self.item_id,
            "lang": self.lang,
            "prompt_len": self.prompt_len,
            "nfe": self.nfe,
            "nfe_by_role": self.nfe_by_role,
            "stopped_by": self.stopped_by,
            "n_generated": self.n_generated,
        }
        if batch is not None:  # a batched row: the composition of the batch it was decoded in
            out["batch_sig"], out["batch_size"] = batch
        if text:
            out["gen_ids"] = self.gen
            out["text"] = tokenizer.decode(self.gen, clean_up_tokenization_spaces=False)
        return out


def _row(item: DatasetItem, res: Any, stop_ids: Sequence[int]) -> Row:
    by_role = {k: int(v) for k, v in res.counters.nfe_by_role.items()}
    return Row(
        item_id=item.id,
        lang=item.lang,
        prompt_len=int(res.prompt_len),
        gen=until_stop(res.output_ids[res.prompt_len :], stop_ids),
        nfe=int(sum(by_role.values())),
        nfe_by_role=by_role,
        stopped_by=res.stopped_by,
        n_generated=int(res.n_generated),
    )


@dataclass
class Run:
    rows: dict[str, Row] = field(default_factory=dict)
    batch_of: dict[str, tuple[str, int]] = field(default_factory=dict)  # item id -> (sig, size)
    wall_s: float = 0.0
    n_calls: int = 0
    batch_sizes: list[int] = field(default_factory=list)
    oom: bool = False
    error: str | None = None

    def gens(self) -> dict[str, list[int]]:
        return {i: r.gen for i, r in self.rows.items()}


class Decoder:
    def __init__(self, loaded: Loaded, max_new_tokens: int) -> None:
        self.l = loaded
        self.max_new = max_new_tokens

    def stop_ids(self, decoder: str) -> tuple[int, ...]:
        return self.l.ar_stop_ids if decoder == "ar" else (STOP_ID,)

    def loop(self, decoder: str, ids: Sequence[int]) -> Any:
        """B = 1 through the single decode loop, as the bench's loop engine builds it."""
        from dllm_planners.runs.profiles import NEMOTRON_AR_PROFILE, NEMOTRON_PROFILE

        prompt = torch.tensor(list(ids), dtype=torch.long, device=self.l.device)
        if decoder == "ar":
            adapter = NemotronARAdapter(self.l.model, stop_ids=self.l.ar_stop_ids)
            profile, planner = NEMOTRON_AR_PROFILE, build_planner("top-k", k=1)
        else:
            adapter = NemotronAdapter(self.l.model, max_new_tokens=self.max_new)
            profile, planner = NEMOTRON_PROFILE, planner_for(decoder)
        stop = profile.make_stop(adapter)
        return decode(adapter, planner, profile.make_windows(), stop, prompt, self.max_new)

    def batch(
        self,
        decoder: str,
        prompts: Sequence[Sequence[int]],
        *,
        stop_ids: tuple[int, ...] | None = None,
        record_steps: bool = True,
        left_pad: int = 0,
        max_new_tokens: int | None = None,
    ) -> Any:
        return decode_batch_nemotron(
            self.l.model,
            [list(p) for p in prompts],
            self.max_new if max_new_tokens is None else max_new_tokens,
            mode=mode_of(decoder),
            planner=planner_for(decoder) if decoder != "ar" else None,
            finished_rows="keep",
            record_steps=record_steps,
            stop_ids=stop_ids if stop_ids is not None else self.stop_ids(decoder),
            left_pad=left_pad,
        )


def is_oom(err: BaseException) -> bool:
    from dllm_planners.bench.execute import is_cuda_oom

    return is_cuda_oom(err)


def release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def raw_path(out_dir: Path, section: str) -> Path:
    return out_dir / "raw" / f"{section}.jsonl.gz"


# what a truncated or corrupt .jsonl.gz raises while being read (EOFError: cut stream;
# BadGzipFile / zlib.error: bad header or data; JSONDecodeError: a cut last line; OSError and
# UnicodeDecodeError: other damage)
RAW_READ_ERRORS = (
    EOFError,
    gzip.BadGzipFile,
    zlib.error,
    json.JSONDecodeError,
    UnicodeDecodeError,
    OSError,
)


def batch_sig(batch: Sequence[str]) -> str:
    """Short hash of one batch's composition (its item ids in order). A batched row's output
    depends on the rows it was decoded with (padding width, batch size), so stored rows are reused
    only when the batch they were decoded in is the batch now planned for them."""
    return hashlib.sha256("\n".join(batch).encode()).hexdigest()[:12]


def batch_sigs(batches: Sequence[Sequence[str]]) -> dict[str, tuple[str, int]]:
    """item id -> (signature, realized size) of the batch holding it."""
    return {i: (batch_sig(b), len(b)) for b in batches for i in b}


def read_raw(path: Path) -> list[dict[str, Any]]:
    """Every record of a raw file; raises one of `RAW_READ_ERRORS` if the file is damaged."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def code_state() -> dict[str, Any]:
    """The code a stored output came from: the git SHA, whether tracked files differ from HEAD,
    and a short hash of `git diff HEAD` (the tracked changes themselves), so an agent that patches
    the code between two runs of the same SHA does not get the old outputs reused. Untracked
    files do not count, as in the run manifests (`trace.manifest.git_info`). Fields are None when
    git is not available."""
    import subprocess

    from dllm_planners.trace.manifest import ROOT, git_info

    info = git_info()
    try:
        diff = subprocess.run(
            ["git", "diff", "HEAD"], cwd=ROOT, capture_output=True, check=True, timeout=60
        ).stdout
    except (OSError, subprocess.SubprocessError):
        diff = None
    return {
        "git_sha": info.get("sha"),
        "git_dirty": info.get("dirty"),
        "git_diff_sha": None if not diff else hashlib.sha256(diff).hexdigest()[:12],
    }


def settings_fingerprint(cfg: SmokeConfig, loaded: Loaded) -> str:
    """What a stored output depends on besides the item: max_new_tokens, the model revision,
    the code (git SHA, dirty flag and a hash of the uncommitted diff, `code_state`), stub or real,
    and the dtype. Raw records carry it; reuse needs a match."""
    payload = {
        "max_new_tokens": cfg.max_new_tokens,
        "revision": loaded.revision,
        **code_state(),
        "stub": loaded.stub,
        "dtype": str(loaded.dtype),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------------------------
# the smoke context: caches shared between sections, raw files


class Smoke:
    # the invocation's result-affecting settings (`provenance`); set by `run_smoke` once the
    # environment is known. None: dependent sections read every saved section as it is.
    provenance: dict[str, Any] | None = None

    def __init__(self, cfg: SmokeConfig, loaded: Loaded, scorer: Scorer) -> None:
        self.cfg = cfg
        self.l = loaded
        self.dec = Decoder(loaded, cfg.max_new_tokens)
        self.scorer = scorer
        self.pools, self.shas = load_pools(cfg)
        self.items: dict[str, DatasetItem] = {}
        for item in (i for pool in self.pools.values() for i in pool):
            # mgsm11 repeats the es/en items of mgsm main under the same ids; prompts are cached
            # by id, so a repeated id must carry the same prompt
            seen = self.items.setdefault(item.id, item)
            if (seen.text, seen.chat) != (item.text, item.chat):
                raise ValueError(f"item id {item.id!r} has two different prompts across datasets")
        self._prompts: dict[str, list[int]] = {}
        self.runs: dict[str, Run] = {}  # run key -> rows (this process)
        self._raw: dict[str, Any] = {}
        self.settings = settings_fingerprint(cfg, loaded)
        self.reuse_log: list[dict[str, Any]] = []  # reset per section by run_smoke

    # prompts ------------------------------------------------------------------------------
    def prompt(self, item: DatasetItem) -> list[int]:
        if item.id not in self._prompts:
            self._prompts[item.id] = encode_item(self.l, item)
        return self._prompts[item.id]

    def prompt_sha(self, item_id: str) -> str | None:
        """Short hash of the encoded prompt ids of an item (None for an unknown id). Raw records
        carry it, so a stored output is reused only for the prompt it was decoded from (a revised
        dataset under the same item id changes it)."""
        item = self.items.get(item_id)
        if item is None:
            return None
        return hashlib.sha256(json.dumps(self.prompt(item)).encode()).hexdigest()[:16]

    # raw files ----------------------------------------------------------------------------
    def raw_path(self, section: str) -> Path:
        return raw_path(self.cfg.out_dir, section)

    def open_raw(self, section: str) -> None:
        path = self.raw_path(section)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._raw[section] = gzip.open(path, "wt", encoding="utf-8")

    def close_raw(self, section: str) -> None:
        handle = self._raw.pop(section, None)
        if handle is not None:
            handle.close()

    def write_raw(self, section: str, record: Mapping[str, Any]) -> None:
        handle = self._raw[section]
        extra: dict[str, Any] = {"settings": self.settings}
        prompt_sha = self.prompt_sha(record["item_id"]) if "item_id" in record else None
        if prompt_sha is not None:
            extra["prompt_sha"] = prompt_sha
        line = json.dumps({**record, **extra}, ensure_ascii=False)
        handle.write(line + "\n")

    def write_rows(
        self,
        section: str,
        run: str,
        rows: Iterable[Row],
        batch_of: Mapping[str, tuple[str, int]] | None = None,
    ) -> None:
        for row in rows:
            text = not row.item_id.startswith("flores-")  # FLORES+ is gated: no output text
            batch = None if batch_of is None else batch_of.get(row.item_id)
            self.write_raw(section, row.raw(run, self.l.tokenizer, text=text, batch=batch))

    def found(
        self,
        run: str,
        ids: Sequence[str],
        sections: Sequence[str],
        batches: Sequence[Sequence[str]] | None = None,
    ) -> dict[str, list]:
        """Generated ids of `run` for the ids in `ids` that are stored: from this process, else
        from the raw files of `sections` (never the file being rewritten), only records whose
        settings fingerprint (`settings_fingerprint`) equals this run's. With `batches` (a batched
        run's planned batches), a stored row is also reused only when it was decoded in the same
        batch (same composition, so same realized size and padding): rows with no batch record
        (written by an older version) or another batch are skipped. Every reuse is logged in
        `reuse_log` (written to the section file as `reused_from`)."""
        wanted = set(ids)
        want_batch = None if batches is None else batch_sigs(batches)
        found: dict[str, list[int]] = {}
        if run in self.runs:
            mine = {
                i: g
                for i, g in self.runs[run].gens().items()
                if i in wanted
                and (want_batch is None or self.runs[run].batch_of.get(i) == want_batch.get(i))
            }
            found.update(mine)
            if mine:
                self.reuse_log.append({"run": run, "source": "this process", "n": len(mine)})
        for section in sections:
            if wanted <= set(found):
                break
            path = self.raw_path(section)
            if section in self._raw or not path.exists():
                continue
            n_before, skipped, skipped_batch = len(found), 0, 0
            try:
                records = read_raw(path)
            except RAW_READ_ERRORS as err:  # truncated or corrupt: no reuse from this file
                self.reuse_log.append(
                    {
                        "run": run,
                        "source": f"raw/{path.name}",
                        "n": 0,
                        "unreadable": f"{type(err).__name__}: {err}",
                    }
                )
                continue
            for rec in records:
                if rec.get("run") != run or "gen_ids" not in rec or rec["item_id"] not in wanted:
                    continue
                if rec.get("settings") != self.settings or (
                    rec.get("prompt_sha") != self.prompt_sha(rec["item_id"])
                ):  # another settings fingerprint, or a prompt that changed (or has no evidence)
                    skipped += 1
                    continue
                if want_batch is not None and (
                    (rec.get("batch_sig"), rec.get("batch_size")) != want_batch.get(rec["item_id"])
                ):
                    skipped_batch += 1
                    continue
                found.setdefault(rec["item_id"], rec["gen_ids"])
            if len(found) > n_before or skipped or skipped_batch:
                entry = {
                    "run": run,
                    "source": f"raw/{path.name}",
                    "n": len(found) - n_before,
                    "skipped_other_settings": skipped,
                }
                if want_batch is not None:
                    entry["skipped_other_batch"] = skipped_batch
                self.reuse_log.append(entry)
        return {i: found[i] for i in ids if i in found}

    def stored(
        self,
        run: str,
        ids: Sequence[str],
        sections: Sequence[str],
        batches: Sequence[Sequence[str]] | None = None,
    ) -> dict | None:
        """`found`, or None unless every id is stored (in the planned `batches`, when given)."""
        have = self.found(run, ids, sections, batches)
        return have if len(have) == len(ids) else None

    # running ------------------------------------------------------------------------------
    def b1(self, decoder: str, items: Sequence[DatasetItem], section: str) -> dict[str, list]:
        """B = 1 loop outputs, reused from earlier sections (parity, quality) when present."""
        run = f"{decoder}/b1"
        ids = [i.id for i in items]
        have = self.found(run, ids, ("parity", "quality", "agreement"))
        new = Run()
        for item in items:
            if item.id in have:
                continue
            res = self.dec.loop(decoder, self.prompt(item))
            row = _row(item, res, self.dec.stop_ids(decoder))
            new.rows[item.id] = row
            have[item.id] = row.gen
        self.write_rows(section, run, new.rows.values())
        self.runs.setdefault(run, Run()).rows.update(new.rows)
        return {i: have[i] for i in ids}

    def batched(
        self,
        decoder: str,
        items: Sequence[DatasetItem],
        batches: Sequence[Sequence[str]],
        *,
        run: str,
        section: str,
        catch_oom: bool = False,
        max_new_tokens: int | None = None,
    ) -> Run:
        """Decode `batches` (lists of item ids) and keep every row; a CUDA OOM is recorded (and
        the rest of the run skipped) when `catch_oom`, else raised. `max_new_tokens` overrides
        the smoke's budget for this run (the caller puts it in the run name)."""
        by_id = {i.id: i for i in items}
        out = Run()
        stop_ids = self.dec.stop_ids(decoder)
        res = None
        try:
            for batch in batches:
                res = self.dec.batch(
                    decoder,
                    [self.prompt(by_id[i]) for i in batch],
                    max_new_tokens=max_new_tokens,
                )
                out.wall_s += res.wall_s
                out.n_calls += 1
                out.batch_sizes.append(len(batch))
                sig = (batch_sig(batch), len(batch))
                for item_id, row in zip(batch, res.rows, strict=True):
                    out.rows[item_id] = _row(by_id[item_id], row, stop_ids)
                    out.batch_of[item_id] = sig
        except Exception as err:
            if not (catch_oom and is_oom(err)):
                raise
            out.oom, out.error = True, str(err).splitlines()[0] if str(err) else "OOM"
        res = None
        if out.oom:  # after the except block, so the exception and its frames are gone
            release()
        self.write_rows(section, run, out.rows.values(), out.batch_of)
        self.runs[run] = out
        return out


def canonical(smoke: Smoke, items: Sequence[DatasetItem], batch: int) -> list[list[str]]:
    from dllm_planners.speed.batching import canonical_batches

    return canonical_batches({i.id: len(smoke.prompt(i)) for i in items}, batch)


def bucketed(smoke: Smoke, items: Sequence[DatasetItem], batch: int) -> list[list[str]]:
    ordered = sorted(items, key=lambda i: i.id)
    groups = bucket_by_length([smoke.prompt(i) for i in ordered], batch)
    return [[ordered[k].id for k in group] for group in groups]


def compare(ref: Sequence[int], other: Sequence[int]) -> dict[str, Any]:
    j = first_divergence(list(ref), list(other))
    return {
        "identical": j is None,
        "first_divergence": j,
        "len_ref": len(ref),
        "len_other": len(other),
    }


def identity(ref: Mapping[str, Sequence[int]], other: Mapping[str, Sequence[int]]) -> dict:
    """`batch_agreement.agreement` (token identity per row, first difference), with the block
    of the first difference counted from the generation start (Nemotron's blocks are aligned to
    the prompt end, unlike Fast-dLLM v2's absolute blocks)."""
    out = agreement(ref, other)
    firsts = out["first_diff_token"]
    return {
        "n_items": out["n_items"],
        "n_identical": out["n_identical"],
        "share_identical": out["share_identical"],
        "median_first_diff": out["median_first_diff"],
        "first_diff_token": firsts,
        "first_diff_block": {i: None if j is None else j // BLOCK for i, j in firsts.items()},
    }


# --------------------------------------------------------------------------------------------
# sections


def section_parity(s: Smoke) -> dict[str, Any]:
    cfg, model = s.cfg, s.l.model
    items = pick_langs(s.pools["mgsm"], cfg.n_parity)
    rows = []
    for item in items:
        ids = s.prompt(item)
        n = len(ids)
        prompt = torch.tensor([ids], dtype=torch.long, device=s.l.device)
        # (a) our loop + the native threshold rule vs the remote generate
        ours = s.dec.loop("native", ids)
        with torch.no_grad(), diffusion_mode(model, on=True):  # restores the flags after
            out, nfe_official = model.generate(
                prompt, cfg.max_new_tokens, BLOCK, threshold=TAU, eos_token_id=STOP_ID
            )
        official = until_stop(out[0].tolist()[n:], (STOP_ID,))
        ours_row = _row(item, ours, (STOP_ID,))
        ours_no_prefill = ours_row.nfe - ours_row.nfe_by_role.get("prefill", 0)
        a = {
            **compare(official, ours_row.gen),
            "nfe_ours": ours_row.nfe,
            "nfe_ours_without_prefill": ours_no_prefill,
            "nfe_official": int(nfe_official),
            "nfe_diff": ours_no_prefill - int(nfe_official),
        }
        # (b) our AR loop vs the remote ar_generate
        ar = s.dec.loop("ar", ids)
        with torch.no_grad(), diffusion_mode(model, on=False):
            out, nfe_ar = model.ar_generate(
                prompt, max_new_tokens=cfg.max_new_tokens, eos_token_id=s.l.ar_stop_ids[0]
            )
        official_ar = until_stop(out[0].tolist()[n:], s.l.ar_stop_ids)
        ar_row = _row(item, ar, s.l.ar_stop_ids)
        b = {
            **compare(official_ar, ar_row.gen),
            "nfe_ours": ar_row.nfe,
            "nfe_official": int(nfe_ar),
            "nfe_diff": ar_row.nfe - int(nfe_ar),
        }
        # (c) the batched path at B = 1 vs our loop at B = 1, PARD and AR
        pard_loop = _row(item, s.dec.loop("pard", ids), (STOP_ID,))
        pard_b = _row(item, s.dec.batch("pard", [ids]).rows[0], (STOP_ID,))
        ar_b = _row(item, s.dec.batch("ar", [ids]).rows[0], s.l.ar_stop_ids)
        c_pard = {
            **compare(pard_loop.gen, pard_b.gen),
            "nfe_loop": pard_loop.nfe,
            "nfe_batched": pard_b.nfe,
            "nfe_diff": pard_b.nfe - pard_loop.nfe,
        }
        c_ar = {
            **compare(ar_row.gen, ar_b.gen),
            "nfe_loop": ar_row.nfe,
            "nfe_batched": ar_b.nfe,
            "nfe_diff": ar_b.nfe - ar_row.nfe,
        }
        rows.append(
            {
                "item_id": item.id,
                "lang": item.lang,
                "prompt_len": n,
                "diffusion_vs_generate": a,
                "ar_vs_ar_generate": b,
                "pard_batched_vs_loop": c_pard,
                "ar_batched_vs_loop": c_ar,
            }
        )
        s.write_rows("parity", "native/b1", [ours_row])
        s.write_raw(
            "parity",
            {"run": "official/generate", "item_id": item.id, "gen_ids": official},
        )
        s.write_rows("parity", "ar/b1", [ar_row])
        s.write_raw(
            "parity",
            {"run": "official/ar_generate", "item_id": item.id, "gen_ids": official_ar},
        )
        s.write_rows("parity", "pard/b1", [pard_loop])
        s.write_rows("parity", "pard/b1-batched", [pard_b])
        s.write_rows("parity", "ar/b1-batched", [ar_b])
        # the loop outputs are the B = 1 reference of the quality and agreement sections
        s.runs.setdefault("pard/b1", Run()).rows[item.id] = pard_loop
        s.runs.setdefault("ar/b1", Run()).rows[item.id] = ar_row
    checks = {}
    for key in ("diffusion_vs_generate", "ar_vs_ar_generate", "pard_batched_vs_loop",
                "ar_batched_vs_loop"):  # fmt: skip
        vals = [r[key] for r in rows]
        diffs = [v["nfe_diff"] for v in vals]
        checks[key] = {
            "n": len(vals),
            "n_identical": sum(v["identical"] for v in vals),
            "pass": all(v["identical"] for v in vals),
            "nfe_diff_counts": {str(d): diffs.count(d) for d in sorted(set(diffs))},
        }
    return {
        "n": len(rows),
        "max_new_tokens": cfg.max_new_tokens,
        "tau": TAU,
        "checks": checks,
        "rows": rows,
        "pass": all(c["pass"] for c in checks.values()),
        "note": "nfe_diff of (a) is our decode + commit forwards minus the official nfe (which "
        "has no prefill); NemotronAdapter documents up to 2 forwards fewer at a stop token, "
        "tokens identical, and 1 more seen once on the real weights in bf16 (numeric schedule "
        "shift, hypothesis); the pass is token identity only",
    }


def _max_delta(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max())


@contextmanager
def full_precision(model: Any) -> Iterator[dict[str, Any]]:
    """Every floating parameter and buffer of `model` in float32, TF32 off (matmul and cuDNN), for
    the body; each tensor's own dtype and both TF32 flags are restored on exit, also when the body
    raises. The pinned checkpoint is stored in bf16 (config `torch_dtype`), so casting the loaded
    bf16 weights up gives exactly the weights an fp32 load would (bf16 -> fp32 is exact), and the
    cast back restores them bit for bit; casting one tensor at a time needs about 15.3 GB on the
    GPU, not a second 15.3 GB model next to the 7.7 GB one. Yields the flag record for the
    section file (on CPU, or a model already in fp32, nothing is cast)."""
    before = {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    saved = []
    tensors = {id(t): t for t in [*model.parameters(), *model.buffers()]}
    try:
        for t in tensors.values():
            if t.is_floating_point() and t.dtype != torch.float32:
                saved.append((t, t.dtype))
                t.data = t.data.float()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield {
            "before": before,
            "during": {
                "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
            },
            "tensors_cast_to_fp32": len(saved),
            "how": "the loaded weights cast to fp32 in place (exact from bf16), cast back after"
            if saved
            else "the model is already fp32: nothing cast",
        }
    finally:
        for t, dtype in saved:
            t.data = t.data.to(dtype)
        torch.backends.cuda.matmul.allow_tf32 = before["matmul_allow_tf32"]
        torch.backends.cudnn.allow_tf32 = before["cudnn_allow_tf32"]
        release()


@contextmanager
def forced_keep(model: Any, keep: torch.Tensor) -> Iterator[None]:
    """`padded_attention` with the key-padding mask `keep` set on every attention module even when
    it is all True. (`padded_attention`'s own setter maps an all-True mask to None, the stock SDPA
    path; forcing it keeps the explicit boolean-mask SDPA call, the kernel the padded side uses.)"""
    from dllm_planners.models.nemotron_attention import KEY_PADDING_ATTR

    with padded_attention(model):
        for layer in model.encoder.layers:
            setattr(layer.self_attn, KEY_PADDING_ATTR, keep)
        yield


def _diffusion_forwards(
    model: Any, ids: torch.Tensor, block: torch.Tensor, pos: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prefill (causal, cache kept), the masked block against the cache (diffusion on, cache not
    updated), the commit (causal, cache updated). `pos` None: no position ids (the B = 1
    adapters' calls); else `[1, L + 32]` per-row positions (the batched decoder's calls)."""
    n = ids.shape[1]
    kw = {} if pos is None else {"position_ids": pos[:, :n]}
    bkw = {} if pos is None else {"position_ids": pos[:, n : n + BLOCK]}
    with diffusion_mode(model, on=False):
        pre = model(ids, use_cache=True, use_causal_mask=True, **kw)
    with diffusion_mode(model, on=True):
        blk = model(block, past_key_values=pre.past_key_values, use_cache=False, **bkw).logits
    with diffusion_mode(model, on=False):
        com = model(
            block, past_key_values=pre.past_key_values, use_cache=True, use_causal_mask=True, **bkw
        ).logits
    return pre.logits[0], blk, com


def _ar_forward(model: Any, ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """The causal encoder forward of `ar_generate` over `ids`, logits of every position."""
    from transformers import DynamicCache

    n = ids.shape[1]
    with diffusion_mode(model, on=False):
        out = model.encoder(
            input_ids=ids,
            position_ids=pos[:, :n],
            past_key_values=DynamicCache(),
            use_cache=True,
            cache_position=torch.arange(n, device=ids.device),
        )
        return model.diffusion_head(out.last_hidden_state)[0]


DELTA_KEYS = ("diffusion_prefill", "diffusion_block", "diffusion_commit", "ar_encoder")


@torch.no_grad()
def padding_logits(model: Any, ids: Sequence[int], n_pad: int, device: torch.device) -> dict:
    """Max |delta logit| at the real positions, B = 1, for the diffusion prefill, the masked
    block against the cache, the commit, and the AR encoder (all prompt positions). Three runs:
    - `padded`: the prompt after `n_pad` pad tokens, padded attention, per-row positions (the
      batched decoder's calls);
    - `masked`: the prompt alone through the same masked SDPA call with an all-True mask (N = 0,
      `forced_keep`), positions 0..L-1;
    - `stock`: the prompt alone, stock attention, no position ids (the B = 1 adapters' calls).
    `DELTA_KEYS` = padded vs masked: the pad effect alone, same kernel (the pass criterion).
    `kernel_*` = masked vs stock: the kernel effect, no padding. `vs_stock_*` = padded vs stock."""
    n = len(ids)
    alone = torch.tensor([list(ids)], dtype=torch.long, device=device)
    padded = torch.tensor([[PAD_ID] * n_pad + list(ids)], dtype=torch.long, device=device)
    keep = torch.tensor([[False] * n_pad + [True] * (n + BLOCK)], device=device)
    keep0 = torch.ones(1, n + BLOCK, dtype=torch.bool, device=device)
    pos, pos0 = row_positions(keep), row_positions(keep0)

    with diffusion_mode(model, on=False):
        seed = int(model(alone, use_cache=True, use_causal_mask=True).logits[0, -1].argmax())
    block = torch.tensor([[seed] + [MASK_ID] * (BLOCK - 1)], dtype=torch.long, device=device)
    stock = _diffusion_forwards(model, alone, block, None)
    with forced_keep(model, keep0):
        masked = _diffusion_forwards(model, alone, block, pos0)
    with forced_keep(model, keep):
        pad = _diffusion_forwards(model, padded, block, pos)
    pad = (pad[0][n_pad:], pad[1], pad[2])
    out: dict[str, float] = {}
    for k, name in enumerate(DELTA_KEYS[:3]):
        out[name] = _max_delta(pad[k], masked[k])
        out[f"kernel_{name}"] = _max_delta(masked[k], stock[k])
        out[f"vs_stock_{name}"] = _max_delta(pad[k], stock[k])
    out["diffusion_max_abs_logit"] = float(stock[1].float().abs().max())
    del stock, masked, pad

    stock_ar = _ar_forward(model, alone, pos0)
    with forced_keep(model, keep0[:, :n]):
        masked_ar = _ar_forward(model, alone, pos0)
    with forced_keep(model, keep[:, : n_pad + n]):
        pad_ar = _ar_forward(model, padded, pos)[n_pad:]
    out["ar_encoder"] = _max_delta(pad_ar, masked_ar)
    out["kernel_ar_encoder"] = _max_delta(masked_ar, stock_ar)
    out["vs_stock_ar_encoder"] = _max_delta(pad_ar, stock_ar)
    out["ar_max_abs_logit"] = float(stock_ar.float().abs().max())
    return out


def _worst(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, float]:
    """Worst pass deltas and kernel / vs-stock deltas over the rows, for one precision."""
    out = {k: max(r[key][k] for r in rows) for k in DELTA_KEYS}
    for prefix in ("kernel_", "vs_stock_"):
        out.update({f"{prefix}{k}": max(r[key][f"{prefix}{k}"] for r in rows) for k in DELTA_KEYS})
    return out


def section_padding(s: Smoke) -> dict[str, Any]:
    """The pass is the fp32 logit check on the real weights (padded vs masked N = 0, every
    forward <= PAD_LOGIT_TOL_FP32). The bf16 logit deltas and the bf16 B = 1 full-decode identity
    (padded vs unpadded) are informational: in bf16 the masked SDPA kernel alone moves logits and
    can flip a token without any leak."""
    cfg = s.cfg
    items = pick_langs(s.pools["mgsm"], cfg.n_padding)
    prompts = [(item, s.prompt(item)) for item in items]
    fp32: dict[tuple[str, int], dict[str, float]] = {}
    with full_precision(s.l.model) as precision:
        for item, ids in prompts:
            for n_pad in cfg.pad_lengths:
                fp32[(item.id, n_pad)] = padding_logits(s.l.model, ids, n_pad, s.l.device)
    rows = []
    for item, ids in prompts:
        base = {
            d: _row(item, s.dec.batch(d, [ids]).rows[0], s.dec.stop_ids(d)) for d in ("pard", "ar")
        }
        s.write_rows("padding", "pard/b1-batched", [base["pard"]])
        s.write_rows("padding", "ar/b1-batched", [base["ar"]])
        for n_pad in cfg.pad_lengths:
            model_dtype = padding_logits(s.l.model, ids, n_pad, s.l.device)
            decodes = {}
            for d in ("pard", "ar"):
                res = s.dec.batch(d, [ids], left_pad=n_pad)
                row = _row(item, res.rows[0], s.dec.stop_ids(d))
                s.write_rows("padding", f"{d}/b1-pad{n_pad}", [row])
                decodes[d] = compare(base[d].gen, row.gen)
            rows.append(
                {
                    "item_id": item.id,
                    "lang": item.lang,
                    "prompt_len": len(ids),
                    "n_pad": n_pad,
                    "fp32": fp32[(item.id, n_pad)],
                    "model_dtype": model_dtype,
                    "decode": decodes,
                }
            )
    worst32 = _worst(rows, "fp32")
    worst_md = _worst(rows, "model_dtype")
    ident = {d: sum(r["decode"][d]["identical"] for r in rows) for d in ("pard", "ar")}
    logits_pass = all(worst32[k] <= PAD_LOGIT_TOL_FP32 for k in DELTA_KEYS)
    return {
        "n_prompts": len(items),
        "pad_lengths": list(cfg.pad_lengths),
        "tolerance_fp32": PAD_LOGIT_TOL_FP32,
        "model_dtype": str(s.l.dtype).replace("torch.", ""),
        "fp32_precision": precision,
        "worst_fp32": worst32,
        "worst_model_dtype": worst_md,
        "delta_basis": "pass: fp32, padded vs the same prompt alone through the same masked SDPA "
        "call (N = 0). kernel_* = masked N = 0 vs the stock path (no padding: the kernel-noise "
        "floor); vs_stock_* = padded vs stock. Model-dtype (bf16 on GPU) deltas and the "
        "full-decode identity are informational",
        "n_rows": len(rows),
        "n_identical_decodes": ident,
        "decode_identity_informational": True,
        "logits_pass": logits_pass,
        "pass": logits_pass,
        "rows": rows,
    }


def worst_case_items(s: Smoke) -> list[DatasetItem]:
    """Every item of every pool, longest prompt first (ties by id): the experiment's worst case."""
    unique = {i.id: i for pool in s.pools.values() for i in pool}  # mgsm11 repeats es/en ids
    return sorted(unique.values(), key=lambda i: (-len(s.prompt(i)), i.id))


def section_memory(s: Smoke) -> dict[str, Any]:
    from dllm_planners.speed.dllm import cuda_probe

    cfg = s.cfg
    probe = cuda_probe(s.dec.l)  # None on CPU: peaks stay null
    never_stop = (s.l.vocab_size + 1,)  # outside the vocabulary: no row ever stops
    worst = worst_case_items(s)
    worst_rows = []
    for b in cfg.batch_sizes:
        chosen = worst[:b]
        for d in ("pard", "ar"):
            rec: dict[str, Any] = {
                "decoder": d,
                "batch": len(chosen),
                "batch_requested": b,
                "prompt_lens": [len(s.prompt(i)) for i in chosen],
                "item_ids": [i.id for i in chosen],
                "max_new_tokens": cfg.max_new_tokens,
                "oom": False,
                "error": None,
                "peak_allocated_gib": None,
                "peak_reserved_gib": None,
                "new_tokens_min": None,
                "reached_cap": False,
                "wall_s": None,
            }
            release()
            try:
                if probe is not None:
                    probe.reset()
                res = s.dec.batch(
                    d, [s.prompt(i) for i in chosen], stop_ids=never_stop, record_steps=False
                )
                new = [r.n_generated for r in res.rows]
                rec.update(
                    new_tokens_min=min(new),
                    reached_cap=all(x == cfg.max_new_tokens for x in new),
                    wall_s=res.wall_s,
                )
                if probe is not None:
                    rec["peak_allocated_gib"] = probe.allocated() / 2**30
                    rec["peak_reserved_gib"] = probe.reserved() / 2**30
                del res
            except Exception as err:
                if not is_oom(err):
                    raise
                rec.update(oom=True, error=str(err).splitlines()[0] if str(err) else "OOM")
            release()
            worst_rows.append(rec)
            s.write_raw("memory", {"run": f"{d}/worst/b{b}", **rec})
    passed = passed_batches(worst_rows, cfg.batch_sizes)
    largest = max(passed) if passed else None

    items = pick_langs(s.pools["mgsm"], cfg.n_agreement)
    speed = []
    plans = [("padded", b) for b in cfg.batch_sizes]
    if largest is not None:
        plans.append(("bucketed", largest))
    for kind, b in plans:
        batches = canonical(s, items, b) if kind == "padded" else bucketed(s, items, b)
        for d in ("pard", "ar"):
            run = s.batched(
                d, items, batches, run=f"{d}/{kind}/b{b}/agreement", section="memory",
                catch_oom=True,
            )  # fmt: skip
            n = len(run.rows)
            speed.append(
                {
                    "decoder": d,
                    "batching": kind,
                    "batch": b,
                    "n_items": len(items),
                    "n_decoded": n,
                    "n_calls": run.n_calls,
                    "mean_realized_batch": statistics.mean(run.batch_sizes)
                    if run.batch_sizes
                    else None,
                    "wall_s": run.wall_s,
                    "s_per_sample": run.wall_s / n if n else None,
                    "mean_generated": statistics.mean(r.n_generated for r in run.rows.values())
                    if n
                    else None,
                    "oom": run.oom,
                    "error": run.error,
                }
            )
    return {
        "batch_sizes": list(cfg.batch_sizes),
        "max_new_tokens": cfg.max_new_tokens,
        "worst_case_rule": "the B longest prompts (tokens) over mgsm main, mgsm11 main (11 "
        "languages) and FLORES+ main; stop set = {vocab_size + 1}, an id outside the vocabulary, "
        "so no row stops and every row generates max_new_tokens tokens",
        "cuda": probe is not None,
        "worst_case": worst_rows,
        "largest_passed_batch": largest,
        "speed": speed,
        "speed_timing": "decode_batch_nemotron wall time with record_steps=True (the bench path), "
        "summed over batches, divided by the rows; includes no model load",
        "passed_batches": passed,
        "pass_rule": "a batch size passes when, in both modes, the worst case ran without OOM and "
        "every row generated max_new_tokens tokens (reached_cap)",
        "pass": largest is not None,
    }


def passed_batches(worst_rows: Sequence[Mapping[str, Any]], sizes: Sequence[int]) -> list[int]:
    """Batch sizes whose worst-case rows (both modes) all ran without OOM and reached the cap."""
    out = []
    for b in sizes:
        rows = [r for r in worst_rows if r["batch_requested"] == b]
        if rows and all(not r["oom"] and r["reached_cap"] for r in rows):
            out.append(b)
    return out


def read_section(cfg: SmokeConfig, name: str) -> dict[str, Any] | None:
    path = cfg.out_dir / "sections" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# What a section's numbers depend on besides the code: a saved section whose values differ from the
# current invocation's came from another run (a CPU stub, another dtype or revision, other
# datasets, another token budget) and must not feed this one's report or its dependent sections.
# The code (git SHA, dirty flag) is listed and warned about, never compared: sections legitimately
# run at different commits.
PROVENANCE_KEYS = ("stub", "revision", "dtype", "max_new_tokens", "datasets")
FLORES_BUDGET_SECTIONS = ("saturation",)  # the sections that also depend on the FLORES+ budget


def provenance(cfg: SmokeConfig, env: Mapping[str, Any]) -> dict[str, Any]:
    """The result-affecting settings of an invocation (`PROVENANCE_KEYS` and the FLORES+ budget)."""
    return {
        "stub": bool(env["stub"]),
        "revision": env["revision"],
        "dtype": env["dtype"],
        "max_new_tokens": env["max_new_tokens"],
        "flores_max_new_tokens": cfg.flores_max_new_tokens,
        "datasets": dict(env["datasets"]),
    }


def provenance_mismatch(
    section: Mapping[str, Any], name: str, current: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """The result-affecting settings (`PROVENANCE_KEYS`, plus the FLORES+ budget for the sections
    that use it) where the saved section differs from `current`: {key: {saved, current}}. A value
    that is unknown on either side (a section file from before provenance was stored knows only its
    stub flag; a report-only rebuild has no model loaded) is not compared."""
    saved = section.get("provenance")
    if saved is None:
        saved = {"stub": section.get("stub")}
    keys = (
        *PROVENANCE_KEYS,
        *(["flores_max_new_tokens"] if name in FLORES_BUDGET_SECTIONS else []),
    )
    out = {}
    for key in keys:
        a, b = saved.get(key), current.get(key)
        if a is not None and b is not None and a != b:
            out[key] = {"saved": a, "current": b}
    return out


def describe_mismatch(mismatch: Mapping[str, Mapping[str, Any]]) -> str:
    return "; ".join(
        f"{k}: saved {v['saved']!r}, now {v['current']!r}" for k, v in mismatch.items()
    )


# The sections that run at one batch size B and where that B came from (`batch_source`):
# quality and agreement choose it (`quality_batch`), saturation inherits the agreement's decision.
BATCH_SECTIONS = ("quality", "agreement", "saturation")
SRC_MEMORY = "memory: largest batch that passed"
SRC_NO_MEMORY = "max(--batch-sizes): the memory section has not run"
SRC_QUALITY = "quality section"
SRC_AGREEMENT = "agreement section"


def capacity_mismatch(
    name: str, section: Mapping[str, Any], present: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Where a saved quality, agreement or saturation section's batch size no longer follows from
    the sections it came from (`present`: the sections that are not stale, in the current out
    dir): {key: {saved, current}}, empty when it still holds. The recorded batch must still be
    the one its recorded source gives now: the memory section's largest passed batch, the
    quality section's batch, the agreement's batch; `--quality-batch` is the user's own choice and
    always holds. A section with no recorded `batch_source` (a file from before it was stored)
    cannot be validated and is stale. A section that errored has no batch: nothing to check."""
    if name not in BATCH_SECTIONS or "error" in section or "batch" not in section:
        return {}
    b, source = section["batch"], section.get("batch_source")
    if not isinstance(source, str):
        return {"batch_source": {"saved": None, "current": "a recorded batch source (rerun it)"}}
    if source.startswith("--quality-batch"):
        return {}
    if source == SRC_MEMORY:
        memory = present.get("memory")
        now = None if memory is None else memory.get("largest_passed_batch")
        if memory is None or "error" in memory or now is None:
            return {"batch": {"saved": b, "current": "no passing memory section"}}
        return {} if now == b else {"batch": {"saved": b, "current": f"{now} (memory section)"}}
    if source == SRC_NO_MEMORY:
        if "memory" in present:  # the memory section has run since: B should follow it
            return {"batch": {"saved": b, "current": "chosen before the memory section ran"}}
        return {}
    upstream = {SRC_QUALITY: "quality", SRC_AGREEMENT: "agreement"}.get(source)
    if upstream is None:
        return {"batch_source": {"saved": source, "current": "a known batch source"}}
    up = present.get(upstream)
    now = None if up is None else up.get("batch")
    if now != b:
        return {"batch": {"saved": b, "current": f"{now} ({upstream} section)"}}
    return {}


def classify_sections(
    cfg: SmokeConfig, current: Mapping[str, Any]
) -> tuple[
    dict[str, dict[str, Any] | None],
    dict[str, dict[str, Any]],
    dict[str, dict[str, dict[str, Any]]],
]:
    """(saved, present, stale) for the section files of `cfg.out_dir`: `stale` maps a section to
    its mismatch ({key: {saved, current}}) when it was made with other settings than `current`
    (`provenance_mismatch`) or its batch size no longer follows from the sections it came from
    (`capacity_mismatch`, checked in run order against the sections that are not stale)."""
    saved = {n: read_section(cfg, n) for n in SECTIONS}
    present: dict[str, dict[str, Any]] = {}
    stale: dict[str, dict[str, dict[str, Any]]] = {}
    for name in SECTIONS:
        section = saved[name]
        if section is None:
            continue
        mismatch = provenance_mismatch(section, name, current) or capacity_mismatch(
            name, section, present
        )
        if mismatch:
            stale[name] = mismatch
        else:
            present[name] = section
    return saved, present, stale


def read_fresh(s: Any, name: str) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]] | None]:
    """`read_section` for a section this one depends on: (section, None) when it is there and was
    made with this invocation's settings (or the invocation's are unknown), (None, mismatch) when
    it is stale (excluded; the caller says so), (None, None) when it is not there. Stale means
    other settings (`provenance_mismatch`) or a batch size that no longer follows from the memory,
    quality or agreement section now saved (`capacity_mismatch`)."""
    current = getattr(s, "provenance", None)
    if current is None:
        return read_section(s.cfg, name), None
    saved, present, stale = classify_sections(s.cfg, current)
    if name in stale:
        return None, stale[name]
    return present.get(name), None


def stale_input(mismatch: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The placeholder `decide` reads for a section that was stale."""
    return {"stale": describe_mismatch(mismatch)}


class NoBatchError(RuntimeError):
    """The memory section ran and no batch size passed (or it failed): no quality batch."""


def quality_batch(cfg: SmokeConfig, current: Mapping[str, Any] | None = None) -> tuple[int, str]:
    """`--quality-batch`; else the memory section's largest passed B; else, only when the memory
    section has never run in this out dir, max(--batch-sizes). Raises `NoBatchError` when the
    memory section ran and errored or passed no batch size, or (with `current`, the invocation's
    `provenance`) when it was made with other settings (pass --quality-batch to override)."""
    if cfg.quality_batch is not None:
        return cfg.quality_batch, "--quality-batch"
    memory = read_section(cfg, "memory")
    if memory is not None and current is not None:
        mismatch = provenance_mismatch(memory, "memory", current)
        if mismatch:
            raise NoBatchError(
                f"the memory section in this out dir is stale ({describe_mismatch(mismatch)}): "
                "rerun it (--sections memory) or pass --quality-batch to choose B"
            )
    if memory is None:
        return max(cfg.batch_sizes), SRC_NO_MEMORY
    if "error" in memory:
        raise NoBatchError(
            f"the memory section failed ({memory['error']}); pass --quality-batch to choose B"
        )
    if memory.get("largest_passed_batch") is None:
        raise NoBatchError(
            "the memory section ran and no batch size passed (OOM or rows short of the cap); "
            "pass --quality-batch to choose B"
        )
    return int(memory["largest_passed_batch"]), SRC_MEMORY


def paired_ci(diffs: Mapping[str, float], seed: int) -> dict[str, Any]:
    """Mean paired difference and its 95 % percentile CI (`analysis.aggregate` bootstrap over
    items, `random.Random(seed)`, N_RESAMPLES resamples)."""
    n = len(diffs)
    if not n:
        return {"n": 0, "mean": None, "ci95": [None, None], "includes_zero": None}
    units = {i: {"d": float(d)} for i, d in diffs.items()}
    (reps,) = bootstrap_replicates(
        units, [lambda t: t["d"] / n], n_resamples=N_RESAMPLES, seed=seed
    )
    lo, hi = percentile_ci(reps)
    mean = sum(diffs.values()) / n
    return {
        "n": n,
        "mean": mean,
        "ci95": [lo, hi],
        "includes_zero": None if lo is None else lo <= 0 <= hi,
    }


def _texts(s: Smoke, gens: Mapping[str, Sequence[int]], decoder: str) -> dict[str, str]:
    """The text the scorer reads: the generated ids before the first stop, decoded as
    `trace.sample.build_result` decodes them."""
    stops = set(s.dec.stop_ids(decoder))
    out = {}
    for item_id, gen in gens.items():
        content = list(gen[:-1]) if gen and gen[-1] in stops else list(gen)
        out[item_id] = s.l.tokenizer.decode(content, clean_up_tokenization_spaces=False)
    return out


def section_quality(s: Smoke) -> dict[str, Any]:
    cfg = s.cfg
    b, source = quality_batch(cfg, s.provenance)
    items = [it for lang in LANGS for it in pick(s.pools["mgsm"], lang, cfg.n_quality)]
    by_id = {i.id: i for i in items}
    out: dict[str, Any] = {"batch": b, "batch_source": source, "n_per_language": cfg.n_quality}
    cells = []
    for d in ("pard", "ar"):
        ref = s.b1(d, items, "quality")
        run = s.batched(d, items, canonical(s, items, b), run=f"{d}/padded/b{b}/quality",
                        section="quality")  # fmt: skip
        scores = {
            kind: s.scorer(by_id, _texts(s, gens, d))
            for kind, gens in (("b1", ref), ("batched", run.gens()))
        }
        for lang in LANGS:
            ids = [i.id for i in items if i.lang == lang]
            one, many = scores["b1"]["per_item"], scores["batched"]["per_item"]
            both = [i for i in ids if one.get(i) is not None and many.get(i) is not None]
            diffs = {i: many[i] - one[i] for i in both}
            ident = identity({i: ref[i] for i in ids}, {i: run.rows[i].gen for i in ids})
            cells.append(
                {
                    "decoder": d,
                    "lang": lang,
                    "metric": scores["b1"]["metric"],
                    "score_b1": _mean([one.get(i) for i in ids]),
                    "score_batched": _mean([many.get(i) for i in ids]),
                    "paired": paired_ci(diffs, cfg.seed),
                    "n_unscored": len(ids) - len(both),
                    "n_identical_tokens": ident["n_identical"],
                    "n_items": len(ids),
                }
            )
    out["cells"] = cells
    out["pass_rule"] = "every cell: every item scored on both sides and the paired CI95 includes 0"
    out["pass"] = quality_pass(cells)
    return out


def quality_pass(cells: Sequence[Mapping[str, Any]]) -> bool:
    """Every cell has all its items scored on both sides (paired n == n_items, no unscored
    item) and a paired CI95 that includes 0; no cell at all is a failure."""
    return bool(cells) and all(
        c["paired"]["includes_zero"] is True
        and c["paired"]["n"] == c["n_items"]
        and c.get("n_unscored", 0) == 0
        for c in cells
    )


def _mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def control_batches(
    s: Smoke,
    targets: Sequence[DatasetItem],
    batch: int,
    padded_batches: Sequence[Sequence[str]] | None = None,
) -> tuple[list[list[str]], list[dict[str, Any]], list[DatasetItem]]:
    """The unpadded control: every target in a batch whose rows all have its exact prompt length,
    and whose realized size is the size of the PADDED batch that holds that target
    (`padded_batches`, e.g. 32 and a last short one of 16 for 48 items at B = 32), so that a
    difference between the two arms is padding and not batch size. Without `padded_batches` every
    size is `batch`. Targets of
    one (length, size) share batches (chunks of at most that size); each batch is filled with other
    prompts of that length from the pool (mgsm11, all languages, then FLORES+; id order), else with
    copies of its targets (cycled). Returns the batches (ids; a copy is the target's id again), one
    fill record per batch, and the filler items."""
    size_of = {i: len(b) for b in (padded_batches if padded_batches is not None else []) for i in b}
    target_ids = {t.id for t in targets}
    pool: dict[int, list[DatasetItem]] = {}
    for name in ("mgsm11", "flores"):
        for item in sorted(s.pools.get(name, []), key=lambda i: i.id):
            if item.id not in target_ids:
                pool.setdefault(len(s.prompt(item)), []).append(item)
    by_class: dict[tuple[int, int], list[DatasetItem]] = {}
    for t in sorted(targets, key=lambda i: i.id):
        by_class.setdefault((len(s.prompt(t)), size_of.get(t.id, batch)), []).append(t)
    free_of: dict[int, list[DatasetItem]] = {}
    batches, fills, fillers = [], [], []
    for length, size in sorted(by_class):
        group = by_class[(length, size)]
        free = free_of.setdefault(length, list(pool.get(length, [])))
        for start in range(0, len(group), size):
            chunk = group[start : start + size]
            ids = [t.id for t in chunk]
            n_pool = min(size - len(chunk), len(free))
            extra, free[:] = free[:n_pool], free[n_pool:]
            fillers.extend(extra)
            ids += [e.id for e in extra]
            n_copy = size - len(ids)
            ids += [chunk[k % len(chunk)].id for k in range(n_copy)]
            batches.append(ids)
            fills.append(
                {
                    "length": length,
                    "size": size,
                    "targets": len(chunk),
                    "pool_fill": n_pool,
                    "copy_fill": n_copy,
                }
            )
    return batches, fills, fillers


def run_control(
    s: Smoke,
    decoder: str,
    targets: Sequence[DatasetItem],
    batch: int,
    padded_batches: Sequence[Sequence[str]] | None = None,
) -> tuple[dict[str, list[int]], list[dict[str, Any]]]:
    batches, fills, fillers = control_batches(s, targets, batch, padded_batches)
    by_id = {i.id: i for i in [*targets, *fillers]}
    target_ids = {t.id for t in targets}
    gens: dict[str, list[int]] = {}
    stop_ids = s.dec.stop_ids(decoder)
    rows = []
    batch_of = {}
    for ids in batches:
        res = s.dec.batch(decoder, [s.prompt(by_id[i]) for i in ids])
        for i, row in zip(ids, res.rows, strict=True):
            if i in target_ids and i not in gens:
                r = _row(by_id[i], row, stop_ids)
                gens[i] = r.gen
                rows.append(r)
                batch_of[i] = (batch_sig(ids), len(ids))
    s.write_rows("agreement", f"{decoder}/control/b{batch}/agreement", rows, batch_of)
    return gens, fills


def decide(padding: Mapping[str, Any] | None, agree: Mapping[str, Any] | None) -> dict:
    """The design's decision rule: padded only if the artificial-padding test passes AND, in both
    modes, padded identity against B = 1 is at least the unpadded control's; else length-bucketed.
    A proposal: Ciro approves it."""
    b = None if agree is None or "stale" in agree else agree.get("batch")
    reasons = []
    if padding is not None and "stale" in padding:
        reasons.append(f"the padding section is stale ({padding['stale']}): rerun it")
    elif padding is None or "pass" not in padding:
        reasons.append("no padding section result")
    elif "error" in padding:
        # run_smoke stores pass: False on any exception (an OOM in the fp32 cast, a load error):
        # that is not a failed check
        reasons.append(f"artificial padding errored before the check finished: {padding['error']}")
    elif not padding["pass"]:
        reasons.append("artificial padding failed (fp32 logit check)")
    if agree is not None and "stale" in agree:
        reasons.append(f"the agreement section is stale ({agree['stale']}): rerun it")
    elif agree is None or "modes" not in agree:
        reasons.append("no agreement section result")
    else:
        for d, m in agree["modes"].items():
            p, c = m["padded"]["share_identical"], m["control"]["share_identical"]
            if p < c:
                reasons.append(f"{d}: padded identity {p:.3f} < unpadded control {c:.3f}")
    mode = "padded" if not reasons else "length-bucketed"
    return {"batching": mode, "batch": b, "reasons": reasons, "status": "proposal"}


def section_agreement(s: Smoke) -> dict[str, Any]:
    cfg = s.cfg
    quality, stale_quality = read_fresh(s, "quality")  # a stale quality section gives no batch
    stale_inputs = {} if stale_quality is None else {"quality": describe_mismatch(stale_quality)}
    if quality is not None and "batch" in quality and cfg.quality_batch is None:
        b, source = int(quality["batch"]), SRC_QUALITY
    else:
        b, source = quality_batch(cfg, s.provenance)
    items = pick_langs(s.pools["mgsm"], cfg.n_agreement)
    ids = [i.id for i in items]
    modes = {}
    for d in ("pard", "ar"):
        ref = s.b1(d, items, "agreement")
        padded_batches = canonical(s, items, b)
        padded = s.stored(f"{d}/padded/b{b}/agreement", ids, ("memory",), padded_batches)
        if padded is None:
            padded = s.batched(d, items, padded_batches, run=f"{d}/padded/b{b}/agreement",
                               section="agreement").gens()  # fmt: skip
        control, fills = run_control(s, d, items, b, padded_batches)
        bucket_batches = bucketed(s, items, b)
        bucket = s.stored(f"{d}/bucketed/b{b}/agreement", ids, ("memory",), bucket_batches)
        if bucket is None:
            bucket = s.batched(d, items, bucket_batches, run=f"{d}/bucketed/b{b}/agreement",
                               section="agreement").gens()  # fmt: skip
        modes[d] = {
            "padded": identity(ref, padded),
            "control": {
                **identity(ref, control),
                "batches": len(fills),
                "pool_fill": sum(f["pool_fill"] for f in fills),
                "copy_fill": sum(f["copy_fill"] for f in fills),
                "fills": fills,
            },
            "bucketed": {
                **identity(ref, bucket),
                "batches": len(bucket_batches),
                "mean_realized_batch": len(items) / len(bucket_batches),
            },
        }
    out = {"batch": b, "batch_source": source, "n_items": len(items), "modes": modes}
    padding, stale_padding = read_fresh(s, "padding")
    if stale_padding is not None:
        padding = stale_input(stale_padding)
        stale_inputs["padding"] = describe_mismatch(stale_padding)
    if stale_inputs:
        out["stale_inputs"] = stale_inputs  # saved sections of another run, left out of this one
    out["decision"] = decide(padding, out)
    out["pass"] = None  # informational: the output is the decision (a proposal)
    return out


def section_saturation(s: Smoke) -> dict[str, Any]:
    cfg = s.cfg
    agree, stale_agree = read_fresh(s, "agreement")
    padding, stale_padding = read_fresh(s, "padding")
    stale_inputs = {
        name: describe_mismatch(m)
        for name, m in (("agreement", stale_agree), ("padding", stale_padding))
        if m is not None
    }
    if stale_padding is not None:
        padding = stale_input(stale_padding)
    if stale_agree is not None:
        agree = stale_input(stale_agree)
    # always from the current padding and agreement sections: a decision saved inside the
    # agreement section may predate a padding rerun that has since changed (or failed)
    decision = decide(padding, agree)
    if decision.get("batch"):
        b, source = decision["batch"], SRC_AGREEMENT
    else:
        b, source = quality_batch(cfg, s.provenance)
    kind = "padded" if decision["batching"] == "padded" else "bucketed"
    cells = []
    for name, lang in SATURATION_CELLS:
        if name not in s.pools:
            for d in ("ar", "topk2"):
                cells.append({"decoder": d, "dataset": name, "lang": lang, "skipped":
                              "dataset missing (stub mode)"})  # fmt: skip
            continue
        items = pick(s.pools[name], lang, cfg.n_saturation)
        by_id = {i.id: i for i in items}
        batches = canonical(s, items, b) if kind == "padded" else bucketed(s, items, b)
        budget = cfg.flores_max_new_tokens if name == "flores" else cfg.max_new_tokens
        tag = f"-t{budget}" if name == "flores" else ""  # a FLORES run never matches a 512 one
        for d in ("ar", "topk2"):
            run = s.batched(d, items, batches, run=f"{d}/{kind}/b{b}/sat-{name}-{lang}{tag}",
                            section="saturation", max_new_tokens=budget)  # fmt: skip
            score = s.scorer(by_id, _texts(s, run.gens(), d))
            rows = list(run.rows.values())
            cells.append(
                {
                    "decoder": d,
                    "dataset": name,
                    "lang": lang,
                    "direction": FLORES_DIRECTION[lang] if name == "flores" else None,
                    "max_new_tokens": budget,
                    "n": len(rows),
                    "metric": score["metric"],
                    "score": score["corpus"],
                    "mean_generated": statistics.mean(r.n_generated for r in rows),
                    "share_hit_max": sum(r.stopped_by == "length" for r in rows) / len(rows),
                    "n_calls": run.n_calls,
                }
            )
    return {
        "batching": kind,
        "batch": b,
        "batch_source": source,
        **({"stale_inputs": stale_inputs} if stale_inputs else {}),
        "decision_used": decision,
        "max_new_tokens": cfg.max_new_tokens,
        "flores_max_new_tokens": cfg.flores_max_new_tokens,
        "cells": cells,
        "pass": None,
        "note": "informational: no pass criterion (design §6, E2.5)",
    }


SECTION_FUNCS: dict[str, Callable[[Smoke], dict[str, Any]]] = {
    "parity": section_parity,
    "padding": section_padding,
    "memory": section_memory,
    "quality": section_quality,
    "agreement": section_agreement,
    "saturation": section_saturation,
}


# --------------------------------------------------------------------------------------------
# scorer


def bench_scorer(items: Mapping[str, DatasetItem], texts: Mapping[str, str]) -> dict[str, Any]:
    """MGSM: `scoring.quality.score_cell` (lm-eval flexible-extract exact match, the bench
    scorer); corpus = mean. FLORES+: `scoring.flores.score_flores` (the function score_cell
    calls), corpus chrF++. The texts are already cut before the first stop."""
    samples = [
        (
            {"sample_id": i, "output_text": texts[i], "tokens": []},
            {"model": {"stop_ids": [STOP_ID]}},
        )
        for i in sorted(texts)
    ]
    sub = {i: items[i] for i in texts}
    if all(item.task is None and item.reference is not None for item in sub.values()):
        from dllm_planners.scoring.flores import score_flores

        score = score_flores(samples, {i: sub[i].reference for i in sub})
        return {
            "metric": "chrf++,corpus",
            "per_item": {r.item_id: r.chrf for r in score.rows},
            "corpus": score.corpus_chrf,
        }
    from dllm_planners.scoring.quality import BENCHMARK_METRICS, score_cell

    rows = score_cell(sub, samples, "mgsm")
    per_item = {i: rows[i].primary if i in rows else None for i in sub}
    return {
        "metric": BENCHMARK_METRICS["mgsm"].primary,
        "per_item": per_item,
        "corpus": _mean(per_item.values()),
    }


# --------------------------------------------------------------------------------------------
# planning, running, reporting


def planned_decodes(s: Smoke) -> dict[str, dict[str, int]]:
    """Upper bound of the decodes each section runs (before reuse of B = 1 or speed runs):
    `b1` single-sample decodes (loop or remote generate), `rows` batched rows, `calls` batched
    decode calls. The quality and agreement batch is the one known now (it may change after the
    memory section)."""
    cfg = s.cfg
    try:
        b, _ = quality_batch(cfg, s.provenance)
    except NoBatchError:
        b = max(cfg.batch_sizes)  # only for the estimate; the quality section will refuse
    n_pads = len(cfg.pad_lengths)
    agree_items = pick_langs(s.pools["mgsm"], cfg.n_agreement)
    n_q = 2 * cfg.n_quality
    out = {
        "parity": {"b1": 7 * cfg.n_parity, "rows": 0, "calls": 0},
        "padding": {"b1": 2 * cfg.n_padding * (1 + n_pads), "rows": 0, "calls": 0},
    }
    speed_calls = sum(len(canonical(s, agree_items, x)) for x in cfg.batch_sizes)
    bucket_calls = len(bucketed(s, agree_items, max(cfg.batch_sizes)))
    out["memory"] = {
        "b1": 0,
        "rows": 2 * (sum(cfg.batch_sizes) + len(agree_items) * (len(cfg.batch_sizes) + 1)),
        "calls": 2 * (len(cfg.batch_sizes) + speed_calls + bucket_calls),
    }
    out["quality"] = {"b1": 2 * n_q, "rows": 2 * n_q, "calls": -(-n_q // b) * 2}
    control, _, _ = control_batches(s, agree_items, b, canonical(s, agree_items, b))
    out["agreement"] = {
        "b1": 0,
        "rows": 2 * (2 * len(agree_items) + sum(len(c) for c in control)),
        "calls": 2 * (len(canonical(s, agree_items, b)) + len(control)
                      + len(bucketed(s, agree_items, b))),
    }  # fmt: skip
    sat_rows = sat_calls = 0
    for name, lang in SATURATION_CELLS:
        if name in s.pools:
            cell = pick(s.pools[name], lang, cfg.n_saturation)
            sat_rows += 2 * len(cell)
            sat_calls += 2 * len(canonical(s, cell, b))  # padded; bucketed has more calls
    out["saturation"] = {"b1": 0, "rows": sat_rows, "calls": sat_calls}
    return {k: v for k, v in out.items() if k in cfg.sections}


def environment(loaded: Loaded | None, cfg: SmokeConfig, shas: Mapping[str, str]) -> dict:
    from dllm_planners.speed.ar import speed_env
    from dllm_planners.trace.manifest import git_info

    return {
        **speed_env(),
        "git": git_info(),
        "model": DLLM_KEY,
        "ar_model": AR_KEY,
        "revision": None if loaded is None else loaded.revision,
        "dtype": None if loaded is None else str(loaded.dtype).replace("torch.", ""),
        "device": None if loaded is None else str(loaded.device),
        "stub": cfg.stub,
        "seed": cfg.seed,
        "max_new_tokens": cfg.max_new_tokens,
        "datasets": dict(shas),
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8")  # fmt: skip


def run_smoke(
    cfg: SmokeConfig,
    *,
    loaded: Loaded | None = None,
    scorer: Scorer | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the selected sections in the fixed order, each into `sections/<name>.json` (an error is
    recorded there and the next section runs), then rebuild both reports from every section file
    present. Returns report.json's content."""
    unknown = sorted(set(cfg.sections) - set(SECTIONS))
    if unknown:
        raise ValueError(f"unknown sections {unknown}; known: {list(SECTIONS)}")
    if cfg.max_new_tokens % BLOCK:
        raise ValueError(f"max_new_tokens must be a multiple of {BLOCK}")
    seed_all(cfg.seed)
    load_pools(cfg)  # fail on a missing dataset before loading the weights
    if loaded is None:
        loaded = load_stub() if cfg.stub else load_real()
    smoke = Smoke(cfg, loaded, scorer or bench_scorer)
    env = environment(loaded, cfg, smoke.shas)
    smoke.provenance = provenance(cfg, env)
    plan = planned_decodes(smoke)
    for name, counts in plan.items():
        log(f"[plan] {name}: {counts['b1']} B=1 decodes, {counts['rows']} batched rows in "
            f"{counts['calls']} calls (upper bound, before reuse)")  # fmt: skip
    for name in SECTIONS:
        if name not in cfg.sections:
            continue
        seed_all(cfg.seed)
        log(f"[run] {name} ...")
        smoke.open_raw(name)
        smoke.reuse_log = []
        t0 = time.perf_counter()
        try:
            result = SECTION_FUNCS[name](smoke)
        except Exception as err:  # recorded so the other sections still run
            import traceback

            result = {"error": f"{type(err).__name__}: {err}", "traceback":
                      traceback.format_exc(limit=8), "pass": False}  # fmt: skip
        finally:
            smoke.close_raw(name)
        result = {
            "section": name,
            **result,
            "wall_s": time.perf_counter() - t0,
            "seed": cfg.seed,
            "git_sha": env["git"]["sha"],
            "git_dirty": env["git"]["dirty"],
            "stub": cfg.stub,
            "provenance": smoke.provenance,
            "settings": smoke.settings,
            "reused_from": smoke.reuse_log,
        }
        write_json(cfg.out_dir / "sections" / f"{name}.json", result)
        log(f"[done] {name}: pass={result.get('pass')} in {result['wall_s']:.1f} s"
            + (f" ERROR {result['error']}" if "error" in result else ""))  # fmt: skip
        release()
    return build_reports(cfg, env, plan, log=log)


def failed_sections(report: Mapping[str, Any], sections: Iterable[str]) -> list[str]:
    """The sections among `sections` (those run in this invocation) whose file records an error
    or `pass: false` (`pass: null` is informational, never a failure)."""
    out = []
    for name in sections:
        sec = report["sections"].get(name)
        if sec is None or "error" in sec or sec.get("pass") is False:
            out.append(name)
    return out


def build_reports(
    cfg: SmokeConfig,
    env: Mapping[str, Any],
    plan: Mapping[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Rebuild report.json and report.md from the saved sections. A section made with other
    result-affecting settings than this invocation's (`provenance_mismatch`: stub flag, model
    revision, dtype, dataset hashes, token budgets) is `stale`: left out of `sections` and of the
    decision, listed in `stale_sections`. Sections made at different commits are not stale: each
    one's git SHA and dirty flag are listed in `section_code`, and `log` gets a warning line when
    they differ."""
    current = provenance(cfg, env)
    saved, present, stale_mismatch = classify_sections(cfg, current)
    stale: dict[str, dict[str, Any]] = {}
    for name, mismatch in stale_mismatch.items():
        section = saved[name] or {}
        stale[name] = {
            "mismatch": mismatch,
            "git_sha": section.get("git_sha"),
            "git_dirty": section.get("git_dirty"),
            "note": "made with other settings than this invocation's, or with a batch size that "
            "no longer follows from the memory or quality section: rerun this section "
            "(`--sections " + name + "`); excluded from the decision",
        }
    section_code = {
        n: {"git_sha": v.get("git_sha"), "git_dirty": v.get("git_dirty")}
        for n, v in present.items()
    }
    code_warning = None
    if len({(c["git_sha"], c["git_dirty"]) for c in section_code.values()}) > 1:
        code_warning = "sections ran at different commits: " + ", ".join(
            f"{n}={_f(c['git_sha'])[:8]}{' (dirty)' if c['git_dirty'] else ''}"
            for n, c in section_code.items()
        )
        log(f"[warn] {code_warning}")
    for name, info in stale.items():
        log(f"[warn] section {name} is stale ({describe_mismatch(info['mismatch'])}): rerun it")
    padding = present.get("padding")
    if "padding" in stale:
        padding = {"stale": describe_mismatch(stale["padding"]["mismatch"])}
    agreement = present.get("agreement")
    if "agreement" in stale:
        agreement = {"stale": describe_mismatch(stale["agreement"]["mismatch"])}
    report = {
        "environment": dict(env),
        "planned_decodes_last_run": plan,
        "sections": present,
        "missing_sections": [n for n in SECTIONS if saved[n] is None],
        "stale_sections": stale,
        "section_code": section_code,
        "code_warning": code_warning,
        "proposal": decide(padding, agreement),
        "labels": "every number is measured by this smoke (n and conditions in each section); "
        "the proposal awaits Ciro's approval",
    }
    write_json(cfg.out_dir / "report.json", report)
    (cfg.out_dir / "report.md").write_text(render_md(report), encoding="utf-8")
    return report


# --------------------------------------------------------------------------------------------
# report.md


def _f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _g(x: float | None) -> str:
    return "-" if x is None else f"{x:.3g}"


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_f(c) for c in r) + " |" for r in rows]
    return lines + [""]


def _md_parity(sec: Mapping[str, Any]) -> list[str]:
    rows = [
        (k, c["n"], c["n_identical"], c["pass"], json.dumps(c["nfe_diff_counts"]))
        for k, c in sec["checks"].items()
    ]
    return [
        f"n = {sec['n']} MGSM prompts (half es, half en), max_new_tokens {sec['max_new_tokens']}, "
        f"tau {sec['tau']}. Tokens compared up to the first stop.",
        "",
        *_table(("comparison", "n", "identical", "pass", "nfe diff: count"), rows),
        sec["note"],
        "",
    ]


def _md_padding(sec: Mapping[str, Any]) -> list[str]:
    w32, wmd = sec["worst_fp32"], sec["worst_model_dtype"]
    rows = [
        (k, _g(w32[k]), sec["tolerance_fp32"], _g(w32[f"kernel_{k}"]), _g(wmd[k]),
         _g(wmd[f"kernel_{k}"]))
        for k in DELTA_KEYS
    ]  # fmt: skip
    ident = sec["n_identical_decodes"]
    md = sec["model_dtype"]
    return [
        f"n = {sec['n_prompts']} prompts x pads {sec['pad_lengths']} ({sec['n_rows']} rows), "
        f"B = 1. Pass = the fp32 logit check on these weights: padded vs the same prompt "
        f"through the same masked SDPA call (N = 0) <= {sec['tolerance_fp32']} "
        f"(our choice, PAD_LOGIT_TOL_FP32), TF32 off. The {md} columns are informational; "
        "the kernel column is the noise floor without any padding (masked N = 0 vs the stock "
        "path).",
        "",
        *_table(
            (
                "forward",
                "fp32 padded vs masked (pass)",
                "fp32 tolerance",
                "fp32 kernel floor",
                f"{md} padded vs masked",
                f"{md} kernel floor",
            ),
            rows,
        ),  # fmt: skip
        f"{md} full-decode token identity vs no padding (informational): PARD "
        f"{ident['pard']}/{sec['n_rows']}, AR {ident['ar']}/{sec['n_rows']}. A {md} mismatch can "
        "come from the masked SDPA kernel (see its noise floor), not from a leak. "
        f"Why the {md} deltas are not a gate (a lead ruling, not an oversight): on the real "
        f"weights the {md} kernel-only deltas (masked N = 0 vs stock, no padding) are already of "
        "the same order as the padded ones, so a max |delta| in that precision cannot tell noise "
        "from a leak; the fp32 check is the direct proof that the mask works, and the "
        f"{md} deltas are reported next to the kernel floor. "
        f"Logits pass (fp32): {_f(sec['logits_pass'])}.",
        "",
    ]


def _md_memory(sec: Mapping[str, Any]) -> list[str]:
    worst = [
        (r["decoder"], r["batch"], max(r["prompt_lens"]) if r["prompt_lens"] else None,
         r["peak_allocated_gib"], r["peak_reserved_gib"], r["oom"], r["reached_cap"], r["wall_s"])
        for r in sec["worst_case"]
    ]  # fmt: skip
    speed = [
        (r["decoder"], r["batching"], r["batch"], r["n_decoded"], r["mean_realized_batch"],
         r["s_per_sample"], r["mean_generated"], r["oom"])
        for r in sec["speed"]
    ]  # fmt: skip
    return [
        f"Worst case: {sec['worst_case_rule']}. CUDA: {_f(sec['cuda'])} (peaks null without it).",
        "",
        *_table(
            (
                "decoder",
                "B",
                "longest prompt",
                "peak alloc GiB",
                "peak reserved GiB",
                "OOM",
                "reached cap",
                "wall s",
            ),
            worst,
        ),  # fmt: skip
        f"Largest batch that passed (no OOM and every row at the cap, both modes): "
        f"{_f(sec['largest_passed_batch'])}.",
        "",
        f"Seconds per sample ({sec['speed_timing']}):",
        "",
        *_table(
            (
                "decoder",
                "batching",
                "B",
                "n",
                "mean realized B",
                "s/sample",
                "mean generated",
                "OOM",
            ),
            speed,
        ),  # fmt: skip
    ]


def _md_quality(sec: Mapping[str, Any]) -> list[str]:
    rows = [
        (c["decoder"], c["lang"], c["paired"]["n"], c["score_b1"], c["score_batched"],
         c["paired"]["mean"], _f(c["paired"]["ci95"][0]) + " .. " + _f(c["paired"]["ci95"][1]),
         c["paired"]["includes_zero"], f"{c['n_identical_tokens']}/{c['n_items']}")
        for c in sec["cells"]
    ]  # fmt: skip
    return [
        f"Padded batches at B = {sec['batch']} ({sec['batch_source']}) vs B = 1 (loop), "
        f"{sec['n_per_language']} MGSM items per language; paired bootstrap 95 % CI "
        f"({N_RESAMPLES} resamples, seed {sec['seed']}).",
        "",
        *_table(
            (
                "decoder",
                "lang",
                "n",
                "score B=1",
                "score batched",
                "mean diff",
                "CI95",
                "CI has 0",
                "identical tokens",
            ),
            rows,
        ),  # fmt: skip
    ]


def _md_agreement(sec: Mapping[str, Any]) -> list[str]:
    rows = []
    for d, m in sec["modes"].items():
        for kind in ("padded", "control", "bucketed"):
            v = m[kind]
            extra = ""
            if kind == "control":
                extra = (
                    f"{v['batches']} batches, pool fill {v['pool_fill']}, copies {v['copy_fill']}"
                )
            if kind == "bucketed":
                extra = f"mean realized B {v['mean_realized_batch']:.2f}"
            rows.append((d, kind, v["n_items"], v["n_identical"], v["share_identical"],
                         v["median_first_diff"], extra))  # fmt: skip
    return [
        f"n = {sec['n_items']} MGSM prompts (half es, half en; a subset of the quality items) at "
        f"B = {sec['batch']} ({sec['batch_source']}), each vs B = 1 (loop), tokens up to the "
        "first stop.",
        "",
        *_table(
            ("decoder", "batching", "n", "identical", "share", "median first diff", "notes"), rows
        ),  # fmt: skip
    ]


def _md_saturation(sec: Mapping[str, Any]) -> list[str]:
    rows = [
        (c["decoder"], c["dataset"], c.get("direction") or c["lang"], c.get("max_new_tokens"),
         c.get("n"), c.get("metric"), c.get("score"), c.get("mean_generated"),
         c.get("share_hit_max"), c.get("skipped"))
        for c in sec["cells"]
    ]  # fmt: skip
    flores = sec.get("flores_max_new_tokens")
    return [
        f"{sec['batching']} batches at B = {sec['batch']}, max_new_tokens "
        f"{sec['max_new_tokens']} on MGSM and {flores if flores is not None else 'n/a'} on "
        "FLORES+ (the FLORES specs' value). MGSM: mean exact match (flexible-extract); FLORES+: "
        "corpus chrF++.",
        "",
        *_table(
            (
                "decoder",
                "dataset",
                "lang",
                "max new tokens",
                "n",
                "metric",
                "score",
                "mean generated",
                "share at max tokens",
                "skipped",
            ),
            rows,
        ),  # fmt: skip
    ]


MD_SECTIONS = {
    "parity": ("1. Parity at B = 1", _md_parity),
    "padding": ("2. Artificial padding", _md_padding),
    "memory": ("3. Memory and seconds per sample", _md_memory),
    "quality": ("4. Quality: padded B vs B = 1", _md_quality),
    "agreement": ("5. Agreement: padded vs unpadded control vs bucketed", _md_agreement),
    "saturation": ("6. Saturation", _md_saturation),
}


def render_md(report: Mapping[str, Any]) -> str:
    env = report["environment"]
    git = env.get("git") or {}
    lines = [
        "# Nemotron-Labs-Diffusion-3B smoke",
        "",
        f"Measured by this smoke{' (STUB: tiny random weights on CPU, mechanics only)' if env.get('stub') else ''}; "  # noqa: E501
        "not reviewed by a human. No claim beyond these numbers.",
        "",
        f"- GPU: {_f(env.get('gpu'))}, driver {_f(env.get('driver'))}, torch "
        f"{_f(env.get('torch'))}, transformers {_f(env.get('transformers'))}",
        f"- git {_f(git.get('sha'))} (dirty: {_f(git.get('dirty'))}), model {env.get('model')} "
        f"@ {_f(env.get('revision'))}, {_f(env.get('dtype'))}, seed {env.get('seed')}",
        "",
    ]
    stale = report.get("stale_sections") or {}
    if stale:
        lines += ["## Stale sections (rerun needed, left out of the proposal)", ""]
        lines += [
            f"- {name}: made with other settings ({describe_mismatch(info['mismatch'])}); "
            f"rerun with `--sections {name}`"
            for name, info in stale.items()
        ]
        lines += [""]
    code = report.get("section_code") or {}
    if code:
        lines += ["## Code of each section", ""]
        if report.get("code_warning"):
            lines += [f"WARNING: {report['code_warning']}.", ""]
        lines += _table(
            ("section", "git SHA", "dirty"),
            [(n, _f(c["git_sha"])[:10], c["git_dirty"]) for n, c in code.items()],
        )
    for name in SECTIONS:
        title, render = MD_SECTIONS[name]
        sec = report["sections"].get(name)
        lines += [f"## {title}", ""]
        if sec is None:
            lines += ["Stale: see above." if name in stale else "Not run.", ""]
            continue
        lines += [f"Pass: {_f(sec.get('pass'))}. Wall time {_f(sec.get('wall_s'), 1)} s.", ""]
        if "error" in sec:
            lines += [f"ERROR: `{sec['error']}`", ""]
            continue
        lines += render(sec)
    p = report["proposal"]
    lines += [
        "## Proposal (awaiting Ciro's approval)",
        "",
        f"Batching mode: **{p['batching']}**, B = {_f(p['batch'])}, by the design's decision "
        "rule (padded only if the fp32 artificial-padding logit check passes AND padded identity "
        ">= the unpadded control's in both modes; otherwise length-bucketed).",
        "",
    ]
    lines += [f"- {r}" for r in p["reasons"]] or ["- every condition for padding holds"]
    lines += ["", "This is a proposal; the specs change only after a human approves it.", ""]
    return "\n".join(lines)


__all__ = [
    "PAD_LOGIT_TOL_FP32",
    "SECTIONS",
    "SmokeConfig",
    "bench_scorer",
    "build_reports",
    "decide",
    "run_smoke",
    "stub_config",
]
