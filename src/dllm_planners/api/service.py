"""Read service of the trace API: runs, groups, manifests, sample bundles and comparisons.

Reads runs/ only. Loads a tokenizer only for a trace that lacks the presentation fields, and
then only the tokenizer, never weights (api/tokenizers.py)."""

import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from dllm_planners.api.errors import (
    ApiError,
    Conflict,
    InvalidRequest,
    NotFound,
    TokenizerUnavailable,
    UnknownModel,
)
from dllm_planners.api.models import (
    CompareResponse,
    CompareRow,
    GroupSummary,
    PromptView,
    RunSummary,
    SampleBundle,
)
from dllm_planners.api.paths import RUN_ID_PATTERN, is_inside, run_dir_of, sample_dir_of
from dllm_planners.api.summary import derive_summary
from dllm_planners.api.tokenizers import TokenizerCache
from dllm_planners.ids import SAMPLE_ID_PATTERN
from dllm_planners.models.registry import get_entry
from dllm_planners.trace import io as trace_io
from dllm_planners.trace.pieces import fill_missing, is_complete, prompt_sha256
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow, Totals

logger = logging.getLogger(__name__)

PREVIEW_CHARS = 100
# A user message of a ChatML prompt (the template of the Qwen family, so of Fast-dLLM v2).
CHATML_USER = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.DOTALL)
MIN_COMPARE_RUNS = 2
MAX_COMPARE_RUNS = 4
CONFIG_FIELDS = (
    "model.key",
    "model.revision",
    "dtype.effective",
    "planner.name",
    "planner.count",
    "planner.grouping",
    "regime",
    "sampling",
    "model.adapter",
)


def group_key(model_key: str, revision: str, sha: str) -> str:
    return f"{model_key}@{revision}#{sha}"


def load_manifest(run_dir: Path) -> Manifest:
    return Manifest.model_validate(trace_io.read_manifest(run_dir))


def sample_ids(run_dir: Path) -> list[str]:
    samples = run_dir / "samples"
    if not samples.is_dir():
        return []
    return sorted(
        path.name
        for path in samples.iterdir()
        # The id check also skips a writer's in-flight `<sid>.tmp` directory.
        if SAMPLE_ID_PATTERN.fullmatch(path.name)
        and path.is_dir()
        and is_inside(run_dir, path)
        and (path / "result.json").is_file()
    )


def first_sample_id(run_dir: Path) -> str:
    ids = sample_ids(run_dir)
    if not ids:
        raise NotFound(f"run {run_dir.name!r} has no samples")
    return ids[0]


def _shorten(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= PREVIEW_CHARS else flat[:PREVIEW_CHARS] + "…"


def _preview(prompt_text: str) -> str:
    """The prompt's readable name. For a ChatML prompt it is the first user message, as in the
    chat titles (chat_store.title_for), plus which reply the run is when it is not the first; any
    other prompt is shown from its start."""
    messages = CHATML_USER.findall(prompt_text)
    if not messages:
        return _shorten(prompt_text)
    reply = f" · respuesta {len(messages)}" if len(messages) > 1 else ""
    return _shorten(messages[0]) + reply


def _prompt_sha(raw: Mapping[str, Any]) -> str:
    """The sample's prompt sha256: stored in result.json, else computed from its prompt ids."""
    return raw.get("prompt_sha256") or prompt_sha256(raw["prompt_ids"])


def read_run_summary(run_dir: Path) -> RunSummary:
    """Listing fields of one run. Reads the manifest and the first sample's result.json; no
    tokenizer. Raises ApiError, OSError, KeyError or ValueError for an unreadable run."""
    manifest = load_manifest(run_dir)
    sample_id = first_sample_id(run_dir)
    raw = trace_io.read_result(sample_dir_of(run_dir, sample_id))
    sha = _prompt_sha(raw)
    return RunSummary(
        run_id=run_dir.name,
        created_at=manifest.created_at,
        model_key=manifest.model.key,
        revision=manifest.model.revision,
        planner_name=manifest.planner.name,
        planner_params=manifest.planner.count.params,
        regime=manifest.regime,
        prompt_preview=_preview(raw["prompt_text"]),
        group_key=group_key(manifest.model.key, manifest.model.revision, sha),
        sample_ids=sample_ids(run_dir),
        totals=Totals.model_validate(raw["totals"]),
        paradigm=manifest.model.paradigm,
        git_dirty=manifest.git.dirty,
    )


def list_runs(runs_dir: Path) -> list[RunSummary]:
    """Every readable run under runs_dir. An unreadable run is logged and skipped, not fatal."""
    if not runs_dir.is_dir():
        return []
    found: list[RunSummary] = []
    for path in sorted(runs_dir.iterdir()):
        if not path.is_dir() or not RUN_ID_PATTERN.fullmatch(path.name):
            continue
        if not is_inside(runs_dir, path):  # a link pointing outside runs/
            continue
        if not (path / "manifest.json").is_file():
            continue
        try:
            found.append(read_run_summary(path))
        except (ApiError, OSError, KeyError, ValueError) as err:
            logger.warning("skipping run %s: %s", path.name, err)
    return found


def list_groups(runs: Sequence[RunSummary]) -> list[GroupSummary]:
    """Runs by group key. Runs newest first inside a group; groups newest first."""
    members: dict[str, list[RunSummary]] = {}
    for run in runs:
        members.setdefault(run.group_key, []).append(run)
    groups: list[GroupSummary] = []
    for key, in_group in members.items():
        newest_first = sorted(in_group, key=lambda run: run.created_at, reverse=True)
        head = newest_first[0]
        groups.append(
            GroupSummary(
                group_key=key,
                model_key=head.model_key,
                revision=head.revision,
                prompt_sha256=key.rsplit("#", 1)[1],
                prompt_preview=head.prompt_preview,
                runs=newest_first,
            )
        )
    return sorted(groups, key=lambda group: group.runs[0].created_at, reverse=True)


def _tokenizer_for(manifest: Manifest, tokenizers: TokenizerCache) -> Any:
    try:
        entry = get_entry(manifest.model.key)
    except KeyError as err:
        raise UnknownModel(
            f"trace of model {manifest.model.key!r} lacks presentation fields and the model "
            "is not in configs/models.yaml"
        ) from err
    # The manifest says which tokenizer wrote the trace; the registry only says whether its
    # remote code is trusted. That trust was granted to the registry's hf_id, not to whatever
    # id a trace file names, so a different id never gets to run remote code.
    trust_remote_code = bool(entry["trust_remote_code"])
    if trust_remote_code and manifest.model.hf_id != entry["hf_id"]:
        raise TokenizerUnavailable(
            f"refusing to run remote code for tokenizer {manifest.model.hf_id!r}: the trace "
            f"names an id other than the registry's {entry['hf_id']!r} for model "
            f"{manifest.model.key!r}"
        )
    return tokenizers.get(manifest.model.hf_id, manifest.model.revision, trust_remote_code)


def load_sample(
    run_dir: Path, sample_id: str, manifest: Manifest, tokenizers: TokenizerCache
) -> SampleBundle:
    sample_dir = sample_dir_of(run_dir, sample_id)
    rows = trace_io.read_steps(sample_dir)
    raw = trace_io.read_result(sample_dir)
    if not is_complete(raw):
        tokenizer = _tokenizer_for(manifest, tokenizers)
        raw = fill_missing(raw, rows, tokenizer, frozenset(manifest.model.stop_ids))
    result = SampleResult.model_validate(raw)
    prompt = PromptView(
        ids=result.prompt_ids,
        pieces=result.prompt_pieces,
        display=[result.id_display[str(i)] for i in result.prompt_ids],
        is_special=result.prompt_is_special,
        rendered=result.prompt_rendered,
    )
    return SampleBundle(
        manifest=manifest,
        result=result,
        steps=[StepRow.model_validate(row) for row in rows],
        prompt=prompt,
        summary=derive_summary(raw["tokens"], rows, manifest.model.stop_ids),
        sample_ids=sample_ids(run_dir),
    )


def _dotted(data: Mapping[str, Any], path: str) -> Any:
    value: Any = data
    for part in path.split("."):
        value = value[part]
    return value


def _differs(manifests: Sequence[Mapping[str, Any]], field: str) -> bool:
    return len({json.dumps(_dotted(m, field), sort_keys=True) for m in manifests}) > 1


class _Compared(NamedTuple):
    run_dir: Path
    manifest: Manifest
    sample_id: str
    sample_dir: Path
    raw: dict[str, Any]
    sha: str


def compare(
    runs_dir: Path, run_ids: Sequence[str], sample_id: str | None = None
) -> CompareResponse:
    """Totals and derived summary of one sample of each run, plus the config fields that differ.

    The compared sample is `sample_id` in every run, else each run's own first sample. The runs
    must share the base weights (`model.hf_id` and `model.revision`, so a base model, its LoRA
    adapters and its AR mode compare) and the compared sample's prompt. InvalidRequest for a
    malformed sample id, NotFound when a run lacks the sample, Conflict for different base
    weights or prompts."""
    ids = list(run_ids)
    if not MIN_COMPARE_RUNS <= len(ids) <= MAX_COMPARE_RUNS:
        raise InvalidRequest(
            f"compare takes {MIN_COMPARE_RUNS} to {MAX_COMPARE_RUNS} run ids, got {len(ids)}"
        )
    if len(set(ids)) != len(ids):
        raise InvalidRequest("run ids must be distinct")
    if sample_id is not None and not SAMPLE_ID_PATTERN.fullmatch(sample_id):
        raise InvalidRequest(f"invalid sample id {sample_id!r}")
    loaded: list[_Compared] = []
    for run_id in ids:
        run_dir = run_dir_of(runs_dir, run_id)
        manifest = load_manifest(run_dir)
        sid = sample_id if sample_id is not None else first_sample_id(run_dir)
        sample_dir = sample_dir_of(run_dir, sid)
        raw = trace_io.read_result(sample_dir)
        loaded.append(_Compared(run_dir, manifest, sid, sample_dir, raw, _prompt_sha(raw)))
    if len({f"{c.manifest.model.hf_id}@{c.manifest.model.revision}" for c in loaded}) > 1:
        raise Conflict("the runs use different base weights; compare runs of one base model")
    if len({c.sha for c in loaded}) > 1:
        raise Conflict("the compared samples have different prompts; compare one prompt")
    rows = [
        CompareRow(
            run_id=c.run_dir.name,
            sample_id=c.sample_id,
            model_key=c.manifest.model.key,
            group_key=group_key(c.manifest.model.key, c.manifest.model.revision, c.sha),
            planner_name=c.manifest.planner.name,
            planner_params=c.manifest.planner.count.params,
            regime=c.manifest.regime,
            totals=Totals.model_validate(c.raw["totals"]),
            summary=derive_summary(
                c.raw["tokens"], trace_io.read_steps(c.sample_dir), c.manifest.model.stop_ids
            ),
        )
        for c in loaded
    ]
    manifests = [c.manifest.model_dump(mode="json") for c in loaded]
    return CompareResponse(
        prompt_preview=_preview(loaded[0].raw["prompt_text"]),
        runs=rows,
        differing=[field for field in CONFIG_FIELDS if _differs(manifests, field)],
    )
