# Trace Viewer Stage 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build stage 1 of the trace viewer: a read-only local API over `runs/` and a Next.js app that shows one run token by token (prompt, canvas at each forward, timeline, decision panel) and compares runs of the same prompt. No GPU, no model load.

**Architecture:** `src/dllm_planners/trace/schema.py` (pydantic, strict, new fields optional and append-only) is the single source of the shapes. FastAPI's OpenAPI goes to `web/openapi.json`, then `openapi-typescript` writes `web/src/lib/api/schema.d.ts`. The trace writer and the API fill the same presentation fields (`trace/pieces.py`), so a trace written before those fields existed is refilled with a tokenizer only. The browser reconstructs the canvas from `steps` (`web/src/lib/trace/`). Server Components fetch from the API and pass data to Client Components as props; Next rewrites `/api/*` for browser requests.

**Tech Stack:** Python 3.11+ with FastAPI, uvicorn, pydantic v2 (through FastAPI), transformers (tokenizer only), pytest, ruff. Web: Node 24 with `node --test` and native TypeScript type stripping, Next.js 16.4.2, React 19.3.0, TypeScript 5, Tailwind 4 (base only), Geist and Geist Mono, `@base-ui/react` Slider, `motion`, `openapi-typescript` 7.13.

---

## Executor invariants (read before Task 1)

1. Work on branch `cv/feat-trace-viewer` (already checked out). Do not switch, create, rebase or push branches. One commit per task. Stage explicit paths only (`git add <paths>`); never `git add -A` or `git add .`. Conventional Commits. No `Co-Authored-By`, no "Generated with" lines.
2. Never load model weights and never run a model (CPU or GPU). Never run `pytest -m gpu`: it is human-only. Tokenizer loads happen only through the injected fake loader in tests. The one real-tokenizer test skips when the tokenizer is not in the HF cache (existing pattern, see `tests/README.md`).
3. Never read anything under a folder named `research-proyect`. Start Bash commands with `cd` to `C:\dev\dllm-planners` (or `/c/dev/dllm-planners` in Git Bash).
4. Dependencies. Approved: `fastapi`, `uvicorn` (python group `api`), `openapi-typescript`, `motion`, `@base-ui/react` (the last three already in `web/package.json`). Not approved: `httpx` (needed by FastAPI's `TestClient`; gate G1 in Task 2), `vitest` (not used). Ask before adding anything else.
5. Python gate per task: `uv run ruff format <changed paths>`, then `uv run ruff check --fix .` (import order), then `uv run ruff check .`, then the task's pytest command. Tasks that change shared code end with full `uv run pytest`. Web gate per task: `pnpm --dir web test`, then `pnpm --dir web lint` (and `pnpm --dir web check:types` from Task 11 on). `pnpm --dir web build` runs where a task says so; it needs network for Google fonts.
6. Line endings. The repo stores LF (`.gitattributes`: `* text=auto eol=lf`); the working tree may show CRLF (`core.autocrlf=true`). Write LF. Generated-text comparisons normalize CRLF (done in `web/scripts/check-types.mjs`).
7. Claims discipline (AGENTS.md, ADR-0007). Docstrings and comments label claims `[measured]` (with n), `[sourced]` (file and line) or `[hypothesis]`. Do not write numbers that were not measured.
8. This plan changes a shared contract (trace schema, API). AGENTS.md requires one human review. Stop after Task 19 and report. Do not push or open the PR; Ciro does that.
9. Stop and report, without improvising, when an expected output does not match. Do not weaken a test to make it pass.

## Decisions fixed by this plan

- **Web tests:** `node --test "src/**/*.test.ts"` runs the `.ts` files with native type stripping. Verified with a spike on Node 24.13.1: `node --test "**/*.test.ts"` ran 4 of 4 tests; `node --test <directory>` failed, so the glob form is mandatory [measured, n = 1 spike]. Requirement: Node ≥ 22.18 (native type stripping on by default). Consequences: local imports between pure modules use `.ts` extensions; `tsconfig` gets `allowImportingTsExtensions: true` (valid with `noEmit`); no `enum`, no parameter properties, no `namespace`. Alias `@/` is used only in `.tsx` files, never in pure modules. **Vitest is not used.** It would need Ciro's approval, and it is not needed.
- **Lint:** eslint-config-next 16 rejects `setState` called in an effect body and ref reads during render; it accepts the "adjust state during render" pattern and `setState` inside timer callbacks [measured: spike, n = 2 snippets]. Consequence: no data fetching in Client Components; data flows as props from Server Components.
- **Client fetching:** Server Components call `apiForServer()` (absolute URL from `DLLM_API_URL`, default `http://127.0.0.1:8000`, with `cache: "no-store"`). Relative `/api/...` URLs are for browser code through the rewrite (`apiForBrowser()`); stage 1 does not use them, but the rewrite is configured. Relative URLs never run in Server Components.
- **OpenAPI and types:** the spike generated `number[]` and `number | null` from pydantic `list[int]` (min and max length 2) and optional fields [measured]. The programmatic `openapiTS(object)` plus `astToString` plus `COMMENT_HEADER` equals the CLI output byte for byte [measured]. `openapiTS` needs an object, not a file path.
- **Models location:** trace shapes in `src/dllm_planners/trace/schema.py`; API response models in `src/dllm_planners/api/models.py`. Both are pydantic, both appear in the OpenAPI document. The design note put both in `trace/schema.py`; this split keeps the trace module free of API code.
- **Strictness:** all models use `extra="forbid"`. Nullability mirrors the writer. Measured on the 5 real runs under `runs/` (n = 5 runs, 410 decode + 2 commit + 1 prefill steps, 207 output tokens): step `block` and `group` are null only for the prefill step, `units` is null for 3 forced steps, `win` is never null, and manifest `hardware.*`, `dataset.split`, `oracle.against`, `regime.steps` (Fast-dLLM) and `sampling.top_p` are null in some runs.
- **`prompt_is_special`:** means "the prompt id is an added token, special or not". `<think>` (151667) and `</think>` (151668) are added but not special; `<|im_start|>` is both [measured: Qwen3-0.6B-diffusion tokenizer loaded from the local HF cache, n = 1 tokenizer]. So the code reads `added_tokens_decoder`, not `all_special_ids`.
- **Display text:** `result.json` gets `id_display` (`decode([id])` per id) next to `id_pieces` (raw piece per id). The canvas shows text sliced from `output_text` by `char_span`. Candidates and prompt pills show `id_display`. The raw piece appears only in a tooltip. The UI never shows `Ġ`-style pieces as text.
- **Stop ids:** both adapters use `stop_ids=(stop_id,)`, with `stop_id = 151645` [sourced: `src/dllm_planners/models/qwen3_mdlm.py` L80, `src/dllm_planners/models/fast_dllm_v2.py` L55]. Content tokens are output tokens whose id is not in `manifest.model.stop_ids`. In the 5 measured runs no output token was `<|endoftext|>` (151643) [measured: n = 5 runs, 207 output tokens]; the rule does not special-case it. Open question for Ciro, recorded in Task 19.
- **Derived metrics populations** (stated again in field descriptions and tests):
  - `forced_reveals`: every forward of the decode, including positions past the first stop; counts reasons with the prefix `forced:` (`is_forced`), not planner reasons such as `forced_min`.
  - `mean_chosen_conf` and `content_tokens`: output tokens (`result.tokens`) minus stop ids; the tail past the first stop is not included.
- **Bundle shape:** `SampleBundle = {manifest, result, steps, prompt, summary}`. `id_pieces` and `id_display` live only inside `result` (one copy), not at the top level as the design note drew it. `prompt` is a view built from `result`.
- **Group key:** `"{model_key}@{revision}#{prompt_sha256}"`. `prompt_sha256` = sha256 of the compact JSON of `prompt_ids`. Old traces get it computed from `prompt_ids`; new ones store it.
- **Compare:** 2 to 4 distinct runs, all in one group (409 otherwise). Rows are aligned by forward index; a shorter run is clamped to its last forward.
- **Not built in stage 1:** `canvas_ids` (gap 7, derivable from steps; the client reconstructs it), the broken-word metric (open in H-001), SSE, any model loading, `request_id`.

## Spike results (planning session, 2026-10-21)

- FastAPI OpenAPI plus openapi-typescript 7.13 on the spike models: generation OK; `win` became `number[]`, `group` became `number | null` [measured, n = 1 spike].
- `node --test` with `.ts` files: 4 of 4 pass with type stripping; directory argument fails [measured].
- Lint on two snippets: setState-in-effect and ref-in-render rejected; the accepted patterns are listed above [measured].
- Tokenizer: `<think>` is not in `all_special_ids` [measured, n = 1 tokenizer].

## File structure

Create (Python): `src/dllm_planners/trace/schema.py`, `src/dllm_planners/trace/pieces.py`, `src/dllm_planners/api/__init__.py`, `api/app.py`, `api/models.py`, `api/errors.py`, `api/paths.py`, `api/summary.py`, `api/tokenizers.py`, `api/service.py`, `api/routes.py`, `api/openapi.py`, `scripts/export_openapi.py`, `scripts/serve.py`, `tests/support/traces.py`, `tests/unit/test_trace_schema.py`, `tests/unit/test_pieces.py`, `tests/unit/test_run_prompt_manifest.py`, `tests/unit/test_api_app.py`, `tests/unit/test_api_paths.py`, `tests/unit/test_api_summary.py`, `tests/unit/test_api_tokenizers.py`, `tests/unit/test_serve_script.py`, `tests/integration/test_trace_schema_drift.py`, `tests/integration/test_trace_fields.py`, `tests/integration/test_api_openapi_drift.py`, `tests/integration/test_api_service.py`, `tests/integration/test_api_routes.py`.

Modify (Python): `pyproject.toml`, `uv.lock`, `src/dllm_planners/tokenization/words.py`, `src/dllm_planners/models/fake.py`, `src/dllm_planners/trace/sample.py`, `src/dllm_planners/trace/manifest.py`, `scripts/run.py`.

Create (web): `web/scripts/check-types.mjs`, `web/openapi.json` (generated), `web/src/lib/api/schema.d.ts` (generated), `web/src/lib/api/client.ts`, `web/src/lib/api/client.test.ts`, `web/src/lib/format.ts`, `web/src/lib/format.test.ts`, `web/src/lib/trace/canvas.ts`, `canvas.test.ts`, `web/src/lib/trace/segments.ts`, `segments.test.ts`, `web/src/lib/trace/decision.ts`, `decision.test.ts`, `web/src/lib/trace/planner.ts`, `planner.test.ts`, `web/src/lib/compare/metrics.ts`, `metrics.test.ts`, `web/src/lib/theme/contrast.test.ts`, `web/src/app/runs/[runId]/[sampleId]/page.tsx`, `web/src/app/compare/page.tsx`, `web/src/components/shell/Sidebar.tsx`, `Notice.tsx`, `LoadFailure.tsx`, `web/src/components/runs/GroupList.tsx`, `web/src/components/viewer/RunViewer.tsx`, `PromptStrip.tsx`, `TokenCanvas.tsx`, `Timeline.tsx`, `DecisionPanel.tsx`, `usePlayback.ts`, `useTimelineKeys.ts`, `web/src/components/compare/CompareView.tsx`, `TelemetryTable.tsx`.

Modify (web): `web/next.config.ts`, `web/tsconfig.json`, `web/package.json`, `web/src/app/layout.tsx`, `web/src/app/globals.css`, `web/src/app/page.tsx`.

Modify (docs, Task 18): `ARCHITECTURE.md`, `web/AGENTS.md`, `AGENTS.md`, `README.md`, `README.en.md`, `scripts/README.md`.

---

### Task 1: Add the visual direction contract to the layout

**Files:**
- Modify: `web/src/app/layout.tsx`

The contract is a JSX comment. HTML comments (`<!-- -->`) are a syntax error in TSX, so the form is `{/* ... */}` as the first child of `<body>`. It does not reach the rendered HTML. Report this in the final message.

- [ ] **Step 1: Check the current body line**

Run: `grep -n "<body" web/src/app/layout.tsx`
Expected: `      <body className="min-h-full flex flex-col">{children}</body>`

- [ ] **Step 2: Replace that line with the contract as first child**

In `web/src/app/layout.tsx`, replace the single line `      <body className="min-h-full flex flex-col">{children}</body>` with:

```tsx
      <body className="min-h-full flex flex-col">
        {/*
        THESIS: The trace viewer shows the decision behind every forward pass of a dLLM, not only the final text. The canvas of revealed tokens is the hero; numbers never hide behind expression.

        OWN-WORLD: A dark aubergine ground with a soft violet nebula. Frosted panels with hairline borders, pill controls and one glowing orb as the focal object. Neutrals carry the violet hue at different lightness (OKLCH). Violet is the only saturated primary action.

        STORY: Open a run, read the prompt in mono with special tokens as pills, then scrub the timeline. Each revealed token defrosts from blur to sharp with a brief violet glow. Pieces revealed together inside one word share an underline. The decision panel shows what the planner saw.

        FIRST VIEWPORT: A sidebar with run groups on the ground. A large floating canvas with the answer at the chosen forward. A glass timeline with one tick per forward below it. Three cards with candidates, top-5 and the reason tags.

        FORM: brief-pinned by Ciro's reference, no roll. Glass for the canvas and the timeline only; cells and cards use translucent fills. Motion moves opacity and transform only; reduced motion keeps opacity.

        FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, and DESIGN.md
        */}
        {children}
      </body>
```

- [ ] **Step 3: Check the word count of each block (≤ 150)**

Run:
```bash
cd /c/dev/dllm-planners && node -e "const s=require('fs').readFileSync('web/src/app/layout.tsx','utf8');const m=s.match(/\{\/\*([\s\S]*?)\*\/\}/);if(!m)throw new Error('no contract');for(const b of m[1].trim().split(/\n\s*\n/)){console.log(b.trim().split(':')[0], b.trim().split(/\s+/).length)}"
```
Expected: six lines (THESIS, OWN-WORLD, STORY, FIRST VIEWPORT, FORM, FINISH), each count ≤ 150. Also `grep -c "\*/" web/src/app/layout.tsx` must print `1`.

- [ ] **Step 4: Lint and build**

Run: `pnpm --dir web lint` → expected: no errors.
Run: `pnpm --dir web build` → expected: build succeeds (needs network for Geist).

- [ ] **Step 5: Commit**

```bash
cd /c/dev/dllm-planners && git add web/src/app/layout.tsx && git commit -m "docs(web): add visual direction contract to the layout"
```

---

### Task 2: Add the `api` dependency group (gate G1: httpx)

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock` (generated)

- [ ] **Step 1: Check that FastAPI is absent**

Run: `cd /c/dev/dllm-planners && uv run python -c "import fastapi"`
Expected: `ModuleNotFoundError: No module named 'fastapi'`.

- [ ] **Step 2: Add the group and the default-groups setting**

In `pyproject.toml`, replace this block:

```toml
[dependency-groups]
dev = [
    "pytest",
    "ruff",
    "pre-commit",
    "numpy>=2.4.6",
]
```

with:

```toml
[dependency-groups]
dev = [
    "pytest",
    "ruff",
    "pre-commit",
    "numpy>=2.4.6",
]
api = [
    "fastapi",
    "uvicorn",
]

[tool.uv]
# `uv run` and `uv sync` install the api group: the trace API is part of the repo (ADR-0012).
default-groups = ["dev", "api"]
```

- [ ] **Step 3: Lock and sync**

Run: `uv lock` then `uv sync`.
Run: `uv run python -c "import fastapi, uvicorn, pydantic; print(fastapi.__version__, uvicorn.__version__, pydantic.VERSION)"`
Expected: three version numbers, no error.

- [ ] **Step 4: Baseline tests unchanged**

Run: `uv run pytest -q`
Expected: the same pass, skip and deselect counts as before this task (record the summary line before Step 2 if unsure).

- [ ] **Step 5: Gate G1 (ask Ciro, do not install yet)**

Ask Ciro: "May I add `httpx` to the `dev` group? FastAPI's TestClient needs it for the route tests in Task 8. It was not in the approved list." Do not run `uv add httpx` until he answers. If he says no, Task 8's route test file (`tests/integration/test_api_routes.py`) is replaced by tests of `build_router` handlers called directly, and the report says so. If he approves, run `uv add --group dev httpx` and expect `httpx` in `[dependency-groups] dev`.

- [ ] **Step 6: Commit (pyproject and lock only)**

```bash
cd /c/dev/dllm-planners && git add pyproject.toml uv.lock && git commit -m "build: add api dependency group (fastapi, uvicorn)"
```

---

### Task 3: Pydantic trace models and writer drift test

**Files:**
- Create: `src/dllm_planners/trace/schema.py`
- Create: `tests/support/traces.py`
- Create: `tests/unit/test_trace_schema.py`
- Create: `tests/integration/test_trace_schema_drift.py`

- [ ] **Step 1: Write the shared helper (tests/support/traces.py)**

Create `tests/support/traces.py`:

```python
"""Shared test helper: a complete run directory written by the real writer with the fake adapter."""

from __future__ import annotations

from pathlib import Path

from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.runner import run_and_write
from dllm_planners.trace.manifest import build_manifest
from tests.support.helpers import make_prompt

STOP_ID = 30
FAKE_ENTRY = {
    "hf_id": "fake/fake-model",
    "revision": "0" * 40,
    "paradigm": "full-diffusion",
    "trust_remote_code": False,
}
DTYPE = {"requested": "fp16", "effective": "float16", "softmax_dtype": "native", "attn_impl": "sdpa"}


def make_fake_run(
    runs_root: Path,
    run_id: str,
    *,
    prompt_len: int = 40,
    k: int = 2,
    max_new_tokens: int = 64,
    model_key: str = "qwen3-0.6b-mdlm",
    stop: bool = True,
    tokenizer: FakeTokenizer | None = None,
) -> Path:
    """Decode with the fake adapter and write the run. A stop token is forced at prompt_len + 10
    when `stop` is true. Returns the run directory. No model, no network."""
    fake = FakeAdapter(
        blocks=True,
        stop_ids=(STOP_ID,) if stop else (),
        overrides={prompt_len + 10: STOP_ID} if stop else None,
    )
    tok = tokenizer or FakeTokenizer()
    planner = build_planner("top-k", k=k)
    prompt = make_prompt(prompt_len)
    manifest = build_manifest(
        run_id=run_id,
        model_key=model_key,
        model_entry=FAKE_ENTRY,
        spec=fake.spec,
        vocab_size=fake.vocab,
        mask_token=tok.convert_ids_to_tokens([fake.spec.mask_id])[0],
        dtype=DTYPE,
        regime={"block_size": 32, "max_new_tokens": max_new_tokens},
        planner=planner.describe(),
        sampling={"temperature": 0, "top_p": None, "seed": 0},
        dataset={"name": "test", "split": None, "n": 1, "prompt_ids": [prompt.tolist()]},
    )
    run_dir, _ = run_and_write(
        adapter=fake,
        tokenizer=tok,
        planner=planner,
        windows=AbsoluteAlignedBlocks(),
        stop=StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id),
        prompt_ids=prompt,
        prompt_text="prompt",
        max_new_tokens=max_new_tokens,
        manifest=manifest,
        runs_root=runs_root,
    )
    return run_dir
```

- [ ] **Step 2: Write the failing unit tests**

Create `tests/unit/test_trace_schema.py`:

```python
import pytest
from pydantic import ValidationError

from dllm_planners.trace.schema import StepRow, TokenRow


def step_row(**overrides):
    row = {
        "schema_version": "trace/0",
        "fwd": 0,
        "role": "prefill",
        "block": None,
        "win": None,
        "n_masked_total": 3,
        "n_masked_win": 0,
        "cand": [],
        "conf": [],
        "entropy": [],
        "top_ids": [],
        "top_p": [],
        "chosen": [5],
        "tok": [7],
        "why": ["forced:prefill_argmax"],
        "chosen_conf": [0.9],
        "chosen_rank": [0],
        "group": None,
        "units": None,
        "cost": {"nfe_total": 1},
    }
    return {**row, **overrides}


def token_row(**overrides):
    row = {
        "pos": 4,
        "id": 7,
        "piece": "s0",
        "reveal_fwd": 0,
        "reveal_group": None,
        "reveal_unit": 0,
        "conf": 0.5,
        "rank": 0,
        "forced": True,
        "word_id_true": None,
        "is_word_start_true": False,
    }
    return {**row, **overrides}


def test_a_prefill_step_with_null_block_group_and_units_is_valid():
    StepRow.model_validate(step_row())


def test_a_window_must_be_a_pair():
    with pytest.raises(ValidationError):
        StepRow.model_validate(step_row(win=[1, 2, 3]))


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        StepRow.model_validate(step_row(surprise=1))


def test_char_span_is_optional_and_must_be_a_pair():
    assert TokenRow.model_validate(token_row()).char_span is None
    assert TokenRow.model_validate(token_row(char_span=[0, 2])).char_span == [0, 2]
    with pytest.raises(ValidationError):
        TokenRow.model_validate(token_row(char_span=[0, 2, 4]))
```

Create `tests/integration/test_trace_schema_drift.py`:

```python
from dllm_planners.trace.io import read_manifest, read_result, read_steps
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow
from tests.support.traces import make_fake_run


def test_a_written_run_validates_against_the_models(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000000-fake-top-k-2")
    sample_dir = run_dir / "samples" / "s0"
    manifest = Manifest.model_validate(read_manifest(run_dir))
    rows = read_steps(sample_dir)
    for row in rows:
        StepRow.model_validate(row)
    result = SampleResult.model_validate(read_result(sample_dir))
    assert manifest.run_id == run_dir.name
    assert result.sample_id == "s0"
    assert len(rows) > 0
    assert len(result.tokens) == len(result.output_ids)
```

- [ ] **Step 3: Run and expect FAIL**

Run: `uv run pytest tests/unit/test_trace_schema.py tests/integration/test_trace_schema_drift.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'dllm_planners.trace.schema'`.

- [ ] **Step 4: Write the models**

Create `src/dllm_planners/trace/schema.py`:

```python
"""Pydantic models of trace v0: the single source of the trace shape (ADR-0012).

Strict (`extra="forbid"`): a key the writer adds without a model change fails the drift tests.
Nullability follows what the writer emits [measured: keys and nulls read from the 5 runs under
runs/, 2026-10-21]. Fields added after trace/0 was first written are optional and append-only;
`trace/pieces.py` computes them.
"""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

# Fixed-length pairs (`win`, `char_span`) are lists of two ints: OpenAPI has no fixed-length
# tuples [sourced: Pydantic JSON Schema docs, cited in the design note].
Pair = Annotated[list[int], Field(min_length=2, max_length=2)]


class TraceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelInfo(TraceModel):
    key: str
    hf_id: str
    revision: str
    paradigm: str
    mask_id: int
    mask_token: str
    stop_ids: list[int]
    vocab_size: int


class GitInfo(TraceModel):
    sha: str | None
    dirty: bool | None
    branch: str | None


class HardwareInfo(TraceModel):
    gpu: str | None
    vram_gib: float | None
    compute_capability: str | None
    driver: str | None
    gpu_exclusive: bool | None


class VersionInfo(TraceModel):
    python: str
    torch: str
    transformers: str
    cuda: str | None
    harness: str | None


class DtypeInfo(TraceModel):
    requested: str
    effective: str
    softmax_dtype: str
    attn_impl: str | None


class CountRule(TraceModel):
    rule: str
    params: dict[str, Any]


class GroupingRule(TraceModel):
    rule: str
    params: dict[str, Any]


class PlannerInfo(TraceModel):
    name: str
    count: CountRule
    grouping: GroupingRule


class SamplingInfo(TraceModel):
    temperature: float
    top_p: float | None
    seed: int


class DatasetInfo(TraceModel):
    name: str
    split: str | None
    n: int
    prompt_ids: list[list[int]]


class PromptInfo(TraceModel):
    chat: bool
    chat_template_kwargs: dict[str, Any]
    system: str | None


class OracleInfo(TraceModel):
    checked: bool
    against: str | None


class Manifest(TraceModel):
    schema_version: str
    run_id: str
    created_at: str
    git: GitInfo
    model: ModelInfo
    dtype: DtypeInfo
    regime: dict[str, Any]
    planner: PlannerInfo
    sampling: SamplingInfo
    trace_level: int
    topk: int
    hardware: HardwareInfo
    versions: VersionInfo
    dataset: DatasetInfo
    oracle: OracleInfo
    prompt: PromptInfo | None = Field(
        default=None,
        description="How the prompt was built: chat template on or off, and its kwargs (optional; absent in older runs).",
    )


class StepRow(TraceModel):
    schema_version: str
    fwd: int
    role: str = Field(description="prefill, decode or commit")
    block: int | None = Field(description="Absolute start position of the block, not an index")
    win: Pair | None
    n_masked_total: int
    n_masked_win: int
    cand: list[int]
    conf: list[float]
    entropy: list[float]
    top_ids: list[list[int]]
    top_p: list[list[float]]
    chosen: list[int]
    tok: list[int]
    why: list[str]
    chosen_conf: list[float]
    chosen_rank: list[int]
    group: int | None
    units: list[list[int]] | None
    cost: dict[str, float | int]


class TokenRow(TraceModel):
    pos: int
    id: int
    piece: str
    reveal_fwd: int
    reveal_group: int | None
    reveal_unit: int
    conf: float
    rank: int
    forced: bool
    word_id_true: int | None
    is_word_start_true: bool
    char_span: Pair | None = Field(
        default=None,
        description="[start, end) of this token's text inside output_text (optional).",
    )


class Totals(TraceModel):
    n_generated: int
    nfe_decode: int
    nfe_total: int
    nfe_by_role: dict[str, int]
    nfe_per_token: float
    tokens_processed_per_token: float
    t_forward_s: float
    wall_s: float
    words_out: int | None = Field(default=None, description="Words of output_text (optional).")


class SampleResult(TraceModel):
    schema_version: str
    sample_id: str
    prompt_ids: list[int]
    prompt_text: str
    output_ids: list[int]
    output_text: str
    stopped_by: str
    tokens: list[TokenRow]
    totals: Totals
    prompt_rendered: str | None = Field(
        default=None, description="prompt_ids decoded with special tokens kept (optional)."
    )
    prompt_pieces: list[str] | None = Field(
        default=None, description="Raw piece of each prompt id (optional)."
    )
    prompt_is_special: list[bool] | None = Field(
        default=None,
        description="True when the prompt id is an added token, special or not (for example <think>) (optional).",
    )
    prompt_sha256: str | None = Field(
        default=None,
        description="sha256 of the compact JSON of prompt_ids; the prompt part of the group key (optional).",
    )
    id_pieces: dict[str, str] | None = Field(
        default=None, description="Raw piece of every id in the sample, keyed by str(id) (optional)."
    )
    id_display: dict[str, str] | None = Field(
        default=None,
        description="decode([id]) for every id in the sample, keyed by str(id): the text to show (optional).",
    )
```

- [ ] **Step 5: Run and expect PASS**

Run: `uv run pytest tests/unit/test_trace_schema.py tests/integration/test_trace_schema_drift.py -v`
Expected: 5 passed.

- [ ] **Step 6: Lint and full suite**

Run: `uv run ruff format src/dllm_planners/trace/schema.py tests/support/traces.py tests/unit/test_trace_schema.py tests/integration/test_trace_schema_drift.py && uv run ruff check --fix . && uv run ruff check . && uv run pytest -q`
Expected: ruff clean; pytest passes.

- [ ] **Step 7: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/trace/schema.py tests/support/traces.py tests/unit/test_trace_schema.py tests/integration/test_trace_schema_drift.py && git commit -m "feat(trace): add pydantic trace models and writer drift test"
```

---

### Task 4: API app factory, health route and OpenAPI export

**Files:**
- Create: `src/dllm_planners/api/__init__.py`
- Create: `src/dllm_planners/api/models.py` (Health only; Task 7 completes it)
- Create: `src/dllm_planners/api/app.py` (Task 8 replaces the body)
- Create: `src/dllm_planners/api/openapi.py`
- Create: `scripts/export_openapi.py`
- Create: `web/openapi.json` (generated)
- Create: `tests/unit/test_api_app.py`
- Create: `tests/integration/test_api_openapi_drift.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/test_api_app.py`:

```python
from fastapi.middleware.cors import CORSMiddleware

from dllm_planners.api.app import create_app


def test_the_health_route_is_registered():
    assert "/api/health" in create_app().openapi()["paths"]


def test_cors_is_limited_to_the_web_origin():
    app = create_app()
    cors = [m for m in app.user_middleware if m.cls is CORSMiddleware]
    assert len(cors) == 1
    assert cors[0].kwargs["allow_origins"] == ["http://localhost:3000"]
    assert cors[0].kwargs["allow_methods"] == ["GET"]
```

Create `tests/integration/test_api_openapi_drift.py`:

```python
import json

from dllm_planners.api.app import create_app
from dllm_planners.api.openapi import OPENAPI_PATH


def test_committed_openapi_matches_the_app():
    committed = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    current = json.loads(json.dumps(create_app().openapi()))
    assert committed == current, (
        "web/openapi.json is stale. Run: uv run python scripts/export_openapi.py"
    )
```

- [ ] **Step 2: Run and expect FAIL**

Run: `uv run pytest tests/unit/test_api_app.py tests/integration/test_api_openapi_drift.py -v`
Expected: collection error `No module named 'dllm_planners.api'`.

- [ ] **Step 3: Write the package**

Create `src/dllm_planners/api/__init__.py`:

```python
"""Local, read-only trace API for the viewer (ADR-0012). Served by scripts/serve.py on 127.0.0.1."""
```

Create `src/dllm_planners/api/models.py`:

```python
"""Response models of the trace API (pydantic; part of the OpenAPI document, ADR-0012)."""

from pydantic import BaseModel, ConfigDict, Field

API_VERSION = "1"


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Health(ApiModel):
    api_version: str
    schema_version: str
    gpu_available: bool
    loaded_model: str | None = Field(
        default=None, description="Always null in stage 1: the API loads no model (ADR-0012)."
    )
```

Create `src/dllm_planners/api/app.py`:

```python
"""FastAPI app of the trace viewer (ADR-0012): read-only, local (127.0.0.1), over runs/.

`create_app` has no side effects: it reads nothing and loads no model or tokenizer, so the
OpenAPI export and the tests can call it freely."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from dllm_planners.api.models import API_VERSION, Health
from dllm_planners.trace.manifest import ROOT, SCHEMA_VERSION

WEB_ORIGIN = "http://localhost:3000"
DEFAULT_RUNS_DIR = ROOT / "runs"


def gpu_available() -> bool:
    """True when CUDA is visible. Does not load any model."""
    import torch

    return bool(torch.cuda.is_available())


def create_app(runs_dir: Path = DEFAULT_RUNS_DIR) -> FastAPI:
    app = FastAPI(
        title="dllm-planners trace API",
        version=API_VERSION,
        description="Read-only research API over runs/ (local, 127.0.0.1, no auth; ADR-0012).",
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=[WEB_ORIGIN], allow_methods=["GET"], allow_headers=["*"]
    )
    app.state.runs_dir = Path(runs_dir)

    @app.get("/api/health", response_model=Health)
    def health() -> Health:
        return Health(
            api_version=API_VERSION,
            schema_version=SCHEMA_VERSION,
            gpu_available=gpu_available(),
            loaded_model=None,
        )

    return app
```

Create `src/dllm_planners/api/openapi.py`:

```python
"""The committed OpenAPI document (web/openapi.json) and how it is written."""

import json
from pathlib import Path

from fastapi import FastAPI

from dllm_planners.api.app import create_app
from dllm_planners.trace.manifest import ROOT

OPENAPI_PATH = ROOT / "web" / "openapi.json"


def openapi_text(app: FastAPI | None = None) -> str:
    """Canonical text: sorted keys, two-space indent, LF, trailing newline."""
    document = (app or create_app()).openapi()
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_openapi(path: Path = OPENAPI_PATH) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(openapi_text())
```

Create `scripts/export_openapi.py`:

```python
"""Write web/openapi.json from the API app (no server, no GPU).

Run after any change to an API route or a model that appears in a response:
    uv run python scripts/export_openapi.py
"""

from dllm_planners.api.openapi import OPENAPI_PATH, write_openapi


def main() -> None:
    write_openapi()
    print(f"wrote {OPENAPI_PATH}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Generate the document**

Run: `uv run python scripts/export_openapi.py`
Expected: `wrote .../web/openapi.json`.

- [ ] **Step 5: Run and expect PASS**

Run: `uv run pytest tests/unit/test_api_app.py tests/integration/test_api_openapi_drift.py -v`
Expected: 3 passed.

- [ ] **Step 6: Lint and full suite**

Run: `uv run ruff format src/dllm_planners/api scripts/export_openapi.py tests/unit/test_api_app.py tests/integration/test_api_openapi_drift.py && uv run ruff check --fix . && uv run ruff check . && uv run pytest -q`
Expected: clean.

- [ ] **Step 7: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/api/__init__.py src/dllm_planners/api/models.py src/dllm_planners/api/app.py src/dllm_planners/api/openapi.py scripts/export_openapi.py web/openapi.json tests/unit/test_api_app.py tests/integration/test_api_openapi_drift.py && git commit -m "feat(api): add app factory, health route and openapi export"
```

---

### Task 5: Presentation fields (pieces, display text, char spans, prompt view)

**Files:**
- Modify: `src/dllm_planners/tokenization/words.py` (extract `prefix_char_ends`; behaviour unchanged)
- Modify: `src/dllm_planners/models/fake.py` (`FakeTokenizer` reports added tokens)
- Create: `src/dllm_planners/trace/pieces.py`
- Create: `tests/unit/test_pieces.py`

The writer (Task 6) and the API (Task 7, for old traces) call the same functions here, so a refilled old trace equals a new one.

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/test_pieces.py`:

```python
import hashlib

from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.tokenization.words import prefix_char_ends
from dllm_planners.trace.pieces import (
    PRESENTATION_KEYS,
    added_token_ids,
    char_spans,
    id_display,
    id_pieces,
    ids_in_steps,
    is_complete,
    prompt_sha256,
    prompt_view,
)


def decode_plain(tok, ids):
    return tok.decode(ids, clean_up_tokenization_spaces=False)


def test_prompt_sha256_is_the_sha256_of_the_compact_json():
    assert prompt_sha256([1, 2, 3]) == hashlib.sha256(b"[1,2,3]").hexdigest()
    assert prompt_sha256([1, 2, 3]) != prompt_sha256([1, 2, 4])


def test_char_spans_tile_the_decoded_text_without_gaps():
    tok = FakeTokenizer()
    ids = [1, 2, 3, 4]
    text = decode_plain(tok, ids)
    spans = char_spans(tok, ids)
    assert len(spans) == len(ids)
    assert "".join(text[s:e] for s, e in spans) == text
    assert all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))
    assert spans[-1][1] == len(text)


def test_char_spans_cover_every_id_including_a_stop_id():
    tok = FakeTokenizer()
    assert len(char_spans(tok, [1, 30])) == 2


def test_char_spans_of_nothing_is_nothing():
    assert char_spans(FakeTokenizer(), []) == []


def test_prefix_char_ends_are_prefix_lengths():
    assert prefix_char_ends(lambda ids: "".join(str(i) for i in ids), [1, 23]) == [1, 3]


def test_prompt_is_special_marks_added_tokens_by_id():
    tok = FakeTokenizer(added_ids=(5,))
    assert added_token_ids(tok) == frozenset({5})
    view = prompt_view(tok, [4, 5])
    assert view["prompt_is_special"] == [False, True]
    assert view["prompt_pieces"] == tok.convert_ids_to_tokens([4, 5])
    assert view["prompt_sha256"] == prompt_sha256([4, 5])


def test_id_display_is_the_decode_of_one_id():
    tok = FakeTokenizer()
    assert id_display(tok, [1, 2]) == {"1": decode_plain(tok, [1]), "2": decode_plain(tok, [2])}


def test_id_pieces_are_keyed_by_string_id_and_deduplicated():
    tok = FakeTokenizer()
    assert id_pieces(tok, [3, 1, 3]) == {"1": "Ġw1", "3": "s3"}


def test_ids_in_steps_lists_tok_then_top_ids():
    rows = [{"tok": [5], "top_ids": [[5, 6], [7, 8]]}]
    assert ids_in_steps(rows) == [5, 5, 6, 7, 8]


def test_is_complete_is_false_for_a_result_without_the_new_fields():
    assert not is_complete({"tokens": [], "totals": {}})
    assert set(PRESENTATION_KEYS) == {
        "prompt_rendered",
        "prompt_pieces",
        "prompt_is_special",
        "prompt_sha256",
        "id_pieces",
        "id_display",
    }
```

- [ ] **Step 2: Run and expect FAIL**

Run: `uv run pytest tests/unit/test_pieces.py -v`
Expected: collection error `cannot import name 'prefix_char_ends'` or `No module named 'dllm_planners.trace.pieces'`.

- [ ] **Step 3: Extract `prefix_char_ends` in words.py**

In `src/dllm_planners/tokenization/words.py`, insert this function immediately before the line `@dataclass(frozen=True)` that precedes `class WordMap:`:

```python
def prefix_char_ends(decode: Callable[[Sequence[int]], str], ids: Sequence[int]) -> list[int]:
    """End offset, in decode(ids), of each token: len(decode(ids[: i + 1])). A token that ends
    inside a multi-byte character decodes to U+FFFD, so the offsets are approximate there
    [sourced: behaviour of prefix decoding, as used by WordMap.from_token_ids]."""
    return [len(decode(ids[: i + 1])) for i in range(len(ids))]
```

In the same file, in `WordMap.from_token_ids`, replace the line

`        ends = [len(decode(body[: i + 1])) for i in range(len(body))]`

with

`        ends = prefix_char_ends(decode, body)`

Then run `uv run pytest tests/unit/test_words.py tests/unit/test_words_qwen.py -q`. Expected: the same results as before the change; the existing word tests guard the refactor.

- [ ] **Step 4: Give FakeTokenizer added tokens**

In `src/dllm_planners/models/fake.py`, replace

```python
class FakeTokenizer:
    """Byte-level-looking pieces: 'Ġw<i>' starts a word, 's<i>' continues one (i % 3 == 0)."""

    def __init__(self, vocab_size: int = 32) -> None:
        self.pieces = [f"s{i}" if i % 3 == 0 else f"Ġw{i}" for i in range(vocab_size)]
```

with

```python
class FakeTokenizer:
    """Byte-level-looking pieces: 'Ġw<i>' starts a word, 's<i>' continues one (i % 3 == 0).
    `added_ids` are reported as added tokens, the way `<think>` is in the Qwen3 tokenizer."""

    def __init__(self, vocab_size: int = 32, added_ids: Sequence[int] = ()) -> None:
        self.pieces = [f"s{i}" if i % 3 == 0 else f"Ġw{i}" for i in range(vocab_size)]
        self.added_tokens_decoder = {int(i): None for i in added_ids}
```

- [ ] **Step 5: Write pieces.py**

Create `src/dllm_planners/trace/pieces.py`:

```python
"""Presentation fields of a trace: raw pieces, display text, char spans, the prompt view and the
prompt hash.

The writer (trace/sample.py) and the API (api/service.py, for traces written before these fields
existed) call the same functions, so refilling an old trace with the same tokenizer gives the same
fields as writing it new (tests/integration/test_trace_fields.py). Claim: the Qwen3 `<think>` ids
are added tokens and not special [measured: n = 1 tokenizer, see the plan's decisions]."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, Protocol

from dllm_planners.tokenization.words import WordMap, prefix_char_ends

PRESENTATION_KEYS = (
    "prompt_rendered",
    "prompt_pieces",
    "prompt_is_special",
    "prompt_sha256",
    "id_pieces",
    "id_display",
)


class PieceTokenizer(Protocol):
    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str]: ...

    def decode(self, ids: Sequence[int], **kwargs: Any) -> str: ...


def prompt_sha256(prompt_ids: Sequence[int]) -> str:
    """sha256 of the compact JSON of the prompt ids: the prompt part of the run group key."""
    payload = json.dumps([int(i) for i in prompt_ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def added_token_ids(tokenizer: object) -> frozenset[int]:
    """Ids of added tokens, special or not. Reads `added_tokens_decoder` [sourced: HF tokenizer
    attribute; `<think>` is absent from all_special_ids, measured n = 1 tokenizer]."""
    decoder = getattr(tokenizer, "added_tokens_decoder", None) or {}
    return frozenset(int(i) for i in decoder)


def id_pieces(tokenizer: PieceTokenizer, ids: Iterable[int]) -> dict[str, str]:
    """Raw piece of each distinct id, keyed by str(id)."""
    unique = sorted({int(i) for i in ids})
    if not unique:
        return {}
    pieces = tokenizer.convert_ids_to_tokens(unique)
    return {str(i): piece for i, piece in zip(unique, pieces, strict=True)}


def id_display(tokenizer: PieceTokenizer, ids: Iterable[int]) -> dict[str, str]:
    """Text of each distinct id on its own (decode of one id), keyed by str(id)."""
    unique = sorted({int(i) for i in ids})
    return {str(i): tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in unique}


def char_spans(tokenizer: PieceTokenizer, ids: Sequence[int]) -> list[list[int]]:
    """[start, end) of each token's text inside decode(ids). Computed over every id given, stop
    tokens included, so output_text[start:end] is that token's text. Spans are contiguous and
    never go backwards; a token that ends mid-character gets an empty or shifted span."""

    def decode(sub: Sequence[int]) -> str:
        return tokenizer.decode(sub, clean_up_tokenization_spaces=False)

    spans: list[list[int]] = []
    start = 0
    for end in prefix_char_ends(decode, ids):
        end = max(start, end)
        spans.append([start, end])
        start = end
    return spans


def prompt_view(tokenizer: PieceTokenizer, prompt_ids: Sequence[int]) -> dict[str, Any]:
    ids = [int(i) for i in prompt_ids]
    added = added_token_ids(tokenizer)
    return {
        "prompt_rendered": tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "prompt_pieces": tokenizer.convert_ids_to_tokens(ids),
        "prompt_is_special": [i in added for i in ids],
        "prompt_sha256": prompt_sha256(ids),
    }


def ids_in_steps(rows: Iterable[Mapping[str, Any]]) -> list[int]:
    """Every id that a step mentions: the chosen tokens and the top-k candidates of each forward.
    `rows` are step dicts with keys `tok` and `top_ids` (as in steps.jsonl)."""
    ids: list[int] = []
    for row in rows:
        ids.extend(int(i) for i in row["tok"])
        for candidate in row["top_ids"]:
            ids.extend(int(i) for i in candidate)
    return ids


def presentation_fields(
    tokenizer: PieceTokenizer,
    *,
    prompt_ids: Sequence[int],
    output_ids: Sequence[int],
    step_ids: Sequence[int],
    special_ids: Collection[int],
) -> dict[str, Any]:
    """The six top-level presentation fields, plus `char_spans` (one per output token) and
    `words_out` (for totals)."""
    out = [int(i) for i in output_ids]
    words = WordMap.from_token_ids(
        lambda sub: tokenizer.decode(sub, clean_up_tokenization_spaces=False),
        out,
        special_ids,
    )
    everything = [*prompt_ids, *output_ids, *step_ids]
    return {
        **prompt_view(tokenizer, prompt_ids),
        "id_pieces": id_pieces(tokenizer, everything),
        "id_display": id_display(tokenizer, everything),
        "char_spans": char_spans(tokenizer, out),
        "words_out": len(words.words),
    }


def is_complete(result: Mapping[str, Any]) -> bool:
    """True when a result.json dict already has every presentation field."""
    return (
        all(key in result for key in PRESENTATION_KEYS)
        and "words_out" in result["totals"]
        and all("char_span" in token for token in result["tokens"])
    )


def fill_missing(
    result: Mapping[str, Any],
    step_rows: Sequence[Mapping[str, Any]],
    tokenizer: PieceTokenizer,
    special_ids: Collection[int],
) -> dict[str, Any]:
    """Return a copy of a result dict with every missing presentation field filled in. Values
    already present are kept. Used by the API for traces written before the fields existed."""
    fields = presentation_fields(
        tokenizer,
        prompt_ids=result["prompt_ids"],
        output_ids=result["output_ids"],
        step_ids=ids_in_steps(step_rows),
        special_ids=special_ids,
    )
    top_level = {key: fields[key] for key in PRESENTATION_KEYS if key not in result}
    tokens = [
        token if "char_span" in token else {**token, "char_span": span}
        for token, span in zip(result["tokens"], fields["char_spans"], strict=True)
    ]
    totals = (
        result["totals"]
        if "words_out" in result["totals"]
        else {**result["totals"], "words_out": fields["words_out"]}
    )
    return {**result, **top_level, "tokens": tokens, "totals": totals}
```

- [ ] **Step 6: Run and expect PASS**

Run: `uv run pytest tests/unit/test_pieces.py tests/unit/test_words.py tests/unit/test_words_qwen.py -v`
Expected: all pass (`test_words_qwen` may skip without the tokenizer cache; that is the existing behaviour).

- [ ] **Step 7: Lint and full suite**

Run: `uv run ruff format src/dllm_planners/trace/pieces.py src/dllm_planners/tokenization/words.py src/dllm_planners/models/fake.py tests/unit/test_pieces.py && uv run ruff check --fix . && uv run ruff check . && uv run pytest -q`
Expected: clean.

- [ ] **Step 8: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/trace/pieces.py src/dllm_planners/tokenization/words.py src/dllm_planners/models/fake.py tests/unit/test_pieces.py && git commit -m "feat(trace): add presentation fields (pieces, display text, char spans, prompt view)"
```

---

### Task 6: Write the presentation fields and the manifest prompt

**Files:**
- Modify: `src/dllm_planners/trace/sample.py` (full replacement below)
- Modify: `src/dllm_planners/trace/manifest.py` (`build_manifest` gets `prompt`)
- Modify: `scripts/run.py` (`prompt_manifest` and its use in `make_manifest`)
- Create: `tests/integration/test_trace_fields.py`
- Create: `tests/unit/test_run_prompt_manifest.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/integration/test_trace_fields.py`:

```python
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.trace.io import read_result, read_steps
from dllm_planners.trace.pieces import PRESENTATION_KEYS, fill_missing, is_complete
from dllm_planners.trace.schema import SampleResult
from tests.support.traces import STOP_ID, make_fake_run


def test_a_new_result_carries_every_presentation_field(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000000-fields")
    result = read_result(run_dir / "samples" / "s0")
    assert is_complete(result)
    spans = [token["char_span"] for token in result["tokens"]]
    assert "".join(result["output_text"][s:e] for s, e in spans) == result["output_text"]
    assert result["prompt_sha256"] is not None
    assert set(result["id_display"]) >= {str(i) for i in result["output_ids"]}
    assert result["prompt_is_special"] == [False] * len(result["prompt_ids"])
    assert result["totals"]["words_out"] >= 1
    SampleResult.model_validate(result)


def test_a_stripped_result_refills_to_the_written_one(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000001-refill")
    sample_dir = run_dir / "samples" / "s0"
    original = read_result(sample_dir)
    rows = read_steps(sample_dir)
    stripped = {
        **original,
        "tokens": [
            {k: v for k, v in token.items() if k != "char_span"} for token in original["tokens"]
        ],
        "totals": {k: v for k, v in original["totals"].items() if k != "words_out"},
    }
    for key in PRESENTATION_KEYS:
        stripped.pop(key)
    assert not is_complete(stripped)
    refilled = fill_missing(stripped, rows, FakeTokenizer(), frozenset({STOP_ID}))
    assert refilled == original
```

Create `tests/unit/test_run_prompt_manifest.py`:

```python
import argparse
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run.py"


def load_run_script():
    spec = importlib.util.spec_from_file_location("run_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_chat_records_the_template_kwargs():
    module = load_run_script()
    args = argparse.Namespace(chat=True)
    assert module.prompt_manifest(args, {"enable_thinking": False}) == {
        "chat": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "system": None,
    }


def test_without_chat_no_template_kwargs_are_recorded():
    module = load_run_script()
    args = argparse.Namespace(chat=False)
    assert module.prompt_manifest(args, {"enable_thinking": False}) == {
        "chat": False,
        "chat_template_kwargs": {},
        "system": None,
    }
```

- [ ] **Step 2: Run and expect FAIL**

Run: `uv run pytest tests/integration/test_trace_fields.py tests/unit/test_run_prompt_manifest.py -v`
Expected: the first test fails on `is_complete(result)` (fields absent); the second fails with `AttributeError: module 'run_script' has no attribute 'prompt_manifest'`.

- [ ] **Step 3: Replace sample.py**

Replace the whole content of `src/dllm_planners/trace/sample.py` with:

```python
"""Build the content of result.json (per-token table plus totals) from a DecodeResult."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Sequence
from typing import Any, Protocol

from dllm_planners.decoding.records import DecodeResult, StepRecord
from dllm_planners.decoding.types import is_forced
from dllm_planners.tokenization.words import NO_WORD, WordMap
from dllm_planners.trace.manifest import SCHEMA_VERSION
from dllm_planners.trace.pieces import PRESENTATION_KEYS, ids_in_steps, presentation_fields


class TokenizerLike(Protocol):
    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str]: ...

    def decode(self, ids: Sequence[int], **kwargs: Any) -> str: ...


_Reveal = tuple[int, int | None, int, float, int, bool]


def _unit_of(step: StepRecord, j: int) -> int:
    """Id of the unit that revealed chosen[j]: its index in step.units; forced reveals (no
    units) are each their own unit, numbered by their order in the step."""
    if step.units is None:
        return j
    pos = step.chosen[j]
    for unit_id, unit in enumerate(step.units):
        if pos in unit:
            return unit_id
    raise ValueError(f"position {pos} of fwd {step.fwd} is in no unit")


def _reveal_table(result: DecodeResult) -> dict[int, _Reveal]:
    table: dict[int, _Reveal] = {}
    for step in result.steps:
        for j, pos in enumerate(step.chosen):
            table[pos] = (
                step.fwd,
                step.group,
                _unit_of(step, j),
                step.chosen_conf[j],
                step.chosen_rank[j],
                is_forced(step.why[j]),
            )
    return table


def build_result(
    result: DecodeResult,
    *,
    tokenizer: TokenizerLike,
    sample_id: str,
    prompt_text: str,
    special_ids: Collection[int] = frozenset(),
) -> dict[str, Any]:
    prompt_len = result.prompt_len
    prompt_ids = list(result.output_ids[:prompt_len])
    generated = list(result.output_ids[prompt_len:])
    reveals = _reveal_table(result)
    pieces = tokenizer.convert_ids_to_tokens(generated) if generated else []
    words = WordMap.from_token_ids(
        lambda ids: tokenizer.decode(ids, clean_up_tokenization_spaces=False),
        generated,
        special_ids,
    )
    fields = presentation_fields(
        tokenizer,
        prompt_ids=prompt_ids,
        output_ids=generated,
        step_ids=ids_in_steps(dataclasses.asdict(s) for s in result.steps),
        special_ids=special_ids,
    )
    spans = fields["char_spans"]
    tokens = []
    for i, tok in enumerate(generated):
        pos = prompt_len + i
        if pos not in reveals:
            raise ValueError(f"position {pos} is in the output but was never revealed")
        fwd, group, unit, conf, rank, forced = reveals[pos]
        tokens.append(
            {
                "pos": pos,
                "id": tok,
                "piece": pieces[i],
                "reveal_fwd": fwd,
                "reveal_group": group,
                "reveal_unit": unit,
                "conf": conf,
                "rank": rank,
                "forced": forced,
                "word_id_true": None if words.word_id[i] == NO_WORD else words.word_id[i],
                "is_word_start_true": words.is_word_start[i],
                "char_span": spans[i],
            }
        )
    n = max(len(generated), 1)
    counters = result.counters
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_id,
        "prompt_ids": prompt_ids,
        "prompt_text": prompt_text,
        "output_ids": generated,
        "output_text": tokenizer.decode(generated, clean_up_tokenization_spaces=False),
        "stopped_by": result.stopped_by,
        "tokens": tokens,
        "totals": {
            "n_generated": len(generated),
            "nfe_decode": counters.nfe_decode,
            "nfe_total": counters.nfe_total,
            "nfe_by_role": dict(counters.nfe_by_role),
            "nfe_per_token": counters.nfe_total / n,
            "tokens_processed_per_token": counters.tokens_processed / n,
            "t_forward_s": counters.t_forward_s,
            "wall_s": result.wall_s,
            "words_out": fields["words_out"],
        },
        **{key: fields[key] for key in PRESENTATION_KEYS},
    }
```

- [ ] **Step 4: Add `prompt` to build_manifest**

In `src/dllm_planners/trace/manifest.py`, make two replacements.

Replace

```python
    dataset: dict[str, Any],
    now: datetime | None = None,
) -> dict[str, Any]:
```

with

```python
    dataset: dict[str, Any],
    prompt: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
```

Replace

```python
        "dataset": dataset,
        "oracle": {"checked": False, "against": None},
```

with

```python
        "dataset": dataset,
        "prompt": prompt,
        "oracle": {"checked": False, "against": None},
```

- [ ] **Step 5: Record the prompt in scripts/run.py**

In `scripts/run.py`, replace

```python
def make_manifest(args, profile, entry, adapter, tokenizer, planner, ids) -> dict:
```

with

```python
def prompt_manifest(args: argparse.Namespace, chat_kwargs: Mapping[str, Any] | None) -> dict:
    """How the prompt was built (manifest.prompt). The template kwargs apply only with --chat,
    as in encode_prompt."""
    return {
        "chat": bool(args.chat),
        "chat_template_kwargs": dict(chat_kwargs or {}) if args.chat else {},
        "system": None,
    }


def make_manifest(args, profile, entry, adapter, tokenizer, planner, ids) -> dict:
```

In the same file, replace

```python
        dataset={"name": "cli", "split": None, "n": 1, "prompt_ids": [ids.tolist()]},
    )
```

with

```python
        dataset={"name": "cli", "split": None, "n": 1, "prompt_ids": [ids.tolist()]},
        prompt=prompt_manifest(args, profile.chat_kwargs),
    )
```

- [ ] **Step 6: Run and expect PASS**

Run: `uv run pytest tests/integration/test_trace_fields.py tests/unit/test_run_prompt_manifest.py tests/unit/test_trace.py tests/integration/test_runner.py -v`
Expected: all pass, including the existing trace and runner tests.

- [ ] **Step 7: Lint and full suite**

Run: `uv run ruff format src/dllm_planners/trace scripts/run.py tests/integration/test_trace_fields.py tests/unit/test_run_prompt_manifest.py && uv run ruff check --fix . && uv run ruff check . && uv run pytest -q`
Expected: clean.

- [ ] **Step 8: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/trace/sample.py src/dllm_planners/trace/manifest.py scripts/run.py tests/integration/test_trace_fields.py tests/unit/test_run_prompt_manifest.py && git commit -m "feat(trace): write presentation fields and the manifest prompt"
```

### Task 7: Read service (ids, errors, derived summary, tokenizer cache, bundle, compare) — part A

This task has two halves. Part A (this step set) builds the pieces the service needs: errors, id validation, the derived summary and the tokenizer cache. Part B (Task 7, continued below) builds the service and the completed API models.

**Files:**
- Create: `src/dllm_planners/api/errors.py`
- Create: `src/dllm_planners/api/paths.py`
- Create: `src/dllm_planners/api/summary.py`
- Create: `src/dllm_planners/api/tokenizers.py`
- Create: `tests/unit/test_api_paths.py`
- Create: `tests/unit/test_api_summary.py`
- Create: `tests/unit/test_api_tokenizers.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/test_api_paths.py`:

```python
import pytest

from dllm_planners.api.errors import InvalidRequest, NotFound
from dllm_planners.api.paths import check_run_id, run_dir_of, sample_dir_of
from tests.support.traces import make_fake_run


@pytest.mark.parametrize(
    "run_id",
    ["20261021-002425-qwen3-0.6b-mdlm-topk-steps128", "a", "run_1.2-x"],
)
def test_valid_run_ids_pass(run_id):
    assert check_run_id(run_id) == run_id


@pytest.mark.parametrize("run_id", ["../etc", "a/b", ".hidden", "", "a b", "a..b", "x" * 201])
def test_invalid_run_ids_are_rejected(run_id):
    with pytest.raises(InvalidRequest):
        check_run_id(run_id)


def test_a_run_outside_the_runs_directory_is_not_found(tmp_path):
    with pytest.raises(NotFound):
        run_dir_of(tmp_path, "missing-run")


def test_a_written_run_resolves_and_its_sample_resolves(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000000-paths")
    assert run_dir_of(tmp_path, run_dir.name) == run_dir
    assert sample_dir_of(run_dir, "s0") == run_dir / "samples" / "s0"


@pytest.mark.parametrize("sample_id", ["s.0", "../s0", "", "s" * 65])
def test_invalid_sample_ids_are_rejected(tmp_path, sample_id):
    run_dir = make_fake_run(tmp_path, "20261021-000001-paths")
    with pytest.raises(InvalidRequest):
        sample_dir_of(run_dir, sample_id)


def test_an_unknown_sample_is_not_found(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000002-paths")
    with pytest.raises(NotFound):
        sample_dir_of(run_dir, "s9")

Create `tests/unit/test_api_summary.py`:

```python
from dllm_planners.api.summary import derive_summary


def tok(id_, conf):
    return {"id": id_, "conf": conf}


def test_content_tokens_exclude_stop_ids_and_the_mean_uses_them_only():
    tokens = [tok(5, 0.5), tok(6, 0.25), tok(30, 0.9)]
    summary = derive_summary(tokens, [], stop_ids=(30,))
    assert summary.content_tokens == 2
    assert summary.mean_chosen_conf == 0.375


def test_forced_reveals_count_only_adapter_forced_reasons_over_every_step():
    rows = [
        {"why": ["forced:commit_argmax", "topk"]},
        {"why": ["forced_min"]},
        {"why": ["forced:prefill_argmax"]},
    ]
    assert derive_summary([], rows, stop_ids=()).forced_reveals == 2


def test_no_content_tokens_means_no_mean():
    summary = derive_summary([tok(30, 0.9)], [], stop_ids=(30,))
    assert summary.mean_chosen_conf is None
    assert summary.content_tokens == 0
```

Create `tests/unit/test_api_tokenizers.py`:

```python
import pytest

from dllm_planners.api.errors import TokenizerUnavailable
from dllm_planners.api.tokenizers import TokenizerCache, load_registry_tokenizer
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.models.registry import get_entry

ENTRY = {"hf_id": "fake/fake-model", "revision": "0" * 40, "trust_remote_code": False}


def test_the_loader_runs_once_per_model_and_revision():
    calls = []

    def loader(entry, revision):
        calls.append((entry["hf_id"], revision))
        return FakeTokenizer()

    cache = TokenizerCache(loader)
    first = cache.get(ENTRY, "a" * 40)
    second = cache.get(ENTRY, "a" * 40)
    cache.get(ENTRY, "b" * 40)
    assert first is second
    assert calls == [("fake/fake-model", "a" * 40), ("fake/fake-model", "b" * 40)]


def test_an_unavailable_tokenizer_becomes_an_api_error():
    def loader(entry, revision):
        raise OSError("not in the cache and offline")

    with pytest.raises(TokenizerUnavailable):
        TokenizerCache(loader).get(ENTRY, "a" * 40)


def test_the_default_loader_reads_the_registry_tokenizer_offline_or_skips():
    transformers = pytest.importorskip("transformers")  # noqa: F841
    entry = get_entry("qwen3-0.6b-mdlm")
    try:
        tok = load_registry_tokenizer(entry, entry["revision"])
    except OSError as err:
        pytest.skip(f"tokenizer snapshot not in the local HF cache: {err}")
    assert tok.convert_ids_to_tokens(151669) == "<|mask|>"
```

- [ ] **Step 2: Run and expect FAIL**

Run: `uv run pytest tests/unit/test_api_paths.py tests/unit/test_api_summary.py tests/unit/test_api_tokenizers.py -v`
Expected: collection errors, `No module named 'dllm_planners.api.errors'` and the like.

- [ ] **Step 3: Write errors.py**

Create `src/dllm_planners/api/errors.py`:

```python
"""Errors of the trace API. Each subclass carries the HTTP status the app returns for it."""


class ApiError(Exception):
    status_code: int = 500


class InvalidRequest(ApiError):
    status_code = 422


class NotFound(ApiError):
    status_code = 404


class Conflict(ApiError):
    status_code = 409


class UnknownModel(ApiError):
    status_code = 422


class TokenizerUnavailable(ApiError):
    status_code = 503


class CorruptRun(ApiError):
    status_code = 500
```

- [ ] **Step 4: Write paths.py**

Create `src/dllm_planners/api/paths.py`:

```python
"""Validation of run and sample ids, and the paths they resolve to. A request can never reach a
file outside runs/ [sourced: pattern check plus resolved-path containment]."""

import re
from pathlib import Path

from dllm_planners.api.errors import InvalidRequest, NotFound

RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")
SAMPLE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


def check_run_id(run_id: str) -> str:
    if not RUN_ID_PATTERN.fullmatch(run_id) or ".." in run_id:
        raise InvalidRequest(f"invalid run id {run_id!r}")
    return run_id


def _inside(root: Path, path: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def run_dir_of(runs_dir: Path, run_id: str) -> Path:
    check_run_id(run_id)
    run_dir = runs_dir / run_id
    if not _inside(runs_dir, run_dir) or not (run_dir / "manifest.json").is_file():
        raise NotFound(f"run {run_id!r} not found")
    return run_dir


def sample_dir_of(run_dir: Path, sample_id: str) -> Path:
    if not SAMPLE_ID_PATTERN.fullmatch(sample_id):
        raise InvalidRequest(f"invalid sample id {sample_id!r}")
    sample_dir = run_dir / "samples" / sample_id
    if not _inside(run_dir, sample_dir) or not (sample_dir / "result.json").is_file():
        raise NotFound(f"sample {sample_id!r} not found in run {run_dir.name!r}")
    return sample_dir
```

- [ ] **Step 5: Write summary.py**

Create `src/dllm_planners/api/summary.py`:

```python
"""Derived metrics of one sample. Computed when read; never written to the trace (design note,
gap 8). Populations are stated in the field descriptions of `Summary` (api/models.py)."""

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from dllm_planners.api.models import Summary
from dllm_planners.decoding.types import is_forced


def derive_summary(
    tokens: Sequence[Mapping[str, Any]],
    step_rows: Sequence[Mapping[str, Any]],
    stop_ids: Collection[int],
) -> Summary:
    stops = frozenset(stop_ids)
    forced = sum(1 for row in step_rows for reason in row["why"] if is_forced(reason))
    confidences = [float(token["conf"]) for token in tokens if token["id"] not in stops]
    mean = sum(confidences) / len(confidences) if confidences else None
    return Summary(forced_reveals=forced, mean_chosen_conf=mean, content_tokens=len(confidences))
```

- [ ] **Step 6: Write tokenizers.py**

Create `src/dllm_planners/api/tokenizers.py`:

```python
"""Tokenizers for traces written before the presentation fields existed. Only the tokenizer is
loaded, never weights, at the revision the trace was written with [sourced: the loaders in
models/qwen3_mdlm.py and models/fast_dllm_v2.py, which use the same call with weights added].
Tests inject a loader and never touch the network."""

from collections.abc import Callable, Mapping
from typing import Any

from dllm_planners.api.errors import TokenizerUnavailable
from dllm_planners.trace.pieces import PieceTokenizer

TokenizerLoader = Callable[[Mapping[str, Any], str], PieceTokenizer]


def load_registry_tokenizer(entry: Mapping[str, Any], revision: str) -> PieceTokenizer:
    """Tokenizer of a registry entry at `revision`. Reads the HF cache first and goes online only
    when the file is missing. The remote-code import filter is the one the adapters use."""
    import transformers

    from dllm_planners.models.qwen3_mdlm import ignoring_remote_imports

    with ignoring_remote_imports():
        return transformers.AutoTokenizer.from_pretrained(
            str(entry["hf_id"]),
            revision=revision,
            trust_remote_code=bool(entry["trust_remote_code"]),
        )


class TokenizerCache:
    """One tokenizer per (hf_id, revision), loaded on first use. Constructing the cache loads
    nothing."""

    def __init__(self, loader: TokenizerLoader) -> None:
        self._loader = loader
        self._tokenizers: dict[tuple[str, str], PieceTokenizer] = {}

    def get(self, entry: Mapping[str, Any], revision: str) -> PieceTokenizer:
        key = (str(entry["hf_id"]), revision)
        if key not in self._tokenizers:
            try:
                self._tokenizers[key] = self._loader(entry, revision)
            except OSError as err:
                raise TokenizerUnavailable(
                    f"tokenizer {key[0]} at {revision[:12]} is neither cached nor reachable: {err}"
                ) from err
        return self._tokenizers[key]
```

- [ ] **Step 7: Run and expect PASS**

Run: `uv run pytest tests/unit/test_api_paths.py tests/unit/test_api_summary.py tests/unit/test_api_tokenizers.py -v`
Expected: all pass; the default-loader test passes or skips with the cache message.

Note for the executor: `tests/unit/test_api_summary.py` imports `api/summary.py`, which imports `api/models.py`. That file still holds only `Health` (Task 4) until Part B of this task. Before running Step 7, complete Part B Step 9 (the full `models.py`); the summary tests fail on `ImportError: cannot import name 'Summary'` otherwise. Step 7 for this half therefore runs the paths and tokenizer tests first, then the summary test after Part B Step 9.

- [ ] **Step 8: Lint**

Run: `uv run ruff format src/dllm_planners/api tests/unit/test_api_paths.py tests/unit/test_api_summary.py tests/unit/test_api_tokenizers.py && uv run ruff check --fix . && uv run ruff check .`
Expected: clean. Do not commit yet: Part B completes this task (`api/models.py`, `api/service.py`).

### Task 7, part B: completed models, read service and integration tests

**Files (continuing Task 7):**
- Modify: `src/dllm_planners/api/models.py` (full replacement: all response models)
- Create: `src/dllm_planners/api/service.py`
- Create: `tests/integration/test_api_service.py`

- [ ] **Step 9: Replace the API models**

Replace the whole content of `src/dllm_planners/api/models.py` with:

```python
"""Response models of the trace API (pydantic; part of the OpenAPI document, ADR-0012)."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dllm_planners.trace.schema import Manifest, SampleResult, StepRow, Totals

API_VERSION = "1"


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Health(ApiModel):
    api_version: str
    schema_version: str
    gpu_available: bool
    loaded_model: str | None = Field(
        default=None, description="Always null in stage 1: the API loads no model (ADR-0012)."
    )


class Summary(ApiModel):
    forced_reveals: int = Field(
        description=(
            "Reveals the adapter forced (why starts with 'forced:'), counted over every forward "
            "of the decode, including positions past the first stop. Planner reasons such as "
            "forced_min are not counted."
        )
    )
    mean_chosen_conf: float | None = Field(
        description=(
            "Mean confidence of the content tokens (output tokens minus stop ids). Null when "
            "there are no content tokens."
        )
    )
    content_tokens: int = Field(
        description="Output tokens whose id is not a stop id (manifest.model.stop_ids)."
    )


class RunSummary(ApiModel):
    run_id: str
    created_at: str
    model_key: str
    revision: str
    planner_name: str
    planner_params: dict[str, Any] = Field(
        description="Parameters of the count rule (for example k, tau, steps)."
    )
    regime: dict[str, Any]
    prompt_preview: str
    group_key: str = Field(
        description="model_key@revision#prompt_sha256: same key means same prompt and weights."
    )
    sample_ids: list[str]
    totals: Totals = Field(description="Totals of the first sample.")
    git_dirty: bool | None


class GroupSummary(ApiModel):
    group_key: str
    model_key: str
    revision: str
    prompt_sha256: str
    prompt_preview: str
    runs: list[RunSummary] = Field(description="Newest first.")


class CompareRow(ApiModel):
    run_id: str
    sample_id: str
    group_key: str
    planner_name: str
    planner_params: dict[str, Any]
    regime: dict[str, Any]
    totals: Totals
    summary: Summary


class CompareResponse(ApiModel):
    runs: list[CompareRow]
    differing: list[str] = Field(
        description="Dotted config fields whose values differ between the runs."
    )


class PromptView(ApiModel):
    ids: list[int]
    pieces: list[str]
    display: list[str]
    is_special: list[bool]
    rendered: str


class SampleBundle(ApiModel):
    manifest: Manifest
    result: SampleResult = Field(
        description="Includes id_pieces and id_display, filled for traces written before those fields existed."
    )
    steps: list[StepRow]
    prompt: PromptView
    summary: Summary
```

- [ ] **Step 10: Write the read service**

Create `src/dllm_planners/api/service.py`:

```python
"""Read service of the trace API: runs, groups, manifests, sample bundles and comparisons.

Reads runs/ only. Loads a tokenizer only for a trace that lacks the presentation fields, and
then only the tokenizer, never weights (api/tokenizers.py)."""

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dllm_planners.api.errors import ApiError, Conflict, InvalidRequest, NotFound, UnknownModel
from dllm_planners.api.models import (
    CompareResponse,
    CompareRow,
    GroupSummary,
    PromptView,
    RunSummary,
    SampleBundle,
)
from dllm_planners.api.paths import RUN_ID_PATTERN, run_dir_of, sample_dir_of
from dllm_planners.api.summary import derive_summary
from dllm_planners.api.tokenizers import TokenizerCache
from dllm_planners.models.registry import get_entry
from dllm_planners.trace import io as trace_io
from dllm_planners.trace.pieces import fill_missing, is_complete, prompt_sha256
from dllm_planners.trace.schema import Manifest, SampleResult, StepRow, Totals

logger = logging.getLogger(__name__)

PREVIEW_CHARS = 80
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
        path.name for path in samples.iterdir() if path.is_dir() and (path / "result.json").is_file()
    )


def first_sample_id(run_dir: Path) -> str:
    ids = sample_ids(run_dir)
    if not ids:
        raise NotFound(f"run {run_dir.name!r} has no samples")
    return ids[0]


def _preview(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= PREVIEW_CHARS else flat[:PREVIEW_CHARS] + "…"


def read_run_summary(run_dir: Path) -> RunSummary:
    """Listing fields of one run. Reads the manifest and the first sample's result.json; no
    tokenizer. Raises ApiError, OSError, KeyError or ValueError for an unreadable run."""
    manifest = load_manifest(run_dir)
    sample_id = first_sample_id(run_dir)
    raw = trace_io.read_result(sample_dir_of(run_dir, sample_id))
    sha = raw.get("prompt_sha256") or prompt_sha256(raw["prompt_ids"])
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
    return tokenizers.get(entry, manifest.model.revision)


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
    )


def _dotted(data: Mapping[str, Any], path: str) -> Any:
    value: Any = data
    for part in path.split("."):
        value = value[part]
    return value


def _differs(manifests: Sequence[Mapping[str, Any]], field: str) -> bool:
    return len({json.dumps(_dotted(m, field), sort_keys=True) for m in manifests}) > 1


def compare(runs_dir: Path, run_ids: Sequence[str]) -> CompareResponse:
    """Totals and derived summary of the first sample of each run, plus the config fields that
    differ. All runs must share one group key (same prompt, model and revision)."""
    ids = list(run_ids)
    if not MIN_COMPARE_RUNS <= len(ids) <= MAX_COMPARE_RUNS:
        raise InvalidRequest(
            f"compare takes {MIN_COMPARE_RUNS} to {MAX_COMPARE_RUNS} run ids, got {len(ids)}"
        )
    if len(set(ids)) != len(ids):
        raise InvalidRequest("run ids must be distinct")
    run_dirs = [run_dir_of(runs_dir, run_id) for run_id in ids]
    summaries = [read_run_summary(run_dir) for run_dir in run_dirs]
    if len({summary.group_key for summary in summaries}) > 1:
        raise Conflict(
            "the runs belong to different prompts or models; compare runs of one group"
        )
    rows: list[CompareRow] = []
    manifests: list[dict[str, Any]] = []
    for run_dir, summary in zip(run_dirs, summaries, strict=True):
        manifest = load_manifest(run_dir)
        sample_id = first_sample_id(run_dir)
        sample_dir = sample_dir_of(run_dir, sample_id)
        raw = trace_io.read_result(sample_dir)
        rows.append(
            CompareRow(
                run_id=run_dir.name,
                sample_id=sample_id,
                group_key=summary.group_key,
                planner_name=manifest.planner.name,
                planner_params=manifest.planner.count.params,
                regime=manifest.regime,
                totals=Totals.model_validate(raw["totals"]),
                summary=derive_summary(
                    raw["tokens"], trace_io.read_steps(sample_dir), manifest.model.stop_ids
                ),
            )
        )
        manifests.append(manifest.model_dump(mode="json"))
    return CompareResponse(
        runs=rows,
        differing=[field for field in CONFIG_FIELDS if _differs(manifests, field)],
    )
```

- [ ] **Step 11: Write the integration tests**

Create `tests/integration/test_api_service.py`:

```python
import json

import pytest

from dllm_planners.api.errors import Conflict, InvalidRequest, UnknownModel
from dllm_planners.api.service import compare, list_groups, list_runs, load_manifest, load_sample
from dllm_planners.api.tokenizers import TokenizerCache
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.trace.io import read_result
from dllm_planners.trace.pieces import PRESENTATION_KEYS
from tests.support.traces import make_fake_run


def fake_loader(entry, revision):
    return FakeTokenizer()


def refuse_loader(entry, revision):
    raise AssertionError("no tokenizer may be loaded for a complete trace")


def strip_presentation(run_dir):
    """Rewrite result.json the way a trace written before Task 6 looks. Returns the original."""
    sample_dir = run_dir / "samples" / "s0"
    original = read_result(sample_dir)
    stripped = {
        **original,
        "tokens": [
            {k: v for k, v in token.items() if k != "char_span"} for token in original["tokens"]
        ],
        "totals": {k: v for k, v in original["totals"].items() if k != "words_out"},
    }
    for key in PRESENTATION_KEYS:
        stripped.pop(key)
    text = json.dumps(stripped, ensure_ascii=False) + "\n"
    (sample_dir / "result.json").write_text(text, encoding="utf-8", newline="\n")
    return original


def test_runs_of_one_prompt_form_one_group(tmp_path):
    make_fake_run(tmp_path, "20261021-000000-a", k=2)
    make_fake_run(tmp_path, "20261021-000001-b", k=3)
    make_fake_run(tmp_path, "20261021-000002-c", prompt_len=41)
    groups = list_groups(list_runs(tmp_path))
    assert sorted(len(group.runs) for group in groups) == [1, 2]
    pair = next(group for group in groups if len(group.runs) == 2)
    assert {run.run_id for run in pair.runs} == {"20261021-000000-a", "20261021-000001-b"}


def test_a_broken_run_is_skipped_not_fatal(tmp_path):
    make_fake_run(tmp_path, "20261021-000003-ok")
    broken = tmp_path / "20261021-000004-broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{not json", encoding="utf-8")
    assert [run.run_id for run in list_runs(tmp_path)] == ["20261021-000003-ok"]


def test_a_complete_trace_needs_no_tokenizer(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000005-new")
    bundle = load_sample(run_dir, "s0", load_manifest(run_dir), TokenizerCache(refuse_loader))
    assert bundle.prompt.display == [
        bundle.result.id_display[str(i)] for i in bundle.result.prompt_ids
    ]
    # One stop token, at the end of the output: every other output token is content.
    assert bundle.summary.content_tokens == len(bundle.result.tokens) - 1


def test_an_old_trace_is_refilled_with_the_injected_tokenizer(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000006-old")
    original = strip_presentation(run_dir)
    bundle = load_sample(run_dir, "s0", load_manifest(run_dir), TokenizerCache(fake_loader))
    assert bundle.result.id_display == original["id_display"]
    assert bundle.result.prompt_sha256 == original["prompt_sha256"]
    assert [t.char_span for t in bundle.result.tokens] == [
        t["char_span"] for t in original["tokens"]
    ]
    assert bundle.result.totals.words_out == original["totals"]["words_out"]


def test_an_old_trace_of_an_unregistered_model_is_rejected(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000007-unknown", model_key="not-in-registry")
    strip_presentation(run_dir)
    with pytest.raises(UnknownModel):
        load_sample(run_dir, "s0", load_manifest(run_dir), TokenizerCache(fake_loader))


def test_compare_reports_what_differs(tmp_path):
    make_fake_run(tmp_path, "20261021-000008-a", k=2)
    make_fake_run(tmp_path, "20261021-000009-b", k=3)
    response = compare(tmp_path, ["20261021-000008-a", "20261021-000009-b"])
    assert [row.run_id for row in response.runs] == ["20261021-000008-a", "20261021-000009-b"]
    assert "planner.count" in response.differing
    assert "model.key" not in response.differing


def test_compare_refuses_runs_of_different_prompts(tmp_path):
    make_fake_run(tmp_path, "20261021-000010-a")
    make_fake_run(tmp_path, "20261021-000011-b", prompt_len=41)
    with pytest.raises(Conflict):
        compare(tmp_path, ["20261021-000010-a", "20261021-000011-b"])


@pytest.mark.parametrize("ids", [["one"], ["a", "a"], ["a", "b", "c", "d", "e"]])
def test_compare_needs_two_to_four_distinct_runs(tmp_path, ids):
    with pytest.raises(InvalidRequest):
        compare(tmp_path, ids)
```

- [ ] **Step 12: Run the Task 7 tests and expect PASS**

Run: `uv run pytest tests/unit/test_api_paths.py tests/unit/test_api_summary.py tests/unit/test_api_tokenizers.py tests/integration/test_api_service.py -v`
Expected: all pass (the default-loader test passes or skips with the cache message).

- [ ] **Step 13: Lint, full suite, commit**

Run: `uv run ruff format src/dllm_planners/api tests/unit/test_api_paths.py tests/unit/test_api_summary.py tests/unit/test_api_tokenizers.py tests/integration/test_api_service.py && uv run ruff check --fix . && uv run ruff check . && uv run pytest -q`
Expected: clean.

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/api/errors.py src/dllm_planners/api/paths.py src/dllm_planners/api/summary.py src/dllm_planners/api/tokenizers.py src/dllm_planners/api/models.py src/dllm_planners/api/service.py tests/unit/test_api_paths.py tests/unit/test_api_summary.py tests/unit/test_api_tokenizers.py tests/integration/test_api_service.py && git commit -m "feat(api): read service with derived summary and old-trace fill"
```

### Task 8: Read routes, CORS and the OpenAPI document

**Gate:** the route tests need `httpx` (Task 2, Step 5). Do not start Step 2 of this task until Ciro has approved it. If he refused, skip Steps 1 and 4 of the route tests: keep `routes.py`, and test the handlers through `build_router(...).routes` endpoint functions instead, and say so in the report.

**Files:**
- Modify: `src/dllm_planners/api/app.py` (full replacement: routers and error handler)
- Create: `src/dllm_planners/api/routes.py`
- Create: `tests/integration/test_api_routes.py`
- Modify: `web/openapi.json` (regenerated)

- [ ] **Step 1: Write the failing route tests**

Create `tests/integration/test_api_routes.py`:

```python
from fastapi.testclient import TestClient

from dllm_planners.api.app import create_app
from dllm_planners.models.fake import FakeTokenizer
from tests.support.traces import make_fake_run


def client_for(runs_dir):
    app = create_app(runs_dir, tokenizer_loader=lambda entry, revision: FakeTokenizer())
    return TestClient(app)


def test_health_reports_no_loaded_model(tmp_path):
    body = client_for(tmp_path).get("/api/health").json()
    assert body["api_version"] == "1"
    assert body["schema_version"] == "trace/0"
    assert body["loaded_model"] is None
    assert isinstance(body["gpu_available"], bool)


def test_runs_groups_manifest_and_bundle_are_served(tmp_path):
    make_fake_run(tmp_path, "20261021-000000-a", k=2)
    make_fake_run(tmp_path, "20261021-000001-b", k=3)
    client = client_for(tmp_path)
    runs = client.get("/api/runs").json()
    assert {run["run_id"] for run in runs} == {"20261021-000000-a", "20261021-000001-b"}
    groups = client.get("/api/groups").json()
    assert len(groups) == 1 and len(groups[0]["runs"]) == 2
    run_id = runs[0]["run_id"]
    assert client.get(f"/api/runs?group={groups[0]['group_key']}").json()
    assert client.get(f"/api/runs/{run_id}").json()["run_id"] == run_id
    bundle = client.get(f"/api/runs/{run_id}/samples/s0").json()
    assert bundle["prompt"]["ids"] and bundle["summary"]["content_tokens"] >= 0
    assert len(bundle["steps"]) > 0


def test_compare_route_lists_the_differing_fields(tmp_path):
    make_fake_run(tmp_path, "20261021-000002-a", k=2)
    make_fake_run(tmp_path, "20261021-000003-b", k=3)
    body = client_for(tmp_path).get(
        "/api/compare", params={"run_ids": "20261021-000002-a,20261021-000003-b"}
    ).json()
    assert len(body["runs"]) == 2
    assert "planner.count" in body["differing"]


def test_error_statuses(tmp_path):
    make_fake_run(tmp_path, "20261021-000004-a")
    make_fake_run(tmp_path, "20261021-000005-b", prompt_len=41)
    client = client_for(tmp_path)
    assert client.get("/api/runs/no-such-run").status_code == 404
    assert client.get("/api/runs/bad%20id").status_code == 422
    assert client.get("/api/runs/20261021-000004-a/samples/s.0").status_code == 422
    assert client.get("/api/runs/20261021-000004-a/samples/s9").status_code == 404
    assert client.get("/api/compare", params={"run_ids": "20261021-000004-a"}).status_code == 422
    different = client.get(
        "/api/compare", params={"run_ids": "20261021-000004-a,20261021-000005-b"}
    )
    assert different.status_code == 409
    assert "detail" in different.json()


def test_cors_allows_only_the_web_origin(tmp_path):
    client = client_for(tmp_path)
    allowed = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"
    denied = client.options(
        "/api/health",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in denied.headers
```

- [ ] **Step 2: Run and expect FAIL**

Run: `uv run pytest tests/integration/test_api_routes.py -v`
Expected: 404 on every route (`/api/runs` is not registered yet); the health test fails on `GET /api/health` only if the old app is still wired differently. The failures are the expected ones: no route table yet.

- [ ] **Step 3: Write the route table**

Create `src/dllm_planners/api/routes.py`:

```python
"""Route table of the trace API. Handlers are thin: they validate ids, call the service, and
return models. Every route is GET."""

from pathlib import Path

from fastapi import APIRouter

from dllm_planners.api.models import (
    API_VERSION,
    CompareResponse,
    GroupSummary,
    Health,
    RunSummary,
    SampleBundle,
)
from dllm_planners.api.paths import run_dir_of
from dllm_planners.api.service import compare, list_groups, list_runs, load_manifest, load_sample
from dllm_planners.api.tokenizers import TokenizerCache
from dllm_planners.trace.manifest import SCHEMA_VERSION
from dllm_planners.trace.schema import Manifest


def _gpu_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def build_router(runs_dir: Path, tokenizers: TokenizerCache) -> APIRouter:
    router = APIRouter()

    @router.get("/api/health", response_model=Health)
    def health() -> Health:
        return Health(
            api_version=API_VERSION,
            schema_version=SCHEMA_VERSION,
            gpu_available=_gpu_available(),
            loaded_model=None,
        )

    @router.get("/api/runs", response_model=list[RunSummary])
    def runs(model: str | None = None, group: str | None = None) -> list[RunSummary]:
        return [
            run
            for run in list_runs(runs_dir)
            if (model is None or run.model_key == model)
            and (group is None or run.group_key == group)
        ]

    @router.get("/api/groups", response_model=list[GroupSummary])
    def groups() -> list[GroupSummary]:
        return list_groups(list_runs(runs_dir))

    @router.get("/api/runs/{run_id}", response_model=Manifest)
    def run_manifest(run_id: str) -> Manifest:
        return load_manifest(run_dir_of(runs_dir, run_id))

    @router.get("/api/runs/{run_id}/samples/{sample_id}", response_model=SampleBundle)
    def sample(run_id: str, sample_id: str) -> SampleBundle:
        run_dir = run_dir_of(runs_dir, run_id)
        return load_sample(run_dir, sample_id, load_manifest(run_dir), tokenizers)

    @router.get("/api/compare", response_model=CompareResponse)
    def compare_runs(run_ids: str) -> CompareResponse:
        return compare(runs_dir, [part.strip() for part in run_ids.split(",") if part.strip()])

    return router
```

- [ ] **Step 4: Replace app.py**

Replace the whole content of `src/dllm_planners/api/app.py` with:

```python
"""FastAPI app of the trace viewer (ADR-0012): read-only, local (127.0.0.1), over runs/.

`create_app` has no side effects: it reads nothing and loads no model or tokenizer, so the OpenAPI
export and the tests can call it freely."""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from dllm_planners.api.errors import ApiError
from dllm_planners.api.models import API_VERSION
from dllm_planners.api.routes import build_router
from dllm_planners.api.tokenizers import TokenizerCache, TokenizerLoader, load_registry_tokenizer
from dllm_planners.trace.manifest import ROOT

WEB_ORIGIN = "http://localhost:3000"
DEFAULT_RUNS_DIR = ROOT / "runs"


async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


def create_app(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    tokenizer_loader: TokenizerLoader = load_registry_tokenizer,
) -> FastAPI:
    app = FastAPI(
        title="dllm-planners trace API",
        version=API_VERSION,
        description="Read-only research API over runs/ (local, 127.0.0.1, no auth; ADR-0012).",
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=[WEB_ORIGIN], allow_methods=["GET"], allow_headers=["*"]
    )
    app.add_exception_handler(ApiError, api_error_handler)
    app.include_router(build_router(Path(runs_dir), TokenizerCache(tokenizer_loader)))
    return app
```

- [ ] **Step 5: Regenerate the OpenAPI document and run the tests**

Run: `uv run python scripts/export_openapi.py`
Run: `uv run pytest tests/unit/test_api_app.py tests/integration/test_api_openapi_drift.py tests/integration/test_api_routes.py -v`
Expected: all pass. `tests/unit/test_api_app.py` still expects the `/api/health` path and CORS origin `http://localhost:3000`; both hold.

- [ ] **Step 6: Check the API in the OpenAPI document**

Run: `grep -c '"/api/compare"\|"/api/groups"\|"/api/runs/{run_id}/samples/{sample_id}"' web/openapi.json`
Expected: `3`.

- [ ] **Step 7: Lint and full suite**

Run: `uv run ruff format src/dllm_planners/api tests/integration/test_api_routes.py && uv run ruff check --fix . && uv run ruff check . && uv run pytest -q`
Expected: clean.

- [ ] **Step 8: Commit**

```bash
cd /c/dev/dllm-planners && git add src/dllm_planners/api/app.py src/dllm_planners/api/routes.py tests/integration/test_api_routes.py web/openapi.json && git commit -m "feat(api): read routes, cors and regenerated openapi document"
```

---

### Task 9: Serve script (loopback, one process, no model)

**Files:**
- Create: `scripts/serve.py`
- Create: `tests/unit/test_serve_script.py`

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_serve_script.py`:

```python
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "serve.py"


def load_serve_script():
    spec = importlib.util.spec_from_file_location("serve_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_serve_binds_only_to_loopback_on_port_8000_by_default():
    module = load_serve_script()
    assert module.HOST == "127.0.0.1"
    args = module.build_parser().parse_args([])
    assert args.port == 8000
    assert args.runs_dir.name == "runs"
```

- [ ] **Step 2: Run and expect FAIL**

Run: `uv run pytest tests/unit/test_serve_script.py -v`
Expected: `FileNotFoundError` for `scripts/serve.py`.

- [ ] **Step 3: Write the script**

Create `scripts/serve.py`:

```python
"""Serve the read-only trace API on 127.0.0.1: one process, no model loaded (ADR-0012).

Usage:
    uv run python scripts/serve.py [--runs-dir PATH] [--port 8000]

The web app reaches it through the Next.js rewrite /api/:path* (web/next.config.ts).
"""

import argparse
from pathlib import Path

import uvicorn

from dllm_planners.api.app import DEFAULT_RUNS_DIR, create_app

HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    # One process: the default of a single worker. The app object is passed directly, so
    # uvicorn runs no more than one copy of it.
    uvicorn.run(create_app(args.runs_dir), host=HOST, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run and expect PASS**

Run: `uv run pytest tests/unit/test_serve_script.py -v`
Expected: 1 passed.

- [ ] **Step 5: Smoke check (no server left running)**

Run: `uv run python scripts/serve.py --help`
Expected: usage text with `--runs-dir` and `--port`; the command exits.

- [ ] **Step 6: Lint and full suite**

Run: `uv run ruff format scripts/serve.py tests/unit/test_serve_script.py && uv run ruff check --fix . && uv run ruff check . && uv run pytest -q`
Expected: clean.

- [ ] **Step 7: Commit**

```bash
cd /c/dev/dllm-planners && git add scripts/serve.py tests/unit/test_serve_script.py && git commit -m "feat(api): add serve script bound to loopback"
```

### Task 10: Web config (no static export, API rewrite, test script)

**Files:**
- Modify: `web/next.config.ts` (full replacement)
- Modify: `web/tsconfig.json`
- Modify: `web/package.json` (scripts only)

Rationale, cited from the bundled docs: rewrites "act as a URL proxy and mask the destination path" (`web/node_modules/next/dist/docs/01-app/03-api-reference/05-config/01-next-config-js/rewrites.md`); a static export cannot rewrite (ADR-0012, `web/AGENTS.md`). `output: "export"` and `images.unoptimized` were needed only for the export; no page uses `next/image`.

- [ ] **Step 1: Replace next.config.ts**

Replace the whole content of `web/next.config.ts` with:

```ts
import type { NextConfig } from "next";

// Same default as src/lib/api/client.ts (DEFAULT_API_ORIGIN). Next reads this file at build time.
const API_ORIGIN = process.env.DLLM_API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_ORIGIN}/api/:path*` }];
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
```

- [ ] **Step 2: Allow .ts import specifiers in tsconfig**

In `web/tsconfig.json`, replace

```json
    "noEmit": true,
```

with

```json
    "noEmit": true,
    "allowImportingTsExtensions": true,
```

- [ ] **Step 3: Add the scripts**

In `web/package.json`, replace the `"scripts"` block

```json
  "scripts": {
    "dev": "next dev",
    "build": "next build",
    "start": "next start",
    "lint": "eslint"
  },
```

with

```json
  "scripts": {
    "dev": "next dev",
    "build": "next build",
    "start": "next start",
    "lint": "eslint",
    "test": "node --test \"src/**/*.test.ts\"",
    "gen:types": "openapi-typescript openapi.json -o src/lib/api/schema.d.ts",
    "check:types": "node scripts/check-types.mjs"
  },
```

- [ ] **Step 4: Verify the scripts resolve**

Run: `pnpm --dir web test`
Expected: passes with "no tests" for `src/**/*.test.ts` (or at least exits 0). If the glob matches nothing, Node 24 exits 1 with "Could not find"; in that case this step is expected to fail until Task 12 adds the first test file. Record the outcome.

Run: `pnpm --dir web lint` → no errors.
Run: `pnpm --dir web build` → build succeeds, and the output lists the rewrite (no `output: export` warning).

- [ ] **Step 5: Commit**

```bash
cd /c/dev/dllm-planners && git add web/next.config.ts web/tsconfig.json web/package.json && git commit -m "build(web): drop static export and proxy the api"
```

---

### Task 11: Generated API types and the drift check

**Files:**
- Create: `web/src/lib/api/schema.d.ts` (generated)
- Create: `web/scripts/check-types.mjs`

- [ ] **Step 1: Generate the types**

Run: `pnpm --dir web gen:types`
Expected: `src/lib/api/schema.d.ts` written, containing `export interface components` with `schemas` including `Manifest`, `StepRow`, `SampleBundle`, `CompareResponse`, `GroupSummary`.

Run: `grep -c "SampleBundle\|CompareResponse\|GroupSummary\|StepRow" web/src/lib/api/schema.d.ts`
Expected: a number ≥ 4.

- [ ] **Step 2: Write the drift check**

Create `web/scripts/check-types.mjs`:

```js
// Regenerates the API types in memory from web/openapi.json and fails when the committed
// src/lib/api/schema.d.ts differs (drift test 3 of the plan). Line endings are normalised, so a
// Windows checkout with CRLF compares equal. Generated output is produced by the same library
// function the CLI uses (openapi-typescript 7.13: COMMENT_HEADER + astToString), verified equal.
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import openapiTS, { astToString, COMMENT_HEADER } from "openapi-typescript";

const SCHEMA = fileURLToPath(new URL("../openapi.json", import.meta.url));
const TARGET = fileURLToPath(new URL("../src/lib/api/schema.d.ts", import.meta.url));

const normalize = (text) => text.replace(/\r\n/g, "\n");

const schema = JSON.parse(await readFile(SCHEMA, "utf8"));
const generated = COMMENT_HEADER + astToString(await openapiTS(schema));
const committed = await readFile(TARGET, "utf8");

if (normalize(generated) !== normalize(committed)) {
  console.error(
    "src/lib/api/schema.d.ts is out of date with openapi.json. Run: pnpm --dir web gen:types",
  );
  process.exit(1);
}
console.log("API types are up to date.");
```

- [ ] **Step 3: Run the check**

Run: `pnpm --dir web check:types`
Expected: `API types are up to date.` and exit 0.

Then prove the check bites: append a line `// drift` to `web/src/lib/api/schema.d.ts`, run `pnpm --dir web check:types`, expect exit 1 with the message; then remove that line again (`sed -i '/^\/\/ drift$/d' web/src/lib/api/schema.d.ts`) and re-run the check, expecting success.

- [ ] **Step 4: Lint**

Run: `pnpm --dir web lint`
Expected: no errors. If ESLint flags `web/scripts/check-types.mjs`, fix the file; do not add an ignore comment.

- [ ] **Step 5: Commit**

```bash
cd /c/dev/dllm-planners && git add web/src/lib/api/schema.d.ts web/scripts/check-types.mjs && git commit -m "build(web): generate api types and add the drift check"
```

### Task 12: Typed API client and formatting helpers

**Files:**
- Create: `web/src/lib/api/client.ts`
- Create: `web/src/lib/api/client.test.ts`
- Create: `web/src/lib/format.ts`
- Create: `web/src/lib/format.test.ts`

- [ ] **Step 1: Write the failing tests**

Create `web/src/lib/api/client.test.ts`:

```ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { ApiError, createApiClient, load } from "./client.ts";

const BASE = "http://api.test";

function fakeFetch(status: number, body: unknown) {
  const calls: { url: string; init?: RequestInit }[] = [];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    return new Response(JSON.stringify(body), {
      status,
      headers: { "content-type": "application/json" },
    });
  };
  return { calls, fetchImpl };
}

test("lists runs from the base url without caching", async () => {
  const { calls, fetchImpl } = fakeFetch(200, []);
  const client = createApiClient(BASE, fetchImpl);
  assert.deepEqual(await client.listRuns(), []);
  assert.equal(calls[0].url, `${BASE}/api/runs`);
  assert.equal(calls[0].init?.cache, "no-store");
});

test("sample paths encode their ids", async () => {
  const { calls, fetchImpl } = fakeFetch(200, {});
  await createApiClient(BASE, fetchImpl).getSample("run/one", "s0");
  assert.equal(calls[0].url, `${BASE}/api/runs/run%2Fone/samples/s0`);
});

test("compare joins the run ids with a comma inside one parameter", async () => {
  const { calls, fetchImpl } = fakeFetch(200, { runs: [], differing: [] });
  await createApiClient(BASE, fetchImpl).compare(["a", "b"]);
  assert.equal(calls[0].url, `${BASE}/api/compare?run_ids=a%2Cb`);
});

test("a non-2xx response throws an ApiError with its status", async () => {
  const { fetchImpl } = fakeFetch(422, { detail: "invalid run id" });
  await assert.rejects(createApiClient(BASE, fetchImpl).listGroups(), (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, 422);
    return true;
  });
});

test("load() turns an ApiError into a failed result that keeps the status", async () => {
  const { fetchImpl } = fakeFetch(404, { detail: "not found" });
  const client = createApiClient(BASE, fetchImpl);
  const result = await load(() => client.getSample("x", "s0"));
  assert.equal(result.ok, false);
  if (!result.ok) assert.equal(result.status, 404);
});

test("load() reports a network failure with a null status", async () => {
  const offline = async () => {
    throw new TypeError("fetch failed");
  };
  const result = await load(() => createApiClient(BASE, offline).listRuns());
  assert.equal(result.ok, false);
  if (!result.ok) assert.equal(result.status, null);
});
```

Create `web/src/lib/format.test.ts`:

```ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { formatDecimal, formatInt, formatPercent, formatSeconds, shortRevision } from "./format.ts";

test("integers print without decimals", () => {
  assert.equal(formatInt(0), "0");
  assert.equal(formatInt(7), "7");
});

test("seconds print with two decimals in Spanish notation", () => {
  assert.ok(formatSeconds(1.5).includes("1,50"), formatSeconds(1.5));
  assert.ok(formatSeconds(1.5).endsWith(" s"));
});

test("percentages print with one decimal", () => {
  assert.ok(formatPercent(0.5).includes("50,0"), formatPercent(0.5));
});

test("decimals print with three places", () => {
  assert.ok(formatDecimal(0.12345).includes("0,123"), formatDecimal(0.12345));
});

test("a revision shows its first eight characters", () => {
  assert.equal(shortRevision("c8d24a3f4adaeef46881b450e1bf7d1005203bd7"), "c8d24a3f");
});
```

- [ ] **Step 2: Run and expect FAIL**

Run: `pnpm --dir web test`
Expected: `Cannot find module './client.ts'` (or similar) and the same for `format.ts`; the run exits 1.

- [ ] **Step 3: Write the client**

Create `web/src/lib/api/client.ts`:

```ts
import type { components } from "./schema";

export type RunSummary = components["schemas"]["RunSummary"];
export type GroupSummary = components["schemas"]["GroupSummary"];
export type CompareResponse = components["schemas"]["CompareResponse"];
export type CompareRow = components["schemas"]["CompareRow"];
export type Manifest = components["schemas"]["Manifest"];
export type SampleBundle = components["schemas"]["SampleBundle"];
export type SampleResult = components["schemas"]["SampleResult"];
export type StepRow = components["schemas"]["StepRow"];
export type TokenRow = components["schemas"]["TokenRow"];
export type Totals = components["schemas"]["Totals"];
export type Summary = components["schemas"]["Summary"];

// Same default as next.config.ts (API_ORIGIN). Used only by Server Components.
export const DEFAULT_API_ORIGIN = "http://127.0.0.1:8000";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export type FetchLike = (url: string, init?: RequestInit) => Promise<Response>;

export function createApiClient(
  baseUrl: string,
  fetchImpl: FetchLike = (url, init) => fetch(url, init),
) {
  async function get<T>(path: string): Promise<T> {
    const response = await fetchImpl(`${baseUrl}${path}`, { cache: "no-store" });
    if (!response.ok) {
      const detail = await response.text();
      throw new ApiError(response.status, `${path}: HTTP ${response.status} ${detail}`);
    }
    return (await response.json()) as T;
  }

  return {
    listRuns: () => get<RunSummary[]>("/api/runs"),
    listGroups: () => get<GroupSummary[]>("/api/groups"),
    getSample: (runId: string, sampleId: string) =>
      get<SampleBundle>(
        `/api/runs/${encodeURIComponent(runId)}/samples/${encodeURIComponent(sampleId)}`,
      ),
    compare: (runIds: readonly string[]) =>
      get<CompareResponse>(`/api/compare?run_ids=${encodeURIComponent(runIds.join(","))}`),
  };
}

export type ApiClient = ReturnType<typeof createApiClient>;

/** For Server Components: absolute URL, because a relative URL has no origin on the server. */
export function apiForServer(): ApiClient {
  return createApiClient(process.env.DLLM_API_URL ?? DEFAULT_API_ORIGIN);
}

/** For browser code: relative URLs, which the Next.js rewrite sends to the API. */
export function apiForBrowser(): ApiClient {
  return createApiClient("");
}

export type Loaded<T> =
  | { ok: true; data: T }
  | { ok: false; status: number | null; message: string };

/** Runs a request and returns a result instead of throwing. `status` is null when the API was
 * not reachable at all. */
export async function load<T>(request: () => Promise<T>): Promise<Loaded<T>> {
  try {
    return { ok: true, data: await request() };
  } catch (error) {
    if (error instanceof ApiError) {
      return { ok: false, status: error.status, message: error.message };
    }
    return { ok: false, status: null, message: error instanceof Error ? error.message : String(error) };
  }
}
```

- [ ] **Step 4: Write the formatting helpers**

Create `web/src/lib/format.ts`:

```ts
// Spanish (Argentina) number formats. Interface copy is Spanish (PRODUCT.md, Brand Commitments).
const INTEGER = new Intl.NumberFormat("es-AR", { maximumFractionDigits: 0 });
const SECONDS = new Intl.NumberFormat("es-AR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const PERCENT = new Intl.NumberFormat("es-AR", {
  style: "percent",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});
const DECIMAL = new Intl.NumberFormat("es-AR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });

export function formatInt(value: number): string {
  return INTEGER.format(value);
}

export function formatSeconds(value: number): string {
  return `${SECONDS.format(value)} s`;
}

/** `value` is a fraction in [0, 1]. */
export function formatPercent(value: number): string {
  return PERCENT.format(value);
}

export function formatDecimal(value: number): string {
  return DECIMAL.format(value);
}

export function shortRevision(revision: string): string {
  return revision.slice(0, 8);
}
```

- [ ] **Step 5: Run and expect PASS**

Run: `pnpm --dir web test`
Expected: all tests pass.

- [ ] **Step 6: Lint**

Run: `pnpm --dir web lint`
Expected: no errors. If `process.env` triggers a lint rule, keep the code and report the rule name; do not disable it silently.

- [ ] **Step 7: Commit**

```bash
cd /c/dev/dllm-planners && git add web/src/lib/api/client.ts web/src/lib/api/client.test.ts web/src/lib/format.ts web/src/lib/format.test.ts && git commit -m "feat(web): typed api client and formatting helpers"
```

### Task 13: Pure trace logic (reveal index, segments, decisions, planner, compare metrics)

These modules hold the logic that the viewer and the comparator share. They import only types from the API client, so the node test runner loads them without React. They never fetch, never read the DOM.

**Files:**
- Create: `web/src/lib/trace/canvas.ts`, `web/src/lib/trace/canvas.test.ts`
- Create: `web/src/lib/trace/segments.ts`, `web/src/lib/trace/segments.test.ts`
- Create: `web/src/lib/trace/decision.ts`, `web/src/lib/trace/decision.test.ts`
- Create: `web/src/lib/trace/planner.ts`, `web/src/lib/trace/planner.test.ts`
- Create: `web/src/lib/compare/metrics.ts`, `web/src/lib/compare/metrics.test.ts`

- [ ] **Step 1: Write the failing tests for canvas and segments**

Create `web/src/lib/trace/canvas.test.ts`:

```ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { clampFwd, lastFwd, normalizedHeights, revealIndex } from "./canvas.ts";

// Fixture: position 11 is not revealed until a later forward (a lazily opened block); position 13
// is a forced reveal at a commit forward; position 40 lies past the stop and is not in the output.
const steps = [
  { fwd: 0, chosen: [10], tok: [1] },
  { fwd: 1, chosen: [12], tok: [2] },
  { fwd: 2, chosen: [13], tok: [3] },
  { fwd: 3, chosen: [40], tok: [30] },
];

test("the reveal index maps each position to the forward and token that revealed it", () => {
  const index = revealIndex(steps);
  assert.deepEqual(index.get(10), { fwd: 0, id: 1 });
  assert.deepEqual(index.get(13), { fwd: 2, id: 3 });
});

test("a position that no forward has revealed yet is absent", () => {
  assert.equal(revealIndex(steps).get(11), undefined);
});

test("a position revealed twice is a contract violation", () => {
  const twice = [
    { fwd: 0, chosen: [5], tok: [1] },
    { fwd: 1, chosen: [5], tok: [2] },
  ];
  assert.throws(() => revealIndex(twice), /revealed twice/);
});

test("the last forward is the largest fwd, and zero when there are no steps", () => {
  assert.equal(lastFwd(steps), 3);
  assert.equal(lastFwd([]), 0);
});

test("a shorter run is clamped to its last forward", () => {
  assert.equal(clampFwd(10, 3), 3);
  assert.equal(clampFwd(-1, 3), 0);
  assert.equal(clampFwd(2, 3), 2);
});

test("tick heights are relative to the largest count", () => {
  assert.deepEqual(normalizedHeights([2, 4, 0]), [0.5, 1, 0]);
  assert.deepEqual(normalizedHeights([0, 0]), [0, 0]);
});
```

Create `web/src/lib/trace/segments.test.ts`:

```ts
import { test } from "node:test";
import assert from "node:assert/strict";
import type { TokenRow } from "../api/client.ts";
import { renderSegments, tokenText } from "./segments.ts";

function token(pos: number, id: number, span: [number, number] | null, word: number | null): TokenRow {
  return {
    pos,
    id,
    piece: `raw${id}`,
    reveal_fwd: 0,
    reveal_group: null,
    reveal_unit: 0,
    conf: 0.5,
    rank: 0,
    forced: false,
    word_id_true: word,
    is_word_start_true: false,
    char_span: span,
  };
}

const OUTPUT = "abcdXYZ";
const tokens = [
  token(10, 1, [0, 2], 0), // "ab", revealed at fwd 0
  token(11, 2, [2, 4], 0), // "cd", same word as pos 10, revealed at fwd 2
  token(12, 3, [4, 5], 0), // "X", same word and same forward as pos 11
  token(13, 4, [5, 7], 1), // "YZ", another word, same forward
];
const reveals = new Map([
  [10, { fwd: 0, id: 1 }],
  [11, { fwd: 2, id: 2 }],
  [12, { fwd: 2, id: 3 }],
  [13, { fwd: 2, id: 4 }],
  [40, { fwd: 3, id: 30 }], // past the output: never rendered
]);

test("at the first forward only the first token is visible and fresh", () => {
  const segments = renderSegments({ tokens, reveals, fwd: 0, outputText: OUTPUT, idDisplay: {} });
  assert.deepEqual(segments, [
    { kind: "text", pos: 10, text: "ab", fresh: true },
    { kind: "mask", pos: 11 },
    { kind: "mask", pos: 12 },
    { kind: "mask", pos: 13 },
  ]);
});

test("pieces revealed together inside one word form one co-run; others stay separate", () => {
  const segments = renderSegments({ tokens, reveals, fwd: 2, outputText: OUTPUT, idDisplay: {} });
  assert.deepEqual(segments, [
    { kind: "text", pos: 10, text: "ab", fresh: false },
    {
      kind: "co-run",
      runId: 0,
      pieces: [
        { pos: 11, text: "cd", fresh: true },
        { pos: 12, text: "X", fresh: true },
      ],
    },
    { kind: "text", pos: 13, text: "YZ", fresh: true },
  ]);
});

test("tokens past the output are ignored even when the steps reveal them", () => {
  const segments = renderSegments({ tokens, reveals, fwd: 3, outputText: OUTPUT, idDisplay: {} });
  assert.equal(segments.length, 3);
});

test("a token without a word id is never grouped", () => {
  const loose = [token(10, 1, [0, 2], null), token(11, 2, [2, 4], null)];
  const both = new Map([
    [10, { fwd: 0, id: 1 }],
    [11, { fwd: 0, id: 2 }],
  ]);
  const segments = renderSegments({ tokens: loose, reveals: both, fwd: 0, outputText: OUTPUT, idDisplay: {} });
  assert.deepEqual(
    segments.map((segment) => segment.kind),
    ["text", "text"],
  );
});

test("a token without a char span shows the display text of its id, never the raw piece", () => {
  assert.equal(tokenText(token(10, 4, null, null), { outputText: OUTPUT, idDisplay: { "4": "!" } }), "!");
  assert.equal(tokenText(token(10, 4, null, null), { outputText: OUTPUT, idDisplay: {} }), "");
});
```

- [ ] **Step 2: Write the failing tests for decision, planner and metrics**

Create `web/src/lib/trace/decision.test.ts`:

```ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { candidateRows, chosenReasons, topChoices, whyLabel } from "./decision.ts";

const step = {
  cand: [7, 9, 4],
  conf: [0.2, 0.9, 0.5],
  top_ids: [
    [11, 12],
    [21, 22],
    [31, 32],
  ],
  top_p: [
    [0.2, 0.1],
    [0.9, 0.05],
    [0.5, 0.3],
  ],
  chosen: [9, 4],
  why: ["gt_tau", "forced:commit_argmax"],
};

test("candidates are sorted by confidence and their predicted token is the top-1 id", () => {
  const rows = candidateRows(step);
  assert.deepEqual(
    rows.map((row) => row.pos),
    [9, 4, 7],
  );
  assert.equal(rows[0].topId, 21);
  assert.equal(rows[0].chosen, true);
  assert.equal(rows[2].chosen, false);
});

test("the top-5 of a candidate carry their probabilities and display text", () => {
  assert.deepEqual(topChoices(step, 1, { "21": "hola" }), [
    { id: 21, text: "hola", p: 0.9 },
    { id: 22, text: "", p: 0.05 },
  ]);
});

test("reasons carry their Spanish labels and the forced flag", () => {
  assert.deepEqual(chosenReasons(step), [
    { pos: 9, reason: "gt_tau", label: "confianza > τ", forced: false },
    {
      pos: 4,
      reason: "forced:commit_argmax",
      label: "argmax forzado al cerrar bloque",
      forced: true,
    },
  ]);
});

test("a reason the labels do not know is shown as it is", () => {
  assert.equal(whyLabel("new_rule"), "new_rule");
});
```

Create `web/src/lib/trace/planner.test.ts`:

```ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { describeRegime, thresholdOf } from "./planner.ts";

test("the threshold of a threshold planner is its tau, and null for other planners", () => {
  assert.equal(thresholdOf({ tau: 0.9 }), 0.9);
  assert.equal(thresholdOf({ k: 2 }), null);
});

test("the regime line lists steps, block size and the canvas length", () => {
  assert.equal(
    describeRegime({ steps: 128, block_size: 32, max_new_tokens: 128 }),
    "128 pasos · bloques de 32 · 128 tokens máx.",
  );
  assert.equal(describeRegime({}), "régimen sin datos");
});
```

Create `web/src/lib/compare/metrics.test.ts`:

```ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { COMPARE_ROWS, bestIndices, formatMetric } from "./metrics.ts";
import { formatDecimal, formatInt } from "../format.ts";

test("the best value is the smallest for lower-is-better rows", () => {
  assert.deepEqual(bestIndices([3, 1, 2], "lower"), [1]);
});

test("the best value is the largest for higher-is-better rows", () => {
  assert.deepEqual(bestIndices([3, 1, 2], "higher"), [0]);
});

test("ties share the best", () => {
  assert.deepEqual(bestIndices([2, 2, 5], "lower"), [0, 1]);
});

test("nothing is best when every value is equal, when there is one value, or for neutral rows", () => {
  assert.deepEqual(bestIndices([4, 4], "lower"), []);
  assert.deepEqual(bestIndices([null, 4], "lower"), []);
  assert.deepEqual(bestIndices([1, 2], "none"), []);
});

test("missing values are ignored when choosing the best", () => {
  assert.deepEqual(bestIndices([null, 4, 6], "lower"), [1]);
});

test("metric keys are unique", () => {
  const keys = COMPARE_ROWS.map((row) => row.key);
  assert.equal(new Set(keys).size, keys.length);
});

test("counts print as integers and rates as three decimals", () => {
  assert.equal(formatMetric("nfe_total", 1234), formatInt(1234));
  assert.equal(formatMetric("wall_s", 1.5), formatDecimal(1.5));
});
```

- [ ] **Step 3: Run and expect FAIL**

Run: `pnpm --dir web test`
Expected: the new suites fail with `Cannot find module './canvas.ts'` and the like; the Task 12 suites still pass.

- [ ] **Step 4: Write the canvas and segments modules**

Create `web/src/lib/trace/canvas.ts`:

```ts
import type { StepRow } from "../api/client.ts";

export type Reveal = { fwd: number; id: number };
export type StepSlice = Pick<StepRow, "fwd" | "chosen" | "tok">;

/**
 * Position -> the forward that revealed it and the token it got. Built from `steps` (the authority
 * for what was revealed when), so lazily opened blocks, forced commit reveals and positions past
 * the first stop all come out as the decode produced them. A position revealed twice is a
 * contract violation and throws.
 */
export function revealIndex(steps: readonly StepSlice[]): Map<number, Reveal> {
  const index = new Map<number, Reveal>();
  for (const step of steps) {
    step.chosen.forEach((pos, j) => {
      if (index.has(pos)) throw new Error(`position ${pos} revealed twice (forward ${step.fwd})`);
      index.set(pos, { fwd: step.fwd, id: step.tok[j] });
    });
  }
  return index;
}

export function lastFwd(steps: readonly Pick<StepRow, "fwd">[]): number {
  return steps.reduce((max, step) => Math.max(max, step.fwd), 0);
}

/** A forward index for a run whose last forward is `last`: never below 0, never above `last`. */
export function clampFwd(fwd: number, last: number): number {
  return Math.min(Math.max(0, fwd), Math.max(0, last));
}

/** Counts divided by the largest count: the heights of the timeline ticks, in [0, 1]. */
export function normalizedHeights(counts: readonly number[]): number[] {
  const max = Math.max(0, ...counts);
  return counts.map((count) => (max === 0 ? 0 : count / max));
}
```

Create `web/src/lib/trace/segments.ts`:

```ts
import type { TokenRow } from "../api/client.ts";
import type { Reveal } from "./canvas.ts";

export type Piece = { pos: number; text: string; fresh: boolean };
export type Segment =
  | { kind: "mask"; pos: number }
  | { kind: "text"; pos: number; text: string; fresh: boolean }
  | { kind: "co-run"; runId: number; pieces: Piece[] };

export type RenderInput = {
  tokens: readonly TokenRow[];
  reveals: ReadonlyMap<number, Reveal>;
  fwd: number;
  outputText: string;
  idDisplay: Readonly<Record<string, string>>;
};

type Visible = { pos: number; wordId: number | null; revealFwd: number | null; text: string };

/**
 * Text of one output token: the slice of output_text given by its char span. Without a span, the
 * display text of its id. The raw piece is never shown as text (web/AGENTS.md: piece logic lives
 * in Python, and byte-level pieces such as "Ġ" are not text).
 */
export function tokenText(
  token: Pick<TokenRow, "id" | "char_span">,
  input: Pick<RenderInput, "outputText" | "idDisplay">,
): string {
  const span = token.char_span ?? null;
  if (span !== null) return input.outputText.slice(span[0], span[1]);
  return input.idDisplay[String(token.id)] ?? "";
}

function visibleAt(token: TokenRow, input: RenderInput): Visible {
  const reveal = input.reveals.get(token.pos);
  const revealFwd = reveal !== undefined && reveal.fwd <= input.fwd ? reveal.fwd : null;
  return {
    pos: token.pos,
    wordId: token.word_id_true ?? null,
    revealFwd,
    text: revealFwd === null ? "" : tokenText(token, input),
  };
}

/** Two adjacent visible pieces are one co-run when they belong to the same true word and were
 * revealed by the same forward (the H-001 measurement, not a definition of a broken word). */
function coRevealed(a: Visible, b: Visible): boolean {
  return (
    a.revealFwd !== null &&
    b.revealFwd !== null &&
    a.revealFwd === b.revealFwd &&
    a.wordId !== null &&
    a.wordId === b.wordId
  );
}

/**
 * The canvas at forward `fwd`, in output order. Tokens come from the result (they carry the
 * text and word ids); reveals come from the steps. Output tokens not revealed yet are masks.
 */
export function renderSegments(input: RenderInput): Segment[] {
  const visible = input.tokens.map((token) => visibleAt(token, input));
  const segments: Segment[] = [];
  let runId = 0;
  let i = 0;
  while (i < visible.length) {
    const head = visible[i];
    if (head.revealFwd === null) {
      segments.push({ kind: "mask", pos: head.pos });
      i += 1;
      continue;
    }
    let end = i + 1;
    while (end < visible.length && coRevealed(visible[end - 1], visible[end])) end += 1;
    const group = visible.slice(i, end);
    if (group.length === 1) {
      segments.push({
        kind: "text",
        pos: head.pos,
        text: head.text,
        fresh: head.revealFwd === input.fwd,
      });
    } else {
      segments.push({
        kind: "co-run",
        runId,
        pieces: group.map((piece) => ({
          pos: piece.pos,
          text: piece.text,
          fresh: piece.revealFwd === input.fwd,
        })),
      });
      runId += 1;
    }
    i = end;
  }
  return segments;
}
```

- [ ] **Step 5: Write the decision, planner and metrics modules**

Create `web/src/lib/trace/decision.ts`:

```ts
import type { StepRow } from "../api/client.ts";

export type CandidateRow = {
  index: number;
  pos: number;
  conf: number;
  topId: number;
  chosen: boolean;
};
export type TopChoice = { id: number; text: string; p: number };
export type ChosenReason = { pos: number; reason: string; label: string; forced: boolean };
type Candidates = Pick<StepRow, "cand" | "conf" | "top_ids" | "chosen">;

// Labels for the `why` reasons (trace/0). Reasons come from the planners and the adapters
// (src/dllm_planners/decoding/planners/count.py, decoding/types.py).
const LABELS: Readonly<Record<string, string>> = {
  topk: "top-k",
  gt_tau: "confianza > τ",
  forced_min: "mínimo forzado (ninguna supera τ)",
  "forced:commit_argmax": "argmax forzado al cerrar bloque",
  "forced:prefill_argmax": "argmax forzado en prefill",
};

export function whyLabel(reason: string): string {
  return LABELS[reason] ?? reason;
}

/** Mirrors decoding.types.is_forced: adapter-forced reveals only (the `forced:` prefix). */
export function isForcedReason(reason: string): boolean {
  return reason.startsWith("forced:");
}

/** Candidates of one forward, most confident first. A candidate's predicted token is the top-1
 * id of its top-k list (the argmax the adapter reports). */
export function candidateRows(step: Candidates): CandidateRow[] {
  const rows = step.cand.map((pos, index) => ({
    index,
    pos,
    conf: step.conf[index],
    topId: step.top_ids[index][0],
    chosen: step.chosen.includes(pos),
  }));
  return rows.sort((a, b) => b.conf - a.conf || a.pos - b.pos);
}

/** Top-k of the candidate at `index` (its position in `cand`), with display text per id. */
export function topChoices(
  step: Pick<StepRow, "top_ids" | "top_p">,
  index: number,
  idDisplay: Readonly<Record<string, string>>,
): TopChoice[] {
  return step.top_ids[index].map((id, k) => ({
    id,
    text: idDisplay[String(id)] ?? "",
    p: step.top_p[index][k],
  }));
}

export function chosenReasons(step: Pick<StepRow, "chosen" | "why">): ChosenReason[] {
  return step.chosen.map((pos, j) => {
    const reason = step.why[j];
    return { pos, reason, label: whyLabel(reason), forced: isForcedReason(reason) };
  });
}
```

Create `web/src/lib/trace/planner.ts`:

```ts
/** The threshold (tau) of a threshold planner, read from manifest.planner.count.params. */
export function thresholdOf(params: Readonly<Record<string, unknown>>): number | null {
  const tau = params.tau;
  return typeof tau === "number" && Number.isFinite(tau) ? tau : null;
}

/** One line of the regime: steps, block size and canvas length, whichever the run recorded. */
export function describeRegime(regime: Readonly<Record<string, unknown>>): string {
  const parts: string[] = [];
  if (typeof regime.steps === "number") parts.push(`${regime.steps} pasos`);
  if (typeof regime.block_size === "number") parts.push(`bloques de ${regime.block_size}`);
  if (typeof regime.max_new_tokens === "number") {
    parts.push(`${regime.max_new_tokens} tokens máx.`);
  }
  return parts.length > 0 ? parts.join(" · ") : "régimen sin datos";
}
```

Create `web/src/lib/compare/metrics.ts`:

```ts
import type { CompareRow } from "../api/client.ts";
import { formatDecimal, formatInt } from "../format.ts";

export type Direction = "lower" | "higher" | "none";
export type MetricRow = {
  key: string;
  label: string;
  direction: Direction;
  read: (row: CompareRow) => number | null;
};

/** Rows of the telemetry table. `direction` says which value is best; "none" never highlights. */
export const COMPARE_ROWS: readonly MetricRow[] = [
  { key: "nfe_total", label: "Forwards (NFE)", direction: "lower", read: (r) => r.totals.nfe_total },
  {
    key: "nfe_per_token",
    label: "Forwards por token",
    direction: "lower",
    read: (r) => r.totals.nfe_per_token,
  },
  { key: "wall_s", label: "Tiempo de pared (s)", direction: "lower", read: (r) => r.totals.wall_s },
  {
    key: "n_generated",
    label: "Tokens generados",
    direction: "none",
    read: (r) => r.totals.n_generated,
  },
  { key: "words_out", label: "Palabras", direction: "none", read: (r) => r.totals.words_out ?? null },
  {
    key: "forced_reveals",
    label: "Reveals forzados",
    direction: "lower",
    read: (r) => r.summary.forced_reveals,
  },
  {
    key: "mean_chosen_conf",
    label: "Confianza media (contenido)",
    direction: "higher",
    read: (r) => r.summary.mean_chosen_conf,
  },
  {
    key: "content_tokens",
    label: "Tokens de contenido",
    direction: "none",
    read: (r) => r.summary.content_tokens,
  },
];

/** Indices of the best values. Missing values are ignored; no best when fewer than two values
 * are present or when they are all equal. */
export function bestIndices(values: readonly (number | null)[], direction: Direction): number[] {
  if (direction === "none") return [];
  const present = values.flatMap((value, index) => (value === null ? [] : [{ value, index }]));
  if (present.length < 2) return [];
  const numbers = present.map((entry) => entry.value);
  if (Math.min(...numbers) === Math.max(...numbers)) return [];
  const target = direction === "lower" ? Math.min(...numbers) : Math.max(...numbers);
  return present.filter((entry) => entry.value === target).map((entry) => entry.index);
}

const DECIMAL_KEYS = new Set(["nfe_per_token", "wall_s", "mean_chosen_conf"]);

export function formatMetric(key: string, value: number): string {
  return DECIMAL_KEYS.has(key) ? formatDecimal(value) : formatInt(value);
}
```

- [ ] **Step 6: Run and expect PASS**

Run: `pnpm --dir web test`
Expected: all suites pass (Task 12 and Task 13).

- [ ] **Step 7: Lint**

Run: `pnpm --dir web lint`
Expected: no errors.

- [ ] **Step 8: Commit**

```bash
cd /c/dev/dllm-planners && git add web/src/lib/trace/canvas.ts web/src/lib/trace/canvas.test.ts web/src/lib/trace/segments.ts web/src/lib/trace/segments.test.ts web/src/lib/trace/decision.ts web/src/lib/trace/decision.test.ts web/src/lib/trace/planner.ts web/src/lib/trace/planner.test.ts web/src/lib/compare/metrics.ts web/src/lib/compare/metrics.test.ts && git commit -m "feat(web): pure trace logic (canvas, segments, decisions, planner, compare metrics)"
```

### Task 14: Design tokens, nebula ground, shell, sidebar, and the contrast test

**Files:**
- Modify: `web/src/app/globals.css` (full replacement)
- Modify: `web/src/app/layout.tsx` (edits listed in Step 2)
- Create: `web/src/components/shell/Sidebar.tsx`
- Create: `web/src/components/shell/Notice.tsx`
- Create: `web/src/components/shell/LoadFailure.tsx`
- Create: `web/src/lib/theme/contrast.test.ts`

Direction (the "Dirección visual" section of `vault/10-research/investigations/2026-10-20-trace-viewer-design.md`): aubergine ground, violet nebula from layered radial gradients on a fixed pseudo-element, grain from an SVG `feTurbulence` tile, glass only on the big surfaces, OKLCH neutrals that share the violet hue, violet as the only saturated primary.

- [ ] **Step 1: Write the failing contrast test**

Create `web/src/lib/theme/contrast.test.ts`:

```ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const css = readFileSync(fileURLToPath(new URL("../../app/globals.css", import.meta.url)), "utf8");

type Oklch = { l: number; c: number; h: number };

/** A solid `--name: oklch(L% C H);` token from globals.css. */
function token(name: string): Oklch {
  const match = css.match(new RegExp(`--${name}:\\s*oklch\\(([\\d.]+)% ([\\d.]+) ([\\d.]+)\\);`));
  assert.ok(match, `--${name} must be a solid oklch() token in globals.css`);
  return { l: Number(match[1]) / 100, c: Number(match[2]), h: Number(match[3]) };
}

/** OKLCH -> linear sRGB, clipped to [0, 1]. Matrices from Björn Ottosson's OKLab reference. */
function linearSrgb({ l, c, h }: Oklch): [number, number, number] {
  const a = c * Math.cos((h * Math.PI) / 180);
  const b = c * Math.sin((h * Math.PI) / 180);
  const lp = l + 0.3963377774 * a + 0.2158037573 * b;
  const mp = l - 0.1055613458 * a - 0.0638541728 * b;
  const sp = l - 0.0894841775 * a - 1.291485548 * b;
  const L = lp ** 3;
  const M = mp ** 3;
  const S = sp ** 3;
  const clip = (v: number) => Math.min(1, Math.max(0, v));
  return [
    clip(4.0767416621 * L - 3.3077115913 * M + 0.2309699292 * S),
    clip(-1.2684380046 * L + 2.6097574011 * M - 0.3413193965 * S),
    clip(-0.0041960863 * L - 0.7034186147 * M + 1.707614701 * S),
  ];
}

function luminance(color: Oklch): number {
  const [r, g, b] = linearSrgb(color);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG 2 contrast ratio. */
function contrast(foreground: Oklch, background: Oklch): number {
  const a = luminance(foreground);
  const b = luminance(background);
  const [light, dark] = a > b ? [a, b] : [b, a];
  return (light + 0.05) / (dark + 0.05);
}

test("body text and muted text meet WCAG AA (4.5:1) on both grounds", () => {
  for (const text of ["text", "text-muted"]) {
    for (const ground of ["ground", "ground-deep"]) {
      const ratio = contrast(token(text), token(ground));
      assert.ok(ratio >= 4.5, `--${text} on --${ground} is ${ratio.toFixed(2)}:1`);
    }
  }
});
```

- [ ] **Step 2: Run and expect FAIL**

Run: `pnpm --dir web test`
Expected: the contrast test fails on `--text must be a solid oklch() token` (the current globals.css has no such token).

- [ ] **Step 3: Replace globals.css**

Replace the whole content of `web/src/app/globals.css` with:

```css
@import "tailwindcss";

/* Tokens (OKLCH). Neutrals share the violet hue and differ in lightness. The accent is the only
   saturated primary action. Run colours share lightness and chroma (equal L and C). Text tokens
   are checked for WCAG AA in src/lib/theme/contrast.test.ts. */
:root {
  --ground: oklch(12% 0.035 300);
  --ground-deep: oklch(9% 0.03 300);
  --surface: oklch(20% 0.045 300 / 0.5);
  --surface-strong: oklch(24% 0.05 300 / 0.82);
  --hairline: oklch(80% 0.06 300 / 0.16);
  --text: oklch(95% 0.012 300);
  --text-muted: oklch(80% 0.035 300);
  --accent: oklch(72% 0.2 295);
  --accent-deep: oklch(60% 0.24 292);
  --amber: oklch(84% 0.16 80);
  --run-0: oklch(72% 0.2 295);
  --run-1: oklch(72% 0.2 215);
  --run-2: oklch(72% 0.2 10);
  --run-3: oklch(72% 0.2 130);
  --radius-panel: 28px;
  --radius-cell: 10px;
  --radius-pill: 999px;
  --font-sans: var(--font-geist-sans), ui-sans-serif, system-ui, sans-serif;
  --font-mono: var(--font-geist-mono), ui-monospace, monospace;
}

html {
  color-scheme: dark;
}

body {
  background: var(--ground-deep);
  color: var(--text);
  font-family: var(--font-sans);
}

/* Nebula: layered radial gradients on a fixed pseudo-element. Grain: an SVG turbulence tile. */
.app-ground {
  position: relative;
  isolation: isolate;
  min-height: 100dvh;
}

.app-ground::before {
  content: "";
  position: fixed;
  inset: 0;
  z-index: -2;
  pointer-events: none;
  background:
    radial-gradient(60% 55% at 14% 6%, oklch(44% 0.2 296 / 0.55), transparent 70%),
    radial-gradient(45% 40% at 58% 0%, oklch(36% 0.16 300 / 0.45), transparent 72%),
    radial-gradient(70% 60% at 100% 100%, oklch(24% 0.09 280 / 0.6), transparent 75%),
    var(--ground);
}

.app-ground::after {
  content: "";
  position: fixed;
  inset: 0;
  z-index: -1;
  pointer-events: none;
  opacity: 0.07;
  background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2' stitchTiles='stitch'/></filter><rect width='100%25' height='100%25' filter='url(%23n)'/></svg>");
}

.shell {
  display: grid;
  grid-template-columns: minmax(220px, 280px) minmax(0, 1fr);
  gap: 20px;
  padding: 20px;
  min-height: 100dvh;
}

.sidebar {
  display: flex;
  flex-direction: column;
  gap: 18px;
  padding: 8px 6px;
}

.sidebar ul {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 2px;
}

.sidebar a {
  display: block;
  padding: 6px 10px;
  border-radius: 12px;
  color: var(--text-muted);
  text-decoration: none;
}

.sidebar a:hover {
  background: oklch(100% 0 0 / 0.05);
  color: var(--text);
}

.sidebar a:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

.side-group {
  display: block;
  margin-top: 12px;
  font-size: 0.875rem;
  color: var(--text);
}

.sidebar-note {
  color: var(--text-muted);
  font-size: 0.875rem;
}

.stage {
  min-width: 0;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 600;
  color: var(--text);
  text-decoration: none;
}

.orb {
  flex: none;
  width: 22px;
  height: 22px;
  border-radius: 50%;
  background: radial-gradient(circle at 35% 30%, oklch(90% 0.08 295), var(--accent) 45%, var(--accent-deep) 80%);
  box-shadow: 0 0 24px oklch(65% 0.22 295 / 0.55);
}

.pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 8px 14px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--hairline);
  background: oklch(100% 0 0 / 0.04);
  color: var(--text);
  text-decoration: none;
  font-size: 0.875rem;
  transition: background-color 180ms cubic-bezier(0.23, 1, 0.32, 1);
}

.pill:hover {
  background: oklch(100% 0 0 / 0.08);
}

.pill:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

.pill:disabled {
  color: var(--text-muted);
  cursor: not-allowed;
}

.chip {
  display: inline-flex;
  align-items: center;
  padding: 4px 10px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--hairline);
  background: oklch(100% 0 0 / 0.03);
  color: var(--text-muted);
  font-size: 0.8125rem;
}

.chip-mono {
  font-family: var(--font-mono);
}

.page {
  display: grid;
  gap: 24px;
  padding: 28px;
  border-radius: var(--radius-panel);
  background: var(--surface);
  border: 1px solid var(--hairline);
  backdrop-filter: blur(24px) saturate(140%);
}

.page-title {
  font-size: clamp(1.75rem, 1.3rem + 1.6vw, 2.75rem);
  font-weight: 600;
  letter-spacing: -0.02em;
}

.group-list {
  display: grid;
  gap: 28px;
}

.group {
  display: grid;
  gap: 10px;
  padding-top: 18px;
  border-top: 1px solid var(--hairline);
}

.group-head {
  display: grid;
  gap: 6px;
  justify-items: start;
}

.group-title {
  font-size: clamp(1.25rem, 1rem + 0.8vw, 1.75rem);
  font-weight: 500;
  line-height: 1.3;
}

.group-meta,
.empty,
.run-regime,
.run-date {
  color: var(--text-muted);
  font-size: 0.875rem;
}

.run-rows {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 6px;
}

.run-row {
  display: grid;
  grid-template-columns: minmax(0, 1.2fr) minmax(0, 1.6fr) minmax(0, 1fr) auto;
  gap: 16px;
  align-items: center;
  padding: 12px 14px;
  border-radius: 16px;
  border: 1px solid transparent;
  color: var(--text);
  text-decoration: none;
  font-variant-numeric: tabular-nums;
}

.run-row:hover {
  border-color: var(--hairline);
  background: oklch(100% 0 0 / 0.04);
}

.run-row:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

.run-planner {
  font-family: var(--font-mono);
  font-size: 0.9375rem;
}

.notice {
  display: grid;
  gap: 8px;
  padding: 20px;
  border-radius: 20px;
  border: 1px solid oklch(72% 0.16 25 / 0.5);
  background: oklch(30% 0.06 25 / 0.35);
}

.notice-title {
  font-size: 1.125rem;
  font-weight: 600;
}

.notice-body code {
  font-family: var(--font-mono);
}

.notice-detail {
  font-family: var(--font-mono);
  font-size: 0.8125rem;
  color: var(--text-muted);
  overflow-wrap: anywhere;
}

.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
  border: 0;
}

@media (max-width: 760px) {
  .shell {
    grid-template-columns: 1fr;
    padding: 16px;
  }

  .page {
    padding: 20px;
  }

  .run-row {
    grid-template-columns: 1fr;
  }
}
```

- [ ] **Step 4: Run and expect PASS**

Run: `pnpm --dir web test`
Expected: all suites pass, including the contrast test. If the contrast test fails, the token values are at fault: raise `--text-muted` lightness in globals.css (not the test), re-run, and report the measured ratio.

- [ ] **Step 5: Edit the layout**

In `web/src/app/layout.tsx`, make these replacements (each old string occurs once):

1. `<html lang="en"` → `<html lang="es"`
2. `import "./globals.css";` → `import "./globals.css";` followed on the next line by `import { Sidebar } from "@/components/shell/Sidebar";`
3. `  title: "dllm-planners — trace viewer",` and `  description: "Trace viewer for dllm-planners (work in progress)",` → `  title: "dllm-planners · visor de trazas",` and `  description: "Visor de trazas de dllm-planners (etapa 1, solo lectura)",`
4. `<body className="min-h-full flex flex-col">` → `<body className="app-ground">`
5. The two lines `        {children}` and `      </body>` (the contract comment from Task 1 stays above them) become:

```tsx
        <div className="shell">
          <Sidebar />
          <main className="stage">{children}</main>
        </div>
      </body>
```

- [ ] **Step 6: Write the shell components**

Create `web/src/components/shell/Sidebar.tsx`:

```tsx
import Link from "next/link";
import type { GroupSummary } from "@/lib/api/client";
import { apiForServer, load } from "@/lib/api/client";

export async function Sidebar() {
  const groups = await load(() => apiForServer().listGroups());
  return (
    <aside className="sidebar" aria-label="Grupos de corridas">
      <Link href="/" className="brand">
        <span className="orb" aria-hidden="true" />
        dllm-planners
      </Link>
      <button type="button" className="pill" disabled>
        Nuevo pedido · etapa 2
      </button>
      {groups.ok ? (
        <GroupNav groups={groups.data} />
      ) : (
        <p className="sidebar-note">Sin conexión con la API local.</p>
      )}
    </aside>
  );
}

function GroupNav({ groups }: { groups: GroupSummary[] }) {
  if (groups.length === 0) {
    return <p className="sidebar-note">Todavía no hay corridas.</p>;
  }
  return (
    <nav aria-label="Corridas por grupo">
      <ul>
        {groups.map((group) => (
          <li key={group.group_key}>
            <span className="side-group">{group.prompt_preview}</span>
            <ul>
              {group.runs.map((run) => (
                <li key={run.run_id}>
                  <Link href={`/runs/${run.run_id}/${run.sample_ids[0]}`} prefetch={false}>
                    {run.planner_name}
                  </Link>
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ul>
    </nav>
  );
}
```

Create `web/src/components/shell/Notice.tsx`:

```tsx
import type { ReactNode } from "react";

type Props = { title: string; detail?: string; children?: ReactNode };

export function Notice({ title, detail, children }: Props) {
  return (
    <section className="notice" role="alert">
      <h1 className="notice-title">{title}</h1>
      {children}
      {detail ? <p className="notice-detail">{detail}</p> : null}
    </section>
  );
}
```

Create `web/src/components/shell/LoadFailure.tsx`:

```tsx
import type { Loaded } from "@/lib/api/client";
import { Notice } from "./Notice";

type Failure = Extract<Loaded<unknown>, { ok: false }>;

/** What a failed API request shows: "no connection" when the API is not running at all, or the
 * API's own status and detail otherwise. */
export function LoadFailure({ failure }: { failure: Failure }) {
  if (failure.status === null) {
    return (
      <Notice title="No hay conexión con la API local" detail={failure.message}>
        <p>
          Iniciala con <code>uv run python scripts/serve.py</code> (127.0.0.1:8000).
        </p>
      </Notice>
    );
  }
  return <Notice title={`La API respondió ${failure.status}`} detail={failure.message} />;
}
```

- [ ] **Step 7: Lint and build**

Run: `pnpm --dir web lint` → no errors.
Run: `pnpm --dir web build` → succeeds. The build calls the API only at request time, so it does not need the API running.

- [ ] **Step 8: Commit**

```bash
cd /c/dev/dllm-planners && git add web/src/app/globals.css web/src/app/layout.tsx web/src/components/shell/Sidebar.tsx web/src/components/shell/Notice.tsx web/src/components/shell/LoadFailure.tsx web/src/lib/theme/contrast.test.ts && git commit -m "feat(web): design tokens, nebula ground, shell and sidebar"
```

---

### Task 15: Runs and groups page

**Files:**
- Modify: `web/src/app/page.tsx` (full replacement)
- Create: `web/src/components/runs/GroupList.tsx`

- [ ] **Step 1: Write the page and the list**

Replace the whole content of `web/src/app/page.tsx` with:

```tsx
import { LoadFailure } from "@/components/shell/LoadFailure";
import { GroupList } from "@/components/runs/GroupList";
import { apiForServer, load } from "@/lib/api/client";

export default async function Home() {
  const groups = await load(() => apiForServer().listGroups());
  return (
    <div className="page">
      <h1 className="page-title">Corridas</h1>
      {groups.ok ? <GroupList groups={groups.data} /> : <LoadFailure failure={groups} />}
    </div>
  );
}
```

Create `web/src/components/runs/GroupList.tsx`:

```tsx
import Link from "next/link";
import type { GroupSummary } from "@/lib/api/client";
import { formatInt, shortRevision } from "@/lib/format";
import { describeRegime } from "@/lib/trace/planner";

/** Runs grouped by prompt, model and revision. A group with two or more runs links to the
 * comparator. Runs are rows, not cards: the hierarchy comes from the group heading. */
export function GroupList({ groups }: { groups: GroupSummary[] }) {
  if (groups.length === 0) {
    return (
      <p className="empty">
        Todavía no hay corridas en runs/. Creá una con <code>scripts/run.py</code>.
      </p>
    );
  }
  return (
    <div className="group-list">
      {groups.map((group) => (
        <section key={group.group_key} className="group" aria-label={group.prompt_preview}>
          <header className="group-head">
            <h2 className="group-title">{group.prompt_preview}</h2>
            <p className="group-meta">
              {group.model_key} · revisión {shortRevision(group.revision)} · {group.runs.length}{" "}
              {group.runs.length === 1 ? "corrida" : "corridas"}
            </p>
            {group.runs.length >= 2 ? (
              <Link
                className="pill"
                href={`/compare?runs=${group.runs.map((run) => run.run_id).join(",")}`}
                prefetch={false}
              >
                Comparar grupo
              </Link>
            ) : null}
          </header>
          <ul className="run-rows">
            {group.runs.map((run) => (
              <li key={run.run_id}>
                <Link
                  className="run-row"
                  href={`/runs/${run.run_id}/${run.sample_ids[0]}`}
                  prefetch={false}
                >
                  <span className="run-planner">{run.planner_name}</span>
                  <span className="run-regime">{describeRegime(run.regime)}</span>
                  <span className="run-numbers">
                    {run.totals
                      ? `${formatInt(run.totals.nfe_total)} forwards · ${formatInt(run.totals.n_generated)} tokens`
                      : "sin totales"}
                  </span>
                  <span className="run-date">{run.created_at.slice(0, 16).replace("T", " ")}</span>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
```

- [ ] **Step 2: Lint and build**

Run: `pnpm --dir web lint` → no errors.
Run: `pnpm --dir web build` → succeeds.

- [ ] **Step 3: Manual smoke test (optional now, required at Task 19)**

With the API running (`uv run python scripts/serve.py`, a separate terminal), run `pnpm --dir web dev` and open `http://localhost:3000`. Expected: the groups list renders the real runs from `runs/`. Stop the dev server afterwards. Do not run either server in the executor's session unless Ciro asked for it; this step is for Ciro.

- [ ] **Step 4: Commit**

```bash
cd /c/dev/dllm-planners && git add web/src/app/page.tsx web/src/components/runs/GroupList.tsx && git commit -m "feat(web): runs and groups page"
```

### Task 16: Single-run viewer

**Files:**
- Create: `web/src/app/runs/[runId]/[sampleId]/page.tsx`
- Create: `web/src/components/viewer/usePlayback.ts`
- Create: `web/src/components/viewer/useTimelineKeys.ts`
- Create: `web/src/components/viewer/PromptStrip.tsx`
- Create: `web/src/components/viewer/TokenCanvas.tsx`
- Create: `web/src/components/viewer/Timeline.tsx`
- Create: `web/src/components/viewer/DecisionPanel.tsx`
- Create: `web/src/components/viewer/RunViewer.tsx`
- Modify: `web/src/app/globals.css` (append the viewer block in Step 8)

Data flow: the page (Server Component) loads the bundle and passes it to `RunViewer` (Client Component) as a prop. The client does no fetching. Lint rules (Task 14 spike) rule out `setState` in effect bodies, so playback uses a timer callback and the keyboard handler uses window listeners that call state setters.

- [ ] **Step 1: Write the page**

Create `web/src/app/runs/[runId]/[sampleId]/page.tsx`:

```tsx
import { notFound } from "next/navigation";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { RunViewer } from "@/components/viewer/RunViewer";
import { apiForServer, load } from "@/lib/api/client";

export default async function RunPage(props: PageProps<"/runs/[runId]/[sampleId]">) {
  const { runId, sampleId } = await props.params;
  const bundle = await load(() => apiForServer().getSample(runId, sampleId));
  if (!bundle.ok) {
    if (bundle.status === 404) notFound();
    return <LoadFailure failure={bundle} />;
  }
  return <RunViewer bundle={bundle.data} />;
}
```

- [ ] **Step 2: Write the playback hook**

Create `web/src/components/viewer/usePlayback.ts`:

```ts
import { useCallback, useEffect, useState } from "react";
import { clampFwd } from "@/lib/trace/canvas";
import { useTimelineKeys } from "./useTimelineKeys";

export const PLAY_INTERVAL_MS = 180;

/**
 * The shared forward index of a viewer or a comparator, with playback and the keyboard.
 * `last` is the largest forward of the longest run. Playback steps with a timer callback; the
 * effect body only schedules it (the set-state-in-effect rule allows this).
 */
export function usePlayback(last: number) {
  const [fwd, setFwd] = useState(0);
  const [playing, setPlaying] = useState(false);

  const stepBy = useCallback(
    (delta: number) => setFwd((current) => clampFwd(current + delta, last)),
    [last],
  );
  const jump = useCallback((where: "start" | "end") => setFwd(where === "start" ? 0 : last), [last]);
  const togglePlay = useCallback(() => setPlaying((current) => !current), []);

  useEffect(() => {
    if (!playing) return undefined;
    const id = window.setTimeout(() => {
      if (fwd >= last) {
        setPlaying(false);
        return;
      }
      setFwd(fwd + 1);
    }, PLAY_INTERVAL_MS);
    return () => window.clearTimeout(id);
  }, [playing, fwd, last]);

  useTimelineKeys({ onStep: stepBy, onJump: jump, onPlayToggle: togglePlay });

  return { fwd, setFwd, playing, togglePlay };
}
```

- [ ] **Step 3: Write the keyboard hook**

Create `web/src/components/viewer/useTimelineKeys.ts`:

```ts
import { useEffect } from "react";

type Handlers = {
  onStep: (delta: number) => void;
  onJump: (where: "start" | "end") => void;
  onPlayToggle: () => void;
};

/** The Base UI slider handles arrows on its own thumb; a focused button takes Space itself. */
function leavesKeyToTheTarget(target: EventTarget | null, key: string): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.closest("[role='slider']") !== null) return true;
  return key === " " && target instanceof HTMLButtonElement;
}

export function useTimelineKeys({ onStep, onJump, onPlayToggle }: Handlers): void {
  useEffect(() => {
    function handle(event: KeyboardEvent) {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      if (leavesKeyToTheTarget(event.target, event.key)) return;
      switch (event.key) {
        case "ArrowRight":
          event.preventDefault();
          onStep(1);
          return;
        case "ArrowLeft":
          event.preventDefault();
          onStep(-1);
          return;
        case "Home":
          event.preventDefault();
          onJump("start");
          return;
        case "End":
          event.preventDefault();
          onJump("end");
          return;
        case " ":
          event.preventDefault();
          onPlayToggle();
          return;
        default:
          return;
      }
    }
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, [onStep, onJump, onPlayToggle]);
}
```

- [ ] **Step 4: Write the prompt strip and the canvas**

Create `web/src/components/viewer/PromptStrip.tsx`:

```tsx
import type { SampleBundle } from "@/lib/api/client";

type Prompt = SampleBundle["prompt"];

/** The full prompt that entered the model, token by token. Added tokens (special or not, such as
 * <think>) are pills; the raw piece is only in the tooltip. */
export function PromptStrip({ prompt }: { prompt: Prompt }) {
  return (
    <div className="prompt-strip" aria-label="Prompt completo que entró al modelo">
      {prompt.display.map((text, index) => (
        <span
          key={index}
          className={prompt.is_special[index] ? "token-pill token-pill-special" : "token-pill"}
          title={`pieza cruda: ${prompt.pieces[index]}`}
        >
          {text}
        </span>
      ))}
    </div>
  );
}
```

Create `web/src/components/viewer/TokenCanvas.tsx`:

```tsx
import type { Segment } from "@/lib/trace/segments";

type Props = {
  segments: Segment[];
  dragging: boolean;
  label: string;
  compact?: boolean;
};

/** The canvas of revealed tokens at one forward. Dragging the timeline turns the reveal animation
 * off (data-dragging): the state wins over the motion. */
export function TokenCanvas({ segments, dragging, label, compact = false }: Props) {
  return (
    <article
      className={compact ? "canvas canvas-compact" : "canvas"}
      data-dragging={dragging ? "true" : "false"}
      aria-label={label}
    >
      <p className="canvas-text">{segments.map(renderSegment)}</p>
    </article>
  );
}

function cellClass(fresh: boolean): string {
  return fresh ? "cell-text cell-fresh" : "cell-text";
}

function renderSegment(segment: Segment) {
  switch (segment.kind) {
    case "mask":
      return <span key={`mask-${segment.pos}`} className="mask-cell" aria-hidden="true" />;
    case "text":
      return (
        <span key={`text-${segment.pos}`} className={cellClass(segment.fresh)}>
          {segment.text}
        </span>
      );
    case "co-run":
      return (
        <span key={`run-${segment.pieces[0].pos}`} className="co-run">
          {segment.pieces.map((piece) => (
            <span key={piece.pos} className={cellClass(piece.fresh)}>
              {piece.text}
            </span>
          ))}
        </span>
      );
  }
}
```

- [ ] **Step 5: Write the timeline**

Create `web/src/components/viewer/Timeline.tsx`:

```tsx
"use client";

import { Slider } from "@base-ui/react/slider";
import { useEffect } from "react";

type Props = {
  fwd: number;
  last: number;
  ticks: number[];
  playing: boolean;
  onFwd: (fwd: number) => void;
  onPlayToggle: () => void;
  onDraggingChange: (dragging: boolean) => void;
};

/** Glass track with one tick per forward (height = tokens revealed there), a play button, and a
 * Base UI slider for the forward index. Arrows, Home, End and Space are handled by the window
 * (useTimelineKeys) and by the slider on its thumb. */
export function Timeline({
  fwd,
  last,
  ticks,
  playing,
  onFwd,
  onPlayToggle,
  onDraggingChange,
}: Props) {
  useEffect(() => {
    const release = () => onDraggingChange(false);
    window.addEventListener("pointerup", release);
    return () => window.removeEventListener("pointerup", release);
  }, [onDraggingChange]);

  return (
    <section className="timeline" aria-label="Línea de tiempo de forwards">
      <button
        type="button"
        className="play-orb"
        onClick={onPlayToggle}
        disabled={last === 0}
        aria-pressed={playing}
      >
        <span className="sr-only">{playing ? "Pausar" : "Reproducir"}</span>
        <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
          {playing ? (
            <path d="M7 5h4v14H7zM13 5h4v14h-4z" fill="currentColor" />
          ) : (
            <path d="M8 5l11 7-11 7z" fill="currentColor" />
          )}
        </svg>
      </button>
      <div className="timeline-track" onPointerDown={() => onDraggingChange(true)}>
        <Slider.Root
          value={fwd}
          min={0}
          max={Math.max(1, last)}
          step={1}
          disabled={last === 0}
          onValueChange={(value) => onFwd(value)}
        >
          <Slider.Control className="slider-control">
            <Slider.Track className="slider-track">
              <div className="ticks" aria-hidden="true">
                {ticks.map((height, index) => (
                  <span
                    key={index}
                    className="tick"
                    data-current={index === fwd ? "true" : "false"}
                    style={{ height: `${Math.round(height * 100)}%` }}
                  />
                ))}
              </div>
              <Slider.Indicator className="slider-indicator" />
              <Slider.Thumb className="slider-thumb" aria-label="Forward actual" />
            </Slider.Track>
          </Slider.Control>
        </Slider.Root>
      </div>
      <span className="timeline-readout">
        forward {fwd} de {last}
      </span>
    </section>
  );
}
```

- [ ] **Step 6: Write the decision panel**

Create `web/src/components/viewer/DecisionPanel.tsx`:

```tsx
"use client";

import { motion, useReducedMotion } from "motion/react";
import { useState } from "react";
import type { StepRow } from "@/lib/api/client";
import { formatPercent } from "@/lib/format";
import { candidateRows, chosenReasons, topChoices } from "@/lib/trace/decision";

type Props = {
  step: StepRow;
  threshold: number | null;
  idDisplay: Readonly<Record<string, string>>;
};

const EASE_OUT = [0.23, 1, 0.32, 1] as const;

/** What the planner saw at one forward: candidates with their confidence (and the threshold),
 * the top-5 of the selected candidate, and the reason each token was revealed. Remounted per
 * forward by the caller (key), so the selection resets when the forward changes. */
export function DecisionPanel({ step, threshold, idDisplay }: Props) {
  const reduceMotion = useReducedMotion();
  const rows = candidateRows(step);
  const [selected, setSelected] = useState(0);
  const current = rows[selected] ?? rows[0];
  const tops = current ? topChoices(step, current.index, idDisplay) : [];
  const reasons = chosenReasons(step);

  return (
    <motion.div
      className="decision-grid"
      initial={reduceMotion ? false : { opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.18, ease: EASE_OUT }}
    >
      <article className="card" aria-labelledby="card-candidates">
        <h3 id="card-candidates" className="card-title">
          Candidatas · {rows.length}
        </h3>
        <ul className="cand-list">
          {rows.map((row, position) => (
            <li key={row.pos}>
              <button
                type="button"
                className={row.chosen ? "cand-button cand-chosen" : "cand-button"}
                aria-pressed={position === selected}
                onClick={() => setSelected(position)}
              >
                <span className="cand-text">{idDisplay[String(row.topId)] ?? ""}</span>
                <span className="num">pos {row.pos}</span>
                <span className="num">{formatPercent(row.conf)}</span>
                <span className="cand-bar" aria-hidden="true">
                  <span className="cand-bar-fill" style={{ width: `${row.conf * 100}%` }} />
                  {threshold !== null ? (
                    <span className="cand-bar-threshold" style={{ left: `${threshold * 100}%` }} />
                  ) : null}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </article>

      <article className="card" aria-labelledby="card-top">
        <h3 id="card-top" className="card-title">
          Top-5{current ? ` · pos ${current.pos}` : ""}
        </h3>
        <ol className="top-list">
          {tops.map((choice, index) => (
            <li key={`${choice.id}-${index}`} className="top-row">
              <span className="token-pill" title={`id ${choice.id}`}>
                {choice.text}
              </span>
              <span className="num">{formatPercent(choice.p)}</span>
            </li>
          ))}
        </ol>
      </article>

      <article className="card" aria-labelledby="card-why">
        <h3 id="card-why" className="card-title">
          Motivo
        </h3>
        {reasons.length === 0 ? (
          <p className="empty">Ningún reveal en este forward.</p>
        ) : (
          <ul className="reason-list">
            {reasons.map((reason) => (
              <li
                key={reason.pos}
                className={reason.forced ? "reason-tag reason-forced" : "reason-tag"}
              >
                <span className="num">pos {reason.pos}</span> {reason.label}
              </li>
            ))}
          </ul>
        )}
      </article>
    </motion.div>
  );
}
```

- [ ] **Step 7: Write the run viewer**

Create `web/src/components/viewer/RunViewer.tsx`:

```tsx
"use client";

import { useMemo, useState } from "react";
import type { SampleBundle } from "@/lib/api/client";
import { lastFwd, normalizedHeights, revealIndex } from "@/lib/trace/canvas";
import { describeRegime, thresholdOf } from "@/lib/trace/planner";
import { renderSegments } from "@/lib/trace/segments";
import { DecisionPanel } from "./DecisionPanel";
import { PromptStrip } from "./PromptStrip";
import { Timeline } from "./Timeline";
import { TokenCanvas } from "./TokenCanvas";
import { usePlayback } from "./usePlayback";

/** One sample of one run: the prompt, the canvas at the chosen forward, the timeline and the
 * decision panel. The canvas is the hero; numbers and reasons stay visible next to it. */
export function RunViewer({ bundle }: { bundle: SampleBundle }) {
  const { manifest, result, steps } = bundle;
  const last = lastFwd(steps);
  const { fwd, setFwd, playing, togglePlay } = usePlayback(last);
  const [dragging, setDragging] = useState(false);

  const reveals = useMemo(() => revealIndex(steps), [steps]);
  const ticks = useMemo(() => normalizedHeights(steps.map((s) => s.chosen.length)), [steps]);
  const idDisplay = result.id_display ?? {};
  const segments = useMemo(
    () =>
      renderSegments({
        tokens: result.tokens,
        reveals,
        fwd,
        outputText: result.output_text,
        idDisplay,
      }),
    [result, reveals, fwd, idDisplay],
  );
  const step = steps.find((candidate) => candidate.fwd === fwd);

  return (
    <section className="viewer" aria-label="Visor de corrida">
      <header className="viewer-head">
        <div className="chips">
          <span className="chip">{manifest.model.key}</span>
          <span className="chip">{manifest.planner.name}</span>
          <span className="chip">{describeRegime(manifest.regime)}</span>
          <span className="chip chip-mono">{manifest.run_id}</span>
        </div>
        <a className="pill" href={`/api/runs/${encodeURIComponent(manifest.run_id)}`}>
          Manifiesto
        </a>
      </header>
      <PromptStrip prompt={bundle.prompt} />
      <TokenCanvas
        segments={segments}
        dragging={dragging}
        label={`Respuesta en el forward ${fwd}`}
      />
      <Timeline
        fwd={fwd}
        last={last}
        ticks={ticks}
        playing={playing}
        onFwd={setFwd}
        onPlayToggle={togglePlay}
        onDraggingChange={setDragging}
      />
      {step ? (
        <DecisionPanel
          key={fwd}
          step={step}
          threshold={thresholdOf(manifest.planner.count.params)}
          idDisplay={idDisplay}
        />
      ) : (
        <p className="empty">No hay registro de este forward.</p>
      )}
    </section>
  );
}
```

- [ ] **Step 8: Append the viewer styles**

Append the following block to the end of `web/src/app/globals.css` (after the last rule; do not change existing rules):

```css
/* Viewer */
.viewer {
  display: grid;
  gap: 22px;
}

.viewer-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}

.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.prompt-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  font-family: var(--font-mono);
  font-size: 0.8125rem;
  color: var(--text-muted);
}

.token-pill {
  padding: 3px 8px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--hairline);
  background: oklch(100% 0 0 / 0.03);
  white-space: pre-wrap;
  max-width: 100%;
  overflow-wrap: anywhere;
}

.token-pill-special {
  color: var(--text);
  border-color: oklch(72% 0.2 295 / 0.55);
  background: oklch(60% 0.2 295 / 0.18);
}

.canvas {
  position: relative;
  padding: clamp(20px, 3vw, 40px);
  border-radius: var(--radius-panel);
  background: var(--surface);
  border: 1px solid oklch(72% 0.2 295 / 0.28);
  backdrop-filter: blur(24px) saturate(140%);
  box-shadow: 0 30px 80px oklch(10% 0.05 300 / 0.55), inset 0 1px 0 oklch(100% 0 0 / 0.06);
}

.canvas-compact {
  padding: 16px 18px;
  border-radius: 22px;
}

.canvas-text {
  margin: 0;
  font-size: clamp(1.25rem, 1rem + 1.4vw, 2.25rem);
  line-height: 1.7;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.canvas-compact .canvas-text {
  font-size: 0.9375rem;
  line-height: 1.6;
}

.mask-cell {
  display: inline-block;
  min-width: 2.4ch;
  height: 1em;
  margin: 0 2px;
  vertical-align: -0.12em;
  border-radius: var(--radius-cell);
  background: oklch(100% 0 0 / 0.06);
  border: 1px solid oklch(100% 0 0 / 0.1);
  box-shadow: inset 0 1px 0 oklch(100% 0 0 / 0.08);
}

.cell-text {
  white-space: pre-wrap;
}

.co-run {
  text-decoration: underline;
  text-decoration-color: var(--accent);
  text-decoration-thickness: 2px;
  text-underline-offset: 0.22em;
}

.cell-fresh {
  animation: defrost 180ms cubic-bezier(0.23, 1, 0.32, 1) both;
}

@keyframes defrost {
  from {
    filter: blur(6px);
    opacity: 0.25;
    text-shadow: 0 0 16px var(--accent);
  }
  to {
    filter: blur(0);
    opacity: 1;
    text-shadow: 0 0 0 transparent;
  }
}

.canvas[data-dragging="true"] .cell-fresh {
  animation: none;
}

@media (prefers-reduced-motion: reduce) {
  .cell-fresh {
    animation: reveal-fade 180ms ease-out both;
  }

  @keyframes reveal-fade {
    from {
      opacity: 0.25;
    }
    to {
      opacity: 1;
    }
  }
}

.timeline {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 14px 18px;
  border-radius: var(--radius-pill);
  background: var(--surface-strong);
  border: 1px solid var(--hairline);
  backdrop-filter: blur(24px) saturate(140%);
}

.play-orb {
  flex: none;
  display: grid;
  place-items: center;
  width: 44px;
  height: 44px;
  border: 0;
  border-radius: 50%;
  color: oklch(99% 0 0);
  background: radial-gradient(circle at 35% 30%, oklch(88% 0.1 295), var(--accent) 50%, var(--accent-deep));
  box-shadow: 0 8px 28px oklch(62% 0.24 292 / 0.55);
  cursor: pointer;
}

.play-orb:focus-visible {
  outline: 2px solid var(--text);
  outline-offset: 3px;
}

.play-orb:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.timeline-track {
  flex: 1;
  min-width: 0;
}

.slider-control {
  display: block;
  padding: 10px 0;
  touch-action: none;
}

.slider-track {
  position: relative;
  height: 36px;
  border-radius: 12px;
  background: oklch(100% 0 0 / 0.05);
}

.ticks {
  position: absolute;
  inset: 4px 6px;
  display: flex;
  align-items: flex-end;
  gap: 2px;
  pointer-events: none;
}

.tick {
  flex: 1;
  min-width: 1px;
  border-radius: 2px;
  background: oklch(80% 0.1 295 / 0.45);
}

.tick[data-current="true"] {
  background: var(--text);
}

.slider-indicator {
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  border-radius: 12px;
  background: oklch(72% 0.2 295 / 0.18);
}

.slider-thumb {
  position: absolute;
  top: 0;
  width: 6px;
  height: 36px;
  border-radius: 3px;
  background: var(--text);
  box-shadow: 0 0 14px var(--accent);
  cursor: grab;
}

.slider-thumb:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 3px;
}

.timeline-readout {
  white-space: nowrap;
  font-family: var(--font-mono);
  font-size: 0.8125rem;
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
}

.decision-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
}

@media (max-width: 960px) {
  .decision-grid {
    grid-template-columns: 1fr;
  }
}

.card {
  display: grid;
  gap: 10px;
  align-content: start;
  padding: 18px;
  border-radius: 22px;
  background: oklch(100% 0 0 / 0.035);
  border: 1px solid var(--hairline);
}

.card-title {
  font-size: 0.8125rem;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.08em;
}

.cand-list,
.top-list,
.reason-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 6px;
}

.cand-button {
  all: unset;
  box-sizing: border-box;
  width: 100%;
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto auto;
  gap: 6px 10px;
  padding: 8px 10px;
  border-radius: 14px;
  cursor: pointer;
}

.cand-button:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

.cand-button[aria-pressed="true"] {
  background: oklch(72% 0.2 295 / 0.14);
}

.cand-chosen .cand-text {
  color: var(--text);
}

.cand-text {
  font-family: var(--font-mono);
  font-size: 0.8125rem;
  color: var(--text-muted);
  white-space: pre;
  overflow: hidden;
  text-overflow: ellipsis;
}

.cand-bar {
  grid-column: 1 / -1;
  position: relative;
  height: 6px;
  border-radius: 3px;
  background: oklch(100% 0 0 / 0.07);
}

.cand-bar-fill {
  position: absolute;
  top: 0;
  bottom: 0;
  left: 0;
  border-radius: 3px;
  background: linear-gradient(90deg, oklch(55% 0.2 295), oklch(82% 0.14 295));
}

.cand-bar-threshold {
  position: absolute;
  top: -3px;
  bottom: -3px;
  width: 1px;
  background: var(--amber);
}

.top-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}

.num {
  font-variant-numeric: tabular-nums;
}

.reason-tag {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 9px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--hairline);
  font-size: 0.8125rem;
  justify-self: start;
}

.reason-forced {
  border-color: oklch(84% 0.16 80 / 0.6);
  color: var(--amber);
}
```

- [ ] **Step 9: Run the pure tests, lint and build**

Run: `pnpm --dir web test` → all pass (no new pure tests in this task).
Run: `pnpm --dir web lint` → no errors. If `react-hooks` reports the `useEffect` returning `undefined` in `usePlayback`, keep the code and report the rule name; do not suppress it silently.
Run: `pnpm --dir web build` → succeeds. Confirm the route list includes `/runs/[runId]/[sampleId]`.

- [ ] **Step 10: Commit**

```bash
cd /c/dev/dllm-planners && git add "web/src/app/runs/[runId]/[sampleId]/page.tsx" web/src/components/viewer web/src/app/globals.css && git commit -m "feat(web): single-run viewer (prompt, canvas, timeline, decision panel)"
```

### Task 17: Comparator

**Files:**
- Create: `web/src/app/compare/page.tsx`
- Create: `web/src/components/compare/CompareView.tsx`
- Create: `web/src/components/compare/TelemetryTable.tsx`
- Modify: `web/src/app/globals.css` (append the comparator block in Step 4)

Rules from the design: 2 to 4 canvases, one shared forward index (`usePlayback`), a shorter run clamped to its last forward, run colours that share lightness and chroma, a glass telemetry table with tabular numbers and the best value per row in violet.

- [ ] **Step 1: Write the page**

Create `web/src/app/compare/page.tsx`:

```tsx
import { CompareView, type CompareEntry } from "@/components/compare/CompareView";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { apiForServer, load } from "@/lib/api/client";

export default async function ComparePage(props: PageProps<"/compare">) {
  const { runs } = await props.searchParams;
  const ids = (typeof runs === "string" ? runs : "")
    .split(",")
    .map((id) => id.trim())
    .filter((id) => id.length > 0);
  if (ids.length < 2) {
    return (
      <div className="page">
        <Notice title="Faltan corridas">
          <p>
            Abrí el comparador desde un grupo, o usá <code>/compare?runs=id1,id2</code> con dos a
            cuatro corridas del mismo grupo.
          </p>
        </Notice>
      </div>
    );
  }
  const comparison = await load(() => apiForServer().compare(ids));
  if (!comparison.ok) {
    if (comparison.status === null) return <LoadFailure failure={comparison} />;
    return (
      <div className="page">
        <Notice title="No se puede comparar" detail={comparison.message} />
      </div>
    );
  }
  const bundles = await Promise.all(
    comparison.data.runs.map((row) =>
      load(() => apiForServer().getSample(row.run_id, row.sample_id)),
    ),
  );
  const failure = bundles.find((item) => !item.ok);
  if (failure && !failure.ok) return <LoadFailure failure={failure} />;
  const entries: CompareEntry[] = comparison.data.runs.flatMap((row, index) => {
    const bundle = bundles[index];
    return bundle.ok ? [{ row, bundle: bundle.data }] : [];
  });
  return (
    <div className="page">
      <CompareView entries={entries} differing={comparison.data.differing} />
    </div>
  );
}
```

- [ ] **Step 2: Write the telemetry table**

Create `web/src/components/compare/TelemetryTable.tsx`:

```tsx
import type { CompareRow } from "@/lib/api/client";
import { COMPARE_ROWS, bestIndices, formatMetric } from "@/lib/compare/metrics";

/** One column per run, one row per metric. The best value of each row is violet. */
export function TelemetryTable({ rows }: { rows: CompareRow[] }) {
  return (
    <div className="glass-table">
      <table className="telemetry">
        <caption className="sr-only">Telemetría de las corridas comparadas</caption>
        <thead>
          <tr>
            <th scope="col">Métrica</th>
            {rows.map((row) => (
              <th key={row.run_id} scope="col">
                {row.planner_name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {COMPARE_ROWS.map((metric) => {
            const values = rows.map((row) => metric.read(row));
            const best = bestIndices(values, metric.direction);
            return (
              <tr key={metric.key}>
                <th scope="row">{metric.label}</th>
                {values.map((value, index) => (
                  <td
                    key={rows[index].run_id}
                    className={best.includes(index) ? "num best" : "num"}
                  >
                    {value === null ? "—" : formatMetric(metric.key, value)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
```

- [ ] **Step 3: Write the comparator view**

Create `web/src/components/compare/CompareView.tsx`:

```tsx
"use client";

import type { CSSProperties } from "react";
import { useMemo, useState } from "react";
import type { CompareRow, SampleBundle } from "@/lib/api/client";
import { clampFwd, lastFwd, normalizedHeights, revealIndex } from "@/lib/trace/canvas";
import { describeRegime } from "@/lib/trace/planner";
import { renderSegments } from "@/lib/trace/segments";
import { Timeline } from "@/components/viewer/Timeline";
import { TokenCanvas } from "@/components/viewer/TokenCanvas";
import { usePlayback } from "@/components/viewer/usePlayback";
import { TelemetryTable } from "./TelemetryTable";

export type CompareEntry = { row: CompareRow; bundle: SampleBundle };
type Props = { entries: CompareEntry[]; differing: string[] };

/** The runs side by side on one forward index. Each run is clamped to its own last forward, so a
 * shorter run stops at its end while the others keep playing. */
export function CompareView({ entries, differing }: Props) {
  const last = Math.max(0, ...entries.map((entry) => lastFwd(entry.bundle.steps)));
  const { fwd, setFwd, playing, togglePlay } = usePlayback(last);
  const [dragging, setDragging] = useState(false);
  const longest = entries.reduce((best, entry) =>
    lastFwd(entry.bundle.steps) > lastFwd(best.bundle.steps) ? entry : best,
  );
  const ticks = useMemo(
    () => normalizedHeights(longest.bundle.steps.map((step) => step.chosen.length)),
    [longest],
  );

  return (
    <section className="compare" aria-label="Comparación de corridas">
      <header className="viewer-head">
        <h1 className="page-title">Comparación</h1>
        <p className="chip">
          {differing.length > 0 ? `Difiere: ${differing.join(", ")}` : "Misma configuración"}
        </p>
      </header>
      <div className="compare-canvases">
        {entries.map((entry, index) => (
          <CompareCanvas
            key={entry.row.run_id}
            entry={entry}
            fwd={clampFwd(fwd, lastFwd(entry.bundle.steps))}
            dragging={dragging}
            color={index}
          />
        ))}
      </div>
      <Timeline
        fwd={fwd}
        last={last}
        ticks={ticks}
        playing={playing}
        onFwd={setFwd}
        onPlayToggle={togglePlay}
        onDraggingChange={setDragging}
      />
      <TelemetryTable rows={entries.map((entry) => entry.row)} />
    </section>
  );
}

function CompareCanvas({
  entry,
  fwd,
  dragging,
  color,
}: {
  entry: CompareEntry;
  fwd: number;
  dragging: boolean;
  color: number;
}) {
  const { bundle, row } = entry;
  const segments = useMemo(
    () =>
      renderSegments({
        tokens: bundle.result.tokens,
        reveals: revealIndex(bundle.steps),
        fwd,
        outputText: bundle.result.output_text,
        idDisplay: bundle.result.id_display ?? {},
      }),
    [bundle, fwd],
  );
  const style = { "--run-color": `var(--run-${color})` } as CSSProperties;
  return (
    <div className="compare-run" style={style}>
      <p className="compare-run-title">
        <span className="swatch" aria-hidden="true" />
        {row.planner_name} · {describeRegime(row.regime)}
      </p>
      <TokenCanvas
        segments={segments}
        dragging={dragging}
        compact
        label={`${row.planner_name} en el forward ${fwd}`}
      />
    </div>
  );
}
```

- [ ] **Step 4: Append the comparator styles**

Append the following block to the end of `web/src/app/globals.css`:

```css
/* Comparator */
.compare {
  display: grid;
  gap: 22px;
}

.compare-canvases {
  display: grid;
  gap: 14px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr));
}

.compare-run {
  display: grid;
  gap: 10px;
  align-content: start;
}

.compare-run-title {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 0;
  font-size: 0.875rem;
  color: var(--text-muted);
}

.swatch {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--run-color);
  box-shadow: 0 0 12px var(--run-color);
}

.compare-run .canvas {
  border-color: color-mix(in oklch, var(--run-color) 45%, transparent);
}

.glass-table {
  overflow-x: auto;
  border-radius: 22px;
  background: var(--surface);
  border: 1px solid var(--hairline);
  backdrop-filter: blur(24px) saturate(140%);
}

.telemetry {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.875rem;
}

.telemetry th,
.telemetry td {
  padding: 10px 14px;
  border-bottom: 1px solid var(--hairline);
  text-align: left;
}

.telemetry thead th {
  color: var(--text-muted);
  font-weight: 500;
}

.telemetry td.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.telemetry td.best {
  color: var(--accent);
  font-weight: 600;
}
```

- [ ] **Step 5: Lint, build and tests**

Run: `pnpm --dir web test` → all pass.
Run: `pnpm --dir web lint` → no errors.
Run: `pnpm --dir web build` → succeeds; the route list includes `/compare`.

- [ ] **Step 6: Commit**

```bash
cd /c/dev/dllm-planners && git add web/src/app/compare/page.tsx web/src/components/compare web/src/app/globals.css && git commit -m "feat(web): comparator with synced canvases and telemetry table"
```

---

### Task 18: Repo rules and readmes for the built viewer

This task is a rules change (AGENTS.md: changes to rules need the PR review). It only edits status lines and the codemap; no rule is added or removed.

**Files:**
- Modify: `ARCHITECTURE.md`
- Modify: `web/AGENTS.md`
- Modify: `AGENTS.md`
- Modify: `README.md`, `README.en.md` (kept in sync, as AGENTS.md requires)
- Modify: `scripts/README.md`

- [ ] **Step 1: ARCHITECTURE.md**

Make these three replacements (each old string occurs once; copy them exactly):

1. Old: `- \`trace/\`: trace v0 writer/reader (\`io.py\`), run manifest and run ids, \`result.json\` builder (\`sample.py\`). \`runner.py\` ties decode and trace together.`
   New: `- \`trace/\`: trace v0 writer/reader (\`io.py\`), run manifest and run ids, \`result.json\` builder (\`sample.py\`), pydantic models of the shape (\`schema.py\`, the source of the API types), presentation fields (\`pieces.py\`). \`runner.py\` ties decode and trace together.`

2. Old: `- \`api/\` (planned, ADR-0012): local-only FastAPI app for the trace viewer, launched by \`scripts/serve.py\`. Reads \`runs/\`; later runs decodes through the same harness as the CLI, one resident model, GPU jobs serialized.`
   New: `- \`api/\` (ADR-0012): local-only FastAPI app for the trace viewer, launched by \`scripts/serve.py\`. Stage 1 (built) is read-only over \`runs/\`. Stage 2 (planned) runs decodes through the same harness as the CLI, one resident model, GPU jobs serialized.`

3. Old: `Scaffold only; the viewer is planned.`
   New: `Stage 1 built (runs and groups, single run, comparator); the stage 2 chat is planned.`

- [ ] **Step 2: web/AGENTS.md**

Run: `sed -i 's/(planned) //g; s/ (planned)//g' web/AGENTS.md`
Run: `grep -n "planned" web/AGENTS.md`
Expected: no output.

Then, in the command block, add two lines right after the `pnpm gen:types` line:
`pnpm test         # node --test over the pure modules (src/**/*.test.ts)`
`pnpm check:types  # fails when src/lib/api/schema.d.ts differs from openapi.json`

- [ ] **Step 3: AGENTS.md (root)**

Run: `sed -i 's/(ADR-0012; API planned)/(ADR-0012; read-only API built in stage 1)/' AGENTS.md`
Run: `grep -n "ADR-0012; read-only" AGENTS.md` → one line.

- [ ] **Step 4: README.md and README.en.md**

Replace in `README.md`:
- Old: `- Un **trace viewer** (\`web/\`): una app Next.js que consume una API local en Python (FastAPI, \`src/dllm_planners/api/\`), según ADR-0012. Planificado y todavía no construido: hoy hay solo el scaffold de Next.js.`
  New: `- Un **trace viewer** (\`web/\`): una app Next.js que consume una API local de solo lectura en Python (FastAPI, \`src/dllm_planners/api/\`), según ADR-0012. Etapa 1 construida (corridas, vista de una corrida, comparador); la etapa 2 (chat con pedidos) está planificada.`
- Old: `\`web/\` contiene el scaffold del trace viewer en Next.js (ver \`web/AGENTS.md\`); la API local que lo alimenta va en \`src/dllm_planners/api/\` (planificada, ADR-0012).`
  New: `\`web/\` contiene el trace viewer en Next.js (ver \`web/AGENTS.md\`); la API local de solo lectura que lo alimenta está en \`src/dllm_planners/api/\` (ADR-0012).`

Replace in `README.en.md`:
- Old: `- A **trace viewer** (\`web/\`): a Next.js app backed by a local Python API (FastAPI, \`src/dllm_planners/api/\`), per ADR-0012. Planned and not built yet: only the Next.js scaffold exists today.`
  New: `- A **trace viewer** (\`web/\`): a Next.js app backed by a read-only local Python API (FastAPI, \`src/dllm_planners/api/\`), per ADR-0012. Stage 1 is built (runs, single-run view, comparator); stage 2 (chat that launches requests) is planned.`
- Old: `\`web/\` holds the Next.js trace viewer scaffold (see \`web/AGENTS.md\`); the local API that feeds it goes in \`src/dllm_planners/api/\` (planned, ADR-0012).`
  New: `\`web/\` holds the Next.js trace viewer (see \`web/AGENTS.md\`); the read-only local API that feeds it is in \`src/dllm_planners/api/\` (ADR-0012).`

- [ ] **Step 5: scripts/README.md**

Read `scripts/README.md` first and match its existing format. Add entries for `scripts/serve.py` (the read-only trace API on 127.0.0.1, one process, no model) and `scripts/export_openapi.py` (writes `web/openapi.json`; run after API changes). Do not change the other entries.

- [ ] **Step 6: Check and commit**

Run: `uv run pytest -q` → passes (docs only; this confirms nothing else moved).
Run: `git diff --stat` → only the listed doc files.

```bash
cd /c/dev/dllm-planners && git add ARCHITECTURE.md web/AGENTS.md AGENTS.md README.md README.en.md scripts/README.md && git commit -m "docs: update repo rules and readmes for the built viewer"
```

---

### Task 19: Verification and hand-off

No commit unless a gate fails and a fix is needed (then fix, re-run, and commit that fix on its own with a `fix(...)` message).

- [ ] **Step 1: Full Python gates**

Run: `uv run ruff format --check .` → clean.
Run: `uv run ruff check .` → clean.
Run: `uv run pytest` → all pass. Record the summary line: passed, skipped (tokenizer cache tests), deselected (gpu).

- [ ] **Step 2: Full web gates**

Run: `pnpm --dir web test` → all pass.
Run: `pnpm --dir web check:types` → up to date.
Run: `pnpm --dir web lint` → clean.
Run: `pnpm --dir web build` → succeeds; the route list shows `/`, `/runs/[runId]/[sampleId]`, `/compare`, and `/api` is not built (it is a rewrite).

- [ ] **Step 3: Drift check of the OpenAPI document**

Run: `uv run python scripts/export_openapi.py` then `git status --short web/openapi.json`.
Expected: no change to `web/openapi.json` (empty status). If it changed, the committed file was stale: commit the regenerated file as `build(api): regenerate openapi document`, then run `pnpm --dir web gen:types` and `pnpm --dir web check:types`.

- [ ] **Step 4: Manual verification (Ciro)**

The executor does not run the servers. Ask Ciro to run, from the repo root:
- Terminal 1: `uv run python scripts/serve.py`
- Terminal 2: `pnpm --dir web dev`
- Open `http://localhost:3000` and check against the real `runs/` (the 5 measured runs; the three `qwen3-0.6b-mdlm-topk-steps64` runs share one prompt and should form one group):
  1. The groups list shows every run once, with planner, regime, forwards and tokens; "Comparar grupo" appears for the three-run group.
  2. Open a run. The prompt pills show `<|im_start|>`, `<think>` and `</think>` as special pills; hovering shows the raw piece. The canvas has no `Ġ` or `Ċ` text.
  3. Scrub with the mouse: no animation while dragging; release and step with ←/→; Home and End go to the start and end; Space plays and pauses.
  4. The decision panel: candidates sorted by confidence, the threshold marker when the run has a `tau`, top-5 chips, and one reason tag per revealed token.
  5. Compare the group: canvases move together; a shorter run stops at its last forward; the best value per row is violet.
  6. Reduced motion (OS setting): the reveal changes opacity only.
  7. Projector and contrast: not verified by tests; the test checks solid text tokens only [measured: contrast test, n = 2 tokens on 2 grounds].
- Stop the servers.

- [ ] **Step 5: Hand-off report**

The final report to Ciro lists:
- The branch, the commits (one per task), and that nothing was pushed or PR-ed.
- Items that need Ciro's decision:
  1. `httpx` (dev group) for TestClient, gate G1 in Task 2 (and what changes if refused).
  2. Node ≥ 22.18 required by the web test runner (verified on Node 24.13.1 only).
  3. `<|endoftext|>` in content tokens: not special-cased (measured absent in 5 runs; definition to confirm).
  4. `prompt_is_special` meaning: "added token" (includes `<think>`), not "special".
  5. `default-groups = ["dev", "api"]` in pyproject: the API group installs with plain `uv run`.
  6. Comparison restricted to one group (409 otherwise).
  7. The JSX contract comment does not reach the rendered HTML (TSX has no HTML comments).
  8. Not built: `canvas_ids`, the broken-word metric (open in H-001), SSE, stage 2.
- The gate results from Task 19 Steps 1–3, with the pytest summary line.
- The PR review requirement: AGENTS.md requires one human review for the trace schema and the rules changes; Ciro opens the PR.

---

## Self-review against the design note and the request

| Requirement | Where it is covered |
|---|---|
| Visual direction contract, first task, `{/* */}` in body, ≤150 words per block, FORM and FINISH lines | Task 1 |
| Approved deps; httpx as a flagged gate | Task 2, gate G1 |
| Pydantic single source, strict, nullable as measured, fixed pairs as `list[int]` | Task 3 |
| OpenAPI export, committed document, drift test 1 | Task 4 (export), Task 8 (regenerated), Task 19 Step 3 |
| Drift test 2: writer output validates against the models | Task 3 (integration test), Task 6 (new fields) |
| Drift test 3: `check:types` script | Task 11 |
| Gaps 1–5: prompt fields, manifest prompt, id pieces, prompt hash, char span and `words_out` | Tasks 5, 6 |
| Gap 3 for old traces: tokenizer-only fill behind an injectable loader, tests never touch the network | Tasks 5 (`fill_missing`), 7 (`TokenizerCache`), tests inject loaders |
| Gap 4: group key, groups endpoint, compare requires one group | Tasks 7, 8 |
| Gap 8: derived summary, populations stated | Tasks 7 (`summary.py`), `Summary` descriptions |
| Gap 6: `block` documented as absolute start | Task 3 (`StepRow.block` description) |
| Gap 7: `canvas_ids` | Not built; reported in Task 19 Step 5 |
| Read-only endpoints: health, runs, groups, run, sample, compare | Tasks 4, 8 |
| Ids validated by regex and resolved path inside `runs/` | Task 7 (`paths.py`), tests |
| `create_app` without side effects; `serve.py` on 127.0.0.1, one process, no model | Tasks 4, 8, 9 |
| CORS only `http://localhost:3000` | Tasks 4, 8 (tests) |
| Rewrite `/api/:path*`; `output: 'export'` and `images.unoptimized` removed | Task 10 |
| Typed client, server-side absolute URL, no fetching in Client Components | Tasks 12, 14, 15, 16, 17 |
| Pure canvas logic with fixture tests (lazy blocks, forced reveals, tail past stop, clamp) | Task 13 (`canvas.test.ts`, `segments.test.ts`) |
| No raw byte-level pieces shown as text | Task 13 (`tokenText`), Tasks 16, 17 |
| Spanish UI copy | Tasks 14–17 |
| Shell: OKLCH tokens, nebula on a fixed pseudo-element, SVG grain, Geist, sidebar with run groups | Task 14 |
| Contrast: text meets WCAG AA (measured by test) | Task 14 (`contrast.test.ts`) |
| Runs and groups page, no generic card grid | Task 15 |
| Viewer: prompt strip with special pills; canvas hero with defrost; co-run underline; glass timeline with ticks; violet play; ←/→ Home End; no animation while dragging; Base UI Slider | Task 16 |
| Decision panel: candidates with confidence bars and threshold, top-5, `why` tags | Tasks 13, 16 |
| Reduced motion: opacity only | Task 16 (CSS), Task 19 Step 4 |
| Comparator: 2 to 4 canvases on one forward index, clamp, telemetry table with tabular numbers and the best value in violet | Tasks 13, 17 |
| Impeccable contract retained through later layout edits | Task 14 edits the layout around the Task 1 comment |
| Rules and readmes updated; "planned" markers removed | Task 18 |
| Manual verification by Ciro, then gates | Task 19 |

Gaps found and fixed in this pass: the sample bundle's `id_pieces` duplication (decided: one copy inside `result`); the comparator's duplicated playback logic (moved to `usePlayback`); the summary's population ambiguity (stated in descriptions and tests); the `prompt_is_special` name against the spec (defined as "added token" and reported).
