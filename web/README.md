# web/ — trace viewer

Local web app to inspect and compare decode runs of the `dllm-planners` harness. Stage 1 (built, merged to `main` on 2026-10-21) is read-only: it shows the runs that `scripts/run.py` and the bench wrote under `runs/`. The Benchmarks pages (built on `cv/feat-benchmark-viewer`, pending human review) show the bench experiments from `results/<exp>/`, `configs/experiments/` and `datasets/`. Stage 2 (a chat that launches one request with several planners) is planned.

Architecture: [ADR-0012](../vault/40-decisions/ADR-0012-trace-viewer-architecture.md). This Next.js app talks to a local FastAPI app (`src/dllm_planners/api/`) that reads `runs/` and, per [ADR-0013](../vault/40-decisions/ADR-0013-api-read-scope-results.md) (proposed), `results/`, `configs/experiments/` and `datasets/`. Rules for agents: [AGENTS.md](AGENTS.md). Visual system: [DESIGN.md](DESIGN.md). Product record: [PRODUCT.md](PRODUCT.md).

## Quick start

Requirements:

- Python env synced with `uv sync`, run from the repo root. It installs the `dev` and `api` groups by default.
- Node ≥ 22.18 (`engines` in `package.json`).
- pnpm 10.33 (`packageManager` in `package.json`).

```bash
# once
uv sync
pnpm --dir web install

# terminal 1, repo root: the API on http://127.0.0.1:8000
uv run python scripts/serve.py            # --runs-dir --results-dir --configs-dir --datasets-dir PATH  --port 8000

# terminal 2, repo root: the app on http://localhost:3000
pnpm --dir web dev
```

Open http://localhost:3000. You need at least one run in `runs/`. `runs/` is gitignored, so a fresh clone (another machine) starts empty: copy whole run folders (`runs/<run_id>/` with `manifest.json` and `samples/`) from the machine that produced them, or make new ones. To make one (this loads model weights, so ask the team first if the GPU is shared):

```bash
uv run python scripts/run.py --model qwen3-0.6b-mdlm --prompt "¿Por qué el cielo es azul?" --chat --planner topk --steps 64
```

### Environment

| Variable | Default | Used by |
|---|---|---|
| `DLLM_API_URL` | `http://127.0.0.1:8000` | `next.config.ts` (the `/api/*` rewrite) and `src/lib/api/client.ts` (server-side fetches). Set it before `pnpm dev` / `pnpm build` if the API uses another port. |

### Old traces and the tokenizer

Some runs were written before the presentation fields existed: `prompt_pieces`, `id_display`, `char_span` and others. For those, the API rebuilds the fields by loading **only the tokenizer** of the run's model at the pinned revision; it never loads weights. If the tokenizer is not in the local Hugging Face cache, `transformers` downloads it, which is a few MB. Offline, the run page shows a 503 notice. A failed load is cached for 60 s and then retried. Runs written by the current harness carry the fields and need no tokenizer.

## Commands (inside `web/`)

| Command | What it does |
|---|---|
| `pnpm dev` | Dev server on :3000 |
| `pnpm build` / `pnpm start` | Production build and server. Don't run `build` while `dev` is running: both use `.next/`. |
| `pnpm test` | Unit tests of the pure logic (`node --test`, native TS type stripping) |
| `pnpm lint` | ESLint (eslint-config-next) |
| `pnpm gen:types` | Regenerates `src/lib/api/schema.d.ts` from `openapi.json` |
| `pnpm check:types` | Fails if `schema.d.ts` is out of date with `openapi.json` (drift check) |

When the API models change:

1. Run `uv run python scripts/export_openapi.py` from the repo root. It rewrites `web/openapi.json`.
2. Run `pnpm gen:types`.
3. Commit both files.

Pytest also fails if `openapi.json` drifts from the app.

## What was built (stage 1)

**Pages** (`src/app/`)

- `/`: runs table, one row per run. It has a summary band (runs, models, prompts, and NFE/token per run) with the mascot perched on the chart card. Below it: search, model and planner filters, sortable columns, and selection of 2–4 runs of the same prompt to compare them.
- `/runs/[runId]/[sampleId]`: single-run viewer, made of:
  - the full prompt as the model saw it, with special tokens as pills;
  - the **token canvas** at the selected forward. Masked positions are frosted cells; tokens revealed in this forward "defrost" (blur → sharp, with a violet glow) and stay marked. Pieces of one word revealed together share an underline, which is data for H-001;
  - a **sample selector** (previous / next, a dropdown with an "Ir" button that commits the choice, and keys P / N) over the run's finished samples; hidden when the run has one sample, as every CLI run does;
  - the **timeline**: one tick per forward, play/pause, and keys ←/→/Home/End/Space;
  - the **decision panel**: candidates with confidence against τ, top-5 alternatives and the reason (`why`) for each reveal.
- `/compare?runs=a,b,…`: comparator. 2–4 runs of the same group (model + revision + prompt) share one timeline, aligned by forward index; each run shows where it ended, and a telemetry table sits below. Without `runs` it lists the questions answered with two or more planners; each opens one run per planner with the same token limit.
- `/benchmarks`: one card per experiment (status, progress, models, flags such as a stale report).
- `/benchmarks/[exp]`: one experiment: metadata and provenance, banners (stale, unscored, in progress, ...), the rate selector (token and type levels), the summary table, the rate chart against realized parallelism, the forest plot of paired differences, progress per cell and the prompts with outputs. Charts are hand-written SVG.
- `/benchmarks/[exp]/prompts/[sampleId]`: one dataset item across every cell: previous / next prompt (among the prompts with outputs), one card per cell grouped by model (a wrapping grid per model; checked with 6 cells, not yet with 21), the kept text with OOV / duplicate highlights and their co-reveal, a legend, and a link to the run viewer. Without metric rows (`results/<exp>/metrics/` is gitignored) the cells show plain text marked "sin puntuar".
- Every metric on these pages is labelled provisional (`broken_words@1`, not reviewed by a human).
- `not-found.tsx`: 404 page.

**Code map** (`src/`)

| Path | Role |
|---|---|
| `components/shell/` | App frame: navigation sidebar on the dark ground (collapsible to an icon rail, a drawer under 760px), floating main panel, `TopBar` with a back button and breadcrumb, `Notice`/`LoadFailure` states |
| `components/brand/Mascot.tsx` | Original pixel-cell mascot (SVG + CSS keyframes, no dependency): diffusion-style reveal on mount, blink, breathing, hover ripple, `state="busy"`, two "masked" cells that unmask; static under `prefers-reduced-motion` |
| `components/runs/` | Home: summary band, toolbar, table, compare-group chooser (CSS modules) |
| `components/viewer/` | Run viewer: prompt strip, token canvas, timeline (Base UI Slider), decision panel, playback and keyboard hooks |
| `components/compare/` | Comparator view, end markers, telemetry table |
| `components/bench/` | Benchmarks pages: experiments list, summary and progress tables, rate chart, forest plot, prompt comparison, provisional badge |
| `lib/api/` | Typed API client (`client.ts`) over the generated `schema.d.ts`; errors keep the API's `{detail}` |
| `lib/trace/` | Pure logic: reveal index per forward, render segments (text sliced from `output_text` by `char_span`, never raw byte-level pieces), decisions, planner labels |
| `lib/runs/`, `lib/compare/`, `lib/brand/` | Pure helpers for the table, the sample selector (`sampleNav.ts`), comparator metrics and the mascot's seeded order (all with tests) |
| `lib/bench/` | Pure helpers of the Benchmarks pages: notices, formats (decimal comma), chart scales and layout, forest rows, highlight spans, prompt columns (all with tests) |
| `app/globals.css` | Tokens (OKLCH), nebula and grain, shell and viewer styles; see `DESIGN.md` |

**Data flow.** Server Components fetch from the API with `apiForServer()` (`DLLM_API_URL`, `cache: "no-store"`) and pass the data as props to Client Components. Client Components never fetch. The browser rebuilds the canvas for each forward from `steps`, so moving the timeline makes no requests.

**Notes**

- Next 16.4.2 has breaking changes. Read `node_modules/next/dist/docs/` before changing Next code (see `AGENTS.md`).
- Dynamic route params arrive percent-encoded in this Next version; `lib/routes.ts` decodes them.
- `next.config.ts` keeps CSS modules out of the Tailwind Turbopack loader. Without that, `*.module.css` imports come back empty.
- AR baselines (`paradigm: autoregressive`) carry a neutral `AR` mark next to the model key: runs list, group chooser, run viewer, Benchmarks lists, summary and progress tables, charts, forest plot and prompt view. Their co-reveal is shown as "0 por construcción" (zero by construction, a control), never as a measured value. The mark comes from the API's `paradigm` field: runs read it from the manifest (`manifest.model.paradigm`), bench cells and experiments from the registry.
- Dependencies: `motion`, `@base-ui/react`, and `openapi-typescript` (dev).

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "No hay conexión con la API local" | The API is not running, or it is on another port. Start `scripts/serve.py`, or set `DLLM_API_URL`. |
| A run page shows 503 | An old trace needs its tokenizer, and it could not be loaded (offline). Connect once, or regenerate the run. |
| Empty table | `runs/` is empty, or `--runs-dir` points elsewhere. |
| Prompt view shows "sin puntuar" everywhere | `runs/` exists but there are no metric rows in `results/<exp>/metrics/` (gitignored). Run `uv run python scripts/bench.py score <spec>` (no GPU). Without `runs/` (a fresh clone) the cells show as not done instead. |
| Styles missing after `build` while `dev` runs | Both share `.next/`. Stop one, delete `.next/` and start again. |
| `pnpm test` fails with a syntax error | Node is older than 22.18. |
| In `pnpm dev`, the page renders but nothing reacts (play, keys, sample selector) | Open `http://localhost:3000`, not `http://127.0.0.1:3000`. Seen on 2026-10-26 in headless Edge: through 127.0.0.1 the dev page did not hydrate, through localhost it did. That Next dev's cross-origin check for dev resources causes it is a guess (see `allowedDevOrigins` in the Next docs). |
| Trace text garbled in a Windows console | Set `PYTHONIOENCODING=utf-8` when you print traces from Python. |
