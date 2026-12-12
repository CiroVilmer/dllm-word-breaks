# dLLM Viewer and Agent Lab

**English** · [Español](README.es.md)

A local app for **watching a diffusion language model write**: at every pass through the network, which positions it reveals and why. On top of that sits an **agent lab**: a chat server for the model, an agent and simulated users that work with it, and tools exposed over MCP. Every session is recorded so it can be replayed step by step.

It is part of [`dllm-planners`](../README.en.md), a UDESA research project on dLLM planners in Spanish. The agent lab is the team's deliverable for an agentic-AI course. The interface is in Spanish; page names below carry an English gloss.

![The run viewer at pass 41 of 117: the text revealed so far, with word pieces underlined; the positions still masked, shown as empty cells; and, on the right, each candidate's confidence against τ = 0.90, the top-5 tokens and the reason for the reveal.](docs/screenshots/run-viewer.jpg)

<sub>The viewer at pass 41 of 117: what was revealed and, on the right, why the planner revealed it.</sub>

**Contents:** [The idea](#the-idea) · [Features](#features) · [How it is built](#how-it-is-built) · [Getting started](#getting-started) · [Where things are stored](#where-things-are-stored) · [What has been tested](#what-has-been-tested-and-what-is-missing) · [Development](#development) · [Troubleshooting](#troubleshooting)

## The idea

An autoregressive model writes one token after another. A **masked diffusion language model** (dLLM, such as Fast-dLLM v2 or LLaDA) starts with the answer's positions masked and reveals some of them at each pass through the network (a *forward pass*). Fast-dLLM v2 works through the answer in blocks of 32 positions. The **planner** decides which positions to reveal and how many: one at a time, *k* at a time, or every position whose confidence clears a threshold τ.

Revealing more positions per pass saves passes, but it can cost quality. In Spanish, many words span several tokens: 33% of words under the Fast-dLLM v2 tokenizer, versus 6% in English [measured on FLORES+: [table 35](../results/comparison-final/checkpoint-0/tables/35.csv)]. One question the project asks is whether revealing several pieces of the same word in one pass breaks that word ([H-001](../vault/20-hypotheses/H-001-co-reveal-broken-words.md), a draft hypothesis).

Studying that means seeing the decision, not just the final text. For every pass, the app shows what was revealed, with what confidence, against which threshold and why, and it lines planners up side by side.

The engineering project builds on this. It puts the dLLM behind a server and gives it users: simulated users (personas) who chat with it, an agent that does research with tools, and any MCP client, such as Claude Code. Everything is recorded, and the web app replays it step by step.

| Part | Pages | What it is for |
|---|---|---|
| Research viewer | Corridas (Runs), Comparar (Compare), Benchmarks | Inspecting harness runs and experiment results |
| Agent lab | Cómo funciona (How it works), Chat, Agentes (Agents), Personas, Conceptos (Concepts) | Chatting with the dLLM and replaying agent and simulated-user sessions |

## Features

### Cómo funciona — How it works (`/how-it-works`)

Replays three recorded sessions on a diagram of the system:
- an **agent with human approval**;
- a **chat with simulated users**;
- **Claude over MCP**.

Each step highlights who talks to whom, which tool is in use and which agentic-AI concept is at play. The dLLM's replies are revealed pass by pass. The scenes are set in `configs/walkthrough.yaml`. With `?auto=1` the page loops, as an exhibition mode for a booth.

![How it works, step 3 of 9 of the agent scene: the diagram highlights the path from the tools to the dLLM; on the right are the agent's task, its call to generate, and the dLLM's reply being revealed at pass 68.](docs/screenshots/how-it-works.jpg)

### Corridas — Runs and the run viewer (`/`, `/runs/<run>/<sample>`)

The runs table has search, model and planner filters, and columns for NFE (number of passes), tokens, NFE per token and time. The viewer is shown in the screenshot at the top of this page:
- the token canvas at the chosen pass, where masked positions are empty cells and pieces of a word revealed together share an underline;
- the decision panel beside it: the candidates with their confidence against τ, the top-5 tokens and the reason behind each reveal.

Navigate with ← → Home End Space.

### Comparar — Compare (`/compare`)

Lists the questions that have two or more runs and opens one column per planner on a shared timeline. A telemetry table below gives NFE, passes per token, time and tokens. A tag flags what differs between the runs, such as the count rule or the regime.

Runs of one base model can be compared too: the base, its LoRA adapters and its AR mode. When the models differ, each column label starts with its model key. `?sample=<id>` opens any sample the runs share. In Benchmarks, an item's page links here with "Comparar en el tiempo" (up to the first four cells with an output).

![Two planners on the same question at pass 71: threshold-prefix (PARD) with τ = 0.7 against τ = 0.9. The τ = 0.7 column shows «¡Poraro!» underlined: a broken word whose pieces were revealed together.](docs/screenshots/compare.jpg)

### Benchmarks (`/benchmarks`)

Presents the results of the project's three experiments the way a paper would: numbered figures and tables, 95% intervals, and the source file of every number in the caption.
- Each experiment has its own page («estudios», *studies*) with a view per checkpoint.
- There is also a page per bench spec (`/benchmarks/<exp>`) and a view of each dataset item across all cells.
- Metrics are labeled provisional.
- The human approvals shown come from `src/dllm_planners/api/approvals.yaml` and the `HUMAN_APPROVED` files.

![Benchmarks: the card for experiment 1, with its question, its setup, the approved checkpoints and figure 1, quality against the number of tokens revealed per pass.](docs/screenshots/benchmarks.jpg)

### Chat (`/chat`)

Chat with the dLLM and choose the planner for each request: planner, τ or k, grouping, token limit and seed. Each reply has «Ver cómo se generó» (*see how it was generated*), which replays it pass by pass, and a link to the full viewer. Saved conversations are grouped by planner, with per-planner statistics. With no model loaded, the page is read-only.

### Agentes — Agents (`/agents`)

Lists the sessions of our own agent, how each one ended, and its grade. Each session shows:
- the task;
- every tool call and its result;
- token counts and the final answer;
- the agentic-AI concepts of each event.

The approvals panel is the human in the loop. Generations beyond the free quota wait here when the agent runs with `--approve-via web` and a chat server is up.

![An agent session: the grade (conclusion, traceability and budget), the final answer and the event list with its concepts. There are two calls to generate, and the second one carries its human approval.](docs/screenshots/agent-session.jpg)

### Personas — Simulated users (`/personas`)

Lists the simulated-user runs with their counts: personas, rounds, replies and how many replies the detectors flagged. Each conversation replays as a chat at 0.5× to 8× speed, with every reply revealed step by step. Text flagged by the detectors is highlighted.

![The es-cocina persona's conversation: a recipe from the dLLM with the repeated word «al» highlighted and, below it, the broken-word detector's flag.](docs/screenshots/personas.jpg)

### Conceptos — Concepts (`/concepts`)

Shows the agentic-AI concepts the system covers: tool, agent loop, harness, MCP, memory, guardrails, human in the loop, planning, evaluation, multi-agent and observability. Each comes with its definition, where it lives in the code and the recorded sessions where it appears. The list comes from `src/dllm_planners/api/concepts.py`. The page is not in the sidebar; the concept tags link to it.

## How it is built

```mermaid
flowchart LR
  subgraph clients["Who uses the dLLM"]
    W["Browser<br/>web/ (Next.js)"]
    P["Simulated users<br/>scripts/personas.py"]
    A["Our agent<br/>scripts/agent.py"]
    C["Claude Code or another<br/>MCP client"]
  end
  subgraph serve["scripts/serve.py (one process, 127.0.0.1:8000)"]
    API["Read-only API"]
    CHAT["Chat server<br/>queue and batches"]
  end
  MCP["MCP server<br/>scripts/mcp_server.py"]
  TOOLS["7 tools<br/>with a budget"]
  D[("dLLM<br/>Fast-dLLM v2")]
  RUNS[("runs/<br/>traces, chats, sessions")]

  W -->|reads| API
  W -->|chats| CHAT
  P -->|messages in rounds| CHAT
  A -->|calls| TOOLS
  C --> MCP --> TOOLS
  TOOLS -->|HTTP| CHAT
  CHAT --> D
  CHAT -->|records| RUNS
  A -.->|session| RUNS
  P -.->|session| RUNS
  RUNS --> API
```

**`scripts/serve.py`** is always the web app's backend. With no flags it is a local, read-only API over the repo's files (`runs/`, `results/`, `configs/` and `datasets/`, among others) and never loads a model ([ADR-0012](../vault/40-decisions/ADR-0012-trace-viewer-architecture.md); [ADR-0013](../vault/40-decisions/ADR-0013-api-read-scope-results.md), proposed). The Next.js app reaches it through a rewrite of `/api/*`.

**Chat server** (`serve.py --chat-model <key>`; [ADR-0015](../vault/40-decisions/ADR-0015-interactive-server-and-agent-tools.md), proposed):
- Adds the `/api/chat` routes and loads the dLLM onto the GPU with the first request.
- Each request picks its own planner: `threshold`, `topk` or `threshold-prefix` (PARD), with τ or k and a grouping.
- A single worker serves a queue. With Fast-dLLM v2, requests that share their planner settings and token limit are decoded together, in batches of up to 8 (`--chat-max-batch`).
- Each reply is stored as a run with its full trace.
- `--chat-stub` runs the same routes on the CPU with a noise model.

**Tools** (`src/dllm_planners/agents/tools.py`):
- There are seven: `list_planners`, `generate`, `get_trace_summary`, `score_broken_words`, `compare`, `read_results` and `budget_status`. Both our agent and the MCP server use them.
- Only `generate` touches the GPU, and a budget enforced in code limits it: 20 generations and 600 s of GPU time by default.
- When a tool fails, the error goes back to the agent as data (`is_error` over MCP) so it can recover.

**Our agent** (`scripts/agent.py`):
- An agent loop around a local open model, Qwen2.5-7B-Instruct, with no paid API.
- It is bounded by limits on turns, tokens and allowed tools, plus the budget.
- The first 3 generations are free. Each one after that waits for a person to approve it, in the terminal or on the Agentes page.
- `agent.py eval` grades 3 tasks on conclusion, traceability and budget. Traceability checks that the tools the answer cites responded without error.

**Simulated users** (`scripts/personas.py`):
- Another model plays the users, each with a language, a topic and a style. For example, `es-cocina`: home cooking, informal Rioplatense Spanish.
- They chat in rounds: all messages of a round go out together, so the server's batches fill up.
- By default they all use one planner (`--planner`). With `--planners`, each persona requests a different one, in rotation.
- `--swap-models` lets the persona model and the dLLM take turns on the GPU.
- `personas.py failures` flags every reply with automatic detectors: broken words, loops, wrong language, empty replies, replies cut at the token limit, and personas that echo the model.

### Real decoding versus replay

| What | Does the model run? |
|---|---|
| The Corridas, Comparar, Benchmarks, Agentes, Personas and Cómo funciona pages | **No.** They read recorded traces and sessions. |
| Chat with `--chat-model` | **Yes, on the GPU.** The reply is decoded in full and **then** animated from the stored trace. It is not streamed. |
| Chat with `--chat-stub` | **Yes, but on the CPU, with a noise model.** The decoding loop and the planners are the real ones. It exists to test the page; nothing it produces is data. |
| The `agent.py`, `personas.py` and `mcp_server.py` processes | They run from the terminal, never from the web app. They use the GPU and need the chat server. The web app shows their sessions and, with a chat server up, lets you approve the agent's generations. |

## Getting started

The agent-lab pages show recorded sessions. Without the demo archive (section 1), or without running the agent and the simulated users yourself (section 3), they stay empty.

Requirements:
- Python with [uv](https://docs.astral.sh/uv/). `uv sync` installs the repo's dependencies, the API included.
- Node 22.18 or newer (`engines` in `package.json`).
- pnpm 10.33 (`packageManager` in `package.json`).

```bash
# once, from the repo root
uv sync
pnpm --dir web install
```

You always need two terminals, both started from the repo root: the API (`serve.py`, on :8000) and the app (`pnpm --dir web dev`, on :3000). Open **http://localhost:3000**, not `127.0.0.1:3000` (see [Troubleshooting](#troubleshooting)).

### 1. Browse the recorded demo (no GPU)

`runs/` is not in git. The demo runs ship as a separate archive, `dllm-demo-runs-20261210-v2.tar.gz` (17 MB). It is not in a shared location yet, so ask the team for it. It holds two folders:
- `runs/s004/`: chats, simulated-user runs and agent sessions with Fast-dLLM v2, recorded on the lab's s004 GPU;
- `runs/mcp-test/`: the Claude Code session over MCP.

```bash
# from the repo root: extract runs/ only
# (the archive also holds configs/walkthrough.yaml, identical to the repo's)
tar -xzf dllm-demo-runs-20261210-v2.tar.gz runs/
# in Git Bash, if the archive path starts with C:, add --force-local

# terminal 1
uv run python scripts/serve.py \
  --runs-dir runs/s004/chat/runs --chat-dir runs/s004/chat \
  --agent-sessions-dir runs/s004/agent-sessions \
  --persona-sessions-dir runs/s004/persona-sessions

# terminal 2
pnpm --dir web dev
```

What to expect with this launch:
- **Cómo funciona** looks for its sessions in `runs/s004/` and `runs/mcp-test/` relative to the repo root, whatever the flags.
- **Some links return 404.** The generations of the two agent sessions from 2026-12-10 live in `runs/s004/chat-20261210T024828Z/` and `runs/s004/chat-20261210/`. With this `--chat-dir`, their links on Agentes return 404. Cómo funciona still finds them, because `configs/walkthrough.yaml` sets its own `chat_dir`.
- **Corridas and Comparar** show the s004 chat replies. To browse the experiment runs, start `serve.py` with no flags.

### 2. Try the chat without a GPU

```bash
uv run python scripts/serve.py --chat-stub
```

This needs the Fast-dLLM v2 1.5B tokenizer in the local Hugging Face cache, and does not download it. `scripts/download_models.py fast-dllm-v2-1.5b` fetches it, along with the weights. The chats go to `runs/chat-stub/` and are not data.

### 3. With a real model (the GPU is shared: tell the group first)

```bash
# once: the weights (over 2 GB: ask before downloading)
uv run python scripts/download_models.py fast-dllm-v2-1.5b

# the chat server: loads the model on the first request (tested with fast-dllm-v2-1.5b and -7b)
uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b

# in another terminal: our agent (Qwen2.5-7B, about 15 GB, from the local cache)
uv run python scripts/agent.py run --task "..." --approve-via web   # or: agent.py eval

# simulated users, then the detector flags (this step needs no GPU)
uv run python scripts/personas.py run --personas configs/personas/starter.yaml
uv run python scripts/fetch_dictionaries.py && uv run python scripts/fetch_lid.py   # once
uv run python scripts/personas.py failures runs/persona-sessions/<session>

# Claude Code as the agent, over MCP
claude mcp add dllm-tools -- uv run python scripts/mcp_server.py
```

- The Nemotron keys are refused as `--chat-model`.
- `agent.py` and `personas.py` load weights from the local cache only. `--allow-download` fetches missing ones; ask first if they are over 2 GB.
- If the persona model and the dLLM do not fit on the GPU together, use `personas.py run --swap-models`.
- Every option is listed under "Commands" in the root [`AGENTS.md`](../AGENTS.md).

### 4. Exhibition mode (for a booth)

```bash
pnpm --dir web build && pnpm --dir web start
```

The production build hides Next's development indicator. Then open `/how-it-works?auto=1`, which loops. Do not run `build` while `dev` is running: both use `.next/`.

## Where things are stored

| What | Default location | Contents |
|---|---|---|
| Harness runs | `runs/<run_id>/` | `manifest.json` and, per sample, `samples/<sample>/steps.jsonl` (one record per pass) and `result.json` |
| Chat | `runs/chat/` (`--chat-dir`) | `records.jsonl`, `conversations/` and `runs/` (one run per reply) |
| Agent sessions | `runs/agent-sessions/<UTC>-adhoc/` (`run`) or `<UTC>-eval/<task>/` (`eval`) | `transcript.jsonl`, `calls.jsonl` and `answer.md`; `eval` writes `grades.json` to `<UTC>-eval/` |
| Simulated-user runs | `runs/persona-sessions/<UTC>/` | `run` writes `personas.jsonl`, `run.json` and `load.json`; `personas.py failures` adds `failures.json` |
| MCP calls | `runs/agent-tools/calls.jsonl` | Tool and budget log |
| Cómo funciona scenes | `configs/walkthrough.yaml` | Which sessions to replay |
| Personas and agent tasks | `configs/personas/*.yaml`, `configs/agent_eval/tasks.yaml` | Configuration |

## What has been tested and what is missing

No one has reviewed these conclusions yet. Agent and simulated-user figures are exploratory and are never used as paper data.

- **Simulated users with real models.** On s004's RTX 4090, a Fast-dLLM v2 7B server answered Qwen2.5-7B personas. There were 4 runs (8, 93, 90 and 91 replies), with no errors and no missing replies [measured: [2026-12-04-s004-demo-run](../vault/30-experiments/2026-12-04-s004-demo-run.md)].
- **MCP with a real model.** A scripted client exercised all 7 tools. Claude Code, acting as the agent, solved an evaluation task, and the grader passes it [measured: [2026-12-05-mcp-real-model](../vault/30-experiments/2026-12-05-mcp-real-model.md)].
- **Our agent.** The evaluation of 2026-12-04 passes 2 of 3 tasks with the original grader and 1 of 3 with the corrected one [measured: [2026-12-04-s004-demo-run](../vault/30-experiments/2026-12-04-s004-demo-run.md)]. The 1-of-3 figure is a regrade that did not rewrite `grades.json`, so the Agentes page still shows 2 of 3.
- **The web app.** All 17 views were checked in headless Chrome against the s004 demo. The chat was tested end to end with `--chat-stub`: create a conversation, send a message, receive the reply and replay it. No JavaScript errors occurred (2026-12-11, n = 1; the check left no log in the repo).

Known limits:
- **No live streaming:** a reply is decoded in full, then replayed.
- **Memory** lasts only within a session.
- **Planning is minimal:** the prompt asks for a plan, and Qwen 7B does not write one in the recorded sessions.
- **Human in the loop:** the recordings hold two real approvals, one in each of the 2026-12-10 agent sessions, both made in the terminal. Approval from the web app has been tested on the CPU only.
- **Passing the grader does not mean a clean session:** traceability checks only the tools the answer cites, so a session can pass with many failed calls.
- **The detectors are automatic:** they flag problems of form (broken words, loops, language), not of content. They are not an error rate.
- **Visible `<|im_end|>`:** it shows up as text at the end of some replies in the chat bubbles. The token canvas renders it correctly.

## Development

Commands, run inside `web/`:

| Command | What it does |
|---|---|
| `pnpm dev` | Development server on :3000 |
| `pnpm build` / `pnpm start` | Production build and server |
| `pnpm test` | Tests of the pure modules (`node --test` with type stripping; Node 22.18 or newer) |
| `pnpm lint` | ESLint (eslint-config-next) |
| `pnpm gen:types` | Regenerates `src/lib/api/schema.d.ts` from `openapi.json` |
| `pnpm check:types` | Fails when `schema.d.ts` is out of sync with `openapi.json` |

When the API models change:
1. Run `uv run python scripts/export_openapi.py` from the repo root. It rewrites `web/openapi.json`.
2. Run `pnpm gen:types`.
3. Commit both files. Pytest also fails when `openapi.json` drifts from the app.

Environment variable:

| Variable | Default | Used by |
|---|---|---|
| `DLLM_API_URL` | `http://127.0.0.1:8000` | The `/api/*` rewrite in `next.config.ts` and the server-side fetches in `src/lib/api/client.ts`. Set it before `pnpm dev` or `pnpm build` if the API runs on another port. |

**Data flow.**
- Server Components fetch from the API with `apiForServer()` (`cache: "no-store"`) and pass the data to Client Components as props.
- A few components read from the browser with `apiForBrowser()`, through the rewrite: the chat, Cómo funciona, the approvals panel and the study files.
- The viewer rebuilds the canvas for each pass from the `steps`, so moving the timeline makes no requests.
- Domain logic lives in Python, behind the API, and is not reimplemented in TypeScript: token pieces, grouping, metrics, intervals, detectors and concept tags.

Code map:

| Path | Contents |
|---|---|
| `src/app/` | Pages (App Router) |
| `src/components/shell/` | App frame: sidebar, `TopBar`, notice and error states |
| `src/components/viewer/`, `compare/`, `runs/` | Run viewer (canvas, timeline, decision panel), comparator and runs table |
| `src/components/bench/` | Benchmarks: experiments, studies, hand-written SVG charts, forest plot and per-item view |
| `src/components/chat/` | Chat: conversation, reply replay and per-planner statistics |
| `src/components/agents/`, `personas/` | Agent sessions (events, concept tags, approvals panel) and simulated-user runs |
| `src/components/walkthrough/` | Cómo funciona: system diagram, player and concept grid |
| `src/lib/` | Pure logic with tests (`*.test.ts`): `api/` (typed client), `trace/`, `compare/`, `bench/`, `chat/`, `agents/`, `walkthrough/` and more |
| `src/app/globals.css`, `DESIGN.md` | Color tokens (OKLCH) and the visual system |
| `../src/dllm_planners/api/` | The API: read routes, chat store, sessions, Cómo funciona and concepts |
| `../src/dllm_planners/serving/` | Chat server: worker, scheduler, store, stub and approval queue |
| `../src/dllm_planners/agents/` | Tools, agent loop, limits, evaluation, simulated users, detectors and MCP server |

Notes:
- **Next 16 changes APIs.** Read `node_modules/next/dist/docs/` before touching Next code (see [`AGENTS.md`](AGENTS.md)).
- **Route parameters** arrive percent-encoded; `src/lib/routes.ts` decodes them.
- **CSS modules.** `next.config.ts` keeps them out of the Tailwind loader; without that, `*.module.css` imports come back empty.
- **Autoregressive baselines** (`paradigm: autoregressive`) carry an `AR` mark. Their co-reveal reads «0 por construcción» (*zero by construction*): a control, never a measured value.
- **Old traces.** Some predate the presentation fields. For those, the API rebuilds the fields by loading **only the model's tokenizer**, never its weights. If the tokenizer is not cached, it downloads it (a few MB). Offline, the page shows a 503; a failed load is retried after 60 s.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| «No hay conexión con la API local» (*no connection to the local API*) | The API is not running, or it runs on another port. Start `scripts/serve.py` or set `DLLM_API_URL`. |
| Cómo funciona says «No se encontró la sesión» (*session not found*) | `configs/walkthrough.yaml` uses paths from the repo root. The demo runs must sit in `runs/s004/` and `runs/mcp-test/` (see [Browse the recorded demo](#1-browse-the-recorded-demo-no-gpu)). |
| Agentes or Personas show no sessions | By default they are read from `<runs-dir>/agent-sessions` and `<runs-dir>/persona-sessions`. Pass `--agent-sessions-dir` and `--persona-sessions-dir`. |
| An agent generation opens a 404 | The reply lives in another chat store. Start `serve.py` with the `--chat-dir` where the session was recorded. |
| The chat says «No hay un modelo de chat cargado» (*no chat model loaded*) | Expected without `--chat-model` or `--chat-stub`. Saved conversations stay readable. |
| `--chat-stub` exits with a tokenizer error | The Fast-dLLM v2 1.5B tokenizer is not in the local Hugging Face cache (see [Try the chat without a GPU](#2-try-the-chat-without-a-gpu)). |
| The runs table is empty | `runs/` is empty, or `--runs-dir` points elsewhere. |
| A run page shows a 503 | An old trace needs its tokenizer and it could not be loaded. Connect once, or regenerate the run. |
| An item view shows «sin puntuar» (*unscored*) in every cell | The metric rows in `results/<exp>/metrics/` are missing; that folder is gitignored. Run `uv run python scripts/bench.py score <spec>` (no GPU). |
| In `pnpm dev`, the page renders but nothing responds | Open `http://localhost:3000`, not `127.0.0.1:3000`. Seen in headless Edge on 2026-10-26. The cause may be Next's development-origin check; that is unverified. |
| Styles are missing after `build` while `dev` runs | Both share `.next/`. Stop one, delete `.next/` and start again. |
| `pnpm test` fails with a syntax error | Node is older than 22.18. |

## Further reading

- Engineering project:
  - [project map](../vault/50-maps/engineering-project.md): phases, tests and concepts;
  - the design of each phase in [`specs/engineering_project/`](../specs/engineering_project/);
  - [design of Cómo funciona](../vault/10-research/investigations/2026-12-09-how-it-works-page.md).
- Architecture: [ADR-0012](../vault/40-decisions/ADR-0012-trace-viewer-architecture.md), [ADR-0013](../vault/40-decisions/ADR-0013-api-read-scope-results.md) and [ADR-0015](../vault/40-decisions/ADR-0015-interactive-server-and-agent-tools.md), the last two proposed.
- The app:
  - [`AGENTS.md`](AGENTS.md): agent rules and status;
  - [`DESIGN.md`](DESIGN.md): visual system;
  - [`PRODUCT.md`](PRODUCT.md): product record;
  - [viewer runbook](../vault/55-runbooks/runbook-trace-viewer.md).

The vault notes linked here are in Spanish.
