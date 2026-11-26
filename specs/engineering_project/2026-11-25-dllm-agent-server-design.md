---
status: approved by Franco 2026-11-25 (design); not reviewed by the rest of the team
author: franco
written_by: claude-code
created: 2026-11-25
branch: fs/docs-engineering-project-spec
---

# Engineering project: a dLLM inference server driven by agents

This is the design a builder (human or Claude Code) plans from. It states what to build, why,
what is decided, and what is left to the builder. Every factual claim about this repo was read
in the code on 2026-11-25; claims about external tools are sourced (URL) and must be re-checked
against the docs before code is written (AGENTS.md, "Claims and evidence").

## 1. Intent

The team's engineering project (the course deliverable, separate from the paper) must apply
**agentic AI** concepts. The base idea comes from Juan Wisznia (conversation with the team,
2026-11): build an **inference server for diffusion LLMs (dLLMs)** that

- holds many conversations at once and keeps the client as thin as possible;
- lets the user switch the **planner** (which positions to unmask at each step) per request;
- shows, live, how the text is revealed and **where words break** (the H-001 phenomenon);
- **never loses data**: every request keeps its full trace, not a one-bit outcome, so the
  analysis can change later without rerunning (Juan's explicit warning).

On top of that server we add agents (chosen approach, section 4):

1. a **research agent** that uses the server as a set of tools to answer planner questions
   ("which planner is fastest in Spanish without breaking words?") and writes a report;
2. later, **simulated users**: several agents with personas that chat with the server in
   Spanish and English, to generate load and real multi-turn data.

Why this is worth doing beyond the course: the research agent turns the existing harness into
something the team can query in plain language, and the server produces conversational data
(multi-turn, both languages) that the benchmark runs do not have.

## 2. Goals, non-goals, anti-goals

Goals
- G1. A server that accepts concurrent chat requests, schedules them onto one GPU, decodes them
  with the existing loops and planners, and streams the reveal process to the client.
- G2. Full persistence: each generation is a trace v0 run (manifest + steps + result) plus the
  conversation it belongs to; each agent session is stored in full (every model call, tool call,
  tool result, token usage, cost).
- G3. A web chat page (in `web/`) that shows the reveal live, step by step, with broken words
  highlighted, and a planner selector.
- G4. A tool layer over the server, exposed both to our own agent and as an **MCP server**, so
  any MCP client (Claude Code included) can use it.
- G5. A research agent with an explicit agent loop written by us, model-agnostic, run with a
  local open-weights model (no API credits); budgets and human approval gates; sessions that can
  be evaluated. Claude Code connected over MCP is the zero-cost agent client for development and
  demos.
- G6 (phase 5). Simulated users (multi-agent) that hold conversations with the server.
- G7. Each phase teaches named agentic-AI concepts (section 3) and the docs say where each
  concept lives in the code.

Non-goals
- No training or fine-tuning (repo-wide rule).
- Not a production or public service: no auth system, no multi-GPU, no horizontal scaling.
- Not a replacement for `scripts/bench.py`: benchmark numbers for the paper still come from the
  bench and `speed/`, never from the server.
- No new decoding loop: the server calls `decode()` and `decode_batch()`; it does not
  reimplement forwards, caches or planners.

Anti-goals (would make it a failure even if it runs)
- Losing data: a generation or an agent session whose trace is not on disk.
- Speed or quality numbers produced by the server presented as research results (they are
  demo/exploratory unless a run follows the bench protocol).
- An agent that can spend GPU hours without a cap and a human approval.
- Breaking a repo invariant silently (section 6).

## 3. Agentic-AI concepts this project covers

Short definitions; each is tied to the phase that implements it.

| Concept | What it is | Where |
|---|---|---|
| Tool | A function with a name, a description and a JSON input schema that the model may ask to call; the harness, not the model, executes it | Phase 3 |
| Agent loop (ReAct) | Model reasons, requests a tool call, harness runs it, result goes back, repeat until the model stops (`stop_reason` is no longer `tool_use`) | Phase 4 |
| Harness | The program around the model: runs tools, keeps history, enforces limits | Phase 4 |
| MCP | Model Context Protocol: a standard way to expose tools to any agent client | Phase 3 |
| Memory / state | What persists across steps (conversation history) and across sessions (notes, past reports) | Phases 4-5 |
| Guardrails | Hard limits the harness enforces: budgets, allowed tools, human approval for costly actions | Phase 4 |
| Human in the loop | The agent proposes a GPU-heavy action; a human approves or rejects it | Phase 4 |
| Planning | The agent writes a plan (which runs, which metric) before acting; the plan is logged | Phase 4 |
| Evaluation | Measuring whether the agent did the task well: tasks with a known answer, graded | Phase 4 |
| Multi-agent | Several agents with roles (personas) interacting with one environment | Phase 5 |
| Observability | Full transcript of every model call and tool call, with tokens and cost | Phases 4-5 |

## 4. Approaches considered

All three share the server (phases 1-2); they differ in the agent's role.

- **A. The agent uses the server as tools (research agent).** Covers every concept above and is
  useful to the team. Cost: GPU time needs hard caps. **Chosen** (Franco, 2026-11-25).
- **B. Simulated users (multi-agent).** Agents with personas chat with the server; load test and
  conversation data. Fewer concepts (no rich tool use or planning). **Chosen as phase 5**, on the
  same server.
- **C. Agent inside the server (router that picks the planner per request).** Rejected: simple
  rules (language, latency budget) do the same job; the agent adds little.

## 5. What exists today (reuse, do not rebuild)

Read in the repo on 2026-11-25:

- `decoding/loop.py` `decode()`: batch-1 loop for every model (planner, windows, stop policy).
- `decoding/batch_loop.py` `decode_batch()`: batched Fast-dLLM v2 loop, `selection="planner"`
  records per-step rows; one planner and one `max_new_tokens` per call; the batch runs to
  completion (static batching, no request joins mid-batch).
- `decoding/planners/`: `build_planner(count, grouping, tau=, k=)`; count rules `top-k`,
  `top-k-schedule`, `threshold`, `threshold-prefix` (PARD); grouping rules `co-reveal`,
  `one-per-word`, `random-paced`, `no-adjacent-pair`, `shifted-boundary`, ...
- `trace/`: trace v0 writer/reader, manifest, `StepRow` (`cand`, `conf`, `top_ids`, `top_p`,
  `chosen`, `tok`, ...); `trace/pieces.py` presentation fields.
- `metrics/broken_words.py` (`broken_words@1`), `analysis/broken_words_v2.py`; tokenization word
  maps in `tokenization/words.py`.
- `api/`: local read-only FastAPI app (`scripts/serve.py`, 127.0.0.1) over `runs/`, `results/`,
  `configs/experiments/`, `datasets/`; OpenAPI exported to `web/openapi.json`.
- `web/`: Next.js trace viewer and Benchmarks pages; it already renders traces step by step.
- `models/fake.py` (`FakeAdapter`, `FakeTokenizer`) and a CPU stub for the batched loop
  (`tests/integration/test_batch_loop_planner.py`): enough to build and test everything on CPU.
- `specs/comparison_experiment/worker/`: an autonomous Claude worker already ran checkpoint 4 on
  the L4 VM; its launcher shows how the team caps and logs an agent.

Facts that shape the design:

- **Batch composition changes outputs.** With the sub-block cache, the refresh rule is
  batch-wide (`.any()`), so other rows can change a row's tokens and reveal schedule [measured on
  the CPU stub, `decoding/batch_records.py` docstring]. The server must record, per generation,
  which requests shared its batch.
- `decode_batch()` only serves Fast-dLLM v2. Other models (LLaDA, Dream, Qwen3 MDLM) go through
  `decode()` one request at a time.
- The 4090 is shared by four people and the L4 VM costs money; long GPU jobs need a human's OK
  (AGENTS.md).
- **Hosting** (decided by Franco, 2026-11-25): all development and tests run on CPU with the fake
  adapter and the batched-loop stub. GPU only for demos: Fast-dLLM v2 1.5B on the 4090, started by
  hand after telling the group, stopped after the demo. The server never keeps a model loaded
  unattended.

## 6. Constraints and repo rules this project touches

- **ADR needed (decision for the team, not for the builder).** `ARCHITECTURE.md` says "No
  user-facing serving: the only server is a local-only research API (127.0.0.1, no auth), allowed
  per ADR-0012". Correction found in phase 0 (2026-11-25): ADR-0012 (accepted) already plans a
  stage 2 of that API that decodes on request in one GPU thread with a resident model loaded on
  demand. What is new is batching concurrent requests, conversations and the agent tool surface:
  `vault/40-decisions/ADR-0015-interactive-server-and-agent-tools.md` (`proposed`) extends stage 2
  with them. The team accepts or rejects it before phase 1 code. Everything binds to 127.0.0.1.
- **New dependencies need approval (AGENTS.md).** Expected: `mcp` (MCP Python SDK). No paid API
  SDK (phase 4 runs a local model through `transformers`, already a dependency). Ask before
  adding each.
- Research-first: phase 0 writes `vault/10-research/investigations/2026-11-25-dllm-agent-server.md`
  before any code.
- Invariants that stay: one loop owns forwards and counters; planners stay pure; seeds recorded;
  NFE counted in the loop; trace schema append-only (new fields only, never reinterpreted).
- Big change: it is a new subsystem, so it goes through a PR with one human review.

## 7. Design by phase

Each phase ends with something runnable and tested on CPU (fake adapter / stub); GPU runs are
human-run.

### Phase 0. Research note and ADR proposal
- Investigation note (Spanish, vault conventions) with: dLLM serving prior art (SGLang dLLM
  support, dInfer, dLLM-Serve, BlockServe: block-level continuous batching), MCP Python SDK,
  tool calling in agent loops, what we reuse vs build.
- Draft ADR text for "local interactive inference server" for the team to accept or reject.

### Phase 1. Inference server core (G1, G2)
- New subpackage (proposed: `src/dllm_planners/serving/`), separate from the read-only `api/`.
- One **GPU worker** owns the loaded model (one model per server process) and is the only code
  that calls `decode()` / `decode_batch()`.
- A **request queue** and a **scheduler**: requests that share model, planner config and
  `max_new_tokens` bucket are grouped into a batch for `decode_batch()`; the scheduler waits up
  to a short window to fill a batch, then runs it (static micro-batching, because
  `decode_batch()` cannot add rows mid-run). Non-Fast-dLLM v2 models run one at a time.
- **Conversations**: a conversation is a list of turns; each turn's prompt is the chat template
  applied to the history; each assistant turn is one generation = one trace run.
- **Streaming** (decided by Franco, 2026-11-25): phase 1 uses **replay**. The generation runs to
  completion, then the server streams its recorded steps as reveal events `{step, positions,
  tokens, conf}`, then a final event with text and counters. No change to `decode()` or
  `decode_batch()`. True live streaming (a passive, read-only step observer in the loops) comes in
  phase 2 as its own PR with human review, because it changes a shared core contract. The reveal
  is out-of-order (that is the point of a dLLM), so the client renders a masked canvas, not
  appended text. Transport: SSE (proposed; WebSocket acceptable if the builder finds SSE
  insufficient).
- **Persistence**: every generation writes a normal run dir under a server runs root (trace v0 +
  manifest with git SHA, model revision, planner config, seed) plus a server record: conversation
  id, turn, request time, queue wait, batch id and the ids of the other requests in that batch.
- **Reproducibility vs batching** (Claude's call): `decode_batch()` keeps the official schedule
  unchanged. A request may ask for `isolated: true` and then runs at batch 1, so its output does
  not depend on other users; otherwise its record lists the batch it shared.
- HTTP endpoints (shape left to the builder): create conversation, post a user turn with planner
  settings, stream the generation, get a conversation, list planners and models.

### Phase 2. Live chat page (G3)
- First, the live step observer PR (see phase 1, Streaming); the page works on replay until it
  merges.
- A page in `web/` (follows `web/AGENTS.md`): chat on the left; on the right the current
  generation's canvas, masks filling in step by step, tokens colored by the step that revealed
  them, broken words highlighted with the existing broken-word definitions; planner selector per
  turn; link to the full trace in the existing viewer.

### Phase 3. Tool layer and MCP server (G4)
- A small set of tools with strict JSON schemas, implemented once and exposed two ways:
  in-process to our agent (phase 4) and as an MCP server (MCP Python SDK, streamable HTTP or
  stdio). Proposed tools:
  - `list_models`, `list_planners`
  - `generate(prompt | conversation_id, model, planner, max_new_tokens, seed)` -> run id, text,
    NFE, tokens per forward
  - `get_trace_summary(run_id)` -> per-step reveal counts, co-reveal, broken words
  - `score(run_ids, metric)` -> metric rows from the existing scorers
  - `compare(run_ids_a, run_ids_b, metric)` -> paired summary with CIs from `analysis/`
  - `budget_status()` -> GPU seconds and agent tokens used / left
  - `read_results(experiment, ...)` -> committed bench results (`results/<exp>/summary.csv`,
    `report.json`), read-only, reusing `api/service.py`. Committed results are the evidence; new
    `generate` runs are exploratory (Claude's call, 2026-11-25).
- Every tool call is logged with inputs, outputs and duration.
- Claude Code connects to the MCP server as a client (`claude mcp add ...`, MCP SDK docs, page "real-host"), so the team has a working agent over these tools as soon as this phase lands, at no extra cost.
- Process layout (Claude's call): the server is one process that owns the GPU; the agent is a separate
  process that reaches the tools over HTTP, the same path MCP clients use. The agent's harness
  applies the approval gate before it sends a costly call, so nothing waits in the server queue
  for approval.

### Phase 4. Research agent (G5)
- **No paid API** (decided by Franco, 2026-11-25). Two agent clients over the same phase 3 tools:
  - **Claude Code over MCP** (no extra cost: the team already uses it). Available as soon as
    phase 3 lands; used for development and demos. Its permission prompts are the human-in-the-loop
    gate.
  - **Our own agent loop** (the course's core deliverable), written against a small model
    interface (`chat(messages, tools) -> reply with optional tool calls`) and run with a **local
    open-weights instruct model**. Default candidate: `qwen2.5-7b-instruct-ar`, already pinned in
    `configs/models.yaml` as an AR baseline. Phase 4 research checks how that model's chat template
    expresses tool calls and how reliably it emits them [hypothesis: a 7B picks tools less
    reliably than a frontier model; unmeasured]. Another backend (a hosted model, if credits ever
    exist) plugs into the same interface.
- **Explicit agent loop** (send, read the reply, parse tool calls, run them, append the results,
  repeat until the model answers without a tool call) so the team can read and explain each
  step, including what happens when the model emits a malformed call.
- **GPU sharing**: the agent model and the dLLM server would share the 4090. Whether
  Fast-dLLM v2 1.5B and a 7B instruct model fit together in 24 GB is unmeasured; fallbacks are a
  smaller agent model or running the two at different times.
- Guardrails enforced by the harness, not the prompt: max turns, max GPU seconds, max agent
  tokens, allowed tool list; any `generate` beyond a small free quota pauses for **human approval**
  (CLI prompt or a page button).
- Session flow: the agent writes a plan first (logged), runs tools, writes a final report in
  Markdown with every number linked to its run ids, and labels claims measured / hypothesis as
  AGENTS.md requires.
- Every session stores the full transcript (requests, responses, tool calls and results, usage).
- **Evaluation**: a small set of tasks with known answers from our committed results, for
  example "on MGSM with Fast-dLLM v2, is PARD tau 0.9 slower in Spanish than in English in
  tokens per reveal forward?" Committed answer: 1.76 es vs 2.25 en, pooled per language as
  sum(`n_kept`) / sum(`n_kept_fwds`) over `per_sample` rows of run
  `cp4-dllm-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0` in `results/cp4-dllm-mgsm/report.json` (50522 /
  28671 and 49159 / 21853) [measured, recomputed 2026-11-25]. Two task kinds: answerable from
  committed results (tests tool use and traceability), and needing a few small new runs (tests
  planning and the budget gate). Graded on: correct conclusion, numbers traceable to runs,
  budget respected.

### Phase 5. Simulated users (G6)
- N persona agents (language es or en, topic, style) hold multi-turn chats with the server
  concurrently; an orchestrator starts them and stops at a budget.
- Output: load metrics (queue wait, batch sizes, throughput) and a conversation dataset with
  full traces.
- Model for personas: the same local model interface as phase 4 (no paid API).

## 8. What is left to the builder

- Exact endpoint paths and payloads, internal module layout, SSE vs WebSocket details.
- Scheduler window length and batch size limits (start from the memory check numbers of
  checkpoint 0, `results/comparison-final/checkpoint-0/tables/memory.md`).
- Storage layout of the server records (JSON lines next to runs is fine).
- How the approval gate is presented (CLI first is fine).

## 9. Open questions (for the team)

- Q1. Does the team accept the ADR for a local interactive server (section 6)? Blocks phase 1.
- Q2. Course requirements: deliverables, deadline, grading criteria. They may reorder phases.
- Q3. Closed (Franco, 2026-11-25): no paid API. Claude Code over MCP plus our own loop on a local
  open model. Open instead: does the agent model fit on the 4090 next to the dLLM server?
- Q4. Does the conversation data from phase 5 feed the paper? If yes, it needs a preregistered
  protocol, not ad-hoc runs.

## Sources

- SGLang dLLM support: https://lmsys.org/blog/2025-12-19-diffusion-llm
- dInfer: https://arxiv.org/abs/2510.08666
- dLLM-Serve: https://arxiv.org/abs/2512.17077
- BlockServe: https://arxiv.org/abs/2607.08930
- MCP Python SDK docs: https://py.sdk.modelcontextprotocol.io/
- Claude Agent SDK (alternative harness, not chosen): https://code.claude.com/docs/en/agent-sdk/agent-loop

These were found by web search on 2026-11-25 and not yet read in full; phase 0 reads them.
