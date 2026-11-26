# Phase 2 design: chat page (replay) and agent sessions pages

Status: draft for Franco's approval (2026-11-26). Parent spec:
`specs/engineering_project/2026-11-25-dllm-agent-server-design.md`, phase 2 (G3) and G7.

## 1. Intent

The course deliverable must show the agentic-AI topics seen in the course (Franco, 2026-11-26).
Today the agents of phases 3-5 leave everything in JSONL files that only a developer reads.
Phase 2 adds pages to the existing web app (`web/`) so a reader (the course, the team) can:

- chat with the dLLM server and watch each reply being revealed step by step, with broken words
  marked and a planner selector per turn (the parent spec's phase 2 page, on **replay**);
- open any agent session (phase 4) or simulated-users session (phase 5) and see, event by event,
  what the agent did, with each event labelled by the agentic-AI concept it shows (planning,
  tool use, guardrails, human in the loop, evaluation, multi-agent, observability, ...);
- read one concept map page: each concept, a one-line definition, where it lives in the code,
  and links to sessions that show it (parent spec G7).

## 2. Goals, non-goals, anti-goals

Goals
- W1. `/chat`: a conversation list and one conversation view. Posting a turn with planner settings,
  a status while it waits (queued / running), then the reply replayed with the existing
  `RunViewer` from the request's bundle; a link to that bundle's full viewer.
- W2. `/agents`: the list of agent sessions (ad-hoc and eval) and one session view: task, plan,
  each turn's model output, tool calls with arguments and results, guard events (limits, denied
  approvals), the final answer and, for eval sessions, the grade (conclusion, traceable, budget).
- W3. `/personas`: the list of simulated-users runs and one run view: the personas, each persona's
  conversation (its messages and the server replies, linked to their bundles), warnings and
  interrupts, and the `load.json` metrics with their n and their "exploratory" note.
- W4. `/concepts`: the concept map, served by the API from one Python table (single source).
- W5. Every event shown in W2-W3 carries its concept label(s) from that same table.

Non-goals
- **No live step observer** (Franco, 2026-11-26: deferred). No change to `decode()`,
  `decode_batch()`, the scheduler or the trace schema. The chat page works on replay.
- No running agents or persona runs from the web (they stay CLI, human-run on GPU). The pages
  only read their sessions.
- No editing or deleting sessions; no auth (local tooling on 127.0.0.1, as today).

Anti-goals
- Domain logic in TypeScript (`web/AGENTS.md`): parsing transcripts, concept tagging, word flags
  and metrics stay in Python behind the API; the pages order, label and draw.
- A page that hides a failure: a session stopped by a limit, a denied approval, a failed grade or
  a missing reply must be visible, not filtered out.
- Claims presented as results: agent and persona numbers carry the exploratory label the CLIs
  already write.

## 3. Approaches (chosen, Franco 2026-11-26)

Scope: **C** (chat page on replay + agent sessions pages), over A (chat only) and B (chat plus
the live observer, which touches the decoding core and teaches no agentic concept).

- Sessions reach the web through **new read-only API routes in Python** (chosen) rather than
  Next reading the JSONL files (would put domain logic in TypeScript and tie the web to the file
  layout).
- The chat page shows a generation with **SSE for status, then the bundle replayed in
  `RunViewer`** (chosen) rather than animating the SSE `step` events (they carry token ids, not
  pieces or word flags, so the web would have to rebuild them).

## 4. Decided parts of the how

API (Python, `src/dllm_planners/api/`; all read-only, no model loaded)
- `GET /api/agent-sessions`, `GET /api/agent-sessions/{id}`; `GET /api/persona-sessions`,
  `GET /api/persona-sessions/{id}`; `GET /api/concepts`. An id is the session's path under its
  sessions root (`<stamp>-adhoc`, `<stamp>-eval/<task>`, `<stamp>`), validated against path
  traversal like run ids.
- Sessions roots default to `<runs-dir>/agent-sessions` and `<runs-dir>/persona-sessions` (where
  the CLIs write); `scripts/serve.py` gets `--agent-sessions-dir` and `--persona-sessions-dir`.
  The runs listing already skips directories without `manifest.json`, so these never pollute it.
- Agent session detail: `start` info, the plan, turns (model output text, tool calls, tool
  results, guard events), `end` (stop reason, tokens, generations), `answer.md`, and the grade
  from the eval's `grades.json` when present. `model_input` events are not sent (each repeats the
  whole history); the detail reports their count and the last prompt size instead.
- Persona session detail: `run.json`, `load.json`, and per persona the ordered conversation built
  from `message`, `posted` and `reply` events, plus warnings, interrupts and `persona_end`.
- Concept table: one Python module (for example `api/concepts.py`) listing for each concept an
  id, an English name, a Spanish name and one-line definition, the code locations (repo paths),
  and the transcript event kinds that show it. Starting list: the parent spec's section 3 table
  (tool, agent loop, harness, MCP, memory/state, guardrails, human in the loop, planning,
  evaluation, multi-agent, observability). Each session event in the detail responses gets
  `concepts: [ids]` from this table.
- Chat routes are already served (`/api/chat/*`, ADR-0015 proposed) when `serve.py` runs with
  `--chat-model`. They get exported into `web/openapi.json` (today they are missing) and typed
  with `pnpm gen:types`, as `web/AGENTS.md` requires.

Web (`web/`, follows `web/AGENTS.md`, `web/DESIGN.md`, `web/PRODUCT.md`; interface copy in
Spanish)
- New sidebar entries: Chat, Agentes, Personas, Conceptos.
- `/chat`: needs the chat server; when `/api/chat/info` is unreachable or 404 the page says how to
  start it (`serve.py --chat-model ...`) instead of failing. Planner selector from
  `/api/chat/planners`. One turn at a time per conversation (the server already refuses a turn
  while the previous one runs).
- `/chat/requests/[rid]`: one reply's bundle in `RunViewer` (chat runs live in the chat store, so
  the existing `/runs/...` viewer cannot open them). Persona and agent session pages link here.
- Session and concept pages: server components that fetch the API; event lists with concept
  chips; failures (limits, denials, failed grades, missing replies) styled as notices.
- Tests: pure modules under `web/src/lib/` with `pnpm test` (node --test); Python routes with
  pytest over fixture sessions written by the real CLIs' code paths (scripted models, fake
  backend).

### Builder-check answers (Claude's calls, 2026-11-26)

- **Sessions and their reply bundles are readable with no model and no GPU.** A read-only reader
  of the chat store lives in `api/` (records, conversations and runs under `<chat-dir>`, default
  `runs/chat`), and `serve.py` reads that store always, not only with `--chat-model`. Its routes:
  - `GET /api/chat-store/conversations`;
  - `GET /api/chat-store/conversations/{id}`;
  - `GET /api/chat-store/requests/{rid}/bundle`.

  `/chat/requests/[rid]` reads that route, so links from session pages work offline. A reply
  whose request id is not in the local store (a session from another machine or another
  `--chat-dir`) shows a notice ("esta respuesta no está en el chat store local"). That is an
  accepted failure state.
- **`serving/` gets only an additive typing change, with no behavior change.** Its chat routes
  get pydantic `response_model`s so the generated types are real. `scripts/export_openapi.py`
  builds the app with a stub `ChatService`, so the chat routes reach `web/openapi.json`. Listing
  conversations goes through the read-only store reader in `api/`, with no new route in
  `serving/`.
- **`/chat` lists every conversation in the store,** people's and personas'. The store does not
  record who started a conversation. The persona pages link to their own conversations.
- **The concept links are computed.** `/api/concepts` returns the static table plus, for each
  concept, up to 5 sessions found by scanning the sessions roots, newest first. The table holds
  no session ids, because `runs/` is gitignored.
- **Tagging is one Python function, `concepts_for(event)`, with simple rules on fields,** tested
  with pytest:
  - a guard event about approval → human in the loop;
  - a guard event about a limit → guardrails;
  - a `generate` tool call → tool use plus human in the loop when its approval is logged;
  - `plan` → planning.

  The table lists the concepts. The function maps events to them.
- **Concept names in both languages.** Each concept has an English id, a Spanish name and a
  Spanish definition shown in the UI, plus an English name for the docs.

## 5. Constraints

- No new dependencies (Python or web).
- No behavior change to `serving/` (typing only, see above); no change to `decoding/`, the trace
  schema, or accepted ADRs. The API's read scope
  stays under `runs/` (the sessions roots are inside it by default).
- Root AGENTS.md stays <= 150 lines (it is at 149: the `serve.py` line changes in place, no new
  line); `web/AGENTS.md` status section updated.
- Claims labelled; unreviewed work flagged.

## 6. Left to the builder

- Exact response models and field names (pydantic, exported to OpenAPI).
- Page layouts within the existing design direction; how concept chips look.
- Polling vs SSE for the chat status (SSE keepalive exists; polling `GET /requests/{rid}` is fine).
- Pagination of session lists (not needed at current sizes).

## 7. Open

- The concept list is the parent spec's table, written by us. Whether it matches the course
  syllabus is unknown; Franco can add or rename concepts in the one Python table.
- The chat page can only be tried for real with a model on the GPU (human-run).
