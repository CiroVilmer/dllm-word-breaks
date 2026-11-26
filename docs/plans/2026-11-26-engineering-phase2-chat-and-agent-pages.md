# Phase 2 Chat and Agent Sessions Pages Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Web pages that show what the agents of phases 3 to 5 did, with each event labelled by its agentic-AI concept; a concept map; and a chat page that replays each dLLM reply in the existing viewer. Everything is readable with no model and no GPU.

**Architecture:** Python owns all the logic, and the web only orders, labels and draws.
- New read-only modules in `src/dllm_planners/api/`:
  - `concepts.py`: the concept table and `concepts_for`;
  - `sessions.py`: readers for agent and persona sessions;
  - `chat_store.py`: a reader of the chat store;
  - `session_routes.py`: the routes for all three.
- Typing-only `response_model`s on `serving/routes.py`.
- `create_app` gets the sessions and chat-store roots.
- New pages in `web/src/app/` reuse `RunViewer` for every reply.

**Tech Stack:** FastAPI + pydantic, pytest; Next 16.4.2 + React 19.3, `node --test`, ESLint, openapi-typescript. No new dependencies.

**Spec:** `specs/engineering_project/2026-11-26-phase2-chat-and-agent-sessions-design.md` (approved by Franco 2026-11-26, including the "Builder-check answers" section). Research note: `vault/10-research/investigations/2026-11-26-chat-and-agent-pages.md`.

## Global Constraints

- No new dependencies. Node comes from nvm: run `export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh"` before any `pnpm` command (Node 22.23.5, pnpm 10.33.0).
- No behavior change in `serving/`: only `response_model`s and the pydantic models they need. No change to `decoding/`, the trace schema or accepted ADRs.
- API stays read-only except the existing `/api/chat` POSTs; new routes are GET only, load no model, and validate every id segment with `check_run_id` and keep resolved paths inside their root (`paths.is_inside`).
- Domain logic stays in Python (`web/AGENTS.md`): concept tagging, grouping persona events into threads, and summaries are API output. TypeScript holds only presentation helpers.
- Before writing any Next code, read the relevant guide in `web/node_modules/next/dist/docs/` (App Router pages, dynamic and catch-all segments, client components). This Next version differs from older ones.
- Interface copy is in Spanish; code and identifiers are in English. Follow `web/DESIGN.md` and the "Dirección visual" of `vault/10-research/investigations/2026-10-20-trace-viewer-design.md`.
- After any API change: `uv run python scripts/export_openapi.py`, then `pnpm --dir web gen:types`. `pnpm check:types` must pass.
- Root AGENTS.md stays at 150 lines or fewer (it is at 149): the `serve.py` Commands line changes in place.
- Concept ids (fixed): `tool`, `agent-loop`, `harness`, `mcp`, `memory-state`, `guardrails`, `human-in-the-loop`, `planning`, `evaluation`, `multi-agent`, `observability`.
- Sessions and failures are shown, never filtered: limits, denials, failed grades, missing replies and errors.

## Review Focus

1. A transcript with a truncated last line (a session killed mid-write): the reader skips only that line, the detail reports it (`corrupt_lines: 1`), and the page shows a notice.
2. A session id with `..`, an absolute path, or more than 2 segments: refused with 400 and no file read; an eval id `<stamp>-eval/<task>` works.
3. A persona reply whose `request_id` is not in the local chat store: `/chat/requests/[rid]` shows "esta respuesta no está en el chat store local", not an error page.
4. Sessions roots or a chat dir that do not exist yet (fresh clone): every list route returns `[]` and `/api/concepts` returns the table with no examples.
5. The chat page with no chat model loaded (`/api/chat/info` 404 or unreachable): the page explains how to start `serve.py --chat-model`, while past conversations stay readable from the store.

---

### Task 1: Concept table and tagger

**Files:**
- Create: `src/dllm_planners/api/concepts.py`
- Test: `tests/unit/api/test_concepts.py`. Check whether `tests/unit/api/` exists; if it doesn't, put the test next to the existing API tests and follow their layout.

**Interfaces:**
- Produces:
  - `Concept(id: str, name_es: str, name_en: str, definition_es: str, code: tuple[str, ...])`, frozen;
  - `CONCEPTS: tuple[Concept, ...]`, in the fixed id order. `code` lists repo paths that exist;
  - `concepts_for(source: Literal["agent", "persona"], event: dict) -> list[str]`, with ids ordered as in `CONCEPTS` and no duplicates.
- Rules for `concepts_for`:
  - Agent source:
    - `start` → harness, observability;
    - `model_output` → agent-loop, plus tool when `tool_calls` is not empty;
    - `plan` → planning;
    - `tool_call` → tool;
    - `tool_result` → tool and memory-state, plus guardrails when the result error contains "is not allowed", plus human-in-the-loop when it contains "denied by the human operator";
    - `guard` with `gate` → human-in-the-loop and guardrails;
    - `guard` with `stop_reason` → guardrails;
    - `end` → observability;
    - `model_input` → memory-state.
  - Persona source:
    - `start` → multi-agent and harness;
    - `message` → multi-agent and memory-state;
    - `posted` → multi-agent;
    - `reply` → multi-agent and observability;
    - `persona_end` → multi-agent;
    - `warning` → guardrails;
    - `interrupt` → human-in-the-loop and guardrails;
    - `end` → observability.
  - Anything else → `[]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_ids_and_paths():  # ids == the fixed list; every path in every concept's code exists under ROOT
def test_agent_rules():  # one assertion per agent rule above, e.g.
    # concepts_for("agent", {"kind": "guard", "gate": "generate", "approved": False}) == ["guardrails", "human-in-the-loop"]
    # concepts_for("agent", {"kind": "tool_result", "tool": "generate", "result": {"error": "denied by the human operator: ..."}}) == ["tool", "memory-state", "human-in-the-loop"]
def test_persona_rules():  # one per persona rule
def test_unknown_kind_is_empty():  # concepts_for("agent", {"kind": "zzz"}) == []
```

- [ ] **Step 2:** `uv run pytest tests/unit/api/test_concepts.py -q`. Expected: it fails with ModuleNotFoundError.
- [ ] **Step 3:** Implement `concepts.py`. The Spanish definitions are one line each, adapted from section 3 of the parent spec. The `code` paths point to the module that implements each concept, for example `src/dllm_planners/agents/loop.py` for agent-loop and `src/dllm_planners/agents/mcp_server.py` for mcp.
- [ ] **Step 4:** Run the same test file. Expected: it passes.
- [ ] **Step 5:** Commit: `feat(api): agentic-AI concept table and event tagger`.

### Task 2: Session readers and routes

**Files:**
- Create: `src/dllm_planners/api/sessions.py`, `src/dllm_planners/api/session_routes.py`, `tests/support/sessions.py`
- Modify: `src/dllm_planners/api/app.py` (new `create_app` keywords and the router), `scripts/serve.py` (`--agent-sessions-dir`, `--persona-sessions-dir`)
- Test: `tests/unit/api/test_sessions.py`, `tests/integration/api/test_session_routes.py` (or next to the existing API route tests)

**Interfaces:**
- Consumes: Task 1, `concepts_for` and `CONCEPTS`.
- Produces pydantic models in `sessions.py`. They are exported to OpenAPI, so the field names are fixed:
  - `SessionEvent(index: int, kind: str, t: float | None, concepts: list[str], data: dict[str, Any])`, where `data` is the event without `kind` and `t`.
  - `AgentSessionSummary(id: str, kind: Literal["adhoc", "eval"], task: str | None, stop_reason: str | None, turns: int | None, agent_tokens: int | None, generations: int | None, passed: bool | None)`.
  - `AgentSessionDetail(summary: AgentSessionSummary, start: dict | None, plan: str | None, events: list[SessionEvent], answer_md: str | None, grade: dict | None, model_inputs: int, last_prompt_tokens: int | None, corrupt_lines: int)`. `events` leaves out `model_input`, and `grade` is this task's row from the sibling `grades.json`.
  - `PersonaThread(id: str, lang: str | None, topic: str | None, ended: str | None, events: list[SessionEvent])`.
  - `PersonaSessionSummary(id: str, stop_reason: str | None, rounds: int | None, n_personas: int, answered: int | None, missing: int | None)`.
  - `PersonaSessionDetail(summary: PersonaSessionSummary, run: dict | None, load: dict | None, threads: list[PersonaThread], events: list[SessionEvent], corrupt_lines: int)`. `events` holds the run-level events (`start`, `warning`, `interrupt`, `end`); each thread holds that persona's `message`, `posted`, `reply` and `persona_end`, in file order.
  - `ConceptExample(source: Literal["agent", "persona"], session_id: str, n_events: int)` and `ConceptOut(id, name_es, name_en, definition_es, code: list[str], examples: list[ConceptExample])`. `examples` holds at most 5 per concept, newest session first.
- Functions:
  - `list_agent_sessions(root: Path) -> list[AgentSessionSummary]`, newest first;
  - `agent_session(root: Path, session_id: str) -> AgentSessionDetail`;
  - `list_persona_sessions(root)` and `persona_session(root, session_id)`;
  - `concept_map(agent_root, persona_root) -> list[ConceptOut]`;
  - `check_session_id(session_id: str, *, max_segments: int) -> list[str]`.
- Routes, all GET:
  - `/api/agent-sessions`, `/api/agent-sessions/{session_id:path}`;
  - `/api/persona-sessions`, `/api/persona-sessions/{session_id}`;
  - `/api/concepts`.
  - An unknown session is a 404 (`NotFound`); a bad id is a 400 (`InvalidRequest`).
- `create_app(..., agent_sessions_dir: Path | None = None, persona_sessions_dir: Path | None = None)`. Each defaults to `<runs_dir>/agent-sessions` and `<runs_dir>/persona-sessions`.
- `tests/support/sessions.py`:
  - `make_agent_session(root, *, eval=False, deny=False, truncated=False)` writes a real session. It runs `scripts/agent.py`'s `main` with a `ScriptedChatModel` and a `make_server` client. With `deny` it scripts a `generate` past the free quota with approval off.
  - `make_persona_session(root, *, missing=False)` runs `scripts/personas.py`'s `main` the same way.

- [ ] **Step 1: Write the failing tests**

```python
def test_agent_session_detail(tmp_path):  # plan present; model_input absent from events, model_inputs >= 1; every event has concepts; answer_md has the answer
def test_eval_session_has_its_grade(tmp_path):  # id "<stamp>-eval/<task>"; kind "eval"; grade["task_id"] == task; summary.passed matches
def test_denied_generate_is_tagged_human_in_the_loop(tmp_path):  # some event has "human-in-the-loop"
def test_truncated_line_is_skipped_and_counted(tmp_path):  # append '{"kind": "tool_' -> corrupt_lines == 1, other events intact
def test_persona_threads(tmp_path):  # one thread per persona, in file order; replies carry data["record"]["request_id"]; run-level events separate
@pytest.mark.parametrize("bad", ["..", "a/../b", "/etc", "a/b/c", "a%2Fb"])
def test_bad_ids_are_400(client, bad): ...
def test_missing_roots_give_empty_lists(tmp_path):  # lists [] ; /api/concepts has all ids, examples []
def test_concept_examples_link_sessions(tmp_path):  # after one agent + one persona session: planning example is the agent one; multi-agent example is the persona one
def test_unknown_session_is_404(client): ...
```

- [ ] **Step 2:** Run the tests. Expected: they fail with ModuleNotFoundError.
- [ ] **Step 3:** Implement the readers, the routes, the `create_app` wiring and the `serve.py` flags. The readers parse each JSONL line with `json.loads`, skip and count the lines that fail, and never raise on a single bad line. A missing `transcript.jsonl` or `personas.jsonl` is still a `NotFound`.
- [ ] **Step 4:** Run the tests, plus the existing API tests (`uv run pytest tests -q -k "api or serve"`). Expected: they pass.
- [ ] **Step 5:** Commit: `feat(api): read-only agent and persona session routes with concept tags`.

### Task 3: Chat-store reader, typed chat routes, OpenAPI

**Files:**
- Create: `src/dllm_planners/api/chat_store.py` (its routes go in `session_routes.py`, or in a sibling router)
- Modify: `src/dllm_planners/serving/routes.py` (add `response_model`s only), `src/dllm_planners/api/app.py` (`chat_dir` keyword), `src/dllm_planners/api/openapi.py` (build the app with a stub `ChatService` so the chat routes are exported), `scripts/serve.py` (pass `--chat-dir` to `create_app` always), `web/openapi.json` and `web/src/lib/api/schema.d.ts` (regenerated)
- Test: `tests/unit/api/test_chat_store.py`, plus the existing OpenAPI drift test (find it with `grep -rn openapi_text tests`)

**Interfaces:**
- Consumes: `ServerStore(root)`, used read-only (`record`, `conversation`, `runs_dir`, `conversations_dir`), and `load_sample` and `load_manifest` from `api.service`.
- Produces:
  - Models `ConversationSummary(conversation_id: str, n_turns: int, last_content: str | None, updated: float)`, where `updated` is the file mtime.
  - `ChatTurn(role: str, content: str, request_id: str | None, status: str | None, error: str | None)`. `status` and `error` come from the request's record (user turns have none).
  - `ConversationDetail(conversation_id: str, turns: list[ChatTurn])`.
- Routes, all GET:
  - `/api/chat-store/conversations`, newest first;
  - `/api/chat-store/conversations/{conversation_id}`;
  - `/api/chat-store/requests/{request_id}/bundle`, which returns a `SampleBundle`, a 404 for an unknown request, and a 409 for a request without a run (an error record).
- `create_app(..., chat_dir: Path | None = None)`, defaulting to `<runs_dir>/chat`.
- Chat route `response_model`s: `ChatInfo(model_key, max_batch)`, `PlannersOut(planners, groupings)`, `NewConversation(conversation_id)`, `TurnAccepted(request_id)`, `ConversationTurns(conversation_id, turns: list[dict])`, and `ServerRecordOut`, which mirrors `ServerRecord` for `GET /requests/{rid}`. The 202 pending response stays as it is. The JSON the routes return must be identical: the existing serving tests prove it.

- [ ] **Step 1: Write the failing tests**

```python
def test_store_lists_and_reads_conversations(tmp_path):  # make_server, 1 conversation with 1 turn -> list has it; detail turns user+assistant, assistant status "ok"
def test_store_bundle_works_without_chat_model(tmp_path):  # write via make_server, then create_app(chat_dir=...) with chat=None -> bundle 200, same as /api/chat bundle
def test_store_bundle_unknown_is_404_and_error_record_is_409(tmp_path): ...
def test_missing_chat_dir_lists_nothing(tmp_path): ...
def test_openapi_has_chat_and_session_routes():  # "/api/chat/info", "/api/chat-store/conversations", "/api/agent-sessions" in create-app-for-export openapi paths; ChatInfo schema has model_key
```

- [ ] **Step 2:** Run the tests. Expected: they fail.
- [ ] **Step 3:** Implement. Then run `uv run python scripts/export_openapi.py` and `export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh"; pnpm --dir web gen:types`.
- [ ] **Step 4:** `uv run pytest tests -q -k "api or serving or chat"` and `pnpm --dir web check:types`. Expected: both pass. The serving tests are unchanged and still pass.
- [ ] **Step 5:** Commit: `feat(api): read-only chat store routes, typed chat routes in the OpenAPI document`.

### Task 4: Read-only pages (Agentes, Personas, Conceptos, chat reply)

**Files:**
- Modify: `web/src/lib/api/client.ts` (types and client methods), `web/src/lib/api/client.test.ts`, `web/src/components/shell/Sidebar.tsx`
- Create:
  - `web/src/lib/agents/concepts.ts` and `web/src/lib/agents/format.ts`, presentation helpers (a concept id → chip label from the API's concept list; event headline text per kind; durations), each with a `.test.ts`;
  - `web/src/components/agents/` (`EventList`, `ConceptChips`, `GradeCard`, `LoadCard`, `PersonaThreads`) plus CSS modules;
  - pages `web/src/app/agents/page.tsx`, `web/src/app/agents/[...id]/page.tsx`, `web/src/app/personas/page.tsx`, `web/src/app/personas/[id]/page.tsx`, `web/src/app/concepts/page.tsx` and `web/src/app/chat/requests/[rid]/page.tsx`.

**Interfaces:**
- Consumes: the Task 2 and 3 routes through new client methods: `listAgentSessions()`, `getAgentSession(id)` (each segment encoded, `/` kept between segments), `listPersonaSessions()`, `getPersonaSession(id)`, `listConcepts()`, `listChatConversations()`, `getChatConversation(id)` and `getChatBundle(rid)`.
- Pages are server components using `apiForServer()` and `load`, following `app/runs/[runId]/[sampleId]/page.tsx`. `/chat/requests/[rid]` renders `RunViewer` with `compareHref={null}`. On a 404 it renders a `Notice` with "esta respuesta no está en el chat store local" and a hint that it may come from another machine.
- Sidebar: under "Laboratorio", the disabled "Nuevo pedido · pronto" placeholder is replaced by links Chat (`/chat`), Agentes (`/agents`), Personas (`/personas`) and Conceptos (`/concepts`), with `activePrefixes` for their detail pages.
- Failures are visible:
  - a `stop_reason` other than `answered` or `all_ended`;
  - `passed === false`;
  - a guard with `approved: false`;
  - `missing > 0`;
  - `corrupt_lines > 0`.

  Each renders a `Notice` or a styled flag, never a hidden row.

- [ ] **Step 1: Write the failing tests** (`pnpm test` covers `src/**/*.test.ts`)

```ts
test("agent session id keeps its slash but encodes segments", ...)  // getAgentSession("20261126T1-eval/cp4 x") -> `${BASE}/api/agent-sessions/20261126T1-eval/cp4%20x`
test("chat bundle path", ...)  // getChatBundle("abc") -> `${BASE}/api/chat-store/requests/abc/bundle`
test("concept chip label falls back to the id", ...)  // label for an id missing from the list is the id
test("event headline per kind", ...)  // tool_call -> "Llamada a tool: read_results"; guard approved false -> "Aprobación denegada: generate #4"; reply -> "Respuesta del servidor"
```

- [ ] **Step 2:** Run `pnpm --dir web test`. Expected: the new tests fail.
- [ ] **Step 3:** Implement the client methods, the helpers, the components and the pages. Read the Next docs on catch-all segments and server components first.
- [ ] **Step 4:** Run `pnpm --dir web test`, `pnpm --dir web lint`, `pnpm --dir web check:types` and `pnpm --dir web build`. Expected: all pass.
- [ ] **Step 5:** Smoke check with real data on CPU:
  1. write one agent session and one persona session into a temporary runs dir with the Task 2 fixture helpers (`uv run python -c ...`, or a small script under the scratchpad);
  2. run `uv run python scripts/serve.py --runs-dir <tmp>/runs`, then `pnpm --dir web dev`;
  3. `curl` `/agents`, `/personas`, `/concepts` and one `/chat/requests/<rid>`.

  Expected: HTTP 200, and the session task text appears in the HTML.
- [ ] **Step 6:** Commit: `feat(web): agent sessions, persona sessions, concept map and chat reply pages`.

### Task 5: Chat page (interactive, replay)

**Files:**
- Create: `web/src/app/chat/page.tsx` (conversation list plus a "Nueva conversación" button), `web/src/app/chat/[cid]/page.tsx`, `web/src/components/chat/ChatView.tsx` (a client component), `web/src/components/chat/PlannerPicker.tsx`, `web/src/lib/chat/turns.ts` with `turns.test.ts`, and CSS modules
- Modify: `web/src/lib/api/client.ts` (browser methods `chatInfo()`, `chatPlanners()`, `newConversation()`, `postTurn(cid, content, settings)`, `getRequest(rid)`)

**Interfaces:**
- Consumes: the `/api/chat/*` routes, typed in Task 3, through `apiForBrowser()`; Task 4's `getChatConversation` and `getChatBundle`; `RunViewer`.
- `lib/chat/turns.ts`:
  - `settingsFromForm(form: {planner, tau, k, grouping, maxNewTokens, seed}) -> SettingsBody | {error: string}`. It requires tau for threshold and threshold-prefix and k for topk, mirroring `validate_settings`'s first checks so the form shows the problem before posting. The server still validates.
  - `requestState(record | "pending") -> "queued-or-running" | "ok" | "error"`.
- Behavior:
  - `/chat` lists conversations from the store, which is readable offline. "Nueva conversación" and posting need `/api/chat/info`. When that is 404 or unreachable, a `Notice` says to start `uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b` and that this loads the model on the GPU (ask the group first).
  - `/chat/[cid]` shows the turns from `getChatConversation`, with each assistant turn linking to `/chat/requests/<rid>`.
  - The form has the planner settings and a textarea. On submit it posts, polls `getRequest(rid)` every 1 s while the request is pending (showing "en cola o generando"), then refetches the conversation and opens the reply's bundle in an embedded `RunViewer` below the chat.
  - One turn at a time: the submit button is disabled while a request is pending. The server's 409 (`TurnPending`) is shown if it happens anyway.

- [ ] **Step 1: Write the failing tests**

```ts
test("settings need tau for threshold planners", ...)  // {planner:"threshold-prefix", tau:null} -> {error: /tau/}
test("settings need k for topk", ...)
test("valid settings map to the API body", ...)  // camelCase form -> {planner, tau, k: null?, grouping, max_new_tokens, seed}; exact object
test("request state", ...)  // "pending" -> queued-or-running; {status:"ok"} -> ok; {status:"error"} -> error
test("postTurn posts JSON to the conversation", ...)  // method POST, url /api/chat/conversations/c1/turns, body has content and settings
```

- [ ] **Step 2:** Run `pnpm --dir web test`. Expected: the new tests fail.
- [ ] **Step 3:** Implement. Read the Next docs on client components and `"use client"` first.
- [ ] **Step 4:** Run `pnpm --dir web test`, `lint`, `check:types` and `build`. Expected: all pass. Then smoke check on CPU: with `serve.py` and no `--chat-model`, `/chat` returns 200 and shows the notice. Posting with a real model is GPU and human-run; it is not run here.
- [ ] **Step 5:** Commit: `feat(web): chat page with replayed replies`.

### Task 6: Docs

**Files:**
- Modify:
  - `AGENTS.md`: the `serve.py` line in place, adding `--agent-sessions-dir`, `--persona-sessions-dir` and the chat store read always;
  - `web/AGENTS.md`: Status;
  - `ARCHITECTURE.md`: the `api/` and `web/` entries;
  - `README.md` and `README.en.md`, only if they list the pages; keep both in sync;
  - `vault/50-maps/project-overview.md` and `vault/50-maps/open-questions.md` (the concept list against the course syllabus);
  - the research note, adding a "Resultado" section.

- [ ] **Step 1:** Make the edits.
- [ ] **Step 2:** Run `uv run pytest -q --deselect tests/unit/test_ar_prompt_parity.py`, `uv run ruff check src scripts tests`, and `pnpm --dir web test`, `lint`, `check:types` and `build`. Also run `wc -l AGENTS.md`. Expected: all pass, and AGENTS.md is 150 lines or fewer.
- [ ] **Step 3:** Commit: `docs: phase 2 pages in AGENTS.md, web/AGENTS.md, ARCHITECTURE.md and the vault`.
