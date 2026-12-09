# How-it-works Page Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `/how-it-works` page ("Cómo funciona") that replays three recorded sessions step by step over one diagram of the agentic system, with chat bubbles, token reveal per forward pass, and the project's 11 concepts linked to the steps where they occur. It is for the AI Fest this week, running on Franco's laptop.

**Architecture:**
- One read-only Python module, `src/dllm_planners/api/walkthrough.py`, turns the recorded sessions into scenarios made of steps. It decides which event becomes which step and which concepts each step shows.
- The sessions are named in `configs/walkthrough.yaml`, and two GET routes serve the result.
- The web renders only: a Server Component page, one client player built on a pure state module, an SVG diagram and a chat column that reuses `lib/chat/live.ts` for the token reveal.

**Tech Stack:** FastAPI + pydantic, PyYAML, pytest; Next.js 16 (App Router), TypeScript, CSS modules, `node --test`. No new dependencies.

**Spec:** `vault/10-research/investigations/2026-12-09-how-it-works-page.md` (approach A chosen by Franco on 2026-12-09; the date and the machine also answered by Franco that day).

## Evaluation of the current design and what this plan changes

The design is sound in what it shows. As a build plan it had five weaknesses. This plan fixes them:

1. **No usable order for a 3-day deadline.** The design lists five priorities but its units cut across them: the endpoint serves all three scenarios at once.
   - Fix: the tasks are vertical slices. After Task 4 the agent scenario works end to end and can be demoed. Personas, MCP and stand mode come after, each as its own slice.
2. **A new serve.py flag for one file.** That adds CLI surface for nothing.
   - Fix: `create_app(walkthrough_config=...)` defaults to `configs/walkthrough.yaml` under the repo root. Tests pass a temp file. `serve.py` does not change.
3. **The bundle route could read any request id.** As written, `/api/walkthrough/bundle/{scenario}/{rid}` would serve any request in that scenario's chat dir.
   - Fix: the route serves only request ids that appear in that scenario's steps, and returns 404 for any other.
4. **The human gate had no way to tell web from CLI.** The transcript's `guard` carries no channel.
   - Fix: the channel comes from `start.approve` (`"web"`, `"cli"` or `"yes-flag"`, as written by `scripts/agent.py:108-116`). Under `yes-flag` no human step is shown at all, so no approval is faked.
5. **The animation timing was undefined.** The player could advance before the tokens finished revealing.
   - Fix: the step delay is a pure function (`stepDelayMs`), and a generation step waits for its reveal, capped.

Unchanged from the design: the three scenarios, the 11 concepts, recorded data only, merging identical consecutive errors with a count, `?auto=1` stand mode, the sidebar entry, and the offline-fonts check.

## Global Constraints

- Research code is import-only. Change only `src/dllm_planners/api/`, `web/`, `configs/walkthrough.yaml`, tests under `tests/`, and docs.
- Never edit `AGENTS.md`. Never commit `runs/`, weights or `.env`.
- No AI attribution trailers in commits.
- The API is GET-only and loads no model. Domain logic (event → step, concepts) stays in Python. TypeScript only orders, labels and draws (web/AGENTS.md).
- After any API model change, run `uv run python scripts/export_openapi.py` and then `pnpm --dir web --pm-on-fail=ignore gen:types`. `web/src/lib/api/schema.d.ts` is never hand-edited.
- The UI copy is Spanish. Code, comments and commits are English.
- Use the design tokens in `web/src/app/globals.css`: OKLCH violet theme, Geist, transitions of 140–200 ms with `var(--ease-out-quint)`. Every animation needs a `@media (prefers-reduced-motion: reduce)` block.
- Show recorded data only. Never synthesize a step, and never show a human approval unless the transcript has a `guard` with `gate` and `start.approve` is `"web"` or `"cli"`. Errors are shown, never dropped. Identical consecutive errors become one step with `count`.
- Run `ruff format` only on the Python files you changed.
- Node needs `export NVM_DIR="$HOME/.nvm"; . "$NVM_DIR/nvm.sh"`. pnpm needs `--pm-on-fail=ignore`.
- Do not use port 8000 while the s004 tunnel runs. For manual checks use `serve.py --port 8001` and `pnpm dev --port 3300`, with the web's API base pointed at 8001 (see how `web/next.config.ts` builds the rewrite).
- Branch: `fs/feat-how-it-works`. It already holds the design commit `48d6fc3`.

## Review Focus

1. **A session in the config is missing on disk** (fresh clone, a different laptop). The page renders, that scenario shows its `missing` text and no steps, and the API returns 200. The test is in Task 1.
2. **A bundle fetch fails** (404, error record, network). The bubble shows the step's final `text` without the reveal, and the player keeps going. The test is in Task 5 (`revealPlan` falls back).
3. **Reduced motion is on.** There are no travelling pulses and no token-by-token reveal, the text appears whole, and auto-advance still works. The test is in Task 5 (`stepDelayMs` with `reduced=true`).
4. **Very long text** (a tool-result JSON, a 512-token answer, a list of planners). The bubble shows at most 280 characters plus "…" and a link to the full session. The test is in Task 1 (`text` is cut in Python with a `truncated` flag).
5. **Stand mode with no playable scenario,** or with the agent scenario flagged `stand: false`. The loop skips empty or excluded scenarios and never spins on zero of them. The test is in Task 4 (`standOrder`, `next`).

---

### Task 1: Walkthrough models and the agent scenario (API)

**Files:**
- Create: `src/dllm_planners/api/walkthrough.py`
- Create: `tests/integration/test_api_walkthrough.py`
- Modify: `tests/support/sessions.py`: let `make_agent_session` write a `plan` event, a `guard {gate:"generate", number:2, approved}` and a `start.approve` value, through keyword args that default to the current behaviour.

**Interfaces:**
- Consumes: `agent_session(root, session_id) -> AgentSessionDetail` and `SessionEvent{index, kind, t, concepts, data}` from `api/sessions.py`; `CONCEPTS` from `api/concepts.py`.
- Produces (pydantic, in `walkthrough.py`):
  - `NodeId = Literal["persona","agent","claude","mcp_server","tools","human","chat_server","dllm","traces","evaluation"]`.
  - `ScenarioId = Literal["agent","personas","mcp"]`.
  - `StepBatch{size: int, peers: list[str]}`.
  - `WalkStep{index: int, actor: NodeId, node: NodeId, edge: tuple[NodeId, NodeId] | None, label_es: str, text: str | None, truncated: bool, concepts: list[str], request_id: str | None, ok: bool, count: int = 1, batch: StepBatch | None = None, source_index: int | None}`.
  - `ScenarioSource{kind: ScenarioId, session_id: str | None, href: str | None, recorded_at: str | None, models: list[str], note_es: str | None}`.
  - `Scenario{id: ScenarioId, title_es: str, blurb_es: str, source: ScenarioSource, steps: list[WalkStep], missing: str | None, stand: bool, chat_dir: Path = Field(exclude=True)}`.
  - `ConceptStop{scenario: ScenarioId, step: int}`.
  - `ConceptStops{id: str, name_es: str, definition_es: str, stops: list[ConceptStop]}`.
  - `Walkthrough{scenarios: list[Scenario], concepts: list[ConceptStops]}`.
  - Functions:
    - `agent_scenario(root: Path, session_id: str, chat_dir: Path, *, stand: bool) -> Scenario`
    - `clip(text: str | None, limit: int = 280) -> tuple[str | None, bool]`
    - `merge_repeats(steps: list[WalkStep]) -> list[WalkStep]`
    - `concept_stops(scenarios: list[Scenario]) -> list[ConceptStops]`

Event → step mapping for the agent. `model_input` events are skipped.

| event | node / edge | label_es | ok | concepts |
|---|---|---|---|---|
| `start` | node `agent` | "Recibe la tarea" (text = task) | true | the event's `concepts` |
| `plan` | node `agent` | "Escribe un plan" | true | the event's |
| `model_output` with tool_calls | edge agent→tools | "Llama a {names}" | not `malformed` | the event's |
| `model_output` without tool_calls | node `agent` | "Responde" | true | the event's |
| `guard` with `gate`, approve ∈ {web, cli} | edge tools→human | "Pide aprobación (web)" / "(terminal)" | `approved` | the event's |
| `guard` with `gate`, approve = yes-flag | node `tools` | "Aprobado por --yes (sin humano)" | true | `["guardrails"]` |
| `guard` with `stop_reason` | node `agent` | "Límite: {stop_reason}" | false | the event's |
| `tool_result` for `generate` with a request_id | edge tools→dllm | "Genera con el dLLM" | true | the event's + `observability` |
| other `tool_result` | edge tools→agent | "Resultado de {tool}" or "Error en {tool}" | no `error` | the event's |
| `end` | node `evaluation` if the session has a grade, else `agent` | "Termina: {stop_reason}" (+ "aprobada"/"no aprobada") | from the grade's `passed`, else true | the event's + `evaluation` when graded |

`tool_call` events are folded into the preceding `model_output` step, because they repeat its calls. `source.href` is `/agents/{session}` for the agent, `/personas/{session}/{persona}` for personas and `None` for MCP; `source.models` comes from `start.model.model_key` plus the tool results' `model`. A missing session directory gives `Scenario(steps=[], missing="No se encontró la sesión {id} en {root}")`. A `{root}` that is not an existing directory gets the same treatment.

- [ ] **Step 1: Write the failing tests** in `tests/integration/test_api_walkthrough.py`:
  - `test_agent_steps_follow_the_transcript`: a session with plan, two generates (the second gated, `approve="web"`, approved) and an end. Assert the labels in order: `["Recibe la tarea","Escribe un plan","Llama a generate","Genera con el dLLM","Llama a generate","Pide aprobación (web)","Genera con el dLLM","Responde","Termina: answered"]`. The gate step has `edge == ("tools","human")` and `"human-in-the-loop" in concepts`. Both generate steps carry their `request_id`.
  - `test_denied_gate_is_not_ok`: with `approved=False`, the gate step has `ok is False`, and the following `tool_result` error step has `ok is False`.
  - `test_yes_flag_shows_no_human`: with `approve="yes-flag"`, no step has `node == "human"` or an edge touching `"human"`.
  - `test_repeated_errors_merge_with_count`: five identical `tool_result` errors in a row give one step with `count == 5`.
  - `test_missing_session_is_reported_not_raised`: a nonexistent id gives `steps == []` and a `missing` text that contains the id.
  - `test_long_text_is_clipped`: a 1000-char answer gives `len(text) == 281`, `text.endswith("…")` and `truncated is True`.
  - `test_concept_stops_point_at_steps`: `concept_stops` lists all 11 ids in `CONCEPTS` order. `"planning"` has the stop `("agent", 1)`, and `"mcp"` has `stops == []`.
- [ ] **Step 2:** Run `uv run pytest tests/integration/test_api_walkthrough.py -q`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement the models and functions above in `walkthrough.py`.
- [ ] **Step 4:** Run the same command. Expected: all pass. Also run `uv run pytest tests/integration/test_api_sessions.py -q` to show the helper change keeps those tests green.
- [ ] **Step 5:** Commit: `feat(api): walkthrough steps from an agent session`.

### Task 2: Config, routes and the bundle guard (API)

**Files:**
- Create: `configs/walkthrough.yaml`
- Modify: `src/dllm_planners/api/walkthrough.py`: add the config loader, `build_walkthrough` and the router.
- Modify: `src/dllm_planners/api/app.py:50-100`: add the `walkthrough_config: Path | None = None` kwarg and include the router.
- Modify: `web/openapi.json` and `web/src/lib/api/schema.d.ts` (generated).
- Test: `tests/integration/test_api_walkthrough.py`

**Interfaces:**
- Consumes: Task 1's `agent_scenario`, `concept_stops` and `Walkthrough`; `bundle(store, request_id, tokenizers)` and `ServerStore` from `api/chat_store.py`; `ROOT` from `dllm_planners.trace.manifest`.
- Produces:
  - `load_walkthrough_config(path: Path) -> dict`. Missing file → `{}`.
  - `build_walkthrough(config: dict, root: Path = ROOT) -> Walkthrough`. Scenario order: agent, personas, mcp. A scenario absent from the config is listed with `missing="No está configurado en configs/walkthrough.yaml"`.
  - `build_walkthrough_router(config_path: Path, tokenizers: TokenizerCache) -> APIRouter` with:
    - `GET /api/walkthrough`, response `Walkthrough`. It rebuilds on every request, because the files are small and a new session should appear without a restart.
    - `GET /api/walkthrough/bundle/{scenario}/{request_id}`, response `SampleBundle`. It answers 404 when `scenario` is unknown or `request_id` is not in that scenario's steps, and otherwise reads from that scenario's `chat_dir`.

`configs/walkthrough.yaml`: paths are relative to the repo root.

```yaml
# Sessions replayed by the "Cómo funciona" page (engineering project). Recorded data only.
agent:
  sessions_root: runs/s004/agent-sessions
  session: 20261204T191029693336Z-eval/new-run-tau   # replaced by the 2026-12-09 web-approval session once recorded
  chat_dir: runs/s004/chat
  stand: false     # true once the web-approval session replaces it
personas:
  sessions_root: runs/s004/persona-sessions
  session: 20261204T200022519419Z
  persona: es-cocina
  chat_dir: runs/s004/chat
  stand: true
mcp:
  calls: runs/mcp-test/claude-calls.jsonl
  result: runs/mcp-test/claude_mcp_run.json
  chat_dir: runs/mcp-test/chat
  task_es: "Generá una respuesta en español a 'Explicá en una oración qué es un planner.' con threshold-prefix tau 0.9 y otra con tau 1.0, y compará los kept tokens por reveal forward. Usá solo las herramientas dllm-tools, max_new_tokens 64, decí de qué herramienta sale cada número y terminá con ANSWER:"
  task_note_es: "Tarea resumida de la nota del 2026-12-05; el prompt literal no se guardó."
  stand: true
```

- [ ] **Step 1: Write the failing tests:**
  - `test_route_serves_the_configured_agent_scenario`: use `TestClient(create_app(..., walkthrough_config=tmp_cfg))`. GET `/api/walkthrough` returns 200, `scenarios[0]["id"] == "agent"` with steps, and `scenarios[1]["missing"]` mentions `walkthrough.yaml`.
  - `test_missing_config_file_is_not_an_error`: a nonexistent config path gives 200 and three scenarios, each with `missing`.
  - `test_bundle_only_for_request_ids_in_the_scenario`: write a chat turn with `one_turn` (the `tests/integration/test_api_chat_store.py` helper; move it to `tests/support/` if importing it across files is awkward) and point a fixture agent session's generate at its rid. Then GET `/api/walkthrough/bundle/agent/{rid}` returns 200, `/api/walkthrough/bundle/agent/ffffffffffff` returns 404, and `/api/walkthrough/bundle/nope/{rid}` returns 404 (or 422 from the path validation; assert `in (404, 422)`).
  - Add `"/api/walkthrough"` to the path list in `test_openapi_has_chat_and_session_routes`.
- [ ] **Step 2:** Run `uv run pytest tests/integration/test_api_walkthrough.py -q`. Expected: the new tests fail.
- [ ] **Step 3:** Implement the loader, the builder, the router and the `create_app` wiring. The default config path is `ROOT / "configs" / "walkthrough.yaml"`. Write `configs/walkthrough.yaml` as above.
- [ ] **Step 4:** Run `uv run pytest tests/integration/test_api_walkthrough.py tests/integration/test_api_chat_store.py tests/integration/test_api_sessions.py -q`. Expected: pass. Then run `uv run python scripts/export_openapi.py && pnpm --dir web --pm-on-fail=ignore gen:types && pnpm --dir web --pm-on-fail=ignore check:types`. Expected: no drift.
- [ ] **Step 5:** Smoke-test against the real data: `uv run python scripts/serve.py --port 8001 --chat-dir runs/s004/chat --persona-sessions-dir runs/s004/persona-sessions --agent-sessions-dir runs/s004/agent-sessions`, then `curl -s 127.0.0.1:8001/api/walkthrough | python -m json.tool | head -60`. Expected: agent steps from new-run-tau, with errors merged.
- [ ] **Step 6:** Commit: `feat(api): /api/walkthrough and scenario-scoped bundles`.

### Task 3: Player state (web, pure)

**Files:**
- Create: `web/src/lib/walkthrough/player.ts`
- Create: `web/src/lib/walkthrough/player.test.ts`

**Interfaces:**
- Consumes: the generated types `Walkthrough`, `Scenario`, `WalkStep`, `NodeId` and `ScenarioId` from `schema.d.ts` (through the re-export style already used in `lib/api/client.ts`).
- Produces:
  - `type PlayerState = { scenario: ScenarioId; step: number; playing: boolean; speed: number; stand: boolean }`
  - `initialState(w: Walkthrough, opts: { stand: boolean; scenario?: ScenarioId; step?: number }): PlayerState`. It starts at the first scenario with steps, or at the given one.
  - `next(state, w): PlayerState`. At the last step it stops (`playing=false`) unless `stand`, in which case it moves to the next scenario in `standOrder`, step 0.
  - `prev(state, w): PlayerState`. It stops at step 0.
  - `jumpTo(state, scenario: ScenarioId, step: number): PlayerState`. It clamps the step.
  - `standOrder(w): ScenarioId[]`, the scenarios with `stand && steps.length > 0`.
  - `usedNodes(s: Scenario): NodeId[]`
  - `activeGraph(step: WalkStep): { nodes: NodeId[]; edge: [NodeId, NodeId] | null }`
  - `stepDelayMs(step: WalkStep, opts: { speed: number; revealMs: number; reduced: boolean }): number`. It returns `max(1600, 900 + 18 * textLen, revealMs + 600) / speed`, capped at `12000 / speed`. With `reduced`, `revealMs` counts as 0.
  - `SPEEDS = [0.5, 1, 2, 4] as const`

- [ ] **Step 1: Write the failing tests**, with a hand-built fixture walkthrough:
  - `next` at the last step without stand gives `playing === false`, same step.
  - `next` at the last step with stand moves to the next scenario in `standOrder`.
  - `standOrder` skips a scenario with `stand: false` and one with `steps: []`.
  - With no playable scenario, `standOrder` returns `[]`, and `next` with stand at the end stops instead of looping.
  - `jumpTo(.., "agent", 99)` clamps to the last index.
  - `stepDelayMs` with `reduced: true` ignores `revealMs`.
  - At speed 4 the delay is a quarter of the speed-1 delay, with the cap applied.
  - `activeGraph` of an edge step returns both endpoints as nodes.
- [ ] **Step 2:** Run `pnpm --dir web --pm-on-fail=ignore test`. Expected: the new file fails.
- [ ] **Step 3:** Implement `player.ts`. Imports inside `lib/` use the `.ts` extension (web/AGENTS.md).
- [ ] **Step 4:** Run `pnpm --dir web --pm-on-fail=ignore test`. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(web): walkthrough player state`.

### Task 4: Page, diagram and player: the agent scenario is demoable

**Files:**
- Create: `web/src/app/how-it-works/page.tsx` (Server Component)
- Create: `web/src/components/walkthrough/SystemDiagram.tsx`
- Create: `web/src/components/walkthrough/WalkthroughPlayer.tsx` (`"use client"`)
- Create: `web/src/components/walkthrough/ChatColumn.tsx`
- Create: `web/src/components/walkthrough/Walkthrough.module.css`
- Modify: `web/src/lib/api/client.ts`: add `getWalkthrough: () => get<Walkthrough>("/api/walkthrough")` and `getWalkthroughBundle: (scenario, rid) => get<SampleBundle>(...)`.

**Interfaces:**
- Consumes: Task 2's routes and Task 3's player functions; `apiForServer` and `load` from `lib/api/client`; `LoadFailure`.
- Produces:
  - `SystemDiagram({ used: NodeId[]; active: { nodes: NodeId[]; edge: [NodeId, NodeId] | null }; batch?: StepBatch | null })`
  - `ChatColumn({ scenario: Scenario; upTo: number; reveal?: ReactNode })`
  - `WalkthroughPlayer({ walkthrough: Walkthrough; stand: boolean; initial?: { scenario?: ScenarioId; step?: number } })`

The diagram is a fixed SVG with a 960×420 viewBox and three columns:
- left: persona, agent, claude;
- middle: mcp_server, tools, human, chat_server;
- right: dllm, traces, evaluation.

Edges are drawn only when some scenario uses them. Unused nodes sit at about 35 % opacity. The active edge gets the `--accent` colour plus a travelling dash (`stroke-dashoffset` keyframes). Under reduced motion only the colour changes. Node labels (Spanish):
- Persona simulada; Nuestro agente (Qwen 7B); Claude (cliente MCP); Servidor MCP; Herramientas + presupuesto; Aprobación humana (web); Servidor de chat (cola y batches); dLLM (Fast-dLLM v2 1.5B); Trazas; Evaluación.

The page layout is:
1. A head with the title "Cómo funciona" and a one-line subtitle.
2. Scenario pills: "Agente con aprobación", "Chat con personas", "Claude por MCP".
3. A source line: "Sesión grabada {recorded_at} · {models} · Ver sesión completa →" linking `source.href`, with `note_es` under it.
4. Two columns: the diagram on the left, the chat on the right.
5. A control bar: Anterior, Reproducir/Pausa, Siguiente, the speed pills, and a clickable step strip coloured by `ok`.
6. The current step's label, text and concept chips. Chip names come from `walkthrough.concepts`.
7. A merged step shows "×{count}".
8. A scenario with `missing` shows the text in a muted panel instead of the player.

Read `web/node_modules/next/dist/docs/` for page props before writing the page (web/AGENTS.md). Read `?auto=1` and `?scenario=` from `searchParams`.

- [ ] **Step 1:** Add the client methods. Run `pnpm --dir web --pm-on-fail=ignore test` and `web/node_modules/.bin/tsc --noEmit -p web`. Expected: pass.
- [ ] **Step 2:** Build the diagram, chat column, player and page. Chat bubbles: persona and human on the right, agent and claude on the left, tools as a narrow mono "tool" bubble, errors with a red left border.
- [ ] **Step 3:** Run `tsc --noEmit` and `pnpm lint`. Expected: no errors.
- [ ] **Step 4:** Check by hand: start serve.py on 8001 (Task 2 Step 5 command) and `pnpm dev --port 3300` pointed at 8001, open `http://localhost:3300/how-it-works`, and confirm all of these:
  - the agent steps play and auto-advance;
  - Pausa stops the player, Siguiente and Anterior move between steps, and clicking the strip jumps;
  - the right edge lights up on each step;
  - errors show in red;
  - with reduced motion forced in DevTools there are no pulses.
- [ ] **Step 5:** Commit: `feat(web): how-it-works page with the agent scenario`.

### Task 5: Token reveal in the chat bubble

**Files:**
- Create: `web/src/lib/walkthrough/reveal.ts` and `reveal.test.ts`
- Modify: `web/src/components/walkthrough/ChatColumn.tsx` and `WalkthroughPlayer.tsx`

**Interfaces:**
- Consumes: `replayEvents`, `liveReduce`, `initialLive` and `liveSegments` from `lib/chat/live.ts`; Task 4's `getWalkthroughBundle`.
- Produces:
  - `revealPlan(bundle: Pick<SampleBundle,"manifest"|"result"|"steps"> | null, opts: { stepMs: number; maxMs: number }): { events: LiveEvent[]; tickMs: number; totalMs: number; forwards: number }`. With a null bundle it returns `{ events: [], tickMs: 0, totalMs: 0, forwards: 0 }`. `tickMs` is `min(stepMs, maxMs / events.length)`, so a long generation fits in `maxMs` (8000 at 1×).

The player fetches the current step's bundle (and prefetches the next generation step's) through `getWalkthroughBundle` from the browser. It plays `events` every `tickMs / speed` and shows "forward pass {n} · {k} tokens en este paso". It passes `totalMs` to `stepDelayMs` as `revealMs`. On a fetch error, or under reduced motion, the bubble shows `step.text` whole.

- [ ] **Step 1: Write the failing tests:**
  - a null bundle gives `totalMs === 0`;
  - a fixture bundle with 3 forwards gives `forwards === 3`;
  - a 400-event bundle gives `totalMs <= 8000`.
  Build the fixtures the way `lib/chat/live.test.ts` does.
- [ ] **Step 2:** Run `pnpm --dir web --pm-on-fail=ignore test`. Expected: fail.
- [ ] **Step 3:** Implement `reveal.ts` and wire it in.
- [ ] **Step 4:** Run the tests (pass), `tsc` (clean), then check by hand that the agent's "Genera con el dLLM" step reveals the tokens. Kill the 8001 server mid-step: the bubble must fall back to the full text and the player must keep going.
- [ ] **Step 5:** Commit: `feat(web): token reveal per forward pass in the walkthrough`.

### Task 6: Concept cards with a jump to the step

**Files:**
- Create: `web/src/components/walkthrough/ConceptGrid.tsx`
- Modify: `web/src/components/walkthrough/WalkthroughPlayer.tsx` (an `onJump` callback) and `Walkthrough.module.css`

**Interfaces:**
- Consumes: `walkthrough.concepts`; Task 3's `jumpTo`.
- Produces: `ConceptGrid({ concepts: ConceptStops[]; scenarios: Scenario[]; onJump: (s: ScenarioId, step: number) => void })`.

Each concept is a compact card: name, definition, one button per stop, labelled "{scenario title}, paso {step+1}". A concept with no stops says "Todavía no hay una sesión grabada que lo muestre." A jump scrolls the player into view and pauses it. The chip of the current step's concepts is highlighted in the grid.

- [ ] **Step 1:** Build the component, then run `tsc` and `pnpm lint`. Expected: clean.
- [ ] **Step 2:** Check by hand that "Planificación → Agente, paso 2" jumps to the plan step. With the 12-04 session (no plan), Planificación shows the no-session text.
- [ ] **Step 3:** Commit: `feat(web): concept cards jump into the walkthrough`.

### Task 7: Persona scenario, with batches

**Files:**
- Modify: `src/dllm_planners/api/walkthrough.py`: add `persona_scenario(root: Path, session_id: str, persona: str, chat_dir: Path, *, stand: bool) -> Scenario` and use it in `build_walkthrough`.
- Modify: `tests/integration/test_api_walkthrough.py`; `web/src/components/walkthrough/SystemDiagram.tsx` (the batch badge on chat_server).

**Interfaces:**
- Consumes: `persona_session(root, id) -> PersonaSessionDetail` (`threads[].events`); `make_persona_session` from `tests/support/sessions.py`.
- Produces: the steps below, in the existing `WalkStep` shape.

Event → step mapping, for one thread (`persona` from the config):

| event | node / edge | label_es | notes |
|---|---|---|---|
| `start` (run level) | node `chat_server` | "Arranca la simulación" | text: "{n} personas, {model}"; concepts: the event's |
| `message` | edge persona→chat_server | "La persona escribe" | text = message text |
| `posted` | edge chat_server→dllm | "Entra a la cola y al batch" | `batch` from the matching reply's `record.batch_peers`: size = len + 1, peers = their persona ids (map request ids through the session's `posted` events); `request_id` |
| `reply` | edge dllm→persona | "El dLLM responde" | text = reply text; `request_id`; `ok` = record status is ok |
| `persona_end` | node `persona` | "La persona termina: {reason}" | |

- [ ] **Step 1: Write the failing tests:**
  - `test_persona_thread_steps`: labels in order for a fixture with two turns; every `reply` step has a `request_id`.
  - `test_batch_peers_name_other_personas`: a reply whose `batch_peers` holds another persona's request id gives `batch.size == 2` and `batch.peers == ["<other>"]`.
  - `test_unknown_persona_is_missing`: an unknown persona gives `steps == []` with `missing` naming it.
- [ ] **Step 2:** Run the tests. Expected: fail.
- [ ] **Step 3:** Implement. The diagram shows "batch de {size}" on chat_server when the active step has `batch`, with the peers in a `title`.
- [ ] **Step 4:** Run `uv run pytest tests/integration/test_api_walkthrough.py -q` (pass), regenerate the types (no drift), and check by hand on the real data: es-cocina plays, the reveal works, and the batch badge shows.
- [ ] **Step 5:** Commit: `feat: persona scenario in the walkthrough`.

### Task 8: MCP scenario

**Files:**
- Modify: `src/dllm_planners/api/walkthrough.py`: add `mcp_scenario(calls: Path, result: Path, chat_dir: Path, task_es: str, task_note_es: str, *, stand: bool) -> Scenario`.
- Modify: `tests/integration/test_api_walkthrough.py`

**Interfaces:**
- Consumes: the `ToolBox` log format (`src/dllm_planners/agents/tools.py:264-284`): lines `{tool, input, duration_s, output|error, charged_gpu_s?}`, plus `budget_reset` and `_reconcile` lines, which are skipped. The `claude -p` JSON result: `result`, `num_turns`, `total_cost_usd`.
- Produces: the steps below.

The steps, in order:
1. node `claude`, "Recibe la tarea", text = `task_es`, note = `task_note_es`, concepts `["agent-loop"]`.
2. Per call: edge claude→mcp_server, "Llama a {tool} por MCP", concepts `["mcp","tool"]`. Then, for `generate`, edge tools→dllm, "Genera con el dLLM", with `request_id` = `output.request_id` and concepts `["tool","observability"]`. For any other tool, edge tools→claude, "Resultado de {tool}". A line with `error` gets `ok=false`.
3. node `claude`, "Responde", text = `result.result`.
4. node `claude`, "Fin", text = "{num_turns} turnos · {total_cost_usd:.2f} USD".

`source.note_es` says the log has no timestamps, so the steps are in file order.

- [ ] **Step 1: Write the failing tests:**
  - `test_mcp_steps_from_the_claude_log`: a fixture log with `budget_reset`, `budget_status` and a `generate` gives the labels `["Recibe la tarea","Llama a budget_status por MCP","Resultado de budget_status","Llama a generate por MCP","Genera con el dLLM","Responde","Fin"]`, and the generate step has its `request_id`.
  - `test_mcp_missing_result_file`: without the result JSON, the steps end without "Responde" and "Fin", and `missing` stays None (the log alone is enough).
  - `test_mcp_concept_has_stops`: `concept_stops` gives `"mcp"` at least one stop.
- [ ] **Step 2:** Run the tests. Expected: fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests (pass), then check by hand on `runs/mcp-test/`: 6 calls, two reveals served from `runs/mcp-test/chat`.
- [ ] **Step 5:** Commit: `feat: MCP scenario in the walkthrough`.

### Task 9: Stand mode, sidebar, offline check, docs

**Files:**
- Modify: `web/src/components/shell/Sidebar.tsx:62`: a new first section "Proyecto" with `<NavLink href="/how-it-works" label="Cómo funciona" icon={<IconFlow />} activePrefixes={["/how-it-works"]} />`.
- Modify: `web/src/components/shell/icons.tsx`: add `IconFlow` in the existing icon style.
- Modify: `web/src/components/walkthrough/WalkthroughPlayer.tsx`: with `stand`, autoplay and loop over `standOrder`, hide the controls after 5 s without pointer movement, and stop the loop on a click.
- Modify: `web/AGENTS.md` (route list, if it has one), `ARCHITECTURE.md` (the API routes and the web page), and `vault/50-maps/engineering-project.md` (link the page and the investigation note).

- [ ] **Step 1:** Implement stand mode and the sidebar entry. Run `tsc`, `pnpm lint` and `pnpm --dir web --pm-on-fail=ignore test`. Expected: clean.
- [ ] **Step 2:** Check by hand: `/how-it-works?auto=1` loops personas → mcp (and agent once its config says `stand: true`) for two full rounds with no console errors.
- [ ] **Step 3: Offline check.** With `pnpm dev` already started once while online, cut the network (disconnect Wi-Fi) and reload `/how-it-works`. Check that the fonts render as Geist. If they fall back to the system font, switch `web/src/app/layout.tsx` to `next/font/local` with the Geist files from the `geist` package, if it is installed, or ask Franco before adding it.
- [ ] **Step 4:** Run the full checks: `uv run pytest -q`, `uv run ruff check .`, `pnpm --dir web --pm-on-fail=ignore test`, `tsc`, `check:types`. Expected: all green (report the real counts).
- [ ] **Step 5:** Commit: `feat(web): stand mode and sidebar entry for how-it-works; docs`.

### Task 10 (after the s004 recording): point the agent scenario at the web-approval session

**Files:**
- Modify: `configs/walkthrough.yaml`: `agent.session` becomes the new session id, `agent.chat_dir` becomes the copied chat dir, and `stand: true`, but only if the session has a `plan`, at least one `guard` with `gate`, and `start.approve == "web"`.

- [ ] **Step 1:** Check the conditions: `curl -s 127.0.0.1:8001/api/walkthrough | python -c "..."` must show a "Pide aprobación (web)" step and an "Escribe un plan" step. If either is missing, leave `stand: false` and tell Franco.
- [ ] **Step 2:** Play it by hand once end to end.
- [ ] **Step 3:** Commit: `chore(config): walkthrough uses the 2026-12-09 web-approval session`.
