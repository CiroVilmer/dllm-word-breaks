# Phase 5 design: simulated users (multi-agent)

Status: draft for Franco's approval (2026-11-26). Parent spec:
`specs/engineering_project/2026-11-25-dllm-agent-server-design.md`, phase 5 (G6).

## 1. Intent

Engineering project for the NLP course (Juan's idea), separate from the paper. Phase 5 adds N
persona agents (language, topic, style) that hold multi-turn chats with the dLLM chat server
(phases 1-2) at the same time. An orchestrator starts them, runs them under a budget and stops
them. Two outputs:

- **load metrics** of the server under that traffic: queue wait, batch sizes, throughput;
- **a conversation dataset**: every turn with its full trace (the server already stores it).

Course concept taught: **multi-agent** (several agents with roles over one shared environment),
plus orchestration and budgets reused from phase 4.

## 2. Goals, non-goals, anti-goals

Goals
- P1. A persona file in `configs/` (YAML) and an orchestrator that runs every persona against the
  server, round by round, until each persona ends or a budget is reached.
- P2. Personas are driven by the phase 4 model interface (`ChatModel.chat(messages, tools)`) with
  no tools; no paid API.
- P3. After a run: one session directory with the personas' side of each chat, and `load.json`
  with the load metrics computed from the server's `ServerRecord`s of that run.
- P4. Testable on CPU end to end with a scripted persona model and the fake server backend the
  phase 3-4 tests already use.

Non-goals
- **Not paper data** (Franco, 2026-11-26). Runs are exploratory; no preregistered protocol. Q4 of
  the parent spec is closed with "no".
- No change to the server (`serving/`), the decoding loops or the trace schema.
- No realistic user-arrival model (Poisson arrivals, open-loop traffic). Rounds are a closed
  loop by design.
- No grading of conversation quality.

Anti-goals
- Losing a generation or a persona message: every persona message and every server reply must be
  on disk even if the run stops early (budget, Ctrl-C, server error).
- Load numbers presented as server benchmarks. They are exploratory numbers for one machine and
  one config, labelled so.
- A run that downloads weights or starts GPU work without the human asking (same rules as phase
  4: `local_files_only` unless `--allow-download`; the CLI is human-run).

## 3. Approaches (chosen: A, Franco 2026-11-26)

- **A. Rounds.** In each round the persona model writes the next message of every active persona,
  one after another; then all those turns are posted to the server together and the orchestrator
  waits for every reply. The server receives up to N requests at once, so Fast-dLLM v2 batches can
  fill and the queue/batch metrics are readable. Deterministic and testable on CPU. Cost: bursty,
  unrealistic arrivals; softened by an optional seeded per-persona think time before posting.
  **Chosen.**
- B. One thread per persona sharing the model behind a lock. Closer to real users, but the lock
  serializes persona generation, so the concurrency the server sees is set by the persona model's
  speed; small, uncontrolled batches; not reproducible. Rejected.
- C. Scripted personas (templates or dataset prompts, no LLM). No extra GPU, but no agent, which
  is the concept the course asks for. Kept only as the scripted model in tests.

## 4. Decided parts of the how

- **Persona model.** Default `qwen2.5-1.5b-instruct-ar`, through the phase 4 `HFChatModel`
  (no tools). `--persona-model qwen2.5-7b-instruct-ar` as an option. Claude's call: a 1.5B is
  more likely to fit on the 4090 next to the dLLM server [hypothesis: unmeasured].
- **Role reversal.** A persona sees its own messages as `assistant` and the server's replies as
  `user`, under a system prompt built from its persona fields (language, topic, style, goal). The
  persona ends its chat by writing a stop marker (`[END]`) or when it reaches its `max_turns`.
- **Persona file.** `configs/personas/<name>.yaml`: a list of personas with `id`, `lang` (es|en),
  `topic`, `style`, `goal`, `max_turns`, optional `opening` (a fixed first message, which makes
  round 1 not depend on the persona model).
- **Decode settings.** One set of `DecodeSettings` for the whole run (CLI flags, as in
  `scripts/serve.py` clients), because the scheduler only batches requests with the same
  `batch_key()`: per-persona planners would split the batches. Seeds differ per persona and turn
  (derived from a run seed), which `decode_batch` takes per row.
- **Budget (orchestrator, enforced in code).** Max rounds, max total server turns, max wall-clock
  seconds, and the phase 4 persona-token cap. When one is reached the current round finishes its
  waits, nothing new is posted, and the run ends with `stop_reason`.
- **Server access.** Through the phase 3 `ServerClient` (`new_conversation`, `post_turn`,
  `wait_record`, `bundle`). `isolated: false`, so requests can share batches.
- **Outputs.** `runs/persona-sessions/<stamp>/`:
  - `personas.jsonl`: one line per event (persona message written, turn posted, reply received,
    error, end), appended as it happens;
  - `load.json`: from the `ServerRecord`s of this run's request ids: per-request queue wait
    (`started_at - submitted_at`) and run time (`finished_at - started_at`), batch size per job
    (1 + `len(batch_peers)`), counts by status, and throughput (server output tokens and
    requests per wall-clock second over the run). Percentiles p50/p90/max; n always reported.
  - `run.json`: config, persona file, models, seeds, git SHA, stop reason.
- **CLI.** `scripts/personas.py run --personas configs/personas/<name>.yaml [--persona-model K]
  [--max-rounds N] [--max-turns-total N] [--max-wall-s S] [--planner ... --tau ... ]
  [--think-time-s MAX] [--seed S] [--allow-download]` and `scripts/personas.py load <session>`
  (recompute `load.json`, no GPU).

### Builder-check answers (Claude's calls, 2026-11-26)

- **The session is self-contained.** As each reply arrives, the orchestrator appends its
  `ServerRecord` and the reply's output-token count (from the bundle's `totals`) to
  `personas.jsonl`. `personas.py load <session>` recomputes `load.json` from the session alone:
  no server and no GPU. The full traces stay in the server's chat store, and `run.json` records
  the server's base URL and `/api/chat/info`.
- **A failed turn ends that persona.** An error record or a wait timeout gives `stop_reason`
  `error` or `timeout` for the persona, and the other personas go on. There is no retry: it would
  duplicate the user turn in the conversation. `ServerUnavailable` ends the whole run with
  `server_unavailable`. The wait timeout is a flag, `--wait-timeout-s`, default 1800.
- **Limits.** The persona-token cap counts over the whole run, and reaching it ends the run. The
  phase 4 `max_prompt_tokens` applies per persona: a persona whose next prompt would exceed it
  ends with `prompt_limit`.
- **Throughput is reported three ways, each labelled.**
  - Over the orchestrator's wall time, which includes persona generation.
  - Over the server span, from the first `submitted_at` to the last `finished_at`.
  - Over the server busy time, the union of the job intervals.

  Every number carries its n.
- **Ctrl-C.** The first Ctrl-C stops posting and waits for the replies in flight (`stop_reason`
  `interrupted`). A second one exits at once. Replies that never arrived are listed as `missing`
  in `run.json`; they are still on the server.
- **Preflight against `/api/chat/info`.**
  - The run warns but does not refuse when the server model is not batched, and `load.json`
    states it.
  - It also warns when the number of personas exceeds `max_batch`.
  - `load.json` records both values as context.

## 5. Constraints

- No new dependencies. Reuse `agents/chat.py`, `agents/hf_chat.py`, `agents/client.py`,
  `agents/transcript.py`; no changes to `serving/`.
- AGENTS.md rules: GPU runs are human-run and asked first; weights > 2 GB asked first; claims
  labelled; AGENTS.md stays <= 150 lines (one Commands line).
- English code and docs; vault notes in Spanish.

## 6. Left to the builder

- Module layout inside `src/dllm_planners/agents/` (for example `personas.py`, `orchestrator.py`,
  `load.py`).
- Exact persona system prompt wording; the three to six starter personas (mixed es/en).
- How replies are waited for within a round (sequential `wait_record` over already-queued
  requests is fine, since all were posted first).
- Think time distribution (uniform in [0, MAX] with the run seed is fine).

## 7. Open

- Whether the 1.5B persona model and Fast-dLLM v2 fit together on the 4090: measured only when a
  human runs it.
