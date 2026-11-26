# Phase 5 Simulated Users Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** N persona agents driven by a local instruct model chat with the dLLM server in rounds under a budget; each run leaves a self-contained session with the personas' events and the load metrics.

**Architecture:** Four new units in `src/dllm_planners/agents/`, with no change to `serving/`:
- `personas.py`: the persona config and one persona's next message;
- `load.py`: pure load metrics computed from session events;
- `orchestrator.py`: rounds, budget, errors, Ctrl-C;
- `scripts/personas.py`: the CLI.

Tests run on CPU against the real server app over `FakeBackend` (`tests/support/agent_fakes.make_server`), with `ScriptedChatModel` standing in for the persona model.

**Tech Stack:** Python, PyYAML, httpx (`ServerClient`), pytest. No new dependencies.

**Spec:** `specs/engineering_project/2026-11-26-phase5-simulated-users-design.md` (approved by Franco 2026-11-26), parent `specs/engineering_project/2026-11-25-dllm-agent-server-design.md` phase 5. Research note: `vault/10-research/investigations/2026-11-26-simulated-users.md`.

## Global Constraints

- No new dependencies; no change to `src/dllm_planners/serving/`, the decoding loops or the trace schema.
- Persona model through the `ChatModel` interface, called with `tools=[]`. Default key `qwen2.5-1.5b-instruct-ar`; `HFChatModel(..., allow_download=False)` unless `--allow-download`.
- One `DecodeSettings` for the whole run; posts use `isolated=False`; seed of persona index `i` at turn `t` = `run_seed + 1000 * i + t`.
- Stop marker `[END]`, matched case-sensitively anywhere in the persona's reply. The text before the marker, stripped, is posted if it is not empty.
- `ServerUnavailable` ends the run (`server_unavailable`). An error record ends that persona with `error`, and a wait `TimeoutError` with `timeout`. Failed turns are never retried.
- Run-wide persona-token cap (sum of `completion_tokens`) ends the run with `persona_token_limit`. Per-persona `max_prompt_tokens` (checked with `count_tokens` when the model has it) ends that persona with `prompt_limit`.
- Every event is appended to `personas.jsonl` the moment it happens (`Transcript`); `load.json` is computed only from that file plus `run.json`.
- Load numbers are labelled exploratory in `load.json` (`"note"`); every statistic carries its `n`.
- AGENTS.md stays at 150 lines or fewer (one new Commands line). English code/docs; vault in Spanish. No AI co-author trailers.

## Review Focus

1. A persona that writes `[END]` in round 1 with no other text: it posts nothing, ends with `ended`, and the run continues for the others.
2. All personas end in the same round, before any budget is reached: the run stops with `stop_reason` `all_ended`, and `load.json` is still written.
3. Fewer replies than requests (one wait times out): the throughput and the percentiles count only the requests that have a record, and `n` reflects that.
4. A second Ctrl-C during the waits: `run.json` lists the request ids that never got a reply as `missing`, and `personas.jsonl` is intact.
5. Several replies sharing one `batch_id`: the batch-size statistic counts each batch once, not once per request.

---

### Task 1: Personas

**Files:**
- Create: `src/dllm_planners/agents/personas.py`
- Create: `configs/personas/starter.yaml`
- Test: `tests/unit/agents/test_personas.py`

**Interfaces:**
- Produces:
  - `Persona(id: str, lang: Literal["es","en"], topic: str, style: str, goal: str, max_turns: int, opening: str | None = None)`, frozen.
  - `load_personas(path: Path) -> list[Persona]`. It raises `ValueError` on a duplicate id, a `lang` that is not es or en, or `max_turns < 1`.
  - `persona_system_prompt(p: Persona) -> str`. It says who the persona is, that it is chatting with an assistant, that it writes in `lang`, one message per turn, and that it writes `[END]` when its goal is met.
  - `PersonaState(persona, history: list[dict], turns: int = 0, ended: str | None = None)`. Its `history` holds only the user and assistant messages from the persona's point of view (its own messages as `assistant`, the server's replies as `user`).
  - `PersonaMessage(text: str | None, end: bool, prompt_tokens: int, completion_tokens: int, raw: str)`.
  - `next_message(model: ChatModel, state: PersonaState, *, max_prompt_tokens: int) -> PersonaMessage | str`. It returns a stop-reason string (`"max_turns"` or `"prompt_limit"`) instead of a message when the persona must stop before generating.
  - `record_sent(state, text)` and `record_reply(state, text)`, which append to `history` and, for `record_sent`, increment `turns`.

- [ ] **Step 1: Write the failing tests**

```python
def test_load_personas_and_validation(tmp_path): ...
    # starter.yaml loads; >= 3 personas, both langs present
    # duplicate id -> ValueError("duplicate persona id 'x'"); lang "fr" -> ValueError; max_turns 0 -> ValueError
def test_opening_is_used_without_calling_the_model():
    # opening "Hola" -> PersonaMessage(text="Hola", end=False, prompt_tokens=0, completion_tokens=0); model.seen == []
def test_role_reversal_in_messages():
    # after record_sent("A"), record_reply("B"): model.seen[-1] ==
    #   [{"role":"system",...}, {"role":"assistant","content":"A"}, {"role":"user","content":"B"}]
    #   and the model was called with tools == []
def test_end_marker():
    # raw "Gracias, listo. [END]" -> text "Gracias, listo.", end True; raw "[END]" -> text None, end True
def test_max_turns_and_prompt_limit():
    # turns == max_turns -> "max_turns" and the model is not called
    # model with count_tokens returning 500, max_prompt_tokens 100 -> "prompt_limit", model not called
```

Note: with no `opening` and an empty history, the first model call gets only the system message plus one `user` message, `"(start the conversation)"`. That keeps the Qwen template valid, since a chat that is only a system message has no turn to answer.

- [ ] **Step 2:** `uv run pytest tests/unit/agents/test_personas.py -q`. Expected: it fails with ModuleNotFoundError.
- [ ] **Step 3:** Implement `personas.py`, and write `starter.yaml` with 4 personas: 2 es and 2 en, mixed styles, `max_turns` 3 to 4, and one persona with an `opening`.
- [ ] **Step 4:** Run the same test file. Expected: it passes.
- [ ] **Step 5:** Commit: `feat(agents): personas for simulated users`.

### Task 2: Load metrics

**Files:**
- Create: `src/dllm_planners/agents/load.py`
- Test: `tests/unit/agents/test_load.py`

**Interfaces:**
- Consumes: `personas.jsonl` event dicts with `kind == "reply"`, each carrying `record` (a `ServerRecord` as a dict) and `n_generated: int | None`; `kind == "posted"` with `request_id`. Also the run wall time.
- Produces:
  - `load_metrics(events: list[dict], *, wall_s: float, info: dict) -> dict` with these keys:
    - `note`;
    - `server`: `{model_key, max_batch, batched_warning}`;
    - `requests`: `{posted, answered, ok, error, missing}`;
    - `queue_wait_s` and `run_s`: `{n, p50, p90, max}` each;
    - `batch_size`: `{n_batches, p50, max, mean}`, one entry per distinct `batch_id`, size `1 + len(batch_peers)`;
    - `throughput`: three entries, `orchestrator_wall`, `server_span` and `server_busy`, each `{seconds, requests_per_s, tokens_per_s, n}`.
  - `percentiles(values) -> dict` with `{n, p50, p90, max}` (nearest-rank; all `None` when n is 0).
  - `busy_seconds(intervals) -> float`, the total length of the union of the intervals.

- [ ] **Step 1: Write the failing tests**

```python
def test_percentiles_nearest_rank():  # [1,2,3,4,5,6,7,8,9,10] -> p50 5, p90 9, max 10, n 10; [] -> n 0, others None
def test_busy_seconds_union():  # [(0,2),(1,3),(5,6)] -> 4.0
def test_batch_counted_once():  # 3 replies with batch_id "b1" (peers 2 each) + 1 with "b2" (no peers) -> n_batches 2, max 3, mean 2.0
def test_throughput_three_ways():
    # replies submitted 0, finished 4 and 10 (busy (1,4),(6,10)), n_generated 10 and 30, wall_s 20
    # orchestrator_wall: requests_per_s 0.1, tokens_per_s 2.0; server_span seconds 10; server_busy seconds 7
def test_missing_and_errors_counted():  # 3 posted, 1 ok reply, 1 error reply -> answered 2, ok 1, error 1, missing 1; error replies not in tokens
```

- [ ] **Step 2:** Run the tests. Expected: they fail with ModuleNotFoundError.
- [ ] **Step 3:** Implement `load.py`. `batched_warning` is set from `info["batched"]` when the field is present. `/api/chat/info` has no `batched` field (it returns `model_key` and `max_batch`), so the orchestrator fills `info["batched"]` from `serving.types.is_batched_model(info["model_key"])`. That function is read-only; nothing in `serving/` changes.
- [ ] **Step 4:** Run the tests. Expected: they pass.
- [ ] **Step 5:** Commit: `feat(agents): load metrics from persona session events`.

### Task 3: Orchestrator

**Files:**
- Create: `src/dllm_planners/agents/orchestrator.py`
- Test: `tests/unit/agents/test_orchestrator.py`, `tests/integration/agents/test_personas_scripted.py`

**Interfaces:**
- Consumes:
  - Task 1: `Persona`, `PersonaState`, `next_message`, `record_sent`, `record_reply`;
  - `ServerClient`: `info`, `new_conversation`, `post_turn(cid, content, settings, isolated=False)`, `wait_record(rid, timeout_s=)`, `bundle(rid)`. The bundle gives `bundle["result"]["output_text"]` and `["result"]["totals"]["n_generated"]`.
  - `Transcript`.
- Produces:
  - `RunBudget(max_rounds=10, max_turns_total=100, max_wall_s=3600.0, max_persona_tokens=50000, max_prompt_tokens=24000, wait_timeout_s=1800.0, think_time_s=0.0)`, frozen.
  - `RunResult(stop_reason: str, rounds: int, posted: list[str], missing: list[str], personas: dict[str, str | None], wall_s: float)`. The `personas` dict maps each persona id to its end reason.
  - `Orchestrator(model, client, personas, settings: dict, *, budget=None, transcript, seed=0, clock=time.monotonic, sleep=time.sleep)`.
  - `.run() -> RunResult`.
- Event kinds written to the transcript: `start` (info, settings, personas, budget), `message`, `posted` (persona, request_id, seed), `reply` (persona, request_id, record, n_generated, text), `persona_end` (persona, reason), `warning`, `interrupt`, `end`.
- Run `stop_reason` values: `all_ended`, `max_rounds`, `max_turns_total`, `max_wall_s`, `persona_token_limit`, `server_unavailable`, `interrupted`.
- Round algorithm:
  1. Check the run budget, and stop if it is reached.
  2. For each active persona, in file order, call `next_message`, record its tokens, and end the persona on a reason or an empty `[END]`.
  3. Post the messages in the order of their seeded think time (`random.Random(seed)`, uniform in [0, `think_time_s`]), sleeping the gaps.
  4. For each posted request, `wait_record`. If the record is ok, call `bundle` and `record_reply`; on an error, end that persona.
  5. A persona whose message carried `[END]` ends after its reply is recorded.

  A posted turn counts toward `max_turns_total`. In step 2, stop generating once that cap would be passed.

- [ ] **Step 1: Write the failing tests** (unit tests use a fake client object; the integration test uses `make_server`)

```python
def test_two_rounds_then_all_ended(tmp_path):  # integration: 2 personas, max_turns 2 -> stop all_ended, 4 posted, every reply event has record status "ok"; load_metrics on events -> answered 4
def test_requests_of_a_round_share_a_batch(tmp_path):  # integration: build the server like `make_server` but with `Worker(window_s=0.5, max_batch=4)` (make_server fixes window_s 0): the 2 replies of round 1 have the same batch_id
def test_seeds_and_settings():  # fake client: posts carry settings with seed run_seed + 1000*i + t and isolated False
def test_error_record_ends_only_that_persona():  # fake client: first persona's record status "error" -> personas[p0] == "error", p1 continues
def test_timeout_ends_persona():  # wait_record raises TimeoutError -> "timeout"
def test_server_unavailable_ends_run():  # post_turn raises ServerUnavailable -> stop "server_unavailable"
def test_persona_token_cap_ends_run():  # completion_tokens 20, cap 50 -> stops after the round where the sum passes 50 (no new round)
def test_max_turns_total_caps_generation():  # 3 personas, max_turns_total 4 -> exactly 4 posted
def test_first_interrupt_waits_second_exits():
    # wait_record raises KeyboardInterrupt once -> stop "interrupted", the in-flight replies still recorded, no new round
    # raises twice -> run returns stop "interrupted" with missing == ids without a reply event
def test_end_marker_only_posts_nothing():  # persona reply "[END]" in round 1 -> nothing posted for it, persona "ended", others continue
def test_warns_on_unbatched_or_small_max_batch():  # info with a model key that `is_batched_model` rejects and `max_batch` 1 with 2 personas -> two warning events
```

- [ ] **Step 2:** Run both test files. Expected: they fail with ModuleNotFoundError.
- [ ] **Step 3:** Implement `orchestrator.py`.
  - The second Ctrl-C does not propagate out of `run()`: it returns the result, so the CLI still writes `run.json`.
  - On the first one, write an `interrupt` event, set a flag, and keep waiting for the posted requests.
- [ ] **Step 4:** Run the tests. Expected: they pass.
- [ ] **Step 5:** Commit: `feat(agents): round-based orchestrator for simulated users`.

### Task 4: CLI, starter run and docs

**Files:**
- Create: `scripts/personas.py`
- Test: `tests/unit/test_personas_script.py`
- Modify: `AGENTS.md` (one Commands line), `ARCHITECTURE.md` (a phase 5 codemap entry), `vault/50-maps/open-questions.md` (the 1.5B + dLLM fit on the 4090), `vault/50-maps/project-overview.md`, and the research note (a "Resultado" section).

**Interfaces:**
- Consumes: Tasks 1 to 3; `HFChatModel(model_key, registry=..., allow_download=...)` as in `scripts/agent.py`.
- Produces:
  - `build_parser()`. Subcommand `run` takes `--personas` (default `configs/personas/starter.yaml`), `--base-url http://127.0.0.1:8000`, `--persona-model qwen2.5-1.5b-instruct-ar`, `--device cuda`, `--dtype auto`, `--max-new-tokens 256`, `--max-rounds 10`, `--max-turns-total 100`, `--max-wall-s 3600`, `--max-persona-tokens 50000`, `--wait-timeout-s 1800`, `--think-time-s 0`, `--seed 0`, `--planner threshold-prefix`, `--tau 0.9`, `--k`, `--grouping co-reveal`, `--server-max-new-tokens 128`, `--sessions-dir runs/persona-sessions` and `--allow-download`. Subcommand `load <session>`.
  - `main(argv, *, model=None, http=None) -> dict` returning `{"session": str, "stop_reason": str}`.
  - The session directory is `<sessions-dir>/<stamp>/` and holds `personas.jsonl`, `run.json` and `load.json`. `run.json` contains the config, the persona file path and its contents, the persona model `describe()`, the server info, the base URL, the git SHA, `stop_reason`, `missing` and `personas`.

- [ ] **Step 1: Write the failing tests**

```python
def test_defaults():  # run defaults as listed; load takes a path
def test_run_writes_session(tmp_path):  # make_server + ScriptedChatModel -> {personas.jsonl, run.json, load.json}; load.json requests.answered >= 1
def test_load_recomputes_without_server(tmp_path):  # delete load.json, `load <session>` rewrites a byte-identical file
def test_model_is_never_downloaded_without_the_flag(monkeypatch, tmp_path):  # spy HFChatModel as in test_agent_script.py
```

- [ ] **Step 2:** Run the tests. Expected: they fail because the script does not exist.
- [ ] **Step 3:** Implement the script. `load.json` is written with `sort_keys=True, indent=2`, so `load` reproduces it byte for byte. Then update the docs. The AGENTS.md line says: loads the persona model on GPU, human-run, ask first; needs `serve.py --chat-model`; local cache only unless `--allow-download`.
- [ ] **Step 4:** Run `uv run pytest -q`, deselecting the two environmental `test_ar_prompt_parity` tests if the partial HF snapshot is still there, as ruled in phase 4. Then run `uv run ruff check src scripts tests`. Expected: everything passes, and `wc -l AGENTS.md` is 150 or less.
- [ ] **Step 5:** Commit: `feat(agents): personas CLI with run and load` and `docs: phase 5 simulated users in AGENTS.md, ARCHITECTURE.md and the vault`.
