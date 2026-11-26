# Engineering project, phase 1: inference server core — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Local chat endpoints that queue concurrent requests, group compatible ones into one
`decode_batch()` call on a single GPU thread, persist every generation as a normal trace run plus
a server record, and replay the reveal steps to the client over SSE.

**Architecture:** New subpackage `src/dllm_planners/serving/`. Pure pieces first (settings,
batch formation, event replay), then persistence, then a backend that wraps the existing loops,
then one worker thread that owns the backend, then FastAPI routes included in the existing
`api/create_app` only when a chat service is passed. Everything is tested on CPU with a fake
backend and with the batched-loop stub; the real model is a human-run GPU test.

**Tech Stack:** Python 3.11, FastAPI 0.159.1 / Starlette 1.9.0 (already locked), PyTorch,
pytest. No new dependency in this phase.

**Spec:** `specs/engineering_project/2026-11-25-dllm-agent-server-design.md` (phase 1).
Research note: `vault/10-research/investigations/2026-11-25-dllm-agent-server.md`.
Decision: `vault/40-decisions/ADR-0015-interactive-server-and-agent-tools.md`.

## Global Constraints

- **Gate:** do not merge this branch until the team accepts ADR-0015 (it is `proposed`). Code can
  be written and reviewed before that.
- Bind only to `127.0.0.1`; keep `TrustedHostMiddleware` with `ALLOWED_HOSTS`.
- No new dependency. SSE via `starlette.responses.StreamingResponse` with media type
  `text/event-stream`.
- Never change `decode()`, `decode_batch()`, planners or the trace schema. Streaming is replay.
- One worker thread is the only caller of `decode()` / `decode_batch()` (ADR-0012: one GPU thread,
  serialized jobs; a batch is one job).
- The model loads on the first job, never at startup (ADR-0012).
- `create_app` stays side-effect free: it receives a ready `ChatService` or `None`.
- Every generation writes a run dir (manifest + `samples/<request_id>/steps.jsonl` +
  `result.json`) before its server record; a failed job writes an error record. Nothing is lost.
- Fast-dLLM v2 `max_new_tokens` must pass `runs.profiles.check_v2_new_tokens` (multiple of 32).
- English for code, comments, commits. Branch `fs/feat-serving-core` from
  `fs/docs-engineering-project-spec`. Conventional Commits, no AI co-author trailer.
- Before each commit: `uv run pytest` and `uv run ruff check .` pass.

## Review Focus

1. Client disconnects mid-stream: the generation still completes and is persisted; the record is
   readable later through `GET /api/chat/requests/{id}`. (Task 7 test.)
2. Invalid settings (`threshold-prefix` without `tau`, `max_new_tokens=50` on Fast-dLLM v2): 422
   before anything is queued. (Task 1 and Task 7 tests.)
3. The backend raises (out of memory, bug): every request of that batch gets an `error` event and
   an error record on disk; the worker keeps serving the next batch. (Task 5 test.)
4. A second turn posted to a conversation whose previous turn is still pending: 409, so turns of
   one conversation never race. (Task 7 test.)
5. Two requests with equal settings but one `isolated: true`: they never share a batch. (Task 2
   test.)

---

### Task 1: Request settings and validation

**Files:**
- Create: `src/dllm_planners/serving/__init__.py` (empty docstring module)
- Create: `src/dllm_planners/serving/types.py`
- Test: `tests/unit/serving/test_types.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) DecodeSettings(planner: Literal["threshold","topk","threshold-prefix"], tau: float | None = None, k: int | None = None, grouping: str = "co-reveal", max_new_tokens: int = 128, seed: int = 0)`
  - `DecodeSettings.batch_key(self) -> tuple` — all fields except `seed` (seeds are per row in `decode_batch(seeds=...)`).
  - `DecodeSettings.to_run_config(self, model: str, *, batch_size: int) -> RunConfig` — `chat=True`; `engine=ENGINE_BATCHED` and the given `batch_size` for Fast-dLLM v2 keys, `ENGINE_LOOP` and 1 otherwise.
  - `validate_settings(model: str, s: DecodeSettings) -> list[str]` — wraps `runs.config.validate_config(s.to_run_config(model, batch_size=1))`.
  - `@dataclass(frozen=True) GenerationRequest(request_id: str, conversation_id: str, turn: int, messages: tuple[dict[str, str], ...], settings: DecodeSettings, isolated: bool, submitted_at: float)`
  - `new_request_id() -> str` — `uuid4().hex[:12]`, matches the API's run-id pattern.

- [ ] **Step 1: Write the failing tests**

```python
def test_batch_key_ignores_seed():
    a = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64, seed=1)
    b = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64, seed=2)
    assert a.batch_key() == b.batch_key()

def test_batch_key_differs_on_tau():
    assert DecodeSettings("threshold-prefix", tau=0.9).batch_key() != DecodeSettings("threshold-prefix", tau=0.7).batch_key()

def test_threshold_prefix_without_tau_is_invalid():
    assert validate_settings("fast-dllm-v2-1.5b", DecodeSettings("threshold-prefix", max_new_tokens=64))

def test_v2_max_new_tokens_not_multiple_of_32_is_invalid():
    assert validate_settings("fast-dllm-v2-1.5b", DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=50))

def test_valid_settings_have_no_problems():
    assert validate_settings("fast-dllm-v2-1.5b", DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64)) == []

def test_v2_run_config_is_batched():
    cfg = DecodeSettings("threshold-prefix", tau=0.9, max_new_tokens=64).to_run_config("fast-dllm-v2-1.5b", batch_size=4)
    assert (cfg.engine, cfg.batch_size, cfg.chat) == (ENGINE_BATCHED, 4, True)
```

Use the registry key spelled in `configs/models.yaml` for Fast-dLLM v2 1.5B (`fast-dllm-v2-1.5b`, checked). If `validate_config` does not catch either invalid case, add
the missing check in `validate_settings` (call `check_v2_new_tokens` directly), not in
`runs/config.py`.

- [ ] **Step 2: Run** `uv run pytest tests/unit/serving/test_types.py -v` — Expected: FAIL (module not found).
- [ ] **Step 3: Implement** the interfaces above in `serving/types.py`.
- [ ] **Step 4: Run** the same command — Expected: PASS. Then `uv run ruff check .`.
- [ ] **Step 5: Commit** `feat(serving): request settings and validation`

### Task 2: Batch formation (pure)

**Files:**
- Create: `src/dllm_planners/serving/scheduler.py`
- Test: `tests/unit/serving/test_scheduler.py`

**Interfaces:**
- Consumes: `GenerationRequest`, `DecodeSettings.batch_key` (Task 1).
- Produces:
  - `next_batch(pending: Sequence[GenerationRequest], *, max_batch: int, window_s: float, now: float, batched_model: bool) -> list[GenerationRequest]` — returns the batch to run now, or `[]` to keep waiting.

Rule (the tests pin it): the head is the oldest pending request. If `batched_model` is False or
the head is `isolated`, return `[head]`. Otherwise collect, in arrival order, non-isolated
requests with the head's `batch_key`, up to `max_batch`. Return them if the batch is full or
`now - head.submitted_at >= window_s`; else `[]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_isolated_runs_alone(): ...          # head isolated, 3 compatible behind -> [head]
def test_isolated_never_joins(): ...        # head normal, next equal but isolated -> excluded
def test_groups_by_key_in_arrival_order(): ...  # keys A,B,A,A -> [A1,A3,A4] after window
def test_waits_inside_window(): ...          # 2 of max 4, now - head = 0.01 < 0.05 -> []
def test_full_batch_runs_before_window(): ...  # 4 of max 4 at now == head -> 4 requests
def test_oldest_first_across_keys(): ...     # head key B older than A's -> batch is B's
def test_unbatched_model_runs_one(): ...     # batched_model=False -> [head]
```

Each test builds requests with a helper `req(i, key_tau, isolated=False, t=...)`; assertions
compare `request_id` lists.

- [ ] **Step 2: Run** `uv run pytest tests/unit/serving/test_scheduler.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `next_batch`.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat(serving): batch formation by settings key`

### Task 3: Replay events and SSE framing (pure)

**Files:**
- Create: `src/dllm_planners/serving/events.py`
- Test: `tests/unit/serving/test_events.py`

**Interfaces:**
- Produces:
  - `reveal_events(steps: Sequence[Mapping], result: Mapping) -> Iterator[dict]` — one
    `{"type": "step", "step": i, "fwd": row["fwd"], "positions": row["chosen"], "tokens": row["tok"], "conf": row["chosen_conf"]}` per step row with a non-empty `chosen`, then one
    `{"type": "done", "text": ..., "totals": result["totals"]}`. Read the text field name from
    `trace/sample.py` `build_result` (do not guess).
  - `error_event(message: str) -> dict` — `{"type": "error", "detail": message}`.
  - `format_sse(event: Mapping) -> str` — `f"event: {event['type']}\ndata: {json}\n\n"`, JSON
    compact, `ensure_ascii=False`.

- [ ] **Step 1: Write the failing tests**

```python
def test_one_event_per_revealing_step_then_done(): ...  # 3 rows, one with chosen=[] -> 2 step + 1 done
def test_step_event_fields(): ...   # positions == chosen, tokens == tok, conf == chosen_conf
def test_sse_frame_shape():
    assert format_sse({"type": "done", "text": "ñ"}) == 'event: done\ndata: {"type":"done","text":"ñ"}\n\n'
```

Build step rows with a real `StepRecord` from a 3-step `decode()` run on `FakeAdapter`
(`models/fake.py`), serialized as `trace/io.write_sample` does, so the test tracks the schema.

- [ ] **Step 2–4:** run (FAIL), implement, run (PASS).
- [ ] **Step 5: Commit** `feat(serving): replay reveal events as SSE frames`

### Task 4: Store (runs, server records, conversations)

**Files:**
- Create: `src/dllm_planners/serving/store.py`
- Test: `tests/unit/serving/test_store.py`

**Interfaces:**
- Consumes: `GenerationRequest` (Task 1); `trace.io.write_manifest`, `write_sample`, `read_steps`, `read_result`.
- Produces:
  - `@dataclass(frozen=True) Generation(request_id: str, manifest: dict, steps: tuple[StepRecord, ...], result: dict)`
  - `@dataclass(frozen=True) ServerRecord(request_id: str, conversation_id: str, turn: int, status: Literal["ok","error"], run_id: str | None, batch_id: str, batch_peers: tuple[str, ...], submitted_at: float, started_at: float, finished_at: float, error: str | None = None)`
  - `class ServerStore(root: Path)` with:
    - `write_generation(gen: Generation, record: ServerRecord) -> Path` — run dir `root/runs/<manifest["run_id"]>/` (manifest, then sample `gen.request_id`), then append the record as one JSON line to `root/records.jsonl`.
    - `write_error(record: ServerRecord) -> None` — append only.
    - `record(request_id: str) -> ServerRecord | None` — last line for that id.
    - `steps_and_result(record: ServerRecord) -> tuple[list[dict], dict]`.
    - `append_turn(conversation_id: str, role: str, content: str, request_id: str | None) -> None` and `conversation(conversation_id: str) -> list[dict]` — `root/conversations/<id>.jsonl`, one line per turn.
  - `runs/` under `root` is what `scripts/serve.py --runs-dir` can point at, so the existing viewer opens these runs.

- [ ] **Step 1: Write the failing tests**

```python
def test_generation_roundtrip(tmp_path): ...     # write, then record() and steps_and_result() match
def test_run_written_before_record(tmp_path, monkeypatch): ...  # make the record append raise: run dir exists, record() is None
def test_error_record_has_no_run(tmp_path): ...  # status "error", run_id None, error text kept
def test_conversation_order(tmp_path): ...       # user, assistant, user -> same order back
def test_viewer_reads_server_runs(tmp_path): ... # create_app(runs_dir=tmp_path/"runs") lists the run (TestClient GET /api/runs)
```

- [ ] **Step 2–4:** run (FAIL), implement, run (PASS).
- [ ] **Step 5: Commit** `feat(serving): persist generations, records and conversations`

### Task 5: Worker thread with a fake backend

**Files:**
- Create: `src/dllm_planners/serving/worker.py`
- Test: `tests/unit/serving/test_worker.py`

**Interfaces:**
- Consumes: `next_batch` (Task 2), `ServerStore`, `Generation`, `ServerRecord` (Task 4).
- Produces:
  - `class Backend(Protocol)`: `model_key: str`; `batched: bool`; `run(requests: Sequence[GenerationRequest]) -> list[Generation]` (same order as `requests`).
  - `class Worker(backend: Backend, store: ServerStore, *, max_batch: int = 8, window_s: float = 0.05, clock: Callable[[], float] = time.monotonic)` with:
    - `submit(req: GenerationRequest) -> None` — enqueue; thread-safe.
    - `wait(request_id: str, timeout: float | None = None) -> ServerRecord` — blocks until the record exists.
    - `start() -> None`, `stop() -> None` — one daemon thread; `stop` drains nothing, joins.
  - Per job: `batch_id = new_request_id()`; on success one `write_generation` per request with `batch_peers` = the other ids; on any exception from `backend.run`, one `write_error` per request with `error=repr(exc)`, then continue.
  - Also writes the assistant turn (`append_turn(..., "assistant", text, request_id)`) after a successful generation.

- [ ] **Step 1: Write the failing tests** with `FakeBackend` in the test file (records the batches it
  receives, returns `Generation`s built from `FakeAdapter` decodes; optional `fail_on` call index).

```python
def test_compatible_requests_share_one_job(tmp_path): ...  # 3 submitted inside window -> backend.calls == [[r1,r2,r3]]
def test_batch_peers_recorded(tmp_path): ...               # r1.batch_peers == ("r2","r3")
def test_backend_error_writes_error_records_and_continues(tmp_path): ...  # fail first job; second job ok
def test_isolated_is_its_own_job(tmp_path): ...
def test_assistant_turn_appended(tmp_path): ...
```

Use an injected clock and `window_s=0` where timing would make the test flaky.

- [ ] **Step 2–4:** run (FAIL), implement, run (PASS).
- [ ] **Step 5: Commit** `feat(serving): single GPU worker thread`

### Task 6: Harness backend (real loops, CPU stub test)

**Files:**
- Create: `src/dllm_planners/serving/backend.py`
- Test: `tests/integration/serving/test_backend_stub.py`
- Test (GPU, human-run): `tests/gpu/test_serving_gpu.py`

**Interfaces:**
- Consumes: `DecodeSettings.to_run_config` (Task 1), `Generation` (Task 4); `decode_batch`, `decode`, `build_planner_for`, `build_windows_for`, `PROFILES`, `make_manifest`, `build_result`.
- Produces:
  - `encode_conversation(tokenizer, messages: Sequence[Mapping[str, str]], device, chat_kwargs: Mapping | None = None) -> torch.Tensor` — `apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True, **chat_kwargs)`, then the same tokenizer call as `runs.config.encode_prompt`.
  - `class HarnessBackend(model_key: str, *, loader: Callable[[], tuple[adapter, tokenizer]] | None = None)` implementing `Backend`. `batched` is True only for Fast-dLLM v2 keys. The adapter loads on the first `run` (lazy; default loader = the profile's loader used by `scripts/run.py`).
  - Batched path: one `decode_batch(adapter, ids, s.max_new_tokens, selection="planner", planner=build_planner_for(cfg), finished_rows=BATCHED_FINISHED_ROWS, record_steps=True, seeds=[r.settings.seed for r in requests])`, then per row `build_result(..., batch=stats, batch_meta={"batch_size", "batch_index": 0, "slot", "finished_rows"})` and one manifest per request from `make_manifest(cfg, ...)` with `dataset={"name": "chat", "request_id": ...}`. Copy the call pattern from `bench/execute.py` `_run_batched_cell`.
  - Loop path: one `decode()` per request, as `bench/execute.py` `_run_cell`.

- [ ] **Step 1: Write the failing test** with `StubV2BatchModel` (`tests/support/stub_v2_batch.py`) wrapped in `FastDLLMv2BatchAdapter` and `FakeTokenizer`, injected through `loader`:

```python
def test_batch_of_three_returns_three_generations(): ...   # order kept, request_id kept
def test_each_generation_has_steps_and_a_manifest(): ...    # steps non-empty; manifest["run_id"] distinct
def test_seeds_are_per_request(): ...                      # same prompt, seeds 1 and 2 recorded in result
def test_loader_called_once_lazily(): ...                  # 0 calls after __init__, 1 after two runs
```

If `make_manifest` needs adapter or tokenizer attributes the stub lacks, add them in a test
subclass, never in production code. `FakeTokenizer` needs `apply_chat_template`: add it in the
test helper.

- [ ] **Step 2–4:** run (FAIL), implement, run (PASS).
- [ ] **Step 5: Write** `tests/gpu/test_serving_gpu.py` (`pytestmark = pytest.mark.gpu`): Fast-dLLM v2 1.5B, two Spanish chat requests of 64 tokens in one batch, asserts both texts non-empty and both run dirs readable. Do not run it; it is human-run (ask first, AGENTS.md).
- [ ] **Step 6: Commit** `feat(serving): harness backend over decode_batch and decode`

### Task 7: Chat service, routes and launcher flag

**Files:**
- Create: `src/dllm_planners/serving/service.py`, `src/dllm_planners/serving/routes.py`
- Modify: `src/dllm_planners/api/app.py` (`create_app` gains `chat: ChatService | None = None`; when set, include the router and allow `POST` in CORS)
- Modify: `scripts/serve.py` (`--chat-model KEY`, `--chat-dir PATH` default `runs/chat/`; builds `ChatService` with `HarnessBackend`, starts the worker, stops it on shutdown)
- Test: `tests/unit/serving/test_routes.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces:
  - `class ChatService(worker: Worker, store: ServerStore, model_key: str)` with `new_conversation() -> str`, `post_turn(conversation_id, content, settings, isolated) -> str` (appends the user turn, builds the `GenerationRequest` from the whole conversation, submits it; raises `TurnPending` if the conversation's last request is still pending), `events(request_id) -> Iterator[str]` (waits for the record, then `format_sse` of the replay, or one `error` frame).
  - Routes under `/api/chat`:
    - `POST /api/chat/conversations` -> `{"conversation_id"}`
    - `POST /api/chat/conversations/{cid}/turns` body `{"content", "settings": DecodeSettings fields, "isolated": false}` -> 202 `{"request_id"}`; 422 with the `validate_settings` messages; 409 on `TurnPending`; 404 unknown conversation.
    - `GET /api/chat/requests/{rid}/events` -> SSE stream.
    - `GET /api/chat/requests/{rid}` -> the `ServerRecord` as JSON; 202 `{"status": "pending"}` while queued or running (`Worker.is_pending(request_id) -> bool`, added in this task); 404 for an unknown id.
    - `GET /api/chat/conversations/{cid}` -> turns.
    - `GET /api/chat/planners` -> the three count rules and the grouping names accepted by `build_planner`.
  - Ids validated with the same pattern the read-only API uses for run ids (`api/paths.py`).

- [ ] **Step 1: Write the failing tests** with `TestClient(create_app(..., chat=ChatService(Worker(FakeBackend(), ...))))`:

```python
def test_post_turn_then_stream_ends_with_done(): ...
def test_invalid_settings_422_and_nothing_queued(): ...   # FakeBackend.calls stays empty
def test_second_turn_while_pending_is_409(): ...          # worker not started
def test_unknown_conversation_404(): ...
def test_disconnect_mid_stream_still_persists(): ...      # read one frame, close; record later "ok", run dir exists
def test_backend_error_streams_error_frame(): ...
def test_read_only_app_unchanged_without_chat(): ...      # create_app() has no /api/chat routes; CORS methods still ["GET"]
```

- [ ] **Step 2–4:** run (FAIL), implement, run (PASS). Then the whole suite: `uv run pytest` and `uv run ruff check .`.
- [ ] **Step 5: Docs** — `ARCHITECTURE.md` codemap entry for `serving/` (status: built, CPU-tested, no GPU run yet, pending ADR-0015); `AGENTS.md` Commands line for `scripts/serve.py --chat-model` (AGENTS.md changes go through the PR); `web/openapi.json` unchanged (chat routes exist only with `--chat-model`; say so in the PR).
- [ ] **Step 6: Commit** `feat(serving): chat routes and serve.py --chat-model`

### Task 8: Session log and PR

- [ ] Run the `session-wrapup` skill (log in `vault/60-logs/`, handoff prompt if unfinished).
- [ ] Open a PR from `fs/feat-serving-core` (new subsystem: one human review), linking the research note and ADR-0015, listing what was tested (CPU only) and that the GPU test was not run. No merge before ADR-0015 is accepted.
