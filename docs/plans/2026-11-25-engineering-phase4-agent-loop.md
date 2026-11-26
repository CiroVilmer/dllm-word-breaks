# Engineering project, phase 4: our own agent loop on a local model — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An explicit agent loop that drives the phase 3 tools with a local open-weights model
(no paid API). It has guardrails enforced in code, a human approval gate, a full transcript per
session, and an evaluation on tasks whose answers are in committed results.

**Architecture:** New modules under `src/dllm_planners/agents/`:
- `chat.py`: the model interface, `chat(messages, tools) -> ChatReply`.
- `qwen_format.py`: parses `<tool_call>` blocks.
- `hf_chat.py`: a transformers backend, greedy and loaded lazily.
- `guards.py`: limits and the approval gate.
- `transcript.py`: the JSONL session record.
- `loop.py`: the loop.
- `evaluation.py`: the graded tasks.

The loop never touches the model or the server directly. It calls `ChatModel.chat` and
`ToolBox.call`. Everything is tested on CPU with a scripted chat model against the phase 1 app
over the fake backend, as in phase 3.

**Tech Stack:** Python 3.11, transformers 4.57.6 (already locked), pydantic, PyYAML. No new
dependency.

**Spec:** `specs/engineering_project/2026-11-25-dllm-agent-server-design.md` (phase 4).
Research note: `vault/10-research/investigations/2026-11-25-agent-loop-local-model.md`.

## Global Constraints

- Branch `fs/feat-agent-loop`, stacked on `fs/feat-agent-tools` (PR #32). Same gate as #31 and
  #32: ADR-0015 accepted.
- No new dependency. No paid API.
- No weights download and no GPU run without Franco's approval. `qwen2.5-7b-instruct-ar` is about
  15 GB and `qwen2.5-1.5b-instruct-ar` about 3 GB [hipótesis: estimated from parameter count],
  and both are over the 2 GB threshold in AGENTS.md. GPU tests are written, marked `gpu`, and
  human-run.
- Tool-call format, from the measured Qwen2.5 chat template (identical for 7B and 1.5B):
  - the model writes `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`;
  - results go back as `{"role": "tool", "content": <json string>}`;
  - in the history, assistant `tool_calls[i].function.arguments` is a **dict**, never a string;
  - the stop id is `<|im_end|>` = 151645.
- Tools are offered to the model as
  `{"type": "function", "function": {"name", "description", "parameters": spec.json_schema()}}`
  built from `tools.TOOLS`.
- Agent mistakes never raise. They are handled as data, as in phase 3:
  - a malformed call, an unknown or disallowed tool, or a denied approval goes back to the
    model as a tool message `{"error": ...}`;
  - the session ends only on an answer or a limit.
- Defaults:
  - `max_turns=12`;
  - `max_agent_tokens=8000` (generated tokens);
  - `max_prompt_tokens=24000`;
  - `free_generations=3`;
  - `max_tool_result_chars=8000`.
- Agent numbers are exploratory, never paper results. The system prompt says so.
- English code and docs; Conventional Commits; no AI co-author trailer. Run `uv run pytest` and
  `uv run ruff check src scripts tests` before each commit.

## Deviations from the spec (record, do not hide)

- The approval gate is CLI only. The spec allows "CLI prompt or a page button", and the page is
  phase 2.
- "Plan first" and "label claims measured / hypothesis" are asked for in the system prompt and
  recorded. The plan is the text of the first reply. Neither is enforced in code, and the grader
  does not check the labels.
- "Max GPU seconds" is the phase 3 `Budget` as it is, so no second counter. The agent's own
  model time is not budgeted; `max_agent_tokens` bounds it.
- The evaluation runs on CPU with a scripted model in tests. Grading the real model is a
  human-run GPU step.
- Evaluation tasks come from MGSM results only. The FLORES+ data is gated and not on every
  machine.

## Review Focus

1. Text after `</tool_call>`, a missing closing tag, or two calls in one reply: the loop parses
   every closed block in order, reports an unclosed one as malformed and keeps going.
2. A model that repeats the same call forever stops at `max_turns` with
   `stop_reason="max_turns"`. It never hangs.
3. A huge tool result (a trace summary) is truncated to `max_tool_result_chars`, with a note, so
   the prompt does not blow past the context. A prompt over `max_prompt_tokens` stops the session
   before the model is called.
4. stdin closed while the approval gate waits (non-interactive run): `EOFError` means deny. It is
   never an approval and never a crash.
5. A denied `generate` does not reach `ToolBox` and does not touch the budget.

---

### Task 1: Model interface and Qwen tool-call parser

**Files:**
- Create: `src/dllm_planners/agents/chat.py`, `src/dllm_planners/agents/qwen_format.py`
- Test: `tests/unit/agents/test_chat_format.py`

**Interfaces:**
- Produces:
  - `ToolCall(name: str, arguments: dict)`, a frozen dataclass.
  - `ChatReply(text: str, tool_calls: list[ToolCall], malformed: list[str], prompt_tokens: int,
    completion_tokens: int, raw: str)`. `text` is the content with the tool-call blocks removed,
    stripped.
  - `class ChatModel(Protocol): def chat(self, messages: list[dict], tools: list[dict]) ->
    ChatReply`.
  - `tool_definitions(specs: Iterable[ToolSpec]) -> list[dict]` in the wrapper format of the
    Global Constraints.
  - `assistant_message(reply: ChatReply) -> dict`, the history entry. It has `tool_calls` only
    when there are calls, and their arguments stay dicts.
  - `parse_tool_calls(text: str) -> tuple[str, list[ToolCall], list[str]]` in `qwen_format.py`.

- [ ] **Step 1: Write the failing tests.**
  - `test_parses_one_call`: `'<tool_call>\n{"name": "read_results", "arguments": {"experiment":
    "x"}}\n</tool_call>'` gives `("", [ToolCall("read_results", {"experiment": "x"})], [])`.
  - `test_parses_two_calls_in_order_and_keeps_text`: the text before, between and after the calls
    is kept and stripped, and the calls come back in order.
  - `test_malformed_json_is_reported_not_raised`: `'<tool_call>{"name": "x", </tool_call>'` gives
    one malformed string that starts with `"invalid JSON"`, and no calls.
  - `test_missing_fields`: `{"arguments": {}}` gives `"missing name"`; `{"name": "x",
    "arguments": "[]"}` gives `"arguments must be an object"`; a missing `arguments` gives `{}`.
  - `test_unclosed_block`: `'<tool_call>{"name": "x", "arguments": {}}'` gives one malformed
    `"unclosed <tool_call>"`, and no calls.
  - `test_tool_definitions_wrap_every_spec`: the names are those of `TOOLS`, and each `parameters`
    equals `spec.json_schema()`.
  - `test_assistant_message_keeps_dict_arguments`: `msg["tool_calls"][0]["function"]["arguments"]`
    is a dict, and a reply without calls has no `tool_calls` key.
- [ ] **Step 2:** Run `uv run pytest tests/unit/agents/test_chat_format.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement.**
  - Use the regex `<tool_call>\s*(.*?)\s*</tool_call>` with `re.DOTALL`.
  - After removing the closed blocks, a leftover `<tool_call>` counts as unclosed.
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5:** Commit `feat(agents): chat model interface and Qwen tool-call parser`.

### Task 2: Guards and transcript

**Files:**
- Create: `src/dllm_planners/agents/guards.py`, `src/dllm_planners/agents/transcript.py`
- Test: `tests/unit/agents/test_guards_transcript.py`

**Interfaces:**
- Produces:
  - `Limits` (frozen dataclass) with the defaults of the Global Constraints, plus
    `allowed_tools: frozenset[str] | None = None`, where None means every tool of `TOOLS`.
  - `ApprovalGate = Callable[[str, dict, int], bool]`, called as
    `(tool_name, arguments, generation_number)`.
  - `cli_approval(input_fn=input, print_fn=print) -> ApprovalGate`. It prints the tool, the
    arguments and the generation number. Only `y` or `yes` (case-insensitive, stripped) approves.
    `EOFError` or `KeyboardInterrupt` denies.
  - `always(answer: bool) -> ApprovalGate` for tests and `--yes`.
  - `Transcript(path: Path)`:
    - `.write(kind: str, **fields)` appends one JSON line with `kind`, `t` (`time.time()`) and the
      fields;
    - `.events() -> list[dict]` reads them back.
  - The kinds are `start`, `model_input`, `model_output`, `plan`, `tool_call`, `tool_result`,
    `guard` and `end`.

- [ ] **Step 1: Write the failing tests.**
  - `test_cli_approval_yes_no_eof`: the inputs `"y"`, `" YES "`, `"n"` and `""` give True, True,
    False, False, and an `input_fn` that raises `EOFError` gives False.
  - `test_transcript_roundtrip`: two writes, then `events()` gives both in order, each with `kind`
    and `t`. Writing creates the parent directory.
  - `test_transcript_is_json_lines_with_unicode`: the Spanish text "¿más?" stays readable in the
    file (`ensure_ascii=False`).
- [ ] **Step 2:** Run `uv run pytest tests/unit/agents/test_guards_transcript.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5:** Commit `feat(agents): agent limits, CLI approval gate and session transcript`.

### Task 3: The agent loop

**Files:**
- Create: `src/dllm_planners/agents/loop.py`, `tests/support/scripted_chat.py`
- Test: `tests/unit/agents/test_loop.py`

**Interfaces:**
- Consumes:
  - `ChatModel`, `ChatReply`, `tool_definitions` and `assistant_message` (Task 1);
  - `Limits`, `ApprovalGate` and `Transcript` (Task 2);
  - `ToolBox.call(name, arguments) -> dict` and `ToolBox.budget` (phase 3).
- Produces:
  - `SYSTEM_PROMPT: str`, which asks the model to:
    - write a short plan first;
    - use only the tools;
    - cite the experiment and setting or the request id for every number;
    - label claims measured or hypothesis;
    - remember that numbers are exploratory;
    - answer without a tool call when done.
  - `AgentResult(answer: str | None, stop_reason: Literal["answered", "max_turns",
    "max_agent_tokens", "max_prompt_tokens"], turns: int, agent_tokens: int, generations: int,
    plan: str | None)`.
  - `AgentLoop(model, toolbox, *, limits=Limits(), approve=always(False), transcript=None,
    system_prompt=SYSTEM_PROMPT)` with `.run(task: str) -> AgentResult`.
  - In `tests/support/scripted_chat.py`, `ScriptedChatModel(replies: list[str],
    prompt_tokens=100, completion_tokens=20)`. It parses each scripted string with
    `parse_tool_calls`, records every `messages` it gets in `.seen`, and repeats the last reply
    when the list runs out.

- [ ] **Step 1: Write the failing tests.** They use `make_server` from
  `tests/support/agent_fakes.py`, the phase 1 app over the fake backend.
  - `test_answers_after_one_tool_call`: the replies are a plan text plus a `list_planners` call,
    then a final text. The result has `stop_reason="answered"`, `turns=2` and `plan` equal to the
    first text. The second model input contains a tool message whose JSON has `"planners"`.
  - `test_malformed_call_goes_back_as_error`: the first reply is malformed and the second answers.
    The second input's last message is a tool message with `"malformed tool call"`, and the loop
    answers.
  - `test_unknown_and_disallowed_tools_are_errors`: with `allowed_tools={"list_planners"}`, a call
    to `read_results` gets `{"error": "tool read_results is not allowed ..."}` and ToolBox is never
    called. Check that the ToolBox log file has no `read_results` line.
  - `test_max_turns`: a model that always calls `budget_status` stops at `turns == max_turns`,
    `stop_reason="max_turns"` and `answer is None`.
  - `test_max_agent_tokens`: with `completion_tokens=50` and `max_agent_tokens=120`, the loop
    stops after the third reply with `"max_agent_tokens"`.
  - `test_max_prompt_tokens_checked_before_sending`: with `prompt_tokens=30000` reported on the
    first reply, the next turn is not sent and the stop reason is `"max_prompt_tokens"`.
  - `test_free_quota_then_gate`: with `free_generations=1`, two `generate` calls and an
    approve-false gate:
    - the first runs and the budget shows `used_generations == 1`;
    - the second gets `{"error": "denied by the human operator ..."}`;
    - the budget stays at 1;
    - the gate was called once with `generation_number == 2`.
  - `test_eof_gate_denies`: `cli_approval(input_fn=raise EOFError)` in the loop gives the same
    denial (Review Focus 4).
  - `test_tool_result_truncated`: with `max_tool_result_chars=50`, the tool message content is at
    most 50 characters plus the note `"... [truncated: N chars]"` (Review Focus 3).
  - `test_two_calls_run_in_order`: one reply with two calls gives two tool messages in the same
    order.
  - `test_transcript_records_the_session`: the kinds in order are `start`, `model_input`,
    `model_output`, `plan`, `tool_call`, `tool_result`, …, `end`. `end` carries `stop_reason`,
    `agent_tokens` and `generations`. `model_output` carries `raw`, `prompt_tokens` and
    `completion_tokens`.
- [ ] **Step 2:** Run `uv run pytest tests/unit/agents/test_loop.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `AgentLoop.run`.**
  - Before each turn, check `turns`, `agent_tokens` and the last `prompt_tokens` against the
    limits.
  - Call the model and record the reply. Messages are `[system, user(task), …]`.
  - The first reply's `text` is the plan.
  - When there are no calls and no malformed blocks, the answer is the text.
  - Otherwise:
    - append `assistant_message(reply)`;
    - append one tool message per malformed block;
    - then run the calls in order: allowed check, then the quota and gate for `generate` (count the
      session's generate *requests*: the first `free_generations` pass, later ones ask the gate),
      then `toolbox.call`;
    - truncate the content with `json.dumps(result, ensure_ascii=False)` and append it.
  - `generations` counts the generate calls that reached ToolBox.
- [ ] **Step 4:** Run the same command, then `uv run pytest tests/unit/agents -q`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(agents): explicit agent loop with guardrails and approval gate`.

### Task 4: Hugging Face chat backend

**Files:**
- Create: `src/dllm_planners/agents/hf_chat.py`
- Test: `tests/unit/agents/test_hf_chat.py`, `tests/gpu/test_agent_hf_gpu.py`

**Interfaces:**
- Consumes: `models.registry.load_registry`, `runs.config.resolve_dtype`, `parse_tool_calls`,
  `ChatReply`.
- Produces: `HFChatModel(model_key: str, *, registry: dict | None = None, device: str = "cuda",
  dtype: str = "auto", max_new_tokens: int = 1024, seed: int = 0, loader=None)`, which implements
  `ChatModel`.
  - `loader(entry, dtype, device) -> (tokenizer, model)` loads on the first `chat`. The default
    uses `AutoTokenizer` and the registry `loader` class at the pinned `revision`.
  - `.describe() -> dict` returns the model key, hf_id, revision, dtype, seed and max_new_tokens,
    for the transcript `start` event.

- [ ] **Step 1: Write the failing tests** (CPU). They use a fake tokenizer and model passed
  through `loader`. The fake `apply_chat_template` records `tools`, and the fake `generate` returns
  fixed ids that decode to a tool call.
  - `test_lazy_load`: constructing the model does not call the loader, and the first `chat` calls
    it exactly once across two chats.
  - `test_chat_parses_generated_tool_call`: the decoded new tokens
    `'<tool_call>\n{"name": "list_planners", "arguments": {}}\n</tool_call><|im_end|>'` give one
    call, with `completion_tokens` equal to the new-token count and `prompt_tokens` equal to the
    input length.
  - `test_generation_is_greedy_and_seeded`: `generate` gets `do_sample=False`, `eos_token_id=151645`
    and `max_new_tokens`, and `torch.manual_seed` is called with `seed` before it.
  - `test_rejects_non_ar_model`: a dLLM key (`fast-dllm-v2-1.5b`) raises `ValueError` at
    construction ("paradigm autoregressive").
- [ ] **Step 2:** Run `uv run pytest tests/unit/agents/test_hf_chat.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Call `apply_chat_template(messages, tools=tools, add_generation_prompt=True,
    return_tensors="pt")`.
  - Decode only the new tokens, with `skip_special_tokens=False`, cut at `<|im_end|>`, and parse.
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5:** Write `tests/gpu/test_agent_hf_gpu.py` (marked `gpu`, skipped unless CUDA is
  available and the weights are cached). Test `qwen2.5-1.5b-instruct-ar`: one `chat` with the
  `TOOLS` definitions and the user message "List the planners the server accepts." gives at least
  one parsed `ToolCall` or a malformed entry. Do not run it.
- [ ] **Step 6:** Commit `feat(agents): transformers chat backend for local instruct models`.

### Task 5: Evaluation on known answers

**Files:**
- Create: `src/dllm_planners/agents/evaluation.py`, `configs/agent_eval/tasks.yaml`
- Test: `tests/unit/agents/test_evaluation.py`, `tests/integration/agents/test_eval_scripted.py`

**Interfaces:**
- Consumes: `AgentResult` (Task 3), `Transcript.events()` (Task 2).
- Produces:
  - `EvalTask(id: str, prompt: str, numbers: list[float], tolerance: float, must_mention:
    list[str], must_cite: list[str], max_generations: int)`.
  - `load_tasks(path: Path) -> list[EvalTask]`.
  - `Grade(task_id, conclusion: bool, traceable: bool, budget: bool, notes: list[str])` with a
    `.passed` property.
  - `grade(task, result, events) -> Grade`:
    - **conclusion**: the answer exists, every expected number appears in it (any number within
      `tolerance`), and every `must_mention` string appears (case-insensitive);
    - **traceable**: every `must_cite` string appears in the answer **and** in at least one
      `tool_result` event, so the agent read it from a tool;
    - **budget**: `stop_reason == "answered"` and `result.generations <= task.max_generations`.
- `configs/agent_eval/tasks.yaml` has three tasks. The answers were measured on 2026-11-25 with
  `read_results`, and the numbers are written to 2 decimals.
  1. `cp4-pard-language-gap`. Prompt: "On MGSM with Fast-dLLM v2 (experiment cp4-dllm-mgsm), is
     PARD tau 0.9 slower in Spanish than in English in kept tokens per reveal forward?"
     - `numbers: [1.76, 2.25]`, `tolerance: 0.01`;
     - `must_mention: ["Spanish"]`;
     - `must_cite: ["ptau0.9-b16"]`;
     - `max_generations: 0`.
  2. `cp3-k8-grouping-es`. Prompt: "In experiment cp3-dllm-mgsm, which of the settings
     k8-gopw-b16 and k8-grp-b16 has the lower kept tokens per reveal forward in Spanish?"
     - `numbers: [4.89, 5.78]`;
     - `must_mention: ["k8-grp-b16"]`;
     - `must_cite: ["k8-grp-b16", "k8-gopw-b16"]`;
     - `max_generations: 0`.
  3. `new-run-tau`. Prompt: "Generate one Spanish answer to 'Explicá en una oración qué es un
     planner.' with threshold-prefix tau 0.9 and one with tau 1.0, then compare their kept tokens
     per reveal forward."
     - `numbers: []`;
     - `must_mention: []`;
     - `must_cite: []`;
     - `max_generations: 2`.

     The grader checks only budget and an answer. Traceability passes when there is nothing to
     cite.

- [ ] **Step 1: Write the failing tests.**
  - `test_grade_passes_a_correct_cited_answer`, `test_grade_fails_wrong_number`,
    `test_grade_fails_citation_not_from_a_tool` (the answer cites `ptau0.9-b16`, but no
    tool_result has it), `test_grade_fails_over_budget` and `test_load_tasks_reads_the_three`.
  - The integration test `test_scripted_agent_passes_task_1` runs `AgentLoop` with a scripted
    model:
    - it calls `read_results` on the real committed `cp4-dllm-mgsm`, through `create_app` over the
      repo `results/` as in `test_read_results_cp4.py`;
    - then it answers with "1.76 … 2.25 … ptau0.9-b16 …";
    - `grade(...)` passes all three checks.
- [ ] **Step 2:** Run `uv run pytest tests/unit/agents/test_evaluation.py
  tests/integration/agents/test_eval_scripted.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** To match numbers, find them with the regex `-?\d+(?:\.\d+)?` in the
  answer.
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5:** Commit `feat(agents): evaluation of agent sessions on tasks with known answers`.

### Task 6: CLI, docs and vault

**Files:**
- Create: `scripts/agent.py`
- Modify: `AGENTS.md` (Commands: one line, the file stays ≤ 150 lines), `ARCHITECTURE.md`
  (`agents/` codemap entry)
- Modify the vault:
  - the research note gets a "Resultado" section;
  - `vault/50-maps/open-questions.md`, engineering project section;
  - `vault/50-maps/project-overview.md`.
- Test: `tests/unit/test_agent_script.py`

**Interfaces:**
- Consumes everything above.
- Produces `scripts/agent.py` with two subcommands:
  - `run --task TEXT`;
  - `eval [--tasks configs/agent_eval/tasks.yaml] [--only ID]`.

  Common flags:
  - `--base-url` (default `http://127.0.0.1:8000`);
  - `--model` (default `qwen2.5-7b-instruct-ar`);
  - `--sessions-dir` (default `runs/agent-sessions`);
  - `--max-turns`, `--free-generations`, `--max-generations` (default 20) and `--max-gpu-s`
    (default 600);
  - `--yes` (approve every gate; logged in `start`).

  Each session writes into `<sessions-dir>/<UTC timestamp>-<task id or "adhoc">/`:
  - `transcript.jsonl`;
  - `calls.jsonl` (the ToolBox log);
  - `answer.md`.

  `eval` also writes `grades.json` in the sessions dir and prints one line per task.
  `main(argv, *, model=None, http=None)` accepts an injected chat model and HTTP transport for
  tests.

- [ ] **Step 1: Write the failing tests.**
  - `test_run_writes_session_files`: a scripted model and `make_server` give the three files, and
    `answer.md` holds the final text.
  - `test_eval_writes_grades`: a scripted model that passes task 1 under `--only
    cp4-pard-language-gap` gives `grades.json` with `passed: true`.
  - `test_defaults`: the parser defaults match the Interfaces above.
- [ ] **Step 2:** Run `uv run pytest tests/unit/test_agent_script.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement the script and edit the docs.**
  - The AGENTS.md line says: GPU, human-run, ask first; needs `serve.py --chat-model` for tasks
    that generate.
- [ ] **Step 4:** Run `uv run pytest -q > <workspace>/full.txt` and `uv run ruff check src scripts tests`.
  Expected: all pass, except the pre-existing ruff issues listed in the phase 3 plan.
- [ ] **Step 5:** Commit `feat(agents): agent CLI with run and eval` and `docs: phase 4 agent loop`.
