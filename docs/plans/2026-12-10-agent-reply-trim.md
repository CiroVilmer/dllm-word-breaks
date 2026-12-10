# Agent reply trim Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** stop the agent loop from turning one bad reply into many error steps (invented ids, repeated calls past the cap), and show the trim as one step in /how-it-works.

**Architecture:** `AgentLoop.run` trims each reply before running it: it keeps calls up to the cap, drops exact repeats, and drops every non-`generate` call that follows a `generate` in the same reply (its ids cannot exist yet). The assistant message kept in the history holds only the kept calls, as if the model had stopped there, so Qwen's by-position pairing stays right. One `guard` event `{"trimmed": [...], "reason_counts": {...}}` records what was dropped. The walkthrough renders that event as one step.

**Tech Stack:** Python, pytest, FastAPI walkthrough (src/dllm_planners/api/walkthrough.py).

**Spec:** root cause in the 2026-12-10 trace `runs/s004/agent-sessions/20261210T010003055036Z-eval/new-run-tau/transcript.jsonl` [medido]:
- turn 1: `generate, generate, compare` in one reply; compare got invented ids, 404;
- turn 2: greedy repetition loop to max_new_tokens 1024 (about 30 `budget_status`); 26 calls past the cap of 4 plus 1 malformed block, each logged as an error;
- 2026-12-04 session: same pattern (15 errors).

## Global Constraints

- Research code is import-only (`models/ar.py` `generate_greedy` stays untouched: no stopping criteria there).
- Old recorded sessions keep rendering exactly as today (recorded data only; never rewrite a transcript).
- No AI attribution in commits. ruff format only on changed files.
- Branch `fs/fix-agent-reply-trim`; merge to main after `uv run pytest` and `uv run ruff check .`.

## Review Focus

- A reply with only `generate` calls: nothing trimmed, no guard event.
- A reply with `generate` then `generate`: both kept (quota and gate still apply per call).
- Malformed blocks in a trimmed reply: dropped and counted (they have no position; the degenerate tail is where they come from).
- A transcript with no `trimmed` guard (old sessions) renders unchanged.
- Grader (`evaluation.py`) counts only `tool_result` events: dropped calls must not appear as results.

---

### Task 1: trim replies in the agent loop

**Files:** Modify `src/dllm_planners/agents/loop.py`, `SYSTEM_PROMPT`; Test `tests/unit/agents/test_loop.py`.

**Interfaces:** Produces `trim_calls(calls: list[ToolCall], cap: int) -> tuple[list[ToolCall], list[dict]]` (kept calls; one `{"tool", "reason"}` per dropped call, reason one of `after-generate`, `repeat`, `cap`), and the transcript event `guard` with `trimmed: list[dict]`, `malformed_dropped: int`.

- [ ] Tests first:
  - `test_calls_after_generate_in_the_same_reply_are_dropped`: reply `generate, generate, compare` → two generates run, compare not run, the next model input has 2 tool messages and the assistant message lists 2 calls; a guard event with `trimmed == [{"tool": "compare", "reason": "after-generate"}]`.
  - `test_repeated_calls_run_once`: `budget_status` x3 → one tool message, trimmed reasons `["repeat", "repeat"]`.
  - `test_calls_past_the_per_reply_cap_are_not_run` (rewrite): 3 distinct calls, cap 2 → 2 tool messages, trimmed reason `cap`, no `not run: more than` error anywhere.
  - `test_trimmed_reply_drops_malformed_blocks`: cap hit plus a malformed block → no malformed tool message, `malformed_dropped == 1`.
  - `test_untrimmed_reply_has_no_trim_guard`.
- [ ] Implement `trim_calls` and use it in `run`: build a `ChatReply` copy with the kept calls (and no malformed if anything was trimmed) for `assistant_message`; record the guard before the tool calls.
- [ ] Prompt: add "Call generate on its own; the request ids you need come in its result, so call compare or other tools in your next reply." and "Never repeat a call in the same reply."
- [ ] `uv run pytest tests/unit/agents tests/integration/agents -q` passes; commit `fix(agents): trim replies (calls after generate, repeats, past the cap) instead of logging each as an error`.

### Task 2: show the trim in /how-it-works

**Files:** Modify `src/dllm_planners/api/walkthrough.py` (`_guard_step`); Test the walkthrough unit tests (same file as the existing guard-step tests).

- [ ] Test `test_trim_guard_is_one_step`: a session whose events include `{"kind": "guard", "trimmed": [{"tool":"compare","reason":"after-generate"}, {"tool":"budget_status","reason":"repeat"}, {"tool":"budget_status","reason":"repeat"}], "malformed_dropped": 1}` → one step, label `Recorta la respuesta`, actor `tools`, `ok=True`, text `No corre 4 llamadas: compare (antes de tener los ids), budget_status ×2 (repetida), 1 mal formada.`
- [ ] Implement in `_guard_step`; the 2026-12-10 scenario still yields the same 19 steps.
- [ ] Walkthrough tests pass; commit `feat(api): walkthrough shows a trimmed reply as one step`.

### Task 3 (human-run, not in this session): re-record on s004

The recorded 2026-12-10 trace keeps its errors: it is what happened. A clean trace needs a new session with the fixed loop on s004 (ask the group, approve by terminal, delete weights after), then point `configs/walkthrough.yaml` at it.
