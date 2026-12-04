# Demo run on s004 and conversation replay: design

Status: approaches chosen by Franco on 2026-12-04 (both "A"). Parent spec:
`specs/engineering_project/2026-11-25-dllm-agent-server-design.md`; phase 5 design next to it.

## 1. Intent

The professors asked (Franco, 2026-12-04): load the large models on the lab machine s004
(24 GB GPU), run latency tests and many simulated conversations there with their full traces,
and, since the large models will probably not be loadable on presentation day (2026-12-12),
replay on the web page how each conversation was generated. The goal is to show what we have,
and to make failing answers visible as they replay. Engineering project only: no research code
changes (decoding, runner, models, data, analysis, the trace viewer components).

## 2. Goals, non-goals, anti-goals

Goals
- G1. Both large models: Fast-dLLM v2 7B as the chat server, Qwen2.5-7B-Instruct as the persona
  model (Franco: no 1.5B persona).
- G2. If they do not fit together on 24 GB (hypothesis: about 15 GiB each, from the L4 VM
  research runs, so they do not), they take turns on the GPU each round (approach A).
- G3. About 20 personas, half es and half en, 4-6 turns each.
- G4. A replay page per persona conversation that plays the whole chat turn by turn, each reply
  revealed step by step from its stored trace, with per-turn latency, NFE and failure marks.
- G5. Data recorded on s004 is copied to the laptop and served with no model loaded.

Non-goals
- Paper data. Numbers are exploratory, one machine, one config (phase 5 rule).
- Judging answer quality automatically (no language-ID or broken-word scoring in this round).
  Failure marks cover what the stored records already say.
- Live streaming during decoding (dropped on 2026-11-27).

Anti-goals
- Model load time leaking into the measured per-request latency.
- Losing a turn when a swap fails: every persona message and reply stays on disk.
- Weights left on s004 after the run (Franco: delete both when done).

## 3. Approaches

GPU fit (chosen A):
- A. Swap per round: load Qwen 7B, write every active persona's message, release it; load
  Fast-dLLM 7B on the server, post and wait, release it. No new dependency. Costs a reload per
  model per round (seconds to tens of seconds each, unmeasured). **Chosen.**
- B. 4-bit Qwen next to the dLLM: one new dependency (bitsandbytes) and not the full model.
- C. Qwen on CPU: no code, probably very slow (unmeasured, depends on s004's CPU).

Replay view (chosen A):
- A. New page per conversation, `/personas/[id]/[persona]`: bubbles persona/model, autoplay turn
  by turn with the animated reveal, play/pause/speed, per-turn stats and failure marks.
  **Chosen.**
- B. "Play all" on `/chat/[cid]`: less work, but mixes the interactive chat with the demo.

## 4. Decided parts of the how

Swap (A):
- `HFChatModel.release()`: drop the model and tokenizer, `gc.collect()`,
  `torch.cuda.empty_cache()`; the next `chat()` reloads lazily (it already loads lazily).
- Server: `POST /api/chat/model/load` and `POST /api/chat/model/release`. Both run inside the
  worker thread (the only thread that touches the backend, ADR-0012), wait until the queue is
  idle, and return the seconds they took. `ChatBackend.release()` mirrors `HFChatModel`.
- Orchestrator: option `swap=True` (CLI `--swap-models`). Each round: generate, release the
  persona model, `load` on the server (so the first job does not pay the load), post, wait,
  `release` on the server. Each swap writes a `swap` event with its seconds. Without the flag the
  run behaves as today.
- `load.json` reads only server records, whose times start after the explicit load.

Personas: `configs/personas/demo-20.yaml`, 20 personas (10 es, 10 en), varied topics and styles,
`max_turns` 4-6, fixed `opening` for round 1.

Replay page:
- Server component reads the persona session and the bundles of that persona's replies (existing
  routes), passes them to a client component.
- Reuses `lib/chat/live.ts` (`replayEvents`, `liveReduce`, `liveSegments`): engineering web code.
- Per turn: queue wait (`started_at - submitted_at`), run time, tokens, NFE, batch peers.
- Failure marks from stored data: record `error`, no reply (missing), generated length equal to
  `max_new_tokens` with no stop token (truncated), empty text, persona end reason other than a
  normal end, warnings.
- `/personas/[id]` links each thread to its replay.

s004 runbook (Claude runs it, Franco authorized GPU commands on 2026-12-04): copy the repo as a
git bundle (no credentials on s004), install uv, `uv sync`, download both models, measure peak
memory of each model and of both together, run `serve.py --chat-model fast-dllm-v2-7b` and
`personas.py run --persona-model qwen2.5-7b-instruct-ar --personas configs/personas/demo-20.yaml
[--swap-models]`, rsync `runs/chat` and `runs/persona-sessions` back, delete the weights.

## 5. Left to the builder

Endpoint response shapes, page layout and animation pacing, persona texts, exact failure-mark
thresholds. Fix in passing: `personas.py --device cpu` with `--dtype auto` crashes.
