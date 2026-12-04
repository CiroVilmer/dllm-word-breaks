# Systematic failure flags for recorded persona replies

Franco, 2026-12-04: count and annotate the failures of every recorded reply (the s004 runs, 282
replies in 4 persona sessions) for the demo on 2026-12-12. He chose automatic detectors (option A)
over Claude reading every reply (B) or a human annotation sheet (C); B and C can be added later.

## Intent

Show in the replay, per reply, what went wrong, and give per-session counts, with every flag
labelled as an automatic detector (never a human judgement, never paper data).

## Approaches

- A, chosen: Python detectors, reusing the research metrics by import only (no edits to
  `metrics/`): reproducible, citable, blind to content errors (false facts, incoherence).
- B: Claude reads and labels each reply. Broader, but one model's judgement, slow, not reproducible.
- C: blinded sheet for humans. Strongest claim, depends on someone filling it before 12/12.

## Design

`src/dllm_planners/agents/failures.py` (engineering code), per reply:

| kind | detector | source |
|---|---|---|
| `limit` | `stopped_by == "length"`: the reply hit max_new_tokens | trace result |
| `broken_word` | words with `broken` true in `broken_words@2` (det2, tau 1.5): duplicate, splice, non_word; word and context listed | `metrics.broken_words_v2.score_sample` |
| `wrong_language` | `language_fidelity@1` `response_pass` false (a line of 5+ words not identified as the persona's language) | `metrics.language_fidelity.score_sample` |
| `loop` | the same 6-word sequence 3+ times | own, in failures.py |
| `empty` | no letter in the reply | own |

And per persona message: `persona_echo`, the message repeats 40+ characters of the previous reply
(the persona continues the model's text instead of answering as a user). Persona failures are
counted apart: they are the simulator's, not the dLLM's.

CLI, no GPU: `scripts/personas.py failures <session> [--chat-dir DIR]` writes
`<session>/failures.json` (detector versions, per-reply flags, counts by kind and language).
Needs `.cache` resources: `fetch_dictionaries.py` and `fetch_lid.py` (both sha256-checked).

API: the persona session detail returns `failures` when the file exists. Web: the replay adds each
flag as a mark (with the broken word and its context); the session page shows the counts. Both
say "detector automático, sin revisión humana".

## Left to the builder

Thresholds of `loop` and `persona_echo` are provisional calls, recorded in failures.json.
