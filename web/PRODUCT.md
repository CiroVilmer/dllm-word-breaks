# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- A team of four NLP researchers (UDESA) studying planners of masked diffusion language models (dLLMs). Daily use: inspect a decode run token by token, compare planners on the same prompt, look for broken words in Spanish.
- Secondary: a possible conference demo, shown to people outside the project to explain how dLLMs reveal tokens.

## Product Purpose

A local trace viewer for the `dllm-planners` harness.

- Stage 1: read existing runs in `runs/` and compare runs of the same prompt across planners.
- Stage 2: a chat that launches one request with several planners on a resident model, then opens the comparator on those traces.

Success: a researcher can see why a planner revealed what it revealed at each forward pass, and how planners differ in quality against cost (NFE).

## Positioning

It shows the decision behind every forward pass of a dLLM (candidates, confidence against the threshold, top-5, why), not only the final text. It also groups pieces revealed together within one word, which bears on hypothesis H-001.

## Operating Context

- Runs locally on the researchers' machines (an RTX 2060 6 GB, or the shared RTX 4090).
- The Next.js app in `web/` talks to a local FastAPI app (`src/dllm_planners/api/`, 127.0.0.1 only) that reads `runs/<run_id>/` (manifest.json, samples/s0/steps.jsonl, samples/s0/result.json).
- Long inspection sessions. A projector for the demo.

## Capabilities and Constraints

- Trace schema `trace/0`: versioned and append-only.
- Models today: Qwen3-0.6B MDLM, Fast-dLLM v2 1.5B.
- Planner = count rule × grouping rule. Never name planners with letters.
- Inference only. GPU runs are launched by humans.
- Every claim shown is measured from traces. The UI must not imply results that were not measured.
- Undecided: the operational definition of "broken word"; the static build for the conference.

## Brand Commitments

- Visual reference pinned by Ciro on 2026-10-21: a dark "AI chat" UI with violet accents (deep aubergine ground, soft violet nebula, frosted panels, hairline borders, pill controls, a glowing orb as the focal object). He asked for sophisticated visuals.
- Interface copy is in Spanish (the team's language); code and identifiers are in English.

## Evidence on Hand

- Real traces, local and gitignored: `runs/20261021-002425-qwen3-0.6b-mdlm-topk-steps128/`, three `qwen3-0.6b-mdlm-topk-steps64` runs, and `20261020-010222-fast-dllm-v2-1.5b-threshold-0.9`.
- No benchmarks or quality results exist yet. Do not fabricate any.

## Product Principles

1. The data leads. Expression never hides a token, a number or a state.
2. Every forward pass is inspectable: the cost (NFE) and the reason behind each decision stay visible.
3. Comparison is first-class: runs line up on the same axis.
4. Honest labels: show what the trace says, mark what is derived, and never guess.

## Accessibility & Inclusion

- Text meets WCAG AA contrast on the dark ground, including on a projector.
- The timeline is fully keyboard-operable.
- `prefers-reduced-motion` reduces the reveal animation to opacity only.
