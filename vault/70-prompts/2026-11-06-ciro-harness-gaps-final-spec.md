---
type: prompt
status: consumed
created: 2026-11-06
updated: 2026-11-06
author: ciro
written_by: claude-code
tags: [prompt, harness, experiment-spec, issue-22, issue-20, batching, gap-analysis]
stage: both
log: "[[2026-11-06-ciro-final-worker-spec]]"
consumed_by: "[[2026-11-07-ciro-harness-gaps]]"
related: ["[[2026-11-02-ciro-harness-wave1]]", "[[2026-11-02-harness-readiness-audit]]"]
---

# 2026-11-06 Relevamiento del harness contra el spec final (issue #22)

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Reemplaza al prompt de la segunda tanda del harness (`2026-11-03-ciro-harness-wave2`, que hoy solo existe en la rama local `cv/docs-harness-log`): el plan cambió con el issue #22. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

Project: dllm-planners. Repo `dllm-planners`, start on branch `main` (`c647795`, in sync with `origin/main` at writing); written 2026-11-06.
Uncommitted at handoff, in the main clone: `specs/comparison_experiment/draft-checkpoints/` (Spanish drafts behind the final spec), `note21.md` (not ours), `vault/.obsidian/graph.json`, and this prompt. Vault: `vault/` in the repo. Talk to me in Spanish.

### Goal

Get `main` up to date with the open harness PRs, then find out, with parallel subagents, everything the harness still lacks to run the final worker spec, research how to build each piece, and propose a plan. Do not build the missing pieces in this session.
Done when: `gh pr list --state open` no longer lists #17, #19, #21 (merged, or deferred by me), and `vault/10-research/investigations/2026-11-XX-harness-gaps-final-spec.md` exists with one row per missing piece (exists / missing / sources / reuse vs build / size / order), and I approved it.

### Start here, before any edit

1. Mark this prompt as used: `status: consumed`, `consumed_by` = your session log.
2. Check drift: `git fetch`, `git log --oneline c647795..origin/main`, `git status`, `git worktree list`, `gh pr list --state open`. If `main` moved, a PR changed, or a worktree holds uncommitted work, stop and tell me.
3. Load with the Skill tool: `research-first` (before the gap note), `superpowers:dispatching-parallel-agents` (the survey), `session-wrapup` (at the end).
4. Read:
   - `specs/comparison_experiment/worker/prompt-final.md` on branch `cv/docs-worker-spec-final` (`git show origin/cv/docs-worker-spec-final:<path>`). It is the target, and issue #22 has the reasons.
   - `git show cv/docs-harness-log:vault/70-prompts/2026-11-03-ciro-harness-wave2.md`: the harness state as of 2026-11-03.
   - `vault/10-research/investigations/2026-11-02-harness-readiness-audit.md`.
   - `ARCHITECTURE.md`, `tests/README.md`.
5. Run `uv run pytest -q` (1662 passed, 1 skipped on 2026-11-06 at `167f768`) and `uv run ruff check .`.

### State

- [VERIFIED] Open PRs, all MERGEABLE, no human review: #17 `cv/feat-scoring-datasets-metrics` → `main`; #19 `cv/feat-results-rows-language` and #21 `cv/feat-ar-generate-quality` → #17's branch. #19 and #21 edit the same lines of `tests/README.md` and `ARCHITECTURE.md`. Checked with `gh pr list`; the overlap is reported by the wave-2 prompt.
- [VERIFIED] No branch has batched dLLM decoding. `use_block_cache=True` and `batch_sample` appear nowhere in `src/` of `main` or the three PRs, and `fast_dllm_v2.py` and `loop.py` are unchanged versus `main`. Checked with `git grep` and `git diff`.
- [VERIFIED] On `main`: bench rate kind `topk` and `speed/cost.py`.
- [VERIFIED] Local branch `cv/docs-harness-log` (worktree `../dllm-planners-harness`) has 2 commits not on `main`: the wave-1 log and the wave-2 prompt. 12 worktrees, all clean.
- [SECONDARY] #21 batches only the AR models (HF `generate`, then replay); its GPU tests were not run. Read by a subagent on 2026-11-06.
- Untested: whether `broken_words@2` uses Hunspell, as spec-final §2.6 says.

### Decisions and dead ends

- Decided: the target is the final spec (#22): Fast-dLLM v2 at one global batch (16 or 8) with sub-block cache; threshold τ = 0.9, top-k k = 1/2/4/8, PARD; four E3b arms; LLaDA control at batch 1; Qwen2.5-7B the only AR; MGSM, FLORES+, IFEval. The full harness comes before the first launch, because the caps count GPU hours only.
- Decided: merge before developing; I review each PR.
- Superseded, do not plan: E2 timing beyond the smoke (WP-F), Nemotron (WP-C), factor / EB-Sampler / DUS, and the Dream, MMLU-ProX and Llama cells (leave their code in place).
- Open: the k of E3b (4 or 2) waits for Juan in #22. SetCommit is out unless k = 2. Plan the arms with k as a parameter.

### Next steps

1. Merge plan: review and merge #17; retarget #19 and #21 to `main`, rebase, review, merge; fast-forward `cv/docs-harness-log`. Ask me before each merge and push.
2. Dispatch read-only `general-purpose` subagents in parallel, one per area, each returning exists (file:line) / missing / how others built it (official repos, papers) / proposal. Areas: (a) batched Fast-dLLM v2 decoder (per-row forwards, reveal forward); (b) arms, word rule for masked positions, shortfall; (c) datasets, scoring and statistics vs the spec (pilot split, 25% LLaDA subsample, 10k pooled contrast, lexicon); (d) AR batch, memory check, smoke timing; (e) output contract (tables 30–43, `COST.md`, runbook).
3. Write the gap note (`research-first`) and a proposed build order. Go over it with me.

### Constraints

- Follow `AGENTS.md`. No GPU jobs. No implementation in this session.
- Ask me before: merges, pushes, changes to `decode()` or shared contracts, new dependencies.
