# Issue #14: Write a decision-oriented experiment spec with an orchestrator agent

# Written by Claude Opus 5.5, not yet human verified

## Goal

Write one experiment spec, with an orchestrator agent, where every experiment can decide whether something is or is not the case. This is what Juan asked for in the meeting on 2026-10-27, written down from his summary after the meeting.

What Juan asked for:

1. One-shot everything discussed into a spec: Spanish vs English, models, datasets for each model, planners for each model.
2. An orchestrator launches a subagent (with claude -p or the codex equivalent, check the docs for how to set the proper agent config with the claude -p non-interactive command) with all the context, plus the new papers in a folder, and asks it for the spec of the result tables and plots you expect to see. Examples: the quality against wall-clock speed curve from #12, or FLOPs.
3. Every experiment you design with the orchestrator must be able to decide a question one way or the other.
4. Next week, more interesting questions. Two examples: an agent that improves another agent's planner for a specific task, and extracting every claim made for these models to check which ones carry over between English and Spanish.

## Context

The rest is suggestions from Claude. Labels follow ADR-0007.

### Risks of the orchestrator setup

- **The same agent designs and validates.** The prompt set `datasets/es-handwritten-v1.jsonl` was drafted by Claude Code (its `author` field says so), and the broken-word metric was validated with LLM labels. `results/h001-smoke/annotation_human_check.csv` has 0 of 50 labels filled. [measured: read on 2026-10-27] The H-001 preregistration asks for precision of at least 0.80 on human annotation before looking at the pilot. The spec should mark which steps a human does.
- **Tables and plots without a question.** Each one should state the question, the result that means yes, the result that means no, and what changes in the plan. The H-001 preregistration already works this way.
- **Numbers from the papers folder.** Ask the subagent for the table or section behind every number, and have a human check a sample.

### Datasets: one is not enough

All of these have Spanish and English configs on Hugging Face. [measured: datasets-server API, 2026-10-27]

| Dataset | Task | How it was translated | Fit for the broken-word metric |
|---|---|---|---|
| MGSM (`juletxara/mgsm`) | math word problems, 250 test items | manually translated from GSM8K [sourced: Shi et al. 2022, abstract] | good: chain-of-thought gives long Spanish text plus a checkable numeric answer, and GSM8K is the most common benchmark in the planner papers listed in #13 |
| Belebele (`facebook/belebele`) | reading comprehension, multiple choice | fully parallel, passages from FLORES-200 [sourced: abstract] | medium: answers are short, so the prompt has to ask for an explanation |
| PAWS-X | paraphrase identification | human translated [sourced: abstract] | weak: label output |
| XNLI, XQuAD, Global-MMLU | inference, extractive QA, knowledge | not checked | weak: short answers |
| Our 50 prompts | open-ended long-form text | Spanish only today | good for H-001, but the English twin would have to be translated |

### Machine translation, for example with Haiku

Translating with an LLM such as Haiku is the plan. The literature does not rule it out. Effects reported when machine translation replaces human translation, worth keeping in mind when reading results:

- Machine-translated test data for 4 tasks into 198 languages worked as a stand-in for high-resource languages but overestimated low-resource ones. [sourced: arXiv 2406.14267, abstract]
- Using machine instead of human translations gave larger differences in model rankings and a substantial drop in estimated performance for all models. [sourced: MultiLoKo, arXiv 2504.10356, abstract]
- Translation introduces artifacts that can distort the meaning or clarity of questions. [sourced: Global MMLU, arXiv 2412.03304, abstract]

A possible ablation, to see how much translation changes the results: translate the 250 English MGSM items with Haiku and compare them against MGSM's human Spanish on the same items, with the same model, planner and seed. Compare accuracy and broken-word rate between the two Spanish versions. [hypothesis: design proposal]

### Next week's questions

- **An agent improving another agent's planner.** It needs a held-out split the improving agent never sees and a fixed evaluation budget; otherwise it can find rules that exploit the evaluation prompts. [hypothesis]
- **Claims that carry over.** Each claim from an English-only paper becomes a paired test: MGSM English against MGSM Spanish, same model, planner and seed. "Carries over" needs an equivalence test with a margin fixed in advance; a non-significant difference does not show the effect is the same. [hypothesis: design proposal]

## Research before doing

- [ ] Research note planned at `vault/10-research/investigations/` covering which papers go in the folder and which datasets the spec uses.

## Acceptance criteria

- [ ] The spec covers languages (Spanish, English), models, datasets for each model and planners for each model.
- [ ] At least two datasets with different task types for each language.
- [ ] Every table and plot states its question, the result that means yes, the result that means no, and what changes in the plan.
- [ ] The spec lists the steps a human does: freezing datasets, labeling the metric check sheet, checking a sample of the subagent's numbers.

## Notes

- Related: #12 (fair speed comparison), #13 (datasets in the planner literature).
- Sources: [MGSM (2210.03057)](https://arxiv.org/abs/2210.03057), [Belebele (2308.16884)](https://arxiv.org/abs/2308.16884), [PAWS-X (1908.11828)](https://arxiv.org/abs/1908.11828), [Can MT offer an alternative to human translations? (2406.14267)](https://arxiv.org/abs/2406.14267), [MultiLoKo (2504.10356)](https://arxiv.org/abs/2504.10356), [Global MMLU (2412.03304)](https://arxiv.org/abs/2412.03304).


## Comments
--
cc @CiroVilmer @FrancoSandri @balta2205 @Lolodoor
--
author:	juanwisz
association:	collaborator
edited:	true
status:	none
--
# Written by Claude Opus 5.5, not yet human verified

## Files to deliver

1. **The prompt and the agent config** for the subagent that one-shots the spec, committed to the repo.
2. **The subagent's trace** (`.jsonl`). The orchestrator's trace is not needed if it ran in a personal chat. Give the `.jsonl` a quick pass for API keys and personal data before committing it, just in case. For a subagent that gets one prompt and works alone the chance is low.
3. **The spec file.** Every experiment states the question it decides.
4. **The preregistration**, whatever is needed so you don't fool yourselves: for each question, the result that means yes, the result that means no, and the decision rule, fixed before running.
5. **The plots that must appear and the tables that must be produced**, as empty shells (titles, axes, columns) before any run.
6. **Numbers that are always fairly comparable.** Every comparison holds hardware, batch size, seed, prompt template and step budget constant.

Also worth adding:

- **Measure per word, not per token.** Spanish uses more tokens per word, so with the same token cap Spanish gets less text. On MGSM that cuts the reasoning short and lowers accuracy for a reason unrelated to the planner. Measure length, cost and speed per word or per character. [hypothesis]
- **One results format.** One CSV with fixed columns that every run writes. Tables and plots are generated from it by a script.
- **Sample size.** For each experiment, the smallest effect it can detect with the items available (MGSM has 250). If that is larger than the effect that matters, the experiment cannot decide anything.
- **Frozen versions.** Exact model and dataset revisions, the saved Haiku translations, the git commit each run started from, and the list of papers in the folder with arXiv ID and version.
- **Deviation log.** What changed after the preregistration, and why.
- **Cost and order.** GPU hours per experiment, which one runs first, and which experiments each result makes unnecessary. AGENTS.md asks for approval before GPU jobs.
- **Human checks.** Who checked which of the numbers the subagent took from the papers.

## Reproducible entrypoint

Run the one-shot as a single command that takes the agent config, and leave it committed and ready to run, so anyone can rerun it:

```bash
claude -p \
  --agents spec/agent.json --agent spec-writer \
  --model claude-opus-5-5 --effort xhigh \
  --output-format json \
  "$(cat spec/prompt.md)" < /dev/null > spec/run.json
```

- `spec/agent.json` holds the agent definition, for example `{"spec-writer": {"description": "...", "prompt": "<system prompt>"}}`.
- Pin the full model name, not an alias like `opus`, because aliases move to newer models.
- `run.json` includes the `session_id`. The trace is saved as `<session_id>.jsonl` under `~/.claude/projects/`, in the folder named after the working directory; `ls ~/.claude/projects/*/<session_id>.jsonl` finds it. [measured: tested with Claude Code 2.1.309 on 2026-10-28]
- In `-p` mode nobody is there to approve a permission prompt, so give the agent the tools it needs, for example with `--allowedTools`.

## Extra run with an OpenAI model

If you can, add a run of the same prompt with `gpt-5.6-sol` at `xhigh` effort; you can probably use it for free for one task. `gpt-6.1-sol` or `gpt-6-astra` also work if you have access. If you can't run it, leave the command ready in the repo (for example `spec/run-codex.sh`, with the prompt file) and Juan will run it.

```bash
codex exec -m gpt-5.6-sol -c model_reasoning_effort=xhigh --json \
  "$(cat spec/prompt.md)" < /dev/null > spec/run-codex.jsonl
```

- `--json` writes the trace to stdout as JSONL. Codex also saves it under `~/.codex/sessions/YYYY/MM/DD/`.
- Codex does not read `spec/agent.json`, so put the agent's system prompt inside the prompt file. Otherwise the two runs get different instructions.
- [sourced: `codex exec --help`, codex-cli 0.153.4; not run]


--
author:	juanwisz
association:	collaborator
edited:	false
status:	none
--
# Written by Claude Opus 5.5, not yet human verified

## A failed run is a valid result

A successful run of the one-shot is not necessarily expected, with Claude or with the Codex models. If a run fails, first rule out our side:

- **Harness:** the failure is not a bug in our entrypoint, agent config or repo setup.
- **Context:** the agent got everything it needed: the prompt, the papers folder and the repo.
- **Tools:** it had the tools and permissions the task needs.
- **Fairness:** every model got the same context and the same tools.

If all of that holds and the model still fails, the failure is the model's. That is a finding, not something to work around: it gives us a chance to address a real problem. In that case stop, don't keep editing the prompt until it passes, and we think about it together. Keep the trace of the failed run like any other; it is a deliverable too.

--
