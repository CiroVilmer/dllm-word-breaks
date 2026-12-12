# specs/

Written specs of the experiments, the design notes of the engineering project, and the launch
material for the GPU runs. Each folder's canonical spec is named below. The rest are inputs,
drafts, reviews or logs.

| Folder | Canonical spec | Other contents |
|---|---|---|
| `comparison_experiment/` | `spec-final/spec.md`, the reviewed spec of the comparison experiment (written against commit `ea75b8c`). Checkpoint 4 has its own `checkpoint-4/preregistration.md`. | `decisions/`, `drafts/`, `inputs/`, `reviews/`, `attempts/`, `spec-claude/` (the one-shot Claude output), `worker/` (the autonomous checkpoint worker and its `run.sh`). The Codex run was never done: `run-codex.sh` is written, not run. |
| `engineering_project/` | None. Dated design notes and a runbook. | Designs for the agent server, chat and agent sessions, simulated users, reply failure flags, and the demo replay. |
| `ft_es_experiment/` | `preregistration.md` | `worker/` (prompt, agent and settings files for the ft-es worker). |
| `nemotron_experiment/` | `preregistration.md` | `worker/` (prompt, agent and settings files for the Nemotron worker). |
| `paper_gaps/` | `preregistration.md` | `run_gpu.sh`, the launcher of the paper-gap GPU runs (human-run). `evidence/` holds the H3 (`h3_tau/`) and H4 (`h4_word_mix/`) evidence folders. |

The checkpointed experiments were run by the autonomous Claude worker in
`comparison_experiment/worker/`. `run.sh` selects the experiment with `WORKER_EXPERIMENT`
(`nemotron` or `ft-es`; the comparison experiment is the default), as `AGENTS.md` describes. The
`worker/` folders in the other two experiment folders hold each experiment's prompt and settings.
