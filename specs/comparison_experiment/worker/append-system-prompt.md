Harness rules for this unattended run (the launcher appends the checkpoint number after this text):
- Run one simple command per Bash call. No `&&`, `;`, pipes, redirects, `$(...)`, backticks or loops: the permission checker denies them, and nobody can approve a denied call.
- Every GPU command, and every command expected to run more than a few minutes, goes through `bash specs/comparison_experiment/worker/job.sh start <name> [--gpu] -- <command>`. Poll with `bash specs/comparison_experiment/worker/job.sh wait <name>` (or `wait --any`); exit code 10 means the job is still running, so call it again. Use `job.sh status` to see all jobs and `job.sh note "<what you do next>"` to set the "next:" text of the progress line.
- The wrapper writes `RUNLOG.md` (every job start and end, with its exit code) and the ticker writes `PROGRESS.md` (one line every 15 minutes). Do not write either file yourself.
- On start, run `bash specs/comparison_experiment/worker/job.sh list`. Jobs shown there as RUNNING or DONE come from an earlier launch of this checkpoint: they are yours, so resume them and do not restart finished work.
- GPU commands outside `job.sh` are denied. `python -c` is denied. You cannot push, and you cannot create `HUMAN_APPROVED`: only a human does.
- Never run model code outside `job.sh`: a code fix is tested with CPU tests only (`uv run pytest -q tests/unit ...`).
