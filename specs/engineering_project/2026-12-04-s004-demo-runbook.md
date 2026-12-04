# s004 demo run: runbook

For the design `2026-12-04-s004-demo-replay-design.md`. Lab free from 22:00 ART on 2026-12-04 through
the weekend (Franco). Claude runs these over ssh (Franco authorized GPU commands on 2026-12-04).
Every number recorded here is exploratory, one machine and one config, never paper data.

## 0. Check the box

```
ssh fsandri@labs004.udesa.edu.ar
nvidia-smi; nvidia-smi --query-compute-apps=pid,used_memory --format=csv   # someone else on it?
df -h ~ ~/scratch /tmp; free -g; nproc; curl -sI https://huggingface.co | head -1
```

Pick the work dir on the disk with > 60 GB free (weights about 30 GB, torch about 5 GB): `$W`.

## 1. Code and environment (no credentials on s004)

```
# laptop
git bundle create /tmp/dllm.bundle fs/feat-s004-demo-replay
scp /tmp/dllm.bundle fsandri@labs004.udesa.edu.ar:$W/
# s004
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone -b fs/feat-s004-demo-replay $W/dllm.bundle $W/dllm-planners && cd $W/dllm-planners
echo "HF_HOME=$W/hf" > .env
uv sync
uv run python scripts/check_env.py
```

## 2. Weights (both deleted at the end, Franco)

```
uv run python scripts/download_models.py fast-dllm-v2-7b qwen2.5-7b-instruct-ar
```

## 3. Memory: each 7B alone, then together

In `tmux`. Server: `uv run python scripts/serve.py --chat-model fast-dllm-v2-7b --chat-max-batch 20`;
then `POST /api/chat/model/load` and read `nvidia-smi`. Persona model alone: load `HFChatModel`
and read `nvidia-smi`. Both loaded: if it fits with room for the batch, run without
`--swap-models`; else with it.

## 4. Smoke: 4 personas, 2 rounds

```
uv run python scripts/personas.py run --persona-model qwen2.5-7b-instruct-ar \
  --personas configs/personas/starter.yaml --max-rounds 2 [--swap-models]
```

Check: replies arrive, the traces co-reveal at tau 0.9 (count steps with more than one chosen
token), swap seconds, no load inside any record.

## 5. Full run: demo-20

```
uv run python scripts/personas.py run --persona-model qwen2.5-7b-instruct-ar \
  --personas configs/personas/demo-20.yaml --max-rounds 6 --max-wall-s 14400 [--swap-models]
```

Optionally a second run with another planner (for example `--tau 0.7`) to show a contrast.

## 6. Agent session (Franco chose option A, 2026-12-04)

The agent loop has no swap: Qwen 7B as agent next to Fast-dLLM v2 7B probably does not fit
[hypothesis]. For the agent sessions only, the server runs `fast-dllm-v2-1.5b` (about 3 GB more
to download, deleted at the end too) and the agent is `qwen2.5-7b-instruct-ar`:

```
uv run python scripts/download_models.py fast-dllm-v2-1.5b
uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b
uv run python scripts/agent.py eval --model qwen2.5-7b-instruct-ar --approve-via web
```

## 7. Bring back, then delete the weights

```
# laptop
rsync -a fsandri@labs004.udesa.edu.ar:$W/dllm-planners/runs/{chat,persona-sessions,agent-sessions} runs/s004/
# s004
rm -rf $W/hf
```

Serve on the laptop: `uv run python scripts/serve.py --chat-dir runs/s004/chat
--persona-sessions-dir runs/s004/persona-sessions --agent-sessions-dir runs/s004/agent-sessions`.

## 8. Write up

`vault/30-experiments/2026-12-0X-s004-demo-run.md`: peak memory, swap seconds, load.json, what
failed, n. Labelled exploratory.

## What happened on 2026-12-04 (run done; notes for a rerun)

Results: `vault/30-experiments/2026-12-04-s004-demo-run.md`.

- `$W = /scratch/fsandri/dllm`: the NFS home is over quota, so also `export UV_CACHE_DIR=$W/uv-cache`.
- s004 downloads from Hugging Face at about 240 KB/s. Download on the laptop instead
  (`HF_HOME=~/hf-s004-staging uv run python scripts/download_models.py ...`) and
  `rsync -a ~/hf-s004-staging/hub/ s004:$W/hf/hub/` (about 1 h for 32 GB over the VPN).
- Both 7B do not fit together: always `--swap-models`.
- Use `--server-max-new-tokens 512` for the demo (at 256 about half the replies hit the limit).
- Agent eval ran with `--yes` (logged as yes-flag) rather than approving on the web on Franco's behalf.
