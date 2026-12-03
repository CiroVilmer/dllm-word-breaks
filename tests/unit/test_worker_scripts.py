"""Tests of the comparison-worker launcher, job wrapper and ticker (bash; no GPU, no real claude).

Each test copies the worker folder into a temp repo and runs the scripts with bash.
`uv`, `nvidia-smi` and `claude` are stubs on PATH. They skip cleanly when bash is missing.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="bash is not on PATH")

REPO = Path(__file__).resolve().parents[2]
WORKER_SRC = REPO / "specs" / "comparison_experiment" / "worker"
W = "specs/comparison_experiment/worker"
JOB = f"{W}/job.sh"
RUN = f"{W}/run.sh"
NEMO_SRC = REPO / "specs" / "nemotron_experiment" / "worker"
NEMO_PREREG = REPO / "specs" / "nemotron_experiment" / "preregistration.md"
NW = "specs/nemotron_experiment/worker"
# the experiment 2 specs: a human fills their HUMAN-FILL line before the first launch (EXP_FILLED)
NEMO_SPECS = ("nemo-a-mgsm", "nemo-a-flores", "nemo-b-mgsm11", "nemo-b-mgsm11-l2r")
NEMO = {"WORKER_EXPERIMENT": "nemotron"}
BENCH = "uv run python scripts/bench.py"
NEMO_DATASETS = ("mgsm-cot-0shot-v1-main.jsonl", "mgsm11-cot-0shot-v1-main.jsonl")

# `uv run python scripts/<x>.py <exit-code> <sleep-s>` and `uv run pytest -m gpu`: sleep, then exit.
UV_STUB = """#!/usr/bin/env bash
if [ "$2" = python ]; then code="${4:-0}"; slp="${5:-0}"; else code=0; slp=0; fi
sleep "$slp"
echo "stub uv: $*"
exit "$code"
"""
NVIDIA_STUB = "#!/usr/bin/env bash\necho 'NVIDIA L4, 580.00, 23034 MiB'\n"
CLAUDE_STUB = """#!/usr/bin/env bash
if [ "$1" = "--version" ]; then echo "9.9.9 (stub)"; exit 0; fi
for a in "$@"; do printf '%s\\n' "$a"; done > "$STUB_ARGV_FILE"
echo "BASH_MAX_TIMEOUT_MS=$BASH_MAX_TIMEOUT_MS" >> "$STUB_ARGV_FILE"
echo "BASH_DEFAULT_TIMEOUT_MS=$BASH_DEFAULT_TIMEOUT_MS" >> "$STUB_ARGV_FILE"
echo '{"type":"result"}'
exit "${STUB_CLAUDE_EXIT:-0}"
"""


def _write_exec(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())  # LF endings, whatever the platform
    path.chmod(0o755)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    shutil.copytree(WORKER_SRC, r / W)
    for sh in (r / W).glob("*.sh"):
        sh.write_bytes(sh.read_bytes().replace(b"\r\n", b"\n"))
    # experiment 2 (Nemotron): its worker folder and preregistration; the scripts stay in W
    shutil.copytree(NEMO_SRC, r / NW)
    shutil.copy(NEMO_PREREG, r / "specs" / "nemotron_experiment" / "preregistration.md")
    (r / "configs" / "experiments").mkdir(parents=True)
    for name in NEMO_SPECS:
        spec = f"configs/experiments/{name}.yaml"
        shutil.copy(REPO / spec, r / spec)
    bin_dir = tmp_path / "bin"
    _write_exec(bin_dir / "uv", UV_STUB)
    _write_exec(bin_dir / "nvidia-smi", NVIDIA_STUB)
    _write_exec(bin_dir / "claude", CLAUDE_STUB)
    return r


def _env(repo: Path, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("CLAUDECODE", None)
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("WORKER_EXPERIMENT", None)
    env.pop("HF_HUB_OFFLINE", None)  # ft-es jobs set it themselves (experiments.sh EXP_JOB_ENV)
    env["PATH"] = str(repo.parent / "bin") + os.pathsep + env["PATH"]
    env["JOB_POLL_SECONDS"] = "1"
    env["HOME"] = str(repo.parent / "home")
    env["STUB_ARGV_FILE"] = (repo.parent / "argv.txt").as_posix()
    env.update(extra)
    return env


def _bash(repo: Path, script: str, *args: str, **extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [BASH, script, *args],
        cwd=repo,
        env=_env(repo, **extra),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _set_checkpoint(repo: Path, n: int = 0) -> Path:
    (repo / ".worker_state").mkdir(exist_ok=True)
    (repo / ".worker_state" / "checkpoint").write_text(f"{n}\n")
    ck = repo / "results" / "comparison-final" / f"checkpoint-{n}"
    ck.mkdir(parents=True, exist_ok=True)
    return ck


def _start(repo: Path, name: str, code: int = 0, sleep: float = 0, *flags: str, **extra: str):
    return _bash(
        repo,
        JOB,
        "start",
        name,
        *flags,
        "--",
        "uv",
        "run",
        "python",
        "scripts/bench.py",
        str(code),
        str(sleep),
        **extra,
    )


def _runlog(ck: Path) -> list[str]:
    p = ck / "RUNLOG.md"
    return p.read_text().splitlines() if p.exists() else []


# --- job.sh ----------


def test_job_name_validation(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    for bad in ("Bad Name", "-x", "a" * 65, "../x", "a/b"):
        r = _start(repo, bad)
        assert r.returncode != 0, bad
    assert _runlog(ck) == []
    assert not (ck / "jobs").exists()
    ok = _start(repo, "smoke.b16-es")
    assert ok.returncode == 0, ok.stderr
    assert (ck / "jobs" / "smoke.b16-es" / "cmd").exists()
    assert _bash(repo, JOB, "wait", "smoke.b16-es", "--max", "20").returncode == 0


def test_job_command_allowlist(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    ok = _bash(
        repo,
        JOB,
        "start",
        "good",
        "--gpu",
        "--",
        "uv",
        "run",
        "python",
        "scripts/bench.py",
        "run",
        "x.yaml",
    )
    assert ok.returncode == 0, ok.stderr
    _bash(repo, JOB, "wait", "good", "--max", "20")
    n_lines = len(_runlog(ck))
    jobs_before = sorted(p.name for p in (ck / "jobs").iterdir())
    refused = [
        ["uv", "run", "python", "-c", "1"],
        ["rm", "-rf", "x"],
        ["uv run python scripts/bench.py run x.yaml; rm x"],
        ["uv run python scripts/bench.py run x.yaml && rm x"],
        ["uv run python scripts/bench.py run x.yaml || rm x"],
        ["uv run python scripts/bench.py run x.yaml | tee out"],
        ["uv run python scripts/bench.py run $(whoami)"],
        ["uv run python scripts/bench.py run `whoami`"],
        ["uv run python scripts/bench.py run x.yaml > out"],
        ["uv run python scripts/bench.py run < in"],
        ["uv run python scripts/bench.py run x.yaml &"],
        ["uv run python scripts/bench.py run\nrm x"],
        ["uv run python scripts/benchmark.py x"],
        ["uv", "run", "python", "scripts/run.py", "x"],
        ["uv", "run", "pytest", "tests/unit"],
        # the only env prefix is the v2-7B parity test: no other variable, model, test file or order
        ["env", "DLLM_PARITY_MODEL=fast-dllm-v2-1.5b", "uv", "run", "pytest", "-m", "gpu"],
        ["env", "HF_HOME=/x", "uv", "run", "pytest", "-m", "gpu", "tests/gpu/test_parity_gpu.py"],
        ["env DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run pytest -m gpu tests/gpu/test_x_gpu.py"],
        ["env DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run pytest -m gpu tests/gpu/test_parity_gpuXpy"],
        ["env DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run python scripts/bench.py run x.yaml"],
        ["env", "FOO=1", "uv", "run", "python", "scripts/bench.py", "plan", "x.yaml"],
        ["git", "push"],
        ["curl", "http://x"],
        # GPU tests: only the named files, optionally -rA (pytest deletes an existing --basetemp)
        ["uv run pytest -m gpu"],
        ["uv run pytest -m gpu tests/gpu/test_batch_v2_gpu.py --basetemp=runs"],
        ["uv run pytest -m gpu --basetemp=results tests/gpu/test_batch_v2_gpu.py"],
        ["uv run pytest -m gpu tests/gpu/test_batch_v2_gpu.py -rA --junitxml=results/x.xml"],
        ["uv run pytest -m gpu tests/gpu/test_other_gpu.py -rA"],
        [
            "env DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run pytest -m gpu "
            "tests/gpu/test_parity_gpu.py -rA --basetemp=runs"
        ],
    ]
    for i, cmd in enumerate(refused):
        r = _bash(repo, JOB, "start", f"bad{i}", "--", *cmd)
        assert r.returncode != 0, cmd
    assert len(_runlog(ck)) == n_lines
    assert sorted(p.name for p in (ck / "jobs").iterdir()) == jobs_before
    # the other allowed prefixes
    assert (
        _bash(
            repo,
            JOB,
            "start",
            "gpu-tests",
            "--gpu",
            "--",
            "uv run pytest -m gpu tests/gpu/test_batch_v2_gpu.py -rA",
        ).returncode
        == 0
    )
    assert (ck / "jobs" / "gpu-tests" / "gpu").exists()
    _bash(repo, JOB, "wait", "gpu-tests", "--max", "20")
    # the one allowed env prefix: the v2-7B GPU parity test, with its own flags after it
    parity = _bash(
        repo,
        JOB,
        "start",
        "parity",
        "--gpu",
        "--",
        "env DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run pytest -m gpu "
        "tests/gpu/test_parity_gpu.py -rA",
    )
    assert parity.returncode == 0, parity.stderr
    assert _bash(repo, JOB, "wait", "parity", "--max", "20").returncode == 0
    log = (ck / "jobs" / "parity" / "log").read_text()
    assert "stub uv: run pytest -m gpu tests/gpu/test_parity_gpu.py -rA" in log, log


def test_job_gpu_commands_need_the_gpu_flag(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    needs_gpu = [
        "uv run python scripts/speed_dllm.py --model m",
        "uv run python scripts/speed_ar.py --model m",
        "uv run python scripts/check_env.py --forward m",
        "uv run python scripts/download_models.py m",
        "uv run python scripts/bench.py run x.yaml",
        "uv run python scripts/bench.py   run x.yaml",
        "uv run pytest -m gpu tests/gpu/test_batch_v2_gpu.py -rA",
        "env DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run pytest -m gpu tests/gpu/test_parity_gpu.py",
    ]
    for i, cmd in enumerate(needs_gpu):
        r = _bash(repo, JOB, "start", f"g{i}", "--", cmd)
        assert r.returncode != 0 and "--gpu" in r.stderr, (cmd, r.stderr)
    assert _runlog(ck) == []
    # CPU commands start without the flag
    for i, sub in enumerate(("plan", "score", "report", "status")):
        r = _bash(repo, JOB, "start", f"c{i}", "--", f"uv run python scripts/bench.py {sub} x.yaml")
        assert r.returncode == 0, r.stderr
    assert (
        _bash(
            repo, JOB, "start", "wa", "--", "uv run python scripts/word_rule_agreement.py"
        ).returncode
        == 0
    )
    for n in ("c0", "c1", "c2", "c3", "wa"):
        _bash(repo, JOB, "wait", n, "--max", "20")


def test_job_gpu_jobs_run_one_at_a_time(repo: Path) -> None:
    ck = _set_checkpoint(repo)

    def gpu(name: str, *tail: str) -> subprocess.CompletedProcess[str]:
        return _bash(
            repo,
            JOB,
            "start",
            name,
            "--gpu",
            "--",
            "uv",
            "run",
            "python",
            "scripts/speed_dllm.py",
            *tail,
        )

    assert gpu("first", "0", "4").returncode == 0
    second = gpu("second", "0", "0")
    assert second.returncode != 0 and "one GPU job at a time" in second.stderr, second.stderr
    assert "first" in second.stderr
    assert not (ck / "jobs" / "second").exists()
    # a CPU job is not blocked
    assert _start(repo, "cpu", 0, 0).returncode == 0
    assert _bash(repo, JOB, "wait", "first", "--max", "30").returncode == 0
    assert _bash(repo, JOB, "wait", "cpu", "--max", "30").returncode == 0
    # after it ended the next GPU job starts
    assert gpu("second", "0", "0").returncode == 0
    assert _bash(repo, JOB, "wait", "second", "--max", "30").returncode == 0
    # a LOST gpu job (dead pid, no exit file) does not block
    ghost = ck / "jobs" / "ghost"
    ghost.mkdir(parents=True)
    (ghost / "cmd").write_text("uv run python scripts/speed_dllm.py 0 0\n")
    (ghost / "gpu").write_text("")
    (ghost / "start_epoch").write_text(f"{int(time.time()) - 100}\n")
    (ghost / "pid").write_text("999999\n")
    assert " LOST " in _bash(repo, JOB, "status", "ghost").stdout
    third = gpu("third", "0", "0")
    assert third.returncode == 0, third.stderr
    assert _bash(repo, JOB, "wait", "third", "--max", "30").returncode == 0


def test_job_start_wait_exit_codes(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    assert _start(repo, "ok", 0).returncode == 0
    assert _start(repo, "boom", 3).returncode == 0
    assert _bash(repo, JOB, "wait", "ok", "--max", "20").returncode == 0
    assert _bash(repo, JOB, "wait", "boom", "--max", "20").returncode == 1
    assert (ck / "jobs" / "ok" / "exit").read_text().strip() == "0"
    assert (ck / "jobs" / "boom" / "exit").read_text().strip() == "3"
    assert not (ck / "jobs" / "ok" / "exit.tmp").exists()
    lines = _runlog(ck)
    iso = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"
    for name, code in (("ok", 0), ("boom", 3)):
        starts = [
            x
            for x in lines
            if re.fullmatch(rf"- {iso} START {name} :: uv run python scripts/bench.py {code} 0", x)
        ]
        ends = [
            x for x in lines if re.fullmatch(rf"- {iso} END {name} exit={code} elapsed=\d+s", x)
        ]
        assert len(starts) == 1 and len(ends) == 1, lines
    assert len(lines) == 4
    status = _bash(repo, JOB, "status").stdout.splitlines()
    assert sorted(status) == ["boom FAILED 0s 3", "ok DONE 0s 0"] or all(
        " DONE " in s or " FAILED " in s for s in status
    )
    # a finished name is refused, then accepted with --rerun (old run archived)
    assert _start(repo, "ok", 0).returncode != 0
    assert _start(repo, "ok", 0, 0, "--rerun").returncode == 0
    assert _bash(repo, JOB, "wait", "ok", "--max", "20").returncode == 0
    assert len(list((ck / "jobs" / "_old").iterdir())) == 1


def test_job_duplicate_running_name_refused(repo: Path) -> None:
    _set_checkpoint(repo)
    assert _start(repo, "slow", 0, 3).returncode == 0
    again = _start(repo, "slow", 0, 0, "--rerun")
    assert again.returncode != 0 and "already running" in again.stderr
    assert _bash(repo, JOB, "wait", "slow", "--max", "30").returncode == 0


def test_job_wait_timeout_returns_10(repo: Path) -> None:
    _set_checkpoint(repo)
    assert _start(repo, "slow", 0, 3).returncode == 0
    r = _bash(repo, JOB, "wait", "slow", "--max", "1")
    assert r.returncode == 10, r.stderr
    assert "RUNNING" in r.stdout
    assert _bash(repo, JOB, "wait", "slow", "--max", "30").returncode == 0
    any_r = _bash(repo, JOB, "wait", "--any", "--max", "5")
    assert any_r.returncode == 0 and "no running jobs" in any_r.stdout


def test_job_wait_any_returns_first_finished(repo: Path) -> None:
    _set_checkpoint(repo)
    assert _start(repo, "fast", 3, 4).returncode == 0
    assert _start(repo, "slow", 0, 25).returncode == 0
    r = _bash(repo, JOB, "wait", "--any", "--max", "30")
    assert r.returncode == 1 and r.stdout.startswith("fast FAILED"), r.stdout
    assert _bash(repo, JOB, "wait", "slow", "--max", "60").returncode == 0


def test_job_status_lost(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    d = ck / "jobs" / "ghost"
    d.mkdir(parents=True)
    (d / "cmd").write_text("uv run python scripts/bench.py 0 0\n")
    (d / "start_epoch").write_text(f"{int(time.time()) - 100}\n")
    (d / "pid").write_text("999999\n")
    r = _bash(repo, JOB, "status", "ghost")
    assert r.returncode == 0 and re.fullmatch(r"ghost LOST \d+s -\n?", r.stdout), r.stdout
    assert _bash(repo, JOB, "wait", "ghost", "--max", "2").returncode == 1


@pytest.mark.parametrize("no_setsid", [True, False])
def test_job_detaches_both_launch_paths(repo: Path, no_setsid: bool) -> None:
    if not no_setsid and shutil.which("setsid") is None:
        pytest.skip("setsid is not available here (Git Bash): the nohup path is the one tested")
    ck = _set_checkpoint(repo)
    extra = {"WORKER_NO_SETSID": "1"} if no_setsid else {}
    assert _start(repo, "d", 0, 0, **extra).returncode == 0
    assert _bash(repo, JOB, "wait", "d", "--max", "20").returncode == 0
    assert (ck / "jobs" / "d" / "launcher").read_text().strip() == (
        "nohup" if no_setsid else "setsid"
    )


def test_job_term_trap_writes_exit_143(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    assert _start(repo, "victim", 0, 30).returncode == 0
    pid = (ck / "jobs" / "victim" / "pid").read_text().strip()
    subprocess.run([BASH, "-c", f"kill -TERM {pid}"], check=True, timeout=10)
    r = _bash(repo, JOB, "wait", "victim", "--max", "20")
    assert r.returncode == 1, r.stdout
    assert (ck / "jobs" / "victim" / "exit").read_text().strip() == "143"
    assert any(re.search(r" END victim exit=143 elapsed=\d+s$", x) for x in _runlog(ck))


@pytest.mark.parametrize("no_setsid", [False, True])
def test_job_stop_ends_a_running_gpu_job_and_releases_the_reservation(
    repo: Path, no_setsid: bool
) -> None:
    ck = _set_nemo_checkpoint(repo, 1)
    extra = {"WORKER_NO_SETSID": "1"} if no_setsid else {}
    r = _bash(
        repo,
        JOB,
        "start",
        "victim",
        "--gpu",
        "--",
        "uv run python scripts/bench.py 0 40",
        **NEMO,
        **extra,
    )
    assert r.returncode == 0, r.stderr
    t0 = time.time()
    r = _bash(repo, JOB, "stop", "victim", **NEMO, **extra)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "stopped victim: victim FAILED" in r.stdout and " 143" in r.stdout, r.stdout
    assert time.time() - t0 < 30
    job = ck / "jobs" / "victim"
    assert (job / "exit").read_text().strip() == "143" and (job / "end").exists()
    log = _runlog(ck)
    stop_at = next(i for i, x in enumerate(log) if " STOP victim :: requested by job.sh stop" in x)
    assert re.search(r" END victim exit=143 elapsed=\d+s$", log[-1]) and stop_at < len(log) - 1
    assert _bash(repo, JOB, "status", "victim", **NEMO).stdout.startswith("victim FAILED")
    # the process group is gone and the reservation is free: another GPU job starts at once
    t0 = time.time()
    r = _bash(
        repo,
        JOB,
        "start",
        "after",
        "--gpu",
        "--",
        "uv run python scripts/bench.py 0 0",
        WORKER_GPU_LOCK_WAIT="2",
        **NEMO,
    )
    assert r.returncode == 0, r.stderr
    assert time.time() - t0 < 15
    assert _bash(repo, JOB, "wait", "after", "--max", "30", **NEMO).returncode == 0
    # stopping a job that is not running (or does not exist) is harmless
    r = _bash(repo, JOB, "stop", "after", **NEMO)
    assert r.returncode == 0 and "not running" in r.stdout, r.stdout
    assert _bash(repo, JOB, "stop", "nope", **NEMO).returncode != 0
    assert _bash(repo, JOB, "stop", **NEMO).returncode != 0
    assert _bash(repo, JOB, "stop", "BAD NAME", **NEMO).returncode != 0


def test_job_needs_launcher_checkpoint_file(repo: Path) -> None:
    r = _start(repo, "x")
    assert r.returncode != 0 and "checkpoint" in r.stderr


def test_job_note_and_list(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    assert _bash(repo, JOB, "note", "run the B=8 cell next").returncode == 0
    assert (ck / "note").read_text().strip() == "run the B=8 cell next"
    assert _start(repo, "a", 0).returncode == 0
    _bash(repo, JOB, "wait", "a", "--max", "20")
    out = _bash(repo, JOB, "list").stdout
    assert out.startswith("a DONE") and out.strip().endswith(
        ":: uv run python scripts/bench.py 0 0"
    )


# --- ticker.sh ----------


def test_ticker_writes_progress_lines(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    proc = subprocess.Popen(
        [BASH, "-c", f"bash {W}/ticker.sh & wait"],
        cwd=repo,
        env=_env(repo, TICK_SECONDS="1"),
        stdout=subprocess.DEVNULL,
    )
    try:
        assert _start(repo, "finisher", 0, 0).returncode == 0
        _bash(repo, JOB, "note", "going to score")
        time.sleep(3.6)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    lines = (ck / "PROGRESS.md").read_text().splitlines()
    assert len(lines) >= 2, lines
    assert all(re.fullmatch(r"\d\d:\d\d done: .* / next: .*", x) for x in lines), lines
    reported = [x for x in lines if "finisher" in x.split(" / next:")[0]]
    assert len(reported) == 1, lines
    assert all(x.endswith("next: going to score") for x in lines)
    assert any(x.split(" / next:")[0].endswith("done: -") for x in lines)


# --- run.sh ----------


def _ready(repo: Path) -> None:
    """Datasets, dictionaries and the env that run.sh checks."""
    (repo / "datasets" / "gated").mkdir(parents=True)
    (repo / "datasets" / "gated" / "flores-plus-devtest-v1.jsonl").write_text("{}\n")
    (repo / ".cache" / "hunspell" / "abc").mkdir(parents=True)
    (repo / ".cache" / "hunspell" / "abc" / "es.dic").write_text("0\n")


def _launch(repo: Path, **extra: str) -> subprocess.CompletedProcess[str]:
    env = {
        "ANTHROPIC_API_KEY": "sk-test",
        "WORKER_CLAUDE_BIN": (repo.parent / "bin" / "claude").as_posix(),
        "WORKER_MIN_DISK_GB": "0",
    }
    env.update(extra)
    return _bash(repo, RUN, **env)


def _approve(ck: Path, delta: float = 60) -> Path:
    """Create HUMAN_APPROVED with an mtime `delta` seconds from now (a human, after the launch)."""
    f = ck / "HUMAN_APPROVED"
    f.write_text("")
    t = time.time() + delta
    os.utime(f, (t, t))
    return f


def _argv(repo: Path) -> list[str]:
    return (repo.parent / "argv.txt").read_text().splitlines()


def test_launcher_picks_first_checkpoint_without_done(repo: Path) -> None:
    _ready(repo)
    (repo / "prompt-marker").write_text("")
    r = _launch(repo)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (repo / ".worker_state" / "checkpoint").read_text().strip() == "0"
    argv = _argv(repo)
    for flag in ("-p", "--setting-sources", "--strict-mcp-config", "--session-id", "--verbose"):
        assert flag in argv, flag
    pairs = {
        "--permission-mode": "dontAsk",
        "--setting-sources": "project",
        "--model": "claude-opus-5-5",
        "--effort": "xhigh",
        "--agent": "experiment-worker",
        "--output-format": "stream-json",
        "--settings": f"{W}/settings.json",
        "--agents": f"{W}/agent.json",
    }
    for flag, value in pairs.items():
        assert argv[argv.index(flag) + 1] == value, (flag, argv)
    assert (
        "--dangerously-skip-permissions" not in argv
        and "--bare" not in argv
        and "--fallback-model" not in argv
    )
    sid = argv[argv.index("--session-id") + 1]
    assert re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", sid)
    assert argv[argv.index("--append-system-prompt") + 1].startswith("Harness rules")
    joined = "\n".join(argv)
    assert (
        "This launch runs checkpoint 0; output folder results/comparison-final/checkpoint-0/"
        in joined
    )
    assert "job.sh start" in joined
    prompt = (repo / W / "prompt-final.md").read_text().replace("\r", "")
    assert prompt.strip()[:40] in "\n".join(argv)
    assert "BASH_MAX_TIMEOUT_MS=1200000" in argv
    # without the default, a Bash call is cut at 120 s, before `job.sh wait` (840 s) returns
    assert "BASH_DEFAULT_TIMEOUT_MS=1200000" in argv
    ck = repo / "results" / "comparison-final" / "checkpoint-0"
    env_txt = (ck / "launch-env.txt").read_text()
    for key in (
        "date_utc:",
        "commit:",
        "dirty:",
        "claude_version: 9.9.9",
        "model: claude-opus-5-5",
        "effort: xhigh",
    ):
        assert key in env_txt, env_txt
    assert re.search(r"settings_sha256: [0-9a-f]{64}", env_txt) and "gpu: NVIDIA L4" in env_txt
    assert re.search(r" LAUNCH END exit=0$", (ck / "RUNLOG.md").read_text().splitlines()[-1])
    sessions = list((repo / "runs" / "worker").glob("*-ckpt-0/session.jsonl"))
    assert len(sessions) == 1
    assert not (repo / ".worker_state" / "lock").exists()

    # checkpoint 0 done and approved: the next launch targets checkpoint 1
    (ck / "DONE").write_text("")
    _approve(ck)
    assert _launch(repo).returncode == 0
    assert (repo / ".worker_state" / "checkpoint").read_text().strip() == "1"
    assert "checkpoint 1; output folder results/comparison-final/checkpoint-1/" in "\n".join(
        _argv(repo)
    )


def _finished_checkpoint(repo: Path, launch_end_ago: int = 3600) -> Path:
    """Checkpoint 0 with DONE and a RUNLOG whose last LAUNCH END is `launch_end_ago` seconds old."""
    ck = repo / "results" / "comparison-final" / "checkpoint-0"
    ck.mkdir(parents=True)
    (ck / "DONE").write_text("")
    end = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - launch_end_ago))
    (ck / "RUNLOG.md").write_text(
        f"- 2020-01-01T00:00:00Z LAUNCH END exit=1\n- {end} LAUNCH END exit=0\n"
    )
    return ck


def test_launcher_gate_refuses_an_approval_older_than_the_launch_end(repo: Path) -> None:
    # A worker could write a file named HUMAN_APPROVED through an allowed output flag (--json,
    # --out-csv) during its launch. Only a file newer than the launch end and every job end counts.
    _ready(repo)
    ck = _finished_checkpoint(repo, launch_end_ago=3600)
    _approve(ck, delta=-7200)  # written 2 h ago, before the launch ended
    r = _launch(repo)
    assert r.returncode != 0 and "not newer" in r.stdout and "HUMAN_APPROVED" in r.stdout, r.stdout
    assert not (repo.parent / "argv.txt").exists()
    assert not (repo / ".worker_state" / "checkpoint").exists()
    # the same file, touched after the launch ended, is accepted
    _approve(ck, delta=-60)
    assert _launch(repo).returncode == 0
    assert (repo / ".worker_state" / "checkpoint").read_text().strip() == "1"


def test_launcher_gate_needs_a_launch_end_line(repo: Path) -> None:
    _ready(repo)
    ck = repo / "results" / "comparison-final" / "checkpoint-0"
    ck.mkdir(parents=True)
    (ck / "DONE").write_text("")
    (ck / "RUNLOG.md").write_text(
        "- 2026-11-09T10:00:00Z START x :: uv run python scripts/bench.py plan a\n"
    )
    _approve(ck)
    r = _launch(repo)
    assert r.returncode != 0 and "LAUNCH END" in r.stdout, r.stdout
    assert not (repo.parent / "argv.txt").exists()


def test_launcher_gate_refuses_approval_older_than_a_job_end_or_with_a_running_job(
    repo: Path,
) -> None:
    _ready(repo)
    ck = _finished_checkpoint(repo, launch_end_ago=3600)
    job = ck / "jobs" / "late"
    job.mkdir(parents=True)
    (job / "cmd").write_text("uv run python scripts/batch_agreement.py\n")
    (job / "start_epoch").write_text(f"{int(time.time()) - 600}\n")
    (job / "end_epoch").write_text(f"{int(time.time()) - 30}\n")  # ended after the launch end
    (job / "exit").write_text("0\n")
    _approve(ck, delta=-60)  # newer than the launch end, older than the job's end
    r = _launch(repo)
    assert r.returncode != 0 and "not newer" in r.stdout, r.stdout
    _approve(ck, delta=60)
    assert _launch(repo).returncode == 0
    # a job of the previous checkpoint still running refuses the next one
    (repo / "results" / "comparison-final" / "checkpoint-1" / "DONE").write_text("")
    ck1 = repo / "results" / "comparison-final" / "checkpoint-1"
    end = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 3600))
    (ck1 / "RUNLOG.md").write_text(f"- {end} LAUNCH END exit=0\n")
    run = ck1 / "jobs" / "still"
    run.mkdir(parents=True)
    (run / "cmd").write_text("uv run python scripts/batch_agreement.py\n")
    (run / "start_epoch").write_text(f"{int(time.time())}\n")
    # MSYS and Windows pids differ, so ask bash for a pid it can signal
    try:
        bpid = subprocess.run(
            [BASH, "-c", "sleep 30 > /dev/null 2>&1 < /dev/null & echo $!"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        (run / "pid").write_text(bpid + "\n")
        _approve(ck1, delta=60)
        r = _launch(repo)
        assert r.returncode != 0 and "still running" in r.stdout, r.stdout
    finally:
        subprocess.run([BASH, "-c", f"kill {bpid}"], timeout=10)


def test_launcher_disk_default_is_40_gb(repo: Path) -> None:
    _ready(repo)

    def df_stub(free_gb: int) -> None:
        _write_exec(
            repo.parent / "bin" / "df",
            "#!/usr/bin/env bash\n"
            "echo 'Filesystem 1024-blocks Used Available Capacity Mounted on'\n"
            f"echo 'fs 999999999 1 {free_gb * 1048576} 1% /'\n",
        )

    df_stub(30)
    r = _launch(repo, WORKER_MIN_DISK_GB="")  # empty = unset: the default applies
    assert r.returncode != 0 and "at least 40 GB" in r.stdout and "30 GB" in r.stdout, r.stdout
    assert not (repo.parent / "argv.txt").exists()
    df_stub(45)
    assert _launch(repo, WORKER_MIN_DISK_GB="").returncode == 0
    df_stub(45)
    r = _launch(repo, WORKER_MIN_DISK_GB="50")  # the env var overrides it
    assert r.returncode != 0 and "at least 50 GB" in r.stdout, r.stdout


def test_launcher_propagates_claude_exit_code(repo: Path) -> None:
    _ready(repo)
    r = _launch(repo, STUB_CLAUDE_EXIT="7")
    assert r.returncode == 7
    runlog = (repo / "results/comparison-final/checkpoint-0/RUNLOG.md").read_text()
    assert "LAUNCH END exit=7" in runlog


def test_launcher_gate_requires_human_approved(repo: Path) -> None:
    _ready(repo)
    ck0 = repo / "results" / "comparison-final" / "checkpoint-0"
    ck0.mkdir(parents=True)
    (ck0 / "DONE").write_text("")
    r = _launch(repo)
    assert r.returncode == 0
    assert len(r.stdout.strip().splitlines()) == 1 and "HUMAN_APPROVED" in r.stdout
    assert not (repo.parent / "argv.txt").exists()  # the stub claude never ran
    assert not (repo / ".worker_state" / "checkpoint").exists()


def test_launcher_all_done_exits_zero(repo: Path) -> None:
    _ready(repo)
    for i in range(5):
        d = repo / "results" / "comparison-final" / f"checkpoint-{i}"
        d.mkdir(parents=True)
        (d / "DONE").write_text("")
    r = _launch(repo)
    assert r.returncode == 0 and "DONE" in r.stdout
    assert not (repo.parent / "argv.txt").exists()


def test_launcher_requires_api_key(repo: Path) -> None:
    _ready(repo)
    r = _launch(repo, ANTHROPIC_API_KEY="")
    assert r.returncode != 0 and "ANTHROPIC_API_KEY" in r.stdout
    assert not (repo.parent / "argv.txt").exists()


def test_launcher_refuses_inside_claude_code(repo: Path) -> None:
    _ready(repo)
    r = _launch(repo, CLAUDECODE="1")
    assert r.returncode != 0 and not (repo.parent / "argv.txt").exists()


def test_launcher_aborts_without_flores(repo: Path) -> None:
    _ready(repo)
    (repo / "datasets" / "gated" / "flores-plus-devtest-v1.jsonl").unlink()
    r = _launch(repo)
    assert r.returncode != 0 and "flores" in r.stdout.lower()
    assert not (repo.parent / "argv.txt").exists()


def test_launcher_aborts_without_dictionaries(repo: Path) -> None:
    _ready(repo)
    shutil.rmtree(repo / ".cache")
    r = _launch(repo)
    assert r.returncode != 0 and "hunspell" in r.stdout.lower()
    assert not (repo.parent / "argv.txt").exists()


def test_launcher_refuses_second_worker(repo: Path) -> None:
    _ready(repo)
    (repo / ".worker_state").mkdir()
    # MSYS and Windows pids differ, so ask bash for a pid it can signal
    pid = subprocess.run(
        [BASH, "-c", "sleep 30 > /dev/null 2>&1 < /dev/null & echo $!"],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    try:
        (repo / ".worker_state" / "lock").write_text(pid + "\n")
        r = _launch(repo)
    finally:
        subprocess.run([BASH, "-c", f"kill {pid}"], timeout=10)
    assert r.returncode != 0 and "Another worker" in r.stdout


# --- settings.json ----------


def _bash_rule_matches(rule: str, command: str) -> bool:
    body = rule[len("Bash(") : -1]
    if body.endswith(" *"):
        prefix = body[:-2]
        if "*" not in prefix:
            return command == prefix or command.startswith(prefix + " ")
        pattern = "^" + ".*".join(re.escape(p) for p in prefix.split("*")) + "( .*)?$"
        return re.match(pattern, command) is not None
    if "*" in body:
        pattern = "^" + ".*".join(re.escape(p) for p in body.split("*")) + "$"
        return re.match(pattern, command) is not None
    return command == body


def test_settings_json_policy() -> None:
    cfg = json.loads((WORKER_SRC / "settings.json").read_text())
    # The real policy is the worker file plus the repo's .claude/settings.json (loaded by
    # `--setting-sources project`); deny rules beat allow rules, so allow is the union.
    project = json.loads((REPO / ".claude" / "settings.json").read_text())
    allow = cfg["permissions"]["allow"] + project["permissions"]["allow"]
    deny = cfg["permissions"]["deny"] + project["permissions"].get("deny", [])
    assert "Bash(git push *)" in deny and "Bash(git push)" in deny
    assert not any("python -c" in a for a in allow)
    assert "Bash" not in allow and "Bash(*)" not in allow
    assert "Bash(bash specs/comparison_experiment/worker/job.sh *)" in allow
    bash_allow = [a for a in allow if a.startswith("Bash(")]
    # GPU and long commands are never allowed directly, only through job.sh
    for cmd in (
        "uv run python scripts/bench.py run x.yaml",
        "uv run python scripts/speed_ar.py --model m",
        "uv run python scripts/speed_dllm.py --model m",
        "uv run python scripts/check_env.py --forward m",
        "uv run python scripts/download_models.py m",
        "uv run python -c 1",
        "git push origin main",
    ):
        assert not any(_bash_rule_matches(a, cmd) for a in bash_allow), cmd
    assert any(
        _bash_rule_matches(a, "uv run python scripts/bench.py report x.yaml") for a in bash_allow
    )
    assert any(
        _bash_rule_matches(a, "uv run python scripts/build_benchmarks.py build x")
        for a in bash_allow
    )
    bash_deny = [d for d in deny if d.startswith("Bash(")]

    def permitted(cmd: str) -> bool:
        allowed = any(_bash_rule_matches(r, cmd) for r in bash_allow)
        return allowed and not any(_bash_rule_matches(r, cmd) for r in bash_deny)

    # only CPU pytest forms run; every way to drop the `-m 'not gpu'` default is refused
    for ok in (
        "uv run pytest -q",
        "uv run pytest -q tests/unit",
        "uv run pytest tests/unit",
        "uv run pytest -q tests/unit/test_x.py",
        "uv run pytest tests/unit/test_x.py -k foo",
        "uv run pytest -q tests/unit/test_x.py::test_a",
        "uv run pytest -q tests/oracle/test_batch_loop_vs_official.py",
        "uv run pytest tests/oracle/test_batch_loop_vs_official.py",
        "uv run pytest -q tests/oracle/test_batch_loop_vs_official.py -k foo",
        "uv run pytest -q tests/integration/test_batch_trace_identity.py",
        "uv run pytest tests/integration/test_batch_trace_identity.py::test_a",
        "uv run pytest -q tests/integration/test_arms_check_c.py",
        "uv run pytest tests/integration/test_arms_check_c.py -k foo",
    ):
        assert permitted(ok), ok
    # The project file allows `uv run pytest *`, so these are permitted too. They are safe because
    # pyproject's addopts (`-m 'not gpu'`) deselects every GPU test and each way to change that
    # (-m, -o, -p, -c, --rootdir, `..`, any path with "gpu") is denied below.
    assert "-m 'not gpu'" in (REPO / "pyproject.toml").read_text()
    for cpu_by_addopts in (
        "uv run pytest",
        "uv run pytest -q tests/oracle",
        "uv run pytest -q tests/integration",
        "uv run pytest -q tests/oracle/test_other.py",
        "uv run pytest -q tests/integration/test_loop_full.py",
        "uv run pytest tests/integration/test_arms_check_c_other.py -x",
    ):
        assert permitted(cpu_by_addopts), cpu_by_addopts
    for bad in (
        "uv run pytest -m gpu",
        "uv run pytest tests/gpu",
        "uv run pytest -q tests/gpu",
        "uv run pytest -q tests/unit/../gpu/test_batch_v2_gpu.py",
        "uv run pytest -q tests/unit/test_x.py -m gpu",
        "uv run pytest -q tests/integration/test_arms_check_c.py -m gpu",
        "uv run pytest -q tests/integration/test_arms_check_c.py -mgpu",
        "uv run pytest -q tests/oracle/test_batch_loop_vs_official.py/../x.py",
        "uv run pytest -q tests/oracle/test_batch_loop_vs_official.py -o addopts=",
        'uv run pytest -q tests/unit/.. "-mnot x"',
        "uv run pytest -q tests/unit/.. -mgpu",
        "uv run pytest -q tests/unit/../gpu",
        "uv run pytest -q tests/unit/test_x.py -pno:cacheprovider",
        "uv run pytest -q tests/unit/test_x.py -cother.ini",
        "uv run pytest -q tests/unit/test_x.py -oaddopts=",
        "uv run pytest -q tests/unit/..",
        "uv run pytest -q tests/unit -o addopts=",
        "uv run pytest -q tests/unit --override-ini addopts=",
        "uv run pytest -q tests/unit --override-ini=addopts=",
        "uv run pytest -q tests/unit -m ''",
        "uv run pytest -q tests/unit -m gpu",
        "uv run pytest -q tests/unit -p no:randomly",
        "uv run pytest -q tests/unit -c other.ini",
        "uv run pytest -q tests/unit --rootdir /x",
        "uv run pytest -o addopts= tests/gpu",
    ):
        assert not permitted(bad), bad
    assert not any(_bash_rule_matches(a, "sed -n 1w /x p") for a in bash_allow)
    assert not any(_bash_rule_matches(a, "git branch -D x") for a in bash_allow)
    assert any(_bash_rule_matches(a, "git branch --show-current") for a in bash_allow)
    assert any(_bash_rule_matches(a, "git branch --list x*") for a in bash_allow)
    assert any(
        _bash_rule_matches(d, "git push --force origin x") for d in deny if d.startswith("Bash(")
    )
    for must in (
        "Bash(git remote *)",
        "Bash(git config *)",
        "Bash(git reset --hard *)",
        "Bash(git rebase *)",
        "Bash(git merge *)",
        "Bash(rm -rf *)",
        "Bash(sudo *)",
        "Bash(gcloud *)",
        "Bash(curl *)",
        "Bash(wget *)",
        "Read(.env*)",
    ):
        assert must in deny, must
    # `uv sync` (allowed by the project file) cannot upgrade; `ruff format` cannot rewrite files;
    # allowed git commands cannot write a file through --output (a HUMAN_APPROVED forgery route)
    for ok in ("uv sync --locked", "uv run ruff check .", "git diff HEAD~1", "git log -n 3"):
        assert permitted(ok), ok
    for bad in (
        "uv sync --upgrade",
        "uv sync --upgrade-package x",
        "uv sync --locked -U",
        "uv sync -P torch",
        "uv run ruff format .",
        "uv run ruff format --check",
        "git diff --output=results/comparison-final/checkpoint-0/HUMAN_APPROVED",
        "git log --output=x",
        "git show HEAD --output=x",
        "git diff --output x",
    ):
        assert not permitted(bad), bad
    # a wildcard rule needs the space before `*` (`git diff*` would also match `git diff-index`)
    assert all(a.endswith((" *)", "/*)", ".py*)")) or "*" not in a for a in bash_allow)


def test_agent_json_defines_experiment_worker() -> None:
    cfg = json.loads((WORKER_SRC / "agent.json").read_text())
    assert set(cfg) == {"experiment-worker"}
    assert cfg["experiment-worker"]["prompt"] and cfg["experiment-worker"]["description"]


def test_launcher_reads_only_api_key_from_dotenv(repo: Path) -> None:
    _ready(repo)
    (repo / ".env").write_bytes(b'HF_TOKEN=hf_x\nANTHROPIC_API_KEY="sk-from-env"\n')
    r = _launch(repo, ANTHROPIC_API_KEY="")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (repo.parent / "argv.txt").exists()


def _resolve_path_rule(pattern: str, settings_dir: Path, cwd: Path) -> str:
    """Anchor a Read/Edit/Write rule pattern as the permissions docs say (read 2026-11-09).

    `//p` is absolute, `~/p` is under home, `/p` is relative to the dir of a `--settings <file>`,
    `p` and `./p` are relative to the current directory (the launcher cds to the repo root).
    """
    if pattern.startswith("//"):
        return pattern[1:]
    if pattern.startswith("~/"):
        return "~/" + pattern[2:]
    if pattern.startswith("/"):
        return (settings_dir / pattern[1:]).as_posix()
    return (cwd / pattern.removeprefix("./")).as_posix()


def test_settings_path_rules_resolve_to_the_repo_root() -> None:
    cfg = json.loads((WORKER_SRC / "settings.json").read_text())
    deny = cfg["permissions"]["deny"]
    settings_dir = WORKER_SRC
    root = REPO
    expected = {
        "results/comparison-final/*/HUMAN_APPROVED": root / "results",
        "results/comparison-final/*/RUNLOG.md": root / "results",
        "results/comparison-final/*/PROGRESS.md": root / "results",
        "results/comparison-final/*/jobs/**": root / "results",
        ".worker_state/**": root / ".worker_state",
        "specs/comparison_experiment/spec-final/**": root / "specs" / "comparison_experiment",
        "specs/comparison_experiment/worker/**": root / "specs" / "comparison_experiment",
    }
    path_rules = [d for d in deny if d.startswith(("Edit(", "Write("))]
    for tool in ("Edit", "Write"):
        for tail, under in expected.items():
            rules = [d for d in path_rules if d.startswith(tool + "(") and d.endswith(tail + ")")]
            assert len(rules) == 1, (tool, tail)
            inner = rules[0][len(tool) + 1 : -1]
            assert not inner.startswith("/") or inner.startswith("//"), inner
            resolved = Path(_resolve_path_rule(inner, settings_dir, root))
            assert resolved.is_relative_to(under), (inner, resolved)
            assert resolved == root / tail, (inner, resolved)
            if "worker" not in tail:
                # the bug this guards: `/results/...` would land under specs/.../worker/results/...
                assert not resolved.is_relative_to(settings_dir), (inner, resolved)
    # and the old, wrongly anchored form really would have landed under the settings dir
    wrong = Path(
        _resolve_path_rule("/results/comparison-final/*/HUMAN_APPROVED", settings_dir, root)
    )
    assert wrong.is_relative_to(settings_dir)


def test_job_lost_after_reboot_boot_id_mismatch(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    boot1, boot2 = repo.parent / "boot1", repo.parent / "boot2"
    boot1.write_text("aaaa\n")
    boot2.write_text("bbbb\n")
    assert _start(repo, "keep", 0, 30, WORKER_BOOT_ID_FILE=boot1.as_posix()).returncode == 0
    assert (ck / "jobs" / "keep" / "boot_id").read_text() == "aaaa\n"
    same = _bash(repo, JOB, "status", "keep", WORKER_BOOT_ID_FILE=boot1.as_posix())
    assert " RUNNING " in same.stdout, same.stdout
    other = _bash(repo, JOB, "status", "keep", WORKER_BOOT_ID_FILE=boot2.as_posix())
    assert " LOST " in other.stdout, other.stdout
    assert (
        _bash(
            repo, JOB, "wait", "keep", "--max", "2", WORKER_BOOT_ID_FILE=boot2.as_posix()
        ).returncode
        == 1
    )
    pid = (ck / "jobs" / "keep" / "pid").read_text().strip()
    subprocess.run([BASH, "-c", f"kill -TERM {pid}"], check=True, timeout=10)
    _bash(repo, JOB, "wait", "keep", "--max", "20", WORKER_BOOT_ID_FILE=boot1.as_posix())


def test_ticker_exits_when_its_parent_is_gone(repo: Path) -> None:
    _set_checkpoint(repo)
    script = f"bash {W}/ticker.sh > /dev/null 2>&1 < /dev/null & echo $!; sleep 1"
    r = subprocess.run(
        [BASH, "-c", script],
        cwd=repo,
        env=_env(repo, TICK_SECONDS="600"),
        capture_output=True,
        text=True,
        timeout=30,
    )
    pid = r.stdout.strip().splitlines()[-1]
    for _ in range(20):
        gone = subprocess.run([BASH, "-c", f"kill -0 {pid}"], capture_output=True).returncode != 0
        if gone:
            break
        time.sleep(1)
    if not gone:
        subprocess.run([BASH, "-c", f"kill {pid}"], timeout=10)
    assert gone, "the ticker outlived its parent"


def test_launcher_finds_uv_in_local_bin_and_records_it(repo: Path) -> None:
    _ready(repo)
    home_bin = repo.parent / "home" / ".local" / "bin"
    home_bin.mkdir(parents=True)
    shutil.move(str(repo.parent / "bin" / "uv"), str(home_bin / "uv"))
    r = _launch(repo)
    assert r.returncode == 0, r.stdout + r.stderr
    env_txt = (
        repo / "results" / "comparison-final" / "checkpoint-0" / "launch-env.txt"
    ).read_text()
    assert re.search(r"^uv: .*\.local/bin/uv$", env_txt, re.M), env_txt


# --- experiment roots (experiments.sh): experiment 2, Nemotron ----------


def _set_nemo_checkpoint(repo: Path, n: int = 1) -> Path:
    (repo / ".worker_state" / "nemotron").mkdir(parents=True, exist_ok=True)
    (repo / ".worker_state" / "nemotron" / "checkpoint").write_text(f"{n}\n")
    ck = repo / "results" / "nemotron" / f"checkpoint-{n}"
    ck.mkdir(parents=True, exist_ok=True)
    return ck


def _fill(path: Path) -> None:
    """What a human does before the first launch: replace every placeholder."""
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("HUMAN-FILL", "filled").replace("TO-CONFIRM", "confirmed"), encoding="utf-8"
    )


def _ready_nemo(repo: Path) -> None:
    _ready(repo)
    _fill(repo / NW / "prompt.md")
    _fill(repo / "specs" / "nemotron_experiment" / "preregistration.md")
    for name in NEMO_SPECS:
        _fill(repo / "configs" / "experiments" / f"{name}.yaml")
    smoke = repo / "results" / "nemotron" / "smoke"
    smoke.mkdir(parents=True)
    (smoke / "HUMAN_APPROVED").write_text("")
    # what the checkpoints need on disk (experiments.sh exp_required_files): checkpoint 1 the exact
    # MGSM and FLORES+ main files, checkpoint 2 the MGSM11 main file and checkpoint 1's MGSM rows
    (repo / "datasets" / "gated" / "flores-plus-devtest-v1-main.jsonl").write_text("{}\n")
    for name in NEMO_DATASETS:
        (repo / "datasets" / name).write_text("{}\n")
    (repo / "results" / "nemo-a-mgsm").mkdir(parents=True)
    (repo / "results" / "nemo-a-mgsm" / "items.csv").write_text("run_id,item_id\n")


def _live_pid() -> str:
    """A pid bash can signal (MSYS and Windows pids differ)."""
    return subprocess.run(
        [BASH, "-c", "sleep 30 > /dev/null 2>&1 < /dev/null & echo $!"],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()


def test_unknown_experiment_is_refused(repo: Path) -> None:
    _set_checkpoint(repo)
    r = _start(repo, "x", WORKER_EXPERIMENT="other")
    assert r.returncode != 0 and "WORKER_EXPERIMENT" in r.stderr, r.stderr
    assert _runlog(repo / "results" / "comparison-final" / "checkpoint-0") == []
    _ready(repo)
    r = _launch(repo, WORKER_EXPERIMENT="../x")
    assert r.returncode != 0 and not (repo.parent / "argv.txt").exists()


def test_nemotron_job_writes_under_its_own_root(repo: Path) -> None:
    ck = _set_nemo_checkpoint(repo, 1)
    r = _start(repo, "a", 0, 0, **NEMO)
    assert r.returncode == 0, r.stderr
    assert _bash(repo, JOB, "wait", "a", "--max", "20", **NEMO).returncode == 0
    assert (ck / "jobs" / "a" / "cmd").exists()
    log = _runlog(ck)
    assert any(" START a :: " in x for x in log) and any(" END a " in x for x in log), log
    assert not (repo / "results" / "comparison-final").exists()
    assert _bash(repo, JOB, "note", "next: B", **NEMO).returncode == 0
    assert (ck / "note").read_text().strip() == "next: B"
    # experiment 1 (no WORKER_EXPERIMENT) has no checkpoint file and does not see these jobs
    r1 = _start(repo, "b")
    assert r1.returncode != 0 and "checkpoint" in r1.stderr
    assert _bash(repo, JOB, "status", **NEMO).stdout.startswith("a DONE")


def test_nemotron_job_checkpoint_list_is_1_and_2(repo: Path) -> None:
    for n in (0, 3, 4):
        _set_nemo_checkpoint(repo, n)
        r = _start(repo, f"x{n}", **NEMO)
        assert r.returncode != 0 and "checkpoint" in r.stderr, (n, r.stderr)
    for n in (1, 2):
        ck = _set_nemo_checkpoint(repo, n)
        assert _start(repo, f"ok{n}", **NEMO).returncode == 0
        _bash(repo, JOB, "wait", f"ok{n}", "--max", "20", **NEMO)
        assert (ck / "jobs" / f"ok{n}").is_dir()
    # experiment 1's checkpoint file is untouched by all this
    assert not (repo / ".worker_state" / "checkpoint").exists()


def test_nemotron_job_command_allowlist(repo: Path) -> None:
    ck = _set_nemo_checkpoint(repo, 1)
    gpu_ok = [
        "uv run python scripts/bench.py run configs/experiments/nemo-a-mgsm.yaml",
        f"{BENCH} run configs/experiments/nemo-a-mgsm.yaml --only-cell abc123def456 --no-report",
        "uv run python scripts/check_env.py --forward nemotron-labs-diffusion-3b",
        "uv run python scripts/download_models.py nemotron-labs-diffusion-3b",
        "uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py -rA",
    ]
    for i, cmd in enumerate(gpu_ok):
        assert _bash(repo, JOB, "start", f"cpu{i}", "--", cmd, **NEMO).returncode != 0, cmd
        r = _bash(repo, JOB, "start", f"g{i}", "--gpu", "--", cmd, **NEMO)
        assert r.returncode == 0, (cmd, r.stderr)
        assert (ck / "jobs" / f"g{i}" / "gpu").exists()
        # the stub uv reads its exit code from these arguments, so only the end matters here
        assert _bash(repo, JOB, "wait", f"g{i}", "--max", "20", **NEMO).returncode in (0, 1)
    for i, cmd in enumerate(
        (
            "uv run python scripts/bench.py plan configs/experiments/nemo-a-mgsm.yaml",
            "uv run python scripts/batch_agreement.py --reference a --other b",
            # the CPU reporting commands of the prompt (long ones go through job.sh, without --gpu)
            f"{BENCH} score configs/experiments/nemo-a-mgsm.yaml --metric broken_words@2",
            f"{BENCH} rows configs/experiments/nemo-a-mgsm.yaml --complete-only",
            "uv run python scripts/nemotron_report.py --no-figures --out-dir o --items i.csv",
            "uv run python scripts/table37.py scores --items i.csv --out-dir o",
            "uv run python scripts/token_cost.py --out-dir o --n-resamples 10000 --seed 0",
        )
    ):
        r = _bash(repo, JOB, "start", f"c{i}", "--", cmd, **NEMO)
        assert r.returncode == 0, (cmd, r.stderr)
        assert not (ck / "jobs" / f"c{i}" / "gpu").exists(), cmd  # no GPU reservation for these
        _bash(repo, JOB, "wait", f"c{i}", "--max", "20", **NEMO)
    n_lines = len(_runlog(ck))
    refused = [
        # experiment 1's Fast-dLLM v2 tools, GPU tests and its env-prefixed parity test
        "uv run python scripts/speed_dllm.py --model m",
        "uv run python scripts/speed_ar.py --model m",
        "uv run python scripts/word_rule_agreement.py",
        "uv run pytest -m gpu tests/gpu/test_batch_v2_gpu.py -rA",
        "env DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run pytest -m gpu tests/gpu/test_parity_gpu.py",
        "env FOO=1 uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py",
        "uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py --basetemp=runs",
        "uv run python scripts/bench.py run x.yaml; rm x",
        "uv run python -c 1",
    ]
    for i, cmd in enumerate(refused):
        r = _bash(repo, JOB, "start", f"bad{i}", "--gpu", "--", cmd, **NEMO)
        assert r.returncode != 0, cmd
    assert len(_runlog(ck)) == n_lines
    # and experiment 1 does not accept the Nemotron GPU test or the Nemotron reporting scripts
    _set_checkpoint(repo)
    for script in ("nemotron_report", "table37", "token_cost"):
        r = _bash(repo, JOB, "start", f"x-{script}", "--", f"uv run python scripts/{script}.py")
        assert r.returncode != 0 and "not allowed" in r.stderr, script
    r = _bash(
        repo,
        JOB,
        "start",
        "n",
        "--gpu",
        "--",
        "uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py",
    )
    assert r.returncode != 0 and "not allowed" in r.stderr


def _running_gpu_job(ck: Path, name: str) -> str:
    """A RUNNING GPU job record whose pid is a live bash sleep; returns that pid."""
    d = ck / "jobs" / name
    d.mkdir(parents=True)
    (d / "cmd").write_text("uv run python scripts/bench.py run x.yaml\n")
    (d / "gpu").write_text("")
    (d / "start_epoch").write_text(f"{int(time.time())}\n")
    pid = _live_pid()
    (d / "pid").write_text(pid + "\n")
    return pid


def test_gpu_check_is_global_across_experiment_roots(repo: Path) -> None:
    # One GPU per VM: a running GPU job of any root blocks a GPU start in every root.
    ck1 = _set_checkpoint(repo, 0)
    ckn = _set_nemo_checkpoint(repo, 1)
    gpu = ["--gpu", "--", "uv run python scripts/bench.py run x.yaml"]
    pid = _running_gpu_job(ck1, "exp1-gpu")
    try:
        # experiment 1's running GPU job blocks experiment 1 and the Nemotron root
        r = _bash(repo, JOB, "start", "other", *gpu)
        assert r.returncode != 0 and "exp1-gpu" in r.stderr, r.stderr
        r = _bash(repo, JOB, "start", "nemo-gpu", *gpu, **NEMO)
        assert r.returncode != 0 and "one GPU job at a time" in r.stderr, r.stderr
        assert "exp1-gpu" in r.stderr and not (ckn / "jobs" / "nemo-gpu").exists()
        # a CPU job is not blocked
        assert _start(repo, "nemo-cpu", 0, 0, **NEMO).returncode == 0
        _bash(repo, JOB, "wait", "nemo-cpu", "--max", "20", **NEMO)
    finally:
        subprocess.run([BASH, "-c", f"kill {pid}"], timeout=10)
    # once it ended (LOST: dead pid, no exit file) the Nemotron GPU job starts
    r = _bash(repo, JOB, "start", "nemo-gpu", *gpu, **NEMO)
    assert r.returncode == 0, r.stderr
    _bash(repo, JOB, "wait", "nemo-gpu", "--max", "20", **NEMO)
    # a running Nemotron GPU job, in any of its checkpoints, blocks both roots
    pid = _running_gpu_job(repo / "results" / "nemotron" / "checkpoint-2", "n2-gpu")
    try:
        r = _bash(repo, JOB, "start", "nemo-2", *gpu, **NEMO)
        assert r.returncode != 0 and "n2-gpu" in r.stderr, r.stderr
        assert not (ckn / "jobs" / "nemo-2").exists()
        r = _bash(repo, JOB, "start", "exp1-next", *gpu)  # experiment 1, no env var
        assert r.returncode != 0 and "one GPU job at a time" in r.stderr, r.stderr
        assert "n2-gpu" in r.stderr and not (ck1 / "jobs" / "exp1-next").exists()
    finally:
        subprocess.run([BASH, "-c", f"kill {pid}"], timeout=10)


def test_gpu_check_identifies_jobs_by_path_not_by_name(repo: Path) -> None:
    # Codex finding 3: a running GPU job `parity` of experiment 1 blocks a `parity` of the
    # Nemotron root (the old check exempted any job with the requested name)
    ck1 = _set_checkpoint(repo, 0)
    ckn = _set_nemo_checkpoint(repo, 1)
    gpu = ["--gpu", "--", "uv run python scripts/bench.py run x.yaml"]
    pid = _running_gpu_job(ck1, "parity")
    try:
        r = _bash(repo, JOB, "start", "parity", *gpu, **NEMO)
        assert r.returncode != 0 and "one GPU job at a time" in r.stderr, r.stderr
        assert "results/nemotron/" not in r.stderr.split("still running")[0]
        assert "results/comparison-final/checkpoint-0/jobs/parity" in r.stderr
        assert not (ckn / "jobs" / "parity").exists()
        # the same job in its own root is still refused as already running (as before)
        r = _bash(repo, JOB, "start", "parity", *gpu)
        assert r.returncode != 0 and "already running" in r.stderr, r.stderr
    finally:
        subprocess.run([BASH, "-c", f"kill {pid}"], timeout=10)


def _hold_gpu_lock(repo: Path, seconds: int) -> subprocess.Popen[str]:
    """Hold the VM-wide GPU lock the way job.sh takes it (flock, or the mkdir fallback where
    flock is missing) for `seconds`, then release it; returns once it is held."""
    lock = repo.parent / "home" / ".dllm_worker_gpu.lock"
    lock.parent.mkdir(exist_ok=True)
    if shutil.which("flock"):
        script = f'exec 9>"{lock.as_posix()}"; flock 9; echo held; sleep {seconds}'
    else:
        d = f"{lock.as_posix()}.d"
        script = f'mkdir "{d}"; echo $$ > "{d}/pid"; echo held; sleep {seconds}; rm -rf "{d}"'
    proc = subprocess.Popen([BASH, "-c", script], stdout=subprocess.PIPE, text=True, env=_env(repo))
    assert proc.stdout is not None and proc.stdout.readline().strip() == "held"
    return proc


def test_gpu_start_scans_and_launches_under_one_lock(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    gpu = ["--gpu", "--", "uv", "run", "python", "scripts/speed_dllm.py", "0", "0"]
    holder = _hold_gpu_lock(repo, 4)
    try:
        # another starter holds the lock: this one waits, then refuses, and launches nothing
        r = _bash(repo, JOB, "start", "blocked", *gpu, WORKER_GPU_LOCK_WAIT="1")
        assert r.returncode != 0 and "GPU lock" in r.stderr, r.stderr
        assert not (ck / "jobs" / "blocked").exists()
        # CPU jobs never take the lock
        assert _start(repo, "cpu", 0, 0).returncode == 0
        # a start that waits long enough gets the lock when the holder releases it
        r = _bash(repo, JOB, "start", "after", *gpu, WORKER_GPU_LOCK_WAIT="20")
        assert r.returncode == 0, r.stderr
    finally:
        holder.kill()
        holder.wait(timeout=10)
    assert _bash(repo, JOB, "wait", "after", "--max", "30").returncode == 0


@pytest.mark.skipif(shutil.which("flock") is not None, reason="the mkdir fallback is not used")
def test_gpu_lock_fallback_clears_a_dead_holder(repo: Path) -> None:
    _set_checkpoint(repo)
    d = repo.parent / "home" / ".dllm_worker_gpu.lock.d"
    d.mkdir(parents=True)
    (d / "pid").write_text("999999\n")  # no such process
    r = _bash(repo, JOB, "start", "g", "--gpu", "--", "uv run python scripts/speed_dllm.py 0 0")
    assert r.returncode == 0, r.stderr
    assert _bash(repo, JOB, "wait", "g", "--max", "30").returncode == 0
    time.sleep(0.5)
    assert not d.exists()  # the job held it for its lifetime and released it at exit


def _second_checkout(repo: Path) -> Path:
    """Another checkout on the same VM: same HOME (so the same GPU reservation), bin and user."""
    r2 = repo.parent / "repo2"
    shutil.copytree(WORKER_SRC, r2 / W)
    for sh in (r2 / W).glob("*.sh"):
        sh.write_bytes(sh.read_bytes().replace(b"\r\n", b"\n"))
    _set_checkpoint(r2)
    return r2


def _gpu_start(
    repo: Path, name: str, sleep: float, **extra: str
) -> subprocess.CompletedProcess[str]:
    return _bash(
        repo, JOB, "start", name, "--gpu", "--",
        "uv", "run", "python", "scripts/speed_dllm.py", "0", str(sleep),
        **extra,
    )  # fmt: skip


def test_gpu_reservation_is_vm_wide_across_checkouts(repo: Path) -> None:
    _set_checkpoint(repo)
    repo2 = _second_checkout(repo)
    ck2 = repo2 / "results" / "comparison-final" / "checkpoint-0"
    assert _gpu_start(repo, "a", 4).returncode == 0
    # the other checkout scans only its own results, yet is refused: the job holds the reservation
    r = _gpu_start(repo2, "b", 0, WORKER_GPU_LOCK_WAIT="2")
    assert r.returncode != 0 and "one GPU job at a time" in r.stderr, r.stderr
    assert "jobs/a" in r.stderr and not (ck2 / "jobs" / "b").exists(), r.stderr
    # a non-GPU job of the second checkout is unaffected
    assert _start(repo2, "cpu", 0, 0).returncode == 0
    assert _bash(repo, JOB, "wait", "a", "--max", "30").returncode == 0
    # after the first job exited the second checkout can start
    r = _gpu_start(repo2, "b", 0, WORKER_GPU_LOCK_WAIT="10")
    assert r.returncode == 0, r.stderr
    assert _bash(repo2, JOB, "wait", "b", "--max", "30").returncode == 0


def test_gpu_reservation_is_held_until_the_job_exits(repo: Path) -> None:
    # not just during the launch: still refused once the launcher returned, while the job runs
    _set_checkpoint(repo)
    assert _gpu_start(repo, "long", 5).returncode == 0
    time.sleep(1)
    r = _gpu_start(repo, "next", 0, WORKER_GPU_LOCK_WAIT="1")
    assert r.returncode != 0 and "one GPU job at a time" in r.stderr, r.stderr


@pytest.mark.parametrize("no_setsid", [False, True])
def test_gpu_reservation_is_released_when_the_job_is_terminated(
    repo: Path, no_setsid: bool
) -> None:
    # TERM stops the whole job (the command and its grandchild, the stub's `sleep 20`) before the
    # job reads as ended, so another checkout starts at once: a 3 s wait is far shorter than the
    # 20 s an orphan would hold the lock. Also on the nohup path (descendants found by parent pid).
    ck = _set_checkpoint(repo)
    repo2 = _second_checkout(repo)
    extra = {"WORKER_NO_SETSID": "1"} if no_setsid else {}
    assert _gpu_start(repo, "victim", 20, **extra).returncode == 0
    pid = (ck / "jobs" / "victim" / "pid").read_text().strip()
    subprocess.run([BASH, "-c", f"kill -TERM {pid}"], check=True, timeout=10)
    assert _bash(repo, JOB, "wait", "victim", "--max", "20").returncode == 1
    assert (ck / "jobs" / "victim" / "exit").read_text().strip() == "143"
    t0 = time.time()
    r = _gpu_start(repo2, "after", 0, WORKER_GPU_LOCK_WAIT="3")
    assert r.returncode == 0, r.stderr
    assert time.time() - t0 < 15
    assert _bash(repo2, JOB, "wait", "after", "--max", "30").returncode == 0


def test_gpu_job_that_ignores_term_is_killed_after_the_grace_period(repo: Path) -> None:
    # a command that ignores TERM must not block the wrapper: after 10 s it gets KILL, the exit is
    # recorded and the reservation is free
    ck = _set_checkpoint(repo)
    _write_exec(
        repo.parent / "bin" / "uv",
        "#!/usr/bin/env bash\ntrap '' TERM\nwhile :; do sleep 1; done\n",
    )
    assert _gpu_start(repo, "stubborn", 0).returncode == 0
    pid = (ck / "jobs" / "stubborn" / "pid").read_text().strip()
    t0 = time.time()
    subprocess.run([BASH, "-c", f"kill -TERM {pid}"], check=True, timeout=10)
    while not (ck / "jobs" / "stubborn" / "exit").exists() and time.time() - t0 < 25:
        time.sleep(0.2)
    took = time.time() - t0
    assert (ck / "jobs" / "stubborn" / "exit").read_text().strip() == "143"
    assert 10 <= took < 25, took  # TERM, 10 s grace, KILL: ~15-17 s unloaded, more under load
    _write_exec(repo.parent / "bin" / "uv", UV_STUB)
    r = _gpu_start(repo, "after", 0, WORKER_GPU_LOCK_WAIT="2")
    assert r.returncode == 0, r.stderr
    assert _bash(repo, JOB, "wait", "after", "--max", "30").returncode == 0


def test_gpu_reservation_is_released_when_the_job_is_killed(repo: Path) -> None:
    # KILL cannot be trapped: with flock the orphaned command keeps the lock until it ends by itself
    # (the GPU is still in use), with the mkdir fallback the dead owner pid frees it at once
    ck = _set_checkpoint(repo)
    repo2 = _second_checkout(repo)
    assert _gpu_start(repo, "victim", 3).returncode == 0
    pid = (ck / "jobs" / "victim" / "pid").read_text().strip()
    subprocess.run([BASH, "-c", f"kill -KILL {pid}"], check=True, timeout=10)
    r = _gpu_start(repo2, "after", 0, WORKER_GPU_LOCK_WAIT="30")
    assert r.returncode == 0, r.stderr
    assert _bash(repo2, JOB, "wait", "after", "--max", "30").returncode == 0


def test_gpu_restart_of_a_running_job_says_already_running(repo: Path) -> None:
    _set_checkpoint(repo)
    assert _gpu_start(repo, "same", 4).returncode == 0
    r = _gpu_start(repo, "same", 0, WORKER_GPU_LOCK_WAIT="1")
    assert r.returncode != 0 and "already running" in r.stderr, r.stderr


def test_dir_lock_two_waiters_clearing_a_dead_holder_take_it_once(repo: Path) -> None:
    # the mkdir fallback's takeover: six waiters see one dead holder; exactly one gets the lock
    d = repo.parent / "lockdir"
    d.mkdir()
    (d / "pid").write_text("999999\n")
    out = repo.parent / "took.txt"
    script = (
        f'. "{(repo / W).as_posix()}/_gpu_lock.sh"; '
        f'for i in 1 2 3 4 5 6; do ( dir_take "{d.as_posix()}" "$BASHPID" '
        f'&& {{ echo took >> "{out.as_posix()}"; sleep 3; }} ) & done; wait'
    )
    subprocess.run([BASH, "-c", script], env=_env(repo), check=True, timeout=60)
    assert out.read_text().split() == ["took"]


def test_gpu_reservation_is_released_when_the_job_fails(repo: Path) -> None:
    _set_checkpoint(repo)
    cmd = ["uv", "run", "python", "scripts/speed_dllm.py", "3", "0"]  # exits 3
    assert _bash(repo, JOB, "start", "bad", "--gpu", "--", *cmd).returncode == 0
    assert _bash(repo, JOB, "wait", "bad", "--max", "30").returncode == 1
    time.sleep(0.5)
    r = _gpu_start(repo, "good", 0, WORKER_GPU_LOCK_WAIT="5")
    assert r.returncode == 0, r.stderr
    assert _bash(repo, JOB, "wait", "good", "--max", "30").returncode == 0


def test_non_gpu_jobs_do_not_take_the_reservation(repo: Path) -> None:
    ck = _set_checkpoint(repo)
    home = repo.parent / "home"
    assert _start(repo, "cpu", 0, 2).returncode == 0
    assert not (ck / "jobs" / "cpu" / "gpu").exists()
    assert not list(home.glob(".dllm_worker_gpu.lock*"))
    assert _bash(repo, JOB, "wait", "cpu", "--max", "30").returncode == 0


def test_two_concurrent_gpu_starts_launch_only_one(repo: Path) -> None:
    _set_checkpoint(repo, 0)
    _set_nemo_checkpoint(repo, 1)
    cmd = ["uv", "run", "python", "scripts/check_env.py", "0", "2"]  # the stub sleeps 2 s
    for attempt in range(4):
        procs = [
            subprocess.Popen(
                [BASH, JOB, "start", f"j{attempt}{tag}", "--gpu", "--", *cmd],
                cwd=repo,
                env=_env(repo, **extra),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for tag, extra in (("a", {}), ("b", NEMO))
        ]
        codes = sorted(p.wait(timeout=60) for p in procs)
        for p in procs:
            p.communicate()
        assert codes[0] == 0 and codes[1] != 0, (attempt, codes)
        for tag, extra in (("a", {}), ("b", NEMO)):
            _bash(repo, JOB, "wait", f"j{attempt}{tag}", "--max", "20", **extra)


def test_ticker_writes_under_the_nemotron_root(repo: Path) -> None:
    ck = _set_nemo_checkpoint(repo, 2)
    proc = subprocess.Popen(
        [BASH, "-c", f"bash {W}/ticker.sh & wait"],
        cwd=repo,
        env=_env(repo, TICK_SECONDS="1", **NEMO),
        stdout=subprocess.DEVNULL,
    )
    try:
        assert _start(repo, "fin", 0, 0, **NEMO).returncode == 0
        _bash(repo, JOB, "note", "scoring", **NEMO)
        time.sleep(3.6)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    lines = (ck / "PROGRESS.md").read_text().splitlines()
    assert lines and all(x.endswith("next: scoring") for x in lines), lines
    assert not (repo / "results" / "comparison-final").exists()


def test_nemotron_launcher_runs_checkpoint_1_with_its_own_files(repo: Path) -> None:
    _ready_nemo(repo)
    r = _launch(repo, **NEMO)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (repo / ".worker_state" / "nemotron" / "checkpoint").read_text().strip() == "1"
    assert not (repo / ".worker_state" / "checkpoint").exists()
    argv = _argv(repo)
    assert argv[argv.index("--settings") + 1] == f"{NW}/settings.json"
    assert argv[argv.index("--agents") + 1] == f"{NW}/agent.json"
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5"
    assert argv[argv.index("--effort") + 1] == "xhigh"
    joined = "\n".join(argv)
    assert "This launch runs checkpoint 1; output folder results/nemotron/checkpoint-1/" in joined
    prompt = (repo / NW / "prompt.md").read_text(encoding="utf-8").replace("\r", "")
    assert prompt.strip()[:40] in joined
    ck = repo / "results" / "nemotron" / "checkpoint-1"
    env_txt = (ck / "launch-env.txt").read_text()
    assert "experiment: nemotron" in env_txt and "checkpoint: 1" in env_txt
    assert re.search(r" LAUNCH END exit=0$", (ck / "RUNLOG.md").read_text().splitlines()[-1])
    assert len(list((repo / "runs" / "worker").glob("*-nemotron-ckpt-1/session.jsonl"))) == 1
    assert not (repo / ".worker_state" / "nemotron" / "lock").exists()
    assert not (repo / "results" / "comparison-final").exists()


def test_nemotron_launcher_refuses_unfilled_placeholders(repo: Path) -> None:
    _ready_nemo(repo)
    prompt = repo / NW / "prompt.md"
    prereg = repo / "specs" / "nemotron_experiment" / "preregistration.md"
    # any placeholder left in either file blocks the launch (the shipped drafts have some; the
    # humans remove them before the first launch, so the test adds its own)
    for f, marker in ((prompt, "HUMAN-FILL"), (prereg, "TO-CONFIRM")):
        original = f.read_text(encoding="utf-8")
        f.write_text(original + f"\n<<{marker}: batch size>>\n", encoding="utf-8")
        r = _launch(repo, **NEMO)
        assert r.returncode != 0 and marker in r.stdout and f.name in r.stdout, r.stdout
        assert not (repo.parent / "argv.txt").exists()
        assert not (repo / ".worker_state" / "nemotron" / "checkpoint").exists()
        f.write_text(original, encoding="utf-8")
    assert _launch(repo, **NEMO).returncode == 0
    # experiment 1 never checks these markers
    assert _launch(repo).returncode == 0


def test_nemotron_launcher_refuses_a_spec_with_human_fill(repo: Path) -> None:
    _ready_nemo(repo)
    for name in NEMO_SPECS:
        spec = repo / "configs" / "experiments" / f"{name}.yaml"
        original = spec.read_text(encoding="utf-8")
        spec.write_text("# HUMAN-FILL: batch\n" + original, encoding="utf-8")
        r = _launch(repo, **NEMO)
        assert r.returncode != 0 and "HUMAN-FILL" in r.stdout and f"{name}.yaml" in r.stdout, (
            r.stdout
        )
        assert not (repo.parent / "argv.txt").exists()
        assert not (repo / ".worker_state" / "nemotron" / "checkpoint").exists()
        spec.write_text(original, encoding="utf-8")
    # a missing spec is refused too
    missing = repo / "configs" / "experiments" / "nemo-b-mgsm11-l2r.yaml"
    original = missing.read_text(encoding="utf-8")
    missing.unlink()
    r = _launch(repo, **NEMO)
    assert r.returncode != 0 and "nemo-b-mgsm11-l2r.yaml is missing" in r.stdout, r.stdout
    missing.write_text(original, encoding="utf-8")
    assert _launch(repo, **NEMO).returncode == 0


def test_nemotron_filled_list_names_every_spec(repo: Path) -> None:
    """The gate's wiring, whatever the state of the committed files: the nemotron root's
    EXP_FILLED lists the four specs, and experiment 1's root lists nothing."""

    def filled(experiment: str) -> list[str]:
        r = _bash(
            repo,
            "-c",
            f". {W}/experiments.sh; WORKER_EXPERIMENT={experiment} worker_experiment; "
            'printf "%s\\n" $EXP_FILLED',
        )
        assert r.returncode == 0, r.stderr
        return r.stdout.split()

    nemo = filled("nemotron")
    for name in NEMO_SPECS:
        assert f"configs/experiments/{name}.yaml" in nemo, nemo
    assert filled("comparison") == []


def test_nemotron_launcher_needs_the_smoke_approval(repo: Path) -> None:
    _ready_nemo(repo)
    (repo / "results" / "nemotron" / "smoke" / "HUMAN_APPROVED").unlink()
    r = _launch(repo, **NEMO)
    assert r.returncode != 0 and "results/nemotron/smoke/HUMAN_APPROVED" in r.stdout, r.stdout
    assert not (repo.parent / "argv.txt").exists()


def test_nemotron_checkpoint_2_gate_needs_approval_and_l2r_decision(repo: Path) -> None:
    _ready_nemo(repo)
    ck1 = repo / "results" / "nemotron" / "checkpoint-1"
    ck1.mkdir(parents=True)
    (ck1 / "DONE").write_text("")
    end = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 3600))
    (ck1 / "RUNLOG.md").write_text(f"- {end} LAUNCH END exit=0\n")
    r = _launch(repo, **NEMO)
    assert r.returncode == 0 and "HUMAN_APPROVED" in r.stdout, r.stdout
    assert not (repo.parent / "argv.txt").exists()
    _approve(ck1)
    r = _launch(repo, **NEMO)
    assert r.returncode != 0 and "L2R_DECISION.md" in r.stdout, r.stdout
    assert not (repo.parent / "argv.txt").exists()
    # a decision file older than the launch end could come from the worker: refused
    dec = ck1 / "L2R_DECISION.md"
    dec.write_text("l2r: skip\n")
    t = time.time() - 7200
    os.utime(dec, (t, t))
    r = _launch(repo, **NEMO)
    assert r.returncode != 0 and "not newer" in r.stdout and "L2R_DECISION.md" in r.stdout
    t = time.time() + 60
    os.utime(dec, (t, t))
    r = _launch(repo, **NEMO)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (repo / ".worker_state" / "nemotron" / "checkpoint").read_text().strip() == "2"
    assert "checkpoint 2; output folder results/nemotron/checkpoint-2/" in "\n".join(_argv(repo))
    (repo / "results" / "nemotron" / "checkpoint-2" / "DONE").write_text("")
    r = _launch(repo, **NEMO)
    assert r.returncode == 0 and "DONE" in r.stdout and "(1 2)" in r.stdout, r.stdout


def _checkpoint_1_finished(repo: Path, decision: str | None) -> Path:
    """Checkpoint 1 with DONE, HUMAN_APPROVED and (if given) an L2R_DECISION.md, both newer than
    the end of its launch."""
    ck1 = repo / "results" / "nemotron" / "checkpoint-1"
    ck1.mkdir(parents=True)
    (ck1 / "DONE").write_text("")
    end = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 3600))
    (ck1 / "RUNLOG.md").write_text(f"- {end} LAUNCH END exit=0\n")
    _approve(ck1)
    if decision is not None:
        dec = ck1 / "L2R_DECISION.md"
        dec.write_bytes(decision.encode())
        t = time.time() + 60
        os.utime(dec, (t, t))
    return ck1


@pytest.mark.parametrize(
    "decision",
    [
        "l2r: run\n",
        "l2r: skip\n",
        "l2r: skip\r\n",  # a file saved with Windows line endings
        "Differences es +0.5 [-3, 4], en -1.0 [-5, 3]\n\nl2r: run\n\nPARD stands for diffusion.\n",
    ],
)
def test_nemotron_checkpoint_2_accepts_exactly_one_l2r_directive(repo: Path, decision: str) -> None:
    _ready_nemo(repo)
    _checkpoint_1_finished(repo, decision)
    r = _launch(repo, **NEMO)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (repo / ".worker_state" / "nemotron" / "checkpoint").read_text().strip() == "2"


@pytest.mark.parametrize(
    "decision",
    [
        "",  # neither
        "The interval excludes 0 in Spanish; running L2R.\n",  # prose, no directive line
        "l2r: run\nl2r: skip\n",  # both
        "l2r: run\nl2r: run\n",  # the same one twice is not one line
        "l2r: maybe\n",
        "L2R: run\n",  # not the exact spelling
        "l2r: run now\n",
        "l2r:run\n",
        "- l2r: run\n",  # a list item is no directive line
    ],
)
def test_nemotron_checkpoint_2_refuses_a_decision_without_exactly_one_directive(
    repo: Path, decision: str
) -> None:
    _ready_nemo(repo)
    _checkpoint_1_finished(repo, decision)
    r = _launch(repo, **NEMO)
    assert r.returncode != 0 and "exactly one directive line" in r.stdout, r.stdout
    assert "L2R_DECISION.md" in r.stdout
    assert not (repo.parent / "argv.txt").exists()
    assert not (repo / ".worker_state" / "nemotron" / "checkpoint").exists()


def test_nemotron_required_files_are_per_checkpoint(repo: Path) -> None:
    _ready_nemo(repo)
    flores = repo / "datasets" / "gated" / "flores-plus-devtest-v1-main.jsonl"
    # checkpoint 1: the exact main files, not any matching name
    for path in (repo / "datasets" / "mgsm-cot-0shot-v1-main.jsonl", flores):
        original = path.read_text()
        path.unlink()
        r = _launch(repo, **NEMO)
        assert r.returncode != 0 and path.name in r.stdout, r.stdout
        assert not (repo.parent / "argv.txt").exists()
        path.write_text(original)
    # a pilot file of FLORES+ alone does not admit checkpoint 1
    flores.unlink()
    (repo / "datasets" / "gated" / "flores-plus-devtest-v1-pilot.jsonl").write_text("{}\n")
    r = _launch(repo, **NEMO)
    assert r.returncode != 0 and "flores-plus-devtest-v1-main.jsonl" in r.stdout, r.stdout
    flores.write_text("{}\n")
    assert _launch(repo, **NEMO).returncode == 0
    # experiment 1's root keeps its glob check: any flores-plus-devtest-v1*.jsonl admits it
    flores.unlink()
    (repo / "datasets" / "gated" / "flores-plus-devtest-v1-pilot.jsonl").unlink()
    assert _launch(repo).returncode == 0  # flores-plus-devtest-v1.jsonl from _ready
    (repo / "datasets" / "gated" / "flores-plus-devtest-v1.jsonl").unlink()
    r = _launch(repo)
    assert r.returncode != 0 and "flores" in r.stdout.lower()


def test_nemotron_checkpoint_2_needs_the_mgsm11_file_and_checkpoint_1_mgsm_rows(
    repo: Path,
) -> None:
    _ready_nemo(repo)
    _checkpoint_1_finished(repo, "l2r: skip\n")
    # the gated FLORES+ file and checkpoint 1's FLORES+ rows are not inputs of checkpoint 2
    (repo / "datasets" / "gated" / "flores-plus-devtest-v1-main.jsonl").unlink()
    (repo / "datasets" / "mgsm-cot-0shot-v1-main.jsonl").unlink()
    for path in (
        repo / "datasets" / "mgsm11-cot-0shot-v1-main.jsonl",
        repo / "results" / "nemo-a-mgsm" / "items.csv",
    ):
        original = path.read_text()
        path.unlink()
        r = _launch(repo, **NEMO)
        assert r.returncode != 0 and path.name in r.stdout, r.stdout
        assert not (repo.parent / "argv.txt").exists()
        path.write_text(original)
    r = _launch(repo, **NEMO)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (repo / ".worker_state" / "nemotron" / "checkpoint").read_text().strip() == "2"


def test_locks_are_per_experiment_root(repo: Path) -> None:
    _ready_nemo(repo)
    (repo / ".worker_state" / "nemotron").mkdir(parents=True)
    pid = _live_pid()
    try:
        (repo / ".worker_state" / "lock").write_text(pid + "\n")
        r = _launch(repo, **NEMO)  # experiment 1's lock does not block experiment 2
        assert r.returncode == 0, r.stdout + r.stderr
        assert _launch(repo).returncode != 0  # but still blocks experiment 1
        (repo / ".worker_state" / "lock").unlink()
        (repo / ".worker_state" / "nemotron" / "lock").write_text(pid + "\n")
        r = _launch(repo, **NEMO)
        assert r.returncode != 0 and "Another worker" in r.stdout, r.stdout
        assert _launch(repo).returncode == 0
    finally:
        subprocess.run([BASH, "-c", f"kill {pid}"], timeout=10)


def test_nemotron_settings_json_policy() -> None:
    cfg = json.loads((NEMO_SRC / "settings.json").read_text())
    allow, deny = cfg["permissions"]["allow"], cfg["permissions"]["deny"]
    # the shared job wrapper, nothing GPU-capable directly
    assert "Bash(bash specs/comparison_experiment/worker/job.sh *)" in allow
    assert "Bash" not in allow and "Bash(*)" not in allow
    bash_allow = [a for a in allow if a.startswith("Bash(")]
    # job.sh stop <name> (the L2R check stops its own job) rides on the job.sh rule
    assert any(
        _bash_rule_matches(a, "bash specs/comparison_experiment/worker/job.sh stop nemo-a-l2r")
        for a in bash_allow
    )
    for cmd in (
        "uv run python scripts/bench.py run configs/experiments/nemo-a-mgsm.yaml",
        "uv run python scripts/check_env.py --forward nemotron-labs-diffusion-3b",
        "uv run python scripts/download_models.py nemotron-labs-diffusion-3b",
        "uv run python -c 1",
        "git push origin main",
    ):
        assert not any(_bash_rule_matches(a, cmd) for a in bash_allow), cmd
    for cmd in (
        "uv run python scripts/bench.py report configs/experiments/nemo-a-mgsm.yaml",
        "uv run python scripts/bench.py rows configs/experiments/nemo-a-mgsm.yaml",
    ):
        assert any(_bash_rule_matches(a, cmd) for a in bash_allow), cmd
    # the L2R check of the first samples (CPU, reads the run directory)
    assert any(
        _bash_rule_matches(
            a, "uv run python scripts/check_l2r_trace.py --run-dir runs/x --langs es"
        )
        for a in bash_allow
    )
    # the report tables (T1-T6) on CPU, without figures: the figures are the humans'
    report = "uv run python scripts/nemotron_report.py"
    assert any(
        _bash_rule_matches(a, f"{report} --no-figures --out-dir results/nemotron/checkpoint-1/t")
        for a in bash_allow
    )
    for cmd in (
        f"{report} --out-dir x --items y",
        "uv run --with matplotlib python scripts/nemotron_report.py --out-dir x",
    ):
        assert not any(_bash_rule_matches(a, cmd) for a in bash_allow), cmd
    assert all(a.endswith((" *)", "/*)", ".py*)")) or "*" not in a for a in bash_allow)
    # every deny rule of experiment 1 that is not a path rule is kept as is
    exp1 = json.loads((WORKER_SRC / "settings.json").read_text())["permissions"]["deny"]
    for rule in exp1:
        if not rule.startswith(("Edit(", "Write(")):
            assert rule in deny, rule
    for tool in ("Edit", "Write"):
        for tail in (
            "results/nemotron/*/HUMAN_APPROVED",
            "results/nemotron/*/L2R_DECISION.md",
            "results/nemotron/*/RUNLOG.md",
            "results/nemotron/*/PROGRESS.md",
            "results/nemotron/*/jobs/**",
            "results/nemotron/smoke/**",
            "results/comparison-final/**",
            ".worker_state/**",
            "specs/nemotron_experiment/**",
            "specs/comparison_experiment/**",
            "configs/experiments/nemo-*.yaml",
        ):
            assert f"{tool}(./{tail})" in deny, (tool, tail)
    agent = json.loads((NEMO_SRC / "agent.json").read_text())
    assert set(agent) == {"experiment-worker"}
    assert "results/nemotron/" in agent["experiment-worker"]["prompt"]
    assert "job.sh" in agent["experiment-worker"]["prompt"]


def test_nemotron_prompt_names_its_checkpoints_and_roots() -> None:
    text = (NEMO_SRC / "prompt.md").read_text(encoding="utf-8")
    for needle in (
        "results/nemotron/checkpoint-",
        "configs/experiments/nemo-a-mgsm.yaml",
        "configs/experiments/nemo-a-flores.yaml",
        "configs/experiments/nemo-b-mgsm11.yaml",
        "configs/experiments/nemo-b-mgsm11-l2r.yaml",
        "HUMAN_APPROVED",
        "L2R_DECISION.md",
        "WORKER_EXPERIMENT=nemotron",
        "COST.md",
        "# Output contract",
    ):
        assert needle in text, needle
    # Fast-dLLM v2-only rules are left out
    for absent in ("sub-block 8", "results/comparison-final/checkpoint-<N>/", "speed_dllm.py"):
        assert absent not in text, absent


def _prompt_commands() -> list[str]:
    """Every `uv run python scripts/<x>.py ...` command the prompt names (inside backticks), also
    the `bench.py <sub> ...` shorthand and the command after `--` of a `job.sh start` line."""
    text = (NEMO_SRC / "prompt.md").read_text(encoding="utf-8")
    out = []
    for c in re.findall(r"`([^`]+)`", text):
        c = c.split(" -- ")[-1]
        if c.startswith("bench.py "):
            c = "uv run python scripts/" + c
        if c.startswith("uv run python scripts/"):
            out.append(c)
    return out


def test_nemotron_prompt_commands_are_allowed_and_use_real_flags() -> None:
    """Every script command the prompt names is allowed (settings.json for a direct run or the
    nemotron root's job.sh list), and every `--flag` in it exists in that script's source."""
    commands = _prompt_commands()
    scripts = {re.match(r"uv run python scripts/(\w+)\.py", c).group(1) for c in commands}
    assert {"bench", "nemotron_report", "table37", "token_cost", "check_l2r_trace"} <= scripts
    allow = json.loads((NEMO_SRC / "settings.json").read_text())["permissions"]["allow"]
    exp = (WORKER_SRC / "experiments.sh").read_text(encoding="utf-8")
    job_scripts = set(
        re.search(r"EXP_SCRIPTS='([^']+)'", exp.split("nemotron)")[1]).group(1).split("|")
    )
    for name in scripts:
        assert any(f"scripts/{name}.py" in a for a in allow) or name in job_scripts, name
    for cmd in commands:
        name = re.match(r"uv run python scripts/(\w+)\.py", cmd).group(1)
        source = (REPO / "scripts" / f"{name}.py").read_text(encoding="utf-8")
        for flag in re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", cmd):
            assert f'"{flag}"' in source, (cmd, flag)


def test_nemotron_prompt_states_the_launch_prep_3_rules() -> None:
    text = (NEMO_SRC / "prompt.md").read_text(encoding="utf-8")
    for needle in (
        "--only-cell <cell_id> --no-report",
        "`bench.py report <spec>`",
        "report-<UTC timestamp",
        "no-decode-steps",
        "never build it from the slug",
        "rows <spec> --complete-only",
        "job.sh stop <name>",
        "check_l2r_trace.py",
        '`chosen == [min(cand)]` and `why == ["forced_leftmost"]`',
        "L2R -> diffusion decoder, same weights (Nemotron)",
        "--n-resamples 10000 --seed 0",
        "union",
        "unmatched",
        "git diff --name-only <recorded sha> HEAD",
        "all four must PASS",
        "point estimates with no interval",
        "Multiply the `score`, `ci95_low` and `ci95_high`",
        "nfe_to_last_content",
        "`l2r: run` or `l2r: skip`",
    ):
        assert needle in text, needle
    # the copied rule that suppressed unvalidated measurements is gone
    assert "not validated, or cut by the cap is listed as absent" not in text


# --- experiment roots (experiments.sh): the ft-es fine-tune evaluation ----------

FT_DIR = REPO / "specs" / "ft_es_experiment"
FT_SRC = FT_DIR / "worker"
FW = "specs/ft_es_experiment/worker"
FT = {"WORKER_EXPERIMENT": "ft-es"}
FT_SPECS = ("ft-es-c1-mgsm-es", "ft-es-c1-mgsm-en", "ft-es-c2-flores", "ft-es-c3-tau")
# the checkpoint-1 gate: the trained adapters' acceptance tests with a strict record
FT_GATE = (
    "FT_REQUIRE_KEYS=1 FT_ADAPTER_KEYS=nemotron-labs-diffusion-3b-ft-m1,"
    "nemotron-labs-diffusion-3b-ft-m2 FT_RECORD=results/ft-es/checkpoint-1/adapter_acceptance.json"
    " uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py"
)
FT_ADAPTER_DIRS = tuple(
    f"artifacts/ft-es/{arm}/ckpt-p{pct}" for arm in ("m1", "m2") for pct in (25, 50, 75, 100)
)
FT_CK1_FILES = (
    "datasets/mgsm-cot-0shot-v1-main.jsonl",
    "datasets/ft-es/val-v1.jsonl",
    "datasets/ft-es/val-v1.jsonl.sha256",
    "artifacts/ft-es/m1/log.jsonl",
    "artifacts/ft-es/m1/manifest.json",
    "artifacts/ft-es/m2/log.jsonl",
    "artifacts/ft-es/m2/manifest.json",
)
FT_CK2_FILES = ("datasets/gated/flores-plus-devtest-v1-main.jsonl",)
FT_CK3_FILES = ("datasets/mgsm-cot-0shot-v1-main.jsonl", "results/ft-es-c1-mgsm-es/items.csv")
FT_FINAL_DIRS = ("artifacts/ft-es/m1/ckpt-p100", "artifacts/ft-es/m2/ckpt-p100")


def _ft_repo(repo: Path) -> Path:
    """The temp repo plus the ft-es worker folder, preregistration, specs and registry."""
    shutil.copytree(FT_SRC, repo / FW)
    shutil.copy(FT_DIR / "preregistration.md", repo / "specs" / "ft_es_experiment")
    for name in FT_SPECS:
        shutil.copy(REPO / f"configs/experiments/{name}.yaml", repo / "configs" / "experiments")
    shutil.copy(REPO / "configs" / "models.yaml", repo / "configs" / "models.yaml")
    return repo


def _ft_filled_files() -> list[str]:
    return [
        f"{FW}/prompt.md",
        "specs/ft_es_experiment/preregistration.md",
        "configs/models.yaml",
        "configs/experiments/ft-es-c1-mgsm-es.yaml",
        "configs/experiments/ft-es-c1-mgsm-en.yaml",
    ]


def _ready_ft(repo: Path, *, fill: bool = True, smoke: bool = True) -> None:
    """Dictionaries, every file the three checkpoints need and (optionally) the humans' fills
    and the smoke approval."""
    _ft_repo(repo)
    _ready(repo)
    for d in FT_ADAPTER_DIRS:
        (repo / d).mkdir(parents=True, exist_ok=True)
        (repo / d / "adapter_model.safetensors").write_text("x")
    for f in FT_CK1_FILES + FT_CK2_FILES + FT_CK3_FILES:
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text("{}\n")
    if fill:
        for f in _ft_filled_files():
            _fill(repo / f)
    if smoke:
        (repo / "results" / "ft-es" / "smoke").mkdir(parents=True, exist_ok=True)
        (repo / "results" / "ft-es" / "smoke" / "HUMAN_APPROVED").write_text("")


def _set_ft_checkpoint(repo: Path, n: int = 1) -> Path:
    (repo / ".worker_state" / "ft-es").mkdir(parents=True, exist_ok=True)
    (repo / ".worker_state" / "ft-es" / "checkpoint").write_text(f"{n}\n")
    ck = repo / "results" / "ft-es" / f"checkpoint-{n}"
    ck.mkdir(parents=True, exist_ok=True)
    return ck


def _ft_state(repo: Path) -> str | None:
    f = repo / ".worker_state" / "ft-es" / "checkpoint"
    return f.read_text().strip() if f.exists() else None


def _close_checkpoint(ck: Path) -> None:
    """A finished launch of checkpoint `ck` (DONE, a LAUNCH END line an hour ago)."""
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "DONE").write_text("")
    end = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 3600))
    (ck / "RUNLOG.md").write_text(f"- {end} LAUNCH END exit=0\n")


def _away(repo: Path, rel: str) -> tuple[Path, Path]:
    """Move `rel` aside (file or directory); returns (original, aside) for `aside.rename(...)`."""
    path = repo / rel
    aside = path.with_name(path.name + ".away")
    path.rename(aside)
    return path, aside


def test_worker_refuses_ft_es_with_human_fill_and_has_three_gates(repo: Path) -> None:
    # whatever the committed state (placeholders before S3, filled after), the temp repo is
    # filled here and each file of EXP_FILLED gets its own injected marker: each blocks the launch
    # (the fill slots themselves are pinned by test_ft_es_specs.py)
    _ready_ft(repo)
    for f in _ft_filled_files():
        path = repo / f
        original = path.read_text(encoding="utf-8")
        path.write_text(original + "\n# HUMAN-FILL: x\n", encoding="utf-8")
        r = _launch(repo, **FT)
        assert r.returncode != 0 and Path(f).name in r.stdout, (f, r.stdout)
        assert not (repo.parent / "argv.txt").exists() and _ft_state(repo) is None
        path.write_text(original, encoding="utf-8")

    # gate 1: the smoke approval
    (repo / "results" / "ft-es" / "smoke" / "HUMAN_APPROVED").unlink()
    r = _launch(repo, **FT)
    assert r.returncode != 0 and "results/ft-es/smoke/HUMAN_APPROVED" in r.stdout, r.stdout
    assert not (repo.parent / "argv.txt").exists()
    (repo / "results" / "ft-es" / "smoke" / "HUMAN_APPROVED").write_text("")
    r = _launch(repo, **FT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _ft_state(repo) == "1"
    argv = _argv(repo)
    assert argv[argv.index("--settings") + 1] == f"{FW}/settings.json"
    assert argv[argv.index("--agents") + 1] == f"{FW}/agent.json"
    joined = "\n".join(argv)
    assert "This launch runs checkpoint 1; output folder results/ft-es/checkpoint-1/" in joined
    prompt = (repo / FW / "prompt.md").read_text(encoding="utf-8").replace("\r", "")
    assert prompt.strip()[:40] in joined
    assert len(list((repo / "runs" / "worker").glob("*-ft-es-ckpt-1/session.jsonl"))) == 1
    assert not (repo / "results" / "nemotron").exists()

    # gates 2 and 3: HUMAN_APPROVED of the previous checkpoint, newer than its last launch
    for n in (1, 2):
        ck = repo / "results" / "ft-es" / f"checkpoint-{n}"
        _close_checkpoint(ck)
        (repo.parent / "argv.txt").unlink()
        r = _launch(repo, **FT)
        assert r.returncode == 0 and f"checkpoint-{n}/HUMAN_APPROVED" in r.stdout, r.stdout
        assert not (repo.parent / "argv.txt").exists()
        stale = _approve(ck, delta=-7200)  # older than the launch end: not a human's approval
        r = _launch(repo, **FT)
        assert r.returncode != 0 and "not newer" in r.stdout, r.stdout
        stale.unlink()
        _approve(ck)
        r = _launch(repo, **FT)
        assert r.returncode == 0, r.stdout + r.stderr
        assert _ft_state(repo) == str(n + 1)
        assert f"output folder results/ft-es/checkpoint-{n + 1}/" in "\n".join(_argv(repo))
    _close_checkpoint(repo / "results" / "ft-es" / "checkpoint-3")
    r = _launch(repo, **FT)
    assert r.returncode == 0 and "(1 2 3)" in r.stdout and "DONE" in r.stdout, r.stdout


def test_ft_es_filled_list_and_roots(repo: Path) -> None:
    def var(name: str) -> str:
        script = (
            f". {W}/experiments.sh; WORKER_EXPERIMENT=ft-es worker_experiment; "
            'printf "%s\\n" "$' + name + '"'
        )
        r = _bash(repo, "-c", script)
        assert r.returncode == 0, r.stderr
        return r.stdout.removesuffix("\n")

    assert var("EXP_FILLED").split() == _ft_filled_files()
    assert var("EXP_CHECKPOINTS") == "1 2 3"
    assert var("EXP_FIRST_GATE") == "results/ft-es/smoke/HUMAN_APPROVED"
    assert var("EXP_RESULTS") == "results/ft-es" and var("EXP_STATE") == ".worker_state/ft-es"
    assert var("EXP_SCRIPTS") == "bench|check_env|ft_diagnostics|ft_report"
    assert var("EXP_GPU_SCRIPTS") == " check_env ft_diagnostics "
    assert var("EXP_GPU_TESTS") == "test_ft_adapter_gpu"
    assert var("EXP_PARITY_CMD") == FT_GATE
    assert var("EXP_PREV_FILES") == "" and var("EXP_DECISION_FILE") == ""
    assert var("EXP_JOB_ENV") == "HF_HUB_OFFLINE=1"
    assert "results/ft-es" in var("WORKER_GPU_ROOTS").split()


def test_ft_es_required_files_are_per_checkpoint(repo: Path) -> None:
    _ready_ft(repo)
    # checkpoint 1: the eight adapters, the frozen validation file and its sidecar, the trainer
    # logs and manifests (E7's tokens seen) and the MGSM main file
    for f in FT_ADAPTER_DIRS + FT_CK1_FILES:
        path, aside = _away(repo, f)
        r = _launch(repo, **FT)
        assert r.returncode != 0 and f in r.stdout, (f, r.stdout)
        assert not (repo.parent / "argv.txt").exists() and _ft_state(repo) is None
        aside.rename(path)
    assert _launch(repo, **FT).returncode == 0
    # checkpoint 2 (E5): the FLORES+ main file and the two final adapters only
    _close_checkpoint(repo / "results" / "ft-es" / "checkpoint-1")
    _approve(repo / "results" / "ft-es" / "checkpoint-1")
    for f in FT_CK2_FILES + FT_FINAL_DIRS:
        path, aside = _away(repo, f)
        r = _launch(repo, **FT)
        assert r.returncode != 0 and f in r.stdout, (f, r.stdout)
        aside.rename(path)
    for f in ("artifacts/ft-es/m1/ckpt-p25", "datasets/ft-es/val-v1.jsonl"):
        _away(repo, f)  # checkpoint 2 does not need them
    assert _launch(repo, **FT).returncode == 0 and _ft_state(repo) == "2"
    # checkpoint 3 (E2): checkpoint 1's MGSM-es rows (ft_report needs M0, M1 and M2 there)
    _close_checkpoint(repo / "results" / "ft-es" / "checkpoint-2")
    _approve(repo / "results" / "ft-es" / "checkpoint-2")
    (repo / "datasets" / "gated" / "flores-plus-devtest-v1-main.jsonl").unlink()
    for f in FT_CK3_FILES + FT_FINAL_DIRS:
        path, aside = _away(repo, f)
        r = _launch(repo, **FT)
        assert r.returncode != 0 and f in r.stdout, (f, r.stdout)
        aside.rename(path)
    assert _launch(repo, **FT).returncode == 0 and _ft_state(repo) == "3"


def test_ft_es_launcher_needs_the_dictionaries(repo: Path) -> None:
    # FLORES+ rescoring (ft_report) and broken_words@2 read the Hunspell dictionaries
    _ready_ft(repo)
    shutil.rmtree(repo / ".cache" / "hunspell")
    r = _launch(repo, **FT)
    assert r.returncode != 0 and "fetch_dictionaries.py" in r.stdout, r.stdout
    assert not (repo.parent / "argv.txt").exists()


def test_ft_es_job_command_allowlist(repo: Path) -> None:
    _ft_repo(repo)
    ck = _set_ft_checkpoint(repo, 1)
    spec = "configs/experiments/ft-es-c1-mgsm-es.yaml"
    diag = "uv run python scripts/ft_diagnostics.py"
    gpu_ok = [
        FT_GATE,
        FT_GATE + " -rA",
        "uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py -rA",
        f"{BENCH} run {spec} --only-cell abc123def456 --no-report",
        "uv run python scripts/check_env.py --forward nemotron-labs-diffusion-3b-ft-m1",
        f"{diag} commits --runs runs/a --out o.csv --ar-teacher",
        f"{diag} argmax-compare --a a --b b --data v --n-blocks all --seed 0 --out o.csv",
        f"{diag} timing --spec s.yaml --models a b --out o.csv",
    ]
    for i, cmd in enumerate(gpu_ok):
        r = _bash(repo, JOB, "start", f"cpu{i}", "--", cmd, **FT)
        assert r.returncode != 0 and "--gpu" in r.stderr, (cmd, r.stderr)
        r = _bash(repo, JOB, "start", f"g{i}", "--gpu", "--", cmd, **FT)
        assert r.returncode == 0, (cmd, r.stderr)
        assert (ck / "jobs" / f"g{i}" / "gpu").exists()
        # the stub uv reads its exit code from these arguments, so only the end matters here
        assert _bash(repo, JOB, "wait", f"g{i}", "--max", "20", **FT).returncode in (0, 1), cmd
    for i, cmd in enumerate(
        (
            f"{BENCH} plan {spec}",
            f"{BENCH} report {spec}",
            f"{BENCH} score {spec} --metric broken_words@2",
            f"{BENCH} rows {spec} --complete-only",
            "uv run python scripts/ft_report.py --items a.csv --runs-dir runs --out-dir o",
        )
    ):
        r = _bash(repo, JOB, "start", f"c{i}", "--", cmd, **FT)
        assert r.returncode == 0, (cmd, r.stderr)
        assert not (ck / "jobs" / f"c{i}" / "gpu").exists(), cmd
        _bash(repo, JOB, "wait", f"c{i}", "--max", "20", **FT)
    n_lines = len(_runlog(ck))
    refused = [
        # the gate only in its exact form: other keys, another record path, no strict flag
        FT_GATE.replace("-ft-m2 ", "-ft-m2-p75 "),
        FT_GATE.replace("checkpoint-1/adapter_acceptance.json", "checkpoint-1/x.json"),
        FT_GATE.replace("FT_REQUIRE_KEYS=1 ", ""),
        FT_GATE.replace("FT_REQUIRE_KEYS=1", "FT_REQUIRE_KEYS=0"),
        "env " + FT_GATE,
        FT_GATE + " -k x1",
        FT_GATE + " --basetemp=runs",
        "FT_ADAPTER_KEYS=a uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py",
        FT_GATE + "; rm -rf results",
        # other experiments' tools
        "uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py",
        "uv run python scripts/nemotron_report.py --no-figures --out-dir o --items i.csv",
        "uv run python scripts/download_models.py nemotron-labs-diffusion-3b",
        "uv run python scripts/speed_dllm.py --model m",
        "uv run python -c 1",
    ]
    for i, cmd in enumerate(refused):
        r = _bash(repo, JOB, "start", f"bad{i}", "--gpu", "--", cmd, **FT)
        assert r.returncode != 0, cmd
    assert len(_runlog(ck)) == n_lines
    # experiments 1 and 2 accept neither the ft-es tools nor its gate
    _set_checkpoint(repo)
    _set_nemo_checkpoint(repo, 1)
    for extra in ({}, NEMO):
        for cmd in (
            FT_GATE,
            "uv run python scripts/ft_report.py --items a.csv --runs-dir r --out-dir o",
            f"{diag} timing --spec s --models a --out o",
        ):
            r = _bash(repo, JOB, "start", "x", "--gpu", "--", cmd, **extra)
            assert r.returncode != 0 and "not allowed" in r.stderr, (extra, cmd)


def test_ft_es_gpu_jobs_share_the_vm_wide_check(repo: Path) -> None:
    _ft_repo(repo)
    ck = _set_ft_checkpoint(repo, 1)
    _set_nemo_checkpoint(repo, 1)
    gpu = ["--gpu", "--", "uv run python scripts/bench.py run x.yaml"]
    pid = _running_gpu_job(ck, "ft-gpu")
    try:
        r = _bash(repo, JOB, "start", "nemo-gpu", *gpu, **NEMO)
        assert r.returncode != 0 and "ft-gpu" in r.stderr, r.stderr
        r = _bash(repo, JOB, "start", "ft-2", *gpu, **FT)
        assert r.returncode != 0 and "ft-gpu" in r.stderr, r.stderr
    finally:
        subprocess.run([BASH, "-c", f"kill {pid}"], timeout=10)


def test_ft_es_settings_json_policy() -> None:
    cfg = json.loads((FT_SRC / "settings.json").read_text())
    allow, deny = cfg["permissions"]["allow"], cfg["permissions"]["deny"]
    assert "Bash(bash specs/comparison_experiment/worker/job.sh *)" in allow
    assert "Bash" not in allow and "Bash(*)" not in allow
    bash_allow = [a for a in allow if a.startswith("Bash(")]
    spec = "configs/experiments/ft-es-c1-mgsm-es.yaml"
    for cmd in (
        f"{BENCH} run {spec}",
        FT_GATE,
        "uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py",
        "uv run python scripts/ft_diagnostics.py timing --spec s --models a --out o",
        "uv run python scripts/ft_report.py --items a --runs-dir r --out-dir o",
        "uv run python scripts/check_env.py --forward m",
        "uv run python scripts/ft_train.py --arm m1",
        "uv run python -c 1",
        "git push origin main",
    ):
        assert not any(_bash_rule_matches(a, cmd) for a in bash_allow), cmd
    for cmd in (
        f"{BENCH} plan {spec} --check-prompts",
        f"{BENCH} status {spec}",
        f"{BENCH} report {spec}",
        f"{BENCH} rows {spec} --complete-only",
        "uv run python scripts/fetch_dictionaries.py",
        "git log -1 --format=%H",
        "bash specs/comparison_experiment/worker/job.sh stop c1-m0",
    ):
        assert any(_bash_rule_matches(a, cmd) for a in bash_allow), cmd
    assert all(a.endswith((" *)", "/*)", ".py*)")) or "*" not in a for a in bash_allow)
    exp1 = json.loads((WORKER_SRC / "settings.json").read_text())["permissions"]["deny"]
    for rule in exp1:
        if not rule.startswith(("Edit(", "Write(")):
            assert rule in deny, rule
    for tool in ("Edit", "Write"):
        for tail in (
            "results/ft-es/*/HUMAN_APPROVED",
            "results/ft-es/*/RUNLOG.md",
            "results/ft-es/*/PROGRESS.md",
            "results/ft-es/*/jobs/**",
            "results/ft-es/*/adapter_acceptance.json",
            "results/ft-es/smoke/**",
            "results/nemotron/**",
            "results/comparison-final/**",
            ".worker_state/**",
            "specs/ft_es_experiment/**",
            "specs/nemotron_experiment/**",
            "specs/comparison_experiment/**",
            "configs/experiments/ft-es-*.yaml",
            "configs/models.yaml",
            "artifacts/**",
            "datasets/**",
        ):
            assert f"{tool}(./{tail})" in deny, (tool, tail)
    agent = json.loads((FT_SRC / "agent.json").read_text())
    assert set(agent) == {"experiment-worker"}
    text = agent["experiment-worker"]["prompt"]
    assert "results/ft-es/" in text and "job.sh" in text and "HUMAN_APPROVED" in text


def _ft_prompt() -> str:
    return (FT_SRC / "prompt.md").read_text(encoding="utf-8")


def test_ft_es_prompt_commands_are_allowed_and_use_real_flags() -> None:
    commands = []
    for c in re.findall(r"`([^`]+)`", _ft_prompt()):
        c = c.split(" -- ")[-1]
        if c.startswith("bench.py "):
            c = "uv run python scripts/" + c
        if c.startswith("uv run python scripts/"):
            commands.append(c)
    scripts = {re.match(r"uv run python scripts/(\w+)\.py", c).group(1) for c in commands}
    assert {"bench", "ft_diagnostics", "ft_report"} <= scripts, scripts
    allow = json.loads((FT_SRC / "settings.json").read_text())["permissions"]["allow"]
    exp = (WORKER_SRC / "experiments.sh").read_text(encoding="utf-8")
    job_scripts = set(
        re.search(r"EXP_SCRIPTS='([^']+)'", exp.split("ft-es)")[1]).group(1).split("|")
    )
    for name in scripts:
        assert any(f"scripts/{name}.py" in a for a in allow) or name in job_scripts, name
    for cmd in commands:
        name = re.match(r"uv run python scripts/(\w+)\.py", cmd).group(1)
        source = (REPO / "scripts" / f"{name}.py").read_text(encoding="utf-8")
        for flag in re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", cmd):
            assert f'"{flag}"' in source, (cmd, flag)
    # no audit export by the worker: the key un-blinds the sheet (humans only, S5)
    assert "--audit-" not in "\n".join(c for c in commands if "ft_report" in c)


def test_ft_es_prompt_states_the_gate_and_its_record_check() -> None:
    text = _ft_prompt()
    assert f"`{FT_GATE}`" in text  # the exact allowlisted command, verbatim
    for needle in (
        '`status` == "complete"',
        "`all_passed` == true",
        '`mode` == "trained"',
        "`require_keys` == true",
        "`adapter_keys`",
        "`started_at`",
        "`provenance.git.sha`",
        "both compared at whole-second resolution",
        "`HF_HUB_OFFLINE=1`",
        "never download them",
        "results/ft-es/smoke/HUMAN_APPROVED",
        "WORKER_EXPERIMENT=ft-es",
        "configs/experiments/ft-es-c1-mgsm-es.yaml",
        "configs/experiments/ft-es-c1-mgsm-en.yaml",
        "configs/experiments/ft-es-c2-flores.yaml",
        "configs/experiments/ft-es-c3-tau.yaml",
        "results/ft-es-c1-mgsm-es/items.csv",
        "--only-cell <cell_id> --no-report",
        "rows <spec> --complete-only",
        "datasets/ft-es/val-v1.jsonl",
        "COST.md",
        "# Output contract",
    ):
        assert needle in text, needle
    # the order of checkpoint 1: gate, cells, scoring, diagnostics, report
    ck1 = text.split("# Checkpoint 1")[1].split("# Checkpoint 2")[0]
    steps = (
        FT_GATE,
        "ft-es-c1-mgsm-es.yaml --only-cell",
        "--metric broken_words@2",
        "ft_diagnostics.py commits",
        "ft_diagnostics.py argmax-compare",
        "ft_diagnostics.py timing",
        "ft_report.py",
    )
    order = [ck1.index(s) for s in steps]
    assert order == sorted(order), order


# `uv` stub that writes the job's HF_HUB_OFFLINE to the job log
UV_ENV_STUB = """#!/usr/bin/env bash
echo "HF_HUB_OFFLINE=${HF_HUB_OFFLINE-unset}"
exit 0
"""


def test_ft_es_jobs_run_offline_and_other_roots_do_not(repo: Path) -> None:
    """Every ft-es job (GPU and CPU) runs with HF_HUB_OFFLINE=1, so an unattended job never
    downloads the 7.76 GB snapshot; experiments 1 and 2 keep their environment."""
    _ft_repo(repo)
    _write_exec(repo.parent / "bin" / "uv", UV_ENV_STUB)
    ck = _set_ft_checkpoint(repo, 1)
    for name, flags, cmd in (
        ("gate", ["--gpu"], FT_GATE),
        ("report", [], "uv run python scripts/ft_report.py --items a --runs-dir r --out-dir o"),
    ):
        r = _bash(repo, JOB, "start", name, *flags, "--", cmd, **FT)
        assert r.returncode == 0, r.stderr
        assert _bash(repo, JOB, "wait", name, "--max", "20", **FT).returncode == 0
        assert "HF_HUB_OFFLINE=1" in (ck / "jobs" / name / "log").read_text(), name
    for extra, ck_other in (
        ({}, _set_checkpoint(repo)),
        (NEMO, _set_nemo_checkpoint(repo, 1)),
    ):
        r = _bash(repo, JOB, "start", "plain", "--", f"{BENCH} plan x.yaml", **extra)
        assert r.returncode == 0, r.stderr
        assert _bash(repo, JOB, "wait", "plain", "--max", "20", **extra).returncode == 0
        assert "HF_HUB_OFFLINE=unset" in (ck_other / "jobs" / "plain" / "log").read_text()
