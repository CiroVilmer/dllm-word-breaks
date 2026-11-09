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
    bin_dir = tmp_path / "bin"
    _write_exec(bin_dir / "uv", UV_STUB)
    _write_exec(bin_dir / "nvidia-smi", NVIDIA_STUB)
    _write_exec(bin_dir / "claude", CLAUDE_STUB)
    return r


def _env(repo: Path, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("CLAUDECODE", None)
    env.pop("ANTHROPIC_API_KEY", None)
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
        repo, JOB, "start", "good", "--", "uv", "run", "python", "scripts/bench.py", "run", "x.yaml"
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
        ["git", "push"],
        ["curl", "http://x"],
    ]
    for i, cmd in enumerate(refused):
        r = _bash(repo, JOB, "start", f"bad{i}", "--", *cmd)
        assert r.returncode != 0, cmd
    assert len(_runlog(ck)) == n_lines
    assert sorted(p.name for p in (ck / "jobs").iterdir()) == jobs_before
    # the other allowed prefixes
    assert (
        _bash(
            repo, JOB, "start", "gpu-tests", "--gpu", "--", "uv", "run", "pytest", "-m", "gpu"
        ).returncode
        == 0
    )
    assert (ck / "jobs" / "gpu-tests" / "gpu").exists()
    _bash(repo, JOB, "wait", "gpu-tests", "--max", "20")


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
    (ck / "HUMAN_APPROVED").write_text("")
    assert _launch(repo).returncode == 0
    assert (repo / ".worker_state" / "checkpoint").read_text().strip() == "1"
    assert "checkpoint 1; output folder results/comparison-final/checkpoint-1/" in "\n".join(
        _argv(repo)
    )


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
    for i in range(4):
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
    allow, deny = cfg["permissions"]["allow"], cfg["permissions"]["deny"]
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
    for bad in (
        "uv run pytest -m gpu",
        "uv run pytest",
        "uv run pytest tests/gpu",
        "uv run pytest -q tests/gpu",
        "uv run pytest -q tests/unit/../gpu/test_batch_v2_gpu.py",
        "uv run pytest -q tests/unit/test_x.py -m gpu",
        "uv run pytest -q tests/oracle",
        "uv run pytest -q tests/integration",
        "uv run pytest -q tests/oracle/test_other.py",
        "uv run pytest -q tests/integration/test_loop_full.py",
        "uv run pytest tests/integration/test_arms_check_c_other.py -x",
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
