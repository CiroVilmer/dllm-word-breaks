"""`trace.manifest.git_info`: dirty means tracked files changed, not untracked output folders."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from dllm_planners.trace.manifest import git_info

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_clean_repo_is_not_dirty(repo):
    info = git_info(repo)
    assert info["dirty"] is False and len(info["sha"]) == 40


def test_untracked_output_folders_do_not_make_it_dirty(repo):
    (repo / "results" / "x").mkdir(parents=True)
    (repo / "results" / "x" / "out.csv").write_text("1\n", encoding="utf-8")
    (repo / "runs").mkdir()
    (repo / "runs" / "r.json").write_text("{}", encoding="utf-8")
    assert git_info(repo)["dirty"] is False


def test_a_modified_or_staged_tracked_file_makes_it_dirty(repo):
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    assert git_info(repo)["dirty"] is True
    _git(repo, "add", "a.txt")
    assert git_info(repo)["dirty"] is True


def test_outside_a_repo_dirty_is_none(tmp_path):
    assert git_info(tmp_path / "missing")["dirty"] is None
