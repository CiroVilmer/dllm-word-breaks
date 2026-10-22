"""Shared test helper: a directory link for containment tests."""

import subprocess
import sys
from pathlib import Path

import pytest


def make_directory_link(link: Path, target: Path) -> None:
    """Symlink, or a junction on Windows without symlink rights. Skips when neither works."""
    try:
        link.symlink_to(target, target_is_directory=True)
        return
    except OSError:
        pass
    if sys.platform == "win32":
        done = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True
        )
        if done.returncode == 0:
            return
    pytest.skip("cannot create a directory symlink or junction here")
