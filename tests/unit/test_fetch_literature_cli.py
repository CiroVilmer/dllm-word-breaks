"""`scripts/fetch_literature.py` has a real CLI: `--help` prints usage and exits 0 without any
download; unknown options are refused."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _script():
    path = Path(__file__).resolve().parents[2] / "scripts" / "fetch_literature.py"
    spec = importlib.util.spec_from_file_location("fetch_literature_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_help_exits_zero_without_downloading(capsys, monkeypatch):
    module = _script()
    monkeypatch.setattr(module, "fetch", lambda *_: pytest.fail("--help must not download"))
    with pytest.raises(SystemExit) as exc:
        module.main(["--help"])
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_unknown_option_is_refused(monkeypatch):
    module = _script()
    monkeypatch.setattr(module, "fetch", lambda *_: pytest.fail("must not download"))
    with pytest.raises(SystemExit) as exc:
        module.main(["--bogus"])
    assert exc.value.code == 2


def test_no_arguments_still_runs_the_download_loop(tmp_path, monkeypatch, capsys):
    module = _script()
    (tmp_path / "papers.txt").write_text("2502.09992 llada.pdf\n", encoding="utf-8")
    monkeypatch.setattr(module, "LIST_FILE", tmp_path / "papers.txt")
    monkeypatch.setattr(module, "PDF_DIR", tmp_path / "pdfs")
    monkeypatch.setattr(module, "fetch", lambda _id: b"%PDF-1.4 fake")
    assert module.main([]) == 0
    assert (tmp_path / "pdfs" / "llada.pdf").read_bytes().startswith(b"%PDF")
    assert "downloaded 1" in capsys.readouterr().out
