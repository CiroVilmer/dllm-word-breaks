"""scripts/annotation_sheet.py main(): fresh draw, top-up and the no-rows refusal, over
`broken_words@2` rows written under a tmp results dir (no scorer, no model)."""

import csv
import importlib.util
import json
from pathlib import Path

import yaml

from dllm_planners.bench.spec import expand, load_spec
from dllm_planners.metrics.base import metrics_dir, write_rows
from dllm_planners.metrics.broken_words_v2 import SCORER, WORDS_STAMP

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "annotation_sheet.py"


def load_main():
    spec = importlib.util.spec_from_file_location("annotation_sheet_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def make_spec(tmp_path, name):
    dataset = tmp_path / f"{name}.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "i0",
                "lang": "es",
                "text": "Prompt.",
                "chat": True,
                "source": "t",
                "license": "CC0",
                "author": "t",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    body = {
        "name": name,
        "dataset": str(dataset),
        "max_new_tokens": 64,
        "seeds": [0],
        "cells": [
            {
                "model": "qwen3-0.6b-mdlm",
                "block_size": 32,
                "rate": {"kind": "steps_fraction", "values": [1]},
            }
        ],
    }
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def write_words(tmp_path, results, name, n_broken, n_clean):
    path = make_spec(tmp_path, name)
    spec = load_spec(path)
    (cell,) = expand(spec)
    rows = []
    for i in range(n_broken + n_clean):
        broken = i < n_broken
        rows.append(
            {
                "kind": "word",
                "lang": "es",
                "skip": None,
                "words": WORDS_STAMP,
                "experiment": name,
                "run_id": cell.run_id,
                "cell_id": cell.cell_id,
                "model": "qwen3-0.6b-mdlm",
                "setting": "s1",
                "seed": 0,
                "sample_id": "i0",
                "position": i,
                "word": f"{name}{i}",
                "context": f"c [[{name}{i}]]",
                "multi_token": True,
                "by_tau": {
                    "1.5": {
                        "broken": broken,
                        "subtype": "non_word" if broken else None,
                        "foreign": False,
                    }
                },
            }
        )
    write_rows(metrics_dir(name, results) / SCORER / f"{cell.run_id}.jsonl", rows)
    return path


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def test_fresh_draw_top_up_and_no_rows(tmp_path, capsys):
    main = load_main()
    results, out = tmp_path / "results", tmp_path / "out"
    a = write_words(tmp_path, results, "expa", 30, 60)
    b = write_words(tmp_path, results, "expb", 20, 0)
    args = ["--lang", "es", "--out-dir", str(out), "--results-dir", str(results)]
    assert main(["--specs", str(a), *args]) == 0
    assert "SHORTFALL lang=es flagged_requested=100 flagged_available=30 missing=70" in (
        capsys.readouterr().out
    )
    first = read(out / "annotation-es.csv")
    assert len(first) == 30 + 50
    assert main(["--specs", str(b), "--top-up", *args]) == 0
    second_run = read(out / "annotation-es.csv")
    assert second_run[: len(first)] == first
    assert len(second_run) == 80 + 20
    assert "flagged_available=50 missing=50" in (out / "annotation-es-SHORTFALL.txt").read_text(
        "utf-8"
    )
    empty = write_words(tmp_path, results, "expc", 0, 0)
    assert main(["--specs", str(empty), *args]) == 1
    assert "no broken_words@2 rows" in capsys.readouterr().err
