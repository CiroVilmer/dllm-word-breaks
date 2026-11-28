"""`scripts/nemotron_smoke.py --stub` end to end on CPU: the tiny random-weight model from the
REAL remote code of the pinned revision (config, code and tokenizer from the local HF cache; no
weights), every section, both report files; then a re-run of one section rewrites only that
section's file and rebuilds the reports from every section file present.

The scorer is a stand-in (every item scores 0) so the test needs neither lm-eval's datasets nor
time; `bench_scorer` itself is checked in tests/unit/test_nemotron_smoke.py (FLORES+ path) and by
the manual stub run. FLORES+ is gated and absent from a fresh clone, so its saturation cells are
skipped here (the stub's documented behaviour).
"""

import importlib.util
import json
from pathlib import Path

import pytest

from dllm_planners.analysis.nemotron_smoke import SECTIONS

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "nemotron_smoke.py"


def _cli():
    spec = importlib.util.spec_from_file_location("nemotron_smoke_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_scorer(items, texts):
    return {"metric": "fake", "per_item": dict.fromkeys(texts, 0.0), "corpus": 0.0}


@pytest.fixture(scope="module")
def stub_ready():
    transformers = pytest.importorskip("transformers")
    from dllm_planners.models.registry import get_entry

    entry = get_entry("nemotron-labs-diffusion-3b")
    try:
        transformers.AutoConfig.from_pretrained(
            entry["hf_id"], revision=entry["revision"], trust_remote_code=True,
            local_files_only=True,
        )  # fmt: skip
        transformers.AutoTokenizer.from_pretrained(
            entry["hf_id"], revision=entry["revision"], local_files_only=True
        )
    except OSError as err:
        pytest.skip(f"Nemotron config/tokenizer not in the local HF cache: {err}")


def test_stub_runs_every_section_and_rebuilds_on_partial_rerun(stub_ready, tmp_path):
    cli = _cli()
    out = tmp_path / "smoke"
    argv = ["--stub", "--out-dir", str(out), "--datasets-dir", str(ROOT / "datasets")]
    assert cli.main(argv, scorer=fake_scorer) == 0

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    md = (out / "report.md").read_text(encoding="utf-8")
    assert set(report["sections"]) == set(SECTIONS)
    assert report["missing_sections"] == []
    for name in SECTIONS:
        sec = report["sections"][name]
        assert "error" not in sec, (name, sec.get("error"), sec.get("traceback"))
        assert sec["wall_s"] >= 0 and sec["seed"] == 0 and sec["stub"] is True
        assert (out / "sections" / f"{name}.json").exists()
        assert (out / "raw" / f"{name}.jsonl.gz").exists()
    env = report["environment"]
    assert env["stub"] is True and env["seed"] == 0 and env["revision"]
    assert "sha" in env["git"] and "dirty" in env["git"]

    # parity on the real remote code: our loop vs generate / ar_generate, batched B = 1 vs loop
    parity = report["sections"]["parity"]
    assert parity["n"] == 4 and parity["pass"] is True
    padding = report["sections"]["padding"]
    assert padding["pass"] is True and padding["n_rows"] == 2 * 3
    memory = report["sections"]["memory"]
    assert memory["cuda"] is False and memory["largest_passed_batch"] == 4
    assert all(r["peak_allocated_gib"] is None for r in memory["worst_case"])
    assert all(r["reached_cap"] for r in memory["worst_case"])  # the stop set never fires
    assert report["sections"]["quality"]["batch"] == 4
    agreement = report["sections"]["agreement"]
    assert set(agreement["modes"]) == {"pard", "ar"}
    assert agreement["decision"]["status"] == "proposal"
    sat = report["sections"]["saturation"]["cells"]
    assert len(sat) == 10
    assert all("skipped" in c for c in sat if c["dataset"] == "flores") or all(
        "skipped" not in c for c in sat
    )
    for title in ("Parity", "Artificial padding", "Memory", "Quality", "Agreement", "Saturation"):
        assert title in md
    assert "Proposal (awaiting Ciro's approval)" in md
    assert "HUMAN_APPROVED" not in md and "HUMAN_APPROVED" not in json.dumps(report)

    # mark two section files; re-running only `padding` rewrites padding and keeps parity
    for name in ("parity", "padding"):
        path = out / "sections" / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["marker"] = "before-rerun"
        path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main([*argv, "--sections", "padding"], scorer=fake_scorer) == 0
    parity_file = json.loads((out / "sections" / "parity.json").read_text(encoding="utf-8"))
    padding_file = json.loads((out / "sections" / "padding.json").read_text(encoding="utf-8"))
    assert parity_file["marker"] == "before-rerun"
    assert "marker" not in padding_file and padding_file["pass"] is True
    rebuilt = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert set(rebuilt["sections"]) == set(SECTIONS)
    assert rebuilt["sections"]["parity"]["marker"] == "before-rerun"
    assert "marker" not in rebuilt["sections"]["padding"]
    assert set(rebuilt["planned_decodes_last_run"]) == {"padding"}

    # padding: the pass delta is against the same masked kernel; the kernel effect is reported
    for key in ("worst_fp32", "worst_model_dtype"):
        assert set(padding_file[key]) >= {"ar_encoder", "kernel_ar_encoder", "vs_stock_ar_encoder"}
    assert all(padding_file["worst_fp32"][k] <= 1e-2 for k in ("ar_encoder", "diffusion_block"))
    assert padding_file["fp32_precision"]["during"]["matmul_allow_tf32"] is False
    assert padding_file["decode_identity_informational"] is True
    # in-process reuse: the quality section's B = 1 outputs come partly from parity
    quality_reuse = report["sections"]["quality"]["reused_from"]
    assert any(r["source"] == "this process" and r["n"] > 0 for r in quality_reuse)
    assert report["sections"]["agreement"]["pass"] is None  # informational: the decision

    # a new process reuses the B = 1 outputs from the gzip raw files (same settings) ...
    assert cli.main([*argv, "--sections", "agreement"], scorer=fake_scorer) == 0
    agree = json.loads((out / "sections" / "agreement.json").read_text(encoding="utf-8"))
    sources = {r["source"] for r in agree["reused_from"] if r["n"] > 0}
    assert sources & {"raw/parity.jsonl.gz", "raw/quality.jsonl.gz"}
    # ... and never across settings: another max_new_tokens skips them and decodes afresh
    # (--quality-batch: the memory section, made with 64 tokens, is stale for a 32-token run and
    # would no longer give the batch)
    other = [*argv, "--sections", "agreement", "--max-new-tokens", "32", "--quality-batch", "4"]
    assert cli.main(other, scorer=fake_scorer) == 0
    agree = json.loads((out / "sections" / "agreement.json").read_text(encoding="utf-8"))
    from_raw = [r for r in agree["reused_from"] if r["source"].startswith("raw/")]
    assert from_raw and all(r["n"] == 0 and r["skipped_other_settings"] > 0 for r in from_raw)
    # the sections of the 64-token run are stale next to it: flagged, out of the report and the
    # decision (Codex finding 1), not mixed in
    stale_report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert set(stale_report["sections"]) == {"agreement"}
    assert set(stale_report["stale_sections"]) == set(SECTIONS) - {"agreement"}
    assert "max_new_tokens" in stale_report["stale_sections"]["parity"]["mismatch"]
    assert any("stale" in r for r in stale_report["proposal"]["reasons"])
    assert "Stale sections" in (out / "report.md").read_text(encoding="utf-8")


def test_a_memory_rerun_at_a_smaller_batch_stales_the_saved_proposal(stub_ready, tmp_path):
    cli = _cli()
    out = tmp_path / "smoke"
    argv = ["--stub", "--out-dir", str(out), "--datasets-dir", str(ROOT / "datasets")]
    sections = "padding,memory,quality,agreement"
    assert cli.main([*argv, "--sections", sections], scorer=fake_scorer) == 0
    first = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert first["sections"]["agreement"]["batch"] == 4 and first["proposal"]["batch"] == 4
    assert first["stale_sections"] == {}
    # the capacity measured now is smaller: only B = 2 is tried (Codex recheck, finding 2)
    assert cli.main([*argv, "--sections", "memory", "--batch-sizes", "2"], scorer=fake_scorer) == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["sections"]["memory"]["largest_passed_batch"] == 2
    assert set(report["stale_sections"]) == {"quality", "agreement"}
    assert report["stale_sections"]["agreement"]["mismatch"]["batch"]["saved"] == 4
    assert report["proposal"]["batch"] is None  # not the stale 4
    assert any("agreement section is stale" in r for r in report["proposal"]["reasons"])
    # rerunning the dependents follows the new capacity and the report is whole again
    assert cli.main([*argv, "--sections", "quality,agreement"], scorer=fake_scorer) == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["stale_sections"] == {}
    assert report["sections"]["agreement"]["batch"] == 2 and report["proposal"]["batch"] == 2
