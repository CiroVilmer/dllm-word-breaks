"""Pure pieces of the Nemotron smoke (`analysis/nemotron_smoke.py`): the decision rule, the cut at
the first stop, the stub's id folding, stub sizes, the paired CI, the FLORES+ scorer path, and
the guards of fix round 1 (quality pass, memory pass, quality batch source, exit-code sections,
settings-matched reuse of gzip raw files)."""

import gzip
import json
from pathlib import Path

import pytest

from dllm_planners.analysis import nemotron_smoke as S
from dllm_planners.data.schema import DatasetItem


def cell(includes_zero=True, n=3, n_items=3, n_unscored=0):
    return {
        "paired": {"includes_zero": includes_zero, "n": n},
        "n_items": n_items,
        "n_unscored": n_unscored,
    }


def test_quality_pass_needs_every_item_scored_and_a_ci_with_zero():
    assert S.quality_pass([cell(), cell()])
    assert not S.quality_pass([cell(), cell(includes_zero=None, n=0, n_unscored=3)])
    assert not S.quality_pass([cell(n=2, n_unscored=1)])
    assert not S.quality_pass([cell(includes_zero=False)])
    assert not S.quality_pass([])


def worst(b, decoder, oom=False, cap=True):
    return {"batch_requested": b, "decoder": decoder, "oom": oom, "reached_cap": cap}


def test_memory_pass_needs_no_oom_and_every_row_at_the_cap_in_both_modes():
    rows = [
        worst(16, "pard"),
        worst(16, "ar"),
        worst(32, "pard"),
        worst(32, "ar", cap=False),
        worst(64, "pard", oom=True),
        worst(64, "ar"),
    ]
    assert S.passed_batches(rows, (16, 32, 64)) == [16]
    assert S.passed_batches([], (16,)) == []


def write_section(out, name, data):
    path = out / "sections" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_quality_batch_source_and_refusal(tmp_path):
    cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path, batch_sizes=(16, 32))
    assert S.quality_batch(cfg) == (32, "max(--batch-sizes): the memory section has not run")
    write_section(tmp_path, "memory", {"largest_passed_batch": 16})
    assert S.quality_batch(cfg) == (16, "memory: largest batch that passed")
    write_section(tmp_path, "memory", {"largest_passed_batch": None})
    with pytest.raises(S.NoBatchError, match="no batch size passed"):
        S.quality_batch(cfg)
    write_section(tmp_path, "memory", {"error": "RuntimeError: boom"})
    with pytest.raises(S.NoBatchError, match="memory section failed"):
        S.quality_batch(cfg)
    explicit = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path, quality_batch=8)
    assert S.quality_batch(explicit) == (8, "--quality-batch")


def test_failed_sections_counts_only_this_invocation():
    report = {
        "sections": {
            "parity": {"pass": False},
            "padding": {"pass": True},
            "memory": {"error": "x", "pass": False},
            "agreement": {"pass": None},
        }
    }
    assert S.failed_sections(report, ["padding", "agreement"]) == []
    assert S.failed_sections(report, ["parity", "memory", "padding"]) == ["parity", "memory"]
    assert S.failed_sections(report, ["quality"]) == ["quality"]  # ran but wrote nothing


def test_reuse_only_from_raw_records_with_the_same_settings(tmp_path):
    raw = S.raw_path(tmp_path, "parity")
    raw.parent.mkdir(parents=True)
    with gzip.open(raw, "wt", encoding="utf-8") as fh:
        for item, settings in (("a", "fp-same"), ("b", "fp-other")):
            rec = {"run": "pard/b1", "item_id": item, "gen_ids": [1, 11], "settings": settings}
            fh.write(json.dumps(rec) + "\n")
    smoke = S.Smoke.__new__(S.Smoke)  # only the state `found` reads
    smoke.cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path)
    smoke.runs, smoke._raw, smoke.reuse_log, smoke.settings = {}, {}, [], "fp-same"
    assert smoke.found("pard/b1", ["a", "b"], ("parity",)) == {"a": [1, 11]}
    assert smoke.reuse_log == [
        {"run": "pard/b1", "source": "raw/parity.jsonl.gz", "n": 1, "skipped_other_settings": 1}
    ]
    assert smoke.stored("pard/b1", ["a", "b"], ("parity",)) is None


def agree(pard=(0.5, 0.5), ar=(0.5, 0.5)):
    def mode(p, c):
        return {"padded": {"share_identical": p}, "control": {"share_identical": c}}

    return {"batch": 32, "modes": {"pard": mode(*pard), "ar": mode(*ar)}}


def test_decision_padded_only_when_padding_passes_and_identity_holds_in_both_modes():
    ok = S.decide({"pass": True}, agree(pard=(0.6, 0.5), ar=(0.5, 0.5)))
    assert ok == {"batching": "padded", "batch": 32, "reasons": [], "status": "proposal"}
    bad_pad = S.decide({"pass": False}, agree())
    assert bad_pad["batching"] == "length-bucketed"
    assert bad_pad["reasons"] == ["artificial padding failed (fp32 logit check)"]
    worse = S.decide({"pass": True}, agree(ar=(0.4, 0.5)))
    assert worse["batching"] == "length-bucketed" and worse["reasons"][0].startswith("ar:")
    missing = S.decide(None, None)
    assert missing["batching"] == "length-bucketed" and len(missing["reasons"]) == 2


def test_decision_names_an_errored_padding_section_as_errored_not_failed():
    # run_smoke stores pass: False with the error text when the section raised (ledger Task 10 #7)
    errored = S.decide({"pass": False, "error": "OutOfMemoryError: CUDA out of memory"}, agree())
    assert errored["batching"] == "length-bucketed"
    (reason,) = errored["reasons"]
    assert "errored" in reason and "OutOfMemoryError" in reason and "failed" not in reason


def test_fingerprint_changes_with_uncommitted_code(tmp_path, monkeypatch):
    from types import SimpleNamespace

    cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path)
    loaded = SimpleNamespace(revision="r", stub=True, dtype="bf16")
    clean = {"git_sha": "abc", "git_dirty": False, "git_diff_sha": None}
    patched = {"git_sha": "abc", "git_dirty": True, "git_diff_sha": "1234567890ab"}
    patched_again = {"git_sha": "abc", "git_dirty": True, "git_diff_sha": "ba0987654321"}

    def fingerprint(state):
        monkeypatch.setattr(S, "code_state", lambda: state)
        return S.settings_fingerprint(cfg, loaded)

    # the same SHA with a dirty tree is not the clean SHA, and two different patches differ
    assert fingerprint(clean) == fingerprint(clean)
    assert len({fingerprint(clean), fingerprint(patched), fingerprint(patched_again)}) == 3


def test_code_state_reads_sha_dirty_flag_and_diff_hash():
    state = S.code_state()
    assert set(state) == {"git_sha", "git_dirty", "git_diff_sha"}
    # a clean tree has no diff to hash; a dirty one has
    assert (state["git_diff_sha"] is None) == (not state["git_dirty"])


def test_saturation_runs_flores_at_the_flores_budget_and_mgsm_at_the_smoke_budget(
    tmp_path, monkeypatch
):
    """The FLORES specs use 128 new tokens, MGSM 512: the saturation cells follow their spec, the
    section records it per cell, and a FLORES run name carries the budget so a 512 run is never
    reused for it (final review A, Minor 5)."""
    from types import SimpleNamespace

    item = lambda name: DatasetItem(  # noqa: E731
        id=name, lang="es", text="t", chat=True, source="s", license="l", author="a"
    )
    smoke = S.Smoke.__new__(S.Smoke)
    smoke.cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path)  # 512 and 128 by default
    smoke.pools = {"mgsm": [item("mgsm-es-0")], "flores": [item("flores-es-0")]}
    calls = []

    class FakeRun:
        rows = {"x": SimpleNamespace(n_generated=7, stopped_by="length")}
        n_calls = 1

        def gens(self):
            return {"x": [1]}

    def fake_batched(decoder, items, batches, *, run, section, max_new_tokens=None, **_):
        calls.append((run, max_new_tokens))
        return FakeRun()

    smoke.batched = fake_batched
    smoke.scorer = lambda by_id, texts: {"metric": "fake", "corpus": 0.0}
    monkeypatch.setattr(S, "read_section", lambda cfg, name: None)
    monkeypatch.setattr(S, "decide", lambda padding, agree: {"batching": "padded", "batch": 4})
    monkeypatch.setattr(S, "pick", lambda pool, lang, n: list(pool))
    monkeypatch.setattr(S, "canonical", lambda s, items, b: [[i.id for i in items]])
    monkeypatch.setattr(S, "_texts", lambda s, gens, d: {})
    out = S.section_saturation(smoke)
    budgets = {c["dataset"]: c["max_new_tokens"] for c in out["cells"] if "skipped" not in c}
    assert budgets == {"mgsm": 512, "flores": 128}
    assert out["flores_max_new_tokens"] == 128 and out["max_new_tokens"] == 512
    flores_runs = [(r, m) for r, m in calls if "sat-flores" in r]
    assert flores_runs and all(r.endswith("-t128") and m == 128 for r, m in flores_runs)
    assert all(m == 512 and "-t" not in r.rsplit("/", 1)[1] for r, m in calls if "sat-mgsm" in r)
    assert "128 on FLORES+" in "\n".join(S._md_saturation(out))


def test_until_stop_keeps_the_first_stop_and_nothing_after():
    assert S.until_stop([5, 6, 11, 7, 11], (11,)) == [5, 6, 11]
    assert S.until_stop([5, 6], (11,)) == [5, 6]


def test_fold_maps_into_the_tiny_vocabulary():
    folded = S._fold([0, 11, 100, 511, 512, 131071])
    assert folded[:4] == [0, 11, 100, 511]
    assert all(200 <= x < S.STUB_VOCAB for x in folded[4:])


def test_stub_sizes_yield_to_explicit_flags():
    cfg = S.SmokeConfig(out_dir=Path("x"), datasets_dir=Path("d"))
    stub = S.stub_config(cfg, n_quality=7)
    assert stub.stub and stub.batch_sizes == (2, 4) and stub.max_new_tokens == 64
    assert stub.n_quality == cfg.n_quality  # explicit: left for the caller to set


def test_paired_ci_includes_zero_for_no_difference_and_excludes_it_for_a_shift():
    zero = S.paired_ci({f"i{k}": 0.0 for k in range(20)}, seed=0)
    assert zero["mean"] == 0 and zero["ci95"] == [0.0, 0.0] and zero["includes_zero"]
    shift = S.paired_ci({f"i{k}": 1.0 for k in range(20)}, seed=0)
    assert shift["includes_zero"] is False
    assert S.paired_ci({}, seed=0)["includes_zero"] is None


def test_bench_scorer_flores_path_gives_corpus_chrf():
    pytest.importorskip("sacrebleu")
    items = {
        f"flores-es-{k:04d}": DatasetItem(
            id=f"flores-es-{k:04d}",
            lang="es",
            text="Translate",
            source="test",
            license="test",
            author="test",
            reference=ref,
        )
        for k, ref in enumerate(["El gato duerme.", "La casa es grande."])
    }
    texts = dict(zip(items, ["El gato duerme.", "Una casa\nextra"], strict=True))
    out = S.bench_scorer(items, texts)
    assert out["metric"] == "chrf++,corpus"
    assert out["per_item"]["flores-es-0000"] == pytest.approx(100.0)
    assert 0 < out["corpus"] < 100


def bare_smoke(tmp_path, settings="fp-same"):
    smoke = S.Smoke.__new__(S.Smoke)  # only the state `found` reads
    smoke.cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path)
    smoke.runs, smoke._raw, smoke.reuse_log, smoke.settings = {}, {}, [], settings
    return smoke


@pytest.mark.parametrize("damage", ["truncated", "not-gzip", "cut-json-line"])
def test_damaged_raw_file_gives_no_reuse_and_is_logged(tmp_path, damage):
    raw = S.raw_path(tmp_path, "parity")
    raw.parent.mkdir(parents=True)
    lines = [
        json.dumps({"run": "pard/b1", "item_id": i, "gen_ids": [1], "settings": "fp-same"})
        for i in ("a", "b")
    ]
    if damage == "cut-json-line":
        payload = gzip.compress(("\n".join(lines) + "\n" + lines[0][:20]).encode())
    else:
        payload = gzip.compress(("\n".join(lines) + "\n").encode())
        payload = payload[: len(payload) // 2] if damage == "truncated" else b"plain" + payload
    raw.write_bytes(payload)
    smoke = bare_smoke(tmp_path)
    assert smoke.found("pard/b1", ["a", "b"], ("parity",)) == {}
    (entry,) = smoke.reuse_log
    assert entry["n"] == 0 and entry["source"] == "raw/parity.jsonl.gz" and entry["unreadable"]


def test_full_precision_casts_and_restores_dtypes_and_tf32_flags():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(4, 4).to(torch.bfloat16)
    model.register_buffer("scale", torch.ones(2, dtype=torch.float32))
    model.register_buffer("steps", torch.zeros(2, dtype=torch.long))
    weight = model.weight.detach().clone()
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    with pytest.raises(RuntimeError, match="boom"), S.full_precision(model) as rec:
        assert model.weight.dtype == torch.float32 and model.steps.dtype == torch.long
        assert rec["during"]["matmul_allow_tf32"] is False
        assert rec["during"]["cudnn_allow_tf32"] is False
        assert rec["tensors_cast_to_fp32"] == 2  # weight and bias; fp32 and int buffers kept
        raise RuntimeError("boom")
    assert model.weight.dtype == torch.bfloat16 and model.bias.dtype == torch.bfloat16
    assert model.scale.dtype == torch.float32 and model.steps.dtype == torch.long
    assert torch.equal(model.weight, weight)  # bf16 -> fp32 -> bf16 is exact
    assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == flags
