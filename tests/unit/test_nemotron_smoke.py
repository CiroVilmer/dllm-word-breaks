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
    smoke = bare_smoke(tmp_path)
    with gzip.open(raw, "wt", encoding="utf-8") as fh:
        for item, settings in (("a", "fp-same"), ("b", "fp-other")):
            rec = {"run": "pard/b1", "item_id": item, "gen_ids": [1, 11], "settings": settings,
                   "prompt_sha": smoke.prompt_sha(item)}  # fmt: skip
            fh.write(json.dumps(rec) + "\n")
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


def ds_item(item_id):
    return DatasetItem(
        id=item_id, lang="es", text="t", chat=True, source="s", license="l", author="a"
    )  # fmt: skip


def bare_smoke(tmp_path, settings="fp-same", ids=("a", "b", "c", "z")):
    smoke = S.Smoke.__new__(S.Smoke)  # only the state `found` reads
    smoke.cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path)
    smoke.runs, smoke._raw, smoke.reuse_log, smoke.settings = {}, {}, [], settings
    smoke.items = {i: ds_item(i) for i in ids}
    smoke._prompts = {i: [1, ord(i[0])] for i in ids}  # one encoded prompt per item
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


# --- Codex finding 1: sections of different runs are not mixed -------------------------------

DATASETS = {"mgsm": "aaa", "flores": "bbb"}


def env_of(stub=False, **over):
    env = {
        "stub": stub,
        "revision": "rev1",
        "dtype": "bfloat16" if not stub else "float32",
        "max_new_tokens": 512,
        "datasets": dict(DATASETS),
        "git": {"sha": "abc12345", "dirty": False},
        "seed": 0,
        "model": S.DLLM_KEY,
    }
    env.update(over)
    return env


def saved(env, sha="abc12345", dirty=False, **extra):
    """A section file as `run_smoke` writes it (the fields the report logic reads)."""
    prov = {
        "stub": env["stub"],
        "revision": env["revision"],
        "dtype": env["dtype"],
        "max_new_tokens": env["max_new_tokens"],
        "flores_max_new_tokens": 128,
        "datasets": dict(env["datasets"]),
    }
    return {
        "wall_s": 1.0,
        "stub": env["stub"],
        "git_sha": sha,
        "git_dirty": dirty,
        "provenance": prov,
        **extra,
    }


@pytest.fixture
def plain_md(monkeypatch):
    """The synthetic sections below carry no section data: render each as an empty body."""
    monkeypatch.setattr(S, "MD_SECTIONS", {n: (n.title(), lambda sec: []) for n in S.SECTIONS})


def test_a_stub_section_is_stale_next_to_a_real_run_and_leaves_the_decision(tmp_path, plain_md):
    cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path)
    stub_env, real_env = env_of(stub=True), env_of(stub=False)
    # a CPU stub left a passing padding section and a memory section with B = 4
    write_section(tmp_path, "padding", saved(stub_env, pass_=True, **{"pass": True}))
    write_section(tmp_path, "memory", saved(stub_env, largest_passed_batch=4, **{"pass": True}))
    # a GPU parity-only run in the same out dir
    write_section(tmp_path, "parity", saved(real_env, **{"pass": True}))
    logs = []
    report = S.build_reports(cfg, real_env, log=logs.append)
    assert set(report["sections"]) == {"parity"}
    assert set(report["stale_sections"]) == {"padding", "memory"}
    assert "stub" in report["stale_sections"]["padding"]["mismatch"]
    assert report["missing_sections"] == ["quality", "agreement", "saturation"]
    # the stub's passing padding is not used for the proposal
    reasons = report["proposal"]["reasons"]
    assert any("padding section is stale" in r for r in reasons), reasons
    assert report["proposal"]["batching"] == "length-bucketed"
    assert any("stale" in line and "padding" in line for line in logs)
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Stale sections" in md and "rerun with `--sections padding`" in md


def test_each_settings_mismatch_marks_a_section_stale():
    cur = S.provenance(S.SmokeConfig(out_dir=Path("x"), datasets_dir=Path("d")), env_of())
    base = saved(env_of())
    assert S.provenance_mismatch(base, "quality", cur) == {}
    for key, value in (
        ("revision", "rev2"),
        ("dtype", "float32"),
        ("max_new_tokens", 64),
        ("datasets", {"mgsm": "zzz", "flores": "bbb"}),
        ("stub", True),
    ):
        other = saved(env_of(**{"dtype": "bfloat16", key: value}))
        assert list(S.provenance_mismatch(other, "quality", cur)) == [key], key
    # the FLORES+ budget matters only to the section that uses it
    other = saved(env_of())
    other["provenance"]["flores_max_new_tokens"] = 64
    assert S.provenance_mismatch(other, "quality", cur) == {}
    assert list(S.provenance_mismatch(other, "saturation", cur)) == ["flores_max_new_tokens"]
    # a section file from before provenance was stored: only its stub flag is known
    legacy = {"stub": True, "git_sha": "x"}
    assert list(S.provenance_mismatch(legacy, "memory", cur)) == ["stub"]


def test_a_different_commit_alone_is_not_a_mismatch_but_is_listed_and_warned(tmp_path, plain_md):
    cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path)
    env = env_of()
    write_section(tmp_path, "parity", saved(env, sha="aaaaaaaa1", **{"pass": True}))
    write_section(tmp_path, "padding", saved(env, sha="bbbbbbbb2", dirty=True, **{"pass": True}))
    logs = []
    report = S.build_reports(cfg, env, log=logs.append)
    assert set(report["sections"]) == {"parity", "padding"} and report["stale_sections"] == {}
    assert report["section_code"] == {
        "parity": {"git_sha": "aaaaaaaa1", "git_dirty": False},
        "padding": {"git_sha": "bbbbbbbb2", "git_dirty": True},
    }
    assert report["code_warning"] and "parity=aaaaaaaa" in report["code_warning"]
    assert any(line.startswith("[warn] sections ran at different commits") for line in logs)
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "WARNING: sections ran at different commits" in md and "bbbbbbbb2" in md
    # the same commit everywhere: no warning
    write_section(tmp_path, "padding", saved(env, sha="aaaaaaaa1", **{"pass": True}))
    logs.clear()
    assert S.build_reports(cfg, env, log=logs.append)["code_warning"] is None and not logs


def test_dependent_sections_ignore_a_stale_section(tmp_path):
    cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path, batch_sizes=(16, 32))
    real = env_of()
    cur = S.provenance(cfg, real)
    write_section(tmp_path, "memory", saved(env_of(stub=True), largest_passed_batch=4))
    # quality's batch must not come from a stub's memory section ...
    with pytest.raises(S.NoBatchError, match="memory section in this out dir is stale"):
        S.quality_batch(cfg, cur)
    assert S.quality_batch(cfg)[0] == 4  # (no provenance given: read as it is, as before)
    assert S.quality_batch(S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path,
                                         quality_batch=8), cur)[0] == 8  # fmt: skip
    # ... and a fresh one is used
    write_section(tmp_path, "memory", saved(real, largest_passed_batch=16))
    assert S.quality_batch(cfg, cur) == (16, "memory: largest batch that passed")
    # read_fresh: (section, None) fresh, (None, mismatch) stale, (None, None) absent
    smoke = S.Smoke.__new__(S.Smoke)
    smoke.cfg, smoke.provenance = cfg, cur
    assert S.read_fresh(smoke, "memory")[1] is None
    write_section(tmp_path, "quality", saved(env_of(max_new_tokens=64), batch=4))
    sec, mismatch = S.read_fresh(smoke, "quality")
    assert sec is None and list(mismatch) == ["max_new_tokens"]
    assert S.read_fresh(smoke, "agreement") == (None, None)


def test_decision_names_a_stale_section():
    stale = {"stale": "stub: saved True, now False"}
    d = S.decide(stale, stale)
    assert d["batching"] == "length-bucketed" and d["batch"] is None
    assert [r.split(" (")[0] for r in d["reasons"]] == [
        "the padding section is stale",
        "the agreement section is stale",
    ]


def test_padding_report_states_why_bf16_deltas_are_not_a_gate():
    # Codex finding 2 (a lead ruling, not changed): the bf16 deltas are reported, never judged
    deltas = dict.fromkeys(S.DELTA_KEYS, 0.1) | {f"kernel_{k}": 0.1 for k in S.DELTA_KEYS}
    sec = {
        "worst_fp32": deltas,
        "worst_model_dtype": deltas,
        "tolerance_fp32": S.PAD_LOGIT_TOL_FP32,
        "n_identical_decodes": {"pard": 1, "ar": 1},
        "model_dtype": "bfloat16",
        "n_prompts": 1,
        "pad_lengths": [1],
        "n_rows": 1,
        "logits_pass": True,
    }
    text = "\n".join(S._md_padding(sec))
    assert "not a gate" in text and "cannot tell noise from a leak" in text


# --- Codex finding 4: the control has the padded batches' realized sizes ---------------------


def sized_smoke(tmp_path, n, length_of):
    smoke = S.Smoke.__new__(S.Smoke)
    smoke.cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path)
    smoke.pools = {}
    items = [
        DatasetItem(
            id=f"i{k:03d}", lang="es", text="t", chat=True, source="s", license="l", author="a"
        )  # fmt: skip
        for k in range(n)
    ]
    smoke._prompts = {i.id: [7] * length_of(k) for k, i in enumerate(items)}
    smoke.runs, smoke._raw, smoke.reuse_log, smoke.settings = {}, {}, [], "fp"
    return smoke, items


def test_control_batches_match_the_realized_sizes_of_the_padded_batches(tmp_path):
    # 48 items at B = 32: canonical batching gives a batch of 32 and a last one of 16
    smoke, items = sized_smoke(tmp_path, 48, lambda k: 10 + k % 6)
    padded = S.canonical(smoke, items, 32)
    assert sorted(len(b) for b in padded) == [16, 32]
    size_of = {i: len(b) for b in padded for i in b}
    batches, fills, _ = S.control_batches(smoke, items, 32, padded)
    covered = {i for b in batches for i in b}
    assert covered == {i.id for i in items}  # every target is in a control batch
    for ids in batches:
        targets = [i for i in ids if i in size_of]
        # one prompt length per batch (no padding), and the size of its targets' padded batch
        assert len({len(smoke._prompts[i]) for i in ids}) == 1
        assert {size_of[i] for i in targets} == {len(ids)}
    assert {f["size"] for f in fills} == {16, 32}
    # without the padded batches every control batch is B rows, as before
    old, _, _ = S.control_batches(smoke, items, 32)
    assert {len(b) for b in old} == {32}


def test_reuse_needs_the_same_batch_composition(tmp_path):
    smoke = bare_smoke(tmp_path, settings="fp")
    old_batch, new_batch = ["a", "b"], ["a", "c"]
    raw = S.raw_path(tmp_path, "memory")
    raw.parent.mkdir(parents=True)
    sig, size = S.batch_sig(old_batch), len(old_batch)
    with gzip.open(raw, "wt", encoding="utf-8") as fh:
        for item in ("a", "b"):
            rec = {
                "run": "pard/padded/b2/agreement",
                "item_id": item,
                "gen_ids": [1],
                "settings": "fp",
                "prompt_sha": smoke.prompt_sha(item),
                "batch_sig": sig,
                "batch_size": size,
            }
            fh.write(json.dumps(rec) + "\n")
        old = {"run": "pard/padded/b2/agreement", "item_id": "z", "gen_ids": [1], "settings": "fp",
               "prompt_sha": smoke.prompt_sha("z")}  # fmt: skip
        fh.write(json.dumps(old) + "\n")  # an older record: no batch fields
    run = "pard/padded/b2/agreement"
    assert smoke.found(run, ["a", "b"], ("memory",), [old_batch]) == {"a": [1], "b": [1]}
    smoke.reuse_log = []
    # another composition (even the same size) or no batch record: not reused
    assert smoke.found(run, ["a", "b"], ("memory",), [["a", "c"], ["b", "d"]]) == {}
    assert smoke.stored(run, ["a", "c"], ("memory",), [new_batch]) is None
    assert smoke.found(run, ["z"], ("memory",), [["z"]]) == {}
    assert smoke.reuse_log[0]["skipped_other_batch"] == 2
    # a different realized size (the same ids alone) is another batch too
    assert smoke.found(run, ["a"], ("memory",), [["a"]]) == {}
    # without `batches` the lookup is the one of settings only, as before
    assert set(smoke.found(run, ["a", "b", "z"], ("memory",))) == {"a", "b", "z"}


# --- Codex recheck 1: raw outputs are reused only for the prompt they were decoded from ------


def test_raw_outputs_are_not_reused_for_a_revised_prompt_or_without_prompt_evidence(tmp_path):
    old = bare_smoke(tmp_path)
    raw = S.raw_path(tmp_path, "parity")
    raw.parent.mkdir(parents=True)
    # write through `write_raw`: it stamps the encoded prompt's hash on every record of an item
    old.open_raw("parity")
    old.write_raw("parity", {"run": "pard/b1", "item_id": "a", "gen_ids": [1, 11]})
    old.write_raw("parity", {"run": "pard/b1", "item_id": "b", "gen_ids": [2, 11]})
    old.close_raw("parity")
    assert old.found("pard/b1", ["a", "b"], ("parity",)) == {"a": [1, 11], "b": [2, 11]}
    # a revised dataset: the same item id now encodes to another prompt
    new = bare_smoke(tmp_path)
    new._prompts["a"] = [1, 999]
    assert new.found("pard/b1", ["a", "b"], ("parity",)) == {"b": [2, 11]}
    assert new.reuse_log[0]["skipped_other_settings"] == 1
    # a record with no prompt evidence (an older raw file) is rejected too
    with gzip.open(raw, "wt", encoding="utf-8") as fh:
        rec = {"run": "pard/b1", "item_id": "c", "gen_ids": [3], "settings": "fp-same"}
        fh.write(json.dumps(rec) + "\n")
    assert bare_smoke(tmp_path).found("pard/b1", ["c"], ("parity",)) == {}


def test_b1_decodes_again_for_a_revised_prompt(tmp_path):
    class Dec:
        calls: list[list[int]] = []

        def loop(self, decoder, prompt):
            self.calls.append(list(prompt))
            raise RuntimeError("decoded")

        def stop_ids(self, decoder):
            return [0]

    old = bare_smoke(tmp_path)
    old.open_raw("parity")
    old.write_raw("parity", {"run": "pard/b1", "item_id": "a", "gen_ids": [1, 11]})
    old.close_raw("parity")
    new = bare_smoke(tmp_path)
    new.dec = Dec()
    assert new.b1("pard", [ds_item("a")], "quality") == {"a": [1, 11]}  # same prompt: reused
    assert Dec.calls == []
    new._prompts["a"] = [1, 999]  # the prompt changed under the same id: no reuse, so it decodes
    with pytest.raises(RuntimeError, match="decoded"):
        new.b1("pard", [ds_item("a")], "quality")
    assert Dec.calls == [[1, 999]]


# --- Codex recheck 2: a saved batch must still follow from the current capacity --------------


def batch_section(env, batch, source, **extra):
    return saved(env, batch=batch, batch_source=source, **extra)


def test_capacity_mismatch_rules():
    mem = {"largest_passed_batch": 64}
    present = {"memory": mem}
    cm = S.capacity_mismatch
    assert cm("quality", {"batch": 64, "batch_source": S.SRC_MEMORY}, present) == {}
    assert list(
        cm(
            "quality",
            {"batch": 64, "batch_source": S.SRC_MEMORY},
            {"memory": {"largest_passed_batch": 16}},
        )
    ) == ["batch"]
    assert list(cm("quality", {"batch": 64, "batch_source": S.SRC_MEMORY}, {})) == ["batch"]
    assert list(
        cm("quality", {"batch": 64, "batch_source": S.SRC_MEMORY}, {"memory": {"error": "x"}})
    ) == ["batch"]
    assert cm("quality", {"batch": 8, "batch_source": "--quality-batch"}, {}) == {}
    assert cm("quality", {"batch": 64, "batch_source": S.SRC_NO_MEMORY}, {}) == {}
    assert list(cm("quality", {"batch": 64, "batch_source": S.SRC_NO_MEMORY}, present)) == ["batch"]
    # the provenance field is required: a section file from before it was stored is stale
    assert list(cm("quality", {"batch": 64}, present)) == ["batch_source"]
    assert list(cm("agreement", {"batch": 64, "batch_source": "somewhere"}, present)) == [
        "batch_source"
    ]
    # agreement follows the quality section, saturation the agreement
    q = {"quality": {"batch": 64}}
    assert cm("agreement", {"batch": 64, "batch_source": S.SRC_QUALITY}, q) == {}
    assert list(cm("agreement", {"batch": 16, "batch_source": S.SRC_QUALITY}, q)) == ["batch"]
    assert list(cm("agreement", {"batch": 64, "batch_source": S.SRC_QUALITY}, {})) == ["batch"]
    a = {"agreement": {"batch": 64}}
    assert cm("saturation", {"batch": 64, "batch_source": S.SRC_AGREEMENT}, a) == {}
    assert list(cm("saturation", {"batch": 64, "batch_source": S.SRC_AGREEMENT}, {})) == ["batch"]
    # sections without a batch, and errored ones, are not checked
    assert cm("memory", {"batch": 1}, {}) == {} and cm("quality", {"error": "x"}, {}) == {}


def test_a_memory_rerun_at_a_smaller_batch_makes_the_proposal_stale(tmp_path, plain_md):
    cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path)
    env = env_of()
    modes = {d: {"padded": {"share_identical": 1.0}, "control": {"share_identical": 1.0}}
             for d in ("pard", "ar")}  # fmt: skip
    write_section(tmp_path, "padding", saved(env, **{"pass": True}))
    write_section(tmp_path, "memory", saved(env, largest_passed_batch=64, **{"pass": True}))
    write_section(tmp_path, "quality", batch_section(env, 64, S.SRC_MEMORY))
    write_section(tmp_path, "agreement", batch_section(env, 64, S.SRC_QUALITY, modes=modes))
    write_section(tmp_path, "saturation", batch_section(env, 64, S.SRC_AGREEMENT))
    report = S.build_reports(cfg, env, log=lambda _: None)
    assert report["stale_sections"] == {}
    assert report["proposal"]["batching"] == "padded" and report["proposal"]["batch"] == 64
    # `--sections memory --batch-sizes 16`: only 16 passes now
    write_section(tmp_path, "memory", saved(env, largest_passed_batch=16, **{"pass": True}))
    report = S.build_reports(cfg, env, log=lambda _: None)
    assert set(report["stale_sections"]) == {"quality", "agreement", "saturation"}
    mismatch = report["stale_sections"]["quality"]["mismatch"]
    assert mismatch["batch"]["saved"] == 64 and "16" in mismatch["batch"]["current"]
    assert report["proposal"]["batch"] is None  # not the stale 64
    assert any("agreement section is stale" in r for r in report["proposal"]["reasons"])
    assert report["proposal"]["batching"] == "length-bucketed"
    # dependents read the same verdict
    smoke = S.Smoke.__new__(S.Smoke)
    smoke.cfg, smoke.provenance = cfg, S.provenance(cfg, env)
    sec, mm = S.read_fresh(smoke, "agreement")
    assert sec is None and list(mm) == ["batch"]
    assert S.read_fresh(smoke, "memory")[1] is None
    # an older quality file with no batch source is stale even though the memory still says 64
    write_section(tmp_path, "memory", saved(env, largest_passed_batch=64, **{"pass": True}))
    write_section(tmp_path, "quality", saved(env, batch=64))
    report = S.build_reports(cfg, env, log=lambda _: None)
    assert list(report["stale_sections"]["quality"]["mismatch"]) == ["batch_source"]
    assert "agreement" in report["stale_sections"]  # follows the quality section
    # an explicit --quality-batch is the user's choice and survives any memory result
    write_section(tmp_path, "quality", batch_section(env, 8, "--quality-batch"))
    write_section(tmp_path, "agreement", batch_section(env, 8, S.SRC_QUALITY, modes=modes))
    write_section(tmp_path, "memory", saved(env, largest_passed_batch=16, **{"pass": True}))
    assert "quality" not in S.build_reports(cfg, env, log=lambda _: None)["stale_sections"]


# --- Codex recheck 4: saturation decides from the current padding and agreement --------------


def test_saturation_recomputes_the_decision_from_the_current_sections(tmp_path):
    cfg = S.SmokeConfig(out_dir=tmp_path, datasets_dir=tmp_path)
    env = env_of()
    modes = {d: {"padded": {"share_identical": 1.0}, "control": {"share_identical": 1.0}}
             for d in ("pard", "ar")}  # fmt: skip
    # the agreement ran when padding passed, and saved the "padded" decision ...
    agree = batch_section(
        env, 4, "--quality-batch", modes=modes,
        decision={"batching": "padded", "batch": 4, "reasons": [], "status": "proposal"},
    )  # fmt: skip
    write_section(tmp_path, "agreement", agree)
    # ... then a padding rerun failed the fp32 check
    write_section(tmp_path, "padding", saved(env, **{"pass": False}))
    smoke = S.Smoke.__new__(S.Smoke)
    smoke.cfg, smoke.provenance, smoke.pools = cfg, S.provenance(cfg, env), {}
    out = S.section_saturation(smoke)
    assert out["batching"] == "bucketed" and out["decision_used"]["batching"] == "length-bucketed"
    assert any("artificial padding failed" in r for r in out["decision_used"]["reasons"])
    assert out["batch"] == 4 and out["batch_source"] == S.SRC_AGREEMENT
    # padding passing again: padded, from the same agreement
    write_section(tmp_path, "padding", saved(env, **{"pass": True}))
    assert S.section_saturation(smoke)["batching"] == "padded"
