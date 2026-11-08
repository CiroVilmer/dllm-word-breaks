"""Bench support for the E3b grouping arms and the `threshold-prefix` count rule (PARD), Task 7 of
the E3b plan: the group-level `grouping` key, the rate kind `threshold-prefix`, their slugs and
validation, per-sample seeds on both cell runners (random-paced needs them), and the grouping rule
in the batch agreement check. CPU stubs and fake tokenizers only: no weights, no network."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from dllm_planners.analysis.batch_agreement import compare, load_source
from dllm_planners.bench import execute
from dllm_planners.bench.execute import REGEN_MISMATCH_NAME, run, sample_seed
from dllm_planners.bench.plan import plan
from dllm_planners.bench.spec import GROUPING_SLUGS, SpecError, expand, load_spec
from dllm_planners.metrics.broken_words import cell_tag
from dllm_planners.models.fast_dllm_v2 import FastDLLMv2Adapter
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.runs import RunConfig, build_planner_for, validate_config
from dllm_planners.runs.config import run_slug
from dllm_planners.tokenization.piece_table import PieceTable
from dllm_planners.trace.io import read_manifest, read_steps
from dllm_planners.trace.schema import StepRow
from tests.integration.test_bench_batched import (
    COMMITTED_CELL_IDS,
    IDS,
    MASK,
    PAD,
    STOP,
    V2,
    Model,
    Tok64,
    batched,
    make,
)
from tests.support.bench_fakes import CountingLoader
from tests.support.fake_bpe import FakeBPETokenizer, encode_piece
from tests.unit.test_batch_agreement import run_dir as agreement_run_dir
from tests.unit.test_batch_agreement import speed_json

ROOT = Path(__file__).resolve().parents[2]
LLADA = "llada-8b-instruct"


def fake_pieces() -> list[str]:
    """64 pieces mixing word starts, continuations, punctuation and newlines (as in
    test_step_view_word.py), with the bench stub's pad 0, stop 62 and mask 63 as added tokens."""
    pieces = []
    for i in range(64):
        letters = chr(ord("a") + i % 26) + chr(ord("a") + (i * 7) % 26)
        kind = i % 6
        if kind in (0, 1):
            pieces.append(encode_piece(" " + letters))
        elif kind in (2, 3):
            pieces.append(encode_piece(letters))
        elif kind == 4:
            pieces.append(encode_piece(","))
        else:
            pieces.append(encode_piece("\n"))
    pieces[PAD], pieces[STOP], pieces[MASK] = "<pad>", "<stop>", "|<MASK>|"
    return pieces


TABLE = PieceTable.from_tokenizer(
    FakeBPETokenizer(fake_pieces(), added_ids=(PAD, STOP, MASK)), vocab_size=64
)


class ArmLoader(CountingLoader):
    """Fast-dLLM v2 adapters over the CPU stub with a piece table, as the real v2 loaders build
    it: the batch adapter for engine `batched`, the batch-1 adapter for the loop engine."""

    def __call__(self, model_key, entry, cfg):
        self.calls.append(model_key)
        if cfg.engine == "batched":
            adapter = FastDLLMv2BatchAdapter(
                Model(),
                mask_id=MASK,
                stop_id=STOP,
                pad_id=PAD,
                small_block=8,
                block_cache=True,
                piece_table=TABLE,
            )
        else:
            adapter = FastDLLMv2Adapter(Model(), mask_id=MASK, stop_id=STOP, piece_table=TABLE)
        self.adapters.append(adapter)
        return adapter, Tok64()


@pytest.fixture(autouse=True)
def tokenizer_loads(monkeypatch):
    monkeypatch.setattr(
        "dllm_planners.bench.plan.default_tokenizer_loader", lambda _key, _entry: Tok64()
    )


def arm(grouping, k=(4,), batch=(16,), **extra):
    return {**batched(rate="topk", values=k, batch=batch), "grouping": grouping, **extra}


def loop_arm(grouping, k=(4,), **extra):
    return {"model": V2, "rate": {"kind": "topk", "k": list(k)}, "grouping": grouping, **extra}


def pard(tau=(0.9,), **rate_extra):
    return {"model": V2, "rate": {"kind": "threshold-prefix", "tau": list(tau), **rate_extra}}


# --- cell ids ------------------------------------------------------------------------------------


def _spec_paths():
    return sorted((ROOT / "configs" / "experiments").glob("*.yaml"))


@pytest.mark.parametrize("path", _spec_paths(), ids=lambda p: p.name)
def test_existing_cell_ids_unchanged(path):
    """Review Focus 5: every committed spec keeps its cell ids (pinned before engine `batched`
    existed). Specs whose dataset is gated (not in the repo) cannot be expanded here."""
    if path.name not in COMMITTED_CELL_IDS:
        pytest.skip(f"{path.name}: its dataset is not in the repo (gated), so it cannot expand")
    spec = load_spec(path)
    assert {c.run_id: c.cell_id for c in expand(spec)} == COMMITTED_CELL_IDS[path.name]


def test_explicit_co_reveal_is_the_absent_key(tmp_path):
    plain = expand(make(tmp_path, [batched(rate="topk", values=(4,))], name="p"))
    explicit = expand(make(tmp_path, [arm("co-reveal", batch=(2,))], name="p2"))
    assert [c.cell_id for c in plain] == [c.cell_id for c in explicit]
    assert [c.slug for c in plain] == [c.slug for c in explicit] == ["k4-b2"]
    assert explicit[0].config.grouping == "co-reveal"


# --- grouping key --------------------------------------------------------------------------------


def test_grouping_slug_and_cell(tmp_path):
    spec = make(
        tmp_path,
        [
            arm("one-per-word"),
            arm("random-paced"),
            arm("no-adjacent-pair"),
            arm("shifted-boundary"),
            loop_arm("one-per-word"),
            batched(rate="topk", values=(4,), batch=(16,)),
        ],
    )
    cells = expand(spec)
    assert [c.slug for c in cells] == [
        "k4-gopw-b16",
        "k4-grp-b16",
        "k4-gnap-b16",
        "k4-gsb-b16",
        "k4-gopw",
        "k4-b16",
    ]
    assert [c.config.grouping for c in cells] == [
        "one-per-word",
        "random-paced",
        "no-adjacent-pair",
        "shifted-boundary",
        "one-per-word",
        "co-reveal",
    ]
    assert len({c.cell_id for c in cells}) == len(cells)
    assert cells[0].config.engine == "batched" and cells[0].config.batch_size == 16
    for cell in cells:
        described = build_planner_for(cell.run_config).describe()
        assert described["grouping"]["rule"] == cell.config.grouping
        assert described["count"] == {"rule": "top-k", "params": {"k": 4}}
    assert plan(spec, runs_dir=tmp_path / "runs").problems == []


@pytest.mark.parametrize(
    "cell",
    [
        {"model": V2, "rate": {"kind": "threshold", "tau": [0.9]}, "grouping": "one-per-word"},
        {**pard(), "grouping": "one-per-word"},
        {
            "model": LLADA,
            "rate": {"kind": "steps_fraction", "values": [1]},
            "grouping": "random-paced",
        },
        {
            "model": "qwen2.5-7b-instruct-ar",
            "rate": {"kind": "autoregressive"},
            "grouping": "one-per-word",
        },
        loop_arm("letters"),
        loop_arm(3),
    ],
)
def test_grouping_rejected_with_threshold(tmp_path, cell):
    """`grouping` needs rate kind topk and a known rule name."""
    with pytest.raises(SpecError, match="grouping"):
        make(tmp_path, [cell])


def test_grouping_rejected_off_fast_dllm_v2(tmp_path):
    """The word arms need a piece table, which only the Fast-dLLM v2 loaders build."""
    spec = make(tmp_path, [{**loop_arm("one-per-word"), "model": LLADA, "block_size": 32}])
    problems = plan(spec, runs_dir=tmp_path / "runs").problems
    assert any("grouping" in p and "Fast-dLLM v2" in p for p in problems), problems


def test_validate_config_grouping():
    ok = RunConfig(model=V2, planner="topk", k=4, grouping="one-per-word")
    assert validate_config(ok) == []
    assert run_slug(ok) == f"{V2}-topk-4-one-per-word"
    bad = [
        RunConfig(model=V2, planner="threshold", tau=0.9, grouping="one-per-word"),
        RunConfig(model=V2, planner="topk", k=4, grouping="nope"),
        RunConfig(model=LLADA, planner="topk", k=4, grouping="random-paced"),
        RunConfig(model="qwen2.5-7b-instruct-ar", grouping="one-per-word"),
    ]
    for cfg in bad:
        problems = validate_config(cfg)
        assert problems and "grouping" in problems[0], (cfg, problems)


def test_tag_cannot_fake_the_grouping_marker(tmp_path):
    for tag in ("gopw", "grp-x", "gnap", "gsb"):
        with pytest.raises(SpecError, match="grouping"):
            make(tmp_path, [{**batched(rate="topk", values=(4,), batch=(2,)), "tag": tag}])
    (cell,) = expand(make(tmp_path, [{**loop_arm("co-reveal"), "tag": "gx"}], name="ok"))
    assert cell.slug == "k4-gx"


# --- threshold-prefix ----------------------------------------------------------------------------


def test_threshold_prefix_rate_kind(tmp_path):
    spec = make(tmp_path, [pard(tau=(0.9, 0.7)), pard(engine="batched", batch=[16])])
    cells = expand(spec)
    assert [c.slug for c in cells] == ["ptau0.9", "ptau0.7", "ptau0.9-b16"]
    assert cells[0].rate_kind == "threshold-prefix"
    cfg = cells[0].run_config
    assert (cfg.planner, cfg.tau, cfg.k, cfg.grouping) == (
        "threshold-prefix",
        0.9,
        None,
        "co-reveal",
    )
    described = build_planner_for(cfg).describe()
    assert described["count"] == {"rule": "threshold-prefix", "params": {"tau": 0.9}}
    assert described["grouping"]["rule"] == "co-reveal"
    assert run_slug(cfg) == f"{V2}-threshold-prefix-0.9"
    assert cells[2].config.engine == "batched" and cells[2].config.batch_size == 16
    # a threshold cell at the same tau is another cell
    (thr,) = expand(
        make(tmp_path, [{"model": V2, "rate": {"kind": "threshold", "tau": [0.9]}}], name="t")
    )
    assert thr.cell_id != cells[0].cell_id
    assert plan(spec, runs_dir=tmp_path / "runs").problems == []


def test_threshold_prefix_validation(tmp_path):
    for tau in ([], ["x"], [True]):
        with pytest.raises(SpecError):
            make(tmp_path, [pard(tau=tau)])
    assert validate_config(RunConfig(model=V2, planner="threshold-prefix", tau=0.9)) == []
    for cfg in (
        RunConfig(model=V2, planner="threshold-prefix", tau=0.9, k=2),
        RunConfig(model=V2, planner="threshold-prefix", tau=float("nan")),
        RunConfig(model=LLADA, planner="threshold-prefix", tau=0.9),
    ):
        assert validate_config(cfg), cfg


# --- bench run on the stub -----------------------------------------------------------------------


@pytest.fixture
def spy(monkeypatch):
    """Records the kwargs of every `decode_batch` and `decode_one` call the bench makes."""
    calls = {"batch": [], "one": []}
    real_batch, real_one = execute.decode_batch, execute.decode_one

    def wrapped_batch(adapter, prompts, max_new_tokens, **kwargs):
        calls["batch"].append(kwargs)
        return real_batch(adapter, prompts, max_new_tokens, **kwargs)

    def wrapped_one(**kwargs):
        calls["one"].append(kwargs)
        return real_one(**kwargs)

    monkeypatch.setattr(execute, "decode_batch", wrapped_batch)
    monkeypatch.setattr(execute, "decode_one", wrapped_one)
    return calls


def test_run_batched_arm_cell_on_stub(tmp_path, spy):
    spec = make(tmp_path, [arm("one-per-word", k=(4,), batch=(2,))])
    runs = tmp_path / "runs"
    report = run(spec, runs_dir=runs, loader=ArmLoader())
    assert report.decoded == len(IDS) and report.oom == ()
    (cell,) = expand(spec)
    manifest = read_manifest(runs / cell.run_id)
    assert manifest["planner"]["grouping"]["rule"] == "one-per-word"
    assert [c["planner"].describe()["grouping"]["rule"] for c in spy["batch"]] == [
        "one-per-word"
    ] * 3
    decode_rows = []
    for item_id in IDS:
        for row in read_steps(runs / cell.run_id / "samples" / item_id):
            StepRow.model_validate(row)
            if row["role"] == "decode":
                decode_rows.append(row)
    assert decode_rows
    for row in decode_rows:
        assert row["requested"] is not None and row["shortfall"] is not None
        assert row["requested"] == len(row["chosen"]) + row["shortfall"]
    # the word ids reach the arm: its constraint removed something somewhere
    assert any(row["shortfall"] > 0 for row in decode_rows)


def _outputs(path):
    return {
        p.name: json.loads((p / "result.json").read_text("utf-8"))["output_ids"]
        for p in sorted((path / "samples").iterdir())
    }


def test_random_paced_seeds_from_sample_seed(tmp_path, spy):
    """Both cell runners pass each sample's `sample_seed` to the decoder, so random-paced draws
    do not depend on the session: a resumed cell regenerates the same tokens."""
    spec = make(tmp_path, [arm("random-paced", k=(4,), batch=(2,)), loop_arm("random-paced")])
    runs = tmp_path / "runs"
    run(spec, runs_dir=runs, loader=ArmLoader())
    batch_cell, loop_cell = expand(spec)
    batches = read_manifest(runs / batch_cell.run_id)["regime"]["engine"]["batches"]
    assert [c["seeds"] for c in spy["batch"]] == [
        [sample_seed(batch_cell.seed, i) for i in batch] for batch in batches
    ]
    assert [c["seed"] for c in spy["one"]] == [sample_seed(loop_cell.seed, i) for i in IDS]
    first = {c.run_id: _outputs(runs / c.run_id) for c in (batch_cell, loop_cell)}
    # resume: drop one sample of the first batch and one loop sample, then run again
    shutil.rmtree(runs / batch_cell.run_id / "samples" / batches[0][1])
    shutil.rmtree(runs / loop_cell.run_id / "samples" / IDS[2])
    run(spec, runs_dir=runs, loader=ArmLoader())
    for cell in (batch_cell, loop_cell):
        assert _outputs(runs / cell.run_id) == first[cell.run_id]
        assert not (runs / cell.run_id / REGEN_MISMATCH_NAME).exists()


def test_every_cell_gets_sample_seeds(tmp_path, spy):
    """Harmless for planners that draw nothing: plain cells get the same seeds."""
    spec = make(
        tmp_path, [batched(batch=(2,)), {"model": V2, "rate": {"kind": "threshold", "tau": [0.9]}}]
    )
    run(spec, runs_dir=tmp_path / "runs", loader=ArmLoader())
    assert all(c["seeds"] is not None for c in spy["batch"])
    assert [c["seed"] for c in spy["one"]] == [sample_seed(0, i) for i in IDS]


# --- batch agreement -----------------------------------------------------------------------------


def _agreement_dir(path, grouping, batch):
    planner = {"name": "x", "count": {"rule": "top-k", "params": {"k": 4}}}
    if grouping is not None:
        planner["grouping"] = {"rule": grouping, "params": {}}
    batches = [["i0"], ["i1"]] if batch == 1 else [["i0", "i1"]]
    engine = {"name": "batched", "batch_size": batch, "batches": batches}
    outputs = {"i0": [1, 2, 3], "i1": [4, 5]}
    return agreement_run_dir(path, outputs, engine=engine, extra={"planner": planner})


def test_agreement_refuses_different_grouping(tmp_path):
    ref = load_source(_agreement_dir(tmp_path / "ref", "co-reveal", 1))
    other = load_source(_agreement_dir(tmp_path / "other", "one-per-word", 1))
    with pytest.raises(ValueError, match=r"different settings \(planner\).*one-per-word"):
        compare(ref, other)


def test_agreement_absent_grouping_is_co_reveal(tmp_path):
    ref = load_source(_agreement_dir(tmp_path / "ref", None, 1))
    other = load_source(_agreement_dir(tmp_path / "other", "co-reveal", 2))
    assert compare(ref, other)["n_identical"] == 2
    a = load_source(_agreement_dir(tmp_path / "arm-a", "one-per-word", 1))
    b = load_source(_agreement_dir(tmp_path / "arm-b", "one-per-word", 2))
    assert compare(a, b)["n_identical"] == 2


def test_agreement_timing_file_side_is_co_reveal(tmp_path):
    """A timing file runs the vectorized threshold rule: co-reveal, so it still compares with a
    run directory of the planner path at the same tau, and never with an arm."""
    timing = load_source(
        speed_json(tmp_path / "s.json", "dllm-batched", [["i0"]], {"i0": [1, 2, 3]}, tau=0.9)
    )
    assert timing.compared["planner"]["grouping"] == {"rule": "co-reveal", "params": {}}
    planner = {"name": "x", "count": {"rule": "threshold", "params": {"tau": 0.9}}}
    engine = {"name": "batched", "batch_size": 2, "batches": [["i0", "i1"]]}
    outputs = {"i0": [1, 2, 3]}
    run = load_source(
        agreement_run_dir(tmp_path / "r", outputs, engine=engine, extra={"planner": planner})
    )
    assert compare(timing, run)["n_identical"] == 1


# --- pairing (scorer) ----------------------------------------------------------------------------


def test_cell_tag_reads_arm_and_prefix_markers_as_rate():
    assert cell_tag("ptau0.9") is None and cell_tag("ptau0.9-b16") == "b16"
    assert set(GROUPING_SLUGS.values()) == {"gopw", "grp", "gnap", "gsb"}
    for marker in GROUPING_SLUGS.values():
        assert cell_tag(f"k4-{marker}") is None
        assert cell_tag(f"k4-{marker}-b16") == "b16"
        assert cell_tag(f"k4-{marker}-b16-x") == "b16-x"
    # unchanged slugs
    assert cell_tag("k4-b16") == "b16" and cell_tag("tau0.9") is None and cell_tag("k2-gx") == "gx"


def test_arm_and_prefix_cells_pair_with_the_batch_matched_reference(tmp_path):
    cells = [
        batched(values=(1.0,), batch=(2,)),
        {"model": V2, "rate": {"kind": "threshold", "tau": [1.0]}},
        arm("one-per-word", k=(4,), batch=(2,)),
        pard(engine="batched", batch=[2]),
    ]
    spec = make(tmp_path, cells, name="pr")
    runs, results = tmp_path / "runs", tmp_path / "results"
    run(spec, runs_dir=runs, loader=ArmLoader(), results_root=results)
    with (results / "pr" / "paired.csv").open(encoding="utf-8") as f:
        rows = {r["parallel_setting"]: r for r in csv.DictReader(f)}
    for setting in ("k4-gopw-b2", "ptau0.9-b2"):
        assert rows[setting]["status"] == "ok", rows[setting]
        assert rows[setting]["reference_setting"] == "tau1.0-b2"
