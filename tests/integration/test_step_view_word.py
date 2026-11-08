"""Task 6 (E3b plan): `StepView.word` from both StepView builders, R3 rule on predicted tokens.

Driven by the CPU stubs with a fake byte-level tokenizer whose 64 pieces mix word starts
("Ġ..."), continuations, punctuation and newlines, so the stub's argmax tokens form words.
These tests check the wiring (same ids in both builders, predictions not masks, no change without
a piece table); they are not evidence about the rule on real generations.
"""

from __future__ import annotations

import dataclasses
import itertools
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.count import TopK
from dllm_planners.decoding.planners.planner import Planner, build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Counters, DecodeState, StepView, Units
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fast_dllm_v2 import FastDLLMv2Adapter, candidate_words
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.tokenization.piece_table import PieceTable
from dllm_planners.tokenization.predicted_words import word_ids
from tests.support.fake_bpe import FakeBPETokenizer
from tests.support.fake_v2_table import MASK, PAD, STOP, TABLE, VOCAB, fake_pieces
from tests.support.stub_v2_batch import StubV2BatchModel

MNT = 64
SEED = 1


def prompt(n, seed=0):
    return torch.randint(0, 60, (n,), generator=torch.Generator().manual_seed(seed + n))


class Recording:
    """Delegates to a planner and records every view it is shown."""

    def __init__(self, inner: Planner) -> None:
        self.inner = inner
        self.views: list[StepView] = []
        self.selections = []

    def select(self, view, state):
        self.views.append(view)
        sel = self.inner.select(view, state)
        self.selections.append(sel)
        return sel


def single_adapter(piece_table=None, stop_rate=0.0):
    model = StubV2BatchModel(seed=SEED, stop_rate=stop_rate)
    return FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP, piece_table=piece_table)


def batch_adapter(piece_table=None, stop_rate=0.0, block_cache=False):
    return FastDLLMv2BatchAdapter(
        StubV2BatchModel(seed=SEED, stop_rate=stop_rate),
        mask_id=MASK,
        stop_id=STOP,
        pad_id=PAD,
        block_cache=block_cache,
        piece_table=piece_table,
    )


def run_single(adapter, planner, p):
    return decode(
        adapter,
        planner,
        AbsoluteAlignedBlocks(),
        StopPolicy(stop_ids=(STOP,), mask_id=MASK),
        p.clone(),
        MNT,
    )


@pytest.mark.parametrize("n", [5, 40, 64])
@pytest.mark.parametrize("k", [1, 2])
def test_batch1_and_batched_word_ids_agree(n, k):
    p = prompt(n)
    one = Recording(build_planner("top-k", k=k))
    run_single(single_adapter(TABLE), one, p)
    many = Recording(build_planner("top-k", k=k))
    decode_batch(batch_adapter(TABLE), [p.clone()], MNT, selection="planner", planner=many)
    assert one.views
    # decode_batch may append a block past decode()'s budget (DIFF 7): compare the shared prefix
    assert len(many.views) >= len(one.views)
    for a, b in zip(one.views, many.views, strict=False):
        assert a.pos.tolist() == b.pos.tolist()
        assert a.word is not None and b.word is not None
        assert a.word.dtype == torch.int64 and b.word.dtype == torch.int64
        assert a.word.tolist() == b.word.tolist()
    words = [w for v in one.views for w in v.word.tolist()]
    assert any(w >= 0 for w in words) and -1 in words  # the fake vocabulary exercises both


@pytest.mark.parametrize("n", [5, 40, 64])
@pytest.mark.parametrize("k", [1, 2])
def test_batch1_and_batched_window_word_starts_agree(n, k):
    p = prompt(n)
    one = Recording(build_planner("top-k", k=k))
    run_single(single_adapter(TABLE), one, p)
    many = Recording(build_planner("top-k", k=k))
    decode_batch(batch_adapter(TABLE), [p.clone()], MNT, selection="planner", planner=many)
    assert one.views and len(many.views) >= len(one.views)
    left = 0  # windows whose first word began left of the window
    for a, b in zip(one.views, many.views, strict=False):
        assert a.window_word_starts is not None and b.window_word_starts is not None
        assert a.window_word_starts.dtype == torch.int64
        starts = a.window_word_starts.tolist()
        assert starts == b.window_word_starts.tolist()
        assert starts == sorted(set(starts))
        assert set(a.word.tolist()) - {-1} <= set(starts)  # every candidate's word is listed
        lo = int(a.pos.min())
        left += any(s < lo for s in starts)
    assert left > 0  # the stub run exercises a word that began left of the window


def test_window_word_starts_fully_revealed_and_left_words():
    start_a, cont, comma, start_b = 0, 2, 4, 1  # " aa", "co" (continuation), ",", " bh"
    canvas = torch.full((24,), MASK, dtype=torch.long)
    canvas[:16] = comma
    canvas[7], canvas[8] = start_a, cont  # word at 7 that crosses into the window [8, 16)
    canvas[10], canvas[11], canvas[12] = start_b, cont, comma  # revealed word fully inside
    pos = torch.tensor([13, 14, 15])  # the candidates: masked slots of the window
    canvas[13:16] = MASK
    tok = torch.tensor([start_a, cont, comma])
    before = canvas.clone()
    word, starts = candidate_words(canvas, pos, tok, TABLE, MASK, (8, 16))
    assert torch.equal(canvas, before)
    assert word.tolist() == [13, 13, -1]
    assert starts.tolist() == [7, 10, 13]
    assert candidate_words(canvas, pos, tok, None, MASK, (8, 16)) == (None, None)


@pytest.mark.parametrize("n", [5, 40])
def test_word_none_without_piece_table(n):
    p = prompt(n)
    plain, worded = Recording(build_planner("top-k", k=2)), Recording(build_planner("top-k", k=2))
    a = run_single(single_adapter(), plain, p)
    b = run_single(single_adapter(TABLE), worded, p)
    assert all(v.word is None and v.window_word_starts is None for v in plain.views)
    assert a.output_ids == b.output_ids  # the piece table changes no token
    rows = Recording(build_planner("top-k", k=2))
    res = decode_batch(
        batch_adapter(block_cache=True),
        [p.clone(), prompt(n, 1)],
        MNT,
        selection="planner",
        planner=rows,
    )
    assert rows.views
    assert all(v.word is None and v.window_word_starts is None for v in rows.views)
    res_t = decode_batch(
        batch_adapter(TABLE, block_cache=True),
        [p.clone(), prompt(n, 1)],
        MNT,
        selection="planner",
        planner=build_planner("top-k", k=2),
    )
    assert [r.output_ids for r in res.rows] == [r.output_ids for r in res_t.rows]


def test_word_uses_predicted_tokens_not_masks():
    adapter = single_adapter(TABLE)
    p = prompt(40)
    pre = adapter.prefill(p)
    state = DecodeState(tokens=p, prompt_len=40, cache=pre.cache, counters=Counters())
    state, windows = AbsoluteAlignedBlocks().open_block(state, 0, MASK, 64)
    before = state.tokens.clone()
    view = adapter.forward_window(state, windows[1])  # window [40, 48), all masked
    assert torch.equal(state.tokens, before)  # the loop's canvas is not mutated
    filled = before.clone()
    filled[view.pos] = view.tok
    expected = word_ids(filled, view.pos, TABLE, mask_id=MASK)
    assert view.word.tolist() == expected.tolist()
    # on the masked canvas every candidate would be NO_WORD; the predictions give real words
    assert word_ids(before, view.pos, TABLE, mask_id=MASK).tolist() == [-1] * 8
    assert any(w >= 0 for w in view.word.tolist())


class SameWordConflicts:
    """Test-local stand-in for the word arms (Task 4): one unit per position, and two candidates
    that share a word id (not -1) conflict."""

    name: ClassVar[str] = "test-same-word-conflicts"

    def __init__(self) -> None:
        self.n_conflicts = 0

    def units(self, view: StepView, state: DecodeState) -> Units:
        assert view.word is not None
        words = view.word.tolist()
        n = len(words)
        conflicts = tuple(
            (a, b)
            for a, b in itertools.combinations(range(n), 2)
            if words[a] >= 0 and words[a] == words[b]
        )
        self.n_conflicts += len(conflicts)
        return Units(members=tuple((i,) for i in range(n)), score=view.conf, conflicts=conflicts)


def test_same_word_conflicts_end_to_end_on_stub():
    """Replaces the brief's one-per-word test (OnePerWord is Task 4, not merged here)."""
    grouping = SameWordConflicts()
    rec = Recording(Planner(grouping=grouping, count=TopK(4)))
    prompts = [prompt(5), prompt(40, 1), prompt(70, 2)]
    res = decode_batch(
        batch_adapter(TABLE, stop_rate=0.05, block_cache=True),
        prompts,
        MNT,
        selection="planner",
        planner=rec,
        seeds=[0, 1, 2],
    )
    assert len(res.rows) == 3 and grouping.n_conflicts > 0
    assert rec.views
    shortfall = 0
    for view, sel in zip(rec.views, rec.selections, strict=True):
        assert view.word is not None
        index = {p: i for i, p in enumerate(view.pos.tolist())}
        named = [w for w in (int(view.word[index[p]]) for p in sel.positions) if w >= 0]
        assert len(named) == len(set(named))  # no step reveals two candidates of one word
        shortfall += sel.shortfall or 0
    assert shortfall > 0  # the conflicts did bind on some step


class CanvasRecording(Recording):
    """Also keeps a copy of the row canvas (`state.tokens`) each view was built from."""

    def __init__(self, inner: Planner) -> None:
        super().__init__(inner)
        self.canvases: list[torch.Tensor] = []

    def select(self, view, state):
        self.canvases.append(state.tokens.clone())
        return super().select(view, state)


@pytest.mark.parametrize("block_cache", [False, True])
@pytest.mark.parametrize("finished_rows", ["keep", "drop"])
def test_b3_views_equal_word_ids_recomputed_on_the_row_canvas(block_cache, finished_rows):
    """For every planner-path view of a B = 3 batch (rows of different lengths, some stopping
    early), `StepView.word` equals `word_ids` recomputed on that row's canvas with `view.tok`
    written at `view.pos`, and `window_word_starts` equals the distinct word starts over the
    sub-block (8 slots) holding the candidates."""
    rec = CanvasRecording(build_planner("top-k", k=2))
    decode_batch(
        batch_adapter(TABLE, stop_rate=0.05, block_cache=block_cache),
        [prompt(5), prompt(40, 1), prompt(70, 2)],
        MNT,
        selection="planner",
        planner=rec,
        finished_rows=finished_rows,
    )
    assert len(rec.views) > 6
    named = left = 0
    for view, canvas in zip(rec.views, rec.canvases, strict=True):
        filled = canvas.clone()
        filled[view.pos] = view.tok
        expected = word_ids(filled, view.pos, TABLE, mask_id=MASK)
        assert view.word.tolist() == expected.tolist()
        lo = int(view.pos.min()) // 8 * 8
        hi = min(lo + 8, int(filled.shape[0]))
        in_window = word_ids(filled, torch.arange(lo, hi), TABLE, mask_id=MASK)
        starts = torch.unique(in_window[in_window >= 0], sorted=True)
        assert view.window_word_starts.tolist() == starts.tolist()
        named += any(w >= 0 for w in view.word.tolist())
        left += any(st < lo for st in starts.tolist())
    assert named > 0 and left > 0  # the batch exercises words, and words that began left of it


def test_vectorized_threshold_path_computes_no_words(monkeypatch):
    import dllm_planners.models.fast_dllm_v2 as v2

    def boom(*_a, **_k):
        raise AssertionError("word_ids called on the threshold path")

    monkeypatch.setattr(v2, "word_ids", boom)
    res = decode_batch(
        batch_adapter(TABLE, block_cache=True),
        [prompt(5), prompt(40, 1)],
        MNT,
        selection="threshold",
        tau=0.9,
    )
    assert len(res.rows) == 2


def test_loaders_build_padded_piece_table(monkeypatch):
    import transformers

    from dllm_planners.models import fast_dllm_v2, fast_dllm_v2_batch

    class Tok(FakeBPETokenizer):
        pad_token_id = PAD

        def convert_ids_to_tokens(self, ids):
            if ids == fast_dllm_v2.STOP_TOKEN_ID:
                return fast_dllm_v2.STOP_TOKEN
            return super().convert_ids_to_tokens(ids)

        def convert_tokens_to_ids(self, token):
            assert token == fast_dllm_v2.STOP_TOKEN
            return fast_dllm_v2.STOP_TOKEN_ID

    class Model:
        config = SimpleNamespace(vocab_size=VOCAB + 6)
        device = torch.device("cpu")

        @classmethod
        def from_pretrained(cls, *_a, **_k):
            return cls()

        def to(self, _device):
            return self

        def eval(self):
            return self

    tok = Tok(fake_pieces(), added_ids=(PAD, STOP, MASK))
    monkeypatch.setattr(
        transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: tok)
    )
    monkeypatch.setattr(transformers, "StubLoaderForTest", Model, raising=False)
    entry = {
        "hf_id": "x/y",
        "revision": "r",
        "trust_remote_code": True,
        "mask_token_id": MASK,
        "loader": "StubLoaderForTest",
    }
    single, _ = fast_dllm_v2.load_fast_dllm_v2(entry, torch.float32, device="cpu")
    batch, _ = fast_dllm_v2_batch.load_fast_dllm_v2_batch(entry, torch.float32, device="cpu")
    for adapter in (single, batch):
        table = adapter.piece_table
        assert table is not None
        assert table.has_letter.shape == (VOCAB + 6,)  # padded to the logit width
        assert table.has_letter.device == torch.device("cpu")
        for f in dataclasses.fields(PieceTable):
            assert torch.equal(getattr(table, f.name)[:VOCAB], getattr(TABLE, f.name))
