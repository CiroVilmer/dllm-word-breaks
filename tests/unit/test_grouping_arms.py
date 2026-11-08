"""E3b grouping arms (ADR-0014): one-per-word, no-adjacent-pair, shifted-boundary, random-paced,
and check c (k = 1 equals co-reveal) on random hand-built views."""

import dataclasses

import pytest
import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.count import TopK
from dllm_planners.decoding.planners.grouping import (
    NoAdjacentPair,
    OnePerWord,
    RandomPaced,
    ShiftedBoundary,
    random_paced_hash64,
)
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import (
    ROLE_DECODE,
    Counters,
    DecodeState,
    ForwardCost,
    StepView,
    Units,
)
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.fake import FakeAdapter
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from tests.support.helpers import make_prompt
from tests.support.stub_v2_batch import StubV2BatchModel

ARMS = ["one-per-word", "random-paced", "no-adjacent-pair", "shifted-boundary"]


def view_of(pos, conf, word=None, score=None, dtype=torch.float32, starts=None):
    n = len(pos)
    return StepView(
        pos=torch.tensor(pos, dtype=torch.long),
        tok=torch.arange(n) + 100,
        conf=torch.tensor(conf, dtype=dtype),
        entropy=torch.zeros(n),
        top_ids=torch.zeros(n, 5, dtype=torch.long),
        top_p=torch.zeros(n, 5),
        cost=ForwardCost(q_tokens=8, n_ctx=8, n_logit_pos=n),
        score=None if score is None else torch.tensor(score, dtype=dtype),
        word=None if word is None else torch.tensor(word, dtype=torch.long),
        window_word_starts=None if starts is None else torch.tensor(starts, dtype=torch.long),
    )


def state_of(seed=None, nfe=0):
    return DecodeState(
        tokens=torch.zeros(64, dtype=torch.long),
        prompt_len=4,
        cache=None,
        counters=Counters({ROLE_DECODE: nfe}),
        seed=seed,
    )


# ---------------------------------------------------------------- one-per-word


def test_one_per_word_one_piece_per_word():
    # two words of three pieces each; scores interleave the words
    view = view_of(
        [10, 11, 12, 13, 14, 15],
        [0.9, 0.8, 0.7, 0.95, 0.85, 0.75],
        word=[10, 10, 10, 13, 13, 13],
    )
    sel = build_planner("top-k", "one-per-word", k=4).select(view, state_of())
    assert sel.positions == (10, 13)
    assert sel.requested == 4
    assert sel.shortfall == 2


def test_one_per_word_long_word_progress():
    # Review Focus 1: 6 masked pieces of one word, k = 4 -> 1 revealed, shortfall 3
    view = view_of(list(range(20, 26)), [0.5, 0.9, 0.4, 0.3, 0.8, 0.2], word=[17] * 6)
    sel = build_planner("top-k", "one-per-word", k=4).select(view, state_of())
    assert sel.positions == (21,)
    assert (sel.requested, sel.shortfall) == (4, 3)


def test_one_per_word_no_word_candidates_never_block():
    # punctuation / digits / newlines (-1) are free: they never block a word nor each other
    view = view_of([5, 6, 7, 8], [0.9, 0.8, 0.7, 0.6], word=[5, -1, -1, 5])
    sel = build_planner("top-k", "one-per-word", k=4).select(view, state_of())
    assert sel.positions == (5, 6, 7)
    assert sel.shortfall == 1


def test_one_per_word_ranks_by_score_when_given():
    view = view_of([0, 1, 2], [0.9, 0.1, 0.5], word=[0, 0, 2], score=[-3.0, -1.0, -2.0])
    sel = build_planner("top-k", "one-per-word", k=2).select(view, state_of())
    assert sel.positions == (1, 2)


def test_one_per_word_long_word_decode_progresses_and_ends():
    # Review Focus 1 at the loop level: every candidate in one word, so one reveal per step
    fake = FakeAdapter(seed=0)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    planner = WithWords(build_planner("top-k", "one-per-word", k=4), lambda v: v.pos * 0)
    result = decode(fake, planner, SingleWindow(), stop, make_prompt(5), 12, seed=0)
    decode_steps = [s for s in result.steps if s.role == ROLE_DECODE]
    assert decode_steps
    assert all(len(s.chosen) == 1 for s in decode_steps)
    assert any(s.shortfall > 0 for s in decode_steps)
    assert result.stopped_by in ("stop_token", "length")


class WithWords:
    """Test-only planner wrapper: fills StepView.word (no builder does it before Task 6)."""

    def __init__(self, inner, words):
        self.inner = inner
        self.words = words

    @property
    def name(self):
        return self.inner.name

    def describe(self):
        return self.inner.describe()

    def select(self, view, state):
        return self.inner.select(dataclasses.replace(view, word=self.words(view)), state)


# ---------------------------------------------------------------- no-adjacent-pair


def test_no_adjacent_pair():
    # positions 10..13 all at the top, k = 4 -> 10, 12 (score-order greedy)
    view = view_of([10, 11, 12, 13, 20], [0.9, 0.9, 0.9, 0.9, 0.1])
    sel = build_planner("top-k", "no-adjacent-pair", k=4).select(view, state_of())
    assert sel.positions[:2] == (10, 12)
    assert sel.positions == (10, 12, 20)
    assert (sel.requested, sel.shortfall) == (4, 1)


def test_no_adjacent_pair_ignores_revealed_neighbours_and_gaps():
    # 11 and 13 are revealed (not candidates): 10, 12, 14 are pairwise at distance 2
    view = view_of([10, 12, 14], [0.9, 0.8, 0.7])
    sel = build_planner("top-k", "no-adjacent-pair", k=3).select(view, state_of())
    assert sel.positions == (10, 12, 14)
    assert sel.shortfall == 0


def test_no_adjacent_pair_needs_no_word_ids():
    units = NoAdjacentPair().units(view_of([3, 4], [0.5, 0.6]), state_of())
    assert units.conflicts == ((0, 1),)


# ---------------------------------------------------------------- shifted-boundary


def test_shifted_boundary_segmentation_and_drops():
    # pos   20  21  22  23  24  25  26  27
    # word  15  15  -1  23  23  23  26  27   (15: left-context word started before the window)
    # window starts {15, 23, 26, 27} -> fake {16, 24, 27, 28}; 28 is past the last candidate and
    # dropped. Fake groups: {20, 21, 23} (16), {24, 25, 26} (24), {27}; 22 is no-word, in none.
    view = view_of(
        list(range(20, 28)),
        [0.5] * 8,
        word=[15, 15, -1, 23, 23, 23, 26, 27],
        starts=[15, 23, 26, 27],
    )
    units = ShiftedBoundary().units(view, state_of())
    groups = {}
    for a, b in units.conflicts:
        groups.setdefault(a, set()).add(b)
        groups.setdefault(b, set()).add(a)
    assert groups[0] == {1, 3}
    assert groups[4] == {5, 6}
    assert 2 not in groups and 7 not in groups
    assert units.detail == {"placebo_dropped": 1}
    # ties keep the lowest index: 20, 22 (free), 24, 27; k = 5 leaves a shortfall of 1
    sel = build_planner("top-k", "shifted-boundary", k=5).select(view, state_of())
    assert sel.positions == (20, 22, 24, 27)
    assert sel.shortfall == 1
    assert sel.detail["placebo_dropped"] == 1
    assert sel.detail["grouping"] == {"rule": "shifted-boundary", "params": {"shift": 1}}


def test_shifted_boundary_uses_revealed_word_starts():
    # 29 is revealed and starts the word continued by candidates 30, 31: its fake start is 30, so
    # 30 and 31 stay together. 28 belongs to a word started at 27 (fake start 28).
    view = view_of([28, 30, 31], [0.9, 0.8, 0.7], word=[27, 29, 29], starts=[27, 29])
    assert ShiftedBoundary().units(view, state_of()).conflicts == ((1, 2),)


def test_shifted_boundary_counts_fully_revealed_words_in_the_window():
    # 25..29 is a revealed word between candidates 24 (word 20) and 30 (word 30). Window starts
    # {20, 25, 30} -> fake {21, 26, 31}; 31 is dropped. 24 -> 21, 30 -> 26: no conflict.
    view = view_of([24, 30], [0.9, 0.8], word=[20, 30], starts=[20, 25, 30])
    units = ShiftedBoundary().units(view, state_of())
    assert units.conflicts == ()
    assert units.detail == {"placebo_dropped": 1}
    # without the revealed word's start both would fall in the fake word that starts at 21
    view = view_of([24, 30], [0.9, 0.8], word=[20, 30], starts=[20, 30])
    assert ShiftedBoundary().units(view, state_of()).conflicts == ((0, 1),)


def test_shifted_boundary_fake_start_on_a_no_word_candidate():
    # starts {10, 12} -> fake {11, 13}; 13 is past the last candidate. 10 is left context, 11 is
    # no-word (in no fake word), 12 joins the fake word that starts at 11 alone.
    view = view_of([10, 11, 12], [0.5] * 3, word=[10, -1, 12], starts=[10, 12])
    assert ShiftedBoundary().units(view, state_of()).conflicts == ()


def test_shifted_boundary_no_word_candidates_never_block():
    # 5 and 8 share the fake word that starts at 4 (left word started at 3); 6, 7 are no-word
    view = view_of([5, 6, 7, 8], [0.9, 0.8, 0.7, 0.6], word=[3, -1, -1, 3], starts=[3])
    sel = build_planner("top-k", "shifted-boundary", k=4).select(view, state_of())
    assert sel.positions == (5, 6, 7)
    assert sel.shortfall == 1


def test_shifted_boundary_requires_window_word_starts():
    with pytest.raises(ValueError, match="window_word_starts"):
        ShiftedBoundary().units(view_of([5, 6], [0.5, 0.5], word=[5, 5]), state_of())


# ---------------------------------------------------------------- random-paced


def random_view(gen, n=None, with_words=True, tied=False, with_score=False):
    """A random view: ascending positions with gaps, an R3-like word id per candidate (id = the
    absolute position of the word's first token, -1 = no word), optional ties and score."""
    n = n or int(torch.randint(1, 13, (1,), generator=gen))
    pos, p = [], int(torch.randint(5, 20, (1,), generator=gen))
    for _ in range(n):
        pos.append(p)
        p += 1 + int(torch.rand(1, generator=gen) < 0.2)
    word, prev = [], None
    left_start = pos[0] - int(torch.randint(1, 4, (1,), generator=gen))
    for i, q in enumerate(pos):
        r = float(torch.rand(1, generator=gen))
        adjacent = i > 0 and pos[i - 1] == q - 1
        if r < 0.15:
            w = -1
        elif i == 0 and r < 0.4:
            w = left_start
        elif adjacent and prev is not None and prev >= 0 and r < 0.7:
            w = prev
        else:
            w = q
        word.append(w)
        prev = w
    if tied:
        conf = ((torch.rand(n, generator=gen) * 4).floor() / 4).tolist()
        dtype = torch.float16
    else:
        conf, dtype = torch.rand(n, generator=gen).tolist(), torch.float32
    score = (-torch.rand(n, generator=gen)).tolist() if with_score else None
    # window starts: the candidates' word starts plus revealed words starting in the gaps
    gaps = [q for q in range(pos[0], pos[-1]) if q not in pos]
    starts = sorted(
        {w for w in word if w >= 0} | {q for q in gaps if torch.rand(1, generator=gen) < 0.5}
    )
    return view_of(
        pos,
        conf,
        word=word if with_words else None,
        score=score,
        dtype=dtype,
        starts=starts if with_words else None,
    )


def test_random_paced_count_equals_one_per_word():
    gen = torch.Generator().manual_seed(0)
    for i in range(50):
        view = random_view(gen, tied=i % 2 == 0)
        for k in (1, 2, 4):
            opw = build_planner("top-k", "one-per-word", k=k).select(view, state_of())
            rp = build_planner("top-k", "random-paced", k=k).select(view, state_of(seed=i, nfe=i))
            assert len(rp.positions) == len(opw.positions)
            assert rp.requested == min(k, view.pos.numel())
            assert rp.shortfall == opw.shortfall


def test_random_paced_subset_of_coreveal_topk():
    gen = torch.Generator().manual_seed(1)
    for i in range(50):
        view = random_view(gen, tied=i % 3 == 0, with_score=i % 5 == 0)
        co = build_planner("top-k", k=4).select(view, state_of())
        rp = build_planner("top-k", "random-paced", k=4).select(view, state_of(seed=7, nfe=i))
        assert set(rp.positions) <= set(co.positions)
        assert list(rp.positions) == sorted(rp.positions)
        assert len(rp.why) == len(rp.positions)


def test_random_paced_reproducible_batch_vs_b1():
    # Review Focus 4: the draw is a pure function of (view, seed, nfe_decode). A row inside a
    # batch sees the same view, seed and per-row nfe_decode as at B = 1 (batch_loop builds a
    # per-row DecodeState), so it draws the same positions; other seeds draw independently.
    # 12 candidates in 6 two-piece words: one-per-word reveals 6 of co-reveal's top 8
    view = view_of(list(range(10, 22)), [0.9] * 12, word=[10 + 2 * (i // 2) for i in range(12)])
    planner = build_planner("top-k", "one-per-word", k=8)
    assert len(planner.select(view, state_of()).positions) == 6
    rp = build_planner("top-k", "random-paced", k=8)
    a = rp.select(view, state_of(seed=123, nfe=5)).positions
    b = rp.select(view, state_of(seed=123, nfe=5)).positions
    assert a == b
    draws = {rp.select(view, state_of(seed=s, nfe=5)).positions for s in range(20)}
    assert len(draws) > 1
    steps = {rp.select(view, state_of(seed=123, nfe=n)).positions for n in range(20)}
    assert len(steps) > 1


def test_random_paced_hash_is_fixed():
    import hashlib

    digest = hashlib.blake2b(b"123:5", digest_size=8).digest()
    expected = int.from_bytes(digest, "little") & ((1 << 63) - 1)
    assert random_paced_hash64(123, 5) == expected
    assert random_paced_hash64(123, 5) != random_paced_hash64(124, 5)


def test_random_paced_requires_seed():
    view = view_of([1, 2], [0.5, 0.6], word=[1, 2])
    with pytest.raises(ValueError, match="seed"):
        build_planner("top-k", "random-paced", k=2).select(view, state_of(seed=None))


def test_random_paced_describe():
    planner = build_planner("top-k", "random-paced", k=3)
    assert isinstance(planner, RandomPaced)
    assert planner.name == "top-k x random-paced"
    d = planner.describe()
    assert d["count"] == {"rule": "top-k", "params": {"k": 3}}
    assert d["grouping"]["rule"] == "random-paced"


# ---------------------------------------------------------------- contract / build_planner


@pytest.mark.parametrize("arm", ["one-per-word", "shifted-boundary", "random-paced"])
def test_word_rules_require_word_ids(arm):
    view = view_of([1, 2, 3], [0.5, 0.6, 0.7])
    with pytest.raises(ValueError, match="word"):
        build_planner("top-k", arm, k=2).select(view, state_of(seed=0))


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("count,kw", [("threshold", {"tau": 0.9})])
def test_arms_require_top_k(arm, count, kw):
    with pytest.raises(ValueError, match="top-k"):
        build_planner(count, arm, **kw)


def test_unknown_grouping_raises():
    with pytest.raises(ValueError, match="grouping"):
        build_planner("top-k", "word-serial", k=2)


def test_existing_describe_unchanged():
    # cell ids are built from describe(): co-reveal planners must not change
    assert build_planner("top-k", k=2).describe() == {
        "name": "top-k x co-reveal",
        "count": {"rule": "top-k", "params": {"k": 2}},
        "grouping": {"rule": "co-reveal", "params": {}},
    }
    assert build_planner("threshold", tau=0.9).describe() == {
        "name": "threshold x co-reveal",
        "count": {"rule": "threshold", "params": {"tau": 0.9}},
        "grouping": {"rule": "co-reveal", "params": {}},
    }


def test_arm_describe():
    assert build_planner("top-k", "one-per-word", k=4).describe()["grouping"] == {
        "rule": "one-per-word",
        "params": {},
    }
    assert build_planner("top-k", "no-adjacent-pair", k=4).name == "top-k x no-adjacent-pair"


@pytest.mark.parametrize("pair", [(0, 3), (-1, 0)])
def test_topk_rejects_conflict_ids_out_of_range(pair):
    units = Units(
        members=((0,), (1,), (2,)), score=torch.tensor([0.3, 0.2, 0.1]), conflicts=(pair,)
    )
    with pytest.raises(ValueError, match="conflict"):
        TopK(2).choose(units, view_of([0, 1, 2], [0.3, 0.2, 0.1]), state_of())


def test_word_arm_classes_have_names():
    assert OnePerWord.name == "one-per-word"
    assert NoAdjacentPair.name == "no-adjacent-pair"
    assert ShiftedBoundary.name == "shifted-boundary"


# ---------------------------------------------------------------- check c (unit level)


@pytest.mark.parametrize("arm", ARMS)
def test_check_c_k1_equals_coreveal_unit(arm):
    # at k = 1 every arm selects exactly what co-reveal selects, on any view (incl. fp16 ties)
    gen = torch.Generator().manual_seed(42)
    co = build_planner("top-k", k=1)
    planner = build_planner("top-k", arm, k=1)
    n_tied = 0
    for i in range(240):
        tied = i % 2 == 0
        view = random_view(gen, tied=tied, with_score=i % 7 == 0)
        n_tied += tied
        state = state_of(seed=i, nfe=i % 9)
        want = co.select(view, state)
        got = planner.select(view, state)
        assert got.positions == want.positions, (arm, i)
        assert got.shortfall == 0
    assert n_tied >= 100


def test_random_paced_b1_vs_batch_of_4():
    # Review Focus 4 on the batched loop: row 0 alone and inside a batch of 4 (no block cache, no
    # stops, keep) draws the same positions at every decode step
    planner = WithWords(build_planner("top-k", "random-paced", k=4), lambda v: v.pos // 2 * 2)
    gen = torch.Generator().manual_seed(0)
    prompts = [torch.randint(0, 50, (n,), generator=gen) for n in (5, 33, 40, 70)]
    runs = []
    for batch in (prompts[:1], prompts):
        res = decode_batch(
            FastDLLMv2BatchAdapter(
                StubV2BatchModel(seed=1, stop_rate=0.0),
                mask_id=63,
                stop_id=62,
                pad_id=61,
                block_cache=False,
            ),
            [p.clone() for p in batch],
            64,
            selection="planner",
            planner=planner,
            finished_rows="keep",
            seeds=[1000 + i for i in range(len(batch))],
        )
        runs.append([s for s in res.rows[0].steps if s.role == ROLE_DECODE])
    alone, inside = runs
    assert len(alone) == len(inside) > 0
    for a, b in zip(alone, inside, strict=True):
        assert (a.cand, a.conf) == (b.cand, b.conf)
        assert a.chosen == b.chosen
    # the arm actually paced some step (fewer than k revealed), so the draw mattered
    assert any(s.shortfall > 0 for s in alone)
