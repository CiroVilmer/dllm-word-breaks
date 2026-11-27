import dataclasses
import json

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.fake import FakeAdapter
from dllm_planners.serving.events import error_event, format_sse, reveal_events
from tests.support.helpers import make_prompt

PROMPT_LEN = 5


def step_rows():
    """Real step rows from a small decode, serialized as trace/io.write_sample does."""
    fake = FakeAdapter(seed=0)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    planner = build_planner("top-k", k=3)
    res = decode(fake, planner, SingleWindow(), stop, make_prompt(PROMPT_LEN), 9)
    rows = [json.loads(json.dumps(dataclasses.asdict(s))) for s in res.steps]
    return rows


RESULT = {
    "prompt_ids": list(range(PROMPT_LEN)),
    "output_ids": [1] * 9,
    "output_text": "hola mundo",
    "totals": {"nfe_total": 3},
}


def test_start_then_one_event_per_revealing_step_then_done():
    rows = step_rows() + [{**step_rows()[0], "chosen": [], "tok": [], "chosen_conf": []}]
    events = list(reveal_events(rows, RESULT))
    revealing = [r for r in rows if r["chosen"]]
    assert [e["type"] for e in events] == ["start"] + ["step"] * len(revealing) + ["done"]


def test_start_event_gives_prompt_len_and_output_length():
    start = next(iter(reveal_events(step_rows(), RESULT)))
    assert start == {"type": "start", "prompt_len": PROMPT_LEN, "n_tokens": 9}


def test_step_event_fields_come_from_the_row():
    row = step_rows()[0]
    step = list(reveal_events([row], RESULT))[1]
    assert step == {
        "type": "step",
        "step": 0,
        "fwd": row["fwd"],
        "positions": row["chosen"],
        "tokens": row["tok"],
        "conf": row["chosen_conf"],
    }


def test_done_event_has_text_and_totals():
    done = list(reveal_events(step_rows(), RESULT))[-1]
    assert done == {
        "type": "done",
        "text": "hola mundo",
        "n_tokens": 9,
        "totals": {"nfe_total": 3},
    }


def test_error_event():
    assert error_event("boom") == {"type": "error", "detail": "boom"}


def test_sse_frame_shape():
    frame = format_sse({"type": "done", "text": "ñ"})
    assert frame == 'event: done\ndata: {"type":"done","text":"ñ"}\n\n'
