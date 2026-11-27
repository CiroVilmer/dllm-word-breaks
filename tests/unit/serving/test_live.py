"""LiveFeed: the per-request buffer of live events between the worker and the SSE streams."""

import threading

from dllm_planners.serving.live import LiveFeed


def test_events_are_read_in_order_from_any_index():
    feed = LiveFeed()
    feed.open("r1")
    feed.push("r1", {"type": "start"})
    feed.push("r1", {"type": "step", "step": 0})
    events, finished = feed.read("r1", 0, timeout=0)
    assert [e["type"] for e in events] == ["start", "step"] and finished is False
    events, _ = feed.read("r1", 1, timeout=0)
    assert events == [{"type": "step", "step": 0}]


def test_read_reports_finished_after_close():
    feed = LiveFeed()
    feed.open("r1")
    feed.push("r1", {"type": "start"})
    feed.close("r1")
    events, finished = feed.read("r1", 0, timeout=0)
    assert len(events) == 1 and finished is True


def test_read_of_an_unknown_request_is_empty_and_finished():
    assert LiveFeed().read("nope", 0, timeout=0) == ([], True)
    assert LiveFeed().has("nope") is False


def test_push_to_an_unopened_or_closed_request_is_ignored():
    feed = LiveFeed()
    feed.push("r1", {"type": "step"})
    feed.open("r2")
    feed.close("r2")
    feed.push("r2", {"type": "step"})
    assert feed.read("r1", 0, timeout=0) == ([], True)
    assert feed.read("r2", 0, timeout=0) == ([], True)


def test_read_waits_for_a_push():
    feed = LiveFeed()
    feed.open("r1")
    out = {}

    def reader():
        out["read"] = feed.read("r1", 0, timeout=5)

    t = threading.Thread(target=reader)
    t.start()
    feed.push("r1", {"type": "start"})
    t.join(timeout=5)
    assert out["read"] == ([{"type": "start"}], False)


def test_finished_feeds_beyond_the_cap_are_dropped_oldest_first():
    feed = LiveFeed(keep_finished=2)
    for rid in ("a", "b", "c"):
        feed.open(rid)
        feed.push(rid, {"type": "start"})
        feed.close(rid)
    assert [feed.has(r) for r in ("a", "b", "c")] == [False, True, True]


def test_an_open_feed_is_never_dropped():
    feed = LiveFeed(keep_finished=1)
    feed.open("running")
    for rid in ("a", "b"):
        feed.open(rid)
        feed.close(rid)
    assert feed.has("running") and not feed.has("a") and feed.has("b")
