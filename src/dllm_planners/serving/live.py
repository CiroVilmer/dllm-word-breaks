"""Live events of running generations (engineering project, live streaming).

The worker opens a feed per request before its job runs; the backend pushes events from the
loops' passive step observer while it decodes; the worker closes the feed when the request has
its record. SSE streams read from any index and wait for more. A feed outlives its request so a
slow stream can still read the tail; only the newest `keep_finished` closed feeds are kept, and
an open feed is never dropped. Pushes to a request with no open feed are ignored: an event is
never what makes a generation fail."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any


class _Feed:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.closed = False


class LiveFeed:
    def __init__(self, *, keep_finished: int = 64) -> None:
        self.keep_finished = keep_finished
        self._cond = threading.Condition()
        self._feeds: OrderedDict[str, _Feed] = OrderedDict()

    def open(self, request_id: str) -> None:
        with self._cond:
            self._feeds[request_id] = _Feed()
            self._feeds.move_to_end(request_id)

    def push(self, request_id: str, event: dict[str, Any]) -> None:
        with self._cond:
            feed = self._feeds.get(request_id)
            if feed is None or feed.closed:
                return
            feed.events.append(event)
            self._cond.notify_all()

    def close(self, request_id: str) -> None:
        with self._cond:
            feed = self._feeds.get(request_id)
            if feed is None:
                return
            feed.closed = True
            self._feeds.move_to_end(request_id)
            closed = [rid for rid, f in self._feeds.items() if f.closed]
            for rid in closed[: max(0, len(closed) - self.keep_finished)]:
                del self._feeds[rid]
            self._cond.notify_all()

    def wait_open(self, request_id: str, *, timeout: float | None) -> bool:
        """Wait up to `timeout` seconds for the request's feed to exist; whether it does."""
        with self._cond:
            return self._cond.wait_for(lambda: request_id in self._feeds, timeout=timeout)

    def has(self, request_id: str) -> bool:
        with self._cond:
            return request_id in self._feeds

    def read(
        self, request_id: str, start: int, *, timeout: float | None
    ) -> tuple[list[dict[str, Any]], bool]:
        """Events from index `start` on, and whether the feed is closed. Waits up to `timeout`
        seconds when there is nothing new and the feed is still open. An unknown request reads
        as empty and closed."""
        with self._cond:
            self._cond.wait_for(
                lambda: (
                    (f := self._feeds.get(request_id)) is None or f.closed or len(f.events) > start
                ),
                timeout=timeout,
            )
            feed = self._feeds.get(request_id)
            if feed is None:
                return [], True
            return list(feed.events[start:]), feed.closed
