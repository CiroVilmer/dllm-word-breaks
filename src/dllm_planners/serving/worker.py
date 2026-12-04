"""The single worker thread: the only code that runs the backend (ADR-0012: one GPU thread,
serialized jobs; ADR-0015: a batch of compatible requests is one job).

Requests wait in arrival order; `scheduler.next_batch` picks each job. Every request of a job
ends with a record on disk: `ok` with its run, or `error` with the exception text, and the thread
keeps serving the next job either way.

One clock (`clock`, wall time by default) stamps `submitted_at`, `started_at` and `finished_at`,
so queue wait and run time can be read from a record."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from dllm_planners.serving.scheduler import next_batch
from dllm_planners.serving.store import Generation, ServerRecord, ServerStore
from dllm_planners.serving.types import GenerationRequest, new_request_id

logger = logging.getLogger(__name__)


class Backend(Protocol):
    model_key: str
    batched: bool

    def run(self, requests: Sequence[GenerationRequest]) -> list[Generation]:
        """One generation per request, in the same order."""
        ...


class _Control:
    """One call to run on the worker thread between jobs, and its outcome."""

    def __init__(self, fn: Callable[[], None]) -> None:
        self.fn = fn
        self.done = threading.Event()
        self.seconds = 0.0
        self.error: BaseException | None = None

    def run(self) -> None:
        t0 = time.perf_counter()
        try:
            self.fn()
        except Exception as exc:  # the caller re-raises it; the thread keeps serving
            self.error = exc
        self.seconds = time.perf_counter() - t0
        self.done.set()


class Worker:
    def __init__(
        self,
        backend: Backend,
        store: ServerStore,
        *,
        max_batch: int = 8,
        window_s: float = 0.05,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.backend = backend
        self.store = store
        self.max_batch = max_batch
        self.window_s = window_s
        self.clock = clock
        self._cond = threading.Condition()
        self._queue: list[GenerationRequest] = []
        self._unfinished: set[str] = set()  # queued or running
        self._running = False
        self._stopped = False
        self._thread: threading.Thread | None = None
        self._controls: list[_Control] = []  # model load / release, run before the next job

    def submit(self, req: GenerationRequest) -> None:
        with self._cond:
            self._queue.append(req)
            self._unfinished.add(req.request_id)
            self._cond.notify_all()

    @property
    def stopped(self) -> bool:
        with self._cond:
            return self._stopped

    def is_pending(self, request_id: str) -> bool:
        with self._cond:
            return request_id in self._unfinished

    def wait(self, request_id: str, timeout: float | None = None) -> ServerRecord | None:
        """Block until the request has finished or the worker stopped; its record (None if it
        never had one: unknown, or still queued when the worker stopped)."""
        with self._cond:
            self._cond.wait_for(
                lambda: request_id not in self._unfinished or self._stopped, timeout=timeout
            )
        return self.store.record(request_id)

    def control(self, fn: Callable[[], None], timeout: float | None = None) -> float:
        """Run `fn` on the worker thread (the only one that touches the backend, ADR-0012) after
        the running job and before any queued one; its seconds. Re-raises what `fn` raised."""
        item = _Control(fn)
        with self._cond:
            if self._stopped:
                raise RuntimeError("the worker has stopped")
            self._controls.append(item)
            self._cond.notify_all()
        if not item.done.wait(timeout):
            raise TimeoutError(f"model control did not run within {timeout} s")
        if item.error is not None:
            raise item.error
        return item.seconds

    def start(self) -> None:
        with self._cond:
            self._running = True
        self._thread = threading.Thread(target=self._loop, name="serving-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._stopped = True
            controls, self._controls = self._controls, []
            self._cond.notify_all()
        for item in controls:  # never ran: their callers must not wait forever
            item.error = RuntimeError("the worker has stopped")
            item.done.set()
        if self._thread is not None:
            self._thread.join()

    def _take_job(self) -> list[GenerationRequest] | _Control | None:
        """The next control or job, or None once stopped. Waits for requests or for the window
        to close."""
        with self._cond:
            while self._running:
                if self._controls:
                    return self._controls.pop(0)
                job = next_batch(
                    self._queue,
                    max_batch=self.max_batch,
                    window_s=self.window_s,
                    now=self.clock(),
                    batched_model=self.backend.batched,
                )
                if job:
                    taken = {r.request_id for r in job}
                    self._queue = [r for r in self._queue if r.request_id not in taken]
                    return job
                self._cond.wait(timeout=self.window_s if self._queue else None)
        return None

    def _loop(self) -> None:
        while (job := self._take_job()) is not None:
            if isinstance(job, _Control):
                job.run()
                continue
            try:
                self._run_job(job)
            except Exception as exc:  # the thread must outlive any job
                logger.exception(
                    "job of %s failed outside the backend", [r.request_id for r in job]
                )
                self._error_unrecorded(job, repr(exc))
            finally:
                with self._cond:
                    self._unfinished -= {r.request_id for r in job}
                    self._cond.notify_all()

    def _run_job(self, job: list[GenerationRequest]) -> None:
        batch_id = new_request_id()
        ids = [r.request_id for r in job]
        started = self.clock()
        try:
            generations = self.backend.run(job)
        except Exception as exc:  # any failure of a job must reach every request's record
            logger.exception("job %s failed", batch_id)
            for req in job:
                self._write_error(req, batch_id, ids, started, repr(exc))
            return
        for req, gen in zip(job, generations, strict=True):
            record = self._record(req, batch_id, ids, started, "ok", gen.manifest["run_id"])
            try:
                self.store.write_generation(gen, record)
                self.store.append_turn(
                    req.conversation_id, "assistant", gen.result["output_text"], req.request_id
                )
            except Exception as exc:
                logger.exception("writing request %s failed", req.request_id)
                self._write_error(req, batch_id, ids, started, f"write failed: {exc!r}")

    def _error_unrecorded(self, job: list[GenerationRequest], message: str) -> None:
        """Best effort: an error record for every request of the job that has none."""
        ids = [r.request_id for r in job]
        for req in job:
            try:
                if self.store.record(req.request_id) is None:
                    self._write_error(req, "unknown", ids, self.clock(), message)
            except Exception:
                logger.exception("could not record the failure of %s", req.request_id)

    def _record(self, req, batch_id, ids, started, status, run_id, error=None) -> ServerRecord:
        return ServerRecord(
            request_id=req.request_id,
            conversation_id=req.conversation_id,
            turn=req.turn,
            status=status,
            run_id=run_id,
            batch_id=batch_id,
            batch_peers=tuple(i for i in ids if i != req.request_id),
            submitted_at=req.submitted_at,
            started_at=started,
            finished_at=self.clock(),
            error=error,
        )

    def _write_error(self, req, batch_id, ids, started, message) -> None:
        self.store.write_error(self._record(req, batch_id, ids, started, "error", None, message))
