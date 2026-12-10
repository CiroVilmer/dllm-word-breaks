"""Round-based orchestrator for simulated users (engineering project phase 5, approach A).

Each round:
1. the persona model writes the next message of every active persona, in file order;
2. the messages are posted to the chat server, in the order of a seeded think time;
3. the orchestrator waits for every reply.

The server thus receives up to N requests at once, so requests with the same decode settings can
share a batch. Every event is appended to the session transcript as it happens, so a run that
stops early (budget, server error, Ctrl-C) keeps what it did.

Budget, enforced in code between rounds: rounds, total posted turns, wall clock and the tokens
the persona model generates (run-wide); the prompt size is capped per persona. A failed turn ends
that persona (never retried: a retry would duplicate the user turn in the conversation); an
unreachable server ends the run. The first Ctrl-C stops posting and waits for the replies in
flight; a second one returns at once and lists the missing replies."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from dllm_planners.agents.chat import ChatModel
from dllm_planners.agents.client import ServerClient, ServerError, ServerUnavailable
from dllm_planners.agents.personas import (
    Persona,
    PersonaMessage,
    PersonaState,
    next_message,
    record_reply,
    record_sent,
)
from dllm_planners.agents.transcript import Transcript
from dllm_planners.serving.types import DecodeSettings, is_batched_model, validate_settings

SEED_STRIDE = 1000  # seed of persona i at turn t: run seed + SEED_STRIDE * i + t


@dataclass(frozen=True)
class RunBudget:
    max_rounds: int = 10
    max_turns_total: int = 100  # turns posted to the server over the run
    max_wall_s: float = 3600.0
    max_persona_tokens: int = 50000  # tokens the persona model generates over the run
    max_prompt_tokens: int = 24000  # per persona: its next prompt is not sent past this
    wait_timeout_s: float = 1800.0
    think_time_s: float = 0.0  # each post waits uniform [0, think_time_s] (seeded)


@dataclass(frozen=True)
class RunResult:
    stop_reason: str
    rounds: int
    posted: list[str]
    missing: list[str]  # posted request ids with no reply event
    personas: dict[str, str | None]  # persona id -> its end reason (None: still active)
    wall_s: float


# the keys of a planner: a persona's own planner replaces all of them, so no tau is left on a top-k
PLANNER_KEYS = ("planner", "tau", "k", "grouping")


class _HardStop(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason


@dataclass
class _Slot:
    index: int
    state: PersonaState
    conversation_id: str


class Orchestrator:
    def __init__(
        self,
        model: ChatModel,
        client: ServerClient,
        personas: list[Persona],
        settings: dict,
        *,
        budget: RunBudget | None = None,
        transcript: Transcript,
        seed: int = 0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        swap: bool = False,
        persona_settings: dict[str, dict] | None = None,
    ) -> None:
        self.model = model
        self.client = client
        self.personas = list(personas)
        self.settings = dict(settings)
        # persona id -> its own planner (count rule, its tau or k, grouping), replacing the run's;
        # the rest of the settings (max_new_tokens) stay the run's. Personas not listed keep it.
        self.persona_settings = {pid: dict(s) for pid, s in (persona_settings or {}).items()}
        self.budget = budget or RunBudget()
        self.transcript = transcript
        self.seed = seed
        self.clock = clock
        self.sleep = sleep
        self.rng = random.Random(seed)
        self.posted: list[str] = []
        self.answered: set[str] = set()
        self.persona_tokens = 0
        self.interrupted = False
        self.slots: list[_Slot] = []
        # --swap-models: the persona model and the server's model take turns on the GPU each
        # round, for two models that do not fit together (design 2026-12-04)
        self.swap = swap
        self.round: int | None = None
        self.info: dict | None = None

    # ---- run ----------------------------------------------------------------------------------

    def run(self) -> RunResult:
        self.t0 = self.clock()
        rounds = 0
        try:
            self._start()
            while True:
                reason = self._stop_reason(rounds)
                if reason:
                    break
                self.round = rounds
                self._round()
                rounds += 1
        except _HardStop as stop:
            reason = stop.reason
        except KeyboardInterrupt:  # any window not handled below still ends with a record
            reason = "interrupted"
        if self.swap:
            self._restore_gpu()
        return self._finish(reason, rounds)

    def _restore_gpu(self) -> None:
        """With --swap-models, a run can stop anywhere in a round (a limit, an error, Ctrl-C).
        Whatever the point, end in one state: the persona model released and the server's model
        released without hold, so the GPU is free and the next web chat reloads it (mid-round the
        server's model could be left loaded, or held so that chats fail). Best effort: a failure
        is a warning, never a crash."""
        if self.info is None:
            return  # the run never reached the server
        steps = (
            ("final_persona_release", getattr(self.model, "release", lambda: None)),
            ("final_server_release", lambda: self.client.release_model(hold=False)),
        )
        for step, fn in steps:
            t0 = self.clock()
            try:
                server_s = fn()
            except KeyboardInterrupt:
                self._write("warning", message=f"{step} skipped: interrupted")
                return
            except Exception as exc:
                self._write("warning", message=f"{step} failed: {exc}")
                return
            seconds = self.clock() - t0
            self._write(
                "swap",
                step=step,
                round=self.round,
                seconds=server_s if server_s is not None else seconds,
                wall_s=seconds,
            )

    def _start(self) -> None:
        try:
            info = dict(self.client.info())
        except ServerUnavailable as exc:
            self._write("warning", message=str(exc))
            raise _HardStop("server_unavailable") from exc
        except ServerError as exc:
            self._write(
                "warning",
                message=f"chat server error on /api/chat/info: {exc} (is serve.py running with "
                "--chat-model?)",
            )
            raise _HardStop("server_error") from exc
        info["batched"] = is_batched_model(info.get("model_key", ""))
        self.info = info
        self.transcript.write(
            "start",
            info=info,
            settings=self.settings,
            persona_settings={p.id: self._settings_for(p.id) for p in self.personas},
            personas=[asdict(p) for p in self.personas],
            budget=asdict(self.budget),
            seed=self.seed,
        )
        if not info["batched"]:
            self._write(
                "warning",
                message=f"server model {info.get('model_key')!r} is not batched: "
                "queue and batch numbers say little",
            )
        if len(self.personas) > int(info.get("max_batch") or 0):
            self._write(
                "warning",
                message=f"{len(self.personas)} personas > server max_batch "
                f"{info.get('max_batch')}: a round needs several jobs",
            )
        problems = self._settings_problems(info.get("model_key", ""))
        if problems:
            for problem in problems:
                self._write("warning", message=f"invalid decode settings: {problem}")
            raise _HardStop("invalid_settings")
        for i, p in enumerate(self.personas):
            try:
                cid = self.client.new_conversation()
            except ServerUnavailable as exc:
                raise _HardStop("server_unavailable") from exc
            except ServerError as exc:
                self._write("warning", message=f"cannot create a conversation: {exc}")
                raise _HardStop("server_error") from exc
            self.slots.append(_Slot(i, PersonaState(p), cid))
        if self.swap:  # the persona model writes first: the server must not hold its model
            self._swap("server_release", self.client.release_model)

    def _settings_for(self, persona_id: str) -> dict:
        """The decode settings a persona posts with: the run's, or its own planner over them."""
        own = self.persona_settings.get(persona_id)
        if not own:
            return dict(self.settings)
        kept = {k: v for k, v in self.settings.items() if k not in PLANNER_KEYS}
        return {**kept, **own}

    def _settings_problems(self, model_key: str) -> list[str]:
        """The server's own checks, run before anything is posted (same `validate_settings`), for
        the run's settings and every persona's own planner."""
        problems = []
        candidates = [(None, self.settings)] + [
            (p.id, self._settings_for(p.id)) for p in self.personas if p.id in self.persona_settings
        ]
        for pid, raw in candidates:
            try:
                found = validate_settings(model_key, DecodeSettings(**{**raw, "seed": self.seed}))
            except TypeError as exc:
                found = [str(exc)]
            problems += [f"persona {pid}: {m}" if pid else m for m in found]
        return problems

    def _stop_reason(self, rounds: int) -> str | None:
        b = self.budget
        if self.interrupted:
            return "interrupted"
        if all(s.state.ended for s in self.slots):
            return "all_ended"
        if rounds >= b.max_rounds:
            return "max_rounds"
        if len(self.posted) >= b.max_turns_total:
            return "max_turns_total"
        if self.persona_tokens >= b.max_persona_tokens:
            return "persona_token_limit"
        if self.clock() - self.t0 >= b.max_wall_s:
            return "max_wall_s"
        return None

    def _finish(self, reason: str, rounds: int) -> RunResult:
        missing = [rid for rid in self.posted if rid not in self.answered]
        wall_s = self.clock() - self.t0
        result = RunResult(
            stop_reason=reason,
            rounds=rounds,
            posted=list(self.posted),
            missing=missing,
            personas={s.state.persona.id: s.state.ended for s in self.slots},
            wall_s=wall_s,
        )
        self.transcript.write("end", **asdict(result))
        return result

    # ---- one round ----------------------------------------------------------------------------

    def _round(self) -> None:
        to_post = self._generate()
        if self.interrupted:
            return
        if self.swap and to_post:
            self._swap("persona_release", getattr(self.model, "release", lambda: None))
            self._swap("server_load", lambda: self.client.load_model(self.settings))
        posted = self._post(to_post)
        self._wait(posted)
        if self.swap and to_post:
            self._swap("server_release", self.client.release_model)

    def _swap(self, step: str, fn: Callable[[], float | None]) -> None:
        """One model load or release. `seconds` is wall time here; `server_s` is what the server
        measured on its worker thread. A failure ends the run: the next step would not fit."""
        t0 = self.clock()
        try:
            server_s = fn()
        except (ServerError, ServerUnavailable, TimeoutError, RuntimeError) as exc:
            self._write("warning", message=f"{step} failed: {exc}")
            raise _HardStop("swap_failed") from exc
        seconds = self.clock() - t0
        self._write(
            "swap",
            step=step,
            round=self.round,
            seconds=server_s if server_s is not None else seconds,
            wall_s=seconds,
        )

    def _generate(self) -> list[tuple[_Slot, PersonaMessage]]:
        out: list[tuple[_Slot, PersonaMessage]] = []
        for slot in self.slots:
            if slot.state.ended:
                continue
            if len(self.posted) + len(out) >= self.budget.max_turns_total:
                break
            try:
                msg = next_message(
                    self.model, slot.state, max_prompt_tokens=self.budget.max_prompt_tokens
                )
            except KeyboardInterrupt:
                if self.interrupted:
                    raise _HardStop("interrupted") from None
                self._interrupt()
                return []
            if isinstance(msg, str):
                self._end(slot, msg)
                continue
            self.persona_tokens += msg.completion_tokens
            self._write(
                "message",
                persona=slot.state.persona.id,
                text=msg.text,
                end=msg.end,
                raw=msg.raw,
                prompt_tokens=msg.prompt_tokens,
                completion_tokens=msg.completion_tokens,
            )
            if msg.text is None:
                self._end(slot, "ended")
                continue
            out.append((slot, msg))
        return out

    def _post(self, to_post) -> list[tuple[_Slot, PersonaMessage, str]]:
        delays = [self.rng.uniform(0, self.budget.think_time_s) for _ in to_post]
        order = sorted(range(len(to_post)), key=lambda j: delays[j])
        posted: list[tuple[_Slot, PersonaMessage, str]] = []
        waited = 0.0
        for j in order:
            slot, msg = to_post[j]
            seed = self.seed + SEED_STRIDE * slot.index + slot.state.turns
            settings = {**self._settings_for(slot.state.persona.id), "seed": seed}
            try:
                if delays[j] > waited:
                    self.sleep(delays[j] - waited)
                    waited = delays[j]
                rid = self.client.post_turn(slot.conversation_id, msg.text, settings, False)
            except KeyboardInterrupt:
                # stop posting; what was posted is still waited for. A turn whose post was cut
                # mid-request may exist on the server without a request id here.
                if self.interrupted:
                    raise _HardStop("interrupted") from None
                self._interrupt()
                break
            except ServerUnavailable as exc:
                self._write("warning", message=str(exc))
                raise _HardStop("server_unavailable") from exc
            except ServerError as exc:
                self._write("warning", message=f"post rejected: {exc}")
                self._end(slot, "error")
                continue
            record_sent(slot.state, msg.text)
            self.posted.append(rid)
            self._write("posted", persona=slot.state.persona.id, request_id=rid, seed=seed)
            posted.append((slot, msg, rid))
        return posted

    def _wait(self, posted) -> None:
        for slot, msg, rid in posted:
            record, failure = self._wait_one(rid)
            if record is None:
                self._end(slot, failure)
                continue
            if record.get("status") != "ok":
                self.answered.add(rid)
                self._reply(slot, rid, record, None, None)
                self._end(slot, "error")
                continue
            try:
                bundle = self._bundle(rid)
            except ServerUnavailable as exc:
                raise _HardStop("server_unavailable") from exc
            except ServerError as exc:
                self._write("warning", message=f"bundle of {rid}: {exc}")
                self.answered.add(rid)
                self._reply(slot, rid, record, None, None)
                self._end(slot, "error")
                continue
            text = bundle["result"]["output_text"]
            n_generated = bundle["result"]["totals"].get("n_generated")
            self.answered.add(rid)
            record_reply(slot.state, text)
            self._reply(slot, rid, record, n_generated, text)
            if msg.end:
                self._end(slot, "ended")
            elif slot.state.turns >= slot.state.persona.max_turns:
                self._end(slot, "max_turns")

    def _wait_one(self, rid: str) -> tuple[dict | None, str]:
        """(the finished record, "") or (None, "timeout" | "error")."""
        while True:
            try:
                return self.client.wait_record(rid, timeout_s=self.budget.wait_timeout_s), ""
            except KeyboardInterrupt:
                if self.interrupted:
                    raise _HardStop("interrupted") from None
                self._interrupt()
            except TimeoutError as exc:
                self._write("warning", message=str(exc))
                return None, "timeout"
            except ServerUnavailable as exc:
                raise _HardStop("server_unavailable") from exc
            except ServerError as exc:
                self._write("warning", message=f"waiting for {rid}: {exc}")
                return None, "error"

    def _bundle(self, rid: str) -> dict:
        """The reply's bundle; a first Ctrl-C here is the soft stop, a second the hard one."""
        while True:
            try:
                return self.client.bundle(rid)
            except KeyboardInterrupt:
                if self.interrupted:
                    raise _HardStop("interrupted") from None
                self._interrupt()

    # ---- events -------------------------------------------------------------------------------

    def _interrupt(self) -> None:
        self.interrupted = True
        self._write(
            "interrupt",
            message="stopping: no new turns; waiting for the replies in flight (Ctrl-C again "
            "to exit now)",
        )

    def _reply(self, slot, rid, record, n_generated, text) -> None:
        self._write(
            "reply",
            persona=slot.state.persona.id,
            request_id=rid,
            record=record,
            n_generated=n_generated,
            text=text,
        )

    def _end(self, slot: _Slot, reason: str) -> None:
        if slot.state.ended:
            return
        slot.state.ended = reason
        self._write("persona_end", persona=slot.state.persona.id, reason=reason)

    def _write(self, kind: str, **fields) -> None:
        self.transcript.write(kind, **fields)
