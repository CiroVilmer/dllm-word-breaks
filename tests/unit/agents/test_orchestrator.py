"""The orchestrator against a fake client (no HTTP): seeds, errors, budget, Ctrl-C, warnings."""

from dllm_planners.agents.client import ServerError, ServerUnavailable
from dllm_planners.agents.orchestrator import Orchestrator, RunBudget
from dllm_planners.agents.personas import Persona
from dllm_planners.agents.transcript import Transcript
from tests.support.scripted_chat import ScriptedChatModel

SETTINGS = {"planner": "threshold-prefix", "tau": 0.9, "max_new_tokens": 64}


def persona(i, **kw):
    base = dict(id=f"p{i}", lang="es", topic="t", style="s", goal="g", max_turns=2)
    return Persona(**{**base, **kw})


class FakeClient:
    """Answers every request at once. `status` maps a request index to "error"; `raise_on_wait`
    maps a request index to an exception (a list: raised in order, then the wait succeeds)."""

    def __init__(self, *, status=None, raise_on_wait=None, raise_on_post=None, info=None):
        self.status = status or {}
        self.raise_on_wait = {k: list(v) for k, v in (raise_on_wait or {}).items()}
        self.raise_on_post = raise_on_post or {}
        self._info = info or {"model_key": "fast-dllm-v2-1.5b", "max_batch": 8}
        self.posts: list[dict] = []
        self.ids: list[str] = []

    def info(self):
        return self._info

    def new_conversation(self):
        return f"c{len(self.ids)}-{id(self) % 97}"

    def post_turn(self, cid, content, settings, isolated=False):
        index = len(self.posts)
        if index in self.raise_on_post:
            raise self.raise_on_post[index]
        self.posts.append(
            {"cid": cid, "content": content, "settings": settings, "isolated": isolated}
        )
        rid = f"r{index}"
        self.ids.append(rid)
        return rid

    def wait_record(self, rid, *, poll_s=0.2, timeout_s=600):
        index = int(rid[1:])
        pending = self.raise_on_wait.get(index)
        if pending:
            raise pending.pop(0)
        status = self.status.get(index, "ok")
        return {
            "request_id": rid,
            "conversation_id": "c",
            "turn": 0,
            "status": status,
            "run_id": None if status == "error" else f"chat-{rid}",
            "batch_id": "b",
            "batch_peers": [],
            "submitted_at": 0.0,
            "started_at": 0.0,
            "finished_at": 1.0,
            "error": "boom" if status == "error" else None,
        }

    def bundle(self, rid):
        return {"result": {"output_text": f"reply to {rid}", "totals": {"n_generated": 5}}}


def run(tmp_path, personas, client, replies=("msg",), budget=None, **kw):
    model = ScriptedChatModel(list(replies), completion_tokens=kw.pop("completion_tokens", 20))
    transcript = Transcript(tmp_path / "personas.jsonl")
    orch = Orchestrator(
        model,
        client,
        personas,
        SETTINGS,
        budget=budget or RunBudget(),
        transcript=transcript,
        sleep=lambda s: None,
        **kw,
    )
    return orch.run(), transcript.events(), model


def kinds(events, kind):
    return [e for e in events if e["kind"] == kind]


def test_seeds_settings_and_isolation(tmp_path):
    client = FakeClient()
    result, _, _ = run(tmp_path, [persona(0), persona(1)], client, seed=7)
    assert result.stop_reason == "all_ended"
    seeds = [p["settings"]["seed"] for p in client.posts]
    assert seeds == [7, 1007, 8, 1008]
    assert all(p["isolated"] is False for p in client.posts)
    assert all(p["settings"]["tau"] == 0.9 for p in client.posts)


def test_reply_events_carry_the_record_and_tokens(tmp_path):
    result, events, model = run(tmp_path, [persona(0, max_turns=1)], FakeClient())
    (reply,) = kinds(events, "reply")
    assert reply["record"]["status"] == "ok" and reply["n_generated"] == 5
    assert reply["text"] == "reply to r0"
    assert result.personas == {"p0": "max_turns"}


def test_error_record_ends_only_that_persona(tmp_path):
    result, _, _ = run(tmp_path, [persona(0), persona(1)], FakeClient(status={0: "error"}))
    assert result.personas == {"p0": "error", "p1": "max_turns"}
    assert len(result.posted) == 3


def test_timeout_ends_persona(tmp_path):
    client = FakeClient(raise_on_wait={0: [TimeoutError("slow")]})
    result, _, _ = run(tmp_path, [persona(0), persona(1)], client)
    assert result.personas["p0"] == "timeout" and result.personas["p1"] == "max_turns"


def test_server_unavailable_ends_run(tmp_path):
    client = FakeClient(raise_on_post={1: ServerUnavailable("down")})
    result, events, _ = run(tmp_path, [persona(0), persona(1)], client)
    assert result.stop_reason == "server_unavailable"
    assert kinds(events, "end")[0]["stop_reason"] == "server_unavailable"


def test_persona_token_cap_ends_run(tmp_path):
    budget = RunBudget(max_persona_tokens=50)
    result, _, _ = run(
        tmp_path, [persona(0, max_turns=5), persona(1, max_turns=5)], FakeClient(), budget=budget
    )
    assert result.stop_reason == "persona_token_limit"
    assert result.rounds == 2 and len(result.posted) == 4  # 40 after round 1, 80 after round 2


def test_max_turns_total_caps_generation(tmp_path):
    budget = RunBudget(max_turns_total=4)
    personas = [persona(i, max_turns=5) for i in range(3)]
    result, events, _ = run(tmp_path, personas, FakeClient(), budget=budget)
    assert result.stop_reason == "max_turns_total" and len(result.posted) == 4
    assert len(kinds(events, "message")) == 4


def test_max_rounds(tmp_path):
    result, _, _ = run(
        tmp_path, [persona(0, max_turns=9)], FakeClient(), budget=RunBudget(max_rounds=3)
    )
    assert result.stop_reason == "max_rounds" and result.rounds == 3


def test_first_interrupt_waits_for_replies_then_stops(tmp_path):
    client = FakeClient(raise_on_wait={0: [KeyboardInterrupt()]})
    result, events, _ = run(tmp_path, [persona(0, max_turns=5), persona(1, max_turns=5)], client)
    assert result.stop_reason == "interrupted" and result.rounds == 1
    assert len(kinds(events, "reply")) == 2 and result.missing == []
    assert len(kinds(events, "interrupt")) == 1


def test_second_interrupt_exits_and_lists_missing(tmp_path):
    client = FakeClient(raise_on_wait={0: [KeyboardInterrupt(), KeyboardInterrupt()]})
    result, events, _ = run(tmp_path, [persona(0, max_turns=5), persona(1, max_turns=5)], client)
    assert result.stop_reason == "interrupted"
    assert result.missing == ["r0", "r1"]
    assert kinds(events, "end")[0]["missing"] == ["r0", "r1"]


def test_end_marker_only_posts_nothing(tmp_path):
    personas = [persona(0, opening="Hola", max_turns=3), persona(1, opening="Hi", max_turns=1)]
    # p0 opens, then its first model reply is only the marker
    result, _, _ = run(tmp_path, personas, FakeClient(), replies=("[END]",))
    assert result.personas == {"p0": "ended", "p1": "max_turns"}
    assert len(result.posted) == 2


def test_end_marker_with_text_posts_then_ends(tmp_path):
    result, events, _ = run(
        tmp_path, [persona(0, max_turns=5)], FakeClient(), replies=("Gracias [END]",)
    )
    assert result.personas == {"p0": "ended"} and len(result.posted) == 1
    assert kinds(events, "persona_end")[0]["reason"] == "ended"


def test_warns_on_unbatched_or_small_max_batch(tmp_path):
    client = FakeClient(info={"model_key": "llada-8b-instruct", "max_batch": 1})
    transcript = Transcript(tmp_path / "personas.jsonl")
    settings = {"planner": "threshold", "tau": 0.9, "max_new_tokens": 64}
    personas = [persona(0, max_turns=1), persona(1, max_turns=1)]
    model = ScriptedChatModel(["msg"])
    Orchestrator(model, client, personas, settings, transcript=transcript).run()
    events = transcript.events()
    assert len(kinds(events, "warning")) == 2
    assert kinds(events, "start")[0]["info"]["batched"] is False


def test_wall_clock_budget(tmp_path):
    ticks = iter(range(0, 1000, 10))
    budget = RunBudget(max_wall_s=25)
    result, _, _ = run(
        tmp_path, [persona(0, max_turns=9)], FakeClient(), budget=budget, clock=lambda: next(ticks)
    )
    assert result.stop_reason == "max_wall_s"


# ---- final review fixes ---------------------------------------------------------------------


def test_interrupt_during_think_time_stops_posting_and_finishes(tmp_path):
    calls = []

    def sleep(s):
        calls.append(s)
        if len(calls) == 1:
            raise KeyboardInterrupt

    model = ScriptedChatModel(["msg"])
    transcript = Transcript(tmp_path / "personas.jsonl")
    personas = [persona(0, max_turns=5), persona(1, max_turns=5)]
    result = Orchestrator(
        model,
        FakeClient(),
        personas,
        SETTINGS,
        budget=RunBudget(think_time_s=5.0),
        transcript=transcript,
        sleep=sleep,
    ).run()
    events = transcript.events()
    assert result.stop_reason == "interrupted"
    assert result.missing == []  # whatever was posted got its reply
    assert kinds(events, "end") and len(kinds(events, "reply")) == len(result.posted)


class InterruptingClient(FakeClient):
    def __init__(self, where, times=1, **kw):
        super().__init__(**kw)
        self.where, self.times = where, times

    def _maybe(self, where):
        if self.where == where and self.times > 0:
            self.times -= 1
            raise KeyboardInterrupt

    def post_turn(self, cid, content, settings, isolated=False):
        self._maybe("post")
        return super().post_turn(cid, content, settings, isolated)

    def bundle(self, rid):
        self._maybe("bundle")
        return super().bundle(rid)


def test_interrupt_during_post_waits_for_what_was_posted(tmp_path):
    client = InterruptingClient("post")
    result, events, _ = run(tmp_path, [persona(0, max_turns=5), persona(1, max_turns=5)], client)
    assert result.stop_reason == "interrupted"
    assert result.missing == [] and kinds(events, "end")


def test_interrupt_during_bundle_still_records_the_reply(tmp_path):
    client = InterruptingClient("bundle")
    result, events, _ = run(tmp_path, [persona(0, max_turns=5)], client)
    assert result.stop_reason == "interrupted"
    assert len(kinds(events, "reply")) == 1 and result.missing == []


def test_second_interrupt_anywhere_still_finishes(tmp_path):
    client = InterruptingClient("bundle", times=2, raise_on_wait={0: [KeyboardInterrupt()]})
    result, events, _ = run(tmp_path, [persona(0, max_turns=5)], client)
    assert result.stop_reason == "interrupted" and result.missing == ["r0"]
    assert kinds(events, "end")


class InfoErrorClient(FakeClient):
    def info(self):
        raise ServerError(404, "Not Found")


def test_server_error_on_info_ends_run_with_a_hint(tmp_path):
    result, events, _ = run(tmp_path, [persona(0)], InfoErrorClient())
    assert result.stop_reason == "server_error"
    assert any("--chat-model" in w["message"] for w in kinds(events, "warning"))
    assert kinds(events, "end")


def test_server_error_on_wait_ends_only_that_persona(tmp_path):
    client = FakeClient(raise_on_wait={0: [ServerError(500, "boom")]})
    result, _, _ = run(tmp_path, [persona(0), persona(1)], client)
    assert result.personas == {"p0": "error", "p1": "max_turns"}
    assert result.missing == ["r0"]


def test_personas_out_of_turns_end_in_the_same_round(tmp_path):
    budget = RunBudget(max_rounds=2)
    result, _, model = run(tmp_path, [persona(0), persona(1)], FakeClient(), budget=budget)
    assert result.stop_reason == "all_ended" and result.rounds == 2
    assert result.personas == {"p0": "max_turns", "p1": "max_turns"}
    assert len(model.seen) == 4


def test_invalid_settings_end_the_run_before_posting(tmp_path):
    model = ScriptedChatModel(["msg"])
    transcript = Transcript(tmp_path / "personas.jsonl")
    client = FakeClient()
    result = Orchestrator(
        model,
        client,
        [persona(0)],
        {"planner": "topk", "max_new_tokens": 64},
        transcript=transcript,
    ).run()
    assert result.stop_reason == "invalid_settings" and client.posts == []
    assert any("needs k" in w["message"] for w in kinds(transcript.events(), "warning"))


# ---- models take turns on the GPU (--swap-models, design 2026-12-04) ---------------------------


class SwapClient(FakeClient):
    """FakeClient that logs model load / release into a shared list."""

    def __init__(self, log, *, fail_load=False, **kw):
        super().__init__(**kw)
        self.log = log
        self.fail_load = fail_load

    def load_model(self, settings):
        self.log.append("server_load")
        if self.fail_load:
            raise ServerError(500, "CUDA out of memory")
        return 2.5

    def release_model(self, *, hold=True):
        self.log.append("server_release" if hold else "server_release_unheld")
        return 0.5

    def post_turn(self, cid, content, settings, isolated=False):
        self.log.append("post")
        return super().post_turn(cid, content, settings, isolated)


def swap_run(tmp_path, client, log, personas):
    model = ScriptedChatModel(["msg"])
    model.release = lambda: log.append("persona_release")
    orig_chat = model.chat

    def chat(messages, tools):
        log.append("persona_chat")
        return orig_chat(messages, tools)

    model.chat = chat
    transcript = Transcript(tmp_path / "personas.jsonl")
    orch = Orchestrator(
        model, client, personas, SETTINGS, transcript=transcript, sleep=lambda s: None, swap=True
    )
    return orch.run(), transcript.events()


def test_swap_order_each_round(tmp_path):
    log = []
    result, events = swap_run(tmp_path, SwapClient(log), log, [persona(0, max_turns=1)])
    assert result.stop_reason == "all_ended"
    # start: the server releases whatever it held; round 1: persona writes, then the swap
    assert log[:6] == [
        "server_release",
        "persona_chat",
        "persona_release",
        "server_load",
        "post",
        "server_release",
    ]
    swaps = kinds(events, "swap")
    assert [s["step"] for s in swaps[:4]] == [
        "server_release",
        "persona_release",
        "server_load",
        "server_release",
    ]
    load = next(s for s in swaps if s["step"] == "server_load")
    assert load["seconds"] == 2.5 and load["round"] == 0


def test_swap_off_by_default_never_calls_load(tmp_path):
    log = []
    client = SwapClient(log)
    run(tmp_path, [persona(0, max_turns=1)], client)
    assert "server_load" not in log and "server_release" not in log


def test_failed_server_load_stops_the_run_with_a_warning(tmp_path):
    log = []
    result, events = swap_run(tmp_path, SwapClient(log, fail_load=True), log, [persona(0)])
    assert result.stop_reason == "swap_failed"
    assert "post" not in log
    assert any("CUDA out of memory" in w["message"] for w in kinds(events, "warning"))
    # the persona message written before the failure is still on disk
    assert kinds(events, "message")


def test_swap_run_ends_with_the_gpu_free_and_the_server_unheld(tmp_path):
    log = []
    result, events = swap_run(tmp_path, SwapClient(log), log, [persona(0, max_turns=1)])
    assert log[-2:] == ["persona_release", "server_release_unheld"]
    assert [s["step"] for s in kinds(events, "swap")][-2:] == [
        "final_persona_release",
        "final_server_release",
    ]


def test_swap_run_stopped_mid_round_still_frees_the_gpu(tmp_path):
    """Inspector finding 2026-12-05: a stop after the server loaded (here a failing post) left
    the server's model loaded. Now every stop ends with both models released."""

    class FailingPost(SwapClient):
        def post_turn(self, cid, content, settings, isolated=False):
            self.log.append("post")
            raise ServerUnavailable("gone for a moment")

    log = []
    result, events = swap_run(tmp_path, FailingPost(log), log, [persona(0, max_turns=2)])
    assert result.stop_reason == "server_unavailable"
    assert log.index("server_load") < log.index("post")  # stopped with the server's model loaded
    assert log[-2:] == ["persona_release", "server_release_unheld"]


# ---- each persona asks for its own planner (--planners, 2026-12-10) ----------------------------


def test_each_persona_posts_with_its_own_planner(tmp_path):
    client = FakeClient()
    own = {"p1": {"planner": "topk", "k": 8, "grouping": "one-per-word"}}
    result, events, _ = run(tmp_path, [persona(0), persona(1)], client, persona_settings=own)
    assert result.stop_reason == "all_ended"
    # the fake gives both conversations one id; the seed names the persona (SEED_STRIDE = 1000)
    first = [p["settings"] for p in client.posts if p["settings"]["seed"] < 1000]
    second = [p["settings"] for p in client.posts if p["settings"]["seed"] >= 1000]
    assert first and second
    # p0 keeps the run's planner; p1's planner replaces the count and grouping rule (no tau left)
    assert all(s["planner"] == "threshold-prefix" and s["tau"] == 0.9 for s in first)
    assert all(
        s["planner"] == "topk"
        and s["k"] == 8
        and s["grouping"] == "one-per-word"
        and "tau" not in s
        for s in second
    )
    assert all(s["max_new_tokens"] == 64 for s in first + second)
    (start,) = kinds(events, "start")
    assert start["persona_settings"]["p1"]["planner"] == "topk"
    assert start["persona_settings"]["p0"]["planner"] == "threshold-prefix"


def test_an_invalid_persona_planner_ends_the_run_before_posting(tmp_path):
    client = FakeClient()
    own = {"p0": {"planner": "topk"}}
    result, events, _ = run(tmp_path, [persona(0)], client, persona_settings=own)
    assert result.stop_reason == "invalid_settings" and client.posts == []
    assert any("p0" in w["message"] and "needs k" in w["message"] for w in kinds(events, "warning"))
