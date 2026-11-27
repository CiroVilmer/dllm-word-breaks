"""HarnessBackend on CPU: the real batched loop over the stub model (no weights)."""

from types import SimpleNamespace

import torch

from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.serving.backend import HarnessBackend, encode_conversation
from dllm_planners.serving.types import DecodeSettings, GenerationRequest
from tests.support.stub_v2_batch import StubV2BatchModel

V2 = "fast-dllm-v2-1.5b"
MASK, STOP, PAD, VOCAB = 63, 62, 61, 64


class ManifestStub(StubV2BatchModel):
    """What make_manifest reads from a real model: config and one parameter's dtype."""

    config = SimpleNamespace(vocab_size=VOCAB, _attn_implementation="sdpa")

    def parameters(self):
        return iter([torch.zeros(1)])


class ChatTokenizer(FakeTokenizer):
    """FakeTokenizer plus the two calls a chat prompt needs."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **_kw):
        assert tokenize is False and add_generation_prompt is True
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def convert_ids_to_tokens(self, ids):
        """HF tokenizers also take one int (make_manifest looks up the mask token that way)."""
        if isinstance(ids, int):
            return super().convert_ids_to_tokens([ids])[0]
        return super().convert_ids_to_tokens(ids)

    def __call__(self, text, *, add_special_tokens, return_tensors):
        ids = torch.tensor([[ord(c) % 60 for c in text]])
        return SimpleNamespace(input_ids=ids)


class CountingLoader:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        model = ManifestStub(vocab=VOCAB, mask_id=MASK, stop_id=STOP, pad_id=PAD, seed=0)
        adapter = FastDLLMv2BatchAdapter(
            model, mask_id=MASK, stop_id=STOP, pad_id=PAD, block_cache=True
        )
        return adapter, ChatTokenizer(vocab_size=VOCAB)


def req(i, text="hola", seed=None):
    return GenerationRequest(
        request_id=f"r{i}",
        conversation_id=f"c{i}",
        turn=0,
        messages=({"role": "user", "content": text},),
        settings=DecodeSettings(
            "threshold-prefix", tau=0.9, max_new_tokens=64, seed=i if seed is None else seed
        ),
        isolated=False,
        submitted_at=0.0,
    )


def test_encode_conversation_renders_the_whole_history():
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    ids = encode_conversation(ChatTokenizer(), msgs, "cpu")
    assert ids.dim() == 1 and len(ids) == len("<user>a<assistant>b<assistant>")


def test_batch_of_three_returns_three_generations_in_order():
    backend = HarnessBackend(V2, loader=CountingLoader())
    gens = backend.run([req(1), req(2, "buenas tardes"), req(3)])
    assert [g.request_id for g in gens] == ["r1", "r2", "r3"]
    assert [g.result["sample_id"] for g in gens] == ["r1", "r2", "r3"]


def test_each_generation_has_steps_and_its_own_run_id():
    gens = HarnessBackend(V2, loader=CountingLoader()).run([req(1), req(2)])
    assert all(g.steps for g in gens)
    assert gens[0].manifest["run_id"] != gens[1].manifest["run_id"]
    assert all(g.result["totals"]["batch"]["batch_size"] == 2 for g in gens)


def test_seeds_are_per_request():
    gens = HarnessBackend(V2, loader=CountingLoader()).run([req(1, seed=7), req(2, seed=8)])
    assert [g.result["seed"] for g in gens] == [7, 8]
    assert [g.manifest["sampling"]["seed"] for g in gens] == [7, 8]


def test_the_model_loads_lazily_and_once():
    loader = CountingLoader()
    backend = HarnessBackend(V2, loader=loader)
    assert loader.calls == 0
    backend.run([req(1)])
    backend.run([req(2)])
    assert loader.calls == 1


def test_v2_backend_is_batched():
    assert HarnessBackend(V2, loader=CountingLoader()).batched is True


def test_manifest_records_the_realized_batch_size():
    gens = HarnessBackend(V2, loader=CountingLoader()).run([req(1), req(2), req(3)])
    assert [g.manifest["regime"]["engine"]["batch_size"] for g in gens] == [3, 3, 3]


def test_emit_streams_each_requests_start_and_revealing_steps():
    """Live streaming: the loops' step observer feeds `emit`; every step that reveals tokens is
    one `step` event, in trace order, with each token's text as the tokenizer decodes it."""
    events: dict[str, list[dict]] = {}
    gens = HarnessBackend(V2, loader=CountingLoader()).run(
        [req(1), req(2, "buenas tardes")],
        emit=lambda rid, event: events.setdefault(rid, []).append(event),
    )
    tok = ChatTokenizer(vocab_size=VOCAB)
    for gen in gens:
        got = events[gen.request_id]
        assert got[0] == {
            "type": "start",
            "live": True,
            "prompt_len": len(gen.result["prompt_ids"]),
            "max_new_tokens": 64,
        }
        revealing = [s for s in gen.steps if s.chosen]
        steps = got[1:]
        assert [e["type"] for e in steps] == ["step"] * len(revealing)
        for i, (event, rec) in enumerate(zip(steps, revealing, strict=True)):
            assert event["step"] == i and event["fwd"] == rec.fwd and event["role"] == rec.role
            assert event["positions"] == list(rec.chosen) and event["tokens"] == list(rec.tok)
            assert event["conf"] == list(rec.chosen_conf)
            assert event["display"] == [tok.decode([t]) for t in rec.tok]
            assert event["special"] == [t == STOP for t in rec.tok]


def test_emit_does_not_change_the_generations():
    plain = HarnessBackend(V2, loader=CountingLoader()).run([req(1), req(2)])
    live = HarnessBackend(V2, loader=CountingLoader()).run([req(1), req(2)], emit=lambda *_: None)
    assert [g.result["output_ids"] for g in live] == [g.result["output_ids"] for g in plain]
