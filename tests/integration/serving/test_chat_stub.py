"""`serve.py --chat-stub`: the CPU stub model behind the real batched loop, for trying the chat
page in a browser without weights. Its text is noise made of real word tokens."""

import pytest

from dllm_planners.serving.backend import HarnessBackend
from dllm_planners.serving.stub import STUB_WORDS, StubChatModel, stub_loader
from tests.integration.serving.test_backend_stub import (
    MASK,
    PAD,
    STOP,
    V2,
    VOCAB,
    ChatTokenizer,
    req,
)


class SizedTokenizer(ChatTokenizer):
    """The R3 piece table needs len(tokenizer), as HF tokenizers have."""

    def __len__(self):
        return VOCAB


def word_ids(tokenizer):
    ids = set()
    for word in STUB_WORDS:
        for text in (word, " " + word):
            out = tokenizer(text, add_special_tokens=False, return_tensors="pt")
            ids.update(out.input_ids[0].tolist())
    return ids - {MASK, STOP, PAD}


def make_loader(**kw):
    return stub_loader(
        SizedTokenizer(vocab_size=VOCAB), mask_id=MASK, stop_id=STOP, pad_id=PAD, vocab=VOCAB, **kw
    )


def test_stub_model_only_predicts_word_tokens_or_stop():
    tok = SizedTokenizer(vocab_size=VOCAB)
    model = StubChatModel(
        allowed=sorted(word_ids(tok)), vocab=VOCAB, mask_id=MASK, stop_id=STOP, pad_id=PAD
    )
    row = model._row(("k",), 0)
    best = int(row.argmax())
    assert best in word_ids(tok) | {STOP}


def test_backend_on_the_stub_generates_word_tokens():
    gens = HarnessBackend(V2, loader=make_loader()).run([req(1), req(2)])
    allowed = word_ids(SizedTokenizer(vocab_size=VOCAB)) | {STOP}
    for gen in gens:
        assert gen.result["output_ids"] and set(gen.result["output_ids"]) <= allowed


def test_stub_delay_is_applied_per_forward(monkeypatch):
    import dllm_planners.serving.stub as stub

    sleeps = []
    monkeypatch.setattr(stub, "_sleep", sleeps.append)
    HarnessBackend(V2, loader=make_loader(delay_s=0.01)).run([req(1)])
    assert sleeps and set(sleeps) == {0.01}


def test_the_stub_needs_a_tokenizer_with_word_tokens():
    class Empty(SizedTokenizer):
        def __call__(self, text, **_kw):
            from types import SimpleNamespace

            import torch

            return SimpleNamespace(input_ids=torch.zeros((1, 0), dtype=torch.long))

    with pytest.raises(ValueError, match="no word tokens"):
        stub_loader(Empty(vocab_size=VOCAB), mask_id=MASK, stop_id=STOP, pad_id=PAD, vocab=VOCAB)()
