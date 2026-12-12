import json
import shutil

import pytest

from dllm_planners.api.errors import (
    Conflict,
    InvalidRequest,
    NotFound,
    TokenizerUnavailable,
    UnknownModel,
)
from dllm_planners.api.service import (
    _preview,
    compare,
    list_groups,
    list_runs,
    load_manifest,
    load_sample,
)
from dllm_planners.api.tokenizers import TokenizerCache
from dllm_planners.models.fake import FakeTokenizer
from dllm_planners.models.registry import get_entry
from dllm_planners.trace.io import read_result
from dllm_planners.trace.pieces import PRESENTATION_KEYS
from tests.support.links import make_directory_link
from tests.support.traces import add_sample, make_fake_run, set_adapter

REGISTRY_ENTRY = get_entry("qwen3-0.6b-mdlm")


def fake_loader(hf_id, revision, trust_remote_code):
    return FakeTokenizer()


def refuse_loader(hf_id, revision, trust_remote_code):
    raise AssertionError("no tokenizer may be loaded for a complete trace")


def strip_presentation(run_dir):
    """Rewrite result.json the way a trace written before Task 6 looks. Returns the original."""
    sample_dir = run_dir / "samples" / "s0"
    original = read_result(sample_dir)
    stripped = {
        **original,
        "tokens": [
            {k: v for k, v in token.items() if k != "char_span"} for token in original["tokens"]
        ],
        "totals": {k: v for k, v in original["totals"].items() if k != "words_out"},
    }
    for key in PRESENTATION_KEYS:
        stripped.pop(key)
    text = json.dumps(stripped, ensure_ascii=False) + "\n"
    (sample_dir / "result.json").write_text(text, encoding="utf-8", newline="\n")
    return original


def test_runs_of_one_prompt_form_one_group(tmp_path):
    make_fake_run(tmp_path, "20261021-000000-a", k=2)
    make_fake_run(tmp_path, "20261021-000001-b", k=3)
    make_fake_run(tmp_path, "20261021-000002-c", prompt_len=41)
    groups = list_groups(list_runs(tmp_path))
    assert sorted(len(group.runs) for group in groups) == [1, 2]
    pair = next(group for group in groups if len(group.runs) == 2)
    assert {run.run_id for run in pair.runs} == {"20261021-000000-a", "20261021-000001-b"}


def test_a_run_directory_outside_runs_is_not_listed(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    make_fake_run(runs_dir, "20261021-000013-inside")
    outside = make_fake_run(tmp_path / "elsewhere", "20261021-000014-outside")
    link = runs_dir / "20261021-000014-outside"
    make_directory_link(link, outside)
    assert [run.run_id for run in list_runs(runs_dir)] == ["20261021-000013-inside"]


def test_a_broken_run_is_skipped_not_fatal(tmp_path):
    make_fake_run(tmp_path, "20261021-000003-ok")
    broken = tmp_path / "20261021-000004-broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{not json", encoding="utf-8")
    assert [run.run_id for run in list_runs(tmp_path)] == ["20261021-000003-ok"]


def test_an_in_flight_tmp_sample_is_not_listed(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261025-000000-tmp")
    tmp_sample = run_dir / "samples" / "s1.tmp"
    shutil.copytree(run_dir / "samples" / "s0", tmp_sample)  # has result.json, mid-rename
    [run] = list_runs(tmp_path)
    assert run.sample_ids == ["s0"]


def test_a_complete_trace_needs_no_tokenizer(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000005-new")
    bundle = load_sample(run_dir, "s0", load_manifest(run_dir), TokenizerCache(refuse_loader))
    assert bundle.prompt.display == [
        bundle.result.id_display[str(i)] for i in bundle.result.prompt_ids
    ]
    # One stop token, at the end of the output: every other output token is content.
    assert bundle.summary.content_tokens == len(bundle.result.tokens) - 1


def test_an_old_trace_is_refilled_with_the_injected_tokenizer(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000006-old", hf_id=REGISTRY_ENTRY["hf_id"])
    original = strip_presentation(run_dir)
    bundle = load_sample(run_dir, "s0", load_manifest(run_dir), TokenizerCache(fake_loader))
    assert bundle.result.id_display == original["id_display"]
    assert bundle.result.prompt_sha256 == original["prompt_sha256"]
    assert [t.char_span for t in bundle.result.tokens] == [
        t["char_span"] for t in original["tokens"]
    ]
    assert bundle.result.totals.words_out == original["totals"]["words_out"]


def test_the_tokenizer_is_loaded_from_the_manifest_revision_with_registry_trust(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000012-manifest-id", hf_id=REGISTRY_ENTRY["hf_id"])
    strip_presentation(run_dir)
    manifest = load_manifest(run_dir)
    calls = []

    def loader(hf_id, revision, trust_remote_code):
        calls.append((hf_id, revision, trust_remote_code))
        return FakeTokenizer()

    load_sample(run_dir, "s0", manifest, TokenizerCache(loader))
    # The manifest revision is pinned at write time; trust_remote_code comes from the registry.
    assert manifest.model.revision != REGISTRY_ENTRY["revision"]
    assert calls == [
        (
            REGISTRY_ENTRY["hf_id"],
            manifest.model.revision,
            bool(REGISTRY_ENTRY["trust_remote_code"]),
        )
    ]


def test_remote_code_is_not_trusted_for_an_id_the_registry_did_not_vet(tmp_path):
    # The fake run's manifest says fake/fake-model; the registry entry of its key says otherwise.
    run_dir = make_fake_run(tmp_path, "20261021-000015-unvetted")
    strip_presentation(run_dir)
    assert REGISTRY_ENTRY["trust_remote_code"] is True

    with pytest.raises(TokenizerUnavailable, match="remote code"):
        load_sample(run_dir, "s0", load_manifest(run_dir), TokenizerCache(refuse_loader))


def test_an_old_trace_of_an_unregistered_model_is_rejected(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000007-unknown", model_key="not-in-registry")
    strip_presentation(run_dir)
    with pytest.raises(UnknownModel):
        load_sample(run_dir, "s0", load_manifest(run_dir), TokenizerCache(fake_loader))


def test_compare_reports_what_differs(tmp_path):
    make_fake_run(tmp_path, "20261021-000008-a", k=2)
    make_fake_run(tmp_path, "20261021-000009-b", k=3)
    response = compare(tmp_path, ["20261021-000008-a", "20261021-000009-b"])
    assert [row.run_id for row in response.runs] == ["20261021-000008-a", "20261021-000009-b"]
    assert "planner.count" in response.differing
    assert "model.key" not in response.differing


def test_compare_refuses_runs_of_different_prompts(tmp_path):
    make_fake_run(tmp_path, "20261021-000010-a")
    make_fake_run(tmp_path, "20261021-000011-b", prompt_len=41)
    with pytest.raises(Conflict):
        compare(tmp_path, ["20261021-000010-a", "20261021-000011-b"])


@pytest.mark.parametrize("ids", [["one"], ["a", "a"], ["a", "b", "c", "d", "e"]])
def test_compare_needs_two_to_four_distinct_runs(tmp_path, ids):
    with pytest.raises(InvalidRequest):
        compare(tmp_path, ids)


def chatml(*user_messages):
    """A ChatML prompt that ends where the model answers the last of these messages."""
    turns = "<|im_end|>\n<|im_start|>assistant\nyes<|im_end|>\n".join(
        f"<|im_start|>user\n{message}" for message in user_messages
    )
    system = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    return f"{system}{turns}<|im_end|>\n<|im_start|>assistant\n"


def test_the_preview_of_a_chat_prompt_is_the_first_user_message():
    assert _preview(chatml("¿Qué  hago\nen Bariloche?")) == "¿Qué hago en Bariloche?"


def test_the_preview_of_a_later_reply_names_it():
    prompt = chatml("¿Qué cocino?", "Gracias", "¿Y de postre?")
    assert _preview(prompt) == "¿Qué cocino? · respuesta 3"


def test_a_long_message_is_cut_and_keeps_its_reply():
    assert _preview(chatml("a" * 120, "más")) == "a" * 100 + "… · respuesta 2"


def test_a_prompt_with_no_chat_template_is_shown_from_its_start():
    assert _preview("Once upon\na time") == "Once upon a time"


def test_compare_names_the_prompt_the_runs_share(tmp_path):
    make_fake_run(tmp_path, "20261021-000015-a", k=2)
    make_fake_run(tmp_path, "20261021-000016-b", k=3)
    response = compare(tmp_path, ["20261021-000015-a", "20261021-000016-b"])
    assert response.prompt_preview == list_runs(tmp_path)[0].prompt_preview


def test_compare_accepts_adapter_runs_of_one_base(tmp_path):
    make_fake_run(tmp_path, "20261021-000017-a", model_key="nemotron-labs-diffusion-3b")
    tuned = make_fake_run(
        tmp_path, "20261021-000018-b", model_key="nemotron-labs-diffusion-3b-ft-m2"
    )
    set_adapter(tuned)
    response = compare(tmp_path, ["20261021-000017-a", "20261021-000018-b"])
    assert len(response.runs) == 2
    assert response.runs[0].model_key == "nemotron-labs-diffusion-3b"
    assert response.runs[1].model_key == "nemotron-labs-diffusion-3b-ft-m2"
    assert "model.key" in response.differing
    assert "model.adapter" in response.differing


def test_compare_refuses_different_base_weights(tmp_path):
    make_fake_run(tmp_path, "20261021-000019-a")
    make_fake_run(tmp_path, "20261021-000020-b", hf_id="fake/other-model")
    with pytest.raises(Conflict, match="different base weights"):
        compare(tmp_path, ["20261021-000019-a", "20261021-000020-b"])


def two_sample_runs(tmp_path, *run_ids):
    """Runs whose samples are s-0000 (the 40-token prompt) and s-0001 (a 41-token prompt named
    "second prompt"), the same in every run."""
    source = make_fake_run(tmp_path / "source", "20261021-000099-src", prompt_len=41)
    for run_id in run_ids:
        run_dir = make_fake_run(tmp_path, run_id)
        (run_dir / "samples" / "s0").rename(run_dir / "samples" / "s-0000")
        add_sample(run_dir, "s-0001", source / "samples" / "s0", prompt_text="second prompt")


def test_compare_uses_the_requested_sample(tmp_path):
    two_sample_runs(tmp_path, "20261021-000021-a", "20261021-000022-b")
    ids = ["20261021-000021-a", "20261021-000022-b"]
    response = compare(tmp_path, ids, sample_id="s-0001")
    assert [row.sample_id for row in response.runs] == ["s-0001", "s-0001"]
    assert response.prompt_preview == "second prompt"
    default = compare(tmp_path, ids)
    assert [row.sample_id for row in default.runs] == ["s-0000", "s-0000"]
    assert default.prompt_preview == "prompt"


def test_compare_sample_missing_in_one_run_is_not_found(tmp_path):
    two_sample_runs(tmp_path, "20261021-000023-a")
    make_fake_run(tmp_path, "20261021-000024-b")
    with pytest.raises(NotFound, match="20261021-000024-b"):
        compare(tmp_path, ["20261021-000023-a", "20261021-000024-b"], sample_id="s-0001")


def test_compare_rejects_a_malformed_sample_id(tmp_path):
    make_fake_run(tmp_path, "20261021-000025-a")
    make_fake_run(tmp_path, "20261021-000026-b")
    with pytest.raises(InvalidRequest):
        compare(tmp_path, ["20261021-000025-a", "20261021-000026-b"], sample_id="../x")
