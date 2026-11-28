"""AR profiles: pairing, validation and the CLI flags an AR model does not take (no weights)."""

import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import OneSlotWindow
from dllm_planners.models.ar import ARAdapter, ar_pair
from dllm_planners.models.registry import get_entry, load_registry
from dllm_planners.runs import (
    PROFILES,
    RunConfig,
    build_planner_for,
    build_windows_for,
    resolve_defaults,
    run_slug,
    validate_config,
)
from tests.support.tiny_ar import tiny_ar_model

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run.py"
spec = importlib.util.spec_from_file_location("run_cli_ar", SCRIPT)
run_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cli)

# Same-weights AR keys (`same_weights_as`, remote code) are not HF-causal-LM baselines: they have
# their own profile (Nemotron: NEMOTRON_AR_PROFILE, tests/unit/test_nemotron_ar_adapter.py).
AR_KEYS = [
    k
    for k, e in load_registry().items()
    if e.get("paradigm") == "autoregressive" and "same_weights_as" not in e
]
SAME_WEIGHTS_AR_KEYS = [
    k
    for k, e in load_registry().items()
    if e.get("paradigm") == "autoregressive" and "same_weights_as" in e
]


def test_every_ar_registry_key_has_a_profile():
    assert len(AR_KEYS) == 4
    assert set(AR_KEYS) <= set(PROFILES)
    assert SAME_WEIGHTS_AR_KEYS == ["nemotron-labs-diffusion-3b-ar"]
    assert set(SAME_WEIGHTS_AR_KEYS) <= set(PROFILES)
    assert all(PROFILES[k].autoregressive for k in SAME_WEIGHTS_AR_KEYS)


def test_pairs_with_required_when_ambiguous():
    cfg = RunConfig(model="qwen2.5-7b-instruct-ar")
    [problem] = validate_config(cfg)
    assert problem.startswith("--pairs-with is required; one of ")
    assert "dream-7b-instruct" in problem and "fast-dllm-v2-7b" in problem
    assert validate_config(replace(cfg, pairs_with="dream-7b-instruct")) == []
    assert validate_config(replace(cfg, pairs_with="fast-dllm-v2-7b")) == []


def test_pairs_with_must_be_a_pair_of_the_entry():
    cfg = RunConfig(model="qwen2.5-7b-instruct-ar", pairs_with="qwen3-0.6b-mdlm")
    [problem] = validate_config(cfg)
    assert "--pairs-with" in problem and "qwen3-0.6b-mdlm" in problem


def test_pairs_with_default_for_sole_pair():
    cfg = resolve_defaults(RunConfig(model="qwen3-0.6b-ar"))
    assert cfg.pairs_with == "qwen3-0.6b-mdlm"
    assert resolve_defaults(cfg) == cfg  # idempotent
    assert validate_config(RunConfig(model="qwen3-0.6b-ar")) == []


def test_ar_resolves_to_topk_k1_and_slug():
    cfg = resolve_defaults(RunConfig(model="qwen2.5-1.5b-instruct-ar"))
    assert (cfg.planner, cfg.k, cfg.steps, cfg.tau, cfg.block_size) == ("topk", 1, None, None, None)
    assert run_slug(cfg) == "qwen2.5-1.5b-instruct-ar-topk-1"
    assert build_planner_for(cfg).describe()["count"]["params"]["k"] == 1
    assert isinstance(build_windows_for(cfg), OneSlotWindow)


def test_pairs_with_rejected_for_a_dllm():
    cfg = RunConfig(model="qwen3-0.6b-mdlm", pairs_with="qwen3-0.6b-ar")
    assert "--pairs-with does not apply" in validate_config(cfg)[0]


@pytest.mark.parametrize(
    "fields, flag",
    [
        ({"tau": 0.9}, "--tau"),
        ({"k": 2}, "--k"),
        ({"planner": "topk", "k": 3}, "--k"),  # k=1 is what resolve_defaults sets: valid
        ({"steps": 8}, "--steps"),
        ({"block_size": 32}, "--block-size"),
        ({"alg": "entropy"}, "--alg"),
        ({"temperature": 0.7}, "--temperature"),
        ({"top_p": 0.9}, "--top-p"),
        ({"no_eos_suppress": True}, "--no-eos-suppress"),
    ],
)
def test_dllm_only_settings_rejected_for_ar(fields, flag):
    problems = validate_config(RunConfig(model="qwen3-0.6b-ar", **fields))
    assert len(problems) == 1 and flag in problems[0]


@pytest.mark.parametrize("flags", [["--tau", "0.9"], ["--steps", "8"], ["--block-size", "32"]])
def test_cli_rejects_dllm_flags_for_ar(capsys, flags):
    parser = run_cli.build_parser()
    args = parser.parse_args(["--model", "qwen3-0.6b-ar", "--prompt", "hi", *flags])
    with pytest.raises(SystemExit) as exc:
        run_cli.validate_args(parser, args)
    assert exc.value.code == 2
    assert flags[0] in capsys.readouterr().err


def test_cli_resolves_ar_defaults(capsys):
    parser = run_cli.build_parser()
    args = parser.parse_args(["--model", "qwen3-0.6b-ar", "--prompt", "hi"])
    run_cli.validate_args(parser, args)
    assert (args.pairs_with, args.planner, args.k) == ("qwen3-0.6b-mdlm", "topk", 1)
    parser = run_cli.build_parser()
    args = parser.parse_args(["--model", "qwen2.5-7b-instruct-ar", "--prompt", "hi"])
    with pytest.raises(SystemExit):
        run_cli.validate_args(parser, args)
    assert "--pairs-with is required" in capsys.readouterr().err


def test_ar_pair_spec():
    entry = get_entry("qwen2.5-7b-instruct-ar")
    dream = ar_pair(entry, "dream-7b-instruct")
    v2 = ar_pair(entry, "fast-dllm-v2-7b")
    assert (dream.stop_ids, dream.prompt, dream.dllm) == (
        (151645, 151643),
        "dllm-ids",
        "dream-7b-instruct",
    )
    assert (v2.stop_ids, v2.dllm) == ((151645,), "fast-dllm-v2-7b")
    llama = ar_pair(get_entry("llama-3-8b-instruct-ar"), "llada-8b-instruct")
    assert llama.prompt == "own-template"
    with pytest.raises(ValueError, match="not a paired dLLM"):
        ar_pair(entry, "llada-8b-instruct")


@pytest.mark.parametrize(
    "key, pair",
    [
        ("qwen3-0.6b-ar", "qwen3-0.6b-mdlm"),
        ("qwen2.5-1.5b-instruct-ar", "fast-dllm-v2-1.5b"),
        ("qwen2.5-7b-instruct-ar", "fast-dllm-v2-7b"),
        ("qwen2.5-7b-instruct-ar", "dream-7b-instruct"),
        ("llama-3-8b-instruct-ar", "llada-8b-instruct"),
    ],
)
def test_ar_stop_set_is_the_pairs(key, pair):
    """The loader kwargs carry the pair, so the adapter's stop set (and the StopPolicy built from
    it) is the pair's, never a function of the model name."""
    cfg = RunConfig(model=key, pairs_with=pair)
    profile = PROFILES[key]
    assert profile.loader_kwargs(cfg) == {"pair": pair}
    stop_ids = ar_pair(get_entry(key), pair).stop_ids
    adapter = ARAdapter(tiny_ar_model("qwen2"), name=pair, stop_ids=stop_ids)
    policy = profile.make_stop(adapter)
    assert isinstance(policy, StopPolicy)
    assert tuple(policy.stop_ids) == stop_ids and policy.early_exit is True


def test_qwen25_7b_pairs_have_different_stop_sets():
    entry = get_entry("qwen2.5-7b-instruct-ar")
    a = ar_pair(entry, "fast-dllm-v2-7b").stop_ids
    b = ar_pair(entry, "dream-7b-instruct").stop_ids
    assert a != b


def dllm_stop_ids(dllm: str) -> tuple[int, ...]:
    """The stop ids the paired dLLM's own adapter uses (code constants, not the registry)."""
    from dllm_planners.models import dream, fast_dllm_v2, llada, nemotron, qwen3_mdlm

    return {
        "nemotron-labs-diffusion-3b": (nemotron.STOP_ID,),
        "qwen3-0.6b-mdlm": (qwen3_mdlm.STOP_TOKEN_ID,),
        "fast-dllm-v2-1.5b": (fast_dllm_v2.STOP_TOKEN_ID,),
        "fast-dllm-v2-7b": (fast_dllm_v2.STOP_TOKEN_ID,),
        "dream-7b-instruct": dream.STOP_IDS,
        "llada-8b-instruct": llada.STOP_IDS,
    }[dllm]


def test_ar_stop_set_matches_pair():
    """Each Qwen pair's registry stop set equals the dLLM adapter's (as a set: Dream lists EOS
    first). Llama has its own tokenizer, so its ids cannot equal LLaDA's: only the count (EOT and
    EOS roles) and the order (EOT first, as LLaDA) are checked [code read; ids hypothesis]."""
    for key, entry in load_registry().items():
        for dllm in entry.get("pairs") or {}:
            ids = ar_pair(entry, dllm).stop_ids
            expected = dllm_stop_ids(dllm)
            if key.startswith("llama"):
                assert len(ids) == len(expected) and ids[0] == 128009  # <|eot_id|> first
            else:
                assert set(ids) == set(expected), (key, dllm)
