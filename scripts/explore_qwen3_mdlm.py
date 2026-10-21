"""Explore decoding setups of Qwen3-0.6B-diffusion-mdlm with the OFFICIAL dLLM sampler (human-run).

Why: with a single block, greedy and low_confidence (the setup our harness reproduces exactly) the
chat answers are tiny ("Because of sunlight.") because the tail is filled with <|endoftext|> first.
This script loads the model ONCE and runs a small grid around what the dLLM authors ship, to see
which knob gives usable answers. Greedy only. It never uses the harness planners: the sampler is
the verbatim copy tests/support/official_mdlm.py (dLLM commit ca176752).

Usage (loads weights on the GPU; run from the repo root):
    uv run python scripts/explore_qwen3_mdlm.py --quick
    uv run python scripts/explore_qwen3_mdlm.py --out runs/explore_qwen3_mdlm.jsonl

Prompt formats (token ids; "ours" is token-identical to the authors' chat.py path, which patches
the tokenizer so that enable_thinking defaults to False, dllm/utils/models.py L211-224):
    ours            user turn only, enable_thinking=False (empty think block in the prompt)
    card_system     same plus the model card's system prompt "You are a helpful AI assistant."
    no_think_block  user turn only, enable_thinking=True (template stops at "assistant\\n")
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

MODEL_KEY = "qwen3-0.6b-mdlm"
STOP_ID = 151645  # <|im_end|> (tokenizer eos, the sampler's canvas filler and sample_trim's stop)
EOT_ID = 151643  # <|endoftext|> (pad; the SFT pads the tail with it and the model floods the tail)
EOT_TOKEN = "<|endoftext|>"
CARD_SYSTEM_PROMPT = "You are a helpful AI assistant."  # model card quick start
BF16_MIN_COMPUTE_MAJOR = 8  # Ampere or newer; Turing (RTX 2060) has no native bf16
ANSWER_PREVIEW_CHARS = 200

PROMPTS = (
    "¿Por qué el cielo es azul?",
    "¿Cuál es la capital de Francia?",
    "Explicá en una oración qué es la fotosíntesis.",
    "Why is the sky blue?",
)

# name -> (system prompt or None, chat template kwargs)
PROMPT_FORMATS: dict[str, tuple[str | None, dict[str, Any]]] = {
    "ours": (None, {"enable_thinking": False}),
    "card_system": (CARD_SYSTEM_PROMPT, {"enable_thinking": False}),
    "no_think_block": (None, {"enable_thinking": True}),
}

# EOS handling. begin_suppress_tokens zeroes the token's confidence AFTER the argmax (issue #48,
# mdlm.py L192-194): the token can still be predicted, it just is committed last. Not what the
# authors run in chat or eval (both leave it empty); exploratory only.
EOS_VARIANTS: dict[str, tuple[int, ...]] = {"none": (), "begin_suppress_eot": (EOT_ID,)}


@dataclass(frozen=True)
class RunSpec:
    """One decoding setup. `block_size == max_new_tokens` is the single-block (full) diffusion."""

    label: str
    prompt_format: str
    max_new_tokens: int
    block_size: int
    steps: int
    eos: str = "none"

    @property
    def num_blocks(self) -> int:
        return math.ceil(self.max_new_tokens / self.block_size)

    @property
    def forwards(self) -> int:
        """Model forwards of one sample() call: ceil(steps / blocks) per block, all blocks."""
        return self.num_blocks * math.ceil(self.steps / self.num_blocks)


def _spec(label: str, fmt: str, max_new: int, block: int, steps: int, eos: str = "none") -> RunSpec:
    return RunSpec(label, fmt, max_new, block, steps, eos)


def authors_recipes() -> list[RunSpec]:
    """The three decode configs the dLLM repo ships for this model, each with its own prompt."""
    return [
        # examples/a2d/mdlm/chat.py (and sample.py) SamplerConfig defaults
        _spec("authors chat.py", "ours", 128, 32, 128),
        # model card quick start: generate(steps=256, max_new_tokens=256, block_size=64)
        _spec("authors card", "card_system", 256, 64, 256),
        # a2d README gsm8k eval: max_new_tokens=steps=block_size=256 (single block)
        _spec("authors eval", "ours", 256, 256, 256),
    ]


def quick_grid() -> list[RunSpec]:
    return [_spec("ours (single block)", "ours", 128, 128, 128), *authors_recipes()[:2]]


def full_grid() -> list[RunSpec]:
    """Our format crossed over block, steps and EOS at 128 tokens, other formats one at a time."""
    specs = [_spec("ours (single block)", "ours", 128, 128, 128), *authors_recipes()]
    for eos in EOS_VARIANTS:
        for block in (128, 64, 32):
            for steps in (128, 64):
                specs.append(_spec(f"ours eos={eos}", "ours", 128, block, steps, eos))
    for fmt in ("card_system", "no_think_block"):
        for block in (128, 32):
            specs.append(_spec(f"{fmt}", fmt, 128, block, 128))
    return dedupe(specs)


def dedupe(specs: Sequence[RunSpec]) -> list[RunSpec]:
    """Drop repeated setups (keeping the first label) so no forward pass is paid twice."""
    seen: set[tuple] = set()
    out: list[RunSpec] = []
    for spec in specs:
        key = (spec.prompt_format, spec.max_new_tokens, spec.block_size, spec.steps, spec.eos)
        if key not in seen:
            seen.add(key)
            out.append(spec)
    return out


def estimate_forwards(specs: Sequence[RunSpec], n_prompts: int) -> int:
    return n_prompts * sum(spec.forwards for spec in specs)


def render_prompt(tokenizer: Any, fmt: str, question: str) -> str:
    system, kwargs = PROMPT_FORMATS[fmt]
    messages = [{"role": "user", "content": question}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **kwargs
    )


def build_prompt_ids(tokenizer: Any, fmt: str, question: str) -> list[int]:
    return tokenizer(render_prompt(tokenizer, fmt, question), add_special_tokens=False).input_ids


def authors_prompt_ids(tokenizer: Any, question: str) -> list[int]:
    """The authors' path: apply_chat_template(tokenize=True) with the enable_thinking default
    their patched tokenizer injects (False). Used to assert that "ours" is token-identical."""
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


@dataclass(frozen=True)
class Outcome:
    content_tokens: int  # generated tokens before the first <|im_end|>, minus <|endoftext|>
    endoftext: int  # <|endoftext|> in the whole generated region
    stopped: bool  # a <|im_end|> exists in the generated region
    masks_left: int


def analyze_generation(gen_ids: Sequence[int], mask_id: int) -> tuple[Outcome, list[int]]:
    """Summarise the generated region; also return the ids kept up to the first <|im_end|>."""
    stopped = STOP_ID in gen_ids
    kept = list(gen_ids[: gen_ids.index(STOP_ID)] if stopped else gen_ids)
    outcome = Outcome(
        content_tokens=sum(1 for tok in kept if tok != EOT_ID),
        endoftext=sum(1 for tok in gen_ids if tok == EOT_ID),
        stopped=stopped,
        masks_left=sum(1 for tok in gen_ids if tok == mask_id),
    )
    return outcome, kept


def format_row(index: int, total: int, spec: RunSpec, prompt_no: int, out: Outcome, secs: float):
    return (
        f"[{index:>3}/{total}] {spec.label[:22]:<22} fmt={spec.prompt_format:<14} "
        f"new={spec.max_new_tokens:<3} blk={spec.block_size:<3} steps={spec.steps:<3} "
        f"eos={spec.eos:<18} q{prompt_no} content={out.content_tokens:<3} "
        f"eot={out.endoftext:<3} stop={'y' if out.stopped else 'n'} {secs:5.1f}s"
    )


def summary_table(rows: Sequence[dict[str, Any]]) -> str:
    """Mean content tokens / <|endoftext|> / seconds per setup (all prompts)."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["label"], row["prompt_format"], row["max_new_tokens"], row["block_size"])
        key += (row["steps"], row["eos"])
        groups.setdefault(key, []).append(row)
    lines = ["label | fmt | new | blk | steps | eos | mean content | mean eot | mean s"]
    for key, items in groups.items():
        n = len(items)
        means = [
            sum(r[name] for r in items) / n for name in ("content_tokens", "endoftext", "secs")
        ]
        lines.append(
            " | ".join(str(part) for part in key) + " | " + " | ".join(f"{m:.1f}" for m in means)
        )
    return "\n".join(lines)


def resolve_dtype(name: str):
    import torch

    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    major, _minor = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16


def load_official_sampler_classes():
    """Import the verbatim dLLM sampler copy from tests/support.

    `uv run python scripts/...` puts scripts/ (not the repo root) first on sys.path, so the
    `tests` package is not importable until the root is added explicitly."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tests.support.official_mdlm import MDLMSampler, MDLMSamplerConfig

    return MDLMSampler, MDLMSamplerConfig


def run_one(sampler, config_cls, spec: RunSpec, ids: list[int], mask_id: int):
    import torch

    config = config_cls(
        max_new_tokens=spec.max_new_tokens,
        block_size=spec.block_size,
        steps=spec.steps,
        temperature=0.0,
        remasking="low_confidence",
        begin_suppress_tokens=list(EOS_VARIANTS[spec.eos]) or None,
    )
    torch.cuda.synchronize()
    start = time.perf_counter()
    canvas = sampler.sample([ids], config)[0].tolist()
    torch.cuda.synchronize()
    secs = time.perf_counter() - start
    outcome, kept = analyze_generation(canvas[len(ids) :], mask_id)
    return outcome, kept, canvas[len(ids) :], secs


def explore(args: argparse.Namespace) -> None:
    import torch
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")  # before transformers reads HF_HOME
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (the model is loaded on the GPU)")
    from dllm_planners.models.qwen3_mdlm import load_qwen3_mdlm
    from dllm_planners.models.registry import get_entry

    specs = quick_grid() if args.quick else full_grid()
    total_runs = len(specs) * len(PROMPTS)
    print(
        f"{len(specs)} setups x {len(PROMPTS)} prompts = {total_runs} runs, "
        f"~{estimate_forwards(specs, len(PROMPTS))} model forwards"
    )
    adapter, tokenizer = load_qwen3_mdlm(get_entry(MODEL_KEY), resolve_dtype(args.dtype))
    if tokenizer.convert_tokens_to_ids(EOT_TOKEN) != EOT_ID:
        raise SystemExit(f"{EOT_TOKEN!r} is not id {EOT_ID} in this tokenizer")
    sampler_cls, config_cls = load_official_sampler_classes()
    sampler = sampler_cls(model=adapter.model, tokenizer=tokenizer)
    out_file = open(args.out, "w", encoding="utf-8") if args.out else None  # noqa: SIM115
    rows: list[dict[str, Any]] = []
    done_forwards, done_secs = 0, 0.0
    try:
        for spec in specs:
            for prompt_no, question in enumerate(PROMPTS, start=1):
                ids = build_prompt_ids(tokenizer, spec.prompt_format, question)
                outcome, kept, gen, secs = run_one(
                    sampler, config_cls, spec, ids, adapter.spec.mask_id
                )
                done_forwards += spec.forwards
                done_secs += secs
                answer = tokenizer.decode(kept, skip_special_tokens=True)
                row = {
                    **asdict(spec),
                    **asdict(outcome),
                    "prompt_no": prompt_no,
                    "question": question,
                    "prompt_tokens": len(ids),
                    "answer": answer,
                    "gen_ids": gen,
                    "secs": round(secs, 3),
                    "dtype": str(adapter.model.dtype),
                }
                rows.append(row)
                print(format_row(len(rows), total_runs, spec, prompt_no, outcome, secs))
                print(f"        -> {answer[:ANSWER_PREVIEW_CHARS]!r}")
                if len(rows) == 1:
                    eta = (done_secs / done_forwards) * estimate_forwards(specs, len(PROMPTS))
                    print(
                        f"        (first run includes warm-up; rough total ETA {eta / 60:.1f} min)"
                    )
                if out_file:
                    out_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_file.flush()
    finally:
        if out_file:
            out_file.close()
    print("\n" + summary_table(rows))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument(
        "--quick", action="store_true", help="ours (single block) + authors chat.py + card only"
    )
    parser.add_argument("--out", type=Path, help="also write one JSON line per run to this file")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles are cp1252
    explore(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
