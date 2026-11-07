"""False-positive floor of the broken-word scorers on clean text (a smoke check of the metric, not
an experiment): the MGSM test questions in Spanish and English (juletxara/mgsm at a pinned
revision, 250 parallel items each) are tokenized with a model's tokenizer (tokenizer only, no
weights) and scored by `broken_words@1` and `broken_words@2` (decided rule, and "+sent": with
the opt-in `dup_skip_sentence_start`) through the same code path as model outputs (char spans
from `trace.pieces.char_spans`). Clean human text has no broken words, so every flag is a false
positive [hypothesis: MGSM's translations are clean; a real typo counts here too, and two were
found: "pertenencen", "que que"].

Usage:
    uv run python scripts/broken_words_floor.py [--model qwen2.5-1.5b-instruct-ar] \
        [--model llada-8b-instruct] [--show 10] [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from dllm_planners.metrics import broken_words as v1  # noqa: E402
from dllm_planners.metrics import broken_words_v2 as v2  # noqa: E402
from dllm_planners.metrics.words import EXCLUDED  # noqa: E402

MGSM_REPO = "juletxara/mgsm"
MGSM_REVISION = "b2f13d426afe3be8d69a7e739b36724db8b66bbc"
LANGS = ("es", "en")
STOP_ID = -1  # never a real token id: the texts have no stop token


def mgsm_questions(lang: str) -> list[str]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        MGSM_REPO,
        f"{lang}/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=MGSM_REVISION,
    )
    return [str(q) for q in pd.read_parquet(path)["question"]]


def load_tokenizer(model_key: str):
    from dllm_planners.api.tokenizers import load_registry_tokenizer
    from dllm_planners.models.registry import load_registry

    entry = load_registry()[model_key]
    return entry, load_registry_tokenizer(
        entry["hf_id"], entry["revision"], bool(entry.get("trust_remote_code", False))
    )


def as_trace(tokenizer, text: str, sample_id: str) -> dict:
    """A result.json-like dict of `text`: one token per forward (reveal_fwd = index), so nothing
    is co-revealed; only the words and their token splits matter here."""
    from dllm_planners.trace.pieces import char_spans

    ids = tokenizer.encode(text, add_special_tokens=False)
    spans = char_spans(tokenizer, ids)
    out_text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    tokens = [
        {"id": int(i), "piece": "", "reveal_fwd": k, "conf": 1.0, "forced": False, "char_span": s}
        for k, (i, s) in enumerate(zip(ids, spans, strict=True))
    ]
    return {
        "sample_id": sample_id,
        "output_text": out_text,
        "tokens": tokens,
        "stopped_by": "stop_token",
        "totals": {"n_generated": len(ids), "nfe_decode": len(ids)},
    }


def manifest_for(model_key: str, entry: dict) -> dict:
    return {
        "run_id": f"floor-{model_key}",
        "model": {"key": model_key, "stop_ids": [STOP_ID], "mask_id": STOP_ID, "paradigm": "x"},
        "planner": {"name": "floor", "count": {"rule": "top-k", "params": {"k": 1}}},
        "sampling": {"seed": 0},
    }


def rates(rows: list[dict], flag) -> dict:
    words = [r for r in rows if r["kind"] == "word" and r["skip"] not in EXCLUDED]
    multi = [r for r in words if r["multi_token"]]
    flagged = [r for r in words if flag(r)]
    return {
        "n_words": len(words),
        "n_multi": len(multi),
        "n_flagged": len(flagged),
        "per_100_words": 100 * len(flagged) / len(words) if words else None,
        "per_100_multi": 100 * sum(1 for r in flagged if r["multi_token"]) / len(multi)
        if multi
        else None,
        "flagged": sorted({r["norm"] for r in flagged}),
    }


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append")
    parser.add_argument("--show", type=int, default=10, help="flagged words to print per cell")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    models = args.model or ["qwen2.5-1.5b-instruct-ar", "llada-8b-instruct"]
    texts = {lang: mgsm_questions(lang) for lang in LANGS}
    lexicon2 = v2.get_lexicon()
    out = []
    for model_key in models:
        entry, tokenizer = load_tokenizer(model_key)
        manifest = manifest_for(model_key, entry)
        for lang in LANGS:
            r1, r2, r2s = [], [], []
            for k, text in enumerate(texts[lang]):
                trace = as_trace(tokenizer, text, f"mgsm-{lang}-{k:03d}")
                r1 += v1.score_sample(trace, manifest)
                r2 += v2.score_sample(trace, manifest, lang=lang, lexicon=lexicon2)
                r2s += v2.score_sample(
                    trace, manifest, lang=lang, lexicon=lexicon2, dup_skip_sentence_start=True
                )
            cells = {
                "v1 (es lexicon)": rates(r1, lambda r: r["oov"] is True or r["dup"] is True),
                **{
                    f"v2 tau={t}": rates(r2, lambda r, t=t: r["by_tau"][v2.tau_key(t)]["broken"])
                    for t in v2.TAUS
                },
                **{
                    f"v2 tau={t} +sent": rates(
                        r2s, lambda r, t=t: r["by_tau"][v2.tau_key(t)]["broken"]
                    )
                    for t in v2.TAUS
                },
            }
            for name, c in cells.items():
                out.append({"model": model_key, "lang": lang, "scorer": name, **c})
                shown = ", ".join(c["flagged"][: args.show])
                print(
                    f"{model_key:26s} {lang} {name:16s} words={c['n_words']:5d} "
                    f"multi={c['n_multi']:4d} flagged={c['n_flagged']:3d} "
                    f"per100w={c['per_100_words']:.2f} per100multi={c['per_100_multi']:.2f}"
                    f"  [{shown}]"
                )
    if args.json:
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
