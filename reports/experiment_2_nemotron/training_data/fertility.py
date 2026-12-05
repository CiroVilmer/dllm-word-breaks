# ruff: noqa: E501
"""Tokens per word of the NLD-3B tokenizer, to turn the census tokens into words.

Unit: English-equivalent words, the same for every language. Japanese, Chinese and Thai have no
spaces between words, so the project's word (a `\\p{L}+` run) is not a word there; a single unit
keeps the axis comparable. For each language:
    tokens per English-equivalent word = (tokens per English word) x (token cost vs English)
- tokens per English word: NLD-3B tokens over `\\p{L}+` words on the English Diverse-QA documents
  of the open nvidia/Nemotron-Pretraining-Dataset-sample (the genre the translations come from);
  95% percentile bootstrap over documents;
- token cost vs English: NLD-3B tokens of each parallel MGSM question over its English version,
  mean over 250 pairs with its bootstrap interval (scripts/token_cost.py, checkpoint 2 table).
Translated-Diverse-QA is a translation of English Diverse QA, so English-equivalent words estimate
how much source content each language received.
As a cross-check, the script also reports native tokens per `\\p{L}+` word on the census sample for
the languages written with spaces (undefined for ja, zh and th).

Writes data/fertility.csv (numbers only, no dataset text). Needs the cached census sample
(.cache/cc_v2_census/sample.jsonl, `cc_v2_language_census.py sample`) and downloads one small open
parquet. CPU only. Run from the repository root:
    uv run python reports/experiment_2_nemotron/training_data/fertility.py
Research note: vault/10-research/investigations/2026-12-01-training-data-nemotron-fastdllm.md.
Not reviewed by a human.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "data" / "fertility.csv"
SAMPLE = ROOT / ".cache" / "cc_v2_census" / "sample.jsonl"
TOKEN_COST = ROOT / "results/nemotron/checkpoint-2/tables/token_cost/token_cost.csv"
NLD = ("nvidia/Nemotron-Labs-Diffusion-3B", "0d51902da1f8869f83413ce642fab402fa5641e0")
OPEN_SAMPLE = (
    "nvidia/Nemotron-Pretraining-Dataset-sample",
    "3ad096e6394e487bb4f778733300da85275bb449",
)
ENGLISH_FILE = "Nemotron-CC-Diverse-QA/part_000000.parquet"
LANGUAGE_OF = {"cn": "zh"}
NO_SPACES = {"ja", "zh", "th"}
MGSM_LANGS = ["de", "es", "fr", "ja", "zh", "ru", "th"]  # MGSM languages present in the census
SEED, N_BOOT = 0, 2000


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import pyarrow.parquet as pq
    import regex
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    word = regex.compile(r"\p{L}+")
    tok = Tokenizer.from_file(hf_hub_download(NLD[0], "tokenizer.json", revision=NLD[1]))

    def per_doc(texts):
        t = np.array(
            [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)], dtype=float
        )
        w = np.array([len(word.findall(x)) for x in texts], dtype=float)
        return t, w

    en_path = hf_hub_download(
        OPEN_SAMPLE[0], ENGLISH_FILE, repo_type="dataset", revision=OPEN_SAMPLE[1]
    )
    t_en, w_en = per_doc(pq.read_table(en_path, columns=["text"]).column("text").to_pylist())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(t_en), size=(N_BOOT, len(t_en)))
    f_en = t_en.sum() / w_en.sum()
    f_en_draws = t_en[idx].sum(axis=1) / w_en[idx].sum(axis=1)
    f_en_lo, f_en_hi = np.percentile(f_en_draws, [2.5, 97.5])

    cost = {
        r["lang"]: r
        for r in csv.DictReader(open(TOKEN_COST, encoding="utf-8"))
        if r["tokenizer_id"] == "nemotron"
    }
    native = defaultdict(lambda: [0.0, 0.0])
    with open(SAMPLE, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            lang = LANGUAGE_OF.get(d["code"], d["code"])
            if lang in MGSM_LANGS and lang not in NO_SPACES:
                t, w = per_doc([d["text"]])
                native[lang][0] += t[0]
                native[lang][1] += w[0]

    rows = []
    for lang in MGSM_LANGS:
        c = cost[lang]
        ratio, r_lo, r_hi = float(c["mean_ratio"]), float(c["ci_lo"]), float(c["ci_hi"])
        tpw = f_en * ratio
        # interval of the product: independent sources, normal approximation on the log scale
        se = np.sqrt(
            ((np.log(f_en_hi) - np.log(f_en_lo)) / 3.92) ** 2
            + ((np.log(r_hi) - np.log(r_lo)) / 3.92) ** 2
        )
        rows.append(
            {
                "lang": lang,
                "english_tokens_per_word": f"{f_en:.4f}",
                "english_tokens_per_word_lo": f"{f_en_lo:.4f}",
                "english_tokens_per_word_hi": f"{f_en_hi:.4f}",
                "english_docs": len(t_en),
                "token_cost_vs_english": f"{ratio:.4f}",
                "token_cost_vs_english_lo": f"{r_lo:.4f}",
                "token_cost_vs_english_hi": f"{r_hi:.4f}",
                "tokens_per_english_equiv_word": f"{tpw:.4f}",
                "tokens_per_english_equiv_word_lo": f"{tpw * np.exp(-1.96 * se):.4f}",
                "tokens_per_english_equiv_word_hi": f"{tpw * np.exp(1.96 * se):.4f}",
                "native_tokens_per_word": ""
                if lang in NO_SPACES
                else f"{native[lang][0] / native[lang][1]:.4f}",
            }
        )
        print(
            rows[-1]["lang"],
            rows[-1]["tokens_per_english_equiv_word"],
            rows[-1]["native_tokens_per_word"],
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        f"English: {f_en:.3f} tokens per word [{f_en_lo:.3f}; {f_en_hi:.3f}] on {len(t_en)} documents; wrote {OUT.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
