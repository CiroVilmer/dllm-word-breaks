# ruff: noqa
"""Share of words by assigned-token count on MGSM questions, 5 langs x 2 tokenizers."""

import json, os, sys

os.environ["HF_HUB_OFFLINE"] = "1"
from collections import Counter
from dllm_planners.tokenization.words import NO_WORD, WordMap
from dllm_planners.tokenization.loading import load_tokenizer_specs

LANGS = ["en", "fr", "es", "de", "ru"]
by = {L: [] for L in LANGS}
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    if r["lang"] in by:
        t = r["text"].split("\n")
        body = "\n".join(t[:-1]) if len(t) > 1 else t[0]
        by[r["lang"]].append(body.split(":", 1)[1].strip() if ":" in body[:30] else body)
specs = load_tokenizer_specs(
    {"qwen2.5": ("fast-dllm-v2-7b", "v2"), "nemotron": ("nemotron-labs-diffusion-3b", "nemo")}
)
for key, spec in specs.items():
    for L in LANGS:
        c = Counter()
        for s in by[L]:
            wm = WordMap.from_offsets(s, spec.offsets(s), "letters")
            per = [0] * len(wm.words)
            for w in wm.word_id:
                if w != NO_WORD:
                    per[w] += 1
            c.update(min(n, 4) for n in per)
        W = sum(c.values())
        pairs = None
        print(
            key,
            L,
            "W",
            W,
            " ".join(f"{b}tok={100 * c[b] / W:.1f}%" for b in (1, 2, 3, 4)),
            f">=3tok={100 * (c[3] + c[4]) / W:.1f}%",
        )
