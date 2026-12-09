# ruff: noqa
"""% multi-token words and tokens/word on MGSM questions, 5 languages, 2 tokenizers. Tokenizers only."""

import json, os, sys

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
from dllm_planners.tokenization.fertility import word_token_stats, WordTokenStats, _bootstrap
from dllm_planners.tokenization.loading import load_tokenizer_specs

LANGS = ["en", "es", "fr", "de", "ru"]
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
by_lang = {L: [] for L in LANGS}
for r in rows:
    if r["lang"] in by_lang:
        t = r["text"].split("\n")
        body = "\n".join(t[:-1]) if len(t) > 1 else t[0]  # drop the "step-by-step answer:" line
        body = (
            body.split(":", 1)[1].strip() if ":" in body[:30] else body
        )  # drop the "Question:" label
        by_lang[r["lang"]].append(body)
print({L: len(v) for L, v in by_lang.items()})
specs = load_tokenizer_specs(
    {
        "qwen2.5": ("fast-dllm-v2-7b", "Fast-dLLM v2"),
        "nemotron": ("nemotron-labs-diffusion-3b", "Nemotron 3B"),
    }
)
col = {"words": 0, "tokens": 1, "multi": 2, "assigned": 3}
print("tok lang n words tpw_all [ci] pct_multi [ci] tpw_assigned")
for key, spec in specs.items():
    for L in LANGS:
        st = [word_token_stats(s, spec.offsets(s)) for s in by_lang[L]]
        arr = np.array([[x.words, x.tokens, x.multi_token_words, x.assigned_tokens] for x in st])
        tot = sum(st, WordTokenStats(0, 0, 0, 0, 0))
        ci = _bootstrap(arr, col, 1000, 0)
        print(
            f"{key} {L} {len(st)} {tot.words} {tot.tokens / tot.words:.3f} [{ci['tpw'][0]:.3f},{ci['tpw'][1]:.3f}] "
            f"{100 * tot.multi_token_words / tot.words:.1f} [{ci['multi'][0]:.1f},{ci['multi'][1]:.1f}] {tot.assigned_tokens / tot.words:.3f}"
        )
