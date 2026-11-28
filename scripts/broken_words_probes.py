"""Smoke probes of `broken_words@2` (checks of the metric, not experiment results; no GPU, no
weights). Three probes, all printed:

- `truncations`: synthetic truncations. Words of wordfreq's ranks 2,000-20,000 (alphabetic, at
  least 7 letters), shuffled with `random.Random(seed)`, the first 600 cut at a random position
  in [3, len - 2]; cuts that are a word of either language's Hunspell are dropped. Counts how
  many of the rest the lexicon rescues as in-lexicon (Zipf >= tau) or as foreign (the other
  language), at each tau of TAUS. Words are scored as dictionary-checked multi-token words.
- `enclitics`: a few Spanish sentences with clitic pronouns glued to verbs, tokenized with a
  model tokenizer and scored, to see how v2 labels them.
- `empty-pieces`: how many words v1 counts as multi-token only because of an empty-text piece
  (a byte fragment), which v2 does not count: on the MGSM floor text (both tokenizers) and, with
  `--runs-dir`, on the runs of an experiment spec (`--spec`, read-only).

Usage:
    uv run python scripts/broken_words_probes.py [--seed 0] [--model KEY] \
        [--spec configs/experiments/h001-smoke.yaml --runs-dir runs]
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from dllm_planners.metrics import broken_words_v2 as v2  # noqa: E402
from dllm_planners.metrics.words import EXCLUDED, Word  # noqa: E402

PROBE_LANGS = ("es", "en")  # the probes read MGSM es/en texts only

ENCLITIC_TEXTS = (
    "Explícalo con un ejemplo sencillo.",
    "Dámelo ahora, por favor. Pónganselo en la mesa.",
    "Cuéntamelo despacio y dímelo otra vez.",
)


def _floor_module():
    spec = importlib.util.spec_from_file_location(
        "floor", ROOT / "scripts" / "broken_words_floor.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def truncations(lexicon, seed: int) -> None:
    import wordfreq

    rng = random.Random(seed)
    for lang in PROBE_LANGS:
        top = [
            w for w in wordfreq.top_n_list(lang, 20000)[2000:20000] if w.isalpha() and len(w) >= 7
        ]
        rng.shuffle(top)
        counts = {t: {"in_lexicon": 0, "foreign": 0, "candidate": 0} for t in v2.TAUS}
        examples: dict[str, list[str]] = {"in_lexicon": [], "foreign": []}
        n = 0
        for w in top[:600]:
            cut = w[: rng.randint(3, len(w) - 2)]
            if lexicon.in_hunspell(cut, lang) or lexicon.in_hunspell(cut, v2.OTHER_LANG[lang]):
                continue  # the cut is a real word of a dictionary
            n += 1
            ev = v2.evidence(lexicon, Word(0, cut, cut, 0, len(cut), False, None), lang)
            for t in v2.TAUS:
                if ev.known(t):
                    kind, z = "in_lexicon", ev.zipf
                elif ev.known(t, other=True):
                    kind, z = "foreign", ev.zipf_other
                else:
                    kind, z = "candidate", None
                counts[t][kind] += 1
                if t == v2.TAU and z is not None and len(examples[kind]) < 8:
                    examples[kind].append(f"{cut}({z:.2f})")
        print(f"truncations {lang}: n={n} (seed {seed})")
        for t in v2.TAUS:
            print(f"  tau={t}: {counts[t]}")
        print(f"  rescued at tau={v2.TAU}: in_lexicon {examples['in_lexicon']}")
        print(f"  rescued at tau={v2.TAU}: foreign {examples['foreign']}")


def enclitics(floor, lexicon, model_key: str) -> None:
    entry, tokenizer = floor.load_tokenizer(model_key)
    manifest = floor.manifest_for(model_key, entry)
    for k, text in enumerate(ENCLITIC_TEXTS):
        rows = v2.score_sample(
            floor.as_trace(tokenizer, text, f"e{k}"), manifest, lang="es", lexicon=lexicon
        )
        for r in rows[1:]:
            if r["multi_token"] and r["skip"] is None:
                print(
                    f"enclitic {model_key}: {r['word']!r} pieces={r['piece_texts']} "
                    f"zipf={r['zipf']} -> {r['subtype'] or 'ok'}"
                    + (
                        f" (donor {r['splice_donor']!r}, prefix word {r['splice_prefix_word']!r})"
                        if r["splice"]
                        else ""
                    )
                )


def _fake_multi(rows) -> tuple[int, int, list[str]]:
    """(words, words that are multi-token only through an empty-text piece, examples)."""
    n = fake = 0
    examples: set[str] = set()
    for r in rows:
        if r["kind"] != "word" or r["skip"] in EXCLUDED:
            continue
        n += 1
        if r["pieces"] >= 2 and not r["multi_token"]:
            fake += 1
            examples.add(r["word"])
    return n, fake, sorted(examples)[:10]


def empty_pieces(floor, lexicon, models, spec_path: Path | None, runs_dir: Path | None) -> None:
    texts = {lang: floor.mgsm_questions(lang) for lang in PROBE_LANGS}
    for model_key in models:
        entry, tokenizer = floor.load_tokenizer(model_key)
        manifest = floor.manifest_for(model_key, entry)
        for lang in PROBE_LANGS:
            rows = []
            for k, text in enumerate(texts[lang]):
                trace = floor.as_trace(tokenizer, text, f"m{k}")
                rows += v2.score_sample(trace, manifest, lang=lang, lexicon=lexicon)
            n, fake, ex = _fake_multi(rows)
            print(f"empty-pieces MGSM {model_key} {lang}: {fake} of {n} words {ex}")
    if spec_path is not None and runs_dir is not None:
        from dllm_planners.bench.spec import expand, load_spec

        spec = load_spec(spec_path)
        langs = {item.id: item.lang for item in spec.items}
        for cell in expand(spec):
            run_dir = runs_dir / cell.run_id
            if not (run_dir / "manifest.json").is_file():
                continue
            rows = v2.score_run(run_dir, langs=langs, lexicon=lexicon)
            n, fake, ex = _fake_multi(rows)
            print(f"empty-pieces {cell.run_id}: {fake} of {n} words {ex}")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", action="append")
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--runs-dir", type=Path)
    args = parser.parse_args(argv)
    models = args.model or ["qwen2.5-1.5b-instruct-ar", "llada-8b-instruct"]
    floor = _floor_module()
    lexicon = v2.get_lexicon()
    truncations(lexicon, args.seed)
    for model_key in models:
        enclitics(floor, lexicon, model_key)
    empty_pieces(floor, lexicon, models, args.spec, args.runs_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
