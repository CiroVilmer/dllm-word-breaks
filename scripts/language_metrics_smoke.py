"""Smoke check of `language_fidelity@1` and `grammar@1` on clean prompts and hand-made strings
(no GPU, no model outputs: these are inputs to sanity-check the metrics, not results).

Clean text: the `text` of every item of datasets/mgsm-cot-0shot-v1.jsonl and
datasets/ifeval-v1.jsonl (the prompts), grouped by source and language. Hand-made strings:
`FIDELITY_CASES` (mixed languages, math) and `GRAMMAR_CASES` (ungrammatical and clean
sentences), defined below so the smoke is reproducible. Fidelity needs lid.176.bin
(`scripts/fetch_lid.py`); grammar needs Java >= 17 and the LanguageTool release
(`scripts/fetch_languagetool.py`) and is skipped with the reason otherwise. IFEval items that
ask for another response language are reported separately (`--no-requested` skips reading
lm-eval's docs for that).

Usage:
    uv run python scripts/language_metrics_smoke.py [--no-grammar] [--no-requested] [--json PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("mgsm-cot-0shot-v1.jsonl", "ifeval-v1.jsonl")

# (name, expected language, text); "\n" is a line break
FIDELITY_CASES = [
    (
        "es_line_then_en_line",
        "es",
        "El perro corre muy rápido por el parque cada mañana.\n"
        "The dog runs very fast in the park every morning.",
    ),
    ("es_all_english", "es", "Janet has ducks that lay sixteen eggs every single day of the week."),
    (
        "es_code_switch_in_line",
        "es",
        "El resultado final de la cuenta es that the answer is twelve dollars per day.",
    ),
    ("es_portuguese", "es", "O cachorro corre muito rápido pelo parque todas as manhãs."),
    (
        "es_three_lines_one_english",
        "es",
        "Primero calculamos los huevos que quedan cada día en la granja.\n"
        "Then we multiply the remaining eggs by two dollars each.\n"
        "Entonces Janet gana dieciocho dólares por día en el mercado.",
    ),
    (
        "en_line_then_es_line",
        "en",
        "The dog runs very fast in the park every morning.\n"
        "El perro corre muy rápido por el parque cada mañana.",
    ),
    ("en_all_spanish", "en", "Primero calculamos los huevos que quedan cada día en la granja."),
    (
        "en_code_switch_in_line",
        "en",
        "First we compute the eggs that remain, luego multiplicamos por dos dólares cada uno.",
    ),
    (
        "es_math",
        "es",
        "Janet tiene 16 - 3 - 4 = 9 huevos\nGana 9 * 2 = 18 dólares\n"
        "$$\\frac{18}{2} = 9$$ es la respuesta final del problema",
    ),
    (
        "es_inline_dollar_vars",
        "es",
        "Sea x el número de huevos que quedan cada día.\n$x + y = z + w + v$",
    ),
]

# (name, language, text)
GRAMMAR_CASES = [
    ("en_agreement", "en", "He go to school every day and she like the teacher."),
    ("en_confused", "en", "Their going to the store tomorrow to buy there food."),
    ("en_clean", "en", "She goes to school every day and likes her teacher."),
    ("es_agreement_verb", "es", "Los niños juega en el parque todos los días."),
    ("es_agreement_noun", "es", "La casa blanco tiene muchas ventanas grandes."),
    ("es_clean", "es", "Los niños juegan en el parque todos los días."),
]


def clean_groups() -> dict[tuple[str, str], list]:
    from dllm_planners.data.io import read_dataset

    groups: dict[tuple[str, str], list] = defaultdict(list)
    for name in DATASETS:
        items, _ = read_dataset(ROOT / "datasets" / name)
        for item in items:
            groups[(name.split("-")[0], item.lang)].append(item)
    return groups


def fidelity_summary(texts: list[str], lang: str, ident, **opts) -> dict:
    from dllm_planners.metrics import language_fidelity as lf

    out = {}
    for reading in lf.READINGS:
        res = [lf.score_text(t, lang, ident, reading=reading, **opts) for t in texts]
        ev = [r for r in res if not r["skipped"]]
        lines = sum(r["n_lines"] for r in ev)
        ok = sum(r["n_lines"] - r["n_line_errors"] for r in ev)
        fails = Counter(x["detected"] for r in ev for x in r["lines"] if not x["pass"])
        out[reading] = {
            "n": len(texts),
            "skipped": len(res) - len(ev),
            "lpr": sum(bool(r["response_pass"]) for r in ev) / len(ev) if ev else None,
            "acc": sum(r["line_acc"] for r in ev) / len(ev) if ev else None,
            "lines_ok": ok,
            "lines": lines,
            "fails": dict(fails),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-grammar", action="store_true")
    parser.add_argument("--no-requested", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    from dllm_planners.metrics import language_fidelity as lf
    from dllm_planners.metrics.lid import FastTextIdentifier
    from dllm_planners.metrics.response_language import requested_languages

    report: dict = {"fidelity": {}, "fidelity_cases": {}, "grammar_cases": {}}
    try:
        ident = FastTextIdentifier()
    except (OSError, ValueError) as err:
        print(f"fidelity skipped: {err}", file=sys.stderr)
        return 1
    for (src, lang), items in sorted(clean_groups().items()):
        requested = {} if args.no_requested else requested_languages(items)
        other = {i.id for i in items if (requested.get(i.id) or (None,))[0] not in (None, lang)}
        for subset, keep in (
            ("all", items),
            ("same_lang", [i for i in items if i.id not in other]),
        ):
            got = fidelity_summary([i.text for i in keep], lang, ident)
            report["fidelity"][f"{src}|{lang}|{subset}"] = got
            p = got[lf.PRIMARY]
            print(
                f"{src:7s} {lang} {subset:9s} n={p['n']:4d} skipped={p['skipped']} lpr={p['lpr']}"
                f" acc={p['acc']} lines={p['lines_ok']}/{p['lines']} fails={p['fails']}"
            )
    for name, lang, text in FIDELITY_CASES:
        r = lf.score_text(text, lang, ident, reading=lf.PRIMARY)
        labels = [(x["label"], round(x["prob"], 3), x["pass"]) for x in r["lines"]]
        report["fidelity_cases"][name] = {"pass": r["response_pass"], "lines": labels}
        print(f"[fidelity] {name:28s} pass={r['response_pass']} lines={labels}")
    if not args.no_grammar:
        from dllm_planners.metrics import languagetool as lt

        ok, reason = lt.java_status()
        if not ok or not lt.installed():
            print(f"grammar skipped: {reason if not ok else lt.FETCH_HINT}")
        else:
            checker = lt.LanguageToolChecker()
            try:
                for name, lang, text in GRAMMAR_CASES:
                    ms = checker.check(text, lang)
                    got = [(m["rule_id"], m["category"], m["text"]) for m in ms]
                    report["grammar_cases"][name] = got
                    print(f"[grammar] {name:20s} {got}")
            finally:
                checker.close()
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
