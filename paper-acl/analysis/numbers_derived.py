"""Differences, ratios and maxima of numbers that other modules registered. No new data:
each entry is plain arithmetic on registered values, so tables and text can print a
difference column without a second source of truth."""

from __future__ import annotations

from paperlib import Registry, pearson

ARMS = ("opw", "nap", "rp", "sb")
SQUARE = ("k1", "thr", "l2r", "pard", "qwen")


def register(reg: Registry) -> None:
    d = reg.derived
    # Table "contrast": rise of word breaks per language, k = 1 -> 4 (the published table gives
    # the levels and the difference of rises; the two rises are level differences).
    for scope in ("pooled", "mgsm", "flores", "ifeval"):
        for lang in ("es", "en"):
            d(
                f"t37.{scope}.rise.{lang}",
                lambda hi, lo: hi - lo,
                [f"wb.{scope}.k4.{lang}", f"wb.{scope}.k1.{lang}"],
                "+.2f",
                how="k4 minus k1",
            )
    # Table "square": language differences per planner.
    for dec in SQUARE:
        d(
            f"score.mgsm.{dec}.gap",
            lambda en, es: en - es,
            [f"score.mgsm.{dec}.en", f"score.mgsm.{dec}.es"],
            "+.1f",
            how="en minus es",
        )
        d(
            f"wb.pooled.{dec}.gap",
            lambda es, en: es - en,
            [f"wb.pooled.{dec}.es", f"wb.pooled.{dec}.en"],
            "+.2f",
            how="es minus en",
        )
    # NLD-3B under fixed k (appendix table): English minus Spanish MGSM accuracy, final-answer
    # extractor; AR, L2R and PARD have paired gaps registered as gap.nld{ar,l2r,pard}.gap.
    for dec in ("k2", "k4"):
        d(
            f"gap.nld{dec}.gap",
            lambda en, es: en - es,
            [f"nld.acc.{dec}.en", f"nld.acc.{dec}.es"],
            "+.1f",
            how="en minus es",
        )
    # Fine-tune: relative gain of M2 in Spanish tokens per pass, and the English-minus-Spanish
    # difference in tokens per pass before (M0) and after (M2) tuning.
    d(
        "ft.rtpf.m2.es",
        lambda m2, m0: 100.0 * (m2 / m0 - 1.0),
        ["ft.tpf.m2.es", "ft.tpf.m0.es"],
        ".0f",
        how="100 x (M2 / M0 - 1)",
    )
    d(
        "ft.cost.l4h.adapter",
        lambda m1, m2: (m1 + m2) / 2.0,
        ["ft.cost.l4h.m1", "ft.cost.l4h.m2"],
        ".0f",
        how="mean of the two adapters' training hours, rounded",
    )
    for m in ("m0", "m2"):
        d(
            f"ft.tpf.gap.{m}",
            lambda en, es: en - es,
            [f"ft.tpf.{m}.en", f"ft.tpf.{m}.es"],
            ".2f",
            how="en minus es",
        )
    # Largest change of the English word-break rate over the four grouping arms.
    d(
        "arm.maxabs.wb.pooled.en",
        lambda *v: max(abs(x) for x in v),
        [f"arm.{a}.wb.pooled.en.est" for a in ARMS],
        ".2f",
        how="max absolute value",
    )
    # Share of forward passes that PARD saves against the AR mode (percent), per language.
    for lang in ("en", "es", "bn"):
        d(
            f"nld.nfe.saved.{lang}",
            lambda ratio: 100.0 * (1.0 - ratio),
            [f"nld.nfe.ratio.{lang}"],
            ".0f",
            how="100 x (1 - ratio)",
        )
    # Prediction P4 of the Nemotron plan: mean absolute PARD-minus-AR accuracy difference in the
    # three languages the plan expected to be hardest and in the five it expected to be easiest.
    tiers = {"tier0": ("bn", "sw", "te"), "tier2": ("de", "es", "fr", "ja", "zh")}
    for name, langs in tiers.items():
        d(
            f"nld.p4.{name}",
            lambda *v: sum(abs(x) for x in v) / len(v),
            [f"nld.dacc.{lang}.est" for lang in langs],
            ".1f",
            how="mean absolute value",
            note="exploratory reading of the plan's proposed scoring rule; point estimates only",
        )
    # Tokens per pass against the accuracy of the AR mode, nine languages (Telugu and Swahili out).
    nine = ("en", "es", "de", "fr", "ru", "zh", "ja", "th", "bn")
    d(
        "nld.corr.acc.nine",
        lambda *v: pearson(v[: len(nine)], v[len(nine) :]),
        [f"nld.acc.ar.{lang}" for lang in nine] + [f"nld.tpf.pard.{lang}" for lang in nine],
        "+.2f",
        how="Pearson correlation of AR accuracy with PARD tokens per pass",
        note="exploratory; nine languages: " + ", ".join(nine),
    )
