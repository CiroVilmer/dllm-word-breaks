"""Appendix numbers that the three experiment modules do not register: the old all-subtypes
metric, repetition and loop rates, the agreement of the masked-word rule, and GPU hours."""

from __future__ import annotations

import json
from collections.abc import Mapping

import numbers_exp1 as E
from paperlib import Registry, ifeval_language_exclusion, index_cells, items_files, load_items

CF = "results/comparison-final"
T37ALL = f"{CF}/checkpoint-1/tables/table37-all/table37.csv"
DESC = f"{CF}/checkpoint-1/tables/table37_descriptive.csv"
R3 = f"{CF}/checkpoint-0/tables/word_rule_agreement.json"
SPEC = "specs/comparison_experiment/spec-final/spec.md"
README_DET2 = f"{CF}/checkpoint-0/annotation-det2/README.md"
BW2 = "src/dllm_planners/metrics/broken_words_v2.py"
LOSSES = "src/dllm_planners/training/losses.py"
FT_DATA = "results/ft-es/data/data"
PROMPTS = f"{FT_DATA}/prompts-v1.counts.json"
FILTER = f"{FT_DATA}/filter-v1.manifest.json"
FT_RUN_M1 = "results/ft-es/training/runs/m1/manifest.json"
QWEN_EXPS = ["cp3-ar-mgsm", "cp3-ar-flores", "cp3-ar-ifeval"]


def word_rule_stats(payload: dict) -> dict[str, dict[str, float]]:
    """Per language: share of candidate tokens and of candidate pairs whose predicted word
    grouping agrees with the words of the final output, and the number of samples."""
    models = list(payload["models"].values())
    if len(models) != 1:
        raise ValueError("expected exactly one model in the word-rule agreement file")
    out = {}
    for lang, row in models[0]["by_language"].items():
        out[lang] = {
            "token": 100.0 * row["token_agree"] / row["candidates"],
            "pair": 100.0 * row["pair_agree"] / row["pairs"],
            "samples": float(row["samples"]),
            # the file's own denominator: decode rows with at least two evaluated candidates
            "conflict": 100.0 * row["steps_conflict_changed"] / row["steps_multi"],
        }
    return out


def prompts_by_source(payload: dict) -> dict[str, int]:
    """Prompts kept per source in the ft-es prompt-set counts file."""
    return {src: int(v["kept"]) for src, v in payload["counts"]["by_source"].items()}


def filter_rejections(payload: dict) -> dict[str, int]:
    """Drops of the ft-es filter, summed over sources: per reason, and the reason `capped` of
    Bactrian-X alone (`capped.bactrian-x`)."""
    out: dict[str, int] = {}
    for src, v in payload["counts"]["by_source"].items():
        for reason, n in v.get("rejected", {}).items():
            out[reason] = out.get(reason, 0) + int(n)
            if reason == "capped":
                out[f"capped.{src}"] = int(n)
    return out


def pooled_breaks_per_multi(
    idx: Mapping, excl: set[str], cell: tuple[str, str]
) -> dict[str, tuple[float, float, float]]:
    """Per language, for one decoder cell pooled over MGSM, FLORES+ and IFEval (IFEval pairs
    with a response-language instruction in either language dropped): (word breaks, multi-token
    words, breaks per 100 multi-token words as a ratio of sums)."""
    p = E.collect(idx, {"x": cell}, E.SCOPES["pooled"], E.WB_FIELDS, excl)
    out = {}
    for lang in E.LANGS:
        num = float(p.v[f"x.{lang}.num"].sum())
        multi = float(p.v[f"x.{lang}.multi"].sum())
        out[lang] = (num, multi, 100.0 * num / multi)
    return out


def register(reg: Registry) -> None:
    # The metric as first registered: every subtype (duplicates included), same contrast.
    where = {"scope": "pooled"}
    reg.cell(
        "t37all.pooled.est",
        T37ALL,
        where,
        "estimate",
        "+.2f",
        note="all subtypes: non_word, splice and duplicate",
    )
    reg.cell("t37all.pooled.lo", T37ALL, where, "ci95_low", "+.2f")
    reg.cell("t37all.pooled.hi", T37ALL, where, "ci95_high", "+.2f")
    reg.interval("t37all.pooled.ci", "t37all.pooled.lo", "t37all.pooled.hi")
    reg.cell("t37all.pooled.pairs", T37ALL, where, "n_pairs", "int")

    # Repeated words per 100 words and share of looping samples, pooled, k = 1 and k = 4.
    for k in ("k1", "k4"):
        for lang in ("es", "en"):
            sel = {"scope": "pooled", "setting": f"{k}-b16", "lang": lang}
            reg.cell(f"rep.pooled.{k}.{lang}", DESC, sel, "repetition_per_100", ".2f")
            reg.cell(f"loop.pooled.{k}.{lang}", DESC, sel, "loop_sample_rate", ".1f", scale=100)

    register_word_rule(reg)

    # Share of MGSM answers cut at the token cap, frontier planners and the AR source model.
    lengths = f"{CF}/checkpoint-4/analysis/tables/lengths.csv"
    for role in ("l2r", "pard", "qwen"):
        for lang in ("es", "en"):
            reg.cell(
                f"len.mgsm.{role}.{lang}.trunc",
                lengths,
                {"benchmark": "mgsm", "role": role, "lang": lang},
                "share_truncated",
                ".1f",
                scale=100,
            )

    register_design_constants(reg)
    register_qwen_pooled(reg)
    register_ft_data(reg)

    # NLD-3B on FLORES+: registered paired differences, decoder minus the AR mode of the same
    # weights, corpus chrF++ with the first-line cut (table T6 of the first Nemotron checkpoint).
    t6 = "results/nemotron/checkpoint-1/tables/report-20261128T231418Z/T6_paired_differences.csv"
    family = "AR -> diffusion, same weights (Nemotron)"
    for dec, label in (("l2r", "L2R"), ("pard", "PARD t=0.9"), ("k2", "k=2"), ("k4", "k=4")):
        for lang in ("es", "en"):
            sel = {"comparison": family, "benchmark": "flores", "decoder": label, "lang": lang}
            stem = f"nld.dchrf.flores.{dec}.{lang}"
            reg.cell(f"{stem}.est", t6, sel, "value", "+.1f")
            reg.cell(f"{stem}.lo", t6, sel, "ci_lo", "+.1f")
            reg.cell(f"{stem}.hi", t6, sel, "ci_hi", "+.1f")
            reg.interval(f"{stem}.ci", f"{stem}.lo", f"{stem}.hi")

    # GPU hours (NVIDIA L4), as each COST.md states them.
    cost = [
        ("cost.exp1.cp0", 3.85, f"{CF}/checkpoint-0/COST.md", r"13,857 s = 3\.85 h"),
        ("cost.exp1.cp1", 20.85, f"{CF}/checkpoint-1/COST.md", r"75,073 s = 20\.85 h"),
        ("cost.exp1.cp2", 10.91, f"{CF}/checkpoint-2/COST.md", r"39,268 s = 10\.91 h"),
        ("cost.exp1.cp3", 14.64, f"{CF}/checkpoint-3/COST.md", r"52,708 s = 14\.64 h"),
        ("cost.exp1.cp4", 4.33, f"{CF}/checkpoint-4/COST.md", r"15,573 s = 4\.33 h"),
        (
            "cost.nld.cp1",
            3.42,
            "results/nemotron/checkpoint-1/COST.md",
            r"\*\*3\.42 L4-hours counted",
        ),
        (
            "cost.nld.cp2",
            2.79,
            "results/nemotron/checkpoint-2/COST.md",
            r"\*\*2\.79 L4-hours counted",
        ),
        ("cost.ft.cp1", 3.89, "results/ft-es/checkpoint-1/COST.md", r"\*\*3\.89 L4-hours counted"),
    ]
    for key, value, rel, pattern in cost:
        reg.literal(key, value, ".2f", rel=rel, pattern=pattern)
    reg.derived(
        "cost.exp1.total",
        lambda *v: sum(v),
        [f"cost.exp1.cp{i}" for i in range(5)],
        ".1f",
        how="sum",
    )
    reg.derived(
        "cost.nld.total", lambda a, b: a + b, ["cost.nld.cp1", "cost.nld.cp2"], ".1f", how="sum"
    )
    register_cost_total(reg)


def register_word_rule(reg: Registry) -> None:
    # Masked-word rule: agreement with the words of the final output (pilot cells).
    stats = word_rule_stats(json.loads(reg.path(R3).read_text(encoding="utf-8")))
    for lang, row in stats.items():
        for name, fmt in (("token", ".1f"), ("pair", ".1f"), ("samples", "int")):
            reg.computed(
                f"r3.{name}.{lang}",
                row[name],
                fmt,
                source=f"{R3}: by_language.{lang} ({name}_agree over its denominator, in percent; samples as stored)",
                files=[R3],
            )
        reg.computed(
            f"r3.conflict.{lang}",
            row["conflict"],
            ".1f",
            source=(
                f"{R3}: by_language.{lang} steps_conflict_changed / steps_multi "
                "(= share_steps_conflict_changed), in percent"
            ),
            files=[R3],
            note="denominator: decode rows with at least two evaluated candidates (steps_multi)",
        )


COST_PARTS = [
    "cost.exp1.total",
    "cost.nld.total",
    "ft.cost.l4h.gen",
    "ft.cost.l4h.m1",
    "ft.cost.l4h.m2",
    "cost.ft.cp1",
    "ft.cost.cp2",
]


def register_cost_total(reg: Registry) -> None:
    """Sum of the hours that the compute table lists (the ft-es keys come from numbers_ftes)."""
    reg.derived(
        "cost.total",
        lambda *v: sum(v),
        COST_PARTS,
        ".2f",
        how="sum (the parts of the compute table)",
    )


def register_design_constants(reg: Registry) -> None:
    """Validation bars, annotation sheet sizes, splice prefix threshold, IFEval_es differences:
    constants that a named file states."""
    bars = (
        ("design.val.precision", 0.80, r"precision ≥ 0\.80 as a point estimate"),
        ("design.val.kappa", 0.60, r"Cohen's kappa ≥ 0\.60 on a double-labelled subset"),
    )
    for key, value, pattern in bars:
        reg.literal(key, value, ".2f", rel=SPEC, pattern=pattern)
    reg.literal(
        "design.sheet.unflagged.planned.lo",
        400,
        "int",
        rel=SPEC,
        pattern=r"400-800 random unflagged multi-token words",
    )
    reg.literal(
        "design.sheet.unflagged.planned.hi",
        800,
        "int",
        rel=SPEC,
        pattern=r"400-800 random unflagged multi-token words",
    )
    reg.literal(
        "design.sheet.flagged",
        100,
        "int",
        rel=README_DET2,
        pattern=r"per language 100 flagged words and 50 unflagged",
    )
    reg.literal(
        "design.sheet.unflagged",
        50,
        "int",
        rel=README_DET2,
        pattern=r"100 flagged words and 50 unflagged multi-token words",
    )
    reg.literal("design.zipf.prefix", 3.0, ".1f", rel=BW2, pattern=r"PREFIX_ZIPF = 3\.0")
    reg.literal(
        "ifeval.es.difflists",
        64,
        "int",
        rel=SPEC,
        pattern=r"64 instruction lists differ",
    )
    reg.literal(
        "ifeval.es.prompts",
        541,
        "int",
        rel=SPEC,
        pattern=r"BSC-LT/IFEval_es` test \| 541 \|",
    )
    reg.literal(
        "ifeval.es.difflang",
        18,
        "int",
        rel=SPEC,
        pattern=r"in 18 of 31 `response_language` instructions",
    )
    reg.literal(
        "ifeval.es.langtargets",
        31,
        "int",
        rel=SPEC,
        pattern=r"in 18 of 31 `response_language` instructions",
    )
    reg.literal("ft.loss.topk", 200, "int", rel=LOSSES, pattern=r"K = 200")
    reg.literal("ft.val.n", 256, "int", rel=FT_RUN_M1, pattern=r'"n_val_used": 256')


def register_qwen_pooled(reg: Registry) -> None:
    """Word breaks per 100 multi-token words of Qwen2.5-7B (AR), pooled over the three
    benchmarks, as `c2.pooled.<decoder>.<lang>.permulti` of numbers_exp1 does for the dLLM."""
    idx = index_cells(load_items(reg.root, QWEN_EXPS))
    res = pooled_breaks_per_multi(idx, ifeval_language_exclusion(idx), E.DECODERS["qwen"])
    for lang, (num, multi, rate) in res.items():
        reg.computed(
            f"c2.pooled.qwen.{lang}.permulti",
            rate,
            ".2f",
            source=(
                "C2 (exploratory): items.csv of cp3-ar-{mgsm,flores,ifeval}, qwen2.5-7b-instruct-ar "
                "ar-gen-b16, (bw_non_word + bw_splice) per 100 bw_multi, ratio of sums, IFEval "
                f"response-language exclusion; {num:,.0f} breaks over {multi:,.0f} multi-token words"
            ),
            files=items_files(QWEN_EXPS),
            status=E.EXPL,
        )


def register_ft_data(reg: Registry) -> None:
    """Prompt sources and filter drops of the fine-tune data, from the JSON files of the data run."""
    kept = prompts_by_source(json.loads(reg.path(PROMPTS).read_text(encoding="utf-8")))
    for src, key in (("gsm8k-es", "gsm8k"), ("bactrian-x", "bactrian")):
        reg.computed(
            f"ft.data.src.{key}",
            kept[src],
            "int",
            source=f"{PROMPTS}: counts.by_source.{src}.kept",
            files=[PROMPTS],
        )
    rej = filter_rejections(json.loads(reg.path(FILTER).read_text(encoding="utf-8")))
    spec = (
        ("ft.data.rej.cap", "capped", "capped, gsm8k-es + bactrian-x"),
        ("ft.data.rej.cap.bactrian", "capped.bactrian-x", "capped, bactrian-x"),
        ("ft.data.rej.lang", "not_spanish", "not_spanish, gsm8k-es + bactrian-x"),
        ("ft.data.rej.wrong", "wrong_answer", "wrong_answer, gsm8k-es"),
    )
    for key, field, what in spec:
        reg.computed(
            key,
            rej[field],
            "int",
            source=f"{FILTER}: counts.by_source.*.rejected ({what})",
            files=[FILTER],
        )
