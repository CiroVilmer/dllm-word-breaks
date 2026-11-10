# ruff: noqa: E501, B905, B007
"""Checkpoint 0 plots (2026-11-09). Reads the worker's tables and summaries; writes PNGs to checkpoint-0/plots/.
Run: uv run --no-project --with matplotlib python plot_cp0.py <results_dir>
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(sys.argv[1])
CK = R / "comparison-final" / "checkpoint-0"
T = CK / "tables"
OUT = CK / "plots"
OUT.mkdir(exist_ok=True)
SHA = "8b3b75a"
ES, EN = "#c2410c", "#1d4ed8"  # Spanish orange, English blue
DLLM, AR = "#7c3aed", "#059669"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def footer(fig, text):
    import textwrap

    fig.text(
        0.01,
        0.005,
        textwrap.fill(f"NVIDIA L4, bf16, commit {SHA}. {text}", 150),
        fontsize=6.5,
        color="#555",
        ha="left",
        va="bottom",
    )


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def save(fig, name):
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


# ---------- smoke: throughput, speedup, forwards ----------
t40 = rows(T / "table40.csv")
B = [1, 8, 16]


def get(lang, col):
    d = {int(r["batch"]): float(r[col]) for r in t40 if r["lang"] == lang}
    return [d[b] for b in B]


fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), sharex=True)
for col, (lang, title) in enumerate((("es", "Spanish"), ("en", "English"))):
    for row, (unit, dcol, acol) in enumerate(
        (
            ("tokens / s", "dllm_tokens_per_s", "ar_tokens_per_s"),
            ("words / s", "dllm_words_per_s", "ar_words_per_s"),
        )
    ):
        ax = axes[row][col]
        ax.plot(B, get(lang, dcol), "o-", color=DLLM, label="Fast-dLLM v2 (τ 0.9, sub-block cache)")
        ax.plot(B, get(lang, acol), "s-", color=AR, label="Qwen2.5-7B-Instruct (HF generate)")
        ax.set_xticks(B)
        ax.set_title(f"{title}: output {unit}")
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel(unit)
        if row == 1:
            ax.set_xlabel("batch size")
axes[0][0].legend(fontsize=8)
footer(
    fig,
    "MGSM pilot, n = 50 (B=1) / 48 (B=8,16) per language, one repeat, finished rows keep. Both models use the Qwen2.5 tokenizer (tokens/s comparable); words/s = \p{L}+ words. Source: tables/table40.csv",
)
save(fig, "smoke-throughput.png")

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.axhspan(2.54, 2.595, xmin=0, xmax=0.08, color="#999", alpha=0.4)
ax.annotate(
    "literature, B=1, A100\n(Fast-dLLM v2 Fig. 1): 2.54-2.60×",
    xy=(1, 2.57),
    xytext=(3, 2.45),
    fontsize=8,
    arrowprops=dict(arrowstyle="->", color="#666"),
)
ax.plot(B, get("es", "speedup_ar_over_dllm"), "o-", color=ES, label="Spanish")
ax.plot(B, get("en", "speedup_ar_over_dllm"), "o-", color=EN, label="English")
ax.axhline(1, color="k", lw=0.8, ls="--")
ax.text(16, 1.02, "parity", fontsize=8, ha="right")
ax.set_xticks(B)
ax.set_xlabel("batch size")
ax.set_ylabel("speedup = t_AR / t_dLLM")
ax.set_title("Fast-dLLM v2 speed relative to Qwen2.5-7B (>1 = dLLM faster)")
ax.legend()
ax.grid(alpha=0.3)
footer(
    fig,
    "MGSM pilot, same items both sides, one repeat. Source: tables/table40.csv, tables/literature-range.json",
)
save(fig, "smoke-speedup.png")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for lang, c in (("es", ES), ("en", EN)):
    axes[0].plot(B, get(lang, "dllm_tokens_per_forward"), "o-", color=c, label=lang)
    axes[1].plot(B, get(lang, "dllm_gen_forwards_per_word"), "o-", color=c, label=lang)
axes[0].set_title("tokens per forward (decode + commit)")
axes[1].set_title("forwards per output word (decode + commit)")
for ax in axes:
    ax.set_xticks(B)
    ax.set_xlabel("batch size")
    ax.grid(alpha=0.3)
    ax.legend()
footer(fig, "Fast-dLLM v2, τ 0.9, MGSM pilot. Source: tables/table40.csv")
save(fig, "smoke-forwards.png")


# ---------- broken words by benchmark ----------
def bw_rows(exp):
    return [r for r in rows(R / exp / "summary_broken_words_v2.csv") if r["tau"] == "1.5"]


SETS = [("k1", "k = 1"), ("k4", "k = 4"), ("tau0.9", "τ = 0.9")]
BENCH = [("mgsm", "MGSM"), ("flores", "FLORES+"), ("ifeval", "IFEval")]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, (b, bname) in zip(axes, BENCH):
    rr = bw_rows(f"cp0-pilot-{b}")
    for j, (lang, c) in enumerate((("es", ES), ("en", EN))):
        vals, lo, hi = [], [], []
        for s, _ in SETS:
            r = next(x for x in rr if x["setting"].startswith(s + "-") and x["lang"] == lang)
            v = float(r["broken_per_100_words"])
            vals.append(v)
            lo.append(v - float(r["broken_per_100_words_lo"]))
            hi.append(float(r["broken_per_100_words_hi"]) - v)
        xs = [i + (j - 0.5) * 0.38 for i in range(len(SETS))]
        ax.bar(xs, vals, 0.38, color=c, label=lang, yerr=[lo, hi], capsize=3, error_kw={"lw": 0.8})
    ax.set_xticks(range(len(SETS)))
    ax.set_xticklabels([n for _, n in SETS])
    ax.set_title(bname)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("broken words per 100 words")
axes[0].legend()
footer(
    fig,
    "Fast-dLLM v2, B = 16, Zipf τ 1.5, 50 pilot items per language; CI95 bootstrap by prompt. Source: results/cp0-pilot-*/summary_broken_words_v2.csv",
)
save(fig, "broken-words-by-benchmark.png")

# ---------- subtypes: duplicate vs non-word+splice ----------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=False)
for ax, (b, bname) in zip(axes, BENCH):
    rr = bw_rows(f"cp0-pilot-{b}")
    labels, dup, nws = [], [], []
    for s, sname in SETS[:2]:
        for lang in ("es", "en"):
            r = next(x for x in rr if x["setting"].startswith(s + "-") and x["lang"] == lang)
            w = int(r["n_words"])
            dup.append(100 * int(r["n_duplicate"]) / w)
            nws.append(100 * (int(r["n_non_word"]) + int(r["n_splice"])) / w)
            labels.append(f"{sname}\n{lang}")
    x = range(len(labels))
    ax.bar(x, nws, color="#b91c1c", label="non-word + splice")
    ax.bar(x, dup, bottom=nws, color="#9ca3af", label="duplicate")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(bname)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("per 100 words")
axes[0].legend(fontsize=8)
footer(
    fig,
    "Fast-dLLM v2, B = 16, Zipf τ 1.5, pilot. Counts from results/cp0-pilot-*/summary_broken_words_v2.csv",
)
save(fig, "broken-words-subtypes.png")

# ---------- batch effect ----------
b1 = bw_rows("cp0-batch1-mgsm")
b16 = bw_rows("cp0-pilot-mgsm")
fig, ax = plt.subplots(figsize=(7, 3.8))
labels = []
i = 0
for s, sname in (("k1", "k = 1"), ("k4", "k = 4")):
    for lang, c in (("es", ES), ("en", EN)):
        for k, (src, hatch, bl) in enumerate(((b1, "", "B = 1"), (b16, "//", "B = 16"))):
            r = next(x for x in src if x["setting"].startswith(s + "-") and x["lang"] == lang)
            v = float(r["broken_per_100_words"])
            ax.bar(
                i + k * 0.4,
                v,
                0.4,
                color=c,
                hatch=hatch,
                edgecolor="white",
                yerr=[
                    [v - float(r["broken_per_100_words_lo"])],
                    [float(r["broken_per_100_words_hi"]) - v],
                ],
                capsize=3,
            )
        labels.append((i + 0.2, f"{sname}\n{lang}"))
        i += 1.2
ax.set_xticks([p for p, _ in labels])
ax.set_xticklabels([t for _, t in labels])
ax.set_ylabel("broken words per 100 words")
ax.set_title("Batch effect, MGSM pilot: B = 1 (solid) vs B = 16 (hatched)")
ax.grid(axis="y", alpha=0.3)
footer(
    fig,
    "Fast-dLLM v2 top-k, τ_Z 1.5, 50 items per language, CI95. Source: results/cp0-batch1-mgsm, results/cp0-pilot-mgsm",
)
save(fig, "batch-effect-broken-words.png")


# ---------- token agreement ----------
def agr(name):
    d = json.load(open(T / name, encoding="utf-8"))
    return d["share_identical"], d["n_identical"], d["n_items"]


items = [
    ("v2 τ0.9 es, cache on", "check-d-es.json", ES),
    ("v2 τ0.9 es, cache off", "check-d-nocache-es.json", ES),
    ("v2 τ0.9 en, cache on", "check-d-en.json", EN),
    ("v2 τ0.9 en, cache off", "check-d-nocache-en.json", EN),
    ("v2 top-k k=1 (es+en)", "batch-effect-k1.json", "#6b7280"),
    ("v2 top-k k=4 (es+en)", "batch-effect-k4.json", "#6b7280"),
    ("Qwen AR es", "extra-ar-b1-vs-b16-es.json", AR),
    ("Qwen AR en", "extra-ar-b1-vs-b16-en.json", AR),
]
fig, ax = plt.subplots(figsize=(8, 4))
for i, (lab, f, c) in enumerate(items):
    sh, n, tot = agr(f)
    ax.barh(i, 100 * sh, color=c)
    ax.text(100 * sh + 1, i, f"{n}/{tot}", va="center", fontsize=8)
ax.set_yticks(range(len(items)))
ax.set_yticklabels([x[0] for x in items])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("% of items with identical output tokens, batch 16 vs batch 1")
ax.set_title("Token agreement between batch 16 and batch 1")
ax.grid(axis="x", alpha=0.3)
footer(
    fig,
    "MGSM pilot. Source: tables/check-d-*.json, batch-effect-k*.json, extra-ar-b1-vs-b16-*.json",
)
save(fig, "batch-agreement.png")

# ---------- fertility ----------
f35 = rows(T / "35.csv")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
toks = [r["tokenizer_id"] for r in f35 if r["lang"] == "es"]
for j, (lang, c) in enumerate((("es", ES), ("en", EN))):
    rr = [next(r for r in f35 if r["tokenizer_id"] == t and r["lang"] == lang) for t in toks]
    xs = [i + (j - 0.5) * 0.38 for i in range(len(toks))]
    axes[0].bar(xs, [float(r["tokens_per_word_all"]) for r in rr], 0.38, color=c, label=lang)
    axes[1].bar(xs, [float(r["pct_multi_token"]) for r in rr], 0.38, color=c, label=lang)
for ax, t in zip(axes, ("tokens per word", "% multi-token words")):
    ax.set_xticks(range(len(toks)))
    ax.set_xticklabels(toks)
    ax.set_title(t)
    ax.grid(axis="y", alpha=0.3)
axes[0].legend()
footer(
    fig,
    "FLORES+ devtest references, 1012 sentences per language, words = \\p{L}+. Source: tables/35.csv",
)
save(fig, "fertility.png")

# ---------- memory ----------
mem = rows(T / "memory.csv")
fig, ax = plt.subplots(figsize=(6, 3.4))
labs = [f"{r['model']}\n(B={r['batch']}, 1280 tokens)" for r in mem]
ax.bar(
    range(len(mem)),
    [float(r["peak_allocated_gib"]) for r in mem],
    0.35,
    label="peak allocated",
    color="#64748b",
)
ax.bar(
    [i + 0.35 for i in range(len(mem))],
    [float(r["peak_reserved_gib"]) for r in mem],
    0.35,
    label="peak reserved",
    color="#0f766e",
)
ax.axhline(22.0, color="r", ls="--", lw=1)
ax.text(1.35, 22.2, "22.0 GiB visible", color="r", fontsize=8, ha="right")
ax.set_xticks([i + 0.175 for i in range(len(mem))])
ax.set_xticklabels(labs, fontsize=8)
ax.set_ylabel("GiB")
ax.set_ylim(0, 24)
ax.set_title("Memory check at batch 16 (16 longest IFEval prompts)")
ax.legend(fontsize=8, loc="lower right")
footer(fig, "Source: tables/memory.csv")
save(fig, "memory.png")
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
