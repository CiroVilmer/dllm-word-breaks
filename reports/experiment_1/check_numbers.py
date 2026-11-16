# ruff: noqa: E501
"""Checks that every table of the compendium reproduces its source files. Run from the repository root
after build_pdf.py:

    uv run --no-project --with reportlab --with pillow --with pypdf python reports/experiment_1/check_numbers.py

It rebuilds the story in memory (no PDF), which records, per table and figure, every printed number with
its locator (file, row and column; markdown literal; or arithmetic on counts). Then, for each number:
1. it reads the source file again (fresh caches) and formats the value; the result must equal the printed text;
2. the printed text must occur in the PDF text on the page of its table (or the next one, for long tables).
Hand arithmetic that the worker also wrote (word breaks of the arms and of LLaDA) is compared with its
RESULT.md, and every source file must exist. Exits 1 on any failure.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_pdf  # noqa: E402
import common  # noqa: E402
import registry  # noqa: E402
from ctx import fmt  # noqa: E402

FAIL: list[str] = []


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    build_pdf.build_story()
    for cache in (registry._text, registry.csv_rows, registry.json_doc):
        cache.cache_clear()
    V = common.X.V

    from pypdf import PdfReader

    reader = PdfReader(str(build_pdf.PDF))
    pages = [norm(p.extract_text() or "") for p in reader.pages]
    alltext = " ".join(pages)

    def page_of(label):
        pat = re.compile(re.escape(label) + r"(?!\d)")
        for i, t in enumerate(pages):
            if pat.search(t):
                return i
        return None

    n_items = n_numbers = 0
    tab_i = fig_i = 0
    for item in common.ITEMS:
        if item["kind"] == "table":
            tab_i += 1
            label = f"Cuadro {tab_i}."
        elif item["kind"] == "png":
            fig_i += 1
            label = f"Figura {fig_i}."
        else:
            label = None
        for p in item.get("paths", []):
            path = p.split(" @")[0]
            if not registry.path_of(path).exists():
                FAIL.append(f"[file] missing source {path}")
        scope = alltext
        if label:
            pg = page_of(label)
            if pg is None:
                FAIL.append(f"[pdf] {label} not found in the PDF")
            else:
                scope = " ".join(pages[pg : pg + 2])
        n_items += 1
        for u in item["numbers"]:
            n_numbers += 1
            loc = V[u["key"]]["loc"]
            try:
                val = registry.resolve(loc)
            except Exception as e:  # noqa: BLE001
                FAIL.append(f"[source] {u['key']}: {e}")
                continue
            f = u["fmt"]
            txt = fmt(val, f["d"], sign=f["sign"], scale=f["scale"], pct=f["pct"], unit=f["unit"])
            if txt != u["text"]:
                FAIL.append(
                    f"[value] {label or 'texto'} {u['key']}: printed {u['text']!r}, source gives {txt!r}"
                )
            if not isinstance(val, int | float):
                continue  # labels and text cells (word pieces, contexts) are shown reformatted; step 1 checks them
            t = norm(u["text"])
            if t not in scope and t.replace(" ", "") not in scope.replace(" ", ""):
                FAIL.append(f"[pdf] {label or 'texto'}: {u['text']!r} not on its page ({u['key']})")
    n_cross = cross_checks()
    print(
        f"blocks (tables, figures, text): {n_items}; printed numbers checked against their sources and the PDF: {n_numbers}"
    )
    print(
        f"figure points and hand arithmetic checked against committed aggregates and RESULT.md: {n_cross}"
    )
    if FAIL:
        print(f"FAILED: {len(FAIL)}")
        for m in FAIL[:60]:
            print(" ", m)
        sys.exit(1)
    print("all checks passed")


def close(a, b, rel=1e-5, abs_=1e-9):
    a, b = float(a), float(b)
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def figure_checks():
    """The plotted points of the two word-breaks-vs-score figures (figures/data/*.csv, made from the
    per-item rows) against the committed aggregates: word breaks with the IFEval exclusion against the
    worker's descriptive tables (k = 1, 2, 4, 8), table 42 (tau = 0.9) and the checkpoint 2 contrasts
    (value_a / value_b); scores and their CI95 against scores.csv; LLaDA against its summaries."""
    n = 0
    R = registry
    T1 = "results/comparison-final/checkpoint-1/tables"
    desc = {
        "k1-b16": f"{T1}/table37_descriptive.csv",
        "k4-b16": f"{T1}/table37_descriptive.csv",
        "k2-b16": f"{T1}/ksweep-k2/table37_descriptive.csv",
        "k8-b16": f"{T1}/ksweep-k8/table37_descriptive.csv",
    }
    con = R.csv_rows("results/comparison-final/checkpoint-2/plots/data/contrasts.csv")
    for name in ("wb_vs_score_cp1.csv", "wb_vs_score_cp2.csv"):
        for p in R.csv_rows(f"reports/experiment_1/figures/data/{name}"):
            b, s, lang, exp = p["benchmark"], p["setting"], p["lang"], p["experiment"]
            where = f"{name}: {exp} {s} {lang}"
            # word breaks
            if exp.startswith("cp1-llada"):
                r = R.find_row(
                    f"results/{exp}/summary_broken_words_v2.csv",
                    {"setting": s, "lang": lang, "tau": "1.5"},
                )
                ref = 100 * (int(r["n_non_word"]) + int(r["n_splice"])) / int(r["n_words"])
            elif exp.startswith("cp2-arms"):
                r = next(
                    c
                    for c in con
                    if c["a"] == s
                    and c["outcome"] == "word_breaks_per_100"
                    and c["tau"] == "1.5"
                    and c["scope"] == b
                    and c["lang"] == lang
                )
                ref = r["value_a"]
            elif s == "tau0.9-b16":
                ref = R.find_row(f"{T1}/table42.csv", {"scope": b, "setting": s, "lang": lang})[
                    "word_breaks_per_100"
                ]
            else:
                d = R.find_row(desc[s], {"scope": b, "setting": s, "lang": lang})
                ref = d["word_break_per_100"]
                n += 1
                if (
                    int(d["words"]) != int(p["words"])
                    or int(d["word_break"]) != int(p["word_breaks"])
                    or int(d["n_samples"]) != int(p["n_items_wb"])
                ):
                    FAIL.append(f"[figure] {where}: counts differ from {desc[s]}")
                if s == "k2-b16" and name.endswith("cp2.csv"):
                    rb = next(
                        c
                        for c in con
                        if c["b"] == s
                        and c["outcome"] == "word_breaks_per_100"
                        and c["tau"] == "1.5"
                        and c["scope"] == b
                        and c["lang"] == lang
                    )
                    n += 1
                    if not close(p["wb_per_100"], rb["value_b"]):
                        FAIL.append(
                            f"[figure] {where}: co-reveal word breaks differ from contrasts.csv value_b"
                        )
            n += 1
            if not close(p["wb_per_100"], ref):
                FAIL.append(f"[figure] {where}: word breaks {p['wb_per_100']} != committed {ref}")
            # score
            src = (
                "results/comparison-final/checkpoint-2/tables/scores.csv"
                if exp.startswith("cp2-arms")
                else f"{T1}/main/scores.csv"
            )
            sc = R.find_row(src, {"experiment": exp, "setting": s, "lang": lang})
            cols = (
                (("score", "score"),)
                if exp.startswith("cp1-llada")
                else (
                    ("score", "score"),
                    ("score_ci95_low", "ci95_low"),
                    ("score_ci95_high", "ci95_high"),
                )
            )
            for mine, theirs in cols:
                n += 1
                if not close(p[mine], sc[theirs], rel=1e-9):
                    FAIL.append(f"[figure] {where}: {mine} {p[mine]} != {src} {sc[theirs]}")
    return n


def bin_checks():
    """The breakage-by-bin figures (figures/data/breaks_by_bin_cp{1,2}.csv, from the per-word rows) against
    the committed plots/data/mechanism.csv of each checkpoint: the same words and word breaks per bin, and
    per cell the bins add up to the totals the figure prints."""
    n = 0
    R = registry
    for ck, name in (
        ("checkpoint-1", "breaks_by_bin_cp1.csv"),
        ("checkpoint-2", "breaks_by_bin_cp2.csv"),
    ):
        mech = R.csv_rows(f"results/comparison-final/{ck}/plots/data/mechanism.csv")
        mine = R.csv_rows(f"reports/experiment_1/figures/data/{name}")
        got = {(r["setting"], r["lang"], r["bin"]): r for r in mine}
        cells = {(m["setting"], m["lang"]) for m in mech}
        for m in mech:
            n += 1
            r = got.get((m["setting"], m["lang"], m["bin"]))
            if (
                r is None
                or int(r["n_multi_words"]) != int(m["n_multi_words"])
                or int(r["word_breaks"]) != int(m["word_breaks"])
            ):
                FAIL.append(
                    f"[bins] {name} {m['setting']} {m['lang']} bin {m['bin']}: differs from {ck}/plots/data/mechanism.csv"
                )
        if len(got) != len(mech):
            FAIL.append(f"[bins] {name}: {len(got)} bins, mechanism.csv has {len(mech)}")
        for s, lang in cells:
            ms = [m for m in mech if m["setting"] == s and m["lang"] == lang]
            rs = [r for r in mine if r["setting"] == s and r["lang"] == lang]
            tw, tb = (
                sum(int(m["n_multi_words"]) for m in ms),
                sum(int(m["word_breaks"]) for m in ms),
            )
            n += 1
            if any(
                int(r["cell_multi_words"]) != tw or int(r["cell_word_breaks"]) != tb for r in rs
            ):
                FAIL.append(
                    f"[bins] {name} {s} {lang}: cell totals differ from the sum of mechanism.csv bins"
                )
            n += 1
            if not close(
                sum(float(r["contribution_per_100_multi"]) for r in rs), 100 * tb / tw, rel=1e-9
            ):
                FAIL.append(f"[bins] {name} {s} {lang}: segments do not add up to the bar total")
    return n


def cp3_checks():
    """Checkpoint 3's plotted cells (checkpoint-3/plots/data/cells.csv, from the per-item rows) against the
    committed aggregates: counts without the exclusion vs each experiment's summary_broken_words_v2.csv;
    scores and CI95 vs the score tables; the reference cells with the exclusion vs checkpoint 1 and 2 tables;
    table 39 and the PARD contrast's cell values vs cells.csv; plot 33's forwards per token (vs nfe_gen /
    n_content, and checkpoint 1's sums vs its cost_per_cell.csv); every point and printed delta of the PARD
    vs threshold figure (plots/data/pard_vs_threshold_points.csv) vs cells.csv and the contrast table; the
    plot 34 segments vs their totals."""
    n = 0
    R = registry
    C3 = "results/comparison-final/checkpoint-3"
    T1 = "results/comparison-final/checkpoint-1/tables"
    cells = R.csv_rows(f"{C3}/plots/data/cells.csv")
    desc = {
        "k1-b16": f"{T1}/table37_descriptive.csv",
        "k4-b16": f"{T1}/table37_descriptive.csv",
        "k2-b16": f"{T1}/ksweep-k2/table37_descriptive.csv",
        "k8-b16": f"{T1}/ksweep-k8/table37_descriptive.csv",
    }
    con = R.csv_rows("results/comparison-final/checkpoint-2/plots/data/contrasts.csv")
    score_src = {
        "cp3": f"{C3}/tables/scores.csv",
        "cp1": f"{T1}/main/scores.csv",
        "cp2": "results/comparison-final/checkpoint-2/tables/scores.csv",
    }
    by = {}
    for c in cells:
        exp, s, lang, b = c["experiment"], c["setting"], c["lang"], c["benchmark"]
        by[(b, c["cell"], lang)] = c
        where = f"cells.csv {exp} {s} {lang}"
        w = R.find_row(
            f"results/{exp}/summary_broken_words_v2.csv", {"setting": s, "lang": lang, "tau": "1.5"}
        )
        n += 1
        if int(c["word_breaks_noexcl"]) != int(w["n_non_word"]) + int(w["n_splice"]) or int(
            c["words_noexcl"]
        ) != int(w["n_words"]):
            FAIL.append(
                f"[cp3] {where}: counts without the exclusion differ from results/{exp}/summary_broken_words_v2.csv"
            )
        sc = R.find_row(score_src[exp[:3]], {"experiment": exp, "setting": s, "lang": lang})
        for mine, theirs in (
            ("score", "score"),
            ("score_ci95_low", "ci95_low"),
            ("score_ci95_high", "ci95_high"),
        ):
            if c[mine] == "":
                continue
            n += 1
            if not close(c[mine], sc[theirs], rel=1e-9):
                FAIL.append(f"[cp3] {where}: {mine} differs from {score_src[exp[:3]]}")
        ref = None
        if exp.startswith("cp1-main"):
            ref = (
                R.find_row(desc[s], {"scope": b, "setting": s, "lang": lang})["word_break_per_100"]
                if s in desc
                else R.find_row(f"{T1}/table42.csv", {"scope": b, "setting": s, "lang": lang})[
                    "word_breaks_per_100"
                ]
            )
        elif exp.startswith("cp2-arms"):
            ref = next(
                x
                for x in con
                if x["a"] == s
                and x["outcome"] == "word_breaks_per_100"
                and x["tau"] == "1.5"
                and x["scope"] == b
                and x["lang"] == lang
            )["value_a"]
        if ref is not None:
            n += 1
            if not close(c["wb_per_100"], ref):
                FAIL.append(f"[cp3] {where}: word breaks {c['wb_per_100']} != committed {ref}")
    for t in R.csv_rows(f"{C3}/tables/table39.csv"):
        c = by[(t["benchmark"], t["cell"], t["lang"])]
        for col in (
            "score",
            "score_ci95_low",
            "score_ci95_high",
            "wb_per_100",
            "wb_ci95_low",
            "wb_ci95_high",
        ):
            n += 1
            if not close(t[col], c[col], rel=1e-12):
                FAIL.append(
                    f"[cp3] table39 {t['benchmark']} {t['cell']} {t['lang']} {col} differs from cells.csv"
                )
    for p in R.csv_rows(f"{C3}/tables/pard_vs_threshold.csv"):
        if p["scope"] == "pooled" or (p["outcome"] == "word_breaks_per_100" and p["tau"] != "1.5"):
            continue
        a, bb = by[(p["scope"], "pard", p["lang"])], by[(p["scope"], "tau", p["lang"])]
        col, scale = (
            ("wb_per_100", 1.0) if p["outcome"] == "word_breaks_per_100" else ("score", 100.0)
        )
        n += 2
        if not close(p["value_a"], scale * float(a[col]), rel=1e-9) or not close(
            p["value_b"], scale * float(bb[col]), rel=1e-9
        ):
            FAIL.append(
                f"[cp3] pard_vs_threshold {p['outcome']} {p['scope']} {p['lang']}: cell values differ from cells.csv"
            )
    # plot 33's x: forwards per generated token; checkpoint 1 sums vs its cost_per_cell.csv
    cost1 = "results/comparison-final/checkpoint-1/plots/data/cost_per_cell.csv"
    for c in cells:
        where = f"cells.csv {c['experiment']} {c['setting']} {c['lang']}"
        n += 1
        if not close(c["fwd_per_token"], int(c["nfe_gen"]) / int(c["n_content"]), rel=1e-12):
            FAIL.append(f"[cp3] {where}: fwd_per_token != nfe_gen / n_content")
        if c["experiment"].startswith("cp1-main"):
            w = R.find_row(
                cost1, {"scope": c["benchmark"], "setting": c["setting"], "lang": c["lang"]}
            )
            n += 2
            if int(c["n_content"]) != int(w["content_tokens"]) or int(c["nfe_gen"]) != int(
                w["gen_forwards"]
            ):
                FAIL.append(f"[cp3] {where}: content tokens or forwards differ from {cost1}")
    # the PARD vs threshold figure: every plotted point and printed delta vs cells.csv and the contrast
    pvt = {
        (p["outcome"], p["scope"], p["lang"]): p
        for p in R.csv_rows(f"{C3}/tables/pard_vs_threshold.csv")
        if p["tau"] in ("", "1.5")
    }

    def dec(v, d):
        return f"{v:.{d}f}".replace(".", ",").replace("-", "−")

    def sgn(v, d):
        return ("+" if v > 0 else "") + dec(v, d)

    pts = R.csv_rows(f"{C3}/plots/data/pard_vs_threshold_points.csv")
    seen = set()
    for p in pts:
        what, b, lang, key = p["panel"], p["benchmark"], p["lang"], p["point"]
        seen.add((what, b, lang, key))
        where = f"pard_vs_threshold_points {what} {b} {lang} {key}"
        if key == "delta" and what == "cost":
            t, a = by[(b, "tau", lang)], by[(b, "pard", lang)]
            d = float(a["fwd_per_token"]) - float(t["fwd_per_token"])
            want = [(p["x"], d)]
            text = f"Δ {sgn(d, 3)} ({sgn(100 * d / float(t['fwd_per_token']), 0)} %)"
        elif key == "delta":
            k = pvt[("word_breaks_per_100" if what == "wb" else "score_pp", b, lang)]
            est, lo, hi = (float(k[c]) for c in ("estimate", "ci95_low", "ci95_high"))
            n += 1
            if not close(est, float(k["value_a"]) - float(k["value_b"]), rel=1e-9):
                FAIL.append(f"[cp3] {where}: estimate != value_a - value_b")
            want = [(p["x"], est), (p["x_low"], lo), (p["x_high"], hi)]
            d, unit = (2, "") if what == "wb" else (1, " pp")
            if what == "wb" and max(abs(lo), abs(hi)) < 0.5:
                d = 3
            text = f"Δ {sgn(est, d)}{unit} [{dec(lo, d)}; {dec(hi, d)}]"
        else:
            c = by[(b, key, lang)]
            text = ""
            if what == "cost":
                want = [(p["x"], float(c["fwd_per_token"]))]
            else:
                col, sc = ("wb_per_100", 1.0) if what == "wb" else ("score", 100.0)
                lo, hi = (
                    ("wb_ci95_low", "wb_ci95_high")
                    if what == "wb"
                    else ("score_ci95_low", "score_ci95_high")
                )
                want = [(p["x"], sc * float(c[col]))]
                if c[lo] != "":
                    want += [(p["x_low"], sc * float(c[lo])), (p["x_high"], sc * float(c[hi]))]
        for mine, ref in want:
            n += 1
            if not close(mine, ref, rel=1e-12):
                FAIL.append(f"[cp3] {where}: {mine} != {ref}")
        n += 1
        if p["text"] != text:
            FAIL.append(f"[cp3] {where}: printed {p['text']!r}, expected {text!r}")
    n += 1
    if len(seen) != len(pts) or len(pts) != 3 * 4 * 5:
        FAIL.append("[cp3] pard_vs_threshold_points.csv: not 3 panels x 4 rows x 5 points")
    bins = R.csv_rows(f"{C3}/plots/data/breaks_by_bin.csv")
    for key in {(r["cell"], r["lang"]) for r in bins}:
        rs = [r for r in bins if (r["cell"], r["lang"]) == key]
        tw, tb = int(rs[0]["cell_multi_words"]), int(rs[0]["cell_word_breaks"])
        n += 1
        if (
            sum(int(r["n_multi_words"]) for r in rs) != tw
            or sum(int(r["word_breaks"]) for r in rs) != tb
            or not close(
                sum(float(r["contribution_per_100_multi"]) for r in rs), 100 * tb / tw, rel=1e-9
            )
        ):
            FAIL.append(f"[cp3] breaks_by_bin {key}: bins do not add up to the cell totals")
    return n


def cross_checks():
    n = figure_checks() + bin_checks() + cp3_checks()
    R = registry
    res2 = R.text_of("results/comparison-final/checkpoint-2/RESULT.md")
    for b in ("mgsm", "ifeval"):
        for slug in ("k2-b16", "k2-gopw-b16", "k2-grp-b16", "k2-gnap-b16", "k2-gsb-b16"):
            exp = "cp1-main" if slug == "k2-b16" else "cp2-arms"
            for lang in ("es", "en"):
                r = R.find_row(
                    f"results/{exp}-{b}/summary_broken_words_v2.csv",
                    {"setting": slug, "lang": lang, "tau": "1.5"},
                )
                wb, w = int(r["n_non_word"]) + int(r["n_splice"]), int(r["n_words"])
                n += 1
                if f"{100 * wb / w:.3f} ({wb:,} / {w:,})" not in res2:
                    FAIL.append(f"[cross] checkpoint-2 RESULT.md differs for {b} {slug} {lang}")
    res1 = R.text_of("results/comparison-final/checkpoint-1/RESULT.md")
    for exp, b, sets in (
        ("cp1-llada-mgsm", "MGSM", ("steps512", "steps128")),
        ("cp1-llada-flores", "FLORES+", ("steps128", "steps32")),
    ):
        for s, k in zip(sets, ("1", "4"), strict=True):
            for lang in ("es", "en"):
                r = R.find_row(
                    f"results/{exp}/summary_broken_words_v2.csv",
                    {"setting": s, "lang": lang, "tau": "1.5"},
                )
                v = 100 * (int(r["n_non_word"]) + int(r["n_splice"])) / int(r["n_words"])
                n += 1
                if f"| {b} | {k} | {lang} | {int(r['n_words']):,} | {v:.2f} |" not in res1:
                    FAIL.append(
                        f"[cross] checkpoint-1 RESULT.md differs for LLaDA {b} k = {k} {lang}"
                    )
    return n


if __name__ == "__main__":
    main()
