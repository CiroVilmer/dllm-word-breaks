# ruff: noqa: E501
"""Nemotron checkpoint 1: FLORES+ re-scored on the extracted translation (`flores_extract.py`) instead
of the official first line (OD-74). Exploratory, not preregistered; the official scores stay the record.

For each cell (the five Nemotron cells and the experiment 1 references: Qwen2.5-7B AR, Fast-dLLM v2
L2R, PARD, k=2, k=4) and direction, with the official cut and with the extracted translation:
- corpus chrF++ (the official stats recomputed here must equal `chrf_stats` of items.csv);
- word breaks per 100 words (broken_words@2, non_word + splice, primary tau): every word of the output
  is scored (`score_sample` with the FLORES newline cut off) and only the words inside the span count.
  The official span must reproduce items.csv `bw_words` and `bw_non_word + bw_splice` (mismatches are
  counted and reported). The split between non_word and splice can differ, because splice donors come
  from the whole output; those items are counted apart (`check_bw_subtype_mismatch`);
- forwards per word: the row's decode + commit forwards (`nfe_gen`, items.csv) over the `\\p{L}+` words
  of the span, mean over items with words (T2's definition); the official span must reproduce
  `out_words`;
- language ID of the scored text (fastText lid.176, `metrics/lid.py`): share in the target language;
- what the extractor did (kinds), how many scored texts changed, how many extracted spans run into
  the token cap (the output stopped by length inside the span).
Intervals: percentile bootstrap over items, 10,000 resamples, seed 0. Also writes the Nemotron paired
differences (FLORES+ rows of T6) under both cuts, and a stratified validation sheet for labelling.

Writes reports/experiment_2_nemotron/checkpoint_1/data/: flores_rescore.csv, flores_contrasts.csv,
flores_firstlines.csv, and validation/flores_sheet.csv. Run from the repository root (CPU, ~15 min):
    uv run python reports/experiment_2_nemotron/checkpoint_1/flores_rescore.py [--cp1-runs DIR] [--ref-results DIR]
Research note: vault/10-research/investigations/2026-11-28-nemotron-checkpoint1-report.md.
Descriptive, not preregistered. Not reviewed by a human.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import regex

import dllm_planners.metrics.broken_words_v2 as bw
from dllm_planners.analysis.broken_words_v2 import word_counts
from dllm_planners.analysis.contrasts import chrf_f_score
from dllm_planners.metrics.lid import get_identifier
from dllm_planners.metrics.words import cut_at_stop
from dllm_planners.scoring.flores import flores_cut, flores_text, score_hypotheses
from dllm_planners.trace import io as trace_io

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flores_extract import extract  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "data"
N_RES, SEED = 10_000, 0
NEMO = "nemo-a-flores-nemotron-labs-diffusion-3b"
CELLS = {  # cell -> (runs root, run id, experiment, setting, label)
    "nemo-ar": ("main", f"{NEMO}-ar-ar-b32-s0", "nemo-a-flores", "ar-b32", "Nemotron AR"),
    "nemo-l2r": ("main", f"{NEMO}-ptau1.0-b32-s0", "nemo-a-flores", "ptau1.0-b32", "Nemotron L2R"),
    "nemo-pard": (
        "main",
        f"{NEMO}-ptau0.9-b32-s0",
        "nemo-a-flores",
        "ptau0.9-b32",
        "Nemotron PARD",
    ),
    "nemo-k2": ("main", f"{NEMO}-k2-b32-s0", "nemo-a-flores", "k2-b32", "Nemotron k=2"),
    "nemo-k4": ("main", f"{NEMO}-k4-b32-s0", "nemo-a-flores", "k4-b32", "Nemotron k=4"),
    "qwen-ar": (
        "main",
        "cp3-ar-flores-qwen2.5-7b-instruct-ar-ar-gen-b16-s0",
        "cp3-ar-flores",
        "ar-gen-b16",
        "Qwen2.5-7B AR",
    ),
    "fd-l2r": (
        "main",
        "cp4-dllm-flores-fast-dllm-v2-7b-ptau1.0-b16-s0",
        "cp4-dllm-flores",
        "ptau1.0-b16",
        "Fast-dLLM v2 L2R",
    ),
    "fd-pard": (
        "main",
        "cp4-dllm-flores-fast-dllm-v2-7b-ptau0.9-b16-s0",
        "cp4-dllm-flores",
        "ptau0.9-b16",
        "Fast-dLLM v2 PARD",
    ),
    "fd-k2": (
        "cp1",
        "cp1-main-flores-fast-dllm-v2-7b-k2-b16-s0",
        "cp1-main-flores",
        "k2-b16",
        "Fast-dLLM v2 k=2",
    ),
    "fd-k4": (
        "cp1",
        "cp1-main-flores-fast-dllm-v2-7b-k4-b16-s0",
        "cp1-main-flores",
        "k4-b16",
        "Fast-dLLM v2 k=4",
    ),
}
CONTRASTS = [  # (family, decoder cell, anchor cell): decoder minus anchor, as T6
    ("AR -> diffusion, same weights (Nemotron)", "nemo-l2r", "nemo-ar"),
    ("AR -> diffusion, same weights (Nemotron)", "nemo-pard", "nemo-ar"),
    ("AR -> diffusion, same weights (Nemotron)", "nemo-k2", "nemo-ar"),
    ("AR -> diffusion, same weights (Nemotron)", "nemo-k4", "nemo-ar"),
    ("L2R -> diffusion decoder, same weights (Nemotron)", "nemo-pard", "nemo-l2r"),
    ("L2R -> diffusion decoder, same weights (Nemotron)", "nemo-k2", "nemo-l2r"),
    ("L2R -> diffusion decoder, same weights (Nemotron)", "nemo-k4", "nemo-l2r"),
]
CUTS = ("official", "extracted")
WORD = regex.compile(r"\p{L}+")
SHEET_PER_CELL = {"es": 14, "en": 4}  # Nemotron cells; references get 3 + 2


def source_sentence(prompt_text: str) -> str:
    """The sentence to translate: the first line of the dataset prompt ("Spanish sentence: ..."),
    after its label."""
    first = prompt_text.split(chr(10))[0]
    return first.split(":", 1)[1].strip()


def weights(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    w = np.zeros((N_RES, n))
    draws = rng.integers(0, n, size=(N_RES, n))
    for b in range(N_RES):
        np.add.at(w[b], draws[b], 1.0)
    return w


def pct(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cp1-runs", type=Path, default=ROOT.parent / "dllm-planners-analysis" / "runs"
    )
    ap.add_argument("--ref-results", type=Path, default=ROOT / ".cache" / "nemo-cp1-ref")
    args = ap.parse_args()
    roots = {"main": ROOT / "runs", "cp1": args.cp1_runs}
    refs, lang_of, source_of = {}, {}, {}
    with open(ROOT / "datasets/gated/flores-plus-devtest-v1-main.jsonl", encoding="utf-8") as fh:
        for line in fh:
            it = json.loads(line)
            refs[it["id"]], lang_of[it["id"]], source_of[it["id"]] = (
                it["reference"],
                it["lang"],
                source_sentence(it["text"]),
            )
    lid = get_identifier()
    bw.is_flores_item = lambda _sid: (
        False
    )  # score every word of the output; spans select them below
    lexicon = bw.get_lexicon()

    per: dict[str, dict[str, dict]] = {}  # cell -> item -> values
    summary, firstlines, sheet_pool = [], [], []
    for cell, (root, run, exp, setting, label) in CELLS.items():
        run_dir = roots[root] / run
        manifest = trace_io.read_manifest(run_dir)
        stop = set(manifest["model"]["stop_ids"])
        items_csv = ROOT / "results" / exp / "items.csv"
        if exp != "nemo-a-flores" and (args.ref_results / exp / "items.csv").exists():
            items_csv = args.ref_results / exp / "items.csv"
        with open(items_csv, encoding="utf-8", newline="") as fh:
            rows = {r["item_id"]: r for r in csv.DictReader(fh) if r["setting"] == setting}
        loader = bw._load_once(None)
        vals: dict[str, dict] = {}
        hyps = {c: {} for c in CUTS}
        for sdir in bw.sample_dirs(run_dir):
            result = bw.ensure_char_spans(trace_io.read_result(sdir), manifest, loader)
            sid = result["sample_id"]
            lang = lang_of[sid]
            _, text = cut_at_stop(result, stop)
            off_hyp = flores_text(result, manifest).hypothesis
            s0 = len(text) - len(text.lstrip())
            _, _, e0 = flores_cut(text)
            ex = extract(text, source=source_of[sid])
            hyps["official"][sid], hyps["extracted"][sid] = off_hyp, ex.text
            wrows = [
                r
                for r in bw.score_sample(result, manifest, lang=lang, lexicon=lexicon)
                if r["kind"] == "word"
            ]

            def span_counts(s, e, wrows=wrows):
                acc = Counter()
                for r in wrows:
                    if r["char_start"] >= s and r["char_end"] <= e:
                        acc.update(word_counts(r, r["tau"]))
                return (
                    int(acc["words"]),
                    int(acc["non_word"]) + int(acc["splice"]),
                    int(acc["non_word"]),
                    int(acc["splice"]),
                )

            ow, obr, onw, osp = span_counts(s0, e0)
            xw, xbr, _, _ = span_counts(ex.start, ex.end)
            row = rows[sid]
            nfe_gen = float(row["nfe_decode"]) + float(row["nfe_commit"])
            vals[sid] = {
                "lang": lang,
                "kind": ex.kind,
                "changed": ex.text != off_hyp,
                "span_cut": result.get("stopped_by") == "length" and ex.end >= len(text.rstrip()),
                "lid_off": lid.predict(off_hyp.replace("\n", " "))[0] == lang
                if off_hyp.strip()
                else False,
                "lid_ex": lid.predict(ex.text.replace("\n", " "))[0] == lang
                if ex.text.strip()
                else False,
                "bw_words": {"official": ow, "extracted": xw},
                "bw_breaks": {"official": obr, "extracted": xbr},
                "bw_match": (ow, obr)
                == (
                    int(row["bw_words"] or 0),
                    int(row["bw_non_word"] or 0) + int(row["bw_splice"] or 0),
                ),
                "bw_subtype_match": (onw, osp)
                == (int(row["bw_non_word"] or 0), int(row["bw_splice"] or 0)),
                "out_words": {
                    "official": len(WORD.findall(off_hyp)),
                    "extracted": len(WORD.findall(ex.text)),
                },
                "ow_match": len(WORD.findall(off_hyp)) == int(row["out_words"] or 0),
                "nfe_gen": nfe_gen,
            }
            first = text.lstrip().split("\n")[0].strip()
            if ex.kind != "first_line":
                vals[sid]["first"] = first
            sheet_pool.append(
                {
                    "cell": cell,
                    "label": label,
                    "sample_id": sid,
                    "lang": lang,
                    "kind": ex.kind,
                    "source": source_of[sid],
                    "output": text.lstrip()[:900],
                    "extracted": ex.text,
                }
            )
        stats = {
            c: {
                r.item_id: np.array(r.chrf_stats, dtype=np.float64)
                for r in score_hypotheses(hyps[c], refs).rows
            }
            for c in CUTS
        }
        bad = [
            i
            for i, r in rows.items()
            if tuple(json.loads(r["chrf_stats"])) != tuple(stats["official"][i])
        ]
        if bad or set(rows) != set(stats["official"]):
            raise SystemExit(
                f"{cell}: official chrF stats differ from {items_csv} on {len(bad)} items"
            )
        for sid in vals:
            vals[sid]["chrf"] = {c: stats[c][sid] for c in CUTS}
        per[cell] = vals
        for lang in ("es", "en"):
            ids = sorted(i for i in vals if vals[i]["lang"] == lang)
            v = [vals[i] for i in ids]
            w = weights(len(ids))
            one = np.ones((1, len(ids)))
            out = {
                "cell": cell,
                "label": label,
                "lang": lang,
                "n": len(ids),
                **{
                    f"n_{k}": sum(x["kind"] == k for x in v)
                    for k in ("first_line", "after_label_line", "inline_label", "no_translation")
                },
                "n_changed": sum(x["changed"] for x in v),
                "n_span_cut": sum(x["span_cut"] for x in v),
                "lid_target_official": f"{np.mean([x['lid_off'] for x in v]):.4f}",
                "lid_target_extracted": f"{np.mean([x['lid_ex'] for x in v]):.4f}",
                "check_bw_mismatch": sum(not x["bw_match"] for x in v),
                "check_bw_subtype_mismatch": sum(not x["bw_subtype_match"] for x in v),
                "check_out_words_mismatch": sum(not x["ow_match"] for x in v),
            }
            for c in CUTS:
                m = np.stack([x["chrf"][c] for x in v])
                out[f"chrf_{c}"] = f"{float(chrf_f_score(one @ m)[0]):.4f}"
                out[f"chrf_{c}_lo"], out[f"chrf_{c}_hi"] = (
                    f"{q:.4f}" for q in pct(chrf_f_score(w @ m))
                )
                br = np.array([x["bw_breaks"][c] for x in v], dtype=float)
                wd = np.array([x["bw_words"][c] for x in v], dtype=float)
                out[f"wb_{c}"] = f"{100 * br.sum() / wd.sum():.4f}" if wd.sum() else ""
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[f"wb_{c}_lo"], out[f"wb_{c}_hi"] = (
                        f"{q:.4f}" for q in pct(100 * (w @ br) / (w @ wd))
                    )
                ow = np.array([x["out_words"][c] for x in v], dtype=float)
                ng = np.array([x["nfe_gen"] for x in v], dtype=float)
                has = ow > 0
                ratio = np.where(has, ng / np.where(has, ow, 1), 0.0)
                out[f"fpw_{c}"] = f"{ratio[has].mean():.4f}" if has.any() else ""
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[f"fpw_{c}_lo"], out[f"fpw_{c}_hi"] = (
                        f"{q:.4f}" for q in pct((w @ ratio) / (w @ has.astype(float)))
                    )
                out[f"words_{c}"] = int(wd.sum())
            summary.append(out)
            for text, c in Counter(vals[i]["first"] for i in ids if "first" in vals[i]).most_common(
                5
            ):
                firstlines.append({"cell": cell, "lang": lang, "count": c, "first_line": text})
        print(
            f"{cell}: chrF official matches {items_csv.relative_to(ROOT)}; bw mismatches {sum(not x['bw_match'] for x in vals.values())}, out_words mismatches {sum(not x['ow_match'] for x in vals.values())}",
            flush=True,
        )

    contrast_rows = []
    for family, dec, anchor in CONTRASTS:
        for lang in ("es", "en"):
            ids = sorted(i for i in per[anchor] if per[anchor][i]["lang"] == lang)
            w, one = weights(len(ids)), np.ones((1, len(ids)))
            for c in CUTS:
                a = np.stack([per[dec][i]["chrf"][c] for i in ids])
                b = np.stack([per[anchor][i]["chrf"][c] for i in ids])
                lo, hi = pct(chrf_f_score(w @ a) - chrf_f_score(w @ b))
                contrast_rows.append(
                    {
                        "cut": c,
                        "comparison": family,
                        "decoder": CELLS[dec][4],
                        "anchor": CELLS[anchor][4],
                        "lang": lang,
                        "value": f"{float(chrf_f_score(one @ a)[0] - chrf_f_score(one @ b)[0]):.4f}",
                        "ci_lo": f"{lo:.4f}",
                        "ci_hi": f"{hi:.4f}",
                        "n": len(ids),
                    }
                )

    rng = random.Random(SEED)
    sheet = []
    for cell in CELLS:
        for lang in ("es", "en"):
            pool = [r for r in sheet_pool if r["cell"] == cell and r["lang"] == lang]
            k = SHEET_PER_CELL[lang] if cell.startswith("nemo") else (3 if lang == "es" else 2)
            sheet.extend(rng.sample(pool, k))
    rng.shuffle(sheet)
    for i, r in enumerate(sheet):
        r["row"] = i + 1

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation").mkdir(exist_ok=True)
    for path, data in (
        (OUT / "flores_rescore.csv", summary),
        (OUT / "flores_contrasts.csv", contrast_rows),
        (OUT / "flores_firstlines.csv", firstlines),
        (
            OUT / "validation" / "flores_sheet.csv",
            [
                {
                    k: r[k]
                    for k in (
                        "row",
                        "cell",
                        "label",
                        "sample_id",
                        "lang",
                        "kind",
                        "source",
                        "output",
                        "extracted",
                    )
                }
                for r in sheet
            ],
        ),
    ):
        with open(path, "w", encoding="utf-8", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(data)
        print(f"wrote {path.relative_to(ROOT)} ({len(data)} rows)")


if __name__ == "__main__":
    main()
