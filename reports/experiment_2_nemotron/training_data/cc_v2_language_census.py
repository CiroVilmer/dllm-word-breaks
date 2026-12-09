# ruff: noqa: E501
"""Per-language census of nvidia/Nemotron-CC-v2, Translated-Diverse-QA: documents, text bytes and
tokens per language, without downloading the text.

Stages (each writes its output and the next one reads it; `all` runs them in order):
1. footers: the parquet footer of every file gives, per row group, the language (min/max statistics
   of `metadata.spoken_language`), the rows and the uncompressed bytes of the `text` column.
2. mixed: row groups whose min and max language differ: only the `metadata` column is read, so the
   rows per language are exact. Their text bytes are split by rows x the code's bytes per row in
   single-language row groups (an approximation over the mixed row groups only).
3. sample: per language code, the first SAMPLE_ROWS documents of SAMPLE_GROUPS single-language row
   groups drawn with SEED, read by streaming (only the first pages of the text column). The texts stay
   in .cache/ (gitignored): the dataset license does not allow redistributing them.
4. tokens: per sampled document, UTF-8 bytes and tokens (no special tokens) with the Nemotron Nano 2
   tokenizer (whose totals the card reports: validation against 558.2B) and the
   Nemotron-Labs-Diffusion-3B tokenizer.
5. aggregate: tokens per code = text bytes x tokens per byte of its sample. Text bytes are an
   estimated UTF-8 payload: footer bytes minus 4 bytes per row (the length prefix of PLAIN-encoded
   strings); page headers stay in (~1.7 bytes per row, ~0.04 %, on the open sample written by Arrow;
   not measured on these Polars files). 95% intervals: percentile cluster bootstrap that resamples
   whole sampled row groups within each code (ratio of sums), N_BOOT resamples, SEED; the language and
   total intervals add the per-code draws. They cover which row groups were drawn, not the bias of
   reading only the first rows of each group, so they are conditional on that sampling scheme. cn and zh are both Simplified Chinese (rows read by hand)
   and are merged into one language.

Writes reports/experiment_2_nemotron/training_data/data/: footers.csv, mixed_counts.csv, calibration.csv,
census_by_code.csv, census_by_language.csv and manifest.json. Needs the HF token of an account with
access to the gated dataset (HF_TOKEN). CPU only; about 5 minutes and well under 1 GB of transfer.
Run from the repository root:
    uv run python reports/experiment_2_nemotron/training_data/cc_v2_language_census.py all
Research note: vault/10-research/investigations/2026-12-01-training-data-nemotron-fastdllm.md.
Not reviewed by a human.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = "nvidia/Nemotron-CC-v2"
CONFIG = "Translated-Diverse-QA"
REVISION = "2669787c66d18601c0e91167fd520be6c1245865"
TOKENIZERS = {
    "nano2": (
        "nvidia/NVIDIA-Nemotron-Nano-12B-v2-Base",
        "78dc93a79e2533922ac8ad2c16f79b7fb747970d",
    ),
    "nld3b": ("nvidia/Nemotron-Labs-Diffusion-3B", "0d51902da1f8869f83413ce642fab402fa5641e0"),
}
CARD_TOKENS_B = (
    558.2  # Translated Diverse QA, token table of the dataset card (Nemotron Nano 2 tokens)
)
CARD_TOTAL_TOKENS_B = 6585.8  # all categories of the card's table
LANGUAGE_OF = {"cn": "zh"}  # code -> language; other codes are their own language
LENGTH_PREFIX = 4  # bytes per value of a PLAIN-encoded BYTE_ARRAY column
SAMPLE_GROUPS, SAMPLE_ROWS, SEED, N_BOOT, WORKERS = 6, 250, 0, 2000, 8

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "data"
CACHE = ROOT / ".cache" / "cc_v2_census"


def _fs():
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def _open(fs, name):
    return fs.open(
        f"datasets/{REPO}/{name}",
        "rb",
        block_size=1 << 20,
        revision=REVISION,
        cache_type="readahead",
    )


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)", flush=True)


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def stage_footers() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(REPO, revision=REVISION)
    files = sorted(
        s.rfilename
        for s in info.siblings
        if s.rfilename.startswith(f"{CONFIG}/") and s.rfilename.endswith(".parquet")
    )
    fs = _fs()

    def one(name):
        with _open(fs, name) as fh:
            md = pq.ParquetFile(fh).metadata
        col = {md.schema.column(i).path: i for i in range(md.num_columns)}
        rows = []
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            s = rg.column(col["metadata.spoken_language"]).statistics
            t = rg.column(col["text"])
            ok = s is not None and s.has_min_max
            rows.append(
                {
                    "file": name,
                    "row_group": g,
                    "rows": rg.num_rows,
                    "lang_min": s.min if ok else "",
                    "lang_max": s.max if ok else "",
                    "lang_nulls": s.null_count if s is not None else "",
                    "text_uncompressed_bytes": t.total_uncompressed_size,
                    "text_compressed_bytes": t.total_compressed_size,
                    "text_encodings": "|".join(sorted(map(str, t.encodings))),
                }
            )
        return rows

    t0, out = time.time(), []
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, r in enumerate(ex.map(one, files)):
            out += r
            if (i + 1) % 100 == 0:
                print(f"  footers {i + 1}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    _write(OUT / "footers.csv", out)


def stage_mixed() -> None:
    import pyarrow.parquet as pq

    mixed = [r for r in _read(OUT / "footers.csv") if r["lang_min"] != r["lang_max"]]
    fs = _fs()

    def one(r):
        with _open(fs, r["file"]) as fh:
            t = pq.ParquetFile(fh, buffer_size=1 << 20, pre_buffer=False).read_row_group(
                int(r["row_group"]), columns=["metadata"]
            )
        langs = Counter(t.column("metadata").combine_chunks().field("spoken_language").to_pylist())
        if sum(langs.values()) != int(r["rows"]):
            raise SystemExit(
                f"{r['file']} rg{r['row_group']}: {sum(langs.values())} languages for {r['rows']} rows"
            )
        return [
            {"file": r["file"], "row_group": r["row_group"], "lang": k, "rows": n}
            for k, n in sorted(langs.items())
        ]

    out = []
    with ThreadPoolExecutor(WORKERS) as ex:
        for rows in ex.map(one, mixed):
            out += rows
    _write(OUT / "mixed_counts.csv", out)


def stage_sample() -> None:
    import pyarrow.parquet as pq

    jobs = _plan()
    fs = _fs()

    def one(job):
        code, f, g = job
        with _open(fs, f) as fh:
            b = next(
                pq.ParquetFile(fh, buffer_size=1 << 20, pre_buffer=False).iter_batches(
                    batch_size=SAMPLE_ROWS, row_groups=[g], columns=["text", "metadata"]
                )
            )
        rows = b.to_pylist()
        bad = [r for r in rows if r["metadata"]["spoken_language"] != code]
        if bad:
            raise SystemExit(
                f"{f} rg{g}: expected {code}, found {bad[0]['metadata']['spoken_language']}"
            )
        return [
            {"code": code, "file": f, "row_group": g, "idx": i, "text": r["text"]}
            for i, r in enumerate(rows)
        ]

    CACHE.mkdir(parents=True, exist_ok=True)
    t0, n, written = time.time(), 0, []
    tmp = CACHE / "sample.jsonl.tmp"
    with (
        open(tmp, "w", encoding="utf-8") as fh,
        ThreadPoolExecutor(WORKERS) as ex,
    ):
        for rows in ex.map(one, jobs):
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                written.append(r)
                n += 1
    _check_sample(written)
    tmp.replace(CACHE / "sample.jsonl")  # only a complete, checked sample replaces the old one
    print(
        f"wrote {(CACHE / 'sample.jsonl').relative_to(ROOT)} ({n} documents, {len(jobs)} row groups, {time.time() - t0:.0f}s)",
        flush=True,
    )


def _plan() -> list[tuple[str, str, int]]:
    """The seeded sampling plan: (code, file, row group) for SAMPLE_GROUPS single-language row groups
    per code, drawn from footers.csv with SEED."""
    pure = defaultdict(list)
    for r in _read(OUT / "footers.csv"):
        if r["lang_min"] == r["lang_max"] and int(r["rows"]) >= SAMPLE_ROWS:
            pure[r["lang_min"]].append((r["file"], int(r["row_group"])))
    rng = random.Random(SEED)
    return [
        (code, f, g)
        for code in sorted(pure)
        for f, g in rng.sample(sorted(pure[code]), SAMPLE_GROUPS)
    ]


def _check_sample(docs: list[dict]) -> None:
    """Refuse a sample that is not exactly the seeded plan: every (code, file, row group, row) key
    of the plan must appear once, and no other key may appear (no missing, duplicated or substituted
    rows or groups)."""
    want = Counter((c, f, str(g), i) for c, f, g in _plan() for i in range(SAMPLE_ROWS))
    got = Counter((d["code"], d["file"], str(d["row_group"]), int(d["idx"])) for d in docs)
    if got != want:
        missing, extra = want - got, got - want
        raise SystemExit(
            f"sample differs from the seeded plan: {sum(missing.values())} missing and "
            f"{sum(extra.values())} unexpected or duplicated rows (e.g. {list(missing or extra)[:2]})"
        )


def stage_tokens() -> None:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    toks = {
        k: Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=rev))
        for k, (repo, rev) in TOKENIZERS.items()
    }
    with open(CACHE / "sample.jsonl", encoding="utf-8") as fh:
        docs = [json.loads(line) for line in fh]
    _check_sample(docs)
    texts = [d["text"] for d in docs]
    counts = {
        k: [len(e.ids) for e in t.encode_batch(texts, add_special_tokens=False)]
        for k, t in toks.items()
    }
    out = [
        {
            "code": d["code"],
            "file": d["file"],
            "row_group": d["row_group"],
            "idx": d["idx"],
            "utf8_bytes": len(d["text"].encode("utf-8")),
            "chars": len(d["text"]),
            **{f"tokens_{k}": counts[k][i] for k in toks},
        }
        for i, d in enumerate(docs)
    ]
    _write(CACHE / "sample_tokens.csv", out)
    va, vb = (toks[k].get_vocab() for k in ("nano2", "nld3b"))
    same = sum(a == b for a, b in zip(counts["nano2"], counts["nld3b"], strict=True))
    (CACHE / "tokenizer_check.json").write_text(
        json.dumps(
            {
                "vocab_size": {"nano2": len(va), "nld3b": len(vb)},
                "vocab_identical": va == vb,
                "docs_with_equal_counts": same,
                "docs": len(docs),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"tokenizers: vocab {len(va)} / {len(vb)}, identical={va == vb}; equal counts on {same}/{len(docs)} documents",
        flush=True,
    )


def stage_aggregate() -> None:
    foot = _read(OUT / "footers.csv")
    mixed = _read(OUT / "mixed_counts.csv")
    sample = _read(CACHE / "sample_tokens.csv")
    _check_sample(sample)
    tok_names = list(TOKENIZERS)
    rows, ubytes = Counter(), Counter()  # per code
    pure_rows, pure_bytes, approx_bytes = Counter(), Counter(), Counter()
    for r in foot:
        if r["lang_min"] == r["lang_max"]:
            c = r["lang_min"]
            rows[c] += int(r["rows"])
            pure_rows[c] += int(r["rows"])
            pure_bytes[c] += int(r["text_uncompressed_bytes"])
    bpr = {c: pure_bytes[c] / pure_rows[c] for c in pure_rows}
    by_group = defaultdict(list)
    for m in mixed:
        by_group[(m["file"], m["row_group"])].append((m["lang"], int(m["rows"])))
    gbytes = {(r["file"], r["row_group"]): int(r["text_uncompressed_bytes"]) for r in foot}
    for key, parts in by_group.items():
        weight = {c: n * bpr[c] for c, n in parts}
        tot = sum(weight.values())
        for c, n in parts:
            rows[c] += n
            approx_bytes[c] += gbytes[key] * weight[c] / tot
    for c in rows:
        ubytes[c] = pure_bytes[c] + approx_bytes[c]
    if sum(rows.values()) != sum(int(r["rows"]) for r in foot):
        raise SystemExit("row totals do not add up")
    rng = np.random.default_rng(SEED)
    per_code, draws = [], {}
    for c in sorted(rows):
        docs = [s for s in sample if s["code"] == c]
        b = np.array([int(s["utf8_bytes"]) for s in docs], dtype=float)
        text_bytes = ubytes[c] - LENGTH_PREFIX * rows[c]
        # cluster bootstrap: the sampling unit is the row group (documents are read in blocks of
        # SAMPLE_ROWS from the start of each group), so whole groups are resampled
        gkey = sorted({(s["file"], s["row_group"]) for s in docs})
        gid = np.array([gkey.index((s["file"], s["row_group"])) for s in docs])
        bg = np.bincount(gid, weights=b, minlength=len(gkey))
        idx = rng.integers(0, len(gkey), size=(N_BOOT, len(gkey)))
        row = {
            "code": c,
            "language": LANGUAGE_OF.get(c, c),
            "documents": rows[c],
            "documents_in_mixed_groups": rows[c] - pure_rows[c],
            "text_bytes": round(text_bytes),
            "text_bytes_allocated_share": f"{approx_bytes[c] / ubytes[c]:.4f}",
            "bytes_per_document": f"{text_bytes / rows[c]:.1f}",
            "sample_documents": len(docs),
            "sample_bytes_per_document": f"{b.mean():.1f}",
        }
        for k in tok_names:
            t = np.array([int(s[f"tokens_{k}"]) for s in docs], dtype=float)
            ratio = t.sum() / b.sum()
            tg = np.bincount(gid, weights=t, minlength=len(gkey))
            d = text_bytes * tg[idx].sum(axis=1) / bg[idx].sum(axis=1)
            draws[(c, k)] = d
            row[f"tokens_per_byte_{k}"] = f"{ratio:.5f}"
            row[f"tokens_{k}_B"] = f"{text_bytes * ratio / 1e9:.3f}"
            row[f"tokens_{k}_B_lo"], row[f"tokens_{k}_B_hi"] = (
                f"{q / 1e9:.3f}" for q in np.percentile(d, [2.5, 97.5])
            )
        per_code.append(row)
    _write(OUT / "census_by_code.csv", per_code)
    langs = sorted({LANGUAGE_OF.get(c, c) for c in rows})
    tot_draw = {k: sum(draws[(c, k)] for c in rows) for k in tok_names}
    tot_pt = {k: sum(float(r[f"tokens_{k}_B"]) for r in per_code) for k in tok_names}
    per_lang = []
    for lg in langs:
        codes = [c for c in rows if LANGUAGE_OF.get(c, c) == lg]
        row = {
            "language": lg,
            "codes": "+".join(sorted(codes)),
            "documents": sum(rows[c] for c in codes),
            "text_bytes": round(sum(ubytes[c] - LENGTH_PREFIX * rows[c] for c in codes)),
        }
        row["documents_share"] = f"{row['documents'] / sum(rows.values()):.4f}"
        for k in tok_names:
            d = sum(draws[(c, k)] for c in codes)
            pt = sum(float(r[f"tokens_{k}_B"]) for r in per_code if r["code"] in codes)
            row[f"tokens_{k}_B"] = f"{pt:.3f}"
            row[f"tokens_{k}_B_lo"], row[f"tokens_{k}_B_hi"] = (
                f"{q / 1e9:.3f}" for q in np.percentile(d, [2.5, 97.5])
            )
            row[f"tokens_{k}_share"] = f"{pt / tot_pt[k]:.4f}"
        per_lang.append(row)
    per_lang.sort(key=lambda r: -float(r["tokens_nld3b_B"]))
    _write(OUT / "census_by_language.csv", per_lang)
    check = json.loads((CACHE / "tokenizer_check.json").read_text(encoding="utf-8"))
    manifest = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": REPO,
        "config": CONFIG,
        "dataset_revision": REVISION,
        "tokenizers": {k: {"repo": r, "revision": v} for k, (r, v) in TOKENIZERS.items()},
        "sample": {
            "groups_per_code": SAMPLE_GROUPS,
            "rows_per_group": SAMPLE_ROWS,
            "seed": SEED,
            "documents": len(sample),
        },
        "bootstrap": {"resamples": N_BOOT, "seed": SEED},
        "length_prefix_bytes_per_row": LENGTH_PREFIX,
        "text_bytes_note": "estimated UTF-8 payload: footer uncompressed size minus 4 B/row; residual page overhead ~1.7 B/row (~0.04%) on the open Arrow-written sample, not measured on these Polars files",
        "interval_note": "cluster bootstrap over the 6 sampled row groups per code; conditional on reading the first 250 rows of each group",
        "totals": {
            "documents": sum(rows.values()),
            "documents_in_mixed_groups": sum(rows[c] - pure_rows[c] for c in rows),
            "text_bytes": round(sum(ubytes[c] - LENGTH_PREFIX * rows[c] for c in rows)),
            **{f"tokens_{k}_B": round(tot_pt[k], 3) for k in tok_names},
            **{
                f"tokens_{k}_B_ci95": [
                    round(float(q) / 1e9, 3) for q in np.percentile(tot_draw[k], [2.5, 97.5])
                ]
                for k in tok_names
            },
        },
        "validation": {
            "card_translated_diverse_qa_tokens_B": CARD_TOKENS_B,
            "nano2_estimate_over_card": round(tot_pt["nano2"] / CARD_TOKENS_B, 4),
        },
        "card_total_tokens_B_all_categories": CARD_TOTAL_TOKENS_B,
        "tokenizer_check": check,
        "versions": {
            m: __import__(m).__version__
            for m in ("pyarrow", "huggingface_hub", "tokenizers", "numpy")
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(manifest["totals"], indent=2),
        "\nvalidation:",
        manifest["validation"],
        flush=True,
    )


STAGES = {
    "footers": stage_footers,
    "mixed": stage_mixed,
    "sample": stage_sample,
    "tokens": stage_tokens,
    "aggregate": stage_aggregate,
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=[*STAGES, "all"])
    a = ap.parse_args()
    for name in STAGES if a.stage == "all" else [a.stage]:
        print(f"== {name}", flush=True)
        STAGES[name]()


if __name__ == "__main__":
    main()
