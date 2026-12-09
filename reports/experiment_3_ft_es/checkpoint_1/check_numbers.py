# ruff: noqa: E501
"""Checks every number of the ft-es checkpoint 1 PDF. Run from the repository root after build_pdf.py:

    uv run --no-project --with reportlab --with pillow --with pypdf python reports/experiment_3_ft_es/checkpoint_1/check_numbers.py

1. Replays build_pdf.py's story in memory (no PDF), which records every printed number with its
   locator. For each one: a CSV cell is read again from disk (own reader) and formatted again; a
   CALC value is recomputed here from the raw inputs (items.csv, logs, RUNLOG, launch-env), not with
   build_pdf's code; a LIT must occur in its named file. The result must equal the printed text.
2. Every printed text must occur in the PDF text (pypdf), and every number in the PDF text must be
   either a registered one or a structural constant of the whitelist below (n = 200, B = 32, ...,
   checked against the spec where it is a setting).
3. The derived tables of data/ (derive.py) are recomputed here from the raw inputs with the standard
   library (point values; the intervals come from the same bootstrap as the report of record, which
   derive.py reproduces exactly before writing), and the report of record's point values are
   recomputed from items.csv.
4. The qualitative claims of the text ("the CI includes 0", "on opposite sides", ...) are asserted
   on the CSVs.
5. RESULT.md (the worker's summary) is audited: its tables are regenerated from the CSVs in its own
   format and compared cell by cell. Mismatches are listed; they fail the check unless explained in
   RESULT_KNOWN.
Exits 1 on any failure. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import build_pdf as BP  # noqa: E402

FAIL: list[str] = []
W = "results/ft-es/checkpoint-1"
REC = f"{W}/tables/report-20261205T183436Z"
DATA = "reports/experiment_3_ft_es/checkpoint_1/data"
ARMS = ("M0", "M1", "M2")
BASE = "nemotron-labs-diffusion-3b"


def fail(msg: str) -> None:
    FAIL.append(msg)


def read(rel: str) -> list[dict]:
    with open(ROOT / rel, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def one(rel: str, **sel) -> dict:
    hit = [r for r in read(rel) if all(r[k] == v for k, v in sel.items())]
    if len(hit) != 1:
        raise SystemExit(f"{rel}: {len(hit)} rows for {sel}")
    return hit[0]


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------- formatting (own copy)
def es(x: float, d: int) -> str:
    if abs(round(x, d)) == 0:
        x = 0.0
    s = f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", "−")


def fmt(raw: str | float, kind: str) -> str:
    if kind == "str":
        return str(raw)
    if kind == "ans":
        v = float(raw)
        if v.is_integer():
            return es(v, 0)
        return es(v, len(str(raw).split(".")[1].rstrip("0")))
    x = float(raw)
    if kind == "int":
        return es(round(x), 0)
    signed = kind.endswith("s")
    k = kind[:-1] if signed else kind
    v, d = {
        "pp": (100 * x, 1),
        "pp0": (100 * x, 0),
        "rel": (100 * (x - 1), 1),
    }.get(k, (x, int(k[1:]) if k.startswith("f") else -1))
    if d < 0:
        raise ValueError(kind)
    s = es(v, d)
    if signed and not s.startswith("−") and s.strip("0,") != "":
        s = "+" + s
    return s


# ---------------------------------------------------------------- raw inputs (independent)
def label(r: dict) -> str:
    m = r["model"]
    if m == BASE:
        lab = "M0"
    else:
        lab = m[len(BASE) + 4 :].upper().replace("-P", "-p")  # "-ft-m1-p25" -> "M1-p25"
    cs = re.search(r"-cs([0-9.]+)$", r["setting"])
    return lab + (f"@cs{cs.group(1)}" if cs else "")


_items: dict[str, list[dict]] = {}


def items(lang: str) -> list[dict]:
    if lang not in _items:
        _items[lang] = read(f"results/ft-es-c1-mgsm-{lang}/items.csv")
    return _items[lang]


def cell(lang: str, lab: str) -> dict[str, dict]:
    return {r["item_id"]: r for r in items(lang) if label(r) == lab}


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def pooled(rows, a, b) -> float:
    return sum(float(r[a]) for r in rows) / sum(float(r[b]) for r in rows)


def log(arm: str) -> list[dict]:
    path = ROOT / "results" / "ft-es" / "training" / "runs" / arm.lower() / "log.jsonl"
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def launch_hours() -> float:
    env = (ROOT / W / "launch-env.txt").read_text("utf-8")
    start = re.search(r"date_utc: (\S+)", env).group(1)
    end = re.search(r"- (\S+) LAUNCH END", (ROOT / W / "RUNLOG.md").read_text("utf-8")).group(1)
    t0 = datetime.fromisoformat(start.replace("Z", "+00:00"))
    t1 = datetime.fromisoformat(end.replace("Z", "+00:00"))
    return (t1 - t0).total_seconds() / 3600


def prices() -> tuple[float, float]:
    note = (ROOT / BP.TRAIN_NOTE).read_text("utf-8")
    lo, hi = re.search(r"A (\d+,\d+)-(\d+,\d+) USD por hora", note).groups()
    return float(lo.replace(",", ".")), float(hi.replace(",", "."))


def timing_batches() -> list[list[str]]:
    return json.loads((ROOT / W / "tables/timing/timing-manifest.json").read_text("utf-8"))[
        "batches"
    ]


def discordant_ids() -> list[str]:
    a, b = cell("es", "M1"), cell("es", "M2")
    return sorted(i for i in a if a[i]["mgsm_final_correct"] != b[i]["mgsm_final_correct"])


def q2_delta() -> float:
    return float(read(f"{REC}/q2.csv")[0]["delta"])


def adapter_header() -> dict[str, dict]:
    """The M2 adapter's safetensors header (own reader: 8-byte little-endian length, then JSON)."""
    raw = (ROOT / BP.ADAPTER_HDR).read_bytes()
    n = int.from_bytes(raw[:8], "little")
    head = json.loads(raw[8 : 8 + n])
    head.pop("__metadata__", None)
    return head


def adapter_dims() -> tuple[int, int, dict[str, tuple[int, int]]]:
    """(rank, layers, {projection: (d_in, d_out)}) from the header's lora_A / lora_B shapes."""
    dims: dict[str, list] = {}
    layers, ranks = set(), set()
    for k, v in adapter_header().items():
        m = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$", k)
        layers.add(int(m.group(1)))
        d = dims.setdefault(m.group(2), [0, 0])
        if m.group(3) == "A":
            ranks.add(v["shape"][0])
            d[0] = v["shape"][1]
        else:
            ranks.add(v["shape"][1])
            d[1] = v["shape"][0]
    (r,) = ranks
    return r, len(layers), {k: tuple(v) for k, v in dims.items()}


def lora_traffic() -> tuple[float, float]:
    """Extra bytes of the unmerged fp32 LoRA layers per bidirectional batch forward (own
    implementation of the byte model the PDF states): per element and step, cast x 2 + 4, lora_A
    reads x 4, lora_B writes 4, scaling 4 + 4, add 2 + 4 + 4, cast back 4 + 2; rank-sized tensors
    4 + 4 (A's output written, then read by B); one read of A and B. Returns (bytes per layer,
    MLP share)."""
    r, _layers, dims = adapter_dims()
    t = BATCH_ROWS * BLOCK
    tot = mlp = 0.0
    for proj, (din, dout) in dims.items():
        b = t * (din * (2 + 4) + din * 4) + t * r * (4 + 4)
        b += t * dout * (4 + (4 + 4) + (2 + 4 + 4) + (4 + 2)) + 4 * r * (din + dout)
        tot += b
        if proj in ("gate_proj", "up_proj", "down_proj"):
            mlp += b
    return tot, mlp / tot


BATCH_ROWS, BLOCK = 32, 32


def l4_gbs() -> float:
    return float(re.search(r"(\d+) GB/s; 24 GB", (ROOT / BP.BW_NOTE).read_text("utf-8")).group(1))


def sbs_es(metric: str, arm: str) -> float:
    return mean(float(r[metric]) for r in cell("es", arm).values())


def batch_fwd_row(arm: str) -> float:
    """Per-row mean of the batch forwards, from the run directories and the timing batches."""
    keys = {"M0": BASE, "M1": f"{BASE}-ft-m1", "M2": f"{BASE}-ft-m2"}
    run = f"ft-es-c1-mgsm-es-{keys[arm]}-ptau0.9-b32-s0"
    tot = n = 0
    for b in timing_batches():
        res = json.loads(
            (ROOT / "runs" / run / "samples" / b[0] / "result.json").read_text("utf-8")
        )
        tot += res["totals"]["batch"]["batch_fwd"] * len(b)
        n += len(b)
    return tot / n


CALC = {
    "lora:mparams": lambda: sum(math.prod(v["shape"]) for v in adapter_header().values()) / 1e6,
    "lora:gb_per_layer": lambda: lora_traffic()[0] / 1e9,
    "lora:mlp_share": lambda: lora_traffic()[1],
    "lora:gb_per_forward": lambda: lora_traffic()[0] * adapter_dims()[1] / 1e9,
    "lora:ms_estimate": lambda: lora_traffic()[0] * adapter_dims()[1] / (l4_gbs() * 1e9) * 1e3,
    "lora:flop_share": lambda: (
        sum(2 * adapter_dims()[0] * (a + b) for a, b in adapter_dims()[2].values())
        / sum(2 * a * b for a, b in adapter_dims()[2].values())
    ),
    "lora:merged_gb": lambda: (
        2 * adapter_dims()[1] * sum(a * b for a, b in adapter_dims()[2].values()) / 1e9
    ),
    "time:nfe_drop:M2": lambda: 1 - sbs_es("nfe_total", "M2") / sbs_es("nfe_total", "M0"),
    "time:bfwd_drop:M2": lambda: 1 - batch_fwd_row("M2") / batch_fwd_row("M0"),
    "correct:es:M1": lambda: sum(float(r["mgsm_final_correct"]) for r in cell("es", "M1").values()),
    "correct:es:M2": lambda: sum(float(r["mgsm_final_correct"]) for r in cell("es", "M2").values()),
    "q2:discordant": lambda: len(discordant_ids()),
    "q2:halfwidth_normal_pp": lambda: (
        1.96 * math.sqrt(len(discordant_ids())) / len(cell("es", "M1")) * 100
    ),
    "q2:max_discordant": lambda: math.floor((q2_delta() * len(cell("es", "M1")) / 1.96) ** 2),
    "q2:discordant_with_cap": lambda: sum(
        cell("es", "M1")[i]["truncated"] == "true" or cell("es", "M2")[i]["truncated"] == "true"
        for i in discordant_ids()
    ),
    "delta:neg_pp0": lambda: -q2_delta(),
    "delta:neg_pp": lambda: -float(read(f"{REC}/mgsm-en_q3.csv")[0]["delta"]),
    "train:val_fixed_delta:M1": lambda: (
        next(r["val_fixed"] for r in log("M1") if r["kind"] == "val" and r["step"] == 676)
        - next(r["val_fixed"] for r in log("M1") if r["kind"] == "val" and r["step"] == 0)
    ),
    "train:val_fixed_delta:M2": lambda: (
        next(r["val_fixed"] for r in log("M2") if r["kind"] == "val" and r["step"] == 676)
        - next(r["val_fixed"] for r in log("M2") if r["kind"] == "val" and r["step"] == 0)
    ),
    "pred:tpf_ratio_M2_M0_es": lambda: (
        mean(float(r["tpf_content"]) for r in cell("es", "M2").values())
        / mean(float(r["tpf_content"]) for r in cell("es", "M0").values())
    ),
    "cost:launch_hours": launch_hours,
    "cost:usd_lo": lambda: launch_hours() * prices()[0],
    "cost:usd_hi": lambda: launch_hours() * prices()[1],
}
for _a in ARMS:
    CALC[f"timing:batches_at_cap:{_a}"] = lambda a=_a: sum(
        max(int(cell("es", a)[i]["n_generated"]) for i in b) == 512 for b in timing_batches()
    )


# ---------------------------------------------------------------- 1. registry
def check_registry(reg: list[dict]) -> None:
    for r in reg:
        if r["type"] == "csv":
            raw = one(r["src"], **r["sel"])[r["col"]]
            got = fmt(raw, r["kind"])
            where = f"{r['src']} {r['sel']} {r['col']}"
        elif r["type"] == "calc":
            got = fmt(CALC[r["key"]](), r["kind"])
            where = f"calc {r['key']}"
        elif r["type"] == "line":
            lines = (ROOT / r["src"]).read_text("utf-8").splitlines()[r["lo"] - 1 : r["hi"]]
            span = "\n".join(lines)
            miss = [x for x in r["needles"] if x not in span]
            want = f"L{r['lo']}" if r["lo"] == r["hi"] else f"L{r['lo']}-{r['hi']}"
            got = want if not miss else f"<{miss[0]!r} not in lines {r['lo']}-{r['hi']}>"
            where = f"lines {r['src']}"
        else:
            text = (ROOT / r["src"]).read_text("utf-8")
            got = r["text"] if r["needle"] in text else f"<needle {r['needle']!r} not in file>"
            where = f"lit {r['src']}"
        if got != r["text"]:
            fail(f"[value] {where}: printed {r['text']!r}, source gives {got!r}")


# ---------------------------------------------------------------- 2. PDF text
NUM = re.compile(r"(?<![A-Za-zÀ-ÿ\d_])[−+]?\d+(?:[.,]\d+)*(?![A-Za-zÀ-ÿ\d_])")
WHITELIST = {str(i) for i in range(0, 15)} | {
    "25",
    "50",
    "75",
    "100",
    "32",
    "95",
    "200",
    "512",
    "1,96",
    "16",
}
# 0-14: section, table and checkpoint numbers, small structural counts (7 batches, 3 epochs, 6 of 32
# rows and 1 of 8, X1-X4, 14 cells, "unos 2 pp"); 25/50/75/100: the E7 checkpoint percentages; 32:
# block and batch size; 95: the CI level; 200: items per cell; 512: the token cap; 1,96: the normal
# quantile of the approximation in section 4; 16: "6 de 32 filas" wraps; checked below against the spec.


def strip_noise(text: str) -> str:
    text = re.sub(r"\S*[/_@]\S*", " ", text)  # paths, file names, code identifiers
    text = re.sub(r"mgsm-es-\d{4}", " ", text)
    text = re.sub(r"(Cuadro|Figura|sección|secciones|§)\s*\d+", " ", text)
    text = re.sub(r"(?<!\d)\d{1,2}\.\d(?!\d)", " ", text)  # section numbers 8.1, 12.3
    return text


def check_pdf(reg: list[dict]) -> None:
    from pypdf import PdfReader

    pages = PdfReader(str(BP.PDF)).pages
    texts = []
    for i, p in enumerate(pages):
        t = p.extract_text() or ""
        lines = [ln for ln in t.splitlines() if ln.strip() != str(i + 1)]  # page number
        texts.append(" ".join(lines))
    full = re.sub(r"\s+", " ", " ".join(texts))
    for r in reg:
        if r["text"] not in full:
            fail(
                f"[pdf] printed text {r['text']!r} ({r.get('src') or r.get('key')}) not found in the PDF text"
            )
    covered = set()
    for r in reg:
        covered.update(NUM.findall(r["text"]))
    unknown = sorted(
        {t for t in NUM.findall(strip_noise(full)) if t not in covered and t not in WHITELIST}
    )
    for t in unknown:
        ctx = full[max(0, full.find(t) - 60) : full.find(t) + 40]
        fail(f"[coverage] number {t!r} in the PDF is not registered: …{ctx}…")
    spec = (ROOT / "configs/experiments/ft-es-c1-mgsm-es.yaml").read_text("utf-8")
    for needle in ("max_new_tokens: 512", "batch: [32]", "tau: [0.9]"):
        if needle not in spec:
            fail(f"[whitelist] spec lacks {needle!r}")
    if {len(cell("es", a)) for a in ARMS} != {200} or {len(cell("en", a)) for a in ARMS} != {200}:
        fail("[whitelist] a core cell does not have 200 items")
    print(
        f"pdf: {len(pages)} pages, {len(reg)} registered numbers, {len(covered)} distinct number tokens"
    )


# ---------------------------------------------------------------- 3. recompute from raw inputs
def check_record_points() -> None:
    def metrics(rows):
        rows = list(rows)
        return {
            "accuracy": mean(float(r["mgsm_final_correct"]) for r in rows),
            "accuracy_flexible": mean(float(r["quality_primary"]) for r in rows),
            "tpf": mean(float(r["tpf_content"]) for r in rows),
            "forwards_per_word": pooled(rows, "nfe_gen", "out_words"),
            "nfe": mean(float(r["nfe_total"]) for r in rows),
            "broken_per_100": 100 * pooled(rows, "bw_broken", "bw_words"),
            "cap_hits": mean(r["truncated"] == "true" for r in rows),
            "empty": mean(int(r["n_content"]) == 0 for r in rows),
            "content_tokens": mean(float(r["n_content"]) for r in rows),
            "out_words": mean(float(r["out_words"]) for r in rows),
        }

    n = 0
    for lang in ("es", "en"):
        sbs = {r["metric"]: r for r in read(f"{REC}/mgsm-{lang}_side_by_side.csv")}
        for a in ARMS:
            for k, v in metrics(cell(lang, a).values()).items():
                n += 1
                if not close(v, sbs[k][a]):
                    fail(f"[items] {lang} {a} {k}: items.csv {v} != side_by_side {sbs[k][a]}")
        for r in read(f"{REC}/mgsm-{lang}_differences.csv"):
            if r["metric"] in ("accuracy", "accuracy_flexible"):
                col = "mgsm_final_correct" if r["metric"] == "accuracy" else "quality_primary"
                ca, cb = cell(lang, r["a"]), cell(lang, r["b"])
                a_only = sum(float(ca[i][col]) > float(cb[i][col]) for i in ca)
                b_only = sum(float(cb[i][col]) > float(ca[i][col]) for i in ca)
                n += 1
                if (a_only, b_only) != (int(r["a_only"]), int(r["b_only"])):
                    fail(
                        f"[items] {lang} {r['comparison']} {r['metric']}: discordant {a_only}/{b_only} != {r['a_only']}/{r['b_only']}"
                    )
        for r in read(f"{REC}/mgsm-{lang}_agreement.csv"):
            ca, cb = cell(lang, r["base"]), cell(lang, r["other"])
            same = sum(ca[i]["mgsm_final_answer"] == cb[i]["mgsm_final_answer"] for i in ca)
            n += 1
            if same != int(r["same_answer"]):
                fail(
                    f"[items] {lang} agreement {r['base']}/{r['other']}: same answer {same} != {r['same_answer']}"
                )
    for r in read(f"{DATA}/e7_marginal.csv"):
        rows = cell("es", r["cell"]).values()
        n += 2
        if not close(
            mean(float(x["mgsm_final_correct"]) for x in rows), r["accuracy"]
        ) or not close(mean(float(x["tpf_content"]) for x in rows), r["tpf"]):
            fail(f"[items] E7 {r['cell']}: point values differ from items.csv")
    for r in read(f"{REC}/mgsm-es_d2.csv"):
        rows = cell("es", r["cell"]).values()
        n += 2
        if not close(
            mean(float(x["mgsm_final_correct"]) for x in rows), r["accuracy"]
        ) or not close(mean(float(x["tpf_content"]) for x in rows), r["tpf"]):
            fail(f"[items] D2 {r['cell']}: point values differ from items.csv")
    print(f"items: {n} report-of-record point values recomputed from items.csv")


def check_derived() -> None:
    n = 0
    # timing
    tim = read(f"{W}/tables/timing/timing.csv")
    keys = {"M0": BASE, "M1": f"{BASE}-ft-m1", "M2": f"{BASE}-ft-m2"}
    batches = timing_batches()
    runs = {a: f"ft-es-c1-mgsm-es-{k}-ptau0.9-b32-s0" for a, k in keys.items()}
    tm = {r["model"]: r for r in read(f"{DATA}/timing_models.csv")}
    tb = {(r["model"], int(r["batch"])): r for r in read(f"{DATA}/timing_batches.csv")}
    for a in ARMS:
        secs = {int(r["batch_index"]): float(r["elapsed_s"]) for r in tim if r["model"] == keys[a]}
        fwd = {}
        for bi, b in enumerate(batches):
            res = json.loads(
                (ROOT / "runs" / runs[a] / "samples" / b[0] / "result.json").read_text("utf-8")
            )
            fwd[bi] = res["totals"]["batch"]["batch_fwd"]
            gen = max(int(cell("es", a)[i]["n_generated"]) for i in b)
            cap = sum(cell("es", a)[i]["truncated"] == "true" for i in b)
            row = tb[(a, bi)]
            n += 4
            if not (
                close(row["elapsed_s"], secs[bi])
                and int(row["batch_fwd"]) == fwd[bi]
                and int(row["longest_row_tokens"]) == gen
                and int(row["rows_at_cap"]) == cap
            ):
                fail(f"[derived] timing batch {a} b{bi} differs")
        tot = sum(secs.values())
        n += 3
        if (
            not close(tm[a]["total_s"], tot)
            or not close(tm[a]["s_per_sample"], tot / 200)
            or int(tm[a]["batch_fwd_total"]) != sum(fwd.values())
        ):
            fail(f"[derived] timing totals {a} differ")
        if not close(tm[a]["s_per_fwd"], tot / sum(fwd.values())):
            fail(f"[derived] timing s per forward {a} differs")
    m1 = {int(r["batch_index"]): float(r["elapsed_s"]) for r in tim if r["model"] == keys["M1"]}
    m2 = {int(r["batch_index"]): float(r["elapsed_s"]) for r in tim if r["model"] == keys["M2"]}
    if int(tm["M2"]["batches_m2_slower_than_m1"]) != sum(m2[b] > m1[b] for b in m1):
        fail("[derived] batches where M2 is slower than M1")
    # training
    tv = read(f"{DATA}/training_val.csv")
    te = read(f"{DATA}/training_epochs.csv")
    for arm in ("M1", "M2"):
        lg = log(arm)
        for r in (x for x in lg if x["kind"] == "val"):
            row = next(v for v in tv if v["arm"] == arm and int(v["step"]) == r["step"])
            n += 3
            if not all(
                close(row[k], r[k], 1e-12) for k in ("val_fixed", "m2_native", "active_len")
            ):
                fail(f"[derived] training val {arm} step {r['step']}")
        train = [x for x in lg if x["kind"] == "train"]
        for e, lo, hi in ((1, 1, 225), (2, 226, 450), (3, 451, 676)):
            row = next(v for v in te if v["arm"] == arm and int(v["epoch"]) == e)
            sel = [x for x in train if lo <= x["step"] <= hi]
            for k in ("l_rand", "l_pard"):
                vals = [x[k] for x in sel if x.get(k) is not None]
                if not vals:
                    continue
                n += 2
                if not close(row[k], statistics.fmean(vals)) or not close(
                    row[f"{k}_se"], statistics.stdev(vals) / math.sqrt(len(vals))
                ):
                    fail(f"[derived] training epoch {arm} {e} {k}")
        steps = {"25": 169, "50": 338, "75": 507, "100": 676}
        for r in read(f"{DATA}/e7_marginal.csv"):
            if r["arm"] != arm:
                continue
            seen = sum(x["tokens"] for x in train if x["step"] <= steps[r["pct"]])
            n += 1
            if int(r["tokens_seen_log"]) != seen:
                fail(f"[derived] tokens seen {r['cell']}: {r['tokens_seen_log']} != log {seen}")
    # D1
    with gzip.open(ROOT / W / "tables/d1/commits.csv.gz", "rt", encoding="utf-8") as fh:
        com = list(csv.DictReader(fh))
    inv = {v: k for k, v in keys.items()}
    defs = {
        "commit_len": ("commit_len", None),
        "forced_leftmost": ("forced_leftmost", None),
        "frontier_conf": ("frontier_conf", None),
        "ar_disagree": ("ar_disagree", None),
        "ar_prefix": ("ar_prefix", None),
        "f1_ar_disagree": ("ar_disagree", True),
        "f1_ar_prefix": ("ar_prefix", True),
        "later_ar_disagree": ("ar_disagree", False),
        "later_ar_prefix": ("ar_prefix", False),
    }
    d1 = read(f"{DATA}/d1_boot.csv")
    for name, (col, f1) in defs.items():
        vals = defaultdict(list)
        for r in com:
            if f1 is None or (r["frontier"] == "1") == f1:
                vals[inv[r["model"]]].append(float(r[col]))
        for a in ARMS:
            row = next(
                x
                for x in d1
                if x["metric"] == name and x["row_kind"] == "model" and x["model"] == a
            )
            n += 1
            if not close(row["value"], mean(vals[a])):
                fail(f"[derived] D1 {name} {a}")
        for x, y in (("M1", "M0"), ("M2", "M0"), ("M2", "M1")):
            row = next(
                r
                for r in d1
                if r["metric"] == name
                and r["row_kind"] == "difference"
                and r["model"] == f"{x} - {y}"
            )
            n += 1
            if not close(row["value"], mean(vals[x]) - mean(vals[y])):
                fail(f"[derived] D1 {name} {x} - {y}")
    # D2b
    arg = read(f"{W}/tables/d2b/argmax.csv")
    for r in read(f"{DATA}/d2b_boot.csv"):
        rows = [x for x in arg if r["source"] in ("all", x["source"])]
        dis, msk = sum(int(x["n_disagree"]) for x in rows), sum(int(x["n_masked"]) for x in rows)
        n += 4
        if (int(r["n_disagree"]), int(r["n_masked"]), int(r["n_examples"])) != (
            dis,
            msk,
            len({x["example_id"] for x in rows}),
        ) or not close(r["frac_disagree"], dis / msk):
            fail(f"[derived] D2b {r['source']}")
    # cross-language, E7 share, M0 per-item forwards per word
    cl = {(r["quantity"], r["model"]): float(r["value"]) for r in read(f"{DATA}/cross_lang.csv")}
    for a in ARMS:
        v = pooled(cell("es", a).values(), "nfe_gen", "out_words") / pooled(
            cell("en", a).values(), "nfe_gen", "out_words"
        )
        n += 1
        if not close(cl[("fpw_ratio_es_over_en", a)], v):
            fail(f"[derived] cross_lang fpw ratio {a}")
    for a in ("M1", "M2"):
        g = {
            lang: mean(float(r["tpf_content"]) for r in cell(lang, a).values())
            / mean(float(r["tpf_content"]) for r in cell(lang, "M0").values())
            - 1
            for lang in ("es", "en")
        }
        n += 3
        if not (
            close(cl[("tpf_gain_es", a)], g["es"])
            and close(cl[("tpf_gain_en", a)], g["en"])
            and close(cl[("tpf_gain_es_minus_en", a)], g["es"] - g["en"])
        ):
            fail(f"[derived] cross_lang tpf gain {a}")
    t0 = mean(float(r["tpf_content"]) for r in cell("es", "M0").values())
    for r in read(f"{DATA}/e7_share.csv"):
        final = mean(float(x["tpf_content"]) for x in cell("es", r["arm"]).values())
        mid = mean(float(x["tpf_content"]) for x in cell("es", f"{r['arm']}-p{r['pct']}").values())
        n += 1
        if not close(r["share"], (mid - t0) / (final - t0)):
            fail(f"[derived] E7 share {r['arm']} {r['pct']}")
    for r in read(f"{DATA}/m0_fpw_item.csv"):
        n += 1
        if not close(
            r["fpw_item_mean"],
            mean(float(x["nfe_gen_per_word"]) for x in cell(r["lang"], "M0").values()),
        ):
            fail(f"[derived] M0 per-item forwards per word {r['lang']}")
    # discordant items
    dq = read(f"{DATA}/q2_discordant.csv")
    ids = discordant_ids()
    n += 1
    if sorted(r["item_id"] for r in dq) != ids:
        fail("[derived] discordant item ids")
    for r in dq:
        a, b = cell("es", "M1")[r["item_id"]], cell("es", "M2")[r["item_id"]]
        n += 1
        if (r["gold"], r["m1_answer"], r["m2_answer"]) != (
            a["gold_answer"],
            a["mgsm_final_answer"],
            b["mgsm_final_answer"],
        ):
            fail(f"[derived] discordant {r['item_id']} answers")
    # adapter header and the traffic estimate
    r, layers, dims = adapter_dims()
    head = adapter_header()
    lc = read(f"{DATA}/lora_cost_summary.csv")[0]
    per_layer, mlp_share = lora_traffic()
    cfg = json.loads((ROOT / BP.ADAPTER_HDR).with_name("adapter_config.json").read_text("utf-8"))
    want = {
        "n_tensors": len(head),
        "n_params": sum(math.prod(v["shape"]) for v in head.values()),
        "n_lora_layers": len(dims) * layers,
        "n_layers": layers,
        "r": r,
        "lora_alpha": cfg["lora_alpha"],
        "tokens_per_forward": BATCH_ROWS * BLOCK,
        "bytes_per_layer": per_layer,
        "mlp_share": mlp_share,
        "bytes_per_forward": per_layer * layers,
        "l4_gbs": l4_gbs(),
    }
    for k, v in want.items():
        n += 1
        if not close(lc[k], v, 1e-9 * max(1.0, abs(v))):
            fail(f"[derived] lora_cost_summary {k}: {lc[k]} != {v}")
    n += 1
    if lc["dtypes"] != "/".join(sorted({v["dtype"] for v in head.values()})) or r != int(cfg["r"]):
        fail("[derived] lora_cost_summary dtypes or rank")
    for row in read(f"{DATA}/lora_cost.csv"):
        n += 2
        if (int(row["d_in"]), int(row["d_out"])) != dims[row["proj"]] or int(
            row["n_layers"]
        ) != layers:
            fail(f"[derived] lora_cost {row['proj']} shapes")
    # time decomposition
    tm = {r_["model"]: r_ for r_ in read(f"{DATA}/timing_models.csv")}
    secs = {a: sum(float(r_["elapsed_s"]) for r_ in tim if r_["model"] == keys[a]) for a in ARMS}
    fsum = {a: int(tm[a]["batch_fwd_total"]) for a in ARMS}
    for r_ in read(f"{DATA}/time_decomposition.csv"):
        a = r_["model"]
        per_fwd = (secs[a] / fsum[a]) / (secs["M0"] / fsum["M0"])
        exp = {
            "ratio_time": secs[a] / secs["M0"],
            "ratio_s_per_fwd": per_fwd,
            "ratio_fwd_sum": fsum[a] / fsum["M0"],
            "product_sum": per_fwd * fsum[a] / fsum["M0"],
            "ratio_fwd_row": batch_fwd_row(a) / batch_fwd_row("M0"),
            "product_row": per_fwd * batch_fwd_row(a) / batch_fwd_row("M0"),
            "ratio_nfe": sbs_es("nfe_total", a) / sbs_es("nfe_total", "M0"),
            "product_nfe": per_fwd * sbs_es("nfe_total", a) / sbs_es("nfe_total", "M0"),
            "extra_ms_per_fwd": 1000 * (secs[a] / fsum[a] - secs["M0"] / fsum["M0"]),
        }
        for k, v in exp.items():
            n += 1
            if not close(r_[k], v, 1e-9):
                fail(f"[derived] time_decomposition {a} {k}: {r_[k]} != {v}")
    print(f"derived: {n} values of data/ recomputed from the raw inputs")


# ---------------------------------------------------------------- 4. claims of the text
def check_claims() -> None:
    def ci(rel, cols=("difference", "ci_lo", "ci_hi"), **sel):
        r = one(rel, **sel)
        return tuple(float(r[c]) for c in cols)

    def has0(t):
        return t[1] <= 0 <= t[2]

    claims = []
    esd, end_ = f"{REC}/mgsm-es_differences.csv", f"{REC}/mgsm-en_differences.csv"
    comps = ("M1 - M0", "M2 - M0", "M2 - M1")
    claims.append(
        (
            "es: every accuracy difference includes 0",
            all(has0(ci(esd, comparison=c, metric="accuracy")) for c in comps),
        )
    )
    claims.append(
        (
            "es: every content-tokens difference includes 0",
            all(has0(ci(esd, comparison=c, metric="content_tokens")) for c in comps),
        )
    )
    claims.append(
        (
            "es: tpf M1-M0 and M2-M0 entirely above 0",
            all(ci(esd, comparison=c, metric="tpf")[1] > 0 for c in comps[:2]),
        )
    )
    claims.append(
        (
            "es: M2 runs more batch forwards than M1 (CI above 0)",
            ci(esd, comparison="M2 - M1", metric="batch_forwards")[1] > 0,
        )
    )
    q = read(f"{REC}/q2.csv")[0]
    d = float(q["delta"])
    claims.append(
        (
            "Q2: tpf CI above 0, accuracy lower bound below -delta, estimate 0",
            float(q["tpf_ci_lo"]) > 0
            and round(float(q["acc_ci_lo"]), 9) < -d
            and float(q["acc_difference"]) == 0,
        )
    )
    q3 = {r["comparison"]: r for r in read(f"{REC}/mgsm-en_q3.csv")}
    claims.append(
        (
            "Q3: M1 lower bound >= -delta, M2 lower bound < -delta, both CIs include 0",
            round(float(q3["M1 - M0"]["lower_bound"]), 9) >= -d
            and round(float(q3["M2 - M0"]["lower_bound"]), 9) < -d
            and all(float(r["acc_ci_lo"]) <= 0 <= float(r["acc_ci_hi"]) for r in q3.values()),
        )
    )
    claims.append(
        (
            "Q3: no output of M1 or M2 identical to M0 in English",
            all(float(r["identical_output_ids_rate"]) == 0 for r in q3.values()),
        )
    )
    claims.append(
        (
            "en: tpf of M1 and M2 above M0 (CI above 0)",
            all(ci(end_, comparison=c, metric="tpf")[1] > 0 for c in comps[:2]),
        )
    )
    d2 = f"{REC}/mgsm-es_d2.csv"
    t15 = ci(d2, ("tpf_minus_M2", "tpf_minus_M2_ci_lo", "tpf_minus_M2_ci_hi"), cell="M1@cs1.15")
    t13 = ci(d2, ("tpf_minus_M2", "tpf_minus_M2_ci_lo", "tpf_minus_M2_ci_hi"), cell="M1@cs1.3")
    claims.append(("D2: tpf CIs exclude 0 on opposite sides", t15[2] < 0 < t13[1]))
    claims.append(
        (
            "D2: accuracy CIs include 0",
            all(
                has0(
                    ci(
                        d2,
                        ("accuracy_minus_M2", "accuracy_minus_M2_ci_lo", "accuracy_minus_M2_ci_hi"),
                        cell=c,
                    )
                )
                for c in ("M1@cs1.15", "M1@cs1.3")
            ),
        )
    )
    e7 = read(f"{REC}/mgsm-es_e7.csv")
    excl = sorted(
        r["cell"]
        for r in e7
        if r["metric"] == "accuracy" and not float(r["ci_lo"]) <= 0 <= float(r["ci_hi"])
    )
    claims.append(("E7: only M1-p25 has an accuracy CI without 0", excl == ["M1-p25"]))
    sh = {(r["arm"], r["pct"]): r for r in read(f"{DATA}/e7_share.csv")}
    claims.append(
        (
            "E7: M2 at 75 % above its final tpf (share CI above 1)",
            float(sh[("M2", "75")]["ci_lo"]) > 1,
        )
    )
    claims.append(
        ("Pr5: M2 share at 25 % above one half (CI)", float(sh[("M2", "25")]["ci_lo"]) > 0.5)
    )
    sb = f"{REC}/mgsm-es_side_by_side.csv"
    m1 = one(sb, metric="tpf")
    claims.append(("Pr1: M1 tpf CI entirely above 2.6", float(m1["M1_ci_lo"]) > 2.6))
    claims.append(
        (
            "Pr2: M2 tpf CI inside [2.6, 3.4], ratio to M0 in [1.15, 1.5], accuracy in [81, 87]",
            2.6 <= float(m1["M2_ci_lo"])
            and float(m1["M2_ci_hi"]) <= 3.4
            and 1.15 <= float(m1["M2"]) / float(m1["M0"]) <= 1.5
            and 0.81 <= float(one(sb, metric="accuracy")["M2"]) <= 0.87,
        )
    )
    claims.append(
        (
            "Pr1/Pr2: accuracy CIs wider than the predicted range",
            float(one(sb, metric="accuracy")["M2_ci_lo"]) < 0.81
            and ci(esd, comparison="M1 - M0", metric="accuracy")[1] < -0.03,
        )
    )
    cl = {(r["quantity"], r["model"]): r for r in read(f"{DATA}/cross_lang.csv")}
    g = cl[("fpw_ratio_es_over_en", "M2")]
    claims.append(
        (
            "Pr3: forwards per word fall with M2 (CI below 0)",
            ci(esd, comparison="M2 - M0", metric="forwards_per_word")[2] < 0,
        )
    )
    claims.append(
        (
            "Pr3: gap point below 20 %, upper bound at or just above 20 %",
            float(g["value"]) - 1 < 0.20 <= float(g["ci_hi"]) - 1 < 0.21,
        )
    )
    claims.append(
        ("Pr4: es - en gain CI above 0", float(cl[("tpf_gain_es_minus_en", "M2")]["ci_lo"]) > 0)
    )
    claims.append(
        (
            "Pr4: points within 3 pp, CIs wider",
            all(
                abs(ci(end_, comparison=c, metric="accuracy")[0]) <= 0.03
                and ci(end_, comparison=c, metric="accuracy")[1] < -0.03
                for c in comps[:2]
            ),
        )
    )
    claims.append(
        (
            "Pr7: broken words es M2-M0 and M2-M1 CIs include 0",
            has0(ci(esd, comparison="M2 - M0", metric="broken_per_100"))
            and has0(ci(esd, comparison="M2 - M1", metric="broken_per_100")),
        )
    )
    d1 = {(r["metric"], r["model"]): r for r in read(f"{DATA}/d1_boot.csv")}
    claims.append(
        (
            "D1: disagreement M1-M0 and M2-M0 above 0, M2-M1 includes 0",
            float(d1[("ar_disagree", "M1 - M0")]["ci_lo"]) > 0
            and float(d1[("ar_disagree", "M2 - M0")]["ci_lo"]) > 0
            and float(d1[("ar_disagree", "M2 - M1")]["ci_lo"])
            <= 0
            <= float(d1[("ar_disagree", "M2 - M1")]["ci_hi"]),
        )
    )
    tvv = read(f"{DATA}/training_val.csv")
    vf = {(r["arm"], r["step"]): float(r["val_fixed"]) for r in tvv}
    claims.append(
        (
            "training: both arms end above step 0 in val_fixed (diverged)",
            vf[("M1", "676")] > vf[("M1", "0")] and vf[("M2", "676")] > vf[("M2", "0")],
        )
    )
    te = {(r["arm"], r["epoch"]): r for r in read(f"{DATA}/training_epochs.csv")}
    claims.append(
        (
            "training: per-epoch train losses fall from epoch 1 to 3",
            all(
                float(te[(a, "3")][k]) < float(te[(a, "1")][k])
                for a, k in (("M1", "l_rand"), ("M2", "l_rand"), ("M2", "l_pard"))
            ),
        )
    )
    nm = {"benchmark": "mgsm", "model": "Nemotron-3B", "decoder": "PARD t=0.9"}
    t1, t2 = (
        "results/nemotron/checkpoint-1/tables/report-20261128T231418Z/T1_scores.csv",
        "results/nemotron/checkpoint-1/tables/report-20261128T231418Z/T2_speed.csv",
    )
    inside = True
    for lang in ("es", "en"):
        ours = {r["metric"]: r for r in read(f"{REC}/mgsm-{lang}_side_by_side.csv")}
        fi = one(f"{DATA}/m0_fpw_item.csv", lang=lang)
        pairs = [
            (
                (
                    100 * float(ours["accuracy"]["M0"]),
                    100 * float(ours["accuracy"]["M0_ci_lo"]),
                    100 * float(ours["accuracy"]["M0_ci_hi"]),
                ),
                ci(t1, ("value", "ci_lo", "ci_hi"), lang=lang, metric="score", **nm),
            ),
            (
                (
                    float(ours["tpf"]["M0"]),
                    float(ours["tpf"]["M0_ci_lo"]),
                    float(ours["tpf"]["M0_ci_hi"]),
                ),
                ci(t2, ("value", "ci_lo", "ci_hi"), lang=lang, metric="tokens_per_forward", **nm),
            ),
            (
                (
                    float(ours["nfe"]["M0"]),
                    float(ours["nfe"]["M0_ci_lo"]),
                    float(ours["nfe"]["M0_ci_hi"]),
                ),
                ci(t2, ("value", "ci_lo", "ci_hi"), lang=lang, metric="nfe_total", **nm),
            ),
            (
                (float(fi["fpw_item_mean"]), float(fi["ci_lo"]), float(fi["ci_hi"])),
                ci(t2, ("value", "ci_lo", "ci_hi"), lang=lang, metric="forwards_per_word", **nm),
            ),
        ]
        for a, b in pairs:
            inside &= b[1] <= a[0] <= b[2] and a[1] <= b[0] <= a[2]
    claims.append(("section 11: every value inside the other's CI", inside))
    claims.append(
        (
            "Q2: as many items correct only by M1 as only by M2",
            int(q["m1_only_correct"]) == int(q["m2_only_correct"]),
        )
    )
    td = {r["model"]: r for r in read(f"{DATA}/time_decomposition.csv")}
    claims.append(
        (
            "time: (s per forward ratio) x (batch forward ratio, sums) equals the time ratio",
            all(close(r["product_sum"], r["ratio_time"], 1e-12) for r in td.values()),
        )
    )
    claims.append(
        (
            "time: per-row batch forwards fall less than the per-row NFE (M2)",
            float(td["M2"]["ratio_fwd_row"]) > float(td["M2"]["ratio_nfe"]),
        )
    )
    est = float(read(f"{DATA}/lora_cost_summary.csv")[0]["ms_estimate"])
    claims.append(
        (
            "7.1: measured extra ms per batch forward within a factor 2 of the estimate (same order)",
            all(0.5 < float(r["extra_ms_per_fwd"]) / est < 2 for r in td.values()),
        )
    )
    claims.append(
        (
            "7.1: the LoRA products are a small share (< 5 %) of the projection FLOPs",
            CALC["lora:flop_share"]() < 0.05,
        )
    )
    claims.append(
        (
            "7.1: gate and up are the widest LoRA outputs",
            {
                k
                for k, v in adapter_dims()[2].items()
                if v[1] == max(x[1] for x in adapter_dims()[2].values())
            }
            == {"gate_proj", "up_proj"},
        )
    )
    claims.append(
        (
            "7.1: every adapter tensor is F32",
            {v["dtype"] for v in adapter_header().values()} == {"F32"},
        )
    )
    lora_src = (ROOT / "src/dllm_planners/models/nemotron_lora.py").read_text("utf-8")
    claims.append(
        (
            "7.1: attach_adapter calls PeftModel.from_pretrained without autocast_adapter_dtype",
            "peft.PeftModel.from_pretrained(" in lora_src and "autocast" not in lora_src,
        )
    )
    for text, ok in claims:
        if not ok:
            fail(f"[claim] {text}")
    print(f"claims: {len(claims)} qualitative statements of the text checked")


# ---------------------------------------------------------------- 5. RESULT.md audit
MODE = ["even"]  # "even": the printed precision; "raw": 9 more decimals (the value behind a cell)


def en(x: float, d: int, signed: bool = False) -> str:
    """RESULT.md's number format: point decimals, true minus sign, explicit sign when asked."""
    s = f"{x:.{d + (9 if MODE[0] == 'raw' else 0)}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    elif signed and not s.startswith("-"):
        s = "+" + s
    return s.replace("-", "−")


def section(md: str, title: str) -> str:
    i = md.index(title)
    j = md.find("\n### ", i + len(title))
    return md[i : j if j > 0 else len(md)]


def row(sec: str, prefix: str) -> list[str]:
    for line in sec.splitlines():
        if line.startswith(f"| {prefix} |"):
            return [c.strip() for c in line.strip().strip("|").split("|")]
    return []


RESULT_KNOWN: dict[str, str] = {}  # where -> why a mismatch is expected (none so far)
ENUM = re.compile(r"[−+]?\d+(?:,\d{3})*(?:\.\d+)?")


def _num(t: str) -> float:
    return float(t.replace("−", "-").replace(",", ""))


def valid_rounding(got, raw) -> bool:
    """Every number of `got` is a rounding of the matching number of `raw` (the CSV value with 9
    more decimals) to the decimals `got` shows, within half a unit of its last digit; the text
    around the numbers is identical."""
    if isinstance(got, list) or isinstance(raw, list):
        return (
            isinstance(got, list)
            and isinstance(raw, list)
            and len(got) == len(raw)
            and all(valid_rounding(a, b) for a, b in zip(got, raw, strict=True))
        )
    g, r = ENUM.findall(got), ENUM.findall(raw)
    if ENUM.sub("#", got) != ENUM.sub("#", raw) or len(g) != len(r):
        return False
    for a, b in zip(g, r, strict=True):
        d = len(a.split(".")[1]) if "." in a else 0
        if abs(_num(a) - _num(b)) > 0.5 * 10**-d + 1e-9:
            return False
    return True


def audit_result() -> list[str]:
    md = (ROOT / W / "RESULT.md").read_text("utf-8")
    bad: list[str] = []
    rounding: list[str] = []
    n = [0]

    def both(want):
        MODE[0] = "even"
        a = want()
        MODE[0] = "raw"
        try:
            b = want()
        finally:
            MODE[0] = "even"
        return a, b

    def cmp(where, got, want):
        """`want` is a callable, evaluated at the printed precision and with 9 more decimals; a
        RESULT.md number that is a valid rounding of the CSV value but differs from Python's
        rounding in the last digit (a value on, or near, a half) is listed, not failed."""
        n[0] += 1
        a, raw = both(want)
        if got == a or where in RESULT_KNOWN:
            return
        if valid_rounding(got, raw):
            rounding.append(f"{where}: RESULT.md {got!r}; this check rounds to {a!r}")
            return
        bad.append(f"{where}: RESULT.md {got!r}, CSV gives {a!r}")

    def cmp_in(where, text, want):
        n[0] += 1
        a, raw = both(want)
        if a in text:
            return
        pat = (
            re.escape(ENUM.sub("#", a))
            .replace("\#", "#")
            .replace("#", r"[−+]?\d+(?:,\d{3})*(?:\.\d+)?")
        )
        hits = [m.group(0) for m in re.finditer(pat, text)]
        ok = [h for h in hits if valid_rounding(h, raw)]
        if ok:
            rounding.append(f"{where}: RESULT.md {ok[0]!r}; this check rounds to {a!r}")
            return
        bad.append(f"{where}: {a!r} not found in RESULT.md")

    dec = {"nfe": 2, "content_tokens": 2, "out_words": 2, "batch_forwards": 2}
    sbs_lab = {
        "accuracy": "accuracy (final_answer, unvalidated)",
        "accuracy_flexible": "accuracy_flexible (secondary)",
        "tpf": "tokens per forward",
        "forwards_per_word": "forwards per word (pooled)",
        "broken_per_100": "broken words / 100 (unvalidated)",
        "cap_hits": "cap hits (512)",
        "content_tokens": "content tokens",
        "out_words": "output words",
        "batch_forwards": "batch forwards",
    }
    for lang, title, nfe_lab in (
        ("es", "### Q1: MGSM-es, side by side", "NFE per answer (prefill incl.)"),
        ("en", "### Q3: MGSM-en, side by side", "NFE per answer"),
    ):
        sec = section(md, title)
        for r in read(f"{REC}/mgsm-{lang}_side_by_side.csv"):
            m = r["metric"]
            if m == "empty":
                cmp(
                    f"{lang} side by side empty",
                    row(sec, "empty outputs")[1:],
                    lambda: ["0.000"] * 3,
                )
                continue
            d = dec.get(m, 3)
            cmp(
                f"{lang} side by side {m}",
                row(sec, sbs_lab.get(m, nfe_lab))[1:],
                lambda r=r, d=d: [
                    f"{en(float(r[a]), d)} [{en(float(r[a + '_ci_lo']), d)}, {en(float(r[a + '_ci_hi']), d)}]"
                    for a in ARMS
                ],
            )
    dif_lab = {
        "accuracy": "accuracy (unvalidated)",
        "accuracy_flexible": "accuracy_flexible",
        "tpf": "tokens per forward",
        "forwards_per_word": "forwards per word",
        "nfe": "NFE per answer",
        "broken_per_100": "broken words / 100 (unvalidated)",
        "cap_hits": "cap hits",
        "empty": "empty outputs",
        "content_tokens": "content tokens",
        "out_words": "output words",
        "batch_forwards": "batch forwards",
    }
    for lang, title in (
        ("es", "### Q1: MGSM-es, paired differences"),
        ("en", "### Q3: MGSM-en, paired differences"),
    ):
        sec = section(md, title)
        rows_ = read(f"{REC}/mgsm-{lang}_differences.csv")
        for m, lab in dif_lab.items():

            def want(m=m, rows_=rows_):
                d = dec.get(m, 3)
                out = []
                for c in ("M1 - M0", "M2 - M0", "M2 - M1"):
                    r = next(x for x in rows_ if x["comparison"] == c and x["metric"] == m)
                    s = f"{en(float(r['difference']), d, True)} [{en(float(r['ci_lo']), d, True)}, {en(float(r['ci_hi']), d, True)}]"
                    if m.startswith("accuracy"):
                        s += f"; {r['a_only']} / {r['b_only']}"
                    out.append(s)
                return out

            cmp(f"{lang} differences {m}", row(sec, lab)[1:], want)
    q = read(f"{REC}/q2.csv")[0]
    sec = section(md, "### Q2 (")
    cmp(
        "Q2 tokens per forward",
        row(sec, "tokens per forward, M2 − M1")[1],
        lambda: (
            f"{en(float(q['tpf_difference']), 4, True)} [{en(float(q['tpf_ci_lo']), 4, True)}, {en(float(q['tpf_ci_hi']), 4, True)}], n_paired {q['tpf_n_paired']}, null M1 {q['tpf_null_m1']}, null M2 {q['tpf_null_m2']}"
        ),
    )
    cmp(
        "Q2 accuracy",
        row(sec, "accuracy M1 / M2")[1],
        lambda: f"{en(float(q['acc_m1']), 3)} / {en(float(q['acc_m2']), 3)}",
    )
    cmp(
        "Q2 accuracy difference",
        row(sec, "accuracy, M2 − M1")[1],
        lambda: (
            f"{en(float(q['acc_difference']), 3)} [{en(float(q['acc_ci_lo']), 4, True)}, {en(float(q['acc_ci_hi']), 4, True)}], n_paired {q['acc_n_paired']}, unpaired {q['unpaired_m1']} / {q['unpaired_m2']}"
        ),
    )
    cmp(
        "Q2 discordant",
        row(sec, "discordant items")[1],
        lambda: f"M2 only correct {q['m2_only_correct']}, M1 only correct {q['m1_only_correct']}",
    )
    cmp("Q2 verdict", row(sec, "**verdict (automatic)**")[1], lambda: f"`{q['verdict']}`")
    cmp(
        "Q2 sensitivity",
        row(sec, "all-item tokens per forward (empty = 0), M2 − M1")[1],
        lambda: (
            f"{en(float(q['tpf_all_items_difference']), 4, True)} [{en(float(q['tpf_all_items_ci_lo']), 4, True)}, {en(float(q['tpf_all_items_ci_hi']), 4, True)}], n_paired {q['tpf_all_items_n_paired']}"
        ),
    )
    for lang, title in (
        ("es", "Empty outputs (`mgsm-es_empty_outputs.csv`)"),
        ("en", "Empty outputs, MGSM-en:"),
    ):
        sec = md[md.index(title) : md.index(title) + 700]
        for r in read(f"{REC}/mgsm-{lang}_empty_outputs.csv"):
            if r["kind"] == "arm":
                cmp_in(
                    f"{lang} all-item tokens per forward {r['cell']}",
                    sec,
                    lambda r=r: (
                        f"{r['cell']} {en(float(r['tpf_all_items']), 3)} [{en(float(r['tpf_all_items_ci_lo']), 3)}, {en(float(r['tpf_all_items_ci_hi']), 3)}]"
                    ),
                )
            else:
                cmp_in(
                    f"{lang} all-item tokens per forward {r['comparison']}",
                    sec,
                    lambda r=r: (
                        f"{r['comparison'].replace('-', '−')} {en(float(r['tpf_all_items_difference']), 3, True)} [{en(float(r['tpf_all_items_ci_lo']), 3, True)}, {en(float(r['tpf_all_items_ci_hi']), 3, True)}]"
                    ),
                )
    for lang, title in (("es", "### MGSM-es agreement"), ("en", "### MGSM-en agreement")):
        sec = section(md, title)
        for r in read(f"{REC}/mgsm-{lang}_agreement.csv"):
            cmp(
                f"{lang} agreement {r['base']}/{r['other']}",
                row(sec, f"{r['base']} | {r['other']}"),
                lambda r=r: [
                    r["base"],
                    r["other"],
                    r["n_paired"],
                    r["same_answer"],
                    en(float(r["same_answer_rate"]), 3),
                    f"{r['identical_output_ids']} ({en(float(r['identical_output_ids_rate']), 3)})",
                    f"{r['identical_content_ids']} ({en(float(r['identical_content_ids_rate']), 3)})",
                ],
            )
    sec = section(md, "### Q3 (`mgsm-en_q3.csv`)")
    for r in read(f"{REC}/mgsm-en_q3.csv"):
        cmp(
            f"Q3 {r['comparison']}",
            row(sec, r["comparison"].replace("-", "−")),
            lambda r=r: [
                r["comparison"].replace("-", "−"),
                f"{en(float(r['acc_base']), 3)} / {en(float(r['acc_arm']), 3)}",
                f"{en(float(r['acc_difference']), 3, True)} [{en(float(r['acc_ci_lo']), 3, True)}, {en(float(r['acc_ci_hi']), 3, True)}]",
                en(float(r["lower_bound"]), 3, True),
                r["delta"],
                f"`{r['verdict']}`",
                en(float(r["detection_limit"]), 3),
                r["n_paired"],
                r["improved"],
                r["worsened"],
                en(float(r["same_answer_rate"]), 3),
                en(float(r["identical_output_ids_rate"]), 3),
                en(float(r["identical_content_ids_rate"]), 3),
            ],
        )
    sec = section(md, "### Q4: E7")
    e7 = read(f"{REC}/mgsm-es_e7.csv")
    for c in sorted({r["cell"] for r in e7}):
        t = next(r for r in e7 if r["cell"] == c and r["metric"] == "tpf")
        a = next(r for r in e7 if r["cell"] == c and r["metric"] == "accuracy")
        cmp(
            f"E7 {c}",
            row(sec, f"{t['arm']} | {t['pct']}"),
            lambda t=t, a=a: [
                t["arm"],
                t["pct"],
                t["step"],
                f"{int(t['tokens_seen']):,}",
                en(float(t["value_a"]), 3),
                f"{en(float(t['difference']), 3, True)} [{en(float(t['ci_lo']), 3, True)}, {en(float(t['ci_hi']), 3, True)}]",
                en(float(a["value_a"]), 3),
                f"{en(float(a['difference']), 3, True)} [{en(float(a['ci_lo']), 3, True)}, {en(float(a['ci_hi']), 3, True)}]; {a['a_only']} / {a['b_only']}",
            ],
        )
    sec = section(md, "### D2: scale diagnostic")
    labs = {
        "M1@cs1.15": "M1 @ conf_scale 1.15",
        "M1@cs1.3": "M1 @ conf_scale 1.3",
        "M1": "M1 (conf_scale 1)",
        "M2": "M2",
    }
    for r in read(f"{REC}/mgsm-es_d2.csv"):

        def want(r=r):
            out = [
                labs[r["cell"]],
                f"{en(float(r['accuracy']), 3)} [{en(float(r['accuracy_ci_lo']), 3)}, {en(float(r['accuracy_ci_hi']), 3)}]",
            ]
            out.append(
                f"{en(float(r['accuracy_minus_M2']), 3, True)} [{en(float(r['accuracy_minus_M2_ci_lo']), 3, True)}, {en(float(r['accuracy_minus_M2_ci_hi']), 3, True)}]"
                if r["accuracy_minus_M2"]
                else "-"
            )
            out.append(
                f"{en(float(r['tpf']), 3)} [{en(float(r['tpf_ci_lo']), 3)}, {en(float(r['tpf_ci_hi']), 3)}]"
            )
            out.append(
                f"{en(float(r['tpf_minus_M2']), 3, True)} [{en(float(r['tpf_minus_M2_ci_lo']), 3, True)}, {en(float(r['tpf_minus_M2_ci_hi']), 3, True)}]"
                if r["tpf_minus_M2"]
                else "-"
            )
            return out

        cmp(f"D2 {r['cell']}", row(sec, labs[r["cell"]]), want)
    sec = section(md, "### D1: commit diagnostics")
    lab = {BASE: "M0", f"{BASE}-ft-m1": "M1", f"{BASE}-ft-m2": "M2"}
    for r in read(f"{W}/tables/d1/commits-summary.csv"):
        cmp(
            f"D1 {lab[r['model']]}",
            row(sec, lab[r["model"]]),
            lambda r=r: [
                lab[r["model"]],
                r["n_decode_steps"],
                en(float(r["mean_commit_len"]), 3),
                en(float(r["forced_leftmost_rate"]), 3),
                en(float(r["mean_frontier_conf"]), 3),
                en(float(r["frac_disagree"]), 4),
                en(float(r["mean_ar_prefix"]), 3),
                f"{r['f1_n']} / {en(float(r['f1_frac_disagree']), 4)} / {en(float(r['f1_mean_ar_prefix']), 3)}",
                f"{r['later_n']} / {en(float(r['later_frac_disagree']), 4)} / {en(float(r['later_mean_ar_prefix']), 3)}",
                en(json.loads(r["frontier_freq"])["1"], 4),
            ],
        )
    sec = section(md, "### D2b: argmax comparison")
    for r in read(f"{W}/tables/d2b/argmax-summary.csv"):
        cmp(
            f"D2b {r['source']}",
            row(sec, r["source"]),
            lambda r=r: [
                r["source"],
                r["n_canvases"],
                r["n_masked"],
                r["n_disagree"],
                en(float(r["frac_disagree"]), 4),
            ],
        )
    sec = section(md, "### Timing")
    tim = read(f"{W}/tables/timing/timing.csv")
    keys = {"M0": BASE, "M1": f"{BASE}-ft-m1", "M2": f"{BASE}-ft-m2"}
    secs = {
        a: {int(r["batch_index"]): float(r["elapsed_s"]) for r in tim if r["model"] == keys[a]}
        for a in ARMS
    }
    tot = {a: sum(secs[a].values()) for a in ARMS}
    for a in ARMS:
        cmp(
            f"timing {a}",
            row(sec, a),
            lambda a=a: [a, en(tot[a], 2), en(tot[a] / 200, 3), en(tot[a] / tot["M0"], 3)],
        )
    for b in range(7):
        cmp_in(f"timing b{b}", sec, lambda b=b: " / ".join(en(secs[a][b], 1) for a in ARMS))
    slower = sum(secs["M2"][b] > secs["M1"][b] for b in secs["M1"])
    cmp_in(
        "timing: M2 slower than M1",
        sec,
        lambda: f"M2 took longer than M1 on {slower} of the 7 batches",
    )
    sec = section(md, "### M0 reproducibility check")
    nm = {"benchmark": "mgsm", "model": "Nemotron-3B", "decoder": "PARD t=0.9"}
    t1 = "results/nemotron/checkpoint-1/tables/report-20261128T231418Z/T1_scores.csv"
    t2 = "results/nemotron/checkpoint-1/tables/report-20261128T231418Z/T2_speed.csv"

    def ours(lang, m, d):
        r = one(f"{REC}/mgsm-{lang}_side_by_side.csv", metric=m)
        return f"{en(float(r['M0']), d)} [{en(float(r['M0_ci_lo']), d)}, {en(float(r['M0_ci_hi']), d)}]"

    def nemo(rel, lang, metric, d, scale=1.0):
        r = one(rel, lang=lang, metric=metric, **nm)
        return f"{en(scale * float(r['value']), d)} [{en(scale * float(r['ci_lo']), d)}, {en(scale * float(r['ci_hi']), d)}]"

    cmp(
        "M0 repro accuracy",
        row(sec, "final-answer exact match")[1:],
        lambda: [
            ours("es", "accuracy", 3),
            nemo(t1, "es", "score", 3, 0.01),
            ours("en", "accuracy", 3),
            nemo(t1, "en", "score", 3, 0.01),
        ],
    )
    cmp(
        "M0 repro tokens per forward",
        row(sec, "tokens per forward")[1:],
        lambda: [
            ours("es", "tpf", 3),
            nemo(t2, "es", "tokens_per_forward", 3),
            ours("en", "tpf", 3),
            nemo(t2, "en", "tokens_per_forward", 3),
        ],
    )
    cmp(
        "M0 repro NFE",
        row(sec, "NFE per answer (prefill incl.)")[1:],
        lambda: [
            ours("es", "nfe", 2),
            nemo(t2, "es", "nfe_total", 1),
            ours("en", "nfe", 2),
            nemo(t2, "en", "nfe_total", 1),
        ],
    )
    cmp(
        "M0 repro forwards per word",
        row(sec, "forwards per word")[1:],
        lambda: [
            f"{en(float(one(f'{REC}/mgsm-es_side_by_side.csv', metric='forwards_per_word')['M0']), 3)} (pooled)",
            f"{en(float(one(t2, lang='es', metric='forwards_per_word', **nm)['value']), 2)} (per-item mean)",
            f"{en(float(one(f'{REC}/mgsm-en_side_by_side.csv', metric='forwards_per_word')['M0']), 3)} (pooled)",
            f"{en(float(one(t2, lang='en', metric='forwards_per_word', **nm)['value']), 2)} (per-item mean)",
        ],
    )
    head = md.splitlines()[0]
    sbs_es = {r["metric"]: r for r in read(f"{REC}/mgsm-es_side_by_side.csv")}
    for a in ARMS:
        cmp_in(
            f"first line accuracy {a}",
            head,
            lambda a=a: (
                f"{a} {100 * float(sbs_es['accuracy'][a]):.1f} % [{100 * float(sbs_es['accuracy'][a + '_ci_lo']):.1f}, {100 * float(sbs_es['accuracy'][a + '_ci_hi']):.1f}]"
            ),
        )
        cmp_in(
            f"first line tokens per forward {a}",
            head,
            lambda a=a: (
                f"{a} {en(float(sbs_es['tpf'][a]), 3)} [{en(float(sbs_es['tpf'][a + '_ci_lo']), 3)}, {en(float(sbs_es['tpf'][a + '_ci_hi']), 3)}]"
            ),
        )
    print(
        f"RESULT.md: {n[0]} rows or values regenerated from the CSVs, {len(bad)} mismatches, {len(rounding)} last-digit rounding differences (a value on a half, rounded up by the worker):"
    )
    for r in rounding:
        print("   ", r)
    return bad


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    BP.build_story()
    reg = list(BP.REG)
    check_registry(reg)
    check_pdf(reg)
    check_record_points()
    check_derived()
    check_claims()
    bad = audit_result()
    for b in bad:
        fail(f"[RESULT.md] {b}")
    if FAIL:
        print(f"\nFAILED: {len(FAIL)} problem(s)")
        for f in FAIL:
            print(" -", f)
        sys.exit(1)
    print(
        f"\nOK: {len(reg)} printed numbers match their sources; derived tables, claims and RESULT.md check out."
    )


if __name__ == "__main__":
    main()
