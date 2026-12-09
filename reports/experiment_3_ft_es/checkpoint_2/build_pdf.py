# ruff: noqa: E501
"""Builds the short Spanish PDF of the ft-es checkpoint 2 report (E5: FLORES+ en→es, PARD τ 0,9;
M0, M1 and M2). Run from the repository root after figures.py:

    uv run --no-project --with reportlab --with pillow python reports/experiment_3_ft_es/checkpoint_2/build_pdf.py

Every number is read at build time through one of five registered helpers that check_numbers.py
replays from the source files on its own:
- CSV cells: the worker's report of record and a copy of checkpoint 1's timing ratios (data/);
- CALC: a named formula over those cells (the same formulas are written again in check_numbers.py);
- LIT: a literal that must occur in a named text file (RESULT.md, COST.md);
- ITEMS: a setting that must hold on every row of items.csv;
- RAW: a phrase that must occur in the output_text of one named sample (the examples).
Layout from reports/experiment_1/pdfkit.py (read-only import; the same helper checkpoint 1 uses).
Not reviewed by a human.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "reports" / "experiment_1"))

import pdfkit  # noqa: E402

pdfkit.HEADER = "Experimento 3 (ft-es) · checkpoint 2: FLORES+ inglés a español · M0, M1 y M2 · sin revisión humana"

from pdfkit import TEXT_W, Doc, box, btable, bullets, figure, heading, para  # noqa: E402
from reportlab.platypus import Spacer  # noqa: E402

PDF = HERE / "ft-es-checkpoint-2.pdf"
REC = "results/ft-es/checkpoint-2/tables/report-20261205T213740Z"
SBS = f"{REC}/flores-es_side_by_side.csv"
DIF = f"{REC}/flores-es_differences.csv"
FDIF = f"{REC}/flores-es_flores_differences.csv"
RSC = f"{REC}/flores-es_flores_rescore.csv"
ITEMS = "results/ft-es-c2-flores/items.csv"
FIGS = "reports/experiment_3_ft_es/checkpoint_2/figures"
CK1 = "results/ft-es/checkpoint-1/tables/report-20261205T183436Z/mgsm-es_side_by_side.csv"
CK1_RESULT = "results/ft-es/checkpoint-1/RESULT.md"
CK1T = "reports/experiment_3_ft_es/checkpoint_2/data/ckpt1_timing_models.csv"
RESULT = "results/ft-es/checkpoint-2/RESULT.md"
ANALYSIS = "src/dllm_planners/analysis/ft_es.py"
COST = "results/ft-es/checkpoint-2/COST.md"
RUN = {
    "M0": "runs/ft-es-c2-flores-nemotron-labs-diffusion-3b-ptau0.9-b32-s0",
    "M1": "runs/ft-es-c2-flores-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-s0",
    "M2": "runs/ft-es-c2-flores-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0",
}
RATE_LO, RATE_HI = 0.74, 0.85  # USD per L4-hour: an assumption of the request, not a measured price
M = "<i>[medido]</i>"
H = "<i>[hipótesis]</i>"
MODELS = ("M0", "M1", "M2")

# ---------------------------------------------------------------- number registry
REG: list[dict] = []
_cache: dict[str, list[dict]] = {}


def rows(rel: str) -> list[dict]:
    if rel not in _cache:
        with open(ROOT / rel, encoding="utf-8", newline="") as fh:
            _cache[rel] = list(csv.DictReader(fh))
    return _cache[rel]


def pick(rel: str, sel: dict) -> dict:
    hit = [r for r in rows(rel) if all(r[k] == v for k, v in sel.items())]
    if len(hit) != 1:
        raise SystemExit(f"{rel}: {len(hit)} rows match {sel}")
    return hit[0]


def es(x: float, d: int) -> str:
    """Spanish number: decimal comma, thousands dot, true minus sign, no negative zero."""
    if round(x, d) == 0:
        x = 0.0
    s = f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", "−")


def fmt(x: float, kind: str) -> str:
    """kinds: f1, f2, f3 (decimals), int, p1 (proportion x 100, 1 decimal); a trailing s adds a sign."""
    signed = kind.endswith("s")
    k = kind[:-1] if signed else kind
    if k == "int":
        v, d = float(round(x)), 0
    elif k == "p1":
        v, d = 100 * float(x), 1
    else:
        v, d = float(x), int(k[1:])
    s = es(v, d)
    if signed and not s.startswith("−") and round(v, d) != 0:
        s = "+" + s
    return s


def cell(rel: str, col: str, kind: str, **sel) -> str:
    """One CSV cell, registered."""
    s = fmt(float(pick(rel, sel)[col]), kind)
    REG.append({"type": "csv", "src": rel, "sel": sel, "col": col, "kind": kind, "text": s})
    return s


def ci(rel: str, cols: tuple[str, str, str], kind: str, sep: str, **sel) -> str:
    """Value and 95 % CI from one row: 'value sep [lo; hi]'."""
    v, lo, hi = (cell(rel, c, kind, **sel) for c in cols)
    return f"{v}{sep}[{lo}; {hi}]"


def _read(spec: tuple) -> float:
    tag = spec[0]
    if tag == "csv":
        return float(pick(spec[1], spec[3])[spec[2]])
    if tag == "lit":
        return float(spec[3])
    if tag == "const":
        return float(spec[2])
    raise ValueError(tag)


FORMULAS = {
    # percent change from a to b
    "pct_change": lambda v: 100 * (v[1] / v[0] - 1),
    # hours x rate (USD)
    "usd": lambda v: v[0] * v[1],
    # cost per answer: forwards per answer ratio x checkpoint 1 seconds per forward ratio, minus 1
    "time_per_answer": lambda v: 100 * (v[0] / v[1] * v[2] - 1),
}


def calc(name: str, inputs: list[tuple], kind: str) -> str:
    s = fmt(FORMULAS[name]([_read(i) for i in inputs]), kind)
    REG.append({"type": "calc", "name": name, "inputs": inputs, "kind": kind, "text": s})
    return s


def lit(rel: str, needle: str, value: str, kind: str) -> str:
    """`value` must occur in the text file right after `needle` (the needle itself must occur)."""
    text = (ROOT / rel).read_text(encoding="utf-8")
    if needle not in text:
        raise SystemExit(f"{rel}: needle not found: {needle!r}")
    s = fmt(float(value), kind)
    REG.append(
        {"type": "lit", "src": rel, "needle": needle, "value": value, "kind": kind, "text": s}
    )
    return s


def items_const(col: str, value: str) -> str:
    """Every row of items.csv has `value` in `col` (a setting of the run)."""
    vals = {r[col] for r in rows(ITEMS)}
    if vals != {value}:
        raise SystemExit(f"{ITEMS}: {col} takes {vals}, expected {value}")
    REG.append({"type": "items", "src": ITEMS, "col": col, "value": value, "text": value})
    return value


def raw(model: str, sample: str, phrase: str) -> str:
    """A phrase that must occur in the output_text of one sample of this run."""
    REG.append(
        {"type": "raw", "run": RUN[model], "sample": sample, "phrase": phrase, "text": phrase}
    )
    return phrase


def konst(name: str, value: float, kind: str) -> str:
    """A constant of this report (a price assumption), printed and registered for check_numbers."""
    s = fmt(value, kind)
    REG.append({"type": "konst", "name": name, "value": value, "kind": kind, "text": s})
    return s


# ---------------------------------------------------------------- text
TITLE = "Experimento 3 (ft-es), checkpoint 2"


def build_story() -> list:
    REG.clear()
    st: list = []
    cov: dict = {}

    # ----- numbers used in the prose and in the tables
    tpf_pct_m1 = calc(
        "pct_change",
        [("csv", SBS, "M0", {"metric": "tpf"}), ("csv", SBS, "M1", {"metric": "tpf"})],
        "f1",
    )
    tpf_pct_m2 = calc(
        "pct_change",
        [("csv", SBS, "M0", {"metric": "tpf"}), ("csv", SBS, "M2", {"metric": "tpf"})],
        "f1",
    )
    ck1_pct_m2 = calc(
        "pct_change",
        [("csv", CK1, "M0", {"metric": "tpf"}), ("csv", CK1, "M2", {"metric": "tpf"})],
        "f1",
    )
    time_pct = calc(
        "time_per_answer",
        [
            ("csv", SBS, "M2", {"metric": "nfe"}),
            ("csv", SBS, "M0", {"metric": "nfe"}),
            ("csv", CK1T, "ratio_s_per_fwd_to_M0", {"model": "M2"}),
        ],
        "f1",
    )
    tpf0 = cell(SBS, "M0", "f3", metric="tpf")
    tpf1 = cell(SBS, "M1", "f3", metric="tpf")
    tpf2 = cell(SBS, "M2", "f3", metric="tpf")
    ck1_s_fwd_m1 = cell(CK1T, "ratio_s_per_fwd_to_M0", "f2", model="M1")
    ck1_s_fwd_m2 = cell(CK1T, "ratio_s_per_fwd_to_M0", "f2", model="M2")
    chrf_ex_m1_m0 = ci(
        FDIF,
        ("difference", "ci_lo", "ci_hi"),
        "f2s",
        " ",
        lang="es",
        metric="chrf_extracted",
        comparison="M1 - M0",
    )
    chrf_ex_m2_m0 = ci(
        FDIF,
        ("difference", "ci_lo", "ci_hi"),
        "f2s",
        " ",
        lang="es",
        metric="chrf_extracted",
        comparison="M2 - M0",
    )
    chrf_ex_m2_m1 = ci(
        FDIF,
        ("difference", "ci_lo", "ci_hi"),
        "f2s",
        " ",
        lang="es",
        metric="chrf_extracted",
        comparison="M2 - M1",
    )
    chrf_of_m1_m0 = cell(DIF, "difference", "f2s", metric="chrf", comparison="M1 - M0")
    chrf_of_m2_m0 = cell(DIF, "difference", "f2s", metric="chrf", comparison="M2 - M0")
    nfe_m1_m0 = ci(
        DIF, ("difference", "ci_lo", "ci_hi"), "f1s", " ", metric="nfe", comparison="M1 - M0"
    )
    nfe_m2_m0 = ci(
        DIF, ("difference", "ci_lo", "ci_hi"), "f1s", " ", metric="nfe", comparison="M2 - M0"
    )
    cont_m1_m0 = ci(
        DIF,
        ("difference", "ci_lo", "ci_hi"),
        "f1s",
        " ",
        metric="content_tokens",
        comparison="M1 - M0",
    )
    cont_m2_m0 = ci(
        DIF,
        ("difference", "ci_lo", "ci_hi"),
        "f1s",
        " ",
        metric="content_tokens",
        comparison="M2 - M0",
    )
    cap_m1_m0 = ci(
        DIF, ("difference", "ci_lo", "ci_hi"), "p1s", " ", metric="cap_hits", comparison="M1 - M0"
    )
    chrf_ex_m1 = cell(RSC, "chrf_extracted", "f2", cell="M1")
    chrf_ex_m0 = cell(RSC, "chrf_extracted", "f2", cell="M0")
    n_label = {m: cell(RSC, "n_after_label_line", "int", cell=m) for m in MODELS}
    n_first = {m: cell(RSC, "n_first_line", "int", cell=m) for m in MODELS}
    off_m0 = cell(SBS, "M0", "f2", metric="chrf")
    off_m2 = cell(SBS, "M2", "f2", metric="chrf")
    cap_hits_m0 = cell(SBS, "M0", "p1", metric="cap_hits")
    cap_hits_m1 = cell(SBS, "M1", "p1", metric="cap_hits")
    cap_hits_m2 = cell(SBS, "M2", "p1", metric="cap_hits")
    n_items = lit(RESULT, "n = 962 per model", "962", "int")
    n_cap = lit(RESULT, "256 new tokens", "256", "int")
    n_cap_ck1 = lit(CK1_RESULT, "cap hits (512)", "512", "int")
    n_rows = lit(RESULT, "2886 rows", "2886", "int")
    ic95 = lit(RESULT, "95 % percentile bootstrap", "95", "int")
    per100 = lit(ANALYSIS, "broken words per 100 words", "100", "int")
    cap = lit(COST, "Cap: 2.5 L4-hours", "2.5", "f1")
    wb_sbs = cell(SBS, "M0", "f3", metric="broken_per_100")
    wb_resc = cell(RSC, "wb_official", "f3", cell="M0")
    tau = lit(RESULT, "PARD τ 0.9", "0.9", "f1")
    seeds = lit(RESULT, "10,000 resamples, seed 0", "10000", "int")
    block = items_const("block_size", "32")
    batch = lit(RESULT, "batch=32", "32", "int")
    hours = {
        "M0": lit(COST, "| fl-m0 | GPU cell, M0 | 1587 | 0.441 |", "0.441", "f3"),
        "M1": lit(COST, "| fl-m1 | GPU cell, M1 | 1988 | 0.552 |", "0.552", "f3"),
        "M2": lit(COST, "| fl-m2 | GPU cell, M2 | 2001 | 0.556 |", "0.556", "f3"),
    }
    hours_cpu = lit(COST, "CPU jobs: 285 s = 0.079 h.", "0.079", "f3")
    hours_total = lit(COST, "| 1.735 |", "1.735", "f3")
    hours_expected = lit(COST, "about 1.9 L4-hours", "1.9", "f1")
    usd_lo = calc("usd", [("lit", COST, "| 1.735 |", "1.735"), ("const", "rate_lo", RATE_LO)], "f2")
    usd_hi = calc("usd", [("lit", COST, "| 1.735 |", "1.735"), ("const", "rate_hi", RATE_HI)], "f2")
    rate_lo = konst("rate_lo", RATE_LO, "f2")
    rate_hi = konst("rate_hi", RATE_HI, "f2")

    # ----- title and the review box
    st.append(para(TITLE, "title"))
    st.append(
        para(
            f"FLORES+ inglés a español con PARD (umbral τ {tau}, bloques de {block}, lotes de {batch}): "
            "M0 sin adapter, M1 con pérdida estándar y M2 con pérdida alineada con PARD",
            "subtitle",
        )
    )
    st.append(para("Corrida del 2026-12-05 en la L4 · sin revisión humana", "subtitle"))
    st.append(Spacer(1, 8))
    st.append(
        box(
            "Sin revisión humana",
            [
                "Nadie revisó estos números, las figuras, el extractor de traducciones ni el texto. "
                "Los números salen de los CSV del reporte de registro del worker "
                "(<i>results/ft-es/checkpoint-2/tables/report-20261205T213740Z/</i>). "
                "El texto lo redactó un agente (Claude Code).",
            ],
        )
    )

    # ----- 1 summary
    st.append(heading("Resumen", 1, "1"))
    st += bullets(
        [
            f"{M} Sobre la traducción extraída, M1 y M2 tienen menos chrF++ que M0: "
            f"diferencias M1 − M0: {chrf_ex_m1_m0} y M2 − M0: {chrf_ex_m2_m0}, con IC que excluyen 0; "
            f"la diferencia M2 − M1 es {chrf_ex_m2_m1}, con IC que incluye 0.",
            f"{M} Por forward, M1 produce {tpf_pct_m1} % y M2 {tpf_pct_m2} % más tokens que M0 "
            f"({tpf1} y {tpf2} frente a {tpf0}). Por respuesta usan menos forwards (diferencias M1 − M0: {nfe_m1_m0} "
            f"y M2 − M0: {nfe_m2_m0}), con IC que excluyen 0.",
            f"{M} El chrF++ del corte oficial (primera línea) da el resultado contrario: "
            f"diferencias M1 − M0: {chrf_of_m1_m0} y M2 − M0: {chrf_of_m2_m0}. En {n_label['M0']} de {n_items} "
            f"salidas de M0 la primera línea es una etiqueta, así que ese corte mide la etiqueta. "
            "Por eso la lectura principal es el texto extraído.",
            f"{H} La ganancia por forward en traducción es menor que en MGSM-es del checkpoint 1 "
            f"(M2 frente a M0: {ck1_pct_m2} % allí y {tpf_pct_m2} % aquí). Quizá los datos de "
            "entrenamiento, sin traducción, explican la diferencia.",
            f"No hay medición de tiempo en este checkpoint, y tokens por forward no es tiempo. "
            f"{H} M2 probablemente tampoco sea más rápido aquí: en el checkpoint 1 cada forward costó "
            f"{ck1_s_fwd_m2} veces el de M0.",
        ]
    )

    # ----- 2 results
    st.append(heading("Resultados", 1, "2"))
    st.append(
        para(
            f"El Cuadro 1 pone M0, M1 y M2 lado a lado, con las diferencias M1 − M0, M2 − M0 y M2 − M1. "
            f"Cada celda tiene el valor y su IC {ic95} % marginal; las diferencias son pareadas sobre los "
            f"mismos {n_items} ítems. Todo es {M}, leído de los CSV del reporte de registro.",
        )
    )

    def mrow(label: str, metric: str, kind: str, dkind: str) -> list:
        out = [label]
        for m in MODELS:
            out.append(ci(SBS, (m, f"{m}_ci_lo", f"{m}_ci_hi"), kind, "<br/>", metric=metric))
        for comp in ("M1 - M0", "M2 - M0", "M2 - M1"):
            out.append(
                ci(
                    DIF,
                    ("difference", "ci_lo", "ci_hi"),
                    dkind,
                    "<br/>",
                    metric=metric,
                    comparison=comp,
                )
            )
        return out

    chrf_ex_row = ["chrF++, traducción extraída (lectura principal)"]
    for m in MODELS:
        chrf_ex_row.append(
            ci(
                RSC,
                ("chrf_extracted", "chrf_extracted_ci_lo", "chrf_extracted_ci_hi"),
                "f2",
                "<br/>",
                cell=m,
            )
        )
    for comp in ("M1 - M0", "M2 - M0", "M2 - M1"):
        chrf_ex_row.append(
            ci(
                FDIF,
                ("difference", "ci_lo", "ci_hi"),
                "f2s",
                "<br/>",
                lang="es",
                metric="chrf_extracted",
                comparison=comp,
            )
        )
    table1 = [
        chrf_ex_row,
        mrow("chrF++, corte oficial (primera línea; no usar)", "chrf", "f2", "f2s"),
        mrow("tokens por forward", "tpf", "f3", "f3s"),
        mrow("forwards por respuesta (con prefill)", "nfe", "f1", "f1s"),
        mrow("tokens de contenido por respuesta", "content_tokens", "f1", "f1s"),
        mrow("respuestas que llegan a 256 tokens (%)", "cap_hits", "p1", "p1s"),
        mrow(
            f"palabras partidas por {per100} palabras (sin validar)", "broken_per_100", "f2", "f2s"
        ),
    ]
    st += btable(
        ["Métrica", "M0", "M1", "M2", "M1 − M0", "M2 − M0", "M2 − M1"],
        table1,
        [3.3, 1.45, 1.45, 1.45, 1.6, 1.6, 1.6],
        "Resultados lado a lado (FLORES+ inglés a español, n = "
        + n_items
        + " por modelo) "
        + M
        + ".",
        "Fuentes: <i>flores-es_side_by_side.csv</i>, <i>flores-es_differences.csv</i>, "
        "<i>flores-es_flores_rescore.csv</i> y <i>flores-es_flores_differences.csv</i>. "
        "Definiciones de la herramienta (<i>analysis/ft_es.py</i>): tokens por forward = media por ítem de "
        "los tokens de contenido entre los forwards hasta la última palabra; forwards por respuesta = "
        f"media de los forwards con prefill; palabras partidas = <i>broken_words@2</i> por {per100} palabras, "
        "sin validar contra etiquetas humanas. En la fila de cortes, las diferencias están en puntos porcentuales.",
        cov,
        align_right=(1, 2, 3, 4, 5, 6),
        font=7.6,
    )
    st += figure(
        ROOT / FIGS / "fig-chrf-tpf.png",
        f"chrF++ en la traducción extraída frente a tokens por forward, M0, M1 y M2, con IC {ic95} % marginales {M}.",
        "Lectura: M1 y M2 usan más tokens por forward y pierden un poco de chrF++ frente a M0. "
        "M1 y M2 no se distinguen entre sí en chrF++.",
        cov,
        width=TEXT_W * 0.86,
    )
    st += bullets(
        [
            f"{M} En tokens por forward y en forwards por respuesta, M1 y M2 se separan de M0 con IC que excluyen 0. "
            f"En tokens de contenido, las diferencias frente a M0 son {cont_m1_m0} (M1) y {cont_m2_m0} (M2).",
            f"{M} El corte en 256 tokens baja en M1 ({cap_hits_m1} % frente a {cap_hits_m0} % en M0; "
            f"diferencia {cap_m1_m0} pp). En M2 queda igual ({cap_hits_m2} % frente a {cap_hits_m0} %).",
            f"{M} Las palabras partidas no difieren entre modelos (los IC incluyen 0). La métrica no está validada.",
        ]
    )

    # ----- 3 official cut
    st.append(heading("Por qué no usar el chrF++ oficial", 1, "3"))
    st.append(
        para(
            "El corte oficial (OD-74) toma la primera línea de la salida, sin espacios iniciales. Los modelos "
            "suelen abrir con una línea de etiqueta («Spanish sentence:», «Here’s a natural Spanish translation "
            "of the sentence:») y poner la traducción en la línea siguiente. Así, el corte puntúa la etiqueta. "
            f"{M} En M0, M1 y M2, la primera línea es una etiqueta en {n_label['M0']}, {n_label['M1']} y "
            f"{n_label['M2']} de {n_items} salidas (Cuadro 2). El extractor de la herramienta toma la línea "
            "siguiente en esos casos."
        )
    )
    st += btable(
        [
            "Modelo",
            "primera línea",
            "línea tras etiqueta",
            "etiqueta en la misma línea",
            "sin traducción",
            "cambia frente al corte oficial",
        ],
        [
            [
                m,
                n_first[m],
                n_label[m],
                cell(RSC, "n_inline_label", "int", cell=m),
                cell(RSC, "n_no_translation", "int", cell=m),
                cell(RSC, "n_changed", "int", cell=m),
            ]
            for m in MODELS
        ],
        [1.0, 1.3, 1.7, 1.9, 1.3, 2.3],
        f"Clasificación del extractor de la herramienta sobre {n_items} salidas por modelo {M}.",
        "Fuente: <i>flores-es_flores_rescore.csv</i>. La clasificación es del extractor de la herramienta "
        "(<i>scoring/flores_extract.py</i>); <b>no está validada por humanos</b> y en este checkpoint nadie "
        f"leyó a mano las {n_rows} salidas.",
        cov,
        align_right=(1, 2, 3, 4, 5),
    )
    raw_m0_a = raw("M0", "flores-es-0000", "Here’s a natural Spanish translation of the sentence:")
    raw_m0_a2 = raw(
        "M0",
        "flores-es-0000",
        'Ahora tenemos ratones de 4 meses de edad que no son diabéticos, que eran diabéticos," dijo él.',
    )
    raw_m0_b = raw("M0", "flores-es-0002", "Spanish sentence:")
    raw_m0_b2 = raw(
        "M0",
        "flores-es-0002",
        "Al igual que algunos otros expertos, él es escéptico sobre si la diabetes puede curarse, destacando que estos hallazgos no tienen relevancia para las personas que ya tienen diabetes tipo 1.",
    )
    raw_m1_c = raw(
        "M1",
        "flores-es-0002",
        "Como algunos otros expertos, él es escéptico sobre si la diabetes puede curarse",
    )
    st += btable(
        ["Ítem · modelo", "Primera línea (corte oficial)", "Línea de la traducción (extractor)"],
        [
            ["flores-es-0000 · M0", raw_m0_a, raw_m0_a2],
            ["flores-es-0002 · M0", raw_m0_b, raw_m0_b2],
            ["flores-es-0002 · M1", raw_m1_c + "…", "la misma línea: no hay etiqueta"],
        ],
        [2.2, 4.4, 6.4],
        "Tres salidas de los datos. Texto literal de <i>output_text</i>, sin asteriscos ni comillas exteriores.",
        "Los ítems los elegí a mano para mostrar el mecanismo: no son una muestra. El marcador de fin de "
        "respuesta se quita antes de puntuar (<i>metrics/words.py</i>, <i>cut_at_stop</i>). "
        f"Corresponden a la corrida {M}.",
        cov,
        font=7.9,
    )
    st.append(
        para(
            f"{M} Con el corte oficial, M1 y M2 parecen mejores que M0 ({chrf_of_m1_m0} y {chrf_of_m2_m0}). "
            f"Con el texto extraído, peores ({chrf_ex_m1_m0} y {chrf_ex_m2_m0}). Esa inversión de signo es la razón "
            f"de no usar el corte oficial: M0 da {off_m0} puntos en ese corte y {chrf_ex_m0} en el extraído. "
            "El extractor no está validado; lo que sí se ve en los dos ejemplos es que la primera línea puede ser "
            "una etiqueta."
        )
    )
    st += figure(
        ROOT / FIGS / "fig-corte.png",
        f"chrF++ en el corte oficial y en la traducción extraída, por modelo, con IC {ic95} % marginales {M}.",
        f"El corte oficial da entre {off_m0} y {off_m2} puntos; el extraído, entre {chrf_ex_m1} y {chrf_ex_m0}. "
        "La ventaja aparente de M1 y M2 en el corte oficial desaparece al extraer.",
        cov,
        width=TEXT_W * 0.95,
    )

    # ----- 4 hypotheses
    st.append(heading("Hipótesis simples", 1, "4"))
    st += bullets(
        [
            f"{H} <b>H1. La ganancia por forward es menor en traducción que en matemáticas.</b> "
            "Quizá los datos de entrenamiento (gsm8k-es y bactrian-x, sin pares de traducción; <i>2026-12-04-ft-es-data.md</i>) cambian menos el "
            f"patrón de commits en traducción. {M}: M2 frente a M0 da {tpf_pct_m2} % aquí y {ck1_pct_m2} % en MGSM-es "
            f"del checkpoint 1, con {n_cap} tokens aquí y {n_cap_ck1} tokens allí, así que las tareas y los topes "
            "no son iguales. <b>Prueba:</b> medir M0 y M2 en MGSM-es con el tope de "
            f"{n_cap} tokens. Si la ganancia de M2 se mantiene, la diferencia viene de la tarea; si cae, viene del tope. "
            "Un adapter entrenado con pares de traducción también lo separaría, pero requiere GPU y aprobación.",
            f"{H} <b>H2. La pequeña caída de chrF++ extraído viene de un cambio de estilo, no de peor traducción.</b> "
            f"{M}: M1 y M2 escriben menos tokens de contenido que M0 (diferencias M1 − M0: {cont_m1_m0}; M2 − M0: {cont_m2_m0}), "
            f"y M1 llega menos al tope de {n_cap} tokens. Una salida más corta, o con menos texto fuera de la traducción, "
            "puede bajar chrF++ sin que la traducción sea peor. <b>Prueba:</b> separar precisión y recall de chrF++ "
            "(si la caída es de recall, la salida es más corta); comparar por ítem la longitud con el chrF++; y "
            "etiquetar a mano una muestra de salidas por modelo para contar preámbulos, etiquetas y notas.",
        ]
    )

    # ----- 5 what is missing
    st.append(heading("Lo que no hay", 1, "5"))
    st += bullets(
        [
            f"{M} Este checkpoint no corrió el job de timing (<i>RESULT.md</i>). No hay afirmación de velocidad.",
            f"{M} En el checkpoint 1, cada forward del batch costó {ck1_s_fwd_m1} veces (M1) y {ck1_s_fwd_m2} veces (M2) lo de M0 "
            f"(<i>data/ckpt1_timing_models.csv</i>, copia de la columna del reporte del checkpoint 1).",
            f"{H} Con las forwards por respuesta de este checkpoint y ese costo por forward, M2 tardaría cerca de {time_pct} % "
            "más por respuesta que M0. No se midió: supone que el costo por forward del checkpoint 1 vale aquí.",
        ]
    )

    # ----- 6 cost
    st.append(heading("Costo", 1, "6"))
    st += btable(
        ["Concepto", "L4-horas", "Nota"],
        [
            [f"Celda GPU M0 ({n_items} muestras)", hours["M0"], "medido en el VM; <i>COST.md</i>"],
            [f"Celda GPU M1 ({n_items} muestras)", hours["M1"], "medido en el VM; <i>COST.md</i>"],
            [f"Celda GPU M2 ({n_items} muestras)", hours["M2"], "medido en el VM; <i>COST.md</i>"],
            ["Jobs de CPU (informes y puntuación)", hours_cpu, "medido en el VM; <i>COST.md</i>"],
            ["Total contado al cierre de <i>COST.md</i>", hours_total, "medido en el VM"],
            ["Total esperado al terminar", hours_expected, f"{H} estimado en <i>COST.md</i>"],
            [
                f"Costo en USD a {rate_lo} USD/h",
                usd_lo,
                f"{H} tarifa supuesta para este reporte; sobre el total contado",
            ],
            [
                f"Costo en USD a {rate_hi} USD/h",
                usd_hi,
                f"{H} tarifa supuesta para este reporte; sobre el total contado",
            ],
        ],
        [5.0, 1.8, 6.2],
        f"Costo del checkpoint 2 (cap de {cap} L4-horas, no alcanzado) {M}.",
        "El costo en USD es una multiplicación con una tarifa supuesta; no es una factura.",
        cov,
        align_right=(1,),
    )

    # ----- 7 limitations
    st.append(heading("Limitaciones", 1, "7"))
    st += bullets(
        [
            f"Una corrida de entrenamiento por rama (M1 y M2). Los IC son bootstrap sobre los ítems ({seeds} remuestreos, semilla 0): "
            "cubren el muestreo de los ítems, no la variación entre corridas de entrenamiento.",
            f"Un solo conjunto: FLORES+ devtest inglés a español, {n_items} frases, tope de {n_cap} tokens; no hay otra tarea en este checkpoint.",
            "El extractor de traducción no está validado por humanos. Las palabras partidas tampoco.",
            f"El worker obtuvo dos valores de palabras partidas en el corte oficial para M0 ({wb_sbs} en la tabla lado a lado y {wb_resc} en el "
            "reescoreo) y no los reconcilió; aquí se reportan los dos tal como salen.",
        ]
    )
    return st


def main() -> None:
    story = build_story()
    doc = Doc(PDF, title=TITLE, author="dllm-planners (Claude Code, para Ciro)")
    doc.multiBuild(story)
    print(
        f"wrote {PDF.relative_to(ROOT)} ({PDF.stat().st_size // 1024} KB); {len(REG)} registered numbers"
    )


if __name__ == "__main__":
    main()
