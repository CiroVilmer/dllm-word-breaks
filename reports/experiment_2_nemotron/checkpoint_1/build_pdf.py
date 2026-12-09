# ruff: noqa: E501
"""Builds the Spanish PDF of the Nemotron experiment, checkpoint 1 (experiment A: Spanish and English
control), for the team. Run from the repository root after the steps of README.md:

    uv run --no-project --with reportlab --with pillow python reports/experiment_2_nemotron/checkpoint_1/build_pdf.py

Every number is read at build time from a CSV:
- the worker's report of record, results/nemotron/checkpoint-1/tables/report-20261128T231418Z/ (T1-T6);
- the same tool re-run with the experiment 1 references, reports/experiment_2_nemotron/checkpoint_1/report-refs/
  (its Nemotron rows must equal the record's: checked here);
- reports/experiment_2_nemotron/checkpoint_1/data/ (FLORES+ preamble, exploratory; MGSM discordant items).
The few numbers cited from COST.md, RESULT.md, the worker session or the VM say so in the text.
Layout from reports/experiment_1/pdfkit.py.
Research note: vault/10-research/investigations/2026-11-28-nemotron-checkpoint1-report.md.
Not reviewed by a human.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "reports" / "experiment_1"))

import pdfkit  # noqa: E402

pdfkit.HEADER = (
    "Experimento 2 (Nemotron) · checkpoint 1: control en español e inglés · sin revisión humana"
)

from pdfkit import TEXT_W, Doc, box, btable, bullets, figure, heading, para  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import KeepTogether, PageBreak, Spacer  # noqa: E402

PDF = HERE / "nemotron-checkpoint-1.pdf"
W = "results/nemotron/checkpoint-1"
REC = f"{W}/tables/report-20261128T231418Z"
REF = "reports/experiment_2_nemotron/checkpoint_1/report-refs"
DATA = "reports/experiment_2_nemotron/checkpoint_1/data"
FIGS = "reports/experiment_2_nemotron/checkpoint_1/figures"
M = "<i>[medido]</i>"
H = "<i>[hipótesis]</i>"
X = "<i>[medido, exploratorio, no preregistrado]</i>"
NEMO = "Nemotron-3B"
DECS = ["AR", "L2R", "PARD t=0.9", "k=2", "k=4"]
LANGS = [("es", "español"), ("en", "inglés")]

# ---------------------------------------------------------------- story helpers
ST: list = []
_pending: list = []


def mono(s, size=8.0):
    return f"<font name='Mono' size='{size}'>{escape(str(s))}</font>"


def src_line(sources):
    files = ", ".join(mono(s, 6.9) for s in sources)
    return f"<font color='#555555' size='7.4'>Fuente: {files}</font>"


def sec(text, num, level=1, newpage=True):
    while _pending:
        ST.append(_pending.pop(0))
    if level == 1 and newpage and ST:
        ST.append(PageBreak())
    _pending.append(heading(text, level, num))


def _push(flowables):
    if _pending:
        first, *rest = flowables
        ST.append(KeepTogether([*_pending, first]))
        _pending.clear()
        ST.extend(rest)
    else:
        ST.extend(flowables)


def g(text):
    """The Palatino face has no arrow glyph: set "→" in the registered Consolas face."""
    return str(text).replace("→", "<font name='Mono'>→</font>")


def P(text, style="body"):
    _push([para(g(text), style)])


def B(items):
    _push(bullets([g(t) for t in items]))


def BOX(title, paragraphs):
    _push([box(g(title), [g(t) for t in paragraphs])])


def TAB(header, rows, widths, caption, sources, note="", **kw):
    cap = f"{g(caption)}<br/>{src_line(sources)}" if sources else g(caption)
    _push(
        btable(
            [g(h) for h in header],
            [[g(c) for c in r] for r in rows],
            widths,
            cap,
            g(note),
            {},
            **kw,
        )
    )


def FIG(rel, caption, note="", sources=None, width=TEXT_W, max_h=None):
    cap = f"{g(caption)}<br/>{src_line(sources or [rel])}"
    _push(figure(ROOT / rel, cap, g(note), {}, width=width, max_h=max_h))


# ---------------------------------------------------------------- data
def rows(rel: str) -> list[dict]:
    with open(ROOT / rel, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def fl(x) -> float:
    return float(x) if x not in (None, "", "nan") else math.nan


def num(x, d=1) -> str:
    v = fl(x)
    if math.isnan(v):
        return "–"
    s = f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", "−")


def ci(r, d=1, key=("value", "ci_lo", "ci_hi")) -> str:
    v, lo, hi = key
    return f"{num(r[v], d)} [{num(r[lo], d)}; {num(r[hi], d)}]"


class Data:
    def __init__(self):
        self.t1 = rows(f"{REF}/T1_scores.csv")
        self.t2 = rows(f"{REF}/T2_speed.csv")
        self.t3 = rows(f"{REF}/T3_word_breaks.csv")
        self.t4 = rows(f"{REF}/T4_length_cuts.csv")
        self.t5 = (
            rows(f"{REF}/T5_token_cost.csv") if (ROOT / f"{REF}/T5_token_cost.csv").exists() else []
        )
        self.t6 = rows(f"{REF}/T6_paired_differences.csv")
        self.rec_t1 = rows(f"{REC}/T1_scores.csv")
        self.rec_t6 = rows(f"{REC}/T6_paired_differences.csv")
        self.fr = {(r["cell"], r["lang"]): r for r in rows(f"{DATA}/flores_rescore.csv")}
        self.fr_order = list(dict.fromkeys(r["cell"] for r in rows(f"{DATA}/flores_rescore.csv")))
        self.fcon = rows(f"{DATA}/flores_contrasts.csv")
        self.first = rows(f"{DATA}/flores_firstlines.csv")
        self.val = rows(f"{DATA}/validation/flores_validation.csv")
        self.disc = rows(f"{DATA}/mgsm_discordant.csv")
        self.models = list(dict.fromkeys(r["model"] for r in self.t1))
        self._check_record()

    def _check_record(self):
        """The Nemotron rows of the re-run with references must equal the worker's record."""

        def key(r):
            return (r["benchmark"], r["model"], r["decoder"], r["lang"], r.get("metric", ""))

        rec = {key(r): r for r in self.rec_t1}
        for r in self.t1:
            if r["model"] != NEMO:
                continue
            o = rec[key(r)]
            for f in ("value", "ci_lo", "ci_hi", "secondary_value"):
                if abs(fl(r[f]) - fl(o[f])) > 1e-9 and not (
                    math.isnan(fl(r[f])) and math.isnan(fl(o[f]))
                ):
                    raise SystemExit(f"T1 Nemotron row differs from the record: {key(r)} {f}")
        rec6 = {(r["comparison"], r["benchmark"], r["decoder"], r["lang"]): r for r in self.rec_t6}
        for r in self.t6:
            k = (r["comparison"], r["benchmark"], r["decoder"], r["lang"])
            if k in rec6 and abs(fl(r["value"]) - fl(rec6[k]["value"])) > 1e-9:
                raise SystemExit(f"T6 row differs from the record: {k}")

    def score(self, bench, model, dec, lang):
        for r in self.t1:
            if (r["benchmark"], r["model"], r["decoder"], r["lang"]) == (bench, model, dec, lang):
                return r
        return None

    def cells(self, table, bench, model=None):
        seen = []
        for r in table:
            if r["benchmark"] == bench and (model is None or r["model"] == model):
                k = (r["model"], r["decoder"])
                if k not in seen:
                    seen.append(k)
        nemo = [k for d in DECS for k in seen if k == (NEMO, d)]
        return nemo + [k for k in seen if k[0] != NEMO]

    def metric(self, table, bench, model, dec, lang, metric=None):
        for r in table:
            if (r["benchmark"], r["model"], r["decoder"], r["lang"]) == (
                bench,
                model,
                dec,
                lang,
            ) and (metric is None or r["metric"] == metric):
                return r
        return None

    def t6row(self, comp_prefix, bench, dec, lang, table=None):
        for r in table or self.t6:
            if r["comparison"].startswith(comp_prefix) and (
                r["benchmark"],
                r["decoder"],
                r["lang"],
            ) == (bench, dec, lang):
                return r
        return None


def model_label(m: str) -> str:
    return {
        "Nemotron-3B": "Nemotron 3B",
        "Fast-dLLM v2": "Fast-dLLM v2 7B",
        "Qwen": "Qwen2.5-7B",
    }.get(m, m)


# ---------------------------------------------------------------- sections
def cover(D):
    ST.append(Spacer(1, 26))
    ST.append(para("Experimento 2 (Nemotron), checkpoint 1: control en español e inglés", "title"))
    ST.append(
        para(
            "Nemotron-Labs-Diffusion-3B · 5 decodificadores × MGSM y FLORES+ · corrida del worker del 2026-11-28 en la L4 <i>fs-l4</i>",
            "subtitle",
        )
    )
    ST.append(Spacer(1, 8))
    BOX(
        "Cómo leer este documento",
        [
            f"Etiquetas: {M} lo midió el proyecto; {X} es una medición nuestra fuera del preregistro; {H} es una interpretación sin verificar.",
            "<b>Nadie lo revisó todavía.</b> Los números de los cuadros T1-T6 son los del worker autónomo (reporte de registro) y del mismo script corrido con las celdas de referencia del experimento 1. El texto lo redactó Claude Code. El extractor de MGSM (<i>final_answer</i>) y la métrica de palabras rotas no están validados contra etiquetas humanas.",
            "Los decodificadores: <b>AR</b> es el modo autoregresivo de los mismos pesos (un token por forward). <b>L2R</b> revela un token por paso, de izquierda a derecha (<i>threshold-prefix</i>, τ = 1,0). <b>PARD</b> revela el prefijo contiguo que supera τ = 0,9. <b>k = 2</b> y <b>k = 4</b> revelan exactamente k tokens por paso por confianza dentro del bloque de 32 (co-reveal).",
            "Este documento describe; las predicciones P1-P5 y la condición de L2R las leen los humanos. Ninguna lectura de aquí es una decisión.",
        ],
    )


def s1(D):
    sec("Resumen", "1", newpage=False)
    s = lambda b, d, lg, m=NEMO: D.score(b, m, d, lg)  # noqa: E731
    gate_es = D.t6row("L2R ->", "mgsm", "PARD t=0.9", "es", D.rec_t6)
    gate_en = D.t6row("L2R ->", "mgsm", "PARD t=0.9", "en", D.rec_t6)
    fr = lambda c, lg="es": D.fr[(c, lg)]  # noqa: E731

    def lab(r):
        return int(r["n_after_label_line"]) + int(r["n_inline_label"]) + int(r["n_no_translation"])

    v_all = next(r for r in D.val if r["group"] == "all")
    B(
        [
            f"<b>Corrió completo.</b> Las 10 celdas (5 decodificadores × MGSM 200 pares y FLORES+ 962 pares, español e inglés) terminaron con todas sus muestras, en batches de 32 con padding, sobre el commit 9f8992b. Pasaron los tests de GPU (4/4) y el chequeo de L2R en las dos celdas L2R {M}. Costo: 3,42 L4-horas contadas por el worker sobre un tope de 5,5 y 13,13 USD de API {M}.",
            f"<b>MGSM, con los mismos pesos, AR, L2R y PARD quedan a 1 pp o menos entre sí:</b> en español {num(s('mgsm', 'AR', 'es')['value'])}, {num(s('mgsm', 'L2R', 'es')['value'])} y {num(s('mgsm', 'PARD t=0.9', 'es')['value'])}; en inglés {num(s('mgsm', 'AR', 'en')['value'])}, {num(s('mgsm', 'L2R', 'en')['value'])} y {num(s('mgsm', 'PARD t=0.9', 'en')['value'])} {M}. El paralelismo fijo cuesta: k = 4 da {num(s('mgsm', 'k=4', 'es')['value'])} en español y {num(s('mgsm', 'k=4', 'en')['value'])} en inglés {M}.",
            f"<b>Frente a las referencias del experimento 1</b> (re-puntuadas con el mismo extractor): en MGSM español, Fast-dLLM v2 L2R da {num(s('mgsm', 'L2R', 'es', 'Fast-dLLM v2')['value'])} y Qwen2.5-7B AR {num(s('mgsm', 'AR', 'es', 'Qwen')['value'])}; en inglés, {num(s('mgsm', 'L2R', 'en', 'Fast-dLLM v2')['value'])} y {num(s('mgsm', 'AR', 'en', 'Qwen')['value'])} {M}. Con k = 4, Fast-dLLM v2 cae a {num(s('mgsm', 'k=4', 'es', 'Fast-dLLM v2')['value'])} en español, y rompe {num(D.metric(D.t3, 'mgsm', 'Fast-dLLM v2', 'k=4', 'es')['value'], 2)} palabras cada 100 contra {num(D.metric(D.t3, 'mgsm', NEMO, 'k=4', 'es')['value'], 2)} de Nemotron (métrica sin validar) {M}. Son modelos distintos (tamaño, tokenizer, entrenamiento): se leen lado a lado, no como contraste pareado.",
            f"<b>Gate de L2R (decide Ciro):</b> PARD − L2R en MGSM da {ci(gate_es)} pp en español y {ci(gate_en)} pp en inglés {M}. El extremo superior del español es exactamente 0 (sección 5).",
            f"<b>FLORES+ se re-puntuó sobre la traducción.</b> Nemotron abre la mayoría de sus traducciones al español con una etiqueta («**Spanish sentence:**»): en L2R, {lab(fr('nemo-l2r'))} de 962 salidas; en inglés, {lab(fr('nemo-l2r', 'en'))} {M}. El corte oficial puntúa esa etiqueta. Un extractor que salta la etiqueta, validado a mano sobre {v_all['n']} salidas (acierta en {v_all['ok']}, {num(v_all['ok_pct'], 0)} %) {X}, da en español: Nemotron L2R {num(fr('nemo-l2r')['chrf_extracted'])} (oficial {num(fr('nemo-l2r')['chrf_official'])}), AR {num(fr('nemo-ar')['chrf_extracted'])} ({num(fr('nemo-ar')['chrf_official'])}), contra Fast-dLLM v2 L2R {num(fr('fd-l2r')['chrf_extracted'])} y Qwen {num(fr('qwen-ar')['chrf_extracted'])} con el mismo extractor {X} (sección 8). Los puntajes oficiales siguen siendo los de registro.",
            "<b>Los dos benchmarks juntos</b> están en la sección 3 (figura y cuadro de puntajes); la velocidad y las palabras rotas de los dos benchmarks, en un cuadro cada una (secciones 6 y 7).",
            "<b>Lo que falta para el experimento B:</b> "
            + (
                "<i>HUMAN_APPROVED</i> ya está escrito; falta "
                if (ROOT / W / "HUMAN_APPROVED").exists()
                else "que Ciro escriba <i>HUMAN_APPROVED</i> y "
            )
            + "<i>L2R_DECISION.md</i> en <i>results/nemotron/checkpoint-1/</i> (sección 10).",
        ]
    )


def s2(D):
    sec("Qué se corrió y cuánto costó", "2")
    P(
        "El worker autónomo (Claude Code, claude-opus-5-5, esfuerzo xhigh) corrió el checkpoint 1 en una sola sesión, sin reanudaciones, con estos archivos congelados:"
    )
    B(
        [
            f"prompt: {mono('specs/nemotron_experiment/worker/prompt.md')}",
            f"specs: {mono('configs/experiments/nemo-a-mgsm.yaml')} y {mono('nemo-a-flores.yaml')}",
            f"preregistro: {mono('specs/nemotron_experiment/preregistration.md')}",
        ]
    )
    TAB(
        ["Dato", "Valor"],
        [
            [
                "Modelo",
                "nvidia/Nemotron-Labs-Diffusion-3B @ 0d51902d (dos claves: difusión y modo AR)",
            ],
            [
                "Celdas",
                "AR, L2R, PARD τ = 0,9, k = 2, k = 4 × MGSM (400 muestras) y FLORES+ (1.924 muestras)",
            ],
            ["Batch", "padded, B = 32 en todas las celdas; filas terminadas <i>keep</i>"],
            ["Código", "main 9f8992b, árbol limpio (<i>dirty: false</i>) en las 10 celdas"],
            ["Lanzamiento", "2026-11-28 19:55:05Z; <i>LAUNCH END exit=0</i> a las 23:21:02Z"],
            ["L4-horas contadas por el worker", "3,42 (tope 5,5; reserva de reportes 0,4)"],
            ["Tiempo de GPU de las celdas", "10.308 s = 2,86 h"],
            [
                "VM prendida",
                "19:42:25Z → 23:30:08Z = 3,80 h (incluye la preparación y la descarga)",
            ],
            ["Costo de API del worker", "13,13 USD (tope 80)"],
            [
                "Preflight",
                "descarga (en caché), <i>check_env</i> de las dos claves, tests de GPU 4/4",
            ],
            ["Chequeo de L2R", "ok en es y en, en MGSM y FLORES+, durante y después de cada celda"],
        ],
        [2.4, 6.0],
        f"Datos de la corrida {M}.",
        [
            f"{W}/launch-env.txt",
            f"{W}/COST.md",
            f"{W}/RUNLOG.md",
            f"{W}/RESULT.md",
            "worker-session/session.jsonl (total_cost_usd)",
            "gcloud lastStartTimestamp/lastStopTimestamp",
        ],
    )
    cost = [
        ["mgsm-ar", "746", "1,87"],
        ["mgsm-l2r", "1.589", "3,97"],
        ["mgsm-pard", "1.061", "2,65"],
        ["mgsm-k4", "533", "1,33"],
        ["mgsm-k2", "929", "2,32"],
        ["flores-ar", "628", "0,33"],
        ["flores-l2r", "1.764", "0,92"],
        ["flores-pard", "1.503", "0,78"],
        ["flores-k4", "569", "0,30"],
        ["flores-k2", "986", "0,51"],
    ]
    TAB(
        ["Job", "Segundos", "s por muestra (con la carga del modelo)"],
        cost,
        [2.0, 1.4, 3.0],
        f"Tiempo de cada celda en la L4, B = 32 {M}.",
        [f"{W}/RUNLOG.md", f"{W}/COST.md"],
        "L2R es la celda más cara en los dos benchmarks: revela un token por forward, como AR, y tardó el doble que AR en MGSM y casi el triple en FLORES+ (la causa no se midió). En FLORES+ L2R tardó 2,8 veces lo que proyectaba el worker (que extrapoló desde AR); igual entró con margen.",
        align_right=(1, 2),
    )
    P(
        f"<b>Proyección para el experimento B</b> (COST.md, extrapolada de español e inglés): unas 2,6 L4-horas sin L2R y unas 4,6 con L2R, contra un tope de 8,5 {H}. Riesgo conocido: en suajili el smoke midió salidas más largas (66 % de las filas AR llegan a 512 tokens) {M}."
    )


def score_table(D, bench, d=1):
    out, groups = [], []
    for model, dec in D.cells(D.t1, bench):
        if out and model != NEMO and (not groups or out[-1][0].startswith("Nemotron")):
            groups.append(len(out))
        r_es, r_en = D.score(bench, model, dec, "es"), D.score(bench, model, dec, "en")
        row = [
            f"{model_label(model)}",
            dec,
            ci(r_es, d) if r_es else "–",
            ci(r_en, d) if r_en else "–",
        ]
        if bench == "mgsm":
            row += [
                num(r_es["secondary_value"]) if r_es else "–",
                num(r_en["secondary_value"]) if r_en else "–",
            ]
        out.append(row)
    return out, groups


FLORES_CELL = {
    (NEMO, "AR"): "nemo-ar",
    (NEMO, "L2R"): "nemo-l2r",
    (NEMO, "PARD t=0.9"): "nemo-pard",
    (NEMO, "k=2"): "nemo-k2",
    (NEMO, "k=4"): "nemo-k4",
    ("Fast-dLLM v2", "L2R"): "fd-l2r",
    ("Fast-dLLM v2", "PARD t=0.9"): "fd-pard",
    ("Fast-dLLM v2", "k=2"): "fd-k2",
    ("Fast-dLLM v2", "k=4"): "fd-k4",
    ("Qwen", "AR"): "qwen-ar",
}
GROUPS = [5, 9]  # rule above the first Fast-dLLM v2 row and above Qwen


def fci(r, cut, d=1, key="chrf"):
    return f"{num(r[f'{key}_{cut}'], d)} [{num(r[f'{key}_{cut}_lo'], d)}; {num(r[f'{key}_{cut}_hi'], d)}]"


def s_both(D):
    sec("Los dos benchmarks juntos", "3")
    P(
        f"Puntaje de cada modelo y decodificador en MGSM y FLORES+, en español e inglés. MGSM: exact match con el extractor de respuesta final (sin validar). FLORES+: chrF++ de corpus sobre la traducción extraída (sección 8) {X}; entre paréntesis, el corte oficial."
    )
    FIG(
        f"{FIGS}/fig-puntajes.png",
        "MGSM y FLORES+ por modelo y decodificador, con IC95. FLORES+: puntos llenos, traducción extraída; puntos huecos, corte oficial (primera línea).",
        "A la izquierda de la primera línea punteada, Nemotron 3B; después, Fast-dLLM v2 7B y Qwen2.5-7B (referencias del experimento 1, re-puntuadas con los mismos extractores).",
        sources=[f"{REF}/T1_scores.csv", f"{DATA}/flores_rescore.csv"],
        max_h=9 * cm,
    )
    body = []
    for (model, dec), cell in FLORES_CELL.items():
        m_es, m_en = D.score("mgsm", model, dec, "es"), D.score("mgsm", model, dec, "en")
        f_es, f_en = D.fr[(cell, "es")], D.fr[(cell, "en")]
        body.append(
            [
                model_label(model),
                dec,
                ci(m_es),
                ci(m_en),
                f"{fci(f_es, 'extracted')} ({num(f_es['chrf_official'])})",
                f"{fci(f_en, 'extracted')} ({num(f_en['chrf_official'])})",
            ]
        )
    TAB(
        [
            "Modelo",
            "Decod.",
            "MGSM es, pp",
            "MGSM en, pp",
            "FLORES+ en→es, chrF++ (oficial)",
            "FLORES+ es→en, chrF++ (oficial)",
        ],
        body,
        [1.4, 1.0, 1.6, 1.6, 2.2, 2.2],
        f"Rendimiento en los dos benchmarks, IC95 entre corchetes; n = 200 pares en MGSM y 962 en FLORES+ por idioma {M}.",
        [f"{REC}/T1_scores.csv", f"{REF}/T1_scores.csv", f"{DATA}/flores_rescore.csv"],
        "MGSM viene de T1 (el reporte de registro para Nemotron y el mismo script para las referencias). FLORES+ extraído es exploratorio y no está preregistrado; el valor entre paréntesis es el puntaje oficial (OD-74).",
        group_rows=GROUPS,
        align_right=(2, 3, 4, 5),
        font=7.6,
    )


def s3(D):
    sec("MGSM", "4")
    FIG(
        f"{REF}/A1_scores_es_en.png",
        "A1: puntaje en español e inglés por modelo y decodificador, con IC95 (MGSM: exact match con el extractor <i>final_answer</i>; FLORES+: chrF++ de corpus con el corte oficial). Naranja: español; azul: inglés. Círculo: Nemotron 3B; cuadrado: Fast-dLLM v2 7B; triángulo: Qwen2.5-7B AR.",
        f"Las referencias del experimento 1 (Fast-dLLM v2 7B y Qwen2.5-7B) se re-puntuaron con el mismo extractor (decisión de Ciro del 2026-11-28). Fast-dLLM v2 tiene otro tokenizer y otros pesos: sus celdas son marcas de referencia, no un contraste pareado con Nemotron {M}.",
        sources=[f"{REF}/A1_scores_es_en.png", f"{REF}/A1_scores_es_en.csv"],
        max_h=10 * cm,
    )
    body, groups = score_table(D, "mgsm")
    TAB(
        [
            "Modelo",
            "Decodificador",
            "Español, pp [IC95]",
            "Inglés, pp [IC95]",
            "flex. es",
            "flex. en",
        ],
        body,
        [1.6, 1.3, 2.0, 2.0, 0.8, 0.8],
        f"T1, MGSM: exact match con <i>final_answer</i> (principal, sin validar) y flexible-extract de lm-eval (secundario), n = 200 por idioma {M}.",
        [f"{REC}/T1_scores.csv", f"{REF}/T1_scores.csv"],
        "flexible-extract es el puntaje del experimento 1. En Nemotron toma el «$$» final del LaTeX como respuesta (hallazgo del smoke), por eso da valores tan bajos; no se usa para comparar. Las referencias usan el mismo extractor principal que Nemotron.",
        group_rows=groups,
        align_right=(2, 3, 4, 5),
        font=8.2,
    )
    t6 = []
    for comp in ("AR -> diffusion", "L2R -> diffusion decoder", "Qwen -> Fast-dLLM"):
        for r in D.t6:
            if r["comparison"].startswith(comp) and r["benchmark"] == "mgsm":
                t6.append(
                    [
                        r["comparison"].split(",")[0].replace("->", "→"),
                        r["decoder"],
                        r["lang"],
                        ci(r),
                        r["n"],
                    ]
                )
    TAB(
        ["Familia", "Decodificador", "Idioma", "Diferencia, pp [IC95]", "n"],
        t6,
        [2.6, 1.3, 0.8, 2.2, 0.6],
        f"T6, MGSM: diferencias pareadas por ítem (decodificador menos ancla), bootstrap pareado {M}.",
        [f"{REF}/T6_paired_differences.csv"],
        "«AR → difusión» compara cada decodificador de difusión con el modo AR de los mismos pesos. «L2R → decodificador» compara con L2R de los mismos pesos. «Qwen → Fast-dLLM v2» mezcla objetivo, datos y decodificación: mide otra cosa y se lee aparte (diseño §3.1). Copiado de la herramienta, no reinterpretado.",
        align_right=(3, 4),
        font=8.2,
    )
    disc = [
        [
            r["decoder"] + " vs " + r["anchor"],
            r["lang"],
            r["both_correct"],
            r["only_decoder"],
            r["only_anchor"],
            r["neither"],
            num(r["diff_pp"]),
        ]
        for r in D.disc
    ]
    TAB(
        ["Par", "Idioma", "Ambos bien", "Solo decod.", "Solo ancla", "Ninguno", "Dif. pp"],
        disc,
        [2.2, 0.8, 1.1, 1.1, 1.1, 1.0, 0.9],
        f"Ítems discordantes de MGSM detrás de cada diferencia de T6 de Nemotron (n = 200 por idioma) {M}.",
        [f"{DATA}/mgsm_discordant.csv"],
        "La diferencia pareada es (solo decodificador − solo ancla) / 200. Muestra cuántos ítems mueven cada contraste: frente a AR, k = 4 falla 36 ítems que AR acierta y acierta 6 que AR falla en español (25 y 4 en inglés), mientras que PARD y L2R difieren en 2 ítems en cada idioma.",
        align_right=(2, 3, 4, 5, 6),
        font=8.2,
    )


def s4(D):
    sec("Gate de L2R para el experimento B (decide Ciro)", "5")
    P(
        "<b>La regla preregistrada</b> (preregistro §5): L2R corre en el experimento B solo si el IC95 pareado de PARD − L2R en MGSM <i>excluye 0</i> en español o en inglés. La aplican los humanos, que escriben <i>L2R_DECISION.md</i> con las dos diferencias, sus intervalos y exactamente una línea <i>l2r: run</i> o <i>l2r: skip</i>."
    )
    g = [D.t6row("L2R ->", "mgsm", "PARD t=0.9", lg, D.rec_t6) for lg, _ in LANGS]
    dd = {r["lang"]: r for r in D.disc if r["decoder"] == "PARD t=0.9" and r["anchor"] == "L2R"}
    TAB(
        ["Idioma", "PARD − L2R, pp", "ci_lo", "ci_hi", "n", "Solo L2R bien", "Solo PARD bien"],
        [
            [
                lg,
                num(r["value"]),
                num(r["ci_lo"]),
                num(r["ci_hi"]),
                r["n"],
                dd[lg]["only_anchor"],
                dd[lg]["only_decoder"],
            ]
            for (lg, _), r in zip(LANGS, g, strict=True)
        ],
        [0.9, 1.3, 0.9, 0.9, 0.6, 1.3, 1.3],
        f"Las filas del gate, tal como las escribió el reporte de registro, y los ítems discordantes {M}.",
        [f"{REC}/T6_paired_differences.csv (líneas 10-11)", f"{DATA}/mgsm_discordant.csv"],
        align_right=(1, 2, 3, 4, 5, 6),
    )
    B(
        [
            f"<b>Inglés:</b> 1 ítem a favor de cada uno; diferencia 0 con intervalo [−1,5; 1,5]. Incluye 0 {M}.",
            f"<b>Español:</b> 2 ítems donde L2R acierta y PARD no, ninguno al revés. La diferencia nunca puede ser positiva en un remuestreo, y vale 0 en todo remuestreo que no tome ninguno de esos 2 ítems, cerca de (1 − 2/200)^200 ≈ 13 % de los remuestreos {H}. Por eso el percentil 97,5 cae exactamente en 0,0 {M}.",
            "<b>Lo que hay que decidir:</b> si un intervalo cerrado [−2,5; 0,0] «excluye 0». Leído literalmente, no lo excluye (0 es su extremo). Una lectura alternativa es que PARD nunca supera a L2R en español en esta muestra. El documento no toma la decisión.",
            f"Contexto del diseño (§5): si PARD ≈ L2R, PARD representa la calidad de la difusión de este modelo en la curva, como pasó en Fast-dLLM v2. Correr L2R en B agrega unas 2 L4-horas según COST.md {H}.",
        ]
    )


def s5(D):
    sec("Velocidad: tokens por forward y forwards por palabra", "6")
    FIG(
        f"{REF}/A2_score_vs_forwards.png",
        "A2: puntaje contra forwards por token (frontera calidad/costo), por idioma y modelo. Círculo: Nemotron 3B; cuadrado: Fast-dLLM v2 7B; triángulo: Qwen2.5-7B AR. Naranja: español; azul: inglés.",
        "Menos forwards por token es más rápido en pasos de decodificación (no en tiempo de reloj: el costo de un forward depende del modelo y del batch). En FLORES+ la figura usa el puntaje oficial (sección 8).",
        sources=[f"{REF}/A2_score_vs_forwards.png", f"{REF}/A2_score_vs_forwards.csv"],
        max_h=9 * cm,
    )
    body = []
    for (model, dec), cell in FLORES_CELL.items():
        row = [model_label(model), dec]
        for bench in ("mgsm", "flores"):
            for lg, _ in LANGS:
                tpf = D.metric(D.t2, bench, model, dec, lg, "tokens_per_forward")
                row.append(num(tpf["value"], 2) if tpf else "–")
        for lg, _ in LANGS:
            fpw = D.metric(D.t2, "mgsm", model, dec, lg, "forwards_per_word")
            row.append(num(fpw["value"], 2) if fpw else "–")
        for lg, _ in LANGS:
            row.append(num(D.fr[(cell, lg)]["fpw_extracted"], 2))
        body.append(row)
    TAB(
        [
            "Modelo",
            "Decod.",
            "tok/fwd MGSM es",
            "MGSM en",
            "FLORES+ es",
            "FLORES+ en",
            "fwd/pal. MGSM es",
            "MGSM en",
            "FLORES+ es",
            "FLORES+ en",
        ],
        body,
        [1.4, 0.9, 0.9, 0.8, 0.9, 0.9, 0.9, 0.8, 0.9, 0.9],
        f"T2 de los dos benchmarks: tokens por forward y forwards por palabra (medias por ítem) {M}.",
        [f"{REF}/T2_speed.csv", f"{DATA}/flores_rescore.csv"],
        "tokens/fwd: tokens de contenido sobre los forwards hasta el último token de contenido (T2, <i>analysis/nemotron.py</i>). fwd/palabra: forwards de decode y commit de toda la fila sobre las palabras \\p{L}+ del texto puntuado; en MGSM es T2 tal cual; en FLORES+ las palabras son las de la traducción extraída (no las de la primera línea, que en Nemotron suele ser la etiqueta) "
        + X
        + ". El numerador cuenta todos los forwards de la fila; en Nemotron incluye los de la explicación que sigue a la traducción, y por eso fwd/palabra en FLORES+ en→es sigue alto "
        + H
        + ". tokens/fwd no depende del corte. Los dos conteos no son el mismo y no se igualan.",
        group_rows=GROUPS,
        align_right=tuple(range(2, 10)),
        font=7.4,
    )


def s6(D):
    sec("Palabras rotas", "7")
    FIG(
        f"{REF}/A3_word_breaks.png",
        "A3: palabras rotas cada 100 palabras (broken_words@2, non_word + splice, Zipf τ 1,5), en español e inglés, por decodificador, Nemotron contra Fast-dLLM v2. Métrica sin validar contra etiquetas humanas. En FLORES+ la figura usa la primera línea (oficial); los cuadros de abajo usan la traducción extraída.",
        "",
        sources=[f"{REF}/A3_word_breaks.png", f"{REF}/A3_word_breaks.csv"],
        max_h=5 * cm,
    )
    body = []
    for (model, dec), cell in FLORES_CELL.items():
        row = [model_label(model), dec]
        for lg, _ in LANGS:
            r = D.metric(D.t3, "mgsm", model, dec, lg)
            row.append(ci(r, 2) if r else "–")
        for lg, _ in LANGS:
            row.append(fci(D.fr[(cell, lg)], "extracted", 2, "wb"))
        body.append(row)
    TAB(
        ["Modelo", "Decod.", "MGSM es", "MGSM en", "FLORES+ en→es", "FLORES+ es→en"],
        body,
        [1.4, 1.0, 1.7, 1.7, 1.7, 1.7],
        f"T3 de los dos benchmarks: palabras rotas cada 100 palabras puntuadas (non_word + splice, τ 1,5), IC95 entre corchetes {M}; métrica sin validar.",
        [f"{REF}/T3_word_breaks.csv", f"{DATA}/flores_rescore.csv"],
        "MGSM: T3 tal cual. FLORES+: las mismas filas de broken_words@2, contando solo las palabras de la traducción extraída "
        + X
        + ". Con la primera línea (oficial), el script reproduce las columnas de items.csv (sección 8).",
        group_rows=GROUPS,
        align_right=(2, 3, 4, 5),
        font=7.6,
    )
    body = []
    for (model, dec), cell in FLORES_CELL.items():
        row = [model_label(model), dec]
        for lg, _ in LANGS:
            r = D.score("mgsm", model, dec, lg)
            row.append(ci(r) if r else "–")
        for lg, _ in LANGS:
            row.append(fci(D.fr[(cell, lg)], "extracted"))
        body.append(row)
    TAB(
        ["Modelo", "Decod.", "MGSM es", "MGSM en", "FLORES+ en→es", "FLORES+ es→en"],
        body,
        [1.4, 1.0, 1.7, 1.7, 1.7, 1.7],
        f"T1 de los dos benchmarks: rendimiento (MGSM: exact match con el extractor de respuesta final, pp; FLORES+: chrF++ de corpus sobre la traducción extraída), IC95 entre corchetes {M}.",
        [f"{REC}/T1_scores.csv", f"{REF}/T1_scores.csv", f"{DATA}/flores_rescore.csv"],
        "MGSM: T1 tal cual (extractor sin validar contra etiquetas humanas). FLORES+: traducción extraída "
        + X
        + "; con el corte oficial (primera línea), ver el cuadro 3 y la sección 8.",
        group_rows=GROUPS,
        align_right=(2, 3, 4, 5),
        font=7.6,
    )


def s7(D):
    sec("FLORES+: re-puntuación sobre la traducción", "8")
    P(
        f"<b>El problema.</b> El corte oficial de FLORES+ (OD-74) puntúa solo la primera línea de la salida. Nemotron suele abrir su traducción al español con una etiqueta («**Spanish sentence:**», «La oración en español sería:») y pone la traducción en la línea siguiente o en la misma línea, después de la etiqueta. Así el corte oficial puntúa la etiqueta y no la traducción {M}. El worker lo señaló leyendo 2 salidas (RESULT.md, Failures); acá se midió en todas."
    )
    P(
        f"<b>De dónde sale la etiqueta.</b> El prompt de FLORES+ es una plantilla de completado que termina con la etiqueta del idioma de destino: «English sentence: …» y, en la línea siguiente, «Spanish sentence:». Se manda como mensaje de chat (<i>chat: true</i> en el dataset); Nemotron responde repitiendo esa etiqueta, casi siempre en negrita {M}. Que con otro prompt desaparezca no se probó {H}."
    )
    FIG(
        f"{FIGS}/fig-cortes.png",
        "T4: salidas cortadas por el tope de tokens, por modelo y decodificador, con IC95.",
        f"En FLORES+ en→es, Nemotron llega al tope de 128 tokens en el 58-84 % de las salidas {M}. En las salidas leídas, después de la traducción viene una explicación («**Explanation:**», «### Key adjustments:»); que eso explique los cortes es una {H}.",
        sources=[f"{REF}/T4_length_cuts.csv"],
        max_h=7 * cm,
    )
    P(
        "<b>Cómo se mide</b> (<i>flores_extract.py</i>, aplicado igual a todas las celdas, Nemotron y referencias):"
    )
    B(
        [
            "Se toma la salida hasta el token de parada, sin espacios iniciales, y se mira su primera línea.",
            "<b>Línea de etiqueta:</b> si la línea, sin marcas de markdown, termina en «:» y hay otra línea con texto después, se pasa a esa línea (hasta 3 veces). Una etiqueta sin nada después cuenta como «sin traducción» (texto vacío).",
            "<b>Etiqueta en la misma línea:</b> si la línea empieza con una etiqueta corta (hasta 12 palabras, sin comillas, con una palabra como «sentence», «translation», «traducción», «oración», «frase») seguida de «:», la traducción empieza después de los dos puntos. Así no se tocan oraciones reales con dos puntos (por ejemplo «Danius dijo: …»).",
            "Se puntúa una sola línea, como OD-74. Del texto se sacan los asteriscos de markdown y un par de comillas que envuelva toda la línea.",
        ]
    )
    vt = [
        [
            r["group_label"],
            r["n"],
            f"{r['ok']} ({num(r['ok_pct'], 0)} %)",
            r["ok_cut"],
            r["wrong"],
            f"{r['official_ok']} ({num(r['official_ok_pct'], 0)} %)",
        ]
        for r in D.val
    ]
    TAB(
        [
            "Grupo",
            "n",
            "Extractor correcto",
            "…de ellas cortadas",
            "Extractor mal",
            "Corte oficial correcto",
        ],
        vt,
        [2.6, 0.6, 1.4, 1.2, 1.0, 1.5],
        f"Validación del extractor sobre una muestra estratificada al azar (semilla 0), etiquetada a mano leyendo la fuente, la salida y el texto extraído {M}.",
        [
            f"{DATA}/validation/flores_sheet.csv",
            f"{DATA}/validation/flores_labels.csv",
            f"{DATA}/validation/flores_validation.csv",
        ],
        "«Correcto»: el texto puntuado es la traducción de la oración fuente, sin etiqueta ni comentarios, o está vacío cuando la salida no trae traducción. «Cortadas»: correctas pero truncadas por el tope de 128 tokens; cuentan con lo que quedó. La etiqueta la puso un agente revisor (Claude Code) que no escribió el extractor, y Claude Code controló una parte; no es una etiqueta humana.",
        bold_rows=(0,),
        align_right=(1, 2, 3, 4, 5),
        font=7.8,
    )
    lid = [
        [
            D.fr[(c, lg)]["label"],
            lg,
            f"{num(100 * fl(D.fr[(c, lg)]['lid_target_official']), 0)} %",
            f"{num(100 * fl(D.fr[(c, lg)]['lid_target_extracted']), 0)} %",
        ]
        for c in D.fr_order
        for lg, _ in LANGS
        if c.startswith("nemo")
    ]
    tot = lambda k: sum(int(r[k]) for r in D.fr.values())  # noqa: E731
    P(
        f"<b>Chequeo automático sobre todas las salidas:</b> la identificación de idioma (fastText lid.176) del texto puntuado (cuadro siguiente). Con el corte oficial, buena parte del español de Nemotron se identifica como otro idioma, porque la etiqueta está en inglés; con el extractor, casi todo queda en el idioma de destino {M}. "
        f"<b>Reproducción:</b> con el corte oficial, el script recalcula exactamente el chrF++ de las {num(sum(int(r['n']) for r in D.fr.values()), 0)} salidas (<i>chrf_stats</i> de items.csv). Las palabras (<i>out_words</i>) difieren en {tot('check_out_words_mismatch')} de las salidas y las palabras rotas (palabras y non_word + splice) en {tot('check_bw_mismatch')}, todas en las referencias de Fast-dLLM v2 con k = 2 y k = 4; en las 5 celdas de Nemotron coinciden todas. En {tot('check_bw_subtype_mismatch')} salidas cambia solo el subtipo (non_word o splice) de alguna palabra rota, no el total: al puntuar la salida completa hay más palabras «donantes» para detectar un splice {M}."
    )
    TAB(
        ["Celda", "Idioma", "En el idioma de destino, oficial", "…extraído"],
        lid,
        [2.2, 0.8, 2.2, 1.6],
        f"Porcentaje del texto puntuado que fastText identifica en el idioma de destino, Nemotron (n = 962 por fila) {M}.",
        [f"{DATA}/flores_rescore.csv"],
        align_right=(2, 3),
        font=7.8,
    )
    FIG(
        f"{FIGS}/fig-flores-preambulo.png",
        "FLORES+: chrF++ de corpus con el corte oficial y sobre la traducción extraída, por celda, con IC95 y el % de salidas que abren con una etiqueta.",
        f"Exploratorio, no preregistrado {X}. A la izquierda de la línea punteada, Nemotron; a la derecha, las referencias del experimento 1.",
        sources=[f"{DATA}/flores_rescore.csv"],
        max_h=11.5 * cm,
    )
    tab = []
    for cell in D.fr_order:
        for lg, _ in LANGS:
            r = D.fr[(cell, lg)]
            tab.append(
                [
                    r["label"],
                    lg,
                    r["n_after_label_line"],
                    r["n_inline_label"],
                    r["n_no_translation"],
                    r["n_span_cut"],
                    fci(r, "official", 2),
                    fci(r, "extracted", 2),
                ]
            )
    TAB(
        [
            "Celda",
            "Idioma",
            "Etiqueta en línea aparte",
            "Etiqueta en la misma línea",
            "Sin traducción",
            "Traducción cortada",
            "chrF++ oficial",
            "chrF++ extraído",
        ],
        tab,
        [1.8, 0.6, 0.9, 0.9, 0.8, 0.8, 1.7, 1.7],
        f"Qué hizo el extractor y chrF++ de corpus con los dos cortes, por celda e idioma (n = 962) {X}.",
        [f"{DATA}/flores_rescore.csv"],
        "«Traducción cortada»: la salida terminó por el tope de tokens dentro de la traducción extraída; cuenta con lo que quedó. El chrF++ oficial recalculado coincide con items.csv (el script lo verifica).",
        align_right=(2, 3, 4, 5, 6, 7),
        font=7.2,
    )
    con = [
        [
            r["cut"].replace("extracted", "extraído").replace("official", "oficial"),
            r["comparison"].split(",")[0].replace("->", "→"),
            r["decoder"].replace("Nemotron ", ""),
            r["lang"],
            ci(r, 2),
        ]
        for r in D.fcon
    ]
    TAB(
        ["Corte", "Familia", "Decodificador", "Idioma", "Diferencia chrF++ [IC95]"],
        con,
        [1.4, 2.2, 1.1, 0.7, 2.0],
        f"Diferencias pareadas de Nemotron en FLORES+ con los dos cortes (las filas de FLORES+ de T6; bootstrap pareado sobre ítems, 10.000 remuestreos) {X}.",
        [f"{DATA}/flores_contrasts.csv"],
        "Con el corte oficial reproducen T6 (redondeo aparte). Con la traducción extraída se ve cuánto de cada contraste venía de la etiqueta.",
        align_right=(4,),
        font=7.6,
    )
    first = [
        [r["cell"], r["lang"], r["count"], escape(r["first_line"][:72])]
        for r in D.first
        if r["cell"] in ("nemo-ar", "nemo-l2r", "nemo-k4") and r["lang"] == "es"
    ]
    TAB(
        ["Celda", "Idioma", "Salidas", "Primera línea (etiqueta)"],
        first,
        [1.2, 0.7, 0.8, 5.5],
        f"Las etiquetas más frecuentes en español (AR, L2R y k = 4 de Nemotron) {M}.",
        [f"{DATA}/flores_firstlines.csv"],
        align_right=(2,),
        font=7.6,
    )


def s8(D):
    sec("Costo en tokens por idioma (T5)", "9")
    FIG(
        f"{FIGS}/fig-costo-tokens.png",
        "T5: tokens del enunciado de MGSM en cada idioma relativo al inglés, por tokenizer, con IC95 (250 enunciados paralelos por idioma).",
        f"Es una medición de tokenizer, no de generación. Los niveles son los del diseño (§5). Respecto del inglés, el tokenizer de Nemotron gasta bastante menos que el de Qwen2.5 en bn y te, un poco menos en es, de, fr, ru, th y sw, y más en ja y zh {M}.",
        sources=[f"{W}/tables/token_cost/token_cost.csv"],
        max_h=7.5 * cm,
    )


def s9(D):
    sec("Qué falta decidir y hacer", "10")
    B(
        [
            (
                "<b><i>HUMAN_APPROVED</i></b> del checkpoint 1: escrito por Ciro."
                if (ROOT / W / "HUMAN_APPROVED").exists()
                else "<b>Escribir <i>results/nemotron/checkpoint-1/HUMAN_APPROVED</i></b> (Ciro). <i>run.sh</i> lo acepta solo si es más nuevo que el <i>LAUNCH END</i> de las 23:21:02Z y que todos los jobs del checkpoint."
            ),
            "<b>Escribir <i>L2R_DECISION.md</i></b> con las dos diferencias de la sección 5, sus intervalos y una sola línea <i>l2r: run</i> o <i>l2r: skip</i>.",
            "<b>FLORES+:</b> decidir si el extractor de la sección 8 pasa a ser el puntaje de FLORES+ del proyecto (cambia OD-74 y habría que llevarlo a <i>scoring/flores.py</i> con tests, y re-puntuar los checkpoints anteriores), o si se cambia el prompt para que no termine con la etiqueta del idioma de destino. No bloquea el experimento B, que es solo MGSM.",
            "<b>Validar el extractor <i>final_answer</i></b> contra etiquetas humanas antes de que MGSM vaya al paper (diseño §6, E1).",
            "<b>Lanzar el experimento B</b> (checkpoint 2): prender la VM, llevar los dos archivos humanos al checkout de la VM y correr <i>run.sh</i> con <i>WORKER_EXPERIMENT=nemotron</i>.",
        ]
    )


def s10(D):
    sec("Limitaciones y cómo regenerar", "11", newpage=False)
    B(
        [
            "Nada de este documento tiene revisión humana: ni los números del worker, ni la re-puntuación de las referencias, ni la heurística del preámbulo, ni el texto.",
            "Una semilla, decodificación greedy, una VM: los intervalos cubren el muestreo de ítems, no la variación entre corridas ni entre VMs. Las referencias corrieron en otras sesiones y con B = 16: Qwen (cp3) y Fast-dLLM v2 L2R y PARD (cp4) en esta misma VM, y Fast-dLLM v2 k = 2 y k = 4 (cp1) en otra.",
            "MGSM tiene 200 ítems por idioma; el inglés está cerca del techo (90 pp).",
            "FLORES+ re-puntuado: el extractor es una regla validada sobre una muestra de 115 salidas etiquetada por un agente, no por una persona; no está preregistrado. Que otro prompt evite la etiqueta no se probó "
            + H
            + ".",
        ]
    )
    P(
        "<b>Regenerar</b>, desde la raíz del repo: ver <i>reports/experiment_2_nemotron/checkpoint_1/README.md</i>."
    )


def main() -> None:
    D = Data()
    cover(D)
    for s in (s1, s2, s_both, s3, s4, s5, s6, s7, s8, s9, s10):
        s(D)
    while _pending:
        ST.append(_pending.pop(0))
    doc = Doc(
        PDF,
        title="Experimento 2 (Nemotron), checkpoint 1",
        author="dllm-planners (Claude Code, para Ciro)",
    )
    doc.multiBuild(ST)
    print(f"wrote {PDF.relative_to(ROOT)} ({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
