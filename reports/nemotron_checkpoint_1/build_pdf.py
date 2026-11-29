# ruff: noqa: E501
"""Builds the Spanish PDF of the Nemotron experiment, checkpoint 1 (experiment A: Spanish and English
control), for the team. Run from the repository root after the steps of README.md:

    uv run --no-project --with reportlab --with pillow python reports/nemotron_checkpoint_1/build_pdf.py

Every number is read at build time from a CSV:
- the worker's report of record, results/nemotron/checkpoint-1/tables/report-20261128T231418Z/ (T1-T6);
- the same tool re-run with the experiment 1 references, reports/nemotron_checkpoint_1/report-refs/
  (its Nemotron rows must equal the record's: checked here);
- reports/nemotron_checkpoint_1/data/ (FLORES+ preamble, exploratory; MGSM discordant items).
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
ROOT = HERE.parents[1]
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
REF = "reports/nemotron_checkpoint_1/report-refs"
DATA = "reports/nemotron_checkpoint_1/data"
FIGS = "reports/nemotron_checkpoint_1/figures"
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
        self.pre = {(r["cell"], r["lang"]): r for r in rows(f"{DATA}/flores_preamble.csv")}
        self.pre_order = list(dict.fromkeys(r["cell"] for r in rows(f"{DATA}/flores_preamble.csv")))
        self.fcon = rows(f"{DATA}/flores_contrasts.csv")
        self.first = rows(f"{DATA}/flores_preamble_firstlines.csv")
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
    pes, pen = D.pre[("nemo-l2r", "es")], D.pre[("nemo-l2r", "en")]
    B(
        [
            f"<b>Corrió completo.</b> Las 10 celdas (5 decodificadores × MGSM 200 pares y FLORES+ 962 pares, español e inglés) terminaron con todas sus muestras, en batches de 32 con padding, sobre el commit 9f8992b. Pasaron los tests de GPU (4/4) y el chequeo de L2R en las dos celdas L2R {M}. Costo: 3,42 L4-horas contadas por el worker sobre un tope de 5,5 y 13,13 USD de API {M}.",
            f"<b>MGSM, con los mismos pesos, AR, L2R y PARD quedan a 1 pp o menos entre sí:</b> en español {num(s('mgsm', 'AR', 'es')['value'])}, {num(s('mgsm', 'L2R', 'es')['value'])} y {num(s('mgsm', 'PARD t=0.9', 'es')['value'])}; en inglés {num(s('mgsm', 'AR', 'en')['value'])}, {num(s('mgsm', 'L2R', 'en')['value'])} y {num(s('mgsm', 'PARD t=0.9', 'en')['value'])} {M}. El paralelismo fijo cuesta: k = 4 da {num(s('mgsm', 'k=4', 'es')['value'])} en español y {num(s('mgsm', 'k=4', 'en')['value'])} en inglés {M}.",
            f"<b>Frente a las referencias del experimento 1</b> (re-puntuadas con el mismo extractor): en MGSM español, Fast-dLLM v2 L2R da {num(s('mgsm', 'L2R', 'es', 'Fast-dLLM v2')['value'])} y Qwen2.5-7B AR {num(s('mgsm', 'AR', 'es', 'Qwen')['value'])}; en inglés, {num(s('mgsm', 'L2R', 'en', 'Fast-dLLM v2')['value'])} y {num(s('mgsm', 'AR', 'en', 'Qwen')['value'])} {M}. Con k = 4, Fast-dLLM v2 cae a {num(s('mgsm', 'k=4', 'es', 'Fast-dLLM v2')['value'])} en español, y rompe {num(D.metric(D.t3, 'mgsm', 'Fast-dLLM v2', 'k=4', 'es')['value'], 2)} palabras cada 100 contra {num(D.metric(D.t3, 'mgsm', NEMO, 'k=4', 'es')['value'], 2)} de Nemotron (métrica sin validar) {M}. Son modelos distintos (tamaño, tokenizer, entrenamiento): se leen lado a lado, no como contraste pareado.",
            f"<b>Gate de L2R (decide Ciro):</b> PARD − L2R en MGSM da {ci(gate_es)} pp en español y {ci(gate_en)} pp en inglés {M}. El extremo superior del español es exactamente 0 (sección 4).",
            f"<b>FLORES+ en español está dominado por un preámbulo.</b> Con el corte oficial (primera línea), en L2R el {num(100 * fl(pes['share_preamble']), 0)} % de las salidas en español puntúa una etiqueta como «**Spanish sentence:**» y no la traducción (en inglés, el {num(100 * fl(pen['share_preamble']), 0)} %) {X}. Por eso el chrF++ oficial en español de L2R y PARD (~13) queda muy por debajo del inglés (~53). Con la línea de la traducción sube a {num(pes['chrf_translation_line'])}, cerca de Fast-dLLM v2 L2R ({num(D.pre[('fd-l2r', 'es')]['chrf_translation_line'])}) y de Qwen ({num(D.pre[('qwen-ar', 'es')]['chrf_translation_line'])}) con la misma regla {X} (sección 7).",
            "<b>Lo que falta para el experimento B:</b> que Ciro revise y escriba <i>HUMAN_APPROVED</i> y <i>L2R_DECISION.md</i> en <i>results/nemotron/checkpoint-1/</i>, y que decida qué hacer con FLORES+ (sección 9).",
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


def s3(D):
    sec("MGSM", "3")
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
    sec("Gate de L2R para el experimento B (decide Ciro)", "4")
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
    sec("Velocidad: tokens por forward y forwards por palabra", "5")
    FIG(
        f"{REF}/A2_score_vs_forwards.png",
        "A2: puntaje contra forwards por token (frontera calidad/costo), por idioma y modelo. Círculo: Nemotron 3B; cuadrado: Fast-dLLM v2 7B; triángulo: Qwen2.5-7B AR. Naranja: español; azul: inglés.",
        "Menos forwards por token es más rápido en pasos de decodificación (no en tiempo de reloj: el costo de un forward depende del modelo y del batch). En FLORES+ español, el puntaje de Nemotron es el del corte oficial (sección 7).",
        sources=[f"{REF}/A2_score_vs_forwards.png", f"{REF}/A2_score_vs_forwards.csv"],
        max_h=9.5 * cm,
    )
    for bench, title in (("mgsm", "MGSM"), ("flores", "FLORES+")):
        body, groups = [], []
        for model, dec in D.cells(D.t2, bench):
            if body and model != NEMO and not groups:
                groups.append(len(body))
            row = [model_label(model), dec]
            for lg, _ in LANGS:
                tpf = D.metric(D.t2, bench, model, dec, lg, "tokens_per_forward")
                fpw = D.metric(D.t2, bench, model, dec, lg, "forwards_per_word")
                row += [num(tpf["value"], 2) if tpf else "–", num(fpw["value"], 2) if fpw else "–"]
            body.append(row)
        TAB(
            [
                "Modelo",
                "Decodificador",
                "tokens/fwd es",
                "fwd/palabra es",
                "tokens/fwd en",
                "fwd/palabra en",
            ],
            body,
            [1.6, 1.3, 1.2, 1.3, 1.2, 1.3],
            f"T2, {title}: tokens por forward y forwards por palabra (media por ítem) {M}.",
            [f"{REF}/T2_speed.csv"],
            "Definiciones de <i>analysis/nemotron.py</i> (<i>t2_speed</i>): tokens/fwd es la media por ítem de tokens de contenido sobre los forwards hasta el último; fwd/palabra cuenta los forwards de decode y commit de toda la fila sobre las palabras \\p{L}+ de la salida (FLORES+: solo la primera línea). No son el mismo conteo. "
            + (
                "En FLORES+ español, fwd/palabra de Nemotron está inflado: la primera línea suele ser la etiqueta del preámbulo (pocas palabras) y la fila sigue generando la traducción y la explicación (sección 7) "
                + H
                + "."
                if bench == "flores"
                else ""
            ),
            group_rows=groups,
            align_right=(2, 3, 4, 5),
            font=8.2,
        )


def s6(D):
    sec("Palabras rotas", "6")
    FIG(
        f"{REF}/A3_word_breaks.png",
        "A3: palabras rotas cada 100 palabras (broken_words@2, non_word + splice, Zipf τ 1,5), en español e inglés, por decodificador, Nemotron contra Fast-dLLM v2.",
        "Métrica sin validar contra etiquetas humanas (tabla 36 del experimento 1 pendiente) en los dos idiomas.",
        sources=[f"{REF}/A3_word_breaks.png", f"{REF}/A3_word_breaks.csv"],
        max_h=9.5 * cm,
    )
    for bench, title in (("mgsm", "MGSM"), ("flores", "FLORES+")):
        body, groups = [], []
        for model, dec in D.cells(D.t3, bench):
            if body and model != NEMO and not groups:
                groups.append(len(body))
            r_es = D.metric(D.t3, bench, model, dec, "es")
            r_en = D.metric(D.t3, bench, model, dec, "en")
            body.append(
                [
                    model_label(model),
                    dec,
                    ci(r_es, 2) if r_es else "–",
                    ci(r_en, 2) if r_en else "–",
                ]
            )
        TAB(
            ["Modelo", "Decodificador", "Español [IC95]", "Inglés [IC95]"],
            body,
            [1.6, 1.3, 2.2, 2.2],
            f"T3, {title}: palabras rotas cada 100 palabras puntuadas (τ 1,5) {M}; estado: sin validar.",
            [f"{REF}/T3_word_breaks.csv"],
            group_rows=groups,
            align_right=(2, 3),
            font=8.2,
        )


def s7(D):
    sec("FLORES+: el preámbulo del español", "7")
    body, groups = score_table(D, "flores", 2)
    TAB(
        ["Modelo", "Decodificador", "en→es, chrF++ [IC95]", "es→en, chrF++ [IC95]"],
        [r[:4] for r in body],
        [1.6, 1.3, 2.3, 2.3],
        f"T1, FLORES+: chrF++ de corpus con el corte oficial (OD-74: primera línea), n = 962 por dirección {M}.",
        [f"{REC}/T1_scores.csv", f"{REF}/T1_scores.csv"],
        "En la tabla, «español» es la dirección en→es (la condición del español) e «inglés» es es→en.",
        group_rows=groups,
        align_right=(2, 3),
        font=8.2,
    )
    FIG(
        f"{FIGS}/fig-cortes.png",
        "T4: salidas cortadas por el tope de tokens, por modelo y decodificador, con IC95.",
        f"En FLORES+ en→es, Nemotron llega al tope de 128 tokens en el 58-84 % de las salidas {M}. En las salidas que leímos, después de la traducción viene una explicación («**Explanation:**», «### Key adjustments:»); que eso explique los cortes es una {H}. El inglés y las referencias se cortan mucho menos.",
        sources=[f"{REF}/T4_length_cuts.csv"],
        max_h=7.5 * cm,
    )
    P(
        f"<b>Qué pasa.</b> Leyendo las salidas, Nemotron suele abrir la traducción al español con una línea de etiqueta («**Spanish sentence:**», «La oración en español sería:») y poner la traducción en la línea siguiente, entre comillas. El corte oficial de FLORES+ puntúa solo la primera línea, así que puntúa la etiqueta {M}. El worker lo señaló en RESULT.md (Failures, punto 1) leyendo 2 salidas; acá se cuantifica en todas, con una heurística adaptada de la del checkpoint 4 {X}."
    )
    P(
        "<b>Regla</b> (<i>flores_preamble.py</i>): hay preámbulo si la primera línea, sin marcas de markdown, termina en «:» y hay una línea no vacía después. La línea de la traducción es entonces la primera línea no vacía que sigue, sin marcas ni comillas. Se aplica igual a Nemotron y a las referencias. Es una heurística revisada a ojo, no validada; los puntajes oficiales siguen siendo los de registro."
    )
    FIG(
        f"{FIGS}/fig-flores-preambulo.png",
        "FLORES+: chrF++ de corpus con el corte oficial y con la línea de la traducción, por celda, con IC95 y el % de salidas con preámbulo.",
        f"Exploratorio, no preregistrado {X}. A la izquierda de la línea punteada, Nemotron; a la derecha, las referencias del experimento 1.",
        sources=[f"{DATA}/flores_preamble.csv"],
        max_h=12 * cm,
    )
    tab = []
    for cell in D.pre_order:
        for lg, _ in LANGS:
            r = D.pre[(cell, lg)]
            tab.append(
                [
                    r["label"],
                    lg,
                    f"{r['n_preamble']} ({num(100 * fl(r['share_preamble']), 0)} %)",
                    r["n_truncated"],
                    ci(r, 2, ("chrf_official", "chrf_official_lo", "chrf_official_hi")),
                    ci(
                        r,
                        2,
                        (
                            "chrf_translation_line",
                            "chrf_translation_line_lo",
                            "chrf_translation_line_hi",
                        ),
                    ),
                ]
            )
    TAB(
        [
            "Celda",
            "Idioma",
            "Con preámbulo",
            "Cortadas",
            "chrF++ oficial",
            "chrF++ línea de la traducción",
        ],
        tab,
        [1.9, 0.7, 1.3, 0.9, 1.9, 2.1],
        f"Preámbulos y re-puntuación de FLORES+ por celda e idioma (n = 962) {X}.",
        [f"{DATA}/flores_preamble.csv"],
        "El chrF++ oficial recalculado acá coincide con <i>chrf_stats</i> de cada items.csv (el script lo verifica). Una salida con preámbulo que llega al tope puede tener la traducción cortada; esas siguen contando con lo que quedó.",
        align_right=(3,),
        font=7.8,
    )
    con = []
    for r in D.fcon:
        con.append(
            [
                r["cut"]
                .replace("translation_line", "línea de la traducción")
                .replace("official", "oficial"),
                r["comparison"].split(",")[0].replace("->", "→"),
                r["decoder"].replace("Nemotron ", ""),
                r["lang"],
                ci(r, 2),
            ]
        )
    TAB(
        ["Corte", "Familia", "Decodificador", "Idioma", "Diferencia chrF++ [IC95]"],
        con,
        [1.6, 2.2, 1.1, 0.7, 2.0],
        f"Diferencias pareadas de Nemotron en FLORES+ con los dos cortes (bootstrap pareado sobre ítems, 10.000 remuestreos) {X}.",
        [f"{DATA}/flores_contrasts.csv"],
        "Con el corte oficial, estas diferencias reproducen las filas de FLORES+ de T6 (redondeo aparte). Con la línea de la traducción se ve cuánto de cada contraste viene del preámbulo.",
        align_right=(4,),
        font=7.8,
    )
    first = [
        [r["cell"], r["lang"], r["count"], escape(r["first_line"][:70])]
        for r in D.first
        if r["cell"] in ("nemo-ar", "nemo-l2r", "nemo-k4") and r["lang"] == "es"
    ]
    TAB(
        ["Celda", "Idioma", "Salidas", "Primera línea (preámbulo)"],
        first,
        [1.2, 0.7, 0.8, 5.5],
        f"Las primeras líneas de preámbulo más frecuentes en español (AR, L2R y k = 4 de Nemotron) {M}.",
        [f"{DATA}/flores_preamble_firstlines.csv"],
        align_right=(2,),
        font=7.8,
    )


def s8(D):
    sec("Costo en tokens por idioma (T5)", "8")
    FIG(
        f"{FIGS}/fig-costo-tokens.png",
        "T5: tokens del enunciado de MGSM en cada idioma relativo al inglés, por tokenizer, con IC95 (250 enunciados paralelos por idioma).",
        f"Es una medición de tokenizer, no de generación. Los niveles son los del diseño (§5). Respecto del inglés, el tokenizer de Nemotron gasta bastante menos que el de Qwen2.5 en bn y te, un poco menos en es, de, fr, ru, th y sw, y más en ja y zh {M}.",
        sources=[f"{W}/tables/token_cost/token_cost.csv"],
        max_h=7.5 * cm,
    )


def s9(D):
    sec("Qué falta decidir y hacer", "9")
    B(
        [
            "<b>Revisar este checkpoint y escribir <i>results/nemotron/checkpoint-1/HUMAN_APPROVED</i></b> (Ciro). <i>run.sh</i> lo acepta solo si es más nuevo que el <i>LAUNCH END</i> de las 23:21:02Z y que todos los jobs del checkpoint.",
            "<b>Escribir <i>L2R_DECISION.md</i></b> con las dos diferencias de la sección 4, sus intervalos y una sola línea <i>l2r: run</i> o <i>l2r: skip</i>.",
            "<b>FLORES+ en español:</b> decidir si se acepta el corte oficial tal como está (el puntaje en→es de Nemotron mide en gran parte la etiqueta), se adopta un corte que salte el preámbulo, o se corre de nuevo con otro prompt o a 256 tokens. No bloquea el experimento B, que es solo MGSM.",
            "<b>Validar el extractor <i>final_answer</i></b> contra etiquetas humanas antes de que MGSM vaya al paper (diseño §6, E1).",
            "<b>Lanzar el experimento B</b> (checkpoint 2): prender la VM, llevar los dos archivos humanos al checkout de la VM y correr <i>run.sh</i> con <i>WORKER_EXPERIMENT=nemotron</i>.",
        ]
    )


def s10(D):
    sec("Limitaciones y cómo regenerar", "10", newpage=False)
    B(
        [
            "Nada de este documento tiene revisión humana: ni los números del worker, ni la re-puntuación de las referencias, ni la heurística del preámbulo, ni el texto.",
            "Una semilla, decodificación greedy, una VM: los intervalos cubren el muestreo de ítems, no la variación entre corridas ni entre VMs. Las referencias corrieron en otras sesiones y con B = 16: Qwen (cp3) y Fast-dLLM v2 L2R y PARD (cp4) en esta misma VM, y Fast-dLLM v2 k = 2 y k = 4 (cp1) en otra.",
            "MGSM tiene 200 ítems por idioma; el inglés está cerca del techo (90 pp).",
            "Que el preámbulo venga del modelo y no del prompt es una hipótesis: no se probó otro prompt "
            + H
            + ".",
        ]
    )
    P(
        "<b>Regenerar</b>, desde la raíz del repo: ver <i>reports/nemotron_checkpoint_1/README.md</i>."
    )


def main() -> None:
    D = Data()
    cover(D)
    for s in (s1, s2, s3, s4, s5, s6, s7, s8, s9, s10):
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
