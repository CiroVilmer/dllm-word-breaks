# ruff: noqa: E501
"""Builds the Spanish PDF of the Nemotron experiment, checkpoint 2 (experiment B: the MGSM curve over
11 languages, AR and PARD t=0.9 on Nemotron-Labs-Diffusion-3B; L2R skipped by L2R_DECISION.md).
Run from the repository root after the steps of README.md:

    uv run --no-project --with reportlab --with pillow python reports/experiment_2_nemotron/checkpoint_2/build_pdf.py

Every number is read at build time from a CSV:
- the worker's report of record, results/nemotron/checkpoint-2/tables/report-20261129T053620Z/;
- the same tool re-run with figures and the experiment 1 references, reports/experiment_2_nemotron/checkpoint_2/
  report-refs/ (its Nemotron MGSM rows must equal the record's: checked here);
- reports/experiment_2_nemotron/checkpoint_2/data/ (discordant items, output lengths: extras.py).
The few numbers cited from COST.md, the worker session or the VM say so in the text.
Layout from reports/experiment_1/pdfkit.py.
Research note: vault/10-research/investigations/2026-11-29-nemotron-checkpoint2-report.md.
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
    "Experimento 2 (Nemotron) · checkpoint 2: curva de MGSM por idioma · sin revisión humana"
)

from pdfkit import TEXT_W, Doc, box, btable, bullets, figure, heading, para  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import KeepTogether, PageBreak, Spacer  # noqa: E402

PDF = HERE / "nemotron-checkpoint-2.pdf"
W = "results/nemotron/checkpoint-2"
REC = f"{W}/tables/report-20261129T053620Z"
REF = "reports/experiment_2_nemotron/checkpoint_2/report-refs"
DATA = "reports/experiment_2_nemotron/checkpoint_2/data"
FIGS = "reports/experiment_2_nemotron/checkpoint_2/figures"
M = "<i>[medido]</i>"
H = "<i>[hipótesis]</i>"
NEMO = "Nemotron-3B"
LANGS = ["en", "de", "es", "fr", "ja", "zh", "ru", "th", "bn", "sw", "te"]
TIER = {
    "en": "ref.",
    "de": "2",
    "es": "2",
    "fr": "2",
    "ja": "2",
    "zh": "2",
    "ru": "1",
    "th": "1",
    "bn": "0",
    "sw": "0",
    "te": "0",
}
NAME = {
    "en": "inglés",
    "de": "alemán",
    "es": "español",
    "fr": "francés",
    "ja": "japonés",
    "zh": "chino",
    "ru": "ruso",
    "th": "tailandés",
    "bn": "bengalí",
    "sw": "suajili",
    "te": "telugu",
}
GROUPS = [1, 6, 8]  # rules above the first tier-2, tier-1 and tier-0 rows

# ---------------------------------------------------------------- story helpers
ST: list = []
_pending: list = []


def mono(s, size=8.0):
    return f"<font name='Mono' size='{size}'>{escape(str(s))}</font>"


def src_line(sources):
    files = ", ".join(mono(s, 6.9) for s in sources)
    return f"<font color='#555555' size='7.4'>Fuente: {files}</font>"


def g(text):
    """The Palatino face has no arrow glyph: set "→" in the registered Consolas face."""
    return str(text).replace("→", "<font name='Mono'>→</font>")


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


def ci(r, d=1) -> str:
    if r is None or math.isnan(fl(r["value"])):
        return "–"
    return f"{num(r['value'], d)} [{num(r['ci_lo'], d)}; {num(r['ci_hi'], d)}]"


class Data:
    def __init__(self):
        self.t1 = rows(f"{REF}/T1_scores.csv")
        self.t2 = rows(f"{REF}/T2_speed.csv")
        self.t3 = rows(f"{REF}/T3_word_breaks.csv")
        self.t4 = rows(f"{REF}/T4_length_cuts.csv")
        self.t5 = rows(f"{REF}/T5_token_cost.csv")
        self.t6 = rows(f"{REF}/T6_paired_differences.csv")
        self.rec_t1 = rows(f"{REC}/T1_scores.csv")
        self.disc = {r["lang"]: r for r in rows(f"{DATA}/mgsm_discordant.csv")}
        self.len = {(r["lang"], r["decoder"]): r for r in rows(f"{DATA}/lengths.csv")}
        self._check_record()

    def _check_record(self):
        """The Nemotron rows of the re-run with references must equal the worker's record."""
        rec = {(r["benchmark"], r["model"], r["decoder"], r["lang"]): r for r in self.rec_t1}
        n = 0
        for r in self.t1:
            if r["model"] != NEMO:
                continue
            o = rec[(r["benchmark"], r["model"], r["decoder"], r["lang"])]
            for f in ("value", "ci_lo", "ci_hi"):
                if abs(fl(r[f]) - fl(o[f])) > 1e-9:
                    raise SystemExit(
                        f"T1 Nemotron row differs from the record: {r['benchmark']} {r['decoder']} {r['lang']} {f}"
                    )
            n += 1
        self.n_checked = n

    def get(self, table, model, dec, lang, metric=None, bench="mgsm"):
        for r in table:
            if (r["benchmark"], r["model"], r["decoder"], r["lang"]) == (
                bench,
                model,
                dec,
                lang,
            ) and (metric is None or r.get("metric") == metric):
                return r
        return None

    def diff(self, lang):
        for r in self.t6:
            if r["comparison"].startswith("AR -> diffusion") and (
                r["benchmark"],
                r["decoder"],
                r["lang"],
            ) == ("mgsm", "PARD t=0.9", lang):
                return r
        return None

    def cost(self, tok, lang):
        for r in self.t5:
            if r["tokenizer"] == tok and r["lang"] == lang:
                return r
        return None


def score(D, dec, lang):
    return D.get(D.t1, NEMO, dec, lang)


def v(D, dec, lang):
    return num(score(D, dec, lang)["value"])


# ---------------------------------------------------------------- sections
def cover(D):
    ST.append(Spacer(1, 26))
    ST.append(para("Experimento 2 (Nemotron), checkpoint 2: curva de MGSM por idioma", "title"))
    ST.append(
        para(
            "Nemotron-Labs-Diffusion-3B · modo AR y PARD τ = 0,9 · MGSM en 11 idiomas · corrida del worker del 2026-11-29 en la L4 <i>fs-l4</i>",
            "subtitle",
        )
    )
    ST.append(Spacer(1, 8))
    BOX(
        "Cómo leer este documento",
        [
            f"Etiquetas: {M} lo midió el proyecto; {H} es una interpretación sin verificar.",
            "<b>Nadie lo revisó todavía.</b> Los números son los del worker autónomo (reporte de registro) y los del mismo script corrido con figuras y con las referencias del experimento 1. El texto lo redactó Claude Code. El extractor de MGSM (<i>final_answer</i>) no está validado contra etiquetas humanas en ningún idioma, y la métrica de palabras rotas tampoco.",
            "<b>Qué se compara.</b> Los mismos 200 problemas de MGSM en cada idioma, con el prompt CoT nativo. <b>AR</b> es el modo autoregresivo de los pesos de Nemotron (un token por forward); <b>PARD</b> revela en cada paso el prefijo contiguo que supera τ = 0,9. Español e inglés vienen del checkpoint 1 (mismos pesos, misma configuración). L2R no corrió en los idiomas nuevos: <i>L2R_DECISION.md</i> dice <i>l2r: skip</i> (decisión de Ciro).",
            "<b>Niveles de datos</b> (diseño §5; fuentes de NVIDIA posteriores a Ministral 3): nivel 2: de, es, fr, ja, zh; nivel 1: ru, th; nivel 0: bn, sw, te; el inglés es la referencia. Son niveles, no cantidades de tokens, y la curva es observacional: este documento no explica un puntaje por los datos de entrenamiento.",
            "Las predicciones P4 y P5 las leen los humanos con estos números. Ninguna lectura de acá es una decisión.",
        ],
    )


def s1(D):
    sec("Resumen", "1", newpage=False)
    t2 = [lg for lg in LANGS if TIER[lg] == "2"]
    t1 = [lg for lg in LANGS if TIER[lg] == "1"]

    def rng(dec, langs):
        vals = [fl(score(D, dec, lg)["value"]) for lg in langs]
        return f"{num(min(vals))}-{num(max(vals))}"

    ja = D.diff("ja")
    dd = [fl(D.diff(lg)["value"]) for lg in LANGS]
    excl = [lg for lg in LANGS if fl(D.diff(lg)["ci_lo"]) > 0 or fl(D.diff(lg)["ci_hi"]) < 0]
    tpf = {
        lg: fl(D.get(D.t2, NEMO, "PARD t=0.9", lg, "tokens_per_forward")["value"]) for lg in LANGS
    }
    mid = [tpf[lg] for lg in LANGS if lg not in ("bn", "te")]
    te_ar, te_pd = D.len[("te", "AR")], D.len[("te", "PARD t=0.9")]
    sw_ar, sw_pd = D.len[("sw", "AR")], D.len[("sw", "PARD t=0.9")]
    meds = [
        int(D.len[(lg, dec)]["n_content_median"])
        for lg in LANGS
        if lg not in ("te", "sw")
        for dec in ("AR", "PARD t=0.9")
    ]
    lo_med, hi_med = min(meds), max(meds)
    B(
        [
            f"<b>Corrió completo.</b> Las dos celdas de <i>nemo-b-mgsm11</i> (AR y PARD, 9 idiomas × 200 problemas) terminaron con todas sus muestras, en batches de 32 con padding, sobre el commit 9f8992b. L2R no corrió, por decisión (<i>l2r: skip</i>). Costo: 2,79 L4-horas contadas por el worker sobre un tope de 8,5 y 6,57 USD de API {M}.",
            f"<b>La curva (MGSM, exact match con la respuesta final).</b> Nivel 2: AR {rng('AR', t2)} y PARD {rng('PARD t=0.9', t2)} pp; nivel 1: AR {rng('AR', t1)} y PARD {rng('PARD t=0.9', t1)}; nivel 0: bengalí {v(D, 'AR', 'bn')} / {v(D, 'PARD t=0.9', 'bn')}, suajili {v(D, 'AR', 'sw')} / {v(D, 'PARD t=0.9', 'sw')} y telugu {v(D, 'AR', 'te')} / {v(D, 'PARD t=0.9', 'te')} (AR / PARD); inglés {v(D, 'AR', 'en')} / {v(D, 'PARD t=0.9', 'en')} {M}.",
            f"<b>PARD contra AR, mismos pesos:</b> las diferencias pareadas van de {num(min(dd))} a +{num(max(dd))} pp. El único intervalo que excluye 0 es el de {', '.join(NAME[lg] for lg in excl) or 'ninguno'}: {ci(ja)} pp ({D.disc['ja']['only_pard']} ítems que solo acierta PARD contra {D.disc['ja']['only_ar']} que solo acierta AR) {M}. Con 11 idiomas comparados, uno fuera del 0 puede ser azar {H}.",
            f"<b>Velocidad de PARD:</b> {num(min(mid), 2)}-{num(max(mid), 2)} tokens por forward en 9 idiomas; baja a {num(tpf['bn'], 2)} en bengalí y {num(tpf['te'], 2)} en telugu {M}.",
            f"<b>Telugu: las salidas se cortan solas.</b> La mediana es de {te_ar['n_content_median']} tokens de contenido en AR y {te_pd['n_content_median']} en PARD (en los demás idiomas salvo suajili, entre {lo_med} y {hi_med}); el {num(te_ar['pct_under_30_tokens'], 0)} % y el {num(te_pd['pct_under_30_tokens'], 0)} % tienen menos de 30 tokens, y el {num(te_ar['pct_no_answer'], 0)} % y el {num(te_pd['pct_no_answer'], 0)} % no traen respuesta {M}. El puntaje de telugu mide sobre todo eso; la causa no se investigó (sección 7).",
            f"<b>Suajili: llega al tope.</b> El {num(sw_ar['pct_at_cap'], 0)} % (AR) y el {num(sw_pd['pct_at_cap'], 0)} % (PARD) de las salidas se cortan a 512 tokens, con mucha repetición {M}.",
            "<b>Pendiente (humanos):</b> leer P4 y P5 con estos números; investigar telugu; validar el extractor de MGSM en los idiomas nuevos antes de llevar la curva al paper (sección 8).",
        ]
    )


def s2(D):
    sec("Qué se corrió y cuánto costó", "2")
    TAB(
        ["Dato", "Valor"],
        [
            [
                "Modelo",
                "nvidia/Nemotron-Labs-Diffusion-3B @ 0d51902d (claves de difusión y de modo AR)",
            ],
            [
                "Celdas",
                "AR y PARD τ = 0,9 × MGSM nativo CoT en bn, de, fr, ja, ru, sw, te, th, zh (1.800 muestras por celda); es y en, del checkpoint 1",
            ],
            [
                "L2R",
                "no corrió: <i>L2R_DECISION.md</i> dice <i>l2r: skip</i> (decisión de Ciro, 2026-11-28)",
            ],
            ["Batch", "padded, B = 32; filas terminadas <i>keep</i>"],
            ["Código", "main 9f8992b, <i>dirty: false</i> en los manifests de las dos celdas"],
            ["Lanzamiento", "2026-11-29 02:53:33Z; <i>LAUNCH END exit=0</i> a las 05:41:36Z"],
            ["L4-horas contadas por el worker", "2,79 (tope 8,5)"],
            [
                "Tiempo de GPU de las celdas",
                "AR 3.516 s (1,95 s por muestra); PARD 5.561 s (3,09 s por muestra)",
            ],
            [
                "VM prendida",
                "02:49:21Z → 05:46:51Z = 2,96 h (incluye la preparación y la descarga)",
            ],
            ["Costo de API del worker", "6,57 USD (tope 80)"],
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
        "<i>launch-env.txt</i> registra <i>dirty: true</i> porque el lanzador cuenta los archivos sin trackear (los resultados del checkpoint 1 en la VM); los manifests de las celdas no los cuentan y registran <i>dirty: false</i> (0 cambios trackeados, verificado en la VM).",
    )


def s3(D):
    sec("La curva por idioma", "3")
    FIG(
        f"{REF}/B1_mgsm_by_tier.png",
        "B1: MGSM por idioma, ordenado por nivel de datos, Nemotron AR y PARD con IC95. En español e inglés, las referencias del experimento 1: Fast-dLLM v2 7B PARD (rombo) y Qwen2.5-7B AR (triángulo), re-puntuadas con el mismo extractor.",
        "Exact match con el extractor de respuesta final (sin validar). Las referencias son otros modelos (tamaño, tokenizer, entrenamiento): marcas al lado, no contrastes pareados.",
        sources=[f"{REF}/B1_mgsm_by_tier.png", f"{REF}/B1_mgsm_by_tier.csv"],
        max_h=8.5 * cm,
    )
    body = []
    for lg in LANGS:
        d = D.disc[lg]
        body.append(
            [
                f"{lg} ({NAME[lg]})",
                TIER[lg],
                ci(score(D, "AR", lg)),
                ci(score(D, "PARD t=0.9", lg)),
                ci(D.diff(lg)),
                f"{d['only_pard']} / {d['only_ar']}",
            ]
        )
    TAB(
        ["Idioma", "Nivel", "AR, pp", "PARD τ = 0,9, pp", "PARD − AR, pp", "Solo PARD / solo AR"],
        body,
        [1.6, 0.6, 1.7, 1.7, 1.7, 1.2],
        f"MGSM por idioma: puntaje de AR y de PARD y su diferencia pareada, IC95 entre corchetes, n = 200 por idioma {M}.",
        [
            f"{REC}/T1_scores.csv",
            f"{REF}/T1_scores.csv",
            f"{REF}/T6_paired_differences.csv",
            f"{DATA}/mgsm_discordant.csv",
        ],
        "Puntajes de T1 y diferencias de T6 (bootstrap pareado sobre ítems, 10.000 remuestreos), copiados. La última columna cuenta los ítems que acierta solo PARD y solo AR; la diferencia es (solo PARD − solo AR) / 200. es y en, del checkpoint 1.",
        group_rows=GROUPS,
        align_right=(2, 3, 4, 5),
        font=7.8,
    )
    refs = [
        [
            "Fast-dLLM v2 7B, L2R",
            ci(D.get(D.t1, "Fast-dLLM v2", "L2R", "es")),
            ci(D.get(D.t1, "Fast-dLLM v2", "L2R", "en")),
        ],
        [
            "Fast-dLLM v2 7B, PARD τ = 0,9",
            ci(D.get(D.t1, "Fast-dLLM v2", "PARD t=0.9", "es")),
            ci(D.get(D.t1, "Fast-dLLM v2", "PARD t=0.9", "en")),
        ],
        [
            "Qwen2.5-7B, AR",
            ci(D.get(D.t1, "Qwen", "AR", "es")),
            ci(D.get(D.t1, "Qwen", "AR", "en")),
        ],
        ["Nemotron 3B, AR", ci(score(D, "AR", "es")), ci(score(D, "AR", "en"))],
        [
            "Nemotron 3B, PARD τ = 0,9",
            ci(score(D, "PARD t=0.9", "es")),
            ci(score(D, "PARD t=0.9", "en")),
        ],
    ]
    TAB(
        ["Modelo y decodificador", "Español, pp", "Inglés, pp"],
        refs,
        [3.0, 2.2, 2.2],
        f"Referencias del experimento 1 en MGSM español e inglés, con el mismo extractor, junto a Nemotron {M}.",
        [f"{REF}/T1_scores.csv"],
        group_rows=(3,),
        align_right=(1, 2),
        font=7.8,
    )


def s4(D):
    sec("Velocidad por idioma", "4")
    FIG(
        f"{REF}/B3_tpf_vs_token_cost.png",
        "B3: tokens por forward de PARD contra el costo en tokens de cada idioma (tokens del enunciado de MGSM sobre los del inglés, con el tokenizer de cada modelo), un punto por idioma.",
        "Fast-dLLM v2 solo tiene español e inglés. El costo en tokens es una medición de tokenizer sobre los 250 enunciados paralelos de MGSM.",
        sources=[f"{REF}/B3_tpf_vs_token_cost.png", f"{REF}/B3_tpf_vs_token_cost.csv"],
        max_h=8 * cm,
    )
    body = []
    for lg in LANGS:
        cn, cq = D.cost("nemotron", lg), D.cost("qwen2.5", lg)
        tpf = D.get(D.t2, NEMO, "PARD t=0.9", lg, "tokens_per_forward")
        fpw_a = D.get(D.t2, NEMO, "AR", lg, "forwards_per_word")
        fpw_p = D.get(D.t2, NEMO, "PARD t=0.9", lg, "forwards_per_word")
        nfe_a = D.get(D.t2, NEMO, "AR", lg, "nfe_total")
        nfe_p = D.get(D.t2, NEMO, "PARD t=0.9", lg, "nfe_total")
        body.append(
            [
                lg,
                num(cn["ratio"], 2),
                num(cq["ratio"], 2),
                ci(tpf, 2),
                num(nfe_a["value"], 0),
                num(nfe_p["value"], 0),
                num(fpw_a["value"], 2) if fpw_a and not math.isnan(fl(fpw_a["value"])) else "–",
                num(fpw_p["value"], 2) if fpw_p and not math.isnan(fl(fpw_p["value"])) else "–",
            ]
        )
    TAB(
        [
            "Idioma",
            "Costo tokens Nemotron",
            "Costo tokens Qwen2.5",
            "PARD tokens/fwd [IC95]",
            "NFE AR",
            "NFE PARD",
            "fwd/palabra AR",
            "fwd/palabra PARD",
        ],
        body,
        [0.7, 1.0, 1.0, 1.7, 0.8, 0.8, 0.9, 0.9],
        f"Velocidad por idioma (T2) y costo en tokens (T5), n = 200 por idioma {M}.",
        [f"{REF}/T2_speed.csv", f"{REF}/T5_token_cost.csv"],
        "tokens/fwd: tokens de contenido sobre los forwards hasta el último (AR da 1,00 en todos los idiomas). NFE: forwards totales por fila, prefill incluido. fwd/palabra: forwards de decode y commit sobre las palabras de la salida (\\p{L}+; en bn y te, la palabra de broken_words@2); no existe en ja, th y zh (sin espacios entre palabras). En telugu el NFE es bajo porque las salidas son cortas (sección 6).",
        group_rows=GROUPS,
        align_right=tuple(range(1, 8)),
        font=7.4,
    )


def s5(D):
    sec("Palabras rotas por idioma", "5")
    FIG(
        f"{REF}/B2_pard_word_breaks.png",
        "B2: palabras rotas de PARD cada 100 palabras (broken_words@2, non_word + splice, τ 1,5) por idioma, con Fast-dLLM v2 PARD en español e inglés como referencia.",
        "Métrica sin validar en todos los idiomas. Léxico más débil en bn (solo wordfreq) y en sw y te (solo Hunspell). Sin valor en ja, th y zh (sin espacios entre palabras).",
        sources=[f"{REF}/B2_pard_word_breaks.png", f"{REF}/B2_pard_word_breaks.csv"],
        max_h=7.5 * cm,
    )
    body = []
    for lg in LANGS:
        a = D.get(D.t3, NEMO, "AR", lg)
        p = D.get(D.t3, NEMO, "PARD t=0.9", lg)
        lex = (a or p or {}).get("lexicon", "") or "–"
        body.append(
            [
                lg,
                lex.replace("full", "completo")
                .replace("wordfreq only", "solo wordfreq")
                .replace("Hunspell only", "solo Hunspell"),
                ci(a, 2),
                ci(p, 2),
            ]
        )
    TAB(
        ["Idioma", "Léxico", "AR [IC95]", "PARD τ = 0,9 [IC95]"],
        body,
        [0.8, 1.6, 2.4, 2.4],
        f"T3, MGSM: palabras rotas cada 100 palabras puntuadas (non_word + splice, τ 1,5) {M}; métrica sin validar.",
        [f"{REF}/T3_word_breaks.csv"],
        f"En telugu el valor (44-47) se calcula sobre pocas palabras (las salidas son cortas) y con un léxico de solo Hunspell; puede ser un artefacto del léxico {H}.",
        group_rows=GROUPS,
        align_right=(2, 3),
        font=7.8,
    )


def s6(D):
    sec("Largo de las salidas y cortes por el tope", "6")
    FIG(
        f"{FIGS}/fig-largos.png",
        "Largo de las salidas en tokens de contenido (mediana y cuartiles), AR y PARD, por idioma, con el tope de 512 tokens.",
        "Tokens de contenido: los anteriores al primer token de parada. Arriba del tope, el % de salidas cortadas cuando pasa del 15 %.",
        sources=[f"{DATA}/lengths.csv"],
        max_h=7.5 * cm,
    )
    body = []
    for lg in LANGS:
        row = [lg]
        for dec in ("AR", "PARD t=0.9"):
            r = D.len[(lg, dec)]
            row += [
                r["n_content_median"],
                num(r["pct_at_cap"]),
                num(r["pct_under_30_tokens"]),
                num(r["pct_no_answer"]),
            ]
        body.append(row)
    TAB(
        [
            "Idioma",
            "AR mediana",
            "AR % tope",
            "AR % <30",
            "AR % sin resp.",
            "PARD mediana",
            "PARD % tope",
            "PARD % <30",
            "PARD % sin resp.",
        ],
        body,
        [0.7, 0.9, 0.8, 0.8, 0.9, 0.9, 0.8, 0.8, 0.9],
        f"Largo de las salidas, cortes por el tope y salidas sin respuesta extraída, n = 200 por idioma y decodificador {M}.",
        [f"{DATA}/lengths.csv", f"{REF}/T4_length_cuts.csv"],
        "Mediana de tokens de contenido; % tope: salidas que terminaron por el tope de 512 tokens (coincide con T4); % &lt;30: con menos de 30 tokens de contenido; % sin resp.: el extractor no encontró respuesta final.",
        group_rows=GROUPS,
        align_right=tuple(range(1, 9)),
        font=7.4,
    )


def s7(D):
    sec("Observaciones: telugu y suajili", "7", newpage=False)
    te_ar, te_pd = D.len[("te", "AR")], D.len[("te", "PARD t=0.9")]
    B(
        [
            f"<b>Telugu.</b> Nemotron termina casi todas sus respuestas en telugu después de unas pocas palabras: mediana de {te_ar['n_content_median']} tokens de contenido (AR) y {te_pd['n_content_median']} (PARD), y más de la mitad sin respuesta extraíble {M}. El worker leyó 3 salidas: las tres paran con <i>&lt;|im_end|&gt;</i> a mitad de frase (por ejemplo, una o dos palabras en telugu y el token de parada); el enunciado guardado se ve normal {M}. No se midió por qué. Pueden ser el modelo, el prompt nativo o cómo se arma el prompt {H}. Hasta saberlo, el 2,5-3 % de telugu no mide razonamiento matemático, y sus palabras rotas y su velocidad se calculan sobre salidas truncas.",
            f"<b>Suajili.</b> La mitad o más de las salidas llega al tope de 512 tokens ({num(D.len[('sw', 'AR')]['pct_at_cap'], 1)} % AR, {num(D.len[('sw', 'PARD t=0.9')]['pct_at_cap'], 1)} % PARD), con muchas palabras repetidas (15,7 y 8,9 duplicados cada 100 palabras, según el worker) {M}. El smoke ya lo había medido (66 % de AR en el tope, 50 ítems). Un tope más alto podría cambiar el puntaje de suajili {H}.",
            f"<b>Bengalí.</b> Más largo que los idiomas de nivel 2 (mediana {D.len[('bn', 'AR')]['n_content_median']} y {D.len[('bn', 'PARD t=0.9')]['n_content_median']} tokens), con {num(D.len[('bn', 'AR')]['pct_at_cap'], 0)}-{num(D.len[('bn', 'PARD t=0.9')]['pct_at_cap'], 0)} % en el tope {M}.",
        ]
    )


def s8(D):
    sec("Qué falta decidir y hacer", "8")
    B(
        [
            "<b>Leer P4 y P5</b> (preregistro §6) con el cuadro de la sección 3 y la figura B3. Los números están; la lectura es de los humanos.",
            "<b>Telugu:</b> decidir si se investiga la causa (leer más salidas, revisar cómo se arma el prompt) antes de usar ese punto de la curva, o si se deja fuera con su motivo.",
            "<b>Validar el extractor <i>final_answer</i></b> en los idiomas nuevos, también con las escrituras no latinas (bn, ja, ru, te, th, zh), antes de que la curva vaya al paper.",
            "<b>FLORES+</b> (del checkpoint 1): decidir si el extractor de la traducción pasa a ser el puntaje del proyecto o si se cambia el prompt.",
            "<b>Revisión humana</b> de este documento y del de checkpoint 1, y aprobación del checkpoint 2 si corresponde (el experimento no tiene checkpoint 3).",
        ]
    )


def s9(D):
    sec("Limitaciones y cómo regenerar", "9", newpage=False)
    B(
        [
            "Nada de este documento tiene revisión humana: ni los números del worker, ni las tablas derivadas, ni el texto.",
            "Una semilla, decodificación greedy, una VM: los intervalos cubren el muestreo de ítems, no la variación entre corridas. 200 problemas por idioma.",
            "Los niveles de datos son niveles, no cantidades de tokens; la curva es observacional.",
            f"Verificación: las {D.n_checked} filas de Nemotron de T1 en este reporte coinciden con el reporte de registro del worker (el script lo controla al armar el PDF).",
        ]
    )
    P(
        "<b>Regenerar</b>, desde la raíz del repo: ver <i>reports/experiment_2_nemotron/checkpoint_2/README.md</i>."
    )


def main() -> None:
    D = Data()
    cover(D)
    for s in (s1, s2, s3, s4, s5, s6, s7, s8, s9):
        s(D)
    while _pending:
        ST.append(_pending.pop(0))
    doc = Doc(
        PDF,
        title="Experimento 2 (Nemotron), checkpoint 2",
        author="dllm-planners (Claude Code, para Ciro)",
    )
    doc.multiBuild(ST)
    print(f"wrote {PDF.relative_to(ROOT)} ({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
