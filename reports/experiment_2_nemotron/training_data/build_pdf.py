# ruff: noqa: E501
"""Builds the Spanish PDF "Puntaje y datos por idioma": the two clean figures (MGSM vs tokens and vs
English-equivalent words), the per-language table and every note that the figures leave out.
Run from the repository root after cc_v2_language_census.py, fertility.py and mgsm_vs_tokens.py:

    uv run --no-project --with reportlab --with pillow python reports/experiment_2_nemotron/training_data/build_pdf.py

Every number is read from the CSVs in reports/experiment_2_nemotron/training_data/data/ (and the checkpoint 2 lengths for
te and sw). Layout from reports/experiment_1/pdfkit.py. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "reports" / "experiment_1"))

import pdfkit  # noqa: E402

pdfkit.HEADER = "Puntaje en MGSM y datos de entrenamiento por idioma · Nemotron-Labs-Diffusion-3B · sin revisión humana"

from pdfkit import TEXT_W, Doc, box, btable, bullets, figure, heading, para  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import KeepTogether, Spacer  # noqa: E402

PDF = HERE / "puntaje-y-datos-por-idioma.pdf"
DATA = "reports/experiment_2_nemotron/training_data/data"
FIGS = "reports/experiment_2_nemotron/training_data/figures"
M, H = "<i>[medido]</i>", "<i>[hipótesis]</i>"
ST: list = []
_pending: list = []


def g(text):
    return str(text).replace("→", "<font name='Mono'>→</font>")


def src(sources):
    return (
        "<font color='#555555' size='7.4'>Fuente: "
        + ", ".join(f"<font name='Mono' size='6.9'>{s}</font>" for s in sources)
        + "</font>"
    )


def sec(text, num):
    while _pending:
        ST.append(_pending.pop(0))
    _pending.append(heading(text, 1, num))


def _push(flowables):
    if _pending:
        first, *rest = flowables
        ST.append(KeepTogether([*_pending, first]))
        _pending.clear()
        ST.extend(rest)
    else:
        ST.extend(flowables)


def P(text):
    _push([para(g(text), "body")])


def B(items):
    _push(bullets([g(t) for t in items]))


def TAB(header, rows, widths, caption, sources, note="", **kw):
    _push(
        btable(
            [g(h) for h in header],
            [[g(c) for c in r] for r in rows],
            widths,
            f"{g(caption)}<br/>{src(sources)}",
            g(note),
            {},
            **kw,
        )
    )


def FIG(rel, caption, note, sources, max_h):
    _push(
        figure(
            ROOT / rel, f"{g(caption)}<br/>{src(sources)}", g(note), {}, width=TEXT_W, max_h=max_h
        )
    )


def rows(rel):
    with open(ROOT / rel, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def num(x, d=1):
    if x in ("", None):
        return "–"
    v = float(x)
    if math.isnan(v):
        return "–"
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def ci(r, key, d=1):
    if r[key] in ("", None):
        return "–"
    return f"{num(r[key], d)} [{num(r[key + '_lo'], d)}; {num(r[key + '_hi'], d)}]"


def main() -> None:
    data = {r["lang"]: r for r in rows(f"{DATA}/mgsm_vs_tokens.csv")}
    fert = {r["lang"]: r for r in rows(f"{DATA}/fertility.csv")}
    man = json.loads((ROOT / DATA / "manifest.json").read_text(encoding="utf-8"))
    tot = man["totals"]
    present = ["es", "de", "fr", "ja", "zh", "ru", "th"]
    by_tok = sorted(present, key=lambda lg: -float(data[lg]["tdqa_tokens_B"]))
    by_words = sorted(present, key=lambda lg: -float(data[lg]["tdqa_words_B"]))

    ST.append(Spacer(1, 18))
    ST.append(para("Puntaje en MGSM y datos de entrenamiento por idioma", "title"))
    ST.append(
        para(
            "Nemotron-Labs-Diffusion-3B (modo AR y PARD τ = 0,9) contra lo que hay de cada idioma en Nemotron-CC-v2 Translated-Diverse-QA",
            "subtitle",
        )
    )
    ST.append(Spacer(1, 6))
    _push(
        [
            box(
                "Cómo leer este documento",
                [
                    f"{M}: lo midió el proyecto. {H}: interpretación sin verificar. <b>Nadie lo revisó todavía.</b>",
                    "Los gráficos son <b>observacionales</b>: muestran dónde queda cada idioma, no por qué. Entre los idiomas varían a la vez la exposición de la base (Ministral 3), el SFT, la escritura, el costo en tokens, la traducción de MGSM y la validez del extractor.",
                    "Los gráficos solo llevan puntos, intervalos y etiquetas. Las aclaraciones que necesita cada idioma están en la sección 3.",
                ],
            )
        ]
    )

    sec("Qué muestran", "1")
    lo3 = min(float(data[lg]["mgsm_ar"]) for lg in ("bn", "sw", "te"))
    hi3 = max(float(data[lg]["mgsm_ar"]) for lg in ("bn", "sw", "te"))
    lo7 = min(min(float(data[lg]["mgsm_ar"]), float(data[lg]["mgsm_pard"])) for lg in present)
    hi7 = max(max(float(data[lg]["mgsm_ar"]), float(data[lg]["mgsm_pard"])) for lg in present)
    B(
        [
            f"<b>Dos grupos.</b> Los tres idiomas sin documentos en esta publicación (bn, sw, te) quedan entre {num(lo3)} y {num(hi3)} pp en modo AR. Los siete con documentos, entre {num(lo7)} y {num(hi7)} pp {M}.",
            f"<b>Dentro del grupo con datos no se ve una pendiente,</b> ni en tokens ni en palabras. Los siete idiomas están en un rango angosto: {num(data[by_tok[-1]]['tdqa_tokens_B'])}-{num(data[by_tok[0]]['tdqa_tokens_B'])} mil millones de tokens y {num(data[by_words[-1]]['tdqa_words_B'])}-{num(data[by_words[0]]['tdqa_words_B'])} mil millones de palabras {M}.",
            f"<b>Pasar a palabras cambia el orden.</b> En tokens, el que más tiene es {by_tok[0]} ({num(data[by_tok[0]]['tdqa_tokens_B'])}). En palabras, {by_words[0]} ({num(data[by_words[0]]['tdqa_words_B'])}). El tailandés baja al anteúltimo lugar ({num(data['th']['tdqa_words_B'])}), porque su tokenizer gasta {num(fert['th']['tokens_per_english_equiv_word'], 2)} tokens por palabra equivalente, contra {num(fert['es']['tokens_per_english_equiv_word'], 2)} del español {M}.",
            "<b>AR y PARD dan el mismo patrón:</b> el gráfico no dice nada específico de la difusión.",
            f"<b>Qué no establece:</b> ni un umbral de dosis ni un efecto por token. Para eso hace falta variar los datos dentro del mismo modelo (el fine-tuning) {H}.",
        ]
    )

    sec("Gráficos", "2")
    FIG(
        f"{FIGS}/fig-mgsm-vs-tokens.png",
        "MGSM (exact match con la respuesta final, IC 95 %) contra tokens del idioma en Translated-Diverse-QA, con el tokenizer de NLD-3B.",
        "Línea discontinua: inglés, en modo AR (naranja) y PARD (azul). Ver la sección 3 para en, bn, sw y te.",
        [f"{DATA}/mgsm_vs_tokens.csv"],
        8.4 * cm,
    )
    FIG(
        f"{FIGS}/fig-mgsm-vs-words.png",
        "Lo mismo, con palabras equivalentes en inglés en el eje x.",
        f"Palabras = tokens ÷ tokens por palabra equivalente en inglés. El método está en la sección 4 {M}.",
        [f"{DATA}/mgsm_vs_tokens.csv", f"{DATA}/fertility.csv"],
        8.4 * cm,
    )
    order = ["es", "de", "fr", "ja", "zh", "ru", "th", "bn", "sw", "te", "en"]
    body = []
    for lg in order:
        r = data[lg]
        body.append(
            [
                lg,
                ci(r, "mgsm_ar"),
                ci(r, "mgsm_pard"),
                ("0" if lg in ("bn", "sw", "te") else ci(r, "tdqa_tokens_B"))
                if lg != "en"
                else "–",
                num(r["tokens_per_word"], 2),
                ("0" if lg in ("bn", "sw", "te") else ci(r, "tdqa_words_B")) if lg != "en" else "–",
                num(int(r["tdqa_documents"]) / 1e6, 1)
                if r["tdqa_documents"] not in ("", "0")
                else ("0" if lg != "en" else "–"),
                num(r["super_sft_multilingual_samples"], 0)
                if r["super_sft_multilingual_samples"] not in ("", "0", 0)
                else ("0" if lg != "en" else "–"),
            ]
        )
    TAB(
        [
            "Idioma",
            "MGSM AR, pp",
            "MGSM PARD, pp",
            "Tokens (MM)",
            "Tok./pal.",
            "Palabras (MM)",
            "Docs. (M)",
            "SFT Super (ej.)",
        ],
        body,
        [0.6, 1.5, 1.5, 1.6, 0.8, 1.6, 0.8, 1.1],
        f"Los datos de las dos figuras. MM = miles de millones; IC 95 % entre corchetes {M}.",
        [f"{DATA}/mgsm_vs_tokens.csv", f"{DATA}/census_by_language.csv", f"{DATA}/fertility.csv"],
        "SFT Super: ejemplos del idioma en nvidia/Nemotron-SFT-Multilingual-v1, según su card; cuánto de eso usó NLD no se sabe.",
        group_rows=(7, 10),
        align_right=(1, 2, 3, 4, 5, 6, 7),
        font=7.4,
    )

    sec("Aclaraciones por idioma (las que no van en los gráficos)", "3")
    te, sw = data["te"], data["sw"]
    B(
        [
            "<b>Inglés (en):</b> va como línea de referencia y no como punto, porque no está en Translated-Diverse-QA: es el idioma del resto del corpus (los otros cinco subconjuntos de Nemotron-CC-v2).",
            "<b>x = 0 (bn, sw, te):</b> quiere decir que no hay documentos etiquetados con esos códigos en esta publicación. Las otras fuentes declaradas (la card de Ministral 3, el pretraining de Nano 2 y el SFT de Super) tampoco los incluyen en sus listas de idiomas. <b>No quiere decir que el modelo no los haya visto:</b> la base y la web pueden tener algo.",
            f"<b>Telugu (te):</b> el modelo corta sus respuestas solo: el {num(te['ar_pct_no_answer'], 0)} % (AR) y el {num(te['pard_pct_no_answer'], 0)} % (PARD) de las salidas no traen respuesta extraíble {M}. El puntaje mide sobre todo eso, no razonamiento matemático. La causa no se investigó.",
            f"<b>Suajili (sw):</b> el {num(sw['ar_pct_at_cap'], 0)} % (AR) y el {num(sw['pard_pct_at_cap'], 0)} % (PARD) de las salidas llegan al tope de 512 tokens, con mucha repetición {M}. Con más tokens el puntaje podría cambiar {H}.",
            "<b>Chino (zh):</b> en el dataset aparece con dos códigos, <i>cn</i> y <i>zh</i>. Los dos son chino simplificado (se leyeron filas de cada uno) y se suman.",
            "<b>Idioma del SFT de Super</b> (de, es, fr, ja, zh entre los de MGSM): en esos ejemplos solo el enunciado y la respuesta final están en el idioma; el razonamiento queda en inglés.",
            f"<b>Tokenizer:</b> el de NLD-3B es el de Nemotron Nano 2. Solo cambian los nombres de 8 tokens especiales, y dan el mismo conteo en {num(man['tokenizer_check']['docs_with_equal_counts'], 0)} de {num(man['tokenizer_check']['docs'], 0)} documentos {M}.",
        ]
    )

    sec("De dónde salen los números", "4")
    B(
        [
            "<b>Qué mezcla declara NLD:</b> ninguna por idioma. El pretraining continuado usa los datos de Nemotron Nano 2 y el SFT los de Nemotron 3 Super, sin proporciones (paper §5). Las cards del modelo no tienen sección de datos. Por eso el eje x usa el componente multilingüe general que se puede medir: Translated-Diverse-QA.",
            f"<b>Tokens:</b> conteo de Translated-Diverse-QA sin bajar el texto: footers de los 543 parquet, la columna de idioma de los 106 bloques mezclados y una muestra de 24.000 documentos. Total: {num(tot['tokens_nld3b_B'])} mil millones [{num(tot['tokens_nld3b_B_ci95'][0])}; {num(tot['tokens_nld3b_B_ci95'][1])}], un 1,1 % más que los 558,2 de la card de NVIDIA {M}. Intervalos: bootstrap por bloques, condicional a leer el comienzo de cada bloque.",
            f"<b>Palabras:</b> en japonés, chino y tailandés no hay espacios entre palabras, así que la palabra del proyecto (una secuencia de letras) no sirve ahí. Para usar una sola unidad en todos los idiomas se cuentan <b>palabras equivalentes en inglés</b>: tokens ÷ (tokens por palabra en inglés × costo en tokens del idioma respecto del inglés). El primer factor es {num(fert['es']['english_tokens_per_word'], 3)} [{num(fert['es']['english_tokens_per_word_lo'], 3)}; {num(fert['es']['english_tokens_per_word_hi'], 3)}], medido en {fert['es']['english_docs']} documentos en inglés de Diverse-QA (el género del que se traducen). El segundo sale de las 250 preguntas paralelas de MGSM (tabla T5) {M}. Como Translated-Diverse-QA es una traducción del inglés, la unidad estima cuánto contenido fuente recibió cada idioma.",
        ]
    )
    spaced = ("es", "fr", "de", "ru")
    chk = [
        [
            lg,
            num(fert[lg]["tokens_per_english_equiv_word"], 2),
            num(fert[lg]["native_tokens_per_word"], 2),
        ]
        for lg in spaced
    ]
    rel = [
        abs(
            float(fert[lg]["native_tokens_per_word"])
            / float(fert[lg]["tokens_per_english_equiv_word"])
            - 1
        )
        * 100
        for lg in spaced
    ]
    toks = {lg: float(data[lg]["tdqa_tokens_B"]) for lg in spaced}
    order_equiv = sorted(
        spaced, key=lambda lg: -toks[lg] / float(fert[lg]["tokens_per_english_equiv_word"])
    )
    order_native = sorted(
        spaced, key=lambda lg: -toks[lg] / float(fert[lg]["native_tokens_per_word"])
    )
    same = "es el mismo" if order_equiv == order_native else "cambia"
    chk_note = f"Con la palabra propia, los tokens por palabra difieren entre {num(min(rel), 0)} y {num(max(rel), 0)} % de los usados. El orden de estos cuatro idiomas por cantidad de palabras ({' > '.join(order_equiv)}) {same} con las dos medidas {M}."
    TAB(
        [
            "Idioma",
            "Tok. por palabra equivalente en inglés (usado)",
            "Tok. por palabra propia (control)",
        ],
        chk,
        [1.0, 3.2, 2.8],
        f"Control en los idiomas con espacios: tokens por palabra propia (secuencias de letras), medidos sobre la muestra del conteo {M}.",
        [f"{DATA}/fertility.csv"],
        chk_note,
        align_right=(1, 2),
        font=7.8,
    )

    sec("Límites", "5")
    B(
        [
            "Mide lo que se publicó de Translated-Diverse-QA, no lo que NLD muestreó en cada etapa: esa mezcla no está publicada. Tampoco cubre la web multilingüe curada de Nano 2 (Common Crawl propio, FineWeb-2, Wikipedia), que no está en este dataset.",
            "MGSM tiene 200 problemas por idioma, y el extractor de la respuesta final no está validado, sobre todo en escrituras no latinas.",
            "Codex (GPT-6.2-Astra) revisó el análisis el 2026-12-02. Su lectura: los gráficos muestran una partición, no una curva de dosis, y sirven como motivación para el fine-tuning, no como evidencia. Antes de interpretarlos haría falta auditar las respuestas por escritura y re-correr suajili con más tokens.",
            "Regenerar: ver <i>reports/experiment_2_nemotron/training_data/README.md</i>.",
        ]
    )
    while _pending:
        ST.append(_pending.pop(0))
    Doc(
        PDF, title="Puntaje y datos por idioma", author="dllm-planners (Claude Code, para Ciro)"
    ).multiBuild(ST)
    print(f"wrote {PDF.relative_to(ROOT)} ({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
