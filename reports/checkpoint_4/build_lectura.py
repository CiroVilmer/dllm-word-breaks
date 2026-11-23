# ruff: noqa: E501
"""Builds the short checkpoint 4 document for the team and the professor: a critical reading of the
main results with the real scores of each model and language, and a proposal for how to continue
(Spanish PDF). Run from the repository root:

    uv run --with matplotlib python reports/checkpoint_4/figures.py
    uv run --no-project --with reportlab --with pillow python reports/checkpoint_4/build_lectura.py

Every number is read from a CSV written by an analysis script (results/comparison-final/checkpoint-4/
analysis/ and plots/data/, checkpoint-3/tables/table39.csv), except the few cited from a paper, an
issue or COST.md, which say so. The full results are in reports/checkpoint_4/completo/. Layout from
reports/experiment_1/pdfkit.py; helpers from reports/checkpoint_4/completo/{data,story}.py.
Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.
Not reviewed by a human.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "completo"))
sys.path.insert(0, str(HERE.parent / "experiment_1"))

import pdfkit  # noqa: E402

pdfkit.HEADER = "Checkpoint 4 · lectura crítica y propuesta · sin revisión humana · resultados completos en completo/"

from data import CK3_T39, CK4, TABLES, fl, num, one, pct, rows  # noqa: E402
from pdfkit import Doc, para  # noqa: E402
from reportlab.platypus import Spacer  # noqa: E402
from story import BOX, FIG, ST, TAB, B, H, M, P, done, sec  # noqa: E402

PDF = HERE / "checkpoint-4-lectura-critica.pdf"
A = f"{CK4}/analysis"
F = "<i>[fuente: paper de Fast-dLLM v2]</i>"
I27 = "<i>[fuente: issue #27]</i>"
BENCHES = [("mgsm", "MGSM"), ("flores", "FLORES+"), ("ifeval", "IFEval")]
LANGS = [("es", "español"), ("en", "inglés")]


class Data:
    def __init__(self):
        self.sq = {
            (r["benchmark"], r["lang"], r["role"]): fl(r["score"])
            for r in rows(f"{TABLES}/square.csv")
        }
        self.t39 = {
            (r["benchmark"], r["lang"]): fl(r["score"]) * (1 if r["benchmark"] == "flores" else 100)
            for r in rows(CK3_T39)
            if r["cell"] == "qwen"
        }
        self.flr = {(r["cell"], r["lang"]): r for r in rows(f"{A}/flores/rescored.csv")}
        self.ifs = {
            (r["subset"], r["cell"], r["lang"]): 100 * fl(r["score"])
            for r in rows(f"{A}/style/ifeval_scores.csv")
        }
        self.cells = {
            (r["benchmark"], r["cell"], r["lang"]): r for r in rows(f"{CK4}/plots/data/cells.csv")
        }
        self.pre = {(r["cell"], r["lang"]): r for r in rows(f"{A}/flores/preambles.csv")}
        self.so = {(r["cell"], r["lang"]): r for r in rows(f"{A}/style/signoffs.csv")}
        self.ov = {(r["cell"], r["lang"]): r for r in rows(f"{A}/style/mgsm_overlap.csv")}
        self.inst = {
            (r["cell"], r["lang"], r["instruction"]): 100 * fl(r["strict_rate"])
            for r in rows(f"{A}/ifeval/instructions.csv")
        }
        self.nem = rows(f"{A}/nemotron/language.csv")
        self.fid = {
            (r["benchmark"], r["cell"], r["lang"], r["subset"]): fl(r["lpr"])
            for r in rows(f"{CK4}/plots/data/fidelity.csv")
            if r["reading"] == "strip_math"
        }
        self.wb = {
            (r["benchmark"], r["lang"], r["role"]): fl(r["word_breaks_per_100"])
            for r in rows(f"{TABLES}/square.csv")
        }
        self.wbq = {
            (r["benchmark"], r["lang"]): fl(r["wb_per_100"])
            for r in rows(CK3_T39)
            if r["cell"] == "qwen"
        }
        self.scores = {(r["scope"], r["question"]): r for r in rows(f"{TABLES}/scores.csv")}
        self.fdw = one(
            f"{A}/mechanism/first_div_word_broken.csv",
            benchmark="flores",
            lang="es",
            category="co_word_internal",
        )

    def score(self, bench, lang, role):
        """Official score: Qwen from table 39, Fast-dLLM cells from square.csv (pp or chrF++)."""
        return self.t39[(bench, lang)] if role == "qwen" else self.sq[(bench, lang, role)]

    def corrected(self, bench, lang, role):
        if bench == "flores":
            return fl(self.flr[(role, lang)]["chrf_translation_line"])
        if bench == "ifeval":
            return self.ifs[("without no_comma / end_checker", role, lang)]
        return None

    def half_width(self, bench):
        s = 1 if bench == "flores" else 100
        hw = [
            s
            * (
                fl(self.cells[(bench, c, lg)]["score_ci95_high"])
                - fl(self.cells[(bench, c, lg)]["score_ci95_low"])
            )
            / 2
            for c in ("qwen", "l2r", "pard")
            for lg in ("es", "en")
        ]
        return sum(hw) / len(hw)


def v(x, bench):
    """A score as printed: chrF++ with 1 decimal for FLORES+, pp with 1 decimal otherwise."""
    return num(x, 1)


def cover():
    ST.append(Spacer(1, 26))
    ST.append(
        para("Checkpoint 4: lectura crítica de los resultados y propuesta para seguir", "title")
    )
    ST.append(
        para(
            "Fast-dLLM v2 7B en español e inglés · ¿el déficit del español está en el planner o en el modelo? · 2026-11-22",
            "subtitle",
        )
    )
    ST.append(Spacer(1, 8))
    BOX(
        "Cómo leer este documento",
        [
            f"Es la versión corta para el equipo y el profesor. Los resultados completos, con todas las tablas y los tests, están en <i>reports/checkpoint_4/completo/checkpoint-4-analisis.pdf</i>. Etiquetas: {M} lo midió el proyecto; <i>[fuente: …]</i> leído en la fuente; {H} interpretación sin verificar.",
            "<b>Nada lo revisó una persona.</b> Los números salen de scripts y del worker autónomo; las lecturas son de Claude Code.",
            "Todo se lee sobre los <b>puntajes reales</b> de cada modelo en cada idioma: Qwen2.5-7B-Instruct, el modelo autoregresivo del que parte Fast-dLLM v2, y Fast-dLLM v2 con dos planners. <b>L2R</b> revela un token por paso, de izquierda a derecha. <b>PARD</b> (τ = 0,9) revela en paralelo los tokens de izquierda a derecha que superan el umbral de confianza.",
        ],
    )


def s1(D):
    sec("Resumen y propuesta", "1", newpage=False)
    P(
        "La pregunta del checkpoint 4 era cuánto del déficit del español de Fast-dLLM v2 viene del planner (revelar tokens en paralelo) y cuánto del modelo. Se fijaron los pesos y se comparó PARD con L2R."
    )
    s, c = D.score, D.corrected
    B(
        [
            f"<b>Con los mismos pesos, PARD y L2R dan casi lo mismo.</b> MGSM: {v(s('mgsm', 'es', 'pard'), 'mgsm')} contra {v(s('mgsm', 'es', 'l2r'), 'mgsm')} en español y {v(s('mgsm', 'en', 'pard'), 'mgsm')} contra {v(s('mgsm', 'en', 'l2r'), 'mgsm')} en inglés. FLORES+: {v(s('flores', 'es', 'pard'), 'flores')} contra {v(s('flores', 'es', 'l2r'), 'flores')} y {v(s('flores', 'en', 'pard'), 'flores')} contra {v(s('flores', 'en', 'l2r'), 'flores')}. IFEval: {v(s('ifeval', 'es', 'pard'), 'ifeval')} contra {v(s('ifeval', 'es', 'l2r'), 'ifeval')} y {v(s('ifeval', 'en', 'pard'), 'ifeval')} contra {v(s('ifeval', 'en', 'l2r'), 'ifeval')} {M}. El test pareado detecta que L2R es mejor solo en FLORES+ español, y por menos de 1 chrF++.",
            f"<b>Frente a Qwen, la caída robusta es la de MGSM en español:</b> Qwen da {v(s('mgsm', 'es', 'qwen'), 'mgsm')} y L2R {v(s('mgsm', 'es', 'l2r'), 'mgsm')}, mientras en inglés L2R supera a Qwen ({v(s('mgsm', 'en', 'l2r'), 'mgsm')} contra {v(s('mgsm', 'en', 'qwen'), 'mgsm')}) {M}.",
            f"<b>En FLORES+ e IFEval, buena parte de lo que pierde el español es medición o estilo.</b> En FLORES+, puntuando la línea de la traducción en lugar de un preámbulo, Fast-dLLM queda parejo por debajo de Qwen en los dos idiomas: {v(c('flores', 'es', 'l2r'), 'flores')} contra {v(c('flores', 'es', 'qwen'), 'flores')} en español y {v(c('flores', 'en', 'l2r'), 'flores')} contra {v(c('flores', 'en', 'qwen'), 'flores')} en inglés. En IFEval, sin las dos instrucciones que chocan con el estilo nuevo, el español de L2R sube de {v(s('ifeval', 'es', 'l2r'), 'ifeval')} a {v(c('ifeval', 'es', 'l2r'), 'ifeval')} {M}.",
            f"<b>Lo de MGSM es del modelo adaptado.</b> L2R lo tiene igual que PARD. Los datos de adaptación son matemática y código en inglés: en nuestra muestra, {sum(int(r['es']) for r in D.nem)} de {sum(int(r['n']) for r in D.nem if r['field'] == 'input')} registros están en español {M}.",
            f"<b>El planner sí importa en el orden y en la integridad del texto.</b> En MGSM español, paralelizar por confianza lleva de {v(s('mgsm', 'es', 'k1'), 'mgsm')} (k = 1) a {v(s('mgsm', 'es', 'tau'), 'mgsm')} (threshold), y paralelizar de izquierda a derecha, de {v(s('mgsm', 'es', 'l2r'), 'mgsm')} a {v(s('mgsm', 'es', 'pard'), 'mgsm')}. En FLORES+ español, PARD rompe {num(D.wb[('flores', 'es', 'pard')], 2)} palabras cada 100, L2R {num(D.wb[('flores', 'es', 'l2r')], 2)} y Qwen {num(D.wbq[('flores', 'es')], 2)} (métrica no validada) {M}.",
        ]
    )
    BOX(
        "Propuesta",
        [
            f"El issue #27 fijó la regla antes de correr: si PARD pierde lo mismo en español que en inglés frente a L2R, «the planner is already fine and what remains is in the model», y el proyecto pasa a entrenamiento {I27}. Esperaba L2R cerca de 70 en español y 84 en inglés en MGSM. Medimos {v(s('mgsm', 'es', 'l2r'), 'mgsm')} y {v(s('mgsm', 'en', 'l2r'), 'mgsm')} con L2R, y {v(s('mgsm', 'es', 'pard'), 'mgsm')} y {v(s('mgsm', 'en', 'pard'), 'mgsm')} con PARD: es la rama del modelo.",
            "<b>Proponemos seguir esa rama.</b> Primero, dos diagnósticos baratos: MGSM en otros idiomas y decodificación causal de los mismos pesos. Después, el plan de entrenamiento del profesor en el modelo de 1.5B: el control con los mismos datos, como autoregresivo y como difusión, y la conversión con datos en español, recortado para que entre en el presupuesto. El planner queda como línea secundaria, centrada en la integridad del texto (sección 7).",
        ],
    )


def s2(D):
    sec("Cómo leer los números", "2", newpage=False)
    P(
        "Comparar el español con el inglés dentro de un mismo modelo mezcla lo que el modelo sabe con cómo está armado y puntuado cada benchmark en cada idioma. Por eso este documento compara los modelos <b>dentro de cada idioma</b>: Qwen contra Fast-dLLM v2 en español, y Qwen contra Fast-dLLM v2 en inglés."
    )
    TAB(
        [
            "Benchmark",
            "Qué es «es» y qué es «en»",
            "Cómo se puntúa",
            "¿Español contra inglés es comparable?",
        ],
        [
            [
                "MGSM",
                "Los mismos problemas de GSM8K, traducidos por un profesional; la respuesta es el mismo entero",
                "Último número de la salida (flexible-extract)",
                "Sí, es el más limpio",
            ],
            [
                "FLORES+",
                "«es» = traducir del inglés al español; «en» = del español al inglés",
                "chrF++ de corpus sobre la primera línea",
                "No: cambian la dirección, la referencia y el idioma puntuado",
            ],
            [
                "IFEval",
                "Los mismos 541 prompts, traducidos por una persona",
                "Todas las instrucciones del prompt; verificadores con spaCy y langdetect (es) o NLTK y regex (en)",
                "Solo en parte: los verificadores difieren",
            ],
        ],
        [1.2, 3.0, 2.6, 2.4],
        "Cómo están construidos y puntuados los tres benchmarks.",
        [],
        "Fuentes: Shi et al. 2022 (MGSM, §2); card de BSC-LT/IFEval_es; lm-eval 0.4.13, ifeval/multilingual. Leídas por un agente de investigación el 2026-11-22.",
        font=8.2,
    )
    P(
        f"<b>Ruido:</b> el intervalo de confianza del 95 % de un puntaje es, en promedio, de ±{num(D.half_width('mgsm'), 1)} pp en MGSM (200 ítems por idioma), ±{num(D.half_width('ifeval'), 1)} pp en IFEval (491) y ±{num(D.half_width('flores'), 1)} chrF++ en FLORES+ (962) {M}. En MGSM, diferencias de unos pocos puntos entre dos celdas no se distinguen del azar; por ejemplo, Qwen da {v(D.score('mgsm', 'es', 'qwen'), 'mgsm')} en español y {v(D.score('mgsm', 'en', 'qwen'), 'mgsm')} en inglés, dentro del ruido."
    )


def s3(D):
    sec("El Cuadro 13, con los puntajes reales", "3", newpage=False)
    body = []
    for b, bname in BENCHES:
        for lang, lname in LANGS:
            row = [bname, lname] + [v(D.score(b, lang, r), b) for r in ("qwen", "l2r", "pard")]
            row += (
                [v(D.corrected(b, lang, r), b) for r in ("qwen", "l2r", "pard")]
                if b != "mgsm"
                else ["—", "—", "—"]
            )
            body.append(row)
    TAB(
        [
            "Benchmark",
            "Idioma",
            "Qwen",
            "L2R",
            "PARD",
            "Qwen (corr.)",
            "L2R (corr.)",
            "PARD (corr.)",
        ],
        body,
        [1.3, 1.0, 0.9, 0.9, 0.9, 1.1, 1.1, 1.1],
        "Puntajes oficiales y corregidos (MGSM e IFEval en %; FLORES+ en chrF++).",
        [
            f"{TABLES}/square.csv",
            CK3_T39,
            f"{A}/flores/rescored.csv",
            f"{A}/style/ifeval_scores.csv",
        ],
        "Corregido, FLORES+: se puntúa la línea de la traducción cuando la primera línea es un preámbulo que termina en «:». Corregido, IFEval: sin los pares que llevan «no uses comas» o «terminá con la frase X». MGSM no necesita corrección. Las correcciones son sensibilidades, no puntajes oficiales.",
        group_rows=(2, 4),
        font=8.4,
    )
    FIG(
        "reports/checkpoint_4/fig-puntajes.png",
        "Puntajes de Qwen, L2R y PARD por benchmark e idioma: oficiales (círculo, con IC95) y corregidos (rombo).",
        "",
        [f"{CK4}/plots/data/cells.csv", f"{A}/flores/rescored.csv", f"{A}/style/ifeval_scores.csv"],
        max_h=9.5 * 28.35,
    )
    s, c = D.score, D.corrected
    B(
        [
            f"<b>MGSM:</b> en español Fast-dLLM v2 queda muy por debajo de Qwen ({v(s('mgsm', 'es', 'l2r'), 'mgsm')} contra {v(s('mgsm', 'es', 'qwen'), 'mgsm')}), fuera del ruido; en inglés queda por encima ({v(s('mgsm', 'en', 'l2r'), 'mgsm')} contra {v(s('mgsm', 'en', 'qwen'), 'mgsm')}) {M}.",
            f"<b>FLORES+:</b> con el puntaje oficial, el español de Fast-dLLM v2 parece mucho peor ({v(s('flores', 'es', 'l2r'), 'flores')} contra {v(s('flores', 'es', 'qwen'), 'flores')}). Puntuando la traducción y no el preámbulo, queda unos 2 a 3 chrF++ por debajo de Qwen en los dos idiomas por igual {M}.",
            f"<b>IFEval:</b> Fast-dLLM v2 cae en los dos idiomas (en inglés {v(s('ifeval', 'en', 'l2r'), 'ifeval')} contra {v(s('ifeval', 'en', 'qwen'), 'ifeval')}). En español cae más, pero sin las dos instrucciones de estilo la caída se parece a la del inglés: {v(c('ifeval', 'es', 'l2r'), 'ifeval')} contra {v(c('ifeval', 'es', 'qwen'), 'ifeval')} {M}.",
        ]
    )


def s4(D):
    sec("Qué explica cada caso", "4", newpage=False)
    sec("MGSM: errores de razonamiento en español", "4.1", level=2, newpage=False)
    o = D.ov
    P(
        f"De los ítems en español que Qwen resuelve y L2R no ({o[('l2r', 'es')]['qwen_right_cell_wrong']}), en {o[('l2r', 'es')]['lost_gold_absent']} el número correcto no aparece en ningún lado de la salida: son errores de razonamiento, no de extracción. En inglés pasa al revés: L2R resuelve {o[('l2r', 'en')]['qwen_wrong_cell_right']} ítems que Qwen no y falla {o[('l2r', 'en')]['qwen_right_cell_wrong']} que Qwen sí {M}. El extractor tiene artefactos (por ejemplo, «8 centímetros… de la 1:00 p. m. a las 5:00 p. m.» se extrae como «00»), pero un extractor alternativo rescata la misma cantidad de ítems en Qwen y en L2R, así que no explica la caída. El modelo sigue escribiendo en español: la fidelidad de idioma de L2R en MGSM español es {num(D.fid[('mgsm', 'l2r', 'es', 'all')], 2)} {M}."
    )
    sec("FLORES+: el preámbulo, no la traducción", "4.2", level=2, newpage=False)
    P(
        f"El puntaje de FLORES+ mira solo la primera línea. En {pct(D.pre[('l2r', 'es')]['share'], 1)} de las traducciones al español, Fast-dLLM v2 escribe primero «Claro, aquí tienes la traducción al español de la frase en inglés:» y traduce en la línea siguiente; Qwen lo hace en {pct(D.pre[('qwen', 'es')]['share'], 1)}. Lo que se puntúa es el preámbulo, con chrF++ de un dígito o dos {M}. Con la línea de la traducción, el español de L2R sube de {v(D.score('flores', 'es', 'l2r'), 'flores')} a {v(D.corrected('flores', 'es', 'l2r'), 'flores')}."
    )
    sec("IFEval: una caída general y dos instrucciones de estilo", "4.3", level=2, newpage=False)
    i = D.inst
    P(
        f"En inglés, Fast-dLLM v2 pasa de {v(D.score('ifeval', 'en', 'qwen'), 'ifeval')} (Qwen) a {v(D.score('ifeval', 'en', 'l2r'), 'ifeval')}, como en el paper (70,8 a 61,4) {F}. En español cae más, y lo extra se concentra en dos instrucciones. «No uses comas»: Qwen la cumple en {num(i[('qwen', 'es', 'punctuation:no_comma')], 0)} % y L2R en {num(i[('l2r', 'es', 'punctuation:no_comma')], 0)} % (en inglés, {num(i[('qwen', 'en', 'punctuation:no_comma')], 0)} % y {num(i[('l2r', 'en', 'punctuation:no_comma')], 0)} %). «Terminá la respuesta con la frase X»: {num(i[('qwen', 'es', 'startend:end_checker')], 0)} % y {num(i[('l2r', 'es', 'startend:end_checker')], 0)} % {M}. Las dos chocan con un estilo nuevo: despedidas como «Espero que esto te ayude, ¡que tengas un gran día!» después de la respuesta, en {pct(D.so[('l2r', 'es')]['share'], 0)} de las respuestas en español de L2R contra {pct(D.so[('qwen', 'es')]['share'], 0)} de Qwen {M}."
    )


def s5(D):
    sec("Qué sabemos y qué no sobre el modelo", "5", newpage=False)
    TAB(
        ["", "GSM8K", "MATH", "IFEval"],
        [
            ["Qwen2.5-7B (punto de partida)", "71,4", "73,3", "70,8"],
            ["Mismos datos, next-token prediction («Nemo-FT»)", "84,1", "72,0", "69,5"],
            ["Mismos datos, difusión (Fast-dLLM v2)", "83,7", "61,6", "61,4"],
        ],
        [4.2, 1.2, 1.2, 1.2],
        "El control del paper de Fast-dLLM v2, en inglés (Tabla 1, filas 7B, zero-shot).",
        [],
        "Fuente: arXiv 2509.26328 v1, Tabla 1 (p. 6) y §4.1, verificadas sobre el texto del PDF. Copiada a mano de la fuente, no de un CSV.",
        font=8.6,
    )
    s = D.score
    B(
        [
            f"<b>Medido o con fuente.</b> Fast-dLLM v2 es Qwen2.5-7B-Instruct entrenado con un subconjunto de LLaMA-Nemotron y un objetivo de difusión por bloques {F}. Ese dataset es casi todo matemática y código [fuente: card de HF]; en nuestra muestra, {sum(int(r['es']) for r in D.nem)} de {sum(int(r['n']) for r in D.nem if r['field'] == 'input')} registros están en español {M}.",
            f"<b>En inglés, el control del paper separa las dos causas.</b> La matemática escolar mejora por los datos: con next-token prediction y los mismos datos también mejora. IFEval y MATH empeoran por el objetivo de difusión: con next-token prediction no empeoran. Nuestro inglés repite el patrón: MGSM pasa de {v(s('mgsm', 'en', 'qwen'), 'mgsm')} (Qwen) a {v(s('mgsm', 'en', 'l2r'), 'mgsm')} e IFEval de {v(s('ifeval', 'en', 'qwen'), 'ifeval')} a {v(s('ifeval', 'en', 'l2r'), 'ifeval')} {M}.",
            f"<b>En español no se puede separar:</b> el control no está publicado. Hay tres hipótesis compatibles con lo medido {H}. H-datos: entrenar matemática solo en inglés especializó el razonamiento en inglés y no se transfirió al español, o lo empeoró. H-objetivo: la difusión pega más en el razonamiento difícil (en el paper MATH empeora y GSM8K mejora), y para este modelo razonar en español es más difícil. H-máscaras: dentro del bloque cada posición ve máscaras a su derecha, lo que podría afectar más al español.",
            f"<b>No es una pérdida general del español:</b> traduce al español casi tan bien como Qwen en relación a su inglés, y razona en español (fidelidad de idioma {num(D.fid[('mgsm', 'l2r', 'es', 'all')], 2)} en MGSM) {M}. La literatura documenta que un ajuste solo en inglés puede borrar la generación en otros idiomas [fuente: Vu et al. 2022, con mT5], pero acá eso no pasa. De dónde sale el estilo nuevo en español, con datos sin español, no lo sabemos.",
        ]
    )


def s6(D):
    sec("Qué hace el planner", "6", newpage=False)
    s = D.score
    k1, k4 = D.flr[("k1", "es")], D.flr[("k4", "es")]
    k1e, k4e = D.flr[("k1", "en")], D.flr[("k4", "en")]
    B(
        [
            f"<b>Orden y paralelismo</b> (MGSM español): en orden por confianza, pasar de un token por paso (k = 1, {v(s('mgsm', 'es', 'k1'), 'mgsm')}) a paralelo (threshold, {v(s('mgsm', 'es', 'tau'), 'mgsm')}) cuesta mucho; de izquierda a derecha, L2R da {v(s('mgsm', 'es', 'l2r'), 'mgsm')} y PARD {v(s('mgsm', 'es', 'pard'), 'mgsm')} {M}. Esta comparación mezcla dos VMs: k = 1 y threshold vienen del checkpoint 1.",
            f"<b>Paralelismo agresivo y español:</b> con co-reveal k = 4 (cuatro tokens por paso, por confianza), FLORES+ con la línea de la traducción da {v(fl(k4['chrf_translation_line']), 'flores')} en español y {v(fl(k4e['chrf_translation_line']), 'flores')} en inglés, contra {v(fl(k1['chrf_translation_line']), 'flores')} y {v(fl(k1e['chrf_translation_line']), 'flores')} con k = 1 {M}. El español pierde bastante más: es el efecto del planner que más depende del idioma en todo el experimento.",
            f"<b>Integridad del texto</b> (exploratorio, métrica no validada): en todos los ítems donde L2R y PARD divergen, el primer token distinto es uno que PARD reveló junto con su vecino de la izquierda. Cuando es una pieza interna de palabra, la palabra queda rota en {D.fdw['pard_broken']} de {int(D.fdw['pard_broken']) + int(D.fdw['pard_ok'])} casos en FLORES+ español («rechó» por «rechazó», «Estamosamosamos») {M}.",
        ]
    )
    FIG(
        f"{CK4}/plots/fig3-square.png",
        "Cuadrado orden × paralelismo: puntajes (arriba) y palabras rotas (abajo).",
        "k = 1 y threshold: checkpoint 1 (otra VM). FLORES+ con el puntaje oficial. Métrica de palabras rotas no validada.",
        [f"{CK4}/plots/fig3-square.png", f"{TABLES}/square.csv"],
        max_h=11.5 * 28.35,
    )
    P(
        "<b>Lectura:</b> en el punto de operación de PARD, el planner no explica lo que pierde el español en accuracy. Sí importa para la integridad del texto y cuando el paralelismo es agresivo o por confianza."
    )


def s7(D):
    sec("Cómo seguir: propuesta concreta", "7", newpage=False)
    P(
        f"<b>Línea principal: lado modelo</b>, siguiendo la rama de entrenamiento del issue #27. Los costos de GPU son estimaciones {H} sobre lo medido en el checkpoint 4 (MGSM con L2R: 1.480 s de decodificación para 400 muestras en una L4, según <i>COST.md</i>)."
    )
    TAB(
        ["Paso", "Qué responde", "Costo"],
        [
            [
                "1. MGSM en otros idiomas (por ejemplo francés, alemán y chino) con Qwen y con Fast-dLLM v2 L2R",
                "Si la caída es del español o de «todo lo que no es inglés». H-datos predice lo segundo",
                "Unos 12 min de decodificación por celda e idioma, más la carga del modelo",
            ],
            [
                "2. Decodificar los mismos pesos de forma causal (§11 de la preregistración)",
                "Si el contexto de máscaras (H-máscaras) explica parte de la caída",
                "Un loader causal más unas horas de L4",
            ],
            [
                "3. Otro par de autoregresivo a difusión con datos distintos (por ejemplo Dream 7B, también derivado de Qwen2.5)",
                "Si otra adaptación pierde lo mismo en español (H-objetivo) o no (H-datos)",
                "Unas horas de L4; hay que confirmar los datos de Dream",
            ],
            [
                "4. <b>Propuesta del profesor (issue #27):</b> reproducir el control en 1.5B (Qwen2.5-1.5B-Instruct ajustado con los mismos datos, una vez como autoregresivo y otra como difusión) y repetir la conversión con datos en español (por ejemplo matemática en español), para ver si MGSM en español se recupera",
                "Separa datos de objetivo y prueba directamente si más español en el entrenamiento cierra la caída",
                "Entrenamiento. El paper entrenó el 1.5B 6.000 pasos con batch 256 en 64 A100 durante unas 8 h [fuente: §4.1]. En una L4 hay que recortar la receta (menos pasos, contexto más corto o LoRA) y estimar el costo antes",
            ],
        ],
        [3.9, 3.0, 2.5],
        "Pasos propuestos, en orden.",
        [],
        f"Los pasos 1 a 3 se pueden correr con el harness actual y ayudan a diseñar el 4. Que el 1.5B sea factible en una L4 lo plantea el issue {I27}; con la receta del paper no entra sin recortes {H}.",
        font=8.2,
    )
    P(
        "<b>Línea secundaria: planner.</b> Validar la métrica de palabras rotas con las etiquetas humanas de la tabla 36 y, si se sostiene, diseñar una regla que dé la velocidad de PARD con la integridad de L2R (#26)."
    )
    P("La decisión es del equipo y del profesor; esto es una propuesta basada en lo medido.")


def s8(D):
    sec("Limitaciones", "8", newpage=False)
    B(
        [
            "Nada fue revisado por una persona. Una semilla, decodificación greedy; los intervalos cubren el muestreo de ítems, no la variación entre corridas.",
            "Los puntajes corregidos de la sección 3 son sensibilidades. La regla del preámbulo y el conteo de despedidas son heurísticas revisadas a ojo, no validadas.",
            "La muestra de LLaMA-Nemotron describe el dataset, no el subconjunto exacto que usó el paper, que no lo dice.",
            "El cuadrado orden × paralelismo mezcla dos VMs; la identidad de tokens entre VMs no está medida.",
            "MGSM tiene 200 ítems por idioma. IFEval_es fue traducido por una sola persona y sus verificadores difieren de los de inglés.",
            "La métrica de palabras rotas no está validada.",
        ]
    )


def main() -> None:
    D = Data()
    cover()
    for s in (s1, s2, s3, s4, s5, s6, s7, s8):
        s(D)
    doc = Doc(
        PDF,
        title="Checkpoint 4: lectura crítica y propuesta",
        author="dllm-planners (Claude Code, para Ciro)",
    )
    doc.multiBuild(done())
    print(f"wrote {PDF.relative_to(HERE.parents[1])} ({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
