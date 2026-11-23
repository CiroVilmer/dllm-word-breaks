# ruff: noqa: E501
"""Builds the short checkpoint 4 document for the team and the professor: a critical reading of the
main results with the official scores of each model and language, and a proposal for how to continue
(Spanish PDF). The corrected FLORES+ / IFEval scores are deliberately left to the full report
(reports/checkpoint_4/completo/, annex B). Run from the repository root:

    uv run --with matplotlib python reports/checkpoint_4/figures.py
    uv run --no-project --with reportlab --with pillow python reports/checkpoint_4/build_lectura.py

Every number is read from a CSV written by an analysis script (results/comparison-final/checkpoint-4/
analysis/ and plots/data/, checkpoint-3/tables/table39.csv), except the few cited from a paper, an
issue or COST.md, which say so. Layout from reports/experiment_1/pdfkit.py; helpers from
reports/checkpoint_4/completo/{data,story}.py.
Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.
Reviewed by Ciro on 2026-11-22 (the document; the full report and the scripts were not reviewed line by line).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "completo"))
sys.path.insert(0, str(HERE.parent / "experiment_1"))

import pdfkit  # noqa: E402

pdfkit.HEADER = "Checkpoint 4 · lectura crítica y propuesta · revisado por Ciro (2026-11-22) · resultados completos en completo/"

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
COMPLETO = "el análisis completo (<i>completo/</i>, anexo B)"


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
        self.fdw = one(
            f"{A}/mechanism/first_div_word_broken.csv",
            benchmark="flores",
            lang="es",
            category="co_word_internal",
        )

    def score(self, bench, lang, role):
        """Official score: Qwen from table 39, Fast-dLLM cells from square.csv (pp or chrF++)."""
        return self.t39[(bench, lang)] if role == "qwen" else self.sq[(bench, lang, role)]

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

    def nem_es(self):
        return sum(int(r["es"]) for r in self.nem), sum(
            int(r["n"]) for r in self.nem if r["field"] == "input"
        )


def v(x):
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
            f"Es la versión corta para el equipo y el profesor. Los resultados completos, con todas las tablas, los tests y las sensibilidades, están en <i>reports/checkpoint_4/completo/checkpoint-4-analisis.pdf</i>. Etiquetas: {M} lo midió el proyecto; <i>[fuente: …]</i> leído en la fuente; {H} interpretación sin verificar.",
            "<b>Revisado por Ciro el 2026-11-22.</b> Los números salen de scripts y del worker autónomo; las lecturas las redactó Claude Code y las revisó Ciro. El análisis completo y los scripts no tuvieron una revisión humana tabla por tabla.",
            "Todo se lee sobre los <b>puntajes oficiales</b> de cada modelo en cada idioma: Qwen2.5-7B-Instruct, el modelo autoregresivo del que parte Fast-dLLM v2, y Fast-dLLM v2 con dos planners. <b>L2R</b> revela un token por paso, de izquierda a derecha. <b>PARD</b> (τ = 0,9) revela en paralelo los tokens de izquierda a derecha que superan el umbral de confianza.",
        ],
    )


def s1(D):
    sec("Resumen y propuesta", "1", newpage=False)
    P(
        "La pregunta del checkpoint 4 era cuánto del déficit del español de Fast-dLLM v2 viene del planner (revelar tokens en paralelo) y cuánto del modelo. Se fijaron los pesos y se comparó PARD con L2R."
    )
    s = D.score
    n_es, n_tot = D.nem_es()
    B(
        [
            f"<b>Con los mismos pesos, PARD y L2R dan casi lo mismo.</b> MGSM: {v(s('mgsm', 'es', 'pard'))} contra {v(s('mgsm', 'es', 'l2r'))} en español y {v(s('mgsm', 'en', 'pard'))} contra {v(s('mgsm', 'en', 'l2r'))} en inglés. FLORES+: {v(s('flores', 'es', 'pard'))} contra {v(s('flores', 'es', 'l2r'))} y {v(s('flores', 'en', 'pard'))} contra {v(s('flores', 'en', 'l2r'))}. IFEval: {v(s('ifeval', 'es', 'pard'))} contra {v(s('ifeval', 'es', 'l2r'))} y {v(s('ifeval', 'en', 'pard'))} contra {v(s('ifeval', 'en', 'l2r'))} {M}. El test pareado detecta que L2R es mejor solo en FLORES+ español, y por menos de 1 chrF++.",
            f"<b>Frente a Qwen, la caída más clara es la de MGSM en español:</b> Qwen da {v(s('mgsm', 'es', 'qwen'))} y L2R {v(s('mgsm', 'es', 'l2r'))}, mientras que en inglés L2R supera a Qwen ({v(s('mgsm', 'en', 'l2r'))} contra {v(s('mgsm', 'en', 'qwen'))}) {M}.",
            f"<b>En FLORES+ e IFEval el español también cae, pero ahí pesa el formato de las respuestas:</b> Fast-dLLM v2 agrega preámbulos y despedidas que el puntaje castiga, sobre todo en español. Cuánto pesa está en {COMPLETO}.",
            f"<b>Lo de MGSM es del modelo adaptado.</b> L2R lo tiene igual que PARD. Los datos de adaptación son matemática y código en inglés: en nuestra muestra, {n_es} de {n_tot} registros están en español {M}.",
            f"<b>El planner sí importa en el orden y en la integridad del texto.</b> En MGSM español, paralelizar por confianza lleva de {v(s('mgsm', 'es', 'k1'))} (k = 1) a {v(s('mgsm', 'es', 'tau'))} (threshold), y paralelizar de izquierda a derecha, de {v(s('mgsm', 'es', 'l2r'))} a {v(s('mgsm', 'es', 'pard'))}. En FLORES+ español, PARD rompe {num(D.wb[('flores', 'es', 'pard')], 2)} palabras cada 100, L2R {num(D.wb[('flores', 'es', 'l2r')], 2)} y Qwen {num(D.wbq[('flores', 'es')], 2)} (métrica no validada) {M}.",
        ]
    )
    BOX(
        "Propuesta",
        [
            f"El issue #27 fijó la regla antes de correr: si PARD pierde lo mismo en español que en inglés frente a L2R, «the planner is already fine and what remains is in the model», y el proyecto pasa a entrenamiento {I27}. Esperaba L2R cerca de 70 en español y 84 en inglés en MGSM. Medimos {v(s('mgsm', 'es', 'l2r'))} y {v(s('mgsm', 'en', 'l2r'))} con L2R, y {v(s('mgsm', 'es', 'pard'))} y {v(s('mgsm', 'en', 'pard'))} con PARD: es la rama del modelo.",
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
        f"<b>Ruido:</b> el intervalo de confianza del 95 % de un puntaje es, en promedio, de ±{num(D.half_width('mgsm'), 1)} pp en MGSM (200 ítems por idioma), ±{num(D.half_width('ifeval'), 1)} pp en IFEval (491) y ±{num(D.half_width('flores'), 1)} chrF++ en FLORES+ (962) {M}. En MGSM, diferencias de unos pocos puntos entre dos celdas no se distinguen del azar; por ejemplo, Qwen da {v(D.score('mgsm', 'es', 'qwen'))} en español y {v(D.score('mgsm', 'en', 'qwen'))} en inglés, dentro del ruido."
    )


def s3(D):
    sec("El Cuadro 13, con los puntajes reales", "3", newpage=False)
    body = [
        [bname, lname] + [v(D.score(b, lang, r)) for r in ("qwen", "l2r", "pard")]
        for b, bname in BENCHES
        for lang, lname in LANGS
    ]
    TAB(
        ["Benchmark", "Idioma", "Qwen2.5-7B AR", "Fast-dLLM v2, L2R", "Fast-dLLM v2, PARD"],
        body,
        [1.4, 1.1, 1.6, 1.8, 1.8],
        "Puntajes oficiales (MGSM e IFEval en %; FLORES+ en chrF++).",
        [f"{TABLES}/square.csv", CK3_T39],
        group_rows=(2, 4),
        font=8.6,
    )
    FIG(
        "reports/checkpoint_4/fig-puntajes.png",
        "Puntajes oficiales de Qwen, L2R y PARD por benchmark e idioma, con IC95.",
        "",
        [f"{CK4}/plots/data/cells.csv"],
        max_h=8.8 * 28.35,
    )
    s = D.score
    B(
        [
            f"<b>MGSM:</b> en español Fast-dLLM v2 queda muy por debajo de Qwen ({v(s('mgsm', 'es', 'l2r'))} contra {v(s('mgsm', 'es', 'qwen'))}), fuera del ruido; en inglés queda por encima ({v(s('mgsm', 'en', 'l2r'))} contra {v(s('mgsm', 'en', 'qwen'))}) {M}.",
            f"<b>FLORES+:</b> Fast-dLLM v2 queda debajo de Qwen en los dos idiomas, más en español ({v(s('flores', 'es', 'l2r'))} contra {v(s('flores', 'es', 'qwen'))}) que en inglés ({v(s('flores', 'en', 'l2r'))} contra {v(s('flores', 'en', 'qwen'))}) {M}. Buena parte de la caída del español viene de un preámbulo que el puntaje castiga (sección 4.2).",
            f"<b>IFEval:</b> Fast-dLLM v2 cae en los dos idiomas, en inglés de {v(s('ifeval', 'en', 'qwen'))} a {v(s('ifeval', 'en', 'l2r'))} y en español de {v(s('ifeval', 'es', 'qwen'))} a {v(s('ifeval', 'es', 'l2r'))} {M}. Lo que cae de más en español se concentra en dos instrucciones de formato (sección 4.3).",
        ]
    )


def s4(D):
    s = D.score
    ident = {
        (r["benchmark"], r["lang"]): fl(r["share_identical"])
        for r in rows(f"{A}/mechanism/identity.csv")
    }
    dose = {
        (r["benchmark"], r["lang"]): fl(r["tokens_per_forward_pard"])
        for r in rows(f"{TABLES}/dose.csv")
    }
    lens = {(r["benchmark"], r["role"], r["lang"]): r for r in rows(f"{TABLES}/lengths.csv")}
    kinds = {
        (r["cell"], r["lang"], r["kind"]): 100 * fl(r["strict_rate"])
        for r in rows(f"{A}/ifeval/kinds.csv")
    }
    ovl = {r["lang"]: r for r in rows(f"{A}/flores/preamble_overlap.csv")}
    fid_fail = one(
        f"{CK4}/plots/data/fidelity.csv",
        benchmark="flores",
        cell="l2r",
        lang="es",
        subset="all",
        reading="strip_math",
    )
    fail_en = json.loads(fid_fail["fail_labels"]).get("en", 0)
    o, i = D.ov, D.inst
    sec("Qué explica cada caso", "4", newpage=False)
    P(
        "Para cada benchmark: qué mide, qué vemos con los puntajes y qué puede estar detrás. Lo que no está medido va marcado como hipótesis."
    )

    sec("MGSM: el razonamiento matemático en español", "4.1", level=2, newpage=False)
    P(
        "<b>Qué mide.</b> Problemas de matemática escolar resueltos con una cadena de razonamiento; se puntúa el último número de la respuesta. Son los mismos problemas en los dos idiomas, así que es el benchmark donde la comparación entre idiomas es más limpia."
    )
    P(
        f"<b>Qué vemos.</b> Fast-dLLM v2 mejora en inglés ({v(s('mgsm', 'en', 'qwen'))} con Qwen, {v(s('mgsm', 'en', 'l2r'))} con L2R) y empeora en español ({v(s('mgsm', 'es', 'qwen'))} y {v(s('mgsm', 'es', 'l2r'))}) {M}. De los {o[('l2r', 'es')]['qwen_right_cell_wrong']} ítems en español que Qwen resuelve y L2R no, en {o[('l2r', 'es')]['lost_gold_absent']} el número correcto no aparece en ningún lado de la salida: son errores de razonamiento, no de extracción. En inglés pasa al revés: L2R resuelve {o[('l2r', 'en')]['qwen_wrong_cell_right']} ítems que Qwen no y falla {o[('l2r', 'en')]['qwen_right_cell_wrong']} que Qwen sí. El extractor tiene artefactos (por ejemplo, «8 centímetros… de la 1:00 p. m. a las 5:00 p. m.» se extrae como «00»), pero afectan igual a Qwen y a L2R. El modelo sigue razonando en español: la fidelidad de idioma de L2R en MGSM español es {num(D.fid[('mgsm', 'l2r', 'es', 'all')], 2)} {M}."
    )
    P(
        f"<b>El planner cambia el texto, no el resultado.</b> L2R y PARD escriben exactamente la misma respuesta en solo {pct(ident[('mgsm', 'es')], 0)} de los ítems en español, contra {pct(ident[('mgsm', 'en')], 0)} en inglés; aun así aciertan casi lo mismo ({v(s('mgsm', 'es', 'l2r'))} y {v(s('mgsm', 'es', 'pard'))}) {M}."
    )
    P(
        f"<b>Por qué puede pasar</b> {H}. La mejora en inglés encaja con los datos de adaptación, que son casi todos matemática: en el paper, Qwen ajustado con next-token prediction sobre los mismos datos también mejora en GSM8K (71,4 a 84,1) {F}. Para la caída en español hay tres explicaciones compatibles, que pueden sumarse:"
    )
    B(
        [
            "<b>Datos:</b> todo ese entrenamiento de matemática está en inglés. El modelo reforzó el razonamiento en inglés y el español no se benefició, o se degradó.",
            "<b>Objetivo:</b> la difusión pega más en el razonamiento difícil. En el paper, MATH baja de 73,3 a 61,6 solo con difusión (con next-token prediction queda en 72,0). Si para este modelo razonar en español es más difícil, el golpe es mayor.",
            "<b>Máscaras:</b> dentro de cada bloque, las posiciones ven máscaras a su derecha, algo que Qwen no tiene; podría afectar más al español.",
        ]
    )
    P("MGSM en otros idiomas y el entrenamiento del paso 4 de la sección 7 permiten distinguirlas.")

    sec("FLORES+: traducción y formato de la respuesta", "4.2", level=2, newpage=False)
    P(
        "<b>Qué mide.</b> Traducción de oraciones sueltas, puntuada con chrF++ sobre la primera línea de la salida. «Español» es traducir del inglés al español e «inglés» es la dirección inversa: son dos tareas distintas, así que los niveles de un idioma y del otro no se comparan entre sí."
    )
    P(
        f"<b>Qué vemos.</b> Fast-dLLM v2 queda debajo de Qwen en los dos idiomas: en inglés {v(s('flores', 'en', 'l2r'))} contra {v(s('flores', 'en', 'qwen'))}, en español {v(s('flores', 'es', 'l2r'))} contra {v(s('flores', 'es', 'qwen'))} {M}. La caída en español es mayor, y buena parte se explica por el formato. En {pct(D.pre[('l2r', 'es')]['share'], 0)} de las traducciones al español, Fast-dLLM v2 escribe primero «Claro, aquí tienes la traducción al español de la frase en inglés:» y traduce en la línea siguiente; Qwen lo hace en {pct(D.pre[('qwen', 'es')]['share'], 0)}. En esos casos se puntúa el preámbulo, no la traducción. Coincide con la fidelidad de idioma: las {fail_en} líneas de las traducciones al español de L2R que fallan el control de idioma se detectan como inglés {M}."
    )
    P(
        f"<b>Es del modelo, no del planner:</b> el preámbulo aparece en exactamente los mismos {ovl['es']['n_both']} ítems en español con L2R y con PARD. El orden de decodificación sí lo cambia: con orden por confianza (k = 1, checkpoint 1) aparece en {pct(D.pre[('k1', 'es')]['share'], 0)} de los ítems {M}. Por qué decodificar de izquierda a derecha favorece el preámbulo no lo sabemos."
    )
    P(
        f"<b>En traducción, el planner actúa poco:</b> PARD revela en promedio {num(dose[('flores', 'es')], 2)} tokens por paso en español, casi uno. Por eso la diferencia con L2R es chica ({v(s('flores', 'es', 'pard'))} contra {v(s('flores', 'es', 'l2r'))}), aunque el test la detecta. Donde sí se nota es en las palabras rotas: {num(D.wb[('flores', 'es', 'pard')], 2)} cada 100 palabras con PARD, {num(D.wb[('flores', 'es', 'l2r')], 2)} con L2R y {num(D.wbq[('flores', 'es')], 2)} con Qwen (métrica no validada) {M}."
    )
    P(
        f"<b>Por qué Fast-dLLM traduce algo peor también en inglés</b> {H}: los datos de adaptación casi no tienen traducción (el chat es una fracción mínima del dataset [fuente: card de HF]), así que la traducción depende de lo que el modelo traía de Qwen."
    )

    sec("IFEval: seguir instrucciones al pie de la letra", "4.3", level=2, newpage=False)
    P(
        "<b>Qué mide.</b> Respuestas con instrucciones verificables (cantidad de palabras, no usar comas, terminar con una frase dada, formato JSON, etc.). Un prompt cuenta solo si se cumplen todas sus instrucciones, así que el puntaje es muy sensible al formato. La versión en español es una traducción profesional con verificadores propios (spaCy y langdetect); esa diferencia afecta igual a Qwen y a Fast-dLLM v2."
    )
    P(
        f"<b>Qué vemos.</b> Fast-dLLM v2 cae en los dos idiomas: en inglés de {v(s('ifeval', 'en', 'qwen'))} a {v(s('ifeval', 'en', 'l2r'))}, en español de {v(s('ifeval', 'es', 'qwen'))} a {v(s('ifeval', 'es', 'l2r'))} {M}. La caída en inglés es la misma que reporta el paper (70,8 a 61,4), y ahí el control con next-token prediction sobre los mismos datos no cae (69,5) {F}: apunta al objetivo de difusión, no a los datos. La caída es general pero no pareja: en inglés, las instrucciones de palabras clave pasan de {num(kinds[('qwen', 'en', 'keywords')], 0)} % a {num(kinds[('l2r', 'en', 'keywords')], 0)} % y las de cómo empezar o terminar de {num(kinds[('qwen', 'en', 'startend')], 0)} % a {num(kinds[('l2r', 'en', 'startend')], 0)} %, mientras que las de formato quedan iguales ({num(kinds[('qwen', 'en', 'detectable_format')], 0)} % y {num(kinds[('l2r', 'en', 'detectable_format')], 0)} %) {M}."
    )
    P(
        f"<b>Respuestas más largas.</b> En español, L2R genera en promedio {num(lens[('ifeval', 'l2r', 'es')]['mean_n_generated'], 0)} tokens contra {num(lens[('ifeval', 'qwen', 'es')]['mean_n_generated'], 0)} de Qwen, y llega al límite de 1.280 tokens en {pct(lens[('ifeval', 'l2r', 'es')]['share_truncated'], 1)} de las respuestas contra {pct(lens[('ifeval', 'qwen', 'es')]['share_truncated'], 1)} {M}. Una respuesta más larga tiene más chances de romper una restricción de largo o de formato {H}."
    )
    P(
        f"<b>Lo que cae de más en español</b> se concentra en dos instrucciones. «No uses comas»: Qwen la cumple en {num(i[('qwen', 'es', 'punctuation:no_comma')], 0)} % y L2R en {num(i[('l2r', 'es', 'punctuation:no_comma')], 0)} % (en inglés, {num(i[('qwen', 'en', 'punctuation:no_comma')], 0)} % y {num(i[('l2r', 'en', 'punctuation:no_comma')], 0)} %). «Terminá la respuesta con la frase X»: {num(i[('qwen', 'es', 'startend:end_checker')], 0)} % y {num(i[('l2r', 'es', 'startend:end_checker')], 0)} % {M}. Las dos chocan con despedidas como «Espero que esto te ayude, ¡que tengas un gran día!» después de la respuesta, en {pct(D.so[('l2r', 'es')]['share'], 0)} de las respuestas en español de L2R contra {pct(D.so[('qwen', 'es')]['share'], 0)} de Qwen {M}."
    )

    sec("Lo que tienen en común: un cambio de estilo en español", "4.4", level=2, newpage=False)
    P(
        f"En los tres benchmarks, Fast-dLLM v2 responde en español con un estilo más de chat que Qwen: un preámbulo antes de traducir, una despedida al final («Espero que esta respuesta te sea útil. ¡Que tengas un gran día!», que también aparece en MGSM) o una nota después de la respuesta («Nota: esta respuesta se basa en…») {M}. Cada puntaje lo castiga de una manera distinta: FLORES+ puntúa la primera línea, IFEval pide no usar comas o terminar con una frase dada, y MGSM toma el último número (ahí el efecto es chico)."
    )
    P(
        f"De dónde sale no lo sabemos: los datos de adaptación no tienen español, así que no lo aprendió de ejemplos en español. Una posibilidad es que sea un comportamiento de chat que el entrenamiento solo en inglés dejó de controlar en español {H}. Para cualquier evaluación futura en español, importa tanto el formato de la respuesta como su contenido."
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
    n_es, n_tot = D.nem_es()
    B(
        [
            f"<b>Medido o con fuente.</b> Fast-dLLM v2 es Qwen2.5-7B-Instruct entrenado con un subconjunto de LLaMA-Nemotron y un objetivo de difusión por bloques {F}. Ese dataset es casi todo matemática y código [fuente: card de HF]; en nuestra muestra, {n_es} de {n_tot} registros están en español {M}.",
            f"<b>En inglés, el control del paper separa las dos causas.</b> La matemática escolar mejora por los datos: con next-token prediction y los mismos datos también mejora. IFEval y MATH empeoran por el objetivo de difusión: con next-token prediction no empeoran. Nuestro inglés repite el patrón: MGSM pasa de {v(s('mgsm', 'en', 'qwen'))} (Qwen) a {v(s('mgsm', 'en', 'l2r'))} e IFEval de {v(s('ifeval', 'en', 'qwen'))} a {v(s('ifeval', 'en', 'l2r'))} {M}.",
            f"<b>En español no se puede separar:</b> el control no está publicado. Hay tres hipótesis compatibles con lo medido {H}. H-datos: entrenar matemática solo en inglés especializó el razonamiento en inglés y no se transfirió al español, o lo empeoró. H-objetivo: la difusión pega más en el razonamiento difícil (en el paper MATH empeora y GSM8K mejora), y para este modelo razonar en español es más difícil. H-máscaras: dentro del bloque cada posición ve máscaras a su derecha, lo que podría afectar más al español.",
            f"<b>No es una pérdida general del español:</b> el modelo sigue escribiendo y razonando en español (fidelidad de idioma {num(D.fid[('mgsm', 'l2r', 'es', 'all')], 2)} en MGSM) {M}. La literatura documenta que un ajuste solo en inglés puede borrar la generación en otros idiomas [fuente: Vu et al. 2022, con mT5], pero acá eso no pasa. De dónde sale el estilo nuevo en español, con datos sin español, no lo sabemos.",
        ]
    )


def s6(D):
    sec("Qué hace el planner", "6", newpage=False)
    s = D.score
    k1, k4 = D.flr[("k1", "es")], D.flr[("k4", "es")]
    k1e, k4e = D.flr[("k1", "en")], D.flr[("k4", "en")]
    B(
        [
            f"<b>Orden y paralelismo</b> (MGSM español): en orden por confianza, pasar de un token por paso (k = 1, {v(s('mgsm', 'es', 'k1'))}) a paralelo (threshold, {v(s('mgsm', 'es', 'tau'))}) cuesta mucho; de izquierda a derecha, L2R da {v(s('mgsm', 'es', 'l2r'))} y PARD {v(s('mgsm', 'es', 'pard'))} {M}. Esta comparación mezcla dos VMs: k = 1 y threshold vienen del checkpoint 1.",
            f"<b>Paralelismo agresivo y español:</b> con co-reveal k = 4 (cuatro tokens por paso, por confianza), FLORES+ da {v(fl(k4['chrf_official']))} en español y {v(fl(k4e['chrf_official']))} en inglés, contra {v(fl(k1['chrf_official']))} y {v(fl(k1e['chrf_official']))} con k = 1 {M}. El español pierde bastante más: es el efecto del planner que más depende del idioma en todo el experimento.",
            f"<b>Integridad del texto</b> (exploratorio, métrica no validada): en todos los ítems donde L2R y PARD divergen, el primer token distinto es uno que PARD reveló junto con su vecino de la izquierda. Cuando es una pieza interna de palabra, la palabra queda rota en {D.fdw['pard_broken']} de {int(D.fdw['pard_broken']) + int(D.fdw['pard_ok'])} casos en FLORES+ español («rechó» por «rechazó», «Estamosamosamos») {M}.",
        ]
    )
    FIG(
        f"{CK4}/plots/fig3-square.png",
        "Cuadrado orden × paralelismo: puntajes (arriba) y palabras rotas (abajo).",
        "k = 1 y threshold: checkpoint 1 (otra VM). Métrica de palabras rotas no validada.",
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
            "La revisión humana (Ciro, 2026-11-22) es de este documento; el análisis completo y los scripts no se revisaron tabla por tabla. Una semilla, decodificación greedy; los intervalos cubren el muestreo de ítems, no la variación entre corridas.",
            "En FLORES+ e IFEval, el formato de las respuestas (preámbulos, despedidas) influye en el puntaje oficial; su peso está medido en el análisis completo. El conteo de preámbulos y despedidas usa heurísticas revisadas a ojo.",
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
