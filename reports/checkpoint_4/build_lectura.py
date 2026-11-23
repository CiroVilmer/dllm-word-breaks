# ruff: noqa: E501
"""Builds the short checkpoint 4 document for the team and the professor: a critical reading of the
main results and a proposal for how to continue (Spanish PDF). Run from the repository root:

    uv run --with matplotlib python reports/checkpoint_4/figures.py
    uv run --no-project --with reportlab --with pillow python reports/checkpoint_4/build_lectura.py

Every number is read from a CSV written by an analysis script (results/comparison-final/checkpoint-4/
analysis/ and checkpoint-3/tables/table39.csv), except the few marked as cited from a file or a paper.
The full results (24+ pages) are in reports/checkpoint_4/completo/. Layout from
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

from data import CK3_T39, CK4, TABLES, ci, fl, num, one, pct, rows  # noqa: E402
from pdfkit import Doc, para  # noqa: E402
from reportlab.platypus import Spacer  # noqa: E402
from story import BOX, FIG, ST, TAB, B, H, M, P, done, sec  # noqa: E402

PDF = HERE / "checkpoint-4-lectura-critica.pdf"
A = f"{CK4}/analysis"
F = "<i>[fuente: paper de Fast-dLLM v2]</i>"


def g(r, d=1, key="estimate", lo="ci95_low", hi="ci95_high"):
    return f"{num(r[key], d, True)} {ci(r[lo], r[hi], d)}"


def data():
    D = {}
    D["sq1"], D["sq2"] = (
        one(f"{TABLES}/scores.csv", scope="flores", question=q) for q in ["Q1", "Q2"]
    )
    D["pq1"], D["pq2"] = (
        one(f"{TABLES}/scores.csv", scope="mgsm+ifeval", question=q) for q in ["Q1", "Q2"]
    )
    D["dec"] = {
        s: one(f"{TABLES}/decomposition.csv", scope=s)
        for s in ["mgsm", "flores", "ifeval", "mgsm+ifeval"]
    }
    D["wb"] = one(f"{TABLES}/word_breaks.csv", scope="flores", question="Q1")
    D["gap"] = {(r["benchmark"], r["cell"]): r for r in rows(f"{A}/style/gaps.csv")}
    D["ifg"] = {(r["subset"], r["cell"]): r for r in rows(f"{A}/style/ifeval_gap.csv")}
    D["flc"] = {(r["cut"], r["contrast"]): r for r in rows(f"{A}/flores/rescored_contrasts.csv")}
    D["flr"] = {(r["cell"], r["lang"]): r for r in rows(f"{A}/flores/rescored.csv")}
    D["pre"] = {(r["cell"], r["lang"]): r for r in rows(f"{A}/flores/preambles.csv")}
    D["so"] = {(r["cell"], r["lang"]): r for r in rows(f"{A}/style/signoffs.csv")}
    D["ov"] = {(r["cell"], r["lang"]): r for r in rows(f"{A}/style/mgsm_overlap.csv")}
    D["inst"] = {
        (r["cell"], r["lang"], r["instruction"]): r for r in rows(f"{A}/ifeval/instructions.csv")
    }
    D["sq"] = {(r["benchmark"], r["lang"], r["role"]): r for r in rows(f"{TABLES}/square.csv")}
    D["nem"] = rows(f"{A}/nemotron/language.csv")
    D["fid"] = {
        (r["benchmark"], r["cell"], r["lang"], r["subset"]): r
        for r in rows(f"{CK4}/plots/data/fidelity.csv")
        if r["reading"] == "strip_math"
    }
    D["t39"] = {(r["benchmark"], r["cell"], r["lang"]): r for r in rows(CK3_T39)}
    D["fdw"] = one(
        f"{A}/mechanism/first_div_word_broken.csv",
        benchmark="flores",
        lang="es",
        category="co_word_internal",
    )
    D["ident"] = {(r["benchmark"], r["lang"]): r for r in rows(f"{A}/mechanism/identity.csv")}
    return D


def fc(D, cut, name):
    return D["flc"][(cut, name)]


GL2R = "G(l2r) = gap(l2r) - gap(qwen)"


def cover(D):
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
            f"Es la versión corta para el equipo y el profesor. Los resultados completos, con todas las tablas, están en <i>reports/checkpoint_4/completo/checkpoint-4-analisis.pdf</i>. Etiquetas: {M} lo midió el proyecto; {F} o <i>[fuente: …]</i>, leído en la fuente; {H}, interpretación sin verificar.",
            "<b>Nada lo revisó una persona.</b> Números de scripts y del worker autónomo; lecturas de Claude Code. Las correcciones de medición de la sección 3 son sensibilidades, no puntajes oficiales: adoptarlas es una decisión del equipo.",
            "Notación: G(X) = (brecha inglés − español con X) − (brecha inglés − español con Qwen2.5-7B-Instruct). Es la <b>brecha extra del español</b>: cuánto más pierde el español con Fast-dLLM v2 que con el modelo autoregresivo del que parte.",
        ],
    )


def s1(D):
    sec("Resumen y propuesta", "1", newpage=False)
    P(
        "La pregunta del checkpoint 4 era cuánto del déficit del español de Fast-dLLM v2 viene del planner (revelar tokens en paralelo) y cuánto del modelo. Se fijaron los pesos y se comparó PARD (τ = 0,9) con L2R, la misma regla con τ = 1,0, que revela un token por paso de izquierda a derecha."
    )
    d = D["dec"]["mgsm"]
    B(
        [
            f"<b>El paralelismo de PARD le cuesta poco al español en puntaje.</b> En traducción, L2R supera a PARD por {g(D['sq1'], 2)} chrF++: existe, pero queda debajo del umbral de 1 chrF++. En accuracy (MGSM + IFEval), {g(D['pq1'])} pp: no se distingue de 0 ni de 2 pp {M}.",
            f"<b>Al corregir la medición, la brecha extra del español solo sobrevive en MGSM:</b> G = {g(d, 1, 'g_l2r', 'g_l2r_ci95_low', 'g_l2r_ci95_high')} pp con L2R. En FLORES+ desaparece: era un preámbulo que el puntaje castiga (de {g(fc(D, 'official', GL2R))} a {g(fc(D, 'translation_line', GL2R))} chrF++). En IFEval, cerca de la mitad es estilo: de {num(D['ifg'][('all pairs', 'l2r')]['G_pp'], 1, True)} a {num(D['ifg'][('without no_comma / end_checker', 'l2r')]['G_pp'], 1, True)} pp {M}.",
            f"<b>Ese déficit de MGSM está en el modelo adaptado, no en el planner.</b> L2R lo tiene casi entero: {num(d['g_l2r'], 1)} de {num(d['g_pard'], 1)} pp. El modelo mejora la matemática en inglés (+{num(fl(D['sq'][('mgsm', 'en', 'l2r')]['score']) - 100 * fl(D['t39'][('mgsm', 'qwen', 'en')]['score']), 1)} pp frente a Qwen) y la empeora en español ({num(fl(D['sq'][('mgsm', 'es', 'l2r')]['score']) - 100 * fl(D['t39'][('mgsm', 'qwen', 'es')]['score']), 1, True)} pp). Los datos de adaptación son matemática y código en inglés: 0 de 1.600 registros muestreados en español {M}.",
            f"<b>El planner sí importa en dos lugares:</b> el orden y la integridad del texto. Paralelizar por confianza cuesta mucho más que paralelizar de izquierda a derecha. El co-reveal agresivo (k = 4) crea una brecha extra del español en traducción de {g(fc(D, 'translation_line', 'G(k4) = gap(k4) - gap(qwen)'))} chrF++, que no es artefacto. Y PARD rompe más palabras que L2R en español ({g(D['wb'], 2)} por 100 palabras en FLORES+; métrica no validada) {M}.",
            f"<b>Fast-dLLM v2 cambió de estilo en español</b> y eso choca con los puntajes: preámbulos en {pct(D['pre'][('l2r', 'es')]['share'], 0)} de las traducciones al español (Qwen {pct(D['pre'][('qwen', 'es')]['share'], 0)}) y despedidas en {pct(D['so'][('l2r', 'es')]['share'], 0)} de las respuestas de IFEval en español (Qwen {pct(D['so'][('qwen', 'es')]['share'], 0)}) {M}.",
        ]
    )
    BOX(
        "Propuesta",
        [
            "<b>Reorientar la línea principal al lado modelo:</b> averiguar qué parte de la adaptación a difusión degrada el razonamiento en español. Mantener el planner como línea secundaria, enfocada en la integridad del texto y en regímenes de paralelismo agresivo, donde sí tiene efecto.",
            "<b>Antes de cualquier corrida nueva, corregir la medición</b> (sección 3) y volver a emitir los números de FLORES+ de los checkpoints 1 a 4. Los próximos pasos y sus costos están en la sección 7.",
        ],
    )


def s2(D):
    sec("Por qué no se compara español contra inglés en crudo", "2", newpage=False)
    P(
        "Dentro de un mismo modelo, la diferencia entre idiomas mezcla lo que el modelo sabe con cómo está armado y puntuado cada benchmark en cada idioma. Por eso la cantidad interpretable es G, que resta la brecha de Qwen sobre los mismos ítems y cancela lo que el benchmark tiene de distinto en cada idioma, siempre que afecte igual a los dos modelos."
    )
    TAB(
        ["Benchmark", "Qué es «es» y qué es «en»", "Cómo se puntúa", "¿Comparable en crudo?"],
        [
            [
                "MGSM",
                "Los mismos problemas de GSM8K, traducidos por un profesional; la respuesta es el mismo entero",
                "Último número de la salida (flexible-extract)",
                "Sí, es el más limpio; pero con 200 ítems por idioma",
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
    q = D["gap"][("mgsm", "qwen")]
    P(
        f"Un ejemplo de por qué importa: la brecha de Qwen en MGSM es {g({'e': q['gap_pp'], 'l': q['ci95_low'], 'h': q['ci95_high']}, 1, 'e', 'l', 'h')} pp, así que con 200 ítems no se distingue de 0 {M}. Las brechas de una sola celda en MGSM son ruidosas; G resta dos celdas sobre los mismos ítems."
    )


def s3(D):
    sec("El Cuadro 13, corregido", "3", newpage=False)
    d, i = D["dec"], D["ifg"]
    t = lambda b, c: D["gap"][(b, c)]["gap_pp"]  # noqa: E731
    flq = (
        100 * 0
        + fl(D["t39"][("flores", "qwen", "en")]["score"])
        - fl(D["t39"][("flores", "qwen", "es")]["score"])
    )
    fll = fl(D["sq"][("flores", "en", "l2r")]["score"]) - fl(
        D["sq"][("flores", "es", "l2r")]["score"]
    )
    TAB(
        [
            "Benchmark",
            "Brecha Qwen",
            "Brecha L2R",
            "G oficial [IC95]",
            "G corregido [IC95]",
            "Lectura",
        ],
        [
            [
                "MGSM (pp)",
                num(t("mgsm", "qwen"), 1, True),
                num(t("mgsm", "l2r"), 1, True),
                g(d["mgsm"], 1, "g_l2r", "g_l2r_ci95_low", "g_l2r_ci95_high"),
                "no hace falta corregir",
                "<b>real</b>: razonamiento",
            ],
            [
                "FLORES+ (chrF++)",
                num(flq, 2, True),
                num(fll, 2, True),
                g(fc(D, "official", GL2R), 2),
                g(fc(D, "translation_line", GL2R), 2),
                "<b>artefacto</b> del preámbulo",
            ],
            [
                "IFEval (pp)",
                num(t("ifeval", "qwen"), 1, True),
                num(t("ifeval", "l2r"), 1, True),
                g(
                    {
                        "e": i[("all pairs", "l2r")]["G_pp"],
                        "l": i[("all pairs", "l2r")]["G_ci95_low"],
                        "h": i[("all pairs", "l2r")]["G_ci95_high"],
                    },
                    1,
                    "e",
                    "l",
                    "h",
                ),
                g(
                    {
                        "e": i[("without no_comma / end_checker", "l2r")]["G_pp"],
                        "l": i[("without no_comma / end_checker", "l2r")]["G_ci95_low"],
                        "h": i[("without no_comma / end_checker", "l2r")]["G_ci95_high"],
                    },
                    1,
                    "e",
                    "l",
                    "h",
                ),
                "cerca de la mitad es <b>estilo</b>; el resto no se distingue de 0",
            ],
        ],
        [1.4, 1.0, 1.0, 1.9, 1.9, 2.0],
        "Brecha inglés − español y brecha extra del español (G) con L2R, antes y después de corregir la medición.",
        [
            f"{A}/style/gaps.csv",
            f"{TABLES}/decomposition.csv",
            f"{A}/flores/rescored_contrasts.csv",
            f"{A}/style/ifeval_gap.csv",
            CK3_T39,
        ],
        f"Corrección de FLORES+: puntuar la línea de la traducción cuando la primera línea es un preámbulo que termina en «:». Corrección de IFEval: sin los {int(i[('all pairs', 'l2r')]['n_pairs']) - int(i[('without no_comma / end_checker', 'l2r')]['n_pairs'])} pares que llevan «no uses comas» o «terminá con la frase X». Bootstrap pareado.",
        font=8.2,
    )
    FIG(
        "reports/checkpoint_4/fig-brecha-extra.png",
        "Brecha extra del español (G) antes y después de corregir la medición.",
        "",
        [
            f"{A}/style/ifeval_gap.csv",
            f"{TABLES}/decomposition.csv",
            f"{A}/flores/rescored_contrasts.csv",
        ],
        max_h=11.5 * 28.35,
    )


def s4(D):
    sec("Qué explica cada brecha", "4", newpage=False)
    sec("MGSM: un déficit real de razonamiento en español", "4.1", level=2, newpage=False)
    o = D["ov"]
    P(
        f"De los ítems en español que Qwen resuelve y L2R no ({o[('l2r', 'es')]['qwen_right_cell_wrong']}), en {o[('l2r', 'es')]['lost_gold_absent']} el número correcto no aparece en ningún lado de la salida: son errores de razonamiento, no de extracción. En inglés pasa al revés: L2R gana {o[('l2r', 'en')]['qwen_wrong_cell_right']} ítems y pierde {o[('l2r', 'en')]['qwen_right_cell_wrong']} {M}. El extractor tiene artefactos (por ejemplo, «8 centímetros… de la 1:00 p. m. a las 5:00 p. m.» se extrae como «00»), pero un extractor alternativo rescata la misma cantidad de ítems en Qwen y en L2R, así que no explica la brecha. El modelo sigue escribiendo en español: la fidelidad de idioma en MGSM español es {num(D['fid'][('mgsm', 'l2r', 'es', 'all')]['lpr'], 3)} {M}."
    )
    sec("FLORES+: el preámbulo, no la traducción", "4.2", level=2, newpage=False)
    r = D["flr"]
    P(
        f"El puntaje mira solo la primera línea, y en {pct(D['pre'][('l2r', 'es')]['share'], 1)} de las traducciones al español Fast-dLLM v2 escribe primero «Claro, aquí tienes la traducción al español de la frase en inglés:» y traduce en la línea siguiente. Lo que se puntúa es el preámbulo. Con la línea de la traducción, Fast-dLLM v2 queda unos 2 a 3 chrF++ por debajo de Qwen en las dos direcciones por igual: L2R da {num(r[('l2r', 'es')]['chrf_translation_line'])} contra {num(r[('qwen', 'es')]['chrf_translation_line'])} en español y {num(r[('l2r', 'en')]['chrf_translation_line'])} contra {num(r[('qwen', 'en')]['chrf_translation_line'])} en inglés {M}. No hay pérdida específica del español en traducción, salvo con co-reveal k ≥ 2 (sección 6)."
    )
    sec(
        "IFEval: la caída general es del objetivo y la extra del español es en parte estilo",
        "4.3",
        level=2,
        newpage=False,
    )
    ins = D["inst"]
    nc = lambda c, lg: pct(ins[(c, lg, "punctuation:no_comma")]["strict_rate"], 0)  # noqa: E731
    ec = lambda c, lg: pct(ins[(c, lg, "startend:end_checker")]["strict_rate"], 0)  # noqa: E731
    P(
        f"En inglés, Fast-dLLM v2 cae {num(fl(D['sq'][('ifeval', 'en', 'l2r')]['score']) - 100 * fl(D['t39'][('ifeval', 'qwen', 'en')]['score']), 1, True)} pp frente a Qwen; el paper reporta −9,4 en inglés {F}. Lo extra del español se concentra en dos instrucciones: «no uses comas» (L2R {nc('l2r', 'es')} contra Qwen {nc('qwen', 'es')} en español; {nc('l2r', 'en')} contra {nc('qwen', 'en')} en inglés) y «terminá la respuesta con la frase X» ({ec('l2r', 'es')} contra {ec('qwen', 'es')}) {M}. Las dos chocan con el estilo nuevo: despedidas como «Espero que esto te ayude, ¡que tengas un gran día!» después de la respuesta. Sin esas dos instrucciones, la brecha extra queda en {num(D['ifg'][('without no_comma / end_checker', 'l2r')]['G_pp'], 1, True)} pp y no se distingue de 0."
    )


def s5(D):
    sec("Qué sabemos y qué no sobre el modelo", "5", newpage=False)
    nem = D["nem"]
    n_es = sum(int(r["es"]) for r in nem)
    n_tot = sum(int(r["n"]) for r in nem if r["field"] == "input")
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
        "Fuente: arXiv 2509.26328 v1, Tabla 1, p. 6, verificada sobre el texto del PDF. El paper parte de Qwen2.5-7B-Instruct (§3.2, §4.1). Copiada a mano de la fuente, no de un CSV.",
        font=8.6,
    )
    B(
        [
            f"<b>Medido o con fuente.</b> Fast-dLLM v2 es Qwen2.5-7B-Instruct entrenado unos 1.300 M de tokens de LLaMA-Nemotron con un objetivo de difusión por bloques {F}. Ese dataset es casi todo matemática (unos 22 M de muestras) y código (unos 10 M) [fuente: card de HF], y en nuestra muestra {n_es} de {n_tot} registros están en español {M}.",
            f"<b>En inglés el control del paper separa las dos causas:</b> la suba en matemática escolar viene de los datos (next-token prediction con los mismos datos también sube) y la caída en IFEval y en MATH viene del objetivo de difusión (con next-token prediction no cae). Nuestro inglés repite el patrón: MGSM sube {num(fl(D['sq'][('mgsm', 'en', 'l2r')]['score']) - 100 * fl(D['t39'][('mgsm', 'qwen', 'en')]['score']), 1, True)} pp e IFEval cae {num(fl(D['sq'][('ifeval', 'en', 'l2r')]['score']) - 100 * fl(D['t39'][('ifeval', 'qwen', 'en')]['score']), 1, True)} pp {M}.",
            f"<b>En español no se puede separar.</b> El control Nemo-FT no está publicado. Hay tres hipótesis compatibles con lo medido {H}. H-datos: entrenar matemática solo en inglés especializó el razonamiento en inglés y no se transfirió al español, o lo empeoró. H-objetivo: la difusión pega más en el razonamiento difícil (en el paper MATH baja y GSM8K sube), y razonar en español es más difícil para este modelo. H-máscaras: dentro del bloque cada posición ve máscaras a su derecha, lo que podría afectar más al español.",
            f"<b>No es una pérdida general del español:</b> el modelo traduce igual que Qwen en relación a su inglés y razona en español (fidelidad de idioma {num(D['fid'][('mgsm', 'l2r', 'es', 'all')]['lpr'], 2)} en MGSM). La literatura documenta que un ajuste solo en inglés puede borrar la generación en otros idiomas [fuente: Vu et al. 2022, con mT5], pero acá no vemos eso: vemos una asimetría de habilidad. De dónde sale el estilo nuevo en español, con datos sin español, no lo sabemos.",
        ]
    )


def s6(D):
    sec("Qué hace el planner", "6", newpage=False)
    sq = D["sq"]
    mk = lambda r: fl(sq[("mgsm", "es", r)]["score"])  # noqa: E731
    B(
        [
            f"<b>Orden × paralelismo</b> (MGSM español): pasar de k = 1 a threshold, en orden por confianza, cuesta {num(mk('tau') - mk('k1'), 1, True)} pp; pasar de L2R a PARD, de izquierda a derecha, cuesta {num(mk('pard') - mk('l2r'), 1, True)} pp {M}. Paralelizar es mucho más barato de izquierda a derecha. Esta comparación mezcla dos VMs: k = 1 y threshold vienen del checkpoint 1.",
            f"<b>Co-reveal agresivo y español:</b> con la línea de la traducción, el co-reveal con k = 2, 4 y 8 sigue teniendo brecha extra del español en FLORES+ ({num(fc(D, 'translation_line', 'G(k2) = gap(k2) - gap(qwen)')['estimate'], 1, True)}, {num(fc(D, 'translation_line', 'G(k4) = gap(k4) - gap(qwen)')['estimate'], 1, True)} y {num(fc(D, 'translation_line', 'G(k8) = gap(k8) - gap(qwen)')['estimate'], 1, True)} chrF++) {M}. Es el efecto planner × idioma más claro del experimento.",
            f"<b>Integridad del texto</b> (exploratorio, métrica no validada): en todos los ítems donde L2R y PARD divergen, el primer token distinto es uno que PARD reveló junto con su vecino de la izquierda. Cuando ese token es una pieza interna de palabra, la palabra queda rota en {D['fdw']['pard_broken']} de {int(D['fdw']['pard_broken']) + int(D['fdw']['pard_ok'])} casos en FLORES+ español («rechó» por «rechazó», «Estamosamosamos») {M}.",
        ]
    )
    FIG(
        f"{CK4}/plots/fig3-square.png",
        "Cuadrado orden × paralelismo: puntajes (arriba) y palabras rotas (abajo).",
        "k = 1 y threshold: checkpoint 1 (otra VM). FLORES+ con el puntaje oficial. Métrica de palabras rotas no validada.",
        [f"{CK4}/plots/fig3-square.png", f"{TABLES}/square.csv"],
        max_h=12.5 * 28.35,
    )
    P(
        "<b>Lectura:</b> en el punto de operación de PARD, el planner no es la causa del déficit del español en accuracy. Sí importa para la integridad del texto y cuando el paralelismo es agresivo o por confianza. Una regla con la velocidad de PARD y las palabras rotas de L2R sigue siendo un objetivo razonable, pero como línea de calidad de texto, no como arreglo del déficit."
    )


def s7(D):
    sec("Cómo seguir: propuesta concreta", "7", newpage=False)
    P(
        f"<b>Línea principal: lado modelo.</b> El objetivo es localizar qué parte de la adaptación a difusión degrada el razonamiento en español. Los costos de GPU son estimaciones {H} sobre lo medido en el checkpoint 4 (MGSM L2R: 1.480 s de decodificación para 400 muestras en una L4, según <i>COST.md</i>)."
    )
    TAB(
        ["Paso", "Qué responde", "Costo"],
        [
            [
                "1. Corregir la medición: línea de la traducción en FLORES+, IFEval con la sensibilidad de estilo, re-emitir los checkpoints 1 a 4",
                "Que las comparaciones no midan formato",
                "CPU, unos días; es un cambio de spec y lo decide el equipo",
            ],
            [
                "2. MGSM en otros idiomas (por ejemplo francés, alemán y chino) con Qwen y con Fast-dLLM v2 L2R",
                "Si el déficit es del español o de «todo lo que no es inglés»: H-datos predice lo segundo",
                "Unos 12 min de decodificación por celda e idioma, más la carga del modelo",
            ],
            [
                "3. Decodificar los mismos pesos de forma causal (§11 de la preregistración)",
                "Separa el contexto de máscaras (H-máscaras) de los pesos",
                "Un loader causal más unas horas de L4",
            ],
            [
                "4. Otro par de autoregresivo a difusión con datos distintos (por ejemplo Dream 7B, también derivado de Qwen2.5)",
                "Si otra adaptación pierde lo mismo en español (H-objetivo) o no (H-datos)",
                "Unas horas de L4; hay que confirmar los datos de Dream",
            ],
            [
                "5. Control con next-token prediction (Nemo-FT) en un modelo chico",
                "Separa datos de objetivo directamente",
                "Alto: según el apéndice A.1 del paper (no verificado), 64 A100 durante unas 12 h para el 7B; fuera de presupuesto",
            ],
        ],
        [3.6, 3.2, 2.4],
        "Pasos propuestos, en orden.",
        [],
        "Los pasos 2 a 4 se pueden correr con el harness actual. El 5 queda como referencia.",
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
            "Las correcciones de la sección 3 son sensibilidades. La regla del preámbulo y el conteo de despedidas son heurísticas revisadas a ojo, no validadas.",
            "La muestra de LLaMA-Nemotron describe el dataset, no el subconjunto exacto que usó el paper, que no lo dice.",
            "El cuadrado orden × paralelismo mezcla dos VMs; la identidad de tokens entre VMs no está medida.",
            "MGSM tiene 200 ítems por idioma; IFEval_es fue traducido por una sola persona y sus verificadores difieren de los de inglés.",
            "La métrica de palabras rotas no está validada.",
        ]
    )


def main() -> None:
    D = data()
    cover(D)
    s1(D)
    s2(D)
    s3(D)
    s4(D)
    s5(D)
    s6(D)
    s7(D)
    s8(D)
    doc = Doc(
        PDF,
        title="Checkpoint 4: lectura crítica y propuesta",
        author="dllm-planners (Claude Code, para Ciro)",
    )
    doc.multiBuild(done())
    print(f"wrote {PDF.relative_to(HERE.parents[1])} ({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
