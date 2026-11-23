# ruff: noqa: E501
"""Sections of the checkpoint 4 analysis report (Spanish). Numbers come from data.py readers."""

from __future__ import annotations

import re

from data import (
    BENCH,
    CK3_T39,
    CK4,
    LANG,
    MECH,
    PLOTS,
    ROLE,
    TABLES,
    ci,
    est_ci,
    fl,
    num,
    one,
    path,
    pct,
    rows,
)
from pdfkit import para, toc
from reportlab.platypus import PageBreak, Spacer
from story import BOX, FIG, ST, TAB, B, H, M, P, done, mono, sec

CAT = {
    "present": "presente",
    "relevant": "relevante",
    "below δ": "debajo de δ",
    "reverse": "inverso",
    "inconclusive": "inconcluso",
    "differs": "difiere",
}


def cat(s: str) -> str:
    return CAT.get(s, s)


_READINGS = [
    (r"^at least (\S+) (pp|chrF\+\+)$", "al menos {t} {u}"),
    (
        r"^above 0, size not resolved against (\S+) (pp|chrF\+\+)$",
        "> 0; no se resuelve contra {t} {u}",
    ),
    (r"^above 0, below (\S+) (pp|chrF\+\+)$", "entre 0 y {t} {u}"),
    (r"^below (\S+) (pp|chrF\+\+), 0 not excluded$", "< {t} {u}; no excluye 0"),
    (r"^cannot tell 0 from (\S+) (pp|chrF\+\+)$", "no distingue 0 de {t} {u}"),
    (r"^below 0$", "< 0"),
]


def reading(s: str) -> str:
    """§5 `threshold_reading`, in Spanish (unknown strings are returned unchanged)."""
    for pat, out in _READINGS:
        m = re.match(pat, s)
        if m:
            t, u = (m.groups() + ("", ""))[:2]
            return out.format(t=num(t, 0) if t else "", u=u)
    return s


def S(table, scope, q):
    return one(f"{TABLES}/{table}.csv", scope=scope, question=q)


def sq(bench, lang, role):
    return one(f"{TABLES}/square.csv", benchmark=bench, lang=lang, role=role)


def t39(bench, cell, lang):
    return one(CK3_T39, benchmark=bench, cell=cell, lang=lang)


def unit_of(bench):
    return "chrF++" if bench == "flores" else "pp"


def score_txt(bench, v, d=None):
    if bench == "flores":
        return num(v, 2 if d is None else d)
    return num(v, 1 if d is None else d)


# --------------------------------------------------------------------------- cover


def cover():
    ST.append(Spacer(1, 40))
    ST.append(para("Checkpoint 4 del experimento de comparación", "title"))
    ST.append(
        para(
            "Planner vs modelo con los mismos pesos: L2R (threshold-prefix τ = 1,0) contra PARD (τ = 0,9) en Fast-dLLM v2 7B, español e inglés",
            "subtitle",
        )
    )
    ST.append(
        para(
            "Análisis de resultados, pregunta por pregunta · issue #27 · 2026-11-21",
            "subtitle",
        )
    )
    ST.append(Spacer(1, 14))
    BOX(
        "Cómo leer este reporte",
        [
            f"<b>Etiquetas.</b> {M}: lo midió el proyecto (archivo citado debajo de cada tabla o figura). {H}: expectativa o interpretación sin verificar. Los números de papers se citan como los reporta la preregistración, no como resultados propios.",
            "<b>Nada de esto lo revisó una persona.</b> Los números salen de scripts y del worker autónomo. Las lecturas en prosa son de Claude Code y quedan para que las discutan el equipo y el profesor.",
            "<b>Reglas fijadas antes de correr</b> (preregistración §6). Ningún resultado elige la dirección del proyecto. Un efecto «presente» pero no «relevante» no es evidencia de 2 a 3 puntos. G(L2R) se escribe siempre como «lo que queda respecto de L2R» (pesos, objetivo de difusión y contexto de máscaras juntos), nunca como «la parte del modelo». L2R es una referencia, no un techo demostrado.",
            "<b>Palabras rotas:</b> la métrica (<i>broken_words@2</i>, detector det2, Zipf τ 1,5) no tiene validación humana (tabla 36 pendiente). Sirve para describir, no decide nada sola.",
            "<b>Qué es preregistrado y qué no.</b> Las secciones 3 a 7 salen del análisis preregistrado (<i>scripts/checkpoint4.py</i>, bootstrap pareado, 10.000 resamples, semilla 0). Forwards por palabra, fidelidad de idioma, la inspección de truncados y el mecanismo (sección 12) son descriptivos o exploratorios y se marcan así.",
        ],
    )
    ST.append(PageBreak())
    ST.append(para("Índice", "h1"))
    ST.append(toc())


# --------------------------------------------------------------------------- 1 summary


def summary():
    sec("Resumen", "1")
    fq1, fq2 = S("scores", "flores", "Q1"), S("scores", "flores", "Q2")
    pq1, pq2 = S("scores", "mgsm+ifeval", "Q1"), S("scores", "mgsm+ifeval", "Q2")
    fr = rows(f"{TABLES}/flores_reading.csv")[0]
    dm, dp = (
        one(f"{TABLES}/decomposition.csv", scope="mgsm"),
        one(f"{TABLES}/decomposition.csv", scope="mgsm+ifeval"),
    )
    df = one(f"{TABLES}/decomposition.csv", scope="flores")
    wf = S("word_breaks", "flores", "Q1")
    P(
        "El checkpoint 4 fija los pesos (Fast-dLLM v2 7B) y cambia solo el planner: PARD (τ = 0,9), que revela en paralelo un prefijo de posiciones de izquierda a derecha, contra L2R, la misma regla con τ = 1,0, que revela un token por paso, siempre el de más a la izquierda. La pregunta es cuánto del déficit extra del español viene de revelar en paralelo y cuánto queda aunque se decodifique de a un token de izquierda a derecha."
    )
    hdr = ["Pregunta", "Qué dicen los datos", "Qué no dicen"]
    body = [
        [
            "<b>Q1.</b> ¿Cuánto le cuesta PARD al español frente a L2R?",
            f"En traducción (FLORES+, el único test) L2R le gana a PARD por {est_ci(fq1)} chrF++: <b>{cat(fq1['category'])}</b>, no relevante (no llega a 1 chrF++). En accuracy (MGSM + IFEval) la estimación es {est_ci(pq1)} pp: {reading(pq1['threshold_reading'])}.",
            "Si el costo en accuracy llega a 2 pp: el diseño no tiene potencia para eso (preregistración §4).",
        ],
        [
            "<b>Q2.</b> ¿Le cuesta más al español que al inglés?",
            f"FLORES+: {est_ci(fq2)} chrF++, <b>{cat(fq2['category'])}</b>. MGSM + IFEval: {est_ci(pq2)} pp, {reading(pq2['threshold_reading'])}.",
            "Que la diferencia sea por fertilidad: Q2 compara idiomas, no tokens por palabra.",
        ],
        [
            "<b>Lectura 1</b> (§6): ¿el costo existe en traducción?",
            f"Fila {fr['row']}: existe un costo en la traducción al español; no se muestra que llegue a 1 chrF++.",
            "Nada sobre 2 o 3 puntos de accuracy.",
        ],
        [
            "<b>Lectura 3:</b> ¿cuánto paraleliza PARD?",
            f"Tokens por forward de PARD: MGSM {num(one(f'{TABLES}/dose.csv', benchmark='mgsm', lang='es')['tokens_per_forward_pard'])} (es) y {num(one(f'{TABLES}/dose.csv', benchmark='mgsm', lang='en')['tokens_per_forward_pard'])} (en); FLORES+ {num(one(f'{TABLES}/dose.csv', benchmark='flores', lang='es')['tokens_per_forward_pard'])} y {num(one(f'{TABLES}/dose.csv', benchmark='flores', lang='en')['tokens_per_forward_pard'])}. FLORES+ es donde menos paraleliza.",
            "Un margen chico en FLORES+ dice poco sobre MGSM e IFEval.",
        ],
        [
            "<b>Lectura 4:</b> ¿qué parte del déficit extra del español es la interacción?",
            f"MGSM: G(PARD) = {est_ci(dm, 1, 'g_pard', 'g_pard_ci95_low', 'g_pard_ci95_high')} pp, de los que la interacción es {est_ci(dm, 1, 'interaction', 'interaction_ci95_low', 'interaction_ci95_high')} y lo que queda respecto de L2R {est_ci(dm, 1, 'g_l2r', 'g_l2r_ci95_low', 'g_l2r_ci95_high')}. Proporción I / G(PARD): {est_ci(dp, 2, 'share', 'share_ci95_low', 'share_ci95_high')} (MGSM + IFEval) y {est_ci(df, 2, 'share', 'share_ci95_low', 'share_ci95_high')} (FLORES+).",
            "Que lo que queda sea «el modelo»: mezcla pesos, objetivo de difusión y contexto de máscaras.",
        ],
        [
            "<b>Calidad de texto</b> (secundaria)",
            f"PARD rompe más palabras que L2R en español en los tres benchmarks; en FLORES+ (test secundario) {est_ci(wf, 2)} por 100 palabras, <b>{cat(wf['category'])}</b> y por encima de δ = 0,25. En inglés la diferencia es casi nula. Se activa la fila extra de la §6.",
            "Que sea un problema real de legibilidad: la métrica no está validada.",
        ],
    ]
    TAB(
        hdr,
        body,
        [2.3, 4.6, 2.6],
        "Las preguntas preregistradas en una tabla.",
        [
            f"{TABLES}/scores.csv",
            f"{TABLES}/flores_reading.csv",
            f"{TABLES}/dose.csv",
            f"{TABLES}/decomposition.csv",
            f"{TABLES}/word_breaks.csv",
        ],
        font=8.2,
    )
    P(
        f"<b>Lectura corta</b> {H}: con los mismos pesos, pasar de PARD a L2R mejora poco el español. La mejora es medible en traducción, pero chica frente al umbral, y no se resuelve en accuracy. En MGSM e IFEval, la mayor parte del déficit extra del español frente a Qwen sigue ahí con L2R. En cambio, el <b>orden</b> importa mucho: en el cuadrado orden × paralelismo (sección 8), revelar por confianza rompe muchas más palabras que revelar de izquierda a derecha, incluso de a un token por paso, y paralelizar por confianza cuesta mucha más accuracy que paralelizar de izquierda a derecha. Esas comparaciones mezclan dos VMs y no son tests preregistrados."
    )
    flc = {
        r["contrast"]: r
        for r in rows(f"{CK4}/analysis/flores/contrasts.csv")
        if r["subset"] == "no preamble in any cell"
    }
    fla = {
        r["contrast"]: r
        for r in rows(f"{CK4}/analysis/flores/contrasts.csv")
        if r["subset"] == "all pairs"
    }
    pre_l2r = one(f"{CK4}/analysis/flores/preambles.csv", cell="l2r", lang="es")
    BOX(
        "Hallazgo no preregistrado: el puntaje de FLORES+ castiga un preámbulo",
        [
            f"En FLORES+ español, {pct(pre_l2r['share'], 1)} de las salidas de L2R y de PARD empiezan con «Claro, aquí tienes la traducción…:», salto de línea, y recién ahí la traducción. El puntaje toma solo la primera línea, así que puntúa el preámbulo. Sin los pares donde alguna celda hace eso, Q1 y Q2 casi no cambian, pero el déficit extra del español frente a Qwen en traducción, G(L2R), pasa de {num(fla['G(L2R)']['estimate'], 2, True)} a {num(flc['G(L2R)']['estimate'], 2, True)} chrF++ {ci(flc['G(L2R)']['ci95_low'], flc['G(L2R)']['ci95_high'])}. Además, k = 1 deja de ganarle a L2R en español. Sección 9.1 {M}; la detección de preámbulos es una heurística.",
            "Esto toca también a los resultados de FLORES+ de los checkpoints 1 a 3, que usan el mismo puntaje. No se revisaron acá.",
        ],
    )


# --------------------------------------------------------------------------- 2 setup


def setup():
    sec("Qué se corrió y con qué controles", "2")
    P(
        f"Cinco celdas nuevas en la VM <i>fs-l4</i> (GCP, NVIDIA L4, bf16, batch 16, greedy, bloque 32, sub-bloque 8), corridas por el worker autónomo el 2026-11-21 desde el commit {mono('2bb1f98')} (specs en {mono('add67c9')}), en 4,33 L4-horas de GPU según <i>COST.md</i> {M}. Todas decodificaron todos los ítems principales: MGSM 200 pares, FLORES+ 962 pares, IFEval 491 pares, cada par en español e inglés."
    )
    hdr = ["Benchmark", "L2R (τ = 1,0)", "PARD (τ = 0,9)", "Referencias reutilizadas"]
    body = [
        [
            "MGSM",
            "nueva (cp4)",
            "réplica nueva (cp4); se usa la del cp3, idéntica",
            "k = 1 y threshold (cp1); Qwen AR (cp3)",
        ],
        ["FLORES+", "nueva (cp4)", "nueva (cp4)", "k = 1 y threshold (cp1); Qwen AR (cp3)"],
        [
            "IFEval",
            "nueva (cp4)",
            "del cp3 (regla de la §7)",
            "k = 1 y threshold (cp1); Qwen AR (cp3)",
        ],
    ]
    TAB(
        hdr,
        body,
        [1.4, 1.8, 3.2, 3.2],
        "Celdas del checkpoint 4 y de dónde sale cada comparación.",
        [f"{CK4}/RESULT.md"],
    )
    nc = rows(f"{TABLES}/negative_control.csv")
    zero = all(
        abs(fl(r["estimate"])) < 1e-12
        and abs(fl(r["ci95_low"])) < 1e-12
        and abs(fl(r["ci95_high"])) < 1e-12
        for r in nc
    )
    P(
        f"<b>Control negativo.</b> La réplica de PARD en MGSM dio los mismos tokens que la corrida del cp3 en los 400 ítems (200 por idioma) {M}. Por eso la diferencia réplica − cp3 es exactamente 0 en puntaje y en palabras rotas ({'0 en todas las filas' if zero else 'ver tabla'}), y por la regla de la §7 IFEval usa el PARD del cp3."
    )
    P(
        f"<b>Advertencia sobre las VMs.</b> El cp3 también corrió en <i>fs-l4</i>, así que el 400/400 muestra reproducibilidad <b>en la misma máquina</b>, no entre VMs, que era lo que la §7 quería medir. Para Q1, Q2, la dosis y la descomposición no importa: L2R y PARD corrieron siempre en <i>fs-l4</i>. Sí importa para el cuadrado orden × paralelismo (sección 8): k = 1 y threshold vienen del cp1, que corrió en la VM de Ciro, con identidad entre VMs sin medir {H}."
    )


# --------------------------------------------------------------------------- 3 Q1 Q2


def q1q2():
    sec("Q1 y Q2 en puntajes (lecturas 1 y 2)", "3")
    P(
        "Convención de signo (§3): positivo quiere decir que PARD deja calidad sobre la mesa. Q1 = puntaje en español de L2R menos el de PARD. Q2 = Q1 en español menos Q1 en inglés (la interacción). Solo FLORES+ es test; en MGSM e IFEval son estimaciones, porque el diseño no detecta efectos de 2 a 3 pp (§4)."
    )
    hdr = ["Alcance", "Pregunta", "Estimación [IC95]", "IC90", "n", "Categoría", "Contra el umbral"]
    body = []
    for scope in ["flores", "mgsm", "ifeval", "mgsm+ifeval"]:
        for q in ["Q1", "Q2"]:
            r = S("scores", scope, q)
            u = "chrF++" if scope == "flores" else "pp"
            body.append(
                [
                    BENCH[scope] + (" (test)" if scope == "flores" else ""),
                    q,
                    f"{est_ci(r)} {u}",
                    ci(r["ci90_low"], r["ci90_high"]),
                    r["n_items"],
                    cat(r["category"]),
                    reading(r["threshold_reading"]),
                ]
            )
    TAB(
        hdr,
        body,
        [1.6, 0.8, 2.6, 1.6, 0.6, 1.3, 2.4],
        "Q1 y Q2 en puntajes (FLORES+: chrF++ de corpus; MGSM: exact match; IFEval: prompt-level strict).",
        [f"{TABLES}/scores.csv"],
        "Bootstrap pareado por ítem (es y en del mismo par se sortean juntos), 10.000 resamples, semilla 0; en FLORES+ el chrF++ de corpus se recalcula en cada resample. Categoría con precedencia «efecto primero» (§5). En accuracy se lee la última columna y no «debajo de δ», porque δ = 5 pp es mayor que el umbral de 2 pp.",
        group_rows=(2, 4, 6),
        font=8.0,
    )
    FIG(
        f"{PLOTS}/fig1-forest.png",
        "Lecturas 1 y 2: Q1 y Q2 por benchmark con IC95, umbral de relevancia y banda ±δ.",
        "FLORES+ es el benchmark testeado. Panel de palabras rotas: métrica no validada.",
        [f"{PLOTS}/fig1-forest.png", f"{TABLES}/scores.csv", f"{TABLES}/word_breaks.csv"],
    )
    fq1, fq2 = S("scores", "flores", "Q1"), S("scores", "flores", "Q2")
    pq1, pq2 = S("scores", "mgsm+ifeval", "Q1"), S("scores", "mgsm+ifeval", "Q2")
    sec("Lectura 1: ¿existe el costo en traducción?", "3.1", level=2)
    P(
        f"Q1 en FLORES+ es {est_ci(fq1)} chrF++ (IC90 {ci(fq1['ci90_low'], fq1['ci90_high'])}): el intervalo excluye 0 y queda entero debajo de 1 chrF++. Q2 es {est_ci(fq2)}: el costo es mayor en español que en inglés. Ambas son «presentes» y no «relevantes». En la tabla de la §6 eso es la <b>fila 3</b>: «existe un costo en la traducción al español; no se muestra que llegue a 1 chrF++» {M}."
    )
    P(
        f"Para escala {H}: según la §5, 1 chrF++ es más o menos la mitad del déficit extra del español en FLORES+ con k = 1 (2,1 chrF++, medido antes con preámbulos incluidos; ver sección 9.1). El costo medido ({num(fq1['estimate'])}) es del orden de una quinta parte de ese déficit."
    )
    sec("Lectura 2: ¿de qué tamaño es en accuracy?", "3.2", level=2)
    P(
        f"En MGSM + IFEval combinados, Q1 = {est_ci(pq1)} pp y Q2 = {est_ci(pq2)} pp: los dos intervalos contienen 0 y 2 pp, así que «no distinguen 0 de 2 pp», como anticipaba la §4. Las estimaciones puntuales (+{num(pq1['estimate'], 1)} y +{num(pq2['estimate'], 1)} pp) quedan cerca de lo que predijeron los forecasters (cerca de +2 pp en IFEval, §9) pero por debajo."
    )
    P(
        f"Una lectura descriptiva del intervalo, que no es un test preregistrado: el IC95 combinado de Q1 termina en +{num(pq1['ci95_high'])} pp, así que un costo de PARD de 3 pp en español queda fuera del intervalo; 2 pp queda adentro. Para Q2 el límite es +{num(pq2['ci95_high'])} pp. Con la potencia de este diseño (§4: 18 a 30 % para 2 pp en IFEval) esto no descarta efectos chicos {H}."
    )


# --------------------------------------------------------------------------- 4 dose


def dose():
    sec("Lectura 3: cuánto paraleliza PARD", "4")
    hdr = [
        "Benchmark",
        "Idioma",
        "Pares",
        "Tokens/forward L2R",
        "Tokens/forward PARD",
        "Misma salida (cota sup.)",
    ]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            r = one(f"{TABLES}/dose.csv", benchmark=b, lang=lang)
            body.append(
                [
                    BENCH[b],
                    LANG[lang],
                    r["n_pairs"],
                    num(r["tokens_per_forward_l2r"]),
                    num(r["tokens_per_forward_pard"]),
                    pct(r["share_same_output_proxy"], 1),
                ]
            )
    TAB(
        hdr,
        body,
        [1.4, 1.0, 0.7, 1.6, 1.6, 1.8],
        "Dosis: tokens de contenido por forward de contenido, y la proporción de pares con mismas estadísticas de puntaje y largo (cota superior de la identidad de tokens).",
        [f"{TABLES}/dose.csv"],
        "La identidad de tokens exacta, desde los run dirs, está en la sección 12 (mecanismo).",
        group_rows=(2, 4),
    )
    me, men = (
        one(f"{TABLES}/dose.csv", benchmark="mgsm", lang="es"),
        one(f"{TABLES}/dose.csv", benchmark="mgsm", lang="en"),
    )
    fe, fen = (
        one(f"{TABLES}/dose.csv", benchmark="flores", lang="es"),
        one(f"{TABLES}/dose.csv", benchmark="flores", lang="en"),
    )
    P(
        f"PARD paraleliza menos en español que en inglés en MGSM ({num(me['tokens_per_forward_pard'])} vs {num(men['tokens_per_forward_pard'])} tokens por forward) y en FLORES+ ({num(fe['tokens_per_forward_pard'])} vs {num(fen['tokens_per_forward_pard'])}); en IFEval quedan parejos {M}. FLORES+ es donde menos paraleliza: por eso el test en traducción mide un efecto de poca dosis. Un margen chico ahí no dice mucho sobre MGSM o IFEval, donde PARD revela más tokens por paso (§6, lectura 3)."
    )
    P(
        f"La cota superior de salidas iguales es mucho más baja en español que en inglés: en MGSM, como mucho {pct(me['share_same_output_proxy'], 0)} de los ítems en español dan la misma salida con L2R y con PARD, contra {pct(men['share_same_output_proxy'], 0)} en inglés {M}. En español los dos planners divergen en casi todos los ítems; aun así, el puntaje casi no cambia (sección 3)."
    )


# --------------------------------------------------------------------------- 5 decomposition


def decomposition():
    sec("Lectura 4: descomposición del déficit extra del español", "5")
    P(
        "G(X) = (en − es) de X − (en − es) de Qwen2.5-7B AR: cuánto más grande es la brecha entre idiomas con el planner X que con el modelo AR del que parte Fast-dLLM v2. La identidad G(PARD) = I + G(L2R) es exacta, con I = Q2. G(L2R) es <b>lo que queda respecto de L2R</b>: pesos, objetivo de difusión y contexto de máscaras juntos, que este diseño no separa (§3, §11)."
    )
    hdr = ["Alcance", "n", "G(PARD)", "G(L2R)", "I = Q2", "I / G(PARD)"]
    body = []
    for s in ["mgsm", "flores", "ifeval", "mgsm+ifeval"]:
        r = one(f"{TABLES}/decomposition.csv", scope=s)
        d = 2 if s == "flores" else 1
        body.append(
            [
                BENCH[s],
                r["n_items"],
                f"{num(r['g_pard'], d, True)} {ci(r['g_pard_ci95_low'], r['g_pard_ci95_high'], d)}",
                f"{num(r['g_l2r'], d, True)} {ci(r['g_l2r_ci95_low'], r['g_l2r_ci95_high'], d)}",
                f"{num(r['interaction'], d, True)} {ci(r['interaction_ci95_low'], r['interaction_ci95_high'], d)}",
                f"{num(r['share'], 2, True)} {ci(r['share_ci95_low'], r['share_ci95_high'], 2)}",
            ]
        )
    TAB(
        hdr,
        body,
        [1.5, 0.6, 2.3, 2.3, 2.1, 2.1],
        "Descomposición G(PARD) = I + G(L2R), con IC95 (pp; FLORES+ en chrF++).",
        [f"{TABLES}/decomposition.csv"],
        "Identidad verificada en cada fila (brecha 0 o error de redondeo de 1e-14).",
    )
    FIG(
        f"{PLOTS}/fig2-decomposition.png",
        "Lectura 4: G(PARD) partido en la interacción y en lo que queda respecto de L2R.",
        "",
        [f"{PLOTS}/fig2-decomposition.png", f"{TABLES}/decomposition.csv"],
    )
    dp = one(f"{TABLES}/decomposition.csv", scope="mgsm+ifeval")
    df = one(f"{TABLES}/decomposition.csv", scope="flores")
    P(
        f"En los tres benchmarks, con los datos preregistrados, la mayor parte del déficit extra del español sigue presente con L2R {M}. La interacción explica {pct(dp['share'], 0)} en MGSM + IFEval (IC95 {ci(fl(dp['share_ci95_low']) * 100, fl(dp['share_ci95_high']) * 100, 0)} %) y {pct(df['share'], 0)} en FLORES+ (IC95 {ci(fl(df['share_ci95_low']) * 100, fl(df['share_ci95_high']) * 100, 0)} %). Con el límite superior del intervalo combinado, la interacción no llega a {pct(dp['share_ci95_high'], 0)} del déficit. En FLORES+ hay que leerlo con cuidado: sin los pares donde se puntúa un preámbulo, el G de FLORES+ ya no se distingue de 0 (sección 9.1), así que la proporción ahí queda indefinida. Esto no dice qué hay en lo que queda: en MGSM e IFEval, decodificar de izquierda a derecha con estos pesos sigue dejando al español peor parado frente a Qwen. La continuación natural, que la §11 deja condicionada a la decisión del equipo, es separar pesos de contexto de máscaras decodificando los mismos pesos de forma causal {H}."
    )


# --------------------------------------------------------------------------- 6 sensitivities


def sensitivities():
    sec("Sensibilidades", "6")
    hdr = ["Sensibilidad", "Alcance", "Pregunta", "Estimación [IC95]", "n", "Contra el umbral"]
    body = []
    for name, table, scopes in [
        ("Sin pares que llegan al cap", "truncation_sensitivity", ["flores", "mgsm", "ifeval"]),
        ("IFEval sin instrucciones de idioma", "ifeval_sensitivity", ["ifeval", "mgsm+ifeval"]),
    ]:
        for s in scopes:
            for q in ["Q1", "Q2"]:
                r = one(f"{TABLES}/{table}.csv", scope=s, question=q)
                u = "chrF++" if s == "flores" else "pp"
                body.append(
                    [
                        name,
                        BENCH[s],
                        q,
                        f"{est_ci(r)} {u}",
                        r["n_items"],
                        reading(r["threshold_reading"]),
                    ]
                )
    TAB(
        hdr,
        body,
        [2.4, 1.5, 0.8, 2.6, 0.6, 2.4],
        "Sensibilidades de Q1 y Q2 en puntajes (§5).",
        [f"{TABLES}/truncation_sensitivity.csv", f"{TABLES}/ifeval_sensitivity.csv"],
        group_rows=(6,),
        font=8.0,
    )
    lo = [one(f"{TABLES}/logodds_sensitivity.csv", scope=s) for s in ["mgsm", "ifeval"]]
    P(
        f"<b>Escala log-odds</b> (Q2): MGSM {num(lo[0]['log_odds'], 3, True)} {ci(lo[0]['ci95_low'], lo[0]['ci95_high'], 3)}, IFEval {num(lo[1]['log_odds'], 3, True)} {ci(lo[1]['ci95_low'], lo[1]['ci95_high'], 3)}; el signo coincide con el de la escala en pp en los dos ({'sí' if lo[0]['same_sign'] == 'true' and lo[1]['same_sign'] == 'true' else 'no'}) {M}. Ninguna sensibilidad cambia la lectura: FLORES+ sigue presente y por debajo de 1 chrF++, y en accuracy los intervalos siguen sin distinguir 0 de 2 pp. Sin los ítems truncados, Q1 en MGSM e IFEval baja a casi 0."
    )


# --------------------------------------------------------------------------- 7 word breaks


def word_breaks():
    sec("Calidad de texto en español: palabras rotas", "7")
    P(
        "Palabras rotas = palabras inexistentes (<i>non_word</i>) más empalmes (<i>splice</i>) por 100 palabras, detector det2, umbral Zipf 1,5, con la exclusión de los 28 pares de IFEval que piden otro idioma. Para palabras rotas el margen es PARD − L2R, así que positivo sigue siendo «PARD peor». δ = 0,25 por 100 palabras. Solo FLORES+ es test (secundario). <b>Métrica no validada.</b>"
    )
    hdr = [
        "Alcance",
        "Pregunta",
        "Estimación [IC95]",
        "IC90",
        "n",
        "Efecto primero",
        "Regla «no primero»",
    ]
    body = []
    for s in ["flores", "mgsm", "ifeval"]:
        for q in ["Q1", "Q2"]:
            r = S("word_breaks", s, q)
            body.append(
                [
                    BENCH[s] + (" (test)" if s == "flores" else ""),
                    q,
                    est_ci(r, 3),
                    ci(r["ci90_low"], r["ci90_high"], 3),
                    r["n_items"],
                    cat(r["category"]),
                    r["label_no_first"]
                    .replace("effect below δ", "efecto menor que δ")
                    .replace("yes", "sí"),
                ]
            )
    TAB(
        hdr,
        body,
        [1.6, 0.8, 2.4, 1.8, 0.6, 1.4, 1.9],
        "Q1 y Q2 en palabras rotas por 100 palabras (PARD − L2R).",
        [f"{TABLES}/word_breaks.csv"],
        group_rows=(2, 4),
        font=8.0,
    )
    hdr = ["Benchmark", "Qwen AR", "k = 1", "threshold", "PARD", "L2R"]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            q = t39(b, "qwen", lang)
            body.append(
                [
                    f"{BENCH[b]} {lang}",
                    num(q["wb_per_100"], 3),
                    num(sq(b, lang, "k1")["word_breaks_per_100"], 3),
                    num(sq(b, lang, "tau")["word_breaks_per_100"], 3),
                    num(sq(b, lang, "pard")["word_breaks_per_100"], 3),
                    num(sq(b, lang, "l2r")["word_breaks_per_100"], 3),
                ]
            )
    TAB(
        hdr,
        body,
        [1.6, 1.2, 1.2, 1.2, 1.2, 1.2],
        "Palabras rotas por 100 palabras por celda (descriptivo, sin intervalo).",
        [f"{TABLES}/square.csv", CK3_T39],
        "k = 1 y threshold: cp1 (otra VM). Qwen, PARD MGSM e IFEval: cp3. L2R y PARD FLORES+: cp4.",
        group_rows=(2, 4),
    )
    wf = S("word_breaks", "flores", "Q1")
    P(
        f"En español PARD rompe más palabras que L2R en los tres benchmarks {M}. En FLORES+ la diferencia es {est_ci(wf, 2)} por 100 palabras, con el IC90 entero por encima de δ = 0,25, así que es presente y además no es «debajo de δ» con ninguna de las dos reglas. Q2 es casi del mismo tamaño que Q1: en inglés la diferencia es casi nula. Por eso se activa la fila extra de la §6: el planner afecta la calidad del texto en español aunque el puntaje casi no se mueva, y una regla con la velocidad de PARD y la tasa de palabras rotas de L2R pasa a ser un objetivo candidato, sujeto a validar la métrica."
    )
    mq, ml = t39("mgsm", "qwen", "es"), sq("mgsm", "es", "l2r")
    fq_, fl_ = t39("flores", "qwen", "es"), sq("flores", "es", "l2r")
    P(
        f"Contra el ancla AR: en español, L2R queda al nivel de Qwen en MGSM ({num(ml['word_breaks_per_100'], 3)} vs {num(mq['wb_per_100'], 3)}) y en FLORES+ ({num(fl_['word_breaks_per_100'], 3)} vs {num(fq_['wb_per_100'], 3)}), y por encima en IFEval {M}. Las celdas de orden por confianza (k = 1 y threshold) rompen muchas más palabras que cualquier celda de izquierda a derecha, incluso k = 1, que revela un token por paso. El orden pesa más que el paralelismo en esta métrica (sección 8) {H}: la comparación mezcla dos VMs y la métrica no está validada."
    )


# --------------------------------------------------------------------------- 8 square


def square():
    sec("Cuadrado orden × paralelismo", "8")
    P(
        f"Las cuatro esquinas: orden por confianza (k = 1, threshold τ = 0,9) y orden de izquierda a derecha (L2R, PARD), de a un token por paso o adaptativo. Es descriptivo (§3). k = 1 y threshold vienen del cp1, que corrió en otra VM, así que cada diferencia entre filas puede incluir la máquina {H}."
    )
    hdr = [
        "Benchmark",
        "Idioma",
        "k = 1",
        "threshold",
        "Δ adaptativo (confianza)",
        "L2R",
        "PARD",
        "Δ adaptativo (izq. a der.)",
    ]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            k1, tau, l2r, pard = (fl(sq(b, lang, r)["score"]) for r in ["k1", "tau", "l2r", "pard"])
            d = 2 if b == "flores" else 1
            body.append(
                [
                    BENCH[b],
                    LANG[lang],
                    num(k1, d),
                    num(tau, d),
                    num(tau - k1, d, True),
                    num(l2r, d),
                    num(pard, d),
                    num(pard - l2r, d, True),
                ]
            )
    TAB(
        hdr,
        body,
        [1.3, 1.0, 1.0, 1.0, 1.6, 1.0, 1.0, 1.6],
        "Puntajes de las cuatro esquinas (pp; FLORES+ en chrF++) y lo que cuesta pasar a adaptativo en cada orden.",
        [f"{TABLES}/square.csv"],
        group_rows=(2, 4),
        font=8.2,
    )
    FIG(
        f"{PLOTS}/fig3-square.png",
        "Cuadrado orden × paralelismo: puntajes (arriba) y palabras rotas (abajo).",
        "k = 1 y threshold: cp1 (otra VM). Métrica de palabras rotas no validada.",
        [f"{PLOTS}/fig3-square.png", f"{TABLES}/square.csv"],
    )
    me = {r: fl(sq("mgsm", "es", r)["score"]) for r in ["k1", "tau", "l2r", "pard"]}
    fe = {r: fl(sq("flores", "es", r)["score"]) for r in ["k1", "tau", "l2r", "pard"]}
    P(
        f"<b>Paralelizar cuesta mucho más en orden por confianza.</b> En MGSM español, pasar de k = 1 a threshold cuesta {num(me['tau'] - me['k1'], 1, True)} pp; pasar de L2R a PARD, {num(me['pard'] - me['l2r'], 1, True)} pp {M}. El mismo patrón aparece en inglés y en IFEval. Encaja con lo que la preregistración cita de Makarov et al. en inglés (§2), con otra ventana."
    )
    P(
        f"<b>El orden a un token por paso no favorece siempre a L2R.</b> En MGSM e IFEval, L2R le gana a k = 1 en los dos idiomas. En FLORES+ español, k = 1 da {num(fe['k1'])} chrF++ contra {num(fe['l2r'])} de L2R {M}, aunque L2R rompe muchas menos palabras. La explicación está en las salidas crudas (sección 9.1): de izquierda a derecha, el modelo escribe en español el doble de preámbulos («Claro, aquí tienes la traducción…:» y la traducción en la línea siguiente), y el puntaje de FLORES+ solo mira la primera línea. Sin los pares con preámbulo, L2R le gana a k = 1 también en FLORES+ español {M}."
    )


# --------------------------------------------------------------------------- 10 lengths / benchmarks


def L(b, role, lang):
    return one(f"{TABLES}/lengths.csv", benchmark=b, role=role, lang=lang)


def benchmarks():
    sec("Diferencias entre benchmarks", "10")
    hdr = ["Benchmark", "Idioma", "Qwen AR", "L2R", "PARD", "Brecha en − es: Qwen", "L2R", "PARD"]
    body = []
    gaps = {}
    for b in ["mgsm", "flores", "ifeval"]:
        q = {
            lang: fl(t39(b, "qwen", lang)["score"]) * (1 if b == "flores" else 100)
            for lang in ["es", "en"]
        }
        lv = {lang: fl(sq(b, lang, "l2r")["score"]) for lang in ["es", "en"]}
        pv = {lang: fl(sq(b, lang, "pard")["score"]) for lang in ["es", "en"]}
        gaps[b] = (q["en"] - q["es"], lv["en"] - lv["es"], pv["en"] - pv["es"])
        d = 2 if b == "flores" else 1
        for lang in ["es", "en"]:
            body.append(
                [
                    BENCH[b],
                    LANG[lang],
                    num(q[lang], d),
                    num(lv[lang], d),
                    num(pv[lang], d),
                    num(gaps[b][0], d, True) if lang == "es" else "",
                    num(gaps[b][1], d, True) if lang == "es" else "",
                    num(gaps[b][2], d, True) if lang == "es" else "",
                ]
            )
    TAB(
        hdr,
        body,
        [1.3, 1.0, 1.1, 1.0, 1.0, 1.7, 1.0, 1.0],
        "Puntajes por idioma y brecha inglés − español (pp; FLORES+ en chrF++).",
        [f"{TABLES}/square.csv", CK3_T39],
        group_rows=(2, 4),
    )
    P(
        f"La brecha entre idiomas de Fast-dLLM v2 es mucho mayor que la de Qwen en MGSM ({num(gaps['mgsm'][1], 1)} pp con L2R contra {num(gaps['mgsm'][0], 1)} con Qwen) y en FLORES+, y la de IFEval queda en el medio {M}. En los tres, L2R y PARD dan brechas parecidas: pasar a L2R no la cierra."
    )
    hdr = ["Benchmark", "Celda", "Idioma", "Tokens generados", "Palabras", "Truncadas"]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for role in ["qwen", "k1", "l2r", "pard"]:
            for lang in ["es", "en"]:
                r = one(f"{TABLES}/lengths.csv", benchmark=b, role=role, lang=lang)
                body.append(
                    [
                        BENCH[b],
                        ROLE[role],
                        LANG[lang],
                        num(r["mean_n_generated"], 1),
                        num(r["mean_out_words"], 1),
                        pct(r["share_truncated"], 1),
                    ]
                )
    TAB(
        hdr,
        body,
        [1.3, 2.0, 1.0, 1.4, 1.2, 1.2],
        "Longitud de las salidas y proporción que llega al cap de tokens (medias por ítem).",
        [f"{TABLES}/lengths.csv"],
        "Caps: MGSM 512, FLORES+ 128, IFEval 1280 tokens.",
        group_rows=(8, 16),
        font=7.8,
    )
    P(
        f"Cada benchmark mide algo distinto: FLORES+ son oraciones cortas (unas {num(L('flores', 'l2r', 'es')['mean_out_words'], 0)} palabras con L2R en español) donde PARD casi no paraleliza; MGSM son cadenas de razonamiento (unas {num(L('mgsm', 'l2r', 'es')['mean_out_words'], 0)} palabras) con un número al final; IFEval son respuestas largas (unas {num(L('ifeval', 'l2r', 'es')['mean_out_words'], 0)} palabras) con restricciones de formato. Las salidas de Fast-dLLM v2 son más largas que las de Qwen en IFEval y llegan al cap mucho más seguido, sobre todo en español ({pct(L('ifeval', 'l2r', 'es')['share_truncated'], 1)} con L2R contra {pct(L('ifeval', 'qwen', 'es')['share_truncated'], 1)} de Qwen). Por eso la §5 pide la sensibilidad sin truncados (sección 6). En FLORES+, la brecha de Fast-dLLM v2 cae al nivel de la de Qwen sin los pares con preámbulo (sección 9.1)."
    )


# --------------------------------------------------------------------------- 13 implications


def implications():
    sec("Qué responde el checkpoint y qué preguntas abre", "13")
    P(
        "Esta sección ordena los resultados para la discusión del equipo con el profesor. No elige la dirección (§6)."
    )
    B(
        [
            "<b>Rama del profesor «el planner importa».</b> Con los mismos pesos, el planner cambia la calidad: en el cuadrado, el orden por confianza paralelizado pierde mucho frente al de izquierda a derecha, y rompe muchas más palabras en español. Pero en el punto de operación de PARD, pasar a un token por paso de izquierda a derecha mejora el español poco: medible en traducción, chico frente al umbral y sin resolverse en accuracy.",
            "<b>Rama «no hay efecto del planner, es todo el modelo».</b> No tiene fila en la §6. La fila 3 que salió no es la fila 4 y no se puede leer como «el déficit está en el modelo». Lo que sí muestran los datos es que la mayor parte del déficit extra del español queda respecto de L2R, y ese resto mezcla pesos, objetivo de difusión y contexto de máscaras.",
            "<b>Los «dos, tres puntos» del profesor.</b> El diseño no puede confirmarlos ni descartarlos en accuracy (§4). Como lectura descriptiva, el IC95 combinado de Q1 deja afuera un costo de PARD de 3 pp en español y adentro uno de 2 pp (sección 3.2).",
            "<b>Objetivo candidato (fila extra de la §6).</b> Una regla con la velocidad de PARD y la tasa de palabras rotas de L2R. Va de la mano con #26, condicionado a validar la métrica de palabras rotas (tabla 36).",
        ]
    )
    P("<b>Preguntas que abren los resultados</b> (ninguna está respondida):")
    B(
        [
            "¿Cuánto del déficit del español en FLORES+, en este checkpoint y en los checkpoints 1 a 3, es el preámbulo que el puntaje castiga (sección 9.1)? Habría que decidir si el puntaje debería tomar la línea de la traducción en vez de la primera línea, y recalcular. Es un cambio de spec y se decide en equipo.",
            "¿Las celdas k = 1 y threshold del cp1 son reproducibles en <i>fs-l4</i>? Sin eso, el cuadrado mezcla VMs. Medirlo costaría unas 0,35 L4-horas por celda PARD de MGSM, según la extrapolación del worker.",
            "¿La diferencia de palabras rotas entre órdenes es real para un lector? Hacen falta las etiquetas humanas de la tabla 36.",
            "¿Qué hay en lo que queda respecto de L2R? Decodificar los mismos pesos de forma causal separaría el contexto de máscaras de los pesos (§11, continuación condicionada).",
            "¿La primera divergencia (sección 12) cambia si se mezclan los batches? No hay piso de ruido (§11).",
        ]
    )


# --------------------------------------------------------------------------- 14 limits + appendix


def limits():
    sec("Limitaciones", "14")
    B(
        [
            "Un seed y decodificación greedy: los IC cubren el muestreo de ítems, no la variación numérica entre corridas.",
            "La réplica coincide en la misma máquina; la identidad entre VMs no está medida. El cuadrado toma k = 1 y threshold de otra VM.",
            "PARD en IFEval viene del cp3: misma máquina, una semana antes, otro commit. Según el worker, el código de decodificación no cambió entre esos commits.",
            "La existencia del costo se testea solo en traducción, donde PARD menos paraleliza; en accuracy solo hay estimaciones.",
            "L2R es una referencia, no un techo demostrado: no es decodificación AR (las posiciones ven máscaras a su derecha dentro del bloque).",
            "Q2 compara idiomas, no tokens por palabra. El mecanismo (sección 12) es exploratorio.",
            "IFEval es y en no son del todo paralelos; FLORES+ es y en difieren también en el idioma de entrada.",
            "La métrica de palabras rotas no está validada.",
            "Nada de este reporte lo revisó una persona.",
        ]
    )
    sec("Apéndice: reproducir", "A")
    P(
        "Desde la raíz del repo, con los <i>items.csv</i>, <i>metrics/</i> y run dirs del checkpoint 4 en la laptop (gitignored):"
    )
    for c in [
        "uv run python scripts/checkpoint4.py --pard-ifeval cp3 --out-dir results/comparison-final/checkpoint-4/analysis/tables",
        "uv run python results/comparison-final/checkpoint-4/analysis/mechanism.py",
        "uv run --with matplotlib python results/comparison-final/checkpoint-4/plots/make_plots.py",
        "uv run --no-project --with reportlab --with pillow python reports/checkpoint_4/completo/build_pdf.py",
    ]:
        P(mono(c, 7.4), "note")


def build():
    cover()
    summary()
    setup()
    q1q2()
    dose()
    decomposition()
    sensitivities()
    word_breaks()
    square()
    for extra in EXTRA:
        extra()
    benchmarks()
    for extra in EXTRA_LATE:
        extra()
    implications()
    limits()
    for extra in EXTRA_END:
        extra()
    return done()


EXTRA: list = []  # section 9 (cost, fidelity, truncation) is added in extras.py
EXTRA_END: list = []  # annex B (second measurement round) is added in round2.py
EXTRA_LATE: list = []  # sections 11-12 (fidelity, mechanism) are added in extras.py

try:
    import round2  # noqa: F401
except ModuleNotFoundError:
    pass

try:
    import extras  # noqa: F401  (registers its sections in EXTRA / EXTRA_LATE)
except ModuleNotFoundError:
    pass

_ = (MECH, path, Spacer)
