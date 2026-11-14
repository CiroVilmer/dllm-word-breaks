# ruff: noqa: E501
"""Section 4: checkpoint 2 (E3b grouping arms at k = 2)."""

from __future__ import annotations

from common import CK1, CK2, M, P, X, fig, mono, sec, table
from sec_cp1 import examples

T2 = f"{CK2}/tables"
PL2 = f"{CK2}/plots"
D2 = f"{PL2}/data"
RES2 = f"{CK2}/RESULT.md"
COST2 = f"{CK2}/COST.md"
LANGS = ("es", "en")
BN = {"mgsm": "MGSM", "ifeval": "IFEval"}
ARMS = (
    (
        "co-reveal",
        "k2-b16",
        "los k candidatos de mayor puntaje del sub-bloque (la celda k = 2 del checkpoint 1)",
    ),
    (
        "one-per-word",
        "k2-gopw-b16",
        "en orden de puntaje, a lo sumo una pieza por palabra por paso",
    ),
    (
        "random-paced",
        "k2-grp-b16",
        "tantas posiciones como one-per-word, sorteadas del top-k de co-reveal (control activo)",
    ),
    (
        "no-adjacent-pair",
        "k2-gnap-b16",
        "en orden de puntaje, sin dos posiciones vecinas en el mismo paso",
    ),
    (
        "shifted-boundary (placebo)",
        "k2-gsb-b16",
        "one-per-word sobre fronteras de palabra corridas un token a la derecha",
    ),
)


def summ(b, slug):
    exp = f"cp1-main-{b}" if slug == "k2-b16" else f"cp2-arms-{b}"
    return f"results/{exp}/summary_broken_words_v2.csv"


def build():
    sec("Checkpoint 2: brazos de agrupamiento (E3b) a k = 2", 4)
    P(
        "<b>Pregunta.</b> A k = 2, ¿revelar a lo sumo una pieza por palabra por paso (one-per-word) deja menos palabras rotas que co-reveal, "
        "y que los controles random-paced, no-adjacent-pair y el placebo shifted-boundary? ¿Con qué puntaje y qué costo en forwards? Todo es descriptivo.",
        "body0",
    )
    P(
        "<b>Configuración.</b> Fast-dLLM v2, top-k k = 2 × brazo, MGSM e IFEval (todos los ítems principales), español e inglés, batch 16; "
        f"VM de Franco, 2026-11-13, {X.t(COST2, '| **total** | | **39,268** | **10.91** |', '10.91')} L4-horas. "
        "co-reveal no se volvió a correr: es la celda k = 2 del checkpoint 1, corrida en otra VM; no se midió si esta VM daría los mismos tokens.",
        "body0",
    )
    table(
        ["Brazo", "Regla de agrupamiento (ADR-0014)"],
        [[a, d] for a, _, d in ARMS],
        [2.4, 9.2],
        "Brazos, todos con top-k y k = 2.",
        ["vault/40-decisions/ADR-0014-e3b-arms-and-pard.md"],
        note="La palabra de una posición enmascarada sale de la regla R3 sobre los tokens predichos.",
        font=8.0,
    )

    # word breaks per arm (worker numbers, no exclusion)
    sec("Word breaks y puntajes por brazo", "4.1", 2)
    rows = []
    for arm, slug, _ in ARMS:
        row = [arm]
        for b in BN:
            for lang in LANGS:
                r = X.row(summ(b, slug), setting=slug, lang=lang, tau="1.5")
                row.append(
                    X.der(
                        "100*(a+b)/w",
                        2,
                        a=r.loc("n_non_word"),
                        b=r.loc("n_splice"),
                        w=r.loc("n_words"),
                    )
                )
        rows.append(row)
    table(
        ["Brazo", "MGSM es", "MGSM en", "IFEval es", "IFEval en"],
        rows,
        [3.0, 1.3, 1.3, 1.3, 1.3],
        f"WB/100 por brazo, benchmark e idioma, como los informó el worker (τ_Z 1,5, sin la exclusión de IFEval) {M}.",
        [RES2, *sorted({summ(b, s) for b in BN for _, s, _ in ARMS})],
        note="100 × (non_word + splice) / palabras sobre los conteos de cada celda; sin intervalo.",
    )
    rows = []
    for arm, slug, _ in ARMS:
        row = [arm]
        for b in BN:
            for lang in LANGS:
                if slug == "k2-b16":
                    r = X.row(
                        f"{CK1}/tables/main/scores.csv",
                        experiment=f"cp1-main-{b}",
                        setting=slug,
                        lang=lang,
                    )
                else:
                    r = X.row(
                        f"{T2}/scores.csv", experiment=f"cp2-arms-{b}", setting=slug, lang=lang
                    )
                row.append(
                    f"{r('score', 1, scale=100)} {r.ci('ci95_low', 'ci95_high', 1, scale=100)}"
                )
        rows.append(row)
    table(
        ["Brazo", "MGSM es [IC95]", "MGSM en [IC95]", "IFEval es [IC95]", "IFEval en [IC95]"],
        rows,
        [2.4, 2.3, 2.3, 2.3, 2.3],
        f"Puntajes por brazo (%): MGSM exact match e IFEval prompt-level strict, todos los ítems principales {M}.",
        [f"{T2}/scores.csv", f"{CK1}/tables/main/scores.csv"],
        note="% de ítems correctos; IC95 bootstrap percentil por celda (10.000, semilla 0). co-reveal = celda k2-b16 del checkpoint 1. Los contrastes pareados brazo − co-reveal con IC95 están en "
        + mono("checkpoint-2/plots/data/contrasts.csv")
        + ".",
        font=7.8,
    )
    fig(
        "reports/experiment_1/figures/wb-vs-score-cp2.png",
        "Word breaks por 100 palabras frente a puntaje por brazo (k = 2), MGSM e IFEval, español e inglés; las celdas k = 1 y τ = 0,9 del checkpoint 1 como referencia (huecas).",
        "IC95 bootstrap percentil por celda (10.000, semilla 0; word breaks como cociente de sumas, con la exclusión de IFEval; puntajes sobre todos los ítems, en %). "
        "Eje x simétrico-logarítmico: lineal entre 0 y 0,05 y logarítmico desde ahí, para dibujar los valores cercanos a 0 y los IC que llegan a 0.",
        sources=[
            "reports/experiment_1/figures/wb-vs-score-cp2.png",
            "reports/experiment_1/figures/data/wb_vs_score_cp2.csv",
        ],
        page=True,
    )

    # table 38 (pooled scope)
    sec("Validez de los brazos (tabla 38)", "4.2", 2)
    f = f"{T2}/table38.csv"
    rows = []
    for _arm, slug, _ in ARMS:
        for lang in LANGS:
            r = X.row(f, scope="pooled", setting=slug, lang=lang)
            if slug == "k2-b16":
                extra, ratio = "referencia", "referencia"
            else:
                extra = f"{r('extra_nfe_per_item', 1, sign=True)} {r.ci('extra_nfe_ci95_low', 'extra_nfe_ci95_high', 1, sign=True)}"
                ratio = f"{r('nfe_geo_ratio', 3)} {r.ci('nfe_geo_ratio_ci95_low', 'nfe_geo_ratio_ci95_high', 3)}"
            rows.append(
                [
                    r("arm"),
                    lang,
                    r("tpf_content", 3),
                    r("shortfall_step_rate", 1, scale=100, pct=True),
                    r("nfe_total_per_item", 1),
                    extra,
                    ratio,
                    r("loop_sample_rate", 1, scale=100, pct=True),
                ]
            )
    table(
        [
            "Brazo",
            "Idioma",
            "tpf_content",
            "Pasos con faltante",
            "Forwards / ítem",
            "Forwards extra / ítem [IC95]",
            "Razón de forwards [IC95]",
            "Loops",
        ],
        rows,
        [2.4, 0.7, 0.9, 1.1, 1.0, 2.1, 2.1, 0.8],
        f"Tabla 38 (MGSM + IFEval): tokens por forward, faltantes y forwards frente a co-reveal {M}.",
        [f, f"{T2}/table38.md"],
        note="Forwards extra: diferencia pareada brazo − co-reveal; razón: media geométrica por ítem; IC95 bootstrap pareado. Loops con la exclusión de IFEval. "
        "Por benchmark: en el archivo.",
        font=7.6,
        group_rows=(2, 4, 6, 8),
    )

    sec("Palabras rotas según las piezas reveladas juntas (reemplaza al gráfico 34)", "4.3", 2)
    fig(
        "reports/experiment_1/figures/breaks-by-bin-cp2.png",
        "Word breaks por 100 palabras multi-token, por brazo e idioma, repartidos según el mayor número de piezas de la palabra reveladas en un mismo forward (1 o 2).",
        "Cada tramo = word breaks de su grupo por 100 palabras multi-token de toda la celda, así que los tramos suman el total (arriba, con n) y pesan según el tamaño del grupo; "
        "el número dentro de un tramo es el % de las palabras multi-token de la celda en ese grupo. Observacional.",
        sources=[
            "reports/experiment_1/figures/breaks-by-bin-cp2.png",
            "reports/experiment_1/figures/data/breaks_by_bin_cp2.csv",
            f"{D2}/mechanism.csv",
        ],
    )

    sec("Ejemplos de word breaks de one-per-word (tabla 41)", "4.4", 2)
    examples(
        f"{T2}/table41.csv",
        f"{T2}/table41.md",
        f"Tabla 41 del checkpoint 2: seis word breaks por idioma sorteados entre todos los de one-per-word {M}.",
    )
