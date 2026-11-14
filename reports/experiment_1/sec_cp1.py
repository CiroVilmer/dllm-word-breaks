# ruff: noqa: E501
"""Section 3: checkpoint 1 (k sweep, table 37, tau = 0.9, LLaDA)."""

from __future__ import annotations

from common import CK1, M, P, X, esc, fig, mono, sec, table
from registry import csv_rows

T1 = f"{CK1}/tables"
PL1 = f"{CK1}/plots"
D1 = f"{PL1}/data"
COST1 = f"{CK1}/COST.md"
LANGS = ("es", "en")
BN = {"mgsm": "MGSM", "flores": "FLORES+", "ifeval": "IFEval"}
SC = {"pooled": "Agregado", **BN}
SETN = {
    "k1-b16": "k = 1",
    "k2-b16": "k = 2",
    "k4-b16": "k = 4",
    "k8-b16": "k = 8",
    "tau0.9-b16": "τ = 0,9",
}
SETTINGS = ("k1-b16", "k2-b16", "k4-b16", "k8-b16", "tau0.9-b16")


def build():
    sec("Checkpoint 1: barrido de k, tabla 37, τ = 0,9 y LLaDA", 3)
    P(
        "<b>Pregunta.</b> ¿Revelar varios tokens por paso (k = 4 frente a k = 1) rompe más palabras en español que en inglés (tabla 37, la única etiqueta del experimento)? "
        "¿Cómo cambian las palabras rotas, la repetición y el puntaje con k, en el punto oficial τ = 0,9 y en LLaDA?",
        "body0",
    )
    sc = f"{T1}/main/scores.csv"
    P(
        "<b>Configuración.</b> Fast-dLLM v2, top-k × co-reveal con k = 1, 2, 4 y 8 y threshold τ = 0,9, batch 16, todos los ítems principales "
        f"(MGSM {X.row(sc, experiment='cp1-main-mgsm', setting='k1-b16', lang='es')('n_items', 0)}, FLORES+ {X.row(sc, experiment='cp1-main-flores', setting='k1-b16', lang='es')('n_items', 0)}, "
        f"IFEval {X.row(sc, experiment='cp1-main-ifeval', setting='k1-b16', lang='es')('n_items', 0)} pares). LLaDA-8B a k = 1 y 4 en MGSM y FLORES+, batch 1, 25 % de los pares. "
        f"2026-11-10, {X.t(COST1, '| **total** | | **75,073** | **20.85** |', '20.85')} L4-horas.",
        "body0",
    )

    # table 37
    sec("Tabla 37: la decisión a k = 4", "3.1", 2)
    f = f"{T1}/table37.csv"
    md = f"{T1}/table37.md"
    rows = []
    for s in ("pooled", "mgsm", "flores", "ifeval"):
        r = X.row(f, scope=s)
        lab = (
            X.t(md, "| pooled | +7.75 | [+6.69, +8.84] | [+6.50, +9.04] | 1625 | Yes |", "Yes")
            if s == "pooled"
            else "(descriptiva)"
        )
        rows.append(
            [
                SC[s],
                r("estimate", 2, sign=True),
                r.ci("ci90_low", "ci90_high", 2, sign=True),
                r.ci("ci95_low", "ci95_high", 2, sign=True),
                r("n_pairs", 0),
                lab,
                f"{r('validation_es')} / {r('validation_en')}",
            ]
        )
    t2 = X.row(f"{T1}/table37-tau2.0/table37.csv", scope="pooled")
    ta = X.row(f"{T1}/table37-all/table37.csv", scope="pooled")
    table(
        ["Alcance", "Estimado", "IC90", "IC95", "Pares", "Etiqueta", "Validación es / en"],
        rows,
        [1.2, 1.0, 1.7, 1.7, 0.8, 1.2, 2.2],
        f"Tabla 37: subida de WB/100 de k = 1 a k = 4, español menos inglés, Fast-dLLM v2 {M}.",
        [f, md],
        note="(WB<sub>es</sub>(4) − WB<sub>es</sub>(1)) − (WB<sub>en</sub>(4) − WB<sub>en</sub>(1)); IC bootstrap pareado. Sensibilidades del agregado (no son la decisión): "
        f"τ_Z 2,0 {t2('estimate', 2, sign=True)} {t2.ci('ci95_low', 'ci95_high', 2, sign=True)}; todos los subtipos sin exclusión {ta('estimate', 2, sign=True)} {ta.ci('ci95_low', 'ci95_high', 2, sign=True)}.",
        bold_rows=(0,),
    )
    fig(
        f"{PL1}/table37-forest.png",
        "Tabla 37 como forest plot: estimado, IC90 (barra gruesa) e IC95 (línea fina), agregado y por benchmark, y las dos sensibilidades.",
        "Franja gris: margen ±1. Solo la fila agregada lleva etiqueta.",
        sources=[
            f"{PL1}/table37-forest.png",
            f,
            f"{T1}/table37-tau2.0/table37.csv",
            f"{T1}/table37-all/table37.csv",
        ],
        max_h=7.5 * 28.35,
    )

    # k sweep: word breaks and repetition
    sec("Palabras rotas y repetición según k (gráfico 30)", "3.2", 2)
    src = {
        "k1-b16": f"{T1}/table37_descriptive.csv",
        "k4-b16": f"{T1}/table37_descriptive.csv",
        "k2-b16": f"{T1}/ksweep-k2/table37_descriptive.csv",
        "k8-b16": f"{T1}/ksweep-k8/table37_descriptive.csv",
    }
    rows, grp = [], []
    for s in ("pooled", "mgsm", "flores", "ifeval"):
        grp.append(len(rows))
        for k in ("k1-b16", "k2-b16", "k4-b16", "k8-b16"):
            row = [SC[s], SETN[k]]
            for col, d, kw in (
                ("word_break_per_100", 2, {}),
                ("repetition_per_100", 2, {}),
                ("loop_sample_rate", 1, {"scale": 100, "pct": True}),
            ):
                for lang in LANGS:
                    row.append(X.row(src[k], scope=s, setting=k, lang=lang)(col, d, **kw))
            rows.append(row)
    table(
        [
            "Alcance",
            "k",
            "WB/100 es",
            "WB/100 en",
            "Rep./100 es",
            "Rep./100 en",
            "Loops es",
            "Loops en",
        ],
        rows,
        [1.2, 0.7, 1.0, 1.0, 1.0, 1.0, 0.9, 0.9],
        f"Word breaks, repetición y muestras en loop por k, Fast-dLLM v2 top-k {M}.",
        [
            f"{T1}/table37_descriptive.csv",
            f"{T1}/ksweep-k2/table37_descriptive.csv",
            f"{T1}/ksweep-k8/table37_descriptive.csv",
        ],
        note="Tasas agregadas sobre los ítems (con la exclusión de IFEval), sin intervalo; los IC95 por celda están en el gráfico 30.",
        font=7.8,
        group_rows=grp,
    )
    fig(
        f"{PL1}/plot30-word-breaks-vs-k.png",
        "Gráfico 30: WB/100 según k, español frente a inglés, por benchmark y agregado; LLaDA (rombos) y τ = 0,9 (estrella, en sus tokens por forward).",
        "IC95 bootstrap por ítem (10.000). LLaDA: 25 % de los ítems, sin IC.",
        sources=[f"{PL1}/plot30-word-breaks-vs-k.png", f"{D1}/word_breaks_per_cell.csv"],
    )
    fig(
        f"{PL1}/plot30-repetition-vs-k.png",
        "Duplicados por 100 palabras (arriba) y % de muestras en loop (abajo) según k, con τ = 0,9.",
        "Sin intervalos.",
        sources=[f"{PL1}/plot30-repetition-vs-k.png", f"{T1}/table37_descriptive.csv"],
    )

    # scores
    sec("Puntajes según k (gráfico 31)", "3.3", 2)
    rows = []
    for s in SETTINGS:
        row = [SETN[s]]
        for b in BN:
            for lang in LANGS:
                r = X.row(sc, experiment=f"cp1-main-{b}", setting=s, lang=lang)
                kw = {} if b == "flores" else {"scale": 100}
                d = 2 if b == "flores" else 1
                row.append(f"{r('score', d, **kw)}<br/>{r.ci('ci95_low', 'ci95_high', d, **kw)}")
        rows.append(row)
    table(
        ["Celda", "MGSM es", "MGSM en", "FLORES+ es", "FLORES+ en", "IFEval es", "IFEval en"],
        rows,
        [0.9, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4],
        f"Puntajes de Fast-dLLM v2 por celda, con IC95 {M}.",
        [sc],
        note="MGSM exact match e IFEval prompt-level strict en %; FLORES+ chrF++ de corpus (0–100); todos los ítems principales. IC95 bootstrap percentil por celda (10.000, semilla 0).",
        font=7.6,
    )
    fig(
        "reports/experiment_1/figures/wb-vs-score-cp1.png",
        "Word breaks por 100 palabras frente a puntaje, por benchmark: Fast-dLLM v2 top-k (k = 1, 2, 4, 8, unidos en orden de k) y τ = 0,9 (estrella), español e inglés; LLaDA k = 1 y 4 (huecos).",
        "IC95 bootstrap percentil por celda (10.000, semilla 0; word breaks como cociente de sumas, con la exclusión de IFEval). Eje x simétrico-logarítmico: lineal entre 0 y 0,05 "
        "y logarítmico desde ahí, para dibujar los ceros (LLaDA MGSM en, k = 1) y los IC que llegan a 0. MGSM e IFEval en %. LLaDA sin IC: no hay filas por ítem.",
        sources=[
            "reports/experiment_1/figures/wb-vs-score-cp1.png",
            "reports/experiment_1/figures/data/wb_vs_score_cp1.csv",
        ],
        page=True,
    )
    fig(
        f"{PL1}/plot31-score-relative-vs-k.png",
        "Gráfico 31: puntaje relativo a k = 1 según k, por benchmark, español frente a inglés; τ = 0,9 (estrella) y LLaDA (rombos).",
        "IC95 del cociente por bootstrap pareado sobre ítems (10.000).",
        sources=[f"{PL1}/plot31-score-relative-vs-k.png", f"{D1}/score_relative.csv", sc],
    )

    # mechanism
    sec("Palabras rotas según las piezas reveladas juntas (reemplaza al gráfico 34)", "3.4", 2)
    fig(
        "reports/experiment_1/figures/breaks-by-bin-cp1.png",
        "Word breaks por 100 palabras multi-token, por celda e idioma, repartidos según el mayor número de piezas de la palabra reveladas en un mismo forward (1, 2, 3+).",
        "Cada tramo = word breaks de su grupo por 100 palabras multi-token de toda la celda, así que los tramos suman el total (arriba, con n) y pesan según el tamaño del grupo; "
        "el número dentro de un tramo es el % de las palabras multi-token de la celda en ese grupo. Observacional.",
        sources=[
            "reports/experiment_1/figures/breaks-by-bin-cp1.png",
            "reports/experiment_1/figures/data/breaks_by_bin_cp1.csv",
            f"{D1}/mechanism.csv",
        ],
    )

    # tau = 0.9
    sec("La celda τ = 0,9 (tabla 42)", "3.5", 2)
    f = f"{T1}/table42.csv"
    rows = []
    for s in ("mgsm", "flores", "ifeval", "pooled"):
        re_, rn = (
            X.row(f, scope=s, setting="tau0.9-b16", lang="es"),
            X.row(f, scope=s, setting="tau0.9-b16", lang="en"),
        )
        if s == "pooled":
            sce = scn = "–"
        else:
            d = 2 if s == "flores" else 1
            kw = {} if s == "flores" else {"scale": 100}
            sce, scn = (
                f"{re_('score', d, **kw)} {re_.ci('score_ci95_low', 'score_ci95_high', d, **kw)}",
                f"{rn('score', d, **kw)} {rn.ci('score_ci95_low', 'score_ci95_high', d, **kw)}",
            )
        rows.append(
            [
                SC[s],
                f"{re_('word_breaks_per_100', 2)} {re_.ci('wb_ci95_low', 'wb_ci95_high', 2)}",
                f"{rn('word_breaks_per_100', 2)} {rn.ci('wb_ci95_low', 'wb_ci95_high', 2)}",
                sce,
                scn,
                re_("tokens_per_forward", 2),
                rn("tokens_per_forward", 2),
                re_("gen_forwards_per_word", 2),
                rn("gen_forwards_per_word", 2),
            ]
        )
    table(
        [
            "Alcance",
            "WB/100 es [IC95]",
            "WB/100 en [IC95]",
            "Puntaje es [IC95]",
            "Puntaje en [IC95]",
            "Tok/fwd es",
            "Tok/fwd en",
            "Fwd/pal. es",
            "Fwd/pal. en",
        ],
        rows,
        [1.1, 1.6, 1.6, 1.8, 1.8, 0.8, 0.8, 0.8, 0.8],
        f"Tabla 42: threshold τ = 0,9 × co-reveal, español frente a inglés {M}.",
        [f, f"{T1}/table42.md"],
        note="WB con la exclusión de IFEval; puntajes como en el cuadro de puntajes (MGSM e IFEval en %). Tok/fwd = tokens de contenido por forward que reveló alguno; Fwd/pal. = (decode + commit) / palabras.",
        font=7.6,
    )

    # LLaDA
    sec("Control LLaDA", "3.6", 2)
    rows = []
    for exp, b, sets in (
        ("cp1-llada-mgsm", "MGSM", (("steps512", "1"), ("steps128", "4"))),
        ("cp1-llada-flores", "FLORES+", (("steps128", "1"), ("steps32", "4"))),
    ):
        fs = f"results/{exp}/summary_broken_words_v2.csv"
        for s, k in sets:
            row = [b, k]
            for lang in LANGS:
                r = X.row(fs, setting=s, lang=lang, tau="1.5")
                row.append(
                    X.der(
                        "100*(a+b)/w",
                        2,
                        a=r.loc("n_non_word"),
                        b=r.loc("n_splice"),
                        w=r.loc("n_words"),
                    )
                )
            for lang in LANGS:
                q = X.row(sc, experiment=exp, setting=s, lang=lang)
                kw = {"scale": 100} if b == "MGSM" else {}
                d = 1 if b == "MGSM" else 2
                row.append(f"{q('score', d, **kw)} {q.ci('ci95_low', 'ci95_high', d, **kw)}")
            rows.append(row)
    table(
        ["Benchmark", "k", "WB/100 es", "WB/100 en", "Puntaje es [IC95]", "Puntaje en [IC95]"],
        rows,
        [1.3, 0.5, 1.0, 1.0, 2.2, 2.2],
        f"LLaDA-8B-Instruct, batch 1, 25 % de los pares ({X.row(sc, experiment='cp1-llada-mgsm', setting='steps512', lang='es')('n_items', 0)} MGSM, "
        f"{X.row(sc, experiment='cp1-llada-flores', setting='steps128', lang='es')('n_items', 0)} FLORES+) {M}.",
        [
            "results/cp1-llada-mgsm/summary_broken_words_v2.csv",
            "results/cp1-llada-flores/summary_broken_words_v2.csv",
            sc,
        ],
        note="WB/100 = 100 × (non_word + splice) / palabras sobre los conteos (det2, τ_Z 1,5), sin intervalo. Puntaje: exact match en % (MGSM) y chrF++ (FLORES+).",
    )

    # table 41
    sec("Ejemplos de word breaks a k = 4 (tabla 41)", "3.7", 2)
    examples(
        f"{T1}/table41.csv",
        f"{T1}/table41.md",
        f"Tabla 41: seis word breaks por idioma sorteados entre todos los de k = 4 {M}.",
    )


def examples(f, md, caption):
    rows = []
    for raw in csv_rows(f):
        r = X.row(
            f,
            lang=raw["lang"],
            item_id=raw["item_id"],
            word=raw["word"],
            reveal_fwds=raw["reveal_fwds"],
        )
        pieces = " ".join(mono(p.replace(" ", "·"), 7.0) for p in r("pieces").split("|"))
        sub = r("subtype") + (f" ({esc(r('splice_donor'))})" if raw["splice_donor"] else "")
        ctx = esc(r("context")).replace("[[", "<b>[[").replace("]]", "]]</b>")
        rows.append(
            [
                raw["lang"],
                esc(r("word")),
                sub,
                pieces,
                r("reveal_fwds"),
                f"<font size='6.8'>{ctx}</font>",
            ]
        )
    table(
        ["Idioma", "Palabra", "Subtipo", "Piezas", "Forwards de revelado", "Contexto"],
        rows,
        [0.6, 1.5, 1.2, 1.9, 1.1, 5.2],
        caption,
        [f, md],
        note="Sorteo con "
        + mono("random.Random(0)")
        + ". Piezas = tokens de la palabra (· = espacio inicial); forwards iguales = piezas reveladas juntas. Ejemplos, no una tasa.",
        font=7.2,
    )
