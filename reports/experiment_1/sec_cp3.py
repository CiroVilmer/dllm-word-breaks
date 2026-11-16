# ruff: noqa: E501
"""Section 5: checkpoint 3 (frontier, PARD, Qwen2.5-7B AR anchor)."""

from __future__ import annotations

from common import CK1, M, P, X, fig, mono, sec, table

CK3 = "results/comparison-final/checkpoint-3"
T3 = f"{CK3}/tables"
PL3 = f"{CK3}/plots"
D3 = f"{PL3}/data"
CELLS = f"{D3}/cells.csv"
LANGS = ("es", "en")
BN = {"mgsm": "MGSM", "ifeval": "IFEval", "flores": "FLORES+", "pooled": "MGSM + IFEval"}
ROWS = (
    ("co-k4", "co-reveal k = 4 (checkpoint 1)"),
    ("opw-k4", "one-per-word k = 4"),
    ("rp-k4", "random-paced k = 4"),
    ("co-k8", "co-reveal k = 8 (checkpoint 1)"),
    ("opw-k8", "one-per-word k = 8"),
    ("rp-k8", "random-paced k = 8"),
    ("tau", "threshold τ = 0,9 (checkpoint 1)"),
    ("pard", "PARD τ = 0,9"),
)


def build():
    sec("Checkpoint 3: frontera, PARD y ancla AR", 5)
    P(
        "<b>Pregunta.</b> A k = 4 y 8, ¿cuántas palabras rompen one-per-word y random-paced frente a co-reveal, y con qué puntaje? "
        "¿Y PARD (τ = 0,9) frente a threshold τ = 0,9? ¿Dónde quedan Qwen2.5-7B (autoregresivo) y todos los planners en palabras rotas y puntaje según los forwards por token? Todo es descriptivo.",
        "body0",
    )
    cost = "| **total** | | **52,708** | **14.64** |"
    P(
        "<b>Configuración.</b> Fast-dLLM v2: one-per-word y random-paced (top-k × brazo) a k = 4 y 8, y PARD (threshold-prefix × co-reveal, τ = 0,9), en MGSM e IFEval; "
        "Qwen2.5-7B-Instruct (HF generate) en MGSM, IFEval y FLORES+. Todos los ítems principales, español e inglés, batch 16; VM de Franco, 2026-11-14/15, "
        f"{X.t(f'{CK3}/COST.md', cost, '14.64')} L4-horas. Las referencias (co-reveal k = 1, 2, 4, 8 y τ = 0,9 del checkpoint 1; brazos a k = 2 del checkpoint 2) no se volvieron a correr; "
        "no se midió si darían los mismos tokens en esta VM.",
        "body0",
    )

    sec("Frontera: palabras rotas y puntaje según forwards por token (gráfico 33)", "5.1", 2)
    fig(
        f"{PL3}/plot33-frontier.png",
        "Gráfico 33: word breaks por 100 palabras (arriba) y puntaje (abajo) según los forwards por token generado, por benchmark, para todos los modelos y planners, español e inglés.",
        "Eje x: (decode + commit) forwards / tokens de contenido (antes del primer token de stop), sin prefill, log; líneas verticales en 1/8, 1/4, 1/2 y 1 (1/k). Qwen: un forward por token (x = 1). "
        "Top-k queda a la derecha de 1/k: revela menos de k tokens de contenido por forward y nfe cuenta también los forwards de commit (co-reveal k = 4: x ≈ 0,28–0,30; plots/data/checks.md). "
        "Curvas: co-reveal k = 1–8, one-per-word y random-paced k = 2–8; el resto, puntos únicos. "
        "Word breaks en eje simétrico-logarítmico (lineal entre 0 y 0,05). IC95 bootstrap por celda (10.000, semilla 0); LLaDA sin IC. FLORES+ solo tiene co-reveal, τ = 0,9, LLaDA y Qwen.",
        sources=[f"{PL3}/plot33-frontier.png", CELLS],
    )

    sec("Word breaks y puntajes por celda", "5.2", 2)
    rows = []
    for key, name in ROWS:
        row = [name]
        for b in ("mgsm", "ifeval"):
            for lang in LANGS:
                r = X.row(CELLS, benchmark=b, cell=key, lang=lang)
                row.append(f"{r('wb_per_100', 2)} {r.ci('wb_ci95_low', 'wb_ci95_high', 2)}")
        rows.append(row)
    table(
        ["Celda", "MGSM es [IC95]", "MGSM en [IC95]", "IFEval es [IC95]", "IFEval en [IC95]"],
        rows,
        [2.6, 2.3, 2.3, 2.3, 2.3],
        f"Word breaks por 100 palabras por celda, con la exclusión de IFEval {M}.",
        [CELLS],
        note="(non_word + splice) / palabras × 100, det2, τ_Z 1,5; IC95 bootstrap percentil por celda (10.000, semilla 0). Las tasas del RESULT.md del worker no aplican la exclusión.",
        font=7.8,
        group_rows=(3, 6),
    )
    rows = []
    for key, name in ROWS:
        row = [name]
        for b in ("mgsm", "ifeval"):
            for lang in LANGS:
                r = X.row(CELLS, benchmark=b, cell=key, lang=lang)
                row.append(
                    f"{r('score', 1, scale=100)} {r.ci('score_ci95_low', 'score_ci95_high', 1, scale=100)}"
                )
        rows.append(row)
    table(
        ["Celda", "MGSM es [IC95]", "MGSM en [IC95]", "IFEval es [IC95]", "IFEval en [IC95]"],
        rows,
        [2.6, 2.3, 2.3, 2.3, 2.3],
        f"Puntajes por celda (%): MGSM exact match e IFEval prompt-level strict, todos los ítems principales {M}.",
        [CELLS, f"{T3}/scores.csv", f"{CK1}/tables/main/scores.csv"],
        note="IC95 bootstrap percentil por celda (10.000, semilla 0); iguales a "
        + mono("checkpoint-3/tables/scores.csv")
        + " y, para las referencias, a los del checkpoint 1.",
        font=7.8,
        group_rows=(3, 6),
    )
    fig(
        f"{PL3}/wb-vs-score.png",
        "Word breaks por 100 palabras frente a puntaje por celda del checkpoint 3 (k = 4 y 8, PARD), con sus referencias del checkpoint 1 (huecas) y Qwen2.5-7B, MGSM e IFEval, español e inglés.",
        "IC95 bootstrap percentil por celda (10.000, semilla 0; word breaks como cociente de sumas, con la exclusión de IFEval; puntajes sobre todos los ítems, en %). "
        "Eje x simétrico-logarítmico: lineal entre 0 y 0,05, logarítmico desde ahí.",
        sources=[f"{PL3}/wb-vs-score.png", CELLS],
        page=True,
    )

    sec("PARD frente a threshold τ = 0,9", "5.3", 2)
    f = f"{T3}/pard_vs_threshold.csv"
    rows = []
    for outcome, tau, scope, name in (
        ("word_breaks_per_100", "1.5", "pooled", "WB/100, MGSM + IFEval"),
        ("word_breaks_per_100", "1.5", "mgsm", "WB/100, MGSM"),
        ("word_breaks_per_100", "1.5", "ifeval", "WB/100, IFEval"),
        ("score_pp", "", "mgsm", "Puntaje (pp), MGSM"),
        ("score_pp", "", "ifeval", "Puntaje (pp), IFEval"),
    ):
        row = [name]
        for lang in LANGS:
            r = X.row(f, outcome=outcome, tau=tau, scope=scope, lang=lang)
            d = 2
            row.append(
                f"{r('estimate', d, sign=True)} {r.ci('ci95_low', 'ci95_high', d, sign=True)}"
            )
            row.append(f"{r('value_a', d)} / {r('value_b', d)}")
        rows.append(row)
    table(
        [
            "Resultado",
            "es: PARD − τ = 0,9 [IC95]",
            "es: PARD / τ = 0,9",
            "en: PARD − τ = 0,9 [IC95]",
            "en: PARD / τ = 0,9",
        ],
        rows,
        [2.6, 2.6, 1.9, 2.6, 1.9],
        f"PARD menos threshold τ = 0,9 (celda del checkpoint 1), pareado sobre los mismos ítems {M}.",
        [f, f"{T3}/pard_vs_threshold.md"],
        note="IC95 bootstrap pareado sobre pares de ítems (10.000, semilla 0; MGSM + IFEval con estratos por benchmark). Word breaks con la exclusión de IFEval, τ_Z 1,5 (2,0 en el archivo); "
        "puntaje en puntos porcentuales sobre todos los ítems. Sin Holm ni etiqueta.",
        font=7.8,
        group_rows=(3,),
    )
    fig(
        f"{PL3}/plot-pard-vs-threshold.png",
        "PARD τ = 0,9 (checkpoint 3) frente a threshold τ = 0,9 (checkpoint 1): forwards por token, word breaks por 100 palabras y puntaje, por benchmark e idioma. "
        "Cada par une threshold (estrella hueca) y PARD (pentágono); en gris, co-reveal k = 1 y Qwen2.5-7B.",
        "Puntos de plots/data/cells.csv (IC95 por celda); Δ = PARD − threshold, de la tabla de arriba (IC95 pareado; costo: diferencia puntual, sin IC). "
        "Las dos celdas corrieron en VMs distintas (identidad de tokens no medida); métrica de palabras rotas sin validar.",
        sources=[
            f"{PL3}/plot-pard-vs-threshold.png",
            f"{D3}/pard_vs_threshold_points.csv",
            CELLS,
            f"{T3}/pard_vs_threshold.csv",
        ],
    )

    sec("Ancla AR: Qwen2.5-7B (tabla 39)", "5.4", 2)
    f = f"{T3}/table39.csv"
    rows, grp = [], []
    names = {
        "qwen": "Qwen2.5-7B AR",
        "co-k1": "Fast-dLLM v2 k = 1",
        "tau": "Fast-dLLM v2 τ = 0,9",
        "pard": "Fast-dLLM v2 PARD τ = 0,9",
    }
    for b in ("mgsm", "ifeval", "flores"):
        grp.append(len(rows))
        for key in ("qwen", "co-k1", "tau") + (("pard",) if b != "flores" else ()):
            row = [BN[b], names[key]]
            kw, d = ({"scale": 100}, 1) if b != "flores" else ({}, 2)
            for lang in LANGS:
                r = X.row(f, benchmark=b, cell=key, lang=lang)
                row.append(
                    f"{r('score', d, **kw)} {r.ci('score_ci95_low', 'score_ci95_high', d, **kw)}"
                )
            for lang in LANGS:
                r = X.row(f, benchmark=b, cell=key, lang=lang)
                row.append(f"{r('wb_per_100', 2)} {r.ci('wb_ci95_low', 'wb_ci95_high', 2)}")
            rows.append(row)
    table(
        [
            "Benchmark",
            "Celda",
            "Puntaje es [IC95]",
            "Puntaje en [IC95]",
            "WB/100 es [IC95]",
            "WB/100 en [IC95]",
        ],
        rows,
        [1.2, 2.2, 2.1, 2.1, 1.9, 1.9],
        f"Tabla 39: Qwen2.5-7B-Instruct (HF generate, batch 16) junto a Fast-dLLM v2 k = 1 y τ = 0,9 del checkpoint 1 y PARD τ = 0,9 del checkpoint 3 (solo MGSM e IFEval) {M}.",
        [f, f"{T3}/table39.md"],
        note="Puntaje: MGSM e IFEval en %, FLORES+ chrF++ de corpus. Word breaks con la exclusión de IFEval, τ_Z 1,5. IC95 bootstrap percentil por celda (10.000, semilla 0).",
        font=7.8,
        group_rows=grp,
    )

    sec("Palabras rotas según las piezas reveladas juntas (gráfico 34)", "5.5", 2)
    fig(
        f"{PL3}/plot34-breaks-by-bin.png",
        "Word breaks por 100 palabras multi-token, por celda e idioma (MGSM + IFEval), repartidos según el mayor número de piezas de la palabra reveladas en un mismo forward (1, 2, 3+).",
        "Cada tramo = word breaks de su grupo por 100 palabras multi-token de toda la celda: los tramos suman el total (arriba, con n) y pesan según el tamaño del grupo; "
        "el número dentro de un tramo es el % de las palabras multi-token de la celda en ese grupo. Observacional.",
        sources=[f"{PL3}/plot34-breaks-by-bin.png", f"{D3}/breaks_by_bin.csv"],
    )
