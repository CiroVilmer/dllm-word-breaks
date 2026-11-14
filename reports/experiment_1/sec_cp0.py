# ruff: noqa: E501
"""Section 2: checkpoint 0 (with Ciro's cuts of 2026-11-14)."""

from __future__ import annotations

from common import CK0, DET1, M, P, X, fig, mono, sec, table

T0 = f"{CK0}/tables"
PL0 = f"{CK0}/plots"
COST0 = f"{CK0}/COST.md"
LANGS = ("es", "en")
BN = {"mgsm": "MGSM", "flores": "FLORES+", "ifeval": "IFEval"}
SET0 = (("k1", "k = 1"), ("k4", "k = 4"), ("tau0.9", "τ = 0,9"))
PILOT = [f"results/cp0-pilot-{b}/summary_broken_words_v2.csv" for b in BN]


def build():
    sec("Checkpoint 0: máquina, piloto y fertilidad", 2)
    P(
        "<b>Pregunta.</b> ¿Entra el modelo en la L4 a batch 16 y qué tan rápido es frente a Qwen2.5-7B? En el piloto, ¿cuántas palabras rompe Fast-dLLM v2 a k = 1, k = 4 y τ = 0,9, en español y en inglés, y cambia algo a batch 1? "
        "¿Cuánto más fragmenta el español cada tokenizador?",
        "body0",
    )
    P(
        f"<b>Configuración.</b> Una corrida en la L4 el 2026-11-09 (commit 8b3b75a), {X.t(COST0, '**13,857 s = 3.85 h**', '3.85')} L4-horas. "
        "Piloto: 50 pares por benchmark, top-k k = 1 y 4 y threshold τ = 0,9, batch 16. Palabras rotas con todos los subtipos y el detector det1 "
        "(el checkpoint 1 re-puntuó el piloto con det2).",
        "body0",
    )
    fig(
        f"{PL0}/memory.png",
        "Pico de memoria a batch 16 con los 16 prompts más largos de IFEval y 1280 tokens nuevos. Batch global elegido: "
        + X.t(
            f"{T0}/memory.md",
            "global batch: 16 (both fit at batch 16 and reached the 1280 cap)",
            "16",
        )
        + " "
        + M
        + ".",
        "Barras: memoria asignada y reservada (GiB) por modelo; línea roja: 22,0 GiB visibles en la L4. Una medición, sin intervalo.",
        sources=[f"{PL0}/memory.png", f"{T0}/memory.csv"],
        max_h=6.5 * 28.35,
    )
    r1 = X.row(f"{T0}/table40.csv", lang="es", batch=1)
    r16 = X.row(f"{T0}/table40.csv", lang="es", batch=16)
    fig(
        f"{PL0}/smoke-throughput.png",
        f"Smoke de latencia: tokens (arriba) y palabras (abajo) de salida por segundo, Fast-dLLM v2 (τ = 0,9, caché de sub-bloque) frente a Qwen2.5-7B (HF generate), por batch e idioma {M}.",
        f"Tiempo de pared para terminar los mismos ítems de piloto de MGSM ({r1('n_items', 0)} por idioma a B = 1; {r16('n_items', 0)} a B = 8 y 16), una repetición, sin intervalo. "
        "Palabras = \\p{L}+; los dos modelos usan el tokenizador de Qwen2.5.",
        sources=[f"{PL0}/smoke-throughput.png", f"{T0}/table40.csv"],
        max_h=10 * 28.35,
    )

    # 2.6 batch effect: Cuadro 16 and Figura 6 only
    rows = []
    b1 = "results/cp0-batch1-mgsm/summary_broken_words_v2.csv"
    b16 = "results/cp0-pilot-mgsm/summary_broken_words_v2.csv"
    for lang in LANGS:
        for k in ("1", "4"):
            a15 = X.row(b1, rev=DET1, setting=f"k{k}-b1", lang=lang, tau="1.5")
            c15 = X.row(b16, rev=DET1, setting=f"k{k}-b16", lang=lang, tau="1.5")
            a20 = X.row(b1, rev=DET1, setting=f"k{k}-b1", lang=lang, tau="2")
            c20 = X.row(b16, rev=DET1, setting=f"k{k}-b16", lang=lang, tau="2")
            rows.append(
                [
                    lang,
                    k,
                    f"{a15('broken_per_100_words', 2)} {a15.ci('broken_per_100_words_lo', 'broken_per_100_words_hi', 2)}",
                    f"{c15('broken_per_100_words', 2)} {c15.ci('broken_per_100_words_lo', 'broken_per_100_words_hi', 2)}",
                    a20("broken_per_100_words", 2),
                    c20("broken_per_100_words", 2),
                    f"{a15('n_words', 0)} / {c15('n_words', 0)}",
                ]
            )
    sec("Efecto de batch en el piloto de MGSM", "2.1", 2)
    table(
        [
            "Idioma",
            "k",
            "B = 1, τ_Z 1,5 [IC95]",
            "B = 16, τ_Z 1,5 [IC95]",
            "B = 1, τ_Z 2,0",
            "B = 16, τ_Z 2,0",
            "Palabras B = 1 / B = 16",
        ],
        rows,
        [0.9, 0.5, 2.2, 2.2, 1.2, 1.2, 1.7],
        f"Palabras rotas por 100 palabras (todos los subtipos, det1) a batch 1 y a batch 16, MGSM de piloto, 50 ítems por idioma {M}.",
        [b1 + f" @{DET1}", b16 + f" @{DET1}"],
        note="IC95 bootstrap por prompt (2.000 remuestreos). Top-k × co-reveal a k = 1 y 4.",
    )
    fig(
        f"{PL0}/batch-effect-broken-words.png",
        "Palabras rotas por 100 palabras a B = 1 (lleno) y B = 16 (rayado), por k e idioma; det1.",
        "Mismos valores que el cuadro anterior, con IC95.",
        sources=[f"{PL0}/batch-effect-broken-words.png", b1 + f" @{DET1}", b16 + f" @{DET1}"],
        max_h=7.5 * 28.35,
    )

    # 2.7 pilot broken words per benchmark (kept)
    sec("Palabras rotas del piloto por benchmark", "2.2", 2)
    rows, grp = [], []
    for b in BN:
        f = f"results/cp0-pilot-{b}/summary_broken_words_v2.csv"
        grp.append(len(rows))
        for s, sname in SET0:
            row = [BN[b], sname]
            for lang in LANGS:
                r = X.row(f, rev=DET1, setting=f"{s}-b16", lang=lang, tau="1.5")
                row.append(
                    f"{r('broken_per_100_words', 2)} {r.ci('broken_per_100_words_lo', 'broken_per_100_words_hi', 2)}"
                )
            rows.append(row)
    table(
        ["Benchmark", "Celda", "es [IC95]", "en [IC95]"],
        rows,
        [1.4, 1.0, 2.4, 2.4],
        f"Palabras rotas por 100 palabras (todos los subtipos, det1, τ_Z 1,5) del piloto, Fast-dLLM v2, batch 16, 50 ítems por idioma {M}.",
        [p + f" @{DET1}" for p in PILOT],
        note="IC95 bootstrap por prompt (2.000 remuestreos). El checkpoint 1 re-puntuó estas mismas salidas con det2 (versión actual de "
        + mono("summary_broken_words_v2.csv")
        + ").",
        group_rows=grp,
    )
    rows, grp = [], []
    for b in BN:
        f = f"results/cp0-pilot-{b}/summary_broken_words_v2.csv"
        grp.append(len(rows))
        for s, sname in SET0:
            for lang in LANGS:
                r = X.row(f, rev=DET1, setting=f"{s}-b16", lang=lang, tau="1.5")
                rows.append(
                    [
                        BN[b],
                        sname,
                        lang,
                        r("n_words", 0),
                        r("n_non_word", 0),
                        r("n_splice", 0),
                        r("n_duplicate", 0),
                        r("n_broken", 0),
                    ]
                )
    table(
        ["Benchmark", "Celda", "Idioma", "Palabras", "non_word", "splice", "duplicate", "Rotas"],
        rows,
        [1.3, 1.0, 0.8, 1.0, 1.0, 0.9, 1.0, 0.9],
        f"Piloto: conteos por subtipo (det1, τ_Z 1,5) {M}.",
        [p + f" @{DET1}" for p in PILOT],
        note="Rotas = non_word + splice + duplicate, sumadas sobre los 50 ítems de la celda.",
        font=7.6,
        group_rows=grp,
    )
    res0 = f"{CK0}/RESULT.md"
    lit = "MGSM pilot score (exact match, flexible-extract, counts from `items.csv`): k = 1 75/100 (es 36, en 39), k = 4 31/100 (es 11, en 20), τ = 0.9 74/100 (es 35, en 39)."
    rows = [
        ["k = 1", X.t(res0, lit, "36"), X.t(res0, lit, "39")],
        ["k = 4", X.t(res0, lit, "11"), X.t(res0, lit, "20")],
        ["τ = 0,9", X.t(res0, lit, "35"), X.t(res0, lit, "39")],
    ]
    table(
        ["Celda", "es (de 50)", "en (de 50)"],
        rows,
        [1.2, 1.2, 1.2],
        f"Piloto de MGSM: aciertos de exact match por celda {M}.",
        [res0],
        note="Sin intervalo en el checkpoint 0; los puntajes del piloto con IC95 están en "
        + mono("checkpoint-1/tables/scores.csv")
        + ".",
    )
    fig(
        f"{PL0}/broken-words-by-benchmark.png",
        "Piloto: palabras rotas por 100 palabras por benchmark, celda e idioma; det1.",
        "Barras con IC95 bootstrap por prompt; naranja español, azul inglés. Mismos valores que el primer cuadro de esta sección.",
        sources=[f"{PL0}/broken-words-by-benchmark.png", *PILOT],
    )
    fig(
        f"{PL0}/broken-words-subtypes.png",
        "Piloto: non_word + splice (rojo) frente a duplicate (gris) por 100 palabras, a k = 1 y k = 4; det1.",
        "Barras apiladas por celda e idioma; sin intervalos.",
        sources=[f"{PL0}/broken-words-subtypes.png", *PILOT],
    )

    # 2.9 table 35
    sec("Fertilidad del tokenizador (tabla 35)", "2.3", 2)
    f = f"{T0}/35.csv"
    rows = []
    for tok in ("qwen2.5", "llada"):
        for lang in LANGS:
            r = X.row(f, tokenizer_id=tok, lang=lang)
            rows.append(
                [
                    tok,
                    lang,
                    r("words", 0),
                    f"{r('tokens_per_word_all', 3)} {r.ci('tpw_ci_lo', 'tpw_ci_hi', 3)}",
                    r("tokens_per_word_assigned", 3),
                    f"{r('pct_multi_token', 2)} {r.ci('multi_ci_lo', 'multi_ci_hi', 2)}",
                    r("es_en_ratio_tpw", 3) if lang == "es" else "",
                    r("es_en_ratio_multi", 3) if lang == "es" else "",
                ]
            )
    table(
        [
            "Tokenizador",
            "Idioma",
            "Palabras",
            "Tokens por palabra [IC95]",
            "Tok/pal. (asignados)",
            "% multi-token [IC95]",
            "es/en tok/pal.",
            "es/en % multi",
        ],
        rows,
        [1.2, 0.8, 0.9, 2.1, 1.1, 2.0, 1.0, 1.0],
        f"Tabla 35: tokens por palabra y % de palabras multi-token en las referencias de FLORES+ devtest (1.012 oraciones por idioma) {M}.",
        [f, f"{T0}/35.md"],
        note="qwen2.5 = Fast-dLLM v2 y Qwen2.5-7B; llada = LLaDA-8B. IC95 bootstrap sobre oraciones (2.000).",
        font=7.8,
    )
    fig(
        f"{PL0}/fertility.png",
        "Tokens por palabra y % de palabras multi-token por tokenizador e idioma.",
        "Mismos valores que la tabla 35, sin intervalos.",
        sources=[f"{PL0}/fertility.png", f],
        max_h=6.5 * 28.35,
    )

    # 2.12 cost: Cuadro 26 only
    sec("Costo del checkpoint 0", "2.4", 2)
    jobs = [
        (
            "download",
            "| download | snapshots already cached (idempotent check) | 3 | 0.001 |",
            ("3",),
            ("0.001",),
        ),
        (
            "checkenv-v2",
            "| checkenv-v2 | `check_env.py --forward fast-dllm-v2-7b` | 98 | 0.027 |",
            ("98",),
            ("0.027",),
        ),
        (
            "checkenv-llada",
            "| checkenv-llada | `check_env.py --forward llada-8b-instruct` | 92 | 0.026 |",
            ("92",),
            ("0.026",),
        ),
        (
            "checkenv-qwen",
            "| checkenv-qwen | `check_env.py --forward qwen2.5-7b-instruct-ar` | 92 | 0.026 |",
            ("92",),
            ("0.026",),
        ),
        (
            "gputest-parity-v2",
            "| gputest-parity-v2 | v2 7B parity | 171 | 0.048 |",
            ("171",),
            ("0.048",),
        ),
        (
            "gputest-batch-v2",
            "| gputest-batch-v2 | batched decoder (check a, GPU) | 54 | 0.015 |",
            ("54",),
            ("0.015",),
        ),
        (
            "gputest-parity-llada",
            "| gputest-parity-llada | LLaDA parity | 625 | 0.174 |",
            ("625",),
            ("0.174",),
        ),
        (
            "gputest-ar-generate",
            "| gputest-ar-generate | Qwen generate_batch | 120 | 0.033 |",
            ("120",),
            ("0.033",),
        ),
        (
            "memcheck-v2-b16",
            "| memcheck-v2-b16 | v2 memory check, B = 16 | 284 | 0.079 |",
            ("284",),
            ("0.079",),
        ),
        (
            "memcheck-ar-b16",
            "| memcheck-ar-b16 | Qwen memory check, B = 16 | 208 | 0.058 |",
            ("208",),
            ("0.058",),
        ),
        (
            "smoke-v2-b1-es / -en",
            "| smoke-v2-b1-es / -en | v2 τ 0.9, B = 1, 50 items | 521 / 374 | 0.145 / 0.104 |",
            ("521", "374"),
            ("0.145", "0.104"),
        ),
        (
            "smoke-ar-b1-es / -en",
            "| smoke-ar-b1-es / -en | Qwen, B = 1, 50 items | 791 / 813 | 0.220 / 0.226 |",
            ("791", "813"),
            ("0.220", "0.226"),
        ),
        (
            "smoke-v2-b8-es / -en",
            "| smoke-v2-b8-es / -en | v2, B = 8, 48 items | 226 / 166 | 0.063 / 0.046 |",
            ("226", "166"),
            ("0.063", "0.046"),
        ),
        (
            "smoke-ar-b8-es / -en",
            "| smoke-ar-b8-es / -en | Qwen, B = 8, 48 items | 231 / 204 | 0.064 / 0.057 |",
            ("231", "204"),
            ("0.064", "0.057"),
        ),
        (
            "smoke-v2-b16-es / -en",
            "| smoke-v2-b16-es / -en | v2, B = 16, 48 items | 243 / 175 | 0.068 / 0.049 |",
            ("243", "175"),
            ("0.068", "0.049"),
        ),
        (
            "smoke-ar-b16-es / -en",
            "| smoke-ar-b16-es / -en | Qwen, B = 16, 48 items | 186 / 164 | 0.052 / 0.046 |",
            ("186", "164"),
            ("0.052", "0.046"),
        ),
        (
            "pilot-mgsm",
            "| pilot-mgsm | `bench.py run cp0-pilot-mgsm.yaml` (3 cells x 100 items, B = 16) | 929 | 0.258 |",
            ("929",),
            ("0.258",),
        ),
        (
            "pilot-flores",
            "| pilot-flores | `bench.py run cp0-pilot-flores.yaml` | 223 | 0.062 |",
            ("223",),
            ("0.062",),
        ),
        (
            "pilot-ifeval",
            "| pilot-ifeval | `bench.py run cp0-pilot-ifeval.yaml` | 2,656 | 0.738 |",
            ("2,656",),
            ("0.738",),
        ),
        (
            "diag-batch1-mgsm",
            "| diag-batch1-mgsm | `bench.py run cp0-batch1-mgsm.yaml` (k 1, 4 at B = 1) | 2,282 | 0.634 |",
            ("2,282",),
            ("0.634",),
        ),
        (
            "diag-drop-es / -en",
            "| diag-drop-es / -en | v2 τ 0.9 drop, B = 16 | 207 / 158 | 0.058 / 0.044 |",
            ("207", "158"),
            ("0.058", "0.044"),
        ),
        (
            "diag-nocache-b1-es / -en",
            "| diag-nocache-b1-es / -en | v2 τ 0.9 cache off, B = 1 | 532 / 398 | 0.148 / 0.111 |",
            ("532", "398"),
            ("0.148", "0.111"),
        ),
        (
            "diag-nocache-b16-es / -en",
            "| diag-nocache-b16-es / -en | v2 τ 0.9 cache off, B = 16 | 351 / 280 | 0.098 / 0.078 |",
            ("351", "280"),
            ("0.098", "0.078"),
        ),
    ]
    rows = [
        [
            mono(j, 7.2),
            " / ".join(X.t(COST0, lit, n) for n in s),
            " / ".join(X.t(COST0, lit, n) for n in h),
        ]
        for j, lit, s, h in jobs
    ]
    tot = "**13,857 s = 3.85 h**"
    rows.append(
        ["<b>total</b>", f"<b>{X.t(COST0, tot, '13,857')}</b>", f"<b>{X.t(COST0, tot, '3.85')}</b>"]
    )
    table(
        ["Job de GPU", "Segundos", "L4-horas"],
        rows,
        [4.0, 2.0, 2.0],
        f"Costo medido por job de GPU del checkpoint 0 {M}.",
        [COST0],
        note="Los pares “es / en” son dos jobs. Tiempo de VM del checkpoint: "
        + X.t(COST0, "when DONE was written: **4.12 h** of the 16 h cap", "4.12")
        + " h.",
        font=7.6,
        bold_rows=(len(rows) - 1,),
    )
