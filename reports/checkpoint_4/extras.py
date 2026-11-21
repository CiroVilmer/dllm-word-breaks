# ruff: noqa: E501
"""Sections 9, 11 and 12 of the checkpoint 4 report: cost and length (forwards per token and per word,
truncation), language fidelity, and the exploratory mechanism analysis (§8). Registered into
sections.EXTRA / EXTRA_LATE when imported."""

from __future__ import annotations

from xml.sax.saxutils import escape

import sections
from data import BENCH, CK4, LANG, MECH, PLOTS, ROLE, ci, fl, num, one, pct, rows
from story import FIG, TAB, B, H, M, P, mono, sec

CATS = [
    ("co_word_internal", "pieza interna de palabra"),
    ("co_word_start", "inicio de palabra"),
    ("co_punct_space", "puntuación o espacio"),
    ("co_digit", "dígito"),
    ("co_other", "otro"),
    ("not_co_revealed", "no co-revelado"),
    ("length", "una salida es prefijo de la otra"),
]


# --------------------------------------------------------------------------- 12 mechanism


def mechanism():
    sec("Mecanismo (exploratorio, §8)", "12")
    P(
        f"<b>Exploratorio, no preregistrado</b> (Ciro, 2026-11-20). Para cada ítem se comparan los tokens generados por L2R y por PARD (hasta el token de parada), se busca el primer token distinto y se mira qué hizo PARD en esa posición. PARD sale de la réplica del cp4 en MGSM y en FLORES+, y del cp3 en IFEval. Un token es <b>co-revelado</b> si PARD lo reveló en el mismo forward que su vecino de la izquierda; con threshold-prefix eso equivale a «no fue el de más a la izquierda de su paso». Código: {mono('analysis/divergence.py')} (19 tests) y {mono('checkpoint-4/analysis/mechanism.py')}."
    )
    hdr = [
        "Benchmark",
        "Idioma",
        "Ítems",
        "Tokens idénticos",
        "Divergen",
        "Divergen después del corte de FLORES+",
    ]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            r = one(f"{MECH}/identity.csv", benchmark=b, lang=lang)
            n, k = int(r["n_items"]), int(r["n_identical"])
            body.append(
                [
                    BENCH[b],
                    LANG[lang],
                    n,
                    f"{k} ({pct(r['share_identical'], 1)})",
                    f"{n - k} ({pct((n - k) / n, 1)})",
                    r["n_diverge_after_cut"] or "—",
                ]
            )
    TAB(
        hdr,
        body,
        [1.3, 1.0, 0.8, 1.8, 1.6, 2.6],
        "Identidad de tokens entre L2R y PARD, por ítem.",
        [f"{MECH}/identity.csv"],
        "Después del corte: la primera divergencia cae después del salto de línea en el que FLORES+ corta el texto puntuado, así que no puede cambiar el chrF++.",
        group_rows=(2, 4),
    )
    P(
        f"En español L2R y PARD divergen en muchos más ítems que en inglés: en MGSM, {pct(1 - fl(one(f'{MECH}/identity.csv', benchmark='mgsm', lang='es')['share_identical']), 1)} contra {pct(1 - fl(one(f'{MECH}/identity.csv', benchmark='mgsm', lang='en')['share_identical']), 1)} {M}. Es la versión exacta de la cota de la sección 4."
    )
    nnc = sum(
        int(r["n"])
        for r in rows(f"{MECH}/first_divergence_types.csv")
        if r["category"] == "not_co_revealed"
    )
    P(
        f"<b>Ninguna primera divergencia cae en un token que PARD reveló solo</b> ({nnc} casos en los seis benchmark × idioma) {M}. En todos los ítems que divergen, el primer token distinto es uno que PARD reveló junto con su vecino de la izquierda, es decir, sin verlo. Encaja con el argumento de la §8: un token que PARD revela como el más a la izquierda de su paso ve el mismo contexto que vería L2R, así que no debería divergir. También dice que, en estas corridas, las diferencias numéricas o de batch entre las dos celdas no adelantaron ninguna divergencia {H}."
    )
    hdr = ["Benchmark", "Idioma", "Divergen"] + [c[1] for c in CATS[:4]] + ["prefijo"]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            rs = {
                r["category"]: r
                for r in rows(f"{MECH}/first_divergence_types.csv")
                if r["benchmark"] == b and r["lang"] == lang
            }
            total = sum(int(r["n"]) for r in rs.values())
            body.append(
                [BENCH[b], LANG[lang], total]
                + [pct(rs[c]["share"], 1) for c, _ in CATS[:4]]
                + [pct(rs["length"]["share"], 1)]
            )
    TAB(
        hdr,
        body,
        [1.2, 0.9, 0.9, 1.6, 1.4, 1.6, 1.0, 1.0],
        "Tipo del token de PARD en la primera divergencia (proporción de los ítems que divergen).",
        [f"{MECH}/first_divergence_types.csv"],
        "Todas las primeras divergencias son tokens co-revelados; «otro» quedó en 0 en todas las filas.",
        group_rows=(2, 4),
        font=8.2,
    )
    FIG(
        f"{PLOTS}/fig5-mechanism.png",
        "Tipo de token en la primera divergencia, español vs inglés.",
        "Exploratorio (§8). Sin piso de ruido: no hay corridas con batches mezclados.",
        [f"{PLOTS}/fig5-mechanism.png", f"{MECH}/first_divergence_types.csv"],
    )

    sec("¿Fertilidad o fragilidad?", "12.1", level=2)
    P(
        "La §8 deja dos predicciones. <b>Fertilidad:</b> en español, las piezas internas de palabra co-reveladas aparecen más en las primeras divergencias que en el total de tokens co-revelados, y más que en inglés. <b>Fragilidad:</b> proporciones de tipos parecidas en los dos idiomas una vez controlada la confianza; lo que cambia es cuántos ítems divergen."
    )
    hdr = [
        "Benchmark",
        "Idioma",
        "En la 1.ª divergencia",
        "Entre todos los co-revelados",
        "Razón [IC95]",
    ]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            r = one(f"{MECH}/overrep.csv", benchmark=b, lang=lang, type="word_internal")
            body.append(
                [
                    BENCH[b],
                    LANG[lang],
                    f"{pct(r['share_first_div'], 1)} ({r['n_first_div']} de {r['n_first_div_coreveal']})",
                    pct(r["share_coreveal_baseline"], 1),
                    f"{num(r['ratio'])} {ci(r['ci_low'], r['ci_high'], 2, False)}",
                ]
            )
    TAB(
        hdr,
        body,
        [1.2, 0.9, 2.2, 2.0, 2.0],
        "Sobre-representación de las piezas internas de palabra en la primera divergencia.",
        [f"{MECH}/overrep.csv"],
        "Razón = proporción entre las primeras divergencias co-reveladas ÷ proporción entre todos los tokens co-revelados de PARD. IC por bootstrap de ítems (2.000 resamples, semilla 0).",
        group_rows=(2, 4),
    )
    fe, fen = (
        one(f"{MECH}/overrep.csv", benchmark="flores", lang="es", type="word_internal"),
        one(f"{MECH}/overrep.csv", benchmark="flores", lang="en", type="word_internal"),
    )
    me = one(f"{MECH}/overrep.csv", benchmark="mgsm", lang="es", type="word_internal")
    mp = one(f"{MECH}/overrep.csv", benchmark="mgsm", lang="es", type="punct_space")
    P(
        f"<b>FLORES+ va en la dirección de la fertilidad:</b> en español, las piezas internas están sobre-representadas {num(fe['ratio'])} veces {ci(fe['ci_low'], fe['ci_high'], 2, False)}; en inglés, {num(fen['ratio'])} {ci(fen['ci_low'], fen['ci_high'], 2, False)}, con un intervalo que incluye 1 {M}. <b>IFEval no separa idiomas</b> (cerca de 1,2 a 1,3 en los dos). <b>MGSM va en contra:</b> en español las piezas internas están sub-representadas ({num(me['ratio'])} {ci(me['ci_low'], me['ci_high'], 2, False)}) y domina la puntuación ({num(mp['ratio'])} {ci(mp['ci_low'], mp['ci_high'], 2, False)}). En inglés MGSM tiene solo {sum(int(r['n']) for r in rows(f'{MECH}/first_divergence_types.csv') if r['benchmark'] == 'mgsm' and r['lang'] == 'en')} ítems que divergen. En los ejemplos crudos, esas divergencias de puntuación en MGSM español son de estilo: PARD escribe «Así,» donde L2R escribe «Así que» (ejemplos en la sección 12.2)."
    )
    P(
        f"<b>La confianza no se puede controlar con estos datos:</b> todos los tokens co-revelados de PARD tienen confianza mayor que 0,9 (el mínimo en una primera divergencia es {num(min(fl(r['pard_conf']) for r in rows(f'{MECH}/items.csv') if r['category'].startswith('co_')), 3)}) {M}. Es así por construcción: con threshold-prefix, todo token que no es el de más a la izquierda de su paso tuvo que pasar el umbral τ = 0,9. Por eso los bins de confianza de la §8 quedan vacíos debajo de 0,9 y la predicción de fragilidad solo se puede mirar por el lado de cuántos ítems divergen, que es mucho más en español en los tres benchmarks (tabla de identidad)."
    )

    sec("Piezas co-reveladas y palabras rotas", "12.2", level=2)
    hdr = [
        "Benchmark",
        "Idioma",
        "Varios tokens, piezas en forwards distintos",
        "Varios tokens, dos piezas en el mismo forward",
        "L2R, varios tokens",
    ]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            p = one(f"{MECH}/coreveal_breaks.csv", benchmark=b, lang=lang, cell="pard")
            l2 = one(f"{MECH}/coreveal_breaks.csv", benchmark=b, lang=lang, cell="l2r")
            body.append(
                [
                    BENCH[b],
                    LANG[lang],
                    f"{num(p['rate_multi_other'], 1)} % ({p['broken_multi_other']} / {p['n_multi_other']})",
                    f"{num(p['rate_multi_within_co'], 1)} % ({p['broken_multi_within_co']} / {p['n_multi_within_co']})",
                    f"{num(l2['rate_multi_other'], 1)} % ({l2['broken_multi_other']} / {l2['n_multi_other']})",
                ]
            )
    TAB(
        hdr,
        body,
        [1.2, 0.9, 2.6, 2.6, 2.0],
        "Proporción de palabras rotas entre las palabras de varios tokens de PARD, según si dos de sus propias piezas salieron en el mismo forward.",
        [f"{MECH}/coreveal_breaks.csv"],
        "Rotas = non_word o splice (det2, Zipf 1,5), palabras no excluidas. Todos los ítems, sin la exclusión de IFEval: las tasas no son las de la sección 7. Las palabras de un token nunca salen rotas por esta métrica. Métrica no validada.",
        group_rows=(2, 4),
        font=8.2,
    )
    ff = one(f"{MECH}/coreveal_breaks.csv", benchmark="flores", lang="es", cell="pard")
    P(
        f"Las palabras de PARD con dos piezas propias reveladas juntas salen rotas mucho más seguido que las demás palabras de varios tokens, en los seis benchmark × idioma; en FLORES+ español, {num(ff['rate_multi_within_co'], 1)} % contra {num(ff['rate_multi_other'], 1)} % {M}. Son pocas palabras ({ff['n_multi_within_co']} de {int(ff['n_multi_within_co']) + int(ff['n_multi_other'])} en FLORES+ español), así que no explican todas las palabras rotas de más que tiene PARD; el resto aparece en palabras sin piezas co-reveladas, probablemente porque después de la primera divergencia las dos salidas siguen caminos distintos {H}."
    )
    hdr = [
        "Benchmark",
        "Idioma",
        "Tipo en la 1.ª divergencia",
        "Palabra rota en PARD",
        "La misma posición en L2R, rota",
    ]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            for c, cname in [
                ("co_word_internal", "pieza interna"),
                ("co_word_start", "inicio de palabra"),
            ]:
                r = one(f"{MECH}/first_div_word_broken.csv", benchmark=b, lang=lang, category=c)
                pn = int(r["pard_broken"]) + int(r["pard_ok"])
                ln = int(r["l2r_broken"]) + int(r["l2r_ok"])
                body.append(
                    [
                        BENCH[b],
                        LANG[lang],
                        cname,
                        f"{r['pard_broken']} de {pn}",
                        f"{r['l2r_broken']} de {ln}",
                    ]
                )
    TAB(
        hdr,
        body,
        [1.2, 0.9, 1.9, 2.0, 2.4],
        "¿La palabra donde PARD diverge queda rota?",
        [f"{MECH}/first_div_word_broken.csv"],
        "Se cuentan las palabras no excluidas por la métrica (las excluidas y los tokens fuera de toda palabra quedan afuera).",
        group_rows=(4, 8),
        font=8.2,
    )
    fi = one(
        f"{MECH}/first_div_word_broken.csv",
        benchmark="flores",
        lang="es",
        category="co_word_internal",
    )
    ii = one(
        f"{MECH}/first_div_word_broken.csv",
        benchmark="ifeval",
        lang="es",
        category="co_word_internal",
    )
    P(
        f"Cuando PARD diverge en una pieza interna de palabra, la palabra queda rota casi siempre: {fi['pard_broken']} de {int(fi['pard_broken']) + int(fi['pard_ok'])} en FLORES+ español y {ii['pard_broken']} de {int(ii['pard_broken']) + int(ii['pard_ok'])} en IFEval español {M}. En la misma posición, L2R tiene la palabra bien formada. Cuando diverge en un inicio de palabra, casi nunca queda una palabra rota: queda otra palabra válida, a veces con una omisión o una repetición gramatical que esta métrica no cuenta como rotura (ejemplos abajo)."
    )
    ex = rows(f"{MECH}/examples.csv")
    hdr = ["Ítem", "Tipo", "L2R", "PARD"]
    body = [
        [
            mono(r["sample_id"], 7),
            {
                "co_word_internal": "pieza interna",
                "co_word_start": "inicio",
                "co_punct_space": "puntuación",
            }.get(r["category"], r["category"]),
            escape(r["l2r_context"].replace("⏎", " ¶ "))
            .replace("[[", "<b>[")
            .replace("]]", "]</b>"),
            escape(r["pard_context"].replace("⏎", " ¶ "))
            .replace("[[", "<b>[")
            .replace("]]", "]</b>"),
        ]
        for r in ex
    ]
    TAB(
        hdr,
        body,
        [1.4, 1.1, 3.6, 3.6],
        "Ejemplos crudos: los tres primeros ítems (por id) de algunas combinaciones; entre corchetes, el primer token distinto.",
        [f"{MECH}/examples.csv"],
        "Ilustrativos, no representativos: son los primeros por id, no elegidos. ¶ = salto de línea.",
        font=7.8,
        group_rows=(3, 6, 9, 12),
    )
    P(
        f"Los ejemplos muestran los dos fallos típicos de revelar piezas sin ver a la izquierda: perder una pieza («rech<b>ó</b>» por «rech<b>az</b>ó», «versat<b>idad</b>» por «versat<b>il</b>idad») o repetirla («Olí<b>í</b>mpica», «Estamos<b>amos</b>amos», «deberías<b>ías</b>»). En inglés aparece lo mismo en nombres propios partidos en piezas («Oprah<b>frey</b>»). Son ejemplos, no una medición {H}."
    )

    sec("Regresión por ítem", "12.3", level=2)
    hdr = [
        "Benchmark",
        "Idioma",
        "Pares co-revelados en una palabra",
        "Todos los tokens co-revelados",
        "n",
    ]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            s1 = one(
                f"{MECH}/regression.csv",
                benchmark=b,
                lang=lang,
                model="delta ~ n_sameword + n_tokens",
                term="n_sameword",
            )
            s2 = one(
                f"{MECH}/regression.csv",
                benchmark=b,
                lang=lang,
                model="delta ~ n_coreveal + n_tokens",
                term="n_coreveal",
            )
            d = 3 if b == "flores" else 4
            body.append(
                [
                    BENCH[b],
                    LANG[lang],
                    f"{num(s1['coef'], d, True)} {ci(s1['ci_low'], s1['ci_high'], d)}",
                    f"{num(s2['coef'], d, True)} {ci(s2['ci_low'], s2['ci_high'], d)}",
                    s1["n_items"],
                ]
            )
    TAB(
        hdr,
        body,
        [1.2, 0.9, 2.8, 2.8, 0.6],
        "Pendiente de Δpuntaje = puntaje(L2R) − puntaje(PARD) por ítem contra conteos de la traza de PARD, ajustando por el largo de la salida.",
        [f"{MECH}/regression.csv"],
        "MGSM e IFEval: puntaje 0/1 por ítem; FLORES+: chrF++ de oración. OLS con IC por bootstrap de ítems (2.000 resamples, semilla 0). Exploratorio; las salidas largas tienen más co-revelados y más chances de diferir.",
        group_rows=(2, 4),
        font=8.2,
    )
    P(
        f"A nivel de ítem la señal es débil: casi todos los intervalos incluyen 0 o son muy chicos, y el signo cambia entre benchmarks {M}. La cantidad de piezas co-reveladas en una salida no predice, ítem por ítem, cuánto pierde PARD en puntaje. Encaja con lo de la sección 3: PARD rompe palabras en español, pero eso casi no mueve el puntaje de la tarea {H}."
    )


# --------------------------------------------------------------------------- 9 cost and length

FWD = f"{PLOTS}/data/fwd_table.csv"
FLO = f"{CK4}/analysis/flores"


def cost():
    sec("Costo y longitud: forwards por token y por palabra", "9")
    P(
        f"Descriptivo, no preregistrado. Forwards = pasadas del modelo contadas en el loop de decodificación (prefill, decode y commit), como cociente de sumas sobre los ítems de cada celda; el cache de bloque está prendido en todas las celdas de Fast-dLLM v2. Forwards por palabra = forwards / palabras de salida; tokens por palabra = tokens de contenido / palabras {M}."
    )
    hdr = [
        "Benchmark",
        "Idioma",
        "Celda",
        "Fwd / token",
        "Fwd / palabra",
        "Tokens / palabra",
        "Palabras",
    ]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            for role in ["qwen", "k1", "l2r", "pard"]:
                r = one(FWD, benchmark=b, lang=lang, role=role)
                body.append(
                    [
                        BENCH[b],
                        LANG[lang],
                        ROLE[role],
                        num(r["fwd_per_content_token"]),
                        num(r["fwd_per_word"]),
                        num(r["content_tokens_per_word"]),
                        num(r["mean_out_words"], 1),
                    ]
                )
    TAB(
        hdr,
        body,
        [1.2, 0.9, 2.0, 1.1, 1.2, 1.3, 1.0],
        "Forwards por token de contenido y por palabra de salida, y tokens por palabra.",
        [FWD],
        "Qwen AR: un forward por token. k = 1 y L2R: un token por paso (más algunos forwards de commit). El threshold τ 0,9 está en el archivo fuente.",
        group_rows=tuple(range(4, 24, 4)),
        font=7.8,
    )
    sv = {}
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            lw, pw = (
                fl(one(FWD, benchmark=b, lang=lang, role="l2r")["fwd_per_word"]),
                fl(one(FWD, benchmark=b, lang=lang, role="pard")["fwd_per_word"]),
            )
            sv[(b, lang)] = 1 - pw / lw
    P(
        f"<b>Cuánto ahorra PARD frente a L2R</b> en forwards por palabra: MGSM {pct(sv[('mgsm', 'es')], 0)} en español contra {pct(sv[('mgsm', 'en')], 0)} en inglés; FLORES+ {pct(sv[('flores', 'es')], 0)} contra {pct(sv[('flores', 'en')], 0)}; IFEval {pct(sv[('ifeval', 'es')], 0)} contra {pct(sv[('ifeval', 'en')], 0)} {M}. En MGSM y FLORES+ el español ahorra menos, en parte porque PARD paraleliza menos (sección 4) y en parte porque cada palabra en español lleva más tokens: con L2R, {num(one(FWD, benchmark='mgsm', lang='es', role='l2r')['content_tokens_per_word'])} contra {num(one(FWD, benchmark='mgsm', lang='en', role='l2r')['content_tokens_per_word'])} tokens por palabra en MGSM. Son tokens por palabra <i>de salida</i>, así que mezclan fertilidad y estilo de respuesta."
    )
    FIG(
        f"{PLOTS}/fig6-forwards-per-word.png",
        "Forwards por palabra de salida y palabras rotas por 100 palabras, por celda e idioma.",
        "Métrica de palabras rotas no validada.",
        [f"{PLOTS}/fig6-forwards-per-word.png", FWD, f"{PLOTS}/data/cells.csv"],
    )
    FIG(
        f"{PLOTS}/fig4-frontier.png",
        "Frontera actualizada (gráfico 33 del cp3): puntaje contra forwards por token, todas las celdas, con L2R y PARD en FLORES+ agregados.",
        "Eje x: forwards / tokens de contenido, la definición del cp3.",
        [f"{PLOTS}/fig4-frontier.png", f"{PLOTS}/data/cells.csv"],
    )

    sec("FLORES+: salidas truncadas y preámbulos", "9.1", level=2)
    P(
        "El puntaje de FLORES+ se calcula sobre el texto hasta el primer salto de línea. Mirando las salidas crudas aparece un patrón: el modelo escribe primero una línea como «Claro, aquí tienes la traducción al español de la frase en inglés:», salta de línea y recién ahí traduce. En ese caso <b>lo que se puntúa es el preámbulo</b>, y el chrF++ de la oración cae a un dígito o dos. Se cuenta como preámbulo una salida cuya primera línea termina en «:» y que sigue después del salto de línea. Es una heurística revisada a ojo sobre algunos ítems, no validada."
    )
    hdr = [
        "Celda",
        "Preámbulo, es",
        "Preámbulo, en",
        "Truncadas, es",
        "chrF++ medio de las truncadas, es",
    ]
    body = []
    for role in ["qwen", "k1", "tau", "l2r", "pard"]:
        pe, pn = (
            one(f"{FLO}/preambles.csv", cell=role, lang="es"),
            one(f"{FLO}/preambles.csv", cell=role, lang="en"),
        )
        tr = one(f"{PLOTS}/data/flores_truncation.csv", role=role, lang="es")
        body.append(
            [
                ROLE[role],
                f"{pct(pe['share'], 1)} ({pe['n_preamble']})",
                f"{pct(pn['share'], 1)} ({pn['n_preamble']})",
                pct(tr["share_truncated"], 1),
                num(tr["mean_chrf_sentence_truncated"], 1)
                + f" (vs {num(tr['mean_chrf_sentence_not_truncated'], 1)})",
            ]
        )
    TAB(
        hdr,
        body,
        [2.1, 1.7, 1.7, 1.5, 2.6],
        "FLORES+: salidas cuyo texto puntuado es solo un preámbulo, y salidas truncadas (de 962 por idioma).",
        [f"{FLO}/preambles.csv", f"{PLOTS}/data/flores_truncation.csv"],
        "Casi todas las truncadas (95-96 %) tienen un salto de línea: el modelo terminó una línea y siguió escribiendo hasta el cap.",
    )
    c = {(r["subset"], r["contrast"]): r for r in rows(f"{FLO}/contrasts.csv")}
    allp, clean = "all pairs", "no preamble in any cell"
    ncl = c[(clean, "G(L2R)")]["n_pairs"]
    hdr = [
        "Contraste (chrF++ de corpus)",
        "Todos los pares (962)",
        f"Sin preámbulo en ninguna celda ({ncl})",
    ]
    names = [
        ("Q1 = L2R - PARD (es)", "Q1 = L2R − PARD (es)"),
        ("Q2 = Q1_es - Q1_en", "Q2 = Q1 es − Q1 en"),
        ("k = 1 - L2R (es)", "k = 1 − L2R (es)"),
        ("k = 1 - L2R (en)", "k = 1 − L2R (en)"),
        ("G(L2R)", "G(L2R) contra Qwen"),
        ("G(PARD)", "G(PARD) contra Qwen"),
    ]
    body = [
        [
            label,
            f"{num(c[(allp, k)]['estimate'], 2, True)} {ci(c[(allp, k)]['ci95_low'], c[(allp, k)]['ci95_high'])}",
            f"{num(c[(clean, k)]['estimate'], 2, True)} {ci(c[(clean, k)]['ci95_low'], c[(clean, k)]['ci95_high'])}",
        ]
        for k, label in names
    ]
    TAB(
        hdr,
        body,
        [2.8, 2.6, 3.2],
        "Contrastes de FLORES+ con y sin los pares donde alguna celda puntúa un preámbulo.",
        [f"{FLO}/contrasts.csv"],
        "Bootstrap pareado por par (es y en juntos), 2.000 resamples, semilla 0. «Todos los pares» reproduce los valores preregistrados (Q1 0,40; Q2 0,23; G 4,05 y 4,28), lo que verifica el recálculo. Sensibilidad no preregistrada.",
    )
    P(
        f"<b>Q1 y Q2 no dependen de los preámbulos:</b> L2R y PARD los escriben casi en los mismos ítems, y sin esos pares Q1 queda en {num(c[(clean, 'Q1 = L2R - PARD (es)')]['estimate'], 2, True)} y Q2 en {num(c[(clean, 'Q2 = Q1_es - Q1_en')]['estimate'], 2, True)} chrF++ {M}. La lectura 1 (fila 3) no cambia."
    )
    P(
        f"<b>Otras dos lecturas sí cambian.</b> El orden de izquierda a derecha escribe preámbulos en español el doble de veces que el orden por confianza ({pct(one(f'{FLO}/preambles.csv', cell='l2r', lang='es')['share'], 0)} contra {pct(one(f'{FLO}/preambles.csv', cell='k1', lang='es')['share'], 0)}), y Qwen casi nunca ({pct(one(f'{FLO}/preambles.csv', cell='qwen', lang='es')['share'], 0)}) {M}. Sin esos pares, k = 1 − L2R en español pasa de {num(c[(allp, 'k = 1 - L2R (es)')]['estimate'], 2, True)} a {num(c[(clean, 'k = 1 - L2R (es)')]['estimate'], 2, True)} chrF++, o sea que L2R pasa a ganar. Y el déficit extra del español frente a Qwen en traducción, G(L2R), pasa de {num(c[(allp, 'G(L2R)')]['estimate'], 2, True)} a {num(c[(clean, 'G(L2R)')]['estimate'], 2, True)} {ci(c[(clean, 'G(L2R)')]['ci95_low'], c[(clean, 'G(L2R)')]['ci95_high'])}, que ya no se distingue de 0. Visto así, buena parte del déficit del español en FLORES+ es un formato de respuesta que el puntaje castiga, no una peor traducción {H}. Excluir pares es una sensibilidad: sacar un cuarto de los ítems puede cambiar la composición, y la heurística puede fallar."
    )


# --------------------------------------------------------------------------- 11 fidelity


def fid(b, lang, subset):
    r = [
        x
        for x in rows(f"{PLOTS}/data/fidelity.csv")
        if x["benchmark"] == b
        and x["lang"] == lang
        and x["cell"] == "l2r"
        and x["subset"] == subset
        and x["reading"] == "strip_math"
    ]
    return r[0]["lpr"]


def fidelity():
    sec("Fidelidad de idioma", "11")
    F_ = f"{PLOTS}/data/fidelity.csv"
    P(
        "Descriptivo. <i>language_fidelity@1</i>: proporción de respuestas cuyas líneas de al menos 5 palabras están todas en el idioma pedido (fastText lid.176, umbral 0,3; lectura <i>strip_math</i>). IC por bootstrap agrupado por prompt."
    )
    hdr = ["Benchmark", "Idioma", "L2R [IC95]", "PARD [IC95]"]
    body = []
    for b in ["mgsm", "flores", "ifeval"]:
        for lang in ["es", "en"]:
            cells = []
            for cell in ["l2r", "pard"]:
                hits = [
                    r
                    for r in rows(F_)
                    if r["benchmark"] == b
                    and r["lang"] == lang
                    and r["cell"].startswith(cell)
                    and r["subset"] == "all"
                    and r["reading"] == "strip_math"
                ]
                cells.append(
                    f"{num(hits[0]['lpr'], 3)} {ci(hits[0]['lpr_ci95_low'], hits[0]['lpr_ci95_high'], 3, False)} ({hits[0]['n_pass']}/{hits[0]['n_evaluated']})"
                    if hits
                    else "no calculada (PARD del cp3)"
                )
            body.append([BENCH[b], LANG[lang], *cells])
    TAB(
        hdr,
        body,
        [1.3, 1.0, 3.3, 3.3],
        "Fidelidad de idioma por celda.",
        [F_],
        "PARD en IFEval viene del cp3, que no tiene resumen de fidelidad.",
        group_rows=(2, 4),
        font=8.2,
    )
    P(
        f"L2R y PARD tienen la misma fidelidad de idioma donde las dos están medidas {M}. La más baja es IFEval en español con L2R ({num(fid('ifeval', 'es', 'all'), 3)}). La mayoría de esas fallas salen de los ítems que piden responder en otro idioma: sin ellos (subconjunto <i>same_lang</i>) sube a {num(fid('ifeval', 'es', 'same_lang'), 3)}. En FLORES+ español, las líneas que fallan se detectan casi siempre como inglés (según <i>RESULT.md</i>), lo que encaja con los preámbulos y los ecos de la oración fuente de la sección 9.1 {H}."
    )


# --------------------------------------------------------------------------- registration

sections.EXTRA.append(cost)
sections.EXTRA_LATE.append(fidelity)
sections.EXTRA_LATE.append(mechanism)
_ = (CK4, ROLE, fl, B)
