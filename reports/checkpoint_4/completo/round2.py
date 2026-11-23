# ruff: noqa: E501
"""Annex B of the full checkpoint 4 report: the second measurement round (2026-11-22), behind the short
critical reading (reports/checkpoint_4/). Registered into sections.EXTRA_END when imported."""

from __future__ import annotations

import sections
from data import BENCH, CK4, LANG, ROLE, ci, num, one, pct, rows
from story import TAB, B, H, M, P, sec

FLO = f"{CK4}/analysis/flores"
IFE = f"{CK4}/analysis/ifeval"
STY = f"{CK4}/analysis/style"
NEM = f"{CK4}/analysis/nemotron"
CELLNAME = {**ROLE, "k2": "co-reveal k = 2", "k4": "co-reveal k = 4", "k8": "co-reveal k = 8"}


def annex():
    sec("Anexo: segunda ronda de medición (2026-11-22)", "B")
    P(
        f"Mediciones hechas después de discutir el Cuadro 13, antes de redactar la lectura crítica (<i>reports/checkpoint_4/</i>). Son sensibilidades y descriptivos, no preregistrados. Los puntajes oficiales no cambian. Cada script verifica primero que reproduce el puntaje oficial: el chrF++ de las 8 celdas de FLORES+ y el nivel de prompt de las 4 celdas de IFEval coinciden exactamente con los <i>items.csv</i> {M}."
    )

    sec("FLORES+ con la línea de la traducción", "B.1", level=2)
    P(
        "Regla: si la primera línea termina en «:» y hay más texto, se puntúa la primera línea no vacía siguiente; si no, la primera línea, como en el puntaje oficial. Se aplica a todas las celdas de FLORES+ con run dirs."
    )
    hdr = [
        "Celda",
        "es: oficial",
        "es: traducción",
        "en: oficial",
        "en: traducción",
        "Ítems cambiados (es / en)",
    ]
    body = []
    for c in ["qwen", "k1", "k2", "k4", "k8", "tau", "l2r", "pard"]:
        e, n = (
            one(f"{FLO}/rescored.csv", cell=c, lang="es"),
            one(f"{FLO}/rescored.csv", cell=c, lang="en"),
        )
        body.append(
            [
                CELLNAME[c],
                num(e["chrf_official"]),
                num(e["chrf_translation_line"]),
                num(n["chrf_official"]),
                num(n["chrf_translation_line"]),
                f"{e['n_changed']} / {n['n_changed']}",
            ]
        )
    TAB(
        hdr,
        body,
        [2.2, 1.3, 1.4, 1.3, 1.4, 1.8],
        "chrF++ de corpus con el corte oficial y con la línea de la traducción.",
        [f"{FLO}/rescored.csv"],
    )
    c = {(r["cut"], r["contrast"]): r for r in rows(f"{FLO}/rescored_contrasts.csv")}
    names = (
        ["Q1 = L2R - PARD (es)", "Q2 = Q1_es - Q1_en", "k1 - L2R (es)"]
        + [f"G({x}) = gap({x}) - gap(qwen)" for x in ["k1", "k2", "k4", "k8", "tau", "l2r", "pard"]]
        + [f"interaction {x} vs k1 = ({x}-k1)_es - ({x}-k1)_en" for x in ["k2", "k4", "k8", "tau"]]
    )
    hdr = ["Contraste (chrF++)", "Oficial [IC95]", "Línea de la traducción [IC95]"]
    body = [
        [
            n.replace(" - ", " − ")
            .replace("gap(qwen)", "brecha Qwen")
            .replace("gap(", "brecha ")
            .replace(") - ", " − "),
            f"{num(c[('official', n)]['estimate'], 2, True)} {ci(c[('official', n)]['ci95_low'], c[('official', n)]['ci95_high'])}",
            f"{num(c[('translation_line', n)]['estimate'], 2, True)} {ci(c[('translation_line', n)]['ci95_low'], c[('translation_line', n)]['ci95_high'])}",
        ]
        for n in names
    ]
    TAB(
        hdr,
        body,
        [3.6, 2.4, 2.6],
        "Contrastes de FLORES+ con los dos cortes (962 pares; bootstrap pareado, 2.000 resamples, semilla 0).",
        [f"{FLO}/rescored_contrasts.csv"],
        "G(X) = brecha en − es de X − brecha en − es de Qwen. Interacción = (X − k = 1) en español − (X − k = 1) en inglés.",
        group_rows=(3, 10),
        font=8.0,
    )
    P(
        f"Con la línea de la traducción, la brecha extra del español frente a Qwen desaparece para k = 1, threshold, L2R y PARD, y se mantiene para co-reveal con k ≥ 2 {M}. Q1 y Q2 no cambian."
    )

    sec("IFEval por tipo de instrucción", "B.2", level=2)
    P(
        "Re-puntuación de las salidas guardadas con lm-eval 0.4.13, por instrucción y en modo estricto. Los ids de español e inglés se alinean sacando el prefijo «es:» y unificando las variantes de mayúsculas y minúsculas. Los verificadores difieren por idioma (spaCy y langdetect en español; NLTK y regex en inglés), pero la brecha extra G resta la de Qwen, que tiene la misma diferencia."
    )
    K = {(r["cell"], r["lang"], r["kind"]): r for r in rows(f"{IFE}/kinds.csv")}
    hdr = [
        "Tipo",
        "n (es)",
        "Qwen es / en",
        "k = 1 es / en",
        "L2R es / en",
        "PARD es / en",
        "G(L2R) pp",
    ]
    body = []
    for kind in sorted({k for (_, _, k) in K}):
        r = rate_of(K, kind)
        g = (r("l2r", "en") - r("l2r", "es")) - (r("qwen", "en") - r("qwen", "es"))
        body.append(
            [
                kind,
                K[("qwen", "es", kind)]["n"],
                f"{num(100 * r('qwen', 'es'), 1)} / {num(100 * r('qwen', 'en'), 1)}",
                f"{num(100 * r('k1', 'es'), 1)} / {num(100 * r('k1', 'en'), 1)}",
                f"{num(100 * r('l2r', 'es'), 1)} / {num(100 * r('l2r', 'en'), 1)}",
                f"{num(100 * r('pard', 'es'), 1)} / {num(100 * r('pard', 'en'), 1)}",
                num(100 * g, 1, True),
            ]
        )
    TAB(
        hdr,
        body,
        [2.3, 0.8, 1.6, 1.6, 1.6, 1.6, 1.2],
        "Instrucciones cumplidas (estricto, %) por tipo, idioma y celda.",
        [f"{IFE}/kinds.csv"],
        font=7.8,
    )
    inst = {(r["cell"], r["lang"], r["instruction"]): r for r in rows(f"{IFE}/instructions.csv")}
    hdr = ["Instrucción", "n (es)", "Qwen es / en", "L2R es / en", "G(L2R) pp"]
    body = []
    for iid in [
        "punctuation:no_comma",
        "startend:end_checker",
        "change_case:lowercase",
        "length_constraints:number_paragraphs",
        "keywords:frequency",
        "keywords:forbidden_words",
    ]:
        r = rate_of(inst, iid)
        g = (r("l2r", "en") - r("l2r", "es")) - (r("qwen", "en") - r("qwen", "es"))
        body.append(
            [
                iid,
                inst[("qwen", "es", iid)]["n"],
                f"{num(100 * r('qwen', 'es'), 1)} / {num(100 * r('qwen', 'en'), 1)}",
                f"{num(100 * r('l2r', 'es'), 1)} / {num(100 * r('l2r', 'en'), 1)}",
                num(100 * g, 1, True),
            ]
        )
    TAB(
        hdr,
        body,
        [3.4, 0.8, 1.8, 1.8, 1.2],
        "Instrucciones con la mayor diferencia entre modelos (selección; la lista completa está en la fuente).",
        [f"{IFE}/instructions.csv"],
        font=8.0,
    )
    hdr = ["Subconjunto", "Pares", "Brecha Qwen", "Brecha L2R", "G(L2R) [IC95]", "G(PARD) [IC95]"]
    body = []
    for subset in ["all pairs", "without no_comma / end_checker"]:
        rq, rl, rp = (
            one(f"{STY}/ifeval_gap.csv", subset=subset, cell=x) for x in ["qwen", "l2r", "pard"]
        )
        body.append(
            [
                "todos" if subset == "all pairs" else "sin no_comma ni end_checker",
                rq["n_pairs"],
                num(rq["gap_en_minus_es_pp"], 1, True),
                num(rl["gap_en_minus_es_pp"], 1, True),
                f"{num(rl['G_pp'], 1, True)} {ci(rl['G_ci95_low'], rl['G_ci95_high'], 1)}",
                f"{num(rp['G_pp'], 1, True)} {ci(rp['G_ci95_low'], rp['G_ci95_high'], 1)}",
            ]
        )
    TAB(
        hdr,
        body,
        [2.6, 0.7, 1.2, 1.2, 1.9, 1.9],
        "IFEval: brecha extra del español con y sin los pares que llevan esas dos instrucciones (pp).",
        [f"{STY}/ifeval_gap.csv"],
        "Bootstrap pareado por par, 2.000 resamples, semilla 0.",
    )
    hdr = ["Celda", "Español", "Inglés"]
    body = [
        [
            ROLE[x],
            f"{one(f'{STY}/signoffs.csv', cell=x, lang='es')['n_signoff']} ({pct(one(f'{STY}/signoffs.csv', cell=x, lang='es')['share'], 1)})",
            f"{one(f'{STY}/signoffs.csv', cell=x, lang='en')['n_signoff']} ({pct(one(f'{STY}/signoffs.csv', cell=x, lang='en')['share'], 1)})",
        ]
        for x in ["qwen", "l2r", "pard"]
    ]
    TAB(
        hdr,
        body,
        [2.4, 2.0, 2.0],
        "IFEval: salidas con una frase de despedida («Espero que esto te ayude», «¡Que tengas un gran día!», «I hope this helps»…), de 491 por idioma.",
        [f"{STY}/signoffs.csv"],
        f"Conteo por regex, aproximado {H}.",
    )

    sec("MGSM: ítems ganados y perdidos, y extracción", "B.3", level=2)
    hdr = [
        "Celda",
        "Idioma",
        "Qwen bien, celda mal",
        "Qwen mal, celda bien",
        "De los perdidos, sin el número correcto en la salida",
    ]
    body = [
        [
            ROLE[r["cell"]],
            LANG[r["lang"]],
            r["qwen_right_cell_wrong"],
            r["qwen_wrong_cell_right"],
            r["lost_gold_absent"],
        ]
        for r in rows(f"{STY}/mgsm_overlap.csv")
    ]
    TAB(
        hdr,
        body,
        [1.6, 1.0, 1.6, 1.6, 3.0],
        "MGSM: ítems que cambian entre Qwen y cada celda de Fast-dLLM (200 por idioma).",
        [f"{STY}/mgsm_overlap.csv"],
        "«Sin el número correcto en la salida»: el número correcto no aparece en ningún lado del texto, así que es un error de razonamiento y no de extracción.",
        group_rows=(2,),
    )
    st = rows(f"{STY}/mgsm_strict.csv")
    P(
        f"El puntaje secundario <i>strict-match</i> (pide «La respuesta es…» o «The answer is…») da {pct(max(float(r['strict_match']) for r in st), 0)} en todas las celdas, porque el prompt no pide esa frase: no sirve para comparar {M}. Un extractor alternativo que toma el número de la última oración de conclusión rescata 4 ítems en español tanto en Qwen como en L2R: el artefacto del extractor es chico y parejo entre modelos (conteo ad hoc, no guardado en un CSV)."
    )

    sec("Idioma de los datos de adaptación", "B.4", level=2)
    hdr = ["Archivo de LLaMA-Nemotron", "Campo", "n", "Inglés", "Español", "Otros"]
    body = [
        [
            r["file"].replace("SFT/", "").replace("RL/", "RL: ").replace(".jsonl", ""),
            "prompt" if r["field"] == "input" else "respuesta",
            r["n"],
            r["en"],
            r["es"],
            (r["top_other"] or r["other"]).replace(";", "; "),
        ]
        for r in rows(f"{NEM}/language.csv")
    ]
    TAB(
        hdr,
        body,
        [3.0, 1.0, 0.6, 0.8, 0.8, 3.0],
        "Idioma detectado (langdetect) en 200 registros por archivo, muestreados por rangos de bytes en offsets aleatorios (semilla 0).",
        [f"{NEM}/language.csv"],
        "El paper usa «un subconjunto» de este dataset sin decir cuál: esto describe el dataset, no el subconjunto exacto. El split RL de instruction following no trae respuesta («short»). Muestrear por offset favorece las filas largas.",
        font=7.8,
        group_rows=(4, 8, 10, 12, 14),
    )
    P(f"Ninguno de los 1.600 registros muestreados está en español {M}.")


def fl_(v):
    return float(v)


def rate_of(table, key):
    def r(cl, lg):
        return fl_(table[(cl, lg, key)]["strict_rate"])

    return r


sections.EXTRA_END.append(annex)
_ = (BENCH, B)
