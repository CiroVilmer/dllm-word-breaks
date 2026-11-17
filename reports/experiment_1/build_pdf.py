# ruff: noqa: E501
"""Builds the short results compendium of the comparison experiment (experiment 1): checkpoints 0 to 3.
Run from the repository root:

    uv run --no-project --with reportlab --with pillow python reports/experiment_1/build_pdf.py

Writes reports/experiment_1/experimento-1-resultados.pdf and numbers.md (the list of figures and tables
with their source files). Every number is read from its source file through a locator (registry.py).
Check with check_numbers.py. No analysis. Not reviewed by a human.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
from common import CK1, PROMPT, B, P, X, add, mono, sec, table  # noqa: E402
from pdfkit import Doc, box, para, toc  # noqa: E402
from reportlab.platypus import PageBreak, Spacer  # noqa: E402

PDF = HERE / "experimento-1-resultados.pdf"
TITLE = "Experimento 1: resultados de los checkpoints 0 a 3"


def cover():
    X.section = "Portada"
    add(Spacer(1, 1.2 * 28.35))
    add(
        para(
            "Experimento 1 (comparación de planners)<br/>Resultados de los checkpoints 0 a 3",
            "title",
        )
    )
    add(
        para(
            "Planners de modelos de difusión enmascarada en español e inglés · Fast-dLLM v2 7B",
            "subtitle",
        )
    )
    add(Spacer(1, 8))
    add(
        para(
            "Procesamiento del Lenguaje Natural · Universidad de San Andrés · 15 de noviembre de 2026",
            "center",
        )
    )
    add(Spacer(1, 12))
    add(
        box(
            "COMPENDIO DE RESULTADOS: SIN ANÁLISIS Y SIN REVISIÓN HUMANA",
            [
                "Reúne, por checkpoint, las tablas y los gráficos principales del experimento de comparación que están en el repositorio "
                "(commit 1e2b0e9), cada uno con su archivo fuente y una línea sobre qué muestra. No hay interpretaciones ni conclusiones: "
                "es el punto de partida para los análisis del equipo. Los diagnósticos, el detalle por ítem y los costos completos quedan en los "
                + mono("RESULT.md")
                + " y "
                + mono("COST.md")
                + " de cada checkpoint.",
                "<b>Estado.</b> Nada fue revisado por un humano, salvo las aprobaciones de checkpoint (HUMAN_APPROVED de los checkpoints 1 y 2). "
                "La métrica de palabras rotas no está validada (tabla 36 ausente: no hay etiquetas humanas). El checkpoint 3 terminó y todavía no tiene HUMAN_APPROVED.",
            ],
        )
    )
    add(Spacer(1, 4))
    add(para("<b>Índice</b>", "h1nonum"))
    add(toc())
    add(PageBreak())


def how_to_read():
    sec("Cómo leer este documento", 1)
    P(
        "Cada checkpoint tiene su pregunta, su configuración en dos o tres líneas y sus resultados. Debajo de cada cuadro o figura figura el archivo del que sale; "
        "“tabla 37” o “gráfico 30” es la numeración del plan ("
        + mono("prompt-final.md")
        + "). Coma decimal; intervalos [inferior; superior]. "
        "Las marcas <i>[medido]</i> e <i>[hipótesis]</i> son las de los archivos fuente.",
        "body0",
    )
    rows = [
        [
            "Modelo",
            "Fast-dLLM v2 7B: bloque 32, sub-bloque 8, caché de sub-bloque, greedy, batch 16 (filas terminadas “keep”); NVIDIA L4, bf16, semilla 0.",
        ],
        [
            "Planners",
            "top-k (k tokens por paso dentro del sub-bloque) o threshold τ = 0,9, con co-reveal; brazos de agrupamiento a k = 2 (checkpoint 2) y a k = 4 y 8 (checkpoint 3); PARD (threshold-prefix, τ = 0,9) en el checkpoint 3.",
        ],
        [
            "Benchmarks",
            "MGSM (exact match), FLORES+ (chrF++ de corpus; en→es es la condición español) e IFEval (prompt-level strict). "
            "Ítems principales por idioma: MGSM 200, FLORES+ 962, IFEval 491; 50 de piloto por benchmark, solo en el checkpoint 0.",
        ],
        [
            "Controles",
            "LLaDA-8B-Instruct (batch 1, 25 % de los ítems, checkpoint 1); Qwen2.5-7B-Instruct (HF generate; memoria en el checkpoint 0, ancla en el checkpoint 3).",
        ],
    ]
    table(
        ["", "Configuración común"],
        rows,
        [1.6, 10.0],
        "Configuración común.",
        [PROMPT],
        font=8.0,
    )
    excl = X.row(f"{CK1}/tables/table37.csv", scope="pooled")("n_excluded_pairs", 0)
    rows = [
        [
            "Word breaks (WB/100)",
            "(non_word + splice) por 100 palabras \\p{L}+, detector det2, umbral Zipf τ_Z 1,5 (2,0 como sensibilidad). Es la métrica de decisión desde el checkpoint 1; "
            f"deja fuera los {excl} pares de IFEval que piden responder en otro idioma, salvo donde se indica “sin exclusión”.",
        ],
        [
            "Palabras rotas (todos los subtipos)",
            "non_word + splice + duplicate por 100 palabras; la métrica del checkpoint 0, con el detector anterior (det1).",
        ],
        [
            "Repetición; loops",
            "Duplicados por 100 palabras; muestra en loop = muestra cuyos duplicados son al menos el 15 % de sus palabras.",
        ],
        [
            "Tokens por forward; forwards por palabra; forwards por token",
            "Tokens de contenido por forward que reveló al menos uno; (decode + commit) forwards por palabra de salida; (decode + commit) forwards por token de contenido (gráfico 33 y PARD frente a threshold, checkpoint 3).",
        ],
        ["Faltante", "Pasos en los que un brazo revela menos de k = min(k, candidatos) tokens."],
        [
            "Intervalos",
            "IC95 bootstrap percentil: pareado por ítem para los contrastes (10.000 remuestreos, semilla 0, es y en juntos, estratos por benchmark; en el checkpoint 3, es y en por separado); por celda para los puntajes y, en el checkpoint 3, para los word breaks de cada celda.",
        ],
        [
            "Etiqueta de la tabla 37",
            "Margen 1 WB/100. No si el IC90 cae en (−1; +1); Yes si el IC95 está entero sobre 0; Reverse si está entero bajo 0; si no, Inconclusive. Validación: “unvalidated” sin etiquetas humanas.",
        ],
    ]
    table(
        ["Término", "Definición"],
        rows,
        [2.6, 9.0],
        "Métricas.",
        [PROMPT, f"{CK1}/tables/table37.csv"],
        font=8.0,
    )


def appendix():
    sec("Fuentes y cómo regenerar", "A", 1)
    P(
        "Todos los números salen de archivos commiteados en "
        + mono("results/")
        + "; ninguno de filas por ítem fuera de git. "
        "Los resúmenes del piloto con el detector det1 se leen en el commit "
        + mono(common.DET1)
        + ". "
        + mono("reports/experiment_1/numbers.md")
        + " lista cada cuadro y figura con sus archivos fuente.",
        "left",
    )
    P(
        "Regenerar: "
        + mono(
            "uv run --no-project --with reportlab --with pillow python reports/experiment_1/build_pdf.py"
        )
        + ". "
        "Verificar: "
        + mono(
            "uv run --no-project --with reportlab --with pillow --with pypdf python reports/experiment_1/check_numbers.py"
        )
        + ", "
        "que rearma los cuadros, vuelve a leer cada número de su archivo fuente y comprueba que aparece igual en la página del cuadro en el PDF.",
        "left",
    )
    sec("Cómo funciona PARD", "B", 1)
    P(
        "<b>PARD</b> (Hou y Kwok, arXiv 2607.24306) usa el mismo criterio de confianza que el umbral "
        "(τ = 0,9), pero solo acepta el prefijo contiguo desde la izquierda: en cada forward revela, "
        "de izquierda a derecha, las posiciones enmascaradas del sub-bloque que superan τ, y se detiene "
        "en la primera que no; si ninguna lo supera, revela la de más a la izquierda. Genera en orden "
        "izquierda-a-derecha, como un modelo autoregresivo, pero puede aceptar varios tokens en un mismo "
        "forward. El umbral, en cambio, acepta cualquier posición que supere τ, aunque tenga posiciones "
        "sin revelar a su izquierda.",
        "left",
    )


def build_story():
    import sec_cp0
    import sec_cp1
    import sec_cp2
    import sec_cp3

    common.reset()
    cover()
    how_to_read()
    sec_cp0.build()
    sec_cp1.build()
    sec_cp2.build()
    sec_cp3.build()
    appendix()


def main():
    build_story()
    doc = Doc(
        PDF,
        title=TITLE,
        author="Claude Code (agente), sin revisión humana",
        subject="Compendio de resultados del experimento de comparación",
    )
    doc.multiBuild(common.ST)
    n_tab = sum(1 for c in common.ITEMS if c["kind"] == "table")
    n_fig = sum(1 for c in common.ITEMS if c["kind"] == "png")
    print(f"{doc.page} pages, {n_tab} tables, {n_fig} figures, {len(X.used)} printed numbers")
    lines = [
        "# Cuadros y figuras de `experimento-1-resultados.pdf`",
        "",
        "Generado por `build_pdf.py`. Cada cuadro y figura del PDF con su página y sus archivos fuente. "
        "`check_numbers.py` comprueba que cada número de cada cuadro es el de su archivo fuente.",
        "",
        "| Sección | Cuadro / figura | Página | Fuente |",
        "|---|---|---|---|",
    ]
    for c in common.ITEMS:
        if c["kind"] == "text":
            continue
        label = f"{'Cuadro' if c['kind'] == 'table' else 'Figura'} {c.get('num')}"
        files = "<br>".join(f"`{p}`" for p in c["paths"])
        lines.append(f"| {c['section']} | {label} | {c.get('page')} | {files} |")
    (HERE / "numbers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


_ = (CK1, B)

if __name__ == "__main__":
    main()
