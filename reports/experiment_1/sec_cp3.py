# ruff: noqa: E501
"""Section 5: checkpoint 3 (in progress): planned content only."""

from __future__ import annotations

from common import PROMPT, B, P, sec


def build():
    sec("Checkpoint 3 (en curso): resultados próximamente", 5)
    P(
        "Sin resultados en el repositorio todavía. Plan ("
        + PROMPT.split("/")[-1]
        + ", “Checkpoint 3”), todo descriptivo, Fast-dLLM v2 a batch 16 en español e inglés:",
        "body0",
    )
    B(
        [
            "<b>Frontera:</b> one-per-word y random-paced a k = 4 y k = 8 en MGSM e IFEval (los puntos k = 2 y co-reveal se reutilizan).",
            "<b>PARD:</b> threshold-prefix × co-reveal en su configuración oficial (τ = 0,9 esperado), MGSM e IFEval, frente a la celda τ = 0,9 del checkpoint 1.",
            "<b>Ancla AR:</b> Qwen2.5-7B-Instruct en MGSM, FLORES+ e IFEval: puntajes y word breaks (tabla 39).",
            "<b>Salidas:</b> gráfico 33 (frontera: palabras rotas y puntaje frente a forwards por palabra, todos los modelos y planners), tabla 39 y contrastes pareados.",
        ]
    )
