# ruff: noqa: E501
"""Builds the checkpoint 4 analysis report (Spanish PDF): L2R vs PARD on Fast-dLLM v2 7B, question by
question (preregistration §3 to §8). Run from the repository root:

    uv run --no-project --with reportlab --with pillow python reports/checkpoint_4/completo/build_pdf.py

Reads only CSV files written by the analysis scripts:
- results/comparison-final/checkpoint-4/analysis/tables/ (scripts/checkpoint4.py, preregistered);
- results/comparison-final/checkpoint-4/analysis/mechanism/ (mechanism.py, exploratory §8);
- results/comparison-final/checkpoint-4/plots/ (make_plots.py: figures and descriptive extras);
- results/comparison-final/checkpoint-3/tables/table39.csv (Qwen2.5-7B AR anchor).
Writes reports/checkpoint_4/completo/checkpoint-4-analisis.pdf. Layout from reports/experiment_1/pdfkit.py.
Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.
Not reviewed by a human.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "experiment_1"))

import pdfkit  # noqa: E402

pdfkit.HEADER = "Checkpoint 4 · análisis de resultados · sin revisión humana · métrica de palabras rotas sin validar"

import sections  # noqa: E402
from pdfkit import Doc  # noqa: E402

PDF = HERE / "checkpoint-4-analisis.pdf"


def main() -> None:
    story = sections.build()
    doc = Doc(
        PDF,
        title="Checkpoint 4: análisis de resultados",
        author="dllm-planners (Claude Code, para Ciro)",
    )
    doc.multiBuild(story)
    print(f"wrote {PDF.relative_to(HERE.parents[2])} ({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
