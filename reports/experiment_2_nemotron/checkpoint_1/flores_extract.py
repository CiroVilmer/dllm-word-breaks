"""Re-export shim: the FLORES+ translation extractor moved to
`dllm_planners.scoring.flores_extract` (plan 2026-12-02-nemotron-spanish-finetune, Task 10), so the
fine-tune report (`analysis/ft_es.py`) and these checkpoint-1 scripts share one copy. The
checkpoint-1 scripts (`flores_rescore.py`, `validation.py`) still import `flores_extract` from this
folder; self-checks: `python reports/experiment_2_nemotron/checkpoint_1/flores_extract.py`.
"""

from __future__ import annotations

from dllm_planners.scoring.flores_extract import (  # noqa: F401
    _CASES,
    LABEL_WORDS,
    MARKS,
    MAX_LABEL_LINES,
    MAX_LABEL_WORDS,
    QUOTES,
    VERB_LABEL,
    Extract,
    _core,
    _inline_label_end,
    _is_label,
    _lines,
    _norm,
    _selfcheck,
    clean,
    extract,
)

if __name__ == "__main__":
    _selfcheck()
