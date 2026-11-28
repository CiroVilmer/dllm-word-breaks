"""Nemotron-Labs-Diffusion-3B smoke (design §6, E2): parity, padding, memory, quality, agreement
and saturation, then report.md + report.json.

Usage:
    uv run python scripts/nemotron_smoke.py --out-dir results/nemotron/smoke \
        [--stub] [--sections parity,padding,memory,quality,agreement,saturation] \
        [--batch-sizes 16,32,64] [--quality-batch B] [--seed 0] \
        [--n-parity 32] [--n-padding 8] [--n-agreement 64] [--n-quality 100] [--n-saturation 50] \
        [--max-new-tokens 512] [--datasets-dir datasets]

Without `--stub` it decodes on GPU (bf16, CUDA): HUMAN-RUN, ask first. The weights must already
be in the local HF cache (`uv run python scripts/download_models.py nemotron-labs-diffusion-3b`);
the smoke never downloads them. `--stub`: CPU, a tiny random-weight model from the real remote
code (config, code and tokenizer from the local HF cache), tiny sizes; checks the mechanics only.

Each section writes `<out>/sections/<name>.json` and `<out>/raw/<name>.jsonl.gz` when it
finishes; `--sections` redoes only the named ones, and both reports are always rebuilt from every
section file present. Exit 1 when a section run in this invocation recorded an error or
`pass: false` (they are printed). Logic: `dllm_planners.analysis.nemotron_smoke`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(",") if x.strip())


def main(argv: list[str] | None = None, *, scorer=None) -> int:
    from dllm_planners.analysis import nemotron_smoke as S

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stub", action="store_true", help="CPU, tiny random-weight model")
    p.add_argument("--sections", default=",".join(S.SECTIONS))
    p.add_argument("--batch-sizes", type=_ints, default=None, help="default 16,32,64 (stub 2,4)")
    p.add_argument("--quality-batch", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=None, help="default 512 (stub 64)")
    p.add_argument("--n-parity", type=int, default=None, help="default 32 (16 es, 16 en)")
    p.add_argument("--n-padding", type=int, default=None, help="default 8")
    p.add_argument("--n-agreement", type=int, default=None, help="default 64 (32 es, 32 en)")
    p.add_argument("--n-quality", type=int, default=None, help="default 100 per language")
    p.add_argument("--n-saturation", type=int, default=None, help="default 50 per cell")
    p.add_argument("--datasets-dir", type=Path, default=ROOT / "datasets")
    a = p.parse_args(argv)

    sizes = {
        "batch_sizes": a.batch_sizes,
        "max_new_tokens": a.max_new_tokens,
        "n_parity": a.n_parity,
        "n_padding": a.n_padding,
        "n_agreement": a.n_agreement,
        "n_quality": a.n_quality,
        "n_saturation": a.n_saturation,
    }
    cfg = S.SmokeConfig(
        out_dir=a.out_dir,
        datasets_dir=a.datasets_dir,
        sections=tuple(x.strip() for x in a.sections.split(",") if x.strip()),
        quality_batch=a.quality_batch,
        seed=a.seed,
    )
    if a.stub:
        cfg = S.stub_config(cfg, **sizes)
    explicit = {k: v for k, v in sizes.items() if v is not None}
    if explicit:
        from dataclasses import replace

        cfg = replace(cfg, **explicit)
    report = S.run_smoke(cfg, scorer=scorer)
    print(f"report: {a.out_dir / 'report.md'}  {a.out_dir / 'report.json'}")
    print(f"proposal (awaiting approval): {report['proposal']}")
    # only the sections run in this invocation decide the exit code
    failed = S.failed_sections(report, cfg.sections)
    if failed:
        print(f"FAILED sections (error or pass: false): {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
