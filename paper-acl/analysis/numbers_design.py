"""Design constants cited in Setup and in the appendix. Each one is a `literal`: the named file
states it, and the checker looks for the pattern again. Paths are relative to the data root."""

from __future__ import annotations

from paperlib import Registry

PROFILES = "src/dllm_planners/runs/profiles.py"
BENCH = "src/dllm_planners/data/benchmarks.py"
BW = "src/dllm_planners/metrics/broken_words_v2.py"
T37 = "src/dllm_planners/analysis/table37.py"
CONTRASTS = "src/dllm_planners/analysis/contrasts.py"
CP1 = "configs/experiments/cp1-main-{}.yaml"


def register(reg: Registry) -> None:
    lit = reg.literal
    # Decoding of Fast-dLLM v2: block 32, sub-block 8 (the planner's window), batch 16.
    lit("design.fd.block", 32, "int", rel=PROFILES, pattern=r"BLOCK_SIZE = 32\b")
    lit("design.fd.subblock", 8, "int", rel=PROFILES, pattern=r"WINDOW_SIZE = 8\b")
    lit("design.fd.batch", 16, "int", rel=CP1.format("mgsm"), pattern=r"batch: \[16\]")
    lit(
        "design.qwen.batch",
        16,
        "int",
        rel="configs/experiments/cp3-ar-mgsm.yaml",
        pattern=r"global batch 16",
    )
    lit(
        "design.llada.batch",
        1,
        "int",
        rel="configs/experiments/cp1-llada-mgsm.yaml",
        pattern=r"batch 1\b",
    )
    lit("design.tau", 0.9, ".1f", rel=CP1.format("mgsm"), pattern=r"kind: threshold, tau: \[0\.9\]")
    # Token caps per benchmark.
    lit("design.maxnew.mgsm", 512, "int", rel=CP1.format("mgsm"), pattern=r"max_new_tokens: 512")
    lit(
        "design.maxnew.flores", 128, "int", rel=CP1.format("flores"), pattern=r"max_new_tokens: 128"
    )
    lit(
        "design.maxnew.ifeval",
        1280,
        "int",
        rel=CP1.format("ifeval"),
        pattern=r"max_new_tokens: 1280",
    )
    # Pilot split.
    lit("design.pilot", 50, "int", rel=BENCH, pattern=r"PILOT_PAIRS = 50")
    # Word-break detector.
    lit("design.zipf", 1.5, ".1f", rel=BW, pattern=r"\nTAU = 1\.5")
    lit("design.zipf.alt", 2.0, ".1f", rel=BW, pattern=r"TAUS = \(1\.5, 2\.0\)")
    lit("design.splice.min", 2, "int", rel=BW, pattern=r"MIN_SPLICE_PART = 2")
    lit("design.loop.share", 15, "int", rel=T37, pattern=r"LOOP_DUP_FRACTION = 0\.15")
    # Bootstrap.
    lit("design.boot.resamples", 10000, "int", rel=CONTRASTS, pattern=r"N_RESAMPLES = 10_000")
    lit("design.boot.seed", 0, "int", rel=CONTRASTS, pattern=r"BOOT_SEED = 0")
    # Interval level of the "No" label (equivalence inside the margin).
    lit("design.t37.nolevel", 90, "int", rel=CONTRASTS, pattern=r"EQUIVALENCE_CI_LEVEL = 0\.90")
    # Fine-tune control: constant scales on the logits of M1 before the confidence.
    ftspec = "configs/experiments/ft-es-c1-mgsm-es.yaml"
    lit("design.ft.confscale.lo", 1.15, ".2f", rel=ftspec, pattern=r"conf_scale: 1\.15")
    lit("design.ft.confscale.hi", 1.3, ".1f", rel=ftspec, pattern=r"conf_scale: 1\.3")
    # LLaDA control: a quarter of the MGSM main pairs.
    lit(
        "design.llada.mgsm.pairs",
        50,
        "int",
        rel="configs/experiments/cp1-llada-mgsm.yaml",
        pattern=r"50 pairs drawn at random with seed 0",
    )
