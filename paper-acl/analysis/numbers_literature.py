"""Numbers reported by other papers (never ours). Each one is checked against the reading log
(paper-acl/bib/group*-reading.md) that quotes the passage read; the logs record source and section."""

from __future__ import annotations

from paperlib import Registry

G1, G2, G3 = "bib/group1-reading.md", "bib/group2-reading.md", "bib/group3-reading.md"
R1 = "bib/round1-additions.md"


def register(reg: Registry) -> None:
    q = reg.quoted
    # Xu and Cai (Findings of EMNLP 2026), abstract and Table 5: Dream, ASSET, parallelism 1 -> 4.
    q(
        "lit.xu.sbc",
        25.63,
        ".2f",
        paper="xu2026subword, abstract and Table 5",
        log=G1,
        pattern=r"25\.63% on ASSET",
    )
    # Makarov et al. (arXiv 2611.20693), Table 2: Fast-dLLM v2, GSM8K, window 128.
    q(
        "lit.makarov.order",
        5.3,
        "+.1f",
        paper="makarov2026frontier, Table 2",
        log=G1,
        pattern=r"order \+5\.3, parallelism -1\.9",
    )
    q(
        "lit.makarov.par",
        -1.9,
        "+.1f",
        paper="makarov2026frontier, Table 2",
        log=G1,
        pattern=r"order \+5\.3, parallelism -1\.9",
    )
    # Same papers, passages read after review round 1 (bib/round1-additions.md).
    q(
        "lit.xu.fdv2",
        8.08,
        ".2f",
        paper="xu2026subword, App. D.2 Table 13",
        log=R1,
        pattern=r"32 8 29 \(8\.08%\)",
    )
    q(
        "lit.xu.outputs",
        359,
        "int",
        paper="xu2026subword, Table 13",
        log=R1,
        pattern=r"ASSET \(359\)",
    )
    q(
        "lit.makarov.thr",
        84.8,
        ".1f",
        paper="makarov2026frontier, window table",
        log=R1,
        pattern=r"GSM8K 8 12 84\.8",
    )
    q(
        "lit.makarov.pard",
        86.7,
        ".1f",
        paper="makarov2026frontier, window table",
        log=R1,
        pattern=r"84\.8 – 86\.7",
    )
    q(
        "lit.makarov.window",
        128,
        "int",
        paper="makarov2026frontier, Table 2",
        log=R1,
        pattern=r"GSM8K 128 50 79\.4",
    )
    # Lee and Choi (arXiv 2610.16516): share of out-of-vocabulary words that splice two words.
    q(
        "lit.lee.lo",
        7.39,
        ".2f",
        paper="lee2026intenttriggered, cross-word contamination",
        log=G2,
        pattern=r"7\.39-14\.64%",
    )
    q(
        "lit.lee.hi",
        14.64,
        ".2f",
        paper="lee2026intenttriggered, cross-word contamination",
        log=G2,
        pattern=r"7\.39-14\.64%",
    )
    # Fayyaz et al. (arXiv 2610.25835), Sec. 5 and App. D.
    q(
        "lit.fayyaz.r",
        0.65,
        "+.2f",
        paper="fayyaz2026diffusion, Sec. 5",
        log=G3,
        pattern=r"r = \+0\.65, p = 0\.002",
    )
    q(
        "lit.fayyaz.langs",
        25,
        "int",
        paper="fayyaz2026diffusion, Sec. 5",
        log=G3,
        pattern=r"into 25 languages",
    )
    q(
        "lit.fayyaz.sentences",
        200,
        "int",
        paper="fayyaz2026diffusion, Sec. 5",
        log=G3,
        pattern=r"same 200 English FLORES",
    )
    q(
        "lit.fayyaz.spaced",
        20,
        "int",
        paper="fayyaz2026diffusion, Sec. 5",
        log=G3,
        pattern=r"over the 20 languages written with spaces",
    )
    # Fast-dLLM v2 (arXiv 2509.26328), App. A.1 and Table 1.
    q(
        "lit.fdv2.tokens",
        1.31,
        ".2f",
        paper="wu2025fastdllmv2, App. A.1",
        log=G1,
        pattern=r"1\.31 billion tokens",
    )
    q(
        "lit.fdv2.ifeval.dllm",
        61.4,
        ".1f",
        paper="wu2025fastdllmv2, Table 1",
        log=G1,
        pattern=r"7B Fast-dLLM v2 61\.4 vs 7B Nemo-FT 69\.5",
    )
    q(
        "lit.fdv2.ifeval.ntp",
        69.5,
        ".1f",
        paper="wu2025fastdllmv2, Table 1",
        log=G1,
        pattern=r"7B Fast-dLLM v2 61\.4 vs 7B Nemo-FT 69\.5",
    )
    # Nemotron-Labs-Diffusion (arXiv 2607.05722), Sec. 5.1 and 5.2 (billions of tokens).
    q(
        "lit.nld.stage1",
        1000,
        "int",
        paper="fu2026nemotron, Sec. 5.1",
        log=G1,
        pattern=r"1T tokens in Stage 1 \(pure AR\)",
    )
    q(
        "lit.nld.stage2",
        300,
        "int",
        paper="fu2026nemotron, Sec. 5.1",
        log=G1,
        pattern=r"300B tokens in Stage 2",
    )
    q(
        "lit.nld.sft",
        45,
        "int",
        paper="fu2026nemotron, Sec. 5.2",
        log=G1,
        pattern=r"45B tokens from the SFT dataset",
    )
    # d3LLM (arXiv 2601.07568), App. A.11.
    q(
        "lit.d3llm.rank",
        256,
        "int",
        paper="qian2026d3llm, App. A.11",
        log=G3,
        pattern=r"rank r = 256",
    )
    # Benchmarks.
    q(
        "lit.mgsm.problems",
        250,
        "int",
        paper="shi2022mgsm, abstract",
        log=G3,
        pattern=r"translating 250 grade-school math problems",
    )
    q(
        "lit.ifeval.prompts",
        541,
        "int",
        paper="zhou2023ifeval, benchmark section",
        log=G3,
        pattern=r"a set of 541 prompts",
    )
    q(
        "lit.flores.devtest",
        1012,
        "int",
        paper="burchell2024oldi, datasets section",
        log=G3,
        pattern=r"1012 for the devtest split",
    )
    # PARD (arXiv 2607.24306), Sec. 5.2: average points over confidence-parallel decoding and
    # behind one-token left-to-right decoding, Fast-dLLM v2.
    q(
        "lit.pard.vsconf",
        4.4,
        ".1f",
        paper="hou2026pard, Sec. 5.2",
        log=G1,
        pattern=r"outperforming Confidence Parallel by 4\.4",
    )
    q(
        "lit.pard.l2rgap",
        0.5,
        ".1f",
        paper="hou2026pard, Sec. 5.2",
        log=G1,
        pattern=r"PARD trails it by 0\.5 points on Fast-dLLM v2",
    )
    # Xu and Cai, Sec. 4.7: Fast-dLLM v2, share of outputs with a conflict, sub-block 4 and 32.
    q(
        "lit.xu.fdv2.sb4",
        6.13,
        ".2f",
        paper="xu2026subword, Sec. 4.7",
        log=G1,
        pattern=r"6\.13% to 13\.65%",
    )
    q(
        "lit.xu.fdv2.sb32",
        13.65,
        ".2f",
        paper="xu2026subword, Sec. 4.7",
        log=G1,
        pattern=r"6\.13% to 13\.65%",
    )
