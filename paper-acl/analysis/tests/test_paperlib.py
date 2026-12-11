"""Unit tests of the registry core on synthetic files (no repo data needed)."""

import numpy as np
import paperlib as P
import pytest


def make_root(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "t.csv").write_text(
        "scope,lang,rate\npooled,es,0.615\npooled,en,-0.0412\n", encoding="utf-8"
    )
    (tmp_path / "spec.md").write_text(
        "paired bootstrap, 10000 resamples, seed 0\n", encoding="utf-8"
    )
    return tmp_path


def test_cell_reads_scales_and_formats(tmp_path):
    reg = P.Registry(make_root(tmp_path))
    assert reg.cell(
        "a.es", "results/t.csv", {"scope": "pooled", "lang": "es"}, "rate", ".1f", scale=100
    ) == pytest.approx(61.5)
    assert reg.display("a.es") == "61.5"
    reg.cell("a.en", "results/t.csv", {"scope": "pooled", "lang": "en"}, "rate", "+.2f")
    assert reg.display("a.en") == "-0.04"
    assert P.tex_number(reg.display("a.en")) == "$-$0.04"


def test_cell_needs_exactly_one_row_and_unique_key(tmp_path):
    reg = P.Registry(make_root(tmp_path))
    with pytest.raises(P.RegistryError):
        reg.cell("a", "results/t.csv", {"scope": "pooled"}, "rate", ".1f")
    reg.cell("a", "results/t.csv", {"lang": "es"}, "rate", ".1f")
    with pytest.raises(P.RegistryError):
        reg.cell("a", "results/t.csv", {"lang": "en"}, "rate", ".1f")
    with pytest.raises(P.RegistryError):
        reg.cell("Bad_Key", "results/t.csv", {"lang": "en"}, "rate", ".1f")


def test_computed_checks_published_cell(tmp_path):
    reg = P.Registry(make_root(tmp_path))
    pub = {"path": "results/t.csv", "where": {"lang": "es"}, "column": "rate", "scale": 100}
    reg.computed("ok", 61.52, ".1f", source="test", files=["results/t.csv"], published=pub)
    with pytest.raises(P.RegistryError):
        reg.computed("bad", 61.7, ".1f", source="test", files=["results/t.csv"], published=pub)


def test_literal_and_interval_and_write(tmp_path):
    reg = P.Registry(make_root(tmp_path))
    reg.literal("boot.n", 10000, "int", rel="spec.md", pattern=r"10000 resamples")
    with pytest.raises(P.RegistryError):
        reg.literal("boot.x", 5, "int", rel="spec.md", pattern=r"5000 resamples")
    reg.computed("d.lo", -1.5, "+.2f", source="t", files=[])
    reg.computed("d.hi", 2.25, "+.2f", source="t", files=[])
    reg.interval("d.ci", "d.lo", "d.hi")
    assert reg.display("d.ci") == "[-1.50, +2.25]"
    out = tmp_path / "gen"
    reg.write(out)
    tex = (out / "numbers.tex").read_text(encoding="utf-8")
    assert r"\csname num@boot.n\endcsname{10{,}000}" in tex
    assert r"\csname num@d.ci\endcsname{[$-$1.50, +2.25]}" in tex


def test_paired_bootstrap_is_seeded_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    a, b = rng.normal(1.0, 1.0, 400), rng.normal(0.0, 1.0, 400)
    stat = lambda idx: float(a[idx].mean() - b[idx].mean())  # noqa: E731
    one = P.paired_bootstrap(stat, 400, n_resamples=500, seed=3)
    two = P.paired_bootstrap(stat, 400, n_resamples=500, seed=3)
    assert one == two
    est, lo, hi = one
    assert lo < est < hi and est == pytest.approx(a.mean() - b.mean())


def test_stratified_bootstrap_keeps_stratum_sizes():
    strata = np.array(["m"] * 3 + ["f"] * 5)
    seen = []
    P.paired_bootstrap(
        lambda idx: seen.append(sorted(strata[idx].tolist())) or 0.0,
        8,
        strata=strata,
        n_resamples=20,
    )
    assert all(s == sorted(strata.tolist()) for s in seen)


def test_ratio_of_sums_and_pearson():
    stat = P.ratio_of_sums(np.array([1, 0, 3]), np.array([10, 10, 20]))
    assert stat(np.arange(3)) == pytest.approx(10.0)
    assert np.isnan(P.ratio_of_sums(np.array([1.0]), np.array([0.0]))(np.array([0])))
    assert P.pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
