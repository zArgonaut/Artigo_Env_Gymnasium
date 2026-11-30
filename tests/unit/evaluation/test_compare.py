"""Paired comparison of evaluation runs (REQ-EVL-004)."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from artigo_env.evaluation.compare import (
    RunEpisodes,
    bootstrap_mean_ci,
    compare_runs,
    comparison_table,
    holm,
    load_run,
    wilcoxon_signed_rank,
)

pytestmark = [pytest.mark.fast, pytest.mark.req("REQ-EVL-004")]


def test_wilcoxon_matches_scipy_normal_approximation():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    for _ in range(5):
        diff = rng.integers(-40, 40, size=60).astype(float)  # ties and zeros included
        ours = wilcoxon_signed_rank(diff)
        ref = stats.wilcoxon(diff, zero_method="wilcox", correction=True, method="approx")
        assert ours[0] == pytest.approx(ref.statistic)
        assert ours[1] == pytest.approx(ref.pvalue, rel=1e-9)


def test_wilcoxon_degenerate_cases():
    assert wilcoxon_signed_rank(np.zeros(5)) == (0.0, 1.0)
    _, p = wilcoxon_signed_rank(np.full(30, -3.0))
    assert p < 1e-5


def test_holm_adjustment():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]
    assert holm([0.6, 0.9]) == [1.0, 1.0]


def test_bootstrap_interval_contains_the_mean_and_is_reproducible():
    v = np.random.default_rng(0).normal(5.0, 2.0, size=200)
    lo, hi = bootstrap_mean_ci(v, resamples=2000)
    assert lo < v.mean() < hi
    assert (lo, hi) == bootstrap_mean_ci(v, resamples=2000)


def _run(label, n, won, refs=None):
    refs = refs or [f"r{i}" for i in range(len(n))]
    return RunEpisodes(label, tuple((r, 0) for r in refs), np.array(n, float), np.array(won, float))


def test_compare_runs_pairs_by_article_and_applies_holm():
    a = _run("a", [10, 20, 400, 50], [1, 1, 0, 1])
    b = _run("b", [400, 30, 400, 60, 99], [0, 1, 0, 1, 1], refs=["r0", "r1", "r2", "r3", "rx"])
    c = _run("c", [5, 400, 400, 400], [1, 0, 0, 0])
    results = compare_runs([a, b, c], resamples=500)
    assert [(r["a"], r["b"]) for r in results] == [("a", "b"), ("a", "c"), ("b", "c")]
    ab = results[0]
    assert ab["n_pairs"] == 4  # "rx" only in b
    assert ab["n_diff_mean"] == pytest.approx((-390 - 10 + 0 - 10) / 4)
    assert ab["a_better"] == 3 and ab["ties"] == 1
    assert all(r["p_holm"] >= r["p_value"] for r in results)
    assert "| a | b | 4 |" in comparison_table(results)


def test_load_run_drops_title_oov(tmp_path):
    table = pa.table(
        {
            "article_ref": ["x", "y", "z"],
            "seed": [0, 0, 0],
            "N": [12, 400, 400],
            "won": [True, False, False],
            "title_oov": [False, False, True],
        }
    )
    pq.write_table(table, tmp_path / "episodes.parquet")
    run = load_run(tmp_path, label="t")
    assert run.keys == (("x", 0), ("y", 0)) and run.n.tolist() == [12.0, 400.0]
