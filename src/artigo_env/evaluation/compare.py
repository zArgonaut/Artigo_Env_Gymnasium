"""Paired comparison of evaluation runs (SDD 14 §5, DEC-093; REQ-EVL-004).

Every pair of runs is compared on the episodes they share, matched by ``(article_ref, seed)``;
``title_oov`` episodes are excluded, as in the summaries. For the main metric N:

- the mean paired difference ``mean(N_a - N_b)`` with a percentile bootstrap confidence interval
  over articles (fixed seed);
- the two-sided Wilcoxon signed-rank test (zero differences dropped; normal approximation with
  tie and continuity corrections, the same as ``scipy.stats.wilcoxon(..., method="approx",
  zero_method="wilcox", correction=True)``);
- Holm's step-down correction over all pairs of the comparison.

The win-rate difference gets the same bootstrap interval. Everything is computed from the
``episodes.parquet`` files written by the harness, without replaying episodes (REQ-EVL-007).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

from artigo_env.core.errors import ArtigoEnvError

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_261_130
CONFIDENCE = 0.95


@dataclass(frozen=True)
class RunEpisodes:
    """Playable episodes of one run, keyed by ``(article_ref, seed)``."""

    label: str
    keys: tuple[tuple[str, int], ...]
    n: npt.NDArray[np.float64]
    won: npt.NDArray[np.float64]

    def table(self) -> dict[tuple[str, int], tuple[float, float]]:
        return {
            k: (float(a), float(b)) for k, a, b in zip(self.keys, self.n, self.won, strict=True)
        }


def load_run(path: Path | str, label: str | None = None) -> RunEpisodes:
    """Episodes of the evaluation directory ``path`` (with ``episodes.parquet``)."""
    path = Path(path)
    file = path / "episodes.parquet" if path.is_dir() else path
    if not file.is_file():
        raise ArtigoEnvError(f"no episodes.parquet at {path}")
    rows = pq.read_table(file, columns=["article_ref", "seed", "N", "won", "title_oov"]).to_pylist()
    rows = [r for r in rows if not r["title_oov"]]
    return RunEpisodes(
        label=label or (path.name if path.is_dir() else path.parent.name),
        keys=tuple((str(r["article_ref"]), int(r["seed"])) for r in rows),
        n=np.array([float(r["N"]) for r in rows]),
        won=np.array([float(bool(r["won"])) for r in rows]),
    )


def _normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def wilcoxon_signed_rank(diff: npt.NDArray[np.float64]) -> tuple[float, float]:
    """``(statistic, two-sided p)``: W = min(W+, W-), zeros dropped, normal approximation."""
    d = np.asarray(diff, dtype=np.float64)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0.0, 1.0
    absd = np.abs(d)
    order = np.argsort(absd, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    sorted_abs = absd[order]
    i = 0
    tie_term = 0.0
    while i < n:  # average ranks over ties
        j = i
        while j + 1 < n and sorted_abs[j + 1] == sorted_abs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        t = j - i + 1
        tie_term += t**3 - t
        i = j + 1
    w_plus = float(ranks[d > 0].sum())
    w_minus = float(ranks[d < 0].sum())
    stat = min(w_plus, w_minus)
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    if var <= 0:
        return stat, 1.0
    z = (abs(stat - mean) - 0.5) / math.sqrt(var)  # continuity correction
    return stat, min(1.0, 2.0 * _normal_sf(max(z, 0.0)))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def bootstrap_mean_ci(
    values: npt.NDArray[np.float64],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = CONFIDENCE,
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean (resampling articles)."""
    v = np.asarray(values, dtype=np.float64)
    if not len(v):
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, 1000):
        size = min(1000, resamples - start)
        idx = rng.integers(0, len(v), size=(size, len(v)))
        means[start : start + size] = v[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def compare_pair(a: RunEpisodes, b: RunEpisodes, *, resamples: int) -> dict[str, Any]:
    """Paired statistics of ``a`` against ``b`` on their shared episodes."""
    ta, tb = a.table(), b.table()
    shared = sorted(set(ta) & set(tb))
    if not shared:
        raise ArtigoEnvError(f"runs {a.label!r} and {b.label!r} share no episode")
    na = np.array([ta[k][0] for k in shared])
    nb = np.array([tb[k][0] for k in shared])
    wa = np.array([ta[k][1] for k in shared])
    wb = np.array([tb[k][1] for k in shared])
    diff = na - nb
    stat, p = wilcoxon_signed_rank(diff)
    return {
        "a": a.label,
        "b": b.label,
        "n_pairs": len(shared),
        "n_mean_a": float(na.mean()),
        "n_mean_b": float(nb.mean()),
        "n_diff_mean": float(diff.mean()),
        "n_diff_ci": bootstrap_mean_ci(diff, resamples=resamples),
        "win_rate_a": float(wa.mean()),
        "win_rate_b": float(wb.mean()),
        "win_diff": float((wa - wb).mean()),
        "win_diff_ci": bootstrap_mean_ci(wa - wb, resamples=resamples),
        "wilcoxon_w": stat,
        "p_value": p,
        "a_better": int(np.count_nonzero(diff < 0)),
        "b_better": int(np.count_nonzero(diff > 0)),
        "ties": int(np.count_nonzero(diff == 0)),
    }


def compare_runs(
    runs: Sequence[RunEpisodes],
    *,
    pairs: Sequence[tuple[int, int]] | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> list[dict[str, Any]]:
    """All pairs (or the given index pairs), with Holm-adjusted p-values in ``p_holm``."""
    if len(runs) < 2:
        raise ValueError("at least two runs are needed for a comparison")
    chosen = list(pairs) if pairs is not None else list(itertools.combinations(range(len(runs)), 2))
    results = [compare_pair(runs[i], runs[j], resamples=resamples) for i, j in chosen]
    for result, adjusted in zip(results, holm([r["p_value"] for r in results]), strict=True):
        result["p_holm"] = adjusted
    return results


def comparison_table(results: Sequence[Mapping[str, Any]]) -> str:
    """Markdown table of ``compare_runs`` results."""
    lines = [
        "| A | B | pares | N̄ A | N̄ B | ΔN̄ (IC 95%) | vitória A | vitória B | p (Holm) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lo, hi = r["n_diff_ci"]
        lines.append(
            f"| {r['a']} | {r['b']} | {r['n_pairs']} | {r['n_mean_a']:.1f} | "
            f"{r['n_mean_b']:.1f} | {r['n_diff_mean']:+.1f} ({lo:+.1f}; {hi:+.1f}) | "
            f"{100 * r['win_rate_a']:.1f}% | {100 * r['win_rate_b']:.1f}% | {r['p_holm']:.2g} |"
        )
    return "\n".join(lines)
