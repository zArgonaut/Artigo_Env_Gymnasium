"""Cards, figures and the comparison table of a set of evaluation runs (SDD 14 §7, DEC-094).

Everything is read from what the harness wrote (``summary.json`` and ``episodes.parquet``), so a
report never replays an episode (REQ-EVL-007). ``write_report`` produces, under ``out``:

- ``cards/<label>.md``: the agent card (algorithm, hyperparameters, services, identifiers) and
  the metrics with their confidence intervals;
- ``comparison.md`` and ``comparison.json``: paired comparisons (``evaluation.compare``);
- ``figures/*.png`` (needs ``matplotlib``, extra ``analysis``): mean N with its interval, win
  rate, the empirical distribution of N, and the win rate by number of title content words.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from artigo_env.core.errors import ArtigoEnvError
from artigo_env.evaluation.compare import compare_runs, comparison_table, load_run

METRIC_LABELS = (
    ("n_mean", "N médio (principal)"),
    ("win_rate", "Taxa de vitória"),
    ("n_median_won", "N mediano (vitórias)"),
    ("efficiency_mean", "Eficiência"),
    ("hit_rate_mean", "Taxa de acerto"),
    ("reveal_auc_mean", "AUC de revelação"),
)


def read_summary(run_dir: Path) -> dict[str, Any]:
    path = Path(run_dir) / "summary.json"
    if not path.is_file():
        raise ArtigoEnvError(f"no summary.json in {run_dir}")
    return dict(json.loads(path.read_text(encoding="utf-8")))


def card_markdown(label: str, summary: Mapping[str, Any]) -> str:
    """One agent card in Markdown."""
    card = summary.get("agent_card") or {}
    lines = [f"# {label}", ""]
    if card:
        lines += [
            f"- Algoritmo: `{card.get('algorithm')}` (interface `{card.get('interface')}`)",
            f"- Hash da ficha: `{card.get('content_hash', '')}`",
            f"- Serviços: {', '.join(card.get('services') or []) or '—'}",
            f"- Ruleset: `{card.get('ruleset')}` · configuração `{card.get('source_config')}` · "
            f"regime `{card.get('regime')}` · semente {card.get('seed')}",
            f"- Hiperparâmetros: `{json.dumps(card.get('hyperparams') or {}, sort_keys=True)}`",
        ]
    lines += [
        f"- Conjunto: `{summary.get('eval_set')}` · episódios {summary.get('n_episodes')} "
        f"(jogáveis {summary.get('n_playable_episodes')}) · T_max {summary.get('t_max')} · "
        f"final {summary.get('final')}",
        f"- Execução: `{summary.get('run_id')}` · corpus "
        f"`{(summary.get('identifiers') or {}).get('corpus_build')}` · "
        f"V `{summary.get('vocab_id')}`",
        "",
        "| Métrica | Valor | IC 95% |",
        "|---|---|---|",
    ]
    metrics = summary.get("metrics") or {}
    for key, name in METRIC_LABELS:
        m = metrics.get(key)
        if not m or m.get("value") is None:
            continue
        lo, hi = m.get("ci_low"), m.get("ci_high")
        ci = f"[{lo:.3f}; {hi:.3f}]" if lo is not None and hi is not None else "—"
        lines.append(f"| {name} | {m['value']:.3f} | {ci} |")
    return "\n".join(lines) + "\n"


def _figures(runs: Sequence[tuple[str, Path]], out: Path) -> list[Path]:
    import matplotlib  # extra "analysis"

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    labels = [label for label, _ in runs]
    summaries = [read_summary(path) for _, path in runs]
    written: list[Path] = []

    def bar(key: str, title: str, filename: str, scale: float = 1.0) -> None:
        values, lows, highs = [], [], []
        for s in summaries:
            m = (s.get("metrics") or {}).get(key) or {}
            v = float(m.get("value") or 0.0) * scale
            values.append(v)
            lows.append(v - float(m.get("ci_low") or 0.0) * scale)
            highs.append(float(m.get("ci_high") or 0.0) * scale - v)
        fig, ax = plt.subplots(figsize=(1.2 * len(labels) + 2, 3.6))
        ax.bar(labels, values, yerr=[lows, highs], capsize=4, color="#4C78A8")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = out / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)

    bar("n_mean", "N médio (IC 95%) — menor é melhor", "n_mean.png")
    bar("win_rate", "Taxa de vitória % (IC 95%)", "win_rate.png", scale=100.0)

    fig, ax = plt.subplots(figsize=(6, 4))
    for label, path in runs:
        n = np.sort(load_run(path).n)
        ax.step(n, np.arange(1, len(n) + 1) / len(n), where="post", label=label)
    ax.set_xlabel("N (palpites contados; truncados = T_max)")
    ax.set_ylabel("fração dos artigos")
    ax.set_title("Distribuição empírica de N")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = out / "n_ecdf.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.8 / max(len(runs), 1)
    for j, (label, run_path) in enumerate(runs):
        rows = pq.read_table(
            Path(run_path) / "episodes.parquet", columns=["n_title_content", "won", "title_oov"]
        ).to_pylist()
        rows = [r for r in rows if not r["title_oov"]]
        groups = [1, 2, 3, 4]
        rates = []
        for g in groups:
            sel = [r["won"] for r in rows if min(int(r["n_title_content"]), 4) == g]
            rates.append(100.0 * float(np.mean(sel)) if sel else 0.0)
        ax.bar(np.arange(len(groups)) + j * width, rates, width, label=label)
    ax.set_xticks(np.arange(4) + 0.4 - width / 2, ["1", "2", "3", "4+"])
    ax.set_xlabel("palavras de conteúdo no título")
    ax.set_ylabel("vitória %")
    ax.set_title("Vitória por tamanho do título")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out / "win_by_title.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)
    return written


def write_report(
    runs: Sequence[tuple[str, Path | str]],
    out: Path | str,
    *,
    pairs: Sequence[tuple[int, int]] | None = None,
    figures: bool = True,
    resamples: int = 10_000,
) -> dict[str, Any]:
    """Write cards, comparison and figures for ``runs`` (label, evaluation dir) into ``out``."""
    out = Path(out)
    resolved = [(label, Path(path)) for label, path in runs]
    (out / "cards").mkdir(parents=True, exist_ok=True)
    for label, path in resolved:
        (out / "cards" / f"{label}.md").write_text(
            card_markdown(label, read_summary(path)), encoding="utf-8"
        )
    result: dict[str, Any] = {"runs": {label: str(path) for label, path in resolved}}
    if len(resolved) >= 2:
        comparisons = compare_runs(
            [load_run(path, label) for label, path in resolved], pairs=pairs, resamples=resamples
        )
        (out / "comparison.md").write_text(comparison_table(comparisons) + "\n", encoding="utf-8")
        (out / "comparison.json").write_text(
            json.dumps(comparisons, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        result["comparisons"] = comparisons
    if figures:
        result["figures"] = [str(p) for p in _figures(resolved, out / "figures")]
    return result
