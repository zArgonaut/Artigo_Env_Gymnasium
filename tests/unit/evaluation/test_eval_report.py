"""Cards, comparison and figures from Parquet (REQ-EVL-007)."""

from __future__ import annotations

import pytest

from artigo_env.agents import make_agent
from artigo_env.analysis.report import write_report
from artigo_env.cli.main import main
from artigo_env.envs import ArtigoCoreEnv
from artigo_env.evaluation.harness import evaluate
from artigo_env.services.knowledge import KnowledgeStore, find_knowledge

pytestmark = [pytest.mark.fast, pytest.mark.req("REQ-EVL-007")]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    env = ArtigoCoreEnv(corpus="demo")
    vocab = env.vocabulary
    knowledge = KnowledgeStore.open(find_knowledge(vocab.vocab_id))
    out = []
    for name in ("a1", "a2"):
        agent = make_agent(name, vocab=vocab, knowledge=knowledge, ruleset="canonical")
        evaluate(
            agent,
            lambda: ArtigoCoreEnv(corpus="demo"),
            "demo",
            [0],
            limit=5,
            out_dir=root / name,
            resamples=100,
        )
        out.append((name, root / name))
    env.close()
    return out


def test_report_reads_only_the_written_files(runs, tmp_path, monkeypatch):
    import artigo_env.evaluation.harness as harness

    monkeypatch.setattr(harness, "_play", lambda *a, **k: pytest.fail("episodes replayed"))
    result = write_report(runs, tmp_path, figures=False, resamples=200)
    assert (tmp_path / "cards" / "a1.md").read_text(encoding="utf-8").startswith("# a1")
    assert result["comparisons"][0]["n_pairs"] == 5
    assert "| a1 | a2 | 5 |" in (tmp_path / "comparison.md").read_text(encoding="utf-8")


def test_report_figures_and_cli(runs, tmp_path):
    pytest.importorskip("matplotlib")
    args = ["report", "--out", str(tmp_path)]
    for label, path in runs:
        args += ["--run", f"{label}={path}"]
    assert main(args) == 0
    names = sorted(p.name for p in (tmp_path / "figures").iterdir())
    assert names == ["n_ecdf.png", "n_mean.png", "win_by_title.png", "win_rate.png"]
