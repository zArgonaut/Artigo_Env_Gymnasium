"""context_c1 tables and tracker (SDD 10 §3.2 and §4.1; AMD-006)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from artigo_env.core.vocab import Vocabulary
from artigo_env.corpus.store import CorpusStore
from artigo_env.corpus.vocab import VocabConfig, build_vocab
from artigo_env.engine.rulesets import get_ruleset
from artigo_env.envs import ArtigoCoreEnv
from artigo_env.services.context import ContextTables, ContextTracker
from artigo_env.services.context_build import (
    _csr,
    build_context,
    fit_heaps,
    fit_zipf_mandelbrot,
)
from artigo_env.services.knowledge import KnowledgeStore, find_knowledge
from artigo_env.services.knowledge_build import build_knowledge
from tests.leakage.test_service_permutation import ARTICLE_A, _corpus

pytestmark = pytest.mark.fast


@pytest.mark.req("REQ-SVC-004")
def test_csr_prunes_by_count_and_keeps_top_k_per_row():
    # rows 0..2, 4 columns; code = row * 4 + col
    codes = np.array([0, 1, 2, 5, 6, 7, 9], dtype=np.int64)
    counts = np.array([5, 1, 3, 2, 9, 4, 2], dtype=np.int64)
    indptr, indices, values, total = _csr(codes, counts, 3, 4, min_count=2, top_k=2)
    assert indptr.tolist() == [0, 2, 4, 5]
    assert indices.tolist() == [0, 2, 2, 3, 1]  # row 0: 5, 3 (1 pruned); row 1: 9, 4 (2 cut)
    assert values.tolist() == [5, 3, 9, 4, 2]
    assert total.tolist() == [8, 15, 2]  # totals after min_count, before top_k


@pytest.mark.req("REQ-SVC-004")
def test_spectrum_fits_recover_known_parameters():
    ranks = np.arange(1, 5001, dtype=np.float64)
    zipf = fit_zipf_mandelbrot(1e6 / (ranks + 2.0) ** 1.3)
    assert zipf["a"] == pytest.approx(1.3, abs=0.02) and zipf["b"] == 2.0
    n = np.arange(10, 2000, dtype=np.float64)
    heaps = fit_heaps(n, 3.0 * n**0.7)
    assert heaps["beta"] == pytest.approx(0.7, abs=1e-6)
    assert heaps["K"] == pytest.approx(3.0, rel=1e-6)


def _tiny(tmp_path):
    ruleset = get_ruleset("canonical")
    corpus = _corpus(tmp_path, "a", ARTICLE_A)
    with CorpusStore.open(corpus) as store:
        vocab_path = build_vocab(store, ruleset, VocabConfig(numeric_max=10), tmp_path / "vocab")
        vocab = Vocabulary.open(vocab_path)
        kdir = build_knowledge(store, ruleset, vocab, tmp_path / "knowledge")
        build_context(kdir, store, ruleset, vocab, min_count=1)
    return corpus, vocab_path, vocab, kdir


@pytest.mark.req("REQ-KNW-002")
def test_context_build_is_deterministic_and_recorded(tmp_path):
    _, _, vocab, kdir = _tiny(tmp_path)
    manifest = json.loads((kdir / "manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["components"]["hashes"]
    assert "ngram_c1/left_indices.npy" in hashes and "spectrum.json" in hashes
    with CorpusStore.open(tmp_path / "a") as store:
        build_context(kdir, store, get_ruleset("canonical"), vocab, min_count=1)
    again = json.loads((kdir / "manifest.json").read_text(encoding="utf-8"))
    assert again["components"]["hashes"] == hashes
    assert KnowledgeStore.open(kdir).knowledge_id == manifest["knowledge_id"]


@pytest.mark.req("REQ-SVC-004")
def test_distribution_follows_neighbours_and_lengths(tmp_path):
    _, _, vocab, kdir = _tiny(tmp_path)
    tables = ContextTables(kdir, vocab)
    rato = vocab.action_id("rato")
    preto = vocab.action_id("preto")
    idx, p = tables.distribution(rato, -1, 0)  # "rato ___"
    assert preto in idx.tolist() and p.sum() == pytest.approx(1.0)
    idx, p = tables.distribution(rato, -1, 5)  # "rato preto", "rato fugiu": both 5 letters
    assert set(idx.tolist()) == {preto, vocab.action_id("fugir")}
    assert p.sum() == pytest.approx(1.0)
    idx, _ = tables.distribution(rato, -1, 3)  # nothing of length 3 follows "rato"
    assert len(idx) == 0
    assert len(tables.distribution(-1, -1, 4)[0]) == 0


@pytest.mark.req("REQ-SVC-004")
def test_incremental_tracker_equals_a_fresh_one(tmp_path):
    corpus, vocab_path, vocab, kdir = _tiny(tmp_path)
    tables = ContextTables(kdir, vocab)
    env = ArtigoCoreEnv(corpus=str(corpus), vocab=str(vocab_path), ruleset="canonical")
    obs, _ = env.reset(seed=0)
    tracker = ContextTracker(tables, len(obs["body_lemma"]), len(obs["title_lemma"]))
    tracker.reset(obs)
    for key in ("casa", "azul", "vida", "fugir"):  # body words only: the title stays hidden
        obs, *_ = env.step(vocab.action_id(key))
        tracker.update(obs)
        fresh = ContextTracker(tables, len(obs["body_lemma"]), len(obs["title_lemma"]))
        fresh.reset(obs)
        np.testing.assert_allclose(tracker.body_scores, fresh.body_scores, atol=1e-9)
        np.testing.assert_allclose(tracker.title_scores, fresh.title_scores, atol=1e-9)
        assert tracker.body.n_context == fresh.body.n_context
        np.testing.assert_allclose(tracker.summary(), fresh.summary(), atol=1e-6)
    env.close()


@pytest.mark.req("REQ-KNW-002")
def test_demo_knowledge_ships_context_tables():
    env = ArtigoCoreEnv(corpus="demo")
    kdir = find_knowledge(env.vocabulary.vocab_id)
    assert (kdir / "ngram_c1" / "params.json").is_file()
    assert (kdir / "spectrum.json").is_file()
    env.close()
