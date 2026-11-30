"""Permutation test of the curve services (SDD 10 §6, REQ-SVC-002).

Two corpora hold one article each with the same layout and the same revealed words; they differ
only in words that stay hidden. With the same vocabulary, knowledge store and actions, every
registered service (category 2 included) must return bit-identical outputs.
"""

from __future__ import annotations

import pytest

from artigo_env.corpus.store import CorpusStore, CorpusWriter
from artigo_env.corpus.types import DOC_SCHEMA
from artigo_env.corpus.vocab import VocabConfig, build_vocab
from artigo_env.engine.rulesets import get_ruleset
from artigo_env.envs import ArtigoCoreEnv
from artigo_env.services.catalog import service_names
from artigo_env.services.context_build import build_context
from artigo_env.services.knowledge import KnowledgeStore
from artigo_env.services.knowledge_build import build_knowledge
from artigo_env.text.guess import clean_guess
from artigo_env.text.lemmatizers import get_lemmatizer
from artigo_env.wrappers import ServiceObservationWrapper

pytestmark = [pytest.mark.fast, pytest.mark.req("REQ-SVC-002")]

ARTICLE_A = ("Rato preto", "O rato preto dorme na casa azul.\n\n== Vida ==\nEm 1990 o rato fugiu.")
ARTICLE_B = ("Pato preto", "O pato preto corre na casa anil.\n\n== Vida ==\nEm 1991 o pato fugiu.")
ARTICLE_C = (
    "Jacaré preto",
    "O jacaré preto vai na casa lilás.\n\n== Vida ==\nEm 19911 o jacaré fugiu.",
)
GUESSED_FORMS = ["preto", "casa", "vida", "fugiu"]


def _corpus(tmp_path, name, article):
    row = dict.fromkeys(DOC_SCHEMA.names)
    row.update(
        source_id="synthetic",
        doc_id=name,
        title=article[0],
        body=article[1],
        license_id="MIT",
        provenance="{}",
        domain="synthetic",
        split="demo",
    )
    path = tmp_path / name
    writer = CorpusWriter(path)
    writer.add(row)
    for lemmatizer in ("identity", "open-tables"):
        writer.add_lemma_view(get_lemmatizer(lemmatizer))
    writer.finish({"build_id": f"perm-{name}"})
    return path


def _outputs(corpus, vocab, knowledge, preset, actions):
    env = ArtigoCoreEnv(corpus=str(corpus), vocab=str(vocab), ruleset=preset)
    wrapped = ServiceObservationWrapper(env, service_names(), knowledge=knowledge)
    obs, _ = wrapped.reset(seed=0)
    frames = [obs]
    ids = [env._require_vocab().action_id(k) for k in actions(env)]
    assert min(ids) >= 0
    for action in ids:
        obs, _, terminated, _, _ = wrapped.step(action)
        assert not terminated
        frames.append(obs)
    out = [{k: v.tobytes() for k, v in f.items() if k.startswith("svc/")} for f in frames]
    env.close()
    return out


@pytest.mark.parametrize("preset", ["canonical", "no-lengths"])
def test_services_do_not_see_hidden_words(tmp_path, preset):
    ruleset = get_ruleset(preset)
    corpus_a = _corpus(tmp_path, "a", ARTICLE_A)
    with CorpusStore.open(corpus_a) as store:
        vocab = build_vocab(store, ruleset, VocabConfig(numeric_max=10), tmp_path / "vocab")
        kdir = build_knowledge(store, ruleset, _open(vocab), tmp_path / "knowledge")
        build_context(kdir, store, ruleset, _open(vocab), min_count=1)
    knowledge = KnowledgeStore.open(kdir)
    lemmatizer = get_lemmatizer(ruleset.lemmatizer)

    def actions(env):
        return [lemmatizer.lemma(clean_guess(f)) for f in GUESSED_FORMS]

    base = _outputs(corpus_a, vocab, knowledge, preset, actions)
    assert any(any(b) for frame in base for b in frame.values())
    others = [ARTICLE_B] + ([ARTICLE_C] if ruleset.lengths_visible == "none" else [])
    for i, article in enumerate(others):
        corpus = _corpus(tmp_path, f"other{i}", article)
        assert _outputs(corpus, vocab, knowledge, preset, actions) == base


def _open(path):
    from artigo_env.core.vocab import Vocabulary

    return Vocabulary.open(path)


def test_the_test_detects_visible_differences(tmp_path):
    """Sanity check: a different visible word changes the observed spectrum."""
    ruleset = get_ruleset("canonical")
    corpus_a = _corpus(tmp_path, "a", ARTICLE_A)
    with CorpusStore.open(corpus_a) as store:
        vocab = build_vocab(store, ruleset, VocabConfig(numeric_max=10), tmp_path / "vocab")
        kdir = build_knowledge(store, ruleset, _open(vocab), tmp_path / "knowledge")
        build_context(kdir, store, ruleset, _open(vocab), min_count=1)
    knowledge = KnowledgeStore.open(kdir)
    same = _outputs(corpus_a, vocab, knowledge, "canonical", lambda env: ["preto"])
    more = _outputs(corpus_a, vocab, knowledge, "canonical", lambda env: ["casa"])
    assert same != more
