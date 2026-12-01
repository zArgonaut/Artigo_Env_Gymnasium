"""Permutation test of the candidate wrapper (SDD 11 §6, REQ-WRP-004).

Same layout, same revealed words, different hidden words: with the same seed and actions the
candidate observation and the candidate actions must be bit-identical.
"""

from __future__ import annotations

import numpy as np
import pytest

from artigo_env.corpus.store import CorpusStore
from artigo_env.corpus.vocab import VocabConfig, build_vocab
from artigo_env.engine.rulesets import get_ruleset
from artigo_env.envs import ArtigoCoreEnv
from artigo_env.services.context_build import build_context
from artigo_env.services.knowledge import KnowledgeStore
from artigo_env.services.knowledge_build import build_knowledge
from artigo_env.wrappers.candidates import CandidateWrapper
from tests.leakage.test_service_permutation import ARTICLE_A, ARTICLE_B, ARTICLE_C, _corpus, _open

pytestmark = [pytest.mark.fast, pytest.mark.req("REQ-WRP-004")]

QUOTAS = {"freq": 2, "context": 2, "length": 1, "title": 2, "value": 2, "explore": 1}


def _frames(corpus, vocab, knowledge, preset, steps, zipf=False):
    core = ArtigoCoreEnv(corpus=str(corpus), vocab=str(vocab), ruleset=preset)
    env = CandidateWrapper(core, knowledge, k=12, quotas=QUOTAS, zipf=zipf)
    obs, _ = env.reset(seed=3)
    frames = []
    for _ in range(steps):
        frames.append(({k: v.tobytes() for k, v in obs.items()}, env.candidate_actions().tobytes()))
        index = int(np.flatnonzero(env.action_masks())[0])
        obs, _, terminated, truncated, _ = env.step(index)
        if terminated or truncated:
            break
    frames.append(({k: v.tobytes() for k, v in obs.items()}, env.candidate_actions().tobytes()))
    env.close()
    return frames


@pytest.mark.parametrize("zipf", [False, True])
@pytest.mark.parametrize("preset", ["canonical", "no-lengths"])
def test_candidates_do_not_see_hidden_words(tmp_path, preset, zipf):
    ruleset = get_ruleset(preset)
    corpus_a = _corpus(tmp_path, "a", ARTICLE_A)
    with CorpusStore.open(corpus_a) as store:
        vocab = build_vocab(store, ruleset, VocabConfig(numeric_max=10), tmp_path / "vocab")
        kdir = build_knowledge(store, ruleset, _open(vocab), tmp_path / "knowledge")
        build_context(kdir, store, ruleset, _open(vocab), min_count=1)
    knowledge = KnowledgeStore.open(kdir)
    # The first actions only guess words shared by all articles ("o", "preto", "casa"...):
    # candidates are chosen from the observation, so the same choices are made everywhere.
    base = _frames(corpus_a, vocab, knowledge, preset, steps=3, zipf=zipf)
    others = [ARTICLE_B] + ([ARTICLE_C] if ruleset.lengths_visible == "none" else [])
    for i, article in enumerate(others):
        corpus = _corpus(tmp_path, f"other{i}", article)
        assert _frames(corpus, vocab, knowledge, preset, steps=3, zipf=zipf) == base
