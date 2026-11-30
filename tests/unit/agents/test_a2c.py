"""A2 with context_c1 (agent ``a2c``; SDD 12 §2, AMD-006)."""

from __future__ import annotations

import pytest

from artigo_env.agents import make_agent
from artigo_env.envs import ArtigoCoreEnv
from artigo_env.evaluation.harness import evaluate
from artigo_env.services.knowledge import KnowledgeStore, find_knowledge

pytestmark = pytest.mark.fast


def _setup():
    env = ArtigoCoreEnv(corpus="demo")
    vocab = env.vocabulary
    knowledge = KnowledgeStore.open(find_knowledge(vocab.vocab_id))
    return env, vocab, knowledge


@pytest.mark.req("REQ-AGT-003")
def test_a2c_is_deterministic_and_declares_context(tmp_path):
    env, vocab, knowledge = _setup()
    agent = make_agent("a2c", vocab=vocab, knowledge=knowledge, ruleset="canonical", seed=0)
    assert "context_c1" in agent.card.services
    assert agent.card.hyperparams["mu"] == 1.0 and agent.card.hyperparams["nu"] == 1.0
    runs = [
        evaluate(
            agent,
            lambda: ArtigoCoreEnv(corpus="demo"),
            "demo",
            [0],
            limit=4,
            out_dir=tmp_path / f"r{i}",
            resamples=100,
        )
        for i in range(2)
    ]
    assert [e.N for e in runs[0].episodes] == [e.N for e in runs[1].episodes]
    env.close()


@pytest.mark.req("REQ-AGT-003")
def test_context_weights_change_the_choice_only_through_the_context_terms():
    env, vocab, knowledge = _setup()
    plain = make_agent("a2", vocab=vocab, knowledge=knowledge, ruleset="canonical")
    zero = make_agent("a2c", vocab=vocab, knowledge=knowledge, ruleset="canonical", mu=0, nu=0)
    assert zero.tracker is None
    obs, info = env.reset(seed=0)
    for agent in (plain, zero):
        agent.reset(obs, info)
    mask = env.action_masks()
    assert plain.act(obs, info, mask) == zero.act(obs, info, mask)
    env.close()


@pytest.mark.req("REQ-AGT-001")
def test_a2k_plays_the_best_a2c_candidate(tmp_path):
    env, vocab, knowledge = _setup()
    agent = make_agent("a2k", vocab=vocab, knowledge=knowledge, ruleset="canonical", k=16)
    assert agent.card.interface == "candidates" and agent.card.candidates["k"] == 16
    result = evaluate(
        agent,
        lambda: ArtigoCoreEnv(corpus="demo"),
        "demo",
        [0],
        limit=3,
        out_dir=tmp_path / "a2k",
        resamples=100,
    )
    assert result.summary["agent_card"]["algorithm"] == "a2-deductive-context-c1-candidates"
    env.close()


@pytest.mark.req("REQ-AGT-003")
def test_a2c_initialisation_reproduces_a2k_before_learning():
    env, vocab, knowledge = _setup()
    a2k = make_agent("a2k", vocab=vocab, knowledge=knowledge, ruleset="canonical")
    warm = make_agent("a5s", vocab=vocab, knowledge=knowledge, ruleset="canonical", init="a2c")
    assert warm.card.hyperparams["init"] == "a2c"
    obs, info = env.reset(seed=0)
    for agent in (a2k, warm):
        agent.reset(obs, info)
    mask = env.action_masks()
    for _ in range(5):
        a, b = a2k.act(obs, info, mask), warm.act(obs, info, mask)
        assert a == b
        obs, _, terminated, _, info = env.step(a)
        mask = env.action_masks()
        if terminated:
            break
    with pytest.raises(ValueError, match="init"):
        make_agent("a4", vocab=vocab, knowledge=knowledge, ruleset="canonical", init="bc")
    env.close()
