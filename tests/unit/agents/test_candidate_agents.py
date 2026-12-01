"""Linear candidate agents A3-A5 (AMD-006): features, learners, persistence, registry."""

from __future__ import annotations

import numpy as np
import pytest

from artigo_env.agents import make_agent
from artigo_env.agents.bandit import A3Bandit
from artigo_env.agents.candidate import (
    DIM,
    GROUPS,
    CandidateAgent,
    FeatureScaler,
    features,
)
from artigo_env.agents.linear import A5TD, A4MonteCarlo
from artigo_env.wrappers.candidates import N_FEATURES, N_GLOBALS, Candidates

NAMES = ("a3", "a3ucb", "a4", "a5s", "a5q")


@pytest.fixture(scope="module")
def demo():
    from artigo_env.core.vocab import Vocabulary
    from artigo_env.corpus.store import CorpusStore
    from artigo_env.engine.rulesets import get_ruleset
    from artigo_env.envs.core_env import resolve_corpus, resolve_vocab
    from artigo_env.services.knowledge import KnowledgeStore, find_knowledge

    ruleset = get_ruleset("canonical")
    with CorpusStore.open(resolve_corpus("demo")) as store:
        build_id = store.build_id
    vocab = Vocabulary.open(resolve_vocab(None, "demo", build_id, ruleset))
    knowledge = KnowledgeStore.open(find_knowledge(vocab.vocab_id), vocab=vocab)
    yield vocab, knowledge, ruleset
    vocab.close()


def build(demo, name, **hyper):
    vocab, knowledge, ruleset = demo
    agent = make_agent(name, vocab=vocab, knowledge=knowledge, ruleset=ruleset, seed=3, **hyper)
    assert isinstance(agent, CandidateAgent)
    return agent


def random_x(rng, k=6):
    return rng.normal(size=(k, DIM))


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
def test_features_shape_and_blocks():
    rng = np.random.default_rng(0)
    f = rng.random((5, N_FEATURES)).astype(np.float32)
    g = rng.random(N_GLOBALS).astype(np.float32)
    cands = Candidates(np.arange(5), f, g, np.ones(5, dtype=bool))
    x = features(cands)
    assert x.shape == (5, DIM) == (5, 76)
    np.testing.assert_allclose(x[:, GROUPS["cand_budget"]], f * g[0], rtol=1e-6)
    np.testing.assert_allclose(x[:, GROUPS["cand_hidden"]], f * g[1], rtol=1e-6)
    np.testing.assert_allclose(x[:, GROUPS["global"]], np.tile(g, (5, 1)), rtol=1e-6)
    assert (x[:, -1] == 1).all()


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
def test_scaler_standardizes_and_freezes():
    rng = np.random.default_rng(1)
    data = rng.normal(5.0, 3.0, size=(500, DIM))
    data[:, -1] = 1.0
    scaler = FeatureScaler()
    for chunk in np.array_split(data, 7):
        scaler.update(chunk)
    out = scaler.transform(data)
    np.testing.assert_allclose(out[:, :-1].mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(out[:, :-1].std(axis=0), 1, atol=1e-9)
    assert (out[:, -1] == 1).all()
    before = scaler.state()["mean"].copy()
    scaler.transform(data * 10)  # transform alone never changes the statistics
    np.testing.assert_array_equal(scaler.mean, before)


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
@pytest.mark.parametrize("name", NAMES)
def test_choose_respects_mask(demo, name):
    agent = build(demo, name)
    rng = np.random.default_rng(2)
    agent.w = rng.normal(size=DIM)
    x = random_x(rng, 10)
    valid = np.zeros(10, dtype=bool)
    valid[[3, 7]] = True
    for greedy in (True, False):
        for _ in range(60):
            assert int(agent.choose(x, valid, greedy)) in (3, 7)
    with pytest.raises(ValueError):
        agent.choose(x, np.zeros(10, dtype=bool), True)


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
def test_linucb_matches_direct_solve(demo):
    agent = build(demo, "a3ucb", lam=2.0, reward_scale=1.0)
    assert isinstance(agent, A3Bandit)
    rng = np.random.default_rng(4)
    xs = rng.normal(size=(8, DIM))
    rewards = rng.normal(size=8)
    for xa, r in zip(xs, rewards, strict=True):
        agent.learn(xa[None, :], 0, float(r), None, None, None, False)
    a = 2.0 * np.eye(DIM) + xs.T @ xs
    theta = np.linalg.solve(a, xs.T @ rewards)
    np.testing.assert_allclose(agent.w, theta, atol=1e-8)
    np.testing.assert_allclose(agent.a_inv, np.linalg.inv(a), atol=1e-8)


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
def test_bandit_eps_moves_toward_reward(demo):
    agent = build(demo, "a3", lr=0.01, reward_scale=1.0)
    xa = np.ones((1, DIM))
    agent.learn(xa, 0, 1.0, None, None, None, False)
    assert float(agent.w @ xa[0]) > 0


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
def test_mc_update_uses_returns_to_go(demo):
    agent = build(demo, "a4", lr=0.001, reward_scale=1.0, gamma=1.0)
    assert isinstance(agent, A4MonteCarlo)
    x = np.zeros((2, DIM))
    x[0, 0], x[1, 1] = 1.0, 1.0
    agent.begin_episode()
    agent.learn(x[[0]], 0, 1.0, x[[1]], np.ones(1, bool), 0, False)
    agent.learn(x[[1]], 0, 2.0, None, None, None, True)
    agent.end_episode()
    # G_0 = 3, G_1 = 2: each weight moves toward its own return
    assert agent.w[0] == pytest.approx(0.001 * 3.0)
    assert agent.w[1] == pytest.approx(0.001 * 2.0)


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
def test_sarsa_and_q_targets_differ_on_next_action(demo):
    x = np.zeros((2, DIM))
    x[0, 0], x[1, 1] = 1.0, 1.0
    valid = np.ones(2, dtype=bool)
    out = {}
    for name in ("a5s", "a5q"):
        agent = build(demo, name, lr=1.0, reward_scale=1.0, gamma=1.0, clip=100.0)
        assert isinstance(agent, A5TD)
        agent.w[1], agent.w[2] = 5.0, 1.0
        row = np.zeros((1, DIM))
        row[0, 3] = 1.0
        nxt = np.zeros((2, DIM))
        nxt[0, 1], nxt[1, 2] = 1.0, 1.0  # Q(next, 0) = 5, Q(next, 1) = 1
        agent.learn(row, 0, 1.0, nxt, valid, 1, False)
        out[name] = agent.w[3]
    assert out["a5q"] == pytest.approx(1.0 + 5.0)  # max over next candidates
    assert out["a5s"] == pytest.approx(1.0 + 1.0)  # the next chosen action
    agent = build(demo, "a5s", lr=1.0, reward_scale=1.0, clip=100.0)
    row = np.zeros((1, DIM))
    row[0, 3] = 1.0
    agent.learn(row, 0, 1.0, None, None, None, True)  # terminal: target is the reward
    assert agent.w[3] == pytest.approx(1.0)


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
def test_td_error_is_clipped(demo):
    agent = build(demo, "a5q", lr=1.0, reward_scale=1.0, clip=2.0)
    row = np.zeros((1, DIM))
    row[0, 3] = 1.0
    agent.learn(row, 0, 100.0, None, None, None, True)
    assert agent.w[3] == pytest.approx(2.0)


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
@pytest.mark.parametrize("name", NAMES)
def test_save_load_roundtrip(demo, name, tmp_path):
    vocab, knowledge, ruleset = demo
    agent = build(demo, name)
    rng = np.random.default_rng(5)
    for _ in range(5):
        x = random_x(rng, 4)
        agent.scaler.update(x)
        agent.learn(agent.scaler.transform(x), 1, float(rng.normal()), None, None, None, True)
    agent.end_episode()
    path = tmp_path / "agent.npz"
    agent.save(path)
    loaded = type(agent).load(path, knowledge, vocab, ruleset)
    assert loaded.card == agent.card
    x = agent.scaler.transform(random_x(rng, 12))
    valid = np.ones(12, dtype=bool)
    assert loaded.choose(x, valid, True) == agent.choose(x, valid, True)
    np.testing.assert_array_equal(loaded.w, agent.w)
    np.testing.assert_array_equal(loaded.scaler.mean, agent.scaler.mean)
    via_registry = build(demo, name, weights=path)
    np.testing.assert_array_equal(via_registry.w, agent.w)


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
def test_unknown_hyperparameter_rejected(demo):
    with pytest.raises(ValueError, match="unknown hyperparameters"):
        build(demo, "a5s", bogus=1)


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001", "REQ-AGT-003")
@pytest.mark.parametrize("name", NAMES)
def test_make_agent_and_evaluate_on_demo(demo, name, tmp_path):
    from artigo_env.envs import ArtigoCoreEnv
    from artigo_env.evaluation import evaluate

    vocab, knowledge, ruleset = demo
    agent = build(demo, name)
    assert agent.card.interface == "candidates"
    assert len(agent.card.content_hash()) == 64
    result = evaluate(
        lambda seed: make_agent(name, vocab=vocab, knowledge=knowledge, ruleset=ruleset, seed=seed),
        lambda: ArtigoCoreEnv(corpus="demo", scenario="demo", ruleset=ruleset),
        "demo",
        [0],
        limit=2,
        out_dir=tmp_path / name,
    )
    assert result.summary


@pytest.mark.fast
@pytest.mark.req("REQ-AGT-001")
def test_init_bias_absorbs_the_mean_reward(demo):
    # with the bias at the mean reward, a step paid exactly that reward leaves the a2c weight alone
    agent = build(
        demo, "a3", init="a2c", init_weight=0.01, init_bias=-0.1, lr=0.01, reward_scale=0.1
    )
    x = np.zeros((1, DIM))
    x[0, -1] = 1.0
    x[0, 10] = 2.5  # the chosen candidate has a high a2c score
    w10 = agent.w[10]
    agent.learn(x, 0, -0.75, None, None, None, False)  # scaled target -0.075 = prediction
    assert agent.w[-1] == pytest.approx(-0.1)
    assert agent.w[10] == pytest.approx(w10)
