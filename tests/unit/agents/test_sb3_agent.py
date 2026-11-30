"""A6: per-candidate MaskablePPO policy and SB3Agent (SDD 12 §3, REQ-AGT-005; LOCAL-SB3-1)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")

import torch as th  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from artigo_env.agents.ppo_policy import PerCandidatePolicy  # noqa: E402
from artigo_env.agents.sb3 import SB3Agent, make_sb3_agent  # noqa: E402
from artigo_env.core.vocab import Vocabulary  # noqa: E402
from artigo_env.corpus.store import CorpusStore  # noqa: E402
from artigo_env.engine.rulesets import get_ruleset  # noqa: E402
from artigo_env.envs import ArtigoCoreEnv  # noqa: E402
from artigo_env.envs.core_env import resolve_corpus, resolve_vocab  # noqa: E402
from artigo_env.services.knowledge import KnowledgeStore, find_knowledge  # noqa: E402
from artigo_env.wrappers.candidates import CandidateWrapper  # noqa: E402
from artigo_env.wrappers.reward import RewardComposer  # noqa: E402

pytestmark = pytest.mark.fast
K = 64


@pytest.fixture(scope="module")
def demo():
    ruleset = get_ruleset("canonical")
    with CorpusStore.open(resolve_corpus("demo")) as store:
        build_id = store.build_id
    with Vocabulary.open(resolve_vocab(None, "demo", build_id, ruleset)) as vocab:
        knowledge = KnowledgeStore.open(find_knowledge(vocab.vocab_id), vocab=vocab)
        yield vocab, knowledge, ruleset


def make_env(demo):
    vocab, knowledge, ruleset = demo
    core = ArtigoCoreEnv(corpus="demo", scenario="demo", ruleset=ruleset)
    return CandidateWrapper(RewardComposer(core, preset="R0"), knowledge, k=K)


@pytest.fixture
def model(demo):
    venv = DummyVecEnv([lambda: make_env(demo)])
    return MaskablePPO(PerCandidatePolicy, venv, n_steps=16, batch_size=16, device="cpu", seed=0)


def batch(model, n=4):
    obs = {
        "cand_feats": th.randn(n, K, 17),
        "global_feats": th.randn(n, 24),
        "cand_mask": (th.rand(n, K) > 0.3).float(),
    }
    obs["cand_mask"][:, 0] = 1.0
    return obs


@pytest.mark.req("REQ-WRP-001")
def test_policy_builds_and_forward_shapes(model):
    policy = model.policy
    obs = batch(model, 5)
    mask = obs["cand_mask"].bool().numpy()
    actions, values, log_prob = policy(obs, action_masks=mask)
    assert actions.shape == (5,) and values.shape == (5, 1) and log_prob.shape == (5,)
    assert th.isfinite(values).all()
    assert policy.predict_values(obs).shape == (5, 1)
    value, log_p, entropy = policy.evaluate_actions(obs, actions, action_masks=mask)
    assert th.allclose(log_p, log_prob, atol=1e-5) and entropy.shape == (5,)


@pytest.mark.req("REQ-AGT-005")
def test_masked_candidates_are_never_sampled(model):
    policy = model.policy
    n = 256
    obs = batch(model, n)
    obs["cand_mask"].zero_()
    allowed = [3, 7]
    obs["cand_mask"][:, allowed] = 1.0
    mask = obs["cand_mask"].bool().numpy()
    for _ in range(20):
        actions, _, _ = policy(obs, action_masks=mask)
        assert set(actions.tolist()) <= set(allowed)


@pytest.mark.req("REQ-WRP-001")
def test_logits_are_permutation_equivariant(model):
    policy = model.policy.eval()
    obs = batch(model, 3)
    perm = th.randperm(K)
    permuted = dict(obs, cand_feats=obs["cand_feats"][:, perm], cand_mask=obs["cand_mask"][:, perm])
    with th.no_grad():
        logits = policy.get_distribution(obs).distribution.logits
        logits_p = policy.get_distribution(permuted).distribution.logits
        v, v_p = policy.predict_values(obs), policy.predict_values(permuted)
    assert th.allclose(logits[:, perm], logits_p, atol=1e-5)
    assert th.allclose(v, v_p, atol=1e-5)


@pytest.mark.req("REQ-AGT-005")
def test_sb3_agent_plays_allowed_actions_of_v(demo, model, tmp_path):
    vocab, knowledge, ruleset = demo
    path = tmp_path / "model.zip"
    model.save(path)
    agent = make_sb3_agent(path, vocab, knowledge, ruleset, seed=3, k=K)
    assert isinstance(agent, SB3Agent)
    assert agent.card.algorithm == "a6-maskable-ppo" and agent.card.interface == "candidates"
    env = ArtigoCoreEnv(corpus="demo", scenario="demo", ruleset=ruleset)
    obs, info = env.reset(seed=0)
    agent.reset(obs, info)
    for _ in range(25):
        mask = env.action_masks()
        action = agent.act(obs, info, mask)
        assert isinstance(action, int) and 0 <= action < vocab.size and mask[action]
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    env.close()


@pytest.mark.req("REQ-AGT-003")
def test_sb3_agent_is_reproducible_after_reset(demo, model, tmp_path):
    vocab, knowledge, ruleset = demo
    path = tmp_path / "m.zip"
    model.save(path)
    agent = make_sb3_agent(path, vocab, knowledge, ruleset, seed=1, k=K)
    env = ArtigoCoreEnv(corpus="demo", scenario="demo", ruleset=ruleset)
    runs = []
    for _ in range(2):
        obs, info = env.reset(seed=5)
        agent.reset(obs, info)
        runs.append(agent.act(obs, info, env.action_masks()))
    assert runs[0] == runs[1]
    env.close()
    assert np.isfinite(runs[0])
