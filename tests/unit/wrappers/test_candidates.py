"""CandidateWrapper and CandidateBuilder (SDD 11 §3; REQ-WRP-001, -002, -003, -005)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from artigo_env.envs import ArtigoCoreEnv
from artigo_env.services.knowledge import KnowledgeStore, find_knowledge
from artigo_env.wrappers.candidates import (
    DEFAULT_QUOTAS,
    FEATURES,
    GLOBALS,
    N_FEATURES,
    N_GLOBALS,
    CandidateWrapper,
    SummaryView,
    builder_for,
)

pytestmark = pytest.mark.fast


def _env(k: int = 16, quotas=None):
    core = ArtigoCoreEnv(corpus="demo")
    knowledge = KnowledgeStore.open(find_knowledge(core.vocabulary.vocab_id))
    return core, CandidateWrapper(core, knowledge, k=k, quotas=quotas)


def _quotas(k):
    return {"freq": 3, "context": 4, "length": 2, "title": 3, "value": 3, "explore": 1}


@pytest.mark.req("REQ-WRP-001")
def test_observation_space_and_masked_actions_map_to_allowed_actions():
    core, env = _env(16, _quotas(16))
    assert len(FEATURES) == N_FEATURES and len(GLOBALS) == N_GLOBALS
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    seen = set()
    for _ in range(12):
        mask = env.action_masks()
        assert mask.dtype == np.bool_ and mask.shape == (16,) and mask.any()
        assert (obs["cand_mask"].astype(bool) == mask).all()
        actions = env.candidate_actions()
        assert ((actions >= 0) == mask).all()
        assert core.action_masks()[actions[mask]].all()  # never a guessed action
        index = int(np.flatnonzero(mask)[0])
        obs, _, terminated, truncated, info = env.step(index)
        assert info["candidate_action"] == actions[index]
        seen.add(int(actions[index]))
        assert env.observation_space.contains(obs)
        if terminated or truncated:
            break
    assert len(seen) >= 2
    with pytest.raises(ValueError):
        env.step(16)


@pytest.mark.req("REQ-WRP-002")
def test_candidate_order_is_shuffled_every_step():
    _, env = _env(16, _quotas(16))
    env.reset(seed=0)
    positions = []
    for _ in range(20):  # same article start, same candidate set, different order
        actions = env.candidate_actions()
        target = int(actions[actions >= 0].min())
        positions.append(int(np.flatnonzero(actions == target)[0]))
        env.reset(seed=None, options={"article_index": 0})
    assert len(set(positions)) > 3


@pytest.mark.req("REQ-WRP-002")
def test_same_seed_gives_same_candidates():
    _, a = _env(16, _quotas(16))
    _, b = _env(16, _quotas(16))
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    for key in oa:
        assert np.array_equal(oa[key], ob[key])
    assert np.array_equal(a.candidate_actions(), b.candidate_actions())


@pytest.mark.req("REQ-WRP-003")
def test_generators_and_quotas_are_validated_and_marked():
    core = ArtigoCoreEnv(corpus="demo")
    knowledge = KnowledgeStore.open(find_knowledge(core.vocabulary.vocab_id))
    assert set(DEFAULT_QUOTAS) == {"freq", "context", "length", "title", "value", "explore"}
    with pytest.raises(ValueError, match="unknown"):
        builder_for(core, knowledge, k=8, quotas={"theme": 2})
    with pytest.raises(ValueError, match="sum"):
        builder_for(core, knowledge, k=4, quotas={"freq": 3, "value": 3})
    builder = builder_for(core, knowledge, k=8, quotas={"freq": 8})
    obs, _ = core.reset(seed=0)
    builder.reset(obs)
    cands = builder.build(obs, core.action_masks(), np.random.default_rng(0))
    gen = cands.feats[cands.mask][:, FEATURES.index("gen_freq")]
    assert cands.mask.sum() == 8 and (gen == 1).all()


@pytest.mark.req("REQ-WRP-005")
def test_wrapper_is_recreated_from_the_spec():
    env = gym.make("ArtigoEnv-v0")
    vocab = env.unwrapped.vocabulary.vocab_id
    wrapped = CandidateWrapper(env, find_knowledge(vocab), k=16, quotas=_quotas(16))
    spec = wrapped.spec
    assert spec is not None and spec.additional_wrappers[-1].kwargs["k"] == 16
    again = gym.make(spec)
    obs, _ = again.reset(seed=0)
    assert set(obs) == {"cand_feats", "global_feats", "cand_mask"}
    again.close()
    wrapped.close()


@pytest.mark.req("REQ-WRP-001")
def test_summary_view_forwards_the_mask():
    _, env = _env(16, _quotas(16))
    view = SummaryView(env)
    obs, _ = view.reset(seed=0)
    assert obs["summary"].shape == (N_GLOBALS + 2 * N_FEATURES,)
    assert np.isfinite(obs["summary"]).all()
    assert view.action_masks().shape == (16,)


@pytest.mark.req("REQ-WRP-001")
def test_zipf_option_keeps_shapes_and_changes_only_two_features():
    core = ArtigoCoreEnv(corpus="demo")
    knowledge = KnowledgeStore.open(find_knowledge(core.vocabulary.vocab_id))
    plain = CandidateWrapper(core, knowledge, k=16, quotas=_quotas(16))
    core2 = ArtigoCoreEnv(corpus="demo")
    zipf = CandidateWrapper(core2, knowledge, k=16, quotas=_quotas(16), zipf=True)
    a, _ = plain.reset(seed=3)
    b, _ = zipf.reset(seed=3)
    assert zipf.observation_space == plain.observation_space
    for _ in range(6):
        assert (plain.candidate_actions() == zipf.candidate_actions()).all()
        m = a["cand_mask"].astype(bool)
        fa, fb = a["cand_feats"][m], b["cand_feats"][m]
        changed = [i for i in range(N_FEATURES) if not np.allclose(fa[:, i], fb[:, i])]
        assert set(changed) <= {FEATURES.index("log_expected"), FEATURES.index("a2c_score")}
        pz = b["cand_feats"][m, FEATURES.index("log_expected")]
        assert np.isfinite(b["cand_feats"]).all() and (pz >= 0).all() and (pz <= 1).all()
        i = int(np.flatnonzero(m)[0])
        a, *_ = plain.step(i)
        b, *_ = zipf.step(i)
    db = zipf.builder._z_db.copy()
    zipf.step(int(np.flatnonzero(b["cand_mask"])[0]))
    assert (zipf.builder._z_db <= db + 1e-9).all()  # guessed words leave the denominators
