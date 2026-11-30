"""Curve services: spaces, declared-only computation and knowledge compatibility (SDD 10 §6)."""

from __future__ import annotations

import shutil

import gymnasium as gym
import numpy as np
import pytest

import artigo_env  # noqa: F401  (registers ArtigoEnv-v0)
from artigo_env.core.obsview import ObsView, ServiceContext
from artigo_env.corpus.store import CorpusStore
from artigo_env.envs.core_env import resolve_corpus
from artigo_env.services import catalog
from artigo_env.services.catalog import make_service, service_names
from artigo_env.services.context_build import build_context
from artigo_env.services.knowledge import KnowledgeMismatchError, KnowledgeStore, find_knowledge
from artigo_env.wrappers import ServiceObservationWrapper

pytestmark = pytest.mark.fast

CATEGORY_2 = {"reference_spectrum", "hidden_vocab_estimate", "context_c1"}


@pytest.fixture(scope="module")
def demo_knowledge(tmp_path_factory):
    """The packaged demo store plus ``ngram_c1`` tables built in a temporary copy."""
    env = gym.make("ArtigoEnv-v0")
    core = env.unwrapped
    vocab = core._require_vocab()
    source = find_knowledge(vocab.vocab_id)
    target = tmp_path_factory.mktemp("knowledge") / "store"
    shutil.copytree(source, target)
    with CorpusStore.open(resolve_corpus("demo")) as store:
        build_context(target, store, core.ruleset, vocab)
    knowledge = KnowledgeStore.open(target, vocab=vocab)
    yield knowledge
    env.close()


def _play(env, n=8, seed=0):
    obs, info = env.reset(seed=seed)
    frames = [obs]
    for i in range(n):
        mask = env.action_masks()
        obs, _, terminated, truncated, info = env.step(int(np.flatnonzero(mask)[i]))
        frames.append(obs)
        if terminated or truncated:
            break
    return frames


@pytest.mark.req("REQ-SVC-004")
def test_outputs_are_fixed_size_and_inside_their_space(demo_knowledge):
    env = ServiceObservationWrapper(
        gym.make("ArtigoEnv-v0"), service_names(), knowledge=demo_knowledge
    )
    for seed in (0, 1, 2):
        for obs in _play(env, seed=seed):
            for name in service_names():
                value = obs[f"svc/{name}"]
                space = env.observation_space[f"svc/{name}"]
                assert value.dtype == np.float32 and value.shape == space.shape
                assert np.isfinite(value).all()
                assert space.contains(value), name
            assert env.observation_space.contains(obs)
    env.close()


@pytest.mark.req("REQ-SVC-004")
def test_hidden_lengths_give_a_zero_histogram():
    env = ServiceObservationWrapper(
        gym.make("ArtigoEnv-v0", ruleset="no-lengths"), ["hidden_length_hist"]
    )
    for obs in _play(env, 3):
        assert not obs["svc/hidden_length_hist"].any()
    env.close()
    env = ServiceObservationWrapper(gym.make("ArtigoEnv-v0"), ["hidden_length_hist"])
    obs, _ = env.reset(seed=0)
    assert obs["svc/hidden_length_hist"].sum() == pytest.approx(1.0, abs=1e-5)
    env.close()


@pytest.mark.req("REQ-SVC-003")
def test_only_declared_services_are_computed(monkeypatch):
    calls: dict[str, int] = {}

    def counting(cls):
        class Counting(cls):
            def compute(self, obs, ctx):
                calls[self.name] = calls.get(self.name, 0) + 1
                return super().compute(obs, ctx)

        return Counting

    for name in ("hit_stats", "observed_zipf", "title_progress"):
        monkeypatch.setitem(catalog.SERVICES, name, counting(catalog.SERVICES[name]))
    env = ServiceObservationWrapper(gym.make("ArtigoEnv-v0"), ["hit_stats"])
    _play(env, 3)
    assert calls == {"hit_stats": 4}
    assert set(env.observation_space.spaces) >= {"svc/hit_stats"}
    assert "svc/observed_zipf" not in env.observation_space.spaces
    env.close()


@pytest.mark.req("REQ-SVC-005")
def test_category_2_requires_a_matching_knowledge_store():
    for name in sorted(CATEGORY_2):
        with pytest.raises(KnowledgeMismatchError):
            ServiceObservationWrapper(gym.make("ArtigoEnv-v0"), [name])
    env = gym.make("ArtigoEnv-v0")
    other_ruleset = gym.make("ArtigoEnv-v0", ruleset="hard").unwrapped
    other = KnowledgeStore.open(find_knowledge(other_ruleset._require_vocab().vocab_id))
    with pytest.raises(KnowledgeMismatchError, match="vocabulary"):
        ServiceObservationWrapper(env, ["reference_spectrum"], knowledge=other)


@pytest.mark.req("REQ-SVC-005")
def test_category_2_compute_also_checks_the_store():
    env = gym.make("ArtigoEnv-v0")
    obs, info = env.reset(seed=0)
    ctx = ServiceContext(vocab=env.unwrapped._require_vocab(), knowledge=None)
    service = make_service("hidden_vocab_estimate")
    with pytest.raises(KnowledgeMismatchError):
        service.compute(ObsView.from_obs(obs, info), ctx)


@pytest.mark.req("REQ-SVC-001")
def test_obsview_is_read_only():
    env = gym.make("ArtigoEnv-v0")
    obs, info = env.reset(seed=0)
    view = ObsView.from_obs(obs, info)
    assert view.n_body > 0 and view.step == 0
    with pytest.raises(ValueError):
        view.body_lemma[0] = 1
    with pytest.raises(AttributeError):
        view.step = 3  # type: ignore[misc]


@pytest.mark.req("REQ-SVC-004")
def test_registry_names_and_unknown_service():
    assert set(service_names()) > CATEGORY_2
    assert len(service_names()) == 9
    with pytest.raises(KeyError, match="unknown service"):
        make_service("nope")
