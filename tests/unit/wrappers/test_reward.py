"""RewardComposer: base reward, potential terms, components and presets (SDD 11 §5, §6)."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest

import artigo_env  # noqa: F401  (registers ArtigoEnv-v0)
from artigo_env.wrappers import REWARD_PRESETS, RewardComposer
from artigo_env.wrappers.reward import text_fraction

pytestmark = pytest.mark.fast


def _make(max_steps=400, **kwargs):
    env = gym.make("ArtigoEnv-v0", max_episode_steps=max_steps, max_steps=max_steps)
    return RewardComposer(env, **kwargs)


def _winning_actions(env):
    """Action ids that reveal the whole title of the current article (peeks at the core)."""
    core = env.unwrapped
    n = core._episode.n_title
    ids = core._episode.lemma[:n]
    stop = core._episode.stop[:n]
    size = len(core._guessed)
    return sorted({int(i) for i, s in zip(ids, stop, strict=True) if not s and 0 <= i < size})


def _episode(env, actions, seed):
    obs, info = env.reset(seed=seed)
    rows, terminated, truncated = [], False, False
    for a in actions:
        if terminated or truncated:
            break
        obs, reward, terminated, truncated, info = env.step(a)
        rows.append((reward, info, terminated, truncated))
    return rows


def _winnable(env):
    for seed in range(40):
        env.reset(seed=seed)
        actions = _winning_actions(env)
        if not actions:
            continue
        rows = _episode(env, actions, seed)
        if rows[-1][2]:
            return seed, actions
    pytest.skip("no winnable demo article found")


@pytest.mark.req("REQ-RWD-001")
def test_base_reward_is_present_unless_replaced():
    for name, specs in REWARD_PRESETS.items():
        if name == "R3":
            continue
        env = _make(preset=name)
        replaced = any(t in ("sparse_win", "terminal_normalized_n") for t, _ in specs)
        env.reset(seed=0)
        _, reward, *_, info = env.step(0)
        base = info["reward_components"]["base"]
        assert base == (0.0 if replaced else -1.0), name
        assert reward == pytest.approx(sum(info["reward_components"].values()))
    env = _make(terms=[("terminal_normalized_n", 1.0)])
    assert env.replaces_base


@pytest.mark.req("REQ-RWD-001")
def test_presets_construct_and_r3_is_deferred():
    for name in REWARD_PRESETS:
        if name == "R3":
            with pytest.raises(NotImplementedError, match="R3 deferred to F8 .AMD-006."):
                _make(preset=name)
        else:
            assert _make(preset=name).preset == name
    with pytest.raises(ValueError):
        _make(preset="R9")
    with pytest.raises(ValueError):
        _make(terms=[("nope", 1.0)])
    with pytest.raises(ValueError):
        _make(terms=[("phi_text", 1.0)], preset="R1")


@pytest.mark.req("REQ-RWD-002")
def test_potential_is_zero_only_when_terminated_not_when_truncated():
    # truncated: the last step keeps Phi(s') = phi(final), so F = gamma*phi - phi_prev
    env = _make(max_steps=3, terms=[("phi_text", 1.0)], gamma=0.9)
    obs, info = env.reset(seed=0)
    phis = [text_fraction(_obs_view(obs, info))]
    for a in range(3):
        obs, _, terminated, truncated, info = env.step(a)
        phis.append(text_fraction(_obs_view(obs, info)))
    assert truncated and not terminated
    assert info["reward_components"]["phi_text"] == pytest.approx(0.9 * phis[-1] - phis[-2])
    # terminated: Phi(s') = 0
    env = _make(terms=[("phi_text", 1.0)], gamma=0.9)
    seed, actions = _winnable(env)
    obs, info = env.reset(seed=seed)
    prev_phi = 0.0
    for a in actions:
        prev_phi = text_fraction(_obs_view(obs, info))
        obs, _, terminated, _, info = env.step(a)
    assert terminated
    assert info["reward_components"]["phi_text"] == pytest.approx(-prev_phi)


@pytest.mark.req("REQ-RWD-004")
@pytest.mark.parametrize("gamma", [1.0, 0.95])
@pytest.mark.parametrize("term", ["phi_text", "phi_title_letters", "phi_title_tokens"])
def test_telescoping_sum_equals_discounted_potential_difference(term, gamma):
    env = _make(terms=[(term, 1.0)], gamma=gamma)
    seed, actions = _winnable(env)
    rows = _episode(env, actions, seed)
    total = sum(
        gamma**t * info["reward_components"][term] for t, (_, info, _, _) in enumerate(rows)
    )
    # Phi(s_0) from a fresh reset, Phi(s_T) = 0 (terminated)
    obs, info = env.reset(seed=seed)
    phi0 = env.terms[0][0].phi(_obs_view(obs, info))
    assert rows[-1][2]
    assert total == pytest.approx(-phi0, abs=1e-9)
    # a truncated episode keeps the final potential
    env = _make(max_steps=4, terms=[(term, 1.0)], gamma=gamma)
    obs, info = env.reset(seed=seed)
    phi0 = env.terms[0][0].phi(_obs_view(obs, info))
    total = 0.0
    for t in range(4):
        obs, _, terminated, truncated, info = env.step(t)
        total += gamma**t * info["reward_components"][term]
    assert truncated and not terminated
    phi_t = env.terms[0][0].phi(_obs_view(obs, info))
    assert total == pytest.approx(gamma**4 * phi_t - phi0, abs=1e-9)


def _obs_view(obs, info):
    from artigo_env.core.obsview import ObsView

    return ObsView.from_obs(obs, info)


@pytest.mark.req("REQ-RWD-005")
def test_reward_components_are_present_at_every_step():
    env = _make(preset="R4")
    env.reset(seed=3)
    for _ in range(6):
        _, reward, _, _, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
        comps = info["reward_components"]
        assert {"base", "hit_bonus", "miss_penalty", "win_bonus"} <= set(comps)
        assert reward == pytest.approx(sum(comps.values()))


@pytest.mark.req("REQ-RWD-001")
def test_hit_bonus_scale_and_win_terms():
    env = _make(terms=[("hit_bonus", 0.5)], scale=2.0)
    env.reset(seed=0)
    for a in range(10):
        _, reward, *_, info = env.step(a)
        out = info["outcome"]
        c = info["reward_components"]
        if out == "hit":
            assert c["hit_bonus"] == pytest.approx(2.0 * 0.5 * math.log1p(info["count"]))
        assert c["base"] == (-2.0 if info["counted"] else 0.0)
    env = _make(preset="R5")
    seed, actions = _winnable(env)
    rows = _episode(env, actions, seed)
    assert [r for r, *_ in rows[:-1]] == [0.0] * (len(rows) - 1)
    assert rows[-1][0] == 1.0
    env = _make(preset="R4")
    rows = _episode(env, actions, seed)
    assert rows[-1][1]["reward_components"]["win_bonus"] == 50.0


@pytest.mark.req("REQ-WRP-001")
def test_action_masks_are_forwarded():
    env = _make(preset="R1")
    env.reset(seed=0)
    mask = env.action_masks()
    assert mask.dtype == np.bool_ and mask.all()
    env.step(5)
    assert not env.action_masks()[5]
    assert env.gamma == 1.0


@pytest.mark.req("REQ-RWD-005")
def test_title_progress_rewards_the_winning_step_and_sums_to_one():
    env = _make(terms=[("title_progress", 1.0)])
    seed, actions = _winnable(env)
    rows = _episode(env, actions, seed)
    values = [info["reward_components"]["title_progress"] for _, info, _, _ in rows]
    assert rows[-1][2]  # terminated
    assert values[-1] > 0  # unlike a potential term, completing the title is rewarded
    assert sum(values) == pytest.approx(1.0)
    assert min(values) >= 0.0


@pytest.mark.req("REQ-RWD-005")
def test_title_hit_pays_one_per_title_revealing_step():
    env = _make(terms=[("title_hit", 1.0)])
    seed, actions = _winnable(env)
    rows = _episode(env, actions, seed)
    values = [info["reward_components"]["title_hit"] for _, info, _, _ in rows]
    assert rows[-1][2]
    assert set(values) <= {0.0, 1.0}
    assert values[-1] == 1.0
    assert 1 <= sum(values) <= len(actions)
    # a step that reveals title words costs 0 instead of -1 with weight 1
    assert rows[-1][0] == pytest.approx(0.0)
