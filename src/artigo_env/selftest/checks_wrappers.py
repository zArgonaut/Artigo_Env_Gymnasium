"""Self-test checks of phase F5: context_c1, candidates and reward composition (AMD-006)."""

from __future__ import annotations

from typing import Any

import numpy as np

from artigo_env.selftest.checks import expect, expect_equal
from artigo_env.selftest.registry import Context, check


def _demo() -> tuple[Any, Any]:
    from artigo_env.envs.core_env import ArtigoCoreEnv
    from artigo_env.services.knowledge import KnowledgeStore, find_knowledge

    env = ArtigoCoreEnv(corpus="demo")
    return env, KnowledgeStore.open(find_knowledge(env.vocabulary.vocab_id))


@check("wrappers", "context_c1 incremental tracker equals a fresh one")
def context_tracker(ctx: Context) -> str:
    from artigo_env.services.context import ContextTracker, shared_tables

    env, knowledge = _demo()
    tables = shared_tables(knowledge.path, env.vocabulary)
    obs, _ = env.reset(seed=0)
    tracker = ContextTracker(tables, len(obs["body_lemma"]), len(obs["title_lemma"]))
    tracker.reset(obs)
    order = np.argsort(-knowledge.lemma_stats["freq"])[:12]
    for action in order.tolist():
        obs, _, terminated, truncated, _ = env.step(int(action))
        tracker.update(obs)
        if terminated or truncated:
            break
    fresh = ContextTracker(tables, len(obs["body_lemma"]), len(obs["title_lemma"]))
    fresh.reset(obs)
    gap = float(np.abs(tracker.body_scores - fresh.body_scores).max())
    expect(gap < 1e-9, f"incremental context sums drift by {gap}")
    env.close()
    return f"{tracker.body.n_gaps} body gaps, {tracker.body.n_context} with context"


@check("wrappers", "candidate wrapper: masks, spaces and shuffled order")
def candidates(ctx: Context) -> str:
    from artigo_env.wrappers.candidates import CandidateWrapper

    env, knowledge = _demo()
    wrapped = CandidateWrapper(env, knowledge, k=16)
    obs, _ = wrapped.reset(seed=0)
    positions = set()
    for _ in range(10):
        expect(wrapped.observation_space.contains(obs), "candidate observation outside its space")
        mask = wrapped.action_masks()
        actions = wrapped.candidate_actions()
        expect(bool(env.action_masks()[actions[mask]].all()), "a candidate is a guessed action")
        positions.add(int(np.flatnonzero(actions == int(np.min(actions[mask])))[0]))
        obs, _, terminated, truncated, _ = wrapped.step(int(np.flatnonzero(mask)[0]))
        if terminated or truncated:
            break
    expect(len(positions) > 1, "candidate order is not shuffled")
    wrapped.close()
    return f"K=16, {len(positions)} distinct positions of the same candidate"


@check("wrappers", "reward composer: components every step, base reward intact")
def reward_composer(ctx: Context) -> str:
    from artigo_env.wrappers.reward import RewardComposer

    env, _ = _demo()
    composed = RewardComposer(env, preset="R2", gamma=1.0)
    composed.reset(seed=0)
    total = shaping = 0.0
    steps = 0
    for action in np.flatnonzero(env.action_masks())[:30].tolist():
        _, reward, terminated, truncated, info = composed.step(int(action))
        components = info["reward_components"]
        expect("base" in components, "reward_components lacks the base reward")
        total += float(reward)
        shaping += float(sum(v for k, v in components.items() if k != "base"))
        steps += 1
        if terminated or truncated:
            break
    expect_equal(round(total - shaping, 6), -float(steps), "base reward sum")
    composed.close()
    return f"{steps} steps, shaping sum {shaping:.2f}"
