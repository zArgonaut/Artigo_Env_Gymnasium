"""Registry and factory of the reference agents (SDD 12 §2)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from artigo_env.agents.a0_random import A0RandomFreq
from artigo_env.agents.a1_greedy import A1GreedyFreq
from artigo_env.agents.a2_deductive import A2Deductive
from artigo_env.agents.bandit import A3Bandit
from artigo_env.agents.base import Agent
from artigo_env.agents.candidate import A2Candidates, CandidateAgent
from artigo_env.agents.card import AgentCard
from artigo_env.agents.linear import A5TD, A4MonteCarlo
from artigo_env.core.registry import Registry
from artigo_env.core.vocab import Vocabulary
from artigo_env.engine.rulesets.presets import get_ruleset
from artigo_env.engine.rulesets.ruleset import Ruleset
from artigo_env.services.knowledge import KnowledgeStore

AgentFactory = Callable[..., Agent]
AGENTS: Registry[AgentFactory] = Registry("agent")

ALGORITHMS = {
    "a0": "a0-random-freq",
    "a1": "a1-greedy-freq",
    "a2": "a2-deductive",
    "a2c": "a2-deductive-context-c1",
}
SERVICES = {
    "a0": ("lemma_stats",),
    "a1": ("lemma_stats",),
    "a2": ("lemma_stats", "title_stats"),
    "a2c": ("lemma_stats", "title_stats", "context_c1"),
}
DEFAULTS: dict[str, dict[str, Any]] = {
    "a0": {"smoothing": 1.0},
    "a1": {},
    "a2": {"lam": 1.0, "alpha": 0.5, "numeric_title": True},
    "a2c": {"lam": 1.0, "alpha": 0.5, "numeric_title": True, "mu": 1.0, "nu": 1.0},
}
CARD_FIELDS = ("reward_preset", "scenario")


def make_card(
    name: str,
    *,
    vocab: Vocabulary,
    knowledge: KnowledgeStore,
    ruleset: Ruleset,
    seed: int,
    hyperparams: dict[str, Any],
    **card_fields: Any,
) -> AgentCard:
    unknown = set(hyperparams) - set(DEFAULTS[name])
    if unknown:
        raise ValueError(
            f"unknown hyperparameters for {name}: {sorted(unknown)}; "
            f"accepted: {sorted(DEFAULTS[name])}"
        )
    return AgentCard(
        name=name,
        algorithm=ALGORITHMS[name],
        interface="core",
        hyperparams={**DEFAULTS[name], **hyperparams},
        services=SERVICES[name],
        ruleset=ruleset.name,
        source_config=knowledge.source_config,
        regime=knowledge.regime,
        seed=int(seed),
        vocab_id=vocab.vocab_id,
        knowledge_id=knowledge.knowledge_id,
        **card_fields,
    )


def _split(hyper: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    fields = {key: hyper.pop(key) for key in CARD_FIELDS if key in hyper}
    return hyper, fields


def _register(name: str) -> None:
    def factory(
        *,
        vocab: Vocabulary,
        knowledge: KnowledgeStore,
        ruleset: Ruleset | str,
        seed: int = 0,
        **hyperparams: Any,
    ) -> Agent:
        rules = get_ruleset(ruleset) if isinstance(ruleset, str) else ruleset
        knowledge.check(vocab=vocab, ruleset_hash=rules.content_hash())
        hyper, fields = _split(dict(hyperparams))
        card = make_card(
            name,
            vocab=vocab,
            knowledge=knowledge,
            ruleset=rules,
            seed=seed,
            hyperparams=hyper,
            **fields,
        )
        if name == "a0":
            return A0RandomFreq(card, knowledge)
        if name == "a1":
            return A1GreedyFreq(card, knowledge)
        return A2Deductive(card, knowledge, vocab, rules)

    AGENTS.register(name, factory)


for _name in ALGORITHMS:
    _register(_name)


# -- linear candidate agents (A3-A5, AMD-006) -----------------------------------------------------

CANDIDATE_ALGORITHMS = {
    "a3": "a3-bandit-eps",
    "a3ucb": "a3-bandit-linucb",
    "a4": "a4-mc-linear",
    "a5s": "a5-sarsa-linear",
    "a5q": "a5-qlearning-linear",
    "a2k": "a2-deductive-context-c1-candidates",
}
_EPS = {"lr": 0.002, "clip": 10.0, "eps_start": 0.3, "eps_end": 0.02, "eps_decay_steps": 300_000}
CANDIDATE_DEFAULTS: dict[str, dict[str, Any]] = {
    "a3": {**_EPS, "algo": "eps", "reward_scale": 0.1},
    "a3ucb": {"algo": "linucb", "lam": 1.0, "alpha": 1.0, "reward_scale": 0.1},
    "a4": {**_EPS, "reward_scale": 0.01, "gamma": 1.0},
    "a5s": {**_EPS, "algo": "sarsa", "reward_scale": 0.01, "gamma": 1.0},
    "a5q": {**_EPS, "algo": "qlearning", "reward_scale": 0.01, "gamma": 1.0},
    "a2k": {},
}
CANDIDATE_CLASSES: dict[str, type[CandidateAgent]] = {
    "a3": A3Bandit,
    "a3ucb": A3Bandit,
    "a4": A4MonteCarlo,
    "a5s": A5TD,
    "a5q": A5TD,
    "a2k": A2Candidates,
}
CANDIDATE_SERVICES = ("lemma_stats", "title_stats", "context_c1")
# Accepted by every candidate learner but recorded only when given (cards of earlier runs keep
# their hashes): ``init`` ("zero" | "a2c"), ``init_weight`` and ``init_bias``.
OPTIONAL_HYPERPARAMS = frozenset({"init", "init_weight", "init_bias"})


def _register_candidate(name: str) -> None:
    def factory(
        *,
        vocab: Vocabulary,
        knowledge: KnowledgeStore,
        ruleset: Ruleset | str,
        seed: int = 0,
        weights: str | Path | None = None,
        k: int = 64,
        quotas: dict[str, int] | None = None,
        zipf: bool = False,
        **hyperparams: Any,
    ) -> Agent:
        rules = get_ruleset(ruleset) if isinstance(ruleset, str) else ruleset
        knowledge.check(vocab=vocab, ruleset_hash=rules.content_hash())
        hyper, fields = _split(dict(hyperparams))
        defaults = CANDIDATE_DEFAULTS[name]
        unknown = set(hyper) - set(defaults) - OPTIONAL_HYPERPARAMS
        if unknown:
            raise ValueError(
                f"unknown hyperparameters for {name}: {sorted(unknown)}; "
                f"accepted: {sorted(defaults)}"
            )
        card = AgentCard(
            name=name,
            algorithm=CANDIDATE_ALGORITHMS[name],
            interface="candidates",
            hyperparams={**defaults, **hyper},
            services=CANDIDATE_SERVICES,
            candidates={
                "k": int(k),
                "quotas": dict(quotas) if quotas else None,
                **({"zipf": True} if zipf else {}),  # absent when off: older cards keep their hash
            },
            ruleset=rules.name,
            source_config=knowledge.source_config,
            regime=knowledge.regime,
            seed=int(seed),
            vocab_id=vocab.vocab_id,
            knowledge_id=knowledge.knowledge_id,
            **fields,
        )
        agent = CANDIDATE_CLASSES[name](card, knowledge, vocab, rules)
        if weights is not None:
            agent.load_state(Path(weights))
        return agent

    AGENTS.register(name, factory)


for _name in CANDIDATE_ALGORITHMS:
    _register_candidate(_name)


def _make_a6(**kwargs: Any) -> Agent:
    """``a6`` (MaskablePPO, extra ``rl``): imported only when built (``weights`` = model zip)."""
    from artigo_env.agents.sb3 import make_a6

    return make_a6(**kwargs)


AGENTS.register("a6", _make_a6)


def make_agent(
    name: str,
    *,
    vocab: Vocabulary,
    knowledge: KnowledgeStore,
    ruleset: Ruleset | str,
    seed: int = 0,
    **hyperparams: Any,
) -> Agent:
    """Build agent ``name`` (``a0``, ``a1``, ``a2``, ``a2c``: A2 with ``context_c1``).

    The linear candidate agents ``a3``, ``a3ucb``, ``a4``, ``a5s``, ``a5q`` also take ``k``,
    ``quotas`` and ``weights`` (path of a trained ``.npz``; the scaler is restored and frozen).

    ``hyperparams`` may also set the card fields ``reward_preset`` and ``scenario``.
    """
    return AGENTS.get(name)(
        vocab=vocab, knowledge=knowledge, ruleset=ruleset, seed=seed, **hyperparams
    )
