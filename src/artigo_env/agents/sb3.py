"""``SB3Agent``: a trained MaskablePPO model as an agent of the evaluation harness (SDD 12 §3).

The agent acts on the *core* environment: it builds the same candidates as ``CandidateWrapper``
with a ``CandidateBuilder`` (own generator, re-seeded at ``reset`` from the card seed), asks the
model for a candidate under the candidate mask (REQ-AGT-005) and returns that candidate's action
id of V. torch and sb3-contrib are imported lazily, so the package imports without the ``rl``
extra.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from artigo_env.agents.base import Obs
from artigo_env.agents.card import AgentCard
from artigo_env.core.vocab import Vocabulary
from artigo_env.engine.rulesets.presets import get_ruleset
from artigo_env.engine.rulesets.ruleset import Ruleset
from artigo_env.services.knowledge import KnowledgeStore
from artigo_env.wrappers.candidates import CandidateBuilder

ALGORITHM = "a6-maskable-ppo"
_RNG_TAG = 0xCA4D


class SB3Agent:
    """Deterministic (by default) candidate-interface agent over a MaskablePPO model."""

    def __init__(
        self,
        card: AgentCard,
        model: Any,
        builder: CandidateBuilder,
        *,
        deterministic: bool = True,
    ) -> None:
        self.card = card
        self.model = model
        self.builder = builder
        self.deterministic = deterministic
        self.seed = int(card.seed)
        self.rng = np.random.default_rng([self.seed, _RNG_TAG])

    def reset(self, obs: Obs, info: Mapping[str, Any]) -> None:
        self.rng = np.random.default_rng([self.seed, _RNG_TAG])
        self.builder.reset(obs)

    def act(
        self, obs: Obs, info: Mapping[str, Any], action_mask: npt.NDArray[np.bool_] | None
    ) -> int:
        if action_mask is None:
            action_mask = np.ones(self.builder.size, dtype=np.bool_)
        cands = self.builder.build(obs, action_mask, self.rng)
        obs_k = {
            "cand_feats": cands.feats,
            "global_feats": cands.globals_,
            "cand_mask": cands.mask.astype(np.int8),
        }
        action, _ = self.model.predict(
            obs_k, action_masks=cands.mask, deterministic=self.deterministic
        )
        return int(cands.actions[int(np.asarray(action).reshape(-1)[0])])

    def observe(self, transition: Any) -> None:
        """The trained policy does not learn online."""

    def save(self, path: Path) -> None:
        """Write the card; the weights live in the training run (``final.zip``)."""
        self.card.save(path)


def make_sb3_agent(
    model_path: str | Path,
    vocab: Vocabulary,
    knowledge: KnowledgeStore,
    ruleset: Ruleset | str,
    seed: int = 0,
    k: int = 64,
    device: str = "cpu",
    *,
    deterministic: bool = True,
    reward_preset: str = "R0",
    scenario: str = "demo",
    name: str = "a6",
    hyperparams: Mapping[str, Any] | None = None,
) -> SB3Agent:
    """Load ``model_path`` (a MaskablePPO zip) and wrap it as an agent."""
    from sb3_contrib import MaskablePPO

    rules = get_ruleset(ruleset) if isinstance(ruleset, str) else ruleset
    knowledge.check(vocab=vocab, ruleset_hash=rules.content_hash())
    model = MaskablePPO.load(str(model_path), device=device)
    card = AgentCard(
        name=name,
        algorithm=ALGORITHM,
        interface="candidates",
        hyperparams={"k": int(k), "deterministic": deterministic, **(hyperparams or {})},
        services=("lemma_stats", "title_stats", "context_c1"),
        candidates={"k": int(k)},
        reward_preset=reward_preset,
        ruleset=rules.name,
        scenario=scenario,
        source_config=knowledge.source_config,
        regime=knowledge.regime,
        seed=int(seed),
        vocab_id=vocab.vocab_id,
        knowledge_id=knowledge.knowledge_id,
    )
    builder = CandidateBuilder(knowledge, vocab, rules.lengths_visible, k=k)
    return SB3Agent(card, model, builder, deterministic=deterministic)


def make_a6(
    *,
    vocab: Vocabulary,
    knowledge: KnowledgeStore,
    ruleset: Ruleset | str,
    seed: int = 0,
    weights: str | Path,
    **hyperparams: Any,
) -> SB3Agent:
    """Registry-style factory for ``a6``; ``weights`` is the path of the trained zip.

    Recognised keywords: ``k``, ``device``, ``deterministic``, ``reward_preset``, ``scenario``;
    anything else is recorded in the card hyperparameters.
    """
    k = int(hyperparams.pop("k", 64))
    device = str(hyperparams.pop("device", "cpu"))
    deterministic = bool(hyperparams.pop("deterministic", True))
    fields = {
        key: hyperparams.pop(key) for key in ("reward_preset", "scenario") if key in hyperparams
    }
    return make_sb3_agent(
        weights,
        vocab,
        knowledge,
        ruleset,
        seed=seed,
        k=k,
        device=device,
        deterministic=deterministic,
        hyperparams=hyperparams,
        **fields,
    )


def register() -> None:
    """Add ``a6`` to the agent registry (idempotent)."""
    from artigo_env.agents.registry import AGENTS

    if "a6" not in AGENTS.names():  # the registry already lists it lazily
        AGENTS.register("a6", make_a6)
