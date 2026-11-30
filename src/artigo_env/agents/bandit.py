"""A3: linear contextual bandit on the immediate reward of the chosen candidate (AMD-006).

``eps``: ε-greedy with ε decaying linearly, SGD on the squared error of ``w.x`` against the
scaled reward. ``linucb``: ridge regression with ``A = lam I + sum x x^T``, ``b = sum r x``,
``theta = A^-1 b`` kept by Sherman-Morrison updates; training scores add the bonus
``alpha * sqrt(x^T A^-1 x)``; the greedy evaluation policy is ``argmax theta.x``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from artigo_env.agents.candidate import DIM, Array, CandidateAgent, Mask, masked_argmax
from artigo_env.agents.card import AgentCard
from artigo_env.core.vocab import Vocabulary
from artigo_env.engine.rulesets.ruleset import Ruleset
from artigo_env.services.knowledge import KnowledgeStore


class A3Bandit(CandidateAgent):
    def __init__(
        self, card: AgentCard, knowledge: KnowledgeStore, vocab: Vocabulary, ruleset: Ruleset
    ) -> None:
        super().__init__(card, knowledge, vocab, ruleset)
        self.algo = str(self.hyper.get("algo", "eps"))
        if self.algo not in ("eps", "linucb"):
            raise ValueError(f"algo must be 'eps' or 'linucb', got {self.algo!r}")
        self.lam = float(self.hyper.get("lam", 1.0))
        self.alpha = float(self.hyper.get("alpha", 1.0))
        self.a_inv = np.eye(DIM) / self.lam
        self.b = np.zeros(DIM)

    def choose(self, x: Array, valid: Mask, greedy: bool) -> int:
        if self.algo == "eps" or greedy:
            return super().choose(x, valid, greedy)
        if not valid.any():
            raise ValueError("no valid candidate")
        self.steps += 1
        bonus = np.sqrt(np.maximum(np.einsum("kd,de,ke->k", x, self.a_inv, x), 0.0))
        return masked_argmax(x @ self.w + self.alpha * bonus, valid)

    def learn(
        self,
        x: Array,
        action: int,
        reward: float,
        x_next: Array | None,
        valid_next: Mask | None,
        action_next: int | None,
        terminated: bool,
    ) -> None:
        xa = x[action]
        r = reward * self.reward_scale
        if self.algo == "eps":
            self.sgd_step(xa, r)
            return
        u = self.a_inv @ xa
        self.a_inv -= np.outer(u, u) / (1.0 + float(xa @ u))
        self.b += r * xa
        self.w = self.a_inv @ self.b

    def extra_state(self) -> dict[str, Any]:
        return {"a_inv": self.a_inv.copy(), "b": self.b.copy()}

    def load_extra_state(self, state: Mapping[str, Any]) -> None:
        if "a_inv" in state:
            self.a_inv = np.asarray(state["a_inv"], dtype=np.float64).copy()
            self.b = np.asarray(state["b"], dtype=np.float64).copy()
