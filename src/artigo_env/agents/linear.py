"""A4 (Monte Carlo) and A5 (SARSA, Q-learning): linear Q(s, a) = w.x(a), ε-greedy (AMD-006).

Rewards are multiplied by ``reward_scale``. TD errors are clipped to ``[-clip, clip]``. A
truncated episode (T_max) bootstraps from the last state like any non-terminal step.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from artigo_env.agents.candidate import Array, CandidateAgent, Mask
from artigo_env.agents.card import AgentCard
from artigo_env.core.vocab import Vocabulary
from artigo_env.engine.rulesets.ruleset import Ruleset
from artigo_env.services.knowledge import KnowledgeStore


class A4MonteCarlo(CandidateAgent):
    """Every-visit Monte Carlo control: updates at the end of the episode on the returns."""

    def __init__(
        self, card: AgentCard, knowledge: KnowledgeStore, vocab: Vocabulary, ruleset: Ruleset
    ) -> None:
        super().__init__(card, knowledge, vocab, ruleset)
        self._xs: list[Any] = []
        self._rs: list[float] = []

    def begin_episode(self) -> None:
        self._xs, self._rs = [], []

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
        self._xs.append(x[action].copy())
        self._rs.append(reward * self.reward_scale)

    def end_episode(self) -> None:
        g = 0.0
        returns = np.zeros(len(self._rs))
        for t in range(len(self._rs) - 1, -1, -1):
            g = self._rs[t] + self.gamma * g
            returns[t] = g
        for t, xa in enumerate(self._xs):
            self.sgd_step(xa, float(returns[t]))
        self._xs, self._rs = [], []
        super().end_episode()


class A5TD(CandidateAgent):
    """One-step semi-gradient TD control; ``algo`` is ``sarsa`` or ``qlearning``."""

    def __init__(
        self, card: AgentCard, knowledge: KnowledgeStore, vocab: Vocabulary, ruleset: Ruleset
    ) -> None:
        super().__init__(card, knowledge, vocab, ruleset)
        self.algo = str(self.hyper.get("algo", "sarsa"))
        if self.algo not in ("sarsa", "qlearning"):
            raise ValueError(f"algo must be 'sarsa' or 'qlearning', got {self.algo!r}")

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
        target = reward * self.reward_scale
        if not terminated and x_next is not None and valid_next is not None and valid_next.any():
            q_next = x_next @ self.w
            if self.algo == "qlearning" or action_next is None:
                bootstrap = float(np.max(np.where(valid_next, q_next, -np.inf)))
            else:
                bootstrap = float(q_next[action_next])
            target += self.gamma * bootstrap
        self.sgd_step(x[action], target)
