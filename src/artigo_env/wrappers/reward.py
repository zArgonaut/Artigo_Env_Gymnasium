"""Rewards as configuration: ``RewardComposer`` and its terms (SDD 11 §5, DEC-079, DEC-080).

The composer sits right above the core environment. Its reward is ``scale * (base + sum of
weight * term)``; the base is the environment's reward (``-1`` per counted guess) unless a term
declares ``replaces_base`` (``sparse_win``, ``terminal_normalized_n``).
``info["reward_components"]`` holds the scaled contribution of every part at every step
(REQ-RWD-005).

Potential terms return ``F = gamma * Phi(s') - Phi(s)`` with ``Phi(s') = 0`` only when the episode
*terminated*; on truncation ``Phi(s')`` is computed normally (REQ-RWD-002). Their ``Phi`` is a
fraction in [0, 1] and the weight is the constant kappa of SDD 11 §5.2 (``kappa = 10`` in presets).
All signals come from the observation (``ObsView``) and the allow-listed ``info`` keys.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
import numpy.typing as npt

from artigo_env.core.obsview import ObsView

KAPPA = 10.0
ALPHA = 0.5
BETA = 0.5
BONUS_WIN = 50.0
BONUS_TITLE = 5.0
LAMBDA = 0.5
RHO = 1.0
R3_MESSAGE = "R3 deferred to F8 (AMD-006)"


@dataclass(frozen=True)
class Transition:
    prev: ObsView
    action: int
    next: ObsView
    info: Mapping[str, Any]
    base_reward: float
    terminated: bool
    truncated: bool


class RewardTerm(Protocol):
    name: str
    preserves_optimal_policy: bool

    def reset(self, obs: ObsView, info: Mapping[str, Any]) -> None: ...

    def __call__(self, tr: Transition) -> float: ...


# -- signals -----------------------------------------------------------------------------------


def text_fraction(view: ObsView) -> float:
    """Fraction of the body content tokens that are revealed."""
    revealed, total = view.body_content_counts()
    return revealed / total if total else 1.0


def hidden_mass(view: ObsView) -> float:
    return 1.0 - text_fraction(view)


def title_token_fraction(view: ObsView) -> float:
    value = view.title_progress.get("tokens")
    if value is not None:
        return float(value)
    revealed, total = view.title_content_counts()
    return revealed / total if total else 1.0


def title_letter_fraction(view: ObsView) -> float:
    value = view.title_progress.get("letters")  # None when the ruleset hides title lengths
    return float(value) if value is not None else title_token_fraction(view)


# -- terms -------------------------------------------------------------------------------------


class _Term:
    name = ""
    preserves_optimal_policy = False
    replaces_base = False

    def reset(self, obs: ObsView, info: Mapping[str, Any]) -> None:
        return None

    def __call__(self, tr: Transition) -> float:
        raise NotImplementedError


class PotentialTerm(_Term):
    """``gamma * Phi(s') - Phi(s)`` with ``Phi(s') = 0`` only on ``terminated``."""

    preserves_optimal_policy = True

    def __init__(self, gamma: float = 1.0) -> None:
        self.gamma = float(gamma)

    def phi(self, view: ObsView) -> float:
        raise NotImplementedError

    def __call__(self, tr: Transition) -> float:
        after = 0.0 if tr.terminated else self.phi(tr.next)
        return self.gamma * after - self.phi(tr.prev)


class PhiText(PotentialTerm):
    name = "phi_text"

    def phi(self, view: ObsView) -> float:
        return text_fraction(view)


class PhiTitleLetters(PotentialTerm):
    name = "phi_title_letters"

    def phi(self, view: ObsView) -> float:
        return title_letter_fraction(view)


class PhiTitleTokens(PotentialTerm):
    name = "phi_title_tokens"

    def phi(self, view: ObsView) -> float:
        return title_token_fraction(view)


class TitleProgress(_Term):
    """Fraction of the title letters revealed by this very step (DEC-125).

    Immediate, not a potential: the step that completes the title is rewarded too (a potential
    term pays ``-Phi(s)`` there, since ``Phi(s') = 0`` on ``terminated``, which a myopic learner
    reads as a penalty for winning). Sums to 1 over a won episode.
    """

    name = "title_progress"

    def __call__(self, tr: Transition) -> float:
        return title_letter_fraction(tr.next) - title_letter_fraction(tr.prev)


class TitleHit(_Term):
    """1 on every step that reveals at least one required title token.

    With weight 1 on top of the base reward, a guess that uncovers title words costs 0 instead
    of -1; with weight 10 it is worth ten guesses. Not a potential: the bonus adds
    ``weight * (title steps)`` to the return, so the return no longer equals ``-N``.
    """

    name = "title_hit"

    def __call__(self, tr: Transition) -> float:
        return 1.0 if tr.next.title_content_counts()[0] > tr.prev.title_content_counts()[0] else 0.0


class HitBonus(_Term):
    name = "hit_bonus"

    def __call__(self, tr: Transition) -> float:
        if tr.info.get("outcome") != "hit":
            return 0.0
        return math.log1p(int(tr.info.get("count", 0)))


class MissPenalty(_Term):
    name = "miss_penalty"

    def __call__(self, tr: Transition) -> float:
        return -1.0 if tr.info.get("outcome") == "miss" else 0.0


class WinBonus(_Term):
    name = "win_bonus"

    def __call__(self, tr: Transition) -> float:
        return 1.0 if tr.terminated else 0.0


class FirstTitleHit(_Term):
    name = "first_title_hit"

    def __init__(self) -> None:
        self._done = False

    def reset(self, obs: ObsView, info: Mapping[str, Any]) -> None:
        self._done = False

    def __call__(self, tr: Transition) -> float:
        if self._done or tr.info.get("outcome") != "hit":
            return 0.0
        if tr.next.title_content_counts()[0] > tr.prev.title_content_counts()[0]:
            self._done = True
            return 1.0
        return 0.0


class InfoGain(_Term):
    """Reduction of the hidden mass fraction between consecutive observations."""

    name = "info_gain"

    def __call__(self, tr: Transition) -> float:
        return hidden_mass(tr.prev) - hidden_mass(tr.next)


class BudgetPressure(_Term):
    name = "budget_pressure"

    def __init__(self, t_max: int) -> None:
        self.t_max = max(int(t_max), 1)

    def __call__(self, tr: Transition) -> float:
        return -min(tr.next.step / self.t_max, 1.0)


class RepeatPenalty(_Term):
    name = "repeat_penalty"

    def __call__(self, tr: Transition) -> float:
        return -1.0 if tr.info.get("outcome") in ("noop_repeat", "invalid") else 0.0


class SparseWin(_Term):
    name = "sparse_win"
    replaces_base = True

    def __call__(self, tr: Transition) -> float:
        return 1.0 if tr.terminated else 0.0


class TerminalNormalizedN(_Term):
    """``-N / T_max`` at the end of the episode, with N the number of counted guesses."""

    name = "terminal_normalized_n"
    replaces_base = True

    def __init__(self, t_max: int) -> None:
        self.t_max = max(int(t_max), 1)
        self._n = 0

    def reset(self, obs: ObsView, info: Mapping[str, Any]) -> None:
        self._n = 0

    def __call__(self, tr: Transition) -> float:
        self._n += 1 if tr.info.get("counted", True) else 0
        return -self._n / self.t_max if (tr.terminated or tr.truncated) else 0.0


def _unsupported(**_: Any) -> Any:
    raise NotImplementedError(R3_MESSAGE)


TERM_FACTORIES: dict[str, Callable[..., RewardTerm]] = {
    "phi_text": lambda gamma, t_max: PhiText(gamma),
    "phi_title_letters": lambda gamma, t_max: PhiTitleLetters(gamma),
    "phi_title_tokens": lambda gamma, t_max: PhiTitleTokens(gamma),
    "phi_title_entropy": lambda gamma, t_max: _unsupported(),
    "title_progress": lambda gamma, t_max: TitleProgress(),
    "title_hit": lambda gamma, t_max: TitleHit(),
    "hit_bonus": lambda gamma, t_max: HitBonus(),
    "miss_penalty": lambda gamma, t_max: MissPenalty(),
    "win_bonus": lambda gamma, t_max: WinBonus(),
    "first_title_hit": lambda gamma, t_max: FirstTitleHit(),
    "info_gain": lambda gamma, t_max: InfoGain(),
    "budget_pressure": lambda gamma, t_max: BudgetPressure(t_max),
    "repeat_penalty": lambda gamma, t_max: RepeatPenalty(),
    "sparse_win": lambda gamma, t_max: SparseWin(),
    "terminal_normalized_n": lambda gamma, t_max: TerminalNormalizedN(t_max),
}

# (term, weight) lists of SDD 11 §5.4; the base reward is implicit unless a term replaces it.
REWARD_PRESETS: dict[str, list[tuple[str, float]]] = {
    "R0": [],
    "R1": [("phi_text", KAPPA)],
    "R2": [("phi_title_letters", KAPPA)],
    "R3": [("phi_title_entropy", KAPPA)],
    "R4": [("hit_bonus", ALPHA), ("miss_penalty", BETA), ("win_bonus", BONUS_WIN)],
    "R5": [("sparse_win", 1.0)],
    "R6": [("info_gain", 1.0)],
    "R7": [("first_title_hit", BONUS_TITLE), ("budget_pressure", LAMBDA)],
}


class RewardComposer(gym.Wrapper[Any, Any, Any, Any]):
    def __init__(
        self,
        env: gym.Env[Any, Any],
        terms: Sequence[tuple[str, float]] | None = None,
        preset: str | None = None,
        gamma: float = 1.0,
        scale: float = 1.0,
    ) -> None:
        super().__init__(env)
        if terms is not None and preset is not None:
            raise ValueError("pass either terms or preset, not both")
        if preset is not None:
            if preset not in REWARD_PRESETS:
                raise ValueError(f"unknown preset {preset!r}; available: {sorted(REWARD_PRESETS)}")
            specs = list(REWARD_PRESETS[preset])
        else:
            specs = [(str(n), float(w)) for n, w in (terms or [])]
        self.preset = preset
        self.gamma = float(gamma)
        self.scale = float(scale)
        t_max = int(env.unwrapped.max_steps)  # type: ignore[attr-defined]
        self.terms: list[tuple[RewardTerm, float]] = []
        for name, weight in specs:
            if name not in TERM_FACTORIES:
                raise ValueError(
                    f"unknown reward term {name!r}; available: {sorted(TERM_FACTORIES)}"
                )
            self.terms.append((TERM_FACTORIES[name](self.gamma, t_max), float(weight)))
        self.replaces_base = any(getattr(t, "replaces_base", False) for t, _ in self.terms)
        self._prev: ObsView | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._prev = ObsView.from_obs(obs, info)
        for term, _ in self.terms:
            term.reset(self._prev, info)
        return obs, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, base, terminated, truncated, info = self.env.step(action)
        assert self._prev is not None, "reset() must be called before step()"
        view = ObsView.from_obs(obs, info)
        tr = Transition(
            prev=self._prev,
            action=int(np.asarray(action).reshape(-1)[0]),
            next=view,
            info=info,
            base_reward=float(base),
            terminated=bool(terminated),
            truncated=bool(truncated),
        )
        components: dict[str, float] = {"base": 0.0 if self.replaces_base else float(base)}
        for term, weight in self.terms:
            components[term.name] = components.get(term.name, 0.0) + weight * float(term(tr))
        components = {k: v * self.scale for k, v in components.items()}
        info["reward_components"] = components
        self._prev = view
        return obs, float(sum(components.values())), terminated, truncated, info

    def action_masks(self) -> npt.NDArray[np.bool_]:
        inner = getattr(self.env, "action_masks", None) or self.env.unwrapped.action_masks  # type: ignore[attr-defined]
        masks: npt.NDArray[np.bool_] = inner()
        return masks
