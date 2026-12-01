"""Linear agents over the candidate interface: shared features, scaler and base class (AMD-006).

Every learner scores a candidate ``c`` of a step with a linear function of the vector

    x = [f, f * budget_used, f * hidden_body, g, 1]        (D = 3 * F + G + 1 = 76)

where ``f`` are the candidate features, ``g`` the global features, ``budget_used = g[0]`` and
``hidden_body = g[1]``. The vector is standardized by a ``FeatureScaler`` (running Welford
statistics, updated only while training and frozen afterwards; the bias column is not scaled).

``CandidateAgent`` implements the agent protocol for evaluation on the core env: it builds the
same candidates as the training wrapper with a ``CandidateBuilder`` and plays the greedy
candidate. Training goes through ``choose(..., greedy=False)`` and ``learn`` (see
``runner.train``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from artigo_env.agents.base import Obs
from artigo_env.agents.card import AgentCard
from artigo_env.core.vocab import Vocabulary
from artigo_env.engine.rulesets.ruleset import Ruleset
from artigo_env.services.knowledge import KnowledgeStore
from artigo_env.wrappers.candidates import (
    FEATURES,
    N_FEATURES,
    N_GLOBALS,
    CandidateBuilder,
    Candidates,
)

F = N_FEATURES
G = N_GLOBALS
DIM = 3 * F + G + 1
GROUPS: dict[str, slice] = {
    "cand": slice(0, F),
    "cand_budget": slice(F, 2 * F),
    "cand_hidden": slice(2 * F, 3 * F),
    "global": slice(3 * F, 3 * F + G),
    "bias": slice(3 * F + G, DIM),
}

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]


def raw_features(cand_feats: npt.NDArray[Any], global_feats: npt.NDArray[Any]) -> Array:
    """Unscaled ``[K, D]`` matrix of the candidate vectors."""
    f = np.asarray(cand_feats, dtype=np.float64)
    g = np.asarray(global_feats, dtype=np.float64)
    k = len(f)
    out = np.empty((k, DIM), dtype=np.float64)
    out[:, :F] = f
    out[:, F : 2 * F] = f * g[0]
    out[:, 2 * F : 3 * F] = f * g[1]
    out[:, 3 * F : 3 * F + G] = g
    out[:, -1] = 1.0
    return out


def features(cands: Candidates) -> Array:
    """Unscaled ``[K, D]`` vectors of a ``Candidates`` bundle."""
    return raw_features(cands.feats, cands.globals_)


class FeatureScaler:
    """Running mean and variance (Welford, batch form); frozen unless ``update`` is called."""

    def __init__(self, dim: int = DIM) -> None:
        self.n = 0
        self.mean = np.zeros(dim)
        self.m2 = np.zeros(dim)

    def update(self, rows: Array) -> None:
        m = len(rows)
        if m == 0:
            return
        batch_mean = rows.mean(axis=0)
        batch_m2 = ((rows - batch_mean) ** 2).sum(axis=0)
        total = self.n + m
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * m / total
        self.m2 = self.m2 + batch_m2 + delta**2 * self.n * m / total
        self.n = total

    @property
    def std(self) -> Array:
        if self.n < 2:
            return np.ones_like(self.mean)
        std = np.sqrt(self.m2 / self.n)
        return np.where(std < 1e-6, 1.0, std)

    def transform(self, rows: Array) -> Array:
        out = (rows - self.mean) / self.std
        out[:, -1] = 1.0  # bias column
        return out

    def state(self) -> dict[str, Any]:
        return {"n": np.asarray(self.n), "mean": self.mean.copy(), "m2": self.m2.copy()}

    def load(self, state: Mapping[str, Any]) -> None:
        self.n = int(state["n"])
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self.m2 = np.asarray(state["m2"], dtype=np.float64).copy()


def masked_argmax(scores: Array, valid: Mask) -> int:
    """Index of the highest score among valid candidates (first on ties)."""
    return int(np.argmax(np.where(valid, scores, -np.inf)))


class CandidateAgent:
    """Base of the linear candidate agents (see the module docstring)."""

    def __init__(
        self,
        card: AgentCard,
        knowledge: KnowledgeStore,
        vocab: Vocabulary,
        ruleset: Ruleset,
    ) -> None:
        self.card = card
        self.seed = int(card.seed)
        spec = dict(card.candidates or {})
        self.k = int(spec.get("k", 64))
        self.quotas = spec.get("quotas")
        self.zipf = bool(spec.get("zipf", False))
        self.builder = CandidateBuilder(
            knowledge, vocab, ruleset.lengths_visible, k=self.k, quotas=self.quotas, zipf=self.zipf
        )
        hyper = dict(card.hyperparams)
        self.hyper = hyper
        self.lr = float(hyper.get("lr", 0.002))
        self.clip = float(hyper.get("clip", 10.0))
        self.eps_start = float(hyper.get("eps_start", 0.3))
        self.eps_end = float(hyper.get("eps_end", 0.02))
        self.eps_decay_steps = max(int(hyper.get("eps_decay_steps", 300_000)), 1)
        self.reward_scale = float(hyper.get("reward_scale", 0.01))
        self.gamma = float(hyper.get("gamma", 1.0))
        self.scaler = FeatureScaler()
        self.w = np.zeros(DIM)
        # init="a2c": start from the A2c ranking (weight on the a2c_score feature), so the greedy
        # policy of the untrained agent is a2k; learning refines it (DEC-123).
        if str(hyper.get("init", "zero")) == "a2c":
            self.w[FEATURES.index("a2c_score")] = float(hyper.get("init_weight", 1.0))
        elif str(hyper.get("init", "zero")) != "zero":
            raise ValueError(f"unknown init {hyper.get('init')!r}; use 'zero' or 'a2c'")
        # init_bias: start the bias at the mean (scaled) reward. With a zero bias and rewards that
        # are almost always negative, SGD charges the shortfall to the features of the chosen
        # candidates, i.e. to the very score that chose them, and inverts an a2c start (DEC-129).
        self.w[-1] = float(hyper.get("init_bias", 0.0))
        self.steps = 0
        self.episodes = 0
        self.rng = np.random.default_rng(self.seed)  # training policy randomness
        self.build_rng = np.random.default_rng(self.seed)  # candidate order (evaluation)

    # -- evaluation (agent protocol) ------------------------------------------------------------

    def reset(self, obs: Obs, info: Mapping[str, Any]) -> None:
        self.build_rng = np.random.default_rng([self.seed, 0xA6E])
        self.builder.reset(obs)

    def act(self, obs: Obs, info: Mapping[str, Any], action_mask: Mask | None) -> int:
        mask = np.ones(self.builder.size, dtype=np.bool_) if action_mask is None else action_mask
        cands = self.builder.build(obs, mask, self.build_rng)
        x = self.prepare(cands.feats, cands.globals_, training=False)
        i = self.choose(x, cands.mask, greedy=True)
        return int(cands.actions[i])

    def observe(self, transition: Any) -> None:
        """Learning happens in the runner through ``learn``."""

    # -- training -------------------------------------------------------------------------------

    @property
    def epsilon(self) -> float:
        frac = min(self.steps / self.eps_decay_steps, 1.0)
        return self.eps_start + (self.eps_end - self.eps_start) * frac

    def prepare(
        self, cand_feats: Any, global_feats: Any, *, valid: Mask | None = None, training: bool
    ) -> Array:
        """Scaled ``[K, D]`` vectors; with ``training`` the scaler first sees the valid rows."""
        raw = raw_features(cand_feats, global_feats)
        if training:
            self.scaler.update(raw if valid is None else raw[valid])
        return self.scaler.transform(raw)

    def scores(self, x: Array) -> Array:
        return x @ self.w

    def choose(self, x: Array, valid: Mask, greedy: bool) -> int:
        """Index of the candidate to play (always valid); ε-greedy unless ``greedy``."""
        if not valid.any():
            raise ValueError("no valid candidate")
        if greedy:
            return masked_argmax(self.scores(x), valid)
        eps = self.epsilon
        self.steps += 1
        if self.rng.random() < eps:
            return int(self.rng.choice(np.flatnonzero(valid)))
        return masked_argmax(self.scores(x), valid)

    def begin_episode(self) -> None:
        """Hook called before the first step of a training episode."""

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
        """Hook called after every training step (``x_next`` is ``None`` when terminated)."""

    def end_episode(self) -> None:
        """Hook called after the last step of a training episode."""
        self.episodes += 1

    # -- helpers --------------------------------------------------------------------------------

    def sgd_step(self, xa: Array, target: float) -> None:
        """``w += lr * clip(target - w.x) * x`` (semi-gradient on the squared error)."""
        delta = float(np.clip(target - float(self.w @ xa), -self.clip, self.clip))
        self.w += self.lr * delta * xa

    def weight_norms(self) -> dict[str, float]:
        return {name: float(np.linalg.norm(self.w[sl])) for name, sl in GROUPS.items()}

    # -- persistence ----------------------------------------------------------------------------

    def extra_state(self) -> dict[str, Any]:
        return {}

    def load_extra_state(self, state: Mapping[str, Any]) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        """Learnable state (arrays and counters) for checkpoints and ``save``."""
        return {
            "w": self.w.copy(),
            "steps": int(self.steps),
            "episodes": int(self.episodes),
            **{f"scaler_{k}": v for k, v in self.scaler.state().items()},
            **{f"extra_{k}": v for k, v in self.extra_state().items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        w = np.asarray(state["w"], dtype=np.float64)
        if w.shape != (DIM,):
            raise ValueError(f"weights of shape {w.shape}, expected ({DIM},)")
        self.w = w.copy()
        self.steps = int(state["steps"])
        self.episodes = int(state["episodes"])
        self.scaler.load({k[7:]: v for k, v in state.items() if k.startswith("scaler_")})
        self.load_extra_state({k[6:]: v for k, v in state.items() if k.startswith("extra_")})

    def save(self, path: Path) -> None:
        """Write weights, scaler and card to one ``.npz`` file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            np.savez(handle, card=np.asarray(self.card.to_json()), **self.state_dict())

    def load_state(self, path: Path) -> None:
        with np.load(Path(path), allow_pickle=False) as data:
            self.load_state_dict({k: data[k] for k in data.files if k != "card"})

    @classmethod
    def load(
        cls, path: Path, knowledge: KnowledgeStore, vocab: Vocabulary, ruleset: Ruleset
    ) -> CandidateAgent:
        with np.load(Path(path), allow_pickle=False) as data:
            card = AgentCard.from_dict(json.loads(str(data["card"])))
        agent = cls(card, knowledge, vocab, ruleset)
        agent.load_state(path)
        return agent


class A2Candidates(CandidateAgent):
    """A2c restricted to the K candidates (experiment E3, the loss of the candidate interface).

    Plays the valid candidate with the highest ``a2c_score`` feature (z(E) + z(T) + z(S_body) +
    z(S_title) over the candidates); it does not learn. Ties go to the first slot.
    """

    def act(self, obs: Obs, info: Mapping[str, Any], action_mask: Mask | None) -> int:
        mask = np.ones(self.builder.size, dtype=np.bool_) if action_mask is None else action_mask
        cands = self.builder.build(obs, mask, self.build_rng)
        score = cands.feats[:, FEATURES.index("a2c_score")].astype(np.float64)
        return int(cands.actions[masked_argmax(score, cands.mask)])
