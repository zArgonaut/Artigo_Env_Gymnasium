"""Candidate generation: from |V| actions to K described candidates (SDD 11 §3, DEC-077; AMD-006).

``CandidateBuilder`` turns one core observation and the core action mask into at most ``K``
candidate actions of V, each described by ``F`` features, plus ``G`` global features. It reads
only the observation, the mask, the knowledge store statistics and the ``context_c1`` tables, so
it passes the permutation test by construction. Two users share it:

- ``CandidateWrapper`` (training): the observation becomes ``cand_feats``/``global_feats``/
  ``cand_mask``, the action ``Discrete(K)``; ``action_masks()`` is the candidate mask;
- ``CandidatePolicyAgent`` adapters in ``agents`` (evaluation): the agent keeps acting on the
  core environment through the unchanged harness and builds the same candidates internally.

Generators and their default quotas for K = 64 (SDD 11 §3.2): ``freq`` 8, ``context`` 20,
``length`` 8, ``title`` 12, ``value`` 12, ``explore`` 4. Duplicates are merged and free slots are
filled by ``value``. The order of the candidates is shuffled with the builder's generator at every
step (REQ-WRP-002); empty slots are masked.

Candidate features (``FEATURES``): log training frequency; log document frequency; log expected
count E[c_w] (unigram prior, gated by body length compatibility); log1p S_body (``context_c1``);
S_title; fits a body gap; log1p number of body gaps of a compatible length; fits a title gap;
log title prior; is numeric; the A2c score over the candidates (z(E) + z(T) + z(S_body) +
z(S_title)); six generator indicators. Global features (``GLOBALS``): budget used, hidden body
fraction, hidden title fraction, hits and misses over T_max, steps since the last hit over T_max,
last outcome was a hit, title gaps with context; then the 16 values of the ``context_c1`` summary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium import spaces

from artigo_env.core.vocab import Vocabulary
from artigo_env.engine.rulesets.components import LENGTH_RULES
from artigo_env.services.context import SUMMARY_SIZE, ContextTracker, shared_tables
from artigo_env.services.knowledge import KnowledgeStore

HIDDEN = -2
GENERATORS = ("freq", "context", "length", "title", "value", "explore")
DEFAULT_QUOTAS: dict[str, int] = {
    "freq": 8,
    "context": 20,
    "length": 8,
    "title": 12,
    "value": 12,
    "explore": 4,
}
FEATURES = (
    "log_freq",
    "log_doc_freq",
    "log_expected",
    "log_s_body",
    "s_title",
    "fits_body",
    "log_n_body_gaps",
    "fits_title",
    "log_title_prior",
    "is_numeric",
    "a2c_score",
    *(f"gen_{g}" for g in GENERATORS),
)
GLOBALS = (
    "budget_used",
    "hidden_body",
    "hidden_title",
    "hits",
    "misses",
    "since_hit",
    "last_hit",
    "title_context",
    *(f"ctx_{i}" for i in range(SUMMARY_SIZE)),
)
N_FEATURES = len(FEATURES)
N_GLOBALS = len(GLOBALS)
_LENGTH_SHORTLIST = 2000
_SHORTLIST = 4096


def _gap_bits(lemma: npt.NDArray[Any], length: npt.NDArray[Any]) -> tuple[int, Any]:
    """Length bit mask of the hidden gaps and the histogram of their lengths (bits 0..63)."""
    sizes = np.asarray(length, dtype=np.int64)[(np.asarray(lemma) == HIDDEN) & (length > 0)]
    hist = np.bincount(np.minimum(sizes, 64) - 1, minlength=64) if len(sizes) else np.zeros(64)
    mask = 0
    for bit in np.flatnonzero(hist).tolist():
        mask |= 1 << int(bit)
    return mask, hist


def _z(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    sd = float(x.std())
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


@dataclass(frozen=True)
class Candidates:
    """One step of candidates: action ids (``-1`` in empty slots), features, mask."""

    actions: npt.NDArray[np.int64]
    feats: npt.NDArray[np.float32]
    globals_: npt.NDArray[np.float32]
    mask: npt.NDArray[np.bool_]


class CandidateBuilder:
    """Builds the candidates of each step from observations only (see the module docstring)."""

    def __init__(
        self,
        knowledge: KnowledgeStore,
        vocab: Vocabulary,
        lengths_visible: str,
        *,
        k: int = 64,
        quotas: Mapping[str, int] | None = None,
        t_max: int = 400,
        alpha: float = 0.5,
    ) -> None:
        knowledge.check(vocab=vocab)
        self.k = int(k)
        if quotas is None:  # default quotas are for K = 64; scale them down for smaller K
            scale = min(1.0, self.k / sum(DEFAULT_QUOTAS.values()))
            quotas = {g: int(q * scale) for g, q in DEFAULT_QUOTAS.items()}
        quotas = dict(quotas)
        unknown = set(quotas) - set(GENERATORS)
        if unknown:
            raise ValueError(f"unknown candidate generators {sorted(unknown)}; known {GENERATORS}")
        if sum(quotas.values()) > self.k:
            raise ValueError(f"generator quotas sum to {sum(quotas.values())} > k={self.k}")
        self.quotas = {g: int(quotas.get(g, 0)) for g in GENERATORS}
        self.t_max = int(t_max)
        self.size = vocab.size
        stats = knowledge.lemma_stats
        n_docs = max(int(knowledge.n_docs), 1)
        self.freq = stats["freq"].astype(np.float64)
        self.doc_freq = stats["doc_freq"].astype(np.float64)
        self.expected = stats["mean_count_present"].astype(np.float64) * self.doc_freq / n_docs
        title = knowledge.title_stats["title_doc_freq"].astype(np.float64)
        self.title_prior = (title + alpha) / (n_docs + alpha * self.size)
        self.numeric = np.asarray(vocab.is_numeric, dtype=np.bool_)
        self.length_mask = np.ascontiguousarray(vocab.length_mask, dtype=np.uint64)
        self.freq_order = np.argsort(-self.freq, kind="stable")
        self.value_order = np.argsort(-self.expected, kind="stable")
        self.title_order = np.argsort(-self.title_prior, kind="stable")
        self.explore_cdf = np.cumsum(self.freq + 1.0)
        self._taken = np.zeros(self.size, dtype=np.bool_)
        self.log_freq = np.log1p(self.freq)
        self.log_doc_freq = np.log1p(self.doc_freq)
        self.log_expected = np.log1p(self.expected * 1000.0)
        self.log_title_prior = np.log(self.title_prior)
        self.tables = shared_tables(knowledge.path, vocab)
        self.tracker = ContextTracker(self.tables, 1, 1)
        rules = LENGTH_RULES.get(lengths_visible)
        self.show_title = bool(rules.visible(True))
        self.show_body = bool(rules.visible(False))

    # -- episode ------------------------------------------------------------------------------

    def reset(self, obs: Mapping[str, npt.NDArray[Any]]) -> None:
        body, title = len(obs["body_lemma"]), len(obs["title_lemma"])
        if len(self.tracker.body.gap) != body or len(self.tracker.title.gap) != title:
            self.tracker = ContextTracker(self.tables, body, title)
        self.tracker.reset(obs)

    @staticmethod
    def _fits(shown: bool, masks: npt.NDArray[np.uint64], bits: int) -> npt.NDArray[np.bool_]:
        """Length compatibility of the given length masks with the gap bits."""
        if not shown:
            return np.ones(len(masks), dtype=np.bool_)
        fits: npt.NDArray[np.bool_] = (masks & np.uint64(bits)) != 0
        return fits

    @staticmethod
    def _best(ids: npt.NDArray[np.int64], score: npt.NDArray[np.float64], q: int) -> Any:
        """The ``q`` ids with the highest score (ties to the smaller id), best first."""
        if q <= 0 or not len(ids):
            return ids[:0]
        if len(ids) > q:
            part = np.argpartition(-score, q - 1)[:q]
            ids, score = ids[part], score[part]
        return ids[np.lexsort((ids, -score))]

    def _shortlist(self, order: npt.NDArray[np.int64], ok: Any, need: int) -> Any:
        """Eligible ids taken in ``order`` until at least ``need`` (or ``order`` ends)."""
        m = _SHORTLIST
        while True:
            ids = order[:m]
            sel = ids[ok(ids)]
            if len(sel) >= need or m >= len(order):
                return sel
            m *= 4

    def build(
        self,
        obs: Mapping[str, npt.NDArray[Any]],
        mask: npt.NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> Candidates:
        """Candidates of the current step (call ``reset`` at the start of each episode).

        Only two passes over V per step (the context sums and their nonzero ids); every
        generator works on short lists taken from orders precomputed at construction.
        """
        self.tracker.update(obs)
        allowed = np.asarray(mask, dtype=np.bool_)
        body_bits, body_hist = _gap_bits(obs["body_lemma"], obs["body_length"])
        title_bits, _ = _gap_bits(obs["title_lemma"], obs["title_length"])
        s_body = self.tracker.body_scores
        s_title = self.tracker.title_scores
        taken = self._taken
        chosen: list[int] = []
        source: dict[int, int] = {}

        def fits_body(ids: Any) -> Any:
            return self._fits(self.show_body, self.length_mask[ids], body_bits)

        def fits_title(ids: Any) -> Any:
            return (
                self._fits(self.show_title, self.length_mask[ids], title_bits) & ~self.numeric[ids]
            )

        def free(ids: Any) -> Any:
            return allowed[ids] & ~taken[ids]

        def take(name: str, ids: Any) -> None:
            g = GENERATORS.index(name)
            for a in ids.tolist():
                if a in source:
                    source[a] |= 1 << g
                    continue
                if len(chosen) >= self.k:
                    return
                chosen.append(a)
                source[a] = 1 << g
                taken[a] = True

        def quota(name: str) -> int:
            return min(self.quotas[name], self.k - len(chosen))

        try:
            q = quota("freq")
            if q > 0:
                take("freq", self._shortlist(self.freq_order, free, q)[:q])
            q = quota("context")
            if q > 0:
                both = s_body + s_title
                ids = np.flatnonzero(both)
                ids = ids[free(ids)]
                take("context", self._best(ids, both[ids], q))
            q = quota("length")
            if q > 0 and self.show_body:
                short = self._shortlist(
                    self.freq_order, lambda i: free(i) & fits_body(i), _LENGTH_SHORTLIST
                )[:_LENGTH_SHORTLIST]
                if len(short):
                    take("length", self._best(short, self._n_gaps(short, body_hist), q))
            q = quota("title")
            if q > 0:

                def ok(i: Any) -> Any:
                    return free(i) & fits_title(i)

                ids = self._shortlist(self.title_order, ok, q)
                ctx = np.flatnonzero(s_title)
                ids = np.union1d(ids, ctx[ok(ctx)])
                take("title", self._best(ids, self.title_prior[ids] + s_title[ids], q))
            q = quota("value")
            if q > 0:
                ids = self._shortlist(self.value_order, lambda i: free(i) & fits_body(i), q)
                take("value", ids[:q])
            q = quota("explore")
            if q > 0:
                draws = np.searchsorted(self.explore_cdf, rng.random(8 * q) * self.explore_cdf[-1])
                draws = np.minimum(draws, self.size - 1)
                draws = draws[free(draws)]
                _, first = np.unique(draws, return_index=True)
                take("explore", draws[np.sort(first)][:q])
            if len(chosen) < self.k:  # fill free slots by value, ignoring lengths
                need = self.k - len(chosen)
                take("value", self._shortlist(self.value_order, free, need)[:need])
        finally:
            for a in chosen:
                taken[a] = False
        actions = np.asarray(chosen, dtype=np.int64)
        n = len(actions)
        feats = np.zeros((self.k, N_FEATURES), dtype=np.float32)
        if n:
            feats[:n] = self._features(
                actions,
                source,
                fits_body(actions),
                fits_title(actions),
                s_body,
                s_title,
                body_hist,
            )
        perm = rng.permutation(self.k)
        slots = np.full(self.k, -1, dtype=np.int64)
        slots[:n] = actions
        valid = slots >= 0
        return Candidates(
            actions=slots[perm],
            feats=feats[perm],
            globals_=self._globals(obs),
            mask=valid[perm],
        )

    def _n_gaps(self, ids: npt.NDArray[np.int64], hist: npt.NDArray[Any]) -> Any:
        bits = np.flatnonzero(hist)
        if not len(bits):
            return np.zeros(len(ids))
        m = self.length_mask[ids][:, None] >> bits.astype(np.uint64)[None, :]
        return ((m & np.uint64(1)).astype(np.float64) * hist[bits][None, :]).sum(axis=1)

    def _features(
        self,
        a: npt.NDArray[np.int64],
        source: Mapping[int, int],
        fits_body: Any,
        fits_title: Any,
        s_body: Any,
        s_title: Any,
        body_hist: Any,
    ) -> npt.NDArray[np.float32]:
        out = np.zeros((len(a), N_FEATURES), dtype=np.float64)
        e = self.expected[a] * fits_body
        t = self.title_prior[a] * fits_title
        out[:, 0] = self.log_freq[a]
        out[:, 1] = self.log_doc_freq[a]
        out[:, 2] = np.log1p(e * 1000.0)
        out[:, 3] = np.log1p(s_body[a])
        out[:, 4] = s_title[a]
        out[:, 5] = fits_body
        out[:, 6] = np.log1p(self._n_gaps(a, body_hist)) if self.show_body else 0.0
        out[:, 7] = fits_title
        out[:, 8] = self.log_title_prior[a] / 20.0
        out[:, 9] = self.numeric[a]
        out[:, 10] = _z(e) + _z(t) + _z(s_body[a]) + _z(s_title[a])
        gens = np.array([source[int(x)] for x in a], dtype=np.int64)
        for g in range(len(GENERATORS)):
            out[:, 11 + g] = (gens >> g) & 1
        return out.astype(np.float32)

    def _globals(self, obs: Mapping[str, npt.NDArray[Any]]) -> npt.NDArray[np.float32]:
        out = np.zeros(N_GLOBALS, dtype=np.float32)
        n_body, n_title = (max(int(x), 1) for x in np.asarray(obs["n_tokens"]).tolist())
        step = int(np.asarray(obs["step"]).reshape(-1)[0])
        hist = np.asarray(obs["history"])[:step]
        hits = int(np.count_nonzero(hist[:, 2] == 0)) if step else 0
        misses = step - hits
        last_hit = np.flatnonzero(hist[:, 2] == 0) if step else np.zeros(0, dtype=np.int64)
        since = step - 1 - int(last_hit[-1]) if len(last_hit) else step
        out[0] = step / self.t_max
        out[1] = self.tracker.body.n_gaps / n_body
        out[2] = self.tracker.title.n_gaps / n_title
        out[3] = hits / self.t_max
        out[4] = misses / self.t_max
        out[5] = since / self.t_max
        out[6] = float(step > 0 and hist[-1, 2] == 0)
        out[7] = self.tracker.title.n_context / max(self.tracker.title.n_gaps, 1)
        out[8:] = self.tracker.summary()
        return out


def builder_for(
    env: gym.Env[Any, Any], knowledge: KnowledgeStore, **kwargs: Any
) -> CandidateBuilder:
    """A builder configured from the core environment under ``env``."""
    core: Any = env.unwrapped
    return CandidateBuilder(
        knowledge,
        core.vocabulary,
        core.ruleset.lengths_visible,
        t_max=int(core.max_steps),
        **kwargs,
    )


class CandidateWrapper(
    gym.Wrapper[dict[str, Any], int, dict[str, Any], int], gym.utils.RecordConstructorArgs
):
    """Action ``Discrete(K)`` over the candidates of each step (SDD 11 §3.3).

    ``knowledge`` may be an opened store or its directory; the directory is recorded in
    ``env.spec`` so ``gym.make(env.spec)`` rebuilds the stack (REQ-WRP-005).
    """

    def __init__(
        self,
        env: gym.Env[Any, Any],
        knowledge: KnowledgeStore | str | Path,
        *,
        k: int = 64,
        quotas: Mapping[str, int] | None = None,
    ) -> None:
        if not isinstance(knowledge, KnowledgeStore):
            knowledge = KnowledgeStore.open(Path(knowledge))
        gym.utils.RecordConstructorArgs.__init__(
            self,
            knowledge=str(knowledge.path),
            k=int(k),
            quotas=None if quotas is None else dict(quotas),
        )
        gym.Wrapper.__init__(self, env)
        self.builder = builder_for(env, knowledge, k=k, quotas=quotas)
        self.k = int(k)
        self.action_space = spaces.Discrete(self.k)  # type: ignore[assignment]
        self.observation_space = spaces.Dict(
            {
                "cand_feats": spaces.Box(-np.inf, np.inf, (self.k, N_FEATURES), np.float32),
                "global_feats": spaces.Box(-np.inf, np.inf, (N_GLOBALS,), np.float32),
                "cand_mask": spaces.MultiBinary(self.k),
            }
        )
        self._current: Candidates | None = None
        self._rng: np.random.Generator | None = None

    def _wrap(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        core: Any = self.env.unwrapped
        assert self._rng is not None
        self._current = self.builder.build(obs, core.action_masks(), self._rng)
        return {
            "cand_feats": self._current.feats,
            "global_feats": self._current.globals_,
            "cand_mask": self._current.mask.astype(np.int8),
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None or self._rng is None:
            # Own generator (candidate order and the explore generator), derived from the seed.
            base = seed if seed is not None else int(self.env.np_random.integers(2**31))
            self._rng = np.random.default_rng([int(base), 0xCA4D])
        self.builder.reset(obs)
        return self._wrap(obs), info

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._current is None:
            raise RuntimeError("call reset() before step()")
        index = int(action)
        if not (0 <= index < self.k) or not self._current.mask[index]:
            raise ValueError(f"candidate {index} is not available (see action_masks())")
        chosen = int(self._current.actions[index])
        obs, reward, terminated, truncated, info = self.env.step(chosen)
        info = dict(info)
        info["candidate_action"] = chosen
        return self._wrap(obs), float(reward), terminated, truncated, info

    def action_masks(self) -> npt.NDArray[np.bool_]:
        if self._current is None:
            return np.ones(self.k, dtype=np.bool_)
        return self._current.mask.copy()

    def candidate_actions(self) -> npt.NDArray[np.int64]:
        """Action ids of V in candidate order (``-1`` for empty slots)."""
        if self._current is None:
            return np.full(self.k, -1, dtype=np.int64)
        return self._current.actions.copy()


class SummaryView(gym.ObservationWrapper[dict[str, Any], int, dict[str, Any]]):
    """Fixed vector of the global candidate features, without the text (SDD 11 §4).

    Wraps a ``CandidateWrapper``: the observation keeps ``cand_feats`` and ``cand_mask`` and
    replaces nothing else; ``summary`` is ``global_feats`` concatenated with the per-feature mean
    and maximum over the valid candidates (``N_GLOBALS + 2 * N_FEATURES`` values).
    """

    def __init__(self, env: gym.Env[Any, Any]) -> None:
        super().__init__(env)
        size = N_GLOBALS + 2 * N_FEATURES
        self.observation_space = spaces.Dict(
            {"summary": spaces.Box(-np.inf, np.inf, (size,), np.float32)}
        )

    def observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        feats = np.asarray(observation["cand_feats"], dtype=np.float32)
        valid = np.asarray(observation["cand_mask"], dtype=np.bool_)
        rows = feats[valid] if valid.any() else np.zeros((1, N_FEATURES), np.float32)
        summary = np.concatenate([observation["global_feats"], rows.mean(0), rows.max(0)])
        return {"summary": summary.astype(np.float32)}

    def action_masks(self) -> npt.NDArray[np.bool_]:
        return self.env.action_masks()  # type: ignore[attr-defined,no-any-return]


def candidate_space_sizes(k: int) -> Sequence[int]:
    """``(K, F, G)`` of the candidate observation."""
    return (k, N_FEATURES, N_GLOBALS)
