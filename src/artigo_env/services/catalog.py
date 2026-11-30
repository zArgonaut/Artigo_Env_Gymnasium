"""Curve services: category 1 (screen) and category 2 (screen + knowledge store), SDD 10 §3.

A service receives only an ``ObsView`` and a ``ServiceContext`` (REQ-SVC-001) and returns a
fixed-size ``float32`` vector inside its declared ``Box`` (REQ-SVC-004). Category 2 services refuse
to run when the knowledge store is absent or was built for another vocabulary (REQ-SVC-005).
Services are registered by name in ``SERVICES``; ``make_service`` builds a fresh instance (services
may keep per-episode state, reset in ``reset``).

Normalization notes: the title content count is divided by the title capacity (32); header-delimited
sections are capped at 32 (later ones merge into the last); the Heaps/Zipf parameters fall back to
neutral defaults when the store has no ``spectrum.json`` (``context_build`` writes it).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol

import gymnasium as gym
import numpy as np
import numpy.typing as npt

from artigo_env.core.obsview import FLAG_HEADER, FLAG_VISIBLE, ObsView, ServiceContext
from artigo_env.services.context import ContextTables, ContextTracker
from artigo_env.services.knowledge import KnowledgeMismatchError

F32 = npt.NDArray[np.float32]
TITLE_CAPACITY = 32
ZIPF_SIZE = 256
LENGTH_BINS = 31
N_SECTIONS = 32
HIT_WINDOW = 10
SPECTRUM_FILE = "spectrum.json"
DEFAULT_SPECTRUM = {"a": 1.0, "b": 2.7, "K": 4.0, "beta": 0.7}
_PRIOR_STRENGTH = 20.0  # revealed lemmas at which the episode fit weighs as much as the prior
_B_GRID = (0.0, 1.0, 2.7, 6.0, 12.0, 25.0)
OUTCOME_HIT = 0
OUTCOME_MISS = 1


class CurveService(Protocol):
    name: str
    version: str
    category: Literal[1, 2]

    def output_space(self, ctx: ServiceContext) -> gym.spaces.Box: ...

    def reset(self, obs: ObsView, ctx: ServiceContext) -> None: ...

    def compute(self, obs: ObsView, ctx: ServiceContext) -> F32: ...


def _box(low: float, high: float, size: int) -> gym.spaces.Box:
    return gym.spaces.Box(low, high, (size,), np.float32)


def _out(values: Any, size: int) -> F32:
    out = np.zeros(size, dtype=np.float32)
    out[: len(values)] = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0)
    return out


class _Service:
    name: ClassVar[str]
    version: ClassVar[str] = "1"
    category: ClassVar[Literal[1, 2]] = 1
    size: ClassVar[int]
    low: ClassVar[float] = 0.0
    high: ClassVar[float] = 1.0

    def output_space(self, ctx: ServiceContext) -> gym.spaces.Box:
        return _box(self.low, self.high, self.size)

    def reset(self, obs: ObsView, ctx: ServiceContext) -> None:
        return None

    def _finish(self, values: Any) -> F32:
        out = _out(values, self.size)
        return np.clip(out, self.low, self.high).astype(np.float32)


# -- shared helpers ----------------------------------------------------------------------------


def _revealed_lemmas(obs: ObsView) -> npt.NDArray[np.int64]:
    """Lemma codes of the revealed body content tokens that belong to V."""
    code = obs.body_lemma[: obs.n_body].astype(np.int64)
    ok = obs.body_revealed_content()[: obs.n_body] & (code >= 0)
    return code[ok]


def _revealed_counts(obs: ObsView) -> npt.NDArray[np.int64]:
    """Counts of the distinct revealed lemmas, in decreasing order."""
    lemmas = _revealed_lemmas(obs)
    if not len(lemmas):
        return np.zeros(0, dtype=np.int64)
    counts = np.unique(lemmas, return_counts=True)[1]
    return np.sort(counts)[::-1].astype(np.int64)


# -- category 1 --------------------------------------------------------------------------------


class ObservedZipf(_Service):
    name = "observed_zipf"
    size = ZIPF_SIZE

    def compute(self, obs: ObsView, ctx: ServiceContext) -> F32:
        counts = _revealed_counts(obs)[:ZIPF_SIZE]
        return self._finish(counts / max(obs.n_body, 1))


class HiddenLengthHist(_Service):
    name = "hidden_length_hist"
    size = LENGTH_BINS

    def compute(self, obs: ObsView, ctx: ServiceContext) -> F32:
        if ctx.lengths_visible != "all":
            return np.zeros(self.size, dtype=np.float32)
        n = obs.n_body
        gap = (obs.body_flags[:n] & FLAG_VISIBLE) == 0
        lengths = obs.body_length[:n][gap].astype(np.int64)
        lengths = lengths[lengths > 0]
        n_gaps = int(np.count_nonzero(gap))
        if n_gaps == 0:
            return np.zeros(self.size, dtype=np.float32)
        bins = np.bincount(np.minimum(lengths, LENGTH_BINS) - 1, minlength=LENGTH_BINS)
        return self._finish(bins / n_gaps)


class TitleProgress(_Service):
    name = "title_progress"
    size = 4

    def compute(self, obs: ObsView, ctx: ServiceContext) -> F32:
        revealed, total = obs.title_content_counts()
        info = obs.title_progress
        tokens = info.get("tokens")
        letters = info.get("letters")
        token_frac = float(tokens) if tokens is not None else (revealed / total if total else 1.0)
        return self._finish(
            [
                token_frac,
                0.0 if letters is None else float(letters),
                total / TITLE_CAPACITY,
                (total - revealed) / TITLE_CAPACITY,
            ]
        )


class SectionDensity(_Service):
    name = "section_density"
    size = N_SECTIONS

    def compute(self, obs: ObsView, ctx: ServiceContext) -> F32:
        n = obs.n_body
        if n == 0:
            return np.zeros(self.size, dtype=np.float32)
        flags = obs.body_flags[:n]
        header = (flags & FLAG_HEADER) != 0
        start = header & ~np.concatenate([[False], header[:-1]])
        section = np.minimum(np.cumsum(start), N_SECTIONS - 1)
        body = ~header
        total = np.bincount(section[body], minlength=N_SECTIONS)
        seen = np.bincount(section[body & ((flags & FLAG_VISIBLE) != 0)], minlength=N_SECTIONS)
        return self._finish(np.where(total > 0, seen / np.maximum(total, 1), 0.0))


class StopwordRuns(_Service):
    name = "stopword_runs"
    size = 3

    def compute(self, obs: ObsView, ctx: ServiceContext) -> F32:
        n = obs.n_body
        stop = (obs.body_flags[:n] & 8) != 0  # FLAG_STOPWORD
        if not stop.any():
            return np.zeros(self.size, dtype=np.float32)
        edges = np.diff(np.concatenate([[0], stop.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        lengths = ends - starts
        best = int(np.argmax(lengths))
        long_runs = int(np.count_nonzero(lengths >= 5))
        return self._finish(
            [lengths[best] / n, starts[best] / n, long_runs / (n / 5.0 + 1.0)],
        )


class HitStats(_Service):
    name = "hit_stats"
    size = 5

    def compute(self, obs: ObsView, ctx: ServiceContext) -> F32:
        t_max = max(ctx.t_max, 1)
        rows = obs.history[: obs.step]
        outcome = rows[:, 2] if len(rows) else np.zeros(0, dtype=np.int32)
        hit = outcome == OUTCOME_HIT
        miss = outcome == OUTCOME_MISS
        recent = hit[-HIT_WINDOW:]
        hits = np.flatnonzero(hit)
        since = obs.step - 1 - int(hits[-1]) if len(hits) else obs.step
        return self._finish(
            [
                hit.sum() / t_max,
                miss.sum() / t_max,
                recent.mean() if len(recent) else 0.0,
                since / t_max,
                obs.step / t_max,
            ]
        )


# -- category 2 --------------------------------------------------------------------------------

_SPECTRUM_CACHE: dict[str, dict[str, float]] = {}
_TABLES_CACHE: dict[tuple[str, str], ContextTables] = {}


def _require_knowledge(ctx: ServiceContext) -> None:
    """REQ-SVC-005: category 2 needs a store built for the active vocabulary."""
    if ctx.knowledge is None:
        raise KnowledgeMismatchError("this service needs a knowledge store but none was given")
    if ctx.knowledge.vocab_id != ctx.vocab.vocab_id:
        raise KnowledgeMismatchError(
            f"knowledge store {ctx.knowledge.knowledge_id} was built for vocabulary "
            f"{ctx.knowledge.vocab_id!r}, not the active {ctx.vocab.vocab_id!r}"
        )


def _knowledge_dir(ctx: ServiceContext) -> Path | None:
    if ctx.knowledge_dir is not None:
        return Path(ctx.knowledge_dir)
    path = getattr(ctx.knowledge, "path", None)
    return Path(path) if path is not None else None


def _spectrum(ctx: ServiceContext) -> dict[str, float]:
    """Global Zipf-Mandelbrot (a, b) and Heaps (K, beta) of the store (defaults when absent)."""
    directory = _knowledge_dir(ctx)
    key = str(directory)
    if key not in _SPECTRUM_CACHE:
        values = dict(DEFAULT_SPECTRUM)
        if directory is not None and (directory / SPECTRUM_FILE).is_file():
            data = json.loads((directory / SPECTRUM_FILE).read_text(encoding="utf-8"))
            zipf, heaps = data.get("zipf_mandelbrot", {}), data.get("heaps", {})
            values.update(
                a=float(zipf.get("a", values["a"])),
                b=float(zipf.get("b", values["b"])),
                K=float(heaps.get("K", values["K"])),
                beta=float(heaps.get("beta", values["beta"])),
            )
        _SPECTRUM_CACHE[key] = values
    return _SPECTRUM_CACHE[key]


def _episode_fit(counts: npt.NDArray[np.int64], a0: float, b0: float) -> tuple[float, float]:
    """Zipf-Mandelbrot (a, b) of the revealed counts shrunk toward the global values."""
    n = len(counts)
    if n < 3:
        return a0, b0
    y = np.log(counts.astype(np.float64))
    rank = np.arange(1, n + 1, dtype=np.float64)
    best: tuple[float, float, float] | None = None
    for b in _B_GRID:
        x = np.log(rank + b)
        slope, intercept = np.polyfit(x, y, 1)
        err = float(np.mean((y - (slope * x + intercept)) ** 2))
        if best is None or err < best[0]:
            best = (err, float(-slope), b)
    assert best is not None
    weight = n / (n + _PRIOR_STRENGTH)
    a_hat = float(np.clip(best[1], 0.1, 5.0))
    return (1 - weight) * a0 + weight * a_hat, (1 - weight) * b0 + weight * best[2]


class ReferenceSpectrum(_Service):
    name = "reference_spectrum"
    category = 2
    size = 8
    low = -1e6
    high = 1e6

    def output_space(self, ctx: ServiceContext) -> gym.spaces.Box:
        _require_knowledge(ctx)
        return super().output_space(ctx)

    def reset(self, obs: ObsView, ctx: ServiceContext) -> None:
        _require_knowledge(ctx)

    def compute(self, obs: ObsView, ctx: ServiceContext) -> F32:
        _require_knowledge(ctx)
        s = _spectrum(ctx)
        counts = _revealed_counts(obs)
        a2, b2 = _episode_fit(counts, s["a"], s["b"])
        return self._finish(
            [s["a"], s["b"], s["K"], s["beta"], a2, b2, math.log1p(len(counts)),
             math.log1p(int(counts.sum()))]
        )  # fmt: skip


class HiddenVocabEstimate(_Service):
    name = "hidden_vocab_estimate"
    category = 2
    size = 2

    def output_space(self, ctx: ServiceContext) -> gym.spaces.Box:
        _require_knowledge(ctx)
        return super().output_space(ctx)

    def reset(self, obs: ObsView, ctx: ServiceContext) -> None:
        _require_knowledge(ctx)

    def compute(self, obs: ObsView, ctx: ServiceContext) -> F32:
        _require_knowledge(ctx)
        s = _spectrum(ctx)
        revealed, total = obs.body_content_counts()
        expected = s["K"] * max(total, 1) ** s["beta"]
        distinct = len(np.unique(_revealed_lemmas(obs)))
        hidden_types = max(expected - distinct, 0.0) / max(expected, 1.0)
        hidden_mass = (total - revealed) / total if total else 0.0
        return self._finish([hidden_types, hidden_mass])


class ContextC1(_Service):
    name = "context_c1"
    category = 2
    size = 16
    high = float("inf")

    def __init__(self) -> None:
        self._tracker: ContextTracker | None = None

    def output_space(self, ctx: ServiceContext) -> gym.spaces.Box:
        _require_knowledge(ctx)
        return super().output_space(ctx)

    @staticmethod
    def _dict(obs: ObsView) -> dict[str, Any]:
        return {
            "body_lemma": obs.body_lemma,
            "body_length": obs.body_length,
            "title_lemma": obs.title_lemma,
            "title_length": obs.title_length,
            "n_tokens": np.array([obs.n_body, obs.n_title], dtype=np.int32),
        }

    def reset(self, obs: ObsView, ctx: ServiceContext) -> None:
        _require_knowledge(ctx)
        directory = _knowledge_dir(ctx)
        if directory is None:
            raise KnowledgeMismatchError("context_c1 needs the knowledge directory")
        key = (str(directory.resolve()), ctx.vocab.vocab_id)
        if key not in _TABLES_CACHE:
            _TABLES_CACHE[key] = ContextTables(directory, ctx.vocab)
        self._tracker = ContextTracker(
            _TABLES_CACHE[key], body_tokens=len(obs.body_lemma), title_tokens=len(obs.title_lemma)
        )
        self._tracker.reset(self._dict(obs))

    def compute(self, obs: ObsView, ctx: ServiceContext) -> F32:
        _require_knowledge(ctx)
        if self._tracker is None:
            self.reset(obs, ctx)
        else:
            self._tracker.update(self._dict(obs))
        assert self._tracker is not None
        return self._finish(self._tracker.summary())


# -- registry ----------------------------------------------------------------------------------

SERVICES: dict[str, Callable[[], CurveService]] = {
    cls.name: cls  # type: ignore[misc]
    for cls in (
        ObservedZipf,
        HiddenLengthHist,
        TitleProgress,
        SectionDensity,
        StopwordRuns,
        HitStats,
        ReferenceSpectrum,
        HiddenVocabEstimate,
        ContextC1,
    )
}


def service_names() -> list[str]:
    return sorted(SERVICES)


def make_service(name: str) -> CurveService:
    try:
        factory = SERVICES[name]
    except KeyError:
        raise KeyError(
            f"unknown service {name!r}; available: {', '.join(service_names())}"
        ) from None
    return factory()
