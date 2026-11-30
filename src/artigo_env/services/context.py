"""``context_c1``: what the visible neighbours of a gap say about its word (SDD 10 §3.2).

``ContextTables`` loads the ``ngram_c1/`` tables of a knowledge store (written by
``context_build``). ``ContextTracker`` follows one episode from the observation alone:

- a *gap* is a position whose lemma code is ``-2`` (hidden);
- its *context* is the code of the token immediately to its left and to its right when that
  token is visible and inside V ∪ S (code ``>= 0``); padding, hidden and out-of-vocabulary
  neighbours give no context on that side;
- ``P(gap = w)`` is the left distribution ``count(l, w) / Σ`` and the right one, each restricted
  to the actions whose forms fit the gap length (when the length is shown) and renormalized; with
  both sides it is their half-and-half mixture; a gap with no usable side contributes nothing
  (the agents' unigram prior covers it);
- ``body_scores[w] = Σ_gaps P(gap = w)`` over body gaps (the expected number of body gaps filled
  by ``w`` under the model), ``title_scores`` the same over title gaps.

The tracker keeps one key ``(left, right, length)`` per gap and updates the sums incrementally:
after each step it diffs the new observation against the previous one, removes the gaps that were
revealed and re-keys the hidden neighbours of every newly visible position. Distributions are
cached per key across episodes. Nothing here reads hidden text: everything comes from the
observation (category 2 service: observation + knowledge store).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from artigo_env.core.errors import ArtigoEnvError
from artigo_env.core.vocab import Vocabulary

HIDDEN = -2
NO_CTX = -1
CONTEXT_DIR = "ngram_c1"
SUMMARY_SIZE = 16
_CACHE_LIMIT = 50_000  # entries (a few KB each): bounds memory per process
_EMPTY_I = np.zeros(0, dtype=np.int64)
_EMPTY_P = np.zeros(0, dtype=np.float64)

Dist = tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]


class ContextTables:
    """The two CSR tables of ``ngram_c1/`` plus the length masks of V (read-only, shared)."""

    def __init__(self, knowledge_dir: Path, vocab: Vocabulary) -> None:
        directory = Path(knowledge_dir) / CONTEXT_DIR
        params_path = directory / "params.json"
        if not params_path.is_file():
            raise ArtigoEnvError(
                f"knowledge store {knowledge_dir} has no {CONTEXT_DIR}/ tables; build them with "
                "'artigo-env knowledge context'"
            )
        self.params: dict[str, Any] = json.loads(params_path.read_text(encoding="utf-8"))
        self.size = int(self.params["n_cols"])
        self.n_ctx = int(self.params["n_rows"])
        if self.size != vocab.size:
            raise ArtigoEnvError(
                f"{CONTEXT_DIR} tables were built for |V|={self.size}, not {vocab.size}"
            )
        self.length_mask = np.ascontiguousarray(vocab.length_mask, dtype=np.uint64)
        self.tables: dict[str, tuple[Any, Any, Any]] = {}
        for side in ("left", "right"):
            self.tables[side] = (
                np.load(directory / f"{side}_indptr.npy"),
                np.load(directory / f"{side}_indices.npy").astype(np.int64),
                np.load(directory / f"{side}_counts.npy").astype(np.float64),
            )
        self._cache: dict[int, Dist] = {}

    def _side(self, side: str, ctx: int, length: int) -> Dist:
        if ctx < 0 or ctx >= self.n_ctx:
            return _EMPTY_I, _EMPTY_P
        indptr, indices, counts = self.tables[side]
        a, b = int(indptr[ctx]), int(indptr[ctx + 1])
        if a == b:
            return _EMPTY_I, _EMPTY_P
        idx, cnt = indices[a:b], counts[a:b]
        if length > 0:
            bit = np.uint64(1) << np.uint64(min(length, 64) - 1)
            ok = (self.length_mask[idx] & bit) != 0
            idx, cnt = idx[ok], cnt[ok]
        total = float(cnt.sum())
        if total <= 0:
            return _EMPTY_I, _EMPTY_P
        return idx, cnt / total

    def distribution(self, left: int, right: int, length: int) -> Dist:
        """``(action ids, probabilities)`` of a gap; empty when no side gives information."""
        key = ((left + 1) * (self.n_ctx + 1) + (right + 1)) * 256 + min(max(length, 0), 255)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        li, lp = self._side("left", left, length)
        ri, rp = self._side("right", right, length)
        if not len(li):
            dist = (ri, rp)
        elif not len(ri):
            dist = (li, lp)
        else:
            idx = np.concatenate([li, ri])
            p = np.concatenate([lp, rp]) * 0.5
            uniq, inverse = np.unique(idx, return_inverse=True)
            dist = (uniq, np.bincount(inverse, weights=p, minlength=len(uniq)))
        if len(self._cache) >= _CACHE_LIMIT:
            self._cache.clear()
        self._cache[key] = dist
        return dist


_SHARED: dict[str, ContextTables] = {}


def shared_tables(knowledge_dir: Path, vocab: Vocabulary) -> ContextTables:
    """``ngram_c1`` tables of a knowledge store, loaded once per process and shared."""
    key = str(Path(knowledge_dir).resolve())
    if key not in _SHARED:
        _SHARED[key] = ContextTables(Path(knowledge_dir), vocab)
    return _SHARED[key]


class _Section:
    """Gap keys and score sums of one section (body or title)."""

    def __init__(self, tables: ContextTables, n_max: int) -> None:
        self.tables = tables
        self.scores = np.zeros(tables.size, dtype=np.float64)
        self.left = np.full(n_max, NO_CTX, dtype=np.int64)
        self.right = np.full(n_max, NO_CTX, dtype=np.int64)
        self.length = np.zeros(n_max, dtype=np.int64)
        self.gap = np.zeros(n_max, dtype=np.bool_)
        self.n = 0
        self.n_gaps = 0
        self.n_context = 0

    def _add(self, i: int, sign: float) -> None:
        idx, p = self.tables.distribution(
            int(self.left[i]), int(self.right[i]), int(self.length[i])
        )
        if len(idx):
            self.scores[idx] += sign * p
            self.n_context += 1 if sign > 0 else -1

    def reset(self, lemma: npt.NDArray[Any], length: npt.NDArray[Any], n: int) -> None:
        self.scores[:] = 0.0
        self.n = n
        code = np.asarray(lemma[:n], dtype=np.int64)
        self.gap[:] = False
        self.gap[:n] = code == HIDDEN
        visible = np.where(code >= 0, code, NO_CTX)
        self.left[:] = NO_CTX
        self.right[:] = NO_CTX
        if n > 1:
            self.left[1:n] = visible[:-1]
            self.right[: n - 1] = visible[1:]
        self.length[:] = 0
        self.length[:n] = np.asarray(length[:n], dtype=np.int64)
        self.n_gaps = int(self.gap.sum())
        self.n_context = 0
        gaps = np.flatnonzero(self.gap[:n])
        if not len(gaps):
            return
        tables = self.tables
        keys = (
            (self.left[gaps] + 1) * (tables.n_ctx + 1) + (self.right[gaps] + 1)
        ) * 256 + np.minimum(self.length[gaps], 255)
        uniq, first, counts = np.unique(keys, return_index=True, return_counts=True)
        for j, c in zip(first.tolist(), counts.tolist(), strict=True):
            i = int(gaps[j])
            idx, p = tables.distribution(int(self.left[i]), int(self.right[i]), int(self.length[i]))
            if len(idx):
                self.scores[idx] += c * p
                self.n_context += int(c)

    def update(self, lemma: npt.NDArray[Any]) -> None:
        n = self.n
        code = np.asarray(lemma[:n], dtype=np.int64)
        revealed = np.flatnonzero(self.gap[:n] & (code != HIDDEN))
        if not len(revealed):
            return
        for i in revealed.tolist():  # these positions stop being gaps
            self._add(i, -1.0)
            self.gap[i] = False
        self.n_gaps -= len(revealed)
        touched: set[int] = set()
        for i in revealed.tolist():
            for j in (i - 1, i + 1):
                if 0 <= j < n and self.gap[j]:
                    touched.add(j)
        for j in sorted(touched):
            self._add(j, -1.0)
            self.left[j] = int(code[j - 1]) if j > 0 and code[j - 1] >= 0 else NO_CTX
            self.right[j] = int(code[j + 1]) if j + 1 < n and code[j + 1] >= 0 else NO_CTX
            self._add(j, +1.0)
        np.maximum(self.scores, 0.0, out=self.scores)  # rounding of the incremental sums


def _top6(scores: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The six largest values in decreasing order (zeros when fewer are positive)."""
    nz = scores[scores > 0]
    out = np.zeros(6, dtype=np.float64)
    if len(nz):
        top = np.sort(nz if len(nz) <= 6 else np.partition(nz, -6)[-6:])[::-1]
        out[: len(top)] = top
    return out


class ContextTracker:
    """Per-episode ``context_c1`` state computed from observations only."""

    def __init__(self, tables: ContextTables, body_tokens: int, title_tokens: int) -> None:
        self.tables = tables
        self.body = _Section(tables, body_tokens)
        self.title = _Section(tables, title_tokens)

    @property
    def body_scores(self) -> npt.NDArray[np.float64]:
        return self.body.scores

    @property
    def title_scores(self) -> npt.NDArray[np.float64]:
        return self.title.scores

    def reset(self, obs: Mapping[str, npt.NDArray[Any]]) -> None:
        n_body, n_title = (int(x) for x in np.asarray(obs["n_tokens"]).tolist())
        self.body.reset(obs["body_lemma"], obs["body_length"], n_body)
        self.title.reset(obs["title_lemma"], obs["title_length"], n_title)

    def update(self, obs: Mapping[str, npt.NDArray[Any]]) -> None:
        self.body.update(obs["body_lemma"])
        self.title.update(obs["title_lemma"])

    def summary(self) -> npt.NDArray[np.float32]:
        """Fixed-size summary: gap counts, context coverage and the top body/title scores."""
        out = np.zeros(SUMMARY_SIZE, dtype=np.float32)
        b, t = self.body, self.title
        out[0] = b.n_gaps / max(b.n, 1)
        out[1] = b.n_context / max(b.n_gaps, 1)
        out[2] = t.n_gaps / max(t.n, 1)
        out[3] = t.n_context / max(t.n_gaps, 1)
        top_b = _top6(b.scores)
        top_t = _top6(t.scores)
        out[4:10] = np.log1p(top_b)
        out[10:16] = top_t
        return out
