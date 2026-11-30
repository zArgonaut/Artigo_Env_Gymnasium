"""Construction of the ``ngram_c1`` context tables and the spectrum fit (SDD 10 §4.1; AMD-006).

``build_context`` adds two components to an existing knowledge store, without changing its
``knowledge_id``:

- ``ngram_c1/``: two sparse tables (CSR) of counts of a central action of V given the token
  immediately to its left (``left_*``) and to its right (``right_*``). A context token is any
  observation lemma code ``>= 0``: an action id ``< |V|`` or a stopword ``|V| + i``. Pairs are
  counted inside titles and inside bodies of the training partition (never across them); pairs
  with an out-of-vocabulary neighbour are skipped, exactly as the observation shows ``-1`` there.
  Counts below ``min_count`` are pruned, and each row keeps only its ``top_k`` most frequent
  centres. ``*_total.npy`` keeps the row total after the ``min_count`` pruning and before the
  ``top_k`` cut, so ``count / total`` is a calibrated conditional probability.
- ``spectrum.json``: Zipf–Mandelbrot fit ``f(r) = C / (r + b) ** a`` of the training action
  frequencies and Heaps fit ``V(n) = K * n ** beta`` of distinct actions against tokens per
  document.

The files are byte-deterministic for fixed inputs. The knowledge manifest gains a
``components`` entry with the parameters and SHA-256 of every new file.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from artigo_env.core.config import canonical_json
from artigo_env.core.errors import ArtigoEnvError
from artigo_env.core.vocab import Vocabulary
from artigo_env.corpus.store.reader import CorpusStore
from artigo_env.corpus.vocab import map_store
from artigo_env.engine.rulesets.ruleset import Ruleset
from artigo_env.services.knowledge import MANIFEST_FILE, KnowledgeStore, file_sha256

CONTEXT_DIR = "ngram_c1"
SPECTRUM_FILE = "spectrum.json"
CONTEXT_VERSION = 1
SIDES = ("left", "right")
_DOC_BATCH = 4096
_MERGE_AT = 120_000_000  # pending pair codes per side before an in-memory merge


def _reduce(codes: npt.NDArray[np.int64], counts: npt.NDArray[np.int64]) -> tuple[Any, Any]:
    """Sum ``counts`` of equal ``codes``; returns sorted unique codes and their totals."""
    if not len(codes):
        return codes, counts
    order = np.argsort(codes, kind="stable")
    codes = codes[order]
    counts = counts[order]
    starts = np.flatnonzero(np.concatenate([[True], codes[1:] != codes[:-1]]))
    return codes[starts], np.add.reduceat(counts, starts)


class _Accumulator:
    """Pair counts of one side, merged in memory whenever the pending list grows too long."""

    def __init__(self) -> None:
        self.codes: list[npt.NDArray[np.int64]] = []
        self.counts: list[npt.NDArray[np.int64]] = []
        self.pending = 0

    def add(self, codes: npt.NDArray[np.int64]) -> None:
        unique, counts = np.unique(codes, return_counts=True)
        self.codes.append(unique)
        self.counts.append(counts.astype(np.int64))
        self.pending += len(unique)
        if self.pending > _MERGE_AT:
            self.merge()

    def merge(self) -> None:
        if len(self.codes) <= 1:
            return
        codes, counts = _reduce(np.concatenate(self.codes), np.concatenate(self.counts))
        self.codes, self.counts = [codes], [counts]
        self.pending = len(codes)

    def result(self) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        self.merge()
        if not self.codes:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return self.codes[0], self.counts[0]


def _csr(
    codes: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    n_rows: int,
    n_cols: int,
    min_count: int,
    top_k: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32], Any]:
    """``(indptr, indices, counts, row_total)`` with rows sorted by count (desc), then column."""
    keep = counts >= min_count
    codes, counts = codes[keep], counts[keep]
    rows = codes // n_cols
    cols = codes % n_cols
    row_total = np.bincount(rows, weights=counts, minlength=n_rows).astype(np.int64)
    order = np.lexsort((cols, -counts, rows))
    rows, cols, counts = rows[order], cols[order], counts[order]
    starts = np.searchsorted(rows, np.arange(n_rows), side="left")
    rank = np.arange(len(rows)) - starts[rows]
    keep = rank < top_k
    rows, cols, counts = rows[keep], cols[keep], counts[keep]
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n_rows), out=indptr[1:])
    return indptr, cols.astype(np.int32), counts.astype(np.float32), row_total


def fit_zipf_mandelbrot(freq: npt.NDArray[Any]) -> dict[str, float]:
    """Least-squares fit of ``log f = log C - a log(r + b)`` over the nonzero ranked frequencies.

    ``b`` is chosen on a fixed grid (deterministic); ranks are 1-based.
    """
    f = np.sort(np.asarray(freq, dtype=np.float64)[np.asarray(freq) > 0])[::-1]
    if len(f) < 3:
        return {"a": 0.0, "b": 0.0, "log_c": 0.0, "n": float(len(f))}
    # Sample ranks log-uniformly so the head does not dominate the fit.
    idx = np.unique(np.geomspace(1, len(f), num=min(2000, len(f))).astype(np.int64)) - 1
    r = idx + 1.0
    y = np.log(f[idx])
    best = (math.inf, 0.0, 0.0, 0.0)
    for b in (
        0.0,
        0.5,
        1.0,
        2.0,
        3.0,
        5.0,
        8.0,
        13.0,
        20.0,
        50.0,
        100.0,
        200.0,
        500.0,
        1000.0,
        2000.0,
    ):
        x = np.log(r + b)
        slope, intercept = np.polyfit(x, y, 1)
        err = float(np.mean((y - (intercept + slope * x)) ** 2))
        if err < best[0]:
            best = (err, float(-slope), float(b), float(intercept))
    return {"a": best[1], "b": best[2], "log_c": best[3], "n": float(len(f)), "mse": best[0]}


def fit_heaps(n_tokens: npt.NDArray[Any], n_distinct: npt.NDArray[Any]) -> dict[str, float]:
    """Least-squares fit of ``log V = log K + beta log n`` over documents with ``n >= 2``."""
    n = np.asarray(n_tokens, dtype=np.float64)
    v = np.asarray(n_distinct, dtype=np.float64)
    ok = (n >= 2) & (v >= 1)
    if ok.sum() < 3:
        return {"K": 0.0, "beta": 0.0, "n_docs": float(ok.sum())}
    beta, log_k = np.polyfit(np.log(n[ok]), np.log(v[ok]), 1)
    return {"K": float(math.exp(log_k)), "beta": float(beta), "n_docs": float(ok.sum())}


def build_context(
    knowledge: Path,
    store: CorpusStore,
    ruleset: Ruleset,
    vocab: Vocabulary,
    *,
    min_count: int = 2,
    top_k: int = 256,
    max_docs: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Write ``ngram_c1/`` and ``spectrum.json`` into the knowledge store at ``knowledge``.

    The store must have been built from ``store`` and ``vocab``. Existing components are
    replaced. ``max_docs`` limits the training documents (first ones in index order; tests).
    """
    say = progress or (lambda _msg: None)
    ks = KnowledgeStore.open(knowledge, vocab=vocab)
    if ks.build_id != store.build_id:
        raise ArtigoEnvError(
            f"knowledge store {ks.knowledge_id} was built from {ks.build_id!r}, "
            f"not from {store.build_id!r}"
        )
    docs = store.split_indices(str(ks.manifest.get("partition", "train")))
    if max_docs is not None:
        docs = docs[:max_docs]
    size = vocab.size
    n_ctx = size + len(vocab.stopwords())
    maps = map_store(vocab, store, ruleset, cache=False)
    ctx_of_form = np.asarray(maps.lemma_obs, dtype=np.int64)  # -1 outside V ∪ S
    centre_of_form = np.where(ctx_of_form < size, ctx_of_form, -1)
    acc = {side: _Accumulator() for side in SIDES}
    doc_tokens = np.zeros(len(docs), dtype=np.int64)
    doc_distinct = np.zeros(len(docs), dtype=np.int64)
    started = time.monotonic()
    for start in range(0, len(docs), _DOC_BATCH):
        batch = docs[start : start + _DOC_BATCH].tolist()
        seqs: list[npt.NDArray[np.uint32]] = []
        owner: list[int] = []
        for j, d in enumerate(batch):
            seqs.append(store.title_forms(d))
            seqs.append(store.body_forms(d))
            owner.extend((j, j))
        lengths = np.array([len(s) for s in seqs], dtype=np.int64)
        if not lengths.sum():
            continue
        forms = np.concatenate(seqs).astype(np.int64)
        ctx = ctx_of_form[forms]
        centre = centre_of_form[forms]
        first = np.zeros(len(forms), dtype=np.bool_)
        first[np.concatenate([[0], np.cumsum(lengths)[:-1]])[lengths > 0]] = True
        # left pairs: (ctx[i-1], centre[i]) for i not first of its sequence
        ok = ~first[1:] & (ctx[:-1] >= 0) & (centre[1:] >= 0)
        acc["left"].add(ctx[:-1][ok] * size + centre[1:][ok])
        # right pairs: (ctx[i+1], centre[i]) for i+1 not first of its sequence
        ok = ~first[1:] & (ctx[1:] >= 0) & (centre[:-1] >= 0)
        acc["right"].add(ctx[1:][ok] * size + centre[:-1][ok])
        # Heaps: tokens and distinct actions per document (title + body)
        local = np.repeat(np.array(owner, dtype=np.int64), lengths)
        hit = centre >= 0
        doc_tokens[start : start + len(batch)] = np.bincount(local[hit], minlength=len(batch))
        uniq = np.unique(local[hit] * size + centre[hit])
        doc_distinct[start : start + len(batch)] = np.bincount(uniq // size, minlength=len(batch))
        if (start // _DOC_BATCH) % 25 == 0:
            done = min(start + _DOC_BATCH, len(docs))
            say(f"{done}/{len(docs)} documents, {time.monotonic() - started:.0f} s")

    knowledge = Path(knowledge)
    tmp = knowledge / f"{CONTEXT_DIR}.tmp{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    params = {
        "version": CONTEXT_VERSION,
        "min_count": min_count,
        "top_k": top_k,
        "n_docs": len(docs),
        "n_rows": n_ctx,
        "n_cols": size,
    }
    hashes: dict[str, str] = {}
    try:
        for side in SIDES:
            codes, counts = acc[side].result()
            say(f"{side}: {len(codes)} distinct pairs before pruning")
            indptr, indices, values, total = _csr(codes, counts, n_ctx, size, min_count, top_k)
            for name, array in (
                ("indptr", indptr),
                ("indices", indices),
                ("counts", values),
                ("total", total),
            ):
                path = tmp / f"{side}_{name}.npy"
                np.save(path, np.ascontiguousarray(array), allow_pickle=False)
                hashes[f"{CONTEXT_DIR}/{path.name}"] = file_sha256(path)
            params[f"{side}_nnz"] = len(indices)
            del codes, counts
        (tmp / "params.json").write_text(canonical_json(params) + "\n", encoding="utf-8")
        target = knowledge / CONTEXT_DIR
        if target.exists():
            shutil.rmtree(target)
        tmp.rename(target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    spectrum = {
        "zipf_mandelbrot": fit_zipf_mandelbrot(ks.lemma_stats["freq"]),
        "heaps": fit_heaps(doc_tokens, doc_distinct),
    }
    spectrum_path = knowledge / SPECTRUM_FILE
    spectrum_path.write_text(canonical_json(spectrum) + "\n", encoding="utf-8")
    hashes[SPECTRUM_FILE] = file_sha256(spectrum_path)

    manifest_path = knowledge / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["components"] = {CONTEXT_DIR: params, "hashes": dict(sorted(hashes.items()))}
    manifest_path.write_bytes((canonical_json(manifest) + "\n").encode("utf-8"))
    say(f"done in {time.monotonic() - started:.0f} s")
    return knowledge
