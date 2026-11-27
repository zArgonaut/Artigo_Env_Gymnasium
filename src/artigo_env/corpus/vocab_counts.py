"""Surface-form counts over every ingested text of a build (word list for V, SDD 09 §2.2).

The training partition of a compiled corpus is only the playable documents, so the action
vocabulary built from it misses rare words and proper names that occur in the other ingested
texts. A build with ``vocab_counts: true`` therefore counts, per shard and right after the
tokenize stage (so on every document that survived origin and normalize, before playability),
the document frequency ``df`` and the token frequency ``tf`` of each surface form. The forms are
the ones ``CorpusWriter`` stores: ``lower(token.text)`` of the core tokenizer over the
normalized title and body, with the build's hyphen policy. A document counts once per form for
``df`` whether the form is in its title, its body or both.

Per shard the counts go to ``work/<build_id>/vocab_counts/<source>/<shard>/counts.parquet`` (sorted
by form, with a ``_DONE`` marker written before the shard's playable ``_DONE``); at compile time
``merge_shard_counts`` sums them into ``<build>/vocab_counts.parquet`` and drops forms whose
summed ``tf`` is below ``MIN_TF``. These texts serve only the word list: they never enter
training, knowledge statistics or decontamination.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from artigo_env.core.config import canonical_json
from artigo_env.corpus.store.writer import write_parquet
from artigo_env.text.normalize import lower, normalize
from artigo_env.text.tokenizer import tokenize

__all__ = [
    "COUNTS_FILE",
    "COUNTS_SCHEMA",
    "MIN_TF",
    "VOCAB_COUNTS_VERSION",
    "FormCounter",
    "load_counts",
    "merge_shard_counts",
    "write_shard_counts",
]

COUNTS_FILE = "vocab_counts.parquet"
SHARD_COUNTS_FILE = "counts.parquet"
SHARD_META_FILE = "counts.json"
MIN_TF = 2
VOCAB_COUNTS_VERSION = "1"
COUNTS_SCHEMA = pa.schema(
    [
        pa.field("form", pa.string(), nullable=False),
        pa.field("df", pa.int64(), nullable=False),
        pa.field("tf", pa.int64(), nullable=False),
    ]
)


class FormCounter:
    """Accumulates ``df`` and ``tf`` per surface form over the documents added."""

    def __init__(self, tokenizer_hyphen: str = "split") -> None:
        self.tokenizer_hyphen = tokenizer_hyphen
        self.n_docs = 0
        self._tf: Counter[str] = Counter()
        self._df: Counter[str] = Counter()

    def add(self, title: str | None, body: str) -> None:
        """Count one document (title and body are normalized exactly as the store does)."""
        forms: list[str] = []
        for text in (normalize(title) if title is not None else "", normalize(body)):
            forms.extend(lower(token.text) for token in tokenize(text, self.tokenizer_hyphen))
        self._tf.update(forms)
        self._df.update(set(forms))
        self.n_docs += 1

    def add_batch(self, batch: pa.RecordBatch) -> None:
        titles = batch.column("title").to_pylist()
        bodies = batch.column("body").to_pylist()
        for title, body in zip(titles, bodies, strict=True):
            self.add(title, body or "")

    def to_table(self) -> pa.Table:
        """The counts sorted by form (code-point order)."""
        forms = sorted(self._tf)
        return pa.table(
            {
                "form": pa.array(forms, type=pa.string()),
                "df": pa.array([self._df[f] for f in forms], type=pa.int64()),
                "tf": pa.array([self._tf[f] for f in forms], type=pa.int64()),
            },
            schema=COUNTS_SCHEMA,
        )


def write_shard_counts(counter: FormCounter, directory: Path) -> None:
    """Write a shard's counts into ``directory`` (created), then its ``_DONE`` marker."""
    directory.mkdir(parents=True, exist_ok=True)
    write_parquet(counter.to_table(), directory / SHARD_COUNTS_FILE)
    meta = {"n_docs": counter.n_docs, "n_forms": len(counter._tf)}
    (directory / SHARD_META_FILE).write_bytes((canonical_json(meta) + "\n").encode("utf-8"))
    (directory / "_DONE").write_bytes(b"")


def merge_shard_counts(directories: Sequence[Path], out_path: Path) -> dict[str, int]:
    """Sum the counts of the shard directories into ``out_path``; returns the manifest entry.

    Forms whose summed ``tf`` is below ``MIN_TF`` are dropped; the result is sorted by form and
    written with the store's fixed Parquet settings, so it does not depend on shard order.
    """
    tables: list[pa.Table] = []
    n_docs = 0
    for directory in directories:
        tables.append(pq.read_table(directory / SHARD_COUNTS_FILE, schema=COUNTS_SCHEMA))
        meta: dict[str, Any] = json.loads((directory / SHARD_META_FILE).read_text("utf-8"))
        n_docs += int(meta["n_docs"])
    merged = pa.concat_tables(tables) if tables else COUNTS_SCHEMA.empty_table()
    summed = merged.group_by(["form"], use_threads=False).aggregate([("df", "sum"), ("tf", "sum")])
    table = pa.table(
        {
            "form": summed.column("form"),
            "df": summed.column("df_sum"),
            "tf": summed.column("tf_sum"),
        },
        schema=COUNTS_SCHEMA,
    )
    table = table.filter(pc.greater_equal(table.column("tf"), MIN_TF))
    table = table.take(pc.sort_indices(table, sort_keys=[("form", "ascending")]))
    table = table.combine_chunks()
    tmp = out_path.with_name(out_path.name + ".tmp")
    write_parquet(table, tmp)
    tmp.replace(out_path)
    return {"n_docs": n_docs, "n_forms": table.num_rows}


def load_counts(path: Path) -> pa.Table:
    """Read a merged ``vocab_counts.parquet``."""
    return pq.read_table(path, schema=COUNTS_SCHEMA, memory_map=False)
