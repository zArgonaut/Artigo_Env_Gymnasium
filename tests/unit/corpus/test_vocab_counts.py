"""Surface-form counts over all ingested texts: per-shard files, merge and build integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from artigo_env.corpus import pipeline
from artigo_env.corpus.pipeline import CorpusConfig, build
from artigo_env.corpus.store import CorpusStore
from artigo_env.corpus.vocab_counts import (
    COUNTS_FILE,
    FormCounter,
    merge_shard_counts,
    write_shard_counts,
)
from tests.unit.corpus.test_pipeline_config import (
    config,
    file_bytes,
    news_rows,
    synthetic_sources,
    write_shard,
)

pytestmark = pytest.mark.fast


class Interrupt(Exception):
    pass


def rare_rows() -> list[dict[str, Any]]:
    """Two documents too short to be playable (they carry the rare words)."""
    return [
        {
            "title": "Arduino",
            "text": "arduino fibonacci unico",
            "url": "https://www.noticias.com.br/rare/1",
            "date": "2020-01-01",
        },
        {
            "title": "Outro",
            "text": "arduino fibonacci",
            "url": "https://www.noticias.com.br/rare/2",
            "date": "2020-01-02",
        },
    ]


def write_raw(root: Path) -> None:
    write_shard(root, "news", "0000", news_rows(1, 12) + rare_rows())
    write_shard(root, "news", "0001", news_rows(2, 12))
    write_shard(root, "news", "0002", news_rows(3, 12))


def counts_config(**fields: Any) -> CorpusConfig:
    return config(vocab_counts=True, **fields)


def read_counts(directory: Path) -> dict[str, tuple[int, int]]:
    table = pq.read_table(directory / COUNTS_FILE)
    rows = zip(
        table.column("form").to_pylist(),
        table.column("df").to_pylist(),
        table.column("tf").to_pylist(),
        strict=True,
    )
    return {form: (df, tf) for form, df, tf in rows}


@pytest.mark.req("REQ-COR-016")
def test_form_counter_counts_documents_and_tokens() -> None:
    counter = FormCounter()
    counter.add("Gato Casa", "gato gato Rio")
    counter.add(None, "casa")
    table = counter.to_table()
    rows = {
        form: (df, tf)
        for form, df, tf in zip(
            table.column("form").to_pylist(),
            table.column("df").to_pylist(),
            table.column("tf").to_pylist(),
            strict=True,
        )
    }
    assert counter.n_docs == 2
    assert rows == {"gato": (1, 3), "casa": (2, 2), "rio": (1, 1)}
    assert table.column("form").to_pylist() == sorted(rows)


@pytest.mark.req("REQ-COR-016")
def test_merge_sums_and_drops_forms_with_summed_tf_below_two(tmp_path: Path) -> None:
    shards = []
    for name, docs in (
        ("a", [("Sol", "sol lua"), (None, "sol")]),
        ("b", [(None, "lua raro"), (None, "unico")]),
    ):
        counter = FormCounter()
        for title, body in docs:
            counter.add(title, body)
        write_shard_counts(counter, tmp_path / name)
        shards.append(tmp_path / name)
    info = merge_shard_counts(shards, tmp_path / COUNTS_FILE)
    reverse = merge_shard_counts(shards[::-1], tmp_path / "reverse.parquet")
    counts = read_counts(tmp_path)
    # sol: 3 tokens in 2 docs; lua: 1 + 1 over two shards survives; raro and unico have tf 1
    assert counts == {"sol": (2, 3), "lua": (2, 2)}
    assert info == reverse == {"n_docs": 4, "n_forms": 2}
    assert (tmp_path / COUNTS_FILE).read_bytes() == (tmp_path / "reverse.parquet").read_bytes()


@pytest.mark.req("REQ-COR-016")
def test_vocab_counts_field_is_off_by_default_and_keeps_build_identity() -> None:
    off = config()
    assert off.vocab_counts is False
    assert "vocab_counts" not in off.identity()
    assert counts_config().identity()["vocab_counts"] is True
    with pytest.raises(ValueError):
        config(kind="evaluation", vocab_counts=True)


@pytest.mark.req("REQ-COR-016")
def test_build_writes_merged_counts_and_manifest(tmp_path: Path) -> None:
    root = tmp_path / "data"
    write_raw(root)
    result = build(counts_config(), data_root=root, sources=synthetic_sources())
    assert result.n_docs == 36  # the two short documents are not playable
    assert not (root / "corpus" / "work" / result.build_id / "vocab_counts" / "x").exists()
    with CorpusStore.open(result.out_dir) as store:
        info = store.manifest["vocab_counts"]
    counts = read_counts(result.out_dir)
    assert info == {"n_docs": 38, "n_forms": len(counts)}  # counted before playability
    assert counts["arduino"] == (2, 3)  # two documents, title once and body twice
    assert counts["fibonacci"] == (2, 2)
    assert "unico" not in counts  # tf 1
    assert all(tf >= 2 for _df, tf in counts.values())
    assert list(counts) == sorted(counts)
    write_raw(tmp_path / "plain")
    plain = build(config(), data_root=tmp_path / "plain", sources=synthetic_sources())
    assert plain.build_id != result.build_id
    assert not (plain.out_dir / COUNTS_FILE).exists()
    with CorpusStore.open(plain.out_dir) as store:
        assert "vocab_counts" not in store.manifest


@pytest.mark.req("REQ-COR-005", "REQ-COR-016")
def test_counts_are_deterministic_and_survive_resume(tmp_path: Path, monkeypatch) -> None:
    reference_root, root = tmp_path / "a", tmp_path / "b"
    write_raw(reference_root)
    write_raw(root)
    reference = build(counts_config(), data_root=reference_root, sources=synthetic_sources())

    real = pipeline.run_playable_shard
    calls = {"n": 0}

    def flaky(task):
        calls["n"] += 1
        if calls["n"] == 2:
            raise Interrupt
        return real(task)

    monkeypatch.setattr(pipeline, "run_playable_shard", flaky)
    with pytest.raises(Interrupt):
        build(counts_config(), data_root=root, sources=synthetic_sources())
    monkeypatch.setattr(pipeline, "run_playable_shard", real)
    resumed = build(counts_config(), data_root=root, sources=synthetic_sources())
    assert resumed.shards_reused == 1
    assert resumed.build_id == reference.build_id
    assert file_bytes(resumed.out_dir) == file_bytes(reference.out_dir)
    again = build(counts_config(), data_root=root, sources=synthetic_sources(), recompile=True)
    assert file_bytes(again.out_dir) == file_bytes(reference.out_dir)
