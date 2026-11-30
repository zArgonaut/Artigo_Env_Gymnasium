"""The training runner: checkpoints, resume, validation, run metadata (SDD 13)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from runner import train

pytestmark = pytest.mark.slow

DEMO = Path(__file__).resolve().parents[2] / "configs" / "train" / "demo-a5.yaml"


def config(**over: Any) -> dict[str, Any]:
    cfg = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    cfg.update(over)
    return cfg


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIGO_DATA_ROOT", str(tmp_path / "data"))
    return tmp_path / "data"


def run(cfg, **kw):
    return train.run(cfg, out=io.StringIO(), **kw)


def final_weights(root: Path, rid: str) -> dict[str, np.ndarray]:
    with np.load(root / "runs" / rid / "final.npz") as data:
        return {k: data[k] for k in data.files if k != "card"}


@pytest.mark.req("REQ-ORC-003", "REQ-ORC-007")
def test_run_writes_artifacts_and_atomic_checkpoints(data_root):
    cfg = config(total_episodes=7, checkpoint_every_episodes=2)
    record = run(cfg)
    rid = record["id"]
    run_dir = data_root / "runs" / rid
    for name in ("config.yaml", "card.json", "env.json", "log.txt", "final.npz"):
        assert (run_dir / name).is_file()
    ckpts = train.list_checkpoints(run_dir / "checkpoints")
    assert 1 <= len(ckpts) <= train.KEEP_CHECKPOINTS
    assert not list((run_dir / "checkpoints").glob("*.tmp"))
    env_json = json.loads((run_dir / "env.json").read_text())
    for key in (
        "corpus_build_id",
        "vocab_id",
        "knowledge_id",
        "ruleset_hash",
        "code_version",
        "vec_normalize",
    ):
        assert key in env_json
    assert env_json["vec_normalize"] is False
    line = json.loads((data_root / "runs" / "registry.jsonl").read_text().splitlines()[-1])
    assert line["id"] == rid and line["state"] == "completed"
    assert str(data_root) not in json.dumps(line)


@pytest.mark.req("REQ-ORC-003")
def test_failed_checkpoint_write_keeps_previous(data_root, monkeypatch):
    directory = data_root / "ck"
    train.write_checkpoint(directory, 1, {"episodes": 1})

    def boom(*_a: Any, **_k: Any) -> None:
        raise OSError("interrupted")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        train.write_checkpoint(directory, 2, {"episodes": 2})
    monkeypatch.undo()
    latest = train.load_latest_checkpoint(directory)
    assert latest == {"episodes": 1}


@pytest.mark.req("REQ-ORC-001", "REQ-ORC-002")
def test_resume_equals_uninterrupted(data_root):
    full = run(config(name="full", total_episodes=8, checkpoint_every_episodes=3))
    part = config(name="part", total_episodes=8, checkpoint_every_episodes=3)
    first = run(part, stop_after_episodes=4)
    assert first["state"] == "interrupted"
    assert first["metrics"]["episodes"] == 4
    resumed = run(part, resume=True)
    assert resumed["state"] == "completed"
    assert resumed["metrics"]["episodes"] == 8
    a = final_weights(data_root, full["id"])
    b = final_weights(data_root, resumed["id"])
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    env_json = json.loads((data_root / "runs" / resumed["id"] / "env.json").read_text())
    assert env_json["resume_reseeded"] is False
    assert full["metrics"]["total_steps"] == resumed["metrics"]["total_steps"]


@pytest.mark.req("REQ-ORC-001")
def test_existing_run_requires_resume(data_root):
    cfg = config(total_episodes=4, checkpoint_every_episodes=2)
    run(cfg)
    with pytest.raises(train.ConfigError, match="--resume"):
        run(cfg)


@pytest.mark.req("REQ-ORC-004")
@pytest.mark.parametrize("scenario", ["eval-w-test", "eval-w-val", "eval-ext-val"])
def test_evaluation_scenarios_refused(data_root, scenario):
    with pytest.raises(train.ConfigError):
        run(config(scenario=scenario))


@pytest.mark.req("REQ-ORC-008")
def test_gamma_mismatch_refused(data_root):
    with pytest.raises(train.ConfigError, match="gamma"):
        run(config(gamma=1.0, hyperparams={"gamma": 0.9}))


@pytest.mark.req("REQ-ORC-008")
def test_vec_normalize_refused(data_root):
    with pytest.raises(train.ConfigError, match="VecNormalize"):
        run(config(vec_normalize=True))


@pytest.mark.req("REQ-ORC-008")
def test_custom_reward_terms_are_recorded(data_root):
    cfg = config(total_episodes=2, reward_terms=[["title_progress", 10.0], ["hit_bonus", 0.5]])
    cfg.pop("reward_preset", None)
    record = run(cfg)
    env_json = json.loads((data_root / "runs" / record["id"] / "env.json").read_text())
    assert env_json["reward_preset"] == "custom"
    assert env_json["reward_terms"] == [["title_progress", 10.0], ["hit_bonus", 0.5]]


@pytest.mark.req("REQ-ORC-008")
def test_reward_terms_are_validated(data_root):
    with pytest.raises(train.ConfigError, match="not both"):
        run(config(reward_terms=[["title_progress", 1.0]], reward_preset="R0"))
    bad = config(reward_terms=[["no_such_term", 1.0]])
    bad.pop("reward_preset", None)
    with pytest.raises(train.ConfigError, match="reward_terms"):
        run(bad)
