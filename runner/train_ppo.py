"""Train A6 (MaskablePPO with the per-candidate actor-critic) from a YAML configuration.

    uv run --env-file .env python -m runner.train_ppo --config configs/train/a6-ppo.yaml \
        [--resume] [--max-minutes M]

Run directory ``ARTIGO_DATA_ROOT/runs/train-<name>-<hash8>/`` holds ``config.yaml``, ``env.json``,
``tb/`` (TensorBoard), ``checkpoints/`` and, when the run completes, ``final.zip``. ``--resume``
loads the latest checkpoint and continues with ``reset_num_timesteps=False`` (REQ-ORC-001). A line
is appended to ``runs/registry.jsonl`` when the process ends. Reward normalization
(``VecNormalize``) is refused (REQ-RWD-006); the composer gamma must equal the PPO gamma when the
reward preset has a potential term (REQ-RWD-003).
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from artigo_env.core.config import canonical_json, sha256_hex
from artigo_env.core.errors import ArtigoEnvError
from artigo_env.core.paths import data_path

POTENTIAL_TERMS = ("phi_text", "phi_title_letters", "phi_title_tokens", "phi_title_entropy")
DEFAULTS: dict[str, Any] = {
    "ruleset": "canonical",
    "scenario": "train-default",
    "reward_preset": "R2",
    "gamma": 1.0,
    "k": 64,
    "seed": 0,
    "n_envs": 8,
    "n_steps": 256,
    "batch_size": 512,
    "n_epochs": 4,
    "learning_rate": 3e-4,
    "ent_coef": 0.01,
    "clip_range": 0.2,
    "device": "auto",
    "checkpoint_every_steps": 50_000,
    "vocab": None,
    "knowledge": None,
    "vec_normalize": False,
}
REQUIRED = ("name", "corpus", "total_timesteps")
_CKPT = re.compile(r"ppo_(\d+)_steps\.zip$")


class TrainConfigError(ArtigoEnvError):
    """The training configuration is invalid."""


def load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TrainConfigError(f"{path}: expected a mapping")
    unknown = set(raw) - set(DEFAULTS) - set(REQUIRED)
    if unknown:
        raise TrainConfigError(f"unknown configuration keys {sorted(unknown)}")
    missing = [key for key in REQUIRED if key not in raw]
    if missing:
        raise TrainConfigError(f"missing configuration keys {missing}")
    return validate_config({**DEFAULTS, **raw})


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    from artigo_env.wrappers.reward import REWARD_PRESETS

    if str(cfg["scenario"]).startswith("eval-"):
        raise TrainConfigError(
            f"scenario {cfg['scenario']!r} is an evaluation scenario (REQ-EVL-003)"
        )
    if cfg["vec_normalize"]:
        raise TrainConfigError(
            "vec_normalize must be false: reward normalization is refused (REQ-RWD-006)"
        )
    preset = str(cfg["reward_preset"])
    if preset not in REWARD_PRESETS:
        raise TrainConfigError(
            f"unknown reward preset {preset!r}; available {sorted(REWARD_PRESETS)}"
        )
    # The composer is built with this very gamma (make_env), so the check guards the YAML itself:
    # a potential term needs the PPO gamma to be the one the potential was shaped with.
    has_potential = any(term in POTENTIAL_TERMS for term, _ in REWARD_PRESETS[preset])
    composer_gamma = float(cfg.get("composer_gamma", cfg["gamma"]))
    if has_potential and composer_gamma != float(cfg["gamma"]):
        raise TrainConfigError(
            "composer gamma must equal the PPO gamma with a potential term (REQ-RWD-003)"
        )
    if int(cfg["batch_size"]) > int(cfg["n_steps"]) * int(cfg["n_envs"]):
        raise TrainConfigError("batch_size cannot exceed n_steps * n_envs")
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    return sha256_hex(canonical_json(cfg))[:8]


def make_env(cfg: dict[str, Any], index: int) -> Any:
    """One training environment: core -> RewardComposer -> CandidateWrapper -> Monitor."""
    from stable_baselines3.common.monitor import Monitor

    from artigo_env.envs import ArtigoCoreEnv
    from artigo_env.services.knowledge import KnowledgeStore
    from artigo_env.wrappers.candidates import CandidateWrapper
    from artigo_env.wrappers.reward import RewardComposer

    class MaskedMonitor(Monitor):  # gymnasium wrappers do not forward ``action_masks``
        def action_masks(self) -> Any:
            wrapped: Any = self.env
            return wrapped.action_masks()

    core = ArtigoCoreEnv(
        corpus=cfg["corpus"],
        vocab=cfg["vocab"],
        ruleset=cfg["ruleset"],
        scenario=cfg["scenario"],
        worker_index=index,
        num_workers=int(cfg["n_envs"]),
    )
    vocab: Any = core.vocabulary
    knowledge = KnowledgeStore.open(knowledge_path(cfg, vocab.vocab_id), vocab=vocab)
    env = RewardComposer(core, preset=cfg["reward_preset"], gamma=float(cfg["gamma"]))
    return MaskedMonitor(CandidateWrapper(env, knowledge, k=int(cfg["k"])))


def knowledge_path(cfg: dict[str, Any], vocab_id: str) -> Path:
    from artigo_env.services.knowledge import find_knowledge

    if cfg["knowledge"]:
        path = data_path("knowledge", str(cfg["knowledge"]))
        if not path.is_dir():
            raise TrainConfigError(f"no knowledge store {cfg['knowledge']!r} under {path.parent}")
        return path
    return find_knowledge(vocab_id)


def env_info(cfg: dict[str, Any]) -> dict[str, Any]:
    """Artifact ids and code version of the run (``env.json``)."""
    from artigo_env.envs import ArtigoCoreEnv
    from artigo_env.evaluation.harness import code_version
    from artigo_env.services.knowledge import KnowledgeStore

    core = ArtigoCoreEnv(
        corpus=cfg["corpus"], vocab=cfg["vocab"], ruleset=cfg["ruleset"], scenario=cfg["scenario"]
    )
    try:
        vocab: Any = core.vocabulary
        path = knowledge_path(cfg, vocab.vocab_id)
        knowledge = KnowledgeStore.open(path, vocab=vocab)
        return {
            "corpus": cfg["corpus"],
            "vocab_id": vocab.vocab_id,
            "knowledge_id": knowledge.knowledge_id,
            "ruleset": cfg["ruleset"],
            "ruleset_hash": core.ruleset.content_hash(),
            "scenario": cfg["scenario"],
            "reward_preset": cfg["reward_preset"],
            "vec_normalize": False,
            "code_version": code_version(),
        }
    finally:
        core.close()


def latest_checkpoint(directory: Path) -> tuple[Path, int] | None:
    found = [
        (int(m.group(1)), p)
        for p in directory.glob("ppo_*_steps.zip")
        if (m := _CKPT.search(p.name))
    ]
    if not found:
        return None
    steps, path = max(found)
    return path, steps


def _callbacks(cfg: dict[str, Any], run_dir: Path, max_minutes: float | None) -> Any:
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback

    class EpisodeStats(BaseCallback):
        """Rollout win rate and mean episode length to TensorBoard; optional time limit."""

        def __init__(self) -> None:
            super().__init__()
            self.wins = 0
            self.lengths: list[int] = []
            self.started = time.monotonic()
            self.timed_out = False

        def _on_step(self) -> bool:
            dones = self.locals["dones"]
            for done, info in zip(dones, self.locals["infos"], strict=True):
                if done and "episode" in info:
                    self.lengths.append(int(info["episode"]["l"]))
                    self.wins += 0 if info.get("TimeLimit.truncated", False) else 1
            if max_minutes is not None and time.monotonic() - self.started > max_minutes * 60:
                self.timed_out = True
                return False
            return True

        def _on_rollout_end(self) -> None:
            if self.lengths:
                self.logger.record("custom/win_rate", self.wins / len(self.lengths))
                self.logger.record("custom/ep_len_mean", sum(self.lengths) / len(self.lengths))
                self.logger.record("custom/episodes", len(self.lengths))
            self.wins, self.lengths = 0, []

    stats = EpisodeStats()
    every = max(int(cfg["checkpoint_every_steps"]) // int(cfg["n_envs"]), 1)
    checkpoint = CheckpointCallback(every, str(run_dir / "checkpoints"), name_prefix="ppo")
    return CallbackList([stats, checkpoint]), stats


def train(cfg: dict[str, Any], *, resume: bool = False, max_minutes: float | None = None) -> Path:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from artigo_env.agents.ppo_policy import PerCandidatePolicy

    run_dir = data_path("runs", f"train-{cfg['name']}-{config_hash(cfg)}")
    ckpt_dir = run_dir / "checkpoints"
    previous = latest_checkpoint(ckpt_dir) if ckpt_dir.is_dir() else None
    if run_dir.exists() and not resume and (previous or (run_dir / "final.zip").exists()):
        raise TrainConfigError(f"{run_dir} already has results; pass --resume or change the config")
    if resume and (run_dir / "final.zip").exists():
        print(f"{run_dir} is already complete")
        return run_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
    info = env_info(cfg)
    (run_dir / "env.json").write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")

    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    n_envs = int(cfg["n_envs"])
    vec_env = SubprocVecEnv(
        [functools.partial(make_env, cfg, i) for i in range(n_envs)], start_method="spawn"
    )
    started = time.time()
    status = "failed"
    steps = 0
    try:
        vec_env.seed(int(cfg["seed"]))  # worker i gets seed + i
        common: dict[str, Any] = {"device": device, "tensorboard_log": str(run_dir / "tb")}
        if resume and previous:
            model = MaskablePPO.load(str(previous[0]), env=vec_env, **common)
            remaining = int(cfg["total_timesteps"]) - int(model.num_timesteps)
            print(f"resuming from {previous[0].name} ({model.num_timesteps} steps)")
            reset = False
        else:
            model = MaskablePPO(
                PerCandidatePolicy,
                vec_env,
                n_steps=int(cfg["n_steps"]),
                batch_size=int(cfg["batch_size"]),
                n_epochs=int(cfg["n_epochs"]),
                learning_rate=float(cfg["learning_rate"]),
                gamma=float(cfg["gamma"]),
                ent_coef=float(cfg["ent_coef"]),
                clip_range=float(cfg["clip_range"]),
                seed=int(cfg["seed"]),
                verbose=1,
                **common,
            )
            remaining, reset = int(cfg["total_timesteps"]), True
        callbacks, stats = _callbacks(cfg, run_dir, max_minutes)
        if remaining > 0:
            model.learn(remaining, callback=callbacks, reset_num_timesteps=reset, tb_log_name="ppo")
        steps = int(model.num_timesteps)
        if stats.timed_out:
            model.save(str(ckpt_dir / f"ppo_{steps}_steps.zip"))
            status = "time-limit"
        else:
            model.save(str(run_dir / "final.zip"))
            status = "completed"
    finally:
        vec_env.close()
        entry = {
            "run": run_dir.name,
            "kind": "train",
            "config_hash": config_hash(cfg),
            "status": status,
            "timesteps": steps,
            "device": device,
            "seconds": round(time.time() - started, 1),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "code_version": info["code_version"],
        }
        registry = data_path("runs", "registry.jsonl")
        with registry.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
    print(f"{status}: {steps} steps, run directory {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="runner.train_ppo", description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="continue from the latest checkpoint")
    parser.add_argument("--max-minutes", type=float, default=None, help="stop after M minutes")
    args = parser.parse_args(argv)
    try:
        train(load_config(args.config), resume=args.resume, max_minutes=args.max_minutes)
    except ArtigoEnvError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
