"""Training runner of the linear candidate agents (SDD 13; REQ-ORC-001...004, 007, 008).

    uv run --env-file .env python -m runner.train --config configs/train/a5-sarsa.yaml \\
        [--resume] [--max-minutes M]

Stack: ``ArtigoCoreEnv -> RewardComposer(preset, gamma) -> CandidateWrapper(knowledge, k)``.
Run directory: ``ARTIGO_DATA_ROOT/runs/train-<name>-<hash8>/`` with ``config.yaml``, ``card.json``,
``env.json``, ``checkpoints/``, ``tb/``, ``log.txt`` and ``final.npz``; one line per finished or
interrupted run is appended to ``ARTIGO_DATA_ROOT/runs/registry.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import yaml

from artigo_env.agents import make_agent
from artigo_env.agents.candidate import CandidateAgent
from artigo_env.core.config import canonical_json, sha256_hex
from artigo_env.core.errors import ArtigoEnvError
from artigo_env.core.paths import data_path

AGENT_NAMES = ("a3", "a3ucb", "a4", "a5s", "a5q")
TRAIN_SCENARIOS = ("train-default", "train-curriculum", "demo")  # demo: smoke tests only
KEEP_CHECKPOINTS = 3
DEFAULTS: dict[str, Any] = {
    "hyperparams": {},
    "corpus": "demo",
    "vocab": None,
    "knowledge": None,
    "ruleset": "canonical",
    "scenario": "train-default",
    "reward_preset": "R0",
    "reward_terms": None,  # [[term, weight], ...] instead of a preset; recorded as "custom"
    "gamma": 1.0,
    "k": 64,
    "quotas": None,
    "zipf": False,  # DEC-129: length-conditioned presence estimates in two candidate features
    "seed": 0,
    "total_episodes": 1000,
    "checkpoint_every_episodes": 100,
    "checkpoint_minutes": 30.0,
    "log_every": 50,
    "tensorboard": True,
    "vec_normalize": False,
}
REQUIRED = ("name", "agent")


class ConfigError(ArtigoEnvError, ValueError):
    """The training configuration is invalid."""


def load_config(path: Path | str) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping")
    return resolve_config(raw)


def resolve_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Fill defaults and validate (before anything is opened)."""
    from artigo_env.wrappers.reward import REWARD_PRESETS, TERM_FACTORIES

    unknown = set(raw) - set(DEFAULTS) - set(REQUIRED)
    if unknown:
        raise ConfigError(f"unknown configuration fields {sorted(unknown)}")
    missing = [key for key in REQUIRED if key not in raw]
    if missing:
        raise ConfigError(f"missing configuration fields {missing}")
    cfg = {**DEFAULTS, **raw}
    cfg["hyperparams"] = dict(cfg["hyperparams"] or {})
    if cfg["agent"] not in AGENT_NAMES:
        raise ConfigError(f"agent must be one of {AGENT_NAMES}, got {cfg['agent']!r}")
    scenario = cfg["scenario"]
    if scenario == "eval-w-test":
        raise ConfigError("training must not use W-test (REQ-ORC-004)")
    if scenario not in TRAIN_SCENARIOS:
        raise ConfigError(
            f"scenario must be a training scenario {TRAIN_SCENARIOS}, got {scenario!r} "
            "(evaluation splits are never trained on, REQ-ORC-004)"
        )
    if cfg["reward_terms"] is not None:
        if "reward_preset" in raw:
            raise ConfigError("give reward_preset or reward_terms, not both")
        try:
            terms = [[str(name), float(weight)] for name, weight in cfg["reward_terms"]]
        except (TypeError, ValueError) as error:
            raise ConfigError("reward_terms must be a list of [term, weight] pairs") from error
        unknown_terms = sorted({name for name, _ in terms} - set(TERM_FACTORIES))
        if not terms or unknown_terms:
            raise ConfigError(f"unknown or empty reward_terms {unknown_terms or terms}")
        cfg["reward_terms"] = terms
        cfg["reward_preset"] = "custom"
        specs = [(name, weight) for name, weight in terms]
    elif cfg["reward_preset"] not in REWARD_PRESETS:
        raise ConfigError(f"unknown reward preset {cfg['reward_preset']!r}")
    else:
        specs = REWARD_PRESETS[cfg["reward_preset"]]
    if cfg["vec_normalize"]:
        raise ConfigError("VecNormalize is not allowed with the reward composer (REQ-RWD-006)")
    gamma = float(cfg["gamma"])
    cfg["gamma"] = gamma
    has_potential = any(name.startswith("phi_") for name, _ in specs)
    if cfg["agent"] in ("a4", "a5s", "a5q"):
        agent_gamma = float(cfg["hyperparams"].setdefault("gamma", gamma))
        if has_potential and agent_gamma != gamma:
            raise ConfigError(
                f"agent gamma {agent_gamma} differs from the reward composer gamma {gamma} "
                f"with preset {cfg['reward_preset']} (REQ-ORC-008, REQ-RWD-003)"
            )
    for key in ("total_episodes", "checkpoint_every_episodes", "log_every", "k"):
        if int(cfg[key]) < 1:
            raise ConfigError(f"{key} must be positive")
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    return sha256_hex(canonical_json(cfg))


def run_id(cfg: dict[str, Any]) -> str:
    return f"train-{cfg['name']}-{config_hash(cfg)[:8]}"


# -- checkpoints ----------------------------------------------------------------------------------


def write_checkpoint(directory: Path, episode: int, payload: dict[str, Any]) -> Path:
    """Atomic write (temp file, then ``os.replace``); keeps the last ``KEEP_CHECKPOINTS``."""
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / f"ckpt-{episode:09d}.pkl"
    tmp = directory / f"ckpt-{episode:09d}.pkl.tmp"
    with tmp.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, final)
    for old in list_checkpoints(directory)[:-KEEP_CHECKPOINTS]:
        old.unlink(missing_ok=True)
    return final


def list_checkpoints(directory: Path) -> list[Path]:
    return sorted(directory.glob("ckpt-*.pkl")) if directory.is_dir() else []


def load_latest_checkpoint(directory: Path) -> dict[str, Any] | None:
    for path in reversed(list_checkpoints(directory)):
        try:
            with path.open("rb") as handle:
                return pickle.load(handle)  # noqa: S301 - written by this runner
        except (pickle.UnpicklingError, EOFError, OSError):
            continue
    return None


# -- stack ----------------------------------------------------------------------------------------


def build_stack(cfg: dict[str, Any]) -> tuple[Any, Any, CandidateAgent, dict[str, Any]]:
    from artigo_env.cli.eval import open_knowledge
    from artigo_env.corpus.store import CorpusStore
    from artigo_env.envs.core_env import ArtigoCoreEnv, resolve_corpus
    from artigo_env.wrappers.candidates import CandidateWrapper
    from artigo_env.wrappers.reward import RewardComposer

    core = ArtigoCoreEnv(
        corpus=cfg["corpus"],
        vocab=cfg["vocab"],
        ruleset=cfg["ruleset"],
        scenario=cfg["scenario"],
    )
    knowledge = open_knowledge(cfg["knowledge"], core.vocabulary)
    if cfg["reward_terms"] is not None:
        terms = [(str(name), float(weight)) for name, weight in cfg["reward_terms"]]
        composed = RewardComposer(core, terms=terms, gamma=cfg["gamma"])
    else:
        composed = RewardComposer(core, preset=cfg["reward_preset"], gamma=cfg["gamma"])
    env = CandidateWrapper(
        composed, knowledge, k=int(cfg["k"]), quotas=cfg["quotas"], zipf=bool(cfg["zipf"])
    )
    agent = make_agent(
        cfg["agent"],
        vocab=core.vocabulary,
        knowledge=knowledge,
        ruleset=core.ruleset,
        seed=int(cfg["seed"]),
        k=int(cfg["k"]),
        quotas=cfg["quotas"],
        zipf=bool(cfg["zipf"]),
        reward_preset=cfg["reward_preset"],
        scenario=cfg["scenario"],
        **cfg["hyperparams"],
    )
    assert isinstance(agent, CandidateAgent)
    with CorpusStore.open(resolve_corpus(cfg["corpus"])) as store:
        build_id = store.build_id
    from artigo_env.evaluation.harness import code_version

    env_info = {
        "corpus_build_id": build_id,
        "vocab_id": core.vocabulary.vocab_id,
        "knowledge_id": knowledge.knowledge_id,
        "ruleset": core.ruleset.name,
        "ruleset_hash": core.ruleset.content_hash(),
        "scenario": cfg["scenario"],
        "reward_preset": cfg["reward_preset"],
        "reward_terms": cfg["reward_terms"],
        "gamma": cfg["gamma"],
        "vec_normalize": False,
        "code_version": code_version(),
    }
    return env, core, agent, env_info


class _Tensorboard:
    def __init__(self, directory: Path, enabled: bool) -> None:
        self.writer: Any = None
        if not enabled:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(directory))
        except Exception:  # noqa: BLE001 - optional dependency
            self.writer = None

    def scalar(self, tag: str, value: float, step: int) -> None:
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()


# -- training -------------------------------------------------------------------------------------


def run_episode(env: Any, agent: CandidateAgent, seed: int | None) -> tuple[float, int, bool]:
    """One training episode; returns ``(return, steps, won)``."""
    obs, _ = env.reset(seed=seed)
    agent.begin_episode()
    valid = obs["cand_mask"].astype(np.bool_)
    x = agent.prepare(obs["cand_feats"], obs["global_feats"], valid=valid, training=True)
    a = agent.choose(x, valid, greedy=False)
    total, n, won = 0.0, 0, False
    while True:
        obs2, reward, terminated, truncated, _ = env.step(a)
        total += reward
        n += 1
        if terminated:
            agent.learn(x, a, reward, None, None, None, True)
            won = True
            break
        valid2 = obs2["cand_mask"].astype(np.bool_)
        x2 = agent.prepare(obs2["cand_feats"], obs2["global_feats"], valid=valid2, training=True)
        a2 = agent.choose(x2, valid2, greedy=False) if valid2.any() else None
        agent.learn(x, a, reward, x2, valid2, a2, False)
        if truncated or a2 is None:
            break
        x, a, valid = x2, a2, valid2
    agent.end_episode()
    return total, n, won


def _checkpoint_payload(
    agent: CandidateAgent, env: Any, core: Any, state: dict[str, Any], reseeded: bool
) -> dict[str, Any]:
    sampler = None
    try:
        sampler = pickle.dumps(core._sampler)
    except Exception:  # noqa: BLE001 - fall back to reseeding on resume
        sampler = None
    return {
        "agent": agent.state_dict(),
        "agent_rng": agent.rng.bit_generator.state,
        "wrapper_rng": env._rng.bit_generator.state if env._rng is not None else None,
        "sampler": sampler,
        "episodes": state["episodes"],
        "total_steps": state["total_steps"],
        "recent": list(state["recent"]),
        "elapsed": state["elapsed"],
        "resume_reseeded": reseeded,
    }


def run(
    config: Path | str | dict[str, Any],
    *,
    resume: bool = False,
    max_minutes: float | None = None,
    stop_after_episodes: int | None = None,
    out: TextIO | None = None,
) -> dict[str, Any]:
    """Train according to ``config``; returns the registry record."""
    out = out or sys.stdout
    cfg = resolve_config(config) if isinstance(config, dict) else load_config(config)
    rid = run_id(cfg)
    root = data_path("runs")
    run_dir = root / rid
    ckpt_dir = run_dir / "checkpoints"
    existing = list_checkpoints(ckpt_dir)
    if existing and not resume:
        raise ConfigError(f"{rid} already has checkpoints; pass --resume to continue it")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = (run_dir / "log.txt").open("a", encoding="utf-8")

    def log(message: str) -> None:
        out.write(message + "\n")
        out.flush()
        log_file.write(message + "\n")
        log_file.flush()

    env, core, agent, env_info = build_stack(cfg)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
    agent.card.save(run_dir / "card.json")
    tb = _Tensorboard(run_dir / "tb", bool(cfg["tensorboard"]))
    seed = int(cfg["seed"])
    state: dict[str, Any] = {
        "episodes": 0,
        "total_steps": 0,
        "recent": deque(maxlen=100),
        "elapsed": 0.0,
    }
    reseeded = False
    first_seed: int | None = seed
    checkpoint = load_latest_checkpoint(ckpt_dir) if resume else None
    if checkpoint is not None:
        agent.load_state_dict(checkpoint["agent"])
        agent.rng.bit_generator.state = checkpoint["agent_rng"]
        state.update(
            episodes=int(checkpoint["episodes"]),
            total_steps=int(checkpoint["total_steps"]),
            elapsed=float(checkpoint["elapsed"]),
        )
        state["recent"].extend(checkpoint["recent"])
        if checkpoint["sampler"] is not None and checkpoint["wrapper_rng"] is not None:
            core._sampler = pickle.loads(checkpoint["sampler"])  # noqa: S301
            env._rng = np.random.default_rng(0)
            env._rng.bit_generator.state = checkpoint["wrapper_rng"]
            first_seed = None
        else:
            reseeded = True
            first_seed = seed + state["episodes"]
        log(f"resumed {rid} at episode {state['episodes']}")
    env_info["resume_reseeded"] = reseeded
    (run_dir / "env.json").write_text(json.dumps(env_info, indent=2, sort_keys=True) + "\n")

    total = int(cfg["total_episodes"])
    every = int(cfg["checkpoint_every_episodes"])
    log_every = int(cfg["log_every"])
    ckpt_seconds = float(cfg["checkpoint_minutes"]) * 60.0
    started = time.monotonic()
    last_ckpt = started
    base_elapsed = state["elapsed"]
    interrupted = False
    window_start, window_steps = started, 0

    def save_checkpoint() -> None:
        nonlocal last_ckpt
        state["elapsed"] = base_elapsed + time.monotonic() - started
        write_checkpoint(
            ckpt_dir, state["episodes"], _checkpoint_payload(agent, env, core, state, reseeded)
        )
        last_ckpt = time.monotonic()

    done_here = 0
    try:
        while state["episodes"] < total:
            ret, n, won = run_episode(env, agent, first_seed)
            first_seed = None
            state["episodes"] += 1
            state["total_steps"] += n
            window_steps += n
            done_here += 1
            state["recent"].append((n, int(won), ret))
            ep = state["episodes"]
            tb.scalar("episode/return", ret, ep)
            tb.scalar("episode/N", n, ep)
            tb.scalar("episode/won", float(won), ep)
            tb.scalar("agent/epsilon", agent.epsilon, ep)
            if ep % log_every == 0 or ep == total:
                now = time.monotonic()
                sps = window_steps / max(now - window_start, 1e-9)
                window_start, window_steps = now, 0
                recent = np.asarray(state["recent"], dtype=np.float64)
                log(
                    f"episodes {ep}/{total}  meanN100 {recent[:, 0].mean():.1f}  "
                    f"win100 {recent[:, 1].mean():.2f}  ret100 {recent[:, 2].mean():.1f}  "
                    f"eps {agent.epsilon:.3f}  "
                    f"steps/s {sps:.0f}"
                )
                tb.scalar("perf/steps_per_s", sps, ep)
                for group, value in agent.weight_norms().items():
                    tb.scalar(f"weights/{group}", value, ep)
            if ep < total and (ep % every == 0 or time.monotonic() - last_ckpt >= ckpt_seconds):
                save_checkpoint()
            if ep < total:
                over = max_minutes is not None and time.monotonic() - started >= 60 * max_minutes
                if over or (stop_after_episodes is not None and done_here >= stop_after_episodes):
                    interrupted = True
                    save_checkpoint()
                    break
    finally:
        tb.close()
        env.close()

    recent = np.asarray(state["recent"], dtype=np.float64).reshape(-1, 3)
    metrics = {
        "episodes": state["episodes"],
        "total_steps": state["total_steps"],
        "mean_n_last100": float(recent[:, 0].mean()) if len(recent) else None,
        "win_rate_last100": float(recent[:, 1].mean()) if len(recent) else None,
        "mean_return_last100": float(recent[:, 2].mean()) if len(recent) else None,
        "weight_norms": agent.weight_norms(),
    }
    if not interrupted:
        agent.save(run_dir / "final.npz")
    record = {
        "id": rid,
        "state": "interrupted" if interrupted else "completed",
        "name": cfg["name"],
        "agent": cfg["agent"],
        "config_hash": config_hash(cfg),
        "metrics": metrics,
    }
    with (root / "registry.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    log(f"{record['state']}: {json.dumps(metrics)}")
    log_file.close()
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="runner.train", description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    parser.add_argument("--max-minutes", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        run(args.config, resume=args.resume, max_minutes=args.max_minutes)
    except ArtigoEnvError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
