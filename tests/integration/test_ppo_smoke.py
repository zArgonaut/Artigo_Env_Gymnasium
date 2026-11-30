"""REQ-WRP-001 smoke: MaskablePPO + SubprocVecEnv over the candidate stack, then evaluation."""

from __future__ import annotations

import functools

import pytest

pytest.importorskip("sb3_contrib")

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from artigo_env.agents.ppo_policy import PerCandidatePolicy  # noqa: E402
from artigo_env.agents.sb3 import make_sb3_agent  # noqa: E402
from artigo_env.core.vocab import Vocabulary  # noqa: E402
from artigo_env.corpus.store import CorpusStore  # noqa: E402
from artigo_env.engine.rulesets import get_ruleset  # noqa: E402
from artigo_env.envs import ArtigoCoreEnv  # noqa: E402
from artigo_env.envs.core_env import resolve_corpus, resolve_vocab  # noqa: E402
from artigo_env.evaluation.harness import evaluate  # noqa: E402
from artigo_env.services.knowledge import KnowledgeStore, find_knowledge  # noqa: E402
from runner.train_ppo import DEFAULTS, make_env  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.mark.req("REQ-WRP-001", "REQ-AGT-005")
def test_maskable_ppo_smoke_and_evaluation(tmp_path):
    cfg = {
        **DEFAULTS,
        "name": "smoke",
        "corpus": "demo",
        "scenario": "demo",
        "reward_preset": "R0",
        "n_envs": 4,
    }
    venv = SubprocVecEnv([functools.partial(make_env, cfg, i) for i in range(4)], "spawn")
    try:
        venv.seed(0)
        model = MaskablePPO(
            PerCandidatePolicy, venv, n_steps=128, batch_size=256, n_epochs=2, device="cpu", seed=0
        )
        model.learn(2048)
        assert model.num_timesteps >= 2048
        model.save(tmp_path / "model.zip")
    finally:
        venv.close()

    ruleset = get_ruleset("canonical")
    with CorpusStore.open(resolve_corpus("demo")) as store:
        build_id = store.build_id
    with Vocabulary.open(resolve_vocab(None, "demo", build_id, ruleset)) as vocab:
        knowledge = KnowledgeStore.open(find_knowledge(vocab.vocab_id), vocab=vocab)
        agent = make_sb3_agent(tmp_path / "model.zip", vocab, knowledge, ruleset, seed=0)
        result = evaluate(
            agent,
            lambda: ArtigoCoreEnv(corpus="demo", scenario="demo", ruleset=ruleset),
            "demo",
            [0],
            limit=1,
            out_dir=tmp_path / "eval",
        )
    assert len(result.episodes) == 1
