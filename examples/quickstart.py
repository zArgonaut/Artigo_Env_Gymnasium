"""Run ArtigoEnv-v0 with random legal guesses, in the shape of the Gymnasium quick start.

    uv run python examples/quickstart.py

Uses the demonstration corpus packaged with the library, so no data download is needed.
"""

import sys

import gymnasium as gym
import numpy as np

import artigo_env  # noqa: F401  (registers ArtigoEnv-v0)

sys.stdout.reconfigure(encoding="utf-8")  # the screen uses block characters for hidden words

env = gym.make("ArtigoEnv-v0", render_mode="ansi")
observation, info = env.reset(seed=42)

episodes, guesses = 0, 0
for _ in range(1000):
    # The vocabulary has one action per lemma; the mask removes lemmas already guessed.
    mask = env.unwrapped.action_masks().astype(np.int8)
    action = env.action_space.sample(mask=mask)
    observation, reward, terminated, truncated, info = env.step(action)
    guesses += 1

    if terminated or truncated:
        episodes += 1
        outcome = "won" if terminated else "truncated"
        print(f"episode {episodes}: {outcome} after {guesses} guesses")
        screen = env.render().splitlines()
        print("\n".join(screen[:12]) + "\n")
        guesses = 0
        observation, info = env.reset()

env.close()
