# ArtigoEnv

A [Gymnasium](https://gymnasium.farama.org/) environment that reproduces, offline, the Portuguese
word-reveal game [artigo.app](https://artigo.app/): an encyclopedia-style article is shown with
every content word hidden, each guess reveals all occurrences of that word, and the episode ends
when every content word of the **title** is revealed. The goal is to do it in as few guesses as
possible.

ArtigoEnv is a research platform for Reinforcement Learning (UFRRJ, 2026.2). The environment
class is `ArtigoCoreEnv` (`src/artigo_env/envs/core_env.py`), a `gymnasium.Env` with `__init__`,
`reset`, `step`, `render`, `close` and `action_masks`. The section [Status](#status) has the
final results.

| | |
|---|---|
| Environment id | `ArtigoEnv-v0` |
| Action space | `Discrete(\|V\|)` — one action per lemma of a fixed vocabulary, with an action mask |
| Observation space | `Dict` of fixed-shape integer arrays (see below) |
| Reward | `-1` for every counted guess, `0` otherwise |
| Termination | every content word of the title is revealed |
| Truncation | 400 steps |

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone https://github.com/zArgonaut/Artigo_Env_Gynmasium.git
cd Artigo_Env_Gynmasium
uv sync
```

Nothing is downloaded at install time. A small demonstration corpus (30 synthetic articles
written for this project) ships inside the package, so the environment works right away.

## Quick start

The loop below has the shape of the quick start on the Gymnasium home page. It is also in
[`examples/quickstart.py`](examples/quickstart.py):

```bash
uv run python examples/quickstart.py
```

```python
import gymnasium as gym
import numpy as np

import artigo_env  # registers ArtigoEnv-v0

env = gym.make("ArtigoEnv-v0", render_mode="ansi")
observation, info = env.reset(seed=42)

for _ in range(1000):
    mask = env.unwrapped.action_masks().astype(np.int8)  # 0 for lemmas already guessed
    action = env.action_space.sample(mask=mask)
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        print(env.render())
        observation, info = env.reset()

env.close()
```

A random guesser almost never reveals a title within 400 guesses; the reference and learning
agents in [Wrappers, agents and training](#wrappers-agents-and-training) do better.

To play as a human in the terminal:

```bash
uv run artigo-env play --title "Rio Taquirama" --text-file my_article.txt --ruleset no-grouping
```

## The game

- A **token** is a maximal run of letters and digits; hyphens, apostrophes and punctuation
  separate tokens and are never hidden.
- **Stopwords** (a fixed list of 227 function words) are visible from the start and guessing one
  does not count.
- A guess is lower-cased and stripped of everything that is not a letter or a digit, then mapped
  to a **lemma**: guessing `anos` also reveals `ano`; guessing `nasceu` reveals `nascer`,
  `nasceram`, `nascido`.
- A **numeric** guess is searched as a substring of every token that contains a digit and reveals
  only the matching characters (`1` reveals the first character of `1822`).
- A guess with no occurrence still counts; repeating a guess does not.

## Observation

`L` is the maximum body length of the corpus build, read from the build manifest (`l_max`: 1,024 for the packaged demo, 26,624 for the real corpora, measured on W-test and W-val; 16,384 for builds without the key), `Tt = 32` title tokens, `T = 400` steps.

| Key | Shape | Content |
|---|---|---|
| `body_lemma`, `title_lemma` | `(L,)`, `(Tt,)` | `-3` padding, `-2` hidden, `-1` visible but outside the vocabulary, `0..\|V\|-1` lemma id, `\|V\|..` stopword |
| `body_form`, `title_form` | `(L,)`, `(Tt,)` | same coding with ids of the form vocabulary |
| `body_length`, `title_length` | `(L,)`, `(Tt,)` | length in characters; `0` for padding and for hidden tokens when the ruleset hides lengths |
| `body_flags`, `title_flags` | `(L,)`, `(Tt,)` | bit 0 header, bit 1 paragraph break, bit 2 partly revealed, bit 3 stopword, bit 4 visible, bit 5 inside parentheses (title) |
| `n_tokens` | `(2,)` | number of body and title tokens |
| `history` | `(T, 3)` | per guess: action id, number of occurrences, outcome code |
| `step` | `(1,)` | guesses made so far |

Nothing about hidden words reaches the observation, the action mask or `info`. `info` only carries
the outcome of the last guess, the title progress, non-numeric screen data and configuration
identifiers. Full episode data (the article and the trajectory) is available through
`env.unwrapped.episode_record()` **after** the episode ends, for evaluation code only.

## Starting state

`reset(seed=...)` draws an article from the scenario (the packaged demo by default). Every content
word of the title and the body starts hidden; stopwords, punctuation and, under the `canonical`
ruleset, the length of every hidden word are visible from step 0 (the original game shows a
length when the player clicks a hidden word). The history is empty and the mask allows every lemma
of the vocabulary.

## Rewards

The core environment gives `-1` for every counted guess (hit or miss) and `0` for guesses that do
not count, so the return of an episode is minus the number of guesses. Shaped and heuristic
rewards are opt-in wrappers (see [Wrappers, agents and training](#wrappers-agents-and-training));
evaluation always compares agents by the number of guesses, never by the training reward.

## Episode end

- **Termination**: every content word of the title is revealed (a win).
- **Truncation**: 400 counted guesses (`max_steps`).

## Arguments

```python
gym.make("ArtigoEnv-v0", corpus="demo", ruleset="canonical", scenario="demo", render_mode=None)
```

| Argument | Default | Meaning |
|---|---|---|
| `corpus` | packaged demo | corpus build id or path (real builds live under `ARTIGO_DATA_ROOT`) |
| `ruleset` | `"canonical"` | rules preset (table below) or a `Ruleset` object |
| `scenario` | `"demo"` | which articles are drawn: `demo`, `train-default`, `eval-w-val`, `eval-w-test`, ... |
| `vocab` | the build's | action vocabulary build |
| `render_mode` | `None` | `"ansi"` returns the screen as text |
| `mask_noops` | `True` | the mask removes repeated guesses |
| `mask_in_info` | `False` | also put the mask in `info["action_mask"]` |
| `max_steps` | `400` | truncation limit |
| `worker_index`, `num_workers` | `0`, `1` | disjoint article streams for vectorized training |

## Rules and scenarios

Rules are declarative **rulesets**; each lever is a registered component.

| Preset | Difference from `canonical` |
|---|---|
| `canonical` | the rules of the original game, with the open lemmatizer |
| `no-grouping` | no lemmatization: each form is its own guess |
| `no-lengths` | hidden words do not show their length |
| `strict-noops` | stopword and repeated guesses count |
| `hard` | the three above together |

Scenarios choose which articles are drawn: `demo`, `train-default`, `train-curriculum`,
`eval-w-val`, `eval-w-test`, `eval-ext-val`. Training scenarios sample without replacement inside
an epoch and are reproducible from the seed.

```python
env = gym.make("ArtigoEnv-v0", corpus="demo", ruleset="no-lengths", scenario="demo")
```

## Corpora

Real corpora are built locally from sources declared in `src/artigo_env/assets/sources.yaml`;
no corpus text is redistributed with this repository. Set `ARTIGO_DATA_ROOT` (copy `.env.example`
to `.env`) and use the command line:

```bash
uv run --env-file .env artigo-env data fetch <source>          # download with SHA-256 check
uv run --env-file .env artigo-env data build configs/corpus/<name>.yaml
uv run --env-file .env artigo-env data report <build_id>
uv run --env-file .env artigo-env vocab build --corpus <build_id> --ruleset canonical
```

The build pipeline filters by origin, normalizes text, keeps only playable documents (title with
one to six content words, all of them present in the body), removes anything that overlaps the
evaluation set (titles, shared 13-grams, near duplicates), deduplicates and compiles the result
into memory-mapped arrays. Builds are reproducible byte for byte.

By default the vocabulary comes from the training partition, which holds only the playable
documents. A corpus config with `vocab_counts: true` (as `ccnews-v1`) also stores word counts over
every ingested text, and `vocab build --counts all` uses them so that rare words and proper names
enter the vocabulary (`freq` stays training-only; `all_freq.npy` holds the all-texts frequency).

The evaluation set comes from Portuguese Wikipedia; training text never does.

## Wrappers, agents and training

The core environment acts on the whole vocabulary. The `artigo_env.wrappers` layer adds:

- `RewardComposer`: the base reward plus configurable terms (potential-based shaping that keeps the
  optimal policy, and heuristic terms), presets `R0`–`R7`; `info["reward_components"]` every step.
- `ServiceObservationWrapper`: curves computed from the screen alone (`svc/<name>` keys), such as
  the observed Zipf spectrum, hidden gap lengths and `context_c1`, the probability of each word
  given the visible neighbours of every gap (counted on the training corpus).
- `CandidateWrapper`: `Discrete(K)` over K = 64 candidates per step proposed by six generators
  (frequency, context, length, title, expected count, exploration), each described by 17 features,
  with a candidate action mask; `SummaryView` gives a fixed vector instead.

Agents (`artigo_env.agents.make_agent`): `a0` random by frequency, `a1` greedy by frequency, `a2`
deductive, `a2c` deductive with `context_c1`, `a2k` the same restricted to the candidates; learners
over the candidates: `a3`/`a3ucb` linear contextual bandits (epsilon-greedy, LinUCB), `a4` Monte
Carlo control, `a5s`/`a5q` SARSA and Q-learning with linear function approximation, and `a6`
MaskablePPO with a per-candidate shared encoder (extra `rl`).

```bash
uv sync --extra rl --extra analysis
uv run python -m runner.train --config configs/train/a5-sarsa.yaml       # A3-A5 (--resume)
uv run python -m runner.train_ppo --config configs/train/a6-ppo.yaml     # A6 (--resume)
uv run artigo-env eval --agent a5s --param weights=<run>/final.npz --corpus <W build> --scenario eval-w-val
uv run artigo-env report --run a2c=<eval dir> --run a5s=<eval dir> --out report/
```

Training runs write checkpoints atomically, resume where they stopped and log to TensorBoard
under `ARTIGO_DATA_ROOT/runs/`. `report` writes agent cards, a paired comparison (Wilcoxon
signed-rank with Holm correction and bootstrap intervals, by article) and figures, all read from
the evaluation Parquet files.

## Tests

```bash
uv run pytest -m fast        # quick suite, no network or local data needed
uv run pytest -m slow        # browser, subprocess and multi-process tests
uv run ruff check . && uv run mypy && uv run lint-imports
```

The suite covers the game rules, determinism, the Gymnasium contract (`check_env` on every
ruleset preset) and leakage: permutation tests check that two articles differing only in hidden
words produce identical observations, masks and `info`.

## Repository layout

```
src/artigo_env/   core, text, engine, corpus, scenarios, services, envs, wrappers, agents,
                  evaluation, analysis, cli (+ assets/ with packaged data)
runner/           training runners (never imported by the package)
configs/          corpus build and training configurations
tools/            recorder and calibration, lemmatizer tables, evaluation-set snapshot, demo build
tests/            unit, contract, determinism, leakage, fidelity, integration
```

Layers only import layers to their left: `core → text → engine → {corpus | scenarios} → services →
envs → wrappers → agents → evaluation → analysis`. The contract is checked on every commit.

## Status

Implementation closed on 3 December 2026. Working: text core and lemmatizers, game engine and
rulesets, corpus pipeline and compiled store, scenarios, action vocabulary, `ArtigoEnv-v0`,
terminal play, observation services, reward and candidate wrappers, reference and learning
agents, training runners with resume, evaluation harness, paired reports and a one-command
self-test (`artigo-env selftest`).

Results on the held-out Wikipedia test set (962 playable articles, limit of 400 guesses, paired
by article; lower mean N is better):

| Agent | Mean N | Win rate |
|---|---|---|
| A0 random by frequency | 397.5 | 1.5% |
| A1 greedy by frequency | 393.0 | 3.6% |
| A2 deductive | 381.7 | 9.5% |
| Uniform choice among the 64 candidates | 379.8 | 10.2% |
| A2c deductive with `context_c1` | 365.5 | 13.7% |
| A5 SARSA (linear, A2c start, R4) | 363.9 | 13.6% |
| A3 LinUCB (from zero weights, title reward) | 362.8 | 16.3% |
| A6 MaskablePPO (from scratch) | 363.1 | 17.2% |
| A2c with the `zipf` candidate features, K = 256 | 354.8 | 19.4% |

The learners trained from zero weights beat uniform choice among the same candidates by 11 to 17
guesses (Wilcoxon, Holm-corrected p < 1e-12); MaskablePPO beats A2c on win rate (p = 0.0055).
The Monte Carlo learner (A4) did not learn. Vectorized throughput is 699 steps/s with 8
processes (target 1,000 not met; the bottleneck is the second pipe round trip for the masks).

Not implemented: a free-text environment, synthetic articles and a graphical interface.

## Version history

- `v0`: initial version (December 2026).

## License

Code: MIT. Lexical resources derived from third parties are listed in `THIRD_PARTY_NOTICES.md`.
Data sources keep their own licenses and are never redistributed.
