"""Learning curves of training runs, read from their TensorBoard event files (SDD 14 §7).

Linear runs (``runner/train.py``) log one point per episode: ``episode/N`` and ``episode/won``.
PPO runs (``runner/train_ppo.py``) log rollout aggregates: ``rollout/ep_len_mean`` and
``custom/win_rate`` against environment steps. Both are drawn as moving averages against the
number of environment steps (linear runs: cumulative ``N``), so curves are comparable. Needs the
``rl`` extra (``tensorboard``) and ``matplotlib`` (``analysis``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from artigo_env.core.errors import ArtigoEnvError


def _scalars(run_dir: Path) -> dict[str, tuple[npt.NDArray[Any], npt.NDArray[Any]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    files = sorted(Path(run_dir, "tb").rglob("events.out.tfevents.*"))
    if not files:
        raise ArtigoEnvError(f"no TensorBoard events under {run_dir}/tb")
    out: dict[str, tuple[list[float], list[float]]] = {}
    for file in files:
        acc = EventAccumulator(str(file), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            steps, values = out.setdefault(tag, ([], []))
            for event in acc.Scalars(tag):
                steps.append(float(event.step))
                values.append(float(event.value))
    result = {}
    for tag, (steps, values) in out.items():
        order = np.argsort(steps, kind="stable")
        result[tag] = (np.asarray(steps)[order], np.asarray(values)[order])
    return result


def run_curve(run_dir: Path | str, window: int = 100) -> dict[str, npt.NDArray[np.float64]]:
    """``{"steps", "n", "win"}``: moving averages against environment steps."""
    scalars = _scalars(Path(run_dir))
    if "episode/N" in scalars:
        _, n = scalars["episode/N"]
        _, won = scalars["episode/won"]
        steps = np.cumsum(n)
        kernel = np.ones(min(window, len(n))) / min(window, len(n))
        return {
            "steps": steps[len(kernel) - 1 :],
            "n": np.convolve(n, kernel, mode="valid"),
            "win": np.convolve(won, kernel, mode="valid"),
        }
    if "rollout/ep_len_mean" in scalars:
        steps, n = scalars["rollout/ep_len_mean"]
        win_steps, win = scalars.get("custom/win_rate", (steps, np.zeros_like(steps)))
        k = max(1, min(window // 10, len(win)))
        win_smooth = np.convolve(win, np.ones(k) / k, mode="same")
        return {"steps": steps, "n": n, "win": np.interp(steps, win_steps, win_smooth)}
    raise ArtigoEnvError(f"{run_dir} has neither episode/N nor rollout/ep_len_mean")


def plot_curves(runs: Sequence[tuple[str, Path | str]], out: Path | str, window: int = 100) -> Path:
    """One figure with mean N and win rate against steps for every run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_n, ax_w) = plt.subplots(1, 2, figsize=(11, 4))
    for label, path in runs:
        curve = run_curve(path, window)
        ax_n.plot(curve["steps"] / 1e3, curve["n"], label=label)
        ax_w.plot(curve["steps"] / 1e3, 100 * curve["win"], label=label)
    ax_n.set_title(f"N médio em treino (média móvel de {window} episódios)")
    ax_w.set_title("Vitória em treino %")
    for ax in (ax_n, ax_w):
        ax.set_xlabel("passos de ambiente (mil)")
        ax.grid(alpha=0.3)
    ax_w.legend(fontsize=8)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
