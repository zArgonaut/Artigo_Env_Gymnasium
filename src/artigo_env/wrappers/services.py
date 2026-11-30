"""``ServiceObservationWrapper``: adds ``svc/<name>`` observation keys (SDD 11 §1, SDD 10 §2).

Only the declared services are computed (REQ-SVC-003). The context (vocabulary, ruleset length
visibility, ``T_max``) is read from the unwrapped core environment, which wrappers may access.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium import spaces

from artigo_env.core.obsview import ObsView, ServiceContext
from artigo_env.services.catalog import CurveService, make_service

SERVICE_PREFIX = "svc/"


class ServiceObservationWrapper(gym.Wrapper[Any, Any, Any, Any]):
    def __init__(
        self,
        env: gym.Env[Any, Any],
        services: Sequence[str],
        knowledge: Any | None = None,
        knowledge_dir: str | Path | None = None,
    ) -> None:
        super().__init__(env)
        names = list(services)
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate services in {names}")
        core: Any = env.unwrapped
        directory = Path(knowledge_dir) if knowledge_dir is not None else None
        if directory is None and knowledge is not None:
            path = getattr(knowledge, "path", None)
            directory = Path(path) if path is not None else None
        self.context = ServiceContext(
            vocab=core._require_vocab(),
            knowledge=knowledge,
            knowledge_dir=directory,
            lengths_visible=str(core.ruleset.lengths_visible),
            t_max=int(core.max_steps),
        )
        self.service_names = tuple(names)
        self.services: dict[str, CurveService] = {n: make_service(n) for n in names}
        base = env.observation_space
        assert isinstance(base, spaces.Dict)
        extra = {SERVICE_PREFIX + n: s.output_space(self.context) for n, s in self.services.items()}
        self.observation_space = spaces.Dict({**base.spaces, **extra})

    def _augment(
        self, obs: Mapping[str, Any], info: Mapping[str, Any], *, reset: bool
    ) -> dict[str, Any]:
        view = ObsView.from_obs(obs, info)
        out = dict(obs)
        for name, service in self.services.items():
            if reset:
                service.reset(view, self.context)
            out[SERVICE_PREFIX + name] = service.compute(view, self.context)
        return out

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        return self._augment(obs, info, reset=True), info

    def step(self, action: Any) -> tuple[dict[str, Any], Any, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._augment(obs, info, reset=False), reward, terminated, truncated, info

    def action_masks(self) -> npt.NDArray[np.bool_]:
        inner = getattr(self.env, "action_masks", None) or self.env.unwrapped.action_masks  # type: ignore[attr-defined]
        masks: npt.NDArray[np.bool_] = inner()
        return masks
