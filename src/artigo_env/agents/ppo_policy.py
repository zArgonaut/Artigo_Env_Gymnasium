"""Per-candidate actor-critic for sb3-contrib ``MaskablePPO`` (SDD 12 §3, DEC-084, LOCAL-SB3-1).

The observation is the candidate dictionary of ``CandidateWrapper``: ``cand_feats`` (K, F),
``global_feats`` (G) and ``cand_mask`` (K). ``PerCandidateExtractor`` applies one shared MLP to
every row of ``cand_feats`` concatenated with ``global_feats`` and returns, flattened:

    [ h_1 .. h_K  (K * d) | critic vector (3 * d) ]

where the critic vector is ``[MLP(global_feats), mean_i h_i, max_i h_i]`` over the valid
candidates. ``PerCandidatePolicy`` keeps SB3's ``MaskableMultiInputActorCriticPolicy`` but
replaces its heads: the logit of candidate ``i`` is a shared linear function of ``h_i`` (so the
policy is permutation-equivariant in the candidate order) and the value is an MLP over the critic
vector. The action mask is applied by SB3's masked categorical distribution as usual.

Importing this module needs the ``rl`` extra (torch, sb3-contrib).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import gymnasium as gym
import torch as th
from sb3_contrib.common.maskable.policies import MaskableMultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

EMBED_DIM = 64
HIDDEN_DIM = 128
CRITIC_DIM = 3 * EMBED_DIM


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class PerCandidateExtractor(BaseFeaturesExtractor):
    """Shared MLP over (candidate row, global features); see the module docstring."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
    ) -> None:
        k, f = cast(tuple[int, int], observation_space["cand_feats"].shape)
        (g,) = cast(tuple[int], observation_space["global_feats"].shape)
        super().__init__(observation_space, features_dim=k * embed_dim + 3 * embed_dim)
        self.k, self.embed_dim = int(k), int(embed_dim)
        self.cand_mlp = _mlp([f + g, hidden_dim, hidden_dim, embed_dim])
        self.global_mlp = _mlp([g, hidden_dim, hidden_dim, embed_dim])

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        feats = observations["cand_feats"]
        glob = observations["global_feats"]
        valid = observations["cand_mask"] > 0.5  # (B, K)
        b, k, _ = feats.shape
        rows = th.cat([feats, glob.unsqueeze(1).expand(b, k, glob.shape[-1])], dim=-1)
        h = th.relu(self.cand_mlp(rows))  # (B, K, d)
        v = valid.unsqueeze(-1)
        count = v.sum(dim=1).clamp(min=1)
        mean = (h * v).sum(dim=1) / count
        peak = h.masked_fill(~v, float("-inf")).max(dim=1).values
        peak = th.where(valid.any(dim=1, keepdim=True), peak, th.zeros_like(peak))
        critic = th.cat([th.relu(self.global_mlp(glob)), mean, peak], dim=-1)
        return th.cat([h.reshape(b, k * self.embed_dim), critic], dim=-1)


class CandidateLogits(nn.Module):
    """Shared linear head over the per-candidate part of the extractor output."""

    def __init__(self, k: int, embed_dim: int) -> None:
        super().__init__()
        self.k, self.embed_dim = k, embed_dim
        self.head = nn.Linear(embed_dim, 1)

    def forward(self, latent: th.Tensor) -> th.Tensor:
        h = latent[:, : self.k * self.embed_dim].reshape(-1, self.k, self.embed_dim)
        return self.head(h).squeeze(-1)  # type: ignore[no-any-return]


class CriticHead(nn.Module):
    """MLP over the critic vector (the last ``3 * embed_dim`` values of the extractor output)."""

    def __init__(self, embed_dim: int, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.size = 3 * embed_dim
        self.net = _mlp([self.size, hidden_dim, 1])

    def forward(self, latent: th.Tensor) -> th.Tensor:
        return self.net(latent[:, -self.size :])  # type: ignore[no-any-return]


class PerCandidatePolicy(MaskableMultiInputActorCriticPolicy):
    """``MaskableMultiInputActorCriticPolicy`` with permutation-equivariant heads."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("net_arch", [])  # heads are built in ``_build``; no shared MLP
        kwargs.setdefault("features_extractor_class", PerCandidateExtractor)
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule: Callable[[float], float]) -> None:
        super()._build(lr_schedule)
        extractor = self.features_extractor
        assert isinstance(extractor, PerCandidateExtractor)
        self.action_net = CandidateLogits(extractor.k, extractor.embed_dim)
        self.value_net = CriticHead(extractor.embed_dim)  # type: ignore[assignment]
        if self.ortho_init:
            self.action_net.apply(lambda m: self.init_weights(m, gain=0.01))
            self.value_net.apply(lambda m: self.init_weights(m, gain=1.0))
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),  # type: ignore[call-arg]
            **self.optimizer_kwargs,
        )
