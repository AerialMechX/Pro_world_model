"""The JEPA latent world model: context encoder, target encoder, predictor."""

from __future__ import annotations

import copy
from typing import Any, Mapping

import torch
from torch import nn

from .encoder import ContextEncoder
from .predictor import LatentPredictor

__all__ = ["LatentWorldModel"]

class LatentWorldModel(nn.Module):
    'Context encoder f_theta, target encoder f_phi, and recursive predictor g_phi.'

    def __init__(self, observation_dim: int, action_dim: int, config: Mapping[str, Any], history: int) -> None:
        super().__init__()
        self.mode = config["target_encoder"]
        self.encoder = ContextEncoder(observation_dim, action_dim, config, history)
        self.target_encoder = copy.deepcopy(self.encoder) if self.mode == "ema" else None
        if self.target_encoder is not None:
            self.target_encoder.requires_grad_(False)
        self.predictor = LatentPredictor(config["latent_dim"], action_dim, config["predictor"])
        self.history = int(history)
        self.latent_dim = int(config["latent_dim"])

    @property
    def target(self) -> ContextEncoder:
        return self.target_encoder if self.target_encoder is not None else self.encoder

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        if self.target_encoder is None:
            return
        for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            target.mul_(momentum).add_(online.detach(), alpha=1.0 - momentum)
        for target, online in zip(self.target_encoder.buffers(), self.encoder.buffers()):
            target.copy_(online)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.encoder.parameters()) + list(self.predictor.parameters())

    def context(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Z_t from the first H positions of a window sequence."""
        H = self.history
        return self.encoder(observations[:, :H], actions[:, :H])

    @torch.no_grad()
    def targets(self, observations: torch.Tensor, actions: torch.Tensor, horizon: int) -> torch.Tensor:
        """Target latents Z_{t+0..t+horizon} (B, horizon + 1, D), without gradients."""
        H = self.history
        return self.target.encode_windows(observations[:, :H + horizon], actions[:, :H + horizon])

    def rollout(self, start: torch.Tensor, actions: torch.Tensor, horizon: int) -> torch.Tensor:
        """Predicted Z_{t+1..t+horizon} from the future actions a_t..a_{t+horizon-1}."""
        H = self.history
        return self.predictor.rollout(start, actions[:, H:H + horizon])
