"""Hybrid context encoder: a global TCN latent next to per-part latent blocks.

    z = [ z_global (global_dim) | z_body | z_joint_1 | z_joint_2 | z_gripper+payload ]

* ``z_global``: the TCN encoder (common.ContextEncoder) with ``latent_dim = encoder.global_dim``;
* the part blocks: the split encoder (split_encoder.PartEncoder) with the split readout and
  ``latent_dim - global_dim`` (``group_dims`` may make them uneven), each with its own parameter-free LayerNorm.

The global slice can hold whatever the planner needs; the part blocks add the per-part structure next to it. Every
slice is normalized on its own, so they share one scale. Same interface as the other encoders (forward,
encode_windows, feature_stds, latent_groups, receptive_field, history, frames).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .common import ContextEncoder
from .split_encoder import PartEncoder

__all__ = ["HybridEncoder", "RECIPES"]

# Training recipe: overrides of config/train/base.yaml.
RECIPES = {
    "hybrid": {"overrides": {"model.anchor_head": True, "pretrain.state_anchor.weight": 0.1,
                             "model.encoder.type": "hybrid", "model.encoder.global_dim": 32,
                             "model.encoder.readout": "split", "model.encoder.time_tokens": 1},
               "seeds": [0, 1, 2, 3, 4],
               "about": "global TCN slice (32) + 4 split part blocks (8 each) + state anchor 0.1"},
}


class HybridEncoder(nn.Module):
    def __init__(self, observation_names: Sequence[str], action_names: Sequence[str], config: Mapping[str, Any],
                 history: int) -> None:
        super().__init__()
        latent = int(config["latent_dim"])
        self.global_dim = int(config["encoder"]["global_dim"])
        if not 0 < self.global_dim < latent:
            raise ValueError(f"model.encoder.global_dim must lie strictly between 0 and latent_dim {latent}")
        self.global_encoder = ContextEncoder(len(observation_names), len(action_names),
                                             {**config, "latent_dim": self.global_dim}, history)
        part_config = {**config, "latent_dim": latent - self.global_dim,
                       "encoder": {**config["encoder"], "readout": "split"}}
        self.part_encoder = PartEncoder(observation_names, action_names, part_config, history)
        self.history, self.frames, self.image_cnn = int(history), 0, None
        self.readout_mode = "hybrid"
        self.receptive_field = max(self.global_encoder.receptive_field, self.part_encoder.receptive_field)

    def forward(self, observations: torch.Tensor, actions: torch.Tensor, images: torch.Tensor | None = None) -> torch.Tensor:
        """Latent of one history window (B, H, .) -> (B, D)."""
        return torch.cat((self.global_encoder(observations, actions), self.part_encoder(observations, actions)), dim=-1)

    def encode_windows(self, observations: torch.Tensor, actions: torch.Tensor, images: torch.Tensor | None = None,
                       image_index: torch.Tensor | None = None) -> torch.Tensor:
        """Latents of every length-H window of a (B, H + J - 1, .) sequence: (B, J, D)."""
        return torch.cat((self.global_encoder.encode_windows(observations, actions),
                          self.part_encoder.encode_windows(observations, actions)), dim=-1)

    @torch.no_grad()
    def feature_stds(self, observations: torch.Tensor, actions: torch.Tensor,
                     images: torch.Tensor | None = None) -> dict[str, float]:
        out = {f"global_{k}": v for k, v in self.global_encoder.feature_stds(observations, actions).items()}
        out.update(self.part_encoder.feature_stds(observations, actions))
        return out

    def latent_groups(self) -> list[tuple[str, slice]]:
        """(group, latent slice): the global slice, then the part groups."""
        g = self.global_dim
        return [("global", slice(0, g))] + [(name, slice(g + part.start, g + part.stop))
                                             for name, part in self.part_encoder.latent_groups()]
