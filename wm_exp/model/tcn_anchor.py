"""TCN encoder + state anchor: the TCN world model with one training-only regularizer.

The encoder and predictor are common.ContextEncoder and predictor.LatentPredictor (``residual_mlp``). During
pretraining a linear head maps the latent to the newest normalized observation and its squared error is added to
the JEPA loss with weight 0.1 (``pretrain.state_anchor.weight``):

    L = L_JEPA + 0.1 * mean((W z_t + b - o_t)^2)

so the latent keeps the current state readable. The head is not used at inference (the planner reads the latent
through the whole-body prober). All other variants use the same anchor.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["RECIPES", "make_anchor_head", "state_anchor_loss"]

# Training recipe: overrides of config/train/base.yaml.
RECIPES = {
    "tcn_anchor": {"overrides": {"model.anchor_head": True, "pretrain.state_anchor.weight": 0.1},
                   "seeds": [0, 1, 2, 3, 4],
                   "about": "TCN encoder + residual MLP predictor, state anchor 0.1"},
}


def make_anchor_head(latent_dim: int, observation_dim: int) -> nn.Linear:
    """z_t -> newest normalized observation (``model.anchor_head: true``); training only."""
    return nn.Linear(latent_dim, observation_dim)


def state_anchor_loss(anchor_head: nn.Linear, latent: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    """Mean squared error of the anchor head's reading of z_t against the newest normalized observation."""
    return torch.mean(torch.square(anchor_head(latent) - current))
