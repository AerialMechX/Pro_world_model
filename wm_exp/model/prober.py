"""Training-time prober: frozen latent -> physical state (stage two of ``python -m training.train full``).

Only used to score a trained world model (heading-frame displacement and velocity, tilt, yaw change, body rates,
joints). The planner uses the base repository's whole-body prober instead (trained with
``onboard/wm_planner.py train-prober``).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from .common import mlp

__all__ = ["Prober"]


class Prober(nn.Module):
    def __init__(self, latent_dim: int, output_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        self.net = mlp(latent_dim, hidden, output_dim)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)
