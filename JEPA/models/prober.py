'Prober: frozen latent -> physical state (stage two, "frozen latent space").'

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from .encoder import mlp

__all__ = ["Prober"]

class Prober(nn.Module):
    def __init__(self, latent_dim: int, output_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        self.net = mlp(latent_dim, hidden, output_dim)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)
