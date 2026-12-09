'JEPA latent prediction loss and the SIGReg anti-collapse regularizer.'

from __future__ import annotations

import torch
from torch import nn

__all__ = ["SIGReg", "latent_prediction_loss"]

def latent_prediction_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error over horizon, batch, and latent dimensions."""
    return torch.mean(torch.square(predicted - target.detach()))

class SIGReg(nn.Module):
    def __init__(self, projections: int = 128, knots: int = 17, t_max: float = 3.0) -> None:
        super().__init__()
        t = torch.linspace(0.0, float(t_max), int(knots))
        step = float(t_max) / (int(knots) - 1)
        trapezoid = torch.full((int(knots),), step)
        trapezoid[0] = trapezoid[-1] = step / 2
        gaussian = torch.exp(-0.5 * t * t)
        self.projections = int(projections)
        self.register_buffer("t", t)
        self.register_buffer("weights", 2.0 * trapezoid * gaussian)   # x2: the integrand is even
        self.register_buffer("reference", gaussian)                    # characteristic function of N(0, 1)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        'Mean statistic over groups and projections.'
        if embeddings.dim() == 2:
            embeddings = embeddings.unsqueeze(0)
        dimension = embeddings.shape[-1]
        directions = torch.randn(dimension, self.projections, device=embeddings.device, dtype=embeddings.dtype)
        directions = directions / directions.norm(dim=0, keepdim=True)
        projected = embeddings @ directions                               # (G, N, M)
        phase = projected.unsqueeze(-1) * self.t                           # (G, N, M, K)
        real = torch.cos(phase).mean(dim=1)                                # (G, M, K)
        imaginary = torch.sin(phase).mean(dim=1)
        discrepancy = torch.square(real - self.reference) + torch.square(imaginary)
        return (discrepancy @ self.weights).mean()
