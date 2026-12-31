"""JEPA latent prediction loss and the SIGReg anti-collapse regularizer.

SIGReg (LeJEPA; used by SkyJEPA) pushes embeddings toward an isotropic
standard Gaussian.  Embeddings are projected on random unit directions, and for
each 1-D projection the empirical characteristic function is compared with
that of N(0, 1) (the Epps-Pulley statistic)::

    T = integral w(t) |mean_b exp(i t h_b) - exp(-t^2/2)|^2 dt,  w(t) = exp(-t^2/2)

evaluated with the trapezoid rule on ``knots`` points in ``[0, t_max]`` (the
integrand is even).  Unlike the published statistic, this value is *not*
multiplied by the number of samples, so the weight does not change with the
batch size.  SkyJEPA's ``lambda = 0.02`` at batch 2048 corresponds to a weight
of about ``0.02 * 2048 = 41`` here.  Reference values: about ``1.06 / N`` for
N Gaussian samples and about 0.41 for fully collapsed embeddings.
"""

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
        """Mean statistic over groups and projections.

        ``embeddings`` is (N, D) or (G, N, D); each group of N samples (one rollout step
        across the batch) is tested separately.
        """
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
