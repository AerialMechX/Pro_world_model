'Recursive latent predictor g_phi (PDF, upper panel).'

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from .encoder import mlp

__all__ = ["LatentPredictor", "PREDICTOR_TYPES"]

PREDICTOR_TYPES = ("residual_mlp", "gru", "gru_latent")

class LatentPredictor(nn.Module):
    def __init__(self, latent_dim: int, action_dim: int, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.kind = config.get("type", "residual_mlp")
        if self.kind not in PREDICTOR_TYPES:
            raise ValueError(f"model.predictor.type must be one of {PREDICTOR_TYPES}, got {self.kind!r}")
        embedding = int(config["action_embedding"])
        self.action_embedding = nn.Sequential(nn.Linear(action_dim, embedding), nn.GELU())
        if self.kind == "residual_mlp":
            self.delta = mlp(latent_dim + embedding, config["hidden"], latent_dim, zero_last=True)
        elif self.kind == "gru":
            hidden = int(config.get("gru_hidden", 128))
            self.initial = nn.Linear(latent_dim, hidden)
            self.cell = nn.GRUCell(latent_dim + embedding, hidden)
            self.readout = nn.Linear(hidden, latent_dim)
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)
        else:
            self.cell = nn.GRUCell(embedding, latent_dim)
            with torch.no_grad():   # PyTorch gate order (reset, update, new): h' = (1 - u) n + u h
                self.cell.bias_ih[latent_dim:2 * latent_dim].fill_(float(config.get("gru_update_bias", 3.0)))

        norm = config.get("output_norm", "none")
        if norm not in ("layernorm", "none"):
            raise ValueError("model.predictor.output_norm must be layernorm or none")
        self.output_norm = nn.LayerNorm(latent_dim, elementwise_affine=False) if norm == "layernorm" else nn.Identity()

    def initial_state(self, latent: torch.Tensor) -> torch.Tensor | None:
        """Hidden memory for a rollout starting at ``latent`` (``gru`` only)."""
        return torch.tanh(self.initial(latent)) if self.kind == "gru" else None

    def advance(self, latent: torch.Tensor, action: torch.Tensor,
                hidden: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """One step: ``(Z_k, a_k, h_k) -> (Z_{k+1}, h_{k+1})``."""
        embedded = self.action_embedding(action)
        if self.kind == "residual_mlp":
            return self.output_norm(latent + self.delta(torch.cat((latent, embedded), dim=-1))), None
        if self.kind == "gru":
            hidden = self.cell(torch.cat((latent, embedded), dim=-1), hidden)
            return self.output_norm(latent + self.readout(hidden)), hidden
        return self.output_norm(self.cell(embedded, latent)), None

    def step(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """One step from an encoded latent (``gru``: a fresh memory from that latent)."""
        return self.advance(latent, action, self.initial_state(latent))[0]

    def rollout(self, latent: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """(B, D) start and (B, U, D_act) actions -> (B, U, D) predicted latents."""
        hidden = self.initial_state(latent)
        predictions = []
        for index in range(actions.shape[1]):
            latent, hidden = self.advance(latent, actions[:, index], hidden)
            predictions.append(latent)
        return torch.stack(predictions, dim=1)
