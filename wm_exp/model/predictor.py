"""Recursive latent predictor g_phi: Z_(k+1) = step(Z_k, a_k), rolled out over the planning horizon.

Two step types:

``residual_mlp`` (default)
    ``Z_(k+1) = norm(Z_k + f([Z_k, e(a_k)]))`` with a shared action embedding e; the last layer of f is
    zero-initialized, so training starts from the persistence forecast. Used by tcn_anchor, split_encoder, hybrid,
    longer_history.
``parts_mlp``
    The per-part predictor (per_part_predictor.py) for the split encoder.

``output_norm: layernorm`` keeps every predicted latent on the encoder's parameter-free LayerNorm manifold.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from .common import mlp
from .per_part_predictor import PARTS_DEFAULTS, PartsStep, _BlockNorm

__all__ = ["LatentPredictor", "PREDICTOR_TYPES"]

PREDICTOR_TYPES = ("residual_mlp", "parts_mlp")


class LatentPredictor(nn.Module):
    def __init__(self, latent_dim: int, action_dim: int, config: Mapping[str, Any], layout=None) -> None:
        """``layout`` (``parts_mlp`` only): [(block name, action column indices), ...] in latent block order."""
        super().__init__()
        self.kind = config.get("type", "residual_mlp")
        if self.kind not in PREDICTOR_TYPES:
            raise ValueError(f"model.predictor.type must be one of {PREDICTOR_TYPES} in this bundle, got {self.kind!r}")
        embedding = int(config["action_embedding"])
        if self.kind == "parts_mlp":   # own per-part command embeddings instead of the shared one
            if layout is None:
                raise ValueError("model.predictor.type parts_mlp needs the parts encoder with the split readout")
            self.action_embedding = None
            self.delta = PartsStep(latent_dim, action_dim, layout, {**PARTS_DEFAULTS, **(config.get("parts") or {})})
        else:
            self.action_embedding = nn.Sequential(nn.Linear(action_dim, embedding), nn.GELU())
            self.delta = mlp(latent_dim + embedding, config["hidden"], latent_dim, zero_last=True)
        norm = config.get("output_norm", "none")
        if norm not in ("layernorm", "none"):
            raise ValueError("model.predictor.output_norm must be layernorm or none")
        self.output_norm = nn.LayerNorm(latent_dim, elementwise_affine=False) if norm == "layernorm" else nn.Identity()
        if self.kind == "parts_mlp" and norm == "layernorm":   # per block, like the split readout's targets
            self.output_norm = _BlockNorm(self.delta.parts, self.delta.block)

    def advance(self, latent: torch.Tensor, action: torch.Tensor, hidden=None) -> tuple[torch.Tensor, None]:
        """One step: ``(Z_k, a_k) -> (Z_(k+1), None)`` (the second value is an unused recurrent state)."""
        if self.kind == "parts_mlp":
            return self.output_norm(self.delta(latent, action)), None
        embedded = self.action_embedding(action)
        return self.output_norm(latent + self.delta(torch.cat((latent, embedded), dim=-1))), None

    def initial_state(self, latent: torch.Tensor) -> None:
        return None

    def step(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """One step from an encoded latent."""
        return self.advance(latent, action)[0]

    def rollout_members(self, latent: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """(B, D) start and (B, U, D_act) actions -> (1, B, U, D) (one member)."""
        predictions = []
        for index in range(actions.shape[1]):
            latent = self.advance(latent, actions[:, index])[0]
            predictions.append(latent)
        return torch.stack(predictions, dim=-2).unsqueeze(0)

    def rollout(self, latent: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """(B, D) start and (B, U, D_act) actions -> (B, U, D) predicted latents."""
        return self.rollout_members(latent, actions).mean(0)
