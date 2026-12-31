"""Entry point of the model package: the world model, the registry of variants, and loaders.

Every variant is the same ``LatentWorldModel`` (encoder -> latent z_t, recursive predictor z_(k+1) = g(z_k, a_k));
the variants differ in the encoder, the predictor and the data window:

    variant                  file                    encoder                     predictor       history
    tcn_anchor               tcn_anchor.py           TCN (common.py)             residual MLP    40
    split_encoder            split_encoder.py        per-part TCNs + attention   residual MLP    40
    per_part_predictor_own   per_part_predictor.py   split encoder               per-part MLPs   40
    per_part_predictor_all   per_part_predictor.py   split encoder               per-part MLPs   40
    hybrid                   hybrid.py               TCN slice + part blocks     residual MLP    40
    longer_history           longer_history.py       TCN (common.py)             residual MLP    125

All variants use the state anchor (tcn_anchor.py) in training. ``VARIANTS[name]["overrides"]`` are the training
config overrides relative to config/train/base.yaml; config/train/<name>.yaml holds the merged result.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from . import hybrid, longer_history, per_part_predictor, split_encoder, tcn_anchor
from .common import ContextEncoder
from .hybrid import HybridEncoder
from .predictor import LatentPredictor
from .split_encoder import PartEncoder
from .tcn_anchor import make_anchor_head

__all__ = ["LatentWorldModel", "VARIANTS", "build_model", "load_world_model", "variant_of"]

VARIANTS: dict[str, dict[str, Any]] = {**tcn_anchor.RECIPES, **split_encoder.RECIPES, **per_part_predictor.RECIPES,
                                       **hybrid.RECIPES, **longer_history.RECIPES}


class LatentWorldModel(nn.Module):
    """Context encoder f_theta, target encoder f_phi, and recursive predictor g_phi.

    With ``target_encoder: shared`` (the default) the context encoder itself
    produces the targets under a stop-gradient.  With ``ema`` the target
    encoder is a separate copy updated as an exponential moving average of the
    context encoder and never receives gradients.
    """

    def __init__(self, observation_dim: int, action_dim: int, config: Mapping[str, Any], history: int,
                 image_channels: int = 0, image_frames: int = 0, observation_names=None, action_names=None) -> None:
        super().__init__()
        self.mode = config["target_encoder"]
        kind = (config.get("encoder") or {}).get("type", "tcn")
        if kind in ("parts", "hybrid"):   # structured encoders (split_encoder.py, hybrid.py) need the names
            if observation_names is None or action_names is None:
                raise ValueError("model.encoder.type parts needs the observation and action names")
            if len(observation_names) != observation_dim or len(action_names) != action_dim:
                raise ValueError("observation/action names do not match their dimensions")
            if config.get("image") is not None:
                raise ValueError(f"model.encoder.type {kind} has no image branch")
            self.encoder = (PartEncoder if kind == "parts" else HybridEncoder)(observation_names, action_names,
                                                                                 config, history)
        else:
            if image_channels or image_frames or config.get("image") is not None:
                raise ValueError("camera models are not part of this bundle")
            self.encoder = ContextEncoder(observation_dim, action_dim, config, history)
        self.target_encoder = copy.deepcopy(self.encoder) if self.mode == "ema" else None
        if self.target_encoder is not None:
            self.target_encoder.requires_grad_(False)
        layout = None
        if config["predictor"].get("type") == "parts_mlp":   # per-part predictor: latent blocks = split readout groups
            if kind != "parts" or getattr(self.encoder, "readout_mode", None) != "split" or self.encoder.group_dim is None:
                raise ValueError("model.predictor.type parts_mlp needs model.encoder.type parts with readout split "
                                 "and equal group sizes")
            layout = [(group, self.encoder.parts[self.encoder.names[p]][1]) for p, (group, _) in enumerate(self.encoder.groups)]
        self.predictor = LatentPredictor(config["latent_dim"], action_dim, config["predictor"], layout)
        self.history = int(history)
        self.latent_dim = int(config["latent_dim"])
        # Training-only linear map z_t -> newest normalized observation (pretrain.state_anchor); None by default.
        self.anchor_head = make_anchor_head(self.latent_dim, observation_dim) if config.get("anchor_head") else None
        dropout = config.get("history_dropout") or {}
        self.history_dropout = float(dropout.get("p", 0.0))
        self.history_keep = int(dropout.get("keep", self.history))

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
        anchor = list(self.anchor_head.parameters()) if self.anchor_head is not None else []
        return list(self.encoder.parameters()) + list(self.predictor.parameters()) + anchor

    def context(self, observations: torch.Tensor, actions: torch.Tensor,
                images: torch.Tensor | None = None) -> torch.Tensor:
        """Z_t from the first H positions of a window sequence.

        ``images`` (B, N, C, h, w) are the sample's frames in time order; the first ``encoder.frames`` of them
        belong to the context window.
        """
        H = self.history
        observations, actions = observations[:, :H], actions[:, :H]
        if self.training and self.history_dropout > 0:   # model.history_dropout: blank the older rows of some samples
            drop = torch.rand(observations.shape[0], 1, 1, device=observations.device) < self.history_dropout
            old = torch.arange(H, device=observations.device)[None, :, None] < H - self.history_keep
            observations = observations.masked_fill(drop & old, 0.0)
            actions = actions.masked_fill(drop & old, 0.0)
        return self.encoder(observations, actions, None if images is None else images[:, :self.encoder.frames])

    @torch.no_grad()
    def targets(self, observations: torch.Tensor, actions: torch.Tensor, horizon: int,
                images: torch.Tensor | None = None, image_index: torch.Tensor | None = None) -> torch.Tensor:
        """Target latents Z_{t+0..t+horizon} (B, horizon + 1, D), without gradients.

        ``image_index`` (B, U + 1): position in ``images`` of the last frame of the window for horizon k.
        """
        H = self.history
        return self.target.encode_windows(observations[:, :H + horizon], actions[:, :H + horizon], images,
                                          None if image_index is None else image_index[:, :horizon + 1])

    def rollout(self, start: torch.Tensor, actions: torch.Tensor, horizon: int) -> torch.Tensor:
        """Predicted Z_{t+1..t+horizon} from the future actions a_t..a_{t+horizon-1}."""
        H = self.history
        return self.predictor.rollout(start, actions[:, H:H + horizon])

    def rollout_members(self, start: torch.Tensor, actions: torch.Tensor, horizon: int) -> torch.Tensor:
        """As ``rollout`` but (M, B, horizon, D): each ensemble member's own rollout (M = 1 otherwise).
        Training uses it so that the loss reaches every member, not only their mean."""
        H = self.history
        return self.predictor.rollout_members(start, actions[:, H:H + horizon])


def build_model(model_config: Mapping[str, Any], history: int, observation_names, action_names) -> LatentWorldModel:
    """A fresh (untrained) world model for ``config["model"]`` and the data's channel names."""
    return LatentWorldModel(len(observation_names), len(action_names), model_config, history,
                            observation_names=list(observation_names), action_names=list(action_names))


def load_world_model(checkpoint: str | Path, device: str = "cpu") -> tuple[LatentWorldModel, dict]:
    """Load a pretrain checkpoint (full or slimmed): (model in eval mode, checkpoint metadata)."""
    meta = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    model = build_model(meta["config"]["model"], int(meta["history"]), meta["observation_names"], meta["action_names"])
    model.load_state_dict(meta["model"])
    return model.to(device).eval().requires_grad_(False), meta


def variant_of(config: Mapping[str, Any]) -> str:
    """Name of the shipped variant a resolved training config belongs to (by its overrides)."""
    def get(path):
        node = config
        for key in path.split("."):
            node = node[key]
        return node
    hits = [name for name, v in VARIANTS.items() if all(get(k) == value for k, value in v["overrides"].items())]
    # tcn_anchor's overrides are a subset of every other variant's: prefer the most specific match
    return max(hits, key=lambda n: len(VARIANTS[n]["overrides"])) if hits else "unknown"
