'Context/target encoder: state TCN + action TCN + context MLP (PDF, lower panel).'

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .tcn import CausalTCN

__all__ = ["ContextEncoder", "mlp"]

def mlp(input_dim: int, hidden: Sequence[int], output_dim: int, *, zero_last: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_dim
    for width in hidden:
        layers += [nn.Linear(previous, width), nn.GELU()]
        previous = width
    last = nn.Linear(previous, output_dim)
    if zero_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)

class ContextEncoder(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int, config: Mapping[str, Any], history: int) -> None:
        super().__init__()
        state, action = config["state_tcn"], config["action_tcn"]
        self.state_tcn = CausalTCN(observation_dim, state["channels"], state["kernel_size"], state["dilations"],
                                   state["convs_per_block"], state["dropout"])
        self.action_tcn = CausalTCN(action_dim, action["channels"], action["kernel_size"], action["dilations"],
                                    action["convs_per_block"], action["dropout"])
        self.context_mlp = mlp(self.state_tcn.output_dim + self.action_tcn.output_dim,
                               config["context_mlp"]["hidden"], config["latent_dim"])

        norm = config.get("latent_norm", "layernorm")
        if norm not in ("layernorm", "none"):
            raise ValueError("model.latent_norm must be layernorm or none")
        self.output_norm = (nn.LayerNorm(config["latent_dim"], elementwise_affine=False)
                            if norm == "layernorm" else nn.Identity())
        self.history = int(history)
        self.receptive_field = max(self.state_tcn.receptive_field, self.action_tcn.receptive_field)
        self.chunk = int(config.get("target_chunk", 8192))

    def sequence(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Causal latent at every position: (B, T, D)."""
        features = torch.cat((self.state_tcn(observations), self.action_tcn(actions)), dim=-1)
        return self.output_norm(self.context_mlp(features))

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Latent Z_t of one history window (B, H, .) -> (B, D)."""
        features = torch.cat((self.state_tcn(observations)[:, -1], self.action_tcn(actions)[:, -1]), dim=-1)
        return self.output_norm(self.context_mlp(features))

    def encode_windows(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        'Latents of every length-H window of a (B, H + J - 1, .) sequence: (B, J, D).'
        H = self.history
        batch, length = observations.shape[:2]
        windows = length - H + 1
        if self.receptive_field <= H:
            return self.sequence(observations, actions)[:, H - 1:]
        obs_windows = observations.unfold(1, H, 1).permute(0, 1, 3, 2).reshape(batch * windows, H, -1)
        act_windows = actions.unfold(1, H, 1).permute(0, 1, 3, 2).reshape(batch * windows, H, -1)
        latents = [self(obs_windows[i:i + self.chunk], act_windows[i:i + self.chunk])
                   for i in range(0, batch * windows, self.chunk)]
        return torch.cat(latents).reshape(batch, windows, -1)
