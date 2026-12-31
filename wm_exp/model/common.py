"""Building blocks shared by the model variants.

* ``mlp``: Linear + GELU stack, optionally with a zero-initialized last layer.
* ``CausalTCN``: causal temporal convolutional network. Each residual block applies ``convs_per_block`` dilated
  causal convolutions with left-only padding, so the output at step ``p`` depends only on inputs up to ``p``.
  Dilations default to 1, 2, 4, ...
* ``ContextEncoder``: the TCN encoder (state TCN + action TCN + context MLP + LayerNorm). It is the whole encoder of
  ``tcn_anchor`` and ``longer_history`` and the global slice of ``hybrid``.

Class and attribute names match the trained checkpoints and the compiled pass (onboard/fast_learned_parts.py).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn
import torch.nn.functional as F

__all__ = ["CausalConv1d", "CausalTCN", "ContextEncoder", "TemporalBlock", "mlp"]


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


class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        return self.conv(F.pad(x, (self.padding, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int,
                 convs: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for index in range(convs):
            layers += [CausalConv1d(in_channels if index == 0 else out_channels, out_channels, kernel_size, dilation),
                       nn.GELU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.net(x) + self.residual(x))


class CausalTCN(nn.Module):
    """Maps (B, T, input_dim) to (B, T, channels[-1]) causally."""

    def __init__(self, input_dim: int, channels: Sequence[int], kernel_size: int = 3,
                 dilations: Sequence[int] | None = None, convs_per_block: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        dilations = list(dilations) if dilations is not None else [2 ** i for i in range(len(channels))]
        if len(dilations) != len(channels):
            raise ValueError("one dilation per block is required")
        blocks, previous = [], input_dim
        for width, dilation in zip(channels, dilations):
            blocks.append(TemporalBlock(previous, width, kernel_size, dilation, convs_per_block, dropout))
            previous = width
        self.blocks = nn.Sequential(*blocks)
        self.output_dim = previous
        self.receptive_field = 1 + convs_per_block * (kernel_size - 1) * sum(dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x.transpose(1, 2)).transpose(1, 2)


class ContextEncoder(nn.Module):
    """The TCN encoder: state TCN + action TCN + context MLP + parameter-free LayerNorm .

    The state history (H x D_obs) and the action history (H x D_act) each pass through a causal TCN; their
    features at the last step are concatenated and mapped by the context MLP to one latent vector.
    ``model.branch_norm`` puts a LayerNorm on each branch before the concatenation. There is no camera branch.
    """

    def __init__(self, observation_dim: int, action_dim: int, config: Mapping[str, Any], history: int) -> None:
        super().__init__()
        if config.get("image") is not None:
            raise ValueError("model.image: the camera branch is not part of this bundle")

        def tcn(input_dim: int, spec: Mapping[str, Any]) -> CausalTCN:
            return CausalTCN(input_dim, spec["channels"], spec["kernel_size"], spec["dilations"],
                             spec["convs_per_block"], spec["dropout"])

        self.state_tcn = tcn(observation_dim, config["state_tcn"]) if observation_dim else None
        self.action_tcn = tcn(action_dim, config["action_tcn"])
        self.image_cnn, self.image_tcn, self.frames = None, None, 0   # read by the compiled fast path
        widths = [branch.output_dim for branch in (self.state_tcn, self.action_tcn) if branch is not None]
        self.branch_norms = nn.ModuleList(nn.LayerNorm(width) for width in widths) if config.get("branch_norm") else None
        self.context_mlp = mlp(sum(widths), config["context_mlp"]["hidden"], config["latent_dim"])
        # Parameter-free LayerNorm bounds the latent scale.  SIGReg alone has a
        # flat region at large scales (the characteristic function averages to
        # zero), so an overshoot was not pulled back and training diverged.
        norm = config.get("latent_norm", "layernorm")
        if norm not in ("layernorm", "none"):
            raise ValueError("model.latent_norm must be layernorm or none")
        self.output_norm = (nn.LayerNorm(config["latent_dim"], elementwise_affine=False)
                            if norm == "layernorm" else nn.Identity())
        self.history = int(history)
        self.receptive_field = max(branch.receptive_field for branch in (self.state_tcn, self.action_tcn)
                                   if branch is not None)
        self.chunk = int(config.get("target_chunk", 8192))

    def _sequences(self, observations: torch.Tensor, actions: torch.Tensor) -> list[tuple[CausalTCN, torch.Tensor]]:
        state = [] if self.state_tcn is None else [(self.state_tcn, observations)]
        return state + [(self.action_tcn, actions)]

    def _branches(self, observations: torch.Tensor, actions: torch.Tensor) -> list[torch.Tensor]:
        """Every branch's input to the context MLP for one window (B, H, .)."""
        return self._normalized([branch(sequence)[:, -1] for branch, sequence in self._sequences(observations, actions)])

    def _normalized(self, branches: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.branch_norms is None:
            return branches
        return [norm(branch) for norm, branch in zip(self.branch_norms, branches)]

    def forward(self, observations: torch.Tensor, actions: torch.Tensor,
                images: torch.Tensor | None = None) -> torch.Tensor:
        """Latent Z_t of one history window (B, H, .) -> (B, D)."""
        return self.output_norm(self.context_mlp(torch.cat(self._branches(observations, actions), dim=-1)))

    @torch.no_grad()
    def feature_stds(self, observations: torch.Tensor, actions: torch.Tensor,
                     images: torch.Tensor | None = None) -> dict[str, float]:
        """Spread over the batch of each branch's input to the context MLP (one branch dominating shows here)."""
        names = ([] if self.state_tcn is None else ["state"]) + ["action"]
        return {f"{name}_feature_std": branch.std(dim=0).mean().item()
                for name, branch in zip(names, self._branches(observations, actions))}

    def encode_windows(self, observations: torch.Tensor, actions: torch.Tensor, images: torch.Tensor | None = None,
                       image_index: torch.Tensor | None = None) -> torch.Tensor:
        """Latents of every length-H window of a (B, H + J - 1, .) sequence: (B, J, D).

        Window j covers positions j .. j+H-1, so window 0 is the context and window k is the target for
        horizon k.  When the receptive field fits inside H, one causal pass over the sequence gives exactly these
        TCN features; otherwise each window is encoded separately, in chunks.
        """
        H = self.history
        batch, length = actions.shape[:2]
        windows = length - H + 1
        if self.receptive_field <= H:
            branches = [branch(sequence)[:, H - 1:] for branch, sequence in self._sequences(observations, actions)]
        else:
            branches = []
            for branch, sequence in self._sequences(observations, actions):
                separate = sequence.unfold(1, H, 1).permute(0, 1, 3, 2).reshape(batch * windows, H, -1)
                branches.append(torch.cat([branch(separate[i:i + self.chunk])[:, -1]
                                           for i in range(0, batch * windows, self.chunk)]).reshape(batch, windows, -1))
        return self.output_norm(self.context_mlp(torch.cat(self._normalized(branches), dim=-1)))
