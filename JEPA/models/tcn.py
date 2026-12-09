'Causal temporal convolutional network (Bai, Kolter, Koltun 2018).'

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

__all__ = ["CausalConv1d", "CausalTCN", "TemporalBlock"]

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
