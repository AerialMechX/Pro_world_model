"""Per-part predictor (``model.predictor.type: parts_mlp``).

Needs the split encoder (split_encoder.py, ``readout: split``): the latent is P blocks of ``latent_dim / P`` (body,
joint_1, joint_2, gripper+payload), and the predictor keeps that structure. Per step, for every block k:

* ``e_k = GELU(W_k (a ⊙ mask_k) + b_k)``: the command embedding of its own part's channels (body: rates + thrust;
  joint i: joint i goal; gripper: gripper command), or of all channels with ``parts.actions: all``;
* ``m_k = mean_{j != k} phi([z_j, c_j, z_k, c_k])``: a message from every other block (one shared edge MLP phi and a
  learned code c per part);
* ``z_k' = LN_k(z_k + f_k([z_k, e_k, m_k]))``: an own MLP per part (``EnsembleMLP`` with one member per part), last
  layer zero-initialized, so it starts as persistence. LN_k is the per-block parameter-free LayerNorm (``_BlockNorm``).

A part's command reaches the other parts only through the messages, one step later. Used by predictor.py.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from .common import mlp

__all__ = ["EnsembleMLP", "PARTS_DEFAULTS", "PartsStep", "RECIPES"]

# model.predictor.parts (parts_mlp only): sizes of the per-part MLPs, command embeddings, messages and part codes.
PARTS_DEFAULTS = {"hidden": [128, 128], "action_embedding": 16, "message": 32, "message_hidden": [64],
                  "code": 8, "actions": "own"}

_SPLIT = {"model.anchor_head": True, "pretrain.state_anchor.weight": 0.1, "model.encoder.type": "parts",
          "model.encoder.readout": "split", "model.encoder.time_tokens": 1, "model.predictor.type": "parts_mlp"}
# Training recipes: overrides of config/train/base.yaml.
RECIPES = {
    "per_part_predictor_own": {"overrides": {**_SPLIT, "model.predictor.parts.actions": "own"}, "seeds": [0, 1],
                               "about": "split encoder + per-part predictor, each part sees only its own commands"},
    "per_part_predictor_all": {"overrides": {**_SPLIT, "model.predictor.parts.actions": "all"}, "seeds": [0, 1],
                               "about": "split encoder + per-part predictor, each part sees all commands"},
}


class EnsembleMLP(nn.Module):
    """``members`` independent MLPs with batched weights: (M, B, in) -> (M, B, out); GELU between layers."""

    def __init__(self, members: int, input_dim: int, hidden, output_dim: int) -> None:
        super().__init__()
        widths = [input_dim, *hidden, output_dim]
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        for index, (fan_in, fan_out) in enumerate(zip(widths, widths[1:])):
            bound = 1.0 / fan_in ** 0.5
            last = index == len(widths) - 2
            weight = torch.zeros(members, fan_in, fan_out) if last else torch.empty(members, fan_in, fan_out).uniform_(-bound, bound)
            bias = torch.zeros(members, 1, fan_out) if last else torch.empty(members, 1, fan_out).uniform_(-bound, bound)
            self.weights.append(nn.Parameter(weight))
            self.biases.append(nn.Parameter(bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(bias, x, weight)
            if index < len(self.weights) - 1:
                x = nn.functional.gelu(x)
        return x


class PartsStep(nn.Module):
    """One ``parts_mlp`` step without the output norm: (B, P*d) latent, (B, A) action -> (B, P*d) new latent."""

    def __init__(self, latent_dim: int, action_dim: int, layout, spec: Mapping[str, Any]) -> None:
        super().__init__()
        self.parts = len(layout)
        if self.parts < 2 or latent_dim % self.parts:
            raise ValueError(f"parts_mlp: latent_dim {latent_dim} must split into the {self.parts} part blocks")
        self.block = latent_dim // self.parts
        if spec["actions"] not in ("own", "all"):
            raise ValueError("model.predictor.parts.actions must be own or all")
        mask = torch.zeros(self.parts, action_dim)
        for k, (_, actions) in enumerate(layout):
            if spec["actions"] == "all":
                mask[k] = 1.0
            else:
                mask[k, list(actions)] = 1.0
        self.register_buffer("action_mask", mask)
        self.register_buffer("edge_mask", 1.0 - torch.eye(self.parts))
        embedding, message, code = int(spec["action_embedding"]), int(spec["message"]), int(spec["code"])
        fan_in = mask.sum(1).clamp_min(1.0)[:, None, None]
        self.action_weight = nn.Parameter((torch.rand(self.parts, action_dim, embedding) * 2 - 1) / fan_in.sqrt())
        self.action_bias = nn.Parameter((torch.rand(self.parts, 1, embedding) * 2 - 1) / fan_in.sqrt())
        self.code = nn.Parameter(torch.randn(self.parts, code) * 0.02)
        self.message = mlp(2 * (self.block + code), spec["message_hidden"], message)
        self.node = EnsembleMLP(self.parts, self.block + embedding + message, spec["hidden"], self.block)

    def forward(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        batch, P = latent.shape[0], self.parts
        z = latent.reshape(batch, P, self.block)
        commands = action[:, None, :] * self.action_mask                                          # (B, P, A)
        embedded = nn.functional.gelu(torch.einsum("bpa,pae->bpe", commands, self.action_weight)
                                      + self.action_bias.transpose(0, 1))                         # (B, P, e)
        node = torch.cat((z, self.code[None].expand(batch, -1, -1)), dim=-1)                       # (B, P, d+c)
        width = node.shape[-1]
        pairs = torch.cat((node[:, None, :, :].expand(batch, P, P, width),                          # sender j
                           node[:, :, None, :].expand(batch, P, P, width)), dim=-1)                 # receiver k
        messages = (self.message(pairs) * self.edge_mask[None, :, :, None]).sum(2) / (P - 1)       # (B, P, m)
        inputs = torch.cat((z, embedded, messages), dim=-1).transpose(0, 1)                        # (P, B, in)
        delta = self.node(inputs).transpose(0, 1)                                                  # (B, P, d)
        return (z + delta).reshape(batch, P * self.block)


class _BlockNorm(nn.Module):
    """Parameter-free LayerNorm over each of ``parts`` blocks of size ``block``."""

    def __init__(self, parts: int, block: int) -> None:
        super().__init__()
        self.parts, self.block = parts, block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        return nn.functional.layer_norm(x.reshape(*shape[:-1], self.parts, self.block), (self.block,)).reshape(shape)
