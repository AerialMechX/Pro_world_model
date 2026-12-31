"""Split (structured, spatio-temporal) encoder: one causal TCN per physical part, attention across parts
(``model.encoder.type: parts``).

The TCN encoder (common.ContextEncoder) mixes all sensor channels in one TCN and all commands in another and joins
them only at the end. Here every part of the vehicle gets its own sensors and the command that drives it:

    body     IMU, body velocity, attitude, height, IMU/odometry sample ages  + body-rate and thrust commands
    joint_1  sin/cos angle, velocity, current, joint sample age              + joint 1 goal
    joint_2  same for joint 2                                                + joint 2 goal
    gripper  gripper sensors, if any                                         + gripper command
    payload  a learned token with no sensor of its own (inferred load)

Time: a small causal TCN per part gives a feature at every step; the window contributes ``time_tokens`` tokens per
part, taken at the last step and every ``token_stride`` steps before it (space x time tokens).
Space: ``layers`` pre-norm transformer layers over all tokens.  With ``mask: alternate`` the even layers only let a
token attend to its own part and the neighbouring parts along the chain body - joint_1 - joint_2 - gripper (the
payload token neighbours gripper and body), and the odd layers are unmasked.  ``chain`` masks every layer, ``full``
none.

Readout: ``pooled`` concatenates each part's newest token and the payload tokens and maps them with an MLP to the
latent; ``split`` gives each part group (body, joint_1, joint_2, gripper + payload) its own ``latent_dim / 4``
slice, each with its own parameter-free LayerNorm, so errors can be read per part.  ``readout_skip`` adds each
part's own newest feature from before the attention layers to the readout (pooled: every part; split: each group
its own part), so the part's own state reaches the latent directly.

Same interface as ``ContextEncoder`` (forward, encode_windows, feature_stds, receptive_field, history, frames).
The part blocks of hybrid.py use this encoder.
"""

from __future__ import annotations

from fnmatch import fnmatch
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .common import CausalTCN, mlp

__all__ = ["DEFAULT_PARTS", "PartEncoder", "RECIPES", "resolve_parts"]

# Training recipe: overrides of config/train/base.yaml.
RECIPES = {
    "split_encoder": {"overrides": {"model.anchor_head": True, "pretrain.state_anchor.weight": 0.1,
                                    "model.encoder.type": "parts", "model.encoder.readout": "split",
                                    "model.encoder.time_tokens": 1},
                      "seeds": [0, 1, 2, 3, 4],
                      "about": "split encoder (equal 16-of-64 latent slice per part group) + state anchor 0.1"},
}


# Channel patterns (fnmatch) per part.  A channel may belong to several parts (the shared joint sample age).
DEFAULT_PARTS: dict[str, dict[str, list[str]]] = {
    "body": {"observations": ["accelerometer_*", "linear_velocity_body_*", "gyroscope_*", "position_world_*",
                              "attitude_*", "imu_sample_age_s", "odometry_sample_age_s"],
             "actions": ["body_rate_*", "collective_thrust*"]},
    "joint_1": {"observations": ["*joint_1*", "joints_sample_age_s"], "actions": ["joint_1_*"]},
    "joint_2": {"observations": ["*joint_2*", "joints_sample_age_s"], "actions": ["joint_2_*"]},
    "gripper": {"observations": ["gripper_*"], "actions": ["gripper_*"]},
}


CHAIN = ("body", "joint_1", "joint_2", "gripper")


def resolve_parts(parts: Mapping[str, Mapping[str, Sequence[str]]] | None, observation_names: Sequence[str],
                  action_names: Sequence[str]) -> dict[str, tuple[list[int], list[int]]]:
    """Part name -> (observation column indices, action column indices).  Every channel must belong to a part."""
    parts = parts or DEFAULT_PARTS
    resolved, used_obs, used_act = {}, set(), set()
    for name, spec in parts.items():
        obs = [i for i, n in enumerate(observation_names) if any(fnmatch(n, p) for p in spec.get("observations", []))]
        act = [i for i, n in enumerate(action_names) if any(fnmatch(n, p) for p in spec.get("actions", []))]
        if not obs and not act:
            raise ValueError(f"model.encoder part {name!r} matches no observation or action channel")
        resolved[name] = (obs, act)
        used_obs.update(obs)
        used_act.update(act)
    missing = [observation_names[i] for i in range(len(observation_names)) if i not in used_obs]
    missing += [action_names[i] for i in range(len(action_names)) if i not in used_act]
    if missing:
        raise ValueError(f"model.encoder parts leave channels unassigned: {missing}")
    return resolved


class _Layer(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int, dropout: float) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        y = self.norm1(x)
        x = x + self.attention(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class PartEncoder(nn.Module):
    def __init__(self, observation_names: Sequence[str], action_names: Sequence[str], config: Mapping[str, Any],
                 history: int) -> None:
        super().__init__()
        spec = config["encoder"]
        self.history, self.frames, self.image_cnn = int(history), 0, None
        self.parts = resolve_parts(spec.get("parts"), list(observation_names), list(action_names))
        self.names = list(self.parts)
        dim = int(spec["token_dim"])
        tcn = spec["part_tcn"]
        self.tcns = nn.ModuleDict({name: CausalTCN(len(obs) + len(act), tcn["channels"], tcn["kernel_size"],
                                                   tcn["dilations"], tcn["convs_per_block"], tcn["dropout"])
                                   for name, (obs, act) in self.parts.items()})
        for name, (obs, act) in self.parts.items():
            self.register_buffer(f"obs_{name}", torch.tensor(obs, dtype=torch.long), persistent=False)
            self.register_buffer(f"act_{name}", torch.tensor(act, dtype=torch.long), persistent=False)
        self.project = nn.ModuleDict({name: nn.Linear(self.tcns[name].output_dim, dim) for name in self.names})
        self.time_tokens, self.stride = int(spec["time_tokens"]), int(spec["token_stride"])
        self.payload_tokens = int(spec["payload_tokens"])
        self.part_embedding = nn.Parameter(torch.randn(len(self.names), dim) * 0.02)
        self.time_embedding = nn.Parameter(torch.randn(self.time_tokens, dim) * 0.02)
        self.payload = nn.Parameter(torch.randn(self.payload_tokens, dim) * 0.02) if self.payload_tokens else None
        self.layers = nn.ModuleList(_Layer(dim, int(spec["heads"]), int(spec["mlp_ratio"]), float(spec["dropout"]))
                                    for _ in range(int(spec["layers"])))
        self.final_norm = nn.LayerNorm(dim)
        self.mask_mode = spec["mask"]
        self.register_buffer("chain_mask", self._chain_mask(), persistent=False)
        latent = int(config["latent_dim"])
        self.readout_mode = spec["readout"]
        readout_tokens = len(self.names) + self.payload_tokens
        self.readout_skip = bool(spec.get("readout_skip", False))
        if self.readout_mode == "pooled":
            skip = len(self.names) * dim if self.readout_skip else 0
            self.readout = mlp(readout_tokens * dim + skip, spec["readout_hidden"], latent)
            self.output_norm = nn.LayerNorm(latent, elementwise_affine=False)
        else:   # split: one slice per group; gripper group also reads the payload tokens
            self.groups = self._groups()
            dims = spec.get("group_dims")   # optional uneven slice sizes per group, in group order
            if dims is None:
                if latent % len(self.groups):
                    raise ValueError(f"model.latent_dim {latent} must divide into {len(self.groups)} part groups")
                dims = [latent // len(self.groups)] * len(self.groups)
            dims = [int(d) for d in dims]
            if len(dims) != len(self.groups) or sum(dims) != latent or min(dims) < 2:
                raise ValueError(f"model.encoder.group_dims {dims} must give {len(self.groups)} sizes >= 2 "
                                 f"summing to the latent size {latent}")
            self.group_dims = dims
            self.group_dim = dims[0] if len(set(dims)) == 1 else None   # None: uneven
            skip = dim if self.readout_skip else 0
            self.readout = nn.ModuleList(nn.Linear(len(tokens) * dim + skip, d)
                                         for (_, tokens), d in zip(self.groups, dims))
            # parameter-free, so it adds no state; kept for its eps (and the compiled pass)
            self.group_norm = nn.LayerNorm(dims[0], elementwise_affine=False)
        self.receptive_field = max(t.receptive_field for t in self.tcns.values())
        self.span = self.receptive_field + self.stride * (self.time_tokens - 1)   # steps one window's tokens see
        if self.stride * (self.time_tokens - 1) >= self.history:
            raise ValueError("model.encoder time_tokens x token_stride must fit inside the history")
        self.chunk = int(config.get("target_chunk", 8192))

    # ------------------------------------------------------------------ structure
    def _token_parts(self) -> list[int]:
        """Part index of every token (parts x time, then payload tokens = index len(names))."""
        return [p for p in range(len(self.names)) for _ in range(self.time_tokens)] + [len(self.names)] * self.payload_tokens

    def _chain_mask(self) -> torch.Tensor:
        """True = attention not allowed (nn.MultiheadAttention's boolean mask)."""
        order = {name: CHAIN.index(name) if name in CHAIN else None for name in self.names}
        payload = len(self.names)

        def neighbours(a: int, b: int) -> bool:
            if a == b:
                return True
            if payload in (a, b):
                other = b if a == payload else a
                return self.names[other] in ("gripper", "body")
            oa, ob = order[self.names[a]], order[self.names[b]]
            return oa is None or ob is None or abs(oa - ob) == 1
        owners = self._token_parts()
        allowed = torch.tensor([[neighbours(a, b) for b in owners] for a in owners])
        return ~allowed

    def _groups(self) -> list[tuple[str, list[int]]]:
        """(group, token indices of its newest tokens) for the split readout."""
        groups = [(name, [p * self.time_tokens]) for p, name in enumerate(self.names)]
        if self.payload_tokens:
            payload = list(range(len(self.names) * self.time_tokens, len(self.names) * self.time_tokens + self.payload_tokens))
            target = next((i for i, (n, _) in enumerate(groups) if n == "gripper"), len(groups) - 1)
            groups[target] = (groups[target][0] + "+payload", groups[target][1] + payload)
        return groups

    # ------------------------------------------------------------------ passes
    def _features(self, observations: torch.Tensor, actions: torch.Tensor) -> list[torch.Tensor]:
        """Projected per-part TCN features at every step: list of (B, T, dim)."""
        out = []
        for name in self.names:
            obs, act = getattr(self, f"obs_{name}"), getattr(self, f"act_{name}")
            parts = ([observations.index_select(-1, obs)] if obs.numel() else []) + \
                    ([actions.index_select(-1, act)] if act.numel() else [])
            out.append(self.project[name](self.tcns[name](torch.cat(parts, dim=-1))))
        return out

    def _encode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """(N, P*M, dim) part tokens -> (N, latent)."""
        n = tokens.shape[0]
        raw = tokens                                     # per-part features before attention (readout_skip)
        tokens = tokens + (self.part_embedding[:, None, :] + self.time_embedding[None]).reshape(1, -1, tokens.shape[-1])
        if self.payload is not None:
            tokens = torch.cat((tokens, self.payload[None].expand(n, -1, -1)), dim=1)
        for index, layer in enumerate(self.layers):
            masked = self.mask_mode == "chain" or (self.mask_mode == "alternate" and index % 2 == 0)
            tokens = layer(tokens, self.chain_mask if masked else None)
        tokens = self.final_norm(tokens)
        if self.readout_mode == "pooled":
            newest = [tokens[:, p * self.time_tokens] for p in range(len(self.names))]
            extra = [tokens[:, len(self.names) * self.time_tokens + k] for k in range(self.payload_tokens)]
            skip = [raw[:, p * self.time_tokens] for p in range(len(self.names))] if self.readout_skip else []
            return self.output_norm(self.readout(torch.cat(newest + extra + skip, dim=-1)))
        slices = []
        for p, (head, (_, idx)) in enumerate(zip(self.readout, self.groups)):
            inputs = tokens[:, idx].reshape(n, -1)
            if self.readout_skip:                        # group p is part p (gripper+payload: the gripper part)
                inputs = torch.cat((inputs, raw[:, p * self.time_tokens]), dim=-1)
            out = head(inputs)
            slices.append(nn.functional.layer_norm(out, (out.shape[-1],), eps=self.group_norm.eps))
        return torch.cat(slices, dim=-1)

    def _tokens_at(self, features: list[torch.Tensor], ends: torch.Tensor) -> torch.Tensor:
        """Tokens of windows ending at ``ends`` (J,) from per-step features (B, T, dim) -> (B, J, P*M, dim)."""
        offsets = torch.arange(self.time_tokens, device=ends.device) * self.stride
        positions = ends[:, None] - offsets[None]                                   # (J, M): newest first
        stacked = torch.stack([f[:, positions] for f in features], dim=2)           # (B, J, P, M, dim)
        return stacked.flatten(2, 3)

    def forward(self, observations: torch.Tensor, actions: torch.Tensor, images: torch.Tensor | None = None) -> torch.Tensor:
        """Latent of one history window (B, H, .) -> (B, D)."""
        features = self._features(observations, actions)
        last = torch.tensor([observations.shape[1] - 1], device=observations.device)
        return self._encode_tokens(self._tokens_at(features, last)[:, 0])

    def encode_windows(self, observations: torch.Tensor, actions: torch.Tensor, images: torch.Tensor | None = None,
                       image_index: torch.Tensor | None = None) -> torch.Tensor:
        """Latents of every length-H window of a (B, H + J - 1, .) sequence: (B, J, D).  One causal pass when every
        token's receptive field stays inside its window (exactly what ``forward`` sees), else window by window."""
        H = self.history
        batch, length = actions.shape[:2]
        windows = length - H + 1
        if self.span <= H:
            features = self._features(observations, actions)
            ends = torch.arange(H - 1, length, device=actions.device)
            tokens = self._tokens_at(features, ends).flatten(0, 1)                   # (B*J, P*M, dim)
            out = torch.cat([self._encode_tokens(tokens[i:i + self.chunk]) for i in range(0, len(tokens), self.chunk)])
            return out.reshape(batch, windows, -1)
        unfold = lambda x: x.unfold(1, H, 1).permute(0, 1, 3, 2).reshape(batch * windows, H, -1)
        obs, act = unfold(observations), unfold(actions)
        out = torch.cat([self(obs[i:i + self.chunk], act[i:i + self.chunk]) for i in range(0, len(act), self.chunk)])
        return out.reshape(batch, windows, -1)

    @torch.no_grad()
    def feature_stds(self, observations: torch.Tensor, actions: torch.Tensor,
                     images: torch.Tensor | None = None) -> dict[str, float]:
        """Spread over the batch of each part's newest projected feature."""
        features = self._features(observations, actions)
        return {f"{name}_feature_std": f[:, -1].std(dim=0).mean().item() for name, f in zip(self.names, features)}

    def latent_groups(self) -> list[tuple[str, slice]]:
        """``split`` readout: (group name, latent slice) per part group; ``pooled``: one group."""
        if self.readout_mode != "split":
            return [("all", slice(0, None))]
        starts = [sum(self.group_dims[:i]) for i in range(len(self.group_dims) + 1)]
        return [(name, slice(starts[i], starts[i + 1])) for i, (name, _) in enumerate(self.groups)]
