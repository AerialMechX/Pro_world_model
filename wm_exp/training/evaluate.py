"""Held-out evaluation of the latent world model and its prober.

    python -m training.evaluate --run RUN_DIR [--split val]      (default: test split, best checkpoints)

Latent metrics compare the predicted rollout with the target encoder's latents
of the true future windows, per horizon step:

* ``relative_error``: rollout MSE divided by the variance of the target latents;
* ``teacher_forced``: the same for one predictor step from the true latent;
* ``persistence``: holding the starting latent constant (no-change baseline);
* ``compounding_ratio``: rollout / teacher-forced error.

Decoded metrics pass rollout latents through the frozen-latent prober and
report RMSE in physical units next to a hold-the-current-state baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .config import load_config, run_directory
from .data import DataBundle
from .losses import SIGReg
from model import LatentWorldModel, Prober
from .train import load_world_model
from .utils import atomic_write_json, resolve_path, seed_everything, select_device

__all__ = ["load_prober", "predict_windows", "run_evaluation", "sample_period"]


def load_prober(run_dir: Path, model: LatentWorldModel, bundle: DataBundle, device: torch.device,
                which: str = "best") -> Prober | None:
    path = run_dir / "checkpoints" / f"probe_{which}.pt"
    if not path.exists():
        path = run_dir / "checkpoints" / "probe_last.pt"
    if not path.exists():
        return None
    checkpoint = load_checkpoint(path, map_location=device)
    if list(checkpoint["probe_targets"]) != bundle.probe_targets:
        raise ValueError("the prober was trained for different probe targets; retrain it with `probe`")
    prober = Prober(model.latent_dim, len(bundle.probe_targets), checkpoint["config"]["probe"]["hidden"]).to(device)
    prober.load_state_dict(checkpoint["prober"])
    return prober.eval().requires_grad_(False)


def sample_period(bundle: DataBundle) -> float:
    """Seconds per step, from the first data run's logging rate."""
    run_config = json.loads((resolve_path(bundle.entries[0]["run"]) / "run_config.json").read_text())
    return 1.0 / float(run_config["rates"]["log_hz"])


@torch.no_grad()
def predict_windows(model: LatentWorldModel, prober: Prober | None, batch: Mapping[str, torch.Tensor],
                    horizon: int) -> dict[str, torch.Tensor]:
    """Latents and decoded states for one batch of windows (k = 0..U where applicable)."""
    observations, actions = batch["observations"], batch["actions"]
    latent = model.context(observations, actions, batch.get("images"))
    encoded = model.targets(observations, actions, horizon, batch.get("images"),
                            batch.get("image_index"))                           # (B, U+1, D)
    predicted = model.rollout(latent, actions, horizon)                         # (B, U, D)
    future = actions[:, model.history:model.history + horizon]
    batch_size, dimension = encoded.shape[0], encoded.shape[-1]
    teacher = model.predictor.step(encoded[:, :-1].reshape(-1, dimension),
                                   future.reshape(batch_size * horizon, -1)).reshape(batch_size, horizon, dimension)
    result = {"context": latent, "encoded": encoded, "predicted": predicted, "teacher": teacher,
              "truth": batch["probe"]}
    if prober is not None:
        result["decoded_rollout"] = prober(torch.cat((latent.unsqueeze(1), predicted), dim=1))
        result["decoded_encoded"] = prober(encoded)
    return result


def _effective_rank(latents: np.ndarray) -> float:
    eigenvalues = np.clip(np.linalg.eigvalsh(np.cov(latents, rowvar=False)), 0.0, None)
    return float(eigenvalues.sum() ** 2 / max(np.sum(eigenvalues ** 2), 1e-30))


def run_evaluation(config: Mapping[str, Any], run_dir: Path, *, split: str | None = None,
                   which: str = "best") -> dict[str, Any]:
    spec = config["evaluate"]
    split = split or spec["split"]
    seed_everything(config["seed"], deterministic=config["deterministic"], num_threads=config["num_threads"])
    device = select_device(config["device"])
    model, bundle, origin = load_world_model(run_dir, config, device, which)
    prober = load_prober(run_dir, model, bundle, device, which)
    anchors = bundle.anchors[split]
    if len(anchors) == 0:
        raise ValueError(f"the {split} split has no windows; use more episodes or another split")
    if len(anchors) > spec["max_windows"]:
        anchors = anchors[np.linspace(0, len(anchors) - 1, spec["max_windows"]).astype(int)]
    batcher = bundle.batcher(device)
    U = bundle.horizon
    scale = torch.from_numpy(bundle.normalizer.probe_std).to(device)
    offset = torch.from_numpy(bundle.normalizer.probe_mean).to(device)

    sums = {name: torch.zeros(U, dtype=torch.float64, device=device) for name in ("rollout", "teacher", "persistence")}
    decoded = {name: torch.zeros(U + 1, len(bundle.probe_targets), dtype=torch.float64, device=device)
               for name in ("rollout", "encoded", "persistence")}
    moment, moment_sq, samples, kept = None, None, 0, []
    for start in range(0, len(anchors), spec["batch_size"]):
        batch = batcher(anchors[start:start + spec["batch_size"]])
        out = predict_windows(model, prober, batch, U)
        targets = out["encoded"][:, 1:]
        sums["rollout"] += torch.square(out["predicted"] - targets).double().sum(dim=(0, 2))
        sums["teacher"] += torch.square(out["teacher"] - targets).double().sum(dim=(0, 2))
        sums["persistence"] += torch.square(out["encoded"][:, :1] - targets).double().sum(dim=(0, 2))
        flat = targets.reshape(-1, targets.shape[-1]).double()
        moment = flat.sum(0) if moment is None else moment + flat.sum(0)
        moment_sq = flat.square().sum(0) if moment_sq is None else moment_sq + flat.square().sum(0)
        samples += flat.shape[0]
        kept.append(out["encoded"].reshape(-1, targets.shape[-1])[:: max(1, U // 8)].cpu().numpy())
        if prober is not None:
            truth = out["truth"] * scale + offset
            decoded["rollout"] += torch.square(out["decoded_rollout"] * scale + offset - truth).double().sum(0)
            decoded["encoded"] += torch.square(out["decoded_encoded"] * scale + offset - truth).double().sum(0)
            decoded["persistence"] += torch.square(truth[:, :1] - truth).double().sum(0)

    windows, dimension = len(anchors), model.latent_dim
    variance = float(torch.mean(moment_sq / samples - (moment / samples) ** 2))
    per_horizon = {name: (value / (windows * dimension) / variance).cpu().numpy() for name, value in sums.items()}
    period = sample_period(bundle)
    latents = np.concatenate(kept)
    sigreg = SIGReg(256).to(device)
    representation = {
        "latent_dim": dimension,
        "target_variance": variance,
        "per_dimension_std_mean": float(latents.std(axis=0).mean()),
        "per_dimension_std_min": float(latents.std(axis=0).min()),
        "effective_rank": _effective_rank(latents),
        "sigreg_statistic": float(sigreg(torch.from_numpy(latents[:4096]).to(device))),
    }
    horizons = [h for h in spec["report_horizons"] if 1 <= h <= U]
    metrics: dict[str, Any] = {
        "split": split, "windows": windows, "trajectories": len(bundle.splits[split]),
        "horizon_steps": U, "seconds_per_step": period, "world_model": origin,
        "latent": {f"h{h}": {"seconds": h * period,
                             "relative_error": float(per_horizon["rollout"][h - 1]),
                             "teacher_forced": float(per_horizon["teacher"][h - 1]),
                             "persistence": float(per_horizon["persistence"][h - 1]),
                             "compounding_ratio": float(per_horizon["rollout"][h - 1]
                                                        / max(per_horizon["teacher"][h - 1], 1e-12))}
                   for h in horizons},
        "latent_mean_over_horizon": {name: float(np.mean(value)) for name, value in per_horizon.items()},
        "representation": representation,
    }
    rows = [{"step": k + 1, "seconds": (k + 1) * period,
             **{f"latent_{name}": float(value[k]) for name, value in per_horizon.items()}} for k in range(U)]
    if prober is not None:
        rmse = {name: torch.sqrt(value / windows).cpu().numpy() for name, value in decoded.items()}
        spread = np.where(bundle.normalizer.probe_std > 0, bundle.normalizer.probe_std, 1.0)
        metrics["decoded"] = {
            f"h{h}": {
                "mean_normalized_rmse": float(np.mean(rmse["rollout"][h] / spread)),
                "persistence_mean_normalized_rmse": float(np.mean(rmse["persistence"][h] / spread)),
                "encoded_mean_normalized_rmse": float(np.mean(rmse["encoded"][h] / spread)),
                "rmse": {name: float(rmse["rollout"][h, i]) for i, name in enumerate(bundle.probe_targets)},
                "persistence_rmse": {name: float(rmse["persistence"][h, i])
                                     for i, name in enumerate(bundle.probe_targets)},
            } for h in horizons}
        for k in range(U):
            rows[k]["decoded_rollout_nrmse"] = float(np.mean(rmse["rollout"][k + 1] / spread))
            rows[k]["decoded_persistence_nrmse"] = float(np.mean(rmse["persistence"][k + 1] / spread))
            rows[k]["decoded_encoded_nrmse"] = float(np.mean(rmse["encoded"][k + 1] / spread))
    output = run_dir / "eval"
    atomic_write_json(metrics, output / f"metrics_{split}.json")
    with (output / f"per_horizon_{split}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    last = metrics["latent"][f"h{horizons[-1]}"] if horizons else {}
    origin_text = "held-out" if split in ("val", "test") else "training"
    print(f"evaluation on {windows} {split} windows from {len(bundle.splits[split])} {origin_text} trajectories: "
          f"latent relative error at {horizons[-1] if horizons else U} steps {last.get('relative_error', math.nan):.3f} "
          f"(persistence {last.get('persistence', math.nan):.3f}); effective rank "
          f"{representation['effective_rank']:.1f}/{dimension}; written to {output}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run directory (contains config.resolved.yaml)")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    arguments = parser.parse_args(argv)
    run_dir = Path(arguments.run)
    config = load_config(run_dir / "config.resolved.yaml", arguments.set)
    run_evaluation(config, run_directory(config, run_dir), split=arguments.split, which=arguments.checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
