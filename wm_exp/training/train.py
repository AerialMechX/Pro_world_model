"""Training command line for the JEPA latent world model.

    python -m training.train pretrain --config config/train/<variant>.yaml   # stage 1: latent world model
    python -m training.train probe    --config config/train/<variant>.yaml   # stage 2: prober on the frozen latent
    python -m training.train full     --config config/train/<variant>.yaml   # stage 1 + 2, evaluation, figures

``--set section.key=value`` overrides one configuration key, ``--resume``
continues an interrupted stage from its last checkpoint, and ``--run-dir``
chooses the output folder (default ``runs/<name>``).
"""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from .checkpoint import capture_rng, load_checkpoint, restore_rng, save_checkpoint
from .config import DEFAULTS, _merge, load_config, run_directory, save_config
from .data import DataBundle, EpochSampler, Normalizer, prepare_data
from .losses import SIGReg, latent_prediction_loss
from model import LatentWorldModel, Prober
from model.tcn_anchor import state_anchor_loss
from .utils import JsonlLogger, atomic_write_json, environment_info, limit_gpu_memory, seed_everything, select_device

__all__ = ["build_world_model", "curriculum_horizon", "evaluate_latent_rollout", "load_world_model",
           "main", "run_pretrain", "run_probe"]


# --------------------------------------------------------------- schedules
def learning_rate_factor(step: int, warmup: int, total: int, lr: float, min_lr: float) -> float:
    """Linear warmup, then cosine decay to ``min_lr`` (as a factor of ``lr``)."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    floor = min_lr / lr
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def curriculum_horizon(step: int, total: int, horizon: int, start: int, ramp_fraction: float) -> int:
    """Rollout length used at ``step``: grows linearly from ``start`` to ``horizon``."""
    start = min(start, horizon)
    ramp = int(round(ramp_fraction * total))
    if ramp <= 0 or step >= ramp:
        return horizon
    return int(start + (horizon - start) * step // ramp)


def ema_momentum(step: int, total: int, start: float, end: float) -> float:
    return end - (end - start) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / max(1, total))))


# ------------------------------------------------------------------ models
def build_world_model(bundle: DataBundle, config: Mapping[str, Any]) -> LatentWorldModel:
    images = bundle.store.images
    return LatentWorldModel(len(bundle.store.observation_names), len(bundle.store.action_names),
                            config["model"], bundle.history, 0 if images is None else images.shape[1],
                            0 if images is None else bundle.history // bundle.store.frame_stride,
                            observation_names=bundle.store.observation_names, action_names=bundle.store.action_names)


def _world_payload(model: LatentWorldModel, bundle: DataBundle, config: Mapping[str, Any], *, step: int,
                   best: float, optimizer: torch.optim.Optimizer, scheduler: Any, sampler: EpochSampler) -> dict:
    return {
        "stage": "pretrain", "step": step, "best_metric": best,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "sampler": sampler.state_dict(), "rng": capture_rng(),
        "normalizer": bundle.normalizer.to_dict(), "data_fingerprint": bundle.fingerprint,
        "observation_names": bundle.store.observation_names, "action_names": bundle.store.action_names,
        "probe_targets": bundle.probe_targets, "history": bundle.history, "horizon": bundle.horizon,
        "config": dict(config),
    }


def _same_sections(saved: Mapping[str, Any], current: Mapping[str, Any], sections: tuple[str, ...]) -> None:
    saved = _merge(copy.deepcopy(DEFAULTS), {name: saved[name] for name in sections})
    def known(section: Mapping[str, Any]) -> dict:
        # Older checkpoints lack these keys.
        return {key: value for key, value in section.items()
                if not (key in ("images", "image", "heldout_runs", "branch_norm") and not value)}

    for name in sections:
        if known(saved[name]) != known(current[name]):
            raise ValueError(f"config section '{name}' differs from the checkpoint; "
                             "start a new run directory instead of resuming or reusing this one")


def load_world_model(run_dir: Path, config: Mapping[str, Any], device: torch.device,
                     which: str = "best") -> tuple[LatentWorldModel, DataBundle, dict]:
    """Frozen pretrained world model plus the data prepared with its normalizer."""
    directory = run_dir / "checkpoints"
    path = directory / f"pretrain_{which}.pt"
    if not path.exists():
        path = directory / "pretrain_last.pt"
    if not path.exists():
        raise FileNotFoundError(f"no pretraining checkpoint in {directory}; run `pretrain` first")
    checkpoint = load_checkpoint(path, map_location=device)
    _same_sections(checkpoint["config"], config, ("data", "model"))
    normalizer = Normalizer.from_dict(checkpoint["normalizer"])
    bundle = prepare_data(config, normalizer=normalizer)
    if list(checkpoint["probe_targets"]) != bundle.probe_targets:
        # Only the probe statistics depend on the probe targets; refit them.
        fitted = Normalizer.fit(bundle.store, bundle.splits["train"], bundle.anchors["train"], bundle.horizon,
                                bundle.probe_spec)
        normalizer.probe_mean, normalizer.probe_std = fitted.probe_mean, fitted.probe_std
    if bundle.fingerprint != checkpoint["data_fingerprint"]:
        raise ValueError("the data selection or split differs from the one used for pretraining")
    model = build_world_model(bundle, config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval().requires_grad_(False)
    return model, bundle, {"path": str(path), "step": checkpoint["step"], "best_metric": checkpoint["best_metric"]}


# -------------------------------------------------------------- validation
@torch.no_grad()
def evaluate_latent_rollout(model: LatentWorldModel, batcher, anchors: np.ndarray, batch_size: int,
                            horizon: int) -> dict[str, float]:
    """Full-horizon rollout error against target latents, relative to target variance.

    With images, ``image_shuffle_change`` is the mean squared change of the
    context latent when samples exchange images, relative to exchanging the
    whole sample: 0 means the images are ignored.
    """
    squared, held, total, total_sq, count, context = 0.0, 0.0, None, None, 0, []
    swapped_images, swapped_samples = 0.0, 0.0
    for start in range(0, len(anchors), batch_size):
        batch = batcher(anchors[start:start + batch_size])
        images = batch.get("images")
        latent = model.context(batch["observations"], batch["actions"], images)
        encoded = model.targets(batch["observations"], batch["actions"], horizon, images, batch.get("image_index"))
        if images is not None:
            shift = max(1, latent.shape[0] // 2)   # neighbouring anchors are the same episode moments apart
            other = model.context(batch["observations"], batch["actions"], images.roll(shift, dims=0))
            swapped_images += float(torch.sum(torch.square(other - latent)))
            swapped_samples += float(torch.sum(torch.square(latent.roll(shift, dims=0) - latent)))
        targets = encoded[:, 1:]
        predicted = model.rollout(latent, batch["actions"], horizon)
        squared += float(torch.sum(torch.square(predicted - targets)))
        held += float(torch.sum(torch.square(encoded[:, :1] - targets)))
        flat = targets.reshape(-1, targets.shape[-1]).double()
        total = flat.sum(0) if total is None else total + flat.sum(0)
        total_sq = flat.square().sum(0) if total_sq is None else total_sq + flat.square().sum(0)
        count += flat.shape[0]
        context.append(latent)
    mean = total / count
    variance = float(torch.mean(total_sq / count - mean * mean))
    mse = squared / (count * targets.shape[-1])
    persistence = held / (count * targets.shape[-1])
    shuffle = {"image_shuffle_change": swapped_images / max(swapped_samples, 1e-12)} if swapped_samples else {}
    return shuffle | {"latent_mse": mse, "relative_error": mse / max(variance, 1e-12),
            "persistence_relative_error": persistence / max(variance, 1e-12),
            "target_std": math.sqrt(max(variance, 0.0)),
            "context_std": float(torch.cat(context).std(dim=0).mean())}


def _evaluation_anchors(bundle: DataBundle, split: str, count: int) -> np.ndarray:
    anchors = bundle.anchors[split]
    if len(anchors) == 0:
        anchors = bundle.anchors["train"]
    if len(anchors) <= count:
        return anchors
    return anchors[np.linspace(0, len(anchors) - 1, count).astype(int)]


# ---------------------------------------------------------------- stage 1
def run_pretrain(config: dict[str, Any], run_dir: Path, *, resume: bool = False) -> Path:
    spec = config["pretrain"]
    seed_everything(config["seed"], deterministic=config["deterministic"], num_threads=config["num_threads"])
    device = select_device(config["device"])
    limit_gpu_memory(device, config["gpu_memory_fraction"])
    directory = run_dir / "checkpoints"
    last_path = directory / "pretrain_last.pt"
    if last_path.exists() and not resume:
        raise FileExistsError(f"{run_dir} already has a pretraining run; pass --resume or use a new run directory")
    checkpoint = load_checkpoint(last_path, map_location=device) if resume and last_path.exists() else None
    if checkpoint is not None:
        _same_sections(checkpoint["config"], config, ("data", "model"))
    bundle = prepare_data(config, run_dir, normalizer=Normalizer.from_dict(checkpoint["normalizer"])
                          if checkpoint else None)
    save_config(config, run_dir / "config.resolved.yaml")
    atomic_write_json(environment_info(device), run_dir / "environment.json")

    model = build_world_model(bundle, config).to(device)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_factor(
        step, spec["warmup_steps"], spec["steps"], spec["lr"], spec["min_lr"]))
    sigreg_spec = spec["sigreg"]
    sigreg = SIGReg(sigreg_spec["projections"], sigreg_spec["knots"], sigreg_spec["t_max"]).to(device)
    sampler = EpochSampler(len(bundle.anchors["train"]), spec["batch_size"], config["seed"])
    batcher = bundle.batcher(device)
    validation = _evaluation_anchors(bundle, "val", spec["eval_batches"] * spec["batch_size"])
    step, best = 0, math.inf
    if checkpoint is not None:
        if checkpoint["data_fingerprint"] != bundle.fingerprint:
            raise ValueError("data changed since this run started; resume refused")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        sampler.load_state_dict(checkpoint["sampler"])
        restore_rng(checkpoint["rng"])
        step, best = int(checkpoint["step"]), float(checkpoint["best_metric"])
        print(f"resuming pretraining at step {step}", flush=True)
    logger = JsonlLogger(run_dir / "logs" / "pretrain.jsonl")
    print(f"pretraining on {device}: {len(bundle.anchors['train'])} training windows, "
          f"{sum(p.numel() for p in model.trainable_parameters())} trainable parameters, "
          f"encoder receptive field {model.encoder.receptive_field} steps", flush=True)

    horizon = bundle.horizon
    model.train()
    while step < spec["steps"]:
        batch = batcher(bundle.anchors["train"][sampler.next()])
        length = curriculum_horizon(step, spec["steps"], horizon, spec["rollout_curriculum"]["start"],
                                    spec["rollout_curriculum"]["ramp_fraction"])
        images = batch.get("images")
        latent = model.context(batch["observations"], batch["actions"], images)
        targets = model.targets(batch["observations"], batch["actions"], length, images,
                                batch.get("image_index"))[:, 1:]
        members = model.rollout_members(latent, batch["actions"], length)       # (M, B, U, D); M = 1 unless ensemble
        prediction = latent_prediction_loss(members, targets.unsqueeze(0))     # every member is trained
        predicted = members.mean(0)
        regularizers = {}
        if "context" in sigreg_spec["apply_to"]:
            regularizers["sigreg_context"] = sigreg(latent)
        if "rollout" in sigreg_spec["apply_to"]:
            picked = np.unique(np.linspace(0, length - 1, min(sigreg_spec["rollout_steps"], length)).astype(int))
            regularizers["sigreg_rollout"] = sigreg(predicted[:, picked].transpose(0, 1))
        if sigreg_spec.get("per_group") and hasattr(model.encoder, "latent_groups"):
            groups = model.encoder.latent_groups()
            if len(groups) > 1:   # each part group must be informative on its own (split readout)
                regularizers["sigreg_groups"] = sum(sigreg(latent[:, part]) for _, part in groups) / len(groups)
        regularization = sum(regularizers.values()) / max(1, len(regularizers))
        loss = prediction + sigreg_spec["weight"] * regularization
        anchor_weight = float(spec.get("state_anchor", {}).get("weight", 0.0))
        if anchor_weight > 0:
            current = batch["observations"][:, model.history - 1]
            regularizers["state_anchor"] = state_anchor_loss(model.anchor_head, latent, current)
            loss = loss + anchor_weight * regularizers["state_anchor"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = float(nn.utils.clip_grad_norm_(model.trainable_parameters(), spec["grad_clip"]))
        optimizer.step()
        scheduler.step()
        momentum = ema_momentum(step, spec["steps"], *config["model"]["ema_momentum"])
        model.update_target(momentum)
        step += 1
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"non-finite loss at step {step}")
        if step == 1 or step % spec["log_every"] == 0:
            logger.log({"stage": "pretrain", "step": step, "loss": loss.item(), "prediction": prediction.item(),
                        **{key: value.item() for key, value in regularizers.items()},
                        "rollout_length": length, "lr": scheduler.get_last_lr()[0], "ema": momentum,
                        "grad_norm": gradient, "context_std": latent.detach().std(dim=0).mean().item(),
                        "target_std": targets.std(dim=0).mean().item(),
                        **model.encoder.feature_stds(batch["observations"][:, :bundle.history],
                                                     batch["actions"][:, :bundle.history],
                                                     None if images is None else images[:, :model.encoder.frames])})
        evaluate_now = step % spec["eval_every"] == 0 or step == spec["steps"]
        if evaluate_now:
            model.eval()
            metrics = evaluate_latent_rollout(model, batcher, validation, spec["batch_size"], horizon)
            model.train()
            # The latent space itself changes during training, so the rollout
            # error is judged against holding the starting latent.
            skill = metrics["relative_error"] / max(metrics["persistence_relative_error"], 1e-12)
            logger.log({"stage": "pretrain_val", "step": step, **metrics, "error_vs_persistence": skill})
            # Only after warmup (as in the base repository's trainer): early in warmup the persistence error is
            # large too, so the ratio can be lowest at step 1000 and pretrain_best.pt was a barely trained model.
            eligible = step > spec["warmup_steps"] or step == spec["steps"]
            if eligible and skill < best:
                best = skill
                save_checkpoint(_world_payload(model, bundle, config, step=step, best=best, optimizer=optimizer,
                                               scheduler=scheduler, sampler=sampler), directory, "pretrain_best.pt")
        if step % spec["checkpoint_every"] == 0 or step == spec["steps"]:
            payload = _world_payload(model, bundle, config, step=step, best=best, optimizer=optimizer,
                                     scheduler=scheduler, sampler=sampler)
            save_checkpoint(payload, directory, "pretrain_last.pt")
            save_checkpoint(payload, directory, f"pretrain_step{step:08d}.pt", keep=spec["keep_checkpoints"],
                            prefix="pretrain_step")
    return directory / "pretrain_best.pt"


# ---------------------------------------------------------------- stage 2
def probe_inputs(model: LatentWorldModel, batch: Mapping[str, torch.Tensor], horizon: int,
                 mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Frozen latents for k = 0..U and the matching probe targets."""
    images = batch.get("images")
    with torch.no_grad():
        latent = model.context(batch["observations"], batch["actions"], images)
        inputs, targets = [], []
        if mode in ("rollout", "both"):
            predicted = model.rollout(latent, batch["actions"], horizon)
            inputs.append(torch.cat((latent.unsqueeze(1), predicted), dim=1))
            targets.append(batch["probe"])
        if mode in ("encoded", "both"):
            inputs.append(model.targets(batch["observations"], batch["actions"], horizon, images,
                                        batch.get("image_index")))
            targets.append(batch["probe"])
    return torch.cat(inputs), torch.cat(targets)


def run_probe(config: dict[str, Any], run_dir: Path, *, resume: bool = False) -> Path:
    spec = config["probe"]
    seed_everything(config["seed"] + 1, deterministic=config["deterministic"], num_threads=config["num_threads"])
    device = select_device(config["device"])
    limit_gpu_memory(device, config["gpu_memory_fraction"])
    model, bundle, origin = load_world_model(run_dir, config, device)
    directory = run_dir / "checkpoints"
    last_path = directory / "probe_last.pt"
    if last_path.exists() and not resume:
        raise FileExistsError(f"{run_dir} already has a probe; pass --resume, or delete checkpoints/probe_*.pt "
                              "and logs/probe.jsonl to train a new prober on the same frozen latent space")
    # Data and model sections match the pretraining (checked above); recording
    # the probe settings lets evaluation rebuild this prober.
    save_config(config, run_dir / "config.resolved.yaml")
    prober = Prober(model.latent_dim, len(bundle.probe_targets), spec["hidden"]).to(device)
    optimizer = torch.optim.AdamW(prober.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_factor(
        step, spec["warmup_steps"], spec["steps"], spec["lr"], spec["min_lr"]))
    sampler = EpochSampler(len(bundle.anchors["train"]), spec["batch_size"], config["seed"] + 1)
    batcher = bundle.batcher(device)
    validation = _evaluation_anchors(bundle, "val", spec["eval_batches"] * spec["batch_size"])
    step, best = 0, math.inf
    if resume and last_path.exists():
        checkpoint = load_checkpoint(last_path, map_location=device)
        prober.load_state_dict(checkpoint["prober"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        sampler.load_state_dict(checkpoint["sampler"])
        restore_rng(checkpoint["rng"])
        step, best = int(checkpoint["step"]), float(checkpoint["best_metric"])
        print(f"resuming probe training at step {step}", flush=True)
    logger = JsonlLogger(run_dir / "logs" / "probe.jsonl")
    print(f"probing the frozen latent space from {origin['path']} (pretraining step {origin['step']})", flush=True)

    def payload(current: int) -> dict:
        return {"stage": "probe", "step": current, "best_metric": best, "prober": prober.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "sampler": sampler.state_dict(), "rng": capture_rng(), "world_model": origin,
                "probe_targets": bundle.probe_targets, "normalizer": bundle.normalizer.to_dict(),
                "data_fingerprint": bundle.fingerprint, "config": dict(config)}

    while step < spec["steps"]:
        batch = batcher(bundle.anchors["train"][sampler.next()])
        inputs, targets = probe_inputs(model, batch, bundle.horizon, spec["train_on"])
        loss = torch.mean(torch.square(prober(inputs) - targets))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(prober.parameters(), spec["grad_clip"])
        optimizer.step()
        scheduler.step()
        step += 1
        if step == 1 or step % spec["log_every"] == 0:
            logger.log({"stage": "probe", "step": step, "loss": loss.item(), "lr": scheduler.get_last_lr()[0]})
        if step % spec["eval_every"] == 0 or step == spec["steps"]:
            with torch.no_grad():
                errors = []
                for start in range(0, len(validation), spec["batch_size"]):
                    val_batch = batcher(validation[start:start + spec["batch_size"]])
                    val_inputs, val_targets = probe_inputs(model, val_batch, bundle.horizon, "rollout")
                    errors.append(torch.mean(torch.square(prober(val_inputs) - val_targets), dim=(1, 2)))
                value = float(torch.cat(errors).mean())
            logger.log({"stage": "probe_val", "step": step, "rollout_decoding_mse": value})
            if value < best:
                best = value
                save_checkpoint(payload(step), directory, "probe_best.pt")
        if step % spec["checkpoint_every"] == 0 or step == spec["steps"]:
            save_checkpoint(payload(step), directory, "probe_last.pt")
            save_checkpoint(payload(step), directory, f"probe_step{step:08d}.pt", keep=spec["keep_checkpoints"],
                            prefix="probe_step")
    return directory / "probe_best.pt"


# --------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("pretrain", "probe", "full"))
    parser.add_argument("--config", required=True, help="YAML file (config/train/*.yaml)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override one key, for example --set pretrain.steps=1000")
    parser.add_argument("--run-dir", help="output folder (default runs/<name>)")
    parser.add_argument("--resume", action="store_true", help="continue the stage from its last checkpoint")
    arguments = parser.parse_args(argv)
    config = load_config(arguments.config, arguments.set)
    run_dir = run_directory(config, arguments.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if arguments.command in ("pretrain", "full"):
        best = run_pretrain(config, run_dir, resume=arguments.resume)
        print(f"pretraining finished; best checkpoint {best}", flush=True)
    if arguments.command in ("probe", "full"):
        best = run_probe(config, run_dir, resume=arguments.resume)
        print(f"probe training finished; best checkpoint {best}", flush=True)
    if arguments.command == "full":
        from .evaluate import run_evaluation
        from .visualize import run_visualization

        run_evaluation(config, run_dir)
        run_visualization(config, run_dir)
    print(f"outputs in {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
