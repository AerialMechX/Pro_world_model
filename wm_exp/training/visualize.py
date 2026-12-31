"""Latent-prediction figures on held-out (test-split) trajectories.

    python -m training.visualize --run RUN_DIR

Figures written to ``<run>/figures``:

* ``latent_pca_rollouts.png``   predicted vs target latent paths in the plane of
  the first two principal components, one panel per held-out trajectory;
* ``latent_components.png``     the first three components over the horizon;
* ``error_vs_horizon.png``      latent and decoded error growth with baselines;
* ``decoded_rollouts.png``      prober-decoded physical states vs ground truth;
* ``training_curves.png``       losses and validation error during training.

Colors follow one entity everywhere: ground truth / target in blue, the model
rollout in orange, the hold-the-current-state baseline in aqua.  Numbers behind
the error figure are in ``<run>/eval/per_horizon_<split>.csv``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .config import load_config, run_directory  # noqa: E402
from .data import DataBundle  # noqa: E402
from .evaluate import load_prober, predict_windows, run_evaluation, sample_period  # noqa: E402
from .train import load_world_model  # noqa: E402
from .utils import atomic_write_json, read_jsonl, seed_everything, select_device  # noqa: E402

__all__ = ["run_visualization"]

# Reference palette (validated: slots 1-3 pass all-pairs CVD and normal-vision checks).
TRUTH, ROLLOUT, PERSISTENCE = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK_SECONDARY, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def _style() -> None:
    matplotlib.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK_SECONDARY, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY, "lines.linewidth": 1.8, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK,
    })


def _windows(bundle: DataBundle, split: str, count: int) -> np.ndarray:
    """One window per held-out trajectory (middle of its valid range), evenly spread."""
    anchors = bundle.anchors[split]
    episodes = sorted(set(anchors[:, 0].tolist()))
    picked = [episodes[i] for i in np.linspace(0, len(episodes) - 1, min(count, len(episodes))).astype(int)]
    rows = []
    for episode in picked:
        candidates = anchors[anchors[:, 0] == episode]
        rows.append(candidates[len(candidates) // 2])
    return np.asarray(rows, dtype=np.int64)


def _pca(latents: np.ndarray, components: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = latents.mean(axis=0)
    _, singular, basis = np.linalg.svd(latents - mean, full_matrices=False)
    explained = singular ** 2 / np.sum(singular ** 2)
    return mean, basis[:components], explained[:components]


def _unit(name: str) -> str:
    """Axis unit of a probe target, from its name."""
    if name.startswith("angular_velocity") or (name.startswith("joint") and name.endswith("_velocity")):
        return "rad/s"
    if "velocity" in name:
        return "m/s"
    if "position" in name and not name.startswith("joint") or name == "gripper_opening":
        return "m"
    if name.startswith("joint") and name.endswith("_position") or name == "yaw_change":
        return "rad"
    if name == "payload_attached":
        return "0/1"
    return ""


def _label(entry: Mapping[str, Any], anchor: int, period: float) -> str:
    return f"{entry['scenario'].replace('_', ' ')}\nheld-out {entry['trajectory_id'][5:11]}, t = {anchor * period:.2f} s"


def _figure_latent_paths(out, anchors, bundle, period, projection, directory: Path) -> Path:
    mean, basis, explained = projection
    count = len(anchors)
    figure, axes = plt.subplots(1, count, figsize=(3.3 * count, 3.4), squeeze=False)
    for index, axis in enumerate(axes[0]):
        target = (out["encoded"][index] - mean) @ basis[:2].T
        start = (out["context"][index] - mean) @ basis[:2].T
        predicted = np.vstack((start, (out["predicted"][index] - mean) @ basis[:2].T))
        axis.plot(target[:, 0], target[:, 1], color=TRUTH, label="target latent (true future)")
        axis.plot(predicted[:, 0], predicted[:, 1], color=ROLLOUT, linestyle="--", label="predicted rollout")
        axis.plot(*target[0], "o", color=INK, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
        axis.plot(*target[-1], "o", color=TRUTH, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
        axis.plot(*predicted[-1], "o", color=ROLLOUT, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
        entry = bundle.entries[int(anchors[index, 0])]
        axis.set_title(_label(entry, int(anchors[index, 1]), period), fontsize=8.5)
        axis.set_xlabel(f"PC1 ({explained[0]:.0%} of variance)")
        axis.set_ylabel(f"PC2 ({explained[1]:.0%})" if index == 0 else "")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    figure.suptitle(f"Latent rollouts over {bundle.horizon * period:.1f} s on held-out trajectories "
                    "(black dot: start)", x=0.01, ha="left", y=1.11, fontsize=11, fontweight="semibold")
    figure.tight_layout()
    path = directory / "latent_pca_rollouts.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _figure_components(out, anchors, bundle, period, projection, directory: Path) -> Path:
    mean, basis, explained = projection
    shown = min(2, len(anchors))
    figure, axes = plt.subplots(3, shown, figsize=(4.4 * shown, 6.2), squeeze=False, sharex=True)
    time = np.arange(bundle.horizon + 1) * period
    for column in range(shown):
        target = (out["encoded"][column] - mean) @ basis.T
        predicted = np.vstack(((out["context"][column] - mean) @ basis.T, (out["predicted"][column] - mean) @ basis.T))
        for row in range(3):
            axis = axes[row, column]
            axis.plot(time, target[:, row], color=TRUTH, label="target latent")
            axis.plot(time, predicted[:, row], color=ROLLOUT, linestyle="--", label="predicted rollout")
            axis.set_ylabel(f"PC{row + 1} ({explained[row]:.0%})")
            if row == 0:
                entry = bundle.entries[int(anchors[column, 0])]
                axis.set_title(_label(entry, int(anchors[column, 1]), period), fontsize=8.5)
        axes[-1, column].set_xlabel("prediction horizon (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    figure.tight_layout()
    path = directory / "latent_components.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _figure_errors(rows: list[dict[str, str]], split: str, directory: Path) -> Path:
    seconds = np.asarray([float(r["seconds"]) for r in rows])
    rollout = np.asarray([float(r["latent_rollout"]) for r in rows])
    persistence = np.asarray([float(r["latent_persistence"]) for r in rows])
    teacher = np.asarray([float(r["latent_teacher"]) for r in rows])
    decoded = "decoded_rollout_nrmse" in rows[0]
    figure, axes = plt.subplots(1, 3 if decoded else 2, figsize=(13 if decoded else 8.8, 3.6))
    axis = axes[0]
    axis.plot(seconds, rollout, color=ROLLOUT, label="model rollout")
    axis.plot(seconds, persistence, color=PERSISTENCE, linestyle="--", label="hold starting latent")
    axis.set_title("Latent error vs target (relative to variance)")
    axis.set_xlabel("prediction horizon (s)")
    axis.set_ylabel("MSE / target variance")
    axis.set_ylim(bottom=0)
    axis.legend(loc="upper left")
    axis = axes[1]
    axis.plot(seconds, rollout / np.maximum(teacher, 1e-12), color=ROLLOUT)
    axis.axhline(1.0, color=AXIS, linewidth=1.0)
    axis.set_title("Compounding ratio (rollout / one-step error)")
    axis.set_xlabel("prediction horizon (s)")
    axis.set_ylabel("ratio")
    if decoded:
        axis = axes[2]
        series = [("decoded_encoded_nrmse", TRUTH, "-.", "decoding the true latent"),
                  ("decoded_rollout_nrmse", ROLLOUT, "-", "model rollout"),
                  ("decoded_persistence_nrmse", PERSISTENCE, "--", "hold current state")]
        top = 0.0
        for key, color, style, label in series:
            values = [float(r[key]) for r in rows]
            top = max(top, max(values))
            axis.plot(seconds, values, color=color, linestyle=style, label=label)
        axis.set_title("Decoded physical state error")
        axis.set_xlabel("prediction horizon (s)")
        axis.set_ylabel("RMSE / channel std, averaged")
        axis.set_ylim(0, 1.5 * top)   # headroom keeps the legend clear of the lines
        axis.legend(loc="upper left", ncol=1)
    figure.suptitle(f"Error growth on the {split} split (held-out trajectories)", x=0.01, ha="left",
                    fontsize=11, fontweight="semibold")
    figure.tight_layout()
    path = directory / "error_vs_horizon.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _figure_decoded(out, anchors, bundle, period, channels, directory: Path) -> Path | None:
    if "decoded_rollout" not in out:
        return None
    names = [name for name in channels if name in bundle.probe_targets] or bundle.probe_targets[:6]
    shown = min(2, len(anchors))
    scale, offset = bundle.normalizer.probe_std, bundle.normalizer.probe_mean
    figure, axes = plt.subplots(len(names), shown, figsize=(4.4 * shown, 1.75 * len(names) + 0.8),
                                squeeze=False, sharex=True)
    time = np.arange(bundle.horizon + 1) * period
    for column in range(shown):
        truth = out["truth"][column] * scale + offset
        decoded = out["decoded_rollout"][column] * scale + offset
        for row, name in enumerate(names):
            index = bundle.probe_targets.index(name)
            axis = axes[row, column]
            axis.plot(time, truth[:, index], color=TRUTH, label="ground truth")
            axis.plot(time, decoded[:, index], color=ROLLOUT, linestyle="--", label="decoded rollout")
            axis.plot(time, np.full_like(time, truth[0, index]), color=PERSISTENCE, linestyle=":",
                      label="hold current state")
            unit = _unit(name)
            axis.set_ylabel(name.replace("_", " ") + (f" ({unit})" if unit else ""), fontsize=8)
            if row == 0:
                entry = bundle.entries[int(anchors[column, 0])]
                axis.set_title(_label(entry, int(anchors[column, 1]), period), fontsize=8.5)
        axes[-1, column].set_xlabel("prediction horizon (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    figure.tight_layout()
    path = directory / "decoded_rollouts.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _figure_training(run_dir: Path, directory: Path) -> Path | None:
    pretrain = read_jsonl(run_dir / "logs" / "pretrain.jsonl")
    probe = read_jsonl(run_dir / "logs" / "probe.jsonl")
    train = [r for r in pretrain if r.get("stage") == "pretrain"]
    validation = [r for r in pretrain if r.get("stage") == "pretrain_val"]
    if not train:
        return None
    panels = 4 if probe else 3
    figure, axes = plt.subplots(1, panels, figsize=(3.6 * panels, 3.2))
    steps = [r["step"] for r in train]
    axes[0].plot(steps, [r["prediction"] for r in train], color=ROLLOUT)
    axes[0].set_title("Latent prediction loss")
    axes[0].set_yscale("log")
    series = [(key, color, label) for key, color, label in (("sigreg_context", TRUTH, "context latent"),
                                                              ("sigreg_rollout", ROLLOUT, "rollout"))
              if key in train[0]]
    for key, color, label in series:
        axes[1].plot(steps, [r[key] for r in train], color=color, label=label)
    axes[1].set_title("SIGReg statistic" + ("" if len(series) > 1 else " (context latent)"))
    axes[1].set_yscale("log")
    if len(series) > 1:
        axes[1].legend(loc="best")
    if validation:
        axes[2].plot([r["step"] for r in validation], [r["relative_error"] for r in validation], color=ROLLOUT,
                     marker="o", markersize=5, markeredgecolor=SURFACE)
    axes[2].set_title("Validation rollout error (relative)")
    axes[2].set_ylim(bottom=0)
    if probe:
        rows = [r for r in probe if r.get("stage") == "probe"]
        axes[3].plot([r["step"] for r in rows], [r["loss"] for r in rows], color=ROLLOUT)
        axes[3].set_title("Prober loss (normalized MSE)")
        axes[3].set_yscale("log")
    for axis in axes:
        axis.set_xlabel("step")
    figure.tight_layout()
    path = directory / "training_curves.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def run_visualization(config: Mapping[str, Any], run_dir: Path, *, split: str | None = None,
                      which: str = "best") -> list[Path]:
    spec = config["visualize"]
    split = split or spec["split"]
    seed_everything(config["seed"], deterministic=config["deterministic"], num_threads=config["num_threads"])
    device = select_device(config["device"])
    model, bundle, _ = load_world_model(run_dir, config, device, which)
    prober = load_prober(run_dir, model, bundle, device, which)
    if len(bundle.anchors[split]) == 0:
        raise ValueError(f"the {split} split has no windows to visualize")
    _style()
    directory = run_dir / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    period = sample_period(bundle)
    anchors = _windows(bundle, split, spec["num_windows"])
    batcher = bundle.batcher(device)
    with torch.no_grad():
        out = {k: v.cpu().numpy() for k, v in predict_windows(model, prober, batcher(anchors), bundle.horizon).items()}
        # Principal axes of target latents from up to 256 windows of the same split.
        pool = bundle.anchors[split]
        pool = pool[np.linspace(0, len(pool) - 1, min(256, len(pool))).astype(int)]
        encoded = []
        for start in range(0, len(pool), 64):
            batch = batcher(pool[start:start + 64])
            encoded.append(model.targets(batch["observations"], batch["actions"], bundle.horizon, batch.get("images"),
                                         batch.get("image_index")).cpu().numpy())
    latents = np.concatenate(encoded).reshape(-1, model.latent_dim)
    projection = _pca(latents)

    csv_path = run_dir / "eval" / f"per_horizon_{split}.csv"
    if not csv_path.exists():
        run_evaluation(config, run_dir, split=split, which=which)
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))

    paths = [
        _figure_latent_paths(out, anchors, bundle, period, projection, directory),
        _figure_components(out, anchors, bundle, period, projection, directory),
        _figure_errors(rows, split, directory),
        _figure_decoded(out, anchors, bundle, period, spec["channels"], directory),
        _figure_training(run_dir, directory),
    ]
    paths = [path for path in paths if path is not None]
    atomic_write_json({
        "split": split,
        "figures": [path.name for path in paths],
        "windows": [{"trajectory_id": bundle.entries[int(e)]["trajectory_id"],
                     "scenario": bundle.entries[int(e)]["scenario"], "anchor_step": int(t),
                     "anchor_time_s": float(t * period)} for e, t in anchors],
        "pca_explained_variance": projection[2].tolist(),
    }, directory / "index.json")
    print(f"wrote {len(paths)} figures to {directory}", flush=True)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run directory (contains config.resolved.yaml)")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    arguments = parser.parse_args(argv)
    run_dir = Path(arguments.run)
    config = load_config(run_dir / "config.resolved.yaml", arguments.set)
    run_visualization(config, run_directory(config, run_dir), split=arguments.split, which=arguments.checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
