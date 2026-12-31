"""Checkpoints: atomic writes, exact resume, best/last tracking, retention.

A checkpoint stores everything needed to continue or to evaluate without the
original config file: model and optimizer state, scheduler step, sampler and
random-number states, the normalizer, data fingerprint, and resolved config.
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import tempfile
from typing import Any, Mapping

import numpy as np
import torch

__all__ = ["CHECKPOINT_FORMAT", "capture_rng", "load_checkpoint", "restore_rng", "save_checkpoint"]

CHECKPOINT_FORMAT = "aerial-jepa-checkpoint-v1"


def capture_rng() -> dict[str, Any]:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # load_checkpoint(map_location="cuda") moves these ByteTensors to the GPU; the setters need CPU tensors.
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_checkpoint(payload: Mapping[str, Any], directory: str | Path, name: str, *,
                    keep: int | None = None, prefix: str | None = None) -> Path:
    """Write ``directory/name`` atomically; optionally prune ``prefix*`` files to ``keep``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    with tempfile.NamedTemporaryFile(dir=directory, prefix=f".{name}-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save({"format": CHECKPOINT_FORMAT, **payload}, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    if keep is not None and prefix is not None:
        numbered = sorted(directory.glob(f"{prefix}*.pt"))
        for old in numbered[:-keep]:
            old.unlink(missing_ok=True)
    return target


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    # weights_only=False: checkpoints hold numpy RNG states and plain metadata
    # written by this package; load only checkpoints you created.
    data = torch.load(Path(path), map_location=map_location, weights_only=False)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    return data
