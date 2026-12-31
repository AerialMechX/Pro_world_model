"""Seeding, devices, paths, atomic writes, and JSONL logging."""

from __future__ import annotations

import json
import os
import platform
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .config import REPOSITORY_ROOT

__all__ = ["JsonlLogger", "atomic_write_json", "environment_info", "read_jsonl", "resolve_path",
           "limit_gpu_memory", "seed_everything", "select_device"]


def seed_everything(seed: int, *, deterministic: bool = True, num_threads: int | None = None) -> None:
    """Seed every random source and request deterministic kernels."""
    if deterministic:
        # Must be set before the first CUDA call for deterministic cuBLAS.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if num_threads:
        torch.set_num_threads(int(num_threads))
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def limit_gpu_memory(device: torch.device, fraction: float | None) -> None:
    if fraction is not None and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(fraction), device.index or 0)


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def environment_info(device: torch.device | None = None) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device) if device is not None else None,
        "cuda_available": torch.cuda.is_available(),
        "torch_threads": torch.get_num_threads(),
    }


def resolve_path(path: str | Path) -> Path:
    """Absolute path; relative paths are tried against the CWD, then the repository root."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    if (Path.cwd() / candidate).exists():
        return (Path.cwd() / candidate).resolve()
    return (REPOSITORY_ROOT / candidate).resolve()


def atomic_write_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}-", delete=False) as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


class JsonlLogger:
    """Append one JSON object per line and echo a compact summary."""

    def __init__(self, path: str | Path, *, echo: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self.start = time.time()

    def log(self, record: Mapping[str, Any]) -> None:
        entry = {"wall_time_s": round(time.time() - self.start, 3), **record}
        with self.path.open("a") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        if self.echo:
            shown = " ".join(f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}"
                             for key, value in entry.items())
            print(shown, flush=True)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
