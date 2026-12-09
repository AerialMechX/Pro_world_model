'The one Numba decorator every compiled kernel uses, and its cache location.'

from __future__ import annotations

import hashlib
import os
from pathlib import Path

try:
    import numba
except ImportError as error:  # pragma: no cover - exercised only without numba
    raise ImportError(
        "the numba backend needs the 'numba' package (pip install numba, see requirements.txt); "
        "the numpy backend does not"
    ) from error

__all__ = ["CACHE_DIRECTORY", "CACHE_ROOT", "SOURCE_DIGEST", "jit", "source_files"]

_PACKAGE = Path(__file__).resolve().parent
_REPOSITORY = _PACKAGE.parents[1]

def source_files() -> list[Path]:
    """Every file whose code is compiled into the kernels."""
    files = sorted(_PACKAGE.rglob("*.py"))
    episode = _REPOSITORY / "datagen" / "compiled_episode.py"
    if episode.is_file():
        files.append(episode)
    return files

def _digest() -> str:
    digest = hashlib.sha256()
    for path in source_files():
        digest.update(path.relative_to(_REPOSITORY).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    digest.update(numba.__version__.encode("utf-8"))
    return digest.hexdigest()[:16]

SOURCE_DIGEST = _digest()
CACHE_ROOT = os.environ.get("NUMBA_CACHE_DIR") or str(
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "aerial_man_jepa" / "numba"
)
CACHE_DIRECTORY = str(Path(CACHE_ROOT) / f"kernels-{SOURCE_DIGEST}")

numba.config.CACHE_DIR = CACHE_DIRECTORY

jit = numba.njit(cache=True, nogil=True, error_model="numpy")
