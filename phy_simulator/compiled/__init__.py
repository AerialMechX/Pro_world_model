'Compiled (Numba, float64) backend of the simulator.'

from __future__ import annotations

import importlib.util

__all__ = ["CompiledAerialManipulatorSimulator", "numba_available", "require_numba"]

def numba_available() -> bool:
    return importlib.util.find_spec("numba") is not None

def require_numba() -> None:
    """Raise a clear error when the numba backend is requested without Numba installed."""
    if not numba_available():
        raise ImportError(
            "backend 'numba' needs the 'numba' package: pip install numba (see requirements.txt); "
            "the default backend 'numpy' does not need it"
        )

def __getattr__(name: str):
    if name == "CompiledAerialManipulatorSimulator":
        require_numba()
        from .simulator import CompiledAerialManipulatorSimulator

        return CompiledAerialManipulatorSimulator
    raise AttributeError(name)
