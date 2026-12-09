"""Turn kernel status codes into the reference's exceptions and messages."""

from __future__ import annotations

import numpy as np

from . import layout as L

__all__ = ["exception_for", "raise_for"]

_KINDS = {
    "FloatingPointError": FloatingPointError,
    "LinAlgError": np.linalg.LinAlgError,
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
}

def exception_for(status: int, value: float = 0.0, *, envelope_type: type | None = None) -> BaseException:
    """The exception the reference raises for ``status``; ``value`` fills a quoted number."""
    kind, template = L.ERROR_MESSAGES[int(status)]
    message = template.format(value=float(value))
    if kind == "EnvelopeViolation":
        if envelope_type is None:
            raise RuntimeError(f"envelope status {status} needs the runner's EnvelopeViolation type")
        return envelope_type(message)
    return _KINDS[kind](message)

def raise_for(status: int, aux: np.ndarray | None = None, *, envelope_type: type | None = None) -> None:
    """Raise for a non-zero status; ``aux[A_ERROR_VALUE]`` supplies a quoted number."""
    if int(status) == L.OK:
        return
    value = float(aux[L.A_ERROR_VALUE]) if aux is not None else 0.0
    raise exception_for(status, value, envelope_type=envelope_type)
