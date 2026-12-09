'Pre-drawn standard normals from the reference generators.'

from __future__ import annotations

import numpy as np

__all__ = ["NormalBuffer"]

class NormalBuffer:
    """A growable window of standard normals; positions count from the generator's seeding."""

    def __init__(self, generator: np.random.Generator, block: int = 4096) -> None:
        self.generator = generator
        self.block = int(block)
        self.values = np.zeros(0)
        self.generated = 0  # normals drawn from the generator so far

    @property
    def start(self) -> int:
        """Stream position of ``values[0]``."""
        return self.generated - self.values.size

    def ensure(self, cursor: int, needed: int) -> int:
        """Make ``needed`` values available from ``cursor``; returns the (possibly moved) cursor."""
        if cursor + needed <= self.values.size:
            return cursor
        remaining = self.values[cursor:]
        count = max(self.block, needed)
        self.values = np.concatenate((remaining, self.generator.standard_normal(count)))
        self.generated += count
        return 0

    def consumed(self, cursor: int) -> int:
        """Stream position of ``cursor``: how many normals the consumers have taken."""
        return self.start + int(cursor)

    def cursor_for(self, position: int) -> int:
        """Cursor at stream ``position``, drawing ahead if needed (positions only move forward)."""
        if position < self.start:
            raise ValueError("cannot move a normal buffer back before its window")
        while position > self.generated:
            self.ensure(self.values.size, 1)
        return int(position - self.start)

    def normal(self, cursor: int, scale: float, size: int) -> tuple[np.ndarray, int]:
        """``generator.normal(0.0, scale, size)`` from the buffer; returns ``(values, cursor)``."""
        cursor = self.ensure(cursor, size)
        values = 0.0 + float(scale) * self.values[cursor:cursor + size]
        return values, cursor + size
