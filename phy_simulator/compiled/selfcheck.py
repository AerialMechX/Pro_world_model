"""Check that the kernels' arithmetic is NumPy's, bit for bit, on this machine.

:mod:`.kernels.blas` reproduces the fused multiply-add order of the OpenBLAS
kernels NumPy uses here.  OpenBLAS selects kernels by CPU, so on a machine with
other kernels the emulation could silently stop matching.  This check compares
every emulated product, and the native routines, with NumPy on random inputs;
the numba backend refuses to run if anything differs.
"""

from __future__ import annotations

import numpy as np

__all__ = ["arithmetic_mismatches", "require_exact_arithmetic"]


def arithmetic_mismatches(samples: int = 500, seed: int = 20260914) -> list[str]:
    """Names of the primitives that differ from NumPy on ``samples`` random inputs."""
    from .kernels import blas

    rng = np.random.default_rng(seed)
    nat = blas.make_native_scratch()
    failures: dict[str, int] = {}

    def check(name: str, expected, actual) -> None:
        expected = np.asarray(expected, dtype=np.float64).reshape(-1)
        actual = np.asarray(actual, dtype=np.float64).reshape(-1)
        if expected.shape != actual.shape or not np.array_equal(expected.view(np.int64), actual.view(np.int64)):
            failures[name] = failures.get(name, 0) + 1

    def t9(matrix):
        return tuple(float(value) for value in np.asarray(matrix).reshape(-1))

    from .kernels import math3d

    from ..math3d import clip as numpy_clip

    zeros = (-0.0, 0.0)
    for x in (-0.5, -0.0, 0.0, 0.5, np.nan):
        for lower in zeros + (-1.0,):
            for upper in zeros + (1.0,):
                if lower > upper:
                    continue
                check("clip scalar bounds", numpy_clip(np.array([x]), lower, upper), math3d.clip(x, lower, upper))
                check("clip array bounds", numpy_clip(np.array([x]), np.array([lower]), np.array([upper])),
                      math3d.clip_bounds(x, lower, upper))
                check("maximum", np.maximum(np.array([x]), lower), math3d.maximum(x, lower))
                check("minimum", np.minimum(np.array([x]), upper), math3d.minimum(x, upper))

    for _ in range(samples):
        a, b = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
        u, v = rng.normal(size=3), rng.normal(size=3)
        j = rng.normal(size=(3, 2))
        q, r = rng.normal(size=4), rng.normal(size=4)
        check("dot2", u[:2] @ v[:2], blas.dot2(u[0], u[1], v[0], v[1]))
        check("dot3", u @ v, blas.dot3(tuple(u), tuple(v)))
        check("dot4", q.dot(r), blas.dot4(tuple(q), tuple(r)))
        check("norm3", np.linalg.norm(u), blas.norm3(tuple(u)))
        check("gemv", a @ u, blas.gemv(t9(a), tuple(u)))
        check("gemv_t", a.T @ u, blas.gemv_t(t9(a), tuple(u)))
        check("gemv_t strided", a.T @ b[:, 1], blas.gemv_t(t9(a), tuple(b[:, 1])))
        check("gemv_cols", j @ u[:2], blas.gemv_cols(tuple(j[:, 0]), tuple(j[:, 1]), u[0], u[1]))
        check("gemm", a @ b, blas.gemm(t9(a), t9(b)))
        check("gemm a.T b", a.T @ b, blas.gemm(t9(a.T), t9(b)))
        check("gemm a b.T", a @ b.T, blas.gemm(t9(a), t9(b.T)))
        check("gemm_col", (a @ j)[:, 1], blas.gemm_col(t9(a), tuple(j[:, 1])))
        check("sandwich", a @ b @ a.T, blas.sandwich(t9(a), t9(b)))
        inertia = b @ b.T
        expected = j.T @ inertia @ j
        check("quadratic_form", expected, blas.quadratic_form_columns(tuple(j[:, 0]), tuple(j[:, 1]), t9(inertia)))
        check("syrk", (j.T @ j)[0, 1], blas.dot3(tuple(j[:, 0]), tuple(j[:, 1])))
        x = float(rng.normal() * 3.0)
        check("tanh", np.tanh(x), blas.tanh1(nat, x))
        check("tanh4", np.tanh(q), blas.tanh4(nat, tuple(q)))
        check("sin", np.sin(x), blas.sin1(nat, x))
        check("cos", np.cos(x), blas.cos1(nat, x))
        y = float(rng.uniform(-1.0, 1.0))
        check("arccos", np.arccos(y), blas.arccos1(nat, y))
        check("arcsin", np.arcsin(y), blas.arcsin1(nat, y))
        wide = rng.normal(size=(3, 8))
        x8 = rng.normal(size=8)
        out = np.zeros(8)
        blas.matvec(wide, 3, 8, x8, out)
        check("dgemv 3x8", wide @ x8, out[:3])
        blas.matvec_transposed(wide, 3, 8, u, out)
        check("dgemv 8x3", wide.T @ u, out)
        m = rng.normal(size=(8, 8))
        m = m @ m.T + np.eye(8)
        rhs = rng.normal(size=8)
        solved = np.zeros(8)
        blas.solve_vector(nat, m, 8, rhs, solved)
        check("dgesv", np.linalg.solve(m, rhs), solved)
        inverse = np.zeros((8, 8))
        blas.inverse(nat, m, 8, inverse)
        check("inv", np.linalg.inv(m), inverse)
        _, condition = blas.condition_number(nat, m, 8)
        check("cond", np.linalg.cond(m), condition)
    return sorted(f"{name} ({count}/{samples})" for name, count in failures.items())


def require_exact_arithmetic(samples: int = 200) -> None:
    """Raise if the kernels would not reproduce NumPy's arithmetic on this machine."""
    failures = arithmetic_mismatches(samples)
    if failures:
        raise RuntimeError(
            "the numba backend does not reproduce NumPy's arithmetic on this machine (OpenBLAS kernels "
            f"differ from the ones it emulates): {', '.join(failures)}; use backend 'numpy'")
