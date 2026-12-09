'Bit-exact counterparts of the NumPy products and solves the reference uses.'

from __future__ import annotations

import math

import numpy as np

from .._jit import jit
from .. import layout as L
from ..native import (
    COL_MAJOR,
    ROW_MAJOR,
    TRANS,
    address,
    arccos_loop,
    arcsin_loop,
    cos_loop,
    dgemv,
    dgesdd,
    dgesv,
    fma,
    null_pointer,
    pointer,
    sin_loop,
    tanh_loop,
)

_WORK = 4096

def make_native_scratch():
    """Scratch for native calls: loop arguments, Fortran copies, pivots, SVD workspace."""
    return (
        np.zeros(2, dtype=np.uint64),   # 0 ufunc loop args (char **)
        np.zeros(1, dtype=np.int64),    # 1 ufunc loop dimensions
        np.zeros(2, dtype=np.int64),    # 2 ufunc loop steps
        np.zeros(16),                   # 3 ufunc input
        np.zeros(16),                   # 4 ufunc output
        np.zeros(8, dtype=np.int64),    # 5 LAPACK integer arguments
        np.zeros(14 * 14),              # 6 Fortran-ordered matrix
        np.zeros(14 * 14),              # 7 Fortran-ordered right-hand side
        np.zeros(16, dtype=np.int64),   # 8 pivots
        np.zeros(16),                   # 9 singular values
        np.zeros(_WORK),                # 10 SVD workspace
        np.zeros(8 * 16, dtype=np.int64),  # 11 SVD integer workspace
        np.zeros(1),                    # 12 unused u / vt
        np.zeros(1, dtype=np.uint8),    # 13 jobz
        np.zeros((3, 8)),               # 14 Jacobian rows (Jv or Jw)
        np.zeros(14),                   # 15 vector argument
        np.zeros(14),                   # 16 vector result
    )

@jit
def dot2(a0, a1, b0, b1):
    """``ddot`` of two 2-vectors."""
    return fma(a1, b1, a0 * b0)

@jit
def dot3(a, b):
    """``ddot`` of two 3-vectors."""
    return fma(a[2], b[2], fma(a[1], b[1], a[0] * b[0]))

@jit
def dot4(a, b):
    """``ddot`` of two 4-vectors."""
    return fma(a[3], b[3], fma(a[2], b[2], fma(a[1], b[1], a[0] * b[0])))

@jit
def norm2(a0, a1):
    """``np.linalg.norm`` of a 2-vector."""
    return math.sqrt(dot2(a0, a1, a0, a1))

@jit
def norm3(a):
    """``np.linalg.norm`` of a 3-vector."""
    return math.sqrt(dot3(a, a))

@jit
def gemv(m, v):
    """``m @ v`` for a C-ordered 3x3 ``m`` (row-major 9-tuple)."""
    return (fma(m[2], v[2], fma(m[0], v[0], m[1] * v[1])),
            fma(m[5], v[2], fma(m[3], v[0], m[4] * v[1])),
            fma(m[8], v[2], fma(m[6], v[0], m[7] * v[1])))

@jit
def gemv_t(m, v):
    """``m.T @ v`` for a C-ordered 3x3 ``m``."""
    return (fma(m[6], v[2], fma(m[3], v[1], m[0] * v[0])),
            fma(m[7], v[2], fma(m[4], v[1], m[1] * v[0])),
            fma(m[8], v[2], fma(m[5], v[1], m[2] * v[0])))

@jit
def gemv_cols(c0, c1, x0, x1):
    """``J @ [x0, x1]`` for a C-ordered (3, 2) ``J`` given as its columns."""
    return (fma(c0[0], x0, c1[0] * x1), fma(c0[1], x0, c1[1] * x1), fma(c0[2], x0, c1[2] * x1))

@jit
def gemm(a, b):
    """``a @ b`` for 3x3 matrices (row-major 9-tuples), any operand transposition."""
    return (fma(a[2], b[6], fma(a[1], b[3], a[0] * b[0])),
            fma(a[2], b[7], fma(a[1], b[4], a[0] * b[1])),
            fma(a[2], b[8], fma(a[1], b[5], a[0] * b[2])),
            fma(a[5], b[6], fma(a[4], b[3], a[3] * b[0])),
            fma(a[5], b[7], fma(a[4], b[4], a[3] * b[1])),
            fma(a[5], b[8], fma(a[4], b[5], a[3] * b[2])),
            fma(a[8], b[6], fma(a[7], b[3], a[6] * b[0])),
            fma(a[8], b[7], fma(a[7], b[4], a[6] * b[1])),
            fma(a[8], b[8], fma(a[7], b[5], a[6] * b[2])))

@jit
def gemm_col(a, c):
    """One column of ``a @ C`` for a 3x3 ``a`` and a (3, k) ``C`` (``dgemm``)."""
    return (fma(a[2], c[2], fma(a[1], c[1], a[0] * c[0])),
            fma(a[5], c[2], fma(a[4], c[1], a[3] * c[0])),
            fma(a[8], c[2], fma(a[7], c[1], a[6] * c[0])))

@jit
def transpose(m):
    return (m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8])

@jit
def sandwich(r, inertia):
    """``r @ inertia @ r.T``."""
    return gemm(gemm(r, inertia), transpose(r))

@jit
def quadratic_form_columns(a0, a1, inertia):
    """``A.T @ inertia @ A`` for a (3, 2) ``A`` given as columns: ``(m00, m01, m10, m11)``."""

    p0 = (fma(a0[2], inertia[6], fma(a0[1], inertia[3], a0[0] * inertia[0])),
          fma(a0[2], inertia[7], fma(a0[1], inertia[4], a0[0] * inertia[1])),
          fma(a0[2], inertia[8], fma(a0[1], inertia[5], a0[0] * inertia[2])))
    p1 = (fma(a1[2], inertia[6], fma(a1[1], inertia[3], a1[0] * inertia[0])),
          fma(a1[2], inertia[7], fma(a1[1], inertia[4], a1[0] * inertia[1])),
          fma(a1[2], inertia[8], fma(a1[1], inertia[5], a1[0] * inertia[2])))
    return dot3(p0, a0), dot3(p0, a1), dot3(p1, a0), dot3(p1, a1)

@jit
def _loop_arguments(nat, count):
    arguments, dimensions, steps, values_in, values_out = nat[0], nat[1], nat[2], nat[3], nat[4]
    arguments[0] = address(values_in)
    arguments[1] = address(values_out)
    dimensions[0] = count
    steps[0] = 8
    steps[1] = 8

@jit
def tanh1(nat, x):
    """``np.tanh(x)``."""
    nat[3][0] = x
    _loop_arguments(nat, 1)
    tanh_loop(pointer(nat[0]), pointer(nat[1]), pointer(nat[2]), null_pointer())
    return nat[4][0]

@jit
def tanh2(nat, x0, x1):
    """``np.tanh`` of a 2-vector."""
    values = nat[3]
    values[0] = x0
    values[1] = x1
    _loop_arguments(nat, 2)
    tanh_loop(pointer(nat[0]), pointer(nat[1]), pointer(nat[2]), null_pointer())
    return nat[4][0], nat[4][1]

@jit
def tanh4(nat, x):
    """``np.tanh`` of a 4-vector given as a tuple."""
    values = nat[3]
    for i in range(4):
        values[i] = x[i]
    _loop_arguments(nat, 4)
    tanh_loop(pointer(nat[0]), pointer(nat[1]), pointer(nat[2]), null_pointer())
    out = nat[4]
    return out[0], out[1], out[2], out[3]

@jit
def arccos1(nat, x):
    """``np.arccos(x)``."""
    nat[3][0] = x
    _loop_arguments(nat, 1)
    arccos_loop(pointer(nat[0]), pointer(nat[1]), pointer(nat[2]), null_pointer())
    return nat[4][0]

@jit
def sin1(nat, x):
    """``np.sin(x)``."""
    nat[3][0] = x
    _loop_arguments(nat, 1)
    sin_loop(pointer(nat[0]), pointer(nat[1]), pointer(nat[2]), null_pointer())
    return nat[4][0]

@jit
def cos1(nat, x):
    """``np.cos(x)``."""
    nat[3][0] = x
    _loop_arguments(nat, 1)
    cos_loop(pointer(nat[0]), pointer(nat[1]), pointer(nat[2]), null_pointer())
    return nat[4][0]

@jit
def arcsin1(nat, x):
    """``np.arcsin(x)``."""
    nat[3][0] = x
    _loop_arguments(nat, 1)
    arcsin_loop(pointer(nat[0]), pointer(nat[1]), pointer(nat[2]), null_pointer())
    return nat[4][0]

@jit
def matvec(a, rows, columns, x, y):
    """``A @ x`` for a C-ordered ``A`` (``rows`` x ``columns``, leading dimension
    ``a.shape[1]``): NumPy calls ``cblas_dgemv(ColMajor, Trans, columns, rows, ...)``."""
    dgemv(COL_MAJOR, TRANS, columns, rows, 1.0, pointer(a), a.shape[1], pointer(x), 1, 0.0, pointer(y), 1)

@jit
def matvec_transposed(a, rows, columns, x, y):
    """``A.T @ x`` for a C-ordered ``A`` (``rows`` x ``columns``): NumPy calls
    ``cblas_dgemv(RowMajor, Trans, rows, columns, ...)`` on ``A``'s buffer."""
    dgemv(ROW_MAJOR, TRANS, rows, columns, 1.0, pointer(a), a.shape[1], pointer(x), 1, 0.0, pointer(y), 1)

@jit
def _element(array, index):
    return pointer(array[index:index + 1])

@jit
def _gesv(nat, n, nrhs):
    integers = nat[5]
    integers[0] = n
    integers[1] = nrhs
    integers[2] = n
    integers[3] = n
    integers[4] = 0
    dgesv(_element(integers, 0), _element(integers, 1), pointer(nat[6]), _element(integers, 2), pointer(nat[8]),
          pointer(nat[7]), _element(integers, 3), _element(integers, 4))
    return integers[4]

@jit
def solve_vector(nat, matrix, n, rhs, out):
    """``out[:n] = np.linalg.solve(matrix[:n, :n], rhs[:n])`` (``dgesv``, one right-hand side)."""
    a = nat[6]
    b = nat[7]
    for j in range(n):
        for i in range(n):
            a[j * n + i] = matrix[i, j]
        b[j] = rhs[j]
    if _gesv(nat, n, 1) > 0:
        return L.ERR_SINGULAR
    for i in range(n):
        out[i] = b[i]
    return L.OK

@jit
def solve_matrix(nat, matrix, n, rhs, columns, out):
    """``out = np.linalg.solve(matrix, rhs)`` for an ``n`` x ``columns`` right-hand side."""
    a = nat[6]
    b = nat[7]
    for j in range(n):
        for i in range(n):
            a[j * n + i] = matrix[i, j]
    for j in range(columns):
        for i in range(n):
            b[j * n + i] = rhs[i, j]
    if _gesv(nat, n, columns) > 0:
        return L.ERR_SINGULAR
    for j in range(columns):
        for i in range(n):
            out[i, j] = b[j * n + i]
    return L.OK

@jit
def inverse(nat, matrix, n, out):
    """``out[:n, :n] = np.linalg.inv(matrix[:n, :n])``: ``dgesv`` against the identity."""
    a = nat[6]
    b = nat[7]
    for j in range(n):
        for i in range(n):
            a[j * n + i] = matrix[i, j]
            b[j * n + i] = 1.0 if i == j else 0.0
    if _gesv(nat, n, n) > 0:
        return L.ERR_SINGULAR
    for j in range(n):
        for i in range(n):
            out[i, j] = b[j * n + i]
    return L.OK

@jit
def _gesdd(nat, n, lwork):
    integers = nat[5]
    integers[0] = n
    integers[1] = n
    integers[2] = n
    integers[3] = 1
    integers[4] = 1
    integers[5] = lwork
    integers[6] = 0
    nat[13][0] = 78  # 'N': singular values only
    dgesdd(pointer(nat[13]), _element(integers, 0), _element(integers, 1), pointer(nat[6]), _element(integers, 2),
           pointer(nat[9]), pointer(nat[12]), _element(integers, 3), pointer(nat[12]), _element(integers, 4),
           pointer(nat[10]), _element(integers, 5), pointer(nat[11]), _element(integers, 6))
    return integers[6]

@jit
def condition_number(nat, matrix, n):
    """``np.linalg.cond(matrix[:n, :n])``: ``dgesdd`` singular values, ``s[0] / s[-1]``.

    Returns ``(status, value)``; NaN input is NumPy's "SVD did not converge".
    """
    has_nan = False
    for i in range(n):
        for j in range(n):
            if matrix[i, j] != matrix[i, j]:
                has_nan = True
    a = nat[6]
    for j in range(n):
        for i in range(n):
            a[j * n + i] = matrix[i, j]
    if _gesdd(nat, n, -1) != 0:
        return L.ERR_SVD, np.nan
    lwork = int(nat[10][0])
    if lwork < 1:
        lwork = 1
    if lwork > _WORK:
        return L.ERR_QUEUE_OVERFLOW, np.nan
    for j in range(n):
        for i in range(n):
            a[j * n + i] = matrix[i, j]
    if _gesdd(nat, n, lwork) != 0:
        return L.ERR_SVD, np.nan
    values = nat[9]
    value = values[0] / values[n - 1]
    if value != value and not has_nan:
        value = np.inf
    return L.OK, value
