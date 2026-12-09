'The routines NumPy itself runs, made callable from the kernels.'

from __future__ import annotations

import ctypes
import glob
import os

import numpy as np
from llvmlite import binding as llvm
from llvmlite import ir
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic

__all__ = [
    "address", "arccos_loop", "arcsin_loop", "cos_loop", "dgemv", "dgesdd", "dgesv", "fma", "null_pointer",
    "pointer", "sin_loop", "tanh_loop", "ROW_MAJOR", "COL_MAJOR", "NO_TRANS", "TRANS",
]

ROW_MAJOR, COL_MAJOR, NO_TRANS, TRANS = 101, 102, 111, 112
_NPY_DOUBLE = 12

def _openblas() -> ctypes.CDLL:
    directory = os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs")
    candidates = sorted(glob.glob(os.path.join(directory, "libscipy_openblas64_*.so")))
    if not candidates:
        raise ImportError("the numba backend needs NumPy's bundled scipy-openblas64 (numpy.libs) to reproduce "
                          "NumPy's matrix arithmetic; this NumPy build does not ship it")
    return ctypes.CDLL(candidates[0])

def _ufunc_float64_loop(ufunc: np.ufunc) -> int:
    """Address of ``ufunc``'s float64 -> float64 inner loop (PyUFuncObject.functions)."""
    base = id(ufunc)

    def pointer_at(offset: int) -> int:
        return ctypes.c_void_p.from_address(base + offset).value or 0

    nin, nout, nargs = (ctypes.c_int.from_address(base + offset).value for offset in (16, 20, 24))
    name = ctypes.string_at(pointer_at(56)).decode("ascii", "replace")
    if (nin, nout, nargs) != (1, 1, 2) or name != ufunc.__name__:
        raise ImportError(f"unexpected PyUFuncObject layout for np.{ufunc.__name__}; unsupported NumPy build")
    ntypes = ctypes.c_int.from_address(base + 48).value
    codes = ctypes.string_at(pointer_at(64), ntypes * nargs)
    functions = pointer_at(32)
    for index in range(ntypes):
        if codes[index * nargs:(index + 1) * nargs] == bytes([_NPY_DOUBLE] * nargs):
            return ctypes.c_void_p.from_address(functions + 8 * index).value
    raise ImportError(f"np.{ufunc.__name__} has no float64 loop")

def _register() -> None:
    library = _openblas()
    for symbol, exported in (("aerial_cblas_dgemv", "scipy_cblas_dgemv64_"), ("aerial_dgesv", "scipy_dgesv_64_"),
                             ("aerial_dgesdd", "scipy_dgesdd_64_")):
        llvm.add_symbol(symbol, ctypes.cast(getattr(library, exported), ctypes.c_void_p).value)
    for symbol, ufunc in (("aerial_numpy_tanh", np.tanh), ("aerial_numpy_arccos", np.arccos),
                          ("aerial_numpy_arcsin", np.arcsin), ("aerial_numpy_sin", np.sin),
                          ("aerial_numpy_cos", np.cos)):
        llvm.add_symbol(symbol, _ufunc_float64_loop(ufunc))

_register()

_vp, _i64, _f64 = types.voidptr, types.int64, types.float64

dgemv = types.ExternalFunction(
    "aerial_cblas_dgemv", types.void(types.int32, types.int32, _i64, _i64, _f64, _vp, _i64, _vp, _i64, _f64, _vp, _i64))

dgesv = types.ExternalFunction("aerial_dgesv", types.void(_vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp))

dgesdd = types.ExternalFunction("aerial_dgesdd", types.void(*([_vp] * 14)))

tanh_loop = types.ExternalFunction("aerial_numpy_tanh", types.void(_vp, _vp, _vp, _vp))
arccos_loop = types.ExternalFunction("aerial_numpy_arccos", types.void(_vp, _vp, _vp, _vp))
arcsin_loop = types.ExternalFunction("aerial_numpy_arcsin", types.void(_vp, _vp, _vp, _vp))

sin_loop = types.ExternalFunction("aerial_numpy_sin", types.void(_vp, _vp, _vp, _vp))
cos_loop = types.ExternalFunction("aerial_numpy_cos", types.void(_vp, _vp, _vp, _vp))

@intrinsic
def fma(typingctx, a, b, c):
    """Correctly rounded fused multiply-add ``a * b + c`` (IEEE 754 fusedMultiplyAdd)."""
    signature = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, sig, args):
        function_type = ir.FunctionType(ir.DoubleType(), [ir.DoubleType()] * 3)
        function = cgutils.get_or_insert_function(builder.module, function_type, "llvm.fma.f64")
        return builder.call(function, args)

    return signature, codegen

@intrinsic
def pointer(typingctx, array):
    """``array``'s data pointer as ``void *``."""
    signature = types.voidptr(array)

    def codegen(context, builder, sig, args):
        data = context.make_array(sig.args[0])(context, builder, value=args[0]).data
        return builder.bitcast(data, cgutils.voidptr_t)

    return signature, codegen

@intrinsic
def address(typingctx, array):
    """``array``'s data pointer as an integer (for NumPy's ``char **args``)."""
    signature = types.uint64(array)

    def codegen(context, builder, sig, args):
        data = context.make_array(sig.args[0])(context, builder, value=args[0]).data
        return builder.ptrtoint(data, ir.IntType(64))

    return signature, codegen

@intrinsic
def null_pointer(typingctx):
    signature = types.voidptr()

    def codegen(context, builder, sig, args):
        return ir.Constant(cgutils.voidptr_t, None)

    return signature, codegen
