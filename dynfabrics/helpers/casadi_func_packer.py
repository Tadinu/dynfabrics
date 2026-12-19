"""Fast evaluators for the planner's CasADi function.

Why this exists
---------------
`ca.Function.__call__(**kwargs)` converts every argument to a CasADi `DM` and every result back to
numpy.  For the fabric planner (19 arguments, 7 outputs, ~25k scalar operations) that marshaling is
~95 % of the cost of a call: the math itself takes ~6 us once compiled, the Python call takes ~270 us.

The planner function is therefore rewritten once, at build time, as

    action = f_flat(u)          u = all free arguments concatenated into ONE flat vector

(arguments that are constants for a given planner, e.g. `base_transform == I`, are folded into the
graph, which also shrinks it), and then evaluated by one of

    CasadiNativeEvaluator    CasADi C code generation -> shared library -> `ctypes` (one instance per call)
    Cusadi2Evaluator   cusadi2 level-parallel GPU kernel through its JAX front end (batched)

`pack_function` is backend independent and is also what you want if you feed the same function to
`cusadi2.write_plan` yourself.
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from enum import Enum
from dataclasses import dataclass
from geomdl import abstract
from typing import Optional, Sequence

import casadi as ca
import numpy as np


class CasadiBackendUnavailable(RuntimeError):
    """The requested evaluation backend cannot be built on this machine."""


class CasadiBackendType(Enum):
    CASADI = 0
    NATIVE = 1  # Very likely take long time to build .so
    CUSADI = 2  # May take long time to build .so
    CUSADI2 = 3


# --------------------------------------------------------------------------------------------------
# Packing / specialization
# --------------------------------------------------------------------------------------------------
@dataclass
class CasadiPackedSpec:
    fn: ca.Function  # f_flat(u) -> outputs, one dense input vector
    free_names: list[str]  # original inputs that remain runtime inputs, in packing order
    slices: list[slice]  # where each free input lives inside u
    sizes: list[int]  # nnz of each free input
    fixed: dict[str, np.ndarray]  # inputs folded into the graph (name -> value)
    matrix_inputs: dict[str, tuple[int, int]]  # free inputs that are matrices (flattened column-major)

    @property
    def n(self) -> int:
        return self.slices[-1].stop if self.slices else 0


def casadi_pack_func(fn: ca.Function, fixed: Optional[dict[str, np.ndarray]] = None,
                     cse: bool = True) -> CasadiPackedSpec:
    """Rewrite `fn(a, b, c, ...)` as `f_flat(u)`; inputs listed in `fixed` become constants.

    Constants are substituted into the SX graph, so `0 * x`, `1 * x`, `x + 0`, ... disappear and the
    function gets smaller; `cse` additionally merges identical subexpressions.  All outputs are kept.
    """
    fixed = {k: np.asarray(v, dtype=float) for k, v in (fixed or {}).items()}
    unknown = set(fixed) - set(fn.name_in())
    if unknown:
        raise ValueError(f"fixed inputs {sorted(unknown)} are not inputs of {fn.name()}")
    free_names, sizes = [], []
    for n in fn.name_in():
        if n not in fixed:
            free_names.append(n)
            sizes.append(int(fn.nnz_in(n)))
    u = ca.SX.sym("u", int(sum(sizes)))
    call, slices, matrix_inputs, off = {}, [], {}, 0
    for n in fn.name_in():
        sp = fn.sparsity_in(n)
        if n in fixed:
            val = ca.DM(fixed[n])
            if val.shape != sp.shape and val.numel() == sp.numel():
                val = ca.reshape(val, sp.shape[0], sp.shape[1])
            call[n] = val
            continue
        nnz = int(fn.nnz_in(n))
        piece = u[off:off + nnz]
        # structural nonzeros are laid out column-major, which is what ca.SX(sp, vec) expects
        call[n] = ca.SX(sp, piece)
        if sp.size1() > 1 and sp.size2() > 1:
            matrix_inputs[n] = (sp.size1(), sp.size2())
        slices.append(slice(off, off + nnz))
        off += nnz
    out = fn.call(call)
    if cse:  # common subexpression elimination: ~25 % fewer operations for the panda planner
        out = {k: (ca.cse(v) if v.nnz() else v) for k, v in out.items()}
    flat = ca.Function(fn.name() + "_flat", [u], [out[k] for k in fn.name_out()], ["u"], list(fn.name_out()))
    return CasadiPackedSpec(flat, free_names, slices, sizes, fixed, matrix_inputs)


# --------------------------------------------------------------------------------------------------
# Native (single instance, CPU)
# --------------------------------------------------------------------------------------------------
def _cache_dir() -> str:
    d = os.environ.get("DYNFABRICS_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "dynfabrics"))
    os.makedirs(d, exist_ok=True)
    return d


def _find_cc() -> str:
    if True:
        return "/usr/bin/clang-18"
    else:
        for cand in (os.environ.get("CC"), "clang", "cc", "gcc"):
            if cand and (cand := shutil.which(cand)):
                return cand
        raise CasadiBackendUnavailable("no C compiler found (set $CC, or install gcc/clang)")


class CasadiFastEvaluator(ABC):
    """Abstract base class for fast evaluators (eg. Native, Cusadi2)"""

    @abstractmethod
    def batch(self, U: np.ndarray) -> list[np.ndarray]:
        pass

    @abstractmethod
    def __call__(self, u: np.ndarray) -> list[np.ndarray]:
        pass


class CasadiNativeEvaluator(CasadiFastEvaluator):
    """`f_flat(u)` compiled to machine code and called through ctypes (~6 us for the panda planner).

    The library is cached on disk under a key built from the serialized function, the compiler and the
    flags, so the C compile (a few seconds to ~1 min for large graphs) happens once per planner.
    `march_native=True` is faster on some CPUs but changes rounding (see the flags comment below).
    """

    def __init__(self, fn: ca.Function, march_native: bool = True, opt: str = "-O1"):
        if fn.n_in() != 1:
            raise ValueError("CasadiNativeEvaluator expects a packed function (one input vector)")
        self.fn = fn
        self.n_in = int(fn.nnz_in(0))
        self.out_nnz = [int(fn.nnz_out(k)) for k in range(fn.n_out())]
        self._cc = _find_cc()
        print("[CasadiNativeEvaluator] CC", self._cc)
        # -ffp-contract=off: no fused multiply-add, so results match CasADi's own evaluation (bit-for-bit
        # on x86-64). With -march=native the compiler fuses operations and ill-conditioned states (the
        # fabric's 1/x terms near obstacles) amplify the different rounding to ~1e-5 in rare states.
        flags = [opt, "-shared", "-fPIC", "-ffp-contract=off", "-g0", "-fno-slp-vectorize", "-fno-vectorize"] + (
            ["-march=native"] if march_native else [])
        key = hashlib.sha1(
            fn.serialize().encode() + (" ".join(flags) + self._cc + platform.node() + platform.machine()).encode()
        ).hexdigest()[:16]
        self._name = fn.name()
        so = os.path.join(_cache_dir(), f"{self._name}_{key}.so")
        if not os.path.exists(so):
            self._build(so, flags, key)
        self._lib = ctypes.CDLL(so)
        self._sym = getattr(self._lib, self._name)
        self._sym.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        self._sym.restype = ctypes.c_int
        work = getattr(self._lib, self._name + "_work")
        work.argtypes = [ctypes.POINTER(ctypes.c_longlong)] * 4
        sz = [ctypes.c_longlong(0) for _ in range(4)]
        work(*[ctypes.byref(s) for s in sz])
        self._iw = (ctypes.c_longlong * max(1, sz[2].value))()
        self._w = (ctypes.c_double * max(1, sz[3].value))()
        self._u = np.zeros(self.n_in)
        self._outs = [np.zeros(n) for n in self.out_nnz]
        self._arg = (ctypes.c_void_p * 1)(self._u.ctypes.data)
        self._res = (ctypes.c_void_p * len(self._outs))(*[o.ctypes.data for o in self._outs])

    def _build(self, so: str, flags: Sequence[str], key: str) -> None:
        with tempfile.TemporaryDirectory(dir=_cache_dir()) as tmp:
            gen = ca.CodeGenerator(self._name, {"with_header": False, "main": False, "mex": False})
            gen.add(self.fn)
            gen.generate(tmp + os.sep)
            src = os.path.join(tmp, self._name + ".c")
            tmp_so = os.path.join(tmp, "out.so")
            cmd = [self._cc, *flags, src, "-o", tmp_so, "-lm"]
            logging.info("dynfabrics: compiling planner: %s", " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise CasadiBackendUnavailable(f"C compile failed:\n{r.stderr[-2000:]}")
            os.replace(tmp_so, so)

    def __call__(self, u: np.ndarray) -> list[np.ndarray]:
        """One evaluation; `u` is a flat float64 vector. Returns the nonzeros of every output."""
        self._u[:] = u
        self._sym(self._arg, self._res, self._iw, self._w, 0)
        return [o.copy() for o in self._outs]

    def eval_into_buffer(self) -> list[np.ndarray]:
        """Evaluate whatever was last written into `self.input_buffer` (no copies; results are views)."""
        self._sym(self._arg, self._res, self._iw, self._w, 0)
        return self._outs

    @property
    def input_buffer(self) -> np.ndarray:
        return self._u

    def batch(self, U: np.ndarray) -> list[np.ndarray]:
        """Rows of U (B, n) evaluated one after the other; CPU reference for the GPU path."""
        U = np.ascontiguousarray(U, dtype=float)
        outs = [np.zeros((U.shape[0], n)) for n in self.out_nnz]
        for b in range(U.shape[0]):
            self._u[:] = U[b]
            self._sym(self._arg, self._res, self._iw, self._w, 0)
            for o, s in zip(outs, self._outs):
                o[b] = s
        return outs


# --------------------------------------------------------------------------------------------------
# cusadi2 (batched, GPU)
# --------------------------------------------------------------------------------------------------
class Cusadi2Evaluator(CasadiFastEvaluator):
    """`f_flat` as a cusadi2 plan, evaluated for a whole batch in one kernel launch.

    Uses `cusadi2.jax.function.GpuFunction`: the CasADi Function is CSE'd, split into dependency
    levels, windowed to the device's shared memory and uploaded once; `jax.vmap` maps the batch onto
    the kernel's block grid.  Requires a CUDA build of cusadi2 and of JAX.

    dtype float64 matches CasADi; float32 halves the shared-memory footprint and is much faster on
    consumer GPUs (fp64 throughput is 1/32-1/64 of fp32 there) at the cost of ~1e-6 relative accuracy.
    """

    def __init__(self, fn: ca.Function, dtype=np.float64):
        if fn.n_in() != 1:
            raise ValueError("Cusadi2Evaluator expects a packed function (one input vector)")
        try:
            import jax
            import jax.numpy as jnp
            from cusadi2.jax.function import GpuFunction
        except Exception as e:  # ImportError, or the native library was not built
            raise CasadiBackendUnavailable(f"cusadi2/JAX GPU stack not importable: {e}") from e
        self._jax, self._jnp = jax, jnp
        self.dtype = np.dtype(dtype)
        if self.dtype == np.float64:
            jax.config.update("jax_enable_x64", True)
        self.fn = fn
        self.n_in = int(fn.nnz_in(0))
        self.out_nnz = [int(fn.nnz_out(k)) for k in range(fn.n_out())]
        if fn.n_out() != 1:
            raise ValueError("Cusadi2Evaluator supports single-output functions (the planner's 'action')")
        try:
            self._g = GpuFunction(fn.name(), fn, dtype=self.dtype)
        except Exception as e:
            raise CasadiBackendUnavailable(f"cusadi2 could not build the plan: {e}") from e
        self._fwd = jax.jit(jax.vmap(self._g))

    @property
    def uses_serial_kernel(self) -> bool:
        """True when the level kernel did not fit in shared memory (slower fallback)."""
        return bool(self._g.serial)

    def batch(self, U: np.ndarray) -> list[np.ndarray]:
        U = np.asarray(U, dtype=self.dtype)
        out = self._fwd(self._jnp.asarray(U))
        return [np.asarray(out, dtype=np.float64)]

    def __call__(self, u: np.ndarray) -> list[np.ndarray]:
        return [self.batch(np.asarray(u)[None, :])[0][0]]
