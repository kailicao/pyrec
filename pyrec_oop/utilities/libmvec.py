"""glibc's vector math (libmvec), as gfortran -O3 calls it for vectorized loops; not a translation of a Fortran file.

Where gfortran -O3 vectorizes a loop of EXP, LOG, LOG10, or ** on REAL*8 values, it calls glibc's SIMD functions
two values at a time (_ZGVbN2v_exp, _ZGVbN2v_log, _ZGVbN2v_log10, _ZGVbN2vv_pow), whose results can differ from the
scalar exp, log, log10, and pow in the last bit; a loop's odd last value (the vector body's remainder) goes through
the scalar function. pyrec calls the same functions there, so that such a loop agrees with the Fortran to the last
bit (README, Conventions, Values). The SIMD lanes are computed independently, and the first lane comes in and goes
out in xmm0 (and xmm1 for pow's second operand), where a double does: each vector function is called through ctypes
as a function of one double (two for pow). Numba compiles a call of a ctypes function, so a kernel may call these.

HAVE_LIBMVEC is False when libmvec cannot be loaded; exp, log, log10, and pow are then the scalar functions of
Python's math module (which can differ from the Fortran in the last bit in those loops). glibc's libmvec has
_ZGVbN2v_log10 only from glibc 2.35 on (RHEL 9 has 2.34): Without it, gfortran's -O3 code calls the scalar log10, and a
loop holding a LOG10 is not vectorized at all, so its EXP is the scalar one too (rscale.o and zsulaol.o hold no libmvec
symbol there). HAVE_LOG10 says whether the vector log10 exists; HAVE_LIBMVEC needs only exp, log, and pow; log10 is the
scalar function without it, and vector_loop(..., log10=True), for a loop that calls LOG10, is then False (Nov 20, 2026).

vector_loop(first, last, i) tells whether iteration i of a loop DO I = first, last (step 1 or -1) that gfortran
vectorizes goes through the vector function: the pairs of iterations from the first do, and an odd last iteration
does not (gfortran's loop layout for two lanes, assumed; the tests show where it was checked).
"""

import ctypes
import ctypes.util
import math


LIBNAME = ctypes.util.find_library("mvec") or "libmvec.so.1"  # looked up once (each lookup runs ldconfig: 1.5 ms)


def _load(name, nargs):
    """The ctypes function `name` of libmvec, taking `nargs` doubles and returning one; None without libmvec."""
    try:
        lib = ctypes.CDLL(LIBNAME)
        f = getattr(lib, name)
    except (OSError, AttributeError):
        return None
    f.argtypes = [ctypes.c_double] * nargs
    f.restype = ctypes.c_double
    return f


_vexp = _load("_ZGVbN2v_exp", 1)
_vlog = _load("_ZGVbN2v_log", 1)
_vlog10 = _load("_ZGVbN2v_log10", 1)
_vpow = _load("_ZGVbN2vv_pow", 2)

HAVE_LIBMVEC = None not in (_vexp, _vlog, _vpow)
HAVE_LOG10 = HAVE_LIBMVEC and _vlog10 is not None  # glibc 2.35 or later

# The functions themselves (ctypes functions, which Numba also compiles), or the scalar fallbacks.
exp = _vexp if HAVE_LIBMVEC else math.exp
log = _vlog if HAVE_LIBMVEC else math.log
log10 = _vlog10 if HAVE_LOG10 else math.log10
pow = _vpow if HAVE_LIBMVEC else math.pow  # noqa: A001  (the name gfortran's code calls)


def vector_loop(first: int, last: int, i: int, log10: bool = False) -> bool:
    """Whether iteration i of a vectorized loop DO I = first, last (step 1, or -1 when last < first) goes through
    the vector function: all but an odd last iteration (two lanes). log10=True for a loop that calls LOG10, which
    gfortran vectorizes only where libmvec has log10 (HAVE_LOG10)."""
    n = abs(last - first) + 1
    return HAVE_LIBMVEC and (HAVE_LOG10 or not log10) and abs(i - first) < 2 * (n // 2)


# --- Inside Numba kernels (added Nov 15, 2026) ------------------------------------------------------------------------
# A kernel cannot cache a call of a ctypes function (Numba: "Cannot cache compiled function ... as it uses dynamic
# globals"), so kernels call the same libmvec symbols as external functions: llvmlite loads libmvec into the process
# once, and Numba links the symbol by name, which the disk cache keeps (NUMBA_CACHE_DIR). The calling convention is
# the ctypes one above (the first lane in xmm0, xmm1 for pow's second operand), and the results are the same bits
# (checked on 200,000 random arguments of exp and 50,000 of pow). Without Numba or libmvec, the names below are the
# scalar functions (math.exp, ...), compiled where Numba is present.
#
# exp_nb, log_nb, log10_nb, pow_nb : the vector functions, one lane, callable from a kernel.
# vector_loop_nb : vector_loop as a kernel's function.

def _external():
    """The four functions as Numba external functions, or None (no Numba, or no libmvec)."""
    if not HAVE_LIBMVEC:
        return None
    try:
        import llvmlite.binding as llvm
        from numba import types
    except ImportError:
        return None
    llvm.load_library_permanently(LIBNAME)
    f64 = types.float64
    return (types.ExternalFunction("_ZGVbN2v_exp", f64(f64)), types.ExternalFunction("_ZGVbN2v_log", f64(f64)),
            types.ExternalFunction("_ZGVbN2v_log10", f64(f64)) if HAVE_LOG10 else math.log10,
            types.ExternalFunction("_ZGVbN2vv_pow", f64(f64, f64)))


_EXT = _external()
if _EXT is not None:
    exp_nb, log_nb, log10_nb, pow_nb = _EXT
else:
    exp_nb, log_nb, log10_nb, pow_nb = math.exp, math.log, math.log10, math.pow

_HAVE_LIBMVEC_NB = _EXT is not None  # A fact of the machine, read once (not a run-time setting).


def _vector_loop_py(first: int, last: int, i: int) -> bool:
    """vector_loop(first, last, i), for a kernel (the same layout: all but an odd last iteration, two lanes).

    Parameters
    ----------
    first, last : int
        The loop's bounds, DO I = first, last (step 1, or -1 when last < first).
    i : int
        The iteration.

    Returns
    -------
    bool
        Whether iteration i goes through the vector function (always False without libmvec in kernels).

    """
    n = abs(last - first) + 1
    return _HAVE_LIBMVEC_NB and abs(i - first) < 2 * (n // 2)


try:
    import numba as _numba
    vector_loop_nb = _numba.njit(cache=True)(_vector_loop_py)
except ImportError:
    vector_loop_nb = _vector_loop_py
