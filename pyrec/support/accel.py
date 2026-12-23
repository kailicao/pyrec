"""Numba for pyrec's hot routines: the switch, the compiler's options, two adjustments of how Numba compiles pyrec's
own kernels, and ArrayGroup.

Not a translation of a Fortran file. A routine that is compiled keeps its plain Python body as the reference, and a
kernel beside it, in the same file, named `_<routine>_nb`; the routine runs the kernel when USE_NUMBA is True and its
plain body otherwise, and the tests check that the two agree to the last bit (tests/test_eos06.py). Numba reads a
module-level array or scalar as a constant frozen when the kernel is compiled, and does not compile a write to one, so a
kernel takes the module variables it reads and sets as arguments: The routine, plain Python with the Fortran's
signature, passes the module's arrays in (changed in place) and writes back the scalars the kernel returns
(docs/conventions.md, Numba). Kernels are compiled without fastmath, so that they keep the Fortran's operations, in its
order, with IEEE rounding.

USE_NUMBA is True unless the environment sets PYREC_NO_NUMBA (to any value), or Numba cannot be imported; in that
case one line on stderr says so, and the plain Python runs (much slower). It is read when a routine is called, so
a test can set `accel.USE_NUMBA` to run either.

Numba's check for BLAS (np.dot and np.linalg in kernels), which imports scipy.linalg, is skipped at import unless
the environment sets PYREC_BLAS_CHECK (to any value): see _skip_blas_check.
"""
import inspect
import operator
import os
import re
import sys
import types

try:
    import numba
    HAVE_NUMBA = True
except ImportError:  # the plain Python still runs
    HAVE_NUMBA = False
    print("pyrec: Numba is not installed; the hot routines run as plain Python (much slower).", file=sys.stderr)

USE_NUMBA = HAVE_NUMBA and not os.environ.get("PYREC_NO_NUMBA")


def _cache_for_shells() -> None:
    """A Numba cache of its own for a run whose maximum number of shells is not YREC's 5000 (PYREC_SHELLS, which
    dimensions_mod reads): Numba takes a module's global as a constant when it compiles a kernel, and a kernel loaded
    from its disk cache keeps the value it was compiled with, so kernels that read JSON (microdiff_mte's, for one)
    compiled for 5000 shells must not serve a run with another number. The folder is NUMBA_CACHE_DIR's (or
    ~/.cache/pyrec/numba) subfolder shells<N>; generated chains follow, since gen.py reads NUMBA_CACHE_DIR. Run at
    import, before any kernel is decorated (Numba picks a kernel's cache folder then)."""
    shells = int(os.environ.get("PYREC_SHELLS", "").strip() or 5000)
    given = os.environ.get("NUMBA_CACHE_DIR", "")
    base = given or os.path.join(os.path.expanduser("~"), ".cache", "pyrec", "numba")
    if re.fullmatch(r"shells\d+", os.path.basename(base)):
        base = os.path.dirname(base)              # inherited from a parent process with a shell count of its own
    folder = base if shells == 5000 else os.path.join(base, f"shells{shells}")
    if not HAVE_NUMBA or folder == given or (shells == 5000 and not given):
        return
    os.environ["NUMBA_CACHE_DIR"] = folder
    numba.config.CACHE_DIR = folder


_cache_for_shells()


def _skip_blas_check() -> None:
    """Numba's BLAS check, run without importing scipy.linalg (about 0.09 s of every run's startup).

    When Numba first loads or compiles a kernel, it imports `numba.np.arraymath`, which checks once whether BLAS is
    available (for np.dot and np.linalg in kernels) by importing `scipy.linalg.cython_blas`, and with it all of
    scipy.linalg. No pyrec kernel uses BLAS, so arraymath is imported here with scipy.linalg masked: the check
    finds no BLAS, and the mask is lifted at once, so that any later `import scipy.linalg` works as usual. A kernel
    that used np.dot or np.linalg would then fail to compile in that process (unless scipy.linalg was imported
    before pyrec). Nothing is done when scipy.linalg or arraymath is already imported. The environment variable
    PYREC_BLAS_CHECK (any value) turns the skip off, for a kernel that needs BLAS.
    """
    if "scipy.linalg" in sys.modules or "numba.np.arraymath" in sys.modules:
        return
    sys.modules["scipy.linalg"] = None  # `import scipy.linalg...` raises ImportError while this is set
    try:
        import numba.np.arraymath  # noqa: F401  (Numba's BLAS check runs here, once a process)
    finally:
        del sys.modules["scipy.linalg"]


if HAVE_NUMBA and not os.environ.get("PYREC_BLAS_CHECK"):
    _skip_blas_check()


_OWN_KERNEL = re.compile(r"_ZN\d+(?:pyrec\d|_gen_)")  # the symbol of a function in pyrec's modules


def _index_as_fortran() -> None:
    """pyrec's kernels compiled without Numba's test for an index that counts from the array's end (about
    8% of a run).

    Python lets `a[-1]` mean the last element, so Numba puts a test of the index's sign, and an addition of the
    dimension's size, before every element access with a signed index. The Fortran has no such index, and neither do
    pyrec's kernels: their indices are the Fortran's own, from 1 (element 0 unused). The test is left out of the
    functions of pyrec's own modules (`pyrec` and the generated chains), recognized by the name of the function being
    compiled; everything else Numba compiles in the same process (its own library code, a user's kernels, a family
    written outside pyrec) is compiled as usual. A negative index written as a constant (`a[-1]`) keeps the test, so it
    still means what it does in Python; a computed one would read before the array's start, as it would in the Fortran,
    and is caught by a run with NUMBA_BOUNDSCHECK=1 (docs/conventions.md, Numba).

    This replaces one function of Numba's internals, `numba.np.arrayobj.fix_integer_index`, with a wrapper
    around it. Where that function is missing or takes other arguments (another Numba), nothing is changed: the
    kernels give the same results, a little slower. The environment variable PYREC_INDEX_WRAP (any value) turns
    it off.
    """
    try:
        from llvmlite import ir
        from numba.core import types as nbtypes
        from numba.np import arrayobj
        original = arrayobj.fix_integer_index
        if list(inspect.signature(original).parameters) != ["context", "builder", "idxty", "idx", "size"]:
            return
    except Exception:  # another Numba: leave it as it is
        return

    def fix_integer_index(context, builder, idxty, idx, size):
        if idxty.signed and _OWN_KERNEL.match(builder.function.name):
            end_relative = isinstance(idx, ir.Constant) and isinstance(idx.constant, int) and idx.constant < 0
            if not end_relative:
                return context.cast(builder, idx, idxty, nbtypes.intp)
        return original(context, builder, idxty, idx, size)

    arrayobj.fix_integer_index = fix_integer_index


if HAVE_NUMBA and not os.environ.get("PYREC_INDEX_WRAP"):
    _index_as_fortran()


def _private_callees() -> None:
    """pyrec's kernels made private to the module of each kernel that calls them, before that module is optimized.

    A kernel that calls another takes a copy of the callee's code into its own module, under a linkage that lets
    several modules hold the same function (linkonce_odr). For such a function LLVM keeps the general calling
    convention, in which Numba passes an array as seven values (its data pointer, shape, strides, ...): a call with
    30 array arguments writes some 200 values to the stack, most of which the callee never reads. Nothing outside
    the caller's module calls its copy, so the copies of pyrec's own kernels (recognized by name, as in
    _index_as_fortran) are given internal linkage; LLVM then drops the arguments a callee does not use, passes the
    rest in registers, and inlines more freely. The operations, and so the results, are the same.

    This wraps one method of Numba's internals, `numba.core.codegen.CPUCodeLibrary._optimize_final_module`.
    Where it is missing or takes other arguments, nothing is changed. The environment variable PYREC_SHARED_CALLEES
    (any value) turns it off.
    """
    try:
        import llvmlite.binding as ll
        from numba.core import codegen
        original = codegen.CPUCodeLibrary._optimize_final_module
        shared = ll.Linkage.linkonce_odr
        if list(inspect.signature(original).parameters) != ["self"]:
            return
    except Exception:  # another Numba: leave it as it is
        return

    def _optimize_final_module(self):
        for fn in self._final_module.functions:
            if not fn.is_declaration and fn.linkage == shared and _OWN_KERNEL.match(fn.name):
                fn.linkage = "internal"
        return original(self)

    codegen.CPUCodeLibrary._optimize_final_module = _optimize_final_module


if HAVE_NUMBA and not os.environ.get("PYREC_SHARED_CALLEES"):
    _private_callees()


def njit(f=None, **options):
    """numba.njit with the options every kernel uses (no fastmath; cached on disk; errors as NumPy gives them,
    so that a division by zero gives inf or NaN as in the Fortran); the function itself when Numba is missing.

    Used bare (`@accel.njit`, `accel.njit(f)`) or with further options passed to numba.njit
    (`@accel.njit(inline='always')`); an option given here overrides the common one of the same name."""
    if f is None:
        return lambda g: njit(g, **options)
    if not HAVE_NUMBA:
        return f
    kwargs = dict(cache=True, fastmath=False, error_model="numpy", boundscheck=False)
    kwargs.update(options)
    return numba.njit(**kwargs)(f)


def njit_as(f, **names):
    """f compiled as njit compiles it, with the global names given bound to other functions (the kernels of the
    routines f calls), so that a routine's plain body, which calls plain routines, is also its kernel's source:
    `_thdiff_nb = accel.njit_as(thdiff, ludcmp=_ludcmp_nb, lubksb=_lubksb_nb)`. The copy keeps f's code, file, and
    module (Numba's disk cache finds its source), its name suffixed `_nb`. f itself when Numba is missing."""
    if not HAVE_NUMBA:
        return f
    g = dict(f.__globals__)
    g.update(names)
    h = types.FunctionType(f.__code__, g, f.__name__, f.__defaults__, f.__closure__)
    h.__module__, h.__qualname__, h.__doc__ = f.__module__, f.__qualname__ + "_nb", f.__doc__
    return njit(h)


class ArrayGroup:
    """One object holding a group of module arrays, passed to the kernels as a single argument (a Numba structref,
    proxy: the class made by structref.define_proxy), so that a call unboxes one argument instead of one per array.
    The object holds the arrays themselves (the same memory as the modules' names), so a change made in place on
    either side is seen by both. It is rebuilt when a module name is bound to another array (as a test may do):
    get() compares, by identity, the arrays the getter returns now with those the object holds.

    """

    def __init__(self, proxy, getter, fixed=()):
        """getter() returns the module arrays checked at each get(); fixed holds arrays no module name can rebind
        (a file's own work arrays), appended after them."""
        self.proxy, self.getter, self.fixed, self.key, self.obj = proxy, getter, tuple(fixed), None, None

    def get(self):
        arrays = self.getter()
        if self.key is None or not all(map(operator.is_, arrays, self.key)):
            self.key, self.obj = arrays, self.proxy(*arrays, *self.fixed)
        return self.obj
