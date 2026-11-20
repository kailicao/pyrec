"""Numba for pyrec's hot routines: the switch and the compiler's options.

Not a translation of a Fortran file. A routine that is compiled keeps its plain Python body as the reference, and
a kernel beside it, in the same file, named `_<routine>_nb`; the routine runs the kernel when USE_NUMBA is True
and its plain body otherwise, and the tests check that the two agree to the last bit (tests/test_eos06.py).
Numba reads a module-level array or scalar as a constant frozen when the kernel is compiled, and does not compile a
write to one, so a kernel takes the module variables it reads and sets as arguments: The routine, plain Python with
the Fortran's signature, passes the module's arrays in (changed in place) and writes back the scalars the kernel
returns (README, Conventions). Kernels are compiled without fastmath, so that they keep the Fortran's operations, in
its order, with IEEE rounding.

USE_NUMBA is True unless the environment sets PYREC_NO_NUMBA (to any value), or Numba cannot be imported; in that
case one line on stderr says so, and the plain Python runs (much slower). It is read when a routine is called, so
a test can set `accel.USE_NUMBA` to run either.

Numba's check for BLAS (np.dot and np.linalg in kernels), which imports scipy.linalg, is skipped at import unless
the environment sets PYREC_BLAS_CHECK (to any value): see _skip_blas_check.
"""
import operator
import os
import sys

try:
    import numba
    HAVE_NUMBA = True
except ImportError:  # the plain Python still runs
    HAVE_NUMBA = False
    print("pyrec: Numba is not installed; the hot routines run as plain Python (much slower).", file=sys.stderr)

USE_NUMBA = HAVE_NUMBA and not os.environ.get("PYREC_NO_NUMBA")


def _skip_blas_check() -> None:
    """Numba's BLAS check, run without importing scipy.linalg (about 0.09 s of every run's startup; Nov 18, 2026).

    When Numba first loads or compiles a kernel, it imports `numba.np.arraymath`, which checks once whether BLAS is
    available (for np.dot and np.linalg in kernels) by importing `scipy.linalg.cython_blas`, and with it all of
    scipy.linalg. No pyrec kernel uses BLAS, so arraymath is imported here with scipy.linalg masked: the check
    finds no BLAS, and the mask is lifted at once, so that any later `import scipy.linalg` works as usual. A kernel
    that used np.dot or np.linalg would then fail to compile in that process (unless scipy.linalg was imported
    before pyrec). Nothing is done when scipy.linalg or arraymath is already imported. The environment variable
    PYREC_BLAS_CHECK (any value) turns the skip off, for a kernel that needs BLAS (kept, with a
    switch).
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


class State:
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
