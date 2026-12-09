"""Python version of osplin.f (YREC 7be4133): interpolation by a
shape-preserving osculatory quadratic spline (ACM Algorithm 574).

Functions
---------
osplin : The slopes (SLOPES), then the values (MEVAL) (the routine; its kernel when accel.USE_NUMBA).
_osplin_nb : osplin's Numba kernel, SLOPES and MEVAL through theirs, as one chain.
osplin_mw : osplin with the kernel's arguments, for plain cores whose kernels call _osplin_nb (mixcom, rotgrid).

Constants
---------
EPS : The tolerance CHOOSE uses, through MEVAL.

Variables
---------
m : The slope array M (SAVE).

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import dimensions_mod
from pyrec._translated.utilities.meval import _meval_nb, meval
from pyrec._translated.utilities.slopes import _slopes_nb, slopes

EPS = 1.0e-04  # The tolerance CHOOSE uses, through MEVAL (Fortran line 45).

# The local slope array M (SAVE).
m = np.zeros(dimensions_mod.json + 1)


def osplin(xval: np.ndarray, yval: np.ndarray, xtab: np.ndarray, ytab: np.ndarray, n: int, k: int) -> None:
    """Interpolate the table (xtab, ytab) of n points to the k abscissas
    xval, with a spline that preserves the data's monotonicity and
    convexity: SLOPES gives the slopes at the data points, MEVAL evaluates.

    Translates: osplin.f#OSPLIN (7be4133)

    Parameters
    ----------
    xval : np.ndarray, shape: `(k + 1,)` at least, dtype: ``float64``
        The abscissas xval[1..k].
    yval : np.ndarray, shape: `(k + 1,)` at least, dtype: ``float64``
        Set in place: the values yval[1..k].
    xtab, ytab : np.ndarray, shape: `(n + 1,)` at least, dtype: ``float64``
        The table xtab[1..n] (increasing), ytab[1..n].
    n, k : int
        The numbers of table points and of abscissas.

    """

    if accel.USE_NUMBA:
        _osplin_nb(xval, yval, xtab, ytab, n, k, m)
        return

    # The slopes at the data points (Fortran line 42).
    slopes(xtab, ytab, m, n)

    # The tolerance, and the evaluation (Fortran lines 45–47).
    # Suspected bug (see the page): MEVAL's error code is ignored.
    err = meval(xval, yval, xtab, ytab, m, n, k, EPS, 0)  # noqa: F841  (unused in the Fortran too)


def osplin_mw(xval: np.ndarray, yval: np.ndarray, xtab: np.ndarray, ytab: np.ndarray, n: int, k: int,
              mw: np.ndarray) -> None:
    """osplin with _osplin_nb's arguments, mw being osplin's own slope array m, for the plain cores of routines whose
    kernels call _osplin_nb (mixcom_core, rotgrid_core)."""
    osplin(xval, yval, xtab, ytab, n, k)


@accel.njit(_nrt=False)
def _osplin_nb(xval: np.ndarray, yval: np.ndarray, xtab: np.ndarray, ytab: np.ndarray, n: int, k: int,
               mw: np.ndarray) -> None:
    """osplin's kernel: SLOPES and MEVAL through their kernels (with CASES, CHOOSE, SEARCH, and SPLINE), compiled as
    one chain; mw is the SAVE'd slope array M, the other arguments as osplin's."""
    # The slopes at the data points (Fortran line 42).
    _slopes_nb(xtab, ytab, mw, n)
    # The evaluation; MEVAL's error code is ignored, as in the Fortran (Fortran lines 45–47).
    _meval_nb(xval, yval, xtab, ytab, mw, n, k, EPS, 0)
