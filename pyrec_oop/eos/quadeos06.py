"""Python version of quadeos06.f (YREC 7be4133): quadratic interpolation through three points, for the 2006 OPAL
equation of state.

Functions
---------
quadeos06 : The value at x of the quadratic through three points, with the abscissa factors cached by slot.

The routine's kernel is `_quadeos06_nb`, which the other EOS kernels (esac06, t6rinteos06) call directly.

The kernel is compiled without Numba's reference counting (`_nrt=False`): It allocates nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured Nov 15, 2026).

Module variables
----------------
xx12, xx13, xx23, xx1sq, xx1pxx2 : The cache of abscissa factors, slots 1..NSLOT (SAVE'd locals).

"""

import numpy as np

from pyrec_oop import accel

NSLOT = 30  # The Fortran's cache dimension (slots 1..30; index 0 unused).

# The cache of abscissa factors (SAVE) (Fortran lines 18–21).
xx12 = np.zeros(NSLOT + 1)
xx13 = np.zeros(NSLOT + 1)
xx23 = np.zeros(NSLOT + 1)
xx1sq = np.zeros(NSLOT + 1)
xx1pxx2 = np.zeros(NSLOT + 1)


def quadeos06(ic: int, i: int, x: float, y1: float, y2: float, y3: float, x1: float, x2: float, x3: float) -> float:
    """The value at x of the quadratic through (x1, y1), (x2, y2), (x3, y3).

    With ic = 0 the abscissa factors are computed and cached in slot i; otherwise slot i is reused.

    Translates: quadeos06.f#QUADEOS06 (7be4133)

    Parameters
    ----------
    ic : int
        0 to compute and cache the abscissa factors, else to reuse slot i.
    i : int
        The cache slot, 1..NSLOT.
    x : float
        Where the quadratic is evaluated.
    y1, y2, y3 : float
        The ordinates.
    x1, x2, x3 : float
        The abscissas (read only when ic = 0).

    Returns
    -------
    float
        The interpolated value.

    """
    # The abscissa factors, computed or reused (Fortran lines 22–34).
    if ic == 0:
        xx12[i] = 1.0 / (x1 - x2)
        xx13[i] = 1.0 / (x1 - x3)
        xx23[i] = 1.0 / (x2 - x3)
        xx1sq[i] = x1 * x1
        xx1pxx2[i] = x1 + x2

    # The coefficients and the value (Fortran lines 35–40).
    c3 = (y1 - y2) * xx12[i]
    c3 = c3 - (y2 - y3) * xx23[i]
    c3 = c3 * xx13[i]
    c2 = (y1 - y2) * xx12[i] - xx1pxx2[i] * c3
    c1 = y1 - x1 * c2 - xx1sq[i] * c3
    return c1 + x * (c2 + x * c3)


@accel.njit(_nrt=False, inline='always')
def _quadeos06_nb(ic: int, i: int, x: float, y1: float, y2: float, y3: float, x1: float, x2: float, x3: float,
                  xx12: np.ndarray, xx13: np.ndarray, xx23: np.ndarray, xx1sq: np.ndarray,
                  xx1pxx2: np.ndarray) -> float:
    """The Numba kernel of quadeos06, called by the other EOS kernels: the same operations, with the cache passed in.

    Parameters
    ----------
    ic, i, x, y1, y2, y3, x1, x2, x3 : int or float
        As for quadeos06.
    xx12, xx13, xx23, xx1sq, xx1pxx2 : np.ndarray, shape: `(NSLOT + 1,)`, dtype: ``float64``
        This module's cache, changed in place when ic = 0.

    Returns
    -------
    float
        The interpolated value.

    """
    # The abscissa factors (Fortran lines 22–34).
    if ic == 0:
        xx12[i] = 1.0 / (x1 - x2)
        xx13[i] = 1.0 / (x1 - x3)
        xx23[i] = 1.0 / (x2 - x3)
        xx1sq[i] = x1 * x1
        xx1pxx2[i] = x1 + x2

    # The coefficients and the value (Fortran lines 35–40).
    c3 = (y1 - y2) * xx12[i]
    c3 = c3 - (y2 - y3) * xx23[i]
    c3 = c3 * xx13[i]
    c2 = (y1 - y2) * xx12[i] - xx1pxx2[i] * c3
    c1 = y1 - x1 * c2 - xx1sq[i] * c3
    return c1 + x * (c2 + x * c3)
