"""Python version of splintd2.f (YREC 7be4133): cubic-spline interpolation at
one point, with arrays of the fixed size JSON (Numerical Recipes' SPLINT).

Functions
---------
splintd2 : The value at one point (the routine; its kernel when accel.USE_NUMBA).
_splintd2_nb : splintd2's Numba kernel, the same operations compiled, with a status for the stop.

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import iounits_mod


def splintd2(xa: np.ndarray, ya: np.ndarray, n: int, y2a: np.ndarray, x: float, y: float, klo: int,
             khi: int) -> tuple[float, int, int]:
    """The cubic-spline value y at x, from the table (xa, ya) and its second
    derivatives y2a (from SPLINC). Stops the run if two abscissas coincide;
    outside the table it extrapolates the end interval.

    Translates: splintd2.f#SPLINTD2 (7be4133)

    Parameters
    ----------
    xa, ya : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The table xa[1..n] (increasing), ya[1..n].
    n : int
        The number of points (at most JSON).
    y2a : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The second derivatives y2a[1..n], from SPLINC.
    x : float
        The abscissa.
    y, klo, khi : float, int, int
        Set only (klo and khi are reset on entry).

    Returns
    -------
    y : float
        The spline's value at x.
    klo, khi : int
        The bracketing indices.

    """
    if accel.USE_NUMBA:
        r = _splintd2_nb(xa, ya, n, y2a, x)
        if r[3] == 0:
            return r[0], r[1], r[2]
        # Two abscissas coincide: the plain code writes the message and stops.

    # Bisection for the bracketing interval (Fortran lines 33–43).
    klo = 1
    khi = n
    while khi - klo > 1:  # label 1
        k = (khi + klo) // 2
        if xa[k] > x:
            khi = k
        else:
            klo = k

    # Stop if two abscissas coincide (Fortran lines 44–53).
    h = xa[khi] - xa[klo]
    if h == 0.0:
        text = (f" ERROR IN SPLINT ROUTINE: TWO ABSCISSAE COINCIDE AT"
                f"{xa[klo]:14.6E} X{x:14.6E}\n RUN STOPPED")   # format 900
        print(text)
        iounits_mod.write(iounits_mod.ishort, text)
        raise SystemExit(1)    # STOP 1, the run-time error code

    # The cubic spline's value (Fortran lines 54–57).
    a = (xa[khi] - x) / h
    b = (x - xa[klo]) / h
    y = (a * ya[klo] + b * ya[khi]
         + (((a * a) * a - a) * y2a[klo] + ((b * b) * b - b) * y2a[khi]) * (h * h) / 6.0)
    return y, klo, khi


@accel.njit(_nrt=False)
def _splintd2_nb(xa: np.ndarray, ya: np.ndarray, n: int, y2a: np.ndarray, x: float) -> tuple[float, int, int, int]:
    """splintd2's kernel: the same operations, compiled; arguments as splintd2's. Returns (y, klo, khi, status):
    status 1 where two abscissas coincide (the plain code's message and stop)."""
    # Bisection for the bracketing interval (Fortran lines 33–43).
    klo = 1
    khi = n
    while khi - klo > 1:
        k = (khi + klo) // 2
        if xa[k] > x:
            khi = k
        else:
            klo = k
    # Two abscissas coincide: the status (Fortran lines 44–53).
    h = xa[khi] - xa[klo]
    if h == 0.0:
        return 0.0, klo, khi, 1
    # The cubic spline's value (Fortran lines 54–57).
    a = (xa[khi] - x) / h
    b = (x - xa[klo]) / h
    y = (a * ya[klo] + b * ya[khi]
         + (((a * a) * a - a) * y2a[klo] + ((b * b) * b - b) * y2a[khi]) * (h * h) / 6.0)
    return y, klo, khi, 0
