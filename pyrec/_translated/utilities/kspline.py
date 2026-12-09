"""Python version of kspline.f (YREC development, 7be4133): a natural cubic spline through 4 points.

Functions
---------
kspline : The spline's second derivatives (the routine; its Numba kernel when accel.USE_NUMBA).
_kspline_nb : The kernel; eqscve's kernels call it directly.

"""

import numpy as np

from pyrec.support import accel

NM = 4  # The spline's number of points (PARAMETER).


def kspline(x: np.ndarray, y: np.ndarray, y2: np.ndarray) -> None:
    """Second derivatives of a natural cubic spline through 4 points.

    *Numerical Recipes*' SPLINE with the size fixed at ``NM`` = 4 and
    natural end conditions (``y2[1] = y2[4] = 0``). KSPLINT evaluates it.

    Translates: kspline.f#KSPLINE (7be4133)

    Parameters
    ----------
    x, y : np.ndarray, shape: `(NM + 1,)`, dtype: ``float64``
        The nodes and values, x[1..4], y[1..4] (index 0 unused).
    y2 : np.ndarray, shape: `(NM + 1,)`, dtype: ``float64``
        Set in place: the second derivatives at the nodes.

    """

    if accel.USE_NUMBA:
        _kspline_nb(x, y, y2, np.zeros(NM + 1))
        return

    # The work array U is SAVEd in the Fortran but fully reset each call.
    u = np.zeros(NM + 1)
    n = NM

    # The natural spline's lower end (Fortran lines 11–14).
    y2[1] = 0.0
    u[1] = 0.0

    # Forward elimination (Fortran lines 15–21).
    for i in range(2, n):
        sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
        p = sig * y2[i - 1] + 2.0
        y2[i] = (sig - 1.0) / p
        u[i] = (6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i])
                       - (y[i] - y[i - 1]) / (x[i] - x[i - 1]))
                / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p

    # The natural spline's upper end (Fortran lines 22–24).
    qn = 0.0
    un = 0.0
    y2[n] = (un - qn * u[n - 1]) / (qn * y2[n - 1] + 1.0)

    # Back substitution (Fortran lines 25–27).
    for k in range(n - 1, 0, -1):
        y2[k] = y2[k] * y2[k + 1] + u[k]


@accel.njit(inline='always')
def _kspline_nb(x: np.ndarray, y: np.ndarray, y2: np.ndarray, u: np.ndarray) -> None:
    """kspline's kernel (Fortran lines 11–27): the same operations, compiled (docs/conventions.md, Numba); callable from
    other kernels (eqscve's). The work array U, shape `(NM + 1,)`, is passed in, so that the kernel allocates nothing
    and its callers can be compiled without Numba's reference counting (eqscve.py)."""
    n = NM
    y2[1] = 0.0
    u[1] = 0.0
    for i in range(2, n):
        sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
        p = sig * y2[i - 1] + 2.0
        y2[i] = (sig - 1.0) / p
        u[i] = (6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i])
                       - (y[i] - y[i - 1]) / (x[i] - x[i - 1]))
                / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p
    qn = 0.0
    un = 0.0
    y2[n] = (un - qn * u[n - 1]) / (qn * y2[n - 1] + 1.0)
    for k in range(n - 1, 0, -1):
        y2[k] = y2[k] * y2[k + 1] + u[k]
