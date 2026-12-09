"""Python version of cspline.f (YREC 7be4133): the second derivatives of a
cubic spline (Numerical Recipes' SPLINE), for the opacity tables.

Functions
---------
cspline : The spline's second derivatives (plain Python; called at setup, from zsulaol).

"""

import numpy as np

from pyrec._translated.io import dimensions_mod

JSON = dimensions_mod.json  # The work array's fixed length (dimensions_mod's JSON).
NATURAL_SLOPE = 0.99e30  # An end slope above this gives a natural spline at that end (0.99D30, lines 29 and 43).

# The work array U (SAVE), of fixed size JSON; N is not checked against it.
u = np.zeros(JSON + 1)


def cspline(x: np.ndarray, y: np.ndarray, n: int, yp1: float, ypn: float, y2: np.ndarray) -> None:
    """The second derivatives y2 of the cubic spline through (x, y), with
    end slopes yp1, ypn; a slope of 0.99e30 or more gives a natural
    spline (zero second derivative) at that end.

    Translates: cspline.f#CSPLINE (7be4133)

    Parameters
    ----------
    x : np.ndarray, shape: `(n + 1,)` at least, dtype: ``float64``
        The nodes x[1..n], increasing (index 0 unused).
    y : np.ndarray, shape: `(n + 1,)` at least, dtype: ``float64``
        The values y[1..n].
    n : int
        The number of nodes (not checked against JSON, as in the Fortran).
    yp1, ypn : float
        The slopes at the two ends; above NATURAL_SLOPE, a natural end.
    y2 : np.ndarray, shape: `(n + 1,)` at least, dtype: ``float64``
        Set in place: the second derivatives y2[1..n].

    """

    # The lower boundary condition (Fortran lines 29–35).
    if yp1 > NATURAL_SLOPE:
        y2[1] = 0.0
        u[1] = 0.0
    else:
        y2[1] = -0.5
        u[1] = (3.0 / (x[2] - x[1])) * ((y[2] - y[1]) / (x[2] - x[1]) - yp1)

    # Forward elimination (Fortran lines 36–42).
    for i in range(2, n):
        sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
        p = sig * y2[i - 1] + 2.0
        y2[i] = (sig - 1.0) / p
        u[i] = (6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i])
                       - (y[i] - y[i - 1]) / (x[i] - x[i - 1]))
                / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p

    # The upper boundary condition (Fortran lines 43–50).
    if ypn > NATURAL_SLOPE:
        qn = 0.0
        un = 0.0
    else:
        qn = 0.5
        un = (3.0 / (x[n] - x[n - 1])) * (ypn - (y[n] - y[n - 1])
                                          / (x[n] - x[n - 1]))
    y2[n] = (un - qn * u[n - 1]) / (qn * y2[n - 1] + 1.0)

    # Back substitution (Fortran lines 51–53).
    for k in range(n - 1, 0, -1):
        y2[k] = y2[k] * y2[k + 1] + u[k]
