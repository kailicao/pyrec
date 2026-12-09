"""Python version of ksplint.f (YREC development, 7be4133): the 4-point cubic spline of KSPLINE evaluated.

Functions
---------
ksplint : The spline's value at x (the routine; its Numba kernel when accel.USE_NUMBA).
_ksplint_nb : The kernel, with a stop status; eqscve's kernels call it directly.

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import iounits_mod

NM = 4  # The spline's number of points (PARAMETER).


def ksplint(xa: np.ndarray, ya: np.ndarray, y2a: np.ndarray, x: float, y: float) -> float:
    """Evaluate at ``x`` the 4-point cubic spline from KSPLINE.

    *Numerical Recipes*' SPLINT with ``NM`` = 4: bisection for the
    interval, then the cubic-spline formula. Outside the nodes it
    extrapolates with the end interval's cubic.

    Translates: ksplint.f#KSPLINT (7be4133)

    Parameters
    ----------
    xa, ya, y2a : np.ndarray, shape: `(NM + 1,)`, dtype: ``float64``
        Nodes, values and second derivatives, indices 1..4 (index 0 unused).
    x : float
        The point of evaluation.
    y : float
        Output only (passed in with any value).

    Returns
    -------
    y : float
        The spline's value at ``x``.

    """

    if accel.USE_NUMBA:
        yk, stop = _ksplint_nb(xa, ya, y2a, x)
        if not stop:
            return yk

    # Bisection for the bracketing interval (Fortran lines 15–26).
    klo = 1
    khi = NM
    while khi - klo > 1:  # label 1
        k = (khi + klo) // 2
        if xa[k] > x:
            khi = k
        else:
            klo = k

    # Stop if two nodes coincide (Fortran lines 28–36).
    h = xa[khi] - xa[klo]
    if h == 0.0:
        text = (f" KSPLINT: TWO ABSCISSAE COINCIDE AT{xa[klo]:14.6E}"
                f" X{x:14.6E}\n RUN STOPPED")                  # format 900
        print(text)
        iounits_mod.write(iounits_mod.ishort, text)
        raise SystemExit(1)    # STOP 1, the run-time error code

    # The cubic spline's value; the integer powers by squaring, as gfortran computes them (Fortran lines 38–41).
    a = (xa[khi] - x) / h
    b = (x - xa[klo]) / h
    y = (a * ya[klo] + b * ya[khi]
         + (((a * a) * a - a) * y2a[klo] + ((b * b) * b - b) * y2a[khi]) * (h * h) / 6.0)
    return y


@accel.njit(inline='always')
def _ksplint_nb(xa: np.ndarray, ya: np.ndarray, y2a: np.ndarray, x: float) -> tuple[float, int]:
    """ksplint's kernel (Fortran lines 15–41), callable from other kernels: returns (y, stop), stop 1 where two
    abscissae coincide (the plain ksplint then writes its message and stops)."""
    klo = 1
    khi = NM
    while khi - klo > 1:
        k = (khi + klo) // 2
        if xa[k] > x:
            khi = k
        else:
            klo = k
    h = xa[khi] - xa[klo]
    if h == 0.0:
        return 0.0, 1
    a = (xa[khi] - x) / h
    b = (x - xa[klo]) / h
    y = (a * ya[klo] + b * ya[khi]
         + (((a * a) * a - a) * y2a[klo] + ((b * b) * b - b) * y2a[khi]) * (h * h) / 6.0)
    return y, 0
