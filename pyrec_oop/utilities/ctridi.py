"""Python version of ctridi.f (YREC 7be4133): the tridiagonal solver
(Thomas algorithm; Numerical Recipes' TRIDAG) for the composition mixing step.

Functions
---------
ctridi : The routine, on tridi_mod's arrays.
ctridi_core : Its loops, the arrays as arguments, so that the same source compiles as `_ctridi_nb` (called from
    mixcom's kernel; Nov 20, 2026); it returns False where the Fortran stops (a singular matrix), and its caller
    stops with the Fortran's message.

"""

import numpy as np

from pyrec_oop import accel
from pyrec_oop.rotation import tridi_mod

SINGULAR = '#TRIDIA:SINGULAR MATRIX'  # The Fortran's STOP message (line 24).


def ctridi(n: int) -> None:
    """Solve the tridiagonal system a, b, c, d of tridi_mod (set by
    ccoeft) by forward elimination and back substitution, without
    pivoting; the solution goes to tridi_mod.u.

    Translates: ctridi.f#CTRIDI (7be4133)

    Arguments: n, the number of points. None is returned.

    """

    if not ctridi_core(n, tridi_mod.a, tridi_mod.b, tridi_mod.c, tridi_mod.d, tridi_mod.u, tridi_mod.gama):
        raise SystemExit(SINGULAR)


def ctridi_core(n: int, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, u: np.ndarray,
                gama: np.ndarray) -> bool:
    """CTRIDI's loops, as ctridi, with tridi_mod's arrays as arguments; False where the Fortran stops (a singular
    matrix: an exact zero pivot), the solution then left as far as it got.

    Translates: ctridi.f#CTRIDI (7be4133)

    """

    # Forward elimination (Fortran lines 19–26).
    bet = b[1]
    u[1] = d[1] / bet
    for j in range(2, n + 1):
        gama[j] = c[j - 1] / bet
        bet = b[j] - a[j] * gama[j]
        # Question (see the page): only an exact zero is caught.
        if bet == 0:
            return False
        u[j] = (d[j] - a[j] * u[j - 1]) / bet

    # Back substitution (Fortran lines 27–29).
    for j in range(n - 1, 0, -1):
        u[j] = u[j] - gama[j + 1] * u[j + 1]
    return True


_ctridi_nb = accel.njit(ctridi_core)
