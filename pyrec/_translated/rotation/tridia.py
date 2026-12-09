"""Python version of tridia.f (YREC 7be4133): the tridiagonal solver of the
implicit angular-momentum diffusion step, with each point's change of
angular momentum.

Functions
---------
tridia : The routine: tridia_core on tridi_mod's arrays, compiled with Numba (accel.USE_NUMBA), plain otherwise.
tridia_core : Its loops, the arrays as arguments, so that the same source compiles as `_tridia_nb`;
    it reports a singular matrix, where the Fortran stops, to tridia, which stops with the Fortran's message.

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import dimensions_mod
from pyrec._translated.rotation import tridi_mod

# The Fortran's local array of starting angular velocities (SAVE).
u0 = np.zeros(dimensions_mod.json + 1)


def tridia(n: int, ei: np.ndarray, dj: np.ndarray, sumdj: float) -> float:
    """Solve the system a, b, c, d of tridi_mod (set by dcoeft) for the new
    angular velocities tridi_mod.u, and return each point's change of
    angular momentum dj (the surface's including the wind term, which
    dcoeft leaves in tridi_mod.gama[n]) and their sum.

    Translates: tridia.f#TRIDIA (7be4133)

    Arguments: n, the number of points; ei, the moments of inertia; dj, set
    in place; sumdj is passed in with any value.

    Returns sumdj.

    """

    sumdj, ok = (_tridia_nb if accel.USE_NUMBA else tridia_core)(n, ei, dj, tridi_mod.a, tridi_mod.b, tridi_mod.c,
                                                                  tridi_mod.d, tridi_mod.u, tridi_mod.gama, u0)
    if not ok:
        raise SystemExit('#TRIDIA:SINGULAR MATRIX')
    return sumdj


def tridia_core(n: int, ei: np.ndarray, dj: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray,
                u: np.ndarray, gama: np.ndarray, u0: np.ndarray) -> tuple[float, bool]:
    """TRIDIA's loops, as tridia, with tridi_mod's arrays and the SAVE'd u0 as arguments.

    Translates: tridia.f#TRIDIA (7be4133)

    Returns (sumdj, ok): ok False where the Fortran stops (a singular matrix), the solution then left as far as it
    got.

    """

    # The wind term, read from gama[n] before the elimination reuses gama
    # as work space; the starting angular velocities (Fortran lines 22–25).
    dj[n] = gama[n]
    for i in range(1, n + 1):
        u0[i] = d[i]

    # Forward elimination (Fortran lines 26–33).
    bet = b[1]
    u[1] = d[1] / bet
    for j in range(2, n + 1):          # loop 1
        gama[j] = c[j - 1] / bet
        bet = b[j] - a[j] * gama[j]
        if bet == 0:
            return 0.0, False
        u[j] = (d[j] - a[j] * u[j - 1]) / bet

    # The surface's change of angular momentum, wind included (Fortran
    # lines 34–35).
    dj[n] = dj[n] + (u[n] - u0[n]) * ei[n]
    sumdj = dj[n]

    # Question (see the page): a no-op, u[n] unchanged up to rounding
    # (Fortran lines 36–37).
    fj = 1.0 + (u[n] - u0[n]) / u0[n]
    u[n] = u0[n] * fj

    # Back substitution, and each point's change of angular momentum
    # (Fortran lines 38–42).
    for j in range(n - 1, 0, -1):      # loop 2
        u[j] = u[j] - gama[j + 1] * u[j + 1]
        dj[j] = (u[j] - u0[j]) * ei[j]
        sumdj = sumdj + dj[j]

    return sumdj, True


_tridia_nb = accel.njit(tridia_core)
