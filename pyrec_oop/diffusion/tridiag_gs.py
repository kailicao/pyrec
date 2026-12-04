"""Python version of tridiag_gs.f (YREC 7be4133): the general tridiagonal
solver (Thomas algorithm), used by gravitational settling and the Li run.

Functions
---------
tridiag_gs : The routine (TRIDIAG_GS): tridiag_gs_core on the SAVE'd work array.
tridiag_gs_core : Its arithmetic, the work array an argument, returning 1 for the Fortran's stop on a singular
    matrix; with Numba, compiled from the same source as `_tridiag_gs_nb`, which microdiff_run's kernel calls
    (Nov 20, 2026).

"""

import numpy as np

from pyrec_oop import accel
from pyrec_oop.io import dimensions_mod

# The Fortran's local work array (SAVE; every element read is set first).
gama = np.zeros(dimensions_mod.json + 1)


def tridiag_gs(a: np.ndarray, b: np.ndarray, c: np.ndarray, ex_prime: np.ndarray, npt: int, ex: np.ndarray) -> None:
    """Solve a_j x_{j-1} + b_j x_j + c_j x_{j+1} = ex_prime_j, j = 1..npt,
    by forward elimination and back substitution, without pivoting.

    Translates: tridiag_gs.f#TRIDIAG_GS (7be4133)

    Arguments: the diagonals a, b, c and the right-hand side ex_prime
    (arrays, index 0 unused); npt, the number of points; ex, the solution,
    set in place. None is returned.

    """

    if tridiag_gs_core(a, b, c, ex_prime, npt, ex, gama):
        raise SystemExit('#TRIDIA:SINGULAR MATRIX')


def tridiag_gs_core(a: np.ndarray, b: np.ndarray, c: np.ndarray, ex_prime: np.ndarray, npt: int, ex: np.ndarray,
                    gama: np.ndarray) -> int:
    """TRIDIAG_GS's arithmetic, as tridiag_gs, with its work array GAMA as an argument; returns 0, or 1 where the
    Fortran stops (a zero pivot), which the caller raises.

    Translates: tridiag_gs.f#TRIDIAG_GS (7be4133)

    """

    # Forward elimination (Fortran lines 17–24).
    bet = b[1]
    ex[1] = ex_prime[1] / bet
    for j in range(2, npt + 1):          # loop 1
        gama[j] = c[j - 1] / bet
        bet = b[j] - a[j] * gama[j]
        if bet == 0:
            return 1  # Fortran line 22: STOP '#TRIDIA:SINGULAR MATRIX' (raised by tridiag_gs)
        ex[j] = (ex_prime[j] - a[j] * ex[j - 1]) / bet

    # Back substitution (Fortran lines 25–27).
    for j in range(npt - 1, 0, -1):      # loop 2
        ex[j] = ex[j] - gama[j + 1] * ex[j + 1]
    return 0


_tridiag_gs_nb = accel.njit(tridiag_gs_core, _nrt=False)
