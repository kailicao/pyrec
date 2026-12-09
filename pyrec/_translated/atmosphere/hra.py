"""Python version of hra.f (YREC 7be4133): the Harvard Reference
Atmosphere's T(tau) relation.

Functions
---------
hra : The routine; with Numba, its kernel `_hra_nb`, which qatm.py's kernel calls directly.

"""

import math

from pyrec.support import accel


def hra(tau: float) -> float:
    """Return log10 T at optical depth tau from a ninth-degree polynomial
    in log10 tau (a fit to the Harvard Reference Atmosphere).

    Translates: hra.f#HRA (7be4133)

    Arguments: tau.

    Returns log10 T. With Numba (accel.USE_NUMBA), the kernel _hra_nb
    runs, the same operations.

    """

    if accel.USE_NUMBA:
        return _hra_nb(tau)

    # Question (see the page): the range of tau the fit is valid for.
    # The polynomial in log10 tau (Fortran lines 13–33).
    tl = math.log10(tau)
    x = 3.81152046471
    x = x + 0.146133736471 * tl
    tl2 = tl * tl
    x = x + 0.0267719174279 * tl2
    tl3 = tl2 * tl
    x = x - 0.029280655317 * tl3
    tl4 = tl3 * tl
    x = x - 0.0123814456666 * tl4
    tl5 = tl4 * tl
    x = x + 0.00285734990893 * tl5
    tl6 = tl5 * tl
    x = x + 0.0024575213331 * tl6
    tl7 = tl6 * tl
    x = x + 0.000521560431455 * tl7
    tl8 = tl7 * tl
    x = x + 4.71770176883e-5 * tl8
    tl9 = tl8 * tl
    x = x + 1.58685112637e-6 * tl9
    return x


@accel.njit(_nrt=False)
def _hra_nb(tau: float) -> float:
    """hra's kernel, the same operations: log10 T at optical depth tau."""
    tl = math.log10(tau)
    x = 3.81152046471
    x = x + 0.146133736471 * tl
    tl2 = tl * tl
    x = x + 0.0267719174279 * tl2
    tl3 = tl2 * tl
    x = x - 0.029280655317 * tl3
    tl4 = tl3 * tl
    x = x - 0.0123814456666 * tl4
    tl5 = tl4 * tl
    x = x + 0.00285734990893 * tl5
    tl6 = tl5 * tl
    x = x + 0.0024575213331 * tl6
    tl7 = tl6 * tl
    x = x + 0.000521560431455 * tl7
    tl8 = tl7 * tl
    x = x + 4.71770176883e-5 * tl8
    tl9 = tl8 * tl
    x = x + 1.58685112637e-6 * tl9
    return x
