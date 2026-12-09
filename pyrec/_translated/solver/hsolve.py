"""Python version of hsolve.f (YREC 7be4133): the last stage of the
Henyey solution, the surface condition and the back-substitution.

Functions
---------
hsolve : The surface 2x2 system and the back-substitution (the routine; its kernel when accel.USE_NUMBA).
_hsolve_nb : hsolve's Numba kernel, the same operations compiled.

"""

import numpy as np

from pyrec.support import accel


def hsolve(m: int, hha: np.ndarray, hhb: np.ndarray, hsrf: np.ndarray) -> None:
    """Solve the 2x2 surface system for the two corrections at point m
    (qqqp, qqqt), then back-substitute inward through the eliminated
    rows; on return hhb[1:5, i] holds the four corrections at point i.

    Translates: hsolve.f#HSOLVE (7be4133)

    Parameters
    ----------
    m : int
        The number of points.
    hha : np.ndarray, shape: `(5, 3, JSON + 1)`, dtype: ``float64``
        The eliminated coefficients, hha[1:5, 1:3, i] (index 0 unused).
    hhb : np.ndarray, shape: `(5, JSON + 1)`, dtype: ``float64``
        Changed in place: the right-hand sides on entry, the four corrections at each point on return.
    hsrf : np.ndarray, shape: `(7,)`, dtype: ``float64``
        The six surface boundary-condition entries (index 0 unused).

    """
    if accel.USE_NUMBA:
        _hsolve_nb(m, hha, hhb, hsrf)
        return

    # The surface 2x2 system (Fortran lines 21–27).
    # Question (see the page): no check for a zero pivot.
    div = 1.0 / (hsrf[1] - hha[3, 1, m])
    pivot = (hsrf[4] - hha[4, 1, m]) * div
    hhb[1, 1] = hsrf[3] - hhb[3, m]
    hhb[2, 1] = (hsrf[6] - hhb[4, m]) - pivot * hhb[1, 1]
    qtemp = hsrf[2] - hha[3, 2, m]
    qqqt = hhb[2, 1] / (hsrf[5] - hha[4, 2, m] - pivot * qtemp)
    qqqp = div * (hhb[1, 1] - qqqt * qtemp)

    # Inward from the surface (Fortran lines 28–38).
    for i in range(2, m + 1):  # label 10
        im = m + 2 - i
        pstore = hhb[1, im] - qqqp * hha[1, 1, im] - qqqt * hha[1, 2, im]
        tstore = hhb[2, im] - qqqp * hha[2, 1, im] - qqqt * hha[2, 2, im]
        hhb[3, im] = hhb[3, im] - qqqp * hha[3, 1, im] - qqqt * hha[3, 2, im]
        hhb[4, im] = hhb[4, im] - qqqp * hha[4, 1, im] - qqqt * hha[4, 2, im]
        hhb[1, im] = qqqp
        hhb[2, im] = qqqt
        qqqp = pstore
        qqqt = tstore

    # The centre (Fortran lines 39–42).
    hhb[1, 1] = qqqp
    hhb[2, 1] = qqqt
    hhb[3, 1] = hhb[3, 1] - qqqp * hha[3, 1, 1] - qqqt * hha[3, 2, 1]
    hhb[4, 1] = hhb[4, 1] - qqqp * hha[4, 1, 1] - qqqt * hha[4, 2, 1]


@accel.njit
def _hsolve_nb(m: int, hha: np.ndarray, hhb: np.ndarray, hsrf: np.ndarray) -> None:
    """hsolve's kernel: the same operations, compiled (docs/conventions.md, Numba); arguments as hsolve's."""
    # The surface 2x2 system (Fortran lines 21–27).
    div = 1.0 / (hsrf[1] - hha[3, 1, m])
    pivot = (hsrf[4] - hha[4, 1, m]) * div
    hhb[1, 1] = hsrf[3] - hhb[3, m]
    hhb[2, 1] = (hsrf[6] - hhb[4, m]) - pivot * hhb[1, 1]
    qtemp = hsrf[2] - hha[3, 2, m]
    qqqt = hhb[2, 1] / (hsrf[5] - hha[4, 2, m] - pivot * qtemp)
    qqqp = div * (hhb[1, 1] - qqqt * qtemp)
    # Inward from the surface (Fortran lines 28–38).
    for i in range(2, m + 1):  # label 10
        im = m + 2 - i
        pstore = hhb[1, im] - qqqp * hha[1, 1, im] - qqqt * hha[1, 2, im]
        tstore = hhb[2, im] - qqqp * hha[2, 1, im] - qqqt * hha[2, 2, im]
        hhb[3, im] = hhb[3, im] - qqqp * hha[3, 1, im] - qqqt * hha[3, 2, im]
        hhb[4, im] = hhb[4, im] - qqqp * hha[4, 1, im] - qqqt * hha[4, 2, im]
        hhb[1, im] = qqqp
        hhb[2, im] = qqqt
        qqqp = pstore
        qqqt = tstore
    # The centre (Fortran lines 39–42).
    hhb[1, 1] = qqqp
    hhb[2, 1] = qqqt
    hhb[3, 1] = hhb[3, 1] - qqqp * hha[3, 1, 1] - qqqt * hha[3, 2, 1]
    hhb[4, 1] = hhb[4, 1] - qqqp * hha[4, 1, 1] - qqqt * hha[4, 2, 1]
