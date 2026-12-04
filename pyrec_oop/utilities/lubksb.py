"""Python version of lubksb.f (YREC development, 7be4133).

Functions
---------
lubksb : The routine (LUBKSB); with Numba, compiled as `_lubksb_nb`, which thdiff.py's kernel calls (Nov 20,
    2026).

"""

import numpy as np

from pyrec_oop import accel


def lubksb(a: np.ndarray, n: int, np_: int, indx: np.ndarray, b: np.ndarray) -> None:
    """Solve A x = b from the LU decomposition made by LUDCMP.

    *Numerical Recipes*' LUBKSB: forward substitution with L (unscrambling
    the row permutation ``indx`` and skipping the leading zeros of b), then
    back-substitution with U. The solution overwrites ``b``.

    Translates: lubksb.f#LUBKSB (7be4133)

    Parameters
    ----------
    a : ndarray, shape (np_ + 1, np_ + 1)
        The LU decomposition from LUDCMP, ``a[i, j]`` for ``A(I, J)``.
    n : int
        The order of the system.
    np_ : int
        The declared size of ``a`` (Fortran's ``NP``; renamed so as not
        to hide NumPy's usual name).
    indx : ndarray of int, shape (n + 1,)
        The row permutation from LUDCMP.
    b : ndarray, shape (n + 1,)
        In: the right-hand side. Out, in place: the solution.

    """

    # Forward substitution with L (loop 12, Fortran lines 23–38).
    ii = 0
    for i in range(1, n + 1):
        ll = indx[i]
        sum_ = b[ll]
        b[ll] = b[i]
        if ii != 0:
            for j in range(ii, i):  # loop 11
                sum_ = sum_ - a[i, j] * b[j]
        elif sum_ != 0.0:
            ii = i
        b[i] = sum_

    # Back substitution with U (loop 14, Fortran lines 39–48).
    for i in range(n, 0, -1):
        sum_ = b[i]
        if i < n:
            for j in range(i + 1, n + 1):  # loop 13
                sum_ = sum_ - a[i, j] * b[j]
        b[i] = sum_ / a[i, i]


_lubksb_nb = accel.njit(lubksb)
