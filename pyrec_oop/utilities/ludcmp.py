"""Python version of ludcmp.f (YREC development, 7be4133).

Functions
---------
ludcmp : The routine (LUDCMP).
ludcmp_core : Its arithmetic, without the stop on a singular matrix; with Numba, compiled as `_ludcmp_core_nb`.
_ludcmp_nb : ludcmp as a kernel, for thdiff.py's kernel (Nov 20, 2026: the settling coefficients ran in plain
    Python): the same arithmetic, the stop raised as ValueError (Numba cannot raise SystemExit).

"""

import numpy as np

from pyrec_oop import accel

NMAX = 100
TINY = 1.0e-20


def ludcmp(a: np.ndarray, n: int, np_: int, indx: np.ndarray, d: float) -> float:
    """LU decomposition with partial pivoting (Crout, implicit scaling).

    *Numerical Recipes*' LUDCMP: ``a`` is replaced by L (below the
    diagonal, unit diagonal implied) and U; ``indx`` records the row
    swaps and ``d`` their parity. LUBKSB then solves systems with it.

    Translates: ludcmp.f#LUDCMP (7be4133)

    Parameters
    ----------
    a : ndarray, shape (np_ + 1, np_ + 1)
        In: the matrix, ``a[i, j]`` for ``A(I, J)``. Out, in place: its
        LU decomposition.
    n : int
        The order of the matrix.
    np_ : int
        The declared size of ``a`` (Fortran's ``NP``).
    indx : ndarray of int, shape (n + 1,)
        Set in place: the row permutation.
    d : float
        Output only (passed in with any value).

    Returns
    -------
    d : float
        +1 or -1, the parity of the row interchanges.

    """

    d = ludcmp_core(a, n, np_, indx)
    if d == 0.0:
        raise SystemExit("Singular matrix.")
    return d


def ludcmp_core(a: np.ndarray, n: int, np_: int, indx: np.ndarray) -> float:
    """LUDCMP's arithmetic, as ludcmp, returning 0 in place of the Fortran's stop on a singular matrix (a row of
    zeros), which the caller turns into the stop (Numba cannot raise SystemExit).

    Translates: ludcmp.f#LUDCMP (7be4133)

    """

    # The scale vector VV has a fixed size NMAX, and n is not checked
    # against it (THDIFF passes n <= 42).
    vv = np.zeros(NMAX + 1)
    imax = 0

    # Each row's scale (Fortran lines 34–42).
    d = 1.0
    for i in range(1, n + 1):  # loop 12
        aamax = 0.0
        for j in range(1, n + 1):  # loop 11
            if abs(a[i, j]) > aamax:
                aamax = abs(a[i, j])
        if aamax == 0.0:
            return 0.0  # Fortran line 40: STOP 'Singular matrix.' (raised by ludcmp)
        vv[i] = 1.0 / aamax

    # Crout's method, column by column (loop 19, Fortran lines 43–93).
    for j in range(1, n + 1):
        # U above the diagonal (Fortran lines 44–55).
        if j > 1:
            for i in range(1, j):  # loop 14
                sum_ = a[i, j]
                if i > 1:
                    for k in range(1, i):  # loop 13
                        sum_ = sum_ - a[i, k] * a[k, j]
                    a[i, j] = sum_

        # The candidates below, and the largest scaled pivot (Fortran
        # lines 57–73).
        aamax = 0.0
        for i in range(j, n + 1):  # loop 16
            sum_ = a[i, j]
            if j > 1:
                for k in range(1, j):  # loop 15
                    sum_ = sum_ - a[i, k] * a[k, j]
                a[i, j] = sum_
            dum = vv[i] * abs(sum_)
            if dum >= aamax:
                imax = i
                aamax = dum

        # Swap rows (Fortran lines 74–82).
        if j != imax:
            for k in range(1, n + 1):  # loop 17
                dum = a[imax, k]
                a[imax, k] = a[j, k]
                a[j, k] = dum
            d = -d
            vv[imax] = vv[j]

        # Divide by the pivot, TINY if zero (Fortran lines 84–91).
        indx[j] = imax
        if j != n:
            if a[j, j] == 0.0:
                a[j, j] = TINY
            dum = 1.0 / a[j, j]
            for i in range(j + 1, n + 1):  # loop 18
                a[i, j] = a[i, j] * dum

    # Fortran line 94.
    if a[n, n] == 0.0:
        a[n, n] = TINY
    return d


_ludcmp_core_nb = accel.njit(ludcmp_core)


@accel.njit
def _ludcmp_nb(a: np.ndarray, n: int, np_: int, indx: np.ndarray, d: float) -> float:
    """ludcmp as a kernel: ludcmp_core compiled, the Fortran's STOP raised as ValueError."""
    d = _ludcmp_core_nb(a, n, np_, indx)
    if d == 0.0:
        raise ValueError("Singular matrix.")
    return d
