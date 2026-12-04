"""Python version of search.f (YREC 7be4133): a binary search in an
increasing table, for the shape-preserving quadratic splines of McAllister
and Roulier.

Functions
---------
search : The binary search (the routine; its kernel when accel.USE_NUMBA).
_search_nb : search's Numba kernel, the same operations compiled (called by meval's).

"""

import numpy as np

from pyrec_oop import accel


def search(xtab: np.ndarray, num: int, s: float, lcn: int, fnd: int) -> tuple[int, int]:
    """Locate s in xtab[1..num], with xtab[1] <= s <= xtab[num]: lcn is the
    index of the last entry below s, or of the entry equal to s (then
    fnd = 1; otherwise fnd = 0).

    Translates: search.f#SEARCH (7be4133)

    Parameters
    ----------
    xtab : np.ndarray, shape: `(num + 1,)` at least, dtype: ``float64``
        The table xtab[1..num] (increasing).
    num : int
        The number of entries.
    s : float
        The value located.
    lcn, fnd : int
        Set only.

    Returns
    -------
    lcn : int
        The index of the last entry below s, or of the entry equal to s.
    fnd : int
        1 if an entry equals s, else 0.

    """
    if accel.USE_NUMBA:
        return _search_nb(xtab, num, s, lcn, fnd)

    # Fortran lines 51–53.
    first = 1
    last = num
    fnd = 0

    # The ends of the table (Fortran lines 55–63); equality of reals is
    # exact (see the page).
    if xtab[1] == s:
        return 1, 1
    if xtab[num] == s:  # label 10
        return num, 1

    # Bisection (labels 20–60, Fortran lines 67–91).
    while last - first != 1:  # label 20
        middle = (first + last) // 2
        if xtab[middle] < s:
            first = middle  # label 40
        elif xtab[middle] == s:
            return middle, 1  # label 50
        else:
            last = middle  # label 60
    lcn = first  # label 30
    return lcn, fnd


# --- The Numba kernel (accel.py): the plain code's operations, compiled ---------------------------------------------


# inline='always': compiled into the calling kernel (a hot chain's small function; speed step c1, Nov 15, 2026).
@accel.njit(inline='always')
def _search_nb(xtab: np.ndarray, num: int, s: float, lcn: int, fnd: int) -> tuple[int, int]:
    """search's kernel: the same operations, compiled; callable from other kernels (meval's). Arguments and
    returns as search's."""
    # Fortran lines 51–53.
    first = 1
    last = num
    fnd = 0
    # The ends of the table (Fortran lines 55–63).
    if xtab[1] == s:
        return 1, 1
    if xtab[num] == s:  # label 10
        return num, 1
    # Bisection (labels 20–60, Fortran lines 67–91).
    while last - first != 1:  # label 20
        middle = (first + last) // 2
        if xtab[middle] < s:
            first = middle  # label 40
        elif xtab[middle] == s:
            return middle, 1  # label 50
        else:
            last = middle  # label 60
    lcn = first  # label 30
    return lcn, fnd
