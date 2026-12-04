"""Python version of slopes.f (YREC 7be4133): the derivatives at the nodes
for the shape-preserving quadratic splines of McAllister and Roulier, and
KC's SAFEDIVIDE.

Functions
---------
slopes : The derivatives at the nodes (the routine; its kernel when accel.USE_NUMBA).
safedivide : A quotient, or 0 when either operand is zero (slopes.f's second routine).
_slopes_nb, _safedivide_nb : Their Numba kernels, the same operations compiled (called by osplin's).

"""

import numpy as np

from pyrec_oop import accel


def slopes(xtab: np.ndarray, ytab: np.ndarray, mtab: np.ndarray, num: int) -> None:
    """The derivative mtab[i] at each node, chosen so that the osculatory
    quadratic spline has one extra knot per interval and keeps convexity
    and monotonicity where the data allow.

    Translates: slopes.f#SLOPES (7be4133)

    Parameters
    ----------
    xtab, ytab : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The table xtab[1..num] (increasing), ytab[1..num].
    mtab : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        Set in place: the derivatives mtab[1..num].
    num : int
        The number of nodes (at least 3).

    """
    if accel.USE_NUMBA:
        _slopes_nb(xtab, ytab, mtab, num)
        return

    # The first three points' chords (Fortran lines 50–62).
    # Question (see the page): at least three points.
    # Question (see the page): unprotected divisions remain.
    num1 = num - 1
    im1 = 1
    i = 2
    i1 = 3
    ydif1 = ytab[2] - ytab[1]
    ydif2 = ytab[3] - ytab[2]
    m1 = ydif1 / (xtab[2] - xtab[1])
    m1s = m1
    m2 = ydif2 / (xtab[3] - xtab[2])
    m2s = m2

    # The interior nodes (Fortran lines 66–97).
    while True:
        if m1 == 0.0 or m2 == 0.0 or (m1 * m2) <= 0.0:  # label 10
            mtab[i] = 0.0  # label 20
        elif abs(m1) > abs(m2):
            xbar = (ydif2 / m1) + xtab[i]  # label 30
            xhat = (xbar + xtab[i1]) / 2.0
            mtab[i] = ydif2 / (xhat - xtab[i])
        else:
            xbar = (-ydif1 / m2) + xtab[i]  # label 40
            xhat = (xtab[im1] + xbar) / 2.0
            mtab[i] = ydif1 / (xtab[i] - xhat)
        im1 = i  # label 50
        i = i1
        i1 = i1 + 1
        if i > num1:
            break
        ydif1 = ytab[i] - ytab[im1]
        ydif2 = ytab[i1] - ytab[i]
        m1 = ydif1 / (xtab[i] - xtab[im1])
        # Question (see the page): where the denominator can be zero.
        m2 = safedivide(ydif2, (xtab[i1] - xtab[i]), m2)

    # The last node (label 60, Fortran lines 100–110).
    if (m1 * m2) < 0.0:
        mtab[num] = 2.0 * m2  # label 80
    else:
        xmid = (xtab[num1] + xtab[num]) / 2.0
        yxmid = mtab[num1] * (xmid - xtab[num1]) + ytab[num1]
        mtab[num] = safedivide((ytab[num] - yxmid), (xtab[num] - xmid),
                               mtab[num])
        if (mtab[num] * m2) < 0.0:
            mtab[num] = 0.0  # label 70

    # The first node (label 90, Fortran lines 113–121).
    if (m1s * m2s) < 0.0:
        mtab[1] = 2.0 * m1s  # label 110
        return
    xmid = (xtab[1] + xtab[2]) / 2.0
    yxmid = mtab[2] * (xmid - xtab[2]) + ytab[2]
    mtab[1] = (yxmid - ytab[1]) / (xmid - xtab[1])
    if (mtab[1] * m1s) < 0.0:
        mtab[1] = 0.0  # label 100


def safedivide(numerator: float, denominator: float, result: float) -> float:
    """numerator / denominator, or 0 when either is zero (KC 2025-05-31).

    Translates: slopes.f#SAFEDIVIDE (7be4133)

    Parameters
    ----------
    numerator, denominator : float
        The operands.
    result : float
        Set only.

    Returns
    -------
    float
        result: the quotient, or 0.

    """
    # Fortran lines 135–138.
    result = 0.0
    if numerator != 0.0 and denominator != 0.0:
        result = numerator / denominator
    return result


# --- The Numba kernel (accel.py): the plain code's operations, compiled ---------------------------------------------


@accel.njit(_nrt=False)
def _slopes_nb(xtab: np.ndarray, ytab: np.ndarray, mtab: np.ndarray, num: int) -> None:
    """slopes' kernel: the same operations, compiled; callable from other kernels (osplin's). Arguments as
    slopes'."""
    # The first three points' chords (Fortran lines 50–62).
    num1 = num - 1
    im1 = 1
    i = 2
    i1 = 3
    ydif1 = ytab[2] - ytab[1]
    ydif2 = ytab[3] - ytab[2]
    m1 = ydif1 / (xtab[2] - xtab[1])
    m1s = m1
    m2 = ydif2 / (xtab[3] - xtab[2])
    m2s = m2
    # The interior nodes (Fortran lines 66–97).
    while True:
        if m1 == 0.0 or m2 == 0.0 or (m1 * m2) <= 0.0:  # label 10
            mtab[i] = 0.0  # label 20
        elif abs(m1) > abs(m2):
            xbar = (ydif2 / m1) + xtab[i]  # label 30
            xhat = (xbar + xtab[i1]) / 2.0
            mtab[i] = ydif2 / (xhat - xtab[i])
        else:
            xbar = (-ydif1 / m2) + xtab[i]  # label 40
            xhat = (xtab[im1] + xbar) / 2.0
            mtab[i] = ydif1 / (xtab[i] - xhat)
        im1 = i  # label 50
        i = i1
        i1 = i1 + 1
        if i > num1:
            break
        ydif1 = ytab[i] - ytab[im1]
        ydif2 = ytab[i1] - ytab[i]
        m1 = ydif1 / (xtab[i] - xtab[im1])
        m2 = _safedivide_nb(ydif2, (xtab[i1] - xtab[i]), m2)
    # The last node (label 60, Fortran lines 100–110).
    if (m1 * m2) < 0.0:
        mtab[num] = 2.0 * m2  # label 80
    else:
        xmid = (xtab[num1] + xtab[num]) / 2.0
        yxmid = mtab[num1] * (xmid - xtab[num1]) + ytab[num1]
        mtab[num] = _safedivide_nb((ytab[num] - yxmid), (xtab[num] - xmid),
                                   mtab[num])
        if (mtab[num] * m2) < 0.0:
            mtab[num] = 0.0  # label 70
    # The first node (label 90, Fortran lines 113–121).
    if (m1s * m2s) < 0.0:
        mtab[1] = 2.0 * m1s  # label 110
        return
    xmid = (xtab[1] + xtab[2]) / 2.0
    yxmid = mtab[2] * (xmid - xtab[2]) + ytab[2]
    mtab[1] = (yxmid - ytab[1]) / (xmid - xtab[1])
    if (mtab[1] * m1s) < 0.0:
        mtab[1] = 0.0  # label 100


# inline='always': compiled into the calling kernel (a hot chain's small function; speed step c1, Nov 15, 2026).
@accel.njit(inline='always')
def _safedivide_nb(numerator: float, denominator: float, result: float) -> float:
    """safedivide, compiled, for slopes' kernel (Fortran lines 135–138)."""
    result = 0.0
    if numerator != 0.0 and denominator != 0.0:
        result = numerator / denominator
    return result
