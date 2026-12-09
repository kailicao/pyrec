"""Python version of meval.f (YREC development, 7be4133): the values of McAllister and Roulier's shape-preserving
quadratic spline at a run of points, for OSPLIN.

Functions
---------
meval : The values at xval[1..nume] (the routine; its kernel when accel.USE_NUMBA).
_meval_nb : meval's Numba kernel, the same operations compiled, CHOOSE, CASES, SEARCH, and SPLINE through theirs
    (called by osplin's).

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import dimensions_mod  # noqa: F401  (JSON, the declared size)
from pyrec._translated.utilities.cases import _cases_nb, cases
from pyrec._translated.utilities.choose import _choose_nb, choose
from pyrec._translated.utilities.search import _search_nb, search
from pyrec._translated.utilities.spline import _spline_nb, spline


def meval(xval: np.ndarray, yval: np.ndarray, xtab: np.ndarray, ytab: np.ndarray, mtab: np.ndarray, num: int, nume: int,
          eps: float, err: int) -> int:
    """Evaluate McAllister and Roulier's shape-preserving quadratic spline.

    Walks through the evaluation points ``xval`` and the data intervals
    together: points equal to a data abscissa get the data value; for each
    interval holding points, CHOOSE and CASES set the spline's parameters
    once and SPLINE evaluates it; points beyond the ends are extrapolated
    with the end intervals' splines. Called only by OSPLIN.

    Translates: meval.f#MEVAL (7be4133)

    Parameters
    ----------
    xval : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The points of evaluation, ``xval[1..nume]``, nondecreasing.
    yval : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        Set in place: the spline's values at ``xval``.
    xtab, ytab, mtab : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The data abscissae (increasing), ordinates and slopes,
        indices 1..num.
    num, nume : int
        The number of data points and of points of evaluation.
    eps : float
        Relative tolerance passed to CHOOSE.
    err : int
        Output only (passed in with any value).

    Returns
    -------
    err : int
        0 normal; 1 extrapolation occurred; 2 ``xval`` not sorted (then
        nothing is computed).

    """
    if accel.USE_NUMBA:
        return _meval_nb(xval, yval, xtab, ytab, mtab, num, nume, eps, err)


    # SAVE in the Fortran: every local is set before it is read within a
    # call, so all are kept local here. The spline's parameters start at
    # zero; CASES returns those a case does not set as passed in, and
    # SPLINE reads only those the case set.
    e1 = e2 = v1 = v2 = w1 = w2 = z1 = z2 = y1 = y2 = 0.0

    # Fortran lines 88–90.
    start = 1
    end = nume
    err = 0

    # Determine if xval is nondecreasing (loop 10, Fortran lines 91–99).
    if nume != 1:
        for i in range(1, nume):
            if xval[i + 1] < xval[i]:
                # Suspected bug (see OSPLIN's page): OSPLIN does not check
                # err, and yval is left as it was.
                err = 2
                return err  # label 230

    # Question (see the page): the Fortran's comment here says points
    # beyond the data get the end values; the code extrapolates instead.
    # Points below the first data abscissa (label 20, loop 30, Fortran
    # lines 107–110).
    for i in range(1, nume + 1):
        if xval[i] >= xtab[1]:
            break
        start = i + 1

    # Points above the last data abscissa (label 40, loop 50, Fortran
    # lines 113–121).
    for i in range(1, nume + 1):
        ind = nume + 1 - i
        if xval[ind] <= xtab[num]:
            break
        end = ind - 1

    # Extrapolate below the first data point (label 60, Fortran lines
    # 126–138).
    if start != 1:
        err = 1
        ncase = choose(xtab[1], ytab[1], mtab[1], mtab[2], xtab[2],
                       ytab[2], eps, 0)
        e1, e2, v1, v2, w1, w2, z1, z2, y1, y2 = cases(
            xtab[1], ytab[1], mtab[1], mtab[2], xtab[2], ytab[2],
            e1, e2, v1, v2, w1, w2, z1, z2, y1, y2, ncase)
        for i in range(1, start):  # loop 70
            yval[i] = spline(xval[i], z1, z2, xtab[1], ytab[1], xtab[2],
                             ytab[2], y1, y2, e2, w2, v2, ncase)
        if nume == 1:
            return err

    # Label 80 (Fortran lines 143–146).
    goto_200 = (nume == 1) and (end != nume)
    if not goto_200:
        # The interval of the first in-range point. Suspected bug (see
        # the page): if every point lies below xtab[1], start is
        # nume + 1 and the Fortran reads XVAL(NUME+1) here.
        lcn, fnd = search(xtab, num, xval[start], 0, 0)
        lcn1 = lcn + 1

        # Points equal to a data point take its value (label 90, Fortran
        # lines 152–178).
        if fnd != 0:
            while True:
                yval[start] = ytab[lcn]
                start1 = start
                start = start + 1
                if start > nume:
                    return err
                if xval[start1] != xval[start]:
                    break
            # Advance until a point lies strictly inside an interval
            # (labels 100, 110, 120).
            while xval[start] >= xtab[lcn1]:  # label 100
                if xval[start] == xtab[lcn1]:
                    while True:  # label 110
                        yval[start] = ytab[lcn1]
                        start1 = start
                        start = start + 1
                        if start > nume:
                            return err
                        if xval[start] != xval[start1]:
                            break
                lcn = lcn1  # label 120
                lcn1 = lcn1 + 1

        # The points within range of the data (label 130, Fortran lines
        # 185–190). With extrapolation below, the parameters of interval 1
        # are known.
        if not (lcn == 1 and err == 1):
            ncase = choose(xtab[lcn], ytab[lcn], mtab[lcn], mtab[lcn1],
                           xtab[lcn1], ytab[lcn1], eps, 0)
            e1, e2, v1, v2, w1, w2, z1, z2, y1, y2 = cases(
                xtab[lcn], ytab[lcn], mtab[lcn], mtab[lcn1],
                xtab[lcn1], ytab[lcn1],
                e1, e2, v1, v2, w1, w2, z1, z2, y1, y2, ncase)

        # Label 140, loop 190 (Fortran lines 192–237).
        for i in range(start, end + 1):
            if xval[i] < xtab[lcn1]:
                # label 150: the parameters of this interval are known.
                yval[i] = spline(xval[i], z1, z2, xtab[lcn], ytab[lcn],
                                 xtab[lcn1], ytab[lcn1], y1, y2, e2, w2,
                                 v2, ncase)
            elif xval[i] == xtab[lcn1]:
                yval[i] = ytab[lcn1]  # label 160
            else:
                while True:
                    lcn = lcn1  # label 170
                    lcn1 = lcn + 1
                    if xval[i] < xtab[lcn1]:
                        # label 180, then 150
                        ncase = choose(xtab[lcn], ytab[lcn], mtab[lcn],
                                       mtab[lcn1], xtab[lcn1], ytab[lcn1],
                                       eps, 0)
                        e1, e2, v1, v2, w1, w2, z1, z2, y1, y2 = cases(
                            xtab[lcn], ytab[lcn], mtab[lcn], mtab[lcn1],
                            xtab[lcn1], ytab[lcn1],
                            e1, e2, v1, v2, w1, w2, z1, z2, y1,
                            y2, ncase)
                        yval[i] = spline(xval[i], z1, z2, xtab[lcn],
                                         ytab[lcn], xtab[lcn1], ytab[lcn1],
                                         y1, y2, e2, w2, v2, ncase)
                        break
                    if xval[i] == xtab[lcn1]:
                        yval[i] = ytab[lcn1]  # label 160
                        break

        # The points beyond the last data point (Fortran lines 242–243).
        # Suspected bug (see the page): with every point above xtab[num],
        # end is 0 and the Fortran reads XVAL(0).
        if end == nume:
            return err
        goto_200 = not (lcn1 == num and xval[end] != xtab[num])

    # Label 200: extrapolation above the last data point (Fortran lines
    # 249–255).
    if goto_200:
        err = 1
        num1 = max(num - 1, 1)
        ncase = choose(xtab[num1], ytab[num1], mtab[num1], mtab[num],
                       xtab[num], ytab[num], eps, 0)
        e1, e2, v1, v2, w1, w2, z1, z2, y1, y2 = cases(
            xtab[num1], ytab[num1], mtab[num1], mtab[num], xtab[num],
            ytab[num], e1, e2, v1, v2, w1, w2, z1, z2, y1, y2,
            ncase)

    # Label 210 (Fortran lines 256–261).
    end1 = end + 1
    num1 = max(num - 1, 1)
    for i in range(end1, nume + 1):  # loop 220
        yval[i] = spline(xval[i], z1, z2, xtab[num1], ytab[num1],
                         xtab[num], ytab[num], y1, y2, e2, w2, v2, ncase)
    return err


# --- The Numba kernel (accel.py): the plain code's operations, compiled ---------------------------------------------


@accel.njit(_nrt=False)
def _meval_nb(xval: np.ndarray, yval: np.ndarray, xtab: np.ndarray, ytab: np.ndarray, mtab: np.ndarray, num: int,
              nume: int, eps: float, err: int) -> int:
    """meval's kernel: the same operations, compiled (docs/conventions.md, Numba), the locals the plain code may leave
    unset before their first use set to zero first (Numba types every path); callable from other kernels (osplin's).
    Arguments and returns as meval's."""
    ncase = 0
    lcn = 0
    lcn1 = 0
    e1 = e2 = v1 = v2 = w1 = w2 = z1 = z2 = y1 = y2 = 0.0
    start = 1
    # Fortran lines 88–90.
    end = nume
    err = 0
    # Determine if xval is nondecreasing (loop 10, Fortran lines 91–99).
    if nume != 1:
        for i in range(1, nume):
            if xval[i + 1] < xval[i]:
                err = 2
                return err  # label 230
    # Points below the first data abscissa (label 20, loop 30, Fortran lines 107–110).
    for i in range(1, nume + 1):
        if xval[i] >= xtab[1]:
            break
        start = i + 1
    # Points above the last data abscissa (label 40, loop 50, Fortran lines 113–121).
    for i in range(1, nume + 1):
        ind = nume + 1 - i
        if xval[ind] <= xtab[num]:
            break
        end = ind - 1
    # Extrapolate below the first data point (label 60, Fortran lines 126–138).
    if start != 1:
        err = 1
        ncase = _choose_nb(xtab[1], ytab[1], mtab[1], mtab[2], xtab[2],
                           ytab[2], eps, 0)
        e1, e2, v1, v2, w1, w2, z1, z2, y1, y2 = _cases_nb(
            xtab[1], ytab[1], mtab[1], mtab[2], xtab[2], ytab[2],
            e1, e2, v1, v2, w1, w2, z1, z2, y1, y2, ncase)
        for i in range(1, start):  # loop 70
            yval[i] = _spline_nb(xval[i], z1, z2, xtab[1], ytab[1], xtab[2],
                                 ytab[2], y1, y2, e2, w2, v2, ncase)
        if nume == 1:
            return err
    # Label 80 (Fortran lines 143–146).
    goto_200 = (nume == 1) and (end != nume)
    if not goto_200:
        lcn, fnd = _search_nb(xtab, num, xval[start], 0, 0)
        lcn1 = lcn + 1
        # Points equal to a data point take its value (label 90, Fortran lines 152–178).
        if fnd != 0:
            while True:
                yval[start] = ytab[lcn]
                start1 = start
                start = start + 1
                if start > nume:
                    return err
                if xval[start1] != xval[start]:
                    break
            while xval[start] >= xtab[lcn1]:  # label 100
                if xval[start] == xtab[lcn1]:
                    while True:  # label 110
                        yval[start] = ytab[lcn1]
                        start1 = start
                        start = start + 1
                        if start > nume:
                            return err
                        if xval[start] != xval[start1]:
                            break
                lcn = lcn1  # label 120
                lcn1 = lcn1 + 1
        # The points within range of the data (label 130, Fortran lines 185–190).
        if not (lcn == 1 and err == 1):
            ncase = _choose_nb(xtab[lcn], ytab[lcn], mtab[lcn], mtab[lcn1],
                               xtab[lcn1], ytab[lcn1], eps, 0)
            e1, e2, v1, v2, w1, w2, z1, z2, y1, y2 = _cases_nb(
                xtab[lcn], ytab[lcn], mtab[lcn], mtab[lcn1],
                xtab[lcn1], ytab[lcn1],
                e1, e2, v1, v2, w1, w2, z1, z2, y1, y2, ncase)
        # Label 140, loop 190 (Fortran lines 192–237).
        for i in range(start, end + 1):
            if xval[i] < xtab[lcn1]:
                yval[i] = _spline_nb(xval[i], z1, z2, xtab[lcn], ytab[lcn],
                                     xtab[lcn1], ytab[lcn1], y1, y2, e2, w2,
                                     v2, ncase)
            elif xval[i] == xtab[lcn1]:
                yval[i] = ytab[lcn1]  # label 160
            else:
                while True:
                    lcn = lcn1  # label 170
                    lcn1 = lcn + 1
                    if xval[i] < xtab[lcn1]:
                        ncase = _choose_nb(xtab[lcn], ytab[lcn], mtab[lcn],
                                           mtab[lcn1], xtab[lcn1], ytab[lcn1],
                                           eps, 0)
                        e1, e2, v1, v2, w1, w2, z1, z2, y1, y2 = _cases_nb(
                            xtab[lcn], ytab[lcn], mtab[lcn], mtab[lcn1],
                            xtab[lcn1], ytab[lcn1],
                            e1, e2, v1, v2, w1, w2, z1, z2, y1,
                            y2, ncase)
                        yval[i] = _spline_nb(xval[i], z1, z2, xtab[lcn],
                                             ytab[lcn], xtab[lcn1], ytab[lcn1],
                                             y1, y2, e2, w2, v2, ncase)
                        break
                    if xval[i] == xtab[lcn1]:
                        yval[i] = ytab[lcn1]  # label 160
                        break
        # The points beyond the last data point (Fortran lines 242–243).
        if end == nume:
            return err
        goto_200 = not (lcn1 == num and xval[end] != xtab[num])
    # Label 200: extrapolation above the last data point (Fortran lines 249–255).
    if goto_200:
        err = 1
        num1 = max(num - 1, 1)
        ncase = _choose_nb(xtab[num1], ytab[num1], mtab[num1], mtab[num],
                           xtab[num], ytab[num], eps, 0)
        e1, e2, v1, v2, w1, w2, z1, z2, y1, y2 = _cases_nb(
            xtab[num1], ytab[num1], mtab[num1], mtab[num], xtab[num],
            ytab[num], e1, e2, v1, v2, w1, w2, z1, z2, y1, y2,
            ncase)
    # Label 210 (Fortran lines 256–261).
    end1 = end + 1
    num1 = max(num - 1, 1)
    for i in range(end1, nume + 1):  # loop 220
        yval[i] = _spline_nb(xval[i], z1, z2, xtab[num1], ytab[num1],
                             xtab[num], ytab[num], y1, y2, e2, w2, v2, ncase)
    return err
