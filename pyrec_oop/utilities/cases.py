"""Python version of cases.f (YREC 7be4133): the knots of a shape-preserving
quadratic spline on one interval (McAllister and Roulier).

Functions
---------
cases : The knots for case ncase (the routine; its kernel when accel.USE_NUMBA).
_cases_nb : cases' Numba kernel, the same operations compiled (called by meval's).

"""

from pyrec_oop import accel


def cases(p1: float, p2: float, m1: float, m2: float, q1: float, q2: float, e1: float, e2: float, v1: float, v2: float,
          w1: float, w2: float, z1: float, z2: float, y1: float, y2: float, ncase: int) -> tuple[float, float, float,
          float, float, float, float, float, float, float]:
    """The knots of the quadratic spline on (p1, q1), for case ncase (1 to
    4) of McAllister and Roulier's method.

    Translates: cases.f#CASES (7be4133)

    Parameters
    ----------
    p1, p2, q1, q2 : float
        The points of interpolation, (p1, p2) and (q1, q2).
    m1, m2 : float
        The slopes at the two points.
    e1, e2, v1, v2, w1, w2, z1, z2, y1, y2 : float
        The outputs, passed in with any value.
    ncase : int
        The case (from CHOOSE), which fixes the number and place of the knots.

    Returns
    -------
    e1, e2, v1, v2, w1, w2, z1, z2, y1, y2 : float
        The knots (v1, v2), (w1, w2), (z1, z2), and for case 4 also (e1, e2) and (y1, y2); those a case does not
        set are returned as passed in.

    """
    if accel.USE_NUMBA:
        return _cases_nb(p1, p2, m1, m2, q1, q2, e1, e2, v1, v2, w1, w2, z1, z2, y1, y2, ncase)

    # The divisions by m2 - m1, m1, and m2 are safe for the cases CHOOSE
    # picks (see the page).
    if ncase not in (3, 4):
        if ncase == 2:
            # Label 10: case 2 (Fortran lines 65–71).
            z1 = (p1 + q1) / 2.0
            v1 = (p1 + z1) / 2.0
            v2 = p2 + m1 * (v1 - p1)
            w1 = (z1 + q1) / 2.0
            w2 = q2 + m2 * (w1 - q1)
            z2 = (v2 + w2) / 2.0
            return e1, e2, v1, v2, w1, w2, z1, z2, y1, y2

        # Case 1, also any NCASE other than 2, 3, 4 (Fortran lines 51–62).
        z1 = (p2 - q2 + m2 * q1 - m1 * p1) / (m2 - m1)
        ztwo = p2 + m1 * (z1 - p1)
        v1 = (p1 + z1) / 2.0
        v2 = (p2 + ztwo) / 2.0
        w1 = (z1 + q1) / 2.0
        w2 = (ztwo + q2) / 2.0
        z2 = v2 + ((w2 - v2) / (w1 - v1)) * (z1 - v1)
        return e1, e2, v1, v2, w1, w2, z1, z2, y1, y2

    # Label 20: the parameters used in both cases 3 and 4 (Fortran lines
    # 74–81).
    c1 = p1 + (q2 - p2) / m1
    d1 = q1 + (p2 - q2) / m2
    h1 = 2.0 * c1 - p1
    j1 = 2.0 * d1 - q1
    mbar1 = (q2 - p2) / (h1 - p1)
    mbar2 = (p2 - q2) / (j1 - q1)

    # Case 3 (Fortran lines 84–94).
    if ncase == 3:
        k1 = (p2 - q2 + q1 * mbar2 - p1 * mbar1) / (mbar2 - mbar1)
        if abs(m1) > abs(m2):
            z1 = (k1 + p1) / 2.0  # label 30
        else:
            z1 = (k1 + q1) / 2.0
        # label 40
        v1 = (p1 + z1) / 2.0
        v2 = p2 + m1 * (v1 - p1)
        w1 = (q1 + z1) / 2.0
        w2 = q2 + m2 * (w1 - q1)
        z2 = v2 + ((w2 - v2) / (w1 - v1)) * (z1 - v1)
        return e1, e2, v1, v2, w1, w2, z1, z2, y1, y2

    # Label 50: case 4 (Fortran lines 97–108).
    y1 = (p1 + c1) / 2.0
    v1 = (p1 + y1) / 2.0
    v2 = m1 * (v1 - p1) + p2
    z1 = (d1 + q1) / 2.0
    w1 = (q1 + z1) / 2.0
    w2 = m2 * (w1 - q1) + q2
    mbar3 = (w2 - v2) / (w1 - v1)
    y2 = mbar3 * (y1 - v1) + v2
    z2 = mbar3 * (z1 - v1) + v2
    e1 = (y1 + z1) / 2.0
    e2 = mbar3 * (e1 - v1) + v2
    return e1, e2, v1, v2, w1, w2, z1, z2, y1, y2


# --- The Numba kernel (accel.py): the plain code's operations, compiled ---------------------------------------------


# inline='always': compiled into the calling kernel (a hot chain's small function; speed step c1, Nov 15, 2026).
@accel.njit(inline='always')
def _cases_nb(p1: float, p2: float, m1: float, m2: float, q1: float, q2: float, e1: float, e2: float, v1: float,
              v2: float, w1: float, w2: float, z1: float, z2: float, y1: float, y2: float, ncase: int) -> tuple:
    """cases' kernel: the same operations, compiled (README, Numba); callable from other kernels (meval's).
    Arguments and returns as cases'."""
    if ncase != 3 and ncase != 4:
        if ncase == 2:
            # Label 10: case 2 (Fortran lines 65–71).
            z1 = (p1 + q1) / 2.0
            v1 = (p1 + z1) / 2.0
            v2 = p2 + m1 * (v1 - p1)
            w1 = (z1 + q1) / 2.0
            w2 = q2 + m2 * (w1 - q1)
            z2 = (v2 + w2) / 2.0
            return e1, e2, v1, v2, w1, w2, z1, z2, y1, y2
        # Case 1, also any NCASE other than 2, 3, 4 (Fortran lines 51–62).
        z1 = (p2 - q2 + m2 * q1 - m1 * p1) / (m2 - m1)
        ztwo = p2 + m1 * (z1 - p1)
        v1 = (p1 + z1) / 2.0
        v2 = (p2 + ztwo) / 2.0
        w1 = (z1 + q1) / 2.0
        w2 = (ztwo + q2) / 2.0
        z2 = v2 + ((w2 - v2) / (w1 - v1)) * (z1 - v1)
        return e1, e2, v1, v2, w1, w2, z1, z2, y1, y2
    # Label 20: the parameters used in both cases 3 and 4 (Fortran lines 74–81).
    c1 = p1 + (q2 - p2) / m1
    d1 = q1 + (p2 - q2) / m2
    h1 = 2.0 * c1 - p1
    j1 = 2.0 * d1 - q1
    mbar1 = (q2 - p2) / (h1 - p1)
    mbar2 = (p2 - q2) / (j1 - q1)
    if ncase == 3:
        # Case 3 (Fortran lines 84–94).
        k1 = (p2 - q2 + q1 * mbar2 - p1 * mbar1) / (mbar2 - mbar1)
        if abs(m1) > abs(m2):
            z1 = (k1 + p1) / 2.0  # label 30
        else:
            z1 = (k1 + q1) / 2.0
        v1 = (p1 + z1) / 2.0
        v2 = p2 + m1 * (v1 - p1)
        w1 = (q1 + z1) / 2.0
        w2 = q2 + m2 * (w1 - q1)
        z2 = v2 + ((w2 - v2) / (w1 - v1)) * (z1 - v1)
        return e1, e2, v1, v2, w1, w2, z1, z2, y1, y2
    # Label 50: case 4 (Fortran lines 97–108).
    y1 = (p1 + c1) / 2.0
    v1 = (p1 + y1) / 2.0
    v2 = m1 * (v1 - p1) + p2
    z1 = (d1 + q1) / 2.0
    w1 = (q1 + z1) / 2.0
    w2 = m2 * (w1 - q1) + q2
    mbar3 = (w2 - v2) / (w1 - v1)
    y2 = mbar3 * (y1 - v1) + v2
    z2 = mbar3 * (z1 - v1) + v2
    e1 = (y1 + z1) / 2.0
    e2 = mbar3 * (e1 - v1) + v2
    return e1, e2, v1, v2, w1, w2, z1, z2, y1, y2
