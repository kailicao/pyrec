"""Python version of choose.f (YREC 7be4133): the case of the shape-
preserving quadratic spline (McAllister and Roulier) for one interval.

Functions
---------
choose : The case, 1 to 4 (the routine; its kernel when accel.USE_NUMBA).
_opposite_signs : Label 80, an end slope of the sign opposite to the chord's.
_choose_nb, _opposite_signs_nb : Their Numba kernels, the same operations compiled (called by meval's).

"""

from pyrec_oop import accel


def choose(p1: float, p2: float, m1: float, m2: float, q1: float, q2: float, eps: float, ncase: int) -> int:
    """Choose which of the four cases of McAllister and Roulier's
    quadratic spline the interval needs, from the end slopes and the
    slope of the chord.

    Translates: choose.f#CHOOSE (7be4133)

    Parameters
    ----------
    p1, p2, q1, q2 : float
        The points of interpolation, (p1, p2) and (q1, q2).
    m1, m2 : float
        The slopes at the two points.
    eps : float
        The tolerance for slopes close to the chord's slope or twice it.
    ncase : int
        Passed in with any value.

    Returns
    -------
    int
        ncase, 1 to 4.

    """
    if accel.USE_NUMBA:
        return _choose_nb(p1, p2, m1, m2, q1, q2, eps, ncase)

    # The slope of the chord (Fortran line 52).
    # Question (see the page): no check that q1 != p1.
    spq = (q2 - p2) / (q1 - p1)

    # Modification by Marc Pinsonneault, to avoid a division by zero in
    # CASES: a zero end slope gives case 2 at once (Fortran line 57).
    if m1 == 0.0 or m2 == 0.0:
        return 2  # labels 9, 10

    # A flat chord (Fortran lines 59–65).
    if spq == 0.0:
        if m1 * m2 >= 0.0:
            return 2  # label 10
        return 1

    # Label 20: the end slopes against the chord's (Fortran lines 67–91).
    prod1 = spq * m1
    prod2 = spq * m2
    mref = abs(spq)
    mref1 = abs(m1)
    mref2 = abs(m2)
    if abs(spq - m1) <= eps * mref or abs(spq - m2) <= eps * mref:
        # label 30: an end slope close to the chord's: case 2 or 3.
        if prod1 < 0.0 or prod2 < 0.0:
            return _opposite_signs(prod1, prod2, mref, mref1, mref2, eps)
    else:
        if prod1 < 0.0 or prod2 < 0.0:
            return _opposite_signs(prod1, prod2, mref, mref1, mref2, eps)
        prod = (mref - mref1) * (mref - mref2)
        if prod < 0.0:
            # The two tangent lines meet between p1 and q1.
            return 1

    # Label 40: all three slopes have the same sign (Fortran lines
    # 92–122).
    if mref1 > 2.0 * mref:
        # label 50
        if mref2 > (2.0 - eps) * mref:
            return 4  # label 70
        return 3
    if mref2 > 2.0 * mref:
        # label 60
        if mref1 > (2.0 - eps) * mref:
            return 4  # label 70
        return 3
    # Both tangents cross the midline: a knot at (p1 + q1)/2.
    return 2


def _opposite_signs(prod1: float, prod2: float, mref: float, mref1: float, mref2: float, eps: float) -> int:
    """Label 80 of CHOOSE: at least one end slope has the sign opposite to
    the chord's (Fortran lines 126–146).

    Parameters
    ----------
    prod1, prod2 : float
        The chord's slope times each end slope.
    mref, mref1, mref2 : float
        The absolute values of the chord's slope and of the end slopes.
    eps : float
        CHOOSE's tolerance.

    Returns
    -------
    int
        ncase, 1 or 2.

    """
    if prod1 < 0.0 and prod2 < 0.0:
        return 2  # label 130
    if prod1 < 0.0:
        # label 90
        if mref2 > (1.0 + eps) * mref:
            return 1  # label 100
        return 2
    # label 110
    if mref1 > (1.0 + eps) * mref:
        return 1  # label 120
    return 2


# --- The Numba kernel (accel.py): the plain code's operations, compiled ---------------------------------------------


# inline='always': compiled into the calling kernel (a hot chain's small function; speed step c1, Nov 15, 2026).
@accel.njit(inline='always')
def _choose_nb(p1: float, p2: float, m1: float, m2: float, q1: float, q2: float, eps: float, ncase: int) -> int:
    """choose's kernel: the same operations, compiled; callable from other kernels (meval's). Arguments and
    returns as choose's."""
    # The slope of the chord (Fortran line 52).
    spq = (q2 - p2) / (q1 - p1)
    # A zero end slope gives case 2 at once (Fortran line 57).
    if m1 == 0.0 or m2 == 0.0:
        return 2  # labels 9, 10
    # A flat chord (Fortran lines 59–65).
    if spq == 0.0:
        if m1 * m2 >= 0.0:
            return 2  # label 10
        return 1
    # Label 20: the end slopes against the chord's (Fortran lines 67–91).
    prod1 = spq * m1
    prod2 = spq * m2
    mref = abs(spq)
    mref1 = abs(m1)
    mref2 = abs(m2)
    if abs(spq - m1) <= eps * mref or abs(spq - m2) <= eps * mref:
        if prod1 < 0.0 or prod2 < 0.0:
            return _opposite_signs_nb(prod1, prod2, mref, mref1, mref2, eps)
    else:
        if prod1 < 0.0 or prod2 < 0.0:
            return _opposite_signs_nb(prod1, prod2, mref, mref1, mref2, eps)
        prod = (mref - mref1) * (mref - mref2)
        if prod < 0.0:
            return 1
    # Label 40: all three slopes have the same sign (Fortran lines 92–122).
    if mref1 > 2.0 * mref:
        if mref2 > (2.0 - eps) * mref:
            return 4  # label 70
        return 3
    if mref2 > 2.0 * mref:
        if mref1 > (2.0 - eps) * mref:
            return 4  # label 70
        return 3
    return 2


# inline='always': compiled into the calling kernel (a hot chain's small function; speed step c1, Nov 15, 2026).
@accel.njit(inline='always')
def _opposite_signs_nb(prod1: float, prod2: float, mref: float, mref1: float, mref2: float, eps: float) -> int:
    """_opposite_signs, compiled, for choose's kernel (Fortran lines 126–146)."""
    if prod1 < 0.0 and prod2 < 0.0:
        return 2  # label 130
    if prod1 < 0.0:
        if mref2 > (1.0 + eps) * mref:
            return 1  # label 100
        return 2
    if mref1 > (1.0 + eps) * mref:
        return 1  # label 120
    return 2
