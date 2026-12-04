"""Python version of spline.f (YREC 7be4133): the value of a
shape-preserving quadratic spline (McAllister and Roulier) at one point of
one interval.

Functions
---------
spline_piece : One quadratic piece between two abscissas, with its middle control value (the formula of labels 10,
    30, 50, 80, and 100).
spline_linear : The linear fallback where a piece's denominator would vanish (MHP 6/87).
spline : The value at one point (the routine; its kernel when accel.USE_NUMBA).

The utilities' kernels are `_<name>_nb`, compiled from the same source; the routine's kernel is `_spline_nb`, which
meval's kernel calls.

"""

from pyrec_oop import accel


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def spline_piece(xvals: float, a: float, ya: float, b: float, yb: float, c: float) -> float:
    """One quadratic piece of the spline on [a, b] at xvals (Fortran lines 68–69, 81–82, 104–105, 128–129, and
    141–142, which differ only in their names).

    (ya (b - x)^2 + 2 c (x - a)(b - x) + yb (x - a)^2) / (b - a)^2, each square as the product gfortran computes,
    the middle term in the Fortran's order ((c*2)*(x - a))*(b - x).

    Parameters
    ----------
    xvals : float
        The abscissa x.
    a, ya : float
        The piece's left end and its value.
    b, yb : float
        The piece's right end and its value.
    c : float
        The middle control value (V2, W2, or E2).

    Returns
    -------
    float
        The piece's value at xvals.

    """
    return (ya * ((b - xvals) * (b - xvals))
            + c * 2.0 * (xvals - a) * (b - xvals)
            + yb * ((xvals - a) * (xvals - a))) / ((b - a) * (b - a))


def spline_linear(xvals: float, xtabs: float, ytabs: float, xtabs1: float, ytabs1: float) -> float:
    """The fallback where a denominator would vanish (MHP 6/87): linear interpolation between the interval's ends
    (Fortran lines 71–72, and the same lines after each piece). It runs only for xvals outside [xtabs, xtabs1] (see
    the page).

    Parameters
    ----------
    xvals : float
        The abscissa.
    xtabs, ytabs, xtabs1, ytabs1 : float
        The interval's ends and their values.

    Returns
    -------
    float
        The linear interpolation's value at xvals.

    """
    fs = (xvals - xtabs) / (xtabs1 - xtabs)
    return ytabs + fs * (ytabs1 - ytabs)


# inline='always': compiled into the calling kernel (a hot chain's small function; speed step c1, Nov 15, 2026).
_spline_piece_nb = accel.njit(inline='always')(spline_piece)
_spline_linear_nb = accel.njit(inline='always')(spline_linear)


def spline(xvals: float, z1: float, z2: float, xtabs: float, ytabs: float, xtabs1: float, ytabs1: float, y1: float,
           y2: float, e2: float, w2: float, v2: float, ncase: int) -> float:
    """The value at xvals of the quadratic spline on [xtabs, xtabs1], made
    of quadratic pieces joined at one knot z1 (ncase 1-3) or at two knots
    y1 < z1 (ncase 4), with the parameters computed by MEVAL.

    Translates: spline.f#SPLINE (7be4133)

    Parameters
    ----------
    xvals : float
        The abscissa.
    z1, z2 : float
        The second knot and its value.
    xtabs, ytabs, xtabs1, ytabs1 : float
        The interval's ends and their values.
    y1, y2 : float
        The first knot and its value (case 4).
    e2, w2, v2 : float
        The middle control values.
    ncase : int
        The case, 1 to 4 (from CHOOSE).

    Returns
    -------
    float
        The spline's value at xvals.

    """
    if accel.USE_NUMBA:
        return _spline_nb(xvals, z1, z2, xtabs, ytabs, xtabs1, ytabs1, y1, y2, e2, w2, v2, ncase)

    # Cases 1, 2 or 3: where xvals lies relative to the knot (Fortran lines 51–87).
    if ncase != 4:
        if z1 < xvals:  # label 10 (Fortran lines 66–74)
            if xtabs1 != z1:
                return spline_piece(xvals, z1, z2, xtabs1, ytabs1, w2)
            return spline_linear(xvals, xtabs, ytabs, xtabs1, ytabs1)
        if z1 == xvals:  # label 20 (Fortran line 76)
            return z2
        if z1 != xtabs:  # label 30 (Fortran lines 79–87)
            return spline_piece(xvals, xtabs, ytabs, z1, z2, v2)
        return spline_linear(xvals, xtabs, ytabs, xtabs1, ytabs1)

    # Case 4 (label 40): where xvals lies relative to the first knot (Fortran lines 94–100); beyond it, label 70:
    # where xvals lies relative to the second knot (Fortran lines 118–147).
    if y1 < xvals:
        if z1 < xvals:  # label 100 (Fortran lines 139–147)
            if xtabs1 != z1:
                return spline_piece(xvals, z1, z2, xtabs1, ytabs1, w2)
            return spline_linear(xvals, xtabs, ytabs, xtabs1, ytabs1)
        if z1 == xvals:  # label 90 (Fortran line 136)
            return z2
        if z1 != y1:  # label 80 (Fortran lines 126–134)
            return spline_piece(xvals, y1, y2, z1, z2, e2)
        return spline_linear(xvals, xtabs, ytabs, xtabs1, ytabs1)

    # Case 4, up to the first knot (Fortran lines 102–113).
    if y1 == xvals:  # label 60
        return y2
    if y1 != xtabs:  # label 50
        return spline_piece(xvals, xtabs, ytabs, y1, y2, v2)
    return spline_linear(xvals, xtabs, ytabs, xtabs1, ytabs1)


# --- The Numba kernel (accel.py): the plain code's operations, compiled ---------------------------------------------


# inline='always': compiled into the calling kernel (a hot chain's small function; speed step c1, Nov 15, 2026).
@accel.njit(inline='always')
def _spline_nb(xvals: float, z1: float, z2: float, xtabs: float, ytabs: float, xtabs1: float, ytabs1: float,
               y1: float, y2: float, e2: float, w2: float, v2: float, ncase: int) -> float:
    """spline's kernel: the same operations, compiled; callable from other kernels (meval's). Arguments and returns
    as spline's."""
    # Cases 1, 2 or 3 (Fortran lines 51–87).
    if ncase != 4:
        if z1 < xvals:  # label 10
            if xtabs1 != z1:
                return _spline_piece_nb(xvals, z1, z2, xtabs1, ytabs1, w2)
            return _spline_linear_nb(xvals, xtabs, ytabs, xtabs1, ytabs1)
        if z1 == xvals:  # label 20
            return z2
        if z1 != xtabs:  # label 30
            return _spline_piece_nb(xvals, xtabs, ytabs, z1, z2, v2)
        return _spline_linear_nb(xvals, xtabs, ytabs, xtabs1, ytabs1)
    # Case 4, beyond the first knot (labels 40 and 70, Fortran lines 94–100 and 118–147).
    if y1 < xvals:
        if z1 < xvals:  # label 100
            if xtabs1 != z1:
                return _spline_piece_nb(xvals, z1, z2, xtabs1, ytabs1, w2)
            return _spline_linear_nb(xvals, xtabs, ytabs, xtabs1, ytabs1)
        if z1 == xvals:  # label 90
            return z2
        if z1 != y1:  # label 80
            return _spline_piece_nb(xvals, y1, y2, z1, z2, e2)
        return _spline_linear_nb(xvals, xtabs, ytabs, xtabs1, ytabs1)
    # Case 4, up to the first knot (Fortran lines 102–113).
    if y1 == xvals:  # label 60
        return y2
    if y1 != xtabs:  # label 50
        return _spline_piece_nb(xvals, xtabs, ytabs, y1, y2, v2)
    return _spline_linear_nb(xvals, xtabs, ytabs, xtabs1, ytabs1)
