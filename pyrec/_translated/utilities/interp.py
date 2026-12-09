"""Python version of interp.f (YREC 7be4133): 4-point Lagrange weights
and derivative weights.

Functions
---------
interp : The weights at x for the nodes a[1:5] (the routine; its Numba kernel when accel.USE_NUMBA).
_interp_nb : The kernel, the same statements compiled; the opacities' kernels call it directly.

"""

import numpy as np

from pyrec.support import accel


def interp(a: np.ndarray, b: np.ndarray, c: np.ndarray, x: float) -> None:
    """Set b to the 4-point Lagrange interpolation weights at x for the
    nodes a[1:5], and c to the weights of the first derivative.

    Translates: interp.f#INTERP (7be4133)

    Parameters
    ----------
    a : np.ndarray, shape: `(5,)` at least, dtype: ``float64``
        The four nodes, a[1..4] (index 0 unused).
    b : np.ndarray, shape: `(5,)` at least, dtype: ``float64``
        Set in place: the weights b[1..4], f(x) ~ sum_i b[i] f(a[i]).
    c : np.ndarray, shape: `(5,)` at least, dtype: ``float64``
        Set in place: the weights c[1..4] of the first derivative.
    x : float
        The point of interpolation.

    """

    if accel.USE_NUMBA:
        _interp_nb(a, b, c, x)
        return

    # The node differences and the denominators (Fortran lines 19–28).
    a43 = a[4] - a[3]
    a42 = a[4] - a[2]
    a41 = a[4] - a[1]
    a32 = a[3] - a[2]
    a31 = a[3] - a[1]
    a21 = a[2] - a[1]
    d1 = -a21 * a31 * a41
    d2 = a21 * a32 * a42
    d3 = -a31 * a32 * a43
    d4 = a41 * a42 * a43

    # The interpolation weights (Fortran lines 29–36).
    xa1 = x - a[1]
    xa2 = x - a[2]
    xa3 = x - a[3]
    xa4 = x - a[4]
    b[1] = (xa2 * xa3 * xa4) / d1
    b[2] = (xa1 * xa3 * xa4) / d2
    b[3] = (xa1 * xa2 * xa4) / d3
    b[4] = (xa1 * xa2 * xa3) / d4

    # The derivative weights (Fortran lines 37–40).
    c[1] = (xa3 * xa4 + xa2 * xa4 + xa2 * xa3) / d1
    c[2] = (xa3 * xa4 + xa1 * xa4 + xa1 * xa3) / d2
    c[3] = (xa2 * xa4 + xa1 * xa4 + xa1 * xa2) / d3
    c[4] = (xa2 * xa3 + xa1 * xa3 + xa1 * xa2) / d4


# --- The Numba kernel (accel.py): the statements above, compiled; the opacities' kernels call it directly. ---------

@accel.njit(_nrt=False, inline='always')
def _interp_nb(a: np.ndarray, b: np.ndarray, c: np.ndarray, x: float) -> None:
    """interp's kernel (Fortran lines 19–40): the same statements, compiled; arguments as interp's."""
    a43 = a[4] - a[3]
    a42 = a[4] - a[2]
    a41 = a[4] - a[1]
    a32 = a[3] - a[2]
    a31 = a[3] - a[1]
    a21 = a[2] - a[1]
    d1 = -a21 * a31 * a41
    d2 = a21 * a32 * a42
    d3 = -a31 * a32 * a43
    d4 = a41 * a42 * a43
    xa1 = x - a[1]
    xa2 = x - a[2]
    xa3 = x - a[3]
    xa4 = x - a[4]
    b[1] = (xa2 * xa3 * xa4) / d1
    b[2] = (xa1 * xa3 * xa4) / d2
    b[3] = (xa1 * xa2 * xa4) / d3
    b[4] = (xa1 * xa2 * xa3) / d4
    c[1] = (xa3 * xa4 + xa2 * xa4 + xa2 * xa3) / d1
    c[2] = (xa3 * xa4 + xa1 * xa4 + xa1 * xa3) / d2
    c[3] = (xa2 * xa4 + xa1 * xa4 + xa1 * xa2) / d3
    c[4] = (xa2 * xa3 + xa1 * xa3 + xa1 * xa2) / d4
