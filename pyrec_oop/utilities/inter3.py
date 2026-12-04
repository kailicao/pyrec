"""Python version of inter3.f (YREC 7be4133): 3-point Lagrange weights
and derivative weights.

Functions
---------
inter3 : The weights at x for the nodes a[1:4] (plain Python; called a few times a model).

"""

import numpy as np


def inter3(a: np.ndarray, b: np.ndarray, c: np.ndarray, x: float) -> None:
    """Set b to the 3-point Lagrange interpolation weights at x for the
    nodes a[1:4], and c to the weights of the first derivative.

    Translates: inter3.f#INTER3 (7be4133)

    Parameters
    ----------
    a : np.ndarray, shape: `(4,)` at least, dtype: ``float64``
        The three nodes, a[1..3] (index 0 unused).
    b : np.ndarray, shape: `(4,)` at least, dtype: ``float64``
        Set in place: the weights b[1..3].
    c : np.ndarray, shape: `(4,)` at least, dtype: ``float64``
        Set in place: the weights c[1..3] of the first derivative.
    x : float
        The point of interpolation.

    """

    # The node differences and the denominators (Fortran lines 20–25).
    a32 = a[3] - a[2]
    a31 = a[3] - a[1]
    a21 = a[2] - a[1]
    d1 = a21 * a31
    d2 = -a21 * a32
    d3 = a31 * a32

    # The interpolation weights (Fortran lines 26–31).
    xa1 = x - a[1]
    xa2 = x - a[2]
    xa3 = x - a[3]
    b[1] = (xa2 * xa3) / d1
    b[2] = (xa1 * xa3) / d2
    b[3] = (xa1 * xa2) / d3

    # The derivative weights (Fortran lines 32–34).
    c[1] = (xa2 + xa3) / d1
    c[2] = (xa1 + xa3) / d2
    c[3] = (xa1 + xa2) / d3
