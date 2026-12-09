"""Python version of intmom.f (YREC 7be4133): the moment of inertia per
unit mass of a rotationally distorted shell."""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod

# DATA: the coefficients of the series (Fortran lines 17–18).
c = np.zeros(5 + 1)
c[1:6] = [0.6, 0.72857142857143, 0.50884115884115, 0.49728653699242,
          0.42852079651326]


def _powidf2(x: float, m: int) -> float:
    """x**m for an integer m >= 0 as libgcc's __powidf2 computes it (repeated squaring), which gfortran -O3 calls
    for A**J here (Fortran lines 27–28), where Python's ** would call pow()."""
    y = x if m % 2 else 1.0
    m >>= 1
    while m:
        x = x * x
        if m % 2:
            y = y * x
        m >>= 1
    return y


def intmom(a: float, eta2x: float, qr0r: float, r0r: float, him: float, qiwm: float) -> tuple[float, float]:
    """Return the moment of inertia per unit mass of a distorted shell,
    (2/3) qr0r r0r (1 + 0.15 sum_j c_j (j eta2 + 5) a**j), and the sum's
    a d/da counterpart, qiwm.

    Translates: intmom.f#INTMOM (7be4133)

    Arguments: a (the distortion amplitude), eta2x (eta_2), qr0r, r0r
    (from MOMI: 1 and r0**5/r**3); him, qiwm are only set.

    Returns (him, qiwm).

    """

    return intmom_core(a, eta2x, qr0r, r0r, constants_mod.cc23, c)


def intmom_core(a: float, eta2x: float, qr0r: float, r0r: float, cc23: float, cdata: np.ndarray) -> tuple[float, float]:
    """INTMOM's series, as intmom, with CC23 and the DATA coefficients as arguments, so that the same source
    compiles as a kernel (`_intmom_nb`, called from MOMI's kernel).

    Translates: intmom.f#INTMOM (7be4133)

    """

    # The series and its a d/da counterpart (Fortran lines 23–31).
    h1 = cc23 * qr0r * r0r
    sum1 = 0.0
    sum2 = 0.0
    for j in range(1, 5 + 1):  # label 10
        aj = _powidf2(a, j)
        sum1 = sum1 + cdata[j] * (j * eta2x + 5.0) * aj
        sum2 = sum2 + j * cdata[j] * (j * eta2x + 5.0) * aj
    him = h1 * (1.0 + 1.5e-1 * sum1)
    # a dI/da, not dI/dOmega (see the page; SOLID's suspected bug).
    qiwm = h1 * (1.5e-1 * sum2)
    return him, qiwm


_powidf2_nb = accel.njit(_powidf2)
_intmom_nb = accel.njit_as(intmom_core, _powidf2=_powidf2_nb)
