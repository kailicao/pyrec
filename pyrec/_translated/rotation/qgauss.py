"""Python version of qgauss.f (YREC 7be4133): ten-point Gauss-Legendre
quadrature over the polar angle on one equipotential shell."""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.rotation.func import _func_nb, func_core

# The name the core calls: plain here, the kernel's in _qgauss_nb.
_func = func_core

# DATA: the five positive nodes and their weights of the 10-point rule
# (Fortran lines 19–23).
x = np.array([0.0, .14887433898163, .43339539412925, .67940956829902,
              .86506336668899, .97390652851717])
w = np.array([0.0, .29552422471475, .26926671931, .21908636251598,
              .14945134915058, .06667134430869])


def qgauss(g0g: float, ginvg: float, sphig: float, b: float, r0: np.ndarray, hs: np.ndarray, aint: float, q: float,
           w2: float, a: float, i: int) -> tuple[float, float, float]:
    """Integrate g dS, dS/g and dS over theta in [0, b] on shell i, with
    FUNC giving the effective gravity g and the surface element S.

    Translates: qgauss.f#QGAUSS (7be4133)

    Arguments: g0g, ginvg, sphig (set); b, the upper limit; r0, hs, aint,
    q, w2, a, i, passed through to FUNC. Returns (g0g, ginvg, sphig).

    """

    c = constants_mod
    return qgauss_core(b, r0, hs, aint, q, w2, a, i, x, w, c.c4pi, c.cc13, c.cln, c.cgl)


def qgauss_core(b: float, r0: np.ndarray, hs: np.ndarray, aint: float, q: float, w2: float, a: float, i: int,
                xn: np.ndarray, wn: np.ndarray, c4pi: float, cc13: float, cln: float,
                cgl: float) -> tuple[float, float, float]:
    """QGAUSS, as qgauss, with the DATA nodes and weights (xn, wn) and FUNC's constants as arguments, so that the
    same source compiles as a kernel (`_qgauss_nb`, called from FPFT's kernel). Returns (g0g, ginvg, sphig).

    Translates: qgauss.f#QGAUSS (7be4133)

    """

    # The midpoint and half-width of the interval (Fortran lines 26–30).
    xm = 0.5 * b
    xr = xm
    g0g = 0.0
    ginvg = 0.0
    sphig = 0.0
    g = s = g2 = s2 = 0.0

    # The ten points, in symmetric pairs (Fortran lines 31–41).
    for j in range(1, 6):
        dx = xr * xn[j]
        g, s = _func(xm + dx, r0, hs, aint, q, w2, a, i, c4pi, cc13, cln, cgl)
        g2, s2 = _func(xm - dx, r0, hs, aint, q, w2, a, i, c4pi, cc13, cln, cgl)
        g0g = g0g + wn[j] * (g * s + g2 * s2)
        ginvg = ginvg + wn[j] * (s / g + s2 / g2)
        sphig = sphig + wn[j] * (s + s2)
    g0g = g0g * xr
    ginvg = ginvg * xr
    sphig = sphig * xr
    return g0g, ginvg, sphig


_qgauss_nb = accel.njit_as(qgauss_core, _func=_func_nb)
