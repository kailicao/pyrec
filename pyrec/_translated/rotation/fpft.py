"""Python version of fpft.f (YREC 7be4133): the rotational form factors
f_P, f_T and the mean effective gravity on each equipotential."""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.utilities import polint as polint_mod
from pyrec._translated.rotation import qgauss as qgauss_mod
from pyrec._translated.rotation import quadd_mod
from pyrec._translated.rotation import trapzd as trapzd_mod
from pyrec._translated.utilities.polint import _polint_nb, polint_core
from pyrec._translated.rotation.qgauss import _qgauss_nb, qgauss_core
from pyrec._translated.rotation.shape import (RP_C4PI, RP_C4PIL, RP_CC13, RP_CGL, RP_CLN, _shape_nb, rot_params,
                                              shape_core)
from pyrec._translated.rotation.trapzd import _trapzd_nb, trapzd_core

# The names the core calls: plain here, the kernels' in _fpft_nb.
_shape = shape_core
_trapzd = trapzd_core
_polint = polint_core
_qgauss = qgauss_core


def fpft(hd: np.ndarray, hr: np.ndarray, hs: np.ndarray, m: int, omega: np.ndarray, eta2: np.ndarray, fp: np.ndarray,
         ft: np.ndarray, hg: np.ndarray, r0: np.ndarray) -> None:
    """For every shell of a rotating model, outward: the distortion
    amplitude, the distortion integral (trapezoid rule with one Romberg
    step), the angular averages by Gauss-Legendre quadrature, and from
    them the form factors f_P, f_T and <g>; also the spherical,
    rotational and distortion potentials in quadd_mod.

    Translates: fpft.f#FPFT (7be4133)

    Arguments: hd, hr, hs (log rho, log r, log m, cgs), m (number of
    shells), omega (angular velocity per shell).
    Arrays changed in place: eta2, r0 (from SHAPE), fp, ft, hg, and
    quadd_mod.phisp, phirot, phidis.

    Returns nothing.

    """

    # Work arrays (Fortran lines 31–33).
    h = np.zeros(20 + 1)
    xa = np.zeros(20 + 1)
    ya = np.zeros(20 + 1)
    aint0 = np.zeros(10 + 1)
    rp, ip = rot_params()
    q = quadd_mod
    it, ibad, jbad = (_fpft_nb if accel.USE_NUMBA else fpft_core)(
        hd, hr, hs, m, omega, eta2, fp, ft, hg, r0, q.phisp, q.phirot, q.phidis, h, xa, ya, aint0,
        polint_mod.c, polint_mod.d, qgauss_mod.x, qgauss_mod.w, trapzd_mod.it, rp, ip)
    trapzd_mod.it = it
    if ibad:
        polint_mod.stop(xa, ibad, jbad, 0.0, 2)


def fpft_core(hd: np.ndarray, hr: np.ndarray, hs: np.ndarray, m: int, omega: np.ndarray, eta2: np.ndarray,
              fp: np.ndarray, ft: np.ndarray, hg: np.ndarray, r0: np.ndarray, phisp: np.ndarray, phirot: np.ndarray,
              phidis: np.ndarray, h: np.ndarray, xa: np.ndarray, ya: np.ndarray, aint0: np.ndarray,
              cpol: np.ndarray, dpol: np.ndarray, xn: np.ndarray, wn: np.ndarray, it: int, rp: np.ndarray,
              ip: np.ndarray) -> tuple[int, int, int]:
    """FPFT's loop, as fpft, with every module value an argument (quadd_mod's potentials; the work arrays; POLINT's
    and QGAUSS's SAVE'd and DATA arrays; TRAPZD's SAVE'd IT, returned; RP and IP from shape.rot_params), so that
    the same source compiles as a kernel (`_fpft_nb`). Returns (it, 0, 0), or (it, i, j) when POLINT finds
    xa[i] and xa[i + j] coincide (the caller stops the run).

    Translates: fpft.f#FPFT (7be4133)

    """

    cln = rp[RP_CLN]
    cgl = rp[RP_CGL]
    cc13 = rp[RP_CC13]
    c4pi = rp[RP_C4PI]
    c4pil = rp[RP_C4PIL]

    # (The work arrays of Fortran lines 31–33 come from the caller.)
    # The run of r0 and eta2 for the model, and the constants (Fortran lines 37–44).
    _shape(hd, hr, hs, 1, m, omega, eta2, r0, rp, ip)
    b = 0.125 * c4pi
    cg = math.exp(cln * cgl)
    eps = 1.0e-6
    jmax = 2
    k = 2
    km = k - 1

    # The values at the previous shell (at the centre for the first) (Fortran lines 45–55).
    mp = 0.0
    eta22p = 2.0
    w2p = (omega[1] * omega[1])
    rhop = math.exp(cln * hd[1])
    r0p = 0.0
    aintp = 0.0
    aintt = 0.0  # noqa: F841  (unused in the Fortran too)
    qp = 0.0
    q = 0.0
    aint1 = 0.0

    for i in range(1, m + 1):  # label 100

        # The shell's distortion amplitude and the values at it (Fortran lines 58–65).
        rho = math.exp(cln * hd[i])
        gm = cg * math.exp(cln * hs[i])
        fact = 5.0 * cc13 * (omega[i] * omega[i]) / (gm * (2.0 + eta2[i]))
        r03 = (r0[i] * r0[i] * r0[i])
        a = fact * r03
        sm = math.exp(cln * hs[i])
        eta22 = eta2[i] + 2.0
        w2 = (omega[i] * omega[i])

        # The distortion integral over this step: trapezoid rule, refined
        # and extrapolated to zero step (Romberg) (Fortran lines 66–85).
        h[1] = 1.0
        for j in range(1, jmax + 1):  # label 40
            aint0[j], q, it = _trapzd(r0p, r0[i], aint0[j], j, rho, rhop, sm, mp,
                                      w2, w2p, eta22, eta22p, q, qp, it)
            if j >= k:
                n1 = j - km
                for j1 in range(1, k + 1):  # label 35
                    xa[j1] = h[n1]
                    ya[j1] = aint0[n1]
                    n1 = n1 + 1
                aint1, dint, ibad, jbad = _polint(xa, ya, k, 0.0, 0.0, cpol, dpol)
                if ibad:
                    return it, ibad, jbad
                # Question (see the page): with jmax = 2 the result is
                # used whether or not the tolerance is met.
                if abs(dint) < eps * abs(aint1):
                    break  # GOTO 50
            aint0[j + 1] = aint0[j]
            h[j + 1] = 0.25 * h[j]
        aint = aintp + aint1  # label 50

        # <g> and <g^-1> by Gaussian quadrature, and the form factors (Fortran lines 86–92).
        g0, ginv0, sphi = _qgauss(b, r0, hs, aint, q, w2, a, i, xn, wn, c4pi, cc13, cln, cgl)
        hg[i] = g0 / sphi
        ginv = math.log10(ginv0)
        f0 = c4pil + 4.0 * hr[i] - ginv
        fp[i] = math.exp(cln * (f0 - cgl - hs[i]))
        ft[i] = math.exp(cln * (f0 + c4pil)) / g0

        # Output data: the potentials (Fortran lines 93–98).
        rphi = math.exp(cln * hr[i])
        rphi3 = (rphi * rphi * rphi)
        phisp[i] = gm / rphi
        phirot[i] = w2 * (rphi * rphi)
        phidis[i] = c4pi * cc13 * aint / rphi3

        # The values for the next shell (Fortran lines 99–105).
        aintp = aint
        qp = q
        mp = sm
        eta22p = eta22
        w2p = w2
        rhop = rho
        r0p = r0[i]
    return it, 0, 0


_fpft_nb = accel.njit_as(fpft_core, _shape=_shape_nb, _trapzd=_trapzd_nb, _polint=_polint_nb, _qgauss=_qgauss_nb)
