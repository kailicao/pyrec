"""Python version of solid.f (YREC 7be4133): solid-body rotation of a range
of shells at fixed total angular momentum."""

import numpy as np

from pyrec.support import accel
from pyrec._translated.rotation import intmom as intmom_mod
from pyrec._translated.rotation.momi import _momi_nb, momi_core
from pyrec._translated.rotation.shape import (IP_LDISK, RP_PDISK, RP_SAGE, RP_TDISK, RP_TOLERI, _shape_nb, rot_params,
                                              shape_core)

# The names the core calls: plain here, the kernels' in _solid_nb.
_shape = shape_core
_momi = momi_core


def solid(hd: np.ndarray, hjm: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs2: np.ndarray, jstart: int, jend: int,
          eta2: np.ndarray, hi: np.ndarray, omega: np.ndarray, qiw: np.ndarray, r0: np.ndarray, m: int) -> None:
    """Make shells jstart..jend rotate as a solid body with their total
    angular momentum J kept: Newton iteration on Omega I(Omega) = J, or,
    under disk locking (the surface zone, LDISK and SAGE <= TDISK), the
    fixed rate PDISK. Then reset each shell's specific angular momentum.

    Translates: solid.f#SOLID (7be4133)

    Arguments: hd, hr, hs (log rho, log r, log m); hjm (specific angular
    momenta, reset in place); hs2 (shell masses); jstart, jend; eta2, hi,
    omega, qiw, r0, set in place (through SHAPE and MOMI); m (the number of
    shells). None is returned.

    """

    rp, ip = rot_params()
    (_solid_nb if accel.USE_NUMBA else solid_core)(hd, hjm, hr, hs, hs2, jstart, jend, eta2, hi, omega, qiw, r0, m,
                                                   rp, ip, intmom_mod.c)


def solid_core(hd: np.ndarray, hjm: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs2: np.ndarray, jstart: int,
               jend: int, eta2: np.ndarray, hi: np.ndarray, omega: np.ndarray, qiw: np.ndarray, r0: np.ndarray, m: int,
               rp: np.ndarray, ip: np.ndarray, cdata: np.ndarray) -> None:
    """SOLID's iteration, as solid, with the module values in RP and IP (shape.rot_params) and INTMOM's DATA
    coefficients as arguments, so that the same source compiles as a kernel (`_solid_nb`, also called from the
    kernels of WCZIMP and GETROT).

    Translates: solid.f#SOLID (7be4133)

    """

    # The zone's total angular momentum and the mean of the previous rates
    # (Fortran lines 49–57).
    czj = 0.0
    wsum = 0.0
    icount = 0
    for j in range(jstart, jend + 1):
        czj = czj + hs2[j] * hjm[j]
        wsum = wsum + omega[j]

    # Disk locking in the surface convection zone, and the first guess
    # (Fortran lines 58–67).
    lock = False
    if (jend == m and jstart != jend and ip[IP_LDISK] != 0
            and rp[RP_SAGE] <= rp[RP_TDISK]):
        lock = True
    if not lock:
        wguess = wsum / float(jend - jstart + 1)
    else:
        # Question (see the page): PDISK is a rate.
        wguess = rp[RP_PDISK]

    # Newton's iteration on Omega I(Omega) = J (Fortran lines 68–96).
    while True:
        for j in range(jstart, jend + 1):  # label 20
            omega[j] = wguess
        _shape(hd, hr, hs, jstart, jend, omega, eta2, r0, rp, ip)
        _momi(eta2, hr, hs, hs2, jstart, jend, omega, r0, hi, qiw, rp, cdata)
        czi = 0.0
        czqiw = 0.0
        for j in range(jstart, jend + 1):
            czi = czi + hi[j]
            czqiw = czqiw + qiw[j]
        czjnew = wguess * czi
        delj = czj - czjnew
        if lock:
            break
        # Suspected bug (see the page): divides by CZJ, zero for a zone
        # without rotation.
        # Question (see the page): no warning after 20 steps.
        if abs(delj / czj) > rp[RP_TOLERI] and icount < 20:
            icount = icount + 1
            # Suspected bug (see the page): QIW is A dI/dA, so Newton's
            # denominator would be czi + 2 czqiw.
            delw = delj / (czi + wguess * czqiw)
            wguess = wguess + delw
            continue
        break

    # Each shell's specific angular momentum at the final rate (Fortran
    # lines 96–99).
    for j in range(jstart, jend + 1):  # label 45
        hjm[j] = hi[j] * omega[j] / hs2[j]


_solid_nb = accel.njit_as(solid_core, _shape=_shape_nb, _momi=_momi_nb)
