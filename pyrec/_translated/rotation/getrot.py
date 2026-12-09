"""Python version of getrot.f (YREC 7be4133): the rotation curve from the
specific angular momentum."""

import numpy as np

from pyrec.support import accel
from pyrec._translated.rotation import intmom as intmom_mod
from pyrec._translated.rotation.shape import rot_params
from pyrec._translated.rotation.solid import _solid_nb, solid_core
from pyrec._translated.rotation.wczimp import _wczimp_nb, wczimp_core

# The names the core calls: plain here, the kernels' in _getrot_nb (one kernel call for the whole scan, instead of
# one call of SOLID per radiative shell).
_solid = solid_core
_wczimp = wczimp_core


def getrot(hd: np.ndarray, hjm: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs2: np.ndarray, lcz: np.ndarray, m: int,
           eta2: np.ndarray, hi: np.ndarray, omega: np.ndarray, qiw: np.ndarray, r0: np.ndarray) -> None:
    """Turn the specific angular momentum j(m) into Omega(m), outward:
    each radiative shell alone with SOLID, each convection zone as a
    whole with WCZIMP when the next radiative shell (or the surface) is
    reached.

    Translates: getrot.f#GETROT (7be4133)

    Arguments: hd, hr, hs, hs2 (the structure), lcz (convective flags),
    m (number of shells).
    Arrays changed in place: hjm (rewritten as I Omega / dm), eta2, hi,
    omega, qiw, r0.

    Returns nothing.

    """

    rp, ip = rot_params()
    (_getrot_nb if accel.USE_NUMBA else getrot_core)(hd, hjm, hr, hs, hs2, lcz, m, eta2, hi, omega, qiw, r0, rp, ip,
                                                     intmom_mod.c)


def getrot_core(hd: np.ndarray, hjm: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs2: np.ndarray, lcz: np.ndarray,
                m: int, eta2: np.ndarray, hi: np.ndarray, omega: np.ndarray, qiw: np.ndarray, r0: np.ndarray,
                rp: np.ndarray, ip: np.ndarray, cdata: np.ndarray) -> None:
    """GETROT's scan, as getrot, with the module values in RP and IP (shape.rot_params) and INTMOM's DATA
    coefficients as arguments, so that the same source compiles as a kernel (`_getrot_nb`).

    Translates: getrot.f#GETROT (7be4133)

    """

    # Scan outward: SOLID for each radiative shell, WCZIMP for each
    # convection zone (Fortran lines 24–59).
    lconvz = False
    jstart = 0
    for i in range(1, m + 1):  # label 20
        if not lconvz:
            if not lcz[i]:
                # A radiative shell.
                jstart = i
                jend = i
                _solid(hd, hjm, hr, hs, hs2, jstart, jend, eta2, hi, omega,
                       qiw, r0, m, rp, ip, cdata)
            else:
                # The start of a convection zone.
                # Suspected bug (see the page): a zone that starts at m is
                # never treated.
                lconvz = True
                jstart = i
        elif not lcz[i]:
            # The convection zone ends below this radiative shell.
            jend = i - 1
            _wczimp(hd, hjm, hr, hs, hs2, jstart, jend, eta2, hi, omega, qiw,
                    r0, m, rp, ip, cdata)
            jstart = i
            jend = i
            _solid(hd, hjm, hr, hs, hs2, jstart, jend, eta2, hi, omega, qiw,
                   r0, m, rp, ip, cdata)
            lconvz = False
        elif i == m:
            # A convection zone reaching the surface.
            jend = m
            _wczimp(hd, hjm, hr, hs, hs2, jstart, jend, eta2, hi, omega, qiw,
                    r0, m, rp, ip, cdata)


_getrot_nb = accel.njit_as(getrot_core, _solid=_solid_nb, _wczimp=_wczimp_nb)
