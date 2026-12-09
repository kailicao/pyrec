"""Python version of wczimp.f (YREC 7be4133): the rotation of a convection
zone at fixed angular momentum, with options to impose a rotation profile
on the interior below the surface convection zone."""

import math
import numpy as np

from pyrec.support import accel
from pyrec._translated.rotation import intmom as intmom_mod
from pyrec.support import libmvec
from pyrec._translated.rotation.shape import IP_IMPJMOD, IP_LSOLID, RP_CLN, RP_WALPCZ, rot_params
from pyrec._translated.rotation.solid import _solid_nb, solid_core

# The names the core calls: plain here, the kernels' in _wczimp_nb.
_solid = solid_core
_vexp = libmvec.exp
_vector_loop = libmvec.vector_loop


def wczimp(hd: np.ndarray, hjm: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs2: np.ndarray, istart: int, iend: int,
           eta2: np.ndarray, hi: np.ndarray, omega: np.ndarray, qiw: np.ndarray, r0: np.ndarray, m: int) -> None:
    """Set the rotation of the convection zone istart..iend at fixed total
    angular momentum: solid body, constant specific angular momentum, or
    Omega = W0 * r**WALPCZ; IMPJMOD = 2 or 3 also makes the interior below
    the surface zone a solid body, decoupled from or coupled to the zone.

    Translates: wczimp.f#WCZIMP (7be4133)

    Arguments: the model's arrays hd, hjm (specific angular momentum), hr
    (log radius), hs, hs2 (shell masses), eta2, hi (moments of inertia),
    omega, qiw, r0; the zone's first and last shells istart, iend; the
    number of shells m. hjm, omega, hi, qiw, eta2 and r0 are updated in
    place (through solid). Nothing is returned.

    """

    rp, ip = rot_params()
    (_wczimp_nb if accel.USE_NUMBA else wczimp_core)(hd, hjm, hr, hs, hs2, istart, iend, eta2, hi, omega, qiw, r0,
                                                     m, rp, ip, intmom_mod.c)


def wczimp_core(hd: np.ndarray, hjm: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs2: np.ndarray, istart: int,
                iend: int, eta2: np.ndarray, hi: np.ndarray, omega: np.ndarray, qiw: np.ndarray, r0: np.ndarray,
                m: int, rp: np.ndarray, ip: np.ndarray, cdata: np.ndarray) -> None:
    """WCZIMP's branches, as wczimp, with the module values in RP and IP (shape.rot_params) and INTMOM's DATA
    coefficients as arguments, so that the same source compiles as a kernel (`_wczimp_nb`, also called from
    GETROT's kernel).

    Translates: wczimp.f#WCZIMP (7be4133)

    """

    cln = rp[RP_CLN]
    walpcz = rp[RP_WALPCZ]
    impjmod = ip[IP_IMPJMOD]

    # GE, not GT: WALPCZ = 0 is solid-body rotation (JVS 2026/02/13)
    # (Fortran lines 47–51).
    # Question (see the page): IMPJMOD = 2 and 3 are reached only when
    # WALPCZ < 0, since this test comes first.
    if walpcz >= 0.0 or ip[IP_LSOLID] != 0 or impjmod == 1 or iend < m:
        # Solid-body rotation in convective regions.
        _solid(hd, hjm, hr, hs, hs2, istart, iend, eta2, hi, omega, qiw,
               r0, m, rp, ip, cdata)

    elif impjmod == 2:
        # The interior below the surface zone rotates as a solid body,
        # detached from the convection zone (Fortran lines 52–76).
        # Question (see the page): the interior's moments of inertia are
        # those on entry.
        cjtot = hjm[istart] * hs2[istart]
        cmtot = math.exp(cln * walpcz * hr[istart]) * hi[istart]
        # gfortran -O3 vectorizes DO 30 (the sums kept in order): its EXP
        # goes through libmvec (libmvec.py; Fortran line 60).
        for j in range(istart + 1, iend + 1):  # label 30
            cjtot = cjtot + hjm[j] * hs2[j]
            if _vector_loop(istart + 1, iend, j):
                e = _vexp(cln * walpcz * hr[j])
            else:
                e = math.exp(cln * walpcz * hr[j])
            cmtot = cmtot + e * hi[j]
        w0 = cjtot / cmtot
        for j in range(istart, iend + 1):  # label 31
            omega[j] = w0 * math.exp(cln * walpcz * hr[j])
            hjm[j] = omega[j] * hi[j] / hs2[j]
            _solid(hd, hjm, hr, hs, hs2, j, j, eta2, hi, omega, qiw, r0, m, rp, ip, cdata)
        if istart > 1:
            _solid(hd, hjm, hr, hs, hs2, 1, istart - 1, eta2, hi, omega,
                   qiw, r0, m, rp, ip, cdata)

    elif impjmod == 3:
        # The interior rotates as a solid body at the rate of the zone's
        # base, sharing one angular-momentum budget with the zone (Fortran
        # lines 77–111).
        rbase = math.exp(cln * walpcz * hr[istart])
        cjtot = hjm[1] * hs2[1]
        cmtot = rbase * hi[1]
        if istart > 1:
            for j in range(2, istart + 1):  # label 32
                cjtot = cjtot + hjm[j] * hs2[j]
                cmtot = cmtot + rbase * hi[j]
        # gfortran -O3 vectorizes DO 33 (the sums kept in order): its EXP
        # goes through libmvec (libmvec.py; Fortran line 91).
        for j in range(istart + 1, iend + 1):  # label 33
            cjtot = cjtot + hjm[j] * hs2[j]
            if _vector_loop(istart + 1, iend, j):
                e = _vexp(cln * walpcz * hr[j])
            else:
                e = math.exp(cln * walpcz * hr[j])
            cmtot = cmtot + e * hi[j]
        w0 = cjtot / cmtot
        for j in range(istart, iend + 1):  # label 34
            omega[j] = w0 * math.exp(cln * walpcz * hr[j])
            hjm[j] = omega[j] * hi[j] / hs2[j]
            _solid(hd, hjm, hr, hs, hs2, j, j, eta2, hi, omega, qiw, r0, m, rp, ip, cdata)
        if istart > 1:
            for j in range(1, istart):  # label 35
                omega[j] = omega[istart]
                hjm[j] = omega[j] * hi[j] / hs2[j]
            # Question (see the page): SOLID may change the interior's
            # Omega again.
            _solid(hd, hjm, hr, hs, hs2, 1, istart - 1, eta2, hi, omega,
                   qiw, r0, m, rp, ip, cdata)

    elif walpcz <= -2.0 and impjmod == 0:
        # Constant specific angular momentum in the convection zone
        # (Fortran lines 115–133).
        cjtot = hjm[istart] * hs2[istart]
        cmtot = hs2[istart]
        for j in range(istart + 1, iend + 1):  # label 36
            cjtot = cjtot + hjm[j] * hs2[j]
            cmtot = cmtot + hs2[j]
        cjnew = cjtot / cmtot
        for j in range(istart, iend + 1):  # label 40
            hjm[j] = cjnew
            omega[j] = cjnew * hs2[j] / hi[j]
            _solid(hd, hjm, hr, hs, hs2, j, j, eta2, hi, omega, qiw, r0, m, rp, ip, cdata)

    else:
        # General law Omega = W0 * r**WALPCZ in the convection zone, W0 set
        # by conserving the zone's total angular momentum (Fortran lines
        # 134–156).
        cjtot = hjm[istart] * hs2[istart]
        cmtot = math.exp(cln * walpcz * hr[istart]) * hi[istart]
        # gfortran -O3 vectorizes DO 50 (the sums kept in order): its EXP
        # goes through libmvec (libmvec.py; Fortran line 145).
        for j in range(istart + 1, iend + 1):  # label 50
            cjtot = cjtot + hjm[j] * hs2[j]
            if _vector_loop(istart + 1, iend, j):
                e = _vexp(cln * walpcz * hr[j])
            else:
                e = math.exp(cln * walpcz * hr[j])
            cmtot = cmtot + e * hi[j]
        w0 = cjtot / cmtot
        for j in range(istart, iend + 1):  # label 60
            omega[j] = w0 * math.exp(cln * walpcz * hr[j])
            hjm[j] = omega[j] * hi[j] / hs2[j]
            _solid(hd, hjm, hr, hs, hs2, j, j, eta2, hi, omega, qiw, r0, m, rp, ip, cdata)


_wczimp_nb = accel.njit_as(wczimp_core, _solid=_solid_nb, _vexp=libmvec.exp_nb, _vector_loop=libmvec.vector_loop_nb)
