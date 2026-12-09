"""Python version of momi.f (YREC 7be4133): the moment of inertia of each
shell of a rotating, distorted model, and its derivative in A (called
dI/dOmega in the comments)."""

import math
import numpy as np

from pyrec.support import accel
from pyrec._translated.rotation import intmom as intmom_mod
from pyrec.support import libmvec
from pyrec._translated.rotation.intmom import _intmom_nb, intmom_core
from pyrec._translated.rotation.shape import RP_CC13, RP_CC23, RP_CGL, RP_CLN, RP_WALPCZ, rot_params

# The names the core calls: plain here, the kernels' in _momi_nb.
_intmom = intmom_core
_vexp = libmvec.exp
_vector_loop = libmvec.vector_loop


def momi(eta2: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs2: np.ndarray, jstart: int, jend: int, omega: np.ndarray,
         r0: np.ndarray, hi: np.ndarray, qiw: np.ndarray) -> None:
    """Compute the moment of inertia hi and A dI/dA qiw of the shells
    jstart..jend (Law's thesis, Yale 1980, p. 61), from the shapes found by
    SHAPE; thin spherical shells when WALPCZ is not 0.

    Translates: momi.f#MOMI (7be4133)

    Arguments: the shape parameters eta2 and r0; log r (hr), log m (hs),
    the shell masses hs2 and the angular velocities omega; the range
    jstart..jend. Arrays have index 0 unused.

    Sets in place: hi, qiw. Returns nothing.

    """

    rp, _ = rot_params()
    (_momi_nb if accel.USE_NUMBA else momi_core)(eta2, hr, hs, hs2, jstart, jend, omega, r0, hi, qiw, rp,
                                                 intmom_mod.c)


def momi_core(eta2: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs2: np.ndarray, jstart: int, jend: int,
              omega: np.ndarray, r0: np.ndarray, hi: np.ndarray, qiw: np.ndarray, rp: np.ndarray,
              cdata: np.ndarray) -> None:
    """MOMI's loops, as momi, with the module values in RP (shape.rot_params) and INTMOM's DATA coefficients as
    arguments, so that the same source compiles as a kernel (`_momi_nb`, also called from SOLID's kernel).

    Translates: momi.f#MOMI (7be4133)

    """

    cln = rp[RP_CLN]
    cc13 = rp[RP_CC13]
    cc23 = rp[RP_CC23]

    # The previous shell's ln r0 and ln r, and the constant of A
    # (Fortran lines 54–61). r0p and rphip are unused (in the Fortran too).
    if jstart == 1:
        r0p = 0.0  # noqa: F841  (unused in the Fortran too)
        rphip = 0.0  # noqa: F841  (unused in the Fortran too)
    else:
        r0p = math.log(r0[jstart - 1])  # noqa: F841  (unused in the Fortran too)
        rphip = cln * hr[jstart - 1]  # noqa: F841  (unused in the Fortran too)
    con = cc13 * 5.0 / math.exp(cln * rp[RP_CGL])

    # Thin spherical shells when WALPCZ is not 0 (Fortran lines 62–72).
    # Question (see the page): WALPCZ as a switch for every shell.
    if rp[RP_WALPCZ] != 0.0:
        # gfortran -O3 vectorizes the loop: its EXP goes through libmvec
        # (libmvec.py; Fortran lines 63–64).
        for i in range(jstart, jend + 1):
            if _vector_loop(jstart, jend, i):
                e = _vexp(cln * 2.0 * hr[i])
            else:
                e = math.exp(cln * 2.0 * hr[i])
            hi[i] = cc23 * hs2[i] * e
            qiw[i] = 0.0
        if jstart == 1:
            rad = 0.5 * (hr[1] + hr[2])
            hi[1] = 0.4 * hs2[1] * math.exp(cln * 2.0 * rad)
        return

    # Distorted shells, through INTMOM (Fortran lines 73–89).
    for i in range(jstart, jend + 1):                    # loop 20
        # QR0R = d ln r0 / d ln r.
        qr0r = 1.0
        h0 = cc23 * hs2[i] * math.exp(cln * 2.0 * hr[i])  # noqa: F841  (unused in the Fortran too)
        r03 = (r0[i] * r0[i] * r0[i])
        rphi3 = math.exp(cln * 3.0 * hr[i])
        r0r = (r03 / rphi3) * (r0[i] * r0[i])
        a = con * (omega[i] * omega[i]) * r03 / (math.exp(cln * hs[i])
                                       * (2.0 + eta2[i]))
        eta2x = eta2[i]
        # The integral at the zone centre.
        him, qiwm = _intmom(a, eta2x, qr0r, r0r, cc23, cdata)
        hi[i] = him * hs2[i]
        qiw[i] = qiwm * hs2[i]
        r0p = math.log(r0[i])  # noqa: F841  (unused in the Fortran too)
        rphip = cln * hr[i]  # noqa: F841  (unused in the Fortran too)


_momi_nb = accel.njit_as(momi_core, _intmom=_intmom_nb, _vexp=libmvec.exp_nb, _vector_loop=libmvec.vector_loop_nb)
