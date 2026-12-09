"""Python version of mixgrid.f (YREC 7be4133): the equally spaced grid in
chi for mixing one unstable region, with its zone masses and coefficients,
for MIXCOM."""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.rotation import egrid_mod
from pyrec.support import libmvec
from pyrec._translated.rotation import mdphy_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.utilities import splin_mod
from pyrec._translated.rotation.getgrid import getgrid
from pyrec._translated.utilities.osplin import osplin

# The Fortran's locals (SAVE).
i0 = 0
i1 = 0


def mixgrid(cod2: np.ndarray, hd: np.ndarray, hl: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray,
            hs1: np.ndarray, hs2: np.ndarray, hstot: float, ibeg: int, iend: int, lcz: np.ndarray, m: int,
            ecod2: np.ndarray, em: np.ndarray, ldum2: bool) -> bool:
    """Set up the equal grid in chi over the region ibeg..iend (GETGRID),
    the mass em of each grid zone (the end zones with any adjoining
    convection zone), and the coefficient ecod2: cod2 interpolated to the
    zone edges times rho r^2 dchi/dr. Does nothing but set ldum2 = True
    when the region spans a single unstable interface.

    Translates: mixgrid.f#MIXGRID (7be4133)

    Arguments: the mixing coefficients cod2 at the model interfaces; the
    model hd, hl, hp, hr, hs (logs), hs1 (mass, g), hs2 (shell masses),
    hstot (log total mass); the region ibeg..iend; the flags lcz; m shells.
    ldum2 is passed in with any value. Arrays have index 0 unused.

    Sets in place: ecod2 and em on the egrid_mod.ntot grid points.

    Returns ldum2.

    """

    global i0, i1
    c = constants_mod
    chi = egrid_mod.chi
    echi = egrid_mod.echi
    es1 = egrid_mod.es1
    xval = splin_mod.xval
    yval = splin_mod.yval
    xtab = splin_mod.xtab
    ytab = splin_mod.ytab

    # The special case of a single unstable interface (Fortran lines
    # 56–62).
    if iend - ibeg <= 1:
        ldum2 = True
        return ldum2                                     # GOTO 9999
    ldum2 = False

    # The grid of equally spaced points (chi, echi, es1, dchi, ntot)
    # (Fortran lines 63–64).
    getgrid(hl, hp, hs, ibeg, iend, m)
    ntot = egrid_mod.ntot
    dchi = egrid_mod.dchi

    # Zone masses, intermediate points (Fortran lines 65–72).
    for i in range(2, ntot):
        em[i] = 0.5 * (es1[i + 1] - es1[i - 1])
    i = max(ntot, 2)   # the Fortran's I after DO I = 2, NTOT-1

    # The centre: halfway to the next grid point, plus any convection zone
    # below (Fortran lines 73–98).
    emtop = 0.5 * (es1[2] + es1[1])
    if ibeg > 1:
        embot = 0.5 * (hs1[ibeg] + hs1[ibeg - 1])
    else:
        embot = 0.0
    em[1] = emtop - embot
    if ibeg > 1:
        for ii in range(ibeg - 1, 0, -1):
            if not lcz[ii]:
                # I, not II; i0 is unused?
                i0 = i + 1
                break                                    # GOTO 10
            em[1] = em[1] + hs2[ii]
        else:
            i0 = 1
    else:
        i0 = 1

    # The surface (Fortran lines 99–119).
    embot = 0.5 * (es1[ntot] + es1[ntot - 1])
    if iend < m:
        emtop = 0.5 * (hs1[iend] + hs1[iend + 1])
    else:
        emtop = math.exp(c.cln * hstot)
    em[ntot] = emtop - embot
    if iend < m:
        for ii in range(iend + 1, m + 1):
            if not lcz[ii]:
                # I, not II; i1 is unused?
                i1 = i - 1
                break                                    # GOTO 20
            em[ntot] = em[ntot] + hs2[ii]
        else:
            i1 = m
    else:
        i1 = m

    # The coefficient at the zone edges, constant beyond the end interfaces
    # (Fortran lines 120–143).
    ntab = iend - ibeg + 1
    xtab[1] = chi[1]
    for i in range(2, ntab + 1):
        xtab[i] = 0.5 * (chi[i] + chi[i - 1])
    ntabb = ntab + 1
    xtab[ntabb] = chi[ntab]
    ytab[1] = cod2[ibeg + 1]
    ytab[2:ntab + 1] = cod2[ibeg + 1:ibeg + ntab]
    ytab[ntabb] = cod2[iend]
    xval[1] = chi[1]
    xval[2:ntot + 1] = echi[2:ntot + 1] - 0.5 * dchi
    osplin(xval, ecod2, xtab, ytab, ntabb, ntot)

    # log10 of rho r^2 dchi/dr, with FAC = 4 pi rho r^2 (Fortran lines
    # 144–160).
    hpttol = nmlpar_mod.hpttol
    dm = hpttol[2]
    dl = hpttol[9] * hl[m] * c.clsun
    dp = hpttol[11]
    factors = _factors_nb if accel.USE_NUMBA else _factors
    factors(ibeg, ntab, chi, hd, hr, hs, hs1, hp, mdphy_mod.epsm, xtab, ytab, c.c4pi, c.cln, c.cgl, dm, dl, dp)
    osplin(xval, yval, xtab, ytab, ntab, ntot)

    # The multiplicative factors (Fortran lines 161–164); gfortran -O3
    # vectorizes the loop: its EXP goes through libmvec (libmvec.py).
    (_scale_nb if accel.USE_NUMBA else _scale)(ntot, ecod2, yval, c.cln)

    return ldum2


def _factors(ibeg: int, ntab: int, chi: np.ndarray, hd: np.ndarray, hr: np.ndarray, hs: np.ndarray,
             hs1: np.ndarray, hp: np.ndarray, epsm: np.ndarray, xtab: np.ndarray, ytab: np.ndarray, c4pi: float,
             cln: float, cgl: float, dm: float, dl: float, dp: float) -> None:
    """log10 of rho r^2 dchi/dr at the region's model points, into `ytab`, with chi into `xtab` (Fortran lines
    144–159); compiled as `_factors_nb`."""
    for i in range(1, ntab + 1):
        ii = ibeg + i - 1
        xtab[i] = chi[i]
        fac = c4pi * math.exp(cln * (hd[ii] + 2.0 * hr[ii]))
        # Question (see the page): the comment omits P in the last term.
        qchir = (fac / (cln * dm * hs1[ii]) + fac * epsm[ii] / dl
                 + math.exp(cln * (cgl + hd[ii] + hs[ii] - hp[ii]
                                   - 2.0 * hr[ii])) / (cln * dp))
        ytab[i] = hd[ii] + math.log10(qchir) + 2.0 * hr[ii]


# The kernel (accel.py): the same statements, compiled.
_factors_nb = accel.njit(_factors)


def _scale(ntot: int, ecod2: np.ndarray, yval: np.ndarray, cln: float) -> None:
    """The coefficients times the multiplicative factors (Fortran lines 161–164), with libmvec's EXP where the
    Fortran's loop is vectorized; compiled as `_scale_nb`."""
    for i in range(1, ntot + 1):
        if _vector_loop(1, ntot, i):
            ecod2[i] = ecod2[i] * _vexp(cln * yval[i])
        else:
            ecod2[i] = ecod2[i] * math.exp(cln * yval[i])


# The kernel's libmvec names (the ctypes function, or the scalar one without libmvec), rebound to the kernels' below.
_vexp = libmvec.exp
_vector_loop = libmvec.vector_loop
_scale_nb = accel.njit_as(_scale, _vexp=libmvec.exp_nb, _vector_loop=libmvec.vector_loop_nb)
