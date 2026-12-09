"""Python version of getgrid.f (YREC 7be4133): the equally spaced grid
for the rotational mixing and angular momentum diffusion.

Functions
---------
getgrid : The routine: getgrid_core on egrid_mod's arrays, compiled with Numba (accel.USE_NUMBA), plain otherwise.
getgrid_core : Its loops, every array an argument, so that the same source compiles as `_getgrid_nb`, with OSPLIN
    through its kernel.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.rotation import egrid_mod
from pyrec.support import libmvec
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.utilities import osplin as osplin_mod
from pyrec._translated.utilities.osplin import _osplin_nb, osplin_mw

# SAVE: the work array of log m on the region's model points.
ytab = np.zeros(dimensions_mod.json + 1)


def getgrid(hl: np.ndarray, hp: np.ndarray, hs: np.ndarray, ibeg: int, iend: int, m: int) -> None:
    """Build the equally spaced grid in
    chi = log m / D_m + L / D_L - log P / D_P over the region ibeg..iend,
    with as many points as the region has, and the mass at each grid
    point by OSPLIN's spline in chi.

    Translates: getgrid.f#GETGRID (7be4133)

    Arguments: hl (L, solar units), hp (log P), hs (log m), ibeg, iend
    (the region), m (number of shells).
    Changed in place: egrid_mod.chi, echi, es1; egrid_mod.dchi and
    egrid_mod.ntot are set.

    Returns nothing.

    """

    e = egrid_mod
    e.ntot, e.dchi = (_getgrid_nb if accel.USE_NUMBA else getgrid_core)(hl, hp, hs, ibeg, iend, m, e.chi, e.echi,
                                                                        e.es1, ytab, nmlpar_mod.hpttol,
                                                                        constants_mod.cln, osplin_mod.m)


def getgrid_core(hl: np.ndarray, hp: np.ndarray, hs: np.ndarray, ibeg: int, iend: int, m: int, chi: np.ndarray,
                 echi: np.ndarray, es1: np.ndarray, ytab: np.ndarray, hpttol: np.ndarray, cln: float,
                 mw: np.ndarray) -> tuple[int, float]:
    """GETGRID's loops, as getgrid, with egrid_mod's chi, echi, es1, the SAVE'd ytab, nmlpar_mod's HPTTOL, CLN, and
    osplin's slope array mw as arguments.

    Translates: getgrid.f#GETGRID (7be4133)

    Returns (ntot, dchi), egrid_mod's NTOT and DCHI.

    """


    # The point-spacing criteria, and chi at the model points (Fortran
    # lines 53–60).
    dm = hpttol[2]
    dl = hpttol[9] * hl[m]
    dp = hpttol[11]
    ntab = iend - ibeg + 1
    for ii in range(1, ntab + 1):
        i = ibeg + ii - 1
        chi[ii] = hs[i] / dm + hl[i] / dl - hp[i] / dp

    # Question (see the page): as many grid points as model points
    # (Fortran lines 61–67).
    ntot = ntab
    ntot = max(ntot, 3)

    # The equally spaced chi (Fortran lines 68–81).
    dchi = (chi[ntab] - chi[1]) / float(ntot - 1)
    echi[1] = chi[1]
    for i in range(2, ntot + 1):
        echi[i] = echi[i - 1] + dchi

    # log m at the grid points, then unlogged (Fortran lines 82–92).
    for i in range(1, ntab + 1):
        ytab[i] = hs[ibeg + i - 1]
    _osplin(echi, es1, chi, ytab, ntab, ntot, mw)
    # gfortran -O3 vectorizes the loop: its EXP goes through libmvec
    # (libmvec.py; Fortran lines 90–92).
    for i in range(1, ntot + 1):
        if _vector_loop(1, ntot, i):
            es1[i] = _vexp(cln * es1[i])
        else:
            es1[i] = math.exp(cln * es1[i])
    return ntot, dchi


# The core's callees (OSPLIN with the kernel's arguments; libmvec's EXP, or the scalar one without libmvec), rebound
# to the kernels' in _getgrid_nb.
_osplin = osplin_mw
_vexp = libmvec.exp
_vector_loop = libmvec.vector_loop
_getgrid_nb = accel.njit_as(getgrid_core, _osplin=_osplin_nb, _vexp=libmvec.exp_nb, _vector_loop=libmvec.vector_loop_nb)
