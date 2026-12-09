"""Python version of rotgrid.f (YREC 7be4133): one radiative region mapped
onto an equally spaced grid for the transport of angular momentum.

Functions
---------
rotgrid : The routine: GETGRID, then rotgrid_core on the module arrays, compiled with Numba (accel.USE_NUMBA), plain
    otherwise.
rotgrid_core : Its loops after GETGRID, the arrays and modules as arguments, so that the same source compiles as
    `_rotgrid_nb`, with OSPLIN through its kernel.

"""

import math
from collections import namedtuple

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.rotation import difad2_mod
from pyrec._translated.rotation import difad_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.rotation import egrid_mod
from pyrec.support import libmvec
from pyrec._translated.rotation import mdphy_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.utilities import osplin as osplin_mod
from pyrec._translated.utilities import splin_mod
from pyrec._translated.rotation.getgrid import getgrid
from pyrec._translated.utilities.osplin import _osplin_nb, osplin_mw

# The local array EI0 (SAVE): I/(m r^2) at the new points.
ei0 = np.zeros(dimensions_mod.json + 1)


def _edge_table(ytab: np.ndarray, values: np.ndarray, ibeg: int, iend: int, ntab: int,
                fac: float = 1.0) -> None:
    """The edge values for OSPLIN: fac*values at IBEG+1, IBEG+1..IEND
    and IEND, beside XTAB's ends and half-way points."""

    ytab[1] = fac * values[ibeg + 1]
    for i in range(2, ntab + 1):
        ii = ibeg + i - 1
        ytab[i] = fac * values[ii]
    ytab[ntab + 1] = fac * values[iend]


def rotgrid(cod: np.ndarray, cod2: np.ndarray, hd: np.ndarray, hi: np.ndarray, hjmsav: np.ndarray, hl: np.ndarray,
            hp: np.ndarray, hr: np.ndarray, hru: np.ndarray, hs: np.ndarray, hs1: np.ndarray, hs2: np.ndarray,
            hstot: float, ibeg: int, iend: int, lcz: np.ndarray, m: int, wsav: np.ndarray, dr: float, ecod: np.ndarray,
            ecod2: np.ndarray, ei: np.ndarray, ej: np.ndarray, em: np.ndarray, ew: np.ndarray,
            ldum2: bool) -> tuple[float, bool]:
    """Map the radiative region ibeg..iend onto points equally spaced in
    the mesh coordinate chi (GETGRID), and compute there the zones'
    masses, moments of inertia, angular momenta and angular velocities
    (at the centers) and the diffusion coefficients times the Jacobian
    rho r^2 dchi/dr (at the edges). End zones take in any neighboring
    convection zone whole.

    Translates: rotgrid.f#ROTGRID (7be4133)

    Arguments: the model's cod, cod2, hd, hi, hjmsav, hl, hp, hr, hru, hs,
    hs1, hs2 (index 0 unused); hstot; ibeg, iend, the region; lcz; m;
    wsav; dr (set); ecod, ecod2, ei, ej, em, ew, set in place on the new
    grid; ldum2 (set). Returns (dr, ldum2): dr = DCHI, and ldum2 True
    (nothing done) when the region has at most one interface.

    """

    # A single unstable interface: nothing to do (Fortran lines 66–73).
    if iend - ibeg <= 1:
        ldum2 = True
        return dr, ldum2        # goto 9999
    ldum2 = False

    # The grid of equally spaced points (Fortran lines 74–75).
    getgrid(hl, hp, hs, ibeg, iend, m)
    core = _rotgrid_nb if accel.USE_NUMBA else rotgrid_core
    groups = _groups_nb() if accel.USE_NUMBA else (constants_mod, nmlpar_mod, difad_mod, difad2_mod, mdphy_mod)
    core(cod, cod2, hd, hi, hjmsav, hl, hp, hr, hru, hs, hs1, hs2, hstot, ibeg, iend, lcz, m, wsav, ecod, ecod2, ei, ej,
         em, ew, egrid_mod.chi, egrid_mod.echi, egrid_mod.es1, egrid_mod.ntot, egrid_mod.dchi, splin_mod.xval,
         splin_mod.yval, splin_mod.xtab, splin_mod.ytab, ei0, osplin_mod.m, *groups)

    # DR is DCHI (Fortran lines 281–283; label 9999).
    dr = egrid_mod.dchi
    return dr, ldum2


def rotgrid_core(cod: np.ndarray, cod2: np.ndarray, hd: np.ndarray, hi: np.ndarray, hjmsav: np.ndarray,
                 hl: np.ndarray, hp: np.ndarray, hr: np.ndarray, hru: np.ndarray, hs: np.ndarray, hs1: np.ndarray,
                 hs2: np.ndarray, hstot: float, ibeg: int, iend: int, lcz: np.ndarray, m: int, wsav: np.ndarray,
                 ecod: np.ndarray, ecod2: np.ndarray, ei: np.ndarray, ej: np.ndarray, em: np.ndarray, ew: np.ndarray,
                 chi: np.ndarray, echi: np.ndarray, es1: np.ndarray, ntot: int, dchi: float, xval: np.ndarray,
                 yval: np.ndarray, xtab: np.ndarray, ytab: np.ndarray, ei0: np.ndarray, mw: np.ndarray, c, nml, df,
                 d2, md) -> None:
    """ROTGRID's loops after GETGRID (Fortran lines 76–280), as rotgrid, with egrid_mod's grid, splin_mod's work
    arrays, the SAVE'd ei0, osplin's slope array mw, and the modules it reads and writes (c: constants_mod, nml:
    nmlpar_mod, df: difad_mod, d2: difad2_mod, md: mdphy_mod; namedtuples of their fields in the kernel) as
    arguments, so that the same source compiles as `_rotgrid_nb`, with OSPLIN through its kernel.

    Translates: rotgrid.f#ROTGRID (7be4133)

    """

    ntab = iend - ibeg + 1

    # 1. Zone centers: log r, I/(m r^2), j and Omega on the new points
    # (Fortran lines 76–113).
    for i in range(1, ntab + 1):
        ii = ibeg + i - 1
        xtab[i] = chi[i]
        ytab[i] = hr[ii]
    for i in range(1, ntot + 1):
        xval[i] = echi[i]
    _osplin(xval, yval, xtab, ytab, ntab, ntot, mw)
    for i in range(1, ntab + 1):
        ii = ibeg + i - 1
        ytab[i] = hi[ii] / (hs2[ii] * (hru[ii] * hru[ii]))
    _osplin(xval, ei0, xtab, ytab, ntab, ntot, mw)
    for i in range(1, ntab + 1):
        ii = ibeg + i - 1
        ytab[i] = hjmsav[ii]
    _osplin(xval, ej, xtab, ytab, ntab, ntot, mw)
    for i in range(1, ntab + 1):
        ii = ibeg + i - 1
        ytab[i] = wsav[ii]
    _osplin(xval, ew, xtab, ytab, ntab, ntot, mw)

    # Total I and J of the interior zones (Fortran lines 114–122).
    # gfortran -O3 vectorizes this loop and the four below: their EXPs go
    # through libmvec (libmvec.py; Fortran lines 120, 260, 272, 277–278).
    for i in range(2, ntot):
        em[i] = 0.5 * (es1[i + 1] - es1[i - 1])
        if _vector_loop(2, ntot - 1, i):
            ei[i] = ei0[i] * em[i] * _vexp(c.cln * 2.0 * yval[i])
        else:
            ei[i] = ei0[i] * em[i] * math.exp(c.cln * 2.0 * yval[i])
        ej[i] = ej[i] * em[i]
    i = max(2, ntot)    # the Fortran's I after the loop

    # 2. The inner end zone, with any convection zone below it (Fortran
    # lines 123–154).
    emtop = 0.5 * (es1[2] + es1[1])
    if ibeg > 1:
        embot = 0.5 * (hs1[ibeg] + hs1[ibeg - 1])
    else:
        embot = 0.0
    em[1] = emtop - embot
    # r^2 at the shell IBEG, the same as the interpolated value.
    ei[1] = ei0[1] * em[1] * (hru[ibeg] * hru[ibeg])
    ej[1] = ej[1] * em[1]
    if ibeg > 1:
        for ii in range(ibeg - 1, 0, -1):
            if not lcz[ii]:
                # I, not II; i0 is unused?
                i0 = i + 1  # noqa: F841  (unused in the Fortran too)
                break           # goto 10
            em[1] = em[1] + hs2[ii]
            ei[1] = ei[1] + hi[ii]
            ej[1] = ej[1] + hjmsav[ii] * hs2[ii]
        else:
            i0 = 1
    else:
        i0 = 1  # noqa: F841  (unused in the Fortran too)

    # The outer end zone, with any convection zone above it (Fortran
    # lines 155–181).
    embot = 0.5 * (es1[ntot] + es1[ntot - 1])
    if iend < m:
        emtop = 0.5 * (hs1[iend] + hs1[iend + 1])
    else:
        emtop = math.exp(c.cln * hstot)
    em[ntot] = emtop - embot
    ei[ntot] = ei0[ntot] * em[ntot] * (hru[iend] * hru[iend])
    ej[ntot] = ej[ntot] * em[ntot]
    if iend < m:
        for ii in range(iend + 1, m + 1):
            if not lcz[ii]:
                i1 = i - 1  # noqa: F841  (unused in the Fortran too; I, not II)
                break           # goto 20
            em[ntot] = em[ntot] + hs2[ii]
            ei[ntot] = ei[ntot] + hi[ii]
            ej[ntot] = ej[ntot] + hjmsav[ii] * hs2[ii]
        else:
            i1 = m
    else:
        i1 = m  # noqa: F841  (unused in the Fortran too)

    # 3. Zone edges: the diffusion coefficients at chi - dchi/2 (Fortran
    # lines 182–211).
    xtab[1] = chi[1]
    for i in range(2, ntab + 1):
        xtab[i] = 0.5 * (chi[i] + chi[i - 1])
    ntabb = ntab + 1
    xtab[ntabb] = chi[ntab]
    _edge_table(ytab, cod, ibeg, iend, ntab)
    xval[1] = chi[1]
    for i in range(2, ntot + 1):
        xval[i] = echi[i] - 0.5 * dchi
    _osplin(xval, ecod, xtab, ytab, ntabb, ntot, mw)
    _edge_table(ytab, cod2, ibeg, iend, ntab)
    _osplin(xval, ecod2, xtab, ytab, ntabb, ntot, mw)

    # With LDIFAD, the advective and diffusive terms; unused? (DADCOEFT
    # sets ecod3, ecod4 afresh) (Fortran lines 212–238).
    if nml.ldifad:
        fac = 0.2 * c.c4pi * nml.fw
        _edge_table(ytab, d2.vesa, ibeg, iend, ntab, fac)
        _osplin(xval, df.ecod3, xtab, ytab, ntabb, ntot, mw)
        _edge_table(ytab, d2.vesd, ibeg, iend, ntab, fac)
        _osplin(xval, df.ecod4, xtab, ytab, ntabb, ntot, mw)
        for i in range(1, ntot + 1):
            df.ecod4[i] = df.ecod4[i] + ecod2[i]

    # 4. The Jacobian rho r^2 dchi/dr, interpolated in log10; question
    # (see the page): the comment omits P (Fortran lines 239–255).
    dm = nml.hpttol[2]
    dl = nml.hpttol[9] * hl[m] * c.clsun
    dp = nml.hpttol[11]
    for i in range(1, ntab + 1):
        ii = ibeg + i - 1
        xtab[i] = chi[i]
        fac = c.c4pi * math.exp(c.cln * (hd[ii] + 2.0 * hr[ii]))
        qchir = (fac / (c.cln * dm * hs1[ii]) + fac * md.epsm[ii] / dl
                 + math.exp(c.cln * (c.cgl + hd[ii] + hs[ii] - hp[ii]
                                     - 2.0 * hr[ii])) / (c.cln * dp))
        ytab[i] = hd[ii] + math.log10(qchir) + 2.0 * hr[ii]
    _osplin(xval, yval, xtab, ytab, ntab, ntot, mw)

    # The factor for the composition coefficient (Fortran lines 256–261).
    for i in range(1, ntot + 1):
        if _vector_loop(1, ntot, i):
            ecod2[i] = ecod2[i] * _vexp(c.cln * yval[i])
        else:
            ecod2[i] = ecod2[i] * math.exp(c.cln * yval[i])

    # rho r^2 (I/m) dchi/dr for the angular-momentum coefficients
    # (Fortran lines 262–280).
    for i in range(1, ntab + 1):
        ii = ibeg + i - 1
        ytab[i] = ytab[i] + math.log10(hi[ii] / hs2[ii])
    _osplin(xval, yval, xtab, ytab, ntab, ntot, mw)
    for i in range(1, ntot + 1):
        if _vector_loop(1, ntot, i):
            ecod[i] = ecod[i] * _vexp(c.cln * yval[i])
        else:
            ecod[i] = ecod[i] * math.exp(c.cln * yval[i])
    if nml.ldifad:
        for i in range(1, ntot + 1):
            if _vector_loop(1, ntot, i):
                df.ecod3[i] = df.ecod3[i] * _vexp(c.cln * yval[i])
                df.ecod4[i] = df.ecod4[i] * _vexp(c.cln * yval[i])
            else:
                df.ecod3[i] = df.ecod3[i] * math.exp(c.cln * yval[i])
                df.ecod4[i] = df.ecod4[i] * math.exp(c.cln * yval[i])

# --- The kernel -------------------------------------------------------------------------------------------------------
# In plain Python, ROTGRID took about 3 s of a 150-model cut of a rotating 3 Msun giant. As in vcirc, the kernel reads
# the modules' values through namedtuples of the fields the core uses, built at each call.

_C_FIELDS = ('c4pi', 'cgl', 'cln', 'clsun')
_NML_FIELDS = ('fw', 'hpttol', 'ldifad')
_DF_FIELDS = ('ecod3', 'ecod4')
_D2_FIELDS = ('vesa', 'vesd')
_MD_FIELDS = ('epsm',)

_C_T = namedtuple('_C_T', _C_FIELDS)
_NML_T = namedtuple('_NML_T', _NML_FIELDS)
_DF_T = namedtuple('_DF_T', _DF_FIELDS)
_D2_T = namedtuple('_D2_T', _D2_FIELDS)
_MD_T = namedtuple('_MD_T', _MD_FIELDS)


def _groups_nb() -> tuple:
    """The modules' fields the core reads, as namedtuples, in the core's order of arguments (c, nml, df, d2, md)."""
    return (_C_T(*[getattr(constants_mod, f) for f in _C_FIELDS]),
            _NML_T(*[getattr(nmlpar_mod, f) for f in _NML_FIELDS]),
            _DF_T(*[getattr(difad_mod, f) for f in _DF_FIELDS]),
            _D2_T(*[getattr(difad2_mod, f) for f in _D2_FIELDS]),
            _MD_T(*[getattr(mdphy_mod, f) for f in _MD_FIELDS]))


# The core's callees (OSPLIN with the kernel's arguments; libmvec's EXP, or the scalar one without libmvec), rebound
# to the kernels' in _rotgrid_nb.
_osplin = osplin_mw
_vexp = libmvec.exp
_vector_loop = libmvec.vector_loop
_edge_table_nb = accel.njit(_edge_table)
_rotgrid_nb = accel.njit_as(rotgrid_core, _osplin=_osplin_nb, _edge_table=_edge_table_nb, _vexp=libmvec.exp_nb,
                            _vector_loop=libmvec.vector_loop_nb)
