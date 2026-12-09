"""Python version of gettau.f (YREC development, 7be4133): the convective
overturn timescale near the base of the surface convection zone.

Functions
---------
gettau : TAUCZ, PPHOT, and the zone's base (plain Python; called once a model).
_gettau_interior_nb : The interior's points copied into the work arrays (Fortran lines 143–159), compiled.
_gettau_envelope_nb : The envelope's points 2 to NUMENV appended to them (Fortran lines 161–182), compiled.

The kernels (the plain loops, a ctypes call of libmvec a point, took 0.5 s of the solar run) do the plain loops'
operations, libmvec's exp through `libmvec.exp_nb` on the vector lanes and the scalar exp on an odd last iteration
(`libmvec.vector_loop_nb`), as wrtout's `_wrtout_inertia_nb`; the plain loops stay in gettau for locating a mismatch (a
kernel cannot call libmvec through ctypes and be cached, so the two cannot share source).

Variables
---------
hcompf, hrf, hpf, hdf, hsf, htf, hgf, hvf, delf1, delf2, lcf, dum1..dum4, lallcz : The Fortran's locals kept between
    calls (SAVE): the stitched model's work arrays.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.atmosphere import envstruct_mod
from pyrec.support import libmvec
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.mass_loss import ovrtrn_mod
from pyrec._translated.solver import scrtch_mod
from pyrec._translated.atmosphere.envint import envint
from pyrec._translated.mass_loss.tauint import tauint
from pyrec._translated.mass_loss.tauintnew import tauintnew

JSON = dimensions_mod.json

# GETTAU has SAVE: its work arrays are module-level.
hcompf = np.zeros((16, JSON + 1))
hrf = np.zeros(JSON + 1)
hpf = np.zeros(JSON + 1)
hdf = np.zeros(JSON + 1)
hsf = np.zeros(JSON + 1)
htf = np.zeros(JSON + 1)
hgf = np.zeros(JSON + 1)
hvf = np.zeros(JSON + 1)
delf1 = np.zeros(JSON + 1)
delf2 = np.zeros(JSON + 1)
lcf = np.zeros(JSON + 1, dtype=bool)
dum1 = np.zeros(5)
dum2 = np.zeros(4)
dum3 = np.zeros(4)
dum4 = np.zeros(4)
lallcz = False


def gettau(hcomp: np.ndarray, hr: np.ndarray, hp: np.ndarray, hd: np.ndarray, hs1: np.ndarray, ht: np.ndarray,
           fp: np.ndarray, ft: np.ndarray, teffl: float, hstot: float, bl: float, m: int, lc: np.ndarray, rbcz: float,
           cmixl: float) -> float:
    """Convective overturn time one pressure scale height above the base of
    the surface convection zone ("G Somers, 3/17").

    Uses the interior model, the envelope integration, or the two stitched
    together. Sets ``ovrtrn_mod.taucz`` and ``ovrtrn_mod.pphot``.

    Translates: gettau.f#GETTAU (7be4133)

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(NSPEC + 1, JSON + 1)`, dtype: ``float64``
        The composition (index 0 unused).
    hr, hp, hd, hs1, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        log r, log P, log rho, the mass (g), and log T.
    fp, ft : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rotation's form factors.
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convective flags.
    teffl, hstot, bl : float
        log Teff, log total mass, log L.
    m : int
        Number of model points.
    rbcz : float
        Radius of the convection zone's base (solar radii); set by
        TAUINTNEW, left unchanged by the old method.
    cmixl : float
        Mixing-length parameter, passed on to ENVINT.

    Returns
    -------
    float
        rbcz.

    """

    global lallcz
    cln = constants_mod.cln
    nml = nmlpar_mod

    # Fortran lines 79–80.
    ovrtrn_mod.taucz = 0.0
    ovrtrn_mod.pphot = 0.0

    # Base of the surface convection zone, scanning inward (Fortran lines
    # 88–93).
    for i in range(m - 1, 0, -1):                       # label 71
        if not lc[i]:
            break                                       # GOTO 81
    else:
        lallcz = True        # unused, as in the Fortran
        i = 0
    imax = i + 1                                        # label 81

    # Keep the envelope's structure if one scale height above the base may
    # lie in the envelope (Fortran lines 95–103).
    # Question (see the page): "at least 3 PSCAS".
    chkprs = hp[imax] - hp[m]
    nml.lcalcenv = chkprs < 1.0 or not nml.lnewtcz

    # Integrate the envelope (Fortran lines 107–132).
    fpl = fp[m]
    ftl = ft[m]
    idum = 0
    b = math.exp(cln * bl)
    katm = 0
    kenv = 0
    ksaha = 0
    ixx = 0
    lprt = True
    lsbc0 = False
    lpulpt = False
    x = hcomp[1, m]
    z = hcomp[3, m]
    rl = 0.5 * (bl + constants_mod.clsunl - 4.0 * teffl - constants_mod.c4pil
                - constants_mod.csigl)
    gl = constants_mod.cgl + hstot - rl - rl
    plim = hp[m]
    spotf = nmlpar_mod.spotf
    spotx = nmlpar_mod.spotx
    if lc[m] and spotf != 0.0 and spotx != 1.0:
        ateffl = teffl - 0.25 * math.log10(spotf * spotx ** 4.0 + 1.0 - spotf)
    else:
        ateffl = teffl
    rl, idum, katm, kenv, ksaha = envint(
        b, fpl, ftl, gl, hstot, ixx, lprt, lsbc0, plim, rl, ateffl, x, z,
        dum1, idum, katm, kenv, ksaha, dum2, dum3, dum4, lpulpt, cmixl)

    # The old method's TAUCZ, set in ENVINT, ends here (Fortran line 140).
    if ovrtrn_mod.taucz == 0.0:
        # The interior, with g = G m / r**2, velocities and gradients from
        # the last physics pass (Fortran lines 143–159).
        # Question (see the page): stale interior velocities.
        # gfortran -O3 vectorizes this loop: its EXP goes through libmvec's, as here (libmvec.py).
        mm = m
        if accel.USE_NUMBA:
            _gettau_interior_nb(mm, hcomp, hr, hp, hd, hs1, ht, lc, scrtch_mod.svel, scrtch_mod.sdel,
                                constants_mod.cgl, cln, hcompf, hrf, hpf, hdf, hsf, htf, hgf, hvf, delf1, delf2, lcf)
        else:
            for i in range(1, mm + 1):
                vexp = libmvec.exp if libmvec.vector_loop(1, mm, i) else math.exp
                hcompf[1:16, i] = hcomp[1:16, i]
                hrf[i] = hr[i]
                hpf[i] = hp[i]
                hdf[i] = hd[i]
                hsf[i] = hs1[i]
                hgf[i] = hs1[i] * vexp(cln * (constants_mod.cgl - 2.0 * hr[i]))
                htf[i] = ht[i]
                hvf[i] = scrtch_mod.svel[i]
                delf1[i] = scrtch_mod.sdel[1, i]
                delf2[i] = scrtch_mod.sdel[3, i]
                lcf[i] = lc[i]

        # The envelope, points 2 to NUMENV (Fortran lines 161–182).
        if nml.lcalcenv and nml.lnewtcz:
            es = envstruct_mod
            mm = m + es.numenv - 1
            if accel.USE_NUMBA:
                _gettau_envelope_nb(m, mm, hstot, hcomp, es.envr, es.envp, es.envd, es.envs, es.envt, es.evels,
                                    es.edels, es.lcenv, constants_mod.cgl, cln, hcompf, hrf, hpf, hdf, hsf, htf, hgf,
                                    hvf, delf1, delf2, lcf)
            else:
                for i in range(m + 1, mm + 1):  # vectorized by gfortran, as the loop above
                    vexp = libmvec.exp if libmvec.vector_loop(m + 1, mm, i) else math.exp
                    k = i - m + 1
                    # HCOMP(J,M+1) is one point past the model; hcompf is read
                    # nowhere (see the page).
                    hcompf[1:16, i] = hcomp[1:16, m + 1]
                    hrf[i] = es.envr[k]
                    hpf[i] = es.envp[k]
                    hdf[i] = es.envd[k]
                    hsf[i] = vexp(cln * (hstot + es.envs[k]))
                    hgf[i] = hsf[i] * vexp(cln * (constants_mod.cgl - 2.0 * hrf[i]))
                    htf[i] = es.envt[k]
                    hvf[i] = es.evels[k]
                    delf1[i] = es.edels[1, k]
                    delf2[i] = es.edels[2, k]
                    lcf[i] = es.lcenv[k]

        # The new or the old method (Fortran lines 184–194).
        if nml.lnewtcz:
            rbcz = tauintnew(hsf, lcf, hrf, hpf, hdf, hgf, mm, m, hvf,
                             delf1, delf2, rbcz)
        else:
            tauint(hsf, lcf, hrf, hpf, hdf, hgf, mm, hvf, delf1, delf2)

    # Fortran lines 196–197 (label 100).
    nml.lcalcenv = True
    return rbcz


# --- Kernels ------------------------------------------------------------------------------------------------------


@accel.njit
def _gettau_interior_nb(mm: int, hcomp: np.ndarray, hr: np.ndarray, hp: np.ndarray, hd: np.ndarray, hs1: np.ndarray,
                    ht: np.ndarray, lc: np.ndarray, svel: np.ndarray, sdel: np.ndarray, cgl: float, cln: float,
                    hcompf: np.ndarray, hrf: np.ndarray, hpf: np.ndarray, hdf: np.ndarray, hsf: np.ndarray,
                    htf: np.ndarray, hgf: np.ndarray, hvf: np.ndarray, delf1: np.ndarray, delf2: np.ndarray,
                    lcf: np.ndarray) -> None:
    """The interior's points 1..mm copied into the work arrays, with g = G m / r**2 (Fortran lines 143–159;
    gfortran's vectorized loop: libmvec's exp on the vector lanes, the scalar exp on an odd last iteration).

    Parameters
    ----------
    mm : int
        The number of points (M).
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition.
    hr, hp, hd, hs1, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        log r, log P, log rho, the mass (g), and log T.
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convective flags.
    svel : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        scrtch_mod's convective velocities.
    sdel : np.ndarray, shape: `(4, JSON + 1)`, dtype: ``float64``
        scrtch_mod's gradients (rows 1 and 3 read).
    cgl, cln : float
        constants_mod's log G and ln 10.
    hcompf, hrf, hpf, hdf, hsf, htf, hgf, hvf, delf1, delf2, lcf : np.ndarray
        Set in place, points 1..mm: gettau's work arrays (hcompf `(16, JSON + 1)`, the others `(JSON + 1,)`).

    """
    for i in range(1, mm + 1):
        for j in range(1, 16):
            hcompf[j, i] = hcomp[j, i]
        hrf[i] = hr[i]
        hpf[i] = hp[i]
        hdf[i] = hd[i]
        hsf[i] = hs1[i]
        if libmvec.vector_loop_nb(1, mm, i):
            hgf[i] = hs1[i] * libmvec.exp_nb(cln * (cgl - 2.0 * hr[i]))
        else:
            hgf[i] = hs1[i] * math.exp(cln * (cgl - 2.0 * hr[i]))
        htf[i] = ht[i]
        hvf[i] = svel[i]
        delf1[i] = sdel[1, i]
        delf2[i] = sdel[3, i]
        lcf[i] = lc[i]


@accel.njit
def _gettau_envelope_nb(m: int, mm: int, hstot: float, hcomp: np.ndarray, envr: np.ndarray, envp: np.ndarray,
                    envd: np.ndarray, envs: np.ndarray, envt: np.ndarray, evels: np.ndarray, edels: np.ndarray,
                    lcenv: np.ndarray, cgl: float, cln: float, hcompf: np.ndarray, hrf: np.ndarray, hpf: np.ndarray,
                    hdf: np.ndarray, hsf: np.ndarray, htf: np.ndarray, hgf: np.ndarray, hvf: np.ndarray,
                    delf1: np.ndarray, delf2: np.ndarray, lcf: np.ndarray) -> None:
    """The envelope's points 2..NUMENV appended to the work arrays as points m + 1..mm (Fortran lines 161–182;
    vectorized by gfortran as gettau_interior's loop, both EXPs through libmvec on the vector lanes).

    Parameters
    ----------
    m, mm : int
        The interior's points; the last point (m + NUMENV - 1).
    hstot : float
        log of the total mass.
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition; column m + 1, one point past the model, is copied (see gettau).
    envr, envp, envd, envs, envt, evels : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        envstruct_mod's log r, log P, log rho, log mass fraction, log T, and velocities.
    edels : np.ndarray, shape: `(4, JSON + 1)`, dtype: ``float64``
        envstruct_mod's gradients (rows 1 and 2 read).
    lcenv : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        envstruct_mod's convective flags.
    cgl, cln : float
        constants_mod's log G and ln 10.
    hcompf ... lcf : np.ndarray
        Set in place, points m + 1..mm (as gettau_interior's).

    """
    for i in range(m + 1, mm + 1):
        k = i - m + 1
        for j in range(1, 16):
            hcompf[j, i] = hcomp[j, m + 1]
        hrf[i] = envr[k]
        hpf[i] = envp[k]
        hdf[i] = envd[k]
        if libmvec.vector_loop_nb(m + 1, mm, i):
            hsf[i] = libmvec.exp_nb(cln * (hstot + envs[k]))
            hgf[i] = hsf[i] * libmvec.exp_nb(cln * (cgl - 2.0 * hrf[i]))
        else:
            hsf[i] = math.exp(cln * (hstot + envs[k]))
            hgf[i] = hsf[i] * math.exp(cln * (cgl - 2.0 * hrf[i]))
        htf[i] = envt[k]
        hvf[i] = evels[k]
        delf1[i] = edels[1, k]
        delf2[i] = edels[2, k]
        lcf[i] = lcenv[k]

