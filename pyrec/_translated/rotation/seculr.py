"""Python version of seculr.f (YREC development, 7be4133)."""

import math
from types import SimpleNamespace

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.mass_loss import disk_mod
from pyrec._translated.rotation import egrid_mod
from pyrec._translated.solver import intvar_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.rotation import oldrot2_mod
from pyrec._translated.rotation.checkc import checkc
from pyrec._translated.rotation.checkj import checkj
from pyrec._translated.rotation.codiff import codiff
from pyrec._translated.rotation.dadcoeft import dadcoeft
from pyrec._translated.rotation.dcoeft import dcoeft
from pyrec._translated.rotation.eq2mod import eq2mod
from pyrec._translated.rotation.getfc import getfc
from pyrec._translated.rotation.getqua import getqua
from pyrec._translated.mass_loss.mcowind import mcowind
from pyrec._translated.convection.mixcz import mixcz
from pyrec._translated.mass_loss.mwind import mwind
from pyrec._translated.rotation.ndifcom import ndifcom
from pyrec._translated.rotation.rotgrid import rotgrid
from pyrec._translated.rotation.setupv import setupv
from pyrec._translated.rotation.solid import solid
from pyrec._translated.rotation.tridia import tridia
from pyrec._translated.rotation.vcirc import vcirc

# Fortran SAVEs every local of SECULR: the work arrays below, and the
# scalars IBEG, IEND, DR, SUMDJ, IDM, ... keep their values between
# calls. Some of them are read before they are set in a call (question 1
# on the page), so they live here rather than inside the function.
_JSON = dimensions_mod.json
_s = SimpleNamespace(
    qwrmax=np.zeros(_JSON + 1), em=np.zeros(_JSON + 1),
    cod=np.zeros(_JSON + 1), ecod2=np.zeros(_JSON + 1),
    ei=np.zeros(_JSON + 1), ej=np.zeros(_JSON + 1),
    ecod=np.zeros(_JSON + 1), hru=np.zeros(_JSON + 1),
    rmid=np.zeros(_JSON + 1), qwlnr=np.zeros(_JSON + 1),
    dj=np.zeros(_JSON + 1), hjmp=np.zeros(_JSON + 1),
    wsav=np.zeros(_JSON + 1), ew=np.zeros(_JSON + 1),
    id=np.zeros(_JSON + 1, dtype=int),
    faci=np.zeros((4 + 1, _JSON + 1)),   # formerly COMMON/INTFAC/
    vfc=np.zeros(_JSON + 1),             # formerly COMMON/VARFC/
    ibeg=0, iend=0, istart=0, dr=0.0, sumdj=0.0, idm=0,
    ldum=False, ldum2=False, lokad=False,
    wind1=0.0, wind2=0.0, lfix=False,
)


def seculr(dt: float, hd: np.ndarray, hg: np.ndarray, hi: np.ndarray, hl: np.ndarray, hp: np.ndarray, hr: np.ndarray,
           hs: np.ndarray, hs1: np.ndarray, hs2: np.ndarray, ht: np.ndarray, hjmsav: np.ndarray, lcz: np.ndarray,
           m: int, omega: np.ndarray, hjm: np.ndarray, eta2: np.ndarray, qiw: np.ndarray, r0: np.ndarray,
           hcomp: np.ndarray, imin: int, imax: int, bl: float, hstot: float, smass: float, teffl: float, lredo: bool,
           iredo: int, hicz: float, hsbot: float, hstop: float, omegas: float, lczsur: bool, cod2: np.ndarray,
           hv: np.ndarray, lok: bool, hcomps: np.ndarray) -> tuple[float, bool, int, float, float, bool]:
    """Secular transport of angular momentum and composition, one step.

    Transfers angular momentum (and the associated transport of
    composition) by secular rotational instabilities: secular and
    dynamical shear, Eddington circulation and the GSF instability. Sets
    up, iterates and checks the diffusion of Omega and of the abundances,
    with the wind applied to the surface convection zone.

    Translates: seculr.f#SECULR (7be4133)

    Parameters
    ----------
    dt : float
        Time step.
    hd, hg, hi, hl, hp, hr, hs, hs1, hs2, ht : ndarray, shape (JSON + 1,)
        The model, by shell.
    hjmsav : ndarray, shape (JSON + 1,)
        Specific angular momentum at the start of the step.
    lcz : ndarray of bool, shape (JSON + 1,)
        Convection flags; ``lcz[1]`` and ``lcz[m]`` are changed during the
        call and restored.
    m : int
        Number of shells.
    omega, hjm : ndarray, shape (JSON + 1,)
        Angular velocity and specific angular momentum, updated in place.
    eta2, qiw, r0 : ndarray, shape (JSON + 1,)
        Rotation quantities passed to SOLID and CHECKJ.
    hcomp : ndarray, shape (16, JSON + 1)
        Abundances ``hcomp[k, j]``, updated in place.
    imin, imax : int
        Range of radiative interfaces.
    bl, hstot, smass, teffl : float
        log L/Lsun, log total mass, mass in solar units, log Teff (wind).
    lredo, iredo, hicz, omegas, lok : bool, int, float, float, bool
        Input values are kept where the routine does not set them (lredo
        is cleared on entry).
    hsbot, hstop : float
        Masses at the bottom and top of the surface convection zone.
    lczsur : bool
        The star has a surface convection zone.
    cod2, hv : ndarray, shape (JSON + 1,)
        Composition diffusion coefficients and circulation velocities,
        set in place.
    hcomps : ndarray, shape (16, JSON + 1)
        Abundances at the start of the step (formerly COMMON/OLDAB/).

    Returns
    -------
    dt : float
        The step, halved by CHECKC (or CHECKJ) when it asks for a cut.
    lredo : bool
        The step must be cut.
    iredo : int
        Why, as set by CHECKJ or CHECKC.
    hicz : float
        Moment of inertia of the surface convection zone.
    omegas : float
        Surface angular velocity.
    lok : bool
        Converged.

    """

    c = constants_mod
    nml = nmlpar_mod
    s = _s
    qwlnr, hru, faci, vfc = s.qwlnr, s.hru, s.faci, s.vfc
    wsav, hjmp = s.wsav, s.hjmp

    # Printing of the composition changes is switched off (G Somers 11/14)
    # (Fortran line 153).
    lprt = False

    # LREDO describes this call only (the stable-model exit returns before
    # CHECKJ or CHECKC can set it) (Fortran line 159).
    lredo = False

    # Disk locking (MHP 9/94) (Fortran lines 162–163).
    lock = False
    if nml.ldisk and disk_mod.sage <= nml.tdisk:
        lock = True

    # The first and last shells are treated as convective for diffusion
    # (Fortran lines 166–167).
    lcz1 = lcz[1]
    lczm = lcz[m]

    # Set up factors used to compute diffusion velocities (Fortran lines
    # 170–171).
    setupv(hd, hg, hl, hp, hr, hs1, ht, imin, imax, m, hru, s.qwrmax, faci)
    cltot = c.clsun * hl[m]

    # Angular velocity gradients, centered logarithmic derivative (label 10)
    # (Fortran lines 173–183).
    # Question (see the page): RM is the arithmetic mean of the radii.
    gradients = _gradients_nb if accel.USE_NUMBA else _gradients
    gradients(imin, imax, intvar_mod.rm, hr, omega, qwlnr, c.cln)
    getqua(hd, hg, hru, omega, m)
    vfc[1:m + 1] = 0.0

    # Stability of the model and circulation velocities (Fortran lines
    # 187–192).
    it = 1
    ldo = vcirc(hr, hru, imin, imax, it, lcz, m, omega, False, qwlnr,
                s.qwrmax, hv, cltot, dt, hp, faci)
    if nml.lvfc:
        getfc(hd, hru, hv, imin, imax, omega, vfc)

    # Store the initial angular momentum distribution (label 20) (Fortran
    # lines 194–197).
    hjmp[1:m + 1] = hjmsav[1:m + 1]
    wsav[1:m + 1] = omega[1:m + 1]

    # Initial surface angular velocity, for the angular momentum loss
    # (Fortran lines 201–202).
    wbeg = oldrot2_mod.wmst[m]
    lok = False

    # The iterations (Fortran lines 209–452).
    converged = False
    for it in range(1, nml.itdif2 + 1):  # label 100
        omegas = omega[m]

        # From the second iteration: new velocities, j and species 1-4
        # reset, convection zones remixed (Fortran lines 211–257).
        if it > 1:
            # New Omega: average of the initial and the latest values.
            # Question (see the page): the aim of the averaging.
            omega[1:m + 1] = 0.5 * (omega[1:m + 1] + wsav[1:m + 1])
            # New angular velocity gradients (label 30).
            gradients(imin, imax, intvar_mod.rm, hr, omega, qwlnr, c.cln)
            ldo = vcirc(hr, hru, imin, imax, it, lcz, m, omega, ldo, qwlnr,
                        s.qwrmax, hv, cltot, dt, hp, faci)
            if nml.lvfc:
                getfc(hd, hru, hv, imin, imax, omega, vfc)
            # Reset angular momentum and species 1-4 to their start values
            # (labels 40, 50).
            hjm[1:m + 1] = hjmsav[1:m + 1]
            hcomp[1:5, 1:m + 1] = hcomps[1:5, 1:m + 1]
            # Remix convection zones to their proper depth (MHP 10/91).
            limix = False  # noqa: F841  (unused in the Fortran too)
            mixcz(hcomp, hs2, lcz, m)

        # Wind loss for an isolated surface convection zone, or from the
        # whole star (Fortran lines 260–287).
        if lczsur and hv[imax] == 0.0 and not lock:
            hicz = 0.0
            for i in range(imax, m + 1):  # label 55
                hicz = hicz + hi[i]
            ljdot = nml.ljdot0
            mwind(bl, dt, hsbot, hstop, imax, m, ljdot, omegas,
                  smass, teffl, hicz, hjm)
        # Remove the torque from the entire star (IMPJMOD = 1 as LSOLID).
        elif lczsur and (nml.lsolid or nml.impjmod == 1):
            ljdot = nml.ljdot0
            hsbotj = 0.0
            hstopj = math.exp(c.cln * hstot)
            imaxj = 1
            mwind(bl, dt, hsbotj, hstopj, imaxj, m, ljdot, omegas,
                  smass, teffl, hicz, hjm)
            jstart = 1
            jend = m
            solid(hd, hjm, hr, hs, hs2, jstart, jend, eta2, hi, omega,
                  qiw, r0, m)

        # No instability: done (label 9999) (Fortran line 289).
        if not ldo:
            return dt, lredo, iredo, hicz, omegas, lok

        # Treat the central and surface zones as convective, and find the
        # diffusion coefficients for all unstable regions (Fortran lines
        # 292–297).
        lcz[1] = True
        lcz[m] = True
        codiff(hru, m, s.rmid, s.cod, cod2, vfc)

        # Each unstable region is solved separately. IBEG is the zone
        # below the first non-zero v, IEND the zone above the last (Fortran
        # lines 302–337).
        s.ldum = False
        s.istart = imin
        while True:  # label 60
            ltest = False
            if nml.lcodm and nml.codm > 0.0:
                # Treat the entire domain as unstable (MHP 8/13); not gated
                # on solid-body models (KNOWN_ISSUES.md, issue 1).
                ltest = True
                s.ibeg = imin - 1
                s.iend = imax
                s.istart = imax + 1
            else:
                found_end = False
                for j in range(s.istart, imax + 1):  # label 70
                    if hv[j] > 0.0:
                        ltest = True
                        if not s.ldum:
                            # Start of an unstable region.
                            s.ldum = True
                            s.ibeg = j - 1
                    elif s.ldum:
                        # End of an unstable region.
                        s.iend = j - 1
                        s.ldum = False
                        s.istart = j + 1
                        found_end = True
                        break
                if not found_end:
                    # The last interface is unstable: set IEND properly.
                    if s.ldum:
                        s.iend = imax
                    s.istart = imax + 1
            # label 80: no non-zero v encountered, exit.
            if not ltest:
                break  # to label 90

            # Equal spacing in CHI for the region (Fortran lines 345–347).
            # Question (see the page): the equation's coordinate.
            s.dr, s.ldum2 = rotgrid(
                s.cod, cod2, hd, hi, hjmsav, hl, hp, hr, hru, hs, hs1, hs2,
                hstot, s.ibeg, s.iend, lcz, m, wsav, s.dr, s.ecod,
                s.ecod2, s.ei, s.ej, s.em, s.ew, s.ldum2)
            # Two convection zones separated by one radiative zone: skip
            # (Fortran lines 355–361).
            if s.ldum2:
                if s.istart <= imax:
                    continue  # to label 60
                break  # to label 90

            # Skip the angular momentum evolution for solid-body models
            # (IMPJMOD = 1 as LSOLID) (MHP 3/09) (Fortran lines 364–418).
            if not nml.lsolid and nml.impjmod != 1:
                # Surface convection zone in the region: wind terms (Fortran
                # lines 367–388).
                if lczsur and s.iend == imax:
                    if lock:
                        s.wind1 = 0.0
                        s.wind2 = 0.0
                        s.lfix = True
                    else:
                        s.lfix = False
                        if nml.ljdot0:
                            hicz = s.ei[egrid_mod.ntot]
                            omegas = omega[m]
                            s.wind1, s.wind2 = mcowind(
                                bl, dt, hicz, it, omegas, smass,
                                teffl, wbeg, s.wind1, s.wind2)
                        else:
                            s.wind1 = 0.0
                            s.wind2 = 0.0
                else:
                    s.lfix = False
                    s.wind1 = 0.0
                    s.wind2 = 0.0

                # Solve for Omega (Fortran lines 389–404).
                s.lokad = False
                if not nml.ldifad:
                    # Diffusion equation for Omega at the end of the step,
                    # solved on the equally spaced grid.
                    dcoeft(s.ecod, s.dr, dt, s.ei, s.ej, s.ew,
                           egrid_mod.ntot, s.wind1, s.wind2, s.lfix)
                    s.sumdj = tridia(egrid_mod.ntot, s.ei, s.dj, s.sumdj)
                else:
                    # Omega and its derivatives in a band matrix.
                    dt, s.wind2, s.sumdj, s.lokad = dadcoeft(
                        s.dr, dt, s.ei, s.ew, egrid_mod.ntot, s.wind1,
                        s.wind2, s.dj, s.ecod2, s.sumdj, s.lfix, s.lokad)

                # Back to the original grid (Fortran line 408).
                eq2mod(s.dj, s.ej, hs2, s.ibeg, s.iend, lcz, m, s.sumdj, hjm)

            # Composition diffusion of species 1-4 until the final
            # iteration (the Fortran comment names only H, He3 and He4)
            # (Fortran lines 419–424).
            jbeg = 1
            jend = 4
            s.ibeg, s.iend = ndifcom(
                dt, cod2, s.ecod2, s.em, hd, hl, hp, hr, hs, hs1, hs2,
                hstot, hv, s.ibeg, s.iend, imax, imin, lcz, lok, m,
                hcomp, jbeg, jend)

            # Next region, if any (Fortran line 430).
            if s.istart <= imax:
                continue  # to label 60
            break

        # label 90: check the solution, update Omega, decide whether
        # another iteration is needed (Fortran lines 433–440).
        lcz[1] = lcz1
        lcz[m] = lczm
        dt, iredo, lok, lredo, s.idm = checkj(
            hd, hjmp, hjmsav, hr, hs, hs2, hv, imin, imax, it, lcz,
            m, dt, eta2, hi, hjm, iredo, lok, lredo, omega, qiw, r0,
            wsav, s.id, s.idm, s.lokad)

        # Check composition diffusion; recompute mean molecular weight; the
        # exits (Fortran lines 444–450).
        if not lredo:
            dt, iredo, lok, lredo = checkc(hcomp, it, lprt, m, dt,
                                           iredo, lok, lredo)
        if nml.lnoj:
            lok = True
        if lok:
            converged = True
            break  # to label 200
        if lredo:
            return dt, lredo, iredo, hicz, omegas, lok  # label 9999

    # Fortran line 452.
    if not converged:
        # Question (see the page): non-convergence counts as success.
        lok = True

    # label 200: composition diffusion of the remaining species; NDIFCOM
    # finds every unstable region itself, since lok is True (Fortran lines
    # 455–482).
    lcz[1] = True
    lcz[m] = True
    jbeg = 5
    if nml.lexcom:
        jend = 15
    else:
        jend = 11
    s.ibeg, s.iend = ndifcom(
        dt, cod2, s.ecod2, s.em, hd, hl, hp, hr, hs, hs1, hs2,
        hstot, hv, s.ibeg, s.iend, imax, imin, lcz, lok, m,
        hcomp, jbeg, jend)
    lcz[1] = lcz1
    lcz[m] = lczm

    # Output of the composition changes to unit IMODPT (iounits_mod.imodpt;
    # standard output stands in for it). Never runs: lprt is False (Fortran
    # lines 484–501).
    if lprt:
        print('COMPOSITION CHANGE FROM ROTATIONAL MIXING')
        print('    H        HE3       C12       C13       N14       LI7'
              '       BE9')
        for i in range(1, s.idm + 1):
            k = s.id[i]
            print(f'{k:5d}' + ''.join(
                f'{hcomp[j, k] - hcomps[j, k]:10.3E}'
                for j in (1, 4, 5, 6, 7, 14, 15)))

    # label 9999
    return dt, lredo, iredo, hicz, omegas, lok


def _gradients(imin: int, imax: int, rm: np.ndarray, hr: np.ndarray, omega: np.ndarray, qwlnr: np.ndarray,
               cln: float) -> None:
    """The angular velocity gradients of shells imin..imax, a centered logarithmic derivative (labels 10 and 30;
    Fortran lines 173–183 and 219–226), into `qwlnr`; compiled as `_gradients_nb`."""
    for i in range(imin, imax + 1):
        rlnc = math.log10(rm[i])
        dr1 = 1.0 / cln / (hr[i] - rlnc) + 1.0 / cln / (rlnc - hr[i - 1])
        qwlnr[i] = 0.25 * (omega[i] - omega[i - 1]) * dr1


# The gradients' kernel (accel.py): the same statements, compiled.
_gradients_nb = accel.njit(_gradients)
