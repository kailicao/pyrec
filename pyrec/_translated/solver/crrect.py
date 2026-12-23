"""Python version of crrect.f (YREC 7be4133 with its pull requests' fixes): the Henyey iterations that
correct the interior model at one level of the time step.

Functions
---------
crrect_largest : The largest corrections, and where (Fortran lines 225–253).
crrect_apply : The corrections applied, damped (Fortran lines 293–303).
crrect : The Henyey iterations of one level (plain Python: it writes text; its two loops over the points run as
    the utilities' kernels when accel.USE_NUMBA): the sequence of the three pieces below, with MIX between them.
crrect_boundary : CRRECT's start and the surface boundary condition (Fortran lines 113–149).
crrect_reset_composition : The composition reset to the start of the step (Fortran lines 150–158).
crrect_iterate : The Henyey iterations (Fortran lines 163–322).
_nan : Fortran's spelling of a NaN in a formatted line.
_log10 : Fortran's DLOG10, a NaN for a negative number.
_l : Fortran's L format of a logical.

The utilities' kernels are `_<name>_nb`, compiled from the same source.

Constants
---------
NSPEC, NSPEC_EXCOM : The species reset to the start of the step, without and with LEXCOM.
HLMAX_KUTHE, FACT_KUTHE : The helium flash's damping: FACT_KUTHE[k] where the L correction is at most HLMAX_KUTHE[k].

Variables
---------
jcore, jenv, mxzon0, ddage, lflp : The Fortran's locals kept between calls (SAVE).

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.solver import ctol_mod
from pyrec._translated.eos import debhu_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod
from pyrec._translated.solver.coefft import coefft
from pyrec._translated.rotation.fpft import fpft
from pyrec._translated.rotation.getrot import getrot
from pyrec._translated.solver.hsolve import hsolve
from pyrec._translated.convection.mix import mix
from pyrec._translated.atmosphere.surfbc import surfbc

# CRRECT has SAVE. Locals kept between calls that matter: JCORE, JENV and
# MXZON0 are set only by MIX (at ITLVL > 2), but JENV is passed to COEFFT at
# every level; at levels 1 and 2 it keeps its value from an earlier call
# (unset at the first call; 0 here). Suspected bug (see the page).
# Fortran lines 52–61, 99–110.
jcore = 0
jenv = 0
mxzon0 = np.zeros((13, 3), dtype=int)  # MXZON0(12,2), index 0 unused
ddage = 0.0
lflp = False

NSPEC = 11  # The species reset by MIX's call, ... (Fortran line 152)
NSPEC_EXCOM = 15  # ... or with LEXCOM (Fortran line 153).
HLMAX_KUTHE = (5.0e-1, 5.0e-3)  # The helium flash: L corrections at most these ... (Fortran lines 269–270)
FACT_KUTHE = (8.0e-1, 1.0)  # ... give these damping factors.


def _l(flag: bool) -> str:
    """Fortran's L format of a logical: 'T' or 'F'."""
    return "T" if flag else "F"


def _nan(text: str) -> str:
    """A line with its not-a-numbers as Fortran writes them, NaN."""
    return text.replace("NAN", "NaN").replace("nan", "NaN")


def _e(value: float, width: int, digits: int) -> str:
    """A real in a 1PEw.d format as gfortran writes it: NaN and Infinity by name, an exponent of three digits without
    its E, and asterisks for what does not fit."""
    if math.isfinite(value):
        text = f"{value:.{digits}E}"
        if len(text) - text.index("E") > 4:
            text = text.replace("E", "")
    else:
        text = "NaN" if value != value else ("-" if value < 0.0 else "") + "Infinity"
        if len(text) > width:
            text = text.replace("Infinity", "Inf")
    return text.rjust(width) if len(text) <= width else "*" * width


def _log10(value: float) -> float:
    """Fortran's DLOG10 as gfortran computes it: a NaN for a negative number and minus infinity for zero, where Python's
    math.log10 raises. A correction can leave the surface's luminosity negative: The NaN then spreads through the next
    iteration's corrections to the pressures and temperatures, the equation of state gives a NaN (COEFFT's IEOSNAN), and
    MAIN retries the step with half its length, and stops the run with YREC's own message when no retry is left.

    """
    if value > 0.0:
        return math.log10(value)
    return -math.inf if value == 0.0 else math.nan


def crrect(delts: float, m: int, niter: int, lfini: bool, large: bool, lnew: bool, lreset: bool, lsbc: bool,
           trit: np.ndarray, tril: np.ndarray, cfenv: np.ndarray, ps: np.ndarray, ts: np.ndarray, rs: np.ndarray,
           ftri: float, istore: int, estore: np.ndarray, hstot: float, bl: float, teffl: float, hd: np.ndarray,
           hha: np.ndarray, hhb: np.ndarray, hhc: np.ndarray, hl: np.ndarray, hmax: np.ndarray, hp: np.ndarray,
           hpp: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs1: np.ndarray, hs2: np.ndarray, hsrf: np.ndarray,
           ht: np.ndarray, htt: np.ndarray, hcomp: np.ndarray, lc: np.ndarray, nhmax: np.ndarray, tlumx: np.ndarray,
           latmo: bool, lderiv: bool, lmix: bool, locond: bool, fp: np.ndarray, ft: np.ndarray, eta2: np.ndarray,
           omega: np.ndarray, r0: np.ndarray, itdone: int, hg: np.ndarray, hi: np.ndarray, hjm: np.ndarray, itlvl: int,
           mxzone: np.ndarray, qiw: np.ndarray, hkerot: np.ndarray, hkerot0: np.ndarray, cmixl: float) -> tuple[bool,
           bool, bool, bool, bool, float, int, float, float, bool, bool, bool, bool, int]:
    """Henyey iteration for one level of the time step: the surface
    boundary condition (SURFBC), mixing and burning (MIX), the equations
    (COEFFT), their solution (HSOLVE), damped corrections and the
    convergence tests against HTOLER.

    Translates: crrect.f#CRRECT (7be4133 with its pull requests' fixes)

    Arrays have index 0 unused and are changed in place. A big hurdle for a full NumPy listing: 62 arguments, most
    of them passed through to SURFBC, MIX, and COEFFT, so they are listed by group, with their shapes where the
    routine itself indexes them.

    Parameters
    ----------
    delts : float
        The time step (s).
    m, niter : int
        The number of shells; the maximum number of iterations.
    lfini, large, lnew, lreset, lsbc : bool
        Converged at the previous level (read), corrections too large (set), and the flags SURFBC updates.
    trit, tril, cfenv, ps, ts, rs, ftri, istore, estore : np.ndarray or scalar
        The envelope triangle (for SURFBC) and the fit cfenv[1..9].
    hstot, bl, teffl : float
        The total mass term, log L, and log Teff.
    hd, hl, hp, hpp, hr, hs, hs1, hs2, ht, htt : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model.
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition, hcomp[species, shell].
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convection flags.
    hha, hhb, hhc, hsrf, hmax, nhmax : np.ndarray
        The Henyey work arrays: hha `(5, 3, JSON + 1)`, hhb `(5, JSON + 1)`, hsrf `(7,)`, hmax `(5,)` float,
        nhmax `(5,)` int.
    tlumx : np.ndarray, shape: `(9,)`, dtype: ``float64``
        The luminosity by source, tlumx[1..8].
    latmo, lderiv, lmix, locond : bool
        COEFFT's flags.
    fp, ft, eta2, omega, r0, hg, hi, hjm, qiw, hkerot, hkerot0 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rotation.
    itdone, itlvl : int
        The iterations done; the level of iteration.
    mxzone : np.ndarray, shape: `(13, 3)`, dtype: ``int``
        The convection zones, mxzone[k, 1..2].
    cmixl : float
        The mixing length.

    Returns
    -------
    lfini, large, lnew, lreset, lsbc : bool
        Converged; corrections too large; the flags SURFBC updates.
    ftri : float
        The triangle's value (SURFBC).
    istore : int
        The triangle's store count (SURFBC).
    bl, teffl : float
        The new log L and log Teff.
    latmo, lderiv, lmix, locond : bool
        The flags COEFFT sets.
    itdone : int
        The iteration count.

    """

    global jcore, jenv, ddage

    # Fortran line 112.
    if niter <= 0:
        return (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
                latmo, lderiv, lmix, locond, itdone)

    # The surface boundary condition (Fortran lines 113–149).
    bl, ksaha, lnew, lreset, lsbc, ftri, istore = crrect_boundary(
        m, lnew, lreset, lsbc, trit, tril, cfenv, ps, ts, rs, ftri, istore, estore, hstot, teffl, hl, hp, hs,
        hcomp, lc, fp, ft, itlvl, cmixl)

    # Reset the composition to the start of the step, then MIX (7/91)
    # (Fortran lines 150–162).
    if itlvl > 2 and delts > 0.0:
        crrect_reset_composition(hcomp, m)
        ddage, jcore, jenv = mix(delts, hcomp, hd, hl, hp, hr, hs, hs1, hs2,
                                 hstot, ht, itlvl, lc, m, ddage, jcore, jenv,
                                 mxzone, mxzon0, teffl, cmixl)

    # The iterations, with CRRECT's own JENV (Fortran lines 163–322).
    return crrect_iterate(
        delts, m, niter, lfini, large, lnew, lreset, lsbc, cfenv, ftri, istore, bl, teffl, hd, hha, hhb, hhc, hl,
        hmax, hp, hpp, hr, hs, hs1, hs2, hsrf, ht, htt, hcomp, lc, nhmax, tlumx, latmo, lderiv, lmix, locond, fp,
        ft, eta2, omega, r0, itdone, hg, hi, hjm, qiw, hkerot, hkerot0, cmixl, ksaha, jenv)


def crrect_boundary(m: int, lnew: bool, lreset: bool, lsbc: bool, trit: np.ndarray, tril: np.ndarray,
                    cfenv: np.ndarray, ps: np.ndarray, ts: np.ndarray, rs: np.ndarray, ftri: float, istore: int,
                    estore: np.ndarray, hstot: float, teffl: float, hl: np.ndarray, hp: np.ndarray, hs: np.ndarray,
                    hcomp: np.ndarray, lc: np.ndarray, fp: np.ndarray, ft: np.ndarray, itlvl: int,
                    cmixl: float) -> tuple[float, int, bool, bool, bool, float, int]:
    """CRRECT's start (Fortran lines 113–149): log L, the counters, the envelope's mass coordinate (comp_mod.senv),
    and, when the surface boundary condition is due (LSBC, set by a new triangle or a reset at level 2), the
    envelope's composition and SURFBC. Sets CRRECT's SAVE'd LFLP (the triangle flipped) as SURFBC returns it.

    Parameters
    ----------
    m : int
        The number of shells.
    lnew, lreset, lsbc : bool
        A new envelope triangle, a reset, the surface condition due.
    trit, tril, cfenv, ps, ts, rs, ftri, istore, estore : np.ndarray or scalar
        The envelope triangle and its fit (SURFBC's).
    hstot, teffl : float
        The total mass term and log Teff.
    hl, hp, hs : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        L, log P, log m.
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition (its surface values, with LDH).
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convection flags.
    fp, ft : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The distortion terms (their surface values, with LROT).
    itlvl : int
        The level of iteration.
    cmixl : float
        The mixing length.

    Returns
    -------
    bl : float
        log L at the surface.
    ksaha : int
        SURFBC's count (0 when it is not called), which COEFFT takes.
    lnew, lreset, lsbc : bool
        As SURFBC leaves them.
    ftri : float
    istore : int

    """
    global lflp
    nml = nmlpar_mod

    # The luminosity, and zero counters (Fortran lines 113–118).
    bl = _log10(hl[m])
    kenv = 0
    katm = 0
    ksaha = 0
    comp_mod.senv = hs[m] - hstot

    # A new triangle for a new run or a reset (Fortran lines 119–122).
    if lnew or (lreset and itlvl == 2):
        lsbc = True

    # Find new FP and FT if the model is rotating (Fortran lines 123–130).
    if nml.lrot and lsbc:
        fpl = fp[m]
        ftl = ft[m]
    else:
        fpl = 1.0
        ftl = 1.0

    # Surface boundary condition: envelope composition, then SURFBC
    # (Fortran lines 131–149).
    if lsbc:
        x = comp_mod.xnew
        z = comp_mod.znew
        plim = hp[m]
        if nml.ldh:
            debhu_mod.xxdh = hcomp[1, m]
            debhu_mod.yydh = hcomp[2, m] + hcomp[4, m]
            debhu_mod.zzdh = hcomp[3, m]
            debhu_mod.zdh[1] = hcomp[5, m] + hcomp[6, m]
            debhu_mod.zdh[2] = hcomp[7, m] + hcomp[8, m]
            debhu_mod.zdh[3] = hcomp[9, m] + hcomp[10, m] + hcomp[11, m]
        # SURFBC no longer sets TEFFL (since 7be4133).
        (ftri, istore, lnew, lreset, ksaha, kenv, katm,
         lflp) = surfbc(trit, tril, cfenv, ps, ts, rs, ftri, istore, estore,
                        lnew, lreset, ksaha, kenv, katm, hstot, bl,
                        teffl, x, z, fpl, ftl, lflp, plim, lc, m, cmixl)
    return bl, ksaha, lnew, lreset, lsbc, ftri, istore


def crrect_reset_composition(hcomp: np.ndarray, m: int) -> None:
    """The composition reset to the start of the step (oldmod_mod.hcompp) before MIX at levels 3 and 4: NSPEC
    species, or NSPEC_EXCOM with LEXCOM (Fortran lines 150–158).

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        Set in place for shells 1..m.
    m : int
        The number of shells.

    """
    nspec = NSPEC
    if nmlpar_mod.lexcom:
        nspec = NSPEC_EXCOM
    hcomp[1:nspec + 1, 1:m + 1] = oldmod_mod.hcompp[1:nspec + 1, 1:m + 1]   # the same copy, in one assignment


def crrect_iterate(delts: float, m: int, niter: int, lfini: bool, large: bool, lnew: bool, lreset: bool, lsbc: bool,
                   cfenv: np.ndarray, ftri: float, istore: int, bl: float, teffl: float, hd: np.ndarray,
                   hha: np.ndarray, hhb: np.ndarray, hhc: np.ndarray, hl: np.ndarray, hmax: np.ndarray,
                   hp: np.ndarray, hpp: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs1: np.ndarray, hs2: np.ndarray,
                   hsrf: np.ndarray, ht: np.ndarray, htt: np.ndarray, hcomp: np.ndarray, lc: np.ndarray,
                   nhmax: np.ndarray, tlumx: np.ndarray, latmo: bool, lderiv: bool, lmix: bool, locond: bool,
                   fp: np.ndarray, ft: np.ndarray, eta2: np.ndarray, omega: np.ndarray, r0: np.ndarray, itdone: int,
                   hg: np.ndarray, hi: np.ndarray, hjm: np.ndarray, qiw: np.ndarray, hkerot: np.ndarray,
                   hkerot0: np.ndarray, cmixl: float, ksaha: int, jenv: int) -> tuple[bool, bool, bool, bool, bool,
                                                                                      float, int, float, float, bool,
                                                                                      bool, bool, bool, int]:
    """CRRECT's Henyey iterations (Fortran lines 163–322): done at once when the previous level converged and the
    triangle did not flip; otherwise up to niter iterations of COEFFT, HSOLVE, the largest corrections, the
    convergence tests, the damped corrections, and, with rotation, the new Omega and distortion terms.

    Parameters as crrect's (the same names), and:

    ksaha : int
        SURFBC's count from crrect_boundary.
    jenv : int
        CRRECT's own JENV (its SAVE'd value, set by MIX at levels 3 and 4), which COEFFT reads (with accretion).

    Returns
    -------
    The 14 values crrect returns.

    """
    nml = nmlpar_mod
    io = iounits_mod

    # Converged at the previous level and the triangle not flipped: done
    # (Fortran lines 163–169; the call to OVROT is commented out).
    if lsbc and not lflp and lfini:
        return (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
                latmo, lderiv, lmix, locond, itdone)

    # The iterations (Fortran lines 170–322).
    lfini = False
    for iter_ in range(1, niter + 1):  # loop 100
        # Henyey reduction (Fortran lines 172–180).
        hmax[1] = 0.0
        hmax[2] = 0.0
        hmax[3] = 0.0
        hmax[4] = 0.0
        # Suspected bug (see the page): jenv is unset or stale at levels 1
        # and 2.
        (latmo, lderiv, lmix, locond,
         ksaha, ieosnan) = coefft(delts, m, hd, hha, hhb, hhc, hl, hmax, hp, hpp, hr,
                                  hs, hs1, hs2, ht, htt, hcomp, lc, tlumx, latmo,
                                  lderiv, lmix, locond, ksaha, fp, ft,
                                  hkerot, hkerot0, jenv, teffl, cmixl, 0)
        # The equation of state gave a NaN at shell IEOSNAN (COEFFT): the iteration ends as failed, so that MAIN
        # retries the step (the step retry).
        if ieosnan > 0:
            io.write(io.ishort, _nan(f" -----EQUATION OF STATE GAVE NaN AT SHELL{io.iw(ieosnan, 6)}  LOG P"
                                     f"{hp[ieosnan]:10.5f}  LOG T{ht[ieosnan]:10.5f}"))  # format 96
            large = True
            return (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
                    latmo, lderiv, lmix, locond, itdone)
        # A network or opacity family of the user's could not evaluate shell -IEOSNAN (never YREC's own): the same.
        if ieosnan < 0:
            io.write(io.ishort, f" -----USER FAMILY FAILED AT SHELL{io.iw(-ieosnan, 6)}  LOG RHO"
                                f"{hd[-ieosnan]:10.5f}  LOG T{ht[-ieosnan]:10.5f}")
            large = True
            return (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
                    latmo, lderiv, lmix, locond, itdone)

        # Renormalize TLUMX (not during the helium flash) (Fortran lines
        # 192–201).
        thl = (tlumx[1] + tlumx[2] + tlumx[3] + tlumx[4] + tlumx[5]
               + tlumx[6] + tlumx[7] + tlumx[8])
        if not nml.lkuthe and thl > 0.0:
            temp = hl[m] / thl
            for j in range(1, 9):
                tlumx[j] = tlumx[j] * temp

        # Residuals of the P and T equations (not the boundary equations)
        # (Fortran lines 202–214).
        # Question (see the page): converged without solving.
        if iter_ > 1:
            if (hmax[1] <= nml.htoler[5, 1] and hmax[2] <= nml.htoler[5, 2]
                    and hmax[3] <= nml.htoler[5, 1]
                    and hmax[4] <= nml.htoler[5, 2]):
                io.write(io.ishort, " R.H.S. BELOW TOLERANCES--P"
                         f"{_e(hmax[1], 9, 2)}  T {_e(hmax[2], 9, 2)}"
                         f"  R {_e(hmax[3], 9, 2)}  L {_e(hmax[4], 9, 2)}")  # format 20
                io.write(io.ishort, f"{'':10}MODEL CONVERGED AFTER "
                         f"{itdone + 1:4d}  ITERATIONS")  # format 75
                lfini = True
                return (lfini, large, lnew, lreset, lsbc, ftri, istore, bl,
                        teffl, latmo, lderiv, lmix, locond, itdone)

        # Henyey coefficients for the surface, from the envelope fit
        # (Fortran lines 215–222).
        hsrf[1] = -cfenv[1]
        hsrf[2] = -cfenv[2]
        hsrf[3] = cfenv[1] * hp[m] + cfenv[2] * ht[m] + cfenv[3] - hr[m]
        temp = constants_mod.cln * hl[m]
        hsrf[4] = -temp * cfenv[4]
        hsrf[5] = -temp * cfenv[5]
        hsrf[6] = temp * (cfenv[4] * hp[m] + cfenv[5] * ht[m] + cfenv[6] - bl)

        # Back solution for the corrections (Fortran lines 223–224).
        hsolve(m, hha, hhb, hsrf)

        # Largest corrections, and where (Fortran lines 225–253).
        if accel.USE_NUMBA:
            _crrect_largest_nb(m, hhb, hl, hmax, nhmax)
        else:
            crrect_largest(m, hhb, hl, hmax, nhmax)
        hlmax = hmax[4]

        # Converged below HTOLER(.,1); too large above HTOLER(.,2) (Fortran
        # lines 254–264).
        lfini = (hmax[1] < nml.htoler[1, 1] and hmax[2] < nml.htoler[2, 1]
                 and hmax[3] < nml.htoler[3, 1]
                 and hmax[4] < nml.htoler[4, 1])
        large = (hmax[1] > nml.htoler[1, 2] or hmax[2] > nml.htoler[2, 2]
                 or hmax[3] > nml.htoler[3, 2] or hmax[4] > nml.htoler[4, 2])
        for j in range(1, 5):
            ij = nhmax[j]
            hmax[j] = hhb[j, ij]

        # The damping, raised each iteration; in the helium flash, by the
        # size of the L correction (Fortran lines 265–271).
        if nml.fcorr0 > 0.0:
            ctol_mod.fcorr = min(1.0, ctol_mod.fcorr + nml.fcorri)
        fact = ctol_mod.fcorr
        if nml.lkuthe:
            if hlmax <= HLMAX_KUTHE[0]:
                fact = FACT_KUTHE[0]
            if hlmax <= HLMAX_KUTHE[1]:
                fact = FACT_KUTHE[1]

        # The corrections printed; stop if too large (Fortran lines
        # 272–292).
        tlumh = tlumx[1] + tlumx[2] + tlumx[3] + tlumx[4]
        tlumhe = tlumx[5] + tlumx[8]
        if nml.lcorr:
            io.write(io.ishort, _nan(f" DEL-L/L  {_l(lfini):>2}{_e(hmax[4], 12, 4)}"
                                     f"{_e(nml.htoler[4, 1], 12, 4)}{'':5}{nhmax[4]:5d}"))  # fmt 60
            io.write(io.ishort, _nan(" CORR"
                     f"{nhmax[1]:5d}P{_e(hmax[1], 9, 2)}{nhmax[2]:5d}T{_e(hmax[2], 9, 2)}"
                     f"{nhmax[3]:5d}R{_e(hmax[3], 9, 2)}{nhmax[4]:5d}L{_e(hmax[4], 9, 2)}"
                     f"  F={fact:5.3f}  E-HY{_e(tlumh, 10, 3)} HE{_e(tlumhe, 10, 3)}"
                     f" NU{_e(tlumx[6], 10, 3)} G{_e(tlumx[7], 10, 3)}"))  # format 70
            if lfini:
                io.write(io.ishort, f"{'':10}MODEL CONVERGED AFTER "
                         f"{itdone + 1:4d}  ITERATIONS")  # format 75
        if large:
            io.write(io.iowr, " -----CORRECTIONS EXCEEDED TOLERANCES")
            io.write(io.ishort, " -----CORRECTIONS EXCEEDED TOLERANCES")
            return (lfini, large, lnew, lreset, lsbc, ftri, istore, bl,
                    teffl, latmo, lderiv, lmix, locond, itdone)

        # Apply the corrections, damped by fact (Fortran lines 293–303).
        if accel.USE_NUMBA:
            _crrect_apply_nb(m, fact, hhb, hp, hpp, ht, htt, hr, hl)
        else:
            crrect_apply(m, fact, hhb, hp, hpp, ht, htt, hr, hl)

        # The new log L and log Teff, and the rotation (Fortran lines
        # 304–319).
        bl = _log10(hl[m])
        teffl = cfenv[7] * hp[m] + cfenv[8] * ht[m] + cfenv[9]
        if nml.lrot:
            # The convective flags LCZO from OVROT, stored by HPOINT (or
            # STARIN, for the starting model) (MHP via Claude, 10/29/26).
            getrot(hd, hjm, hr, hs, hs2, oldmod_mod.lczo, m, eta2, hi, omega,
                   qiw, r0)
            fpft(hd, hr, hs, m, omega, eta2, fp, ft, hg, r0)
            hkerot[1:m + 1] = 0.5 * omega[1:m + 1] * (hjm[1:m + 1] * hs2[1:m + 1])

        # Fortran lines 320–322.
        itdone = itdone + 1
        if lfini:
            break
    return (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
            latmo, lderiv, lmix, locond, itdone)


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def crrect_largest(m: int, hhb: np.ndarray, hl: np.ndarray, hmax: np.ndarray, nhmax: np.ndarray) -> None:
    """The largest corrections, and where (Fortran lines 225–253; loops 30 and 40).

    Parameters
    ----------
    m : int
        The number of shells.
    hhb : np.ndarray, shape: `(5, JSON + 1)`, dtype: ``float64``
        The corrections, hhb[1..4, i].
    hl : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The luminosity (the L correction is taken relative to it where that is smaller).
    hmax : np.ndarray, shape: `(5,)`, dtype: ``float64``
        Set in place: the largest correction of each variable, hmax[1..4].
    nhmax : np.ndarray, shape: `(5,)`, dtype: ``int``
        Set in place: where each is, nhmax[1..4] (the last shell on ties).

    """
    # Loop 30: start at the centre.
    for j in range(1, 5):
        hmax[j] = abs(hhb[j, 1])
        nhmax[j] = 1
    # Loop 40: outward.
    for i in range(2, m + 1):
        test = abs(hhb[1, i])
        if hmax[1] <= test:
            hmax[1] = test
            nhmax[1] = i
        test = abs(hhb[2, i])
        if hmax[2] <= test:
            hmax[2] = test
            nhmax[2] = i
        test = abs(hhb[3, i])
        if hmax[3] <= test:
            hmax[3] = test
            nhmax[3] = i
        # Question (see the page): the mixed absolute/relative L test.
        test = min(abs(hhb[4, i]), abs(hhb[4, i] / hl[i]))
        if hmax[4] <= test:
            hmax[4] = test
            nhmax[4] = i


def crrect_apply(m: int, fact: float, hhb: np.ndarray, hp: np.ndarray, hpp: np.ndarray, ht: np.ndarray,
                 htt: np.ndarray, hr: np.ndarray, hl: np.ndarray) -> None:
    """The corrections applied, damped by fact (Fortran lines 293–303; loop 90).

    Parameters
    ----------
    m : int
        The number of shells.
    fact : float
        The damping factor.
    hhb : np.ndarray, shape: `(5, JSON + 1)`, dtype: ``float64``
        The corrections, hhb[1..4, i] (log P, log T, log r, L).
    hp, hpp, ht, htt, hr, hl : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        Changed in place: log P (twice), log T (twice), log r, and L.

    """
    for i in range(1, m + 1):
        temp = fact * hhb[1, i]
        hp[i] = hp[i] + temp
        hpp[i] = hpp[i] + temp
        temp = fact * hhb[2, i]
        ht[i] = ht[i] + temp
        htt[i] = htt[i] + temp
        hr[i] = hr[i] + fact * hhb[3, i]
        hl[i] = hl[i] + fact * hhb[4, i]


_crrect_largest_nb = accel.njit(crrect_largest)
_crrect_apply_nb = accel.njit(crrect_apply)
