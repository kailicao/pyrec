"""Python version of liburn.f (YREC development, 7be4133).

Functions
---------
liburn_mass_sums : Mass-weighted sums over the convection zone (loops 65, 68, and 70), and its kernel.
liburn : The routine (LIBURN).
safedivexp : KC's guard, numerator / exp(exponent) or 0 (SAFEDIVEXP).
exp_ieee : The Fortran's EXP, +Inf past overflow where math.exp raises.

Kernels (in plain Python, liburn's loops took about 0.8 s of the solar run), used by
liburn when accel.USE_NUMBA, the same operations as its plain code:

_converged_nb : _converged compiled from the same source.
_liburn_interior_nb : The radiative interior, shell by shell (loop 50); its convergence failures returned for the
    plain code to write.
_liburn_zone_nb : The convection zone's substeps and extrapolation (loop 120) without accretion.

Constants
---------
NSTEPE : The numbers of substeps tried (DATA).
YTOL : The relative tolerances (DATA).
NTRY : The number of substep sequences tried (loops 40 and 120).

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.network import deuter_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.convection import liov_mod
from pyrec._translated.rotation import mdphy_mod
from pyrec._translated.network import newrat_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod
from pyrec._translated.network import oldrat_mod
from pyrec._translated.network import prevcz_mod
from pyrec._translated.solver import scrtch_mod
from pyrec._translated.atmosphere import ratext as ratext_m
from pyrec._translated.atmosphere.ratext import ratext

# DATA: the numbers of substeps tried, and the relative tolerances
# (Fortran lines 93–94).
# Tuples, so that the kernels read them as constants.
NSTEPE = (0, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)
YTOL = (0.0, 1.0e-6, 1.0e-6, 1.0e-6)
NTRY = 11


def _converged(yest: np.ndarray, yerr: np.ndarray) -> bool:
    """Loops 30 and 110: relative errors of the extrapolation within YTOL
    (Fortran lines 257–263 and 472–478).

    Abundances below 1e-24 are not tested. ``yerr`` is made relative in
    place, as in the Fortran.

    """

    ldone = True
    for k2 in range(1, 4):
        if yest[k2] < 1.0e-24:
            continue
        yerr[k2] = abs(yerr[k2] / yest[k2])
        if yerr[k2] > YTOL[k2]:
            ldone = False
    return ldone


_converged_nb = accel.njit(_converged, _nrt=False)


def liburn_mass_sums(a: np.ndarray, b: np.ndarray, c: np.ndarray, hs2: np.ndarray, first: int,
                     m: int) -> tuple[float, float, float, float]:
    """The mass-weighted sums of three quantities over shells first..m, and the mass, each summed in the shells'
    order (loops 65, 68, and 70, Fortran lines 297–311, 312–333, and 344–372).

    Parameters
    ----------
    a, b, c : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The quantities (abundances or rates).
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    first, m : int
        The first and last shells.

    Returns
    -------
    sa, sb, sc, sm : float
        The sums of a hs2, b hs2, c hs2, and hs2.

    """
    sa = 0.0
    sb = 0.0
    sc = 0.0
    sm = 0.0
    for i in range(first, m + 1):
        sa = sa + a[i] * hs2[i]
        sb = sb + b[i] * hs2[i]
        sc = sc + c[i] * hs2[i]
        sm = sm + hs2[i]
    return sa, sb, sc, sm


_liburn_mass_sums_nb = accel.njit(liburn_mass_sums, _nrt=False)


def _write_911(i: int, yerr: np.ndarray) -> None:
    """Format 911: convergence failure of the extrapolation (Fortran lines
    274–276 and 487).

    """

    iounits_mod.write(iounits_mod.ishort,
                      f" ***LIBURN CONVERGENCE FAILURE IN SHELL {i:4d}ERRORS ")
    iounits_mod.write(iounits_mod.ishort,
                      "".join(f"{yerr[k2]:10.3E}" for k2 in range(1, 4)))


def liburn(delts: float, hcomp: np.ndarray, hr: np.ndarray, hs1: np.ndarray, hs2: np.ndarray, ht: np.ndarray,
           jnenv: int, jnenv0: int, m: int) -> None:
    """Burn Li6, Li7 and Be9 over one time step (non-rotating mixing).

    The radiative interior is burned shell by shell and the surface
    convection zone as one mixed reservoir, the rates interpolated in their
    logs between the start (``oldrat_mod``) and end (``newrat_mod``) of the
    step, with substeps and rational extrapolation (RATEXT) to zero step
    size. Points left behind by a retreating zone are burned once with a
    blended rate.

    Translates: liburn.f#LIBURN (7be4133)

    Parameters
    ----------
    delts : float
        The time step (main.f passes seconds; see the page's question on
        the comments' units).
    hcomp : ndarray, shape (16, JSON + 1)
        Composition; rows 13, 14, 15 (Li6, Li7, Be9) updated in place.
    hr : ndarray
        log r at each point.
    hs1, hs2 : ndarray
        Mass inside each point, and each point's mass (g). ``hs2[jenv]``
        is changed and restored.
    ht : ndarray
        log T at each point.
    jnenv, jnenv0 : int
        The base of the surface convection zone at the end and the start
        of the step.
    m : int
        Number of points.

    Also changes ``newrat_mod`` (the bottom point's rates, a suspected
    bug on the page) and
    ``prevcz_mod`` (``rbase0``, ``bli6old``, ``bli7old``, ``bbe9old``,
    ``lbliold``, ``jenvos``). Nothing is returned.

    """

    # Module data (Fortran lines 12–45).
    json = dimensions_mod.json
    cln = constants_mod.cln
    rli6 = newrat_mod.rli6
    rli7 = newrat_mod.rli7
    rbe9 = newrat_mod.rbe9
    rli60 = oldrat_mod.rli60
    rli70 = oldrat_mod.rli70
    rbe90 = oldrat_mod.rbe90
    hro = oldmod_mod.hro
    sdel = scrtch_mod.sdel

    # Local arrays (Fortran lines 89–96). SAVE in the Fortran: no local is
    # read before it is set in a call.
    hsav = np.zeros((4, json + 1))
    ratli6 = np.zeros(json + 1)
    ratli7 = np.zeros(json + 1)
    ratbe9 = np.zeros(json + 1)
    yest = np.zeros(4)
    yerr = np.zeros(4)
    yext = np.zeros(4)
    fail_i = np.zeros(json + 1, dtype=np.int64)  # the kernel's convergence failures: shells, and their errors
    fail_err = np.zeros((json + 1, 4))
    fx = 0.0

    sums = _liburn_mass_sums_nb if accel.USE_NUMBA else liburn_mass_sums

    # Save the original abundances (loop 10, Fortran lines 107–112), as one copy.
    hsav[1:4, 1:m + 1] = hcomp[13:16, 1:m + 1]

    # The base of the convection zone: the offset fx (in zones) where
    # del_ad - del_rad crosses zero, between jnenv - 1 and jnenv (Fortran
    # lines 113–189).
    if 1 < jnenv < m:
        if nmlpar_mod.lrot and nmlpar_mod.linstb:
            ddj = mdphy_mod.delam[jnenv] - mdphy_mod.delrm[jnenv]
            ddjm1 = mdphy_mod.delam[jnenv - 1] - mdphy_mod.delrm[jnenv - 1]
        else:
            ddj = sdel[3, jnenv] - sdel[1, jnenv]
            ddjm1 = sdel[3, jnenv - 1] - sdel[1, jnenv - 1]
        fx = max(-0.5, 0.5 - ddjm1 / (ddjm1 - ddj))
        fx = min(0.5, fx)
        if not nmlpar_mod.lovste:
            jenv = jnenv
            jenv0 = jnenv0
        else:
            # Envelope overshoot: move both bases down by PSCAL0, PSCAL1;
            # the start of the step (Fortran lines 137–161).
            if prevcz_mod.rbase0 == 0.0:
                # The radius below shell 1 is zero (the centre).
                if jnenv0 > 1:
                    prevcz_mod.rbase0 = 0.5 * (math.exp(cln * hro[jnenv0])
                                               + math.exp(cln * hro[jnenv0 - 1]))
                else:
                    prevcz_mod.rbase0 = 0.5 * math.exp(cln * hro[1])
                ros = prevcz_mod.rbase0 - liov_mod.pscal0
                jenv0 = 1
                for j in range(jnenv0 - 1, 0, -1):
                    r = math.exp(cln * hro[j])
                    if r < ros:
                        jenv0 = j + 1
                        break  # to label 11
            else:
                jenv0 = prevcz_mod.jenvos

            # The end of the step, from the true base (Fortran lines
            # 162–183).
            dr = math.exp(cln * hr[jnenv]) - math.exp(cln * hr[jnenv - 1])
            rbase = (0.5 * (math.exp(cln * hr[jnenv])
                            + math.exp(cln * hr[jnenv - 1])) - fx * dr)
            prevcz_mod.rbase0 = rbase
            ros = rbase - liov_mod.pscal1
            jenv = 1
            for j in range(jnenv - 1, 0, -1):
                r = math.exp(cln * hr[j])
                if r < ros:
                    jenv = j + 1
                    dr = math.exp(cln * hr[j + 1]) - r
                    fx = 0.5 - ((ros - r) / dr)
                    fx = max(-0.5, fx)
                    fx = min(0.5, fx)
                    break  # to label 12
    else:
        jenv = jnenv
        jenv0 = jnenv0
    prevcz_mod.jenvos = jenv

    # The radiative interior, below both bases (loop 50, Fortran lines
    # 190–286).
    minj = min(jenv, jenv0)
    maxj = max(jenv, jenv0)
    if accel.USE_NUMBA:
        # The kernel; its convergence failures (format 911) written after it, in order (nothing else is written
        # in between).
        nfail = _liburn_interior_nb(delts, minj, hcomp, ht, hsav, rli6, rli7, rbe9, rli60, rli70, rbe90, ratli6,
                                    ratli7, ratbe9, yest, yerr, yext, ratext_m.x, ratext_m.d, ratext_m.fx, fail_i,
                                    fail_err)
        for f in range(nfail):
            _write_911(int(fail_i[f]), fail_err[f])
    else:
        for i in range(1, minj):
            # Question (see the page): leaves the loop, not the point.
            if rbe9[i] <= 1.0e-32 or rbe90[i] <= 1.0e-32:
                break  # to label 60
            if (hcomp[13, i] < 1.0e-24 and hcomp[14, i] < 1.0e-24
                    and hcomp[15, i] < 1.0e-24):
                continue
            if ht[i] > 7.0:
                hcomp[13, i] = 0.0
                hcomp[14, i] = 0.0
                hcomp[15, i] = 0.0
                continue

            # Substeps of 1/2, 1/4, ... 1/96 of the step, extrapolated to zero
            # (loop 40, Fortran lines 203–271).
            ldone = False
            for j in range(1, NTRY + 1):  # loop 40
                frac = 1.0 / float(NSTEPE[j])
                dt = frac * delts
                hcomp[13, i] = hsav[1, i]
                hcomp[14, i] = hsav[2, i]
                hcomp[15, i] = hsav[3, i]

                # log rates, started half a substep before the step (Fortran
                # lines 214–220).
                tli6 = (math.log(rli60[i])
                        - 0.5 * frac * (math.log(rli6[i]) - math.log(rli60[i])))
                tli7 = (math.log(rli70[i])
                        - 0.5 * frac * (math.log(rli7[i]) - math.log(rli70[i])))
                tbe9 = (math.log(rbe90[i])
                        - 0.5 * frac * (math.log(rbe9[i]) - math.log(rbe90[i])))

                # Burn, the rates rising linearly in their logs (loop 20,
                # Fortran lines 221–247).
                for k in range(1, NSTEPE[j] + 1):  # loop 20
                    tli6 = tli6 + frac * (math.log(rli6[i]) - math.log(rli60[i]))
                    tli7 = tli7 + frac * (math.log(rli7[i]) - math.log(rli70[i]))
                    tbe9 = tbe9 + frac * (math.log(rbe9[i]) - math.log(rbe90[i]))
                    ratli6[i] = dt * math.exp(tli6)
                    ratli7[i] = dt * math.exp(tli7)
                    ratbe9[i] = dt * math.exp(tbe9)
                    if ratli6[i] < 3.0e1:
                        hcomp[13, i] = hcomp[13, i] / math.exp(ratli6[i])
                    else:
                        hcomp[13, i] = 0.0
                    if ratli7[i] < 3.0e1:
                        hcomp[14, i] = hcomp[14, i] / math.exp(ratli7[i])
                    else:
                        hcomp[14, i] = 0.0
                    if ratbe9[i] < 3.0e1:
                        hcomp[15, i] = hcomp[15, i] / math.exp(ratbe9[i])
                    else:
                        hcomp[15, i] = 0.0

                # Extrapolate to zero step and test (Fortran lines 248–270).
                yest[1] = hcomp[13, i]
                yest[2] = hcomp[14, i]
                yest[3] = hcomp[15, i]
                xest = frac * frac
                ratext(j, xest, yest, yext, yerr, 3, 7)
                if j > 1:
                    ldone = _converged(yest, yerr)
                    if ldone:
                        break  # to label 45

            # Convergence failure (Fortran lines 272–276); label 45, the new
            # abundances (Fortran lines 277–284).
            if not ldone:
                _write_911(i, yerr)
            hcomp[13, i] = yext[1]
            if hcomp[13, i] < 1.0e-24:
                hcomp[13, i] = 0.0
            hcomp[14, i] = yext[2]
            if hcomp[14, i] < 1.0e-24:
                hcomp[14, i] = 0.0
            hcomp[15, i] = yext[3]
            if hcomp[15, i] < 1.0e-24:
                hcomp[15, i] = 0.0

    # label 60: the convection zone; skipped if it does not burn (Fortran
    # lines 286–296).
    if rbe90[jenv0] <= 1.0e-32 or rbe9[jenv] <= 1.0e-32:
        prevcz_mod.lbliold = False
        return  # label 200

    # Mean abundances over the zone at the start of the step (loop 65,
    # Fortran lines 297–311).
    fli60, fli70, fbe90, fm0 = sums(hcomp[13], hcomp[14], hcomp[15], hs2, jenv0, m)
    fli60 = fli60 / fm0
    fli70 = fli70 / fm0
    fbe90 = fbe90 / fm0

    # log of the zone's mean start rates, or the previous step's end ones
    # (Fortran lines 312–333).
    if not prevcz_mod.lbliold:
        bli60, bli70, bbe90, _ = sums(rli60, rli70, rbe90, hs2, jenv0, m)  # loop 68
        bli60 = math.log(bli60 / fm0)
        bli70 = math.log(bli70 / fm0)
        bbe90 = math.log(bbe90 / fm0)
    else:
        bli60 = prevcz_mod.bli6old
        bli70 = prevcz_mod.bli7old
        bbe90 = prevcz_mod.bbe9old

    # The bottom point's mass and rates adjusted for the offset fx
    # (Fortran lines 334–343).
    # Suspected bug (see the page): the rates are not restored afterwards.
    hs2sav = hs2[jenv]
    if 1 < jenv < m:
        hs2[jenv] = hs2[jenv] + fx * (hs1[jenv] - hs1[jenv - 1])
        rli6[jenv] = rli6[jenv] + 0.5 * fx * (rli6[jenv - 1] - rli6[jenv])
        rli7[jenv] = rli7[jenv] + 0.5 * fx * (rli7[jenv - 1] - rli7[jenv])
        rbe9[jenv] = rbe9[jenv] + 0.5 * fx * (rbe9[jenv - 1] - rbe9[jenv])

    # Mean abundances and rates over the zone at the end, then the mass
    # restored (loop 70, Fortran lines 344–372).
    # Each sum runs over the shells in order, as in the Fortran's loop (its seven sums are independent).
    bli6, bli7, bbe9, _ = sums(rli6, rli7, rbe9, hs2, jenv, m)
    fli6, fli7, fbe9, fm = sums(hcomp[13], hcomp[14], hcomp[15], hs2, jenv, m)
    fli6 = fli6 / fm
    fli7 = fli7 / fm
    fbe9 = fbe9 / fm
    bli6 = math.log(bli6 / fm)
    bli7 = math.log(bli7 / fm)
    bbe9 = math.log(bbe9 / fm)
    hs2[jenv] = hs2sav

    # A deepened zone starts from the end-of-step mean (Fortran lines
    # 373–379).
    if jenv < jenv0:
        fli60 = fli6
        fli70 = fli7
        fbe90 = fbe9

    # Substeps and extrapolation for the zone (loop 120, Fortran lines
    # 380–484).
    ldone = False
    if accel.USE_NUMBA and not (nmlpar_mod.lmdot and nmlpar_mod.dmdt0 > 0.0):
        # The kernel, where no matter is accreted (accretion prints a line each substep: plain code).
        ldone = _liburn_zone_nb(delts, fli60, fli70, fbe90, bli60, bli70, bbe90, bli6, bli7, bbe9, yest, yerr, yext,
                                ratext_m.x, ratext_m.d, ratext_m.fx)
    else:
        for j in range(1, NTRY + 1):  # loop 120
            frac = 1.0 / float(NSTEPE[j])
            dt = frac * delts
            fli6 = fli60
            fli7 = fli70
            fbe9 = fbe90
            czli6 = bli60 - 0.5 * frac * (bli6 - bli60)
            czli7 = bli70 - 0.5 * frac * (bli7 - bli70)
            czbe9 = bbe90 - 0.5 * frac * (bbe9 - bbe90)

            # Accretion: material of composition COMPACC added each substep
            # (Fortran lines 396–408).
            if nmlpar_mod.lmdot and nmlpar_mod.dmdt0 > 0.0:
                ldoacc = True
                fli6a = 0.0
                fli7a = 0.0
                fbe9a = 0.0
            else:
                ldoacc = False

            # Burn in substeps (loop 100, Fortran lines 409–448).
            for k in range(1, NSTEPE[j] + 1):  # loop 100
                czli6 = czli6 + frac * (bli6 - bli60)
                czli7 = czli7 + frac * (bli7 - bli70)
                czbe9 = czbe9 + frac * (bbe9 - bbe90)
                dli6 = dt * math.exp(czli6)
                dli7 = dt * math.exp(czli7)
                dbe9 = dt * math.exp(czbe9)
                if dli6 < 3.0e1 and fli6 > 1.0e-24:
                    fli6 = fli6 / math.exp(dli6)
                else:
                    fli6 = 0.0
                if fli6 < 1.0e-24:
                    fli6 = 0.0
                if dli7 < 3.0e1 and fli7 > 1.0e-24:
                    fli7 = fli7 / math.exp(dli7)
                else:
                    fli7 = 0.0
                if fli7 < 1.0e-24:
                    fli7 = 0.0
                if dbe9 < 3.0e1 and fbe9 > 1.0e-24:
                    fbe9 = fbe9 / math.exp(dbe9)
                else:
                    fbe9 = 0.0
                if fbe9 < 1.0e-24:
                    fbe9 = 0.0
                if ldoacc:
                    # Accreted material burns half a substep on arrival (Fortran
                    # lines 435–447). Unguarded in the Fortran: EXP's
                    # overflow gives +Inf and a zero quotient (exp_ieee).
                    fli6add = nmlpar_mod.compacc[13] * frac / exp_ieee(0.5 * dli6)
                    fli6a = fli6a / exp_ieee(dli6) + fli6add
                    fli7add = nmlpar_mod.compacc[14] * frac / exp_ieee(0.5 * dli7)
                    fli7a = fli7a / exp_ieee(dli7) + fli7add
                    fbe9add = nmlpar_mod.compacc[15] * frac / exp_ieee(0.5 * dbe9)
                    fbe9a = fbe9a / exp_ieee(dbe9) + fbe9add

            # Mass-weighted mean with the accreted matter (Fortran lines
            # 449–461).
            if ldoacc:
                fmassacc = deuter_mod.fmassacc
                print("".join(f"{v:12.3E}" for v in (fli60, fli6, fli6a, fli70,
                                                      fli7, fli7a, fmassacc)))
                fli6 = (fli6 * fm + fli6a * fmassacc) / (fm + fmassacc)
                fli7 = (fli7 * fm + fli7a * fmassacc) / (fm + fmassacc)
                fbe9 = (fbe9 * fm + fbe9a * fmassacc) / (fm + fmassacc)

            # Extrapolate to zero step and test (Fortran lines 462–483).
            yest[1] = fli6
            yest[2] = fli7
            yest[3] = fbe9
            xest = frac * frac
            ratext(j, xest, yest, yext, yerr, 3, 7)
            if j > 1:
                ldone = _converged(yest, yerr)
                if ldone:
                    break  # to label 125

    # Convergence failure (Fortran lines 485–487); label 125, the new
    # abundances (Fortran lines 488–495).
    if not ldone:
        _write_911(jenv, yerr)
    fli6 = yext[1]
    if fli6 < 1.0e-24:
        fli6 = 0.0
    fli7 = yext[2]
    if fli7 < 1.0e-24:
        fli7 = 0.0
    fbe9 = yext[3]
    if fbe9 < 1.0e-24:
        fbe9 = 0.0

    # The zone's new abundances (loop 130, Fortran lines 496–500).
    # Suspected bug (see the page): from maxj, so points newly in a
    # deepened zone keep their old abundances.
    for i in range(maxj, m + 1):  # loop 130
        hcomp[13, i] = fli6
        hcomp[14, i] = fli7
        hcomp[15, i] = fbe9

    # The end rates, for the start of the next step (Fortran lines
    # 501–505).
    prevcz_mod.bli6old = bli6
    prevcz_mod.bli7old = bli7
    prevcz_mod.bbe9old = bbe9
    prevcz_mod.lbliold = True

    # The region left by a retreating zone: burned once, blended rate
    # (Fortran lines 506–540).
    if jenv <= jenv0:
        return  # label 200
    if jenv0 > 1:
        hsbeg = 0.5 * (hs1[jenv0] + hs1[jenv0 - 1])
    else:
        hsbeg = 0.0
    hsend = 0.5 * (hs1[jenv] + hs1[jenv - 1])
    # Suspected bug (see the page): dmass < 0 here, so frad lies in (-1, 0),
    # and the weights are the other way round from the comment.
    dmass = hsbeg - hsend
    for i in range(jenv0, jenv):  # loop 140
        if rbe9[i] <= 1.0e-32:
            break  # to label 145
        frad = (hs1[i] - hsbeg) / dmass
        dli6 = delts * math.exp(frad * math.log(rli6[i]) + (1.0 - frad) * bli60)
        dli7 = delts * math.exp(frad * math.log(rli7[i]) + (1.0 - frad) * bli70)
        dbe9 = delts * math.exp(frad * math.log(rbe9[i]) + (1.0 - frad) * bbe90)
        hcomp[13, i] = safedivexp(hcomp[13, i], dli6)
        if hcomp[13, i] < 1.0e-24:
            hcomp[13, i] = 0.0
        hcomp[14, i] = safedivexp(hcomp[14, i], dli7)
        if hcomp[14, i] < 1.0e-24:
            hcomp[14, i] = 0.0
        # Suspected bug (see the page): Be9 is not guarded by SAFEDIVEXP.
        # Fortran line 537: past about 709.78 EXP overflows to +Inf and the
        # quotient is 0 (IEEE; the release build traps nothing), where
        # math.exp would raise OverflowError: found by the test suite's
        # Test_m0p3feh+0p0GS98_base_TAMS at model 2168.
        hcomp[15, i] = hcomp[15, i] / exp_ieee(dbe9)
        if hcomp[15, i] < 1.0e-24:
            hcomp[15, i] = 0.0


def safedivexp(numerator: float, exponent: float) -> float:
    """KC's guard (2025-05-31): numerator / exp(exponent), or 0 on overflow.

    Translates: liburn.f#SAFEDIVEXP (7be4133)

    Returns ``numerator``, the Fortran's in-out argument.

    """

    # Fortran lines 554–558. Below about -745 EXP underflows to zero and the
    # Fortran divides by it (IEEE: +-Inf, or NaN for 0/0; the release build
    # traps nothing), where Python would raise ZeroDivisionError: found by
    # the unit test (tests/test_evolution_util.py).
    if exponent < 709.7827:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            numerator = float(np.float64(numerator) / np.float64(math.exp(exponent)))
    else:
        numerator = 0.0
    return numerator


def exp_ieee(x: float) -> float:
    """The Fortran's EXP on a plain-Python path: math.exp, or +Inf where it overflows.

    gfortran's EXP returns +Inf past about 709.78 (IEEE; YREC's release build traps nothing), where math.exp raises
    OverflowError; below the threshold the two agree bit for bit (both glibc's exp). A NaN argument gives NaN, as in
    the Fortran.

    """

    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


@accel.njit(_nrt=False)
def _liburn_interior_nb(delts: float, minj: int, hcomp: np.ndarray, ht: np.ndarray, hsav: np.ndarray,
                        rli6: np.ndarray, rli7: np.ndarray, rbe9: np.ndarray, rli60: np.ndarray, rli70: np.ndarray,
                        rbe90: np.ndarray, ratli6: np.ndarray, ratli7: np.ndarray, ratbe9: np.ndarray,
                        yest: np.ndarray, yerr: np.ndarray, yext: np.ndarray, rx: np.ndarray, rd: np.ndarray,
                        rfx: np.ndarray, fail_i: np.ndarray, fail_err: np.ndarray) -> int:
    """liburn's radiative interior, shells 1..minj - 1 (loop 50, Fortran lines 190–286): the same operations as
    the plain code, ratext's kernel called with its SAVE'd tableau.

    Parameters
    ----------
    delts : float
        The time step.
    minj : int
        The lower of the two zone bases.
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        Composition; rows 13–15 set in place.
    ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        log T.
    hsav : np.ndarray, shape: `(4, JSON + 1)`, dtype: ``float64``
        The abundances at the start (loop 10).
    rli6, rli7, rbe9, rli60, rli70, rbe90 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rates at the end and the start of the step.
    ratli6, ratli7, ratbe9 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        Work arrays (the Fortran's locals), set in place.
    yest, yerr, yext : np.ndarray, shape: `(4,)`, dtype: ``float64``
        ratext's estimate, error, and extrapolation, set in place.
    rx, rd, rfx : np.ndarray
        ratext's SAVE'd tableau (ratext.x, ratext.d, ratext.fx), set in place.
    fail_i : np.ndarray, shape: `(JSON + 1,)`, dtype: ``int64``
        The shells whose extrapolation did not converge, in order, set in place.
    fail_err : np.ndarray, shape: `(JSON + 1, 4)`, dtype: ``float64``
        Their relative errors (yerr at the failure), set in place.

    Returns
    -------
    nfail : int
        The number of convergence failures (format 911 lines for the plain code to write).

    """
    nfail = 0
    for i in range(1, minj):
        # Question (see the page): leaves the loop, not the point.
        if rbe9[i] <= 1.0e-32 or rbe90[i] <= 1.0e-32:
            break  # to label 60
        if (hcomp[13, i] < 1.0e-24 and hcomp[14, i] < 1.0e-24
                and hcomp[15, i] < 1.0e-24):
            continue
        if ht[i] > 7.0:
            hcomp[13, i] = 0.0
            hcomp[14, i] = 0.0
            hcomp[15, i] = 0.0
            continue

        # Substeps of 1/2, 1/4, ... 1/96 of the step, extrapolated to zero (loop 40, Fortran lines 203–271).
        ldone = False
        for j in range(1, NTRY + 1):  # loop 40
            frac = 1.0 / float(NSTEPE[j])
            dt = frac * delts
            hcomp[13, i] = hsav[1, i]
            hcomp[14, i] = hsav[2, i]
            hcomp[15, i] = hsav[3, i]

            # log rates, started half a substep before the step (Fortran lines 214–220).
            tli6 = (math.log(rli60[i])
                    - 0.5 * frac * (math.log(rli6[i]) - math.log(rli60[i])))
            tli7 = (math.log(rli70[i])
                    - 0.5 * frac * (math.log(rli7[i]) - math.log(rli70[i])))
            tbe9 = (math.log(rbe90[i])
                    - 0.5 * frac * (math.log(rbe9[i]) - math.log(rbe90[i])))

            # Burn, the rates rising linearly in their logs (loop 20, Fortran lines 221–247).
            for k in range(1, NSTEPE[j] + 1):  # loop 20
                tli6 = tli6 + frac * (math.log(rli6[i]) - math.log(rli60[i]))
                tli7 = tli7 + frac * (math.log(rli7[i]) - math.log(rli70[i]))
                tbe9 = tbe9 + frac * (math.log(rbe9[i]) - math.log(rbe90[i]))
                ratli6[i] = dt * math.exp(tli6)
                ratli7[i] = dt * math.exp(tli7)
                ratbe9[i] = dt * math.exp(tbe9)
                if ratli6[i] < 3.0e1:
                    hcomp[13, i] = hcomp[13, i] / math.exp(ratli6[i])
                else:
                    hcomp[13, i] = 0.0
                if ratli7[i] < 3.0e1:
                    hcomp[14, i] = hcomp[14, i] / math.exp(ratli7[i])
                else:
                    hcomp[14, i] = 0.0
                if ratbe9[i] < 3.0e1:
                    hcomp[15, i] = hcomp[15, i] / math.exp(ratbe9[i])
                else:
                    hcomp[15, i] = 0.0

            # Extrapolate to zero step and test (Fortran lines 248–270).
            yest[1] = hcomp[13, i]
            yest[2] = hcomp[14, i]
            yest[3] = hcomp[15, i]
            xest = frac * frac
            ratext_m._ratext_nb(j, xest, yest, yext, yerr, 3, 7, rx, rd, rfx)
            if j > 1:
                ldone = _converged_nb(yest, yerr)
                if ldone:
                    break  # to label 45

        # Convergence failure (Fortran lines 272–276), kept for the plain code; label 45, the new abundances
        # (Fortran lines 277–284).
        if not ldone:
            fail_i[nfail] = i
            for k2 in range(4):
                fail_err[nfail, k2] = yerr[k2]
            nfail += 1
        hcomp[13, i] = yext[1]
        if hcomp[13, i] < 1.0e-24:
            hcomp[13, i] = 0.0
        hcomp[14, i] = yext[2]
        if hcomp[14, i] < 1.0e-24:
            hcomp[14, i] = 0.0
        hcomp[15, i] = yext[3]
        if hcomp[15, i] < 1.0e-24:
            hcomp[15, i] = 0.0
    return nfail


@accel.njit(_nrt=False)
def _liburn_zone_nb(delts: float, fli60: float, fli70: float, fbe90: float, bli60: float, bli70: float,
                    bbe90: float, bli6: float, bli7: float, bbe9: float, yest: np.ndarray, yerr: np.ndarray,
                    yext: np.ndarray, rx: np.ndarray, rd: np.ndarray, rfx: np.ndarray) -> bool:
    """liburn's convection zone, substeps and extrapolation without accretion (loop 120, Fortran lines 380–484,
    LDOACC false): the same operations as the plain code.

    Parameters
    ----------
    delts : float
        The time step.
    fli60, fli70, fbe90 : float
        The zone's mean abundances at the start.
    bli60, bli70, bbe90, bli6, bli7, bbe9 : float
        The logs of the zone's mean rates at the start and the end.
    yest, yerr, yext : np.ndarray, shape: `(4,)`, dtype: ``float64``
        ratext's estimate, error, and extrapolation, set in place (yext holds the result).
    rx, rd, rfx : np.ndarray
        ratext's SAVE'd tableau (ratext.x, ratext.d, ratext.fx), set in place.

    Returns
    -------
    ldone : bool
        Whether the extrapolation converged.

    """
    ldone = False
    for j in range(1, NTRY + 1):  # loop 120
        frac = 1.0 / float(NSTEPE[j])
        dt = frac * delts
        fli6 = fli60
        fli7 = fli70
        fbe9 = fbe90
        czli6 = bli60 - 0.5 * frac * (bli6 - bli60)
        czli7 = bli70 - 0.5 * frac * (bli7 - bli70)
        czbe9 = bbe90 - 0.5 * frac * (bbe9 - bbe90)

        # Burn in substeps (loop 100, Fortran lines 409–448).
        for k in range(1, NSTEPE[j] + 1):  # loop 100
            czli6 = czli6 + frac * (bli6 - bli60)
            czli7 = czli7 + frac * (bli7 - bli70)
            czbe9 = czbe9 + frac * (bbe9 - bbe90)
            dli6 = dt * math.exp(czli6)
            dli7 = dt * math.exp(czli7)
            dbe9 = dt * math.exp(czbe9)
            if dli6 < 3.0e1 and fli6 > 1.0e-24:
                fli6 = fli6 / math.exp(dli6)
            else:
                fli6 = 0.0
            if fli6 < 1.0e-24:
                fli6 = 0.0
            if dli7 < 3.0e1 and fli7 > 1.0e-24:
                fli7 = fli7 / math.exp(dli7)
            else:
                fli7 = 0.0
            if fli7 < 1.0e-24:
                fli7 = 0.0
            if dbe9 < 3.0e1 and fbe9 > 1.0e-24:
                fbe9 = fbe9 / math.exp(dbe9)
            else:
                fbe9 = 0.0
            if fbe9 < 1.0e-24:
                fbe9 = 0.0

        # Extrapolate to zero step and test (Fortran lines 462–483).
        yest[1] = fli6
        yest[2] = fli7
        yest[3] = fbe9
        xest = frac * frac
        ratext_m._ratext_nb(j, xest, yest, yext, yerr, 3, 7, rx, rd, rfx)
        if j > 1:
            ldone = _converged_nb(yest, yerr)
            if ldone:
                break  # to label 125
    return ldone
