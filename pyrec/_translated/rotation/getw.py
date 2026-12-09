"""Python version of getw.f (YREC 7be4133 with its pull requests' fixes): the evolution of
the internal rotation over one model step."""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.mass_loss import disk_mod
from pyrec.support import libmvec
from pyrec._translated.convection import liov_mod
from pyrec._translated.rotation import mdphy_mod
from pyrec._translated.network import newrat_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod
from pyrec._translated.rotation import oldphy_mod
from pyrec._translated.network import oldrat_mod
from pyrec._translated.rotation import oldrot2_mod
from pyrec._translated.rotation import oldrot_mod
from pyrec._translated.mass_loss import ovrtrn_mod
from pyrec._translated.rotation import quadru_mod
from pyrec._translated.rotation import temp_mod
from pyrec._translated.rotation.bursmix import bursmix
from pyrec._translated.convection.convec import convec
from pyrec._translated.rotation.getrot import getrot
from pyrec._translated.mass_loss.gettau import gettau
from pyrec._translated.network.liburn import liburn
from pyrec._translated.network.liburn2 import liburn2
from pyrec._translated.network.lirate88 import lirate88
from pyrec._translated.rotation.midmod import midmod
from pyrec._translated.convection.mixcz import mixcz
from pyrec._translated.mass_loss.mwind import mwind
from pyrec._translated.convection.ovrot import ovrot
from pyrec._translated.rotation.seculr import seculr
from pyrec._translated.rotation.wczimp import wczimp
from pyrec.support import hook as families  # the installed families: PHYSIC's work (hook.profiles)

JSON = dimensions_mod.json

# GETW has SAVE: its local arrays are module-level. HCOMPS (the composition
# at the start of the step, filled by MIDMOD and read by SECULR) is owned
# by GETW.
hcomps = np.zeros((16, JSON + 1))
lcz = np.zeros(JSON + 1, dtype=bool)
hjmsav = np.zeros(JSON + 1)
eta2m = np.zeros(JSON + 1)
hdm = np.zeros(JSON + 1)
hgm = np.zeros(JSON + 1)
him = np.zeros(JSON + 1)
hlm = np.zeros(JSON + 1)
hpm = np.zeros(JSON + 1)
hrm = np.zeros(JSON + 1)
htm = np.zeros(JSON + 1)
lcm = np.zeros(JSON + 1, dtype=bool)
omegam = np.zeros(JSON + 1)
qiwm = np.zeros(JSON + 1)
r0m = np.zeros(JSON + 1)
lczm = np.zeros(JSON + 1, dtype=bool)
cod2 = np.zeros(JSON + 1)
hv = np.zeros(JSON + 1)
mxzone = np.zeros((13, 3), dtype=int)
mxzon0 = np.zeros((13, 3), dtype=int)
mrzone = np.zeros((14, 3), dtype=int)
nrzone = 0
nzone = 0
# OMEGAS, SAVE'd too: SECULR takes it as an argument on every substep, but
# GETW sets it only when the wind is on (Fortran lines 165 and 308), so with
# LJDOT false (or no surface convection zone) the value passed is the one
# left by an earlier call (zero before any). SECULR sets it before reading
# it (seculr.f line 210), so the value passed never changes a result.
omegas = 0.0


def _print_quad(bl: float, hl: np.ndarray, hr: np.ndarray, teffl: float, hstot: float, m: int,
                quad: np.ndarray) -> float:
    """Label 9999: with LPRT0, print the surface quadrupole term (Fortran
    lines 482–492).

    Returns BL, overwritten with log10 HL(M), as CRRECT sets it.

    """

    c = constants_mod
    bl = math.log10(hl[m])
    rl = 0.5 * (bl + c.clsunl - 4.0 * teffl - c.c4pil - c.csigl)
    fx = math.exp(c.cln * 3.0 * (hr[m] - rl))
    qsurf = fx * quad[m]
    psurf = math.exp(c.cln * (c.cgl + hstot - rl))
    print(f" QUAD {qsurf:12.3E} PHIS {psurf:12.3E} 3/2 QUAD/G "
          f"{-1.5 * qsurf / psurf:12.3E}")                 # format 9911
    return bl


def getw(bl: float, delts: float, dwmax: float, fp: np.ndarray, ft: np.ndarray, hcomp: np.ndarray, hd: np.ndarray,
         hjm: np.ndarray, hl: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray, hs1: np.ndarray,
         hs2: np.ndarray, hstot: float, ht: np.ndarray, lc: np.ndarray, ljdot: bool, m: int, smass: float, teffl: float,
         eta2: np.ndarray, hg: np.ndarray, hi: np.ndarray, omega: np.ndarray, qiw: np.ndarray, r0: np.ndarray,
         jenv0: int, cmixl: float, lprt0: bool) -> tuple[float, float, bool, int]:
    """Evolve the angular momentum distribution over one model step.

    Enforces local conservation of angular momentum in radiative regions
    and the rotation law in convective regions; with instabilities
    (LINSTB), solves for the transport of angular momentum and the
    associated mixing in substeps, with the wind loss (LJDOT0) and, with
    LEXCOM, lithium and beryllium burning (Pinsonneault et al. 1989).

    Translates: getw.f#GETW (7be4133 with its pull requests' fixes)

    Parameters
    ----------
    bl : float
        log10 L/Lsun; overwritten when ``lprt0`` is set.
    delts : float
        The model time step (s).
    dwmax : float
        Largest fractional change of Omega in the last step; 0 is replaced
        by DTWIND.
    fp, ft, hcomp, hd, hl, hp, hr, hs, hs1, hs2, ht, lc : arrays
        The model at the end of the step.
    hjm : array
        Specific angular momentum per shell; updated.
    hstot, smass, teffl : float
    ljdot : bool
        Wind on; set to LJDOT0 in the path without instabilities.
    m : int
    eta2, hg, hi, omega, qiw, r0 : arrays
        Rotation quantities; updated.
    jenv0 : int
        Base of the convective envelope at the last burning step.
    cmixl : float
        Mixing-length parameter, passed to PHYSIC and GETTAU.
    lprt0 : bool
        Print the surface quadrupole term.

    Returns
    -------
    bl, dwmax, ljdot, jenv0

    """

    global nrzone, nzone, omegas
    c = constants_mod
    nml = nmlpar_mod
    o2 = oldrot2_mod

    # LBURS is never changed, so BURSMIX and LIBURN2 are unused? (see the
    # page) (Fortran line 140).
    lburs = False

    # The number of species tracked (Fortran lines 143–144).
    nspec = 11
    if nml.lexcom:
        nspec = 15

    # Shells convective for angular momentum (convection plus overshoot)
    # (Fortran lines 158–159).
    nrzone, nzone = ovrot(hcomp, hd, hp, hr, hs, ht, lc, m, lcz, mrzone,
                          mxzone, nrzone, nzone)

    # Disk locking (Fortran lines 161–162).
    lock = False
    if nml.ldisk and disk_mod.sage <= nml.tdisk:
        lock = True

    # Without instabilities: solid-body option and Omega from j (Fortran
    # lines 163–176).
    if not nml.linstb:
        omegas = omega[m]
        if nml.lsolid or nml.impjmod == 1:
            lcz[1:m + 1] = True
        getrot(hd, hjm, hr, hs, hs2, lcz, m, eta2, hi, omega, qiw, r0)

        # The wind over the whole step, from the surface convection zone
        # (or the whole star) (Fortran lines 181–217).
        if not lock and nml.ljdot0 and lc[m]:
            hicz = 0.0
            if nml.lsolid or nml.impjmod == 1:
                imax = 1
            else:
                imax = mxzone[nzone, 1]
            for i in range(imax, m + 1):
                hicz = hicz + hi[i]
            hstop = math.exp(c.cln * hstot)
            if imax > 1:
                hsbot = 0.5 * (hs1[imax] + hs1[imax - 1])
            else:
                hsbot = 0.0
            ljdot = nml.ljdot0
            # Timestep-average loss rate.
            ovrtrn_mod.fracstep = 0.5
            mwind(bl, delts, hsbot, hstop, imax, m, ljdot, omegas,
                  smass, teffl, hicz, hjm)
            iend = m
            wczimp(hd, hjm, hr, hs, hs2, imax, iend, eta2, hi, omega,
                   qiw, r0, m)

        # GOTO 9999 (Fortran line 218).
        if lprt0:
            bl = _print_quad(bl, hl, hr, teffl, hstot, m, quadru_mod.quad)
        return bl, dwmax, ljdot, jenv0

    # Omega from j, and the exit without instabilities or without a step
    # (Fortran lines 223–225).
    getrot(hd, hjm, hr, hs, hs2, lcz, m, eta2, hi, omega, qiw, r0)
    lskip = not nml.linstb and not ljdot
    if lskip or delts <= 0.0:
        if lprt0:
            bl = _print_quad(bl, hl, hr, teffl, hstot, m, quadru_mod.quad)
        return bl, dwmax, ljdot, jenv0

    # The number of diffusion substeps (Fortran lines 228–235).
    if dwmax == 0.0:
        dwmax = nml.dtwind
    nstep = int(dwmax / nml.dtdif)
    if math.fmod(dwmax, nml.dtdif) != 0.0:
        nstep = nstep + 1
    nstep2 = int(nml.dtwind / nml.dtdif)
    if math.fmod(nml.dtwind, nml.dtdif) != 0.0:
        nstep2 = nstep2 + 1
    nstep = min(nstep, nstep2)
    dt = delts / float(nstep)

    # Physics and the overturn time, once per step; ENVR, GETTAU's RBCZ,
    # is never read: unused? (see the page) (Fortran lines 240–244).
    # PHYSIC, by the installed EOS, opacity, and convection families (hook.profiles; PYREC_FAMILIES=0: physic).
    families.profiles(fp, ft, hcomp, hd, hg, hl, hp, hr, hs, ht, lc, m, teffl, cmixl)
    envr = 0.0
    envr = gettau(hcomp, hr, hp, hd, hs1, ht, fp, ft, teffl,  # noqa: F841  (unused in the Fortran too)
                  hstot, bl, m, lc, envr, cmixl)

    # The substeps (Fortran lines 250–251).
    sumdt = 0.0
    lfirstit = True

    while True:                                          # label 30
        iredo = 0
        while True:                                      # label 40
            # The substep's end, without a near-zero last step (Fortran
            # lines 262–268).
            test = delts - delts * 1.0e-6
            if sumdt + dt >= test:
                dt = delts - sumdt
                sumdt = delts
            else:
                sumdt = sumdt + dt

            # Time change of theta, for the d theta/dt term of the
            # circulation (MHP 06/02) (Fortran lines 275–293). After the first substep, THP and WMST are those stored
            # at the end of the substep before, from OMEGAM, below (YREC's fix of getw.f bug 1: they were recomputed
            # here from omega, which is not updated until the end of the step).
            if lfirstit:
                o2.thp[1] = o2.tho[1]
                o2.wmst[1] = oldrot_mod.wold[1]
                o2.qwrmst[2:m + 1] = o2.qwrst[2:m + 1]
                o2.thp[2:m + 1] = o2.tho[2:m + 1]
                o2.wmst[2:m + 1] = oldrot_mod.wold[2:m + 1]

            # The structure in the middle of the substep (Fortran lines
            # 294–304).
            fx = sumdt / delts
            ovrtrn_mod.fracstep = fx
            (fx, hicz, hsbot, hstop, imin, imax, lallcz, lczsur,
             nrzone, nzone) = midmod(
                delts, dt, fx, hcomp, hd, hg, hjm, hl, hp, hr, hs, hs1,
                hs2, hstot, ht, lc, lfirstit, m, eta2m, hdm, hgm, 0.0, him,
                hlm, hpm, hrm, 0.0, 0.0, htm, 0, 0, False, lcm,
                lczm, False, omegam, r0m, qiwm, mrzone, mxzone, nrzone,
                nzone, hcomps)

            # The wind, here only for a fully convective star (or without
            # instabilities); otherwise SECULR calls MWIND (Fortran lines
            # 307–322).
            if not lock and ljdot and lczsur:
                omegas = omegam[m]
                if lallcz or not nml.linstb:
                    mwind(bl, dt, hsbot, hstop, imax, m, ljdot, omegas,
                          smass, teffl, hicz, hjm)
                    iend = m
                    wczimp(hdm, hjm, hrm, hs, hs2, imax, iend, eta2m, him,
                           omegam, qiwm, r0m, m)

            # Instabilities in radiative regions: mix the convection zones,
            # then SECULR (Fortran lines 324–353).
            if nml.linstb and not lallcz:
                limix = False  # noqa: F841  (unused in the Fortran too)
                mixcz(hcomp, hs2, lczm, m)
                for i in range(1, m + 1):                # label 60
                    hjmsav[i] = hjm[i]
                dt, lredo, iredo, hicz, omegas, lok = seculr(
                    dt, hdm, hgm, him, hlm, hpm, hrm, hs, hs1, hs2,
                    htm, hjmsav, lczm, m, omegam,
                    hjm, eta2m, qiwm, r0m, hcomp, imin, imax, bl,
                    hstot, smass, teffl, False, iredo,
                    hicz, hsbot, hstop, omegas, lczsur,
                    cod2, hv, False, hcomps)

                # Redo the substep (DT already halved): restore j, the
                # composition and mu (Fortran lines 357–368).
                if lredo:
                    fx = 2.0 * dt / delts
                    sumdt = sumdt - 2.0 * dt
                    for i in range(1, m + 1):            # label 80
                        hjm[i] = hjmsav[i]
                        mdphy_mod.amum[i] = (mdphy_mod.amum[i]
                                             - fx * (temp_mod.hamu[i]
                                                     - oldphy_mod.amuo[i]))
                        for j in range(1, nspec + 1):    # label 70
                            hcomp[j, i] = oldmod_mod.hcompp[j, i]
                    continue                             # GOTO 40
                # Theta and the rotation at the end of the completed substep, from OMEGAM, for the next substep
                # (YREC's fix of getw.f bug 1). gfortran -O3 vectorizes the loop: its two ** go through libmvec's pow
                # (libmvec.py).
                o2.wmst[1] = omegam[1]
                (_mid_rates_nb if accel.USE_NUMBA else _mid_rates)(m, omegam, hrm, o2.thm, o2.thp, o2.qwrmst, o2.wmst)
            break

        # The composition at the start of the next substep (Fortran lines
        # 384–391).
        if not lburs:
            oldmod_mod.hcompp[1:12, 1:m + 1] = hcomp[1:12, 1:m + 1]   # the same copy, in one assignment
        lfirstit = False

        # Light elements: the convection zone's depth (Fortran lines
        # 395–399).
        if nml.lexcom:
            jcore1, jenv1, nrzone, nzone, nzone0 = convec(
                hcomp, hdm, hpm, hrm, hs, htm, lcm, m, mrzone, mxzone,
                mxzon0, 0, 0, nrzone, nzone, 0)

            # Overshoot depth alpha_e H_P, H_P = P r**2 / (rho G m)
            # (Fortran lines 401–406).
            if nml.lovste and lcm[m]:
                liov_mod.pscal1 = nml.alphae * math.exp(
                    c.clndp * (hpm[jenv1] + 2.0 * hrm[jenv1] - hdm[jenv1]
                               - c.cgl - hs[jenv1]))
            else:
                liov_mod.pscal1 = 0.0

            # J=1: the end-of-step rates on the model passed in (since
            # 7be4133) (Fortran line 410).
            lirate88(hcomp, hdm, htm, m, 1)

            # Burning, and the rates stored for the next step (Fortran lines
            # 415–430).
            if not nml.linstb or not lburs or lallcz:
                liburn(dt, hcomp, hrm, hs1, hs2, htm, jenv1, jenv0, m)
                jenv0 = jenv1
                liov_mod.pscal0 = liov_mod.pscal1
                for i in range(1, m + 1):                # label 155
                    oldrat_mod.rli60[i] = newrat_mod.rli6[i]
                    oldrat_mod.rli70[i] = newrat_mod.rli7[i]
                    oldrat_mod.rbe90[i] = newrat_mod.rbe9[i]
            else:
                liburn2(dt, hcomp, hrm, hs1, hs2, htm, jenv1, jenv0, m)

            # Mix the convection zones (Fortran lines 438–440).
            limix = False  # noqa: F841  (unused in the Fortran too)
            mixcz(hcomp, hs2, lczm, m)

            # Zero out low abundances (Fortran lines 443–447).
            low = hcomp[12:16, 1:m + 1]                  # labels 100, 90: the same test on every element, at once
            low[low < 1.0e-24] = 0.0

            # The light elements at the start of the next substep (Fortran
            # lines 451–463).
            if not nml.linstb or lallcz:
                oldmod_mod.hcompp[12:16, 1:m + 1] = hcomp[12:16, 1:m + 1]
            elif not lburs:
                oldmod_mod.hcompp[12:16, 1:m + 1] = hcomp[12:16, 1:m + 1]

        # Bulirsch-Stoer mixing plus burning (never reached: LBURS false)
        # (Fortran lines 467–473).
        if nml.linstb and not lallcz:
            if lburs:
                jenv0 = bursmix(cod2, dt, hcomp, hdm, hlm, hpm, hrm, hs, hs1,
                                hs2, hstot, htm, hv, imax, imin, jenv0, jenv1,
                                lok, lczm, m, mrzone, mxzone, nrzone, nzone)

        # The next substep (Fortran line 475).
        if not sumdt < delts:
            break                                        # else GOTO 30

    # The new Omega from the final j (Fortran lines 477–481).
    for i in range(1, m + 1):                            # label 110
        omega[i] = omegam[i]
    getrot(hd, hjm, hr, hs, hs2, lcz, m, eta2, hi, omega, qiw, r0)

    # The surface quadrupole term (Fortran lines 482–492).
    if lprt0:                                            # label 9999
        bl = _print_quad(bl, hl, hr, teffl, hstot, m, quadru_mod.quad)
    return bl, dwmax, ljdot, jenv0


def _mid_rates(m: int, omega: np.ndarray, hrm: np.ndarray, thm: np.ndarray, thp: np.ndarray, qwrmst: np.ndarray,
               wmst: np.ndarray) -> None:
    """The angular velocity's gradient in r and the quantities kept with it, by shell (Fortran lines 369–377),
    with libmvec's pow where the Fortran's loop is vectorized; compiled as `_mid_rates_nb`."""
    for i in range(2, m + 1):
        wmid = 0.5 * (omega[i] + omega[i - 1])
        if _vector_loop(2, m, i):
            dr = _vpow(10.0, hrm[i]) - _vpow(10.0, hrm[i - 1])
        else:
            dr = math.pow(10.0, hrm[i]) - math.pow(10.0, hrm[i - 1])
        qw = (omega[i] - omega[i - 1]) / dr
        thp[i] = thm[i] * wmid * qw
        qwrmst[i] = qw
        wmst[i] = omega[i]


# The kernel's libmvec names (the ctypes function, or the scalar one without libmvec), rebound to the kernels' below.
_vpow = libmvec.pow
_vector_loop = libmvec.vector_loop
_mid_rates_nb = accel.njit_as(_mid_rates, _vpow=libmvec.pow_nb, _vector_loop=libmvec.vector_loop_nb)
