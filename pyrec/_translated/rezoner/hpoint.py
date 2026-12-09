"""Python version of hpoint.f (YREC 7be4133 with its pull requests' fixes): rezoning the model at the
start of each step.

Functions
---------
hpoint : The rezoning (the routine: plain Python around the kernels below when accel.USE_NUMBA).
_stop_insertion : FORMAT 104 and the stop, where the X or Z point insertion would run past JSON.
_fmt_row : One row of the debug table (its FORMAT).
_rezone_plain : The plain code from the flags to the variables on the new points (Fortran lines 194–704).
_interp_nb : One variable moved to the new points by OSPLIN (compiled).
_rezone_nb : _rezone_plain's kernel, with a status where the plain code stops.
_transfer_nb : The new points copied into the model (Fortran lines 745–762).
_masses_nb : The masses HS1 and HS2 (Fortran lines 775–785).

Constants
---------
JSON : The arrays' declared size (dimensions_mod).
NSPEC, NSPEC_EXCOM : IEND, the species followed, without and with LEXCOM.
ID : The DATA ID, unused since the regrid of HCOMPM went.

Variables
---------
omegal, hpmax, nflag, lcz, ftx, fpx, mrzone, mxzone, hfo, hko, xtab, ytab, chi, y2, ixflag : The Fortran's local
    arrays (SAVE).

"""

import math
import sys

import numpy as np

from pyrec.support import accel
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.network import deuter_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.rotation import dwmax_mod
from pyrec._translated.timestep import entrop_mod
from pyrec._translated.io import iounits_mod
from pyrec.support import libmvec
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod
from pyrec._translated.rotation import oldphy_mod
from pyrec._translated.rotation import oldrot2_mod
from pyrec._translated.rotation import oldrot_mod
from pyrec._translated.utilities import osplin as osplin_mod  # the module: its SAVE'd array M
from pyrec._translated.solver import scrtch_mod
from pyrec._translated.utilities import splinc as splinc_mod  # the module: its SAVE'd array U
from pyrec._translated.rotation import temp_mod
from pyrec._translated.rotation.fpft import fpft
from pyrec._translated.rotation.getrot import getrot
from pyrec._translated.convection.hsubp import hsubp
from pyrec._translated.rotation.momi import momi
from pyrec._translated.utilities.osplin import _osplin_nb, osplin
from pyrec._translated.convection.ovrot import ovrot
from pyrec._translated.utilities.splinc import _splinc_nb, splinc
from pyrec._translated.utilities.splintd2 import _splintd2_nb, splintd2
from pyrec._translated.opacity.surfopac import surfopac
from pyrec.support import hook as families  # the installed families: PHYSIC's work (hook.profiles)

JSON = dimensions_mod.json

# The Fortran's local arrays (Fortran lines 76–83, 132–141). HPOINT has
# SAVE, so they keep their values between calls; they are module-level here
# for the same reason (the debug table can print entries of HKO and HFO left
# from an earlier call).
omegal = np.zeros(JSON + 1)
hpmax = np.zeros(5)
# Suspected bug (see the page): the Fortran can write NFLAG(101), past its
# 100 elements; the Python's index 101 keeps it in bounds.
nflag = np.zeros(102, dtype=int)  # NFLAG(100), index 0 unused
lcz = np.zeros(JSON + 1, dtype=bool)
ftx = np.zeros(JSON + 1)
fpx = np.zeros(JSON + 1)
mrzone = np.zeros((14, 3), dtype=int)
mxzone = np.zeros((13, 3), dtype=int)
hfo = np.zeros(JSON + 1)
hko = np.zeros(JSON + 1)
xtab = np.zeros(JSON + 1)
ytab = np.zeros(JSON + 1)
chi = np.zeros(JSON + 1)
y2 = np.zeros(JSON + 1)
ixflag = np.zeros(JSON + 1, dtype=int)
# DATA ID: the species of HCOMPM that were interpolated (index 0 unused);
# still declared in the Fortran, unused since the regrid of HCOMPM went.
ID = np.array([0, 1, 2, 4, 5, 6, 7, 9])
NSPEC = 11  # IEND, the species followed ... (Fortran line 150)
NSPEC_EXCOM = 15  # ... or with LEXCOM (Fortran line 151).


def _stop_insertion(what: str, npts: int) -> None:
    """FORMAT 104, written to the terminal and ISHORT, then STOP 1: the X or Z point insertion would run past JSON.

    Parameters
    ----------
    what : str
        'X' or 'Z'.
    npts : int
        The points the insertion needs.

    """
    msg = (f" HPOINT: {what} POINT INSERTION NEEDS{npts:7d} POINTS; JSON IS"
           f"{JSON:7d}\n RUN STOPPED")
    print(msg)
    iounits_mod.write(iounits_mod.ishort, msg)
    sys.exit(1)


def _fmt_row(i: int, s: float, p: float, t: float, r: float, l: float, x: float, z: float, o16: float) -> str:
    """One row of the debug table, FORMAT(1X,I3,F11.7,F8.4,F8.5,F8.4,1PE9.2,0PF6.3,2F5.3).

    Parameters
    ----------
    i : int
        The point.
    s, p, t, r, l, x, z, o16 : float
        log m, log P, log T, log r, L, X, Z, and O16.

    Returns
    -------
    str
        The row (no newline).

    """
    return (f" {i:3d}{s:11.7f}{p:8.4f}{t:8.5f}{r:8.4f}{l:9.2E}"
            f"{x:6.3f}{z:5.3f}{o16:5.3f}")


def hpoint(m: int, hstot: float, hs: np.ndarray, hs1: np.ndarray, hs2: np.ndarray, ht: np.ndarray, hp: np.ndarray,
           hr: np.ndarray, lc: np.ndarray, hl: np.ndarray, hd: np.ndarray, hcomp: np.ndarray, ps: np.ndarray,
           rs: np.ndarray, estore: np.ndarray, istore: int, lreset: bool, jxbeg: int, model: int, lshell: bool,
           jcore: int, jenv: int, omega: np.ndarray, eta2: np.ndarray, r0: np.ndarray, hi: np.ndarray, hjm: np.ndarray,
           hkerot: np.ndarray, sjtot: float, skerot: float, fp: np.ndarray, ft: np.ndarray, hg: np.ndarray,
           qiw: np.ndarray, teffl: float, cmixl: float) -> tuple[int, bool, int, int, float, float]:
    """Rezone the model: keep the jumps between neighbouring points in
    mass, L, P, X and Z below the user's limits (HPTTOL), keep
    discontinuities as fixed points, add or drop outer points at the
    envelope temperature limits, interpolate every variable to the new
    points, recompute the shell masses and, for rotating models, the
    rotation and the start-of-step physics.

    Translates: hpoint.f#HPOINT (7be4133 with its pull requests' fixes)

    Arrays have index 0 unused and are changed in place.

    Parameters
    ----------
    m : int
        The number of points.
    hstot : float
        log M.
    hs, hp, ht, hr, hl, hd : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model: log m, log P, log T, log r, L, and log rho.
    hs1, hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        Set: the mass at each point and in each shell.
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convection flags.
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition.
    ps, rs, estore : np.ndarray
        The envelope fit's triangle: PS(3), RS(3), ESTORE(4) (index 0 unused).
    istore : int
        The envelope fit's store count.
    lreset : bool
        Output only.
    jxbeg : int
        The base of the finely zoned region.
    model : int
        The model number.
    lshell : bool
        Whether the H shell is flagged.
    jcore, jenv : int
        The edge of the convective core and the base of the convective envelope.
    omega, eta2, r0, hi, hjm, hkerot, fp, ft, hg, qiw : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rotation arrays.
    sjtot, skerot : float
        The total angular momentum and rotational kinetic energy.
    teffl, cmixl : float
        log Teff; the run's mixing length (passed on to physic).

    Returns
    -------
    m : int
        The new number of points.
    lreset : bool
        Whether outer points were dropped or added.
    jcore, jenv : int
        The zones' edges on the new points.
    sjtot, skerot : float
        The totals, recomputed for rotating models.

    """

    # Rezone so that the user's maximum jumps between successive points in
    # P, L, X and Z are not exceeded; flag real discontinuities. IEND is the
    # number of species followed (Fortran lines 148–151).
    lreset = False
    iend = NSPEC
    if nmlpar_mod.lexcom:
        iend = NSPEC_EXCOM

    # Outermost Henyey point colder than the minimum envelope T: drop points
    # (Fortran lines 153–171).
    # Question (see the page): the documentation says the code stops.
    if ht[m] < nmlpar_mod.tenv0:
        for i in range(m - 1, 0, -1):  # loop 20
            if ht[i] > nmlpar_mod.tenv0:
                iounits_mod.write(iounits_mod.ishort,
                                  f" OUTER POINTS DELETED OLD M ={m:5d}"
                                  f"  NEW M ={i:5d}")
                m = i
                comp_mod.senv = hs[m] - hstot
                lreset = True
                break  # to label 40
        else:
            # The entire model has T < TENV0: stop
            msg = (" " + ">" * 39 + "<" * 40 + "\n ERROR IN HPOINT\n"
                   " MAX. STAR T LESS THAN MINIMUM ENVELOPE T.RUN STOPPED")
            iounits_mod.write(iounits_mod.ishort, msg)
            iounits_mod.write(iounits_mod.iowr, msg)
            sys.exit(1)

    # Outermost point hotter than the maximum envelope T: add one point
    # (Fortran lines 173–190).
    elif ht[m] > nmlpar_mod.tenv1 and istore != 0:
        m = m + 1
        comp_mod.senv = estore[4]
        hs[m] = hstot + comp_mod.senv
        hp[m] = hp[m - 1] + (estore[1] - ps[istore])
        # Question (see the page): rough guesses for the added point's T, rho.
        ht[m] = ht[m - 1] + (estore[1] - ps[istore]) * 0.250
        hr[m] = hr[m - 1] + (estore[3] - rs[istore])
        hl[m] = hl[m - 1]
        for i in range(1, iend + 1):
            hcomp[i, m] = hcomp[i, m - 1]
        hd[m] = hp[m] - ht[m] - 8.0
        j = m - 1
        # FORMAT 60 holds 5 items: the 10 written make two records
        for k in (j, m):
            iounits_mod.write(iounits_mod.ishort,
                              f" OUTER POINT ADDED{k:5d}{hs[k]:15.10f}  PTR"
                              f"{hp[k]:10.6f}{ht[k]:10.6f}{hr[k]:10.6f}")
        lreset = True

    # The base of the envelope overshoot is found as OVERSH sets it: the first point more than ALPHAE pressure scale
    # heights (from HSUBP, at the base of the convection zone) below JENV in radius (YREC's fix of hpoint.f bug 3:
    # ALPHAE was taken as a depth in log P). HSUBP calls the equation of state, so it runs here, before the flags,
    # which call nothing; the radius ROS goes to the flags' code (the Fortran skips the call when more than 100 flag
    # points were found, which no case reaches).
    ros = 0.0
    if lc[m] and jenv != 1 and nmlpar_mod.lovste:
        pscald = hsubp(hcomp, hd, hp, hr, hs, ht, jenv, 0.0)
        ros = math.exp(constants_mod.cln * hr[jenv]) - nmlpar_mod.alphae * pscald

    # The flags, the new points, and every variable on them (Fortran lines
    # 194–704) run as one kernel (_rezone_nb); it hands back to the plain
    # code (_rezone_plain) by its status where the run would stop, so that
    # the plain code writes the message and stops. The kernel changes only
    # the work arrays before those stops, which the plain code sets again.
    status = 1
    if accel.USE_NUMBA:
        status, iflag, too_many, mnew, jc, je = _rezone_nb(
            m, hs, hp, ht, hr, hl, hd, hcomp, lc, omega, jcore, jenv, jxbeg,
            lshell, iend, nmlpar_mod.lrot, nmlpar_mod.lovste,
            ros, constants_mod.cln, nmlpar_mod.hpttol, JSON, nflag, chi, xtab,
            ytab, y2, splinc_mod.u, hko, hfo, hpmax, ixflag, oldmod_mod.hss,
            oldmod_mod.hpo, oldmod_mod.hlo, oldmod_mod.hto, oldmod_mod.hro,
            oldmod_mod.hdo, oldmod_mod.hcompp, entrop_mod.htt0,
            entrop_mod.hpp0, entrop_mod.hll0, entrop_mod.hrr0,
            deuter_mod.drate0, osplin_mod.m)
    if status == 0:
        jcore, jenv = jc, je
        # The texts the plain code writes on the way (Fortran lines 229 and
        # 333–335), the unused OMEGAL, and the saved Teff and surface L.
        if too_many:
            iounits_mod.write(iounits_mod.ishort,
                              " MORE THAN 100 FLAG POINTS-FIRST 100 RETAINED")
        flags = [nflag[j] for j in range(1, iflag + 1)]
        for k in range(0, max(len(flags), 1), 20):
            iounits_mod.write(iounits_mod.ishort, " FLAG-POINTS"
                              + "".join(f"{n:4d}" for n in flags[k:k + 20]))
        if nmlpar_mod.lrot:
            for i in range(1, m + 1):  # loop 190
                if omega[i] > 0.0:
                    omegal[i] = math.log10(omega[i])
                else:
                    omegal[i] = 0.0
        oldmod_mod.tefflo = teffl
        oldmod_mod.hlsuro = hl[m]
    else:
        mnew, jcore, jenv = _rezone_plain(
            m, hs, hp, ht, hr, hl, hd, hcomp, lc, omega, jcore, jenv, jxbeg,
            lshell, iend, teffl, ros)
    ntab = m
    ntot = mnew
    # Rotating models: omega, j/m, fp, ft, r0 and eta2 (Fortran lines
    # 707–714).
    if nmlpar_mod.lrot:
        osplin(oldmod_mod.hss, oldrot_mod.wold, hs, omega, ntab, ntot)
        osplin(oldmod_mod.hss, oldrot_mod.hjx, hs, hjm, ntab, ntot)
        osplin(oldmod_mod.hss, fpx, hs, fp, ntab, ntot)
        osplin(oldmod_mod.hss, ftx, hs, ft, ntab, ntot)
        osplin(oldmod_mod.hss, oldrot_mod.r0x, hs, r0, ntab, ntot)
        osplin(oldmod_mod.hss, oldrot_mod.eta2x, hs, eta2, ntab, ntot)

    # The point distribution, if requested (Fortran lines 718–741).
    if nmlpar_mod.ldebug and nmlpar_mod.npoint < 9999:
        if model % nmlpar_mod.npoint == 0:
            idebug = iounits_mod.idebug
            minmin = min(m, mnew)
            # FORMAT 910 ('1' starts a new page)
            iounits_mod.write(idebug, "1" + " " * 20 + "OLD POINTS" + " " * 54
                              + "NEW POINTS\n"
                              + 2 * "   N     S        P       T       R"
                                    "        L       X    Z   O16 ")
            # Suspected bug (see the page): the "old points" columns X, Z and
            # O16 hold values at the new points.
            for i in range(1, minmin + 1):
                iounits_mod.write(idebug, _fmt_row(
                    i, hs[i], hp[i], ht[i], hr[i], hl[i], hko[i], hfo[i],
                    hcomp[9, i]) + _fmt_row(
                    i, oldmod_mod.hss[i], oldmod_mod.hpo[i],
                    oldmod_mod.hto[i], oldmod_mod.hro[i], oldmod_mod.hlo[i],
                    hcomp[1, i],
                    hcomp[3, i], hcomp[9, i]))
            if m > minmin:
                minmin = minmin + 1
                for i in range(minmin, m + 1):
                    iounits_mod.write(idebug, _fmt_row(
                        i, hs[i], hp[i], ht[i], hr[i], hl[i], hko[i],
                        hfo[i], hcomp[9, i]))
            elif mnew > minmin:
                minmin = minmin + 1
                for i in range(minmin, mnew + 1):
                    iounits_mod.write(idebug, " " * 64 + _fmt_row(
                        i, oldmod_mod.hss[i], oldmod_mod.hpo[i],
                        oldmod_mod.hto[i], oldmod_mod.hro[i],
                        oldmod_mod.hlo[i],
                        hcomp[1, i], hcomp[3, i], hcomp[9, i]))

    # Transfer the new points (Fortran lines 745–762).
    if accel.USE_NUMBA:
        _transfer_nb(mnew, hs, hp, ht, hr, hl, hd, oldmod_mod.hss,
                     oldmod_mod.hpo, oldmod_mod.hto, oldmod_mod.hro,
                     oldmod_mod.hlo, oldmod_mod.hdo)
    else:
        for j in range(1, mnew + 1):
            hs[j] = oldmod_mod.hss[j]
            hp[j] = oldmod_mod.hpo[j]
            ht[j] = oldmod_mod.hto[j]
            hr[j] = oldmod_mod.hro[j]
            hl[j] = oldmod_mod.hlo[j]
            hd[j] = oldmod_mod.hdo[j]
    if nmlpar_mod.lrot:
        for j in range(1, mnew + 1):  # loop 1005
            hjm[j] = oldrot_mod.hjx[j]
            omega[j] = oldrot_mod.wold[j]
            fp[j] = fpx[j]
            ft[j] = ftx[j]
            eta2[j] = oldrot_mod.eta2x[j]
            r0[j] = oldrot_mod.r0x[j]

    # The energy generation at the start of the step (MHP 6/00) (Fortran
    # lines 764–770).
    # Suspected bug (see the page): HS already holds the new points here
    # (loop 1000), while SESUM and SEG are on the old ones.
    if nmlpar_mod.lrot or (nmlpar_mod.lexcom and nmlpar_mod.lovste):
        osplin(oldmod_mod.hss, oldphy_mod.esumo, hs, scrtch_mod.sesum, ntab,
               ntot)
        for im in range(1, m + 1):
            ytab[im] = (scrtch_mod.sesum[im] + scrtch_mod.seg[6, im]
                        + scrtch_mod.seg[7, im])
        osplin(oldmod_mod.hss, oldphy_mod.epso, hs, ytab, ntab, ntot)

    # Fortran lines 771–773.
    iounits_mod.write(iounits_mod.ishort, f" POINTS  OLD{m:5d}   NEW{mnew:5d}")
    m = mnew

    # Masses: HS1 = m at each point, HS2 = the mass of each shell (Fortran
    # lines 775–785).
    if accel.USE_NUMBA:
        _masses_nb(m, hs, hs1, hs2, constants_mod.clndp, constants_mod.cln,
                   hstot)
    else:
        clndp = constants_mod.clndp
        ds3 = math.exp(clndp * hs[1])
        ds2 = -ds3
        for i in range(2, m + 1):  # loop 1030
            ds1 = ds2
            ds2 = ds3
            ds3 = math.exp(clndp * hs[i])
            hs1[i - 1] = ds2
            hs2[i - 1] = 0.5 * (ds3 - ds1)
        hs1[m] = ds3
        hs2[m] = math.exp(constants_mod.cln * hstot) - 0.5 * (ds2 + ds3)
    if nmlpar_mod.lrot:
        # First guess of the moment of inertia (Fortran lines 788–790).
        # gfortran -O3 vectorizes the loop: its EXP goes through libmvec
        # (docs/conventions.md, Values; not run in the solar case).
        (_inertia_nb if accel.USE_NUMBA else _inertia)(m, hs2, hr, hi, constants_mod.cc23, constants_mod.cln)

        # Overshoot (Fortran lines 792–793).
        nrzone, nzone = ovrot(hcomp, hd, hp, hr, hs, ht, lc, m, lcz, mrzone,
                              mxzone, 0, 0)

        # The moment of inertia again, on the new points, before the
        # rotation (JNT 2025/09/03) (Fortran line 798).
        # Question (see the page): is this extra call still needed?
        momi(eta2, hr, hs, hs2, 1, m, omega, r0, hi, qiw)

        # Omega from the specific angular momentum HJM (Fortran line 803).
        getrot(hd, hjm, hr, hs, hs2, lcz, m, eta2, hi, omega, qiw, r0)

        # fp, ft, r0 and eta2 from omega (Fortran line 805).
        fpft(hd, hr, hs, m, omega, eta2, fp, ft, hg, r0)

        # The moment of inertia (Fortran line 808).
        momi(eta2, hr, hs, hs2, 1, m, omega, r0, hi, qiw)

        # The new total angular momentum and rotational kinetic energy
        # (Fortran lines 810–823).
        sumj = 0.0
        sumke = 0.0
        for i in range(1, m + 1):  # loop 1110
            hj = hjm[i] * hs2[i]
            hkerot[i] = 0.5 * omega[i] * hj
            sumj = sumj + hj
            sumke = sumke + hkerot[i]
        iounits_mod.write(iounits_mod.ishort,
                          f" TOTAL J OF STAR - PREVIOUS {sjtot:21.13E} NEW "
                          f"{sumj:21.13E}\n TOTAL ROTATIONAL K.E. OF STAR-"
                          f"PREVIOUS {skerot:21.13E} NEW {sumke:21.13E}")
        sjtot = sumj
        skerot = sumke

        # Store the old model structure for use in diffusion (Fortran lines
        # 825–835).
        for i in range(1, m + 1):
            oldrot_mod.wold[i] = omega[i]
            oldrot_mod.hgo[i] = hg[i]
            oldrot_mod.hio[i] = hi[i]
            oldrot_mod.eta2x[i] = eta2[i]
            oldrot_mod.r0x[i] = r0[i]
            oldmod_mod.lco[i] = lc[i]
            oldmod_mod.lczo[i] = lcz[i]
            oldrot_mod.hjx[i] = hjm[i]

    # The physics at the new points: for rotation, or for light elements
    # with envelope overshoot (to locate the base of the overshoot region)
    # (Fortran lines 840–846).
    if nmlpar_mod.lrot or (nmlpar_mod.lexcom and nmlpar_mod.lovste):
        # PHYSIC, by the installed EOS, opacity, and convection families (hook.profiles; PYREC_FAMILIES=0: physic).
        families.profiles(fp, ft, hcomp, hd, hg, hl, hp, hr, hs, ht, lc, m, teffl, cmixl)

        # Store what diffusion needs at the start of the step (Fortran lines
        # 851–868).
        for im in range(1, m + 1):
            oldphy_mod.delro[im] = scrtch_mod.sdel[1, im]
            oldphy_mod.delo[im] = scrtch_mod.sdel[2, im]
            oldphy_mod.delao[im] = scrtch_mod.sdel[3, im]
            oldphy_mod.amuo[im] = temp_mod.hamu[im]
            oldphy_mod.oo[im] = scrtch_mod.so[im]
            oldphy_mod.cpo[im] = temp_mod.cp[im]
            oldphy_mod.qdto[im] = temp_mod.sqdt[im]
            oldphy_mod.velo[im] = scrtch_mod.svel[im]
            oldphy_mod.visco[im] = temp_mod.visc[im]
            oldphy_mod.thdifo[im] = temp_mod.thdif[im]
            dwmax_mod.qwrmx0[im] = dwmax_mod.qwrmax[im]

        # The time evolution of the angular velocity (MHP 06/02) (Fortran
        # lines 871–879).
        # gfortran -O3 vectorizes the loop: its three EXPs go through
        # libmvec (docs/conventions.md, Values; with no rotation, OMEGA is
        # zero and the results do not depend on them).
        cln = constants_mod.cln
        (_omega_rates_nb if accel.USE_NUMBA else _omega_rates)(m, hr, hs, omega, oldrot2_mod.tho,
                                                               oldrot2_mod.qwrst, cln, constants_mod.cgl)

    # A new surface opacity table, if needed (Fortran lines 882–887).
    if abs(comp_mod.xnew - hcomp[1, m]) > 1.0e-8:
        comp_mod.xnew = hcomp[1, m]
        comp_mod.znew = hcomp[3, m]
        surfopac(comp_mod.xnew)

    return m, lreset, jcore, jenv, sjtot, skerot



def _rezone_plain(m: int, hs: np.ndarray, hp: np.ndarray, ht: np.ndarray, hr: np.ndarray, hl: np.ndarray,
                  hd: np.ndarray, hcomp: np.ndarray, lc: np.ndarray, omega: np.ndarray, jcore: int, jenv: int,
                  jxbeg: int, lshell: bool, iend: int, teffl: float, ros: float) -> tuple[int, int, int]:
    """hpoint's plain code from the flags to the variables on the new points
    (Fortran lines 194–704), the reference for _rezone_nb and the path
    that writes the messages and stops. Returns (mnew, jcore, jenv)."""
    # Outputs of SPLINTD2, set before its first call.
    y = 0.0
    klo = khi = 0

    # Flagged points, which the program does not rezone across: the edges of
    # the central and surface convection zones and of the H shell (Fortran
    # lines 194–208).
    iflag = 1
    if jcore > 1:
        nflag[iflag] = jcore
        iflag = iflag + 1
    if jenv < m and jenv > 1:
        nflag[iflag] = jenv
        iflag = iflag + 1
    # Edge of the H shell
    if lshell and jxbeg > 1:
        nflag[iflag] = jxbeg - 1
        iflag = iflag + 1

    # Flags from the gradients in X, Z and log Omega, at most 100 (Fortran
    # lines 209–232).
    too_many = False
    for i in range(2, m + 1):  # loop 120
        if abs(hcomp[1, i] - hcomp[1, i - 1]) > nmlpar_mod.hpttol[3]:
            # X gradient
            nflag[iflag] = i
            iflag = iflag + 1
        elif abs(hcomp[3, i] - hcomp[3, i - 1]) > nmlpar_mod.hpttol[4]:
            # Z gradient
            nflag[iflag] = i
            iflag = iflag + 1
        elif nmlpar_mod.lrot:
            # gradient in log omega
            wltop = math.log10(omega[i])
            wlbot = math.log10(omega[i - 1])
            if abs(wltop - wlbot) > nmlpar_mod.hpttol[12]:
                nflag[iflag] = i
                iflag = iflag + 1
        if iflag >= 100:
            iounits_mod.write(iounits_mod.ishort,
                              " MORE THAN 100 FLAG POINTS-FIRST 100 RETAINED")
            # Question (see the page): this skips the overshoot and
            # fine-zoning flags below.
            too_many = True
            break  # GOTO 130

    # The bases of the overshoot region and of the finely zoned region
    # (Fortran lines 241–305); PMAX1..PMAX5, the largest steps in log P by
    # region, are computed but read nowhere.
    if not too_many:
        pmax1 = nmlpar_mod.hpttol[11]  # noqa: F841  (unused in the Fortran too)
        pmax4 = nmlpar_mod.hpttol[10]  # noqa: F841  (unused in the Fortran too)
        pmax5 = nmlpar_mod.hpttol[8]  # noqa: F841  (unused in the Fortran too)
        if not lc[m]:
            jos = m
            jfine = m
        elif jenv == 1:
            jos = 1
            jfine = 1
        else:
            # Base of the overshoot region, if any
            if not nmlpar_mod.lovste:
                i = jenv
                jos = jenv
            else:
                # The first point below the radius ROS (hpoint, above; YREC's fix of hpoint.f bug 3).
                jos = jenv - 1
                while jos >= 1:  # loop 191
                    if math.exp(constants_mod.cln * hr[jos]) < ros:
                        break  # GOTO 193
                    jos -= 1
                jos = jos + 1  # label 193
                delp = hp[jos] - hp[jenv]
                if delp > 0.0:
                    np_ = int(delp / nmlpar_mod.hpttol[10])
                    if math.fmod(delp, nmlpar_mod.hpttol[10]) != 0.0:
                        np_ = np_ + 1
                    pmax3 = delp / float(np_)  # noqa: F841  (unused in the Fortran too)
                else:
                    pmax3 = nmlpar_mod.hpttol[10]  # noqa: F841  (unused in the Fortran too)
                if jos > 1:
                    nflag[iflag] = jos
                    iflag = iflag + 1
            if nmlpar_mod.hpttol[7] == 0.0:
                jfine = jos
            elif jos == 1:
                jfine = 1  # GOTO 198
            else:
                # Base of the finely zoned region
                jfine = jos - 1
                while jfine >= 1:  # loop 195
                    if hp[jfine] - hp[jenv] > nmlpar_mod.hpttol[7]:
                        break  # GOTO 197
                    jfine -= 1
                jfine = jfine + 1  # label 197
                if jfine != jos:
                    delp = hp[jfine] - hp[jos]
                    np_ = int(delp / nmlpar_mod.hpttol[10])
                    if math.fmod(delp, nmlpar_mod.hpttol[10]) != 0.0:
                        np_ = np_ + 1
                    pmax2 = delp / float(np_)
                    if pmax2 == 0.0:
                        pmax2 = nmlpar_mod.hpttol[10]
                    if jfine > 1:
                        nflag[iflag] = jfine
                        iflag = iflag + 1
                # label 198

    # Label 130: the last flag is the surface; sort the flags in ascending
    # order (Fortran lines 306–319).
    nflag[iflag] = m
    if iflag != 1:
        # label 140
        ldone = False
        while not ldone:
            ldone = True
            for i in range(1, iflag):
                if nflag[i + 1] < nflag[i]:
                    nflag[i], nflag[i + 1] = nflag[i + 1], nflag[i]
                    ldone = False

        # Remove duplicates (label 160) (Fortran lines 321–332).
        # Suspected bug (see the page): after a removal i still advances,
        # so a third equal flag in a row is kept.
        i = 2
        while True:
            if nflag[i] == nflag[i - 1]:
                if i < iflag:
                    for j in range(i, iflag):
                        nflag[j] = nflag[j + 1]
                iflag = iflag - 1
            i = i + 1
            if not i <= iflag:
                break

    # Label 180: FORMAT 185 writes 20 flags per record (Fortran lines
    # 333–335).
    flags = [nflag[j] for j in range(1, iflag + 1)]
    for k in range(0, max(len(flags), 1), 20):
        iounits_mod.write(iounits_mod.ishort, " FLAG-POINTS"
                          + "".join(f"{n:4d}" for n in flags[k:k + 20]))

    # Refloat the points: log Omega into OMEGAL, read nowhere (Fortran lines
    # 337–345).
    if nmlpar_mod.lrot:
        for i in range(1, m + 1):  # loop 190
            if omega[i] > 0.0:
                omegal[i] = math.log10(omega[i])
            else:
                omegal[i] = 0.0

    # The first new point, the saved Teff and surface L, the largest L, and
    # the tolerances HPMAX (Fortran lines 346–368).
    oldmod_mod.hss[1] = hs[1]
    oldmod_mod.hpo[1] = hp[1]
    oldmod_mod.hlo[1] = hl[1]
    hko[1] = hcomp[1, 1]
    hfo[1] = hcomp[3, 1]
    hlmax = hl[m]
    # Teff saved (JVS 04/14), and the surface luminosity, HLSURO, for ENTIME
    oldmod_mod.tefflo = teffl
    oldmod_mod.hlsuro = hl[m]
    for i in range(m - 1, 0, -1):
        if hl[i] > hlmax:
            hlmax = hl[i]
    hpmax[1] = nmlpar_mod.hpttol[8]
    hpmax[2] = nmlpar_mod.hpttol[9] * hlmax
    hpmax[3] = nmlpar_mod.hpttol[5]
    hpmax[4] = nmlpar_mod.hpttol[6]

    # Fortran lines 371–373 (IIFLG and I0 are read nowhere).
    iiflg = 1  # noqa: F841  (unused in the Fortran too)
    j = 2
    i0 = 2  # noqa: F841  (unused in the Fortran too)

    # CHI: the running total of normalized differences in m, L, P
    # (dCHI = dHS/DM + dHL/DL - dHP/DP, the L term only where L increases)
    # (Fortran lines 376–400).
    dm = nmlpar_mod.hpttol[2]
    dl = hpmax[2]
    chi[1] = 1.0
    for j in range(2, m + 1):
        testp = hp[j] - hp[jenv]
        if abs(testp) < nmlpar_mod.hpttol[7]:
            dp = nmlpar_mod.hpttol[10]   # finely zoned region
        elif testp > nmlpar_mod.hpttol[7]:
            dp = nmlpar_mod.hpttol[11]   # below the surface convection zone
        else:
            dp = nmlpar_mod.hpttol[8]    # in the surface convection zone
        if hl[j] > hl[j - 1]:
            dchi = ((hs[j] - hs[j - 1]) / dm + (hl[j] - hl[j - 1]) / dl
                    - (hp[j] - hp[j - 1]) / dp)
        else:
            dchi = (hs[j] - hs[j - 1]) / dm - (hp[j] - hp[j - 1]) / dp
        chi[j] = chi[j - 1] + dchi

    # Spline of log m against CHI (Fortran lines 401–406).
    for j in range(1, m + 1):
        xtab[j] = chi[j]
        ytab[j] = hs[j]
    splinc(xtab, ytab, y2, m)

    # The new points, evenly in CHI between the flags (Fortran lines
    # 407–433).
    chiprev = chi[1]
    jprev = 1
    mnew = 1
    for i in range(1, iflag + 1):
        delchi = chi[nflag[i]] - chiprev
        npt = int(delchi) + 1
        if mnew + npt > JSON:
            # Exceeded the array dimensions: complain and stop
            print(f" DESIRED NUMBER OF POINTS {mnew + npt:6d}EXCEEEDS JSON "
                  f"{JSON:6d}\n RUN STOPPED")
            sys.exit(9999)
        dchi = delchi / float(npt)
        # Assign the new points, evenly in CHI
        for j in range(jprev + 1, jprev + npt + 1):
            x = chiprev + dchi
            y, klo, khi = splintd2(xtab, ytab, m, y2, x, y, klo, khi)
            oldmod_mod.hss[j] = y
            chiprev = x
        mnew = mnew + npt
        jprev = mnew

    # Points from the gradient in X: X at the new points, into HKO (Fortran
    # lines 442–453).
    for j in range(1, m + 1):
        xtab[j] = hs[j]
        ytab[j] = hcomp[1, j]
    splinc(xtab, ytab, y2, m)
    for i in range(2, mnew + 1):
        x = oldmod_mod.hss[i]
        y, klo, khi = splintd2(xtab, ytab, m, y2, x, y, klo, khi)
        hko[i] = y

    # Test on the change in X (only where X increases outward); skipped if
    # HPMAX(3) is zeroed out (Fortran lines 459–495).
    if hpmax[3] > 1.0e-15:
        ixx = 0
        for j in range(mnew, 1, -1):
            if hko[j] - hko[j - 1] > hpmax[3]:
                ixx = ixx + 1
                ixflag[ixx] = j
        if ixx != 0:
            mm = mnew
            for i in range(1, ixx + 1):
                j = ixflag[i]
                dx = (hko[j] - hko[j - 1]) / hpmax[3]
                nn = int(dx)  # the number of new points needed
                if mm + nn > JSON:
                    _stop_insertion("X", mm + nn)
                dss = ((oldmod_mod.hss[j] - oldmod_mod.hss[j - 1])
                       / float(nn + 1))
                for k in range(mm + nn, j + nn - 1, -1):
                    oldmod_mod.hss[k] = oldmod_mod.hss[k - nn]
                for k in range(j + nn - 1, j - 2, -1):
                    oldmod_mod.hss[k] = oldmod_mod.hss[k + 1] - dss
                mm = mm + nn
            mnew = mm
    # label 102

    # Points from the gradient in Z: Z at the new points, into HFO (Fortran
    # lines 499–511).
    for j in range(1, m + 1):
        xtab[j] = hs[j]
        ytab[j] = hcomp[3, j]
    splinc(xtab, ytab, y2, m)
    for i in range(2, mnew + 1):
        x = oldmod_mod.hss[i]
        y, klo, khi = splintd2(xtab, ytab, m, y2, x, y, klo, khi)
        hfo[i] = y

    # Test on the change in Z (only where Z decreases outward); skipped if
    # HPMAX(4) is zeroed out (Fortran lines 516–551).
    if hpmax[4] > 1.0e-15:
        ixx = 0
        for j in range(mnew, 1, -1):
            if hfo[j - 1] - hfo[j] > hpmax[4]:
                ixx = ixx + 1
                ixflag[ixx] = j
        if ixx != 0:
            mm = mnew
            for i in range(1, ixx + 1):
                j = ixflag[i]
                dz = (hfo[j - 1] - hfo[j]) / hpmax[4]
                nn = int(dz)  # the number of new points needed
                if mm + nn > JSON:
                    _stop_insertion("Z", mm + nn)
                dss = ((oldmod_mod.hss[j] - oldmod_mod.hss[j - 1])
                       / float(nn + 1))
                for k in range(mm + nn, j + nn - 1, -1):
                    oldmod_mod.hss[k] = oldmod_mod.hss[k - nn]
                for k in range(j + nn - 1, j - 2, -1):
                    oldmod_mod.hss[k] = oldmod_mod.hss[k + 1] - dss
                mm = mm + nn
            mnew = mm
    # label 103

    # Delete new points that are too close together (HDO as scratch)
    # (Fortran lines 554–568).
    j = 1
    oldmod_mod.hdo[j] = oldmod_mod.hss[j]
    for jj in range(2, mnew):  # loop 810
        if oldmod_mod.hss[jj] - oldmod_mod.hdo[j] > nmlpar_mod.hpttol[1]:
            j = j + 1
            oldmod_mod.hdo[j] = oldmod_mod.hss[jj]
    j = j + 1
    oldmod_mod.hdo[j] = oldmod_mod.hss[mnew]
    mnew = j
    for j in range(2, mnew + 1):  # loop 820
        oldmod_mod.hss[j] = oldmod_mod.hdo[j]

    # Outer edge of the convective core and inner edge of the convective
    # envelope on the new points (Fortran lines 573–588).
    if jcore > 1:
        j = 2
        while j <= mnew:  # loop 823
            if oldmod_mod.hss[j] > hs[jcore]:
                break  # GOTO 824
            j += 1
        jcore = j - 1  # label 824
    else:
        jcore = 1
    if jenv < m:
        j = mnew - 1
        while j >= 1:  # loop 825
            if oldmod_mod.hss[j] < hs[jenv]:
                break  # GOTO 826
            j -= 1
        jenv = j + 1  # label 826
    else:
        jenv = mnew

    # The convection flags LC on the new points (Fortran lines 589–609).
    if jcore > 1:
        for i in range(1, jcore + 1):
            lc[i] = True
        jbeg = jcore + 1
    else:
        jbeg = 1
    if jenv < mnew:
        for i in range(jenv, mnew + 1):
            lc[i] = True
        jend = jenv - 1
    else:
        jend = mnew
    if not (jend < 1 or jbeg > mnew):
        for j in range(jbeg, jend + 1):  # loop 829
            lc[j] = False
    # label 830

    # Oscillatory spline of the old run of each variable (on HS, NTAB = M
    # points) at the new points (HSS, NTOT = MNEW): osplin(xval, yval,
    # xtab, ytab, ntab, ntot). HPO and HTO serve as scratch (Fortran lines
    # 614–615).
    ntab = m
    ntot = mnew

    def interpolate(arr):
        # copy the old run into HPO, interpolate into HTO, copy back
        for j in range(1, m + 1):
            oldmod_mod.hpo[j] = arr[j]
        osplin(oldmod_mod.hss, oldmod_mod.hto, hs, oldmod_mod.hpo, ntab, ntot)
        for j in range(1, mnew + 1):
            arr[j] = oldmod_mod.hto[j]

    # The entropy terms (7/91) (Fortran lines 626–657).
    interpolate(entrop_mod.htt0)
    interpolate(entrop_mod.hpp0)
    interpolate(entrop_mod.hll0)
    interpolate(entrop_mod.hrr0)

    # The composition, and HCOMPP, the composition at the start of the step
    # (needed for composition diffusion in rotating models) (Fortran lines
    # 660–677).
    # Question (see the page): is rezoning conservative?
    for i in range(1, iend + 1):
        interpolate(hcomp[i])
        interpolate(oldmod_mod.hcompp[i])

    # The deuterium burning rates, always moved onto the new mesh (Fortran
    # lines 691–697).
    interpolate(deuter_mod.drate0)

    # P, R, L, T and rho at the new points (Fortran lines 700–704).
    osplin(oldmod_mod.hss, oldmod_mod.hpo, hs, hp, ntab, ntot)
    osplin(oldmod_mod.hss, oldmod_mod.hro, hs, hr, ntab, ntot)
    osplin(oldmod_mod.hss, oldmod_mod.hlo, hs, hl, ntab, ntot)
    osplin(oldmod_mod.hss, oldmod_mod.hto, hs, ht, ntab, ntot)
    osplin(oldmod_mod.hss, oldmod_mod.hdo, hs, hd, ntab, ntot)


    return mnew, jcore, jenv


@accel.njit(_nrt=False)
def _interp_nb(arr: np.ndarray, m: int, mnew: int, hss: np.ndarray, hpo: np.ndarray, hto: np.ndarray, hs: np.ndarray,
               mw: np.ndarray) -> None:
    """_rezone_plain's interpolate(): the old run of arr copied into HPO,
    OSPLIN into HTO at the new points, copied back."""
    for j in range(1, m + 1):
        hpo[j] = arr[j]
    _osplin_nb(hss, hto, hs, hpo, m, mnew, mw)
    for j in range(1, mnew + 1):
        arr[j] = hto[j]


@accel.njit(_nrt=False)
def _rezone_nb(m: int, hs: np.ndarray, hp: np.ndarray, ht: np.ndarray, hr: np.ndarray, hl: np.ndarray, hd: np.ndarray,
               hcomp: np.ndarray, lc: np.ndarray, omega: np.ndarray, jcore: int, jenv: int, jxbeg: int, lshell: bool,
               iend: int, lrot: bool, lovste: bool, ros: float, cln: float, hpttol: np.ndarray, json: int,
               nflag: np.ndarray,
               chi: np.ndarray, xtab: np.ndarray, ytab: np.ndarray, y2: np.ndarray, u: np.ndarray, hko: np.ndarray,
               hfo: np.ndarray, hpmax: np.ndarray, ixflag: np.ndarray, hss: np.ndarray, hpo: np.ndarray,
               hlo: np.ndarray, hto: np.ndarray, hro: np.ndarray, hdo: np.ndarray, hcompp: np.ndarray, htt0: np.ndarray,
               hpp0: np.ndarray, hll0: np.ndarray, hrr0: np.ndarray, drate0: np.ndarray,
               mw: np.ndarray) -> tuple[int, int, int, int, int, int]:
    """_rezone_plain's kernel: the same operations, compiled, with SPLINC,
    SPLINTD2, and OSPLIN through their kernels (u and mw their SAVE'd work
    arrays). The texts are left to the caller, and PMAX1..PMAX5, read
    nowhere, are not computed. Returns (status, iflag, too_many, mnew,
    jcore, jenv): status 0, or where the plain code stops, 1 (more points
    than JSON), 2 and 3 (the X and Z insertions past JSON), 4 (two
    abscissas coincide in SPLINTD2)."""
    # The flagged points (Fortran lines 194–208).
    iflag = 1
    if jcore > 1:
        nflag[iflag] = jcore
        iflag = iflag + 1
    if jenv < m and jenv > 1:
        nflag[iflag] = jenv
        iflag = iflag + 1
    if lshell and jxbeg > 1:
        nflag[iflag] = jxbeg - 1
        iflag = iflag + 1

    # Flags from the gradients in X, Z and log Omega (Fortran lines
    # 209–232).
    too_many = False
    for i in range(2, m + 1):  # loop 120
        if abs(hcomp[1, i] - hcomp[1, i - 1]) > hpttol[3]:
            nflag[iflag] = i
            iflag = iflag + 1
        elif abs(hcomp[3, i] - hcomp[3, i - 1]) > hpttol[4]:
            nflag[iflag] = i
            iflag = iflag + 1
        elif lrot:
            wltop = math.log10(omega[i])
            wlbot = math.log10(omega[i - 1])
            if abs(wltop - wlbot) > hpttol[12]:
                nflag[iflag] = i
                iflag = iflag + 1
        if iflag >= 100:
            too_many = True
            break

    # The bases of the overshoot region and of the finely zoned region
    # (Fortran lines 241–305).
    if not too_many and lc[m] and jenv != 1:
        if not lovste:
            jos = jenv
        else:
            jos = jenv - 1
            while jos >= 1:  # loop 191
                if math.exp(cln * hr[jos]) < ros:  # YREC's fix of hpoint.f bug 3
                    break
                jos -= 1
            jos = jos + 1
            if jos > 1:
                nflag[iflag] = jos
                iflag = iflag + 1
        if hpttol[7] != 0.0 and jos != 1:
            jfine = jos - 1
            while jfine >= 1:  # loop 195
                if hp[jfine] - hp[jenv] > hpttol[7]:
                    break
                jfine -= 1
            jfine = jfine + 1
            if jfine != jos and jfine > 1:
                nflag[iflag] = jfine
                iflag = iflag + 1

    # The surface, the sort, and the duplicates removed (Fortran lines
    # 306–332).
    nflag[iflag] = m
    if iflag != 1:
        ldone = False
        while not ldone:
            ldone = True
            for i in range(1, iflag):
                if nflag[i + 1] < nflag[i]:
                    t = nflag[i]
                    nflag[i] = nflag[i + 1]
                    nflag[i + 1] = t
                    ldone = False
        i = 2
        while True:
            if nflag[i] == nflag[i - 1]:
                if i < iflag:
                    for j in range(i, iflag):
                        nflag[j] = nflag[j + 1]
                iflag = iflag - 1
            i = i + 1
            if not i <= iflag:
                break

    # The first new point, the largest L, and HPMAX (Fortran lines
    # 346–368).
    hss[1] = hs[1]
    hpo[1] = hp[1]
    hlo[1] = hl[1]
    hko[1] = hcomp[1, 1]
    hfo[1] = hcomp[3, 1]
    hlmax = hl[m]
    for i in range(m - 1, 0, -1):
        if hl[i] > hlmax:
            hlmax = hl[i]
    hpmax[1] = hpttol[8]
    hpmax[2] = hpttol[9] * hlmax
    hpmax[3] = hpttol[5]
    hpmax[4] = hpttol[6]

    # CHI (Fortran lines 376–400).
    dm = hpttol[2]
    dl = hpmax[2]
    chi[1] = 1.0
    for j in range(2, m + 1):
        testp = hp[j] - hp[jenv]
        if abs(testp) < hpttol[7]:
            dp = hpttol[10]
        elif testp > hpttol[7]:
            dp = hpttol[11]
        else:
            dp = hpttol[8]
        if hl[j] > hl[j - 1]:
            dchi = ((hs[j] - hs[j - 1]) / dm + (hl[j] - hl[j - 1]) / dl
                    - (hp[j] - hp[j - 1]) / dp)
        else:
            dchi = (hs[j] - hs[j - 1]) / dm - (hp[j] - hp[j - 1]) / dp
        chi[j] = chi[j - 1] + dchi

    # The new points, evenly in CHI between the flags (Fortran lines
    # 401–433).
    for j in range(1, m + 1):
        xtab[j] = chi[j]
        ytab[j] = hs[j]
    _splinc_nb(xtab, ytab, y2, m, u)
    chiprev = chi[1]
    jprev = 1
    mnew = 1
    for i in range(1, iflag + 1):
        delchi = chi[nflag[i]] - chiprev
        npt = int(delchi) + 1
        if mnew + npt > json:
            return 1, iflag, too_many, mnew, jcore, jenv
        dchi = delchi / float(npt)
        for j in range(jprev + 1, jprev + npt + 1):
            x = chiprev + dchi
            y, klo, khi, st = _splintd2_nb(xtab, ytab, m, y2, x)
            if st != 0:
                return 4, iflag, too_many, mnew, jcore, jenv
            hss[j] = y
            chiprev = x
        mnew = mnew + npt
        jprev = mnew

    # X at the new points, and the points added for its gradient (Fortran
    # lines 442–495).
    for j in range(1, m + 1):
        xtab[j] = hs[j]
        ytab[j] = hcomp[1, j]
    _splinc_nb(xtab, ytab, y2, m, u)
    for i in range(2, mnew + 1):
        y, klo, khi, st = _splintd2_nb(xtab, ytab, m, y2, hss[i])
        if st != 0:
            return 4, iflag, too_many, mnew, jcore, jenv
        hko[i] = y
    if hpmax[3] > 1.0e-15:
        ixx = 0
        for j in range(mnew, 1, -1):
            if hko[j] - hko[j - 1] > hpmax[3]:
                ixx = ixx + 1
                ixflag[ixx] = j
        if ixx != 0:
            mm = mnew
            for i in range(1, ixx + 1):
                j = ixflag[i]
                dx = (hko[j] - hko[j - 1]) / hpmax[3]
                nn = int(dx)
                if mm + nn > json:
                    return 2, iflag, too_many, mnew, jcore, jenv
                dss = (hss[j] - hss[j - 1]) / float(nn + 1)
                for k in range(mm + nn, j + nn - 1, -1):
                    hss[k] = hss[k - nn]
                for k in range(j + nn - 1, j - 2, -1):
                    hss[k] = hss[k + 1] - dss
                mm = mm + nn
            mnew = mm

    # Z likewise (Fortran lines 499–551).
    for j in range(1, m + 1):
        xtab[j] = hs[j]
        ytab[j] = hcomp[3, j]
    _splinc_nb(xtab, ytab, y2, m, u)
    for i in range(2, mnew + 1):
        y, klo, khi, st = _splintd2_nb(xtab, ytab, m, y2, hss[i])
        if st != 0:
            return 4, iflag, too_many, mnew, jcore, jenv
        hfo[i] = y
    if hpmax[4] > 1.0e-15:
        ixx = 0
        for j in range(mnew, 1, -1):
            if hfo[j - 1] - hfo[j] > hpmax[4]:
                ixx = ixx + 1
                ixflag[ixx] = j
        if ixx != 0:
            mm = mnew
            for i in range(1, ixx + 1):
                j = ixflag[i]
                dz = (hfo[j - 1] - hfo[j]) / hpmax[4]
                nn = int(dz)
                if mm + nn > json:
                    return 3, iflag, too_many, mnew, jcore, jenv
                dss = (hss[j] - hss[j - 1]) / float(nn + 1)
                for k in range(mm + nn, j + nn - 1, -1):
                    hss[k] = hss[k - nn]
                for k in range(j + nn - 1, j - 2, -1):
                    hss[k] = hss[k + 1] - dss
                mm = mm + nn
            mnew = mm

    # New points too close together deleted (Fortran lines 554–568).
    j = 1
    hdo[j] = hss[j]
    for jj in range(2, mnew):  # loop 810
        if hss[jj] - hdo[j] > hpttol[1]:
            j = j + 1
            hdo[j] = hss[jj]
    j = j + 1
    hdo[j] = hss[mnew]
    mnew = j
    for j in range(2, mnew + 1):  # loop 820
        hss[j] = hdo[j]

    # The convection zones' edges and LC on the new points (Fortran lines
    # 573–609).
    if jcore > 1:
        j = 2
        while j <= mnew:  # loop 823
            if hss[j] > hs[jcore]:
                break
            j += 1
        jcore = j - 1
    else:
        jcore = 1
    if jenv < m:
        j = mnew - 1
        while j >= 1:  # loop 825
            if hss[j] < hs[jenv]:
                break
            j -= 1
        jenv = j + 1
    else:
        jenv = mnew
    if jcore > 1:
        for i in range(1, jcore + 1):
            lc[i] = True
        jbeg = jcore + 1
    else:
        jbeg = 1
    if jenv < mnew:
        for i in range(jenv, mnew + 1):
            lc[i] = True
        jend = jenv - 1
    else:
        jend = mnew
    if not (jend < 1 or jbeg > mnew):
        for j in range(jbeg, jend + 1):  # loop 829
            lc[j] = False

    # Every variable on the new points (Fortran lines 614–704).
    _interp_nb(htt0, m, mnew, hss, hpo, hto, hs, mw)
    _interp_nb(hpp0, m, mnew, hss, hpo, hto, hs, mw)
    _interp_nb(hll0, m, mnew, hss, hpo, hto, hs, mw)
    _interp_nb(hrr0, m, mnew, hss, hpo, hto, hs, mw)
    for i in range(1, iend + 1):
        _interp_nb(hcomp[i], m, mnew, hss, hpo, hto, hs, mw)
        _interp_nb(hcompp[i], m, mnew, hss, hpo, hto, hs, mw)
    _interp_nb(drate0, m, mnew, hss, hpo, hto, hs, mw)
    _osplin_nb(hss, hpo, hs, hp, m, mnew, mw)
    _osplin_nb(hss, hro, hs, hr, m, mnew, mw)
    _osplin_nb(hss, hlo, hs, hl, m, mnew, mw)
    _osplin_nb(hss, hto, hs, ht, m, mnew, mw)
    _osplin_nb(hss, hdo, hs, hd, m, mnew, mw)
    return 0, iflag, too_many, mnew, jcore, jenv


@accel.njit(_nrt=False)
def _transfer_nb(mnew: int, hs: np.ndarray, hp: np.ndarray, ht: np.ndarray, hr: np.ndarray, hl: np.ndarray,
                 hd: np.ndarray, hss: np.ndarray, hpo: np.ndarray, hto: np.ndarray, hro: np.ndarray, hlo: np.ndarray,
                 hdo: np.ndarray) -> None:
    """The transfer of the new points (Fortran lines 745–762), compiled."""
    for j in range(1, mnew + 1):
        hs[j] = hss[j]
        hp[j] = hpo[j]
        ht[j] = hto[j]
        hr[j] = hro[j]
        hl[j] = hlo[j]
        hd[j] = hdo[j]


@accel.njit(_nrt=False)
def _masses_nb(m: int, hs: np.ndarray, hs1: np.ndarray, hs2: np.ndarray, clndp: float, cln: float,
               hstot: float) -> None:
    """The masses HS1 and HS2 (Fortran lines 775–785), compiled."""
    ds3 = math.exp(clndp * hs[1])
    ds2 = -ds3
    for i in range(2, m + 1):  # loop 1030
        ds1 = ds2
        ds2 = ds3
        ds3 = math.exp(clndp * hs[i])
        hs1[i - 1] = ds2
        hs2[i - 1] = 0.5 * (ds3 - ds1)
    hs1[m] = ds3
    hs2[m] = math.exp(cln * hstot) - 0.5 * (ds2 + ds3)


def _inertia(m: int, hs2: np.ndarray, hr: np.ndarray, hi: np.ndarray, cc23: float, cln: float) -> None:
    """The first guess of the shells' moments of inertia (Fortran lines 788–790), with libmvec's EXP where the
    Fortran's loop is vectorized; compiled as `_inertia_nb`."""
    for i in range(1, m + 1):
        if _vector_loop(1, m, i):
            hi[i] = cc23 * hs2[i] * _vexp(cln * 2.0 * hr[i])
        else:
            hi[i] = cc23 * hs2[i] * math.exp(cln * 2.0 * hr[i])


def _omega_rates(m: int, hr: np.ndarray, hs: np.ndarray, omega: np.ndarray, tho: np.ndarray, qwrst: np.ndarray,
                 cln: float, cgl: float) -> None:
    """The quantities for the time evolution of the angular velocity (Fortran lines 871–879), with libmvec's EXP
    where the Fortran's loop is vectorized; compiled as `_omega_rates_nb`."""
    for i in range(2, m + 1):
        dw = omega[i] - omega[i - 1]
        wmid = 0.5 * (omega[i] + omega[i - 1])
        fac = (2.0 * (hr[i] + hr[i - 1]) - 0.5 * (hs[i] + hs[i - 1])
               - cgl)
        if _vector_loop(2, m, i):
            dr = _vexp(cln * hr[i]) - _vexp(cln * hr[i - 1])
            tho[i] = _vexp(cln * fac) * wmid * dw / dr
        else:
            dr = math.exp(cln * hr[i]) - math.exp(cln * hr[i - 1])
            tho[i] = math.exp(cln * fac) * wmid * dw / dr
        qwrst[i] = dw / dr


# The kernel's libmvec names (the ctypes function, or the scalar one without libmvec), rebound to the kernels' below.
_vexp = libmvec.exp
_vector_loop = libmvec.vector_loop
_inertia_nb = accel.njit_as(_inertia, _vexp=libmvec.exp_nb, _vector_loop=libmvec.vector_loop_nb)
_omega_rates_nb = accel.njit_as(_omega_rates, _vexp=libmvec.exp_nb, _vector_loop=libmvec.vector_loop_nb)
