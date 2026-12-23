"""Python version of starin.f (YREC 7be4133 with its pull requests' fixes): the starting model of a run,
read from file or kept, and prepared for evolution.

Functions
---------
starin : The starting model (plain Python: file I/O; called once a run's kind card).
_new_fitting_point : The block for LSENV0, the envelope's fitting point moved.
_set_debhu : The composition for the Debye-Hueckel correction.
_e : Fortran's 0PEw.d.

"""

import math

import numpy as np

from pyrec._translated.atmosphere import cenv_mod
from pyrec._translated.convection import comp2_mod
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.eos import debhu_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.convection import dpmix_mod
from pyrec._translated.atmosphere import envstruct_mod
from pyrec._translated.io import iounits_mod
from pyrec.support import libmvec
from pyrec._translated.opacity import newopac_mod
from pyrec._translated.io import nmlbypass_mod  # noqa: F401 (USEd; no member read here)
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod
from pyrec._translated.rotation import oldrot_mod
from pyrec._translated.mass_loss import ovrtrn_mod
from pyrec._translated.control import runloop_mod
from pyrec._translated.atmosphere.envint import envint
from pyrec.support.hook import eqstat  # the installed EOS family's plain code
from pyrec._translated.rotation.fpft import fpft
from pyrec._translated.io.getmodel2 import getmodel2
from pyrec._translated.mass_loss.gettau import gettau
from pyrec._translated.io.getyrec7 import getyrec7
from pyrec._translated.rotation.momi import momi
from pyrec._translated.convection.ovrot import ovrot
from pyrec._translated.control.rscale import rscale
from pyrec._translated.eos.setscv import setscv
from pyrec._translated.opacity.surfopac import surfopac
from pyrec.support import hook as families  # the installed families: PHYSIC's work and convection

JSON = dimensions_mod.json

# DATA ATOMWT: atomic weights of the 12 elements of V (index 0 unused).
ATOMWT = np.array([0.0, 23.0, 26.99, 24.32, 55.86, 28.1, 12.015, 1.008,
                   16.0, 14.01, 39.96, 20.19, 4.004])

# Local arrays kept between calls (SAVE).
mxzone = np.zeros((13, 3), dtype=int)
mrzone = np.zeros((14, 3), dtype=int)
lcz = np.zeros(JSON + 1, dtype=bool)


def _set_debhu(hcomp: np.ndarray, m: int) -> None:
    """The composition for the Debye-Hueckel correction, at shell m, into debhu_mod (hcomp: shape
    `(NSPEC + 1, JSON + 1)`)."""
    debhu_mod.xxdh = hcomp[1, m]
    debhu_mod.yydh = hcomp[2, m] + hcomp[4, m]
    debhu_mod.zzdh = hcomp[3, m]
    debhu_mod.zdh[1] = hcomp[5, m] + hcomp[6, m]
    debhu_mod.zdh[2] = hcomp[7, m] + hcomp[8, m]
    debhu_mod.zdh[3] = hcomp[9, m] + hcomp[10, m] + hcomp[11, m]


def _e(x: float, w: int, d: int) -> str:
    """Fortran's 0PEw.d: a mantissa in [0.1, 1)."""
    if not math.isfinite(x):
        return iounits_mod.not_finite(x, w)
    # The mantissa rounded once, by Python's correctly rounded E format; the leading 0 dropped where
    # the field is too narrow, the E dropped for an exponent beyond 99, as gfortran does.
    m, ex = f"{x:.{d - 1}E}".split('E')
    sign = '-' if m.startswith('-') else ''
    digits = m.lstrip('-').replace('.', '')
    ex = 0 if x == 0 else int(ex) + 1
    exp = f"E{ex:+03d}" if abs(ex) <= 99 else f"{ex:+04d}"
    text = f"{sign}0.{digits}{exp}"
    if len(text) > w:
        text = f"{sign}.{digits}{exp}"
    return text.rjust(w) if len(text) <= w and abs(ex) <= 999 else '*' * w


def starin(bl: float, cfenv: np.ndarray, dage: float, ddage: float, delts: float, deltsh: float, eta2: np.ndarray,
           fp: np.ndarray, ft: np.ndarray, ftri: float, hcomp: np.ndarray, hd: np.ndarray, hi: np.ndarray,
           hjm: np.ndarray, hkerot: np.ndarray, hl: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray,
           hs1: np.ndarray, hs2: np.ndarray, hstot: float, ht: np.ndarray, ikut: int, istore: int, jenv: int,
           large: bool, lc: np.ndarray, lnew: bool, m: int, model: int, nk: int, omega: np.ndarray, ps: np.ndarray,
           qiw: np.ndarray, r0: np.ndarray, rs: np.ndarray, sjtot: float, skerot: float, smass: float, teffl: float,
           tlumx: np.ndarray, tril: np.ndarray, trit: np.ndarray, ts: np.ndarray, vel: float, hg: np.ndarray,
           v: np.ndarray, cmixl: float, compmix: str) -> tuple[float, float, float, float, float, float, float, int,
           int, bool, int, int, float, float, float, float, float, str]:
    """Provide the starting model of run nk: read it from the unit IFIRST
    (YREC7 or MODEL2 format) or keep the one in memory, then prepare it:
    change the mixture of a homogeneous model, extend the core inward,
    rescale, move the envelope's fitting point, compute the shell masses,
    the rotation quantities, the surface composition, and the first
    physics, convection zones and overturn time.

    Translates: starin.f#STARIN (7be4133 with its pull requests' fixes)

    Parameters
    ----------
    hs, hr, hl, hp, ht, hd, hs1, hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model (index 0 unused), changed in place.
    hcomp : np.ndarray, shape: `(NSPEC + 1, JSON + 1)`, dtype: ``float64``
        The abundances, hcomp[species, shell], changed in place.
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convective flags, changed in place.
    omega, eta2, fp, ft, hi, hjm, hkerot, qiw, r0, hg : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rotation arrays, changed in place.
    trit, tril, ps, ts, rs : np.ndarray, shape: `(4,)`, dtype: ``float64``
        The envelope triangle, changed in place.
    cfenv : np.ndarray, shape: `(10,)`, dtype: ``float64``
        The triangle's plane, changed in place.
    tlumx : np.ndarray, dtype: ``float64``
        The luminosities by source, changed in place.
    v : np.ndarray, dtype: ``float64``
        The surface mixture's relative mass fractions.
    bl, teffl, hstot, smass, dage, ddage, sjtot, skerot, ftri : float
        log L/Lsun, log Teff, log M, M/Msun, the age and its step, the totals, the triangle's orientation.
    istore, model, m : int
        The envelope store's count, the model number, the number of points.
    nk : int
        The run (kind card) number.
    jenv : int
        Read only, for the spots.
    large : bool
        The previous model failed: stop.
    cmixl : float
        The run's mixing length.
    compmix : str
        The mixture's name (set by the readers).
    delts, deltsh, vel : float
        Output only.
    ikut : int
        Output only.
    lnew : bool
        Output only.

    Returns
    -------
    tuple
        (bl, dage, ddage, delts, deltsh, ftri, hstot, ikut, istore, lnew, m, model, sjtot, skerot, smass, teffl,
        vel, compmix).

    """

    c = constants_mod
    nml = nmlpar_mod
    es = envstruct_mod
    ishort = iounits_mod.ishort

    # A failed previous model stops the run (Fortran lines 227–236).
    if large:
        iounits_mod.write(ishort, " " + ">" * 39 + "<" * 40 + "\n"
                          "STARIN:        ***** RUN STOPPED *****")
        iounits_mod.write(ishort,
                          "STARIN: ***** MODEL FAILED TO CONVERGE *****")
        raise SystemExit(1)

    # Fortran lines 241–248.
    ikut = 0
    iread = iounits_mod.ifirst
    vel = 0.0
    qdt = -1.0
    qdp = 1.0

    # Without LFIRST, the model in memory is kept (GOTO 3000), and rescaled
    # below (Fortran lines 250–263).
    if nml.lfirst[nk]:
        # Read the starting model; its first four characters give the
        # format (Fortran lines 266–308).
        iounits_mod.rewind(iread)
        atemp = iounits_mod.read(iread)[:4]  # format 10, A4
        # The readers return every scalar argument except the units, in
        # argument order.
        if atemp == "NMOD":
            iounits_mod.write(ishort, "STARIN:  Input model has YREC7 format")
            (bl, cmixl0, dage, ddage, ftri, hstot, jcore0, jenv0, lexcom0,
             lrot0, m, model, smass, teffl, atm, eos, hik, ldify0, ldifz0,
             ldisk0, linstb0, ljdot00, lok, lovstc0, lovste0, lovstm0,
             lpurez0, lsemic0, compmix, pdisk0, tdisk0, wmax0) = getyrec7(
                bl, cfenv, 0.0, dage, ddage, ftri, hcomp, hd, hl, hp, hr, hs,
                hstot, ht, iread, ishort, 0, 0, lc, False, False, m, model,
                omega, ps, rs, smass, teffl, tlumx, tril, trit, ts, "", "",
                "", False, False, False, False, False, "", False, False,
                False, False, False, compmix, 0.0, 0.0, 0.0)
        elif atemp == "MOD2":
            iounits_mod.write(ishort,
                              "STARIN:  Input model has MODEL2 format")
            (bl, cmixl0, dage, ddage, ftri, hstot, jcore0, jenv0, lexcom0,
             lrot0, m, model, smass, teffl, atm, eos, hik, ldify0, ldifz0,
             ldisk0, linstb0, ljdot00, lok, lovstc0, lovste0, lovstm0,
             lpurez0, lsemic0, compmix, pdisk0, tdisk0, wmax0) = getmodel2(
                bl, cfenv, 0.0, dage, ddage, ftri, hcomp, hd, hl, hp, hr, hs,
                hstot, ht, iread, 0, 0, lc, False, False, m, model, omega,
                ps, rs, smass, teffl, tlumx, tril, trit, ts, "", "", "",
                False, False, False, False, False, "", False, False, False,
                False, False, compmix, 0.0, 0.0, 0.0)
        else:
            iounits_mod.write(ishort, "STARIN: ***** RUN TERMINATED, "
                              "INVALID INPUT MODEL FILE.  *****")
            raise SystemExit(3)

        # The step in seconds (ddage in years) (Fortran lines 310–314).
        delts = c.csecyr * ddage
        deltsh = abs(delts)
        comp_mod.stotal = hstot

        # An evolved model: warn if its mixing length or composition switch
        # differs from the run's (the run is no longer stopped) (Fortran
        # lines 316–344).
        # Question (see the page): should a mismatch still stop the run?
        if model > 0:
            lmixl = True
            if cmixl0 > 0.0:
                lmixl = abs(cmixl - cmixl0) < 2.0e-3
            # A wrong mixing length, or a model whose composition switch differs from the run's, is reported, with
            # the model's switch LEXCOM0 (YREC's pull request #77: the test was (.NOT.LMIXL .OR. LEXCOM0)
            # .NEQV. LEXCOM, since .NEQV. binds less tightly than .OR., and it printed the unset LEXCP0).
            if (not lmixl) or (lexcom0 != nml.lexcom):
                text = (" ERROR IN SUBROUTINE STARIN\n USER PARAMETERS"
                        " OF WRONG TYPE FOR INITIAL MODEL\n MIXING LENGTH -"
                        f" USER DESIRES{cmixl:7.3f} MODEL MIX LENGTH"
                        f"{cmixl0:7.3f}\n EXTENDED COMP-USER DESIRES "
                        f"{'T' if nml.lexcom else 'F'} MODEL USED "
                        f"{'T' if lexcom0 else 'F'}")  # format 1040
                iounits_mod.write(ishort, text)
                iounits_mod.write(iounits_mod.iowr, text)

        # A new envelope, the surface X and Z, and rotation (Fortran lines
        # 346–387).
        istore = 0
        ftri = 1.0
        lnew = True  # the envelope is always recomputed
        comp_mod.xnew = hcomp[1, m]
        comp_mod.znew = hcomp[3, m]

        if nml.lrot:
            if nml.lwnew:
                for i in range(1, m + 1):  # loop 540
                    omega[i] = nml.wnew
        else:
            for i in range(1, JSON + 1):  # loop 570
                fp[i] = 1.0
                ft[i] = 1.0
        iounits_mod.rewind(iread)

        # Change the mixture, only of a homogeneous model (MHP 10/24)
        # (Fortran lines 390–468).
        testmix = np.zeros(16)
        homogeneous = True
        if nml.lmixture or nml.lisotope:
            for i in range(1, 16):
                testmix[i] = hcomp[i, 1]
            for j in range(2, m + 1):
                for i in range(1, 16):
                    test = abs(hcomp[i, j] - testmix[i])
                    if test > 1.0e-6:
                        text = (f"SPECIES {i:3d} IN SHELL {j:5d} DIFFERS FROM"
                                f" CENTER BY {_e(test, 12, 4)} MIX NOT"
                                f" MODIFIED IN EVOLVED MODEL")  # format 592
                        print(text)
                        iounits_mod.write(ishort, text)
                        homogeneous = False
                        break
                if not homogeneous:
                    break  # GOTO 602
        if homogeneous:
            if nml.lmixture:
                # Scale C, N and O so that each element's share of Z is
                # FRAC_C, FRAC_N, FRAC_O.
                tot_c = (testmix[5] + testmix[6]) / testmix[3]
                tot_n = (testmix[7] + testmix[8]) / testmix[3]
                tot_o = (testmix[9] + testmix[10] + testmix[11]) / testmix[3]
                rat_c = nml.frac_c / tot_c
                rat_n = nml.frac_n / tot_n
                rat_o = nml.frac_o / tot_o
                print(nml.frac_c, nml.frac_n, nml.frac_o)
                for i in range(5, 7):
                    for j in range(1, m + 1):
                        hcomp[i, j] = rat_c * hcomp[i, j]
                for i in range(7, 9):
                    for j in range(1, m + 1):
                        hcomp[i, j] = rat_n * hcomp[i, j]
                for i in range(9, 12):
                    for j in range(1, m + 1):
                        hcomp[i, j] = rat_o * hcomp[i, j]
                text = ("CNO MIX CHANGED IN STARIN. OLD C12 C13 N14"
                        " N15 O16 O17 O18 "
                        + "".join(_e(testmix[k], 12, 4) for k in range(5, 12))
                        + " NEW "
                        + "".join(_e(hcomp[k, 1], 12, 4)
                                  for k in range(5, 12)))  # format 594
                print(text)
                iounits_mod.write(ishort, text)
            if nml.lisotope:
                # Impose 12C/13C and 16O/18O at fixed sums, and the light
                # elements' initial values.
                # R14_15, R16_17 are not applied (unused?).
                # Suspected bug (see the page): the defaults of R16_18 and
                # R16_17 look swapped.
                sum_c = hcomp[5, 1] + hcomp[6, 1]
                sum_o = hcomp[9, 1] + hcomp[11, 1]
                for j in range(1, m + 1):
                    hcomp[4, j] = nml.xhe3_ini
                    hcomp[5, j] = nml.r12_13 * sum_c / (1.0 + nml.r12_13)
                    hcomp[6, j] = sum_c / (1.0 + nml.r12_13)
                    hcomp[9, j] = nml.r16_18 * sum_o / (1.0 + nml.r16_18)
                    hcomp[11, j] = sum_o / (1.0 + nml.r16_18)
                    hcomp[12, j] = nml.xh2_ini
                    hcomp[13, j] = nml.xli6_ini
                    hcomp[14, j] = nml.xli7_ini
                    hcomp[15, j] = nml.xbe9_ini
                text = ("CNO ISOTOPES AND LIGHT ELEMENTS CHANGED IN "
                        "STARIN. OLD HE3 C12 C13 N14 N15 O16 O17 O18 H2 LI6 "
                        "LI7 BE9"
                        + "".join(_e(testmix[k], 12, 4) for k in range(4, 16))
                        + " NEW "
                        + "".join(_e(hcomp[k, 1], 12, 4)
                                  for k in range(4, 16)))  # format 593
                print(text)
                iounits_mod.write(ishort, text)
        # label 602

    # label 3000
    # Extend the model inward by MCORE points (MHP 9/98, 9/14) (Fortran
    # lines 469–576).
    if nml.lcore and nml.lfirst[nk]:
        nml.mcore = int(math.log10(nml.fcore) / nml.hpttol[2]) + 1
        nml.fcore = float(nml.mcore) * nml.hpttol[2]  # now a log offset
        mn = m + nml.mcore
        if mn > JSON:
            iounits_mod.write(ishort, "STARIN: Unable to extend core inward "
                              "- JSON too small")
            iounits_mod.write(ishort, f"STARIN: Required size ={mn:8d}"
                              f", JSON = {JSON:8d}")
            iounits_mod.write(ishort, "STARIN:  ***** RUN TERMINATED *****")
            raise SystemExit(3)
        ds = nml.hpttol[2]
        mcore = nml.mcore
        # Shift the old points outward.
        # Suspected bug (see the page): hd is not shifted.
        for i in range(m, 0, -1):
            hs[i + mcore] = hs[i]
            hr[i + mcore] = hr[i]
            hl[i + mcore] = hl[i]
            hp[i + mcore] = hp[i]
            ht[i + mcore] = ht[i]
            lc[i + mcore] = lc[i]
            for j in range(1, 16):
                hcomp[j, i + mcore] = hcomp[j, i]
            omega[i + mcore] = omega[i]
        mp1 = mcore + 1
        rhoc = hd[1]
        # DEL from the first two shifted points, so that it is not 0/0 when MCORE = 1 (YREC's pull request #76:
        # points 1 and 2 were used).
        dele = (ht[mp1 + 1] - ht[mp1]) / (hp[mp1 + 1] - hp[mp1])
        hlc = hl[1]
        facd = hp[mp1] - hd[mp1] - ht[mp1]
        # Inward at constant density, energy generation and gradient.
        for i in range(mcore, 0, -1):
            hs[i] = hs[i + 1] - ds
            hr[i] = c.cc13 * (hs[i] - c.c4pi3l - rhoc)
            hl[i] = math.exp(c.cln * (hs[i] - hs[mp1])) * hlc
            pp = hp[i + 1]
            temp = math.exp(c.cln * (c.cgl + 2.0 * hs[i] - c.c4pil - pp
                                     - 4.0 * hr[i]))
            pp = pp + 0.5 * temp * ds
            temp = math.exp(c.cln * (c.cgl + 2.0 * hs[i] - c.c4pil - pp
                                     - 4.0 * hr[i]))
            hp[i] = hp[i + 1] + temp * ds
            lc[i] = lc[mp1]
            ht[i] = ht[i + 1] + temp * dele * ds
            omega[i] = omega[mp1]
            for j in range(1, 16):
                hcomp[j, i] = hcomp[j, mp1]
            hd[i] = hp[i] - ht[i] - facd
        m = mn

    # Rescale (Fortran lines 578–580).
    if runloop_mod.iresca[nk] != 1:
        hstot, smass = rscale(hl, hcomp, hs, hstot, m, nk, smass, lc)

    # Move the envelope's fitting point to SENV0 (Fortran lines 582–875).
    if cenv_mod.lsenv0:
        # (In one branch EQSTAT and TPGRAD set STARIN's qdt, qdp and vel.)
        m, lnew, qdt, qdp, vel = _new_fitting_point(
            hcomp, hd, hjm, hl, hp, hr, hs, ht, lc, omega, m, bl, teffl,
            hstot, jenv, lnew, qdt, qdp, vel, cmixl)

    # Shell masses (Fortran lines 877–887).
    ds3 = math.exp(c.cln * hs[1])
    ds2 = -ds3
    for i in range(2, m + 1):  # loop 120
        ds1 = ds2
        ds2 = ds3
        ds3 = math.exp(c.cln * hs[i])
        hs1[i - 1] = ds2
        hs2[i - 1] = 0.5 * (ds3 - ds1)
    hs1[m] = ds3
    hs2[m] = math.exp(c.cln * hstot) - 0.5 * (ds2 + ds3)

    # Rotation: distortion, moments of inertia, J and kinetic energy
    # (Fortran lines 889–913).
    if nml.lrot:
        fpft(hd, hr, hs, m, omega, eta2, fp, ft, hg, r0)
        momi(eta2, hr, hs, hs2, 1, m, omega, r0, hi, qiw)
        sumj = 0.0
        sumke = 0.0
        for i in range(1, m + 1):  # loop 550
            hj = omega[i] * hi[i]
            hjm[i] = hj / hs2[i]
            hkerot[i] = 0.5 * omega[i] * hj
            sumj = sumj + hj
            sumke = sumke + hkerot[i]
        iounits_mod.write(ishort,
                          f" TOTAL J OF STAR - PREVIOUS {sjtot:21.13E} NEW "
                          f"{sumj:21.13E}\n TOTAL ROTATIONAL K.E. OF STAR - "
                          f"PREVIOUS {skerot:21.13E} NEW {sumke:21.13E}")
        sjtot = sumj
        skerot = sumke

    # The surface composition, for the first run only (Fortran lines
    # 915–954).
    # Question (see the page): skipped for later runs.
    if nk <= 1:
        if not newopac_mod.llaol:
            for i in range(1, 13):
                v[i] = nml.vnew[i]
        comp_mod.xenv = comp_mod.xnew
        comp_mod.zenv = comp_mod.znew
        comp2_mod.yenv = 1.0 - comp_mod.xenv - comp_mod.zenv - hcomp[4, m]
        comp2_mod.y3env = hcomp[4, m]
        vsum = v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[8] + v[9] + v[10] \
            + v[11]
        comp_mod.zenvm = comp_mod.zenv * (vsum - v[6] - v[8] - v[9]) / vsum
        fv = comp_mod.zenv / vsum
        v[7] = comp_mod.xenv / fv
        v[12] = (1.0 - comp_mod.xenv - comp_mod.zenv) / fv
        vsum = 0.0
        for i in range(1, 13):  # loop 610
            v[i] = fv * v[i] / ATOMWT[i]
            vsum = vsum + v[i]
        # The inverse mean atomic weight per ion (the Fortran's comment
        # says the mean atomic weight of the surface Z).
        comp_mod.amuenv = vsum
        fv = 1.0 / comp_mod.amuenv
        for i in range(1, 13):  # loop 620
            comp_mod.fxenv[i] = v[i] * fv

    # label 630: the surface opacities and the SCV EOS (Fortran lines
    # 955–962).
    surfopac(comp_mod.xenv)
    if nml.lscv:
        setscv()

    # Save the old model (Fortran lines 964–985).
    om = oldmod_mod
    for i in range(1, m + 1):  # loop 710
        om.hpo[i] = hp[i]
        om.hto[i] = ht[i]
        om.hro[i] = hr[i]
        om.hlo[i] = hl[i]
        # Loop-invariant, as in the Fortran.
        om.tefflo = teffl
        om.hlsuro = hl[m]
    if nml.lrot:
        for i in range(1, m + 1):  # loop 720
            oldrot_mod.wold[i] = omega[i]

    # The first physics and convection zones (Fortran lines 987–1044).
    # PHYSIC, by the installed EOS, opacity, and convection families (hook.profiles; PYREC_FAMILIES=0: physic).
    families.profiles(fp, ft, hcomp, hd, hg, hl, hp, hr, hs, ht, lc, m, teffl, cmixl)
    nrzone, nzone = ovrot(hcomp, hd, hp, hr, hs, ht, lc, m, lcz, mrzone,
                          mxzone, 0, 0)

    # Keep the starting model's rotation convective flags for CRRECT's
    # GETROT (Fortran lines 1045–1050).
    for i in range(1, m + 1):
        om.lczo[i] = lcz[i]

    # The overturn time and photospheric pressure (Fortran lines 1051–1057).
    # The module array ENVR is passed as GETTAU's scalar RBCZ, so ENVR(1)
    # receives the base's radius (KNOWN_ISSUES.md lists it).
    # pyrec: the starting model's surface species, which GETTAU's envelope
    # takes for those beyond X, Y, and Z (hook.envelope_composition), before
    # main.f has the model's M.
    families.set_surface(hcomp, m)
    es.envr[1] = gettau(hcomp, hr, hp, hd, hs1, ht, fp, ft, teffl, hstot,
                        bl, m, lc, es.envr[1], cmixl)
    ovrtrn_mod.taucz0 = ovrtrn_mod.taucz
    ovrtrn_mod.pphot0 = ovrtrn_mod.pphot
    ovrtrn_mod.fracstep = 0.5

    return (bl, dage, ddage, delts, deltsh, ftri, hstot, ikut, istore, lnew,
            m, model, sjtot, skerot, smass, teffl, vel, compmix)


def _new_fitting_point(hcomp: np.ndarray, hd: np.ndarray, hjm: np.ndarray, hl: np.ndarray, hp: np.ndarray,
                       hr: np.ndarray, hs: np.ndarray, ht: np.ndarray, lc: np.ndarray, omega: np.ndarray, m: int,
                       bl: float, teffl: float, hstot: float, jenv: int, lnew: bool, qdt: float, qdp: float,
                       vel: float, cmixl: float) -> tuple[int, bool, float, float, float]:
    """STARIN's block for LSENV0 (labels 575-599): move the envelope's
    fitting point to SENV0, deeper (drop shells, interpolate the new last
    one) or shallower (integrate an envelope and take its points down to
    the new fitting mass as interior shells). Returns (m, lnew, qdt, qdp,
    vel): STARIN's arguments, which the physics of one branch sets
    (Fortran lines 597–875)."""

    c = constants_mod
    nml = nmlpar_mod
    ce = cenv_mod
    es = envstruct_mod
    ishort = iounits_mod.ishort

    # The sign and the minimum of SENV0 (Fortran lines 598–602).
    # Question (see the page): the smallest envelope.
    if ce.senv0 > 0.0:
        ce.senv0 = -ce.senv0
    if ce.senv0 > -1.0e-12:
        ce.senv0 = -1.0e-12
    comp_mod.senv = hs[m] - hstot
    senv1 = comp_mod.senv

    # Leave the fitting point alone when the request matches the current
    # one to within roundoff (SENV is a difference of two log masses near
    # 33): 100 ulps of HSTOT, Fortran's EPSILON for REAL*8 (Fortran lines
    # 605–618).
    senvtol = 1.0e2 * np.finfo(np.float64).eps * abs(hstot)
    if abs(comp_mod.senv - ce.senv0) <= senvtol:
        return m, lnew, qdt, qdp, vel  # GOTO 599
    jend = 11
    if nml.lexcom:
        jend = 15

    if ce.senv0 < comp_mod.senv:
        # A deeper fitting point: drop the shells beyond it (Fortran lines
        # 619–696).
        hsend = hstot + ce.senv0
        i = 0
        for ii in range(m - 1, 0, -1):  # loop 575
            if hs[ii] < hsend:
                i = ii
                break  # to label 580
        else:
            iounits_mod.write(ishort,
                              f"     ERROR IN SUBROUTINE STARIN\n     DESIRED"
                              f" ENVELOPE MASS{ce.senv0:22.13E} TOO LARGE\n"
                              f"     ENVELOPE MASS NOT CHANGED")  # format 576
            return m, lnew, qdt, qdp, vel  # GOTO 599

        # label 580: the new last shell.
        m = i + 1
        comp_mod.senv = ce.senv0
        fs = (hsend - hs[i]) / (hs[i + 1] - hs[i])
        hs[m] = hsend
        hd[m] = hd[i] + fs * (hd[i + 1] - hd[i])
        hl[m] = hl[i] + fs * (hl[i + 1] - hl[i])
        hp[m] = hp[i] + fs * (hp[i + 1] - hp[i])
        hr[m] = hr[i] + fs * (hr[i + 1] - hr[i])
        ht[m] = ht[i] + fs * (ht[i + 1] - ht[i])
        for j in range(1, jend + 1):  # loop 585
            hcomp[j, m] = hcomp[j, i]
        comp_mod.xnew = hcomp[1, m]
        comp_mod.znew = hcomp[3, m]
        if nml.lrot:
            omega[m] = omega[i] + fs * (omega[i + 1] - omega[i])
        if lc[i] and lc[i + 1]:
            lc[m] = True
        elif not lc[i] and not lc[i + 1]:
            lc[m] = False
        else:
            # Between a convective and a radiative shell: let the physics
            # decide (EQSTAT is always called for such a shell).
            lderiv = False
            latmo = True
            ksaha = 0
            x = hcomp[1, m]
            z = hcomp[3, m]
            pl = hp[m]
            tl = ht[m]
            dl = hd[m]
            b = hl[m]
            rl = hr[m]
            sl = hs[m]
            fpl = 1.0
            ftl = 1.0
            if nml.ldh:
                _set_debhu(hcomp, m)
            fxion = np.zeros(4)
            (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp,
             qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha) = eqstat(
                tl, 0.0, pl, 0.0, dl, 0.0, x, z, 0.0, 0.0, 0.0, fxion, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, lderiv, latmo, ksaha)
            o, ol, qod, qot = families.opacity().plain(dl, tl, x, z, np.ascontiguousarray(hcomp[:, m]), fxion)
            dpmix_mod.iovim = -1
            (dele, delr, qact, qacp, qacr, vel, lconv) = families.convection().plain(  # the convection family's
                tl, t, pl, p, d, rl, sl, b, o, qdt, qdp, qot, qod, qcp, 0.0,
                0.0, dela, qdtt, qdtp, qat, qap, 0.0, 0.0, 0.0, qcpt, qcpp,
                vel, lderiv, False, fpl, ftl, teffl, cmixl)
            hd[m] = dl
            lc[m] = lconv
    else:
        # A shallower fitting point: integrate an envelope from the surface
        # at fixed steps HPTTOL(8), and take its points down to SENV0
        # (Fortran lines 697–747).
        mm = m
        emax0 = nml.envmax
        emin0 = nml.envmin
        ebeg0 = nml.envbeg
        nml.envmax = nml.hpttol[8]
        nml.envmin = nml.hpttol[8]
        nml.envbeg = nml.hpttol[8]
        lsbc0 = False
        lprt = True
        katm = 0
        kenv = 0
        ksaha = 0
        b = math.exp(c.cln * bl)
        rl = 0.5 * (bl + c.clsunl - 4.0 * teffl - c.c4pil - c.csigl)
        gl = c.cgl + comp_mod.stotal - rl - rl
        x = hcomp[1, m]
        z = hcomp[3, m]
        fpl = 1.0
        ftl = 1.0
        ixx = 0
        plim = hp[m]
        lpulpt = False
        if nml.ldh:
            _set_debhu(hcomp, m)
        idum = 0
        # For spotted stars, the ambient temperature (G Somers 10/14).
        if jenv == m and nml.spotf != 0.0 and nml.spotx != 1.0:
            ateffl = teffl - 0.25 * math.log10(
                nml.spotf * nml.spotx**4.0 + 1.0 - nml.spotf)
        else:
            ateffl = teffl
        dum1 = np.zeros(5)
        dum2 = np.zeros(4)
        dum3 = np.zeros(4)
        dum4 = np.zeros(4)
        rl, idum, katm, kenv, ksaha = envint(
            b, fpl, ftl, gl, hstot, ixx, lprt, lsbc0, plim, rl, ateffl, x, z,
            dum1, idum, katm, kenv, ksaha, dum2, dum3, dum4, lpulpt, cmixl)
        nml.envmax = emax0
        nml.envmin = emin0
        nml.envbeg = ebeg0
        comp_mod.senv = ce.senv0
        if m + es.numenv >= JSON:
            raise SystemExit(9999)

        # Shift the envelope to match the last interior point, dropping its
        # first point (Fortran lines 748–767).
        dp = hp[m] - es.envp[1]
        dd = hd[m] - es.envd[1]
        dt = ht[m] - es.envt[1]
        dr = hr[m] - es.envr[1]
        for j in range(1, es.numenv):
            es.envd[j] = es.envd[j + 1] + dd
            es.envp[j] = es.envp[j + 1] + dp
            es.envr[j] = es.envr[j + 1] + dr
            es.envs[j] = es.envs[j + 1]
            es.envt[j] = es.envt[j + 1] + dt
            es.envx[j] = es.envx[j + 1]
            es.envz[j] = es.envz[j + 1]
            es.lcenv[j] = es.lcenv[j + 1]
        es.numenv = es.numenv - 1

        # The envelope's points down to the fitting mass become shells
        # (Fortran lines 768–841).
        senv = comp_mod.senv
        stotal = comp_mod.stotal
        reached = False
        for j in range(m + 1, m + es.numenv + 1):
            jm = j - m
            hl[j] = hl[m]
            if es.envs[jm] <= senv:
                hd[j] = es.envd[jm]
                hp[j] = es.envp[jm]
                hr[j] = es.envr[jm]
                hs[j] = es.envs[jm] + stotal
                ht[j] = es.envt[jm]
                hcomp[1, j] = es.envx[jm]
                hcomp[3, j] = es.envz[jm]
                for k in range(4, jend + 1):
                    hcomp[k, j] = hcomp[k, m]
                hcomp[2, j] = 1.0 - hcomp[1, j] - hcomp[3, j] - hcomp[4, j]
                lc[j] = es.lcenv[jm]
            else:
                # The last new point, interpolated to the fitting mass.
                if jm == 1:
                    x0 = hs[m]
                    x1 = stotal + senv
                    x2 = es.envs[jm] + stotal
                    if x2 - x0 < 1.0e-14:
                        raise SystemExit(9998)
                    fx = (x1 - x0) / (x2 - x0)
                    hd[j] = hd[m] + fx * (es.envd[jm] - hd[m])
                    hp[j] = hp[m] + fx * (es.envp[jm] - hp[m])
                    hr[j] = hr[m] + fx * (es.envr[jm] - hr[m])
                    hs[j] = x1
                    ht[j] = ht[m] + fx * (es.envt[jm] - ht[m])
                    # Suspected bug (see the page): the sign is reversed here.
                    hcomp[1, j] = hcomp[1, m] + fx * (hcomp[1, m]
                                                      - es.envx[jm])
                    hcomp[3, j] = hcomp[3, m] + fx * (hcomp[3, m]
                                                      - es.envz[jm])
                    for k in range(4, jend + 1):
                        hcomp[k, j] = hcomp[k, m]
                    hcomp[2, j] = (1.0 - hcomp[1, j] - hcomp[3, j]
                                   - hcomp[4, j])
                    lc[j] = bool(es.lcenv[jm] or lc[m])
                else:
                    x0 = es.envs[jm - 1] + stotal
                    x1 = stotal + senv
                    x2 = es.envs[jm] + stotal
                    if x2 - x0 < 1.0e-14:
                        raise SystemExit(9998)
                    fx = (x1 - x0) / (x2 - x0)
                    hd[j] = es.envd[jm - 1] + fx * (es.envd[jm]
                                                    - es.envd[jm - 1])
                    hp[j] = es.envp[jm - 1] + fx * (es.envp[jm]
                                                    - es.envp[jm - 1])
                    hr[j] = es.envr[jm - 1] + fx * (es.envr[jm]
                                                    - es.envr[jm - 1])
                    hs[j] = x1
                    ht[j] = es.envt[jm - 1] + fx * (es.envt[jm]
                                                    - es.envt[jm - 1])
                    hcomp[1, j] = es.envx[jm - 1] + fx * (es.envx[jm]
                                                          - es.envx[jm - 1])
                    hcomp[3, j] = es.envz[jm - 1] + fx * (es.envz[jm]
                                                          - es.envz[jm - 1])
                    for k in range(4, jend + 1):
                        hcomp[k, j] = hcomp[k, m]
                    hcomp[2, j] = (1.0 - hcomp[1, j] - hcomp[3, j]
                                   - hcomp[4, j])
                    lc[j] = bool(es.lcenv[jm] or es.lcenv[jm - 1])
                m = j
                reached = True
                break  # GOTO 587
        if not reached:
            m = m + es.numenv

        # label 587: the new shells rotate at the old surface rate (Fortran
        # lines 842–854).
        if nml.lrot:
            for j in range(mm + 1, m + 1):
                omega[j] = omega[mm]
                # Vectorized by gfortran -O3: libmvec's pow (libmvec.py).
                vpow = libmvec.pow if libmvec.vector_loop(mm + 1, m, j) else math.pow
                hjm[j] = c.cc23 * omega[mm] * vpow(10.0, 2.0 * hr[j])
        print(" NEW INTERIOR POINTS FROM CHANGE IN ENVELOPE MASS\n"
              " J,LOG RHO, LOG L, LOG P, LOG R, LOG M, LOG T, CONV T/F")
        for j in range(mm, m + 1):  # format 911
            print(f"{j:5d}" + "".join(
                f"{q:16.8E}" for q in (hd[j], hl[j], hp[j], hr[j],
                                       hs[j] - stotal, ht[j]))
                + f" {'T' if lc[j] else 'F'}")

    # Fortran lines 870–874.
    lnew = True
    iounits_mod.write(ishort,
                      f"     ***** NEW ENVELOPE MASS CALCULATED *****\n"
                      f"        OLD SENV {senv1:22.13E}  NEW SENV"
                      f"{comp_mod.senv:22.13E}")  # format 597
    return m, lnew, qdt, qdp, vel
