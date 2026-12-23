"""Python version of eqstat2.f (YREC development, 7be4133): the core of the equation of state, choosing and blending
Saha, SCV, the relativistic gas, and OPAL 2006 by regime.

Functions
---------
eqstat2_comp : The ions' term AMU and the number fractions FX without metal diffusion (Fortran lines 125–151).
eqstat2_step : The smooth step W(w) = w^3 (6w^2 - 15w + 10) of the blend across TSCUT (Fortran lines 273–275).
eqstat2 : The equation of state at (log T, log P) (the routine; its Numba kernel when accel.USE_NUMBA, through
    `_eqstat2_fast`).
eq2_tuple : The arrays of the structure Eq2State as a named tuple (Eq2Tuple), for a chain's context.
_eqstat2_kv, _eos_point : The kernel with eqsaha's starting guess as an argument (`_eqstat2_k` calls it with
    gs.ssv), and the translated routine's own binding of the chains' `eos_point` (hook.py).

The utilities' kernels are `_<name>_nb`; the routine's kernel is `_eqstat2_k`, compiled end to end (eqsaha, eqscve,
eqrelv, oeqos06, mu, eqbound06), which eqstat's kernel calls; `_eq2_checked` lists the module arrays its structure
(Eq2State) holds.

The utilities' kernels are compiled without Numba's reference counting (`_nrt=False`; esac06.py); `_eqstat2_k`
too: Every caller passes the named tuples (esac06.eos_tuple, eq2_tuple), read without it.

Module variables
----------------
fx : The number fractions (SAVE'd).
sv2 : The Saha values QDTT0, QDTP0, QCPT0, QCPP0, QAT0, QAP0 kept for the blend (SAVE'd).
qdt2, qcp2, dela2 : The never-run block's SAVE'd locals.
fo : The value of BETA for the kernel's message.

"""

import collections
import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.eos import ccr_mod
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.eos import debhu_mod
from pyrec._translated.eos import eos06misc_mod
from pyrec._translated.eos import eqrelv as eqrelv_mod
from pyrec._translated.eos import eqsaha as eqsaha_mod
from pyrec._translated.eos import eqscve as eqscve_mod
from pyrec._translated.eos import eqscvg as eqscvg_mod
from pyrec._translated.eos import esac06 as esac06_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.eos import scveos_mod
from pyrec._translated.eos.eqbound06 import _eqbound06_nb, eqbound06
from pyrec._translated.eos.eqrelv import _eqrelv_nb, eqrelv
from pyrec._translated.eos.eqsaha import _eqsaha_nb, eqsaha
from pyrec._translated.eos.eqscve import _eqscve_nb, eqscve
from pyrec._translated.eos.mu import _mu_nb
from pyrec._translated.eos.oeqos06 import _oeqos06_s, oeqos06

# DATA, kept between calls (SAVE; Fortran lines 76–81).
NZP1 = 12
ATOMWT = np.array([0.0, 0.9921, 0.24975, 0.08322, 0.4995])
SCALET = 0.500
SCALES = 2.000
SAME_COMP = 1.0e-5   # |dX| + |dZ| below this: the envelope's abundances (Fortran line 127).
# The rough ranges of the OPAL 2006 table (T in K, log rho) (Fortran lines 311–312).
OPAL_TMIN = 1.870e3
OPAL_TMAX = 200e6
OPAL_DLMAX = 7.0
# Atomic weights of Na, Al, Mg, Fe, Si, C, H, O, N, Ar, Ne, He.
ATOMW2 = np.array([0.0, 23.0, 26.99, 24.32, 55.86, 28.1, 12.015,
                   1.008, 16.0, 14.01, 39.96, 20.19, 4.004])

# Locals kept between calls (SAVE): the number fractions fx; sv2, the
# Saha values QDTT0, QDTP0, QCPT0, QCPP0, QAT0, QAP0 kept for the blend
# (in one array, so that the Numba kernel keeps the same state; their old
# values are never used: each is set before it is read when LDERIV); and
# QDT2, QCP2, DELA2 of the block that never runs.
fx = np.zeros(NZP1 + 1)
sv2 = np.zeros(6)
qdt2 = qcp2 = dela2 = 0.0


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def eqstat2_comp(x: float, z: float, xenv: float, zenv: float, amuenv: float, fxenv: np.ndarray, lsaha: bool,
                 fx: np.ndarray) -> float:
    """The ions' term AMU and, with lsaha, the number fractions FX, without metal diffusion (Fortran lines
    125–151): the envelope's, corrected for the change of X and Z (any excess Z taken as carbon 12).

    Parameters
    ----------
    x, z : float
        The mass fractions of hydrogen and of the metals.
    xenv, zenv, amuenv : float
        comp_mod's envelope composition and its ions' term (module variables, passed in).
    fxenv : np.ndarray, shape: `(NZP1 + 1,)` at least, dtype: ``float64``
        comp_mod.fxenv, the envelope's number fractions.
    lsaha : bool
        Whether Saha is solved (then fx is set).
    fx : np.ndarray, shape: `(NZP1 + 1,)`, dtype: ``float64``
        Filled in place with lsaha, indices 1..NZP1.

    Returns
    -------
    float
        amu.

    """
    dfx1 = x - xenv
    dfx12 = z - zenv
    if abs(dfx1) + abs(dfx12) < SAME_COMP:
        # The envelope abundances.
        amu = amuenv
        if lsaha:
            for i in range(1, NZP1 + 1):
                fx[i] = fxenv[i]
    else:
        # Any excess Z is taken as carbon 12.
        dfx1 = dfx1 * ATOMWT[1]
        dfx12 = dfx12 * ATOMWT[3]
        dfx4 = (xenv + zenv - x - z) * ATOMWT[2]
        amu = amuenv + dfx1 + dfx4 + dfx12
        amui = 1.0 / amu
        if lsaha:
            fmuenv = amuenv * amui
            for i in range(1, NZP1 + 1):
                fx[i] = fmuenv * fxenv[i]
            fx[6] = fx[6] + dfx12 * amui
            fx[7] = fx[7] + dfx1 * amui
            fx[12] = fx[12] + dfx4 * amui
    return amu


def eqstat2_step(tscut: float, tl: float) -> float:
    """The smooth step W(w) = w^3 (6w^2 - 15w + 10), w = SCALES (TSCUT - log T) (Fortran lines 273–275).

    Parameters
    ----------
    tscut : float
        nmlpar_mod.tscut (a namelist setting, passed in).
    tl : float
        log10 T.

    Returns
    -------
    float
        WT0, the Saha result's weight in the blend.

    """
    wts = SCALES * (tscut - tl)
    wts2 = wts * wts
    return wts2 * wts * (6.0 * wts2 - 15.0 * wts + 10.0)


_eqstat2_comp_nb = accel.njit(eqstat2_comp, _nrt=False)
_eqstat2_step_nb = accel.njit(eqstat2_step, _nrt=False)


def eqstat2(tl: float, t: float, pl: float, p: float, dl: float, d: float, x: float, z: float, beta: float,
            betai: float, beta14: float, fxion: np.ndarray, rmu: float, amu: float, emu: float, eta: float, qdt: float,
            qdp: float, qcp: float, dela: float, qdtt: float, qdtp: float, qat: float, qap: float, qcpt: float,
            qcpp: float, lderiv: bool, latmo: bool,
            ksaha: int) -> tuple[float, float, float, float, float, float,
                                 float, float, float, float, float, float,
                                 float, float, float, float, float, float,
                                 float, float, float, int]:
    """Choose and blend the equations of state by regime: composition, radiation, Saha (or SCV) below TSCUT, the
    relativistic gas above it with a smooth-step blend between, and OPAL 2006 on top where its table covers the
    point.

    Translates: eqstat2.f#EQSTAT2 (7be4133)

    Parameters
    ----------
    tl, pl : float
        log10 T and log10 P.
    dl : float
        The starting guess of log10 rho.
    x, z : float
        The mass fractions of hydrogen and of the metals.
    t, p, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp : float
        Set only (passed in with any value).
    fxion : np.ndarray, shape: `(4,)`, dtype: ``float64``
        Changed in place: the H+, He+, He++ fractions (index 0 unused).
    lderiv : bool
        Also the second derivatives.
    latmo : bool
        Passed to eqsaha (skip its derivatives).
    ksaha : int
        eqsaha's iteration counter.

    Returns
    -------
    tuple
        (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
        qcpp, ksaha).

    """

    if accel.USE_NUMBA:
        return _eqstat2_fast(tl, t, pl, p, dl, d, x, z, beta, betai, beta14, fxion, rmu, amu, emu, eta, qdt, qdp,
                             qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, lderiv, latmo, ksaha)
    global qdt2, qcp2, dela2
    c = constants_mod
    nml = nmlpar_mod
    cmp = comp_mod
    qdtt0, qdtp0, qcpt0, qcpp0, qat0, qap0 = sv2.tolist()

    def _out():
        return (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt,
                qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha)

    # lsaha: solve Saha (else fully ionized); lonlys: Saha alone, no
    # relativistic gas (Fortran lines 87–88).
    lsaha = tl < nml.tscut
    lonlys = tl <= (nml.tscut - SCALET)

    # Composition: AMU (ions per unit mass) and the number fractions FX
    # (Fortran lines 91–152).
    z0 = z
    if nml.ldifz:
        # Metal diffusion: all metals scale together by Z/ZENV.
        rat = z / cmp.zenv
        r1a = (rat - 1.0) * cmp.amuenv
        amu = cmp.amuenv
        for i in range(1, 7):
            amu = amu + r1a * cmp.fxenv[i]
        dxx = (x - cmp.xenv) / ATOMW2[7]
        amu = amu + dxx
        for i in range(8, 12):
            amu = amu + r1a * cmp.fxenv[i]
        dyy = (cmp.xenv + cmp.zenv - x - z) / ATOMW2[12]
        amu = amu + dyy
        raa = rat * cmp.amuenv / amu
        if lsaha:
            for i in range(1, 7):
                fx[i] = raa * cmp.fxenv[i]
            fx[7] = (cmp.fxenv[7] * cmp.amuenv + dxx) / amu
            for i in range(8, 12):
                fx[i] = raa * cmp.fxenv[i]
            fx[12] = (cmp.fxenv[12] * cmp.amuenv + dyy) / amu
    else:
        # No metal diffusion: the envelope's composition, corrected (Fortran lines 123–152).
        amu = eqstat2_comp(x, z, cmp.xenv, cmp.zenv, cmp.amuenv, cmp.fxenv, lsaha, fx)

    # Radiation pressure (Fortran lines 154–166).
    t = math.exp(c.cln * tl)
    p = math.exp(c.cln * pl)
    beta14 = c.ca3 * ((t * t) * (t * t)) / p
    beta = 1 - beta14
    if beta < 0.0:
        # Question (see the page): the routine goes on with beta < 0.
        iounits_mod.write(iounits_mod.ishort,
                          " EQSTAT2: BETA is negative: TL,PL,BETA,1-BETA"  # list-directed (eqstat2.f lines 159-162)
                          + "".join(iounits_mod.list_real(v) for v in (tl, pl, beta, 1.0 - beta)))
    betai = 1.0 / beta
    beta14 = 4.0 * betai * min(1.0, beta14)
    eta = 0.0

    if not lsaha:
        # Fully ionized gas (Fortran lines 167–178).
        emu = x * ATOMWT[1] + (1.0 - x) * ATOMWT[4]
        rmu = c.cgas * (amu + emu)
        fxion[1] = 1.0
        fxion[2] = 0.0
        fxion[3] = 1.0
        (dl, d, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
         qcpp) = eqrelv(tl, t, pl, p, dl, d, beta, amu, emu, eta, qdt, qdp,
                        qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp)
    else:
        if nml.lscv:
            # SCV replaces Saha, except for the second derivatives
            # (Fortran lines 181–187).
            # Question (see the page): rmu, emu and the second derivatives
            # stay from eqsaha.
            (dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
             qcpt, qcpp, ksaha) = eqsaha(
                fx, tl, t, pl, p, dl, d, beta, betai, beta14, fxion, rmu,
                amu, emu, lderiv, latmo, qdt, qdp, qcp, dela, qdtt, qdtp,
                qat, qap, qcpt, qcpp, ksaha)
            lcalc = None
            dl, d, qdt, qdp, qcp, dela, lcalc = eqscve(
                tl, t, p, dl, d, x, z, beta, fxion, qdt, qdp, qcp, dela,
                lcalc)

            # Suspected bug (see the page): this block never runs, and
            # would use qdt2, qcp2, dela2, dl1, d1 unset (Fortran lines
            # 189–241).
            lscvd = False
            if lscvd and lcalc:
                # Unset in the Fortran (uninitialized locals).
                dl1 = d1 = qdt1 = qdp1 = qcp1 = dela1 = lcalc1 = None
                qdp2 = lcalc2 = None
                dpl = 0.010
                dtl = 0.040
                ttl = tl + dtl
                t = 10.0**ttl
                dl1, d1, qdt1, qdp1, qcp1, dela1, lcalc1 = eqscve(
                    ttl, t, p, dl1, d1, x, z, beta, fxion, qdt1, qdp1,
                    qcp1, dela1, lcalc1)
                ttl = tl - dtl
                t = 10.0**ttl
                dl1, d1, qdt1, qdp1, qcp1, dela1, lcalc1 = eqscve(
                    ttl, t, p, dl1, d1, x, z, beta, fxion, qdt1, qdp1,
                    qcp1, dela1, lcalc1)
                dtl2 = 2.0 * dtl
                qdtt1 = (qdt1 - qdt2) / dtl2 / c.cln
                qcpt1 = (math.log10(qcp1) - math.log10(qcp2)) / dtl2
                qat1 = (math.log10(dela1) - math.log10(dela2)) / dtl2
                t = 10.0**tl
                ppl = pl + dpl
                p = 10.0**ppl
                dl1, d1, qdt1, qdp1, qcp1, dela1, lcalc1 = eqscve(
                    tl, t, p, dl1, d1, x, z, beta, fxion, qdt1, qdp1, qcp1,
                    dela1, lcalc1)
                ppl = pl - dpl
                p = 10.0**ppl
                dl1, d1, qdt2, qdp2, qcp2, dela2, lcalc2 = eqscve(
                    tl, t, p, dl1, d1, x, z, beta, fxion, qdt2, qdp2, qcp2,
                    dela2, lcalc2)
                p = 10.0**pl
                dpl2 = 2.0 * dpl
                qdtp1 = (qdt1 - qdt2) / dpl2 / c.cln
                qcpp1 = (math.log10(qcp1) - math.log10(qcp2)) / dpl2
                qap1 = (math.log10(dela1) - math.log10(dela2)) / dpl2
                qdtt = qdtt1
                qdtp = qdtp1
                qat = qat1
                qap = qap1
                qcpp = qcpp1
                qcpt = qcpt1
        else:
            # Saha alone (Prather's EOS; Fortran lines 242–247).
            (dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
             qcpt, qcpp, ksaha) = eqsaha(
                fx, tl, t, pl, p, dl, d, beta, betai, beta14, fxion, rmu,
                amu, emu, lderiv, latmo, qdt, qdp, qcp, dela, qdtt, qdtp,
                qat, qap, qcpt, qcpp, ksaha)

        # Store the Saha values for the blend with the relativistic gas
        # (Fortran lines 249–261).
        dl0 = dl
        qdt0 = qdt
        qdp0 = qdp
        qcp0 = qcp
        dela0 = dela
        if lderiv:
            qdtt0 = qdtt
            qdtp0 = qdtp
            qcpt0 = qcpt
            qcpp0 = qcpp
            qat0 = qat
            qap0 = qap

        if not lonlys:
            # Transition band: the fully ionized gas too (Fortran lines
            # 262–271).
            emu = x * ATOMWT[1] + (1.0 - x) * ATOMWT[4]
            rmu = c.cgas * (amu + emu)
            fxion[1] = 1.0
            fxion[2] = 0.0
            fxion[3] = 1.0
            (dl, d, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
             qcpp) = eqrelv(tl, t, pl, p, dl, d, beta, amu, emu, eta, qdt,
                            qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
                            qcpp)

            # Blend with the smooth step W(w) = w^3 (6w^2 - 15w + 10)
            # (Fortran lines 273–304).
            # No term from dW/dlog T (WT1), a known gap (KNOWN_ISSUES.md,
            # section 40).
            wt0 = eqstat2_step(nml.tscut, tl)
            dl0 = dl0 - dl
            qdt0 = qdt0 - qdt
            qdp0 = qdp0 - qdp
            qcp0 = qcp0 - qcp
            dela0 = dela0 - dela
            # No differences for qdtt0, qdtp0, a known gap (KNOWN_ISSUES.md,
            # section 40).
            qcpt0 = qcpt0 - qcpt
            qcpp0 = qcpp0 - qcpp
            qat0 = qat0 - qat
            qap0 = qap0 - qap
            dl = dl + wt0 * dl0
            d = math.exp(c.cln * dl)
            rmu = beta * p / (d * t)
            emu = rmu / c.cgas - amu
            fxion[1] = 1.0 + wt0 * (fxion[1] - 1.0)
            fxion[2] = wt0 * fxion[2]
            fxion[3] = 1.0 + wt0 * (fxion[3] - 1.0)
            qdt = qdt + wt0 * qdt0
            qdp = qdp + wt0 * qdp0
            qcp = qcp + wt0 * qcp0
            dela = dela + wt0 * dela0
            if lderiv:
                qdtt = qdtt + wt0 * qdtt0
                qdtp = qdtp + wt0 * qdtp0
                qcpt = qcpt + wt0 * qcpt0
                qcpp = qcpp + wt0 * qcpp0
                qat = qat + wt0 * qat0
                qap = qap + wt0 * qap0
    sv2[:] = (qdtt0, qdtp0, qcpt0, qcpp0, qat0, qap0)
    # label 200

    # OPAL 2006, replacing or blended with the Yale/SCV result (Fortran
    # lines 311–358).
    # Question (see the page): the rough ranges are hard-coded.
    if nml.lopale06 and t >= OPAL_TMIN and t <= OPAL_TMAX and dl <= OPAL_DLMAX:
        # oeqos06's alternate return (*998) is its last returned value,
        # alt1: True means it failed, and the Yale/SCV result stands.
        (t, p, d10o, doo, betao, betaio, beta14o, rmuo, amuo, emuo, qdto,
         qdpo, qcpo, delao, alt1) = oeqos06(
            tl, t, pl, p, 0.0, 0.0, x, z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0)
        if alt1:
            return _out()                          # go to 998
        fac, ltab, lramp = eqbound06(t, d10o, 0.0, False, False)
        if not ltab:
            return _out()                          # go to 998
        if not lramp:
            # Fully in the OPAL 2006 table.
            dl = d10o
            d = 10.0**dl
            beta = betao
            betai = 1.0 / beta
            beta14 = 1.0 - beta
            rmu = rmuo
            amu = amuo
            emu = emuo
            qdt = qdto
            qdp = qdpo
            qcp = qcpo
            dela = delao
        else:
            # On the border: ramp between OPAL 2006 and Yale/SCV.
            dl = dl + fac * (d10o - dl)
            d = 10.0**dl
            beta = beta + fac * (betao - beta)
            betai = 1.0 / beta
            beta14 = 1.0 - beta
            rmu = rmu + fac * (rmuo - rmu)
            amu = amu + fac * (amuo - amu)
            emu = emu + fac * (emuo - emu)
            qdt = qdt + fac * (qdto - qdt)
            qdp = qdp + fac * (qdpo - qdp)
            qcp = qcp + fac * (qcpo - qcp)
            dela = dela + fac * (delao - dela)
    # label 998: Z = Z0, though nothing here changes z (unused?; Fortran
    # lines 361–363).
    z = z0
    return _out()


# --- The Numba kernel: eqstat2 compiled end to end ---------------------------------------------------------------

# The module arrays the kernel takes besides the OPAL tables (esac06.eos_state), as one structure (accel.ArrayGroup):
# those a module name holds (checked at each call), then the files' own work arrays and SAVE'd state (fixed), and fo,
# the value of BETA for the kernel's message.
EQ2_CHECKED = ("fxenv", "dval", "etat8", "dtable", "iden", "dhnue", "zdh", "tlogx", "nptsx", "tablenv", "tablex",
               "tabley", "tablez", "smix")
EQ2_FIXED = ("fx", "sv2", "fo", "ssv", "swk", "sfail", "rwk", "rfail", "qr", "ft", "ftd", "fp", "fpd", "temp", "ew")
fo = np.zeros(1)


def _eq2_checked() -> tuple:
    """The module arrays of the structure Eq2State that a module name holds (EQ2_CHECKED), checked at each call."""
    s = scveos_mod
    return (comp_mod.fxenv, ccr_mod.dval, ccr_mod.etat8, ccr_mod.dtable, ccr_mod.iden, debhu_mod.dhnue,
            debhu_mod.zdh, s.tlogx, s.nptsx, s.tablenv, s.tablex, s.tabley, s.tablez, s.smix)


_EQ2_FIXED_ARRAYS = (fx, sv2, fo, eqsaha_mod.sv, eqsaha_mod._wk, eqsaha_mod._fail, eqrelv_mod._wk, eqrelv_mod._fail,
                     eqscvg_mod.qr, eqscvg_mod.ft, eqscvg_mod.ftd, eqscvg_mod.fp, eqscvg_mod.fpd, eqscvg_mod.temp,
                     eqscve_mod._ew)  # EQ2_FIXED's arrays, in order

if accel.HAVE_NUMBA:
    from numba.core import types as _nbtypes
    from numba.experimental import structref as _structref

    @_structref.register
    class Eq2StateType(_nbtypes.StructRef):
        pass

    class Eq2State(_structref.StructRefProxy):
        pass

    _structref.define_proxy(Eq2State, Eq2StateType, list(EQ2_CHECKED + EQ2_FIXED))
    _eq2_state = accel.ArrayGroup(Eq2State, _eq2_checked, _EQ2_FIXED_ARRAYS)

# The same arrays as a named tuple, for a chain's context (eqstat.eos_args; see esac06.EosTuple).
Eq2Tuple = collections.namedtuple("Eq2Tuple", EQ2_CHECKED + EQ2_FIXED)


def eq2_tuple() -> tuple:
    """The arrays of the structure Eq2State as a named tuple (EQ2_CHECKED + EQ2_FIXED), for a chain's context."""
    return Eq2Tuple(*_eq2_checked(), *_EQ2_FIXED_ARRAYS)


def _eqstat2_fast(tl: float, t: float, pl: float, p: float, dl: float, d: float, x: float, z: float, beta: float,
                  betai: float, beta14: float, fxion: np.ndarray, rmu: float, amu: float, emu: float, eta: float,
                  qdt: float, qdp: float, qcp: float, dela: float, qdtt: float, qdtp: float, qat: float, qap: float,
                  qcpt: float, qcpp: float, lderiv: bool, latmo: bool, ksaha: int) -> tuple:
    """eqstat2 through its kernel: the module variables passed in, the scalars the kernel sets written back
    (scveos_mod's stencil, and esac06's through esac06.finish), and the messages written in the plain code's
    order. Arguments and returns as eqstat2's.

    """

    c = constants_mod
    nml = nmlpar_mod
    cmp = comp_mod
    scv = scveos_mod
    dh = debhu_mod
    m = eos06misc_mod
    r = _eqstat2_k(tl, t, pl, p, dl, d, x, z, beta, betai, beta14, fxion, rmu, amu, emu, eta, qdt, qdp, qcp, dela,
                   qdtt, qdtp, qat, qap, qcpt, qcpp, lderiv, latmo, ksaha, c.cln, c.ca3, c.cgas, c.cmkh, c.clni,
                   nml.tscut, nml.ldifz, nml.lscv, nml.lopale06, nml.ldh, nml.etadh0, nml.etadh1, cmp.xenv,
                   cmp.zenv, cmp.amuenv, dh.cdh, dh.xxdh, dh.yydh, dh.zzdh, scv.idtscv, scv.idp, m.k3, m.l2,
                   esac06_mod.eos_tuple(), eq2_tuple())
    flags = r[24]
    if flags == 0:
        scv.idtscv, scv.idp = r[22], r[23]
        if r[26] != 0.0:                        # esac06 was called: its module scalars, messages, a stop
            esac06_mod.finish(r[25], x, r[27], r[26])
        return r[:22]
    if flags & 1:
        # list-directed (eqstat2.f lines 159-162)
        iounits_mod.write(iounits_mod.ishort, " EQSTAT2: BETA is negative: TL,PL,BETA,1-BETA"
                                              + "".join(iounits_mod.list_real(v) for v in
                                                        (tl, pl, float(fo[0]), 1.0 - float(fo[0]))))
    if flags & 2:
        eqsaha_mod._failure(tl, pl)
    if flags & 4:
        eqrelv_mod._failure(tl, pl)
    if flags & 16:
        # ksplint's stop inside eqscve: the plain eqscve, on the same inputs, writes the message and stops.
        eqscve(tl, r[0], r[1], r[2], r[3], x, z, r[4], fxion, r[11], r[12], r[13], r[14], False)
        raise RuntimeError("eqstat2's kernel: eqscve stopped, the plain code did not")
    scv.idtscv, scv.idp = r[22], r[23]
    if r[26] != 0.0:
        esac06_mod.finish(r[25], x, r[27], r[26])
    if flags & 8:
        iounits_mod.write(iounits_mod.ishort, " WARNNING... OPAL TBL FAIL")
    return r[:22]


@accel.njit(_nrt=False)
def _eqstat2_k(tl: float, t: float, pl: float, p: float, dl: float, d: float, x: float, z: float, beta: float,
               betai: float, beta14: float, fxion: np.ndarray, rmu: float, amu: float, emu: float, eta: float,
               qdt: float, qdp: float, qcp: float, dela: float, qdtt: float, qdtp: float, qat: float, qap: float,
               qcpt: float, qcpp: float, lderiv: bool, latmo: bool, ksaha: int, cln: float, ca3: float, cgas: float,
               cmkh: float, clni: float, tscut: float, ldifz: bool, lscv: bool, lopale06: bool, ldh: bool,
               etadh0: float, etadh1: float, xenv: float, zenv: float, amuenv: float, cdh: float, xxdh: float,
               yydh: float, zzdh: float, idtscv: int, idp: int, k3: int, l2: int, es, gs) -> tuple:
    """_eqstat2_kv with eqsaha's starting guess taken from gs (gs.ssv, eqsaha.sv). The guess is an argument
    of _eqstat2_kv, so that the families pass the State's (saha_guess)."""
    return _eqstat2_kv(tl, t, pl, p, dl, d, x, z, beta, betai, beta14, fxion, rmu, amu, emu, eta, qdt, qdp, qcp, dela,
                       qdtt, qdtp, qat, qap, qcpt, qcpp, lderiv, latmo, ksaha, cln, ca3, cgas, cmkh, clni, tscut,
                       ldifz, lscv, lopale06, ldh, etadh0, etadh1, xenv, zenv, amuenv, cdh, xxdh, yydh, zzdh, idtscv,
                       idp, k3, l2, es, gs, gs.ssv)


@accel.njit(inline="always", _nrt=False)
def _eos_point(tl: float, pl: float, dl: float, x: float, z: float, comp: np.ndarray, fxion: np.ndarray, qdt: float,
               qdp: float, qcp: float, dela: float, lderiv: bool, latmo: bool, ksaha: int, xxdh: float, yydh: float,
               zzdh: float, idtscv: int, idp: int, k3: int, l2: int, ssv: np.ndarray, ea: tuple) -> tuple:
    """The translated routine's own binding of the chains' `eos_point` (hook.py): eqstat2's
    kernel at one point, with the inputs the chains pass (DL, QDT, QDP, QCP, DELA; T, P, the second derivatives,
    BETA and the rest zero, as eqstat and coefft pass them), the point's composition comp (HCOMP's column, shape
    (16,); not read by YREC's EOS, which takes X and Z and the envelope's metal mixture: there for other families),
    eqsaha's starting guess ssv
    (State.saha_guess when the `Model` runs), and ea = eqstat.eos_args() (its xxdh, yydh, zzdh replaced by the
    arguments, which coefft sets point by point with LDH). Returns _eqstat2_kv's 28 values."""
    (cln, ca3, cgas, cmkh, clni, tscut, ldifz, lscv, lopale06, ldh, etadh0, etadh1, xenv, zenv, amuenv, cdh, _, _, _,
     es, gs) = ea
    return _eqstat2_kv(tl, 0.0, pl, 0.0, dl, 0.0, x, z, 0.0, 0.0, 0.0, fxion, 0.0, 0.0, 0.0, 0.0, qdt, qdp, qcp, dela,
                       0.0, 0.0, 0.0, 0.0, 0.0, 0.0, lderiv, latmo, ksaha, cln, ca3, cgas, cmkh, clni, tscut, ldifz,
                       lscv, lopale06, ldh, etadh0, etadh1, xenv, zenv, amuenv, cdh, xxdh, yydh, zzdh, idtscv, idp, k3,
                       l2, es, gs, ssv)


@accel.njit(_nrt=False)
def _eqstat2_kv(tl: float, t: float, pl: float, p: float, dl: float, d: float, x: float, z: float, beta: float,
                betai: float, beta14: float, fxion: np.ndarray, rmu: float, amu: float, emu: float, eta: float,
                qdt: float, qdp: float, qcp: float, dela: float, qdtt: float, qdtp: float, qat: float, qap: float,
                qcpt: float, qcpp: float, lderiv: bool, latmo: bool, ksaha: int, cln: float, ca3: float, cgas: float,
                cmkh: float, clni: float, tscut: float, ldifz: bool, lscv: bool, lopale06: bool, ldh: bool,
                etadh0: float, etadh1: float, xenv: float, zenv: float, amuenv: float, cdh: float, xxdh: float,
                yydh: float, zzdh: float, idtscv: int, idp: int, k3: int, l2: int, es, gs, ssv) -> tuple:
    """The Numba kernel of eqstat2 (eqsaha's starting guess ssv an argument): the plain code's
    operations, calling the kernels of eqsaha, eqscve (and eqscvg), eqrelv, oeqos06 (with rhoofp06 and esac06), mu,
    and eqbound06, with the module variables passed in (the scalars as arguments, the arrays in the named tuples es,
    esac06.eos_tuple(), and gs, eq2_tuple(): EQ2_CHECKED + EQ2_FIXED). The block that never runs (LSCVD) is left out.
    Returns eqstat2's 22 values, then scveos_mod's idtscv and idp, the messages (flags: 1 BETA < 0, its value in
    gs.fo; 2 eqsaha did not converge; 4 eqrelv did not; 8 OPAL's table failed; 16 ksplint stopped in eqscve, the
    values returned being eqscve's inputs; 32 with 4: eqrelv's failure was in the fully ionized branch, which returns
    D and the second derivatives as they came in; 64 with 32: OPAL 2006 then set D), and esac06's status, density
    (0.0 if not called), and T6 for esac06.finish.

    """

    flags = 0
    status = 0
    rlast = 0.0
    t6 = 0.0
    st = es.sti
    st[12] = 0
    st[13] = 0
    st[14] = 0
    st[15] = 0
    fx = gs.fx
    fxenv = gs.fxenv
    sv2 = gs.sv2
    qdtt0 = sv2[0]
    qdtp0 = sv2[1]
    qcpt0 = sv2[2]
    qcpp0 = sv2[3]
    qat0 = sv2[4]
    qap0 = sv2[5]

    # lsaha: solve Saha (else fully ionized); lonlys: Saha alone (Fortran lines 87–88).
    lsaha = tl < tscut
    lonlys = tl <= (tscut - SCALET)

    # Composition: AMU and FX (Fortran lines 91–152); metal diffusion (LDIFZ) is off in the solar run.
    z0 = z
    if ldifz:
        rat = z / zenv
        r1a = (rat - 1.0) * amuenv
        amu = amuenv
        for i in range(1, 7):
            amu = amu + r1a * fxenv[i]
        dxx = (x - xenv) / ATOMW2[7]
        amu = amu + dxx
        for i in range(8, 12):
            amu = amu + r1a * fxenv[i]
        dyy = (xenv + zenv - x - z) / ATOMW2[12]
        amu = amu + dyy
        raa = rat * amuenv / amu
        if lsaha:
            for i in range(1, 7):
                fx[i] = raa * fxenv[i]
            fx[7] = (fxenv[7] * amuenv + dxx) / amu
            for i in range(8, 12):
                fx[i] = raa * fxenv[i]
            fx[12] = (fxenv[12] * amuenv + dyy) / amu
    else:
        # No metal diffusion: the envelope's composition, corrected (Fortran lines 123–152).
        amu = _eqstat2_comp_nb(x, z, xenv, zenv, amuenv, fxenv, lsaha, fx)

    # Radiation pressure (Fortran lines 154–166).
    t = math.exp(cln * tl)
    p = math.exp(cln * pl)
    beta14 = ca3 * ((t * t) * (t * t)) / p
    beta = 1 - beta14
    if beta < 0.0:
        flags = flags | 1
        gs.fo[0] = beta
    betai = 1.0 / beta
    beta14 = 4.0 * betai * min(1.0, beta14)
    eta = 0.0

    if not lsaha:
        # Fully ionized gas (Fortran lines 167–178).
        emu = x * ATOMWT[1] + (1.0 - x) * ATOMWT[4]
        rmu = cgas * (amu + emu)
        fxion[1] = 1.0
        fxion[2] = 0.0
        fxion[3] = 1.0
        (dl, d, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp) = _eqrelv_nb(
            tl, t, pl, p, dl, d, beta, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, cgas, cln,
            clni, gs.dval, gs.etat8, gs.dtable, gs.iden, ldh, etadh0, etadh1, cdh, gs.dhnue, gs.zdh, xxdh, yydh, zzdh,
            gs.rwk, gs.rfail)
        if gs.rfail[0] != 0.0:
            # 32: here, in the fully ionized branch, EQRELV returns its inputs D, QCP, DELA, and the second derivatives
            # unchanged, which in the Fortran are the caller's variables (coefft's: the previous point's, or at
            # point 1 its last call's).
            flags = flags | 4 | 32
    else:
        # Saha, and with LSCV the SCV equation of state in its place but for the derivatives (Fortran lines 181–187).
        (dl, d, rmu, emu, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha) = _eqsaha_nb(
            fx, tl, t, pl, p, dl, d, beta, betai, beta14, fxion, rmu, amu, emu, lderiv, latmo, qdt, qdp, qcp, dela,
            qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha, ssv, cgas, cln, cmkh, gs.swk, gs.sfail)
        if gs.sfail[0] != 0.0:
            flags = flags | 2
        if lscv:
            (dl2, d2, qdt2, qdp2, qcp2, dela2, lcalc, idtscv2, idp2, stop) = _eqscve_nb(
                tl, t, p, dl, d, x, z, beta, fxion, qdt, qdp, qcp, dela, False, cln, xenv, zenv, gs.tlogx, gs.nptsx,
                gs.tablenv, gs.tablex, gs.tabley, gs.tablez, gs.smix, idtscv, idp, gs.qr, gs.ft, gs.ftd, gs.fp, gs.fpd,
                gs.temp, gs.ew)
            if stop:
                return (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat,
                        qap, qcpt, qcpp, ksaha, idtscv, idp, flags | 16, status, rlast, t6)
            dl, d, qdt, qdp, qcp, dela, idtscv, idp = dl2, d2, qdt2, qdp2, qcp2, dela2, idtscv2, idp2

        # Store the Saha values for the blend (Fortran lines 249–261); the never-run block (LSCVD, lines 189–241)
        # and Saha alone (lines 242–247) are not repeated here.
        dl0 = dl
        qdt0 = qdt
        qdp0 = qdp
        qcp0 = qcp
        dela0 = dela
        if lderiv:
            qdtt0 = qdtt
            qdtp0 = qdtp
            qcpt0 = qcpt
            qcpp0 = qcpp
            qat0 = qat
            qap0 = qap

        if not lonlys:
            # Transition band: the fully ionized gas too (Fortran lines 262–271).
            emu = x * ATOMWT[1] + (1.0 - x) * ATOMWT[4]
            rmu = cgas * (amu + emu)
            fxion[1] = 1.0
            fxion[2] = 0.0
            fxion[3] = 1.0
            (dl, d, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp) = _eqrelv_nb(
                tl, t, pl, p, dl, d, beta, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp,
                cgas, cln, clni, gs.dval, gs.etat8, gs.dtable, gs.iden, ldh, etadh0, etadh1, cdh, gs.dhnue, gs.zdh,
                xxdh, yydh, zzdh, gs.rwk, gs.rfail)
            if gs.rfail[0] != 0.0:
                flags = flags | 4

            # Blend with the smooth step (Fortran lines 273–304).
            wt0 = _eqstat2_step_nb(tscut, tl)
            dl0 = dl0 - dl
            qdt0 = qdt0 - qdt
            qdp0 = qdp0 - qdp
            qcp0 = qcp0 - qcp
            dela0 = dela0 - dela
            qcpt0 = qcpt0 - qcpt
            qcpp0 = qcpp0 - qcpp
            qat0 = qat0 - qat
            qap0 = qap0 - qap
            dl = dl + wt0 * dl0
            d = math.exp(cln * dl)
            rmu = beta * p / (d * t)
            emu = rmu / cgas - amu
            fxion[1] = 1.0 + wt0 * (fxion[1] - 1.0)
            fxion[2] = wt0 * fxion[2]
            fxion[3] = 1.0 + wt0 * (fxion[3] - 1.0)
            qdt = qdt + wt0 * qdt0
            qdp = qdp + wt0 * qdp0
            qcp = qcp + wt0 * qcp0
            dela = dela + wt0 * dela0
            if lderiv:
                qdtt = qdtt + wt0 * qdtt0
                qdtp = qdtp + wt0 * qdtp0
                qcpt = qcpt + wt0 * qcpt0
                qcpp = qcpp + wt0 * qcpp0
                qat = qat + wt0 * qat0
                qap = qap + wt0 * qap0
    # The Saha values kept for the next call (SAVE).
    sv2[0] = qdtt0
    sv2[1] = qdtp0
    sv2[2] = qcpt0
    sv2[3] = qcpp0
    sv2[4] = qat0
    sv2[5] = qap0


    # label 200. OPAL 2006, replacing or blended with the Yale/SCV result (Fortran lines 311–358).
    if lopale06 and t >= OPAL_TMIN and t <= OPAL_TMAX and dl <= OPAL_DLMAX:
        (stage, t, p, d10o, doo, betao, betaio, beta14o, rmuo, qdto, qdpo, qcpo, delao, status, rlast,
         t6) = _oeqos06_s(tl, pl, x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, es)
        if stage == 3:
            flags = flags | 8
        if stage == 0:
            rmu2, amuo, emuo = _mu_nb(t, p, doo, x, z, betao, cgas, xenv, zenv, amuenv)
            if emuo <= 0.0:
                emuo = 0.0
                amuo = rmuo / cgas - emuo
            if st[13] != 0:                        # esac06 set them (it did, as it succeeded)
                k3 = st[8]
                l2 = st[3]
            fac, ltab, lramp = _eqbound06_nb(t, d10o, 0.0, False, False, es.rho, es.t6a, es.nta, es.nra, k3, l2)
            if ltab:
                if flags & 32:
                    flags = flags | 64       # OPAL 2006 sets D from DL, and QCP and DELA from its own or a ramp
                if not lramp:
                    dl = d10o
                    d = 10.0**dl
                    beta = betao
                    betai = 1.0 / beta
                    beta14 = 1.0 - beta
                    rmu = rmuo
                    amu = amuo
                    emu = emuo
                    qdt = qdto
                    qdp = qdpo
                    qcp = qcpo
                    dela = delao
                else:
                    dl = dl + fac * (d10o - dl)
                    d = 10.0**dl
                    beta = beta + fac * (betao - beta)
                    betai = 1.0 / beta
                    beta14 = 1.0 - beta
                    rmu = rmu + fac * (rmuo - rmu)
                    amu = amu + fac * (amuo - amu)
                    emu = emu + fac * (emuo - emu)
                    qdt = qdt + fac * (qdto - qdt)
                    qdp = qdp + fac * (qdpo - qdp)
                    qcp = qcp + fac * (qcpo - qcp)
                    dela = dela + fac * (delao - dela)

    # label 998 (Fortran lines 361–363).
    z = z0
    return (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
            qcpp, ksaha, idtscv, idp, flags, status, rlast, t6)
