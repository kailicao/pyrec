"""Python version of qatm.f (YREC 7be4133): the right-hand side of the
atmosphere integration, d log P / d log tau.

Functions
---------
qatm : The routine; with Numba, one call of the chain's kernel (bsstep.Chain.deriv).
get, put : qatm's module scalars (and its SAVE'd TL) to and from the chain's slots (OUT).
cons_in : The integrands' settings, the chain's `cons` (bsstep.Chain.open).
hopf_q : q(tau) from a Hopf table at log10 tau, linear between the nodes.
gray_relation : The installed atmosphere family's Hopf table, or NO_HOPF.

The kernel is `_qatm_k`, a link of the envelope's chain (qenv.py); `_qatm_plain` is the plain body, which finishes a
call the kernel stopped at (its stage).

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.atmosphere import atmos_mod
from pyrec._translated.atmosphere import atmprt_mod
from pyrec._translated.convection import comp_mod  # for cons_in
from pyrec._translated.eos import eqstat as eqstat_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.io import pulse1_mod
from pyrec._translated.io import pulse2_mod
from pyrec._translated.atmosphere import qenvmix_mod  # for cons_in
from pyrec._translated.eos.eqstat import _eqstat_forced, _eqstat_k
from pyrec.support.hook import eqstat  # the installed EOS family's plain code
from pyrec.support import hook as families  # the installed opacity family
from pyrec._translated.atmosphere.hra import _hra_nb, hra
from pyrec._translated.atmosphere.qenv import (STAGE_DONE, STAGE_EOS, STAGE_OPAC, STAGE_START, _getopac_c, _opac_ok,
                                               kernel_ok)

# Locals kept between calls (SAVE): TL keeps its value when KTTAU is not
# 0, 1 or 2.
tl = 0.0
# QDT, QDP, QCP, DELA, also SAVE'd: QATM passes them to EQSTAT, which with
# LATMO (EQSAHA returns before its derivatives) sets them only where SCV's
# table, the relativistic blend, or OPAL covers the point, so elsewhere
# they keep the values of an earlier call, and QATM stores them for output
# (Fortran lines 86–88 and 109–117; YREC's Test_m0p3feh+0p0GS98_scv_ZAMS).
# Its other SAVE'd EOS arguments do not reach QATM's outputs; pyrec passes
# zeros for them, as before.
eqsv = np.zeros(4)


def qatm(x0: float, y: np.ndarray, dydx: np.ndarray, b: float, fpl: float, ftl: float, gl: float, latmo: bool,
         lderiv: bool, locond: bool, lsave: bool, rl: float, teffl: float, x: float, z: float, katm: int,
         ksaha: int) -> tuple[int, int]:
    """Derivative of log P with respect to log tau in the atmosphere, from
    a T-tau relation (Eddington, Krishna Swamy or the Harvard reference
    atmosphere, by KTTAU) and hydrostatic equilibrium dP/dtau = g/kappa.
    Also stores the point for output in atmprt_mod and pulse2_mod.

    Translates: qatm.f#QATM (7be4133)

    Arguments: x0 = log tau; y (array of 3, index 0 unused), y[1] = log P;
    the surface gravity gl, distortion factor fpl, teffl, x, z; lsave
    (store the point for output). b, ftl, locond and rl are not used: the
    argument list is that of the derivative routine called by bsstep and
    mmid. Arrays changed in place: dydx (dydx[1] set).

    Returns (katm, ksaha): the atmosphere-call counter, incremented, and
    the counter of Saha calls, from eqstat.

    With Numba (accel.USE_NUMBA), the call runs as one kernel (_qatm_k,
    through the envelope chain's driver, bsstep.Chain) where
    qenv.kernel_ok() allows; a part the kernel leaves is done here, by
    _qatm_plain from the kernel's stage.

    """

    if accel.USE_NUMBA and kernel_ok():
        from pyrec._translated.atmosphere.bsstep import Chain
        ch = Chain(0)
        _, katm, ksaha = ch.deriv(x0, y, dydx, b, fpl, ftl, gl, latmo, lderiv, lsave, rl, teffl, x, z, katm, ksaha)
        ch.close()
        return katm, ksaha
    return _qatm_plain(x0, y, dydx, b, fpl, ftl, gl, latmo, lderiv, locond, lsave, rl, teffl, x, z, katm, ksaha)


def _qatm_plain(x0: float, y: np.ndarray, dydx: np.ndarray, b: float, fpl: float, ftl: float, gl: float,
                latmo: bool, lderiv: bool, locond: bool, lsave: bool, rl: float, teffl: float, x: float, z: float,
                katm: int, ksaha: int, stage: int = STAGE_START, r: np.ndarray | None = None,
                fxion: np.ndarray | None = None) -> tuple[int, int]:
    """qatm's plain body (Fortran lines 65–119), whole or from a stage the kernel stopped at (as
    qenv._qenv_plain's; STAGE_GRAD does not occur, qatm calling no tpgrad).

    Returns
    -------
    katm, ksaha : int
        As qatm's.

    """

    global tl
    if stage <= STAGE_START:
        fxion = np.zeros(4)   # index 0 unused

    # Statement functions: Eddington, and Krishna Swamy (1966, ApJ 145, 176)
    # (Fortran lines 65–71).
    def ttaul0(yy):
        return teffl - 0.031235 + 0.25 * math.log10(yy + constants_mod.cc23)

    def ttaul1(yy):
        return teffl - 0.031235 + 0.25 * math.log10(
            yy + 1.39 - 0.815 * math.exp(-2.54 * yy)
            - 0.025 * math.exp(-30.0 * yy))

    # T from the T-tau relation (Fortran lines 73–83). For KTTAU 3-5 TL
    # would keep its last value, but envint does not call qatm with them.
    g = math.exp(constants_mod.cln * gl) * fpl
    atmprt_mod.taul = x0
    tau = math.exp(constants_mod.cln * atmprt_mod.taul)
    hopf = gray_relation()
    if hopf.shape[0] > 0:
        tl = teffl - 0.031235 + 0.25 * math.log10(tau + hopf_q(hopf, atmprt_mod.taul))
    elif nmlpar_mod.kttau == 0:
        tl = ttaul0(tau)
    elif nmlpar_mod.kttau == 1:
        tl = ttaul1(tau)
    elif nmlpar_mod.kttau == 2:
        tl = teffl + hra(tau) - atmos_mod.hras

    # Density and opacity, then d log P / d log tau (Fortran lines 84–94).
    pl = y[1]
    if stage <= STAGE_START:
        (t, p, dl, d, beta, beta1, beta14, rmu, amu, emu, eta, qdt, qdp, qcp,
         dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha) = eqstat(
            tl, 0.0, pl, 0.0, 0.0, 0.0, x, z, 0.0, 0.0, 0.0, fxion, 0.0, 0.0,
            0.0, 0.0, eqsv[0], eqsv[1], eqsv[2], eqsv[3], 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, lderiv, latmo, ksaha)
    else:
        if stage == STAGE_EOS:
            eqstat_mod.eos_tail(r, tl, pl, x, z, fxion)
        (t, p, dl, d, beta, beta1, beta14, rmu, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
         qcpp) = r[:21].tolist()
        ksaha = int(r[21])
    eqsv[0] = qdt
    eqsv[1] = qdp
    eqsv[2] = qcp
    eqsv[3] = dela
    if stage == STAGE_OPAC:
        # The opacity's kernel stopped (condopacp): the plain code, as getopac itself does.
        accel.USE_NUMBA = False
        try:
            o, ol, qod, qot = families.opacity().plain(dl, tl, x, z, families.envelope_composition(x, z), fxion)
        finally:
            accel.USE_NUMBA = accel.HAVE_NUMBA
    else:
        # The installed opacity family's plain code (the default's: the translated getopac).
        o, ol, qod, qot = families.opacity().plain(dl, tl, x, z, families.envelope_composition(x, z), fxion)
    dydx[1] = g * tau / (p * o)
    katm = katm + 1
    atmprt_mod.ap = pl
    atmprt_mod.at = tl

    # Store the point for output (Fortran lines 95–119).
    if lsave or pulse1_mod.lpumod:
        atmprt_mod.ad = dl
        atmprt_mod.ao = o
        atmprt_mod.afxion[1] = fxion[1]
        atmprt_mod.afxion[2] = fxion[2]
        atmprt_mod.afxion[3] = fxion[3]
        q = pulse2_mod
        q.qtl = tl
        q.qt = math.exp(constants_mod.cln * tl)
        q.qpl = pl
        q.qp = math.exp(constants_mod.cln * pl)
        q.qdl = dl
        q.qd = math.exp(constants_mod.cln * dl)
        q.qo = o
        q.qol = ol
        q.qqdp = qdp
        q.qqed = 0.0
        q.qqod = qod
        q.qqot = qot
        q.qdel = 0.0
        q.qqdt = qdt
        q.qdela = dela
        q.qqcp = qcp
        q.qrmu = rmu
        q.qemu = emu

    return katm, ksaha


# --- The Numba kernel, a link of the envelope's chain (see qenv.py) --------------------------------------------------

# ctx's out: the module scalars qatm sets, in order (the first 3 always, the rest when saving), and its SAVE'd TL in
# cf[1].
OUT = ("taul", "ap", "at", "ad", "ao", "afxion1", "afxion2", "afxion3", "qtl", "qt", "qpl", "qp", "qdl", "qd", "qo",
       "qol", "qqdp", "qqod", "qqot", "qqdt", "qdela", "qqcp", "qrmu", "qemu")


def get(out: np.ndarray) -> None:
    """Fill the chain's slots from the modules (the inverse of put).

    Parameters
    ----------
    out : np.ndarray, shape: `(qenv.NOUT,)`, dtype: ``float``
        The slots; the first 24 (OUT) filled.

    """
    a = atmprt_mod
    q = pulse2_mod
    out[:24] = (a.taul, a.ap, a.at, a.ad, a.ao, a.afxion[1], a.afxion[2], a.afxion[3], q.qtl, q.qt, q.qpl, q.qp,
                q.qdl, q.qd, q.qo, q.qol, q.qqdp, q.qqod, q.qqot, q.qqdt, q.qdela, q.qqcp, q.qrmu, q.qemu)


def put(out: np.ndarray, lsave: bool, tlsave: float, eqsave: np.ndarray) -> None:
    """Write the module scalars of the kernel's last call from the chain's slots, and qatm's SAVE'd TL, QDT, QDP,
    QCP, and DELA.

    Parameters
    ----------
    out : np.ndarray, shape: `(qenv.NOUT,)`, dtype: ``float``
        The slots, named by OUT.
    lsave : bool
        LSAVE or LPUMOD: the slots after the 3rd are written only then.
    tlsave : float
        TL as the last call left it.
    eqsave : np.ndarray, shape: `(4,)`, dtype: ``float``
        QDT, QDP, QCP, DELA as the last call left them (eqsv).

    """
    global tl
    v = out.tolist()
    a = atmprt_mod
    q = pulse2_mod
    a.taul, a.ap, a.at = v[0:3]
    tl = tlsave
    eqsv[...] = eqsave
    if lsave:
        a.ad, a.ao = v[3:5]
        a.afxion[1], a.afxion[2], a.afxion[3] = v[5:8]
        (q.qtl, q.qt, q.qpl, q.qp, q.qdl, q.qd, q.qo, q.qol, q.qqdp, q.qqod, q.qqot, q.qqdt, q.qdela, q.qqcp, q.qrmu,
         q.qemu) = v[8:24]
        q.qqed = 0.0
        q.qdel = 0.0


@accel.njit(_nrt=False)
def _qatm_k(x0: float, y: np.ndarray, dydx: np.ndarray, fpl: float, gl: float, latmo: bool, lderiv: bool,
            lsave: bool, teffl: float, x: float, z: float, cf: np.ndarray, ci: np.ndarray, ctx: tuple) -> int:
    """qatm's kernel, a link of the envelope's chain (as qenv._qenv_k: dydx[1] set; KATM in ci[0], KSAHA in
    ci[1]; the SAVE'd TL in cf[1], and QDT, QDP, QCP, DELA in cf[2:6], read and set). Returns STAGE_DONE or the
    stage it stopped at (STAGE_START, STAGE_EOS, STAGE_OPAC)."""
    ea, eist, op, go, tpg, cons, fxion, r, out, ts = ctx
    ci[3] = ci[3] + 1
    forced = ci[3] == ts[0]
    cln, c4pil, cgl, clsunl, cdelrl, cmixl2, cmixl3, cc13, cc23, stotal, cmixlq, kttau, hras, hopf = cons
    # T from the T-tau relation (Fortran lines 73–83); a gray relation of the atmosphere family's first, where it has
    # one (hopf not empty: GrayAtmosphere).
    g = math.exp(cln * gl) * fpl
    taul = x0
    tau = math.exp(cln * taul)
    tl = cf[1]
    if hopf.shape[0] > 0:
        tl = teffl - 0.031235 + 0.25 * math.log10(tau + hopf_q(hopf, taul))
    elif kttau == 0:
        tl = teffl - 0.031235 + 0.25 * math.log10(tau + cc23)
    elif kttau == 1:
        tl = teffl - 0.031235 + 0.25 * math.log10(tau + 1.39 - 0.815 * math.exp(-2.54 * tau)
                                                  - 0.025 * math.exp(-30.0 * tau))
    elif kttau == 2:
        tl = teffl + _hra_nb(tau) - hras
    # Density and opacity, getopac's fast path checked first, then d log P / d log tau (Fortran lines 84–94).
    pl = y[1]
    if not _opac_ok(tl, x, z, op) or (forced and ts[1] == STAGE_START):
        return STAGE_START
    fxion[1] = 0.0
    fxion[2] = 0.0
    fxion[3] = 0.0
    if _eqstat_k(tl, pl, x, z, fxion, lderiv, latmo, ci[1], cf[2], cf[3], cf[4], cf[5], ea, eist, r):
        return STAGE_EOS
    if forced and ts[1] == STAGE_EOS:
        _eqstat_forced(ea, eist)
        return STAGE_EOS
    p = r[1]
    dl = r[2]
    o, ol, qod, qot, gstat = _getopac_c(dl, tl, x, z, ea[3], fxion, op, go, cln)
    if gstat != 0 or (forced and ts[1] == STAGE_OPAC):
        return STAGE_OPAC
    dydx[1] = g * tau / (p * o)
    ci[0] = ci[0] + 1
    ci[1] = int(r[21])
    ci[2] = ci[2] + 1
    cf[1] = tl
    cf[2] = r[11]
    cf[3] = r[12]
    cf[4] = r[13]
    cf[5] = r[14]
    # The module scalars, into the slots (Fortran lines 95–119).
    out[0] = taul
    out[1] = pl
    out[2] = tl
    if lsave:
        out[3] = dl
        out[4] = o
        out[5] = fxion[1]
        out[6] = fxion[2]
        out[7] = fxion[3]
        out[8] = tl
        out[9] = math.exp(cln * tl)
        out[10] = pl
        out[11] = math.exp(cln * pl)
        out[12] = dl
        out[13] = math.exp(cln * dl)
        out[14] = o
        out[15] = ol
        out[16] = r[12]
        out[17] = qod
        out[18] = qot
        out[19] = r[11]
        out[20] = r[14]
        out[21] = r[13]
        out[22] = r[7]
        out[23] = r[9]
    return STAGE_DONE


def cons_in() -> tuple:
    """The integrands' settings, the chain's `cons` (the atmosphere family's kernel_args): constants_mod's CLN, C4PIL,
    CGL, CLSUNL, CDELRL, CMIXL2, CMIXL3, CC13, CC23; comp_mod's STOTAL; qenvmix_mod's CMIXLQ; nmlpar_mod's KTTAU;
    atmos_mod's HRAS; and pyrec's own: the gray relation's Hopf table (empty: YREC's relation by KTTAU; hopf_q)."""
    c = constants_mod
    return (c.cln, c.c4pil, c.cgl, c.clsunl, c.cdelrl, c.cmixl2, c.cmixl3, c.cc13, c.cc23, float(comp_mod.stotal),
            float(qenvmix_mod.cmixlq), int(nmlpar_mod.kttau), float(atmos_mod.hras), NO_HOPF)


# pyrec's own: a gray T-tau relation given by its Hopf function q(tau), T^4 = (3/4) Teff^4 (tau + q(tau)), as a
# table (the atmosphere family's `hopf`, pyrec.physics.atmosphere.GrayAtmosphere): [log10 tau of the first node, the
# step in log10 tau, log10 tau at T = Teff (where the atmosphere ends: envint's XLIM), q(0) (envint's start), then q at
# the nodes]. Empty: YREC's relations, by KTTAU.
NO_HOPF = np.zeros(0)


@accel.njit(_nrt=False)
def hopf_q(hopf: np.ndarray, taul: float) -> float:
    """q(tau) from a Hopf table at log10 tau = taul: linear in log10 tau between the nodes, the end nodes' values
    beyond them (a constant table gives its constant exactly)."""
    n = hopf.shape[0] - 4
    u = (taul - hopf[0]) / hopf[1]
    if u <= 0.0:
        return hopf[4]
    if u >= n - 1:
        return hopf[3 + n]
    i = int(u)
    w = u - i
    return hopf[4 + i] + w * (hopf[5 + i] - hopf[4 + i])


def gray_relation() -> np.ndarray:
    """The installed atmosphere family's Hopf table (its `hopf`), or NO_HOPF."""
    h = getattr(families.atmosphere(), "hopf", None)
    return NO_HOPF if h is None else h
