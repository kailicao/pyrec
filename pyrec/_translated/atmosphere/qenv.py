"""Python version of qenv.f (YREC 7be4133): the right-hand side of the
envelope integration in log P, and the links of the envelope's compiled
chain that qatm.py shares.

Functions
---------
qenv : The routine; with Numba, one call of the chain's kernel (bsstep.Chain.deriv).
kernel_ok : Whether the chain's kernels serve the run's settings.
opac_args : getopac.fast_path's values that do not depend on the point, for _opac_ok.
gop_in, gop_out : getopac's kernel's arguments, and its module scalars to and from small arrays.
get, put : qenv's module scalars to and from the chain's slots (OUT).

The kernels: `_qenv_k` (the routine, a link of the chain), `_opac_ok` (getopac's fast path), `_getopac_c`
(getopac's kernel on the chain's context). `_qenv_plain` is the plain body, which finishes a call the kernel stopped
at (its stage).

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import acdpth_mod
from pyrec._translated.opacity import alot06_mod
from pyrec._translated.convection import comp_mod
from pyrec._translated.opacity import condopacp as condopacp_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.convection import dpmix_mod
from pyrec._translated.atmosphere import envprt_mod
from pyrec._translated.eos import eqstat as eqstat_mod
from pyrec._translated.opacity import getopal95 as getopal95_mod
from pyrec._translated.opacity import llot95_mod
from pyrec._translated.opacity import llot95a_mod
from pyrec._translated.opacity import newopac_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.convection import pualpha_mod
from pyrec._translated.io import pulse1_mod
from pyrec._translated.io import pulse2_mod
from pyrec._translated.atmosphere import qenvmix_mod
from pyrec._translated.eos.eqstat import _eqstat_forced, _eqstat_k
from pyrec.support.hook import eqstat  # the installed EOS family's plain code
from pyrec.support import hook as families
# the chains' opacity (hook.py)
from pyrec._translated.opacity.getopac import _getopac_point as opacity_point
# the chains' gradient
from pyrec._translated.convection.tpgrad import _tpgrad_point as convection_point


# The stages at which a chain's derivative kernel (_qenv_k, qatm._qatm_k) stops, for the plain body to finish the
# call (as coefft.py's kernel stops at a point).
STAGE_DONE = 0     # the call is done
STAGE_START = 1    # before the call: getopac's fast path not taken (the whole call is plain)
STAGE_EOS = 2      # after the EOS: a message or a status (eqstat.eos_tail)
STAGE_OPAC = 3     # after the EOS: getopac's kernel stopped (condopacp)
STAGE_GRAD = 4     # after the opacity: tpgrad's kernel sent the call back
NR = 32            # the chain's r: eqstat's 28 values, then O, OL, QOD, QOT
NOUT = 32          # the chain's slots of module scalars (OUT; qatm.OUT has 24)


def qenv(x0: float, y: np.ndarray, dydx: np.ndarray, b: float, fpl: float, ftl: float, gl: float, latmo: bool,
         lderiv: bool, locond: bool, lsave: bool, rl: float, teffl: float, x: float, z: float, kenv: int,
         ksaha: int) -> tuple[float, int, int]:
    """Derivatives of log(m/M), log T and log r with respect to log P in
    the envelope, from hydrostatic equilibrium, mass conservation and the
    temperature gradient of tpgrad. Also stores the point in envprt_mod
    (always) and pulse2_mod (when saving).

    Translates: qenv.f#QENV (7be4133)

    Arguments: x0 = log P; y (array of 3, index 0 unused) = log(m/M),
    log T, log r; the luminosity b, distortion factors fpl, ftl, teffl,
    x, z; lsave (store the point for output). The mixing length comes from
    qenvmix_mod.cmixlq, since the argument list is that of the derivative
    routine called by bsstep and mmid (gl and locond are not used).
    Arrays changed in place: dydx[1..3].

    Returns (rl, kenv, ksaha): rl, set to y[3]; the envelope-call
    counter, incremented; the counter of Saha calls, from eqstat.

    With Numba (accel.USE_NUMBA), the call runs as one kernel (_qenv_k,
    through the envelope chain's driver, Chain) where kernel_ok() allows;
    a part the kernel leaves (a message, a path of the plain code) is done
    here, by _qenv_plain from the kernel's stage.

    """

    if accel.USE_NUMBA and kernel_ok():
        from pyrec._translated.atmosphere.bsstep import Chain
        ch = Chain(1)
        rl, kenv, ksaha = ch.deriv(x0, y, dydx, b, fpl, ftl, gl, latmo, lderiv, lsave, rl, teffl, x, z, kenv, ksaha)
        ch.close()
        return rl, kenv, ksaha
    return _qenv_plain(x0, y, dydx, b, fpl, ftl, gl, latmo, lderiv, locond, lsave, rl, teffl, x, z, kenv, ksaha)


def _qenv_plain(x0: float, y: np.ndarray, dydx: np.ndarray, b: float, fpl: float, ftl: float, gl: float,
                latmo: bool, lderiv: bool, locond: bool, lsave: bool, rl: float, teffl: float, x: float, z: float,
                kenv: int, ksaha: int, stage: int = STAGE_START, r: np.ndarray | None = None,
                fxion: np.ndarray | None = None) -> tuple[float, int, int]:
    """qenv's plain body (Fortran lines 58–130), whole or from a stage the kernel stopped at.

    Parameters
    ----------
    x0 ... ksaha
        As qenv's.
    stage : int, default: STAGE_START
        STAGE_START: the whole call. STAGE_EOS: the EOS done by the kernel, with a message or a status to handle
        here (eqstat.eos_tail). STAGE_OPAC: the EOS done, getopac's kernel stopped (the plain getopac runs).
        STAGE_GRAD: the EOS and the opacity done, tpgrad's kernel sent the call back.
    r : np.ndarray, shape: `(NR,)`, dtype: ``float``, optional
        The kernel's results: eqstat's 28 values (eqstat._eqstat_k), then O, OL, QOD, QOT.
    fxion : np.ndarray, shape: `(4,)`, dtype: ``float``, optional
        The ionization fractions the kernel's EOS call set (index 0 unused).

    Returns
    -------
    rl, kenv, ksaha : float, int, int
        As qenv's.

    """

    c = constants_mod
    if stage <= STAGE_START:
        fxion = np.zeros(4)   # index 0 unused

    # The state, its equation of state, opacity and gradient (Fortran lines
    # 58–71).
    pl = x0
    sl = y[1] + comp_mod.stotal
    tl = y[2]
    rl = y[3]
    if stage <= STAGE_START:
        (t, p, dl, d, beta, beta1, beta14, rmu, amu, emu, eta, qdt, qdp, qcp,
         dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha) = eqstat(
            tl, 0.0, pl, 0.0, 0.0, 0.0, x, z, 0.0, 0.0, 0.0, fxion, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            lderiv, latmo, ksaha)
    else:
        if stage == STAGE_EOS:
            eqstat_mod.eos_tail(r, tl, pl, x, z, fxion)
        (t, p, dl, d, beta, beta1, beta14, rmu, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
         qcpp) = r[:21].tolist()
        ksaha = int(r[21])
    if stage <= STAGE_OPAC:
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
    else:
        o, ol, qod, qot = r[28:32].tolist()
    dpmix_mod.iovim = -1
    (dele, delr, qact, qacp, qacr, vel, lconv) = families.convection().plain(     # the convection family's
        tl, t, pl, p, d, rl, sl, b, o, qdt, qdp, qot, qod, qcp, 0.0,
        0.0, dela, qdtt, qdtp, qat, qap, 0.0, 0.0, 0.0, qcpt, qcpp,
        0.0, lderiv, False, fpl, ftl, teffl, qenvmix_mod.cmixlq)

    # The derivatives (Fortran lines 72–75).
    dydx[1] = -math.exp(c.cln * (c.c4pil + 4.0 * rl + pl - c.cgl - sl - sl)) / fpl
    dydx[2] = dele
    # Suspected bug (see the page): FPL multiplies here, where COEFFT's form
    # would divide.
    dydx[3] = -math.exp(c.cln * (pl + rl - c.cgl - sl - dl)) * fpl
    kenv = kenv + 1

    # Always store the basic structure variables (07/02) (Fortran lines
    # 76–94).
    e = envprt_mod
    e.ep = pl
    e.et = tl
    e.es = sl - comp_mod.stotal
    e.er = rl
    e.ed = dl
    e.evel = vel
    # Always store the gradients (for tracking the convection zone) (JVS 08/13).
    e.edel[1] = delr
    e.edel[2] = dela
    e.edel[3] = dele
    e.ebeta = beta
    # Also always save these, for the profile (JVS 08/25).
    e.efxion[1] = fxion[1]
    e.efxion[2] = fxion[2]
    e.efxion[3] = fxion[3]
    q = pulse2_mod
    q.qqdp = qdp
    q.qqdt = qdt
    q.qqcp = qcp

    # Store more for output (Fortran lines 96–130).
    if lsave or pulse1_mod.lpumod:
        e.eo = o
        # These repeat the assignments above.
        e.efxion[1] = fxion[1]
        e.efxion[2] = fxion[2]
        e.efxion[3] = fxion[3]
        q.qtl = tl
        q.qt = math.exp(c.cln * tl)
        q.qpl = pl
        q.qp = math.exp(c.cln * pl)
        q.qdl = dl
        q.qd = math.exp(c.cln * dl)
        q.qo = o
        q.qol = ol
        q.qfs = math.exp(c.cln * (sl - comp_mod.stotal))
        q.qqdp = qdp
        q.qqed = 0.0
        q.qqod = qod
        q.qqot = qot
        q.qdel = dele
        q.qqdt = qdt
        q.qdela = dela
        q.qqcp = qcp
        q.qrmu = rmu
        q.qemu = emu

    return rl, kenv, ksaha


# --- The Numba kernel, a link of the envelope's chain ----------------------------------------------------------------
#
# _qenv_k runs qenv's operations, calling eqstat's dispatch (_eqstat_k, over eqstat2's kernel), getopac's kernel, and
# tpgrad's kernel directly; mmid.py's and bsstep.py's kernels call it on every derivative of the envelope's
# integration (bsstep.Chain drives them from Python). The chain's context (ctx, built by bsstep.Chain) holds the
# module state the kernels read; the scalars a call sets go to ctx's `out` (OUT names them, put() writes them back);
# the counters and RL to ci and cf. At a call it does not cover, the kernel stops with a stage (as coefft.py's does:
# 1 before the call, getopac's fast path not taken; 2 after the EOS, a message or a status; 3 after the EOS, getopac's
# kernel stopped; 4 after the opacity, tpgrad's kernel sent the call back), the EOS's values in ctx's r, and
# _qenv_plain does the rest.

# For the tests: (n, stage) makes the n-th derivative call of a Chain stop at that stage as if a callee had sent it
# to the plain code (bsstep.Chain passes it in ctx), so that the plain code's resumption is checked; (-1, 0)
# otherwise. As coefft.test_stop.
test_stop = np.array([-1, 0], dtype=np.int64)

# ctx's out: the module scalars qenv sets, in order (the first 16 always, the rest when saving).
OUT = ("ep", "et", "es", "er", "ed", "evel", "ebeta", "edel1", "edel2", "edel3", "efxion1", "efxion2", "efxion3",
       "qqdp", "qqdt", "qqcp", "eo", "qtl", "qt", "qpl", "qp", "qdl", "qd", "qo", "qol", "qfs", "qqod", "qqot", "qdel",
       "qdela", "qrmu", "qemu")


def kernel_ok() -> bool:
    """Whether the chain's kernels serve the run's settings: the installed EOS's and convection's `serves`
    (families.chains_serve; the defaults': no numerical EOS derivatives, LNUMDERIV; the spots, SPOTF, are in tpgrad's
    kernel)."""
    return families.chains_serve()


def opac_args() -> tuple:
    """getopac.fast_path's values that do not depend on the point, for _opac_ok.

    Returns
    -------
    tuple
        TMOLMIN, TMOLMAX, LALEX06, alot06_mod's ZE and XE, ZENV, OPTOL, L2Z, LOPAL95, the first and last log T of
        OPAL 1995's grid, LADON and LACOUT, ZTAB, whether condopacp's table is still to be read (LCONDOPACP and
        not yet read: a path of the plain code), and LCONDOPACP.

    """
    nml = nmlpar_mod
    a = alot06_mod
    cm = condopacp_mod
    tgr = llot95a_mod.tgr
    return (nml.tmolmin, nml.tmolmax, nml.lalex06, a.ze, a.xe, comp_mod.zenv, nml.optol, newopac_mod.l2z,
            nml.lopal95, tgr[1], tgr[getopal95_mod.NUMT], acdpth_mod.ladon and acdpth_mod.lacout, llot95_mod.ztab,
            nml.lcondopacp and cm.krun != 12345, nml.lcondopacp, nml.lpurez, families.opacity_everywhere())


_ga = np.zeros(2, dtype=np.int64)        # getopac's kernel: alot06_mod's IT and ID
_guess = np.zeros(3, dtype=np.int64)     # condopacp's guesses


def gop_in() -> tuple:
    """getopac's kernel's arguments after (dl, tl, x, z, fxion), as the installed opacity family's data
    (families.opacity().kernel_args(); for the translated routines' own binding, getopac.data_in()'s named tuple: the
    settings, the tables, and the module scalars it sets read into small arrays); gop_out() writes the scalars back."""
    return families.opacity().kernel_args()


def gop_out(gop: tuple) -> None:
    """getopac's module scalars back from gop_in()'s arrays (the installed family's kernel_args_out)."""
    families.opacity().kernel_args_out(gop)


def get(out: np.ndarray) -> None:
    """Fill the chain's slots from the modules (the inverse of put), so that a slot no call sets holds the module's
    value.

    Parameters
    ----------
    out : np.ndarray, shape: `(NOUT,)`, dtype: ``float``
        The slots, named by OUT; filled.

    """
    e = envprt_mod
    q = pulse2_mod
    out[:] = (e.ep, e.et, e.es, e.er, e.ed, e.evel, e.ebeta, e.edel[1], e.edel[2], e.edel[3], e.efxion[1],
              e.efxion[2], e.efxion[3], q.qqdp, q.qqdt, q.qqcp, e.eo, q.qtl, q.qt, q.qpl, q.qp, q.qdl, q.qd, q.qo,
              q.qol, q.qfs, q.qqod, q.qqot, q.qdel, q.qdela, q.qrmu, q.qemu)


def put(out: np.ndarray, lsave: bool) -> None:
    """Write the module scalars of the kernel's last call, from the chain's slots, and those qenv's callees'
    wrappers set (DPMIX_MOD.IOVIM, pualpha_mod's three zeros).

    Parameters
    ----------
    out : np.ndarray, shape: `(NOUT,)`, dtype: ``float``
        The slots, named by OUT.
    lsave : bool
        Whether the call saved the point (LSAVE or LPUMOD): the slots after the 16th are written only then.

    """
    v = out.tolist()
    e = envprt_mod
    q = pulse2_mod
    e.ep, e.et, e.es, e.er, e.ed, e.evel, e.ebeta = v[0:7]
    e.edel[1], e.edel[2], e.edel[3] = v[7:10]
    e.efxion[1], e.efxion[2], e.efxion[3] = v[10:13]
    q.qqdp, q.qqdt, q.qqcp = v[13:16]
    if lsave:
        (e.eo, q.qtl, q.qt, q.qpl, q.qp, q.qdl, q.qd, q.qo, q.qol, q.qfs, q.qqod, q.qqot, q.qdel, q.qdela, q.qrmu,
         q.qemu) = v[16:32]
        q.qqed = 0.0
    dpmix_mod.iovim = -1
    pualpha_mod.alfmlt = 0.0
    pualpha_mod.phmlt = 0.0
    pualpha_mod.cmxmlt = 0.0


@accel.njit(_nrt=False)
def _opac_ok(tl: float, x: float, z: float, op: tuple) -> bool:
    """getopac.fast_path (with getopal95's) on opac_args()'s values: whether getopac's kernel serves the point. It
    does not depend on DL, so it is checked before the EOS."""
    (tmolmin, tmolmax, lalex06, ze, xe, zenvo, optol, l2z, lopal95, tgr1, tgrn, ladonacout, ztab, nocond,
     lcondopacp, lpurez, op_everywhere) = op
    if op_everywhere:                       # an opacity family that is not YREC's: its kernel takes every point
        return True
    lgotatm = tl <= tmolmax
    if lgotatm and (not lalex06 or abs(z - ze) > 1.0e-8 or abs(x - xe) > 1.0e-8):
        return False
    if not (tl < tmolmin and lgotatm):
        if z > 0.1 and tl > 7.0:
            if not lpurez:                  # the helium-burning path is in getopac's kernel
                return False
        elif z > 0.12 or (abs(z - zenvo) > optol and not l2z and not lopal95):
            return False
        if not lopal95:
            return False
        if tl < tgr1 or tl > tgrn or ladonacout:     # the 4D path (Z off ztab) is in the kernel
            return False
    if nocond:
        return False
    return True


@accel.njit(_nrt=False)
def _getopac_c(dl: float, tl: float, x: float, z: float, comp: np.ndarray, fxion: np.ndarray, op: tuple, go: tuple,
               cln: float) -> tuple:
    """getopac's kernel on the chain's context (op = opac_args(), go = gop_in()): (O, OL, QOD, QOT, status).
    The call goes through `opacity_point` (getopac._getopac_point, the translated routine's own binding, or the
    installed family's kernel in the generated chains, hook.py), go its data; op and cln are not read here."""
    return opacity_point(dl, tl, x, z, comp, fxion, go)


@accel.njit(_nrt=False)
def _qenv_k(x0: float, y: np.ndarray, dydx: np.ndarray, b: float, fpl: float, ftl: float, latmo: bool,
            lderiv: bool, lsave: bool, teffl: float, x: float, z: float, cf: np.ndarray, ci: np.ndarray,
            ctx: tuple) -> int:
    """qenv's kernel, a link of the envelope's chain.

    Parameters
    ----------
    x0, y, b, fpl, ftl, latmo, lderiv, teffl, x, z
        As qenv's (y: shape `(4,)`, index 0 unused).
    dydx : np.ndarray, shape: `(4,)`, dtype: ``float``
        Set: the three derivatives (index 0 unused).
    lsave : bool
        LSAVE or LPUMOD: whether the point is saved (the slots after the 16th).
    cf : np.ndarray, shape: `(NCF,)`, dtype: ``float``
        RL, set to y[3] (and qatm's SAVE'd values, not used here).
    ci : np.ndarray, shape: `(NCI,)`, dtype: ``int64``
        KENV (incremented), KSAHA (set), the calls done since the last put (incremented), the calls begun
        (incremented; test_stop).
    ctx : tuple
        The chain's context (bsstep.Chain.open): eqstat.eos_args(), the EOS state (EIST), opac_args(), gop_in(),
        tpgrad's scalars, the constants, the work arrays fxion, r, and out, and test_stop.

    Returns
    -------
    int
        STAGE_DONE, or the stage it stopped at (STAGE_START: getopac's fast path not taken; STAGE_EOS: a message or
        a status of the EOS; STAGE_OPAC: getopac's kernel stopped; STAGE_GRAD: tpgrad's kernel sent the call back),
        the EOS's values then in ctx's r, for _qenv_plain.

    """
    ea, eist, op, go, tpg, cons, fxion, r, out, ts = ctx
    ci[3] = ci[3] + 1
    forced = ci[3] == ts[0]
    cln, c4pil, cgl, clsunl, cdelrl, cmixl2, cmixl3, cc13, cc23, stotal, cmixlq, kttau, hras, hopf = cons
    # tpg is the convection family's data (hook.py), read by convection_point.
    # The state; getopac's fast path checked first (Fortran lines 58–61).
    pl = x0
    sl = y[1] + stotal
    tl = y[2]
    rl = y[3]
    if not _opac_ok(tl, x, z, op) or (forced and ts[1] == STAGE_START):
        return STAGE_START
    # The equation of state, opacity, and gradient (Fortran lines 62–71).
    fxion[1] = 0.0
    fxion[2] = 0.0
    fxion[3] = 0.0
    # QDT, QDP, QCP, DELA passed in as zero: ENVINT calls QENV with LATMO false, so EQSAHA sets all four (QENV's
    # SAVE'd values do not reach its results).
    if _eqstat_k(tl, pl, x, z, fxion, lderiv, latmo, ci[1], 0.0, 0.0, 0.0, 0.0, ea, eist, r):
        return STAGE_EOS
    if forced and ts[1] == STAGE_EOS:
        _eqstat_forced(ea, eist)
        return STAGE_EOS
    t = r[0]
    p = r[1]
    dl = r[2]
    d = r[3]
    beta = r[4]
    rmu = r[7]
    emu = r[9]
    qdt = r[11]
    qdp = r[12]
    qcp = r[13]
    dela = r[14]
    o, ol, qod, qot, gstat = _getopac_c(dl, tl, x, z, ea[3], fxion, op, go, cln)
    if gstat != 0 or (forced and ts[1] == STAGE_OPAC):
        return STAGE_OPAC
    r[28] = o
    r[29] = ol
    r[30] = qod
    r[31] = qot
    # The installed convection family's point.
    g = convection_point(tl, t, pl, p, d, rl, sl, b, o, qdt, qdp, qot, qod, qcp, dela, r[15], r[16], r[17], r[18],
                         0.0, 0.0, 0.0, r[19], r[20], lderiv, fpl, ftl, cmixlq, -1, tpg)
    if g[7] != 0 or (forced and ts[1] == STAGE_GRAD):
        return STAGE_GRAD
    dele = g[0]
    delr = g[1]
    vel = g[5]

    # The derivatives and the counters (Fortran lines 72–75).
    dydx[1] = -math.exp(cln * (c4pil + 4.0 * rl + pl - cgl - sl - sl)) / fpl
    dydx[2] = dele
    dydx[3] = -math.exp(cln * (pl + rl - cgl - sl - dl)) * fpl
    ci[0] = ci[0] + 1
    ci[1] = int(r[21])
    ci[2] = ci[2] + 1
    cf[0] = rl

    # The module scalars, into the slots (Fortran lines 76–130).
    out[0] = pl
    out[1] = tl
    out[2] = sl - stotal
    out[3] = rl
    out[4] = dl
    out[5] = vel
    out[6] = beta
    out[7] = delr
    out[8] = dela
    out[9] = dele
    out[10] = fxion[1]
    out[11] = fxion[2]
    out[12] = fxion[3]
    out[13] = qdp
    out[14] = qdt
    out[15] = qcp
    if lsave:
        out[16] = o
        out[17] = tl
        out[18] = math.exp(cln * tl)
        out[19] = pl
        out[20] = math.exp(cln * pl)
        out[21] = dl
        out[22] = math.exp(cln * dl)
        out[23] = o
        out[24] = ol
        out[25] = math.exp(cln * (sl - stotal))
        out[26] = qod
        out[27] = qot
        out[28] = dele
        out[29] = dela
        out[30] = rmu
        out[31] = emu
    return STAGE_DONE
