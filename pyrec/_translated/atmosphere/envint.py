"""Python version of envint.f (YREC 7be4133 with its pull requests' fixes): the atmosphere
and envelope integrations, from the surface down to the fitting point.

Functions
---------
envint : The routine; with Numba, each integration loop as one kernel (or step by step where a step writes output).

The loop kernels are `_atm_loop_k` and `_env_loop_k`, driven by `_atm_loop`, `_env_loop`, and `_run_loop`
(bsstep.Chain); `_store_envelope_point`, `_envelope_pulse_point`, `_fmt260`, `_pulse_lines`, and `_e0p` are the plain
body's helpers.

"""

import functools
import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import acdpth_mod
from pyrec.support import hook as families
from pyrec._translated.atmosphere import atmos_mod
from pyrec._translated.atmosphere import atmprt_mod
from pyrec._translated.atmosphere import atmstruct_mod
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.atmosphere import envprt_mod
from pyrec._translated.atmosphere import envstruct_mod
from pyrec._translated.atmosphere import intpar_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.mass_loss import ovrtrn_mod
from pyrec._translated.convection import pualpha_mod
from pyrec._translated.io import pulse1_mod
from pyrec._translated.io import pulse2_mod
from pyrec._translated.atmosphere import qenvmix_mod
from pyrec._translated.atmosphere.alsurfp import alsurfp
from pyrec._translated.atmosphere import bsstep as bsstep_mod
from pyrec._translated.atmosphere import mmid as mmid_mod
from pyrec._translated.atmosphere import ratext as ratext_mod
from pyrec._translated.atmosphere.bsstep import STATUS_UNDERFLOW, WHERE_MMID, Chain, _step_k, bsstep
from pyrec.support.hook import eqstat  # the installed EOS family's plain code
from pyrec._translated.atmosphere.hra import hra
from pyrec._translated.atmosphere.kcsurfp import kcsurfp
from pyrec._translated.atmosphere.qenv import STAGE_DONE, kernel_ok
from pyrec._translated.atmosphere.qatm import gray_relation
from pyrec._translated.atmosphere.surfp import surfp
from pyrec._translated.mass_loss.taucal import taucal

# Fortran line 98.
MAXSTP = 2000             # the maximum number of integration steps (DBG)
TINY = 1.0e-30
JSON = dimensions_mod.json

# End-of-data marker for the pulsation files (DATA XYZ/22*99.99D0/)
# (Fortran line 195).
XYZ = np.full(23, 99.99)

# Locals kept between calls (SAVE) whose old values can be read: the
# previous point's taup, op, dp (suspected bug 3 on the page), the step
# counts, last mass difference and errors printed at the end (suspected
# bug 4), and ENVG, which is never set (suspected bug 1) (Fortran line
# 202).
taup = 0.0
op = 0.0
dp = 0.0
nok = 0
nbad = 0
sdif = 0.0
y = np.zeros(4)
errsum = np.zeros(4)
envg = np.zeros(JSON + 1)
envs1 = np.zeros(JSON + 1)
envs2 = np.zeros(JSON + 1)
edel1 = np.zeros(JSON + 1)
edel2 = np.zeros(JSON + 1)
# QDT, QDP, QCP, DELA, QDTT, QDTP, QAT, QAP, QCPT, QCPP, also SAVE'd: ENVINT
# passes them to EQSTAT at the atmosphere's first point, which with LATMO
# leaves them as they are except where SCV's table, the relativistic blend,
# or OPAL sets some, so the first point's print (without LSTCH) can show an
# earlier call's (Fortran lines 286–314).
eqsv = np.zeros(10)


def _e0p(v: float, w: int, d: int) -> str:
    """Fortran's Ew.d edit descriptor under the default scale factor 0P (the
    0.ddd form), as gfortran writes it.

    Parameters
    ----------
    v : float
        The value.
    w, d : int
        The field's width and the digits after the point.

    Returns
    -------
    str
        The field, right-justified to w characters: the leading 0 dropped
        where the field is too narrow for it, the E dropped for an exponent
        beyond 99, and '*' * w if it still does not fit (checked against
        gfortran 13.3.0 on 48,204 fields).
    """
    if not math.isfinite(v):
        return iounits_mod.not_finite(v, w)
    m, x = f"{v:.{d - 1}E}".split('E')
    sign = '-' if m.startswith('-') else ''
    digits = m.lstrip('-').replace('.', '')
    x = 0 if v == 0 else int(x) + 1
    exp = f"E{x:+03d}" if abs(x) <= 99 else f"{x:+04d}"
    text = f"{sign}0.{digits}{exp}"
    if len(text) > w:
        text = f"{sign}.{digits}{exp}"
    return text.rjust(w) if len(text) <= w and abs(x) <= 999 else '*' * w


def _e0p_text(vals: list, d: int) -> str | None:
    """The 0PEw.d fields of vals, w = d + 7 (E16.9 and E23.16, the pulsation files' widths), joined: the same text as
    _e0p(v, d + 7, d) of each value; None where a value needs _e0p's other branches (an exponent of three digits, a
    result beyond E+99 or E-99, inf, NaN), and the caller then formats value by value.

    As putmodel2._e0_block: every value formatted once by C's correctly rounded 1PE(d+6).(d-1) (the mantissa _e0p
    takes from Python's E format), in one call; the fields then rearranged as bytes, the mantissa's digits moved
    behind "0." and the exponent raised by one (zero keeps E+00, as _e0p writes it).

    """
    n = len(vals)
    ws = d + 6                                           # the 1P field: sign, d digits, the point, E, sign, 2 digits
    text = f"%{ws}.{d - 1}E" * n % tuple(vals)
    if len(text) != ws * n:
        return None                                      # a negative value with an exponent of three digits, inf, NaN
    src = np.frombuffer(text.encode("ascii"), dtype=np.uint8).reshape(n, ws)
    if not (src[:, ws - 4] == 69).all():                 # 'E' where a two-digit exponent puts it
        return None
    w = d + 7
    out = np.empty((n, w), dtype=np.uint8)
    out[:, 0] = src[:, 0]                                # the sign: ' ' or '-'
    out[:, 1] = 48                                       # '0'
    out[:, 2] = 46                                       # '.'
    out[:, 3] = src[:, 1]                                # the mantissa's d digits
    out[:, 4:d + 3] = src[:, 3:d + 2]
    out[:, d + 3] = 69                                   # 'E'
    e = (src[:, ws - 2].astype(np.int64) - 48) * 10 + (src[:, ws - 1].astype(np.int64) - 48)
    e = np.where(src[:, ws - 3] == 45, -e, e) + 1
    e[np.asarray(vals, dtype=np.float64) == 0] = 0
    if np.abs(e).max() > 99:
        return None
    out[:, d + 4] = np.where(e < 0, 45, 43)              # '-' or '+'
    ae = np.abs(e)
    out[:, d + 5] = 48 + ae // 10
    out[:, d + 6] = 48 + ae % 10
    return out.tobytes().decode("ascii")


# The pulsation files' points, kept by _pulse_lines while ENVINT runs and written by _pulse_flush when it returns
# (or stops): per unit, the (values, per_line) of each WRITE in order. The files' text is the same, record by record;
# formatting all of a call's points at once (_e0p_text) and writing them in one call is several times faster than a
# WRITE per point. Nothing else writes these units while ENVINT runs.
_pulse_buf: dict = {}


def _pulse_lines(unit, values, per_line):
    """Write values to a pulsation file, per_line to a line (FORMATs 5001:
    5E16.9 and 6001: 5E23.16, as 5, 5, 5, 4; 6003: 6E23.16, as 6, 6, 6,
    4), each value in Fortran's 0P form (_e0p). The record is kept in
    _pulse_buf until _pulse_flush writes it."""

    _pulse_buf.setdefault(unit, []).append((values, per_line))


def _pulse_flush():
    """Write the records _pulse_lines kept, unit by unit, in their order (as each WRITE would have)."""

    while _pulse_buf:
        unit, recs = _pulse_buf.popitem()
        lines = []
        for d in (9, 16):                                # E16.9 (per_line 0), E23.16 (5 or 6)
            sel = [r for r in recs if (r[1] == 0) == (d == 9)]
            if not sel:
                continue
            vals = [float(v) for r in sel for v in r[0]]
            text = _e0p_text(vals, d)
            if text is None:
                text = "".join(_e0p(v, d + 7, d) for v in vals)
            w = d + 7
            pos = 0
            for r in sel:
                per = r[1] or 5
                n = len(r[0])
                for k in range(0, n, per):
                    m = min(per, n - k)
                    lines.append((r, text[pos + k * w:pos + (k + m) * w]))
                pos += n * w
        # Back into the records' order (the two widths are not mixed in one run, but keep the order whatever).
        order = {id(r): i for i, r in enumerate(recs)}
        lines.sort(key=lambda t: order[id(t[0])])
        iounits_mod.write(unit, "\n".join(t[1] for t in lines))


def _pulse_buffered(fn):
    """ENVINT with its pulsation records written when it returns or stops (_pulse_flush)."""

    @functools.wraps(fn)
    def envint(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            if _pulse_buf:
                _pulse_flush()
    return envint


def _fmt260(eg, de):
    """FORMAT 260: one envelope point of the .store table."""

    e = envprt_mod
    q = pulse2_mod
    chrh = 1.0 / q.qqdp
    cht = -chrh * q.qqdt
    cv = q.qqcp - math.exp(constants_mod.cln * (e.ep - e.ed - e.et)) \
        * (cht * cht) / chrh
    gam1 = chrh * q.qqcp / cv
    return (f" {eg:10.3E}{e.ep:10.7f}{e.et:10.7f}{de:14.7E}{e.es:14.7E}"
            f"{e.ed:10.7f}{e.eo:10.2E}{e.ebeta:7.3f}{e.edel[1]:9.2E}"
            f"{e.edel[2]:6.3f}{e.edel[3]:6.3f}{e.efxion[1]:6.3f}"
            f"{e.efxion[2]:6.3f}{e.efxion[3]:6.3f}{e.evel:9.2E}"
            f"{gam1:12.8f}{q.qqdp:12.8f}")


@_pulse_buffered
def envint(b: float, fpl: float, ftl: float, gl: float, hstot: float, ie: int, lprt: bool, lsbc: bool, plim: float,
           rl: float, teffl: float, x: float, z: float, estore: np.ndarray, istore: int, katm: int, kenv: int,
           ksaha: int, ps: np.ndarray, rs: np.ndarray, ts: np.ndarray, lpulpt: bool, cmixl: float) -> tuple[float, int,
           int, int, int]:
    """Integrate the atmosphere (gray T-tau, or read from a table) and the
    envelope (in log P) down to the fitting mass; return the fitting
    point's P, T, r, store the envelope profile in envstruct_mod, and find
    the base of the convection zone and its overturn time.

    Translates: envint.f#ENVINT (7be4133 with its pull requests' fixes)

    Arguments: b (L), fpl, ftl (rotational corrections), gl (log g),
    hstot (log M), ie (the point of the envelope triangle), lprt, lsbc
    (compute the boundary condition), plim (the expected end pressure), rl
    (log R), teffl, x, z, lpulpt (pulsation output), cmixl (the mixing
    length, relayed to qenv through qenvmix_mod); istore and the counters
    katm, kenv, ksaha. Arrays changed in place: ps, rs, ts (log P, log T,
    log r at the fitting point, entry ie, set only with lsbc), estore (the
    state where T first reaches TENV).

    Returns (rl, istore, katm, kenv, ksaha): rl as QENV last set it
    (log r at the last envelope point; as passed in if QENV was not
    called).

    """

    global taup, op, dp, nok, nbad, sdif
    c = constants_mod
    nml = nmlpar_mod
    io = iounits_mod
    q = pulse2_mod
    apr = atmprt_mod
    epr = envprt_mod
    env = envstruct_mod
    atm = atmstruct_mod
    acd = acdpth_mod
    # Fortran lines 175–176.
    dydx = np.zeros(4)
    yscal = np.zeros(4)
    ystart = np.zeros(4)
    err = np.zeros(4)
    fxion = np.zeros(4)

    # The installed atmosphere family's integrands, from Python (the translated qatm and qenv by default).
    qatm, qenv = families.atmosphere().atmosphere_plain, families.atmosphere().envelope_plain

    # QENV is called through BSSTEP with a fixed argument list, so CMIXL
    # reaches it through qenvmix_mod (Fortran line 204).
    qenvmix_mod.cmixlq = cmixl

    # Pulsation output: turn on the derivative calculator (DBG) (Fortran
    # lines 205–218).
    if lpulpt and lprt:
        pulse1_mod.lpumod = True
        lderiv = True
        latmo = False
    else:
        pulse1_mod.lpumod = False
        lderiv = False
        latmo = True
    locond = False
    # Derivatives are always calculated (the profiles need them) (JVS 10/07/13).
    lderiv = True

    # Fortran lines 220–225.
    if lprt and nml.lstatm:
        if not nml.lstch:
            io.write(io.istor, "\n******** ATMOSPHERE BEGIN ********")  # 60

    # Tabulated atmospheres give the photospheric pressure directly
    # (Fortran lines 227–257).
    tabulated = False
    if nml.kttau == 3:
        # Kurucz atmospheres.
        if nml.lstch:
            nml.lstatm = False
        surfp(teffl, gl, lprt and nml.lstatm)
        tabulated = True
    elif nml.kttau == 5:
        # Kurucz (Castelli-Kurucz 2004) atmospheres.
        if nml.lstch:
            nml.lstatm = False
        kcsurfp(teffl, gl, lprt and nml.lstatm)
        tabulated = True
    elif nml.kttau == 4:
        # Allard & Hauschildt atmospheres.
        if nml.lstch:
            nml.lstatm = False
        lalfail = alsurfp(teffl, gl, lprt and nml.lstatm, False)
        if lalfail:
            # Gray atmospheres until SURFBC switches back. Question (see the
            # page): a failure in log g.
            nml.kttau = 0
            nml.lttau = True
            print(" ENVINT: Change to gray atmosphere (KTTAU=0)")
            io.write(io.ishort, " ENVINT: Change to gray atmosphere (KTTAU=0)")
        else:
            tabulated = True

    if not tabulated:
        # label 2: gray atmosphere. Guess T at an optical depth near zero
        # (Fortran lines 258–268).
        errsum[1] = 0.0
        hopf = gray_relation()   # pyrec's own: the atmosphere family's gray relation, where it has one (qatm.hopf_q)
        if hopf.shape[0] > 0:
            tl = teffl - 0.031235 + 0.25 * math.log10(hopf[3])
        elif nml.kttau == 0:
            tl = teffl - 0.031235 + 0.25 * math.log10(c.cc23)
        elif nml.kttau == 1:
            tl = teffl - 0.031235 + 0.25 * math.log10(0.550)
        elif nml.kttau == 2:
            tl = teffl + hra(c.cc23) - atmos_mod.hras

        # Very occasionally the start (x0) lies past the end (xlim): the
        # starting density is then divided by 10 and the start retried
        # (Fortran lines 269–378). Suspected bug (see the page): no limit on
        # retries.
        atmdx = nml.atmd0
        while True:                                # label 1998
            t = math.exp(c.cln * tl)
            # P at this T and the chosen starting density.
            pl = math.log10((c.cgas * atmdx + c.ca3 * ((t * t) * t)) * t)
            # The optical depth (x0 = log tau) where the integration begins.
            (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta,
             qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp,
             ksaha) = eqstat(tl, t, pl, 0.0, 0.0, 0.0, x, z, 0.0, 0.0, 0.0,
                             fxion, 0.0, 0.0, 0.0, 0.0, *eqsv.tolist(), lderiv,
                             latmo, ksaha)
            eqsv[:] = (qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp)
            o, ol, qod, qot = families.opacity().plain(dl, tl, x, z, families.envelope_composition(x, z), fxion)
            x0 = pl - gl + math.log10(o)
            y[1] = pl
            # The slope includes fpl, as qatm's do (MHP 10/29/26).
            dydx[1] = math.exp(c.cln * (gl + x0 - ol - pl)) * fpl
            if lprt and nml.lstatm:
                if not nml.lstch:
                    io.write(io.istor,
                             "      TAU         P          T          D"
                             "           O         HII  HEII HEIII   SAHA"
                             "   KATM")                # format 10
                beta = 1.0 - c.ca3 * ((t * t) * (t * t)) / p
                # Fortran line 302. With LATMO (every call but pulsation
                # output) EQSAHA leaves QDP as passed in (eqsv), and at
                # temperatures where EQSTAT2 bypasses EQRELV (LONLYS) nothing
                # else sets it unless SCV's table covers the point: QDP = 0
                # without OPAL (YREC's Test_m0p3feh+0p0GS98_yaleeos_ZAMS and
                # _scv_ZAMS), and the Fortran divides by zero (IEEE: CHRH =
                # +Inf, then CHT, CV, GAM1 Inf or NaN; the release build traps
                # nothing), used only in the print below, which LSTCH skips.
                # pyrec divides as NumPy does, where Python would raise
                # ZeroDivisionError.
                with np.errstate(divide="ignore", invalid="ignore"):
                    chrh = float(np.float64(1.0) / np.float64(qdp))
                cht = -chrh * qdt
                # c_P (qcp), not its derivative qcpp, as the later points use (YREC's pull request #77).
                cv = qcp - math.exp(c.cln * (pl - dl - tl)) * (cht * cht) / chrh
                gam1 = chrh * qcp / cv
                if not nml.lstch:
                    io.write(io.istor,
                             f" {x0:11.7f}{pl:11.7f}{tl:11.7f}{dl:11.7f}"
                             f"{o:14.7E}{fxion[1]:6.3f}{fxion[2]:6.3f}"
                             f"{fxion[3]:6.3f}{ksaha:7d}{katm:7d}"
                             f"{gam1:12.8f}{qdp:12.8f}{qdt:12.8f}"
                             f"{beta:12.8f}{qcp:12.5E}{cv:12.5E}")  # 20
            # Pulsation output: the initial point (DBG) (Fortran lines
            # 320–360).
            if lpulpt and lprt:
                q.qqed = 0.0
                qesum = 0.0
                q.qqet = 0.0
                q.qfs = 1.0
                taup = math.exp(c.cln * x0)
                op = o
                dp = math.exp(c.cln * dl)
                deltr = 0.0
                pelpf = c.cgas * t * d * emu
                # From the first lines of TPGRAD.
                delr = o * b * math.exp(c.cln * (pl - hstot - 4.0 * tl
                                                 + c.clsunl - c.cgl
                                                 + c.cdelrl)) * ftl / fpl
                del_ = delr if delr - dela <= 1.0e-6 else dela
                if nml.ipver == 1:
                    # QQED, not QED, the atmosphere's energy generation (MHP 10/02).
                    _pulse_lines(io.iopatm,
                                 [deltr, q.qfs, b, tl, dl, pl, qesum, o, qdp,
                                  q.qqed, q.qqet, qod, qot, del_, dela, qcp,
                                  rmu, qdt, pelpf], 0)        # format 5001
                elif nml.ipver in (2, 3):
                    _pulse_lines(io.iopatm,
                                 [deltr, q.qfs, b, tl, dl, pl, taup, o, qdp,
                                  q.qqed, q.qqet, qod, qot, del_, dela, qcp,
                                  rmu, qdt, pelpf], 5)        # format 6001
            # Integrate dP/dtau from this tau to tau = 2/3 (Fortran lines
            # 361–378).
            nv = 1
            eps = nml.atmerr
            if hopf.shape[0] > 0:
                xlim = hopf[2]
            elif nml.kttau == 1:
                # Krishna Swamy: tau = 0.312156330 at Teff.
                xlim = -0.505627854
            else:
                # tau = 2/3 at Teff.
                xlim = -0.176091259
            if x0 > xlim:
                # List-directed output (Fortran line 375): each REAL*8 in gfortran's G25.17E3 form, after a blank.
                from pyrec._translated.io.parmin import _nml_real
                io.write(io.ishort, f" ENVINT: X0>XLIM, X0,XLIM: {_nml_real(x0)} {_nml_real(xlim)}")
                io.write(io.ishort,
                         " ENVINT: get new X0 by dividing ATMD0 by 10")
                atmdx = atmdx / 10.0
                continue                           # go to 1998
            break

        # Fortran lines 381–386.
        hmax = nml.atmmax
        hmin = nml.atmmin
        h = nml.atmbeg
        stoler = intpar_mod.stolr0
        nok = 0
        nbad = 0

        # The integration loop (Fortran lines 388–503). With Numba, each step
        # (bsstep and the derivative after it) runs as one kernel (bsstep.Chain).
        if _loop_ok(lprt and nml.lstatm and not nml.lstch):
            # With Numba, the whole loop runs as one kernel (_atm_loop_k), the pulsation output's points kept by the
            # kernel and written after it.
            x0, rl, katm, ksaha = _atm_loop(y, dydx, yscal, err, x0, h, xlim, stoler, hmax, hmin, eps, b, fpl, ftl, gl,
                                            latmo, lderiv, lprt, rl, teffl, x, z, katm, ksaha, hstot,
                                            lprt and nml.lstatm, (lpulpt and lprt) or acd.lclcd or nml.lstch,
                                            lpulpt and lprt)
        else:
            chain = Chain(0) if accel.USE_NUMBA and kernel_ok() else None
            for nstep in range(1, MAXSTP + 1):
                for i in range(1, nv + 1):
                    yscal[i] = abs(y[i]) + abs(h * dydx[i]) + TINY
                # Don't pass the end, nor exceed the maximum step.
                if (x0 - xlim) * (x0 + h - xlim) < 0.0:
                    h = xlim - x0
                if h > hmax:
                    h = hmax
                # h is the attempted step, hdid the one taken, hnext the next.
                if chain is not None:
                    x0, hdid, hnext, rl, katm, ksaha = chain.step(
                        y, dydx, nv, x0, h, eps, yscal, err, b, fpl, ftl, gl, latmo,
                        lderiv, lprt, rl, teffl, x, z, katm, ksaha)
                    errsum[1] = errsum[1] + err[1]
                else:
                    x0, hdid, hnext, rl, katm, ksaha = bsstep(
                        y, dydx, nv, x0, h, eps, yscal, 0.0, 0.0, qatm, b, fpl, ftl, gl,
                        latmo, lderiv, locond, lprt, rl, teffl, x, z, katm, ksaha, err)
                    errsum[1] = errsum[1] + err[1]
                    # dP/dtau at the start of the next step.
                    katm, ksaha = qatm(x0, y, dydx, b, fpl, ftl, gl, latmo, lderiv,
                                       locond, lprt, rl, teffl, x, z, katm, ksaha)
                if lprt and nml.lstatm:
                    beta = 1.0 - c.ca3 * math.exp(c.cln * (4.0 * apr.at - apr.ap))
                    chrh = 1.0 / q.qqdp
                    cht = -chrh * q.qqdt
                    cv = q.qqcp - math.exp(c.cln * (apr.ap - apr.ad - apr.at)) \
                        * (cht * cht) / chrh
                    gam1 = chrh * q.qqcp / cv
                    if not nml.lstch:
                        io.write(io.istor,
                                 f" {apr.taul:11.7f}{apr.ap:11.7f}{apr.at:11.7f}"
                                 f"{apr.ad:11.7f}{apr.ao:14.7E}"
                                 f"{apr.afxion[1]:6.3f}{apr.afxion[2]:6.3f}"
                                 f"{apr.afxion[3]:6.3f}{ksaha:7d}{katm:7d}"
                                 f"{gam1:12.8f}{q.qqdp:12.8f}{q.qqdt:12.8f}"
                                 f"{beta:12.8f}{q.qqcp:12.5E}{cv:12.5E}")  # 20
                    # Save the structure in atmstruct_mod, for the stitched output
                    # (JvS).
                    atm.atmop[nstep] = apr.ap
                    atm.atmot[nstep] = apr.at
                    atm.atmod[nstep] = apr.ad
                    atm.abetas[nstep] = beta
                    atm.agam1[nstep] = gam1
                    atm.aqdt[nstep] = q.qqdt
                    atm.afxions[1, nstep] = apr.afxion[1]
                    atm.afxions[2, nstep] = apr.afxion[2]
                    atm.afxions[3, nstep] = apr.afxion[3]
                    atm.atmoo[nstep] = apr.ao
                    atm.atmocp[nstep] = q.qqcp
                if hdid == h:
                    nok = nok + 1
                else:
                    nbad = nbad + 1
                # Pulsation output: atmosphere values (also for the acoustic depth,
                # LCLCD, JVS 02/11) (DBG) (Fortran lines 437–482).
                # Suspected bug (see the page): taup, op, dp are set only with
                # pulsation output; otherwise they are left from an earlier call.
                if (lpulpt and lprt) or acd.lclcd or nml.lstch:
                    q.qqed = 0.0
                    qesum = 0.0
                    q.qqet = 0.0
                    q.qfs = 1.0
                    on = q.qo
                    dn = math.exp(c.cln * q.qdl)
                    taun = math.exp(c.cln * apr.taul)
                    # See J.P. Cox, Princ. of Stell. Struc., p. 590.
                    deltr = (taun - taup) / (((dn * on) + (dp * op)) / 2)
                    pelpf = c.cgas * q.qt * q.qd * q.qemu
                    op = on
                    # From the first lines of TPGRAD.
                    delr = q.qo * b * math.exp(c.cln * (q.qpl - hstot
                                                        - 4.0 * q.qtl + c.clsunl
                                                        - c.cgl + c.cdelrl)) \
                        * ftl / fpl
                    del_ = delr if delr - q.qdela <= 1.0e-6 else q.qdela
                    if lpulpt and lprt:
                        if nml.ipver == 1:
                            _pulse_lines(io.iopatm,
                                         [deltr, q.qfs, b, q.qtl, q.qdl, q.qpl,
                                          qesum, q.qo, q.qqdp, q.qqed, q.qqet,
                                          q.qqod, q.qqot, del_, q.qdela, q.qqcp,
                                          q.qrmu, q.qqdt, pelpf], 0)
                        elif nml.ipver in (2, 3):
                            _pulse_lines(io.iopatm,
                                         [deltr, q.qfs, b, q.qtl, q.qdl, q.qpl,
                                          taun, q.qo, q.qqdp, q.qqed, q.qqet,
                                          q.qqod, q.qqot, del_, q.qdela, q.qqcp,
                                          q.qrmu, q.qqdt, pelpf], 5)
                    # Save in atmstruct_mod, for the stitched output (JvS).
                    atm.atmor[nstep] = deltr
                    atm.adels[1, nstep] = delr
                    atm.adels[2, nstep] = del_
                    atm.adels[3, nstep] = q.qdela
                    atm.numatm = nstep
                    taup = taun
                    dp = dn
                # Is the integration complete? (Fortran lines 485–494.)
                if abs(x0 - xlim) <= stoler:
                    if chain is not None:
                        chain.close()
                    io.write(io.ishort,
                             f" ATMOSPHERE INTEGRATION COMPLETE NUMBER OF STEPS "
                             f"ACCEPTED{nok:5d} REJECTED{nbad:5d}\n"
                             f"     MAXIMUM RELATIVE ERROR IN P "
                             f"{errsum[1]:22.13E}")    # format 35
                    break                              # go to 200
                if hnext < hmin:
                    hnext = hmin
                h = hnext
            else:
                if chain is not None:
                    chain.close()
                msg = ("     ATMOSPHERE INTEGRATION FAILED AFTER MAXSTP "
                       "INTEGRATIONS.I QUIT.")         # format 50
                io.write(io.iowr, msg)
                io.write(io.ishort, msg)
                raise SystemExit(1)    # STOP 1, the run-time error code

    # label 200 (tables come here directly). If only the photospheric pressure
    # is wanted, stop here (G Somers 3/17) (Fortran lines 510–514).
    ovrtrn_mod.pphot = apr.ap
    if not nml.lcalcenv:
        return rl, istore, katm, kenv, ksaha           # go to 555

    # The envelope: P is the independent variable, m, T and r the
    # dependent ones; integrate from tau = 2/3 to the model's last point
    # (Fortran lines 515–520).
    if lprt and nml.lstenv:
        if not nml.lstch:
            io.write(io.istor, "\n******** ENVELOPE BEGIN ********")  # 61

    # Pulsation output: end-of-data marker for the atmosphere file (DBG)
    # (Fortran lines 521–531).
    if lpulpt and lprt:
        if nml.ipver == 1:
            _pulse_lines(io.iopatm, list(XYZ[1:20]), 0)
        elif nml.ipver in (2, 3):
            _pulse_lines(io.iopatm, list(XYZ[1:20]), 5)

    # The envelope mass is negligible: the photosphere is the fitting point
    # (Fortran lines 533–546).
    comp = comp_mod
    if comp.senv > -1.0e-12:
        if lsbc:
            ps[ie] = apr.ap
            rs[ie] = rl
            ts[ie] = apr.at
            if lprt:
                if not nml.lstch:
                    io.write(io.istor,
                             f"    {ps[ie]:16.12f}{ts[ie]:16.12f}"
                             f"{rs[ie]:16.12f}        {comp.senv:16.12f}")
    else:
        # Initialize; set the numerical parameters (Fortran lines 548–573).
        latmo = False
        for i in range(1, 4):
            errsum[i] = 0.0
        nok = 0
        nbad = 0
        x0 = apr.ap
        sl = 0.0
        y[1] = sl
        y[2] = apr.at
        y[3] = rl
        nv = 3
        eps = nml.enverr
        hmax = nml.envmax
        hmin = nml.envmin
        h = nml.envbeg
        stoler = abs(intpar_mod.stolr0 * comp.senv)
        rsurf = math.exp(c.cln * rl)
        if istore == ie:
            istore = 0
        llstore = False
        ltest = not lsbc

        # dy/dx at the start of the step (Fortran lines 574–576).
        rl, kenv, ksaha = qenv(x0, y, dydx, b, fpl, ftl, gl, latmo,
                               lderiv, locond, lprt, rl, teffl, x, z, kenv,
                               ksaha)

        # Pulsation output: the first point of the envelope (DBG), and the
        # .store table's header and first line (Fortran lines 577–629).
        pal = pualpha_mod
        if lpulpt and lprt:
            _envelope_pulse_point(rl, b, pal)
        if lprt and nml.lstenv:
            if not nml.lstch:
                io.write(io.istor,
                         " " + "".join(f"{s:>10}" for s in
                                       ("GRAV  ", "P   ", "T   "))
                         + "".join(f"{s:>14}" for s in ("DEPTH    ", "M      "))
                         + "".join(f"{s:>10}" for s in ("D    ", "O   "))
                         + f"{'BETA':>7}{'DELR  ':>9}"
                         + "".join(f"{s:>6}" for s in
                                   ("DELA", "DEL ", "HII ", "HEII", "HEIII"))
                         + f"{'V   ':>9}{'GAM1   ':>12}{'QQDP   ':>12}")  # 240
            srad = math.exp(c.cln * rl)
            de = (rsurf - srad) / rsurf
            sgl = c.cgl + hstot - 2.0 * rl
            eg = math.exp(c.cln * sgl)
            if not nml.lstch:
                io.write(io.istor, _fmt260(eg, de))

        # Store the starting values (one stored envelope point) (07/02)
        # (Fortran lines 630–666). TAUCZENV is summed but never kept
        # (unused?, as in the Fortran).
        lsurcz = False
        tauczenv = 0.0
        _store_envelope_point(1, x, z, b)
        # Gradients kept for the convection zone's edge (unused here) (JVS 10/10).
        chdelj = epr.edel[2]  # noqa: F841  (unused in the Fortran too)
        chdeld = q.qdela  # noqa: F841  (unused in the Fortran too)
        if env.lcenv[1]:
            lsurcz = True
        env.numenv = 1

        # The integration loop (Fortran lines 667–832). With Numba, each step
        # (bsstep and the derivative after it) runs as one kernel (bsstep.Chain).
        if _loop_ok(lprt and nml.lstenv and not nml.lstch):
            # With Numba, the whole loop runs as one kernel (_env_loop_k), the pulsation output's points kept by the
            # kernel and written after it.
            x0, rl, kenv, ksaha, istore, llstore = _env_loop(
                y, dydx, ystart, yscal, err, x0, h, stoler, hmax, hmin, eps, plim, ltest, lsbc, ie, ps, rs, ts, estore,
                istore, b, fpl, ftl, gl, latmo, lderiv, lprt, rl, teffl, x, z, kenv, ksaha, lpulpt and lprt)
        else:
            chain = Chain(1) if accel.USE_NUMBA and kernel_ok() else None
            for nstep in range(1, MAXSTP + 1):
                xstart = x0
                for i in range(1, nv + 1):
                    ystart[i] = y[i]
                    yscal[i] = abs(y[i]) + abs(h * dydx[i]) + TINY
                sest = y[1] + h * dydx[1]
                if comp.senv - y[1] > 0.0 or comp.senv - sest > 0.0:
                    # The integration has overshot the fitting point, or the
                    # next step would: shorten the step, or integrate back.
                    h = (comp.senv - y[1]) / dydx[1]
                if h < 0.0:
                    if h < -hmax:
                        h = -hmax
                else:
                    if h > hmax:
                        h = hmax
                # plim estimates the end pressure from the model's last point:
                # the first time the integrator would pass it, limit the step.
                if ltest:
                    if x0 + h > plim:
                        h = plim - x0
                        ltest = False
                if chain is not None:
                    x0, hdid, hnext, rl, kenv, ksaha = chain.step(
                        y, dydx, nv, x0, h, eps, yscal, err, b, fpl, ftl, gl, latmo,
                        lderiv, lprt, rl, teffl, x, z, kenv, ksaha)
                    for k in range(1, 4):
                        errsum[k] = errsum[k] + err[k]
                else:
                    x0, hdid, hnext, rl, kenv, ksaha = bsstep(
                        y, dydx, nv, x0, h, eps, yscal, 0.0, 0.0, qenv, b, fpl, ftl, gl,
                        latmo, lderiv, locond, lprt, rl, teffl, x, z, kenv, ksaha, err)
                    for k in range(1, 4):
                        errsum[k] = errsum[k] + err[k]
                    # dy/dx at the start of the next step.
                    rl, kenv, ksaha = qenv(x0, y, dydx, b, fpl, ftl, gl, latmo,
                                           lderiv, locond, lprt, rl, teffl, x, z,
                                           kenv, ksaha)
                if lpulpt and lprt:
                    _envelope_pulse_point(rl, b, pal)
                if lprt and nml.lstenv:
                    srad = math.exp(c.cln * rl)
                    de = (rsurf - srad) / rsurf
                    sgl = c.cgl + hstot - 2.0 * rl
                    eg = math.exp(c.cln * sgl)
                    if not nml.lstch:
                        io.write(io.istor, _fmt260(eg, de))
                if hdid == h:
                    nok = nok + 1
                else:
                    nbad = nbad + 1
                # Is the integration complete? Store the point if it has not
                # overshot the fitting point (07/02).
                sdif = comp.senv - y[1]
                if sdif <= stoler:
                    env.numenv = env.numenv + 1
                    n = env.numenv
                    _store_envelope_point(n, x, z, b)
                    if not lsurcz:
                        if env.lcenv[n]:
                            lsurcz = True
                    elif epr.evel > 0.0:
                        dr = 10.0**env.envr[n - 1] - 10.0**env.envr[n]
                        # tauczenv is never kept (unused?).
                        tauczenv = tauczenv + dr / epr.evel
                if abs(sdif) <= stoler:
                    if lsbc:
                        # Interpolate linearly to the fitting mass.
                        wt0 = sdif / (ystart[1] - y[1])
                        ps[ie] = x0 + wt0 * (xstart - x0)
                        rs[ie] = y[3] + wt0 * (ystart[3] - y[3])
                        ts[ie] = y[2] + wt0 * (ystart[2] - y[2])
                        if lprt:
                            io.write(io.ishort,
                                     f"    {ps[ie]:16.12f}{ts[ie]:16.12f}"
                                     f"{rs[ie]:16.12f}        {comp.senv:16.12f}")
                    if chain is not None:
                        chain.close()
                    break                              # go to 300
                elif not llstore:
                    # TENV was COMMON/CTLIM/, set by parmin.f; derived here.
                    tenv = 0.5 * (nml.tenv0 + nml.tenv1)
                    if y[2] >= tenv and lsbc:
                        llstore = True
                        istore = ie
                        estore[1] = x0
                        estore[2] = y[2]
                        estore[3] = y[3]
                        estore[4] = y[1]
                if hnext < hmin:
                    hnext = hmin
                h = hnext
            else:
                if chain is not None:
                    chain.close()
                msg = ("     ENVELOPE INTEGRATION FAILED AFTER MAXSTP TRIES. "
                       "I QUIT")                       # format 911
                io.write(io.iowr, msg)
                io.write(io.ishort, msg)
                raise SystemExit(1)    # STOP 1, the run-time error code

    # label 300: reverse the envelope profile, centre outward (07/02)
    # (Fortran lines 833–920).
    if comp.senv <= -1.0e-12:
        n = env.numenv
        for i in range(1, n + 1):
            i1 = i
            i2 = n - i + 1
            if i1 >= i2:
                break                              # go to 310
            for arr in (env.envd, env.envp, env.envr, env.envs, env.envt,
                        env.envx, env.envz, env.lcenv, env.envo):
                arr[i1], arr[i2] = arr[i2], arr[i1]
            dum1 = env.envl[i1]
            env.envl[i1] = env.envl[i2]
            env.envl[i2] = dum1
            for arr in (env.eqdt, env.evels, env.ebetas, env.egam1,
                        env.eqcp):
                arr[i1], arr[i2] = arr[i2], arr[i1]
            for k in range(1, 4):
                env.edels[k, i1], env.edels[k, i2] = \
                    env.edels[k, i2], env.edels[k, i1]
                env.efxions[k, i1], env.efxions[k, i2] = \
                    env.efxions[k, i2], env.efxions[k, i1]

    # Pulsation output: end-of-data marker for the envelope file (DBG)
    # (Fortran lines 921–929).
    if lpulpt and lprt:
        if nml.ipver == 1:
            _pulse_lines(io.iopenv, list(XYZ[1:20]), 0)
        elif nml.ipver in (2, 3):
            _pulse_lines(io.iopenv, list(XYZ[1:23]), 6)

    # The summary, written only when the envelope was integrated (Fortran lines 931–941; YREC's pull request #77:
    # when the envelope is skipped, nok, nbad, sdif and y are from the atmosphere or an earlier call).
    if comp.senv <= -1.0e-12:
        io.write(io.ishort,
                 f" ENVELOPE INTEGRATION COMPLETE NUMBER OF STEPS ACCEPTED"
                 f"{nok:5d} REJECTED{nbad:5d}\n"
                 f"     SENV-LAST M={sdif:22.13E}  LAST M={y[1]:22.13E}\n"
                 f"     MAX RELATIVE ERRORS:M {errsum[1]:14.5E}  T "
                 f"{errsum[2]:14.5E}  R {errsum[3]:14.5E}")   # format 215

    # If the convection zone's base lies in the envelope, find it, and the
    # overturn time (not with LNEWTCZ, which computes it elsewhere) (JVS 08/13)
    # (G Somers 3/17) (Fortran lines 943–984).
    if nml.lnewtcz:
        return rl, istore, katm, kenv, ksaha           # go to 555
    jenv = 0
    for i in range(1, env.numenv + 1):
        if jenv == 0 and env.lcenv[i]:
            jenv = i
    if jenv > 1:
        # The base of the surface convection zone in radius, by linear
        # interpolation of del_rad - del.
        dd2 = env.edels[1, jenv - 1] - env.edels[2, jenv - 1]
        dd1 = env.edels[1, jenv] - env.edels[2, jenv]
        fx = dd2 / (dd2 - dd1)
        # envczl is no longer used (unused?).
        envczl = (env.envr[jenv - 1] + fx * (env.envr[jenv]  # noqa: F841  (unused in the Fortran too)
                                             - env.envr[jenv - 1])
                  - c.crsunl)
        for i in range(1, env.numenv + 1):
            envs1[i] = math.exp(c.cln * (env.envs[i] + hstot))
            if i == env.numenv:
                envs2[i] = 0.0
            else:
                envs2[i] = (math.exp(c.cln * env.envs[i + 1])
                            - math.exp(c.cln * env.envs[i]))
            edel1[i] = env.edels[1, i]
            edel2[i] = env.edels[2, i]
        # Suspected bug (see the page): envg is never set.
        taucal(envs2, envs1, env.lcenv, env.envr, env.envp, env.envd, envg,
               env.numenv, env.evels, edel1, edel2)
    return rl, istore, katm, kenv, ksaha               # label 555


def _store_envelope_point(n, x, z, b):
    """Copy the point just integrated (envprt_mod, pulse2_mod) into entry n
    of envstruct_mod: the Fortran writes this block out twice."""

    # Fortran lines 634–661 (and 761–787).
    env = envstruct_mod
    e = envprt_mod
    q = pulse2_mod
    env.envd[n] = e.ed
    env.envp[n] = e.ep
    env.envr[n] = e.er
    env.envs[n] = e.es
    env.envt[n] = e.et
    env.envx[n] = x
    env.envz[n] = z
    env.lcenv[n] = e.evel > 0.0
    for k in range(1, 4):
        env.edels[k, n] = e.edel[k]
    env.evels[n] = e.evel
    env.ebetas[n] = e.ebeta
    # Always save these, for the profile output (JVS 08/25).
    chrh = 1.0 / q.qqdp
    cht = -chrh * q.qqdt
    cv = q.qqcp - math.exp(constants_mod.cln * (e.ep - e.ed - e.et)) \
        * (cht * cht) / chrh
    env.egam1[n] = chrh * q.qqcp / cv
    env.eqcp[n] = q.qqcp
    for k in range(1, 4):
        env.efxions[k, n] = e.efxion[k]
    env.envo[n] = e.eo
    env.envl[n] = b
    env.eqdt[n] = q.qqdt


def _envelope_pulse_point(rl, b, pal):
    """DBG pulse: one envelope point to the pulsation file (FORMATs 5001,
    6001, or 6003 with the mixing-length values appended to the first
    three lines); the Fortran writes this block out twice."""

    # Fortran lines 578–601 (and 709–731).
    q = pulse2_mod
    io = iounits_mod
    q.qqed = 0.0
    qesum = 0.0
    q.qqet = 0.0
    pelpf = constants_mod.cgas * q.qt * q.qd * q.qemu
    vals = [rl, q.qfs, b, q.qtl, q.qdl, q.qpl, qesum, q.qo, q.qqdp, q.qqed,
            q.qqet, q.qqod, q.qqot, q.qdel, q.qdela, q.qqcp, q.qrmu, q.qqdt,
            pelpf]
    if nmlpar_mod.ipver == 1:
        _pulse_lines(io.iopenv, vals, 0)
    elif nmlpar_mod.ipver == 2:
        _pulse_lines(io.iopenv, vals, 5)
    elif nmlpar_mod.ipver == 3:
        _pulse_lines(io.iopenv,
                     vals[0:5] + [pal.alfmlt] + vals[5:10] + [pal.phmlt]
                     + vals[10:15] + [pal.cmxmlt] + vals[15:19], 6)


# --- The Numba kernels: envint's two integration loops, compiled from the loop down ----------------------------------
#
# Where no step writes output (_loop_ok), each integration loop runs as one kernel calling bsstep.py's step kernel
# (bsstep, mmid, ratext, and qatm's or qenv's kernel, with the EOS, opacity, and gradient kernels), so that an
# integration costs one call from Python. A derivative call the kernels stop at (qenv.py: the stages) is done by the
# plain code (bsstep.Chain._finish) and the loop resumes: `resume` 1 inside bsstep's step (mmid's call), 2 after the
# step (the derivative at its end). The loop's state is kept in lf and li between the calls.

STATUS_MAXSTP = 8    # a loop kernel's status after MAXSTP steps
LF = 7     # the loop's floats: X0, H, XSTART, SDIF; the atmosphere's TAUP, OP, DP
LI = 8     # the loop's integers: NSTEP, NOK (atmosphere) or NUMENV (envelope), NBAD, LTEST (envelope) or NUMATM
#            (atmosphere), LLSTORE, ISTORE, and the envelope's NOK and NBAD


# The pulsation output's points, as the loop kernels keep them (one row a step, NPV values: the atmosphere's point as
# FORMAT 5001/6001 lists it, TAUN in column 6, or the envelope's as _envelope_pulse_point does), and their count; the
# drivers (_atm_loop, _env_loop) pass them to _pulse_lines after the kernel (_pulse_rows).
NPV = 19
_pv = np.zeros((MAXSTP + 2, NPV))
_pn = np.zeros(1, dtype=np.int64)

# For the tests: False runs the loops step by step (bsstep.Chain.step), as where a step writes output.
LOOP_KERNELS = True


def _loop_ok(writes: bool) -> bool:
    """Whether a loop runs as one kernel: Numba, the chain's paths (qenv.kernel_ok), and no step writing output."""
    return LOOP_KERNELS and accel.USE_NUMBA and kernel_ok() and not writes


def _run_loop(chain: Chain, kernel, y: np.ndarray, dydx: np.ndarray, pre: tuple, post: tuple, b: float, fpl: float,
              ftl: float, gl: float, latmo: bool, lderiv: bool, lsave: bool, teffl: float, x: float, z: float) -> int:
    """Call a loop kernel until it is done or fails, the derivative calls it stops at done by the plain code
    (Chain._finish) and the loop resumed; then write the last call's module scalars back and close the chain.

    Parameters
    ----------
    chain : Chain
        The chain, open.
    kernel : Numba dispatcher
        _atm_loop_k or _env_loop_k.
    y, dydx : np.ndarray, shape: `(4,)`, dtype: ``float``
        The integration's variables and their derivatives (index 0 unused).
    pre, post : tuple
        The kernel's arguments before (cf, ci, ctx) and after them.
    b ... z
        The derivative's arguments, for the plain code.

    Returns
    -------
    int
        STAGE_DONE or STATUS_MAXSTP.

    """
    lsv = bool(lsave or pulse1_mod.lpumod)
    resume = 0
    while True:
        stage, where = kernel(resume, *pre, chain.cf, chain.ci, chain.ctx_for(teffl), *post)
        if stage in (STAGE_DONE, STATUS_MAXSTP):
            break
        if stage == STATUS_UNDERFLOW:
            chain._put(lsv)
            chain.close()
            bsstep_mod._underflow(x, float(chain.bf[0]))
        if where == WHERE_MMID:
            chain._finish(stage, float(chain.sx[0]), mmid_mod.yn, bsstep_mod._yseq, b, fpl, ftl, gl, latmo, lderiv,
                          lsave, teffl, x, z)
            resume = 1
        else:
            chain._finish(stage, float(chain.bf[2]), y, dydx, b, fpl, ftl, gl, latmo, lderiv, lsave, teffl, x, z)
            resume = 2
    chain._put(lsv)
    chain.close()
    return stage


def _pulse_rows(unit: int, envelope: bool) -> None:
    """The pulsation file's points a loop kernel kept (_pv, _pn), to _pulse_lines in their order, as the plain loop
    writes them: the atmosphere's (envelope False) as FORMAT 5001 (IPVER 1, QESUM zero in column 6) or 6001 (IPVER 2
    or 3); the envelope's as _envelope_pulse_point (6003 with pualpha_mod's values for IPVER 3). With the points
    written, QQED and QQET are zero, as the plain loop leaves them."""
    n = int(_pn[0])
    if n == 0:
        return
    ipver = nmlpar_mod.ipver
    rows = _pv[:n].tolist()
    q = pulse2_mod
    q.qqed = 0.0
    q.qqet = 0.0
    if not envelope:
        if ipver == 1:
            for v in rows:
                v[6] = 0.0
                _pulse_lines(unit, v, 0)
        elif ipver in (2, 3):
            for v in rows:
                _pulse_lines(unit, v, 5)
        return
    if ipver == 1:
        for v in rows:
            _pulse_lines(unit, v, 0)
    elif ipver == 2:
        for v in rows:
            _pulse_lines(unit, v, 5)
    elif ipver == 3:
        pal = pualpha_mod
        for v in rows:
            _pulse_lines(unit, v[0:5] + [pal.alfmlt] + v[5:10] + [pal.phmlt] + v[10:15] + [pal.cmxmlt] + v[15:19], 6)


def _post(chain: Chain) -> tuple:
    """The loop kernels' last arguments: bsstep's, mmid's, and ratext's state, and intpar_mod's IMAX and NUSE."""
    return (chain.bf, chain.bi, bsstep_mod._ysav, bsstep_mod._dysav, bsstep_mod._yseq, bsstep_mod._yerr, mmid_mod.ym,
            mmid_mod.yn, chain.sx, ratext_mod.x, ratext_mod.d, ratext_mod.fx, intpar_mod.imax, intpar_mod.nuse)


def _atm_loop(y: np.ndarray, dydx: np.ndarray, yscal: np.ndarray, err: np.ndarray, x0: float, h: float, xlim: float,
              stoler: float, hmax: float, hmin: float, eps: float, b: float, fpl: float, ftl: float, gl: float,
              latmo: bool, lderiv: bool, lsave: bool, rl: float, teffl: float, x: float, z: float, katm: int,
              ksaha: int, hstot: float, save: bool, track: bool, pulse: bool = False) -> tuple[float, float, int, int]:
    """The atmosphere's loop (Fortran lines 388–503) as one kernel, where no step writes output but the pulsation
    file.

    NOK, NBAD, ERRSUM, TAUP, OP, DP, and atmstruct_mod are set as the loop leaves them, and the loop's messages
    written. save: the structure is stored (LPRT and LSTATM); track: the optical depths' steps are (LCLCD or LSTCH,
    or the pulsation output); pulse: each step's point is written to the pulsation file (LPULPT and LPRT; format
    5001 or 6001, as the plain loop writes it).

    Returns
    -------
    x0, rl, katm, ksaha : float, float, int, int

    """
    global nok, nbad, taup, op, dp
    c = constants_mod
    atm = atmstruct_mod
    io = iounits_mod
    chain = Chain(0)
    chain.cf[0] = rl
    chain.ci[0] = katm
    chain.ci[1] = ksaha
    lf = np.zeros(LF)
    li = np.zeros(LI, dtype=np.int64)
    lf[0] = x0
    lf[1] = h
    lf[4] = taup
    lf[5] = op
    lf[6] = dp
    li[0] = 1
    li[3] = atm.numatm
    prm = (float(xlim), float(stoler), float(hmax), float(hmin), float(eps), float(b), float(fpl), float(ftl),
           float(gl), bool(latmo), bool(lderiv), bool(lsave or pulse1_mod.lpumod), float(teffl), float(x), float(z),
           bool(save), bool(track), float(hstot), c.cln, c.ca3, c.clsunl, c.cgl, c.cdelrl, bool(pulse), c.cgas)
    _pn[0] = 0
    ast = (atm.atmop, atm.atmot, atm.atmod, atm.abetas, atm.agam1, atm.aqdt, atm.afxions, atm.atmoo, atm.atmocp,
           atm.atmor, atm.adels, _pv, _pn)
    loop_k = families.chains()._atm_loop_k    # the installed families' chain (hook.py)
    try:
        status = _run_loop(chain, loop_k, y, dydx, (y, dydx, yscal, err, errsum, lf, li, prm, ast), _post(chain), b,
                           fpl, ftl, gl, latmo, lderiv, lsave, teffl, x, z)
    finally:
        if pulse:
            _pulse_rows(iounits_mod.iopatm, False)
    nok, nbad = int(li[1]), int(li[2])
    taup, op, dp = float(lf[4]), float(lf[5]), float(lf[6])
    atm.numatm = int(li[3])
    if track and li[0] >= 1:
        q = pulse2_mod
        q.qqed = 0.0
        q.qqet = 0.0
        q.qfs = 1.0
    if status == STATUS_MAXSTP:
        msg = ("     ATMOSPHERE INTEGRATION FAILED AFTER MAXSTP "
               "INTEGRATIONS.I QUIT.")         # format 50
        io.write(io.iowr, msg)
        io.write(io.ishort, msg)
        raise SystemExit(1)    # STOP 1, the run-time error code
    io.write(io.ishort,
             f" ATMOSPHERE INTEGRATION COMPLETE NUMBER OF STEPS "
             f"ACCEPTED{nok:5d} REJECTED{nbad:5d}\n"
             f"     MAXIMUM RELATIVE ERROR IN P "
             f"{errsum[1]:22.13E}")    # format 35
    return float(lf[0]), float(chain.cf[0]), int(chain.ci[0]), int(chain.ci[1])


def _env_loop(y: np.ndarray, dydx: np.ndarray, ystart: np.ndarray, yscal: np.ndarray, err: np.ndarray, x0: float,
              h: float, stoler: float, hmax: float, hmin: float, eps: float, plim: float, ltest: bool, lsbc: bool,
              ie: int, ps: np.ndarray, rs: np.ndarray, ts: np.ndarray, estore: np.ndarray, istore: int, b: float,
              fpl: float, ftl: float, gl: float, latmo: bool, lderiv: bool, lsave: bool, rl: float, teffl: float,
              x: float, z: float, kenv: int, ksaha: int, pulse: bool = False) -> tuple[float, float, int, int, int,
                                                                                   bool]:
    """The envelope's loop (Fortran lines 667–832) as one kernel, where no step writes output but the pulsation
    file (pulse: LPULPT and LPRT, each step's point written as _envelope_pulse_point writes it).

    NOK, NBAD, SDIF, ERRSUM, and envstruct_mod are set as the loop leaves them, and the loop's messages written.
    TAUCZENV and LSURCZ, which the loop sets and nothing reads, are left out.

    Returns
    -------
    x0, rl, kenv, ksaha, istore, llstore : float, float, int, int, int, bool

    """
    global nok, nbad, sdif
    io = iounits_mod
    env = envstruct_mod
    chain = Chain(1)
    chain.cf[0] = rl
    chain.ci[0] = kenv
    chain.ci[1] = ksaha
    lf = np.zeros(LF)
    li = np.zeros(LI, dtype=np.int64)
    lf[0] = x0
    lf[1] = h
    li[0] = 1
    li[3] = ltest
    li[5] = istore
    li[1] = env.numenv
    tenv = 0.5 * (nmlpar_mod.tenv0 + nmlpar_mod.tenv1)
    prm = (float(comp_mod.senv), float(stoler), float(hmax), float(hmin), float(eps), float(plim), float(tenv),
           bool(lsbc), int(ie), float(b), float(fpl), float(ftl), float(gl), bool(latmo), bool(lderiv),
           bool(lsave or pulse1_mod.lpumod), float(teffl), float(x), float(z), float(constants_mod.cln),
           bool(pulse), float(constants_mod.cgas))
    _pn[0] = 0
    est = (env.envd, env.envp, env.envr, env.envs, env.envt, env.envx, env.envz, env.lcenv, env.edels, env.evels,
           env.ebetas, env.egam1, env.eqcp, env.efxions, env.envo, env.envl, env.eqdt, _pv, _pn)
    loop_k = families.chains()._env_loop_k    # the installed families' chain (hook.py)
    try:
        status = _run_loop(chain, loop_k, y, dydx, (y, dydx, ystart, yscal, err, errsum, lf, li, prm, ps, rs, ts,
                                                         estore, est), _post(chain), b, fpl, ftl, gl, latmo, lderiv,
                           lsave, teffl, x, z)
    finally:
        if pulse:
            _pulse_rows(iounits_mod.iopenv, True)
    env.numenv = int(li[1])
    nok, nbad = int(li[6]), int(li[7])
    sdif = float(lf[3])
    if status == STATUS_MAXSTP:
        msg = ("     ENVELOPE INTEGRATION FAILED AFTER MAXSTP TRIES. "
               "I QUIT")                       # format 911
        io.write(io.iowr, msg)
        io.write(io.ishort, msg)
        raise SystemExit(1)    # STOP 1, the run-time error code
    if lsbc and lsave:
        io.write(io.ishort,
                 f"    {ps[ie]:16.12f}{ts[ie]:16.12f}"
                 f"{rs[ie]:16.12f}        {comp_mod.senv:16.12f}")
    return float(lf[0]), float(chain.cf[0]), int(chain.ci[0]), int(chain.ci[1]), int(li[5]), bool(li[4])


@accel.njit(_nrt=False)
def _atm_loop_k(resume: int, y: np.ndarray, dydx: np.ndarray, yscal: np.ndarray, err: np.ndarray,
                errsum: np.ndarray, lf: np.ndarray, li: np.ndarray, prm: tuple, ast: tuple, cf: np.ndarray,
                ci: np.ndarray, ctx: tuple, bf: np.ndarray, bi: np.ndarray, ysav: np.ndarray, dysav: np.ndarray,
                yseq: np.ndarray, yerr: np.ndarray, ym: np.ndarray, yn: np.ndarray, sx: np.ndarray, rx: np.ndarray,
                rd: np.ndarray, rfx: np.ndarray, imax: int, nuse: int) -> tuple[int, int]:
    """The atmosphere's loop (Fortran lines 388–503, without the output) from step li[0].

    Parameters
    ----------
    resume : int
        0 to start a step; 1 to resume inside bsstep's step, 2 after it (the plain code having done the
        derivative call the step stopped at).
    y, dydx, yscal, err, errsum : np.ndarray, shape: `(4,)`, dtype: ``float``
        envint's arrays (index 0 unused), changed in place.
    lf : np.ndarray, shape: `(LF,)`, dtype: ``float``
        X0, H, (unused), (unused), TAUP, OP, DP: read and set.
    li : np.ndarray, shape: `(LI,)`, dtype: ``int64``
        NSTEP, NOK, NBAD, NUMATM: read and set.
    prm : tuple
        The loop's scalars (_atm_loop).
    ast : tuple
        atmstruct_mod's arrays, set.
    cf ... nuse
        The chain's (bsstep._step_k).

    Returns
    -------
    stage, where : int, int
        (STAGE_DONE, 0) when the integration is complete, (STATUS_MAXSTP, 0) after MAXSTP steps,
        (STATUS_UNDERFLOW, 0) when bsstep's step underflowed, else the derivative call it stopped at
        (bsstep._step_k).

    """
    (xlim, stoler, hmax, hmin, eps, b, fpl, ftl, gl, latmo, lderiv, lsave, teffl, x, z, save, track, hstot, cln, ca3,
     clsunl, cgl, cdelrl, pulse, cgas) = prm
    atmop, atmot, atmod, abetas, agam1, aqdt, afxions, atmoo, atmocp, atmor, adels, pv, pn = ast
    out = ctx[8]
    x0 = lf[0]
    h = lf[1]
    taup = lf[4]
    op = lf[5]
    dp = lf[6]
    nstep = li[0]
    nok = li[1]
    nbad = li[2]
    numatm = li[3]
    stage = STATUS_MAXSTP
    where = 0
    while nstep <= MAXSTP:
        if resume == 0:
            # The scale, and the step kept inside the range and below HMAX (Fortran lines 389–396).
            yscal[1] = abs(y[1]) + abs(h * dydx[1]) + TINY
            if (x0 - xlim) * (x0 + h - xlim) < 0.0:
                h = xlim - x0
            if h > hmax:
                h = hmax
        if resume != 2:
            # bsstep and the derivative at the step's end (Fortran lines 397–403).
            stage, where = _step_k(resume, y, dydx, 1, x0, h, eps, yscal, err, 0, b, fpl, ftl, gl, latmo, lderiv,
                                   lsave, teffl, x, z, cf, ci, ctx, bf, bi, ysav, dysav, yseq, yerr, ym, yn, sx, rx,
                                   rd, rfx, imax, nuse)
            if stage != STAGE_DONE:
                break
        resume = 0
        x0 = bf[2]
        hdid = bf[3]
        hnext = bf[4]
        errsum[1] = errsum[1] + err[1]
        if save:
            # The structure, for the stitched output (Fortran lines 406–431, without the output; qatm.OUT).
            beta = 1.0 - ca3 * math.exp(cln * (4.0 * out[2] - out[1]))
            chrh = 1.0 / out[16]
            cht = -chrh * out[19]
            cv = out[21] - math.exp(cln * (out[1] - out[3] - out[2])) * (cht * cht) / chrh
            gam1 = chrh * out[21] / cv
            atmop[nstep] = out[1]
            atmot[nstep] = out[2]
            atmod[nstep] = out[3]
            abetas[nstep] = beta
            agam1[nstep] = gam1
            aqdt[nstep] = out[19]
            afxions[1, nstep] = out[5]
            afxions[2, nstep] = out[6]
            afxions[3, nstep] = out[7]
            atmoo[nstep] = out[4]
            atmocp[nstep] = out[21]
        # The counts (Fortran lines 432–436).
        if hdid == h:
            nok = nok + 1
        else:
            nbad = nbad + 1
        if track:
            # The optical depth's steps, for the acoustic depth (Fortran lines 437–482, without the output).
            on = out[14]
            dn = math.exp(cln * out[12])
            taun = math.exp(cln * out[0])
            deltr = (taun - taup) / (((dn * on) + (dp * op)) / 2)
            op = on
            delr = out[14] * b * math.exp(cln * (out[10] - hstot - 4.0 * out[8] + clsunl - cgl + cdelrl)) * ftl / fpl
            del_ = delr if delr - out[20] <= 1.0e-6 else out[20]
            if pulse:
                # The pulsation file's point (Fortran lines 451–472; QQED, QESUM, QQET zero, QFS one), kept for
                # _pulse_rows: FORMAT 5001's or 6001's list, TAUN in column 6 (QESUM's place in 5001).
                k = pn[0]
                pv[k, 0] = deltr
                pv[k, 1] = 1.0
                pv[k, 2] = b
                pv[k, 3] = out[8]
                pv[k, 4] = out[12]
                pv[k, 5] = out[10]
                pv[k, 6] = taun
                pv[k, 7] = out[14]
                pv[k, 8] = out[16]
                pv[k, 9] = 0.0
                pv[k, 10] = 0.0
                pv[k, 11] = out[17]
                pv[k, 12] = out[18]
                pv[k, 13] = del_
                pv[k, 14] = out[20]
                pv[k, 15] = out[21]
                pv[k, 16] = out[22]
                pv[k, 17] = out[19]
                pv[k, 18] = cgas * out[9] * out[13] * out[23]
                pn[0] = k + 1
            atmor[nstep] = deltr
            adels[1, nstep] = delr
            adels[2, nstep] = del_
            adels[3, nstep] = out[20]
            numatm = nstep
            taup = taun
            dp = dn
        # The end of the integration (Fortran lines 485–494).
        if abs(x0 - xlim) <= stoler:
            stage = STAGE_DONE
            where = 0
            break
        if hnext < hmin:
            hnext = hmin
        h = hnext
        nstep += 1
        stage = STATUS_MAXSTP
        where = 0
    lf[0] = x0
    lf[1] = h
    lf[4] = taup
    lf[5] = op
    lf[6] = dp
    li[0] = nstep
    li[1] = nok
    li[2] = nbad
    li[3] = numatm
    return stage, where


@accel.njit(_nrt=False)
def _env_loop_k(resume: int, y: np.ndarray, dydx: np.ndarray, ystart: np.ndarray, yscal: np.ndarray,
                err: np.ndarray, errsum: np.ndarray, lf: np.ndarray, li: np.ndarray, prm: tuple, ps: np.ndarray,
                rs: np.ndarray, ts: np.ndarray, estore: np.ndarray, est: tuple, cf: np.ndarray, ci: np.ndarray,
                ctx: tuple, bf: np.ndarray, bi: np.ndarray, ysav: np.ndarray, dysav: np.ndarray, yseq: np.ndarray,
                yerr: np.ndarray, ym: np.ndarray, yn: np.ndarray, sx: np.ndarray, rx: np.ndarray, rd: np.ndarray,
                rfx: np.ndarray, imax: int, nuse: int) -> tuple[int, int]:
    """The envelope's loop (Fortran lines 667–832, without the output) from step li[0], as _atm_loop_k.

    lf holds X0, H, XSTART, SDIF; li NSTEP, NUMENV, (unused), LTEST, LLSTORE, ISTORE, NOK, NBAD. The points are
    stored in envstruct_mod's arrays (est) from qenv's slots (ctx's out, qenv.OUT); ps, rs, ts (the fitting point)
    and estore are set as the Fortran sets them.

    """
    (senv, stoler, hmax, hmin, eps, plim, tenv, lsbc, ie, b, fpl, ftl, gl, latmo, lderiv, lsave, teffl, x, z,
     cln, pulse, cgas) = prm
    (envd, envp, envr, envs, envt, envx, envz, lcenv, edels, evels, ebetas, egam1, eqcp, efxions, envo, envl,
     eqdt, pv, pn) = est
    out = ctx[8]
    x0 = lf[0]
    h = lf[1]
    xstart = lf[2]
    sdif = lf[3]
    nok = li[6]
    nbad = li[7]
    nstep = li[0]
    numenv = li[1]
    ltest = li[3] != 0
    llstore = li[4] != 0
    istore = li[5]
    stage = STATUS_MAXSTP
    where = 0
    while nstep <= MAXSTP:
        if resume == 0:
            # The scales; the step kept short of the fitting mass, below HMAX, and short of PLIM the first time
            # (Fortran lines 668–694).
            xstart = x0
            for i in range(1, 4):
                ystart[i] = y[i]
                yscal[i] = abs(y[i]) + abs(h * dydx[i]) + TINY
            sest = y[1] + h * dydx[1]
            if senv - y[1] > 0.0 or senv - sest > 0.0:
                h = (senv - y[1]) / dydx[1]
            if h < 0.0:
                if h < -hmax:
                    h = -hmax
            else:
                if h > hmax:
                    h = hmax
            if ltest:
                if x0 + h > plim:
                    h = plim - x0
                    ltest = False
        if resume != 2:
            # bsstep and the derivative at the step's end (Fortran lines 695–704).
            stage, where = _step_k(resume, y, dydx, 3, x0, h, eps, yscal, err, 1, b, fpl, ftl, gl, latmo, lderiv,
                                   lsave, teffl, x, z, cf, ci, ctx, bf, bi, ysav, dysav, yseq, yerr, ym, yn, sx, rx,
                                   rd, rfx, imax, nuse)
            if stage != STAGE_DONE:
                break
        resume = 0
        x0 = bf[2]
        hdid = bf[3]
        hnext = bf[4]
        for k in range(1, 4):
            errsum[k] = errsum[k] + err[k]
        if pulse:
            # The pulsation file's point (Fortran lines 709–731; _envelope_pulse_point's list), kept for
            # _pulse_rows; RL as the step's derivative left it (cf[0]).
            k = pn[0]
            pv[k, 0] = cf[0]
            pv[k, 1] = out[25]
            pv[k, 2] = b
            pv[k, 3] = out[17]
            pv[k, 4] = out[21]
            pv[k, 5] = out[19]
            pv[k, 6] = 0.0
            pv[k, 7] = out[23]
            pv[k, 8] = out[13]
            pv[k, 9] = 0.0
            pv[k, 10] = 0.0
            pv[k, 11] = out[26]
            pv[k, 12] = out[27]
            pv[k, 13] = out[28]
            pv[k, 14] = out[29]
            pv[k, 15] = out[15]
            pv[k, 16] = out[30]
            pv[k, 17] = out[14]
            pv[k, 18] = cgas * out[18] * out[22] * out[31]
            pn[0] = k + 1
        if hdid == h:
            nok = nok + 1
        else:
            nbad = nbad + 1
        # Store the point if it has not overshot the fitting point (Fortran lines 754–794; _store_envelope_point).
        sdif = senv - y[1]
        if sdif <= stoler:
            numenv = numenv + 1
            n = numenv
            envd[n] = out[4]
            envp[n] = out[0]
            envr[n] = out[3]
            envs[n] = out[2]
            envt[n] = out[1]
            envx[n] = x
            envz[n] = z
            lcenv[n] = out[5] > 0.0
            for k in range(1, 4):
                edels[k, n] = out[6 + k]
            evels[n] = out[5]
            ebetas[n] = out[6]
            chrh = 1.0 / out[13]
            cht = -chrh * out[14]
            cv = out[15] - math.exp(cln * (out[0] - out[4] - out[1])) * (cht * cht) / chrh
            egam1[n] = chrh * out[15] / cv
            eqcp[n] = out[15]
            for k in range(1, 4):
                efxions[k, n] = out[9 + k]
            envo[n] = out[16]
            envl[n] = b
            eqdt[n] = out[14]
        # The fitting point: interpolate to the fitting mass (Fortran lines 795–812).
        if abs(sdif) <= stoler:
            if lsbc:
                wt0 = sdif / (ystart[1] - y[1])
                ps[ie] = x0 + wt0 * (xstart - x0)
                rs[ie] = y[3] + wt0 * (ystart[3] - y[3])
                ts[ie] = y[2] + wt0 * (ystart[2] - y[2])
            stage = STAGE_DONE
            where = 0
            break
        elif not llstore:
            # The state where T first reaches TENV (Fortran lines 813–825).
            if y[2] >= tenv and lsbc:
                llstore = True
                istore = ie
                estore[1] = x0
                estore[2] = y[2]
                estore[3] = y[3]
                estore[4] = y[1]
        if hnext < hmin:
            hnext = hmin
        h = hnext
        nstep += 1
        stage = STATUS_MAXSTP
        where = 0
    lf[0] = x0
    lf[1] = h
    lf[2] = xstart
    lf[3] = sdif
    li[6] = nok
    li[7] = nbad
    li[0] = nstep
    li[1] = numenv
    li[3] = ltest
    li[4] = llstore
    li[5] = istore
    return stage, where
