"""Python version of wrtout.f (YREC 7be4133 with its pull requests' fixes): the output of each converged
model (summary block, track lines, last model, detailed profiles), with
the summary quantities computed on the way.

Kernel: `_wrtout_inertia_nb`, the moment of inertia's sum without rotation (Fortran
lines 446–448 and 486–488), the same operations as the plain loops (libmvec's exp through `libmvec.exp_nb`); used
when accel.USE_NUMBA (the plain loops, a ctypes call a shell, took most of wrtout's 0.4 s in the solar run).

The summary lines on ISHORT and the track line (FORMAT 1499) are made by forms (`FORMS`, `_form_<format>`) from
their integers and reals, written by `wrtout_write`; on the NPY path (npyio) the values are recorded instead and the
converter calls wrtout_write on them. The other track versions' lines stay text.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import acdpth_mod
from pyrec._translated.io import cent_mod
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.eos import debhu_mod
from pyrec._translated.network import fluxes_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import label_mod
from pyrec.support import libmvec
from pyrec._translated.io import nmlpar_mod
from pyrec.support import npyio
from pyrec._translated.mass_loss import ovrtrn_mod
from pyrec._translated.solver import scrtch_mod
from pyrec._translated.io.calcad import calcad
from pyrec.support.hook import eqstat  # the installed EOS family's plain code
from pyrec._translated.mass_loss.gettau import gettau
from pyrec._translated.io.putstore import putstore
from pyrec._translated.io.wrtlst import wrtlst
from pyrec._translated.io.wrtmil import wrtmil
from pyrec._translated.io.wrtmod import wrtmod

# DATA: the track's cross sections for the Cl and Ga rates (SNU), for the
# fluxes pp, pep, hep, Be7, B8, N13, O15, F17 (Fortran lines 165–171).
GASNUF = np.array([0.0, 1.18e1, 2.15e2, 7.14e4, 7.17e1, 2.40e4, 6.04e1,
                   1.137e2, 1.139e2])
CLSNUF = np.array([0.0, 0.0, 1.6e1, 4.26e4, 2.4, 1.14e4, 1.7, 6.8, 6.9])

# SAVE: locals that a call can use before setting them, so their values
# come from an earlier model (see the page: the unused CORER, bug 1, and the
# acoustic-depth line) (Fortran lines 173–174).
icheck = 0  # DATA ICHECK/0/
fx = 0.0
czsurf_rl = 0.0
rotp = 0.0
rotv = 0.0
hicz = 0.0
sss1 = sss2 = sss3 = 0.0
rrr1 = rrr2 = rrr3 = 0.0
ksaha = 0  # KSAHA: a counter EQSAHA increments; never set or read here.


# --- Fortran edit descriptors -------------------------------------------

def _e(v, w, d, e=2, scale=1):
    """Fortran Ew.d (Ee) under the scale factor 1P (scale=1: d.ddd) or 0P
    (scale=0: 0.ddd). With e = 2 an exponent beyond 99 drops the 'E', as
    Fortran does; a field too narrow is filled with '*'."""
    if not math.isfinite(v):
        return iounits_mod.not_finite(v, w)

    digits = d + 1 if scale == 1 else d
    m, x = f"{v:.{digits - 1}E}".split('E')
    x = int(x)
    if scale == 0:
        sign = '-' if m.startswith('-') else ''
        m = sign + '0.' + m.lstrip('-').replace('.', '')
        x = 0 if v == 0 else x + 1
    if e == 2 and abs(x) > 99:
        text = f"{m}{x:+04d}"
    else:
        text = f"{m}E{x:+0{e + 1}d}"
    return text.rjust(w) if len(text) <= w else '*' * w


def _es(values, w, d, e=2, scale=1):
    """A repeated E descriptor."""

    return ''.join(_e(v, w, d, e, scale) for v in values)


def _f(v, w, d):
    """Fortran Fw.d (Fw.0 keeps its decimal point)."""

    text = f"{v:.{d}f}" + ('.' if d == 0 else '')
    return text.rjust(w) if len(text) <= w else '*' * w


def _l(flag):
    return 'T' if flag else 'F'


# --- The track lines ----------------------------------------------------

def _model_block(model, m, dage, bl, rl, gl, teffl, corem, czsurf_m,
                 w, d, e):
    """The common start of FORMATs 1499, 1500, 1800: 1X,2I8, then seven E
    fields (DAGE ... CZsurf_M)."""

    return (f" {model:8d}{m:8d}"
            + _es([dage, bl, rl, gl, teffl, corem, czsurf_m], w, d, e))


def _hcomp_columns(hcomp, m):
    """HCOMP(4..11,1), HCOMP(4..15,M), HCOMP(1..3,M), Z/X at the surface."""

    return ([hcomp[i, 1] for i in range(4, 12)]
            + [hcomp[i, m] for i in range(4, 16)]
            + [hcomp[i, m] for i in range(1, 4)]
            + [hcomp[3, m] / hcomp[1, m]])


# --- The summary and track lines as forms: the text path writes them, the NPY path records their values ----------

def _form_model(ints: list, reals: list) -> str:
    """FORMATs 30 and 40, the model line (ints: MODEL, LKUTHE; reals: SMASS, XNEW, ZNEW, DAGE, DDAGE)."""
    model, lkuthe = ints
    smass, xnew, znew, dage, ddage = reals
    if not lkuthe:
        step = _f(ddage, 12, 0)  # 30
    else:
        step = _e(ddage, 12, 4)  # 40
    return (f" MODEL NO.{model:5d}  MASS{_f(smass, 13, 7)}  (X,Z)=("
            f"{_f(xnew, 11, 9)},{_f(znew, 11, 9)})  "
            f"AGE(GYRS){_f(dage, 14, 8)} STEP(YRS)={step}")


def _form_50(ints: list, reals: list) -> str:
    """FORMAT 50 (ints: M; reals: XENV0, ZENV0, the core's mass, CZsurf_M, CZsurf_R)."""
    (m,) = ints
    xenv0, zenv0, corem, czsurf_m, czsurf_r = reals
    return (f" SHELLS={m:5d}  (X0,Z0)=({_f(xenv0, 9, 7)},"
            f"{_f(zenv0, 9, 7)})  CONV. ZONE MASSES(MSUN): CORE"
            f"{_f(corem, 10, 7)} ENV.{_f(czsurf_m, 10, 7)}"
            f" RAD. FRAC.{_f(czsurf_r, 10, 7)}")


def _form_60(ints: list, reals: list) -> str:
    """FORMAT 60 (reals: log Teff, M_bol, log L, log R, log g)."""
    teffl, bolm, bl, rl, gl = reals
    return (f" LOG(TEFF)={_f(teffl, 11, 8)}  M(BOL)={_f(bolm, 11, 7)}"
            f"  LOG(L/LSUN)={_f(bl, 12, 8)}  LOG(R/RSUN)={_f(rl, 12, 8)}"
            f"  LOG(G) ={_f(gl, 12, 8)}")


def _form_70(ints: list, reals: list) -> str:
    """FORMAT 70, the center (reals: log P, log T, log rho, beta, eta, X, Z, O16)."""
    pl, tl, dl, beta, eta, x, z, o16 = reals
    return (f" CENTER: LOG P={_f(pl, 10, 7)} LOG T={_f(tl, 10, 8)} LOG D="
            f"{_f(dl, 10, 6)} BETA={_f(beta, 9, 7)} ETA={_f(eta, 10, 5)}"
            f"  X={_f(x, 9, 7)} Z={_f(z, 9, 7)} O16={_f(o16, 9, 7)}")


def _form_80(ints: list, reals: list) -> str:
    """FORMAT 80, the energies (reals: TLUMX(1..8))."""
    t = [0.0] + list(reals)
    return (f" ENERGY: PPI{_e(t[1], 13, 6)}  PPII{_e(t[2], 13, 6)}"
            f"  PPIII{_e(t[3], 13, 6)}  CNO{_e(t[4], 13, 6)}\n"
            f"{'':9s}TRIPLE ALPHA{_e(t[5], 13, 6)}"
            f"  HE-C{_e(t[8], 13, 6)}  NEUTRINOS{_e(t[6], 13, 6)}"
            f"  GRAV{_e(t[7], 13, 6)}")


def _form_120(ints: list, reals: list) -> str:
    """FORMAT 120, the hydrogen shell (reals: its middle, its mass, the He core's mass, max log T, its mass)."""
    ss1, ss2, ss3, tlmax, ss4 = reals
    return (f" H-SHELL MID-PT={_f(ss1, 10, 7)} MASS TOTAL="
            f"{_f(ss2, 10, 7)}  HE-CORE MASS={_f(ss3, 10, 7)} MAX-T="
            f"{_f(tlmax, 10, 7)} (MASS={_f(ss4, 9, 7)})")


def _form_160(ints: list, reals: list) -> str:
    """FORMAT 160, the neutrino fluxes (reals: FLUXTOT(1..8))."""
    return " NEUTRINOS 1E10/CM^2/S PP,PEP,HEP,BE7,B8,N13,O15,F17:" + _es(reals, 9, 2)  # YREC's pull request #77


def _form_2160(ints: list, reals: list) -> str:
    """FORMAT 2160, the detectors' rates (reals: 7Li, 37Cl, 71Ga, 81Br, 98Mo, 115In)."""
    fl7li, fl37cl, fl71ga, fl81br, fl98mo, fl115in = reals
    return (f" NEUTRINO CAPTURE RATES (SNU): 7Li={_e(fl7li, 9, 2)}"  # YREC's pull request #77
            f" 37Cl={_e(fl37cl, 9, 2)} 71Ga={_e(fl71ga, 9, 2)}"
            f" 81Br={_e(fl81br, 9, 2)} 98Mo={_e(fl98mo, 9, 2)}"
            f" 115In={_e(fl115in, 9, 2)}")


def _form_fit(ints: list, reals: list) -> str:
    """The fitting point's line (reals: its mass in Msun, log P, log T, log r)."""
    fitmas, hpm, htm, hrm = reals
    return (f" FIT-POINT    M/MSUN={_f(fitmas, 16, 12)}     (P,T,R) ="
            f"{_f(hpm, 12, 7)}{_f(htm, 12, 7)}{_f(hrm, 12, 7)}")


def _form_1499(ints: list, reals: list) -> str:
    """FORMAT 1499, the track line (ints: MODEL, M; reals: the 7 values of _model_block, 5 of the convection zone's
    base, 16 of the center and the luminosities, 12 of the neutrinos, and the rest, as wrtout gathers them)."""
    model, m = ints
    return (_model_block(model, m, *reals[0:7], 17, 8, 3)
            + _es(reals[7:12], 12, 4)
            + _es(reals[12:28], 17, 8, 3)
            + _es(reals[28:40], 10, 3)
            + _es(reals[40:], 17, 8, 3))


FORMS = {"model": _form_model, "50": _form_50, "60": _form_60, "70": _form_70, "80": _form_80, "120": _form_120,
         "160": _form_160, "2160": _form_2160, "fit": _form_fit, "1499": _form_1499}


def _write(unit: int, form: str, ints: list, reals) -> None:
    """Write the line FORMS[form] makes of the values to unit; on the NPY path, record them instead (npyio), for
    the converter's wrtout_write."""
    ints = np.array(ints, dtype=np.int64)
    reals = np.array(reals, dtype=np.float64)
    if npyio.recorder is not None:
        npyio.record_call("wrtout_write", {"unit": unit, "form": form, "ints": ints, "reals": reals})
    else:
        wrtout_write(unit, form, ints, reals)


def wrtout_write(unit: int, form: str, ints: np.ndarray, reals: np.ndarray) -> None:
    """Write one summary or track line (the text path, and the converter on the NPY path's records).

    Parameters
    ----------
    unit : int
        The unit (ISHORT or ITRACK).
    form : str
        The line's FORMAT, a key of FORMS.
    ints : np.ndarray, shape: `(k,)`, dtype: ``int64``
        Its integers.
    reals : np.ndarray, shape: `(n,)`, dtype: ``float64``
        Its reals.

    """
    iounits_mod.write(unit, FORMS[form](ints.tolist(), reals.tolist()))


def wrtout(hcomp: np.ndarray, hd: np.ndarray, hl: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray,
           hs1: np.ndarray, ht: np.ndarray, lc: np.ndarray, m: int, model: int, dage: float, ddage: float, smass: float,
           teffl: float, bl: float, gl: float, lshell: bool, jxbeg: int, jxmid: int, jxend: int, jcore: int, jenv: int,
           tlumx: np.ndarray, trit: np.ndarray, tril: np.ndarray, ps: np.ndarray, ts: np.ndarray, rs: np.ndarray,
           cfenv: np.ndarray, ftri: float, hstot: float, omega: np.ndarray, lpunch: bool, fp: np.ndarray,
           ft: np.ndarray, eta2: np.ndarray, r0: np.ndarray, hjm: np.ndarray, hi: np.ndarray, sjtot: float,
           skerot: float, hs2: np.ndarray, cmixl: float, xmsol: float, compmix: str) -> tuple[float, bool]:
    """Write the output of a converged model: the summary block to ISHORT,
    the track line(s) to ITRACK (by ITRVER), the last model to ILAST, and at
    intervals the detailed profiles (PUTSTORE, or WRTMIL and WRTMOD) and the
    acoustic depths (CALCAD). On the way it rescales the luminosity terms,
    finds the central conditions and the base of the surface convection
    zone (stored in CENT_MOD), and the neutrino capture rates.

    Translates: wrtout.f#WRTOUT (7be4133 with its pull requests' fixes)

    Arguments: the model (hcomp, hd, hl, hp, hr, hs, hs1, ht, lc, m, the
    rotation arrays omega, fp, ft, eta2, r0, hjm, hi, hs2), its run data
    (model, dage, ddage, smass, teffl, bl, hstot, sjtot, skerot), the shell
    and zone indices (lshell, jxbeg, jxmid, jxend, jcore, jenv), the
    luminosity terms tlumx (rescaled in place), the envelope data passed to
    WRTLST/PUTSTORE (trit, tril, ps, ts, rs, cfenv, ftri), and cmixl, xmsol,
    compmix, passed on. Returns (gl, lpunch): log g, set here, and lpunch,
    cleared when the model is stored.

    """

    global icheck, fx, czsurf_rl, rotp, rotv, hicz
    global sss1, sss2, sss3, rrr1, rrr2, rrr3
    n = nmlpar_mod
    c = constants_mod
    sc = scrtch_mod
    fl = fluxes_mod
    ac = acdpth_mod
    ce = cent_mod
    ishort = iounits_mod.ishort
    itrack = iounits_mod.itrack
    w = iounits_mod.write

    # LTSCAL is set and never used (Fortran line 176).
    ltscal = False  # noqa: F841  (unused in the Fortran too)

    # Rescale the luminosity terms to the surface luminosity (Fortran lines
    # 177–185). Question (see the page): the unscaled sum.
    if not n.lkuthe:
        thl = 0.0
        for i in range(1, 9):
            thl = thl + tlumx[i]
        temp = hl[m] / thl
        for i in range(1, 9):  # label 10
            tlumx[i] = tlumx[i] * temp

    # The summary block on ISHORT: the model line (Fortran lines 186–203).
    w(ishort, "\n " + '*' * 127)  # 21
    _write(ishort, "model", [model, n.lkuthe], [smass, comp_mod.xnew, comp_mod.znew, dage, ddage])  # 30, 40

    # The convective core's mass (Fortran lines 204–210).
    if jcore > 1:
        corem = hs1[jcore] / c.cmsun
    else:
        corem = 0.0

    # Its radius (JVS 10/11), never used: FX2 is 1 (or 0/0), and FX is
    # left from the previous model (Fortran lines 212–221).
    if jcore > 1:
        fx2 = ((sc.sdel[3, jcore + 1] - sc.sdel[1, jcore])  # noqa: F841  (unused in the Fortran too)
               / (sc.sdel[3, jcore + 1] - sc.sdel[1, jcore]))
        corerl = hr[jcore] + fx * (hr[jcore + 1] - hr[jcore]) - c.crsunl
        corer = math.exp(c.cln * corerl)  # noqa: F841  (unused in the Fortran too)
    else:
        corer = 0.0  # noqa: F841  (unused in the Fortran too)

    # Bolometric magnitude, radius and gravity (Fortran lines 223–225).
    # Question (see the page): CMBOL = 4.79.
    bolm = c.cmbol - 2.5 * bl
    rl = 0.5 * (bl + c.clsunl - c.c4pil - c.csigl - 4.0 * teffl)
    gl = c.cgl + comp_mod.stotal - rl - rl

    # Central conditions, extrapolated from shell 1, then EQSTAT (Fortran
    # lines 226–258).
    temp = 0.5 * math.exp(c.cln * (c.cc13 * (c.c4pi3l + hd[1] - hs[1])
                                   + hd[1] + c.cgl + hs[1]))
    p = math.exp(c.cln * hp[1])
    pl = math.log10(p + temp)
    tl = ht[1] + math.log10(1.0 + temp * sc.sdel[2, 1] / p)
    dl = hd[1]
    x = hcomp[1, 1]
    z = hcomp[3, 1]
    latmo = True
    lderiv = False
    if n.ldh:
        dh = debhu_mod
        dh.xxdh = hcomp[1, 1]
        dh.yydh = hcomp[2, 1] + hcomp[4, 1]
        dh.zzdh = hcomp[3, 1]
        dh.zdh[1] = hcomp[5, 1] + hcomp[6, 1]
        dh.zdh[2] = hcomp[7, 1] + hcomp[8, 1]
        dh.zdh[3] = hcomp[9, 1] + hcomp[10, 1] + hcomp[11, 1]
    fxion = np.zeros(4)
    (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp, qcp,
     dela, qdtt, qdtp, qat, qap, qcpt, qcpp, _) = eqstat(
        tl, 0.0, pl, p, dl, 0.0, x, z, 0.0, 0.0, 0.0, fxion, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        lderiv, latmo, ksaha)
    ce.pcenter = pl
    ce.tcenter = tl
    ce.dcenter = dl

    # The base of the surface convection zone, where DEL_rad - DEL_ad
    # changes sign between JENV-1 and JENV (Fortran lines 259–302).
    if jenv < m:
        if jenv > 1:
            dd2 = sc.sdel[1, jenv - 1] - sc.sdel[3, jenv - 1]
            dd1 = sc.sdel[1, jenv] - sc.sdel[3, jenv]
            fx = dd2 / (dd2 - dd1)
            hsb = hs1[jenv - 1] + fx * (hs1[jenv] - hs1[jenv - 1])
            ce.czsurf_m = (math.exp(c.cln * hstot) - hsb) / c.cmsun
            czsurf_rl = hr[jenv - 1] + fx * (hr[jenv] - hr[jenv - 1]) - c.crsunl
            ce.czsurf_r = math.exp(c.cln * czsurf_rl)
            czsurf_o = sc.so[jenv - 1] + fx * (sc.so[jenv] - sc.so[jenv - 1])
            czsurf_tl = ht[jenv - 1] + fx * (ht[jenv] - ht[jenv - 1])
            czsurf_dl = hd[jenv - 1] + fx * (hd[jenv] - hd[jenv - 1])
            czsurf_pl = hp[jenv - 1] + fx * (hp[jenv] - hp[jenv - 1])
            czsurf_t = math.exp(c.cln * czsurf_tl)
            czsurf_d = math.exp(c.cln * czsurf_dl)
            czsurf_p = math.exp(c.cln * czsurf_pl)
        else:
            # Fully convective.
            ce.czsurf_m = smass
            ce.czsurf_r = 0.0
            czsurf_t = 10.0 ** ce.tcenter
            czsurf_d = 10.0 ** ce.dcenter
            czsurf_p = 10.0 ** ce.pcenter
            czsurf_o = sc.so[1]
    else:
        # No surface convection zone.
        ce.czsurf_m = 0.0
        ce.czsurf_r = 0.0
        czsurf_t = 0.0
        czsurf_d = 0.0
        czsurf_p = 0.0
        czsurf_o = 0.0

    # The summary lines 50, 60, 70, 80 (Fortran lines 303–351).
    _write(ishort, "50", [m], [label_mod.xenv0, label_mod.zenv0, corem, ce.czsurf_m, ce.czsurf_r])
    rl = rl - c.crsunl
    _write(ishort, "60", [], [teffl, bolm, bl, rl, gl])
    _write(ishort, "70", [], [pl, tl, dl, beta, eta, x, z, hcomp[9, 1]])
    # FORMAT 80: PPI, PPII, PPIII, CNO; triple alpha, He-C, neutrinos, grav.
    _write(ishort, "80", [], tlumx[1:9])

    # The hydrogen shell and the temperature maximum (Fortran lines
    # 352–399).
    ss3 = 0.0
    ss4 = 0.0
    if lshell:
        ss1 = hs1[jxmid] / c.cmsun
        ss2 = (hs1[jxend] - hs1[jxbeg - 1]) / c.cmsun
        ss3 = hs1[jxbeg - 1] / c.cmsun
        tlmax = tl
        line120 = None
        if not n.lkuthe:
            # The first temperature maximum from the center.
            for i in range(2, m + 1):  # label 100
                if ht[i] < ht[i - 1]:
                    break
            else:
                i = m + 1
            itmax = i - 1  # label 110
            if itmax > 1:
                ss4 = hs1[itmax] / c.cmsun
                tlmax = ht[itmax]
            else:
                ss4 = 0.0
                tlmax = ht[1]
            line120 = True
        else:
            # Helium flash: the first maximum above log T = 7.98.
            # Question (see the page): the threshold 7.98.
            for i in range(2, m + 1):  # label 130
                if ht[i] < ht[i - 1] and ht[i - 1] > 7.98:
                    break
            else:
                i = m + 1
            itmax = i - 1  # label 140
            if itmax > 1:
                ss4 = hs1[itmax] / c.cmsun
                tlmax = ht[itmax]
                rlmax = hr[itmax]
                lcmax = lc[itmax]
                line120 = True
        if line120:
            _write(ishort, "120", [], [ss1, ss2, ss3, tlmax, ss4])
            if n.lkuthe:
                w(ishort, f" CONVECTION = {_l(lcmax)}     LOG(R) MAX-T ="
                          f"{_f(rlmax, 8, 5)}")  # 150

    # Neutrino fluxes and detector capture rates (Fortran lines 400–431).
    # Suspected bug (see the page): the labels give them in erg.
    fluxtot = fl.fluxtot
    _write(ishort, "160", [], fluxtot[1:9])
    # Question (see the page): these cross sections differ from CLSNUF and
    # GASNUF.
    f = fluxtot
    fl7li = (0.0 * f[1] + 665.0 * f[2] + 8.4e4 * f[3] + 9.6 * f[4]
             + 3.9e4 * f[5] + 42.4 * f[6] + 246.0 * f[7] + 249.0 * f[8])
    fl37cl = (0.0 * f[1] + 16.0 * f[2] + 4.26e4 * f[3] + 2.4 * f[4]
              + 1.09e4 * f[5] + 1.7 * f[6] + 6.8 * f[7] + 6.9 * f[8])
    fl71ga = (11.8 * f[1] + 215.0 * f[2] + 7.3e4 * f[3] + 73.2 * f[4]
              + 2.43e4 * f[5] + 61.8 * f[6] + 116.0 * f[7] + 117.0 * f[8])
    fl81br = (0.0 * f[1] + 75.0 * f[2] + 9.0e4 * f[3] + 18.3 * f[4]
              + 2.7e4 * f[5] + 14.5 * f[6] + 36.7 * f[7] + 37.0 * f[8])
    fl98mo = (0.0 * f[1] + 0.0 * f[2] + 10.0e4 * f[3] + 0.0 * f[4]
              + 3.0e4 * f[5] + 0.0 * f[6] + 0.0 * f[7] + 0.0 * f[8])
    fl115in = (78.0 * f[1] + 576.0 * f[2] + 6.1e4 * f[3] + 248.0 * f[4]
               + 2.5e4 * f[5] + 224.0 * f[6] + 355.0 * f[7] + 356.0 * f[8])
    _write(ishort, "2160", [], [fl7li, fl37cl, fl71ga, fl81br, fl98mo, fl115in])

    # The fitting point, and the closing line (Fortran lines 432–435).
    fitmas = hs1[m] / c.cmsun
    _write(ishort, "fit", [], [fitmas, hp[m], ht[m], hr[m]])
    w(ishort, " " + '*' * 127)  # 20

    if n.ltrack:
        # The total moment of inertia (Fortran lines 436–453). The loop
        # 446–448 is vectorized: EXP is libmvec's vector exp but on an odd
        # last iteration (Fortran line 447). The sum stays in the loop's
        # order: the Makefile builds with -O3 and no -ffast-math, so gfortran
        # may not reassociate it and adds the lanes one by one, in order (an
        # in-order reduction); the replays check this assumption.
        hitot = 0.0
        if not n.lrot and accel.USE_NUMBA:
            hitot = _wrtout_inertia_nb(hitot, hs2, hr, 1, m, c.cc23, c.cln)
        elif not n.lrot:
            for i in range(1, m + 1):
                vexp = libmvec.exp if libmvec.vector_loop(1, m, i) else math.exp
                hitot = hitot + c.cc23 * hs2[i] * vexp(2.0 * c.cln * hr[i])
        else:
            for i in range(1, m + 1):
                hitot = hitot + hi[i]

        if n.itrver == 0:
            # The Cl and Ga rates in SNU; without LSNU the fluxes are zeroed
            # (Fortran lines 455–468).
            fl.clsnu = 0.0
            fl.gasnu = 0.0
            if n.lsnu:
                for i in range(1, 9):
                    fl.clsnu = fl.clsnu + CLSNUF[i] * fluxtot[i]
                    fl.gasnu = fl.gasnu + GASNUF[i] * fluxtot[i]
            else:
                for i in range(1, 11):
                    fluxtot[i] = 0.0

            # Rotation period (days), velocity (km/s), the zone's inertia
            # (Fortran lines 469–491).
            hicz = 0.0
            if n.lrot:
                # Question (see the page): the old cap of 9999 days.
                rotp = min(9999.0, 0.5 * c.c4pi / omega[m] / 8.64e4)
                rotv = omega[m] * math.exp(c.cln * (rl + c.crsunl)) * 1.0e-5
                if jenv < m:
                    for k in range(jenv, m + 1):
                        hicz = hicz + hi[k]
            else:
                rotp = 0.0
                rotv = 0.0
                if jenv < m and accel.USE_NUMBA:
                    hicz = _wrtout_inertia_nb(hicz, hs2, hr, jenv, m, c.cc23, c.cln)
                elif jenv < m:
                    # Vectorized as the loop 446–448 above, from JENV
                    # (Fortran lines 486–488); the sum stays in order.
                    for k in range(jenv, m + 1):
                        vexp = libmvec.exp if libmvec.vector_loop(jenv, m, k) else math.exp
                        hicz = hicz + c.cc23 * hs2[k] * vexp(2.0 * c.cln * hr[k])

            # The hydrogen shell's location (Fortran lines 492–507).
            _shell_location(lshell, jxbeg, jxmid, jxend, hs1, hr, rl)

            # tau_cz and P_phot; GETTAU also sets CZsurf_R (Fortran lines
            # 554–560).
            ce.czsurf_r = gettau(hcomp, hr, hp, hd, hs1, ht, fp, ft, teffl,
                                 hstot, bl, m, lc, ce.czsurf_r, cmixl)
            ovrtrn_mod.taucz0 = ovrtrn_mod.taucz
            ovrtrn_mod.pphot0 = ovrtrn_mod.pphot

            # FORMAT 1499 (E17.8E3, for three-digit exponents) (MCR 12/25)
            # (Fortran lines 562–573).
            _write(itrack, "1499", [model, m],
                   [dage, bl, rl, gl, teffl, corem, ce.czsurf_m]
                   + [ce.czsurf_r, czsurf_t, czsurf_d, czsurf_p, czsurf_o]
                   + [tl, dl, pl, beta, eta, hcomp[1, 1], hcomp[2, 1], hcomp[3, 1]] + list(tlumx[1:6])
                   + [tlumx[8], tlumx[7], tlumx[6]]
                   + [fl.clsnu, fl.gasnu] + list(fluxtot[1:11])
                   + _hcomp_columns(hcomp, m)
                   + [sjtot, skerot, hitot, hicz, omega[m], omega[1], rotp, rotv, ovrtrn_mod.taucz,
                      sss1, sss2, sss3, rrr1, rrr2, rrr3, ovrtrn_mod.pphot, smass])
        elif n.itrver == 1 or n.itrver == 2:
            # The model, the center and the luminosities (Fortran lines
            # 574–583).
            w(itrack, _model_block(model, m, dage, bl, rl, gl, teffl, corem,
                                   ce.czsurf_m, 16, 8, 2)
                      + _f(ce.czsurf_r, 8, 4)
                      + _es([czsurf_t, czsurf_d, czsurf_p, czsurf_o],
                            12, 4))  # 1500
            w(itrack, " " + _es([tl, dl, pl, beta, eta, hcomp[1, 1],
                                 hcomp[2, 1], hcomp[3, 1], hitot], 16, 8))
            w(itrack, " " + _es(list(tlumx[1:6])
                                + [tlumx[8], tlumx[7], tlumx[6]], 16, 8))

            # The Cl and Ga rates in SNU, the fluxes, the central and surface
            # abundances (Fortran lines 585–598).
            fl.clsnu = 0.0
            fl.gasnu = 0.0
            for i in range(1, 9):
                fl.clsnu = fl.clsnu + CLSNUF[i] * fluxtot[i]
                fl.gasnu = fl.gasnu + GASNUF[i] * fluxtot[i]
            w(itrack, f" {_f(fl.clsnu, 8, 3)}{_f(fl.gasnu, 8, 3)}"
                      + _es(fluxtot[1:11], 10, 3))  # 1515
            w(itrack, " " + _es([hcomp[i, 1] for i in range(4, 12)], 16, 8))
            surf = _hcomp_columns(hcomp, m)[8:]
            w(itrack, " " + _es(surf[:8], 16, 8) + "\n "
                      + _es(surf[8:], 16, 8))  # 1520

            # Rotation (Fortran lines 599–613). Suspected bug (see the
            # page): without rotation ROTP, ROTV and HICZ keep earlier
            # values, and version 2 writes them.
            if n.lrot:
                rotp = 0.5 * c.c4pi / omega[m] / 8.64e4
                rotv = omega[m] * math.exp(c.cln * (rl + c.crsunl)) * 1.0e-5
                hicz = 0.0
                if lc[m]:
                    for k in range(jenv, m + 1):
                        hicz = hicz + hi[k]
                else:
                    hicz = 0.0

            # The hydrogen shell's location (Fortran lines 614–631).
            _shell_location(lshell, jxbeg, jxmid, jxend, hs1, hr, rl)
            w(itrack, " " + _es([sss1, sss2, sss3, rrr1, rrr2, rrr3],
                                16, 8))  # 1530

        if n.itrver == 2:
            # FORMAT 1540, (1X,1P6E13.5,0P,2F11.5,1E13.5): the last field
            # is under 0P, so it prints as 0.ddddd (Fortran lines 633–640).
            w(itrack, " " + _es([sjtot, skerot, hitot, hicz, omega[m],
                                 omega[1]], 13, 5)
                      + _f(rotp, 11, 5) + _f(rotv, 11, 5)
                      + _e(ovrtrn_mod.taucz, 13, 5, scale=0))

        if n.itrver == 3:
            # FORMAT 1501 (Fortran lines 641–648).
            w(itrack, f" {model:8d}{m:8d}"
                      + _es([dage, bl, rl, gl, teffl], 13, 5)
                      + _es([corem, ce.czsurf_m], 11, 3)
                      + _f(ce.czsurf_r, 8, 4)
                      + _e(comp_mod.xnew, 13, 5))  # 1501

    # The last model, every time (Fortran lines 664–674).
    iwrite = iounits_mod.ilast
    wrtlst(iwrite, hcomp, hd, hl, hp, hr, hs, ht, lc, trit, tril, ps,
           ts, rs, cfenv, ftri, tlumx, jcore, jenv, model, m, smass, teffl,
           bl, hstot, dage, ddage, omega, cmixl, compmix)

    # The detailed output every NPRTMOD models (PUTSTORE also writes the
    # stitched profile); otherwise the pulsation files (Fortran lines
    # 675–696).
    stored = n.lstore and model % n.nprtmod == 0
    if stored:
        putstore(hcomp, hd, hl, hp, hr, hs, ht, lc, trit, tril, ps,
                 ts, rs, cfenv, ftri, tlumx, jcore, jenv, model, m, smass,
                 teffl, bl, hstot, dage, ddage, omega, hs1, eta2, r0, fp, ft,
                 hjm, hi, cmixl, xmsol, compmix)
        lpunch = False
    if not stored and n.lpulse:
        if n.lmilne:
            wrtmil(hcomp, hd, hl, hp, hr, hs1, m, model)
        wrtmod(m, jenv, hcomp, hs1, hd, hl, hp, hr, ht, model, bl, teffl,
               fp, ft, hs, dage, cmixl, xmsol)

    # Acoustic depths, and a second track line (JVS); LACOUT is never set
    # (Fortran lines 698–733).
    if ac.lacout:
        if jenv > 1 and ac.ladon:
            # Question (see the page): CZsurf_RL may be from an earlier
            # model.
            calcad(hr, czsurf_rl, m, hd, hp, ht, bl, fp, ft, hstot, teffl,
                   hcomp, dage, jenv, cmixl)
        elif jenv == 1:
            ac.tauczn = 0.0
        if lc[m]:
            icheck = 1
        elif not lc[m]:
            icheck = 0
        if ac.ljlast:
            iwrite = iounits_mod.ijlast
            wrtlst(iwrite, hcomp, hd, hl, hp, hr, hs, ht, lc, trit, tril, ps,
                   ts, rs, cfenv, ftri, tlumx, jcore, jenv, model, m, smass,
                   teffl, bl, hstot, dage, ddage, omega, cmixl, compmix)
        # FORMAT 1800. Question (see the page): a second line format in the
        # track file, with values that may be from earlier models.
        w(itrack, _model_block(model, m, dage, bl, rl, gl, teffl, corem,
                               ce.czsurf_m, 16, 8, 2)
                  + _f(ce.czsurf_r, 8, 4)
                  + _es([czsurf_t, czsurf_d, czsurf_p, czsurf_o], 12, 4)
                  + _es([tl, dl, pl, beta, eta, hcomp[1, 1], hcomp[2, 1],
                         hcomp[3, 1]] + list(tlumx[1:6])
                        + [tlumx[8], tlumx[7], tlumx[6]], 16, 8)
                  + _es([fl.clsnu, fl.gasnu] + list(fluxtot[1:11]), 10, 3)
                  + _es(_hcomp_columns(hcomp, m)
                        + [sjtot, ac.tauczn, ac.tcz, ac.tnorm, ac.tauhe,
                           ac.whe, ac.tatmos, rotv, ovrtrn_mod.taucz,
                           sss1, sss2, sss3, rrr1, rrr2, rrr3], 16, 8)
                  + f"{icheck:8d}")
    return gl, lpunch


def _shell_location(lshell, jxbeg, jxmid, jxend, hs1, hr, rl):
    """The hydrogen shell's base, middle and top, in mass (Msun) and in
    radius (fraction of R), for the track (the block both track versions
    repeat: Fortran lines 492–507 and 614–629)."""

    global sss1, sss2, sss3, rrr1, rrr2, rrr3
    c = constants_mod
    if lshell:
        sss1 = hs1[jxbeg] / c.cmsun
        sss2 = hs1[jxmid] / c.cmsun
        sss3 = hs1[jxend] / c.cmsun
        rrr1 = math.exp(c.cln * (hr[jxbeg] - rl - c.crsunl))
        rrr2 = math.exp(c.cln * (hr[jxmid] - rl - c.crsunl))
        rrr3 = math.exp(c.cln * (hr[jxend] - rl - c.crsunl))
    else:
        sss1 = 0.0
        sss2 = sss1
        sss3 = sss1
        rrr1 = sss1
        rrr2 = sss1
        rrr3 = sss1


@accel.njit
def _wrtout_inertia_nb(total: float, hs2: np.ndarray, hr: np.ndarray, first: int, m: int, cc23: float,
                       cln: float) -> float:
    """The moment of inertia of shells first..m without rotation, added to total in the loop's order (Fortran
    lines 446–448 with first = 1, and 486–488 with first = JENV): gfortran's vectorized loop, libmvec's exp on the
    vector lanes and the scalar exp on an odd last iteration (libmvec.vector_loop_nb).

    Parameters
    ----------
    total : float
        The sum so far (0).
    hs2, hr : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses and log r.
    first, m : int
        The first and last shells.
    cc23, cln : float
        CONSTANTS_MOD's 2/3 and ln 10.

    Returns
    -------
    total : float
        The sum.

    """
    for i in range(first, m + 1):
        if libmvec.vector_loop_nb(first, m, i):
            total = total + cc23 * hs2[i] * libmvec.exp_nb(2.0 * cln * hr[i])
        else:
            total = total + cc23 * hs2[i] * math.exp(2.0 * cln * hr[i])
    return total
