"""Python version of stitch.f (YREC 7be4133 with its pull requests' fixes): one model's interior,
envelope and atmosphere written to the .store file (JvS 08/25 format).

Functions
---------
stitch : The profile written (plain Python: formatted output; called at the .store models).
_e0 : Fortran's 0PEw.d.
_l1 : Fortran's L1.
_fmt62, _fmt63, _fmt64 : Formats 62 (an interior shell), 63 (an envelope point), and 64 (an atmosphere point).
stitch_lines : A block of lines written (the text path; the converter on the NPY path's recorded blocks).

Classes
-------
StitchLines : A block of lines gathered as values, then written or recorded (npyio).

"""

import math

import numpy as np

from pyrec._translated.atmosphere import atmstruct_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.atmosphere import envstruct_mod
from pyrec.support import libmvec
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import nmlpar_mod
from pyrec.support import npyio
from pyrec._translated.io import pulse1_mod
from pyrec._translated.rotation import roten_mod
from pyrec._translated.solver import scrtch_mod
from pyrec._translated.io import sound_mod
from pyrec._translated.rotation import temp2_mod
from pyrec._translated.atmosphere.envint import envint

JSON = dimensions_mod.json

# Locals kept between calls (SAVE) (Fortran line 87). b is set only in the
# envelope branch but written by the atmosphere's lines, so an atmosphere
# without an envelope writes the value of an earlier call. Suspected bug
# (see the page).
b = 0.0
# Suspected bug (see the page): LPULPT is never set in STITCH; False stands
# for the Fortran's undefined value.
lpulpt = False
envs1 = np.zeros(JSON + 1)


def _nonfinite(x: float, w: int) -> str:
    """gfortran's field of width w for an IEEE NaN or infinity (any F or E edit descriptor): NaN; Infinity in 8
    characters or more, else Inf; -Infinity in 9 or more, else -Inf; right-justified, asterisks where it does not
    fit (checked with gfortran 13.2). Python would write nan or inf (Fortran's GAM1 is NaN at the
    atmosphere's points of YREC's Test_m0p3feh+0p0GS98_yaleeos_ZAMS)."""
    if math.isnan(x):
        text = "NaN"
    elif x > 0:
        text = "Infinity" if w >= 8 else "Inf"
    else:
        text = "-Infinity" if w >= 9 else "-Inf"
    return text.rjust(w) if len(text) <= w else '*' * w


def _f(x: float, w: int, spec: str) -> str:
    """x in Python's format spec (an F or 1PE edit descriptor of width w), or gfortran's NaN or infinity."""
    return format(x, spec) if math.isfinite(x) else _nonfinite(x, w)


def _e0(x: float, w: int, d: int) -> str:
    """Fortran's 0PEw.d: a mantissa in [0.1, 1), e.g. 0.12345678E+01."""
    if not math.isfinite(x):
        return _nonfinite(x, w)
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


def _l1(flag: bool) -> str:
    """Fortran's L1: T or F."""
    return "T" if flag else "F"


def _fmt62(model: int, i: int, hs: float, hr: float, hl: float, hp: float, ht: float, hd: float, om: float, l1: bool,
           l2: bool, l3: bool, l4: bool, comp: np.ndarray) -> str:
    """Format 62, one interior shell's line (comp: shape `(16,)`, the shell's abundances, index 0 unused)."""
    # I6,1X,I6,0P2F18.14,1PE24.16,0PF18.14,1X,F18.14,1X,F18.14,1PE24.16,
    # 1X,L1,1X,L1,1X,L1,1X,L1,3(0PF12.9),12(0PE16.8),2X
    s = (f"{model:6d} {i:6d}{hs:18.14f}{hr:18.14f}{hl:24.16E}{hp:18.14f}"
         f" {ht:18.14f} {hd:18.14f}{om:24.16E}"
         f" {_l1(l1)} {_l1(l2)} {_l1(l3)} {_l1(l4)}")
    s += "".join(f"{comp[j]:12.9f}" for j in range(1, 4))
    s += "".join(_e0(comp[j], 16, 8) for j in range(4, 16))
    return s + "  "


def _fmt63(v: list) -> str:
    """Format 63, one envelope point's line from its 22 values."""
    # 1PE10.4,1PE11.3,E12.4,E12.4,E12.4,1PE12.4,0PF9.5,1X,F9.5,1X,F9.5,
    # 1X,F9.5,1X,F9.5,1X,F9.5,5E12.4,8E13.5 (the last E's with 0P); the
    # 22 values end the record at the fifth E13.5.
    # Non-finite values as gfortran writes them (_f): GAM1 (v[6]) is NaN where QDP is 0 (envint).
    s = (_f(v[0], 10, "10.4E") + _f(v[1], 11, "11.3E") + _f(v[2], 12, "12.4E") + _f(v[3], 12, "12.4E")
         + _f(v[4], 12, "12.4E"))
    s += _f(v[5], 12, "12.4E") + _f(v[6], 9, "9.5f")
    s += "".join(" " + _f(v[k], 9, "9.5f") for k in range(7, 12))
    s += "".join(_e0(v[k], 12, 4) for k in range(12, 17))
    s += "".join(_e0(v[k], 13, 5) for k in range(17, 22))
    return s


def _fmt64(v: list) -> str:
    """Format 64, one atmosphere point's line from its 11 values."""
    # 7E14.6, 4E11.3 (0P)
    return ("".join(_e0(x, 14, 6) for x in v[:7])
            + "".join(_e0(x, 11, 3) for x in v[7:]))


class StitchLines:
    """A block of the profile's lines (formats 62, 63, and 64 on one record each), gathered as values and written
    together: on the text path by stitch_lines, on the NPY path recorded for the converter, which calls stitch_lines
    on them (not in the Fortran: the Fortran writes each line as it goes, with nothing written in between).

    Parameters
    ----------
    n : int
        The number of lines.

    Attributes
    ----------
    ints : np.ndarray, shape: `(n, 2)`, dtype: ``int64``
        Each line's model and point number.
    f62 : np.ndarray, shape: `(n, 7)`, dtype: ``float64``
        Format 62's reals: log m, log r, L, log P, log T, log rho, and omega.
    flags : np.ndarray, shape: `(n, 4)`, dtype: ``bool``
        Format 62's four logicals.
    comp : np.ndarray, shape: `(n, 16)`, dtype: ``float64``
        The abundances (column 0 unused).
    f63 : np.ndarray, shape: `(n, 22)`, dtype: ``float64``
        Format 63's values.
    f64 : np.ndarray, shape: `(n, 11)`, dtype: ``float64``
        Format 64's values.

    """

    def __init__(self, n: int) -> None:
        self.ints = np.zeros((n, 2), dtype=np.int64)
        self.f62 = np.zeros((n, 7))
        self.flags = np.zeros((n, 4), dtype=bool)
        self.comp = np.zeros((n, 16))
        self.f63 = np.zeros((n, 22))
        self.f64 = np.zeros((n, 11))

    def set62(self, k: int, model: int, i: int, hs: float, hr: float, hl: float, hp: float, ht: float, hd: float,
              om: float, l1: bool, l2: bool, l3: bool, l4: bool, comp: np.ndarray) -> None:
        """Line k's format 62 values (the arguments of _fmt62)."""
        self.ints[k] = (model, i)
        self.f62[k] = (hs, hr, hl, hp, ht, hd, om)
        self.flags[k] = (l1, l2, l3, l4)
        self.comp[k] = comp

    def write(self, unit: int) -> None:
        """Write the lines to unit (text path), or record them (NPY path, npyio)."""
        args = dict(unit=unit, ints=self.ints, f62=self.f62, flags=self.flags, comp=self.comp, f63=self.f63,
                    f64=self.f64)
        if npyio.recorder is not None:
            npyio.record_call("stitch_lines", args)
        else:
            stitch_lines(**args)


def stitch_lines(unit: int, ints: np.ndarray, f62: np.ndarray, flags: np.ndarray, comp: np.ndarray,
                 f63: np.ndarray, f64: np.ndarray) -> None:
    """Write a block of the profile's lines, one record each (formats 62, 63, and 64): the text path's writing, and
    the converter's (scripts/npz_to_text.py) on the NPY path's recorded blocks.

    Parameters
    ----------
    unit : int
        The unit (ISTOR).
    ints, f62, flags, comp, f63, f64 : np.ndarray
        The lines' values, as in StitchLines.

    """
    for (model, i), v62, (l1, l2, l3, l4), cp, v63, v64 in zip(ints.tolist(), f62.tolist(), flags.tolist(),
                                                               comp.tolist(), f63.tolist(), f64.tolist()):
        line = _fmt62(model, i, *v62, l1, l2, l3, l4, cp) + _fmt63(v63) + _fmt64(v64)
        iounits_mod.write(unit, line)


def stitch(hcomp: np.ndarray, hr: np.ndarray, hp: np.ndarray, hd: np.ndarray, hs: np.ndarray, ht: np.ndarray,
           hl: np.ndarray, hs1: np.ndarray, omega: np.ndarray, eta2: np.ndarray, hi: np.ndarray, r0: np.ndarray,
           hjm: np.ndarray, fp: np.ndarray, ft: np.ndarray, teffl: float, hstot: float, bl: float, m: int,
           lc: np.ndarray, model: int, cmixl: float) -> None:
    """Write one model's full profile to the .store unit ISTOR, one line of
    61 columns per point: the interior shells, then, if asked (LSTENV,
    LSTATM), the envelope integrated again with ENVINT at fixed output
    steps, and the atmosphere.

    Translates: stitch.f#STITCH (7be4133 with its pull requests' fixes)

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(NSPEC + 1, JSON + 1)`, dtype: ``float64``
        The abundances (hcomp[species, shell], index 0 unused).
    hr, hp, hd, hs, ht, hl, hs1, omega : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        log r, log P, log rho, log m, log T, L, m, and the angular velocity.
    eta2, hi, r0, hjm, fp, ft : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rotation arrays.
    teffl, hstot, bl : float
        log Teff, log M, and log L/Lsun.
    m : int
        The number of points.
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convective flags.
    model : int
        The model number.
    cmixl : float
        The mixing length, passed to envint.

    Notes
    -----
    Nothing is changed but the unit ISTOR and this file's saved state.

    """

    global b
    c = constants_mod
    nml = nmlpar_mod
    sc = scrtch_mod
    es = envstruct_mod
    at = atmstruct_mod
    unit = iounits_mod.istor
    zeros11 = [0.0] * 11

    # The interior shells (Fortran lines 108–137). The lines' values are gathered in a StitchLines block, written
    # (or recorded, on the NPY path) after the loop: the same records in the same order.
    cg = math.exp(c.cln * c.cgl)
    sg = 0.0
    block = StitchLines(m)
    for i in range(1, m + 1):
        sg = math.exp(c.cln * (c.cgl - 2.0 * hr[i])) * hs1[i]
        k = i - 1
        block.set62(k, model, i, hs[i], hr[i], hl[i], hp[i], ht[i], hd[i],
                    omega[i], lc[i], True, False, False, hcomp[:, i])
        # Beta of an interior shell is the interior's SBETA (YREC's fix of stitch.f bug 2: it was read from the
        # envelope's EBETAS).
        block.f63[k] = [sc.so[i], sg, sc.sdel[1, i], sc.sdel[2, i],
                        sc.sdel[3, i], sc.svel[i], sound_mod.gam1[i],
                        sc.sfxion[1, i], sc.sfxion[2, i], sc.sfxion[3, i],
                        sc.sbeta[i], sc.seta[i], sc.seg[1, i], sc.seg[2, i],
                        sc.seg[3, i], sc.seg[4, i], sc.seg[5, i],
                        sc.sesum[i], sc.seg[6, i], sc.seg[7, i], sc.scp[i],
                        pulse1_mod.pqdt[i]]
        if nml.lrot:
            fm = math.exp(c.cln * hs[i])
            duma = c.cc13 * (omega[i] * omega[i]) / (cg * fm) * 5.0 / (2.0 + eta2[i])
            a = duma * ((r0[i] * r0[i]) * r0[i])
            rpoleq = (1.0 - a) / (1.0 + 0.5 * a)
            vtot = temp2_mod.ves[i] + temp2_mod.vgsf[i] + temp2_mod.vss[i]
            block.f64[k] = [a, rpoleq, fp[i], ft[i], hjm[i], hi[i],
                            roten_mod.derot[i], temp2_mod.ves[i],
                            temp2_mod.vgsf[i], temp2_mod.vss[i], vtot]
        else:
            block.f64[k] = zeros11
    block.write(unit)

    if nml.lstenv:
        # Only provide an envelope if asked to do so: fixed output steps
        # ("dropping a sinkline") (Fortran lines 140–155).
        # The steps are saved, and restored after the integration, as WRTMOD does.
        abeg0 = nml.atmbeg
        amin0 = nml.atmmin
        amax0 = nml.atmmax
        ebeg0 = nml.envbeg
        emin0 = nml.envmin
        emax0 = nml.envmax
        nml.atmbeg = nml.atmstp
        nml.atmmin = nml.atmstp
        nml.atmmax = nml.atmstp
        nml.envbeg = nml.envstp
        nml.envmin = nml.envstp
        nml.envmax = nml.envstp

        # The envelope's surface values, and the integration (Fortran lines
        # 156–180).
        idum = 0
        b = math.exp(c.cln * bl)
        fpl = fp[m]
        ftl = ft[m]
        katm = 0
        kenv = 0
        ksaha = 0
        ixx = 0
        lprt = True
        lsbc0 = False
        x = hcomp[1, m]
        z = hcomp[3, m]
        rl = 0.5 * (bl + c.clsunl - 4.0 * teffl - c.c4pil - c.csigl)
        gl = c.cgl + hstot - rl - rl
        plim = hp[m]
        # Question (see the page): tests lc[m], where STARIN tests jenv == m.
        if lc[m] and nml.spotf != 0.0 and nml.spotx != 1.0:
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
        # The integration steps restored (YREC's fix of stitch.f bug 1: they were left at the output steps).
        nml.atmbeg = abeg0
        nml.atmmin = amin0
        nml.atmmax = amax0
        nml.envbeg = ebeg0
        nml.envmin = emin0
        nml.envmax = emax0

        # The envelope's masses, then one line per point (Fortran lines
        # 191–208).
        for i in range(1, es.numenv + 1):  # vectorized by gfortran -O3: libmvec's EXP (libmvec.py)
            vexp = libmvec.exp if libmvec.vector_loop(1, es.numenv, i) else math.exp
            envs1[i] = vexp(c.cln * (es.envs[i] + hstot))
        block = StitchLines(es.numenv)
        for i in range(m + 1, m + es.numenv + 1):
            k = i - m
            sg = math.exp(c.cln * (c.cgl - 2.0 * es.envr[k])) * envs1[k]
            block.set62(k - 1, model, i, es.envs[k] + hstot, es.envr[k],
                        es.envl[k], es.envp[k], es.envt[k], es.envd[k],
                        omega[m], es.lcenv[k], False, True, False,
                        hcomp[:, m])
            block.f63[k - 1] = ([es.envo[k], sg, es.edels[1, k], es.edels[2, k],
                                 es.edels[3, k], es.evels[k], es.egam1[k],
                                 es.efxions[1, k], es.efxions[2, k],
                                 es.efxions[3, k], es.ebetas[k]]
                                + [0.0] * 9 + [es.eqcp[k], es.eqdt[k]])
            block.f64[k - 1] = zeros11
        block.write(unit)

    if nml.lstatm:
        # The atmosphere (Fortran lines 213–243). Question (see the page):
        # without LSTENV, numenv and envr are those of an earlier
        # integration. Suspected bug (see the page): b may be from an
        # earlier call. The base radius is the outer shell's when no
        # envelope point is stored (MHP 10/30/26).
        if es.numenv > 0:
            rbase = es.envr[es.numenv]
        else:
            rbase = hr[m]
        block = StitchLines(at.numatm)
        for i in range(at.numatm, 0, -1):
            rad = math.log10(math.exp(c.cln * rbase) + at.atmor[i])
            # The gravity at each atmosphere point (YREC's fix of stitch.f bug 3: the last envelope point's was
            # written).
            sg = math.exp(c.cln * (c.cgl + hstot - 2.0 * rad))
            k = at.numatm - i
            block.set62(k, model, at.numatm - i + m + es.numenv, hstot, rad,
                        b, at.atmop[i], at.atmot[i], at.atmod[i], omega[m],
                        False, False, False, True, hcomp[:, m])
            block.f63[k] = ([at.atmoo[i], sg, at.adels[1, i], at.adels[2, i],
                             at.adels[3, i], 0.0, at.agam1[i],
                             at.afxions[1, i], at.afxions[2, i],
                             at.afxions[3, i], at.abetas[i]]
                            + [0.0] * 9 + [at.atmocp[i], at.aqdt[i]])
            block.f64[k] = zeros11
        block.write(unit)
