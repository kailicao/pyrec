"""Python version of putmodel2.f (YREC 7be4133): write a model in the
MODEL2 text format.

Functions
---------
putmodel2 : Write the model (on the NPY path, record the call; npyio).
putmodel2_luminosities : TLUMX converted to erg/s in place if given in solar units (Fortran lines 86–98).
_l1, _e1, _e0, _e0_column : Fortran's L1, 1PEw.d, and 0PEw.d fields.

With recorded output (npyio, PYREC_OUTPUT_IO=npy) putmodel2 records its arguments (the shell arrays up to M, and
CONSTANTS_MOD's CLSUN, which the conversion reads) and converts TLUMX in place, as the text path does; the
converter (scripts/npz_to_text.py) calls putmodel2 itself on the recorded arguments, so that the text is the same
code's.

"""


import numpy as np

from pyrec import constants_mod
from pyrec import iounits_mod
from pyrec import npyio


def _l1(flag):
    """Fortran's L1."""

    return "T" if flag else "F"


def _e1(x, w, d):
    """Fortran's 1PEw.d: one digit before the point, e.g. 1.2345E+05."""

    return f"{x:{w}.{d}E}"


def _e0(x, w, d):
    """Fortran's 0PEw.d: a mantissa in [0.1, 1), e.g. 0.12345678E+01."""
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


def _e0_column(values, w, d):
    """_e0(x, w, d) of each value in a list, each distinct nonzero value formatted once (a composition column
    repeats its values across a convective zone). Zeros are not shared: 0.0 and -0.0 are equal as keys but are
    written differently."""

    done = {}
    out = []
    for x in values:
        text = done.get(x)
        if text is None:
            text = _e0(x, w, d)
            if x != 0:
                done[x] = text
        out.append(text)
    return out


# Format 60 (Fortran lines 127–128) as a %-format: I6, 0P2F18.14, 1PE24.16, 0P3F18.14, 1PE24.16, 1X, L1, 3(0PF12.9),
# then the twelve 0PE16.8 fields (passed in as text, from _e0_column). A %-format gives the same text as the format
# spec of the same letters.
FORMAT_60 = ("%6d%18.14f%18.14f%24.16E%18.14f%18.14f%18.14f%24.16E %s" + "%12.9f" * 3 + "%s" * 12)


def putmodel2(bl: float, cfenv: np.ndarray, cmixl: float, dage: float, ddage: float, ftri: float, hcomp: np.ndarray,
              hd: np.ndarray, hl: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray, hstot: float,
              ht: np.ndarray, iwrite: int, ishort: int, jcore: int, jenv: int, lc: np.ndarray, lexcom: bool, lrot: bool,
              m: int, model: int, omega: np.ndarray, ps: np.ndarray, rs: np.ndarray, smass: float, teffl: float,
              tlumx: np.ndarray, tril: np.ndarray, trit: np.ndarray, ts: np.ndarray, atm: str, eos: str, hik: str,
              ldify: bool, ldifz: bool, ldisk: bool, linstb: bool, ljdot0: bool, alok: str, lovstc: bool, lovste: bool,
              lovstm: bool, lpurez: bool, lsemic: bool, compmix: str, pdisk: float, tdisk: float, wmax: float) -> None:
    """Write the model to unit iwrite in the MODEL2 format: a header line
    (its age format chosen by the age's size), a line of physics flags,
    the luminosities TLUMX(1..7) in erg/s, three ENV lines, column titles
    and one line per shell.

    Translates: putmodel2.f#PUTMODEL2 (7be4133)

    Arguments: as in the Fortran (arrays with index 0 unused; trit, tril,
    ps, ts, rs [1..3], cfenv [1..9], tlumx [1..8]). tlumx is changed in
    place when converted from solar units. Returns nothing.

    """

    # The NPY path: the call recorded (the shell arrays to M, TLUMX before its conversion), TLUMX converted as
    # below; the text is written by the converter, from the same code (not in the Fortran).
    if npyio.recorder is not None:
        n = m + 1
        npyio.record_call("putmodel2", dict(
            bl=bl, cfenv=cfenv, cmixl=cmixl, dage=dage, ddage=ddage, ftri=ftri, hcomp=hcomp[:, :n], hd=hd[:n],
            hl=hl[:n], hp=hp[:n], hr=hr[:n], hs=hs[:n], hstot=hstot, ht=ht[:n], iwrite=iwrite, ishort=ishort,
            jcore=jcore, jenv=jenv, lc=lc[:n], lexcom=lexcom, lrot=lrot, m=m, model=model, omega=omega[:n], ps=ps,
            rs=rs, smass=smass, teffl=teffl, tlumx=tlumx, tril=tril, trit=trit, ts=ts, atm=atm, eos=eos, hik=hik,
            ldify=ldify, ldifz=ldifz, ldisk=ldisk, linstb=linstb, ljdot0=ljdot0, alok=alok, lovstc=lovstc,
            lovste=lovste, lovstm=lovstm, lpurez=lpurez, lsemic=lsemic, compmix=compmix, pdisk=pdisk, tdisk=tdisk,
            wmax=wmax), {"constants_mod.clsun": constants_mod.clsun})
        putmodel2_luminosities(tlumx)
        return

    w = iounits_mod.write

    # Never true: WRTLST never passes ' ? ' (Fortran lines 54–58).
    if atm == ' ? ':
        w(ishort, "*** YREC7 input file, flags, etc., have been "
                  "defaulted.  ***")

    # The header line; DAGE's format by its size (formats 10-13) (Fortran
    # lines 60–77).
    if dage < 1e3:
        fages = [f"{smass:16.11f}", f"{teffl:16.11f}", f"{bl:16.11f}",
                 f"{hstot:16.11f}", f"{dage:16.11f}"]
    else:
        if dage < 1e4:
            fage = f"{dage:16.10f}"
        elif dage < 1e5:
            fage = f"{dage:16.9f}"
        else:
            fage = f"{dage:16.8f}"
        fages = [f"{smass:16.12f}", f"{teffl:16.12f}", f"{bl:16.12f}",
                 f"{hstot:16.12f}", fage]
    w(iwrite, "MOD2 " + f"{model:8d}{m:8d}" + "".join(fages)
      + _e1(ddage, 18, 10) + f"{hs[1]:16.12f}{hs[m]:16.12f}")

    # Format 30: the physics flags (Fortran lines 79–84).
    w(iwrite, f"{jcore:8d}{jenv:8d}{cmixl:16.10f} {eos:6.6s} "
      f"{atm:4.4s} {alok:4.4s} {hik:4.4s} {_l1(lpurez)} {compmix:4.4s} "
      + "".join(_l1(f) + " " for f in (lexcom, ldify, ldifz, lsemic,
                                       lovstc, lovste, lovstm, lrot,
                                       linstb, ljdot0, ldisk))
      + _e1(tdisk, 18, 10) + _e1(pdisk, 18, 10) + _e1(wmax, 18, 10))

    # Luminosities taken to be solar if all are at most 1e20, converted in
    # place (Fortran lines 86–98). Suspected bug (see the page): the
    # caller's TLUMX is left in erg/s. Question (see the page): TLUMX(8) is
    # not written.
    putmodel2_luminosities(tlumx)
    w(iwrite, "TLUMX" + " " * 5
      + "".join(_e1(tlumx[j], 17, 9) for j in range(1, 8)))

    # The envelope triangle (Fortran lines 100–107).
    for i in range(1, 4):
        i0 = i
        if ftri < 0.0:
            i0 = -i
        w(iwrite, f"ENV{i0:2d}{trit[i]:16.12f}{tril[i]:16.12f}"
          f"{ps[i]:16.12f}{ts[i]:16.12f}{rs[i]:16.12f}"
          + "".join(_e1(cfenv[3 * i - 3 + j], 20, 12) for j in range(1, 4)))

    # Format 55: A6,2A18,A24,3A18,A24,A2,3A12,12A16 (Fortran lines 109–118).
    w(iwrite, "")
    titles = [' SHELL', 'MASS       ', 'RADIUS      ', 'LUMINOSITY       ',
              'PRESSURE     ', 'TEMPERATURE   ', 'DENSITY     ',
              'OMEGA         ', ' C', '  H1     ', '   He4    ',
              '   METALS  ', 'He3      ', 'C12      ', 'C13      ',
              'N14      ', 'N15      ', 'O16      ', 'O17      ',
              'O18      ', 'H2       ', 'Li6      ', 'Li7      ',
              'Be9      ']
    widths = [6, 18, 18, 24, 18, 18, 18, 24, 2] + [12] * 3 + [16] * 12
    w(iwrite, "".join(f"{t:>{n}}" for t, n in zip(titles, widths)))
    w(iwrite, "")

    # Format 60: one line per shell (Fortran lines 120–128). The table is formatted column by column (the 0P
    # fields by _e0_column) and joined by a %-format with format 60's fields, then written in one call: the same
    # records as one WRITE per shell.
    if m >= 1:
        n = m + 1
        e0s = [_e0_column(hcomp[j, 1:n].tolist(), 16, 8) for j in range(4, 16)]
        rows = zip(range(1, n), hs[1:n].tolist(), hr[1:n].tolist(), hl[1:n].tolist(), hp[1:n].tolist(),
                   ht[1:n].tolist(), hd[1:n].tolist(), omega[1:n].tolist(), [_l1(f) for f in lc[1:n]],
                   hcomp[1, 1:n].tolist(), hcomp[2, 1:n].tolist(), hcomp[3, 1:n].tolist(), *e0s)
        w(iwrite, "\n".join([FORMAT_60 % row for row in rows]))


def putmodel2_luminosities(tlumx: np.ndarray) -> None:
    """The luminosities taken to be solar if all are at most 1e20, and then converted to erg/s in place (Fortran
    lines 86–98).

    Parameters
    ----------
    tlumx : np.ndarray, shape: `(9,)`, dtype: ``float64``
        The luminosities TLUMX(1..8), index 0 unused (1..7 read and converted).

    """
    cccmax = max(tlumx[1], tlumx[2], tlumx[3], tlumx[4], tlumx[5],
                 abs(tlumx[6]), tlumx[7])
    if cccmax <= 1.0e20:
        for j in range(1, 8):
            tlumx[j] = tlumx[j] * constants_mod.clsun
