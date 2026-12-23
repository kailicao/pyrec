"""Python version of putmodel2.f (YREC 7be4133 with its pull requests' fixes): write a model in the
MODEL2 text format.

Functions
---------
putmodel2 : Write the model (on the NPY path, record the call; npyio).
putmodel2_luminosities : A copy of TLUMX, converted to erg/s if given in solar units (Fortran lines 90–107).
_l1, _e1, _e0, _e0_column : Fortran's L1, 1PEw.d, and 0PEw.d fields.
_e0_block : The shell table's twelve 0PE16.8 columns at once, as text per shell (NumPy on the bytes).
_format60, _format60_nb : The shell table's lines from a kernel, every field's digits by exact integer arithmetic
    (_scaled, _fixed_field, _e_field, _digits).

With recorded output (npyio, PYREC_OUTPUT_IO=npy) putmodel2 records its arguments (the shell arrays up to M, and
CONSTANTS_MOD's CLSUN, which the conversion reads) and converts TLUMX in place, as the text path does; the
converter (scripts/npz_to_text.py) calls putmodel2 itself on the recorded arguments, so that the text is the same
code's.

"""


import math

import numpy as np

from pyrec import accel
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


def _e0_block(a: np.ndarray) -> list | None:
    """The 0PE16.8 fields of a (k, n) array, as n strings of k fields each (shell i's k values joined), the same text
    as _e0(x, 16, 8) of each value; None where a value needs _e0's other branches (an exponent of three digits, a
    result beyond E+99 or E-99, inf, NaN), and the caller then formats column by column (Nov 20, 2026).

    Every value is formatted once by C's correctly rounded 1PE14.7 ("%14.7E", the mantissa _e0 also takes from
    Python's E format), in one call; the fields are then rearranged as bytes: the mantissa's digits moved behind
    "0." and the exponent raised by one (zero keeps E+00, as _e0 writes it).

    """
    k, n = a.shape
    flat = np.ascontiguousarray(a.T).ravel()             # shell by shell: shell 1's k values, then shell 2's, ...
    vals = flat.tolist()
    text = "%14.7E" * len(vals) % tuple(vals)
    if len(text) != 14 * len(vals):
        return None                                      # a negative value with an exponent of three digits, inf, NaN
    src = np.frombuffer(text.encode("ascii"), dtype=np.uint8).reshape(-1, 14)
    if not (src[:, 10] == 69).all():                     # 'E' where a two-digit exponent puts it
        return None
    out = np.empty((src.shape[0], 16), dtype=np.uint8)
    out[:, 0] = 32                                       # ' '
    out[:, 1] = src[:, 0]                                # the sign: ' ' or '-'
    out[:, 2] = 48                                       # '0'
    out[:, 3] = 46                                       # '.'
    out[:, 4] = src[:, 1]                                # the mantissa's eight digits
    out[:, 5:12] = src[:, 3:10]
    out[:, 12] = 69                                      # 'E'
    d = (src[:, 12].astype(np.int64) - 48) * 10 + (src[:, 13].astype(np.int64) - 48)
    e = np.where(src[:, 11] == 45, -d, d) + 1
    e[flat == 0] = 0
    if np.abs(e).max() > 99:
        return None
    out[:, 13] = np.where(e < 0, 45, 43)                 # '-' or '+'
    ae = np.abs(e)
    out[:, 14] = 48 + ae // 10
    out[:, 15] = 48 + ae % 10
    text = out.tobytes().decode("ascii")
    w = 16 * k
    return [text[i:i + w] for i in range(0, len(text), w)]


# The shell table in a kernel (Dec 2, 2026). Each field's digits come from exact integer arithmetic, so that the text
# is the correctly rounded decimal (ties to even) that Python's %-formats and gfortran write: A value is M * 2**E
# with M an integer under 2**53 (math.frexp), and the digits of a field with P decimals (or of a mantissa scaled by
# 10**P) are the integer nearest M * 2**E * 10**P = (M * 5**P) * 2**(E + P). M * 5**P is exact in a few 64-bit
# limbs (_POW5, _NPOW5: the limbs of 5**P, lowest first, and their number), and the shift by E + P rounds once, on
# the bits it drops. The kernel declines (a status other than 0) what the %-formats write differently or the
# arithmetic here does not hold: inf and NaN, an exponent beyond two digits in a 1PE24.16 field, a field too narrow
# for its value, and a mantissa scaled by a negative power of ten (a value of 1E17 or more in a 1PE24.16 field, of
# 1E8 or more in a 0PE16.8 field); the %-formats then write that shell's line. A 0PE16.8 field with an exponent of
# three digits (an abundance under 1E-99, as in a helium-burning core, down to the smallest subnormal) is written
# here, as gfortran writes it, without the E (0.11901575-227; Dec 3, 2026).
_PMAX = 340                                              # 5**P for P = 0..340: 0PE16.8 down to 4.9E-324
_NLIMB = 13                                              # 5**340 < 2**790 < 2**832
_NT = 16                                                 # the work array's limbs: a 53-bit mantissa times 5**P, zeros
_POW5 = np.zeros((_PMAX + 1, _NLIMB), dtype=np.uint64)
_NPOW5 = np.zeros(_PMAX + 1, dtype=np.int64)
for _p in range(_PMAX + 1):
    _v, _i = 5 ** _p, 0
    while _v:
        _POW5[_p, _i] = _v & 0xFFFFFFFFFFFFFFFF
        _v >>= 64
        _i += 1
    _NPOW5[_p] = _i
_POW10 = np.array([10 ** _p for _p in range(19)], dtype=np.int64)
_U0, _U1, _U32, _U63, _U64 = np.uint64(0), np.uint64(1), np.uint64(32), np.uint64(63), np.uint64(64)
_M32 = np.uint64(0xFFFFFFFF)
_TWO53 = 9007199254740992.0
_ROW = 375                                               # format 60's 374 characters and the newline


@accel.njit(inline='always')
def _scaled(mant: float, ex: int, p: int, t: np.ndarray) -> int:
    """The integer nearest mant * 2**ex * 10**p (ties to even), for mant in [0.5, 1) with 53 bits (math.frexp's)
    and 0 <= p <= _PMAX; -1 where it is 2**62 or more. t: work array, _NT limbs."""
    m2 = np.uint64(mant * _TWO53)
    a0 = m2 & _M32
    a1 = m2 >> _U32
    n = _NPOW5[p]
    carry = _U0
    for i in range(n):                                   # t = m2 * 5**p
        f = _POW5[p, i]
        b0 = f & _M32
        b1 = f >> _U32
        p00 = a0 * b0
        p01 = a0 * b1
        p10 = a1 * b0
        mid = (p00 >> _U32) + (p01 & _M32) + (p10 & _M32)
        lo = (p00 & _M32) | ((mid & _M32) << _U32)
        hi = a1 * b1 + (p01 >> _U32) + (p10 >> _U32) + (mid >> _U32)
        lo2 = lo + carry
        if lo2 < lo:
            hi = hi + _U1
        t[i] = lo2
        carry = hi
    t[n] = carry
    for i in range(n + 1, _NT):
        t[i] = _U0
    sh = ex - 53 + p                                     # the value is t * 2**sh
    if sh >= 0:
        if sh > 61:
            return -1
        for i in range(1, _NT):
            if t[i] != _U0:
                return -1
        if (t[0] >> np.uint64(62 - sh)) != _U0:
            return -1
        return np.int64(t[0] << np.uint64(sh))
    s = -sh
    if s >= 64 * (_NT - 1):                              # t < 2**896: the value is under a half
        return 0
    ws = s >> 6
    bs = np.uint64(s & 63)
    v = t[ws] >> bs
    rest = t[ws + 1]
    if bs != _U0:
        v = v | (rest << (_U64 - bs))
        rest = rest >> bs
    if rest != _U0 or (v >> np.uint64(62)) != _U0:
        return -1
    for i in range(ws + 2, _NT):
        if t[i] != _U0:
            return -1
    g = s - 1                                            # the highest bit dropped, and whether any lower one is set
    gw = g >> 6
    gb = np.uint64(g & 63)
    if ((t[gw] >> gb) & _U1) != _U0:
        sticky = (t[gw] & ((_U1 << gb) - _U1)) != _U0
        for i in range(gw):
            if t[i] != _U0:
                sticky = True
        if sticky or (v & _U1) != _U0:
            v = v + _U1
    return np.int64(v)


@accel.njit(inline='always')
def _digits(out: np.ndarray, r: int, end: int, v: int, n: int) -> None:
    """The n decimal digits of v (zeros in front), ending before column end of row r."""
    for j in range(n):
        out[r, end - 1 - j] = 48 + v % 10
        v = v // 10


@accel.njit
def _fixed_field(out: np.ndarray, r: int, c: int, w: int, d: int, x: float, t: np.ndarray) -> bool:
    """x as Fw.d (the %-format "%w.df") in columns c to c + w - 1 of row r; False where the kernel declines."""
    if not math.isfinite(x):
        return False
    ax = abs(x)
    if ax >= 1.0e4:
        return False
    if ax == 0.0:
        n = 0
    else:
        mant, ex = math.frexp(ax)
        n = _scaled(mant, ex, d, t)
        if n < 0:
            return False
    ip = n // _POW10[d]
    nd = 1
    q = ip
    while q >= 10:
        q = q // 10
        nd += 1
    neg = math.copysign(1.0, x) < 0.0
    start = c + w - (nd + 1 + d)
    if neg:
        start -= 1
    if start < c:
        return False
    for j in range(c, start):
        out[r, j] = 32
    if neg:
        out[r, start] = 45
    end = c + w
    _digits(out, r, end, n % _POW10[d], d)
    out[r, end - d - 1] = 46
    _digits(out, r, end - d - 1, ip, nd)
    return True


@accel.njit
def _e_field(out: np.ndarray, r: int, c: int, w: int, nd: int, lead: bool, x: float, t: np.ndarray) -> bool:
    """x with nd significant digits in columns c to c + w - 1 of row r: as 1PEw.(nd-1), "d.ddddE+xx" (lead True; the
    %-format "%w.(nd-1)E"), or as 0PEw.nd, "0.ddddE+xx" with the exponent one higher and zero at E+00 (lead False;
    _e0), the E dropped for an exponent of three digits ("0.dddd-xxx"); False where the kernel declines."""
    if not math.isfinite(x):
        return False
    ax = abs(x)
    k = 0
    n = 0
    if ax != 0.0:
        mant, ex = math.frexp(ax)
        k = np.int64(math.floor(math.log10(ax)))
        ok = False
        for _ in range(3):                               # log10's floor may be off by one beside a power of ten
            p = nd - 1 - k
            if p < 0 or p > _PMAX:
                return False
            n = _scaled(mant, ex, p, t)
            if n < 0:
                return False
            if n < _POW10[nd - 1]:
                k -= 1
            elif n >= _POW10[nd]:
                k += 1
            else:
                if n == _POW10[nd - 1]:                  # the value may be just under 10**k, rounded up to it: then
                    n2 = _scaled(mant, ex, p + 1, t)     # it has nd digits of its own, one decade lower
                    if n2 < 0:
                        return False
                    if n2 < _POW10[nd]:
                        n = n2
                        k -= 1
                ok = True
                break
        if not ok:
            return False
        if not lead:
            k += 1
    wide = k > 99 or k < -99                             # an exponent of three digits
    if wide and (lead or k > 999 or k < -999):
        return False
    neg = math.copysign(1.0, x) < 0.0
    start = c + w - (nd + 6)                             # "d." or "0.", the digits, "E+xx": nd + 6 or nd + 5 wide
    if lead:
        start += 1
    if neg:
        start -= 1
    if start < c:
        return False
    for j in range(c, start):
        out[r, j] = 32
    if neg:
        out[r, start] = 45
    end = c + w
    ak = k if k >= 0 else -k
    out[r, end - 1] = 48 + ak % 10
    if wide:                                             # gfortran drops the E: "-227" in the four columns
        out[r, end - 2] = 48 + (ak // 10) % 10
        out[r, end - 3] = 48 + ak // 100
        out[r, end - 4] = 43 if k >= 0 else 45
    else:
        out[r, end - 2] = 48 + ak // 10
        out[r, end - 3] = 43 if k >= 0 else 45
        out[r, end - 4] = 69
    if lead:
        _digits(out, r, end - 4, n % _POW10[nd - 1], nd - 1)
        out[r, end - 4 - nd] = 46
        out[r, end - 5 - nd] = 48 + n // _POW10[nd - 1]
    else:
        _digits(out, r, end - 4, n, nd)
        out[r, end - 5 - nd] = 46
        out[r, end - 6 - nd] = 48
    return True


@accel.njit
def _format60_nb(start: int, m: int, hs: np.ndarray, hr: np.ndarray, hl: np.ndarray, hp: np.ndarray, ht: np.ndarray,
                 hd: np.ndarray, omega: np.ndarray, lc: np.ndarray, hcomp: np.ndarray, out: np.ndarray,
                 t: np.ndarray) -> int:
    """Format 60's lines of shells start to m (Fortran lines 129–137) as bytes, a row of out per shell, each ended by
    a newline. Returns 0, or the first shell with a field the kernel declines (the %-formats then write that shell's
    line, and the kernel resumes at the next: Dec 3, 2026)."""
    for i in range(start, m + 1):
        r = i - 1
        for j in range(6):
            out[r, j] = 32
        v = i
        j = 5
        while v > 0 and j >= 0:
            out[r, j] = 48 + v % 10
            v = v // 10
            j -= 1
        if v > 0:
            return i
        if not (_fixed_field(out, r, 6, 18, 14, hs[i], t) and _fixed_field(out, r, 24, 18, 14, hr[i], t)
                and _e_field(out, r, 42, 24, 17, True, hl[i], t) and _fixed_field(out, r, 66, 18, 14, hp[i], t)
                and _fixed_field(out, r, 84, 18, 14, ht[i], t) and _fixed_field(out, r, 102, 18, 14, hd[i], t)
                and _e_field(out, r, 120, 24, 17, True, omega[i], t)):
            return i
        out[r, 144] = 32
        out[r, 145] = 84 if lc[i] else 70
        for j in range(1, 4):
            if not _fixed_field(out, r, 146 + 12 * (j - 1), 12, 9, hcomp[j, i], t):
                return i
        for j in range(4, 16):
            if not _e_field(out, r, 182 + 16 * (j - 4), 16, 8, False, hcomp[j, i], t):
                return i
        out[r, 374] = 10
    return 0


# The kernel's work arrays, kept between calls: the limbs, and the lines' bytes, in a list since the array is replaced
# by a larger one when a model has more shells (a module array that changed its shape would not be routine state that
# the tests' harness can set back).
_work60 = np.zeros(_NT, dtype=np.uint64)
_rows60 = [np.zeros((0, _ROW), dtype=np.uint8)]


def _format60(m: int, hs: np.ndarray, hr: np.ndarray, hl: np.ndarray, hp: np.ndarray, ht: np.ndarray, hd: np.ndarray,
              omega: np.ndarray, lc: np.ndarray, hcomp: np.ndarray) -> str | None:
    """Format 60's lines of shells 1 to m, joined by newlines, from the kernel (_format60_nb), a shell it declines
    from the %-format; None without Numba, for arrays of other types than the run's, or where a line does not have
    format 60's length."""
    if not accel.USE_NUMBA:
        return None
    for a in (hs, hr, hl, hp, ht, hd, omega, hcomp):
        if not (isinstance(a, np.ndarray) and a.dtype == np.float64):
            return None
    if not (isinstance(lc, np.ndarray) and lc.dtype == np.bool_):
        return None
    if _rows60[0].shape[0] < m:
        _rows60[0] = np.zeros((m + 256, _ROW), dtype=np.uint8)
    rows = _rows60[0]
    start = 1
    while True:
        i = _format60_nb(start, m, hs, hr, hl, hp, ht, hd, omega, lc, hcomp, rows, _work60)
        if i == 0:
            break
        # A shell the kernel declines (a helium-burning core's abundances under 1E-99, say): its line from the
        # %-format and _e0, as the table without the kernel; a line of another length (a field too narrow) leaves
        # the whole table to that path.
        line = FORMAT_60 % (i, hs[i], hr[i], hl[i], hp[i], ht[i], hd[i], omega[i], _l1(lc[i]), hcomp[1, i],
                            hcomp[2, i], hcomp[3, i], *[_e0(float(hcomp[j, i]), 16, 8) for j in range(4, 16)])
        if len(line) != _ROW - 1:
            return None
        rows[i - 1, :_ROW - 1] = np.frombuffer(line.encode("ascii"), dtype=np.uint8)
        rows[i - 1, _ROW - 1] = 10
        start = i + 1
    return rows[:m].tobytes()[:-1].decode("ascii")


# Format 60 (Fortran lines 136–137) as a %-format: I6, 0P2F18.14, 1PE24.16, 0P3F18.14, 1PE24.16, 1X, L1, 3(0PF12.9),
# then the twelve 0PE16.8 fields (passed in as text, from _e0_column). A %-format gives the same text as the format
# spec of the same letters.
FORMAT_60 = ("%6d%18.14f%18.14f%24.16E%18.14f%18.14f%18.14f%24.16E %s" + "%12.9f" * 3 + "%s" * 12)
FORMAT_60_BLOCK = "%6d%18.14f%18.14f%24.16E%18.14f%18.14f%18.14f%24.16E %s" + "%12.9f" * 3 + "%s"   # 12 fields as one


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

    Translates: putmodel2.f#PUTMODEL2 (7be4133 with its pull requests' fixes)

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
        return

    w = iounits_mod.write
    # The model's records are gathered and written in one call, the same records as one WRITE each (Dec 2, 2026):
    # After WRTLST's REWIND, the first record written cuts the file off behind it, and a file cut down to its header
    # and grown again at every model costs about 1.3 ms a model on a parallel file system, against 0.1 ms for one
    # write over the old text.
    lines = []
    put = lines.append

    # Never true: WRTLST never passes ' ? ' (Fortran lines 58–62).
    if atm == ' ? ':
        w(ishort, "*** YREC7 input file, flags, etc., have been "
                  "defaulted.  ***")

    # The header line; DAGE's format by its size (formats 10-13) (Fortran
    # lines 64–81).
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
    put("MOD2 " + f"{model:8d}{m:8d}" + "".join(fages)
      + _e1(ddage, 18, 10) + f"{hs[1]:16.12f}{hs[m]:16.12f}")

    # Format 30: the physics flags (Fortran lines 83–88).
    put(f"{jcore:8d}{jenv:8d}{cmixl:16.10f} {eos:6.6s} "
      f"{atm:4.4s} {alok:4.4s} {hik:4.4s} {_l1(lpurez)} {compmix:4.4s} "
      + "".join(_l1(f) + " " for f in (lexcom, ldify, ldifz, lsemic,
                                       lovstc, lovste, lovstm, lrot,
                                       linstb, ljdot0, ldisk))
      + _e1(tdisk, 18, 10) + _e1(pdisk, 18, 10) + _e1(wmax, 18, 10))

    # Luminosities taken to be solar if all are at most 1e20, a copy converted (Fortran lines 90–107; YREC's pull
    # request #77: the caller's TLUMX was converted in place and left in erg/s). Question (see the page):
    # TLUMX(8) is not written.
    tlumxo = putmodel2_luminosities(tlumx)
    put("TLUMX" + " " * 5
      + "".join(_e1(tlumxo[j], 17, 9) for j in range(1, 8)))

    # The envelope triangle (Fortran lines 109–116).
    for i in range(1, 4):
        i0 = i
        if ftri < 0.0:
            i0 = -i
        put(f"ENV{i0:2d}{trit[i]:16.12f}{tril[i]:16.12f}"
          f"{ps[i]:16.12f}{ts[i]:16.12f}{rs[i]:16.12f}"
          + "".join(_e1(cfenv[3 * i - 3 + j], 20, 12) for j in range(1, 4)))

    # Format 55: A6,2A18,A24,3A18,A24,A2,3A12,12A16 (Fortran lines 118–127).
    put("")
    titles = [' SHELL', 'MASS       ', 'RADIUS      ', 'LUMINOSITY       ',
              'PRESSURE     ', 'TEMPERATURE   ', 'DENSITY     ',
              'OMEGA         ', ' C', '  H1     ', '   He4    ',
              '   METALS  ', 'He3      ', 'C12      ', 'C13      ',
              'N14      ', 'N15      ', 'O16      ', 'O17      ',
              'O18      ', 'H2       ', 'Li6      ', 'Li7      ',
              'Be9      ']
    widths = [6, 18, 18, 24, 18, 18, 18, 24, 2] + [12] * 3 + [16] * 12
    put("".join(f"{t:>{n}}" for t, n in zip(titles, widths)))
    put("")

    # Format 60: one line per shell (Fortran lines 129–137), from the kernel (_format60) where it serves; else the
    # table is formatted column by column (the 0P fields by _e0_block or _e0_column) and joined by a %-format with
    # format 60's fields. Either way it is written in one call: the same records as one WRITE per shell.
    text = _format60(m, hs, hr, hl, hp, ht, hd, omega, lc, hcomp) if m >= 1 else None
    if text is not None:
        put(text)                                  # the kernel's table (Dec 2, 2026)
    elif m >= 1:
        n = m + 1
        block = _e0_block(hcomp[4:16, 1:n])
        if block is not None:
            e0s, fmt = [block], FORMAT_60_BLOCK
        else:
            e0s, fmt = [_e0_column(hcomp[j, 1:n].tolist(), 16, 8) for j in range(4, 16)], FORMAT_60
        rows = zip(range(1, n), hs[1:n].tolist(), hr[1:n].tolist(), hl[1:n].tolist(), hp[1:n].tolist(),
                   ht[1:n].tolist(), hd[1:n].tolist(), omega[1:n].tolist(), [_l1(f) for f in lc[1:n]],
                   hcomp[1, 1:n].tolist(), hcomp[2, 1:n].tolist(), hcomp[3, 1:n].tolist(), *e0s)
        put("\n".join([fmt % row for row in rows]))

    w(iwrite, "\n".join(lines))


def putmodel2_luminosities(tlumx: np.ndarray) -> np.ndarray:
    """A copy of the luminosities, taken to be solar if all are at most 1e20 and then converted to erg/s (Fortran
    lines 90–107, TLUMXO).

    Parameters
    ----------
    tlumx : np.ndarray, shape: `(9,)`, dtype: ``float64``
        The luminosities TLUMX(1..8), index 0 unused (1..7 read); not changed.

    Returns
    -------
    np.ndarray
        The copy, converted where they were solar.

    """
    tlumxo = tlumx.copy()
    cccmax = max(tlumx[1], tlumx[2], tlumx[3], tlumx[4], tlumx[5],
                 abs(tlumx[6]), tlumx[7])
    if cccmax <= 1.0e20:
        for j in range(1, 8):
            tlumxo[j] = tlumx[j] * constants_mod.clsun
    return tlumxo
