"""Python version of readcoeos06.f (YREC 7be4133): reads the OPAL 2006 equation-of-state tables.

Functions
---------
readcoeos06 : Read the tables from unit IOPALE into aeos06_mod and eos06misc_mod (plain Python: it runs once, at
    setup, through formatted I/O; on the NPY path from the tables' binary copy, npyio).
_read_tables : The tables' parsing (Fortran lines 96–134).
_table_targets : What the parsing fills (the binary copy's arrays).

`_e0p` writes Fortran's 0P Ew.d field as gfortran does; `_fields` splits a fixed-format record into numbers;
`_row_fields` does so for the tables' rows (format ROW_WIDTHS), faster.

Module variables
----------------
moles, xin, tmass, amu_m, alogne, rhogr, frac, alogr, icycuse : SAVE'd locals, the tables' side quantities.
itimeco, j : The first-call flag, and a DO index whose leftover value the Fortran reads later.

"""

import math
import sys

import numpy as np

from pyrec._translated.eos import aeos06_mod
from pyrec._translated.eos import eeeos06_mod
from pyrec._translated.eos import eos06misc_mod
from pyrec._translated.io import iounits_mod
from pyrec.support import npyio

# PARAMETER (mx=5, mv=10, nr=169, nt=197): the table's dimensions.
MX = 5
MV = 10
NR = 169
NT = 197
EMPTY_VALUE = 1.0e35       # The tables' fill before reading: the empty region keeps it (Fortran lines 79–93).
FIRST_CALL_DONE = 12345678  # itimeco after the first call (Fortran lines 79 and 92).
TABLE_VERSION = 1          # the binary copy's version (npyio.cached_table): raised when _read_tables changes
ROW_WIDTHS = [11, -1, 6, 11, 13, 13, 11, 11, 10, 10, 10, 10, 10]  # a table row's fields (Fortran lines 125–126)

# Locals kept between calls (SAVE), formerly in part COMMON/EEEEOS06/.
moles = np.zeros(MX + 1)
xin = np.zeros(MX + 1)
tmass = np.zeros(MX + 1)
amu_m = np.zeros((NR + 1, NT + 1))
alogne = np.zeros((NR + 1, NT + 1))
rhogr = np.zeros((MX + 1, NR + 1))
frac = np.zeros((MX + 1, 7))
alogr = np.zeros((NR + 1, NT + 1))
icycuse = np.zeros((MX + 1, NR + 1), dtype=int)
itimeco = 0
j = 0     # saved: the leftover index used in alogne[jcs, j] below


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


def _fields(line: str, widths: list, start: int = 0, ints: tuple = ()) -> list:
    """Split a fixed-format record into numbers (a blank field reads as 0,
    as in Fortran); the fields numbered in ints are integers. A negative
    width is a skip (Fortran's nX): its text is not read.

    """

    out, pos = [], start
    for n, w in enumerate(widths):
        if w < 0:
            pos -= w
            continue
        text = line[pos:pos + w].strip()
        if n in ints:
            out.append(int(text) if text else 0)
        else:
            out.append(iounits_mod.fortran_real(text))
        pos += w
    return out


def _row_slices(widths: list) -> list:
    """The slices of a fixed-format record's fields (a negative width is a skip)."""
    out, pos = [], 0
    for w in widths:
        if w > 0:
            out.append(slice(pos, pos + w))
        pos += abs(w)
    return out


_ROW_SLICES = _row_slices(ROW_WIDTHS)


def _row_fields(line: str) -> list:
    """_fields(line, ROW_WIDTHS), faster (the table's 120,825 rows: 0.57 s against 0.33 s; the same values, checked):
    the slices are computed once, and float() reads a field with its blanks; only a blank field, a D
    exponent, or another of Fortran's forms takes iounits_mod.fortran_real."""
    out = []
    for s in _ROW_SLICES:
        text = line[s]
        try:
            out.append(float(text))
        except ValueError:
            out.append(iounits_mod.fortran_real(text))
    return out


def _read_tables(iopale: int, ishort: int) -> None:
    """Read the five compositions' tables from unit IOPALE (Fortran lines 96–134): the text path's parsing, and the
    NPY path's when the binary copy is missing.

    Parameters
    ----------
    iopale : int
        The tables' unit (opened in parmin).
    ishort : int
        The .short file's unit (the messages before a stop).

    """
    a = aeos06_mod
    e = eos06misc_mod
    for midx in range(1, MX + 1):

        # The composition's header (Fortran lines 99–103).
        a.midx = midx
        xin[midx], e.zz[midx], moles[midx], tmass[midx] = _fields(
            iounits_mod.read(iopale), [6, -3, 12, -11, 10, -17, 10],
            start=3)
        frac[midx, 1:7] = _fields(
            iounits_mod.read(iopale),
            [14, -4, 14, -3, 11, -3, 11, -3, 11, -4, 11], start=21)
        iounits_mod.read(iopale)

        for jcs in range(1, NR + 1):

            # The density's header (Fortran lines 105–118).
            numtot, icycuse[midx, jcs], dum, dum, rhogr[midx, jcs] = \
                _fields(iounits_mod.read(iopale), [5, 5, 12, 12, -17, 15],
                        ints=(0, 1))
            if numtot != jcs:
                iounits_mod.write(
                    ishort, f" OEOS06 Data file incorrect: numtot,jcs= "
                    f"{numtot:5d}{jcs:5d}")
                raise SystemExit
            iounits_mod.read(iopale)
            iounits_mod.read(iopale)
            if icycuse[midx, jcs] < e.nta[jcs]:
                # Suspected bug (see the page): "OEOS96" for the 2006
                # tables.
                iounits_mod.write(
                    ishort, f"Problem with OEOS96 data files: X="
                    f"{xin[midx]:6.4f} density={_e0p(rhogr[midx, jcs], 14, 4)}")
                raise SystemExit

            # The rows, the temperatures beyond nta skipped (Fortran lines
            # 119–131).
            for i in range(1, icycuse[midx, jcs] + 1):
                if i > e.nta[jcs]:
                    iounits_mod.read(iopale)
                    continue                      # go to 4
                vals = _row_fields(iounits_mod.read(iopale))
                a.t6list[jcs, i] = vals[0]
                amu_m[jcs, i] = vals[1]
                # Suspected bug (see the page): j, not i (j is left over).
                alogne[jcs, j] = vals[2]
                for iv in range(1, 10):
                    a.xz[midx, e.index[iv], i, jcs] = vals[2 + iv]
            iounits_mod.read(iopale)
            iounits_mod.read(iopale)
            iounits_mod.read(iopale)
        iounits_mod.read(iopale)
    a.midx = MX + 1         # the value the Fortran's DO leaves in the module


def _table_targets() -> dict:
    """What _read_tables fills, for the binary copy (npyio.cached_table): {name: (module, attribute)}."""
    here = sys.modules[__name__]
    targets = {"xz": (aeos06_mod, "xz"), "t6list": (aeos06_mod, "t6list"), "midx": (aeos06_mod, "midx"),
               "zz": (eos06misc_mod, "zz")}
    for name in ("xin", "moles", "tmass", "frac", "rhogr", "icycuse", "amu_m", "alogne"):
        targets[name] = (here, name)
    return targets


def readcoeos06() -> None:
    """Read the OPAL 2006 EOS tables (five hydrogen abundances) from unit IOPALE.

    The tables go to aeos06_mod (xz, t6list, and the grids t6a, rho with their inverse spacings dfs, dfsr, dfsx)
    and eos06misc_mod (zz); on the first call, xz is filled with EMPTY_VALUE and eos06misc_mod.eos set to 1.

    Translates: readcoeos06.f#READCOEOS06 (7be4133)

    Notes
    -----
    No arguments; nothing is returned. Sets the module variables named above and this file's SAVE'd locals.

    """

    global itimeco, j
    a = aeos06_mod
    e = eos06misc_mod
    iopale = iounits_mod.iopale
    ishort = iounits_mod.ishort

    # On the first call, fill the tables with 1e35 and EOS with 1
    # (Fortran lines 79–93).
    if itimeco != FIRST_CALL_DONE:
        # The four DO loops as one slice: the same elements (indices from 1), 1.66 million scalar stores in Python
        # otherwise (about 0.4 s).
        a.xz[1:MX + 1, 1:MV + 1, 1:NT + 1, 1:NR + 1] = EMPTY_VALUE
        for j in range(1, MV + 1):
            e.eos[j] = 1.0
        j = MV + 1          # the value a Fortran DO leaves
        itimeco = FIRST_CALL_DONE

    # Close unit 2, which nothing opens (Fortran line 95).
    iounits_mod.close(2)

    # Read the tables (the file is opened in parmin) (Fortran lines 96–134); on the NPY path, from their binary
    # copy when there is one (npyio; not in the Fortran).
    npyio.cached_table("readcoeos06", TABLE_VERSION, [iounits_mod.file_name(iopale)], _table_targets(),
                       lambda: _read_tables(iopale, ishort), inputs=(e.nta, e.index, np.array([j])))

    # The grids and their inverse spacings (Fortran lines 136–160).
    for i in range(1, NT + 1):
        if a.t6list[1, i] == 0.0:
            iounits_mod.write(
                ishort, f"READCOEOS06: Error:{i:4d}-th T6 value is zero")
            raise SystemExit
        a.t6a[i] = a.t6list[1, i]
    for i in range(2, NT + 1):
        a.dfs[i] = 1.0 / (a.t6a[i] - a.t6a[i - 1])
    a.rho[1] = rhogr[1, 1]
    for i in range(2, NR + 1):
        a.rho[i] = rhogr[1, i]
        a.dfsr[i] = 1.0 / (a.rho[i] - a.rho[i - 1])
    for i in range(2, MX + 1):
        a.dfsx[i] = 1.0 / (eeeos06_mod.xx[i] - eeeos06_mod.xx[i - 1])
    iounits_mod.close(iopale)
