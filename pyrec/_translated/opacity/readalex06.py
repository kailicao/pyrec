"""Python version of readalex06.f (YREC 7be4133): reads the Ferguson et
al. (2005) low-temperature opacity tables ("Alexander 2006").

Functions
---------
readalex06 : Read the 143 tables (plain Python: file I/O; called once at setup; on the NPY path from their binary
    copy, npyio).
_read_tables : The tables' parsing (Fortran lines 54–133).
_fields, _read_header, _read_table : A record's fixed-format fields; a table's X and Z; a table's rows.
_fmt15 : FORMAT 15, the message of a mismatch of X or Z.

"""

import numpy as np

from pyrec._translated.opacity import alot06_mod
from pyrec._translated.opacity import alot06all_mod
from pyrec._translated.opacity import galot06_mod
from pyrec._translated.io import iounits_mod
from pyrec.support import npyio

NUMX = 9  # The tables' X values (PARAMETER).
NUMZ = 16  # Their Z values.
NUMT = 85  # Their temperatures.
NUMD = 19  # Their values of log R.
TABLE_VERSION = 1  # The binary copy's version (npyio.cached_table): raised when _read_tables changes.


def _fields(line: str, widths: list, start: int = 0) -> list:
    """Split a fixed-format record into floats (a blank field reads as 0,
    as in Fortran); a negative width is a field skipped (nX)."""

    out, pos = [], start
    for w in widths:
        if w < 0:  # nX: skipped, not read (the 7X before Z holds ' and Z=')
            pos -= w
            continue
        text = line[pos:pos + w].strip()
        out.append(iounits_mod.fortran_real(text))
        pos += w
    return out


def _read_header(unit: int) -> tuple[float, float]:
    """FORMAT 10, (30X,F9.6,7X,F9.6//): X and Z, then two records skipped."""

    xx, zz = _fields(iounits_mod.read(unit), [9, -7, 9], start=30)
    iounits_mod.read(unit)
    iounits_mod.read(unit)
    return xx, zz


def _read_table(unit: int, jj: int) -> None:
    """Check the log R row (only its first 16 values) and read the NUMT
    rows of table JJ, in descending order of log T, checking each log T."""

    g = galot06_mod

    # The log R row, FORMAT 20, (6X,19F7.3) (Fortran lines 71–81 and
    # 113–120).
    r0grtab = np.zeros(NUMD + 1)
    r0grtab[1:] = _fields(iounits_mod.read(unit), [7] * NUMD, start=6)
    # Question (see the page): only 16 of the 19 densities are checked.
    for kk in range(1, 17):
        if r0grtab[kk] != g.r0gr06[kk]:
            print(f" ERROR IN ALEXANDER OPACITY TABLES:\n"
                  f" EXPECTED AND ACTUAL R{kk:3d}{g.r0gr06[kk]:7.3f}"
                  f"{r0grtab[kk]:7.3f} RUN STOPPED")
            raise SystemExit(3)    # STOP 3, the input-error code

    # Opacity at each log T, FORMAT 30, (F5.3,1X,19F7.3) (Fortran lines
    # 82–95 and 121–131).
    for j in range(NUMT, 0, -1):
        vals = _fields(iounits_mod.read(unit), [5, -1] + [7] * NUMD)
        t = vals[0]
        alot06all_mod.captalex06[jj, j, 1:NUMD + 1] = vals[1:]
        if t != g.tgr06[j]:
            print(f" ERROR IN ALEXANDER OPACITY TABLES:\n"
                  f" EXPECTED AND ACTUAL T{j:3d}{g.tgr06[j]:7.3f}{t:7.3f}"
                  f" RUN STOPPED")
            raise SystemExit(3)    # STOP 3, the input-error code


def _fmt15(xexp: float, xx: float, zexp: float, zz: float) -> str:
    """FORMAT 15, the message of a mismatch of X or Z."""

    return (" ERROR IN ALEXANDER OPACITY TABLES:\n"
            f" EXPECTED AND ACTUAL X,Z{xexp:7.2f}{xx:7.2f}{zexp:7.2f}"
            f"{zz:7.2f} RUN STOPPED")


def _read_tables(falex06: str) -> None:
    """Open the file, read the 143 tables into alot06all_mod.captalex06 with their checks, and close it (Fortran
    lines 54–133): the text path's parsing, and the NPY path's when the binary copy is missing.

    Parameters
    ----------
    falex06 : str
        The tables' file.

    """
    g = galot06_mod
    unit = iounits_mod.ialex06

    # Open the file (Fortran line 54).
    # Suspected bug (see the page): opened without STATUS='OLD'.
    iounits_mod.open(unit, falex06)

    # The eight X values below 1-Z, each with all 16 values of Z (Fortran
    # lines 55–97).
    for i in range(1, NUMX):
        for ii in range(1, NUMZ + 1):
            xx, zz = _read_header(unit)
            if xx != g.xxg06[i] or zz != g.zzg06[ii]:
                print(_fmt15(g.xxg06[i], xx, g.zzg06[ii], zz))
                # Suspected bug (see the page): the STOP here is commented
                # out.
            jj = (i - 1) * NUMZ + ii
            _read_table(unit, jj)

    # The final tables, at X = 1-Z; none for Z = 0.1 (read at X = 0.9)
    # (Fortran lines 98–133).
    for ii in range(1, NUMZ):
        xx, zz = _read_header(unit)
        xtest = 1.0 - g.zzg06[ii]
        if xx != xtest or zz != g.zzg06[ii]:
            print(_fmt15(xtest, xx, g.zzg06[ii], zz))
            raise SystemExit(3)    # STOP 3, the input-error code
        jj = (NUMX - 1) * NUMZ + ii
        _read_table(unit, jj)
    iounits_mod.close(unit)



def readalex06(falex06: str) -> None:
    """Read all 143 compositions of the low-temperature opacity tables into
    alot06all_mod.captalex06, checking each table's X, Z, log R and log T
    against the grids of galot06_mod, then set alot06_mod.capalex06 to the
    first table (X = 0, Z = 0).

    Translates: readalex06.f#READALEX06 (7be4133)

    Parameters
    ----------
    falex06 : str
        The tables' file (opened on unit IALEX06).

    Notes
    -----
    The tables are stored in alot06all_mod (CAPTALEX06) and alot06_mod (CAPALEX06).

    """

    g = galot06_mod

    # Read the tables (Fortran lines 54–133); on the NPY path, from their binary copy when there is one (npyio; not
    # in the Fortran).
    npyio.cached_table("readalex06", TABLE_VERSION, [falex06], {"captalex06": (alot06all_mod, "captalex06")},
                       lambda: _read_tables(falex06), inputs=(g.xxg06, g.zzg06, g.r0gr06, g.tgr06))

    # Initialize the fixed (X, Z) table (Fortran lines 134–139).
    for i in range(1, NUMT + 1):
        for j in range(1, NUMD + 1):
            alot06_mod.capalex06[i, j] = alot06all_mod.captalex06[1, i, j]
