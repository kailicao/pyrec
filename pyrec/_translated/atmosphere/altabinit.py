"""Python version of altabinit.f (YREC 7be4133): checks the Allard
atmosphere table just read by ALFILEIN and derives the limits ALSURFP
needs."""

import sys

from pyrec._translated.atmosphere import alatm01_mod
from pyrec._translated.atmosphere import alatm02_mod
from pyrec._translated.atmosphere import alatm05_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.atmosphere.alprint import alprint


def altabinit() -> None:
    """Set the table's range in log Teff (ALATM05_MOD: its own ends;
    ALATM02_MOD: one row's width beyond them), each row's first and last
    valid column in log g and its allowed range of log g, and the extremes
    GLXmin, GLXmax; then check the table, and stop the run (after ALPRINT)
    if it is bad.

    Translates: altabinit.f#ALTABINIT (7be4133)

    No arguments; nothing is returned.

    """

    a1 = alatm01_mod
    a2 = alatm02_mod
    a5 = alatm05_mod
    ishort = iounits_mod.ishort
    w = iounits_mod.write
    nteff = a1.nteff
    ngl = a1.ngl

    # The range in log Teff (Fortran lines 58–64).
    a5.al_tefflmin = a1.teffls[1]
    a5.al_tefflmax = a1.teffls[nteff]
    a2.tefflmin = a1.teffls[1] - (a1.teffls[2] - a1.teffls[1])
    a2.tefflmax = a1.teffls[nteff] + (a1.teffls[nteff] - a1.teffls[nteff - 1])

    # The first and last valid entries (above -998) of each row (Fortran
    # lines 66–84). Suspected bug (see the page): a row with none keeps its
    # earlier values (0 at first), and the loop below then reads GLs out of
    # bounds (here gls[0] and, through index -1, the array's last element).
    for i in range(1, nteff + 1):
        for j in range(1, ngl + 1):
            if a1.pls[i, j] > -998.0:
                a2.iglmin[i] = j
                break
        # label 100
        for j in range(ngl, 0, -1):
            if a1.pls[i, j] > -998.0:
                a2.iglmax[i] = j
                break
        # label 110

    # The allowed range of log g in each row, and over all rows (Fortran
    # lines 86–99).
    a2.glxmin = 999.0
    a2.glxmax = -999.0
    for i in range(1, nteff + 1):
        j1 = a2.iglmin[i]
        j2 = a2.iglmax[i]
        # Question (see the page): four column widths below, one above.
        a2.glmin[i] = a1.gls[j1] - 4.0 * (a1.gls[j1 + 1] - a1.gls[j1])
        if a2.glmin[i] < a2.glxmin:
            a2.glxmin = a2.glmin[i]
        a2.glmax[i] = a1.gls[j2] + (a1.gls[j2] - a1.gls[j2 - 1])
        if a2.glmax[i] > a2.glxmax:
            a2.glxmax = a2.glmax[i]

    # (a) No invalid entry inside a row's valid range; only PLs is checked
    # (Fortran lines 101–116).
    lbadtable = False
    for i in range(1, nteff + 1):
        j1 = a2.iglmin[i]
        j2 = a2.iglmax[i]
        for j in range(j1, j2 + 1):
            if a1.pls[i, j] < -998.0:
                lbadtable = True
                w(ishort, "ALTABINIT: Bad input Allard Table: TEFF, GL: "
                          f"{10.0 ** a1.teffls[i]:#5.0f}{a1.gls[j]:7.2f}")  # 900

    # (b) At least 4 rows and 4 valid entries per row (Fortran lines
    # 118–135).
    if nteff < 4:
        lbadtable = True
        # Suspected bug (see the page): FORMAT 910, (A,I3), has one A for
        # two strings; the Fortran stops here with a run-time format error, the record not written, status 2.
        print("Fortran runtime error: ALTABINIT's FORMAT 910 expects an integer, got a string (fewer than 4 rows in "
              "the Allard table)", file=sys.stderr)
        raise SystemExit(2)
    for i in range(1, nteff + 1):
        j1 = a2.iglmin[i]
        j2 = a2.iglmax[i]
        if (j2 - j1 + 1) < 4:
            lbadtable = True
            w(ishort, "ALTABINIT: Bad input Allard Table: "
                      "Row with less that 4 elements: i,#,Teff,GLMin,GLmax: "
                      f"{i:4d}{j2 - j1 + 1:4d}  "
                      f"{10.0 ** a1.teffls[i]:7.2f}{a2.glmin[i]:7.2f}"
                      f"{a2.glmax[i]:7.2f}")  # 920

    # Fortran lines 137–139.
    if not lbadtable:
        return

    # label 9999: error exit (Fortran lines 141–150).
    for unit_write in (print, lambda text: w(ishort, text)):
        unit_write("")
        unit_write(" ******** ALTABINIT: Program Terminated ********")
        unit_write("")
    alprint()
    raise SystemExit(3)    # STOP 3, the input-error code
