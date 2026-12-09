"""Python version of checkc.f (YREC 7be4133): the composition checked after
rotational mixing, and the mean molecular weight recomputed."""

import numpy as np

from pyrec._translated.convection import comp2_mod
from pyrec._translated.convection import comp_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.rotation import mdphy_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod

# DATA ATOMWT: H, 4He, Z (as carbon), 3He; index 0 unused.
ATOMWT = (None, 1.007825, 4.002603, 12.0, 3.01603)


def checkc(hcomp: np.ndarray, it: int, lprt: bool, m: int, dt: float, iredo: int, lok: bool,
           lredo: bool) -> tuple[float, int, bool, bool]:
    """Check abundances after a step of rotational mixing: repair tiny
    anomalies, halve the time step otherwise (stop after 3 cuts), and
    recompute the mean molecular weight AMUM of a fully ionized gas.

    Translates: checkc.f#CHECKC (7be4133)

    Arguments: hcomp[species, shell] (changed in place where repaired); it,
    the iteration on the diffusion coefficients; lprt, print the largest
    change at the last iteration; m, the number of shells; dt, the time
    step; iredo, the number of cuts so far; lok, lredo.

    Returns (dt, iredo, lok, lredo): dt halved, iredo increased and
    lok = False, lredo = True after an anomaly that is not repaired.

    """

    hcompp = oldmod_mod.hcompp

    # X, Y and 3He on every iteration (species 5-11 are mixed after
    # SECULR's iteration loop) (Fortran lines 98–141).
    jend = 4
    lredo = False
    # The loops below act only on an abundance outside [0, 1]: where the three rows hold none, they are skipped
    # (one test on the rows at once).
    rows = hcomp[1:5, 2:m]
    anomaly = m > 2 and bool(((rows < 0.0) | (rows > 1.0))[(0, 1, 3), :].any())
    for j in range(1, jend + 1 if anomaly else 1):  # label 20
        if j == 3:  # Z is not diffused as a unit.
            continue
        for i in range(2, m):  # label 10
            if hcomp[j, i] < 0.0 or hcomp[j, i] > 1.0:
                # Question (see the page): the threshold is relative to the
                # surface value, which may be zero.
                if abs(hcomp[j, i]) < 1.0e-5 * hcomp[j, m]:
                    # Never true in this loop (unused?, as in the Fortran).
                    if i == 1 or i == m:
                        hcomp[j, i] = 0.0
                    else:
                        hcomp[j, i] = max(0.0, 0.5 * (hcomp[j, i + 1]
                                                      + hcomp[j, i - 1]))
                    continue
                iredo = iredo + 1
                if iredo > 3:
                    msg = (" " + ">" * 78 + "\n ERROR IN SR CHECKC\n"
                           f" ANOMALOUS COMP NUMBER{j:2d} IN ZONE{i:5d}"
                           f" ABUNDANCE {hcomp[j, i]:12.3E}\n"
                           " 3 ATTEMPTS AT TIMESTEP CUTTING FAILED\n"
                           "RUN STOPPED")  # format 1010
                    print(msg)
                    iounits_mod.write(iounits_mod.ishort, msg)
                    raise SystemExit(1)    # STOP 1, the run-time error code
                lredo = True
                lok = False
                dt = 0.5 * dt
                msg = (" ERROR IN SR CHECKC\n"
                       f" TIMESTEP CUT NUMBER {iredo:2d}"
                       f" DUE TO ANOMALOUS COMP NUMBER{j:2d} IN ZONE{i:5d}"
                       f" ABUNDANCE {hcomp[j, i]:12.3E}")  # format 1015
                print(msg)
                iounits_mod.write(iounits_mod.ishort, msg)
                # GOTO 100: the end, without recomputing mu.
                return dt, iredo, lok, lredo

    # The largest fractional change over the step (Fortran lines 142–166).
    if it == nmlpar_mod.itdif2 and lprt:
        delc = 0.0
        icmax = 0
        jcmax = 0
        for j in range(1, jend + 1):  # label 40
            if j == 3:
                continue
            cminchk = max(1.0e-6 * hcomp[j, m], 1.0e-20)
            for i in range(1, m + 1):  # label 30
                if hcompp[j, i] < cminchk:
                    continue
                dcomp = (hcomp[j, i] - hcompp[j, i]) / hcompp[j, i]
                if abs(dcomp) > abs(delc):
                    delc = dcomp
                    icmax = i
                    jcmax = j
        print(f" MAX FRAC.COMP.CHANGE{delc:12.3E} SPECIES{jcmax:2d}"
              f" AT PT.{icmax:5d}")  # format 50
        if nmlpar_mod.lexcom:
            print(f"     NEW SURFACE LI{hcomp[14, m]:14.4E}"
                  f"OLD VALUE{hcompp[14, m]:14.4E}")  # format 60

    # Mean molecular weight of a fully ionized gas (Fortran lines 170–184).
    # Label 90's loop on the whole arrays: the same operations in the same order on each shell.
    if it > 1 and m >= 1:
        n = slice(1, m + 1)
        a1, a2, a3, a4 = float(ATOMWT[1]), float(ATOMWT[2]), float(ATOMWT[3]), float(ATOMWT[4])
        dfx1 = hcomp[1, n] - comp_mod.xenv
        dfx2 = hcomp[2, n] - comp2_mod.yenv
        dfx3 = hcomp[3, n] - comp_mod.zenv
        dfx4 = hcomp[4, n] - comp2_mod.y3env
        temp = comp_mod.amuenv + dfx1 / a1 + dfx2 / a2 + dfx3 / a3 + dfx4 / a4
        with np.errstate(all="ignore"):                  # a zero sum gives inf or NaN, as in the Fortran
            amu2 = 1.0 / temp
            temp = hcomp[1, n] / a1 + 2.0 * (hcomp[4, n] / a4 + hcomp[2, n] / a2) + 0.5 * hcomp[3, n]
            emu2 = 1.0 / temp
            mdphy_mod.amum[n] = amu2 * emu2 / (amu2 + emu2)

    return dt, iredo, lok, lredo
