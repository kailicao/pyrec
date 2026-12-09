"""Python version of eq2mod.f (YREC 7be4133): a change of specific angular
momentum on the even grid, mapped back onto the model's points."""

import numpy as np

from pyrec.support import accel
from pyrec._translated.rotation import egrid_mod
from pyrec._translated.utilities import splin_mod
from pyrec._translated.utilities.osplin import osplin


def eq2mod(dj: np.ndarray, ej: np.ndarray, hs2: np.ndarray, ibeg: int, iend: int, lcz: np.ndarray, m: int, sumdj: float,
           hjm: np.ndarray) -> None:
    """Interpolate Delta j / j from the even grid back to the model points
    of the region ibeg..iend (extended to the edges of convection zones it
    touches), apply it to hjm, and rescale the region so that its angular
    momentum changes by exactly sumdj.

    Translates: eq2mod.f#EQ2MOD (7be4133)

    Arguments: dj, ej, the change and the angular momentum on the even
    grid; hs2, the shell masses; ibeg, iend, the region; lcz, the
    convective flags; m, the number of shells; sumdj, the total change;
    hjm, the specific angular momentum, changed in place.

    Returns nothing.

    """

    chi = egrid_mod.chi
    echi = egrid_mod.echi
    ntot = egrid_mod.ntot
    xval = splin_mod.xval
    yval = splin_mod.yval
    xtab = splin_mod.xtab
    ytab = splin_mod.ytab

    # Extend the region over the convection zones adjoining its ends
    # (Fortran lines 57–86).
    if ibeg == 1:
        i0 = ibeg
    else:
        i0 = 1
        for i in range(ibeg - 1, 0, -1):
            if not lcz[i]:
                i0 = i + 1
                break  # label 10

    if iend == m:
        i1 = iend
    else:
        i1 = m
        for i in range(iend + 1, m + 1):
            if not lcz[i]:
                i1 = i - 1
                break  # label 20

    # Interpolate y = dj/ej from the even grid to the model points
    # (Fortran lines 87–96).
    nmod = iend - ibeg + 1
    xval[1:nmod + 1] = chi[1:nmod + 1]
    xtab[1:ntot + 1] = echi[1:ntot + 1]
    ytab[1:ntot + 1] = dj[1:ntot + 1] / ej[1:ntot + 1]
    osplin(xval, yval, xtab, ytab, ntot, nmod)

    # Apply it; the extended convective shells take the edge values.
    # Question (see the page): this assumes those zones rotate as solid
    # bodies already (Fortran lines 97–119).
    apply = _apply_nb if accel.USE_NUMBA else _apply
    sumjmod, sumdjmod = apply(i0, ibeg, iend, i1, nmod, hjm, hs2, yval)

    # Rescale to conserve angular momentum (Fortran lines 120–136).
    test = abs(sumdjmod - sumdj)
    val = 1.0e-5 * abs(sumdj)
    if test > val:
        ratio = (sumjmod + sumdj) / (sumjmod + sumdjmod)
        hjm[i0:i1 + 1] = hjm[i0:i1 + 1] * ratio


def _apply(i0: int, ibeg: int, iend: int, i1: int, nmod: int, hjm: np.ndarray, hs2: np.ndarray,
           yval: np.ndarray) -> tuple[float, float]:
    """The change applied to the specific angular momentum of shells i0..i1, with the sums of j and of its change
    over mass (Fortran lines 97–119); compiled as `_apply_nb`. Returns (sumjmod, sumdjmod)."""
    sumjmod = 0.0
    sumdjmod = 0.0
    if i0 < ibeg:
        for i in range(i0, ibeg):
            sumjmod = sumjmod + hjm[i] * hs2[i]
            sumdjmod = sumdjmod + yval[1] * hjm[i] * hs2[i]
            hjm[i] = hjm[i] * (1.0 + yval[1])
    for i in range(ibeg, iend + 1):
        ii = i - ibeg + 1
        sumjmod = sumjmod + hjm[i] * hs2[i]
        sumdjmod = sumdjmod + yval[ii] * hjm[i] * hs2[i]
        hjm[i] = hjm[i] * (1.0 + yval[ii])
    if i1 > iend:
        for i in range(iend + 1, i1 + 1):
            sumjmod = sumjmod + hjm[i] * hs2[i]
            sumdjmod = sumdjmod + yval[nmod] * hjm[i] * hs2[i]
            hjm[i] = hjm[i] * (1.0 + yval[nmod])
    return sumjmod, sumdjmod


# The kernel (accel.py): the same statements, compiled.
_apply_nb = accel.njit(_apply)
