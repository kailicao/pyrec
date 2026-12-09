"""Python version of dburn.f (YREC 7be4133): deuterium burning over a
step in one shell or one mixed zone.

Functions
---------
dburn_means : The region's mass, start and end rates, and X, D, 3He: one shell's, or a zone's mass-weighted means.
dburn_substeps : D burned in substeps with the rate rising linearly over the step.
dburn : The new H, 3He and D (the routine; its Numba kernel when accel.USE_NUMBA).
kernel_args : The module variables the kernel takes, in its order.

The kernel `_dburn_nb` is also called by mix.py's deuterium chain (`_mix_dburn_nb`).

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.network import deuter_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def dburn_means(ibegin: int, iend: int, hs2: np.ndarray, hcompp: np.ndarray, drate: np.ndarray,
                drate0: np.ndarray) -> tuple:
    """Means over the region: one shell's values, or mass-weighted means over a zone (Fortran lines 43–74).

    Parameters
    ----------
    ibegin, iend : int
        The region's first and last shells.
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    hcompp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        oldmod_mod.hcompp.
    drate, drate0 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        deuter_mod's end-of-step and start-of-step rates.

    Returns
    -------
    summ, rate0, rate1, x, xh2, xhe3 : float
        The region's mass, its start and end rates, and its X, D, and 3He.

    """
    if ibegin == iend:
        return (hs2[ibegin], drate0[ibegin], drate[ibegin], hcompp[1, ibegin], hcompp[12, ibegin],
                hcompp[4, ibegin])
    summ = 0.0
    sumr0 = 0.0
    sumr1 = 0.0
    x = 0.0
    xh2 = 0.0
    xhe3 = 0.0
    for i in range(ibegin, iend + 1):
        summ = summ + hs2[i]
        sumr0 = sumr0 + hs2[i] * drate0[i]
        sumr1 = sumr1 + hs2[i] * drate[i]
        x = x + hcompp[1, i] * hs2[i]
        xh2 = xh2 + hcompp[12, i] * hs2[i]
        xhe3 = xhe3 + hcompp[4, i] * hs2[i]
    return summ, sumr0 / summ, sumr1 / summ, x / summ, xh2 / summ, xhe3 / summ


def dburn_substeps(rate0: float, rate1: float, dt: float, xh2: float) -> tuple:
    """Burn D in substeps, the rate rising linearly from rate0 to rate1 (Fortran lines 93–104).

    Parameters
    ----------
    rate0, rate1 : float
        The rates at the start and the end of the step (per Gyr).
    dt : float
        The step (Gyr).
    xh2 : float
        D at the start.

    Returns
    -------
    xh2no : float
        D at the end.
    istep : int
        The number of substeps.
    fstep, tstep, delrate : float
        ISTEP as a double, the substep, and the rate's rise per substep.

    """
    rate = max(rate0, rate1)
    istep = int(rate * dt / 0.1) + 1
    fstep = float(istep)
    tstep = dt / fstep
    r0 = rate0
    delrate = (rate1 - rate0) / fstep
    xh2no = xh2
    for _ in range(1, istep + 1):
        rate = r0 + 0.5 * delrate
        xh2no = xh2no * math.exp(-2.0 * rate * tstep)
        r0 = r0 + delrate
    return xh2no, istep, fstep, tstep, delrate


_dburn_means_nb = accel.njit(dburn_means, _nrt=False)
_dburn_substeps_nb = accel.njit(dburn_substeps, _nrt=False)


def dburn(ibegin: int, iend: int, m: int, hs2: np.ndarray, hcomp: np.ndarray, dt: float) -> None:
    """Burn deuterium over the step in shells ibegin..iend (one shell, or a
    zone mixed to its mass-weighted means), with the rate rising linearly
    from its start-of-step to its end-of-step value in substeps; update H
    and 3He, and at the surface with accretion burn the accreted D too.

    Translates: dburn.f#DBURN (7be4133)

    Arguments: ibegin, iend, the shells; m, the number of shells; hs2, the
    shell masses; hcomp[species, shell], changed in place (species 1, 4,
    12: H, 3He, D); dt, the step (Gyr).

    Returns nothing.

    """

    if accel.USE_NUMBA:
        _dburn_nb(ibegin, iend, m, hs2, hcomp, dt, *kernel_args())
        return
    _dburn_body(ibegin, iend, m, hs2, hcomp, dt, *kernel_args())


def kernel_args() -> tuple:
    """The module variables `_dburn_nb` (and `_dburn_body`) take after the routine's arguments, in their order.

    Returns
    -------
    tuple
        oldmod_mod.hcompp, deuter_mod.drate, drate0 (arrays), deuter_mod.fmassacc (float), nmlpar_mod.compacc
        (array), lmdot (bool), dmdt0 (float).

    """
    nml = nmlpar_mod
    return (oldmod_mod.hcompp, deuter_mod.drate, deuter_mod.drate0, deuter_mod.fmassacc, nml.compacc,
            bool(nml.lmdot), nml.dmdt0)


def _dburn_body(ibegin: int, iend: int, m: int, hs2: np.ndarray, hcomp: np.ndarray, dt: float, hcompp: np.ndarray,
                drate: np.ndarray, drate0: np.ndarray, fmassacc: float, compacc: np.ndarray, lmdot: bool,
                dmdt0: float) -> None:
    """dburn's body, plain (its kernel `_dburn_nb` is a copy calling the utilities' kernels).

    Parameters
    ----------
    ibegin, iend, m : int
        The region's first and last shells; the number of shells.
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The abundances; H, 3He, and D set in place over the region.
    dt : float
        The step (Gyr).
    hcompp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        oldmod_mod.hcompp.
    drate, drate0 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        deuter_mod's rates.
    fmassacc : float
        deuter_mod.fmassacc, the mass accreted.
    compacc : np.ndarray, dtype: ``float64``
        nmlpar_mod.compacc, the accreted composition.
    lmdot : bool
        nmlpar_mod.lmdot.
    dmdt0 : float
        nmlpar_mod.dmdt0.

    """
    # Means over the region (Fortran lines 43–74).
    summ, rate0, rate1, x, xh2, xhe3 = dburn_means(ibegin, iend, hs2, hcompp, drate, drate0)

    # Too little deuterium (with the accreted D at the surface): zero it
    # and return (Fortran lines 75–85).
    if lmdot and iend == m and dmdt0 > 0.0:
        xh2test = (xh2 * summ + compacc[12] * fmassacc) / (summ + fmassacc)
    else:
        xh2test = xh2
    if xh2test < 1.0e-11:
        for i in range(ibegin, iend + 1):
            hcomp[12, i] = 0.0
        return  # label 9999

    # Burn in substeps, the rate rising linearly from rate0 to rate1
    # (Fortran lines 86–104).
    # Question (see the page): the comment says 0.5 in the natural log per
    # substep; the code limits rate*tstep to 0.1.
    # Question (see the page): the factor 2 in the exponent.
    xh2no, istep, fstep, tstep, delrate = dburn_substeps(rate0, rate1, dt, xh2)

    # With accretion, burn the accreted D too and take mass-weighted means;
    # without, the H and 3He bookkeeping alone (Fortran lines 105–139).
    # Suspected bug (see the page): unlike the test above, this branch does
    # not check dmdt0 > 0, so under mass loss it reads an fmassacc that MDOT
    # never set.
    if lmdot and iend == m:
        # Accreted matter: earlier accretion burns fully, new accretion is
        # exposed to half a substep (Fortran lines 114–125).
        r0 = rate0
        xh2nacc = compacc[12]
        xh2na = 0.0
        for _ in range(1, istep + 1):
            rate = r0 + 0.5 * delrate
            xh2na = xh2na * math.exp(-2.0 * rate * tstep)
            x2new = xh2nacc / fstep * math.exp(-rate * tstep)
            xh2na = xh2na + x2new
            r0 = r0 + delrate

        # Mass-weighted means of the original and the accreted matter
        # (Fortran lines 128–132).
        dxh2o = xh2no - xh2
        dxh2a = xh2na - compacc[12]
        xh2n = (xh2no * summ + xh2na * fmassacc) / (summ + fmassacc)
        xn = x + 0.5 * (dxh2o * summ + dxh2a * fmassacc) / (summ + fmassacc)
        xhe3n = xhe3 - 1.5 * (dxh2o * summ + dxh2a * fmassacc) / (summ + fmassacc)
    else:
        # Without accretion (Fortran lines 134–138).
        dxh2 = xh2no - xh2
        xh2n = xh2no
        xn = x + 0.5 * dxh2
        xhe3n = xhe3 - 1.5 * dxh2

    # The new H, 3He and D over the region (Fortran lines 146–150).
    for i in range(ibegin, iend + 1):
        hcomp[1, i] = xn
        hcomp[4, i] = xhe3n
        hcomp[12, i] = xh2n


@accel.njit(_nrt=False)
def _dburn_nb(ibegin: int, iend: int, m: int, hs2: np.ndarray, hcomp: np.ndarray, dt: float, hcompp: np.ndarray,
              drate: np.ndarray, drate0: np.ndarray, fmassacc: float, compacc: np.ndarray, lmdot: bool,
              dmdt0: float) -> None:
    """dburn's kernel: `_dburn_body`'s operations, compiled, calling the utilities' kernels.

    Parameters
    ----------
    ibegin, iend, m : int
        The region's first and last shells; the number of shells.
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The abundances; H, 3He, and D set in place over the region.
    dt : float
        The step (Gyr).
    hcompp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        oldmod_mod.hcompp.
    drate, drate0 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        deuter_mod's rates.
    fmassacc : float
        deuter_mod.fmassacc, the mass accreted.
    compacc : np.ndarray, dtype: ``float64``
        nmlpar_mod.compacc, the accreted composition.
    lmdot : bool
        nmlpar_mod.lmdot.
    dmdt0 : float
        nmlpar_mod.dmdt0.

    """
    # Means over the region (Fortran lines 43–74).
    summ, rate0, rate1, x, xh2, xhe3 = _dburn_means_nb(ibegin, iend, hs2, hcompp, drate, drate0)

    # Too little deuterium (with the accreted D at the surface): zero it
    # and return (Fortran lines 75–85).
    if lmdot and iend == m and dmdt0 > 0.0:
        xh2test = (xh2 * summ + compacc[12] * fmassacc) / (summ + fmassacc)
    else:
        xh2test = xh2
    if xh2test < 1.0e-11:
        for i in range(ibegin, iend + 1):
            hcomp[12, i] = 0.0
        return  # label 9999

    # Burn in substeps, the rate rising linearly from rate0 to rate1
    # (Fortran lines 86–104).
    # Question (see the page): the comment says 0.5 in the natural log per
    # substep; the code limits rate*tstep to 0.1.
    # Question (see the page): the factor 2 in the exponent.
    xh2no, istep, fstep, tstep, delrate = _dburn_substeps_nb(rate0, rate1, dt, xh2)

    # With accretion, burn the accreted D too and take mass-weighted means;
    # without, the H and 3He bookkeeping alone (Fortran lines 105–139).
    # Suspected bug (see the page): unlike the test above, this branch does
    # not check dmdt0 > 0, so under mass loss it reads an fmassacc that MDOT
    # never set.
    if lmdot and iend == m:
        # Accreted matter: earlier accretion burns fully, new accretion is
        # exposed to half a substep (Fortran lines 114–125).
        r0 = rate0
        xh2nacc = compacc[12]
        xh2na = 0.0
        for _ in range(1, istep + 1):
            rate = r0 + 0.5 * delrate
            xh2na = xh2na * math.exp(-2.0 * rate * tstep)
            x2new = xh2nacc / fstep * math.exp(-rate * tstep)
            xh2na = xh2na + x2new
            r0 = r0 + delrate

        # Mass-weighted means of the original and the accreted matter
        # (Fortran lines 128–132).
        dxh2o = xh2no - xh2
        dxh2a = xh2na - compacc[12]
        xh2n = (xh2no * summ + xh2na * fmassacc) / (summ + fmassacc)
        xn = x + 0.5 * (dxh2o * summ + dxh2a * fmassacc) / (summ + fmassacc)
        xhe3n = xhe3 - 1.5 * (dxh2o * summ + dxh2a * fmassacc) / (summ + fmassacc)
    else:
        # Without accretion (Fortran lines 134–138).
        dxh2 = xh2no - xh2
        xh2n = xh2no
        xn = x + 0.5 * dxh2
        xhe3n = xhe3 - 1.5 * dxh2

    # The new H, 3He and D over the region (Fortran lines 146–150).
    for i in range(ibegin, iend + 1):
        hcomp[1, i] = xn
        hcomp[4, i] = xhe3n
        hcomp[12, i] = xh2n
