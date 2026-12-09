"""Python version of eqburn.f (YREC 7be4133): explicit hydrogen and helium
burning rates for a shell or a convection zone, with 3He and the CN cycle
in equilibrium.

Functions
---------
eqburn_mean_abund : The abundances at the start of the step: one shell's, or a zone's mass-weighted means.
eqburn_mean_rates : The rates GR1..GR7, GR10, GR12: one shell's, or a zone's mass-weighted means.
eqburn : The explicit rates (the routine; its Numba kernel when accel.USE_NUMBA).

The kernel `_eqburn_nb` is also called by mix.py's burning chain and xtime.py.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod

# SAVE: the work array XSUM(11), set before use on every call.
xsum = np.zeros(11 + 1)
gr = np.zeros(13)  # GR1..GR7, GR10, GR12 at their indices (the Fortran's scalars, held in one array).


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def eqburn_mean_abund(hcompp: np.ndarray, hs2: np.ndarray, ibegin: int, iend: int, xsum: np.ndarray) -> float:
    """The abundances at the start of the step: one shell's, or a zone's mass-weighted means (lines 61–83).

    Parameters
    ----------
    hcompp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        oldmod_mod.hcompp.
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    ibegin, iend : int
        The zone's first and last shells.
    xsum : np.ndarray, shape: `(12,)`, dtype: ``float64``
        Filled in place: elements 1-11.

    Returns
    -------
    float
        WTSUM, the zone's mass (0 for one shell).

    """
    wtsum = 0.0
    if ibegin != iend:
        for j in range(1, 12):  # label 1
            xsum[j] = 0.0
        for i in range(ibegin, iend + 1):  # label 5
            wtsum = wtsum + hs2[i]
            for j in range(1, 12):  # label 3
                xsum[j] = xsum[j] + hcompp[j, i] * hs2[i]
        for j in range(1, 12):  # label 7
            xsum[j] = xsum[j] / wtsum
    else:
        for j in range(1, 12):  # label 9
            xsum[j] = hcompp[j, ibegin]
    return wtsum


def eqburn_mean_rates(hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray, hr4: np.ndarray, hr5: np.ndarray,
                      hr6: np.ndarray, hr7: np.ndarray, hr10: np.ndarray, hr12: np.ndarray, hs2: np.ndarray,
                      ibegin: int, iend: int, wtsum: float, gr: np.ndarray) -> None:
    """The rates: one shell's, or a zone's mass-weighted means, summed in the Fortran's order (lines 84–157).

    Parameters
    ----------
    hr1 ... hr7, hr10, hr12 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rates.
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    ibegin, iend : int
        The zone's first and last shells.
    wtsum : float
        The zone's mass (eqburn_mean_abund).
    gr : np.ndarray, shape: `(13,)`, dtype: ``float64``
        Filled in place: GR1..GR7, GR10, GR12 at their indices.

    """
    if ibegin == iend:
        gr[1] = hr1[ibegin]
        gr[2] = hr2[ibegin]
        gr[3] = hr3[ibegin]
        gr[4] = hr4[ibegin]
        gr[5] = hr5[ibegin]
        gr[6] = hr6[ibegin]
        gr[7] = hr7[ibegin]
        gr[10] = hr10[ibegin]
        gr[12] = hr12[ibegin]
        return
    gr1 = gr2 = gr3 = gr4 = gr5 = gr6 = gr7 = gr10 = gr12 = 0.0
    for i in range(ibegin, iend + 1):  # label 15
        gr1 = gr1 + hs2[i] * hr1[i]
        gr2 = gr2 + hs2[i] * hr2[i]
        gr3 = gr3 + hs2[i] * hr3[i]
        gr4 = gr4 + hs2[i] * hr4[i]
        gr5 = gr5 + hs2[i] * hr5[i]
        gr6 = gr6 + hs2[i] * hr6[i]
        gr7 = gr7 + hs2[i] * hr7[i]
        gr10 = gr10 + hs2[i] * hr10[i]
        gr12 = gr12 + hs2[i] * hr12[i]
    gr[1] = gr1 / wtsum
    gr[2] = gr2 / wtsum
    gr[3] = gr3 / wtsum
    gr[4] = gr4 / wtsum
    gr[5] = gr5 / wtsum
    gr[6] = gr6 / wtsum
    gr[7] = gr7 / wtsum
    gr[10] = gr10 / wtsum
    gr[12] = gr12 / wtsum


_eqburn_mean_abund_nb = accel.njit(eqburn_mean_abund, _nrt=False)
_eqburn_mean_rates_nb = accel.njit(eqburn_mean_rates, _nrt=False)


def eqburn(hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray, hr4: np.ndarray, hr5: np.ndarray, hr6: np.ndarray,
           hr7: np.ndarray, hr10: np.ndarray, hr12: np.ndarray, hs2: np.ndarray, ht: np.ndarray, ibegin: int, iend: int,
           dcdt: float, dodt: float, dxdt: float, dydt: float, xc12: float, xo16: float, x: float,
           z: float) -> tuple[float, float, float, float, float, float, float, float]:
    """Explicit burning rates for shells ibegin..iend (mass-weighted means
    over a zone), with 3He and the CN cycle in equilibrium: an initial
    guess at the rates at the start of the step.

    Translates: eqburn.f#EQBURN (7be4133)

    Arguments: hr1..hr12, the reaction-rate arrays from RATES; hs2, the
    shell masses; ht, log T; ibegin, iend, the shell or zone; dcdt, dodt,
    dxdt, dydt, xc12, xo16, x, z (set only, except below tcut[1], where
    xc12, xo16, x, z keep their values).

    Returns (dcdt, dodt, dxdt, dydt, xc12, xo16, x, z): the rates of change
    of 12C, 16O, H and He (mass fraction per Gyr) and the zone's mean
    12C (its CN-equilibrium value if the CN step ran), 16O, X and Z.

    """

    if accel.USE_NUMBA:
        return _eqburn_nb(hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr10, hr12, hs2, ht, ibegin, iend, xc12, xo16, x, z,
                          oldmod_mod.hcompp, xsum, gr, nmlpar_mod.tcut)
    return _eqburn_body(hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr10, hr12, hs2, ht, ibegin, iend, xc12, xo16, x, z,
                        oldmod_mod.hcompp, xsum, gr, nmlpar_mod.tcut)


def _eqburn_body(hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray, hr4: np.ndarray, hr5: np.ndarray,
                 hr6: np.ndarray, hr7: np.ndarray, hr10: np.ndarray, hr12: np.ndarray, hs2: np.ndarray, ht: np.ndarray,
                 ibegin: int, iend: int, xc12: float, xo16: float, x: float, z: float, hcompp: np.ndarray,
                 xsum: np.ndarray, gr: np.ndarray, tcut: np.ndarray) -> tuple:
    """eqburn's body, plain (its kernel `_eqburn_nb` is a copy calling the utilities' kernels).

    Parameters
    ----------
    hr1 ... hr7, hr10, hr12, hs2, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        As the routine's arguments.
    ibegin, iend : int
        The shell or zone.
    xc12, xo16, x, z : float
        Returned unchanged below TCUT(1).
    hcompp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        oldmod_mod.hcompp.
    xsum, gr : np.ndarray, shapes: `(12,)`, `(13,)`, dtype: ``float64``
        Work arrays, set in place.
    tcut : np.ndarray, shape: `(6,)`, dtype: ``float64``
        nmlpar_mod.tcut.

    Returns
    -------
    tuple of float
        (dcdt, dodt, dxdt, dydt, xc12, xo16, x, z), as eqburn.

    """
    # No burning below TCUT(1) (Fortran lines 51–55).
    dxdt = 0.0
    dydt = 0.0
    dcdt = 0.0
    dodt = 0.0
    if ht[ibegin] < tcut[1]:
        return dcdt, dodt, dxdt, dydt, xc12, xo16, x, z

    # Abundances and rates: mass-weighted means over a zone (Fortran lines
    # 61–157).
    wtsum = eqburn_mean_abund(hcompp, hs2, ibegin, iend, xsum)
    eqburn_mean_rates(hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr10, hr12, hs2, ibegin, iend, wtsum, gr)
    gr1, gr2, gr3, gr4, gr5, gr6, gr7, gr10, gr12 = gr[1], gr[2], gr[3], gr[4], gr[5], gr[6], gr[7], gr[10], gr[12]

    # Fortran lines 161–168.
    x = xsum[1]
    xhe3 = xsum[4]
    y = xsum[2]
    z = xsum[3]
    xc12 = xsum[5]
    xc13 = xsum[6]
    xn14 = xsum[7]
    xo16 = xsum[9]

    # pp chains, 3He in equilibrium (capped at its actual abundance)
    # (Fortran lines 169–184).
    # Suspected bug (see the page): divides by gr2 (and gr4, gr5 below).
    if x > 1.0e-10 and ht[ibegin] > tcut[2]:
        r11 = gr1 * (x * x)
        r34 = gr3 * y
        xhe3e = 0.25 * (math.sqrt(r34 * r34 + 8.0 * gr2 * r11) - r34) / gr2
        xhe3 = min(xhe3, xhe3e)
        dxdt = -3.0 * r11 + 2.0 * gr2 * (xhe3 * xhe3) - r34 * xhe3

        # CN cycle in equilibrium (Fortran lines 185–203).
        if ht[ibegin] > tcut[3]:
            sumcno = xc12 / 12.0 + xc13 / 13.0 + xn14 / 14.0
            r1214 = gr6 / gr4
            r1314 = gr6 / gr5
            xn14 = sumcno / (r1214 / 12.0 + r1314 / 13.0 + 1.0 / 14.0)
            # Question (see the page): xc12 becomes its equilibrium value,
            # returned and used for 12C + alpha below.
            xc12 = xn14 * r1214
            xc13 = xn14 * r1314
            # Two protons for 16O + p, as for 14N + p (see the page).
            dxdt = (dxdt - gr4 * x * xc12 - gr5 * x * xc13
                    - 2.0 * gr6 * x * xn14 - 2.0 * gr7 * x * xo16)
    else:
        dxdt = 0.0  # GOTO 100: the CN step is skipped

    # label 100: helium burning (Fortran lines 204–216).
    if y > 1.0e-10 and ht[ibegin] > tcut[4]:
        r3a = gr12 * ((y * y) * y)
        r412 = gr10 * y * xc12
        dydt = -4.0 * (r412 + 3.0 * r3a)
        dcdt = 12.0 * (r3a - r412)
        dodt = 16.0 * r412
    else:
        dydt = 0.0
        dcdt = 0.0
        dodt = 0.0

    return dcdt, dodt, dxdt, dydt, xc12, xo16, x, z


@accel.njit(_nrt=False)
def _eqburn_nb(hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray, hr4: np.ndarray, hr5: np.ndarray,
               hr6: np.ndarray, hr7: np.ndarray, hr10: np.ndarray, hr12: np.ndarray, hs2: np.ndarray, ht: np.ndarray,
               ibegin: int, iend: int, xc12: float, xo16: float, x: float, z: float, hcompp: np.ndarray,
               xsum: np.ndarray, gr: np.ndarray, tcut: np.ndarray) -> tuple:
    """eqburn's kernel: `_eqburn_body`'s operations, compiled, calling the utilities' kernels.

    Parameters
    ----------
    hr1 ... hr7, hr10, hr12, hs2, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        As the routine's arguments.
    ibegin, iend : int
        The shell or zone.
    xc12, xo16, x, z : float
        Returned unchanged below TCUT(1).
    hcompp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        oldmod_mod.hcompp.
    xsum, gr : np.ndarray, shapes: `(12,)`, `(13,)`, dtype: ``float64``
        Work arrays, set in place.
    tcut : np.ndarray, shape: `(6,)`, dtype: ``float64``
        nmlpar_mod.tcut.

    Returns
    -------
    tuple of float
        (dcdt, dodt, dxdt, dydt, xc12, xo16, x, z), as eqburn.

    """
    # No burning below TCUT(1) (Fortran lines 51–55).
    dxdt = 0.0
    dydt = 0.0
    dcdt = 0.0
    dodt = 0.0
    if ht[ibegin] < tcut[1]:
        return dcdt, dodt, dxdt, dydt, xc12, xo16, x, z

    # Abundances and rates: mass-weighted means over a zone (Fortran lines
    # 61–157).
    wtsum = _eqburn_mean_abund_nb(hcompp, hs2, ibegin, iend, xsum)
    _eqburn_mean_rates_nb(hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr10, hr12, hs2, ibegin, iend, wtsum, gr)
    gr1, gr2, gr3, gr4, gr5, gr6, gr7, gr10, gr12 = gr[1], gr[2], gr[3], gr[4], gr[5], gr[6], gr[7], gr[10], gr[12]

    # Fortran lines 161–168.
    x = xsum[1]
    xhe3 = xsum[4]
    y = xsum[2]
    z = xsum[3]
    xc12 = xsum[5]
    xc13 = xsum[6]
    xn14 = xsum[7]
    xo16 = xsum[9]

    # pp chains, 3He in equilibrium (capped at its actual abundance)
    # (Fortran lines 169–184).
    # Suspected bug (see the page): divides by gr2 (and gr4, gr5 below).
    if x > 1.0e-10 and ht[ibegin] > tcut[2]:
        r11 = gr1 * (x * x)
        r34 = gr3 * y
        xhe3e = 0.25 * (math.sqrt(r34 * r34 + 8.0 * gr2 * r11) - r34) / gr2
        xhe3 = min(xhe3, xhe3e)
        dxdt = -3.0 * r11 + 2.0 * gr2 * (xhe3 * xhe3) - r34 * xhe3

        # CN cycle in equilibrium (Fortran lines 185–203).
        if ht[ibegin] > tcut[3]:
            sumcno = xc12 / 12.0 + xc13 / 13.0 + xn14 / 14.0
            r1214 = gr6 / gr4
            r1314 = gr6 / gr5
            xn14 = sumcno / (r1214 / 12.0 + r1314 / 13.0 + 1.0 / 14.0)
            # Question (see the page): xc12 becomes its equilibrium value,
            # returned and used for 12C + alpha below.
            xc12 = xn14 * r1214
            xc13 = xn14 * r1314
            # Two protons for 16O + p, as for 14N + p (see the page).
            dxdt = (dxdt - gr4 * x * xc12 - gr5 * x * xc13
                    - 2.0 * gr6 * x * xn14 - 2.0 * gr7 * x * xo16)
    else:
        dxdt = 0.0  # GOTO 100: the CN step is skipped

    # label 100: helium burning (Fortran lines 204–216).
    if y > 1.0e-10 and ht[ibegin] > tcut[4]:
        r3a = gr12 * ((y * y) * y)
        r412 = gr10 * y * xc12
        dydt = -4.0 * (r412 + 3.0 * r3a)
        dcdt = 12.0 * (r3a - r412)
        dodt = 16.0 * r412
    else:
        dydt = 0.0
        dcdt = 0.0
        dodt = 0.0

    return dcdt, dodt, dxdt, dydt, xc12, xo16, x, z
