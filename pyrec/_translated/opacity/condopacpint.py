"""Python version of condopacpint.f (YREC 7be4133 with its pull requests' fixes): the conductive opacity
of an H/He/metal mixture from Potekhin's conductivities.

Functions
---------
condopacpint_weights : The ionized number fractions of H, He, and the metals (Fortran lines 24–41).
condopacpint : The routine (its Numba kernel when accel.USE_NUMBA and condopacp's table is read).
_condopacpint_nb : The kernel; getopac's kernel calls it directly.

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.opacity import condopacp as _cm
from pyrec._translated.opacity.condopacp import _condopacp_nb, condopacp

# DATA: the atomic masses of H1, He4 and the metals (taken as oxygen).
AH1 = 1.008
AHE4 = 4.004
AOX = 16.0
OCL_NONE = 9.9998  # log10 of the opacity standing for "no conduction" (9.9998D0, Fortran line 47).
TL_MIN, TL_MAX = 3.0, 9.0  # The table's range in log T (K) (3.0D0, 9.0D0, line 53).
DL_MAX = 9.75  # The table's top in log rho (g/cm^3) (9.75D0, line 53).
DL_MIN = -6.0  # The table's bottom in log rho; below it, an extrapolation (-6.0D0, lines 54 and 92).


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def condopacpint_weights(x: float, z: float, fxion: np.ndarray) -> tuple[float, float, float]:
    """The number fractions of H1, He4, and the metals (as oxygen), weighted by their ionization (Fortran lines
    24–41).

    Parameters
    ----------
    x, z : float
        The mass fractions of hydrogen and the metals.
    fxion : np.ndarray, shape: `(4,)`, dtype: ``float64``
        The ionization fractions H+, He+, He2+ in fxion[1..3] (index 0 unused).

    Returns
    -------
    wth1, wthe4, wtox : float
        The weights of Z_ion = 1, 2, and 8 in the harmonic sum.

    """
    y = 1.0 - x - z
    wth1base = (x / AH1) / (x / AH1 + y / AHE4 + z / AOX)
    wthe4base = (y / AHE4) / (x / AH1 + y / AHE4 + z / AOX)
    wtoxbase = (z / AOX) / (x / AH1 + y / AHE4 + z / AOX)
    # Question (see the page): (f1 + 2 f2)/2 for helium.
    # Question (see the page): all metals as oxygen, fully ionized.
    wth1 = wth1base * fxion[1]
    wthe4 = wthe4base * (fxion[2] + 2.0 * fxion[3]) / 2.0
    wtox = wtoxbase
    return wth1, wthe4, wtox


_condopacpint_weights_nb = accel.njit(condopacpint_weights, _nrt=False)


def condopacpint(dl: float, tl: float, x: float, z: float, oc: float, ocl: float, qodc: float, qotc: float,
                 fxion: np.ndarray, lcondo: bool) -> tuple[float, float, float, float, bool]:
    """The conductive opacity of a mixture: Potekhin's conductivities for
    Z_ion = 1, 2 and 8, summed harmonically with weights by ionized number
    fraction, then kappa = 16 sigma T^3 / (3 rho K); extrapolated linearly
    below log rho = -6.

    Translates: condopacpint.f#CONDOPACPINT (7be4133 with its pull requests' fixes)

    Parameters
    ----------
    dl, tl : float
        log10 rho (g/cm^3) and log10 T (K).
    x, z : float
        The mass fractions of hydrogen and the metals.
    oc, ocl, qodc, qotc : float
        Output only (passed in with any value).
    fxion : np.ndarray, shape: `(4,)`, dtype: ``float64``
        The ionization fractions H+, He+, He2+ in fxion[1..3].
    lcondo : bool
        Output only.

    Returns
    -------
    oc, ocl, qodc, qotc : float
        The opacity, its log10, and its derivatives in log rho and log T
        (without conduction: oc = 10**OCL_NONE, qodc = qotc = oc).
    lcondo : bool
        True if the conductive opacity was computed.

    """
    # The Numba kernel (accel.py), once condopacp's table is read; a stop in condopacp is left to the plain code.
    if accel.USE_NUMBA and _cm.krun == _cm.KRUN_READ:
        guess = _cm._guess
        guess[0] = _cm.iz
        guess[1] = _cm.it
        guess[2] = _cm.ir
        oc, ocl, qodc, qotc, lcondo, status = _condopacpint_nb(dl, tl, x, z, fxion, _cm.at, _cm.ar, _cm.az,
                                                               _cm.akap, guess)
        _cm.iz, _cm.it, _cm.ir = guess.tolist()
        if status == 0:
            return oc, ocl, qodc, qotc, lcondo

    # The number fractions of H1, He4 and the metals, weighted by ionization; the metals taken as fully ionized
    # (Fortran lines 24–41).
    wth1, wthe4, wtox = condopacpint_weights(x, z, fxion)

    # No significant conductive opacity, to begin with (Fortran lines 43–50).
    lcondo = False
    ocl = OCL_NONE
    oc = 10.0 ** ocl
    qodc = oc
    qotc = oc

    # Within the table's range (Fortran lines 52–54).
    rl = dl - 3.0 * (tl - 6.0)
    if tl >= TL_MIN and tl <= TL_MAX and dl <= DL_MAX:
        if dl >= DL_MIN:
            # The three pure compositions from the table (Fortran lines 55–58).
            condxl, qodcx, qotcx = condopacp(1.0, tl, dl, 0.0, 0.0, 0.0)
            condyl, qodcy, qotcy = condopacp(2.0, tl, dl, 0.0, 0.0, 0.0)
            condzl, qodcz, qotcz = condopacp(8.0, tl, dl, 0.0, 0.0, 0.0)

            # Their harmonic sum, log K (Fortran lines 60–66).
            condx = 10.0 ** (-condxl)
            condy = 10.0 ** (-condyl)
            condz = 10.0 ** (-condzl)
            condl = -math.log10(wth1 * condx + wthe4 * condy + wtox * condz)

            # The mixture's derivatives (Fortran lines 68–84): the harmonic sum's, each composition weighted by its
            # share of 1/K, WT*CONDX*K, K = 10**CONDL (YREC's fix of condopacpint.f bug 1: the factor was CONDL).
            qodc = 10.0 ** condl * (wth1 * condx * qodcx + wthe4 * condy * qodcy + wtox * condz * qodcz)
            # The temperature derivatives, weighted as the density derivatives are (YREC's fix of condopacpint.f
            # bug 2: the density derivatives were taken again).
            qotc = 10.0 ** condl * (wth1 * condx * qotcx + wthe4 * condy * qotcy + wtox * condz * qotcz)

            # The conductive opacity (Fortran lines 86–90).
            ocl = -3.5194 + 3.0 * tl - dl - condl
            qodc = -1.0 - qodc
            qotc = 3.0 - qotc
            lcondo = True
            oc = 10.0 ** ocl

        if dl < DL_MIN and rl >= 0.0:
            # Extrapolate from log rho = -6: the table there (Fortran lines 92–96).
            condxl, qodc, qotc = condopacp(1.0, tl, -6.0, 0.0, 0.0, 0.0)
            condyl, crap, crap2 = condopacp(2.0, tl, -6.0, 0.0, 0.0, 0.0)
            condzl, crap, crap2 = condopacp(8.0, tl, -6.0, 0.0, 0.0, 0.0)

            # Their harmonic sum (Fortran lines 98–105).
            condx = 10.0 ** (-condxl)
            condy = 10.0 ** (-condyl)
            condz = 10.0 ** (-condzl)
            # CONDL with the sign it has above, log K (YREC's fix of condopacpint.f bug 3: the sign was left out).
            condl = -math.log10(wth1 * condx + wthe4 * condy + wtox * condz)

            # The opacity at log rho = -6, extrapolated to dl (Fortran lines 109–114).
            ocl = -3.5194 + 3.0 * tl + 6.0 - condl
            qodc = -1.0 - qodc
            qotc = 3.0 - qotc
            # Suspected bug (see the page): the step (-6 - dl) is reversed.
            ocl = ocl + qodc * (-6.0 - dl)
            oc = 10.0 ** ocl
            lcondo = True

    return oc, ocl, qodc, qotc, lcondo


# --- The Numba kernel (accel.py) -----------------------------------------------------------------------------------
# The statements above, with condopacp's table and HUNT's guesses passed in; status 0, or condopacp's (1-3: a stop).

@accel.njit(_nrt=False)
def _condopacpint_nb(dl: float, tl: float, x: float, z: float, fxion: np.ndarray, at: np.ndarray, ar: np.ndarray,
                     az: np.ndarray, akap: np.ndarray, guess: np.ndarray) -> tuple:
    """condopacpint's kernel (Fortran lines 24–114): condopacp's table (at, ar, az, akap) and HUNT's guesses
    (IZ, IT, IR in guess, changed in place) passed in; returns (oc, ocl, qodc, qotc, lcondo, status), status 0 or
    condopacp's stop (1-3)."""
    wth1, wthe4, wtox = _condopacpint_weights_nb(x, z, fxion)
    lcondo = False
    ocl = OCL_NONE
    oc = 10.0 ** ocl
    qodc = oc
    qotc = oc
    rl = dl - 3.0 * (tl - 6.0)
    if tl >= TL_MIN and tl <= TL_MAX and dl <= DL_MAX:
        if dl >= DL_MIN:
            condxl, qodcx, qotcx, st = _condopacp_nb(1.0, tl, dl, at, ar, az, akap, guess)
            if st != 0:
                return oc, ocl, qodc, qotc, lcondo, st
            condyl, qodcy, qotcy, st = _condopacp_nb(2.0, tl, dl, at, ar, az, akap, guess)
            if st != 0:
                return oc, ocl, qodc, qotc, lcondo, st
            condzl, qodcz, qotcz, st = _condopacp_nb(8.0, tl, dl, at, ar, az, akap, guess)
            if st != 0:
                return oc, ocl, qodc, qotc, lcondo, st
            condx = 10.0 ** (-condxl)
            condy = 10.0 ** (-condyl)
            condz = 10.0 ** (-condzl)
            condl = -math.log10(wth1 * condx + wthe4 * condy + wtox * condz)
            qodc = 10.0 ** condl * (wth1 * condx * qodcx + wthe4 * condy * qodcy + wtox * condz * qodcz)
            qotc = 10.0 ** condl * (wth1 * condx * qotcx + wthe4 * condy * qotcy + wtox * condz * qotcz)
            ocl = -3.5194 + 3.0 * tl - dl - condl
            qodc = -1.0 - qodc
            qotc = 3.0 - qotc
            lcondo = True
            oc = 10.0 ** ocl
        if dl < DL_MIN and rl >= 0.0:
            condxl, qodc, qotc, st = _condopacp_nb(1.0, tl, -6.0, at, ar, az, akap, guess)
            if st != 0:
                return oc, ocl, qodc, qotc, lcondo, st
            condyl, crap, crap2, st = _condopacp_nb(2.0, tl, -6.0, at, ar, az, akap, guess)
            if st != 0:
                return oc, ocl, qodc, qotc, lcondo, st
            condzl, crap, crap2, st = _condopacp_nb(8.0, tl, -6.0, at, ar, az, akap, guess)
            if st != 0:
                return oc, ocl, qodc, qotc, lcondo, st
            condx = 10.0 ** (-condxl)
            condy = 10.0 ** (-condyl)
            condz = 10.0 ** (-condzl)
            condl = -math.log10(wth1 * condx + wthe4 * condy + wtox * condz)
            ocl = -3.5194 + 3.0 * tl + 6.0 - condl
            qodc = -1.0 - qodc
            qotc = 3.0 - qotc
            ocl = ocl + qodc * (-6.0 - dl)
            oc = 10.0 ** ocl
            lcondo = True
    return oc, ocl, qodc, qotc, lcondo, 0
