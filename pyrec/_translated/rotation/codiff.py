"""Python version of codiff.f (YREC 7be4133): diffusion coefficients for
rotational mixing."""

import numpy as np

from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.rotation import temp2_mod

JSON = dimensions_mod.json

# Formerly COMMON/ADVEC/; declared, kept by SAVE, and never used (Fortran
# line 57).
fadv = np.zeros(JSON + 1)
fadv0 = np.zeros(JSON + 1)


def codiff(hru: np.ndarray, m: int, rmid: np.ndarray, cod: np.ndarray, cod2: np.ndarray, vfc: np.ndarray) -> None:
    """Diffusion coefficients at the interfaces between shells: cod for
    angular momentum, from the sum of the rotational-instability velocities
    times the radius, and cod2 for composition (with the extra factor f_c
    and per-mechanism weights, or the variable f_c in vfc); options for a
    constant background (LCODM) and for no angular-momentum transport
    (LNOJ).

    Translates: codiff.f#CODIFF (7be4133)

    Arguments: hru, the radius of each shell (not logged); m, the number of
    shells; rmid, cod, cod2 (set here, element i at the interface between
    shells i-1 and i; elements 1 of cod, cod2 are not set); vfc, the
    variable f_c. Arrays have index 0 unused and are changed in place.

    Returns nothing.

    """

    nml = nmlpar_mod
    t2 = temp2_mod

    # The interfaces' radii; HLE set to zero, unused? (Fortran lines
    # 101–106).
    # The loops over the interfaces are written on whole arrays where LCODM is off: the same operations in the same
    # order on each element.
    t2.hle[1] = 0.0
    rmid[1] = 0.0
    if m >= 2:
        t2.hle[2:m + 1] = 0.0
        rmid[2:m + 1] = 0.5 * (hru[2:m + 1] + hru[1:m])
    n = slice(2, m + 1)

    # The coefficients, with a constant FC or a variable f_c, and with
    # LCODM a background CODM added to cod only (Fortran lines 107–141).
    con1 = constants_mod.c4pi * nml.fw
    if not nml.lcodm:
        if not nml.lvfc:
            con2 = con1 * nml.fc
            if m >= 2:
                cod[n] = con1 * (t2.ves[n] + t2.vgsf[n] + t2.vss[n]) * rmid[n]
                cod2[n] = con2 * (nml.fesc * t2.ves[n] + nml.fgsfc * t2.vgsf[n] + nml.fssc * t2.vss[n]) * rmid[n]
        else:
            if m >= 2:
                cod[n] = con1 * (t2.ves[n] + t2.vgsf[n] + t2.vss[n]) * rmid[n]
                cod2[n] = cod[n] * vfc[n]
    else:
        if not nml.lvfc:
            con2 = con1 * nml.fc
            # On whole arrays: each element by the Fortran's operations, in its order.
            sl = slice(2, m + 1)
            cod[sl] = con1 * (nml.codm + (t2.ves[sl] + t2.vgsf[sl]
                                          + t2.vss[sl]) * rmid[sl])
            cod2[sl] = con2 * (nml.fesc * t2.ves[sl] + nml.fgsfc * t2.vgsf[sl]
                               + nml.fssc * t2.vss[sl]) * rmid[sl]
        else:
            sl = slice(2, m + 1)
            cod[sl] = con1 * (t2.ves[sl] + t2.vgsf[sl] + t2.vss[sl]) * rmid[sl]
            cod2[sl] = cod[sl] * vfc[sl]
            cod[sl] = cod[sl] + con1 * nml.codm

    # LNOJ: no angular-momentum transport, so zero coefficients (MHP 9/93)
    # (Fortran lines 142–147).
    if nml.lnoj:
        cod[2:m + 1] = 0.0
