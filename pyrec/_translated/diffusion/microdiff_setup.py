"""Python version of microdiff_setup.f (YREC 7be4133): the settling
region and the conversion to Bahcall and Loeb's units, for MICRODIFF."""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import confac_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.io import iounits_mod
from pyrec.support import libmvec
from pyrec._translated.io import nmlpar_mod


def microdiff_setup(dt: float, hqpr: np.ndarray, hr: np.ndarray, hd: np.ndarray, hs1: np.ndarray, ht: np.ndarray,
                    lc: np.ndarray, m: int, stot: float, hcomp: np.ndarray, hru: np.ndarray, htu: np.ndarray,
                    ibegin: int, iend: int, lallcz: bool, oden: np.ndarray, otem: np.ndarray) -> tuple[float, float,
                    int, int, bool]:
    """Find the region that takes part in settling (IBEGIN to IEND) and
    convert the model to Bahcall and Loeb's units; skip settling
    (lallcz = True) for a fully convective model, or one with X <= XMIN or
    Y <= YMIN everywhere.

    Translates: microdiff_setup.f#MICRODIFF_SETUP (7be4133)

    Arguments: the step dt (s); the model's hqpr (dlnP/dr), hr (log r),
    hd (log rho), hs1 (mass, g), ht (log T), lc (convective flags) and
    hcomp[k, j], with m shells; the total mass stot (g). ibegin, iend and
    lallcz are passed in with any value. Arrays have index 0 unused.

    Sets in place: hru, htu (unlogged r and T in the new units), oden, otem
    (unlogged rho and T, cgs), and converts hs1 and hqpr; writes the
    conversion factors to confac_mod.

    Returns (dt, stot, ibegin, iend, lallcz): dt and stot in the new units
    (unchanged when settling is skipped), the region, and the skip flag.

    """

    cln = constants_mod.cln
    ishort = iounits_mod.ishort

    # Bahcall and Loeb's solar radius and year (Fortran lines 86–89).
    crsun_bah = 6.9598e10
    csecyr_bah = 3.1558e7
    lallcz = False

    # Check for a convective core (Fortran lines 90–105).
    if lc[1]:
        i = 2
        while i <= m:                     # loop 10
            if not lc[i]:
                break                     # GOTO 20
            i += 1
        else:
            lallcz = True
            iounits_mod.write(ishort, "  FULLY CONVECTIVE MODEL - NO SETTLING")
            return dt, stot, ibegin, iend, lallcz      # GOTO 9999
        # Compute overshoot (to be added).
        ibegin = i - 1
    else:
        ibegin = 1

    # Check for a hydrogen-exhausted core, MHP 6/90 (Fortran lines 106–116).
    for i in range(ibegin, m + 1):        # loop 23
        if hcomp[1, i] > nmlpar_mod.xmin:
            break                         # GOTO 25
    else:
        # Question (see the page): "HYDROGEN-FREE MODEL" comment, both exits.
        iounits_mod.write(ishort, f" X BELOW {nmlpar_mod.xmin:9.6f}"
                          " IN WHOLE MODEL-NO SETTLING")
        lallcz = True
        return dt, stot, ibegin, iend, lallcz
    ibegin = i                            # label 25

    # Check for a convective envelope (Fortran lines 117–127).
    if lc[m]:
        i = m - 1
        while i >= 2:                     # loop 30
            if not lc[i]:
                break                     # GOTO 40
            i -= 1
        # On completion the Fortran's I is 1.
        iend = i + 1                      # label 40
    else:
        iend = m

    # Check for a helium-exhausted surface: the outer point is the last
    # one with Y > YMIN (Fortran lines 128–139).
    for i in range(iend, 0, -1):          # loop 45
        if hcomp[2, i] > nmlpar_mod.ymin:
            break                         # GOTO 47
    else:
        iounits_mod.write(ishort, f" Y BELOW {nmlpar_mod.ymin:9.6f}"
                          " IN WHOLE MODEL-NO SETTLING")
        lallcz = True
        return dt, stot, ibegin, iend, lallcz
    iend = i                              # label 47
    # Suspected bug (see the page): no check that iend > ibegin.

    # Conversion factors; the time unit includes a factor of 2.2 from
    # ln Lambda (Fortran lines 140–148).
    confac_mod.con_rad = 1.0 / crsun_bah
    # CON_RAD**3 as gfortran computes it, x*(x*x) (docs/conventions.md, Values).
    confac_mod.con_mass = 1.0e-2 * (confac_mod.con_rad * (confac_mod.con_rad * confac_mod.con_rad))
    confac_mod.con_temp = 1.0e-7
    confac_mod.con_time = 2.7e13 * csecyr_bah

    # Convert to Bahcall and Loeb's units (Fortran lines 149–159).
    # gfortran -O3 vectorizes this loop and the next: libmvec's exp on the pairs of points, the scalar exp on an odd
    # last one (Fortran lines 152–153 and 164–165; objdump of the release build's microdiff_setup.o).
    # With Numba, the two loops run as one kernel, the same operations (_convert_nb).
    if accel.USE_NUMBA:
        _convert_nb(m, cln, hr, ht, hd, hs1, hqpr, hru, htu, oden, otem, confac_mod.con_rad, confac_mod.con_temp,
                    confac_mod.con_mass)
        dt = dt / confac_mod.con_time
        stot = stot * confac_mod.con_mass
        return dt, stot, ibegin, iend, lallcz
    for i in range(1, m + 1):             # loop 50
        vexp = libmvec.exp if libmvec.vector_loop(1, m, i) else math.exp
        hru[i] = vexp(cln * hr[i]) * confac_mod.con_rad
        htu[i] = vexp(cln * ht[i]) * confac_mod.con_temp
        hs1[i] = hs1[i] * confac_mod.con_mass
        hqpr[i] = hqpr[i] / confac_mod.con_rad
    dt = dt / confac_mod.con_time
    stot = stot * confac_mod.con_mass

    # Rho and T for the later transformation to the equal grid (Fortran
    # lines 160–166).
    for i in range(1, m + 1):
        vexp = libmvec.exp if libmvec.vector_loop(1, m, i) else math.exp
        oden[i] = vexp(cln * hd[i])
        otem[i] = vexp(cln * ht[i])

    return dt, stot, ibegin, iend, lallcz


@accel.njit
def _convert_nb(m: int, cln: float, hr: np.ndarray, ht: np.ndarray, hd: np.ndarray, hs1: np.ndarray,
                hqpr: np.ndarray, hru: np.ndarray, htu: np.ndarray, oden: np.ndarray, otem: np.ndarray,
                con_rad: float, con_temp: float, con_mass: float) -> None:
    """MICRODIFF_SETUP's two loops over the shells (Fortran lines 149–166) as a kernel: the plain loops' operations,
    libmvec's exp on the vector lanes and the scalar exp on an odd last iteration, as gettau's kernels. cln and the
    three factors are constants_mod's and confac_mod's; the arrays as microdiff_setup's, set in place."""
    for i in range(1, m + 1):
        if libmvec.vector_loop_nb(1, m, i):
            hru[i] = libmvec.exp_nb(cln * hr[i]) * con_rad
            htu[i] = libmvec.exp_nb(cln * ht[i]) * con_temp
        else:
            hru[i] = math.exp(cln * hr[i]) * con_rad
            htu[i] = math.exp(cln * ht[i]) * con_temp
        hs1[i] = hs1[i] * con_mass
        hqpr[i] = hqpr[i] / con_rad
    for i in range(1, m + 1):
        if libmvec.vector_loop_nb(1, m, i):
            oden[i] = libmvec.exp_nb(cln * hd[i])
            otem[i] = libmvec.exp_nb(cln * ht[i])
        else:
            oden[i] = math.exp(cln * hd[i])
            otem[i] = math.exp(cln * ht[i])
