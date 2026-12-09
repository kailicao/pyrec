"""Python version of viscos.f (YREC 7be4133): the kinematic viscosity and
radiative thermal diffusivity of every shell.

Functions
---------
viscos : The viscosity and diffusivity at every shell: viscos_core on the module's arrays, compiled with Numba
    (accel.USE_NUMBA), plain otherwise.
viscos_core : Its loops, every array an argument, so that the same source compiles as `_viscos_nb` (in plain
    Python, a quarter of a rotating 3 Msun giant's run, which calls it at every model).

Constants
---------
AMU, WEIGHT, Z : The DATA: the atomic mass unit, and the species' masses and charges.
NSPEC : The species of HCOMP the loops run over.
C_VISC_LEDOUX, C_VISC_ES : The radiative viscosity's coefficients (Ledoux; Endal & Sofia).
C_LAMBDA, T_LAMBDA : The Coulomb logarithm's constant and its temperature cut (Spitzer).
C_VISC_SPITZER, C_VISC_MOL_ES : The molecular viscosity's coefficients (Spitzer; Endal & Sofia).
SUM_FLOOR : Below it, a species' sum is skipped.
SIGMA_SB : The Stefan-Boltzmann constant as written in the Fortran (cgs).

Variables
---------
viscx, viscy, compn : The Fortran's local arrays (SAVE).

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.solver import scrtch_mod
from pyrec._translated.rotation import temp_mod

# DATA: the atomic mass unit (g), and the mass and charge of HCOMP's first
# 11 species (index 0 unused; species 3, the total Z, has charge 0).
# Question (see the page): written here, not taken from the constants;
# some masses differ from standard values (Fortran lines 37–42).
AMU = 1.6605655e-24
WEIGHT = np.array([0.0, 1.007825, 4.0026, 1.0, 3.01603, 12.0,
                   13.00335, 14.00307, 15.0011, 15.99491, 16.99491,
                   17.99491])
Z = np.array([0.0, 1.0, 2.0, 0.0, 2.0, 6.0, 6.0, 7.0, 7.0, 8.0,
              8.0, 8.0])
NSPEC = 11  # HCOMP's first 11 species (loops 10, 20, 30, 40).

# The coefficients of the Fortran's formulas, as written there (Fortran lines 62–107).
C_VISC_LEDOUX = 6.7282653e-26  # Radiative viscosity, Ledoux 1958 (line 66).
C_VISC_ES = 3.36e-25  # Radiative viscosity, Endal & Sofia (line 67).
T_LAMBDA = 4.2e5  # K: the temperature cut of the Coulomb logarithm (line 72).
C_LAMBDA = 9.424536845  # The Coulomb logarithm's constant term (line 73).
C_VISC_SPITZER = 3.125e-15  # Molecular viscosity, Spitzer 1962 (line 74).
SUM_FLOOR = 1.0e-38  # Below it, a species' sum is skipped (line 87).
C_VISC_MOL_ES = 2.21e-15  # Molecular viscosity, Endal & Sofia (line 95).
SIGMA_SB = 5.669e-5  # erg cm^-2 s^-1 K^-4, the Stefan-Boltzmann constant (line 107).

# The Fortran's local arrays (SAVE).
viscx = np.zeros(12)
viscy = np.zeros(12)
compn = np.zeros(12)


def viscos(hcomp: np.ndarray, hd: np.ndarray, ht: np.ndarray, m: int) -> None:
    """For every shell, the kinematic viscosity (radiative, Ledoux 1958,
    plus molecular, Spitzer 1962) into temp_mod.visc, and the radiative
    thermal diffusivity into temp_mod.thdif; the Endal & Sofia values are
    computed for comparison and discarded.

    Translates: viscos.f#VISCOS (7be4133)

    Reads the opacity scrtch_mod.so and temp_mod.cp (from physic).

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition, hcomp[species, shell] (index 0 unused).
    hd, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        log rho and log T.
    m : int
        The number of shells.

    """
    (_viscos_nb if accel.USE_NUMBA else viscos_core)(hcomp, hd, ht, m, scrtch_mod.so, temp_mod.visc,
                                                     temp_mod.thdif, temp_mod.cp, constants_mod.cln,
                                                     constants_mod.cc13, WEIGHT, Z, viscx, viscy, compn)


def viscos_core(hcomp: np.ndarray, hd: np.ndarray, ht: np.ndarray, m: int, so: np.ndarray, visc: np.ndarray,
                thdif: np.ndarray, cp: np.ndarray, cln: float, cc13: float, weight: np.ndarray, zc: np.ndarray,
                viscx: np.ndarray, viscy: np.ndarray, compn: np.ndarray) -> None:
    """VISCOS's loops, as viscos, with the module arrays (scrtch_mod.so; temp_mod.visc, thdif, cp), CLN and CC13,
    the DATA (weight, zc), and the SAVE'd arrays as arguments, so that the same source compiles as a kernel.

    Translates: viscos.f#VISCOS (7be4133)

    """

    # Question (see the page): the comment says convective zones are
    # skipped, but every shell is computed.
    for im in range(1, m + 1):              # loop 100

        # Number densities, the mean charge per ion, T, rho and ELECN
        # (Fortran lines 47–61).
        o = so[im]
        zf = 0.0
        comsum = 0.0
        for i in range(1, NSPEC + 1):       # loop 10
            compn[i] = hcomp[i, im] / weight[i]
            # Question (see the page): species 3 (total Z) enters comsum.
            comsum = comsum + compn[i]
            zf = zf + compn[i] * zc[i]
        zf = zf / comsum
        t = math.exp(cln * ht[im])
        t2 = t * t
        rho = math.exp(cln * hd[im])
        # Suspected bug (see the page): the mean charge per ion, not the
        # electron density the comment names.
        elecn = zf * rho / AMU

        # Radiative viscosity, Ledoux and Endal & Sofia (Fortran lines
        # 62–67).
        viscr = C_VISC_LEDOUX * t2 * t2 / (o * (rho * rho))
        viscr2 = C_VISC_ES * t2 * t2 / (hcomp[1, im] + 1.0) / (rho * rho)

        # Molecular viscosity, Spitzer (Fortran lines 68–92).
        factor = min(1.0, T_LAMBDA / t)
        lambd1 = C_LAMBDA + 0.5 * math.log(t2 * t * factor / (elecn * (zf * zf)))
        c = C_VISC_SPITZER * math.sqrt(t) * t2
        vismol = 0.0
        for i in range(1, NSPEC + 1):       # loop 30
            if i == 3:
                continue
            con = (c * compn[i] * math.sqrt(weight[i])
                   / ((lambd1 - math.log(zc[i])) * (zc[i] * zc[i])))
            total = 0.0                     # SUM
            for j in range(1, NSPEC + 1):   # loop 20
                if j == 3:
                    continue
                total = total + compn[j] * (zc[j] * zc[j]) * math.sqrt(
                    (weight[i] + weight[j]) / weight[j])
            if abs(total) < SUM_FLOOR:
                continue
            viscx[i] = con / total
            if viscx[i] > 0.0:
                vismol = vismol + viscx[i]
        vismol = vismol / rho
        visc[im] = viscr + vismol

        # Endal & Sofia, for comparison only; unused? (Fortran lines
        # 93–103).
        vismo2 = 0.0
        con = C_VISC_MOL_ES * math.sqrt(t) * t2
        for i in range(1, NSPEC + 1):       # loop 40
            if i == 3:
                continue
            viscy[i] = con * hcomp[i, im] / (math.sqrt(weight[i]) * ((zc[i] * zc[i]) * (zc[i] * zc[i]))
                                             * (lambd1 - math.log(zc[i])))
            if viscy[i] > 0.0:
                vismo2 = vismo2 + viscy[i]
        vismo2 = vismo2 / rho / comsum
        visc2 = viscr2 + vismo2  # noqa: F841  (unused in the Fortran too)

        # Radiative thermal diffusivity (Fortran lines 104–107).
        thdif[im] = (1.6e1 * cc13 * SIGMA_SB * t * t2
                     / (o * (rho * rho) * cp[im]))


_viscos_nb = accel.njit(viscos_core)
