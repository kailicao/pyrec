"""Python version of temp_mod.f (YREC 7be4133): physics at each shell for rotational mixing, formerly COMMON/TEMP/.

Variables
---------
cp : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    The specific heat c_P (physic).
hamu : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Mean molecular weight, fully ionized (physic).
sqdt : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    The derivative dln rho / dln T (physic).
thdif : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Radiative diffusivity (viscos).
visc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Viscosity, radiative plus molecular (viscos).

Translates: temp_mod.f#TEMP_MOD (7be4133)

Module-level names, as in the Fortran module, in lower case. Routines that
USE TEMP_MOD import this module and write ``temp_mod.<name>``.
Index 0 unused.
"""

import numpy as np

from pyrec._translated.io import dimensions_mod

_JSON = dimensions_mod.json

# Fortran lines 28–32.
cp = np.zeros(_JSON + 1)      # c_P (physic)
hamu = np.zeros(_JSON + 1)    # mean molecular weight, fully ionized (physic)
sqdt = np.zeros(_JSON + 1)    # dln rho / dln T (physic)
thdif = np.zeros(_JSON + 1)   # radiative diffusivity (viscos)
visc = np.zeros(_JSON + 1)    # viscosity, radiative plus molecular (viscos)
