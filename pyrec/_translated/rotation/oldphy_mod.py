"""Python version of oldphy_mod.f (YREC 7be4133): the physics of the model
at the start of the step, formerly COMMON/OLDPHY/.

Variables
---------
delo : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Actual temperature gradient.
delao : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Adiabatic gradient.
amuo : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Mean molecular weight.
oo : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Opacity.
cpo : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    The specific heat c_P.
qdto : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Thermodynamic derivative.
velo : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Convective velocity.
visco : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Viscosity.
thdifo : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Thermal diffusivity.
esumo : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Energy generation.
delro : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Radiative gradient.
epso : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Energy generation plus seg(6), seg(7).

Translates: oldphy_mod.f#OLDPHY_MOD (7be4133)

Routines that USE OLDPHY_MOD import this module and write
``oldphy_mod.<name>``. Saved by hpoint, read by midmod (amuo also getw).
"""

import numpy as np

from pyrec._translated.io import dimensions_mod

_JSON = dimensions_mod.json

# Fortran lines 28–39.
delo = np.zeros(_JSON + 1)      # actual temperature gradient
delao = np.zeros(_JSON + 1)     # adiabatic gradient
amuo = np.zeros(_JSON + 1)      # mean molecular weight
oo = np.zeros(_JSON + 1)        # opacity
cpo = np.zeros(_JSON + 1)       # c_P
qdto = np.zeros(_JSON + 1)      # thermodynamic derivative
velo = np.zeros(_JSON + 1)      # convective velocity
visco = np.zeros(_JSON + 1)     # viscosity
thdifo = np.zeros(_JSON + 1)    # thermal diffusivity
esumo = np.zeros(_JSON + 1)     # energy generation
delro = np.zeros(_JSON + 1)     # radiative gradient
epso = np.zeros(_JSON + 1)      # energy generation plus seg(6), seg(7)
