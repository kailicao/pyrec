"""Python version of scrtch_mod.f (YREC 7be4133): the interior's local physics at each shell, formerly COMMON/SCRTCH/.

Variables
---------
sesum : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Nuclear energy generation, EG(1)..EG(5).
seg : np.ndarray, shape: `(8, JSON + 1)`, dtype: ``float64``
    1-5: fractions of sesum; 6: neutrinos; 7: gravitational.
sbeta : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Beta, gas over total pressure.
seta : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Degeneracy parameter eta.
locons : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
    Conduction dominates (read nowhere).
so : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Opacity.
sdel : np.ndarray, shape: `(4, JSON + 1)`, dtype: ``float64``
    1: nabla_rad, 2: nabla, 3: nabla_ad.
sfxion : np.ndarray, shape: `(4, JSON + 1)`, dtype: ``float64``
    Ionization fractions.
svel : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Convective velocity, cm/s.
scp : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    The specific heat c_P.

Translates: scrtch_mod.f#SCRTCH_MOD (7be4133)

Module-level names, as in the Fortran module, in lower case. Routines that
USE SCRTCH_MOD import this module and write ``scrtch_mod.<name>``.
Set by coefft at each shell (so, sdel, svel also by physic). Index 0 unused
in every dimension.
"""

import numpy as np

from pyrec._translated.io import dimensions_mod

_JSON = dimensions_mod.json

# The local physics at each shell (Fortran lines 28–37).
sesum = np.zeros(_JSON + 1)          # nuclear energy generation, EG(1)..EG(5)
seg = np.zeros((8, _JSON + 1))       # 1-5: fractions of sesum; 6: neutrinos; 7: gravitational
sbeta = np.zeros(_JSON + 1)          # beta, gas over total pressure
seta = np.zeros(_JSON + 1)           # degeneracy parameter eta
locons = np.zeros(_JSON + 1, dtype=bool)   # conduction dominates (read nowhere)
so = np.zeros(_JSON + 1)             # opacity
sdel = np.zeros((4, _JSON + 1))      # 1: nabla_rad, 2: nabla, 3: nabla_ad
sfxion = np.zeros((4, _JSON + 1))    # ionization fractions
svel = np.zeros(_JSON + 1)           # convective velocity, cm/s
scp = np.zeros(_JSON + 1)            # c_P
