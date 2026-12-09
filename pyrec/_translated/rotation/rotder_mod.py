"""Python version of rotder_mod.f (YREC 7be4133): derivatives at each shell
for the rotational mixing, formerly COMMON/ROTDER/.

Variables
---------
sqot : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    The derivative dln kappa / dln T, index 0 unused.
sqet : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    The derivative dln epsilon / dln T.
fracnuc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
    Nuclear share of the energy generation.

Translates: rotder_mod.f#ROTDER_MOD (7be4133)

Module-level names, as in the Fortran module, in lower case. Routines that
USE ROTDER_MOD import this module and write ``rotder_mod.<name>``.
Set by coefft (when lrot), read by setupv.
"""

import numpy as np

from pyrec._translated.io import dimensions_mod

_JSON = dimensions_mod.json

# Fortran lines 28–30.
sqot = np.zeros(_JSON + 1)      # dln kappa / dln T, index 0 unused
sqet = np.zeros(_JSON + 1)      # dln epsilon / dln T
fracnuc = np.zeros(_JSON + 1)   # nuclear share of the energy generation
