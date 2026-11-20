"""Python version of comp_mod.f (YREC 7be4133): the envelope composition
and the star's total and envelope masses, formerly COMMON/COMP/.

Translates: comp_mod.f#COMP_MOD (7be4133)

Module-level names, as in the Fortran module (all REAL*8). Routines that
USE COMP_MOD import this module and write ``comp_mod.xenv``.

Variables
---------
xenv : envelope X (set in starin)
zenv : envelope Z (starin; rscale, parmin may reset it)
zenvm : envelope Z other than C, N, O (starin; read by mixcz)
amuenv : sum of X_i/A_i over the 12 species (starin)
fxenv : number fractions of the 12 species, index 0 unused
xnew : surface X of the current surface opacity table
znew : surface Z of the current surface opacity table
stotal : log10 of the total mass
senv : log10(m/M) at the envelope fitting point

"""

import numpy as np

# Fortran lines 24–32.
xenv = 0.0              # envelope X (set in starin)
zenv = 0.0              # envelope Z (starin; rscale, parmin may reset it)
zenvm = 0.0             # envelope Z other than C, N, O (starin; read by mixcz)
amuenv = 0.0            # sum of X_i/A_i over the 12 species (starin)
fxenv = np.zeros(13)    # number fractions of the 12 species, index 0 unused
xnew = 0.0              # surface X of the current surface opacity table
znew = 0.0              # surface Z of the current surface opacity table
stotal = 0.0            # log10 of the total mass
senv = 0.0              # log10(m/M) at the envelope fitting point
