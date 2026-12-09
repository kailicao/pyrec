"""Python version of llot95a_mod.f (YREC 7be4133 with its pull requests' fixes): all the OPAL95 opacity
tables and their grids, formerly COMMON/LLOT95A/.

Translates: llot95a_mod.f#LLOT95A_MOD (7be4133 with its pull requests' fixes)

Routines that USE LLOT95A_MOD import this module and write
``llot95a_mod.<name>``. Arrays keep Fortran's index order, index 0 unused.

Variables
---------
tgr : log T grid (ll95tbl)
xxg : X values of the tables (initializer)
r0gr : log R grid (ll95tbl)
zzg : Z values of the tables (initializer)
cappa2 : log kappa, every table (ll95tbl)
numxm : number of X tables per Z (initializer; read nowhere)
nz : offset of each Z's tables in cappa2's first index (initializer)

"""

import numpy as np

# Table dimensions (PRIVATE in the Fortran) (Fortran lines 34–43).
_NUMD = 19
_NUMT = 70
_NUMX = 10
_NUMXZ = 130  # ten slots for every Z (YREC's fix of ll95tbl.f bug 1; was 126)
_NUMZ = 13

# The grids and the tables (Fortran lines 45–54).
tgr = np.zeros(_NUMT + 1)          # log T grid (ll95tbl)
# X values of the tables (initializer).
xxg = np.array([0.0, 0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0])
r0gr = np.zeros(_NUMD + 1)         # log R grid (ll95tbl)
# Z values of the tables (initializer).
zzg = np.array([0.0, 0.0, 0.0001, 0.0003, 0.001, 0.002, 0.004, 0.01, 0.02,
                0.03, 0.04, 0.06, 0.08, 0.10])
cappa2 = np.zeros((_NUMXZ + 1, _NUMT + 1, _NUMD + 1))   # log kappa, every table (ll95tbl)
# Number of X tables per Z (initializer; read nowhere).
numxm = np.array([0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 9, 9, 8])
# Offset of each Z's tables in cappa2's first index (initializer): ten slots for every Z, so that the X = 1-Z tables
# at Z = 0.06 and 0.08 (slot nz + 10) no longer overwrite the X = 0 tables at Z = 0.08 and 0.10 (YREC's fix of
# ll95tbl.f bug 1: Z = 0.06 and 0.08 had nine slots).
nz = np.array([0, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])
