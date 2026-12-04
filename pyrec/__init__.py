"""pyrec: YREC in Python, a translation that keeps the current Fortran structure.

Numba's use of Intel's SVML is turned off here, before any module imports Numba (accel.py, Numba's options): Where
llvmlite's LLVM is patched for SVML (Numba from conda with icc_rt, as on OSC's Cardinal cluster), LLVM vectorizes a
kernel's loop of log or exp with SVML's functions, whose results differ from glibc's (the Fortran's) in the last
bit: microdiff_cod's hydrogen gradient did (Nov 20, 2026). An explicit NUMBA_DISABLE_INTEL_SVML in the environment
wins. Numba's disk cache does not key on this setting, so a cache filled with SVML on is cleared once.

"""

import os

os.environ.setdefault("NUMBA_DISABLE_INTEL_SVML", "1")

