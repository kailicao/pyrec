"""pyrec: YREC in Python, a translation that keeps the current Fortran structure.

Functions
---------
run : A case from a YAML configuration (pyrec_oop.run): its Model, whose history holds the run's tracks.

Numba's use of Intel's SVML is turned off here, before any module imports Numba (accel.py, Numba's options): Where
llvmlite's LLVM is patched for SVML (Numba from conda with icc_rt, as on OSC's Cardinal cluster), LLVM vectorizes a
kernel's loop of log or exp with SVML's functions, whose results differ from glibc's (the Fortran's) in the last
bit: microdiff_cod's hydrogen gradient did (Nov 20, 2026). An explicit NUMBA_DISABLE_INTEL_SVML in the environment
wins. Numba's disk cache does not key on this setting, so a cache filled with SVML on is cleared once.

"""

import os

os.environ.setdefault("NUMBA_DISABLE_INTEL_SVML", "1")


def run(config, output=None, **options):
    """A case run from its configuration: a YAML file, a dict, or a pyrec_oop Config (pyrec_oop.runner.run).

    Returns the Model after the run: model.history['age'], ['log_teff'], ['log_luminosity'], ... (one value per
    step, NumPy arrays), model.state (the final State), model.files (YREC's output files), model.output (the run's
    folder). output: the run's folder (YREC_OUTPUT). Options: yrec_input, yrec_start, private_start, screen,
    process, mode.

    """
    from pyrec_oop.runner import run as run_case
    return run_case(config, output, **options)
