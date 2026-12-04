"""pyrec_oop (name provisional): the object-oriented version of pyrec, a skeleton.

Modules
-------
state : State, the star at one moment, with its mapping to YREC's names.
family : Family, the base of the eleven families; the compiled-chain interface point.
physics : the base classes EOSBase, OpacityBase, AtmosphereBase, NetworkBase, ConvectionBase, DiffusionBase,
    RotationBase, MassLossBase; Physics. The defaults (YREC's) in eos, opacity, atmosphere, network, convection,
    diffusion, rotation, mass_loss.
numerics : SolverBase, TimestepBase, RezonerBase; Numerics. The defaults in solver, timestep, rezoner.
model : Model and its step's stages; Outcome, StepFailed.
config : Config (YAML, grid axes) and the converter from YREC's namelists.
runner : A case run from its configuration (run), its Model and history returned.
history : History, per-step rows and NPZ snapshots.
grid : Grid and Calibration (stubs).

Functions
---------
run : The entry point: a Model, or a Grid when the configuration has axes.

"""

from __future__ import annotations

import os

# Numba's use of Intel's SVML is turned off here, before any module imports Numba (accel.py, Numba's options): Where
# llvmlite's LLVM is patched for SVML (Numba from conda with icc_rt, as on OSC's Cardinal cluster), LLVM vectorizes a
# kernel's loop of log or exp with SVML's functions, whose results differ from glibc's (the Fortran's) in the last
# bit: microdiff_cod's hydrogen gradient did (Nov 20, 2026). An explicit NUMBA_DISABLE_INTEL_SVML in the environment
# wins. Numba's disk cache does not key on this setting, so a cache filled with SVML on is cleared once.
os.environ.setdefault("NUMBA_DISABLE_INTEL_SVML", "1")

from pyrec_oop.config import Config
from pyrec_oop.grid import Calibration, Grid
from pyrec_oop.history import History
from pyrec_oop.model import Model, Outcome, StepFailed
from pyrec_oop.numerics import Numerics
from pyrec_oop.physics import Physics
from pyrec_oop.state import State


def run(config, output=None, *, state: State | None = None, **options) -> Model | Grid:
    """The entry point: a case run from its configuration, or a Model (Grid) set up on a given State.

    Parameters
    ----------
    config : str, Path, dict, or Config
        A YAML file, the settings as a dict, or a Config.
    output : str or Path, optional
        The run's folder (YREC_OUTPUT; pyrec_oop.runner.run). A State here is taken as `state`.
    state : State, optional
        A starting State: then a Model (or a Grid, for a configuration with axes) is returned, not yet run.
        Without it, the case is run (pyrec_oop.runner.run: the starting model, the tables, and YREC's output
        files as the configuration names them) and its Model returned, with the run's history.
    **options
        For the run (pyrec_oop.runner.run): yrec_input, yrec_start, private_start, screen, process, mode.

    Returns
    -------
    Model or Grid

    """
    if isinstance(output, State):
        state, output = output, None
    if state is None:
        from pyrec_oop.runner import run as run_case
        return run_case(config, output, **options)
    if not isinstance(config, Config):
        config = Config(config) if isinstance(config, dict) else Config.load(config)
    return Grid(config, state) if config.is_grid() else Model(config, state)


__all__ = ['Calibration', 'Config', 'Grid', 'History', 'Model', 'Numerics', 'Outcome', 'Physics', 'State',
           'StepFailed', 'run']
