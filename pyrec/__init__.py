"""pyrec (name provisional): YREC, the Yale Rotating Evolution Code, in Python.

A case runs from YREC's two namelist files or from a YAML configuration (`python -m pyrec`, or `run` below). A `Model`
advances one star, its `State`, step by step through the stages of YREC's step, with the physics and the numerical
methods as families of classes; each family's default is YREC's, wrapping YREC's routines translated into Python
(`_translated`), so that the output files are the Fortran's byte for byte.

Modules
-------
The run:

__main__ : The command: one case from YREC's namelist files or a YAML file.
runner : A case run from its configuration (run), its Model and history returned; the tables alone (setup).
config : Config (YAML, grid axes) and the converter from YREC's namelists.
driver : YREC's job (main.f outside its model loop), with one Model running each kind card's model loop (a kind
    card is one segment of YREC's run, with its own settings and end condition).
calibration : YREC's solar and star calibrations, between kind cards.
grid : Grid, one Model per point of a configuration's grid axes, or per try of a calibration (Grid.calibrate).

One step and the star:

model : Model and its step's stages; Outcome, StepFailed.
state : State, the star at one moment, with its mapping to YREC's names.
mixing : The composition over a step (YREC's MIX) through the convection, network, and diffusion families.
history : History, per-step rows and NPZ snapshots.
output : The .store profile (stitch.f's output) and the profiles derived for it.

The families:

family : Family, the base class of the eleven families, with its hooks for compiled chains.
physics : the base classes EOSBase, OpacityBase, AtmosphereBase, NetworkBase, ConvectionBase, DiffusionBase,
    RotationBase, MassLossBase; Physics. The defaults (YREC's) in eos, opacity, atmosphere, network, convection,
    diffusion, rotation, mass_loss.
numerics : SolverBase, TimestepBase, RezonerBase; Numerics. The defaults in solver, timestep, rezoner.

Beneath them:

support : Where the families meet the translated routines: the State to the routines' variables and back, the hook
    through which compiled loops call the installed families, the generated chains, Numba's options, and the NPY path.
_translated : YREC's routines, one module per Fortran file, in folders by topic; the families' defaults run them.

Functions
---------
run : The entry point: a Model, or a Grid when the configuration has axes.
setup : The tables a configuration names, loaded in this process for an evaluation outside a run.

"""

from __future__ import annotations

import os

# Numba's use of Intel's SVML (Intel's vector math library) is turned off here, before any module imports Numba
# (pyrec.support.accel; docs/conventions.md, Values): Where llvmlite's LLVM is patched for SVML (Numba from conda with
# icc_rt, as on OSC's Cardinal cluster), LLVM vectorizes a kernel's loop of log or exp with SVML's functions, whose
# results differ from glibc's (the Fortran's) in the last bit, as the translated microdiff_cod's hydrogen gradient
# did. An explicit NUMBA_DISABLE_INTEL_SVML in the environment wins. Numba's disk cache does not key on this setting,
# so a cache filled with SVML on is cleared once.
os.environ.setdefault("NUMBA_DISABLE_INTEL_SVML", "1")

from pyrec.calibration import Calibration
from pyrec.config import Config
from pyrec.grid import Grid
from pyrec.history import History
from pyrec.model import Model, Outcome, StepFailed
from pyrec.numerics import Numerics
from pyrec.physics import Physics
from pyrec.state import State


def run(config, output=None, *, state: State | None = None, **options) -> Model | Grid:
    """The entry point: a case run from its configuration, or a Model (Grid) set up on a given State.

    Parameters
    ----------
    config : str, Path, dict, or Config
        A YAML file, the settings as a dict, or a Config.
    output : str or Path, optional
        The run's folder (YREC_OUTPUT; pyrec.runner.run). A State here is taken as `state`.
    state : State, optional
        A starting State: then a Model (or a Grid, for a configuration with axes) is returned, not yet run.
        Without it, the case is run (pyrec.runner.run: the starting model, the tables, and YREC's output
        files as the configuration names them) and its Model returned, with the run's history.
    **options
        For the run (pyrec.runner.run): yrec_input, yrec_start, private_start, screen, process, mode,
        processes (a grid's points at once, each in a child process), families (a dict of families in place of
        YREC's defaults, by slot: {'opacity': ...}), and controls, hooks, and stops (callables on the Model, each
        a list: pyrec.model.Model).

    Returns
    -------
    Model or Grid

    """
    if isinstance(output, State):
        state, output = output, None
    if state is None:
        from pyrec.runner import run as run_case
        return run_case(config, output, **options)
    if not isinstance(config, Config):
        config = Config(config) if isinstance(config, dict) else Config.load(config)
    return Grid(config, state) if config.is_grid() else Model(config, state)


def setup(config, **options) -> None:
    """The tables a configuration names, loaded in this process for an evaluation outside a run (pyrec.runner.setup):
    then `pyrec.physics.opacity.Opacity()(log_rho, log_t, x, z)`, say, evaluates YREC's opacity on a grid."""

    from pyrec.runner import setup as setup_tables
    setup_tables(config, **options)


__all__ = ['Calibration', 'Config', 'Grid', 'History', 'Model', 'Numerics', 'Outcome', 'Physics', 'State',
           'StepFailed', 'run', 'setup']
