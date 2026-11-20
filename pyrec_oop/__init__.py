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
history : History, per-step rows and NPZ snapshots.
grid : Grid and Calibration (stubs).

Functions
---------
run : The entry point: a Model, or a Grid when the configuration has axes.

"""

from __future__ import annotations

from pyrec_oop.config import Config
from pyrec_oop.grid import Calibration, Grid
from pyrec_oop.history import History
from pyrec_oop.model import Model, Outcome, StepFailed
from pyrec_oop.numerics import Numerics
from pyrec_oop.physics import Physics
from pyrec_oop.state import State


def run(config: Config, state: State | None = None) -> Model | Grid:
    """A Model, or a Grid when some setting is a list; not yet run.

    Parameters
    ----------
    config : Config
    state : State, optional
        The starting model; without it, the starting model would be read as the config says
        (to wrap pyrec starin, getyrec7, getmodel2: not yet).

    Returns
    -------
    Model or Grid

    """
    if state is None:
        raise NotImplementedError('run: reading the starting model (pyrec starin, getyrec7, getmodel2)')
    return Grid(config, state) if config.is_grid() else Model(config, state)


__all__ = ['Calibration', 'Config', 'Grid', 'History', 'Model', 'Numerics', 'Outcome', 'Physics', 'State',
           'StepFailed', 'run']
