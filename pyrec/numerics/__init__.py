"""The numerical families: how the equations are solved.

These are stage families: the step calls each by stage, on the State, and none is called point by point inside a
compiled chain (the solver's own chain, coefft's loop, calls the physics families' kernels). Each base class fixes the
interface; the defaults, YREC's (pyrec.numerics.solver, .timestep, .rezoner), wrap the translated routines unchanged.

Classes
-------
SolverBase : The Henyey iteration for P, T, r, and L at fixed composition.
TimestepBase : The next step's length.
RezonerBase : Placing the shells, and the shells' bookkeeping (the zones' edges; the fitting point).
SolveResult : What the solver returns.
Numerics : The bundle of the three.

YREC's defaults, one module each in this folder (solver.py, timestep.py, rezoner.py), loaded by name on first use:
Solver, Timestep, Rezoner.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from pyrec.family import Family
from pyrec.state import State

if TYPE_CHECKING:
    from pyrec.physics import Physics


class SolveResult(NamedTuple):
    """The solver's outcome. A result with converged False is a failed step: the Model restores `start` and retries
    with a shorter step, as YREC does (run.retry_failed_step, on by default), or stops after the last retry.

    converged : bool
        False when the iteration diverged or ran out of iterations (YREC's LARGE).
    iterations : int
        Iterations done (YREC's ITDONE).
    residuals : np.ndarray or None
        Per equation and shell, the last iteration's residuals or corrections, for diagnostics (shape (n_equations
        + 1, n_shells + 1), index 0 unused, as State's arrays); None when the solver does not report them (YREC's
        default does not).
    reason : str
        Why it failed ('' when converged): e.g. 'diverged', 'not converged at level 4'.
    """

    converged: bool
    iterations: int
    residuals: np.ndarray | None = None
    reason: str = ''


class SolverBase(Family):
    """The structure solver: the Henyey iteration (CRRECT's levels 1-4), whose loop over the shells (COEFFT) calls the
    eos, opacity, convection, and network families' kernels, and whose outer boundary condition is the translated
    SURFBC's (nothing calls the atmosphere family's `boundary` yet).

    Room for later directions (nothing new built, nothing ruled out):

    - Derivatives: the solver takes the derivatives its equations need (of pressure, energy, opacity, the burning
      rates, ... with respect to density, temperature, composition) from the physics families' outputs, never by
      differentiating a family itself, so that a family may supply them its own way (analytic, tabulated, or
      automatic differentiation).
    - Diagnostics: `residuals(state)` reports the equations' residuals per shell, and a SolveResult may carry them.
    - Failure: a failed solve returns SolveResult(converged=False, ...) and leaves the retry to the Model (from
      `start`, with a shorter step: run.retry_failed_step, on by default, as in YREC).
    - Settings (iteration counts, tolerances, damping) belong to the solver's own configuration, not to the
      signature of `__call__`.
    """

    NAME = 'solver'
    ROUTINES = ('crrect', 'coefft', 'hsolve', 'reduce')

    def __call__(self, state: State, start: State | None, physics: Physics | None, timestep: float) -> SolveResult:
        """Solve the structure at fixed composition over one step, in place.

        Parameters
        ----------
        state : State
            log_pressure, log_temperature, log_radius, luminosity, ... changed in place; state.timestep is set to
            `timestep` (YREC's DELTS, negative for a step that does not age the star) and state.diverged to whether
            the iteration failed.
        start : State or None
            The start of the step (levels 3 and 4 restart burning and mixing from YREC's start-of-step copies,
            which State holds as its 'old' fields; the default does not read `start`).
        physics : Physics or None
            The families the solver's stage calls between iterations (convection's mixing of the zones, rotation);
            None: YREC's.
        timestep : float
            s; negative when the star is not aged (YREC: DELTS = -ABS(DELTS), a rescaling step).

        Returns
        -------
        SolveResult

        """
        return super().__call__(state, start, physics, timestep)

    def residuals(self, state: State) -> np.ndarray:
        """The structure equations' residuals per shell on `state`, for diagnostics: shape (n_equations + 1,
        n_shells + 1), index 0 unused. Not every solver provides them (NotImplementedError)."""

        raise NotImplementedError(f"{type(self).__name__}.residuals: not provided")


class TimestepBase(Family):
    """Choosing the next step's length. Its controls (YREC's ATIME limits, or any other) are the family's own
    configuration, not arguments: `__call__` sees only the star now and at the start of the step."""

    NAME = 'timestep'
    ROUTINES = ('htimer', 'ytime', 'xtime')

    def __call__(self, state: State, start: State | None) -> float:
        """The next time step.

        Parameters
        ----------
        state, start : State
            The star now and at the start of the step (the default reads YREC's start-of-step copies in State,
            not `start`).

        Returns
        -------
        float
            The next step, s (YREC's DELTS); the State's timestep fields are set in place.

        """
        return super().__call__(state, start)

    def ages(self, state: State) -> bool:
        """Whether this step ages the star, read at the step's start; False for a step at zero time (a rescaled
        model relaxed), which the solver then takes with a negative time step (YREC's convention). Default True."""

        return True

    def advance_age(self, state: State) -> None:
        """The age advanced by the step (after the composition stage; YREC's DDAGE, DAGE). Default: the
        step in years (state.timestep / 3.1558e7 s, YREC's CSECYR) added to the age in Gyr."""

        state.step_years = state.timestep / 3.1558e7
        state.age = state.age + 1.0e-9 * state.step_years

    def counts_model(self, state: State) -> bool:
        """Whether this step adds one to the model number (YREC: not on a pure rescaling kind card).
        Default True."""

        return True


class RezonerBase(Family):
    """Placing the shells, and the shells' bookkeeping: the edges of the convective core, the surface convection
    zone and the hydrogen shell, which the rezoning and the time step read, and the fitting point. Its controls
    (YREC's HPTTOL, fine zoning, ...) are the family's own configuration, not arguments."""

    NAME = 'rezoner'
    ROUTINES = ('hpoint', 'findsh', 'getnewenv')

    def __call__(self, state: State) -> None:
        """Rezone the star in place: n_shells, the arrays, and YREC's start-of-step copies on the new shells.

        Parameters
        ----------
        state : State

        """
        return super().__call__(state)

    def locate_zones(self, state: State) -> None:
        """The edges of the convective core, the surface convection zone, and the hydrogen shell (core_shell,
        envelope_base_shell, shell_begin, shell_middle, shell_end, burning_shell), in place."""

        raise NotImplementedError(f"{type(self).__name__}.locate_zones: to wrap the translated findsh "
                                  "(main.f 1063-1064)")

    def restore_fitting_point(self, state: State) -> None:
        """Restore the earlier fitting point after accretion (state.new_fitting_point), in place. Nothing to do
        when the fitting point did not move, so a rezoner without an envelope fit need not provide it."""

        if not state.new_fitting_point:
            return
        raise NotImplementedError(f"{type(self).__name__}.restore_fitting_point: to wrap the translated "
                                  'getnewenv, fpft (main.f 1089-1097)')


@dataclass
class Numerics:
    """The three numerical families.

    Attributes
    ----------
    solver : SolverBase
    timestep : TimestepBase
    rezoner : RezonerBase

    """

    solver: SolverBase = field(default_factory=SolverBase)
    timestep: TimestepBase = field(default_factory=TimestepBase)
    rezoner: RezonerBase = field(default_factory=RezonerBase)

    @classmethod
    def yrec(cls) -> Numerics:
        """YREC's numerics: the defaults Solver, Timestep, Rezoner (they import the translated routines)."""

        from pyrec.numerics.rezoner import Rezoner
        from pyrec.numerics.solver import Solver
        from pyrec.numerics.timestep import Timestep
        return cls(solver=Solver(), timestep=Timestep(), rezoner=Rezoner())

    def families(self) -> dict[str, Family]:
        """The families by name."""

        return dict(vars(self))


# YREC's defaults, one module each in this folder, are loaded by their class names on first use
# (`from pyrec.numerics import Solver`), so that importing the base classes does not import YREC's routines.
_DEFAULTS = {"Solver": "solver", "Timestep": "timestep", "Rezoner": "rezoner"}


def __getattr__(name):
    if name in _DEFAULTS:
        import importlib
        return getattr(importlib.import_module(f"pyrec.numerics.{_DEFAULTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
