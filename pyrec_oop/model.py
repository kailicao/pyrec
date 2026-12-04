"""The Model: one star, advanced one step by `model()` through the stages of the design page, in YREC's order.

Each stage calls a family; the families' base classes raise NotImplementedError
naming the pyrec routines their defaults will wrap. Hooks run after each stage
(for plotting or stopping mid-step: a hook that returns True pauses the step,
and the next `model()` call resumes at the following stage).

Classes
-------
Model : One star: config, state, start, history, controls, physics, numerics.
Outcome : How a call of model() ended.
StepFailed : The structure did not converge (YREC stops the run).

Constants
---------
STAGES : The stages of one step, in order, with the pyrec code each replaces.

"""

from __future__ import annotations

import enum
from collections.abc import Callable
from pathlib import Path

from pyrec_oop.config import Config
from pyrec_oop.history import History
from pyrec_oop.mixing import advance_composition
from pyrec_oop.numerics import Numerics
from pyrec_oop.physics import Physics
from pyrec_oop.state import State

# The stages of one step (design page, "One step"), with main.py's lines (Fortran lines of main.f).
STAGES = (
    ('controls', 'the controls, in order'),
    ('start', 'start = state.copy()'),
    ('mass_loss', 'massloss (main.f 721-725)'),
    ('composition', 'the start composition saved; mix (advance_composition: MIX at level 1 through the convection, '
                    'network, and diffusion families): burning, mixing, settling over the step; the age '
                    '(main.f 726-741)'),
    ('rezone', 'hpoint (main.f 763-796)'),
    ('structure', 'lirate88 (light elements at the start); crrect levels 1-4 (levels 3 and 4 with '
                  'advance_composition), '
                  'step_first_guess, step_store_rates, mixcz, and with rotation '
                  'getw, fpft in the structure-rotation iteration (main.f 799-1010)'),
    ('zones', 'findsh; convec, lirate88, liburn; getnewenv (main.f 1013-1047)'),
    ('timestep', 'htimer, the model number, the output (wrtout), the history row, the stopping conditions '
                 '(main.f 1051-1126)'),
)


class Outcome(enum.Enum):
    """How a call of model() ended."""

    NEXT = 'next'        # the step is done; go on
    END = 'end'          # a stopping condition is met
    PAUSED = 'paused'    # a hook paused the step; model() resumes it


class StepFailed(RuntimeError):
    """The structure did not converge; without retry, YREC stops the run (STARIN: RUN STOPPED)."""


Hook = Callable[['Model', str], object]       # hook(model, stage) -> True to pause
Output = Callable[['Model'], None]            # output(model): write the step's output
Control = Callable[['Model'], None]           # control(model): may change any setting or family
Stop = Callable[['Model'], bool]              # stop(model) -> True to end the run


class Model:
    """One star at one time; model() advances it by one step.

    Attributes
    ----------
    config : Config
    state : State
        The star now.
    start : State
        The star at the start of the step (None before the first step).
    history : History
    controls : list of callable
        control(model), run at the start of each step, in order.
    stops : list of callable
        stop(model) -> bool, checked at the end of each step (YREC's ENDAGE, END_XCEN, ...
        to be built from the config: `yrec_stops`).
    hooks : list of callable
        hook(model, stage), run after each stage; a hook returning True pauses the step.
    outputs : list of callable
        output(model), run in the timestep stage after the model number (YREC's WRTOUT).
    storage : object or None
        Where the State lives when the families need it in a fixed place (pyrec_oop.bridge.PyrecStorage,
        pyrec's own arrays, for YREC's defaults): it installs the families (`install`), binds the running Model's
        State (`bind`, at each model() call, so that a copy runs on the same storage), and loads and stores the
        State's module values around each stage (`load`, `store`). None: the State is plain arrays.
    physics : Physics
        Shared between copies (holds no state of the star).
    numerics : Numerics
        Shared between copies.
    paused_at : str or None
        The stage after which a hook paused the step.
    retries : int
        Retries of the current step (when config run.retry_failed_step).

    Class Attributes
    ----------------
    RETRY_FACTOR : float
        The step's shortening at each retry (not YREC's; a placeholder).
    MAX_RETRIES : int
        Retries before giving up.

    Methods
    -------
    model : Advance one step (or resume a paused one).
    run : Call model() until a stop condition (or n steps).
    copy : A branch: copies the data, shares physics and numerics.
    from_npz : A model from a saved State.

    """

    RETRY_FACTOR = 0.5   # Shortening of the step at each retry (a placeholder; not YREC's).
    MAX_RETRIES = 4      # Retries before StepFailed.

    def __init__(self, config: Config, state: State, physics: Physics | None = None,
                 numerics: Numerics | None = None, storage=None) -> None:
        self.config = config
        self.state = state
        self.start: State | None = None
        self.history = History()
        self.controls: list[Control] = []
        self.stops: list[Stop] = []
        self.hooks: list[Hook] = []
        self.physics = physics if physics is not None else Physics()
        self.numerics = numerics if numerics is not None else Numerics()
        self.paused_at: str | None = None
        self.retries = 0
        self.ages = True                     # whether the current step ages the star (TimestepBase.ages)
        self.stopped_by: Stop | None = None  # the stop that ended the run, if any
        self._outcome = Outcome.NEXT
        self.outputs: list[Output] = []
        self.storage = storage
        if storage is not None:
            # The Model installs its families (pyrec's hook: its chains call these instances' kernels).
            storage.install(self.physics, self.numerics)

    @classmethod
    def from_npz(cls, path: str | Path, config: Config, physics: Physics | None = None,
                 numerics: Numerics | None = None) -> Model:
        """A model from a State saved with State.to_npz (a branch from a saved model)."""

        return cls(config, State.from_npz(path), physics, numerics)

    # --- The step ---------------------------------------------------------------------------------------------

    def model(self) -> Outcome:
        """Advance the star one step, stage by stage (STAGES), running the hooks after each.

        Returns
        -------
        Outcome
            NEXT, END (a stop condition met), or PAUSED (a hook asked; call again to resume).

        Raises
        ------
        StepFailed
            The structure did not converge and retries are off (the default: YREC stops).

        """
        names = [name for name, _ in STAGES]
        i = 0 if self.paused_at is None else names.index(self.paused_at) + 1
        self.paused_at = None
        if i == 0:
            self.retries = 0
        storage = self.storage
        if storage is not None:
            storage.bind(self)               # this Model's State in the families' storage
        while i < len(names):
            name = names[i]
            if storage is not None:
                storage.load(self.state)
            restart = getattr(self, f"_stage_{name}")()
            if storage is not None:
                storage.store(self.state)
            if restart:                      # a failed structure, retried from `start`
                i = names.index('mass_loss')
                continue
            # Every hook runs; any True pauses (after the last stage there is nothing to pause).
            pause = [hook(self, name) is True for hook in self.hooks]
            if any(pause) and i + 1 < len(names):
                self.paused_at = name
                return Outcome.PAUSED
            i += 1
        return self._outcome

    def run(self, n_steps: int | None = None) -> Outcome:
        """Call model() until a stop condition, or for n_steps steps (pauses are resumed at once)."""

        done = 0
        while n_steps is None or done < n_steps:
            outcome = self.model()
            if outcome is Outcome.PAUSED:
                continue
            done += 1
            if outcome is Outcome.END:
                return outcome
        return Outcome.NEXT

    # Each stage returns True only to restart the step from `start` (retry).

    def _stage_controls(self) -> None:
        """Stage 1: the controls, in order."""

        for control in self.controls:
            control(self)

    def _stage_start(self) -> None:
        """Stage 2: the start of the step. (YREC saves the start-of-step composition after mass loss:
        not yet followed.)"""

        # The step before's start State takes the values in place (a quarter of a new copy's time: no arrays to
        # allocate); nothing keeps it past its step (a branch copies it, Model.copy).
        if self.start is None or self.start is self.state:
            self.start = self.state.copy()
        else:
            self.start.assign(self.state)
        self.ages = self.numerics.timestep.ages(self.state)   # OOP numerics: main.f 712-720, before mass loss

    def _stage_mass_loss(self) -> None:
        """Stage 3: mass loss or accretion, on a step that ages the star (main.f 721); the family may shorten
        the step."""

        if self.ages:
            self.state.timestep = self.physics.mass_loss(self.state, self.state.timestep)

    def _stage_composition(self) -> None:
        """Stage 4, on a step that ages the star: the start-of-step composition saved (network.save_start), then
        burning, mixing, and settling with the current structure (YREC's MIX at level 1: the composition operator,
        pyrec_oop.mixing.advance_composition, which calls the convection, network, and diffusion families in MIX's
        order), the zones' edges JCORE and JENV kept in the State, then the age (timestep.advance_age)."""

        if not self.ages:
            return
        st = self.state
        self.physics.network.save_start(st)
        zones = advance_composition(st, self.physics, st.timestep, 1)
        st.core_shell, st.envelope_base_shell = zones.core_shell, zones.envelope_base_shell
        self.numerics.timestep.advance_age(st)

    def _stage_rezone(self) -> None:
        """Stage 5: the shells placed."""

        self.numerics.rezoner(self.state)

    def _stage_structure(self) -> bool:
        """Stage 6: the structure solved; on failure, retry from `start` with a shorter step, or stop."""

        # OOP numerics: a step that does not age the star is solved with a negative time step (main.f 826-827).
        timestep = self.state.timestep if self.ages else -abs(self.state.timestep)
        self.physics.network.light_elements_start(self.state)        # main.f 799-816, before the solver
        result = self.numerics.solver(self.state, self.start, self.physics, timestep)
        if result.converged:
            return False
        if not self.config.get('run', 'retry_failed_step') or self.retries >= self.MAX_RETRIES:
            raise StepFailed(f"model {self.state.model_number}: the structure did not converge "
                             f"({result.iterations} iterations; retries {self.retries})")
        self.retries += 1
        timestep = self.start.timestep * self.RETRY_FACTOR ** self.retries
        self.state.assign(self.start)        # in place, so that a bound State stays bound
        self.state.timestep = timestep
        return True

    def _stage_zones(self) -> None:
        """Stage 7, in YREC's order: the zones' edges (findsh), the light elements with the zones (convec,
        lirate88, liburn; when the network says they are due), the fitting point.

        The rotation runs inside the structure stage (YREC's structure-rotation iteration, ITDIF1), where
        the solver calls physics.rotation."""

        self.numerics.rezoner.locate_zones(self.state)        # OOP numerics: findsh (main.f 1013-1014)
        if self.physics.network.light_elements_due(self.state, self.state.timestep):
            self.physics.convection.zones(self.state)
            self.physics.network.light_elements(self.state, self.start, self.state.timestep)
        self.numerics.rezoner.restore_fitting_point(self.state)

    def _stage_timestep(self) -> None:
        """Stage 8: the next step's length, the history row, the stopping conditions."""

        self.state.timestep = self.numerics.timestep(self.state, self.start)
        if self.numerics.timestep.counts_model(self.state):   # YREC's rule (main.f 1077)
            self.state.model_number += 1
        for output in self.outputs:
            output(self)
        self.history.append(self.state)
        # OOP numerics: the stops in turn until one is met (YREC's IF ... ELSE IF: a met stop skips the rest).
        self.stopped_by = next((stop for stop in self.stops if stop(self)), None)
        self._outcome = Outcome.END if self.stopped_by is not None else Outcome.NEXT

    # --- Branching --------------------------------------------------------------------------------------------

    def copy(self) -> Model:
        """A branch: copies state, start, config, history, controls, stops, and hooks; shares physics and numerics."""

        new = Model.__new__(Model)
        new.__dict__.update(self.__dict__)   # physics, numerics, storage shared (no second install)
        new.config = self.config.copy()
        new.state = self.state.copy()
        new.start = None if self.start is None else self.start.copy()
        new.history = self.history.copy()
        new.controls = list(self.controls)
        new.stops = list(self.stops)
        new.hooks = list(self.hooks)
        new.outputs = list(self.outputs)
        new.paused_at = self.paused_at
        new.retries = self.retries
        new.ages = self.ages
        new.stopped_by = self.stopped_by
        new._outcome = self._outcome
        return new


def yrec_stops(config: Config | None = None) -> list[Stop]:
    """YREC's stopping conditions (main.f 1087-1126), in its order: ENDAGE; the central D, X, Y below END_DCEN,
    END_XCEN, END_YCEN (each printed); the star calibration (CHKSCAL, LCALST). Each is a callable stop(model) ->
    bool with an `outcome` ('end_kind': the kind card done; 'rescale': CHKSCAL matched, the next kind card); the
    first met ends the run, so a met ENDAGE skips the rest and a met abundance skips the calibration, as in main.f.

    The stops read the per-kind-card settings from pyrec's modules, where the run's setup
    put them (config is not read yet: its schema maps only end_age and end_central_x); they import pyrec.

    """
    from pyrec_oop.timestep.default import stops
    return stops()
