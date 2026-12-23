"""The Model: one star, advanced one step by `model()` through the stages of YREC's step (STAGES), in YREC's order.

Each stage calls a family; the families' base classes raise NotImplementedError
naming the translated routines their defaults wrap. Hooks run after each stage
(for plotting or stopping mid-step: a hook that returns True pauses the step,
and the next `model()` call resumes at the following stage).

Classes
-------
Model : One star: config, state, start, history, controls, physics, numerics.
Outcome : How a call of model() ended.
StepFailed : The structure did not converge (YREC stops the run).

Constants
---------
STAGES : The stages of one step, in order, each with the main.f lines and the translated routines it corresponds to.

"""

from __future__ import annotations

import enum
from collections.abc import Callable
from pathlib import Path

from pyrec.config import Config
from pyrec.history import History
from pyrec.mixing import advance_composition
from pyrec.numerics import Numerics
from pyrec.physics import Physics
from pyrec.state import State

# The stages of one step (docs/design.md, `Model` and State), with the translated routines each corresponds to (the
# Fortran lines of main.f).
STAGES = (
    ('controls', 'the controls, in order'),
    ('start', 'start = state.copy()'),
    ('mass_loss', 'massloss (main.f 771-775)'),
    ('composition', 'the start composition saved; mix (advance_composition: MIX at level 1 through the convection, '
                    'network, and diffusion families): burning, mixing, settling over the step; the age '
                    '(main.f 776-791)'),
    ('rezone', 'hpoint (main.f 813-846)'),
    ('structure', 'lirate88 (light elements at the start); crrect levels 1-4 (levels 3 and 4 with '
                  'advance_composition), '
                  'step_first_guess, step_store_rates, mixcz, and with rotation '
                  'getw, fpft in the structure-rotation iteration (main.f 849-1060)'),
    ('zones', 'findsh; convec, lirate88, liburn; getnewenv (main.f 1063-1097)'),
    ('timestep', 'htimer, the model number, the output (wrtout), the history row, the stopping conditions '
                 '(main.f 1101-1187)'),
)


class Outcome(enum.Enum):
    """How a call of model() ended."""

    NEXT = 'next'        # the step is done; go on
    END = 'end'          # a stopping condition is met
    PAUSED = 'paused'    # a hook paused the step; model() resumes it


class StepFailed(RuntimeError):
    """The structure did not converge, and no retry is left; YREC then stops the run (STARIN: RUN STOPPED)."""


Hook = Callable[['Model', str], object]       # hook(model, stage) -> True to pause
Output = Callable[['Model'], None]            # output(model): write the step's output
Control = Callable[['Model'], object]         # control(model): may change any setting or family; a mapping it
                                              # returns (name: value set) goes into the step's history row
# stop(model) -> True ends the Model's run (Outcome.END): in a case run, the kind card.
Stop = Callable[['Model'], bool]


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
        stop(model) -> bool, checked at the end of each step (YREC's ENDAGE, END_XCEN, ...: `yrec_stops`).
    hooks : list of callable
        hook(model, stage), run after each stage; a hook returning True pauses the step.
    outputs : list of callable
        output(model), run in the timestep stage after the model number (YREC's WRTOUT).
    storage : object or None
        Where the State lives when the families need it in a fixed place (pyrec.support.bridge.PyrecStorage, the
        translated code's own arrays, for YREC's defaults): it installs the families (`install`), binds the running
        Model's State (`bind`, at each model() call, so that a copy runs on the same storage), and loads and stores the
        State's module values around each stage (`load`, `store`). None: the State is plain arrays.
    physics : Physics
        Shared between copies (holds no state of the star).
    numerics : Numerics
        Shared between copies.
    paused_at : str or None
        The stage after which a hook paused the step.
    control_values : dict
        The values the controls returned at this step's start, written into its history row (so that a run that
        controls change can be reproduced from its history).
    retries : int
        Retries of the current step (when config run.retry_failed_step).
    retry_fields : tuple of str or None
        The State fields a retry restores from `start`; None: all of them. YREC's driver gives main.f's list, which
        leaves the routines' saved starting guesses as the failed step left them.
    retry_hooks : list of callable
        hook(model), run at each retry after the State is restored and the step shortened (YREC's driver: what
        main.f restores outside the State, label 15's flags, and main.f's line in the .short file).

    Class Attributes
    ----------------
    RETRY_FACTOR : float
        The step's shortening at each retry, from the step's start: the n-th retry runs with start.timestep *
        RETRY_FACTOR**n (main.f's halving).
    MAX_RETRIES : int
        Retries before StepFailed (main.f's NCUTMX).

    Methods
    -------
    model : Advance one step (or resume a paused one).
    run : Call model() until a stop condition (or n steps).
    copy : A branch: copies the data, shares physics and numerics.
    from_npz : A model from a saved State.

    """

    RETRY_FACTOR = 0.5   # Shortening of the step at each retry, from the step's start (main.f's).
    MAX_RETRIES = 5      # Retries before StepFailed (main.f's NCUTMX).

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
        self.control_values: dict = {}
        self.retries = 0
        self.retry_fields: tuple[str, ...] | None = None
        self.retry_hooks: list[Output] = []
        self.ages = True                     # whether the current step ages the star (TimestepBase.ages)
        self.stopped_by: Stop | None = None  # the stop that ended the run, if any
        self._outcome = Outcome.NEXT
        self.outputs: list[Output] = []
        self.storage = storage
        self._installed: tuple | None = None
        if storage is not None:
            # The Model installs its families (pyrec.support.hook: its chains call these instances' kernels).
            storage.install(self.physics, self.numerics)
            self._installed = self._family_ids()

    def _reinstall(self) -> None:
        """The families installed again when one was replaced since the last install, so that the compiled chains
        are generated anew with it (pyrec.support.hook); nothing when none was."""

        if self._installed is not None and self._family_ids() != self._installed:
            self.storage.install(self.physics, self.numerics)
            self._installed = self._family_ids()

    def _family_ids(self) -> tuple:
        """Which family instances the Model holds now (their ids, by name), to see whether one was replaced."""

        return tuple((name, id(f)) for name, f in {**self.physics.families(), **self.numerics.families()}.items())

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
            The structure did not converge, and no retry is left (or retries are off: run.retry_failed_step).

        """
        names = [name for name, _ in STAGES]
        i = 0 if self.paused_at is None else names.index(self.paused_at) + 1
        self.paused_at = None
        if i == 0:
            self.retries = 0
        storage = self.storage
        if storage is not None:
            if i == 0:
                self._reinstall()            # a family replaced between steps (by a hook, or by hand)
            storage.bind(self)               # this Model's State in the families' storage
        while i < len(names):
            name = names[i]
            if storage is not None:
                storage.load(self.state)
            restart = getattr(self, f"_stage_{name}")()
            if storage is not None:
                storage.store(self.state)
                if name == 'controls':
                    self._reinstall()        # a control's `model.physics.opacity = ...`: in force from this step
            if restart:                      # a failed structure, retried from `start`
                self._retry()                # after the store, which would put the failed step's values back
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

        self.control_values = {}
        for control in self.controls:
            values = control(self)
            if values:                       # a mapping of the values the control set, for the history row
                self.control_values.update(values)

    def _stage_start(self) -> None:
        """Stage 2: the start of the step: the State copied into `start` (where a failed structure is retried
        from), and whether the step ages the star. (YREC's start-of-step composition, saved after mass loss, is the
        composition stage's network.save_start.)"""

        # The step before's start State takes the values in place (a quarter of a new copy's time: no arrays to
        # allocate); nothing keeps it past its step (a branch copies it, Model.copy).
        if self.start is None or self.start is self.state:
            self.start = self.state.copy()
        else:
            self.start.assign(self.state)
        self.ages = self.numerics.timestep.ages(self.state)   # main.f 762-770, before mass loss

    def _stage_mass_loss(self) -> None:
        """Stage 3: mass loss or accretion, on a step that ages the star (main.f 771); the family may shorten
        the step."""

        if self.ages:
            loss = self.physics.mass_loss
            self.state.timestep = loss(self.state, self.state.timestep)
            self.control_values.update(getattr(loss, 'step_values', {}))     # a retried step's replace the failed try's

    def _stage_composition(self) -> None:
        """Stage 4, on a step that ages the star: the start-of-step composition saved (network.save_start), then
        burning, mixing, and settling with the current structure (YREC's MIX at level 1: the composition operator,
        pyrec.mixing.advance_composition, which calls the convection, network, and diffusion families in MIX's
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
        """Stage 6: the structure solved; on failure, True to retry the step (`_retry`) or StepFailed. A step that
        does not age the star is not retried (its solve would be the same)."""

        # A step that does not age the star is solved with a negative time step (main.f 876-877).
        timestep = self.state.timestep if self.ages else -abs(self.state.timestep)
        self.physics.network.light_elements_start(self.state)        # main.f 849-866, before the solver
        result = self.numerics.solver(self.state, self.start, self.physics, timestep)
        if result.converged:
            return False
        if not self.config.get('run', 'retry_failed_step') or not self.ages or self.retries >= self.MAX_RETRIES:
            raise StepFailed(f"model {self.state.model_number}: the structure did not converge "
                             f"({result.iterations} iterations; retries {self.retries})")
        return True

    def _retry(self) -> None:
        """The step restarted from `start`: the State's retry_fields restored in place (so that a bound State stays
        bound), the step shortened (start.timestep * RETRY_FACTOR**retries), the retry hooks run."""

        self.retries += 1
        self.state.assign(self.start, self.retry_fields)
        self.state.timestep = self.start.timestep * self.RETRY_FACTOR ** self.retries
        self.state.timestep_htimer = abs(self.state.timestep)
        self.state.diverged = False
        for hook in self.retry_hooks:
            hook(self)

    def _stage_zones(self) -> None:
        """Stage 7, in YREC's order: the zones' edges (findsh), the light elements with the zones (convec,
        lirate88, liburn; when the network says they are due), the fitting point.

        The rotation runs inside the structure stage (YREC's structure-rotation iteration, ITDIF1), where
        the solver calls physics.rotation."""

        self.numerics.rezoner.locate_zones(self.state)        # findsh (main.f 1063-1064)
        if self.physics.network.light_elements_due(self.state, self.state.timestep):
            self.physics.convection.zones(self.state)
            self.physics.network.light_elements(self.state, self.start, self.state.timestep)
        self.numerics.rezoner.restore_fitting_point(self.state)

    def _stage_timestep(self) -> None:
        """Stage 8: the next step's length, the history row, the stopping conditions."""

        self.state.timestep = self.numerics.timestep(self.state, self.start)
        if self.numerics.timestep.counts_model(self.state):   # YREC's rule (main.f 1126)
            self.state.model_number += 1
        for output in self.outputs:
            output(self)
        self.history.append(self.state, **self.control_values)
        # The stops in turn until one is met (YREC's IF ... ELSE IF: a met stop skips the rest).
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
        new.control_values = dict(self.control_values)
        new.retries = self.retries
        new.retry_hooks = list(self.retry_hooks)
        new.ages = self.ages
        new.stopped_by = self.stopped_by
        new._outcome = self._outcome
        return new


def yrec_stops(config: Config | None = None) -> list[Stop]:
    """YREC's stopping conditions (main.f 1148-1187), in its order: ENDAGE; the central D, X, Y below END_DCEN,
    END_XCEN, END_YCEN (each printed); the star calibration (CHKSCAL, LCALST). Each is a callable stop(model) ->
    bool with an `outcome` ('end_kind': the kind card done; 'rescale': CHKSCAL matched, the next kind card); the
    first met ends the run, so a met ENDAGE skips the rest and a met abundance skips the calibration, as in main.f.

    The stops read the per-kind-card settings from the translated modules, where the run's setup
    put them (config is not read yet: its schema maps only end_age and end_central_x); they import those modules.

    """
    from pyrec.numerics.timestep import stops
    return stops()
