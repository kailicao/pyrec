"""Many stars above the Model: a grid of Models.

Classes
-------
Grid : One Model per point of a configuration's grid axes.
CaseRun : A grid's point, or a calibration's try, that is a whole case run (pyrec.runner.run), in a folder of its own.

Functions
---------
case_runs : The make_model of Grid and Grid.calibrate for case runs: each point or try a CaseRun.
sun_measure : A solar calibration's measure: log L and log R (solar units) at the run's last row.
sun_and_z_over_x_measure : The same with the surface's Z/X, for a calibration of Z too.
teff_at_log_g : A measure: the effective temperature on the giant branch at a given log g.

A calibration is a feature of the Grid (Grid.calibrate): Its tries are the grid's points, each a Model run with some
settings changed (a solar calibration's mixing length and X, say) until what it measures (L and R at the Sun's age)
matches a target. YREC's own solar and star calibrations, between the kind cards of one run, are pyrec.calibration's.

"""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from pyrec.config import Config
from pyrec.model import Model, Outcome
from pyrec.state import State


class Grid:
    """One Model per grid point (Config.expand); YREC's kind cards are a small grid.

    Attributes
    ----------
    config : Config
        The configuration with its axes.
    models : list of Model
        One per point, each from a copy of the starting state.
    points : list of dict
        Each model's axis values, {(group, name): value}; a calibration's, its settings' values.
    calibrated : Model or None
        A calibration's model that matched its target (Grid.calibrate); None otherwise.
    errors : dict
        The points whose runs stopped with an error, {index: the error} (on_error='keep').

    Methods
    -------
    calibrate : A calibration: settings changed, try by try, until a run matches a target.
    from_models : A Grid of models already run.
    run : Run every model: one after another, or, a grid of case runs (`case_runs`), several at once.

    """

    def __init__(self, config: Config, state: State | None, mode: str = 'product',
                 make_model: Callable[[Config, State], Model] = Model) -> None:
        self.config = config
        axes = config.axes()
        configs = config.expand(mode)
        self.models = [make_model(c, state.copy() if state is not None else None) for c in configs]
        self.points = [{(g, n): c.get(g, n) for g, n, _ in axes} for c in configs]
        self.calibrated = None
        self.errors = {}

    @classmethod
    def calibrate(cls, config: Config, state: State | None, adjust: Sequence[tuple],
                  measure: Callable[[Model], Sequence[float]], target: Sequence[float],
                  tolerance: float | Sequence[float], *, delta: float | Sequence[float] = 0.01, max_tries: int = 15,
                  n_steps: int | None = None, make_model: Callable[[Config, State], Model] = Model,
                  processes: int = 1) -> Grid:
        """A calibration: the settings `adjust` changed until a Model run from `state` matches `target`.

        Each try is a Model made from a copy of `config` with the settings' values and a copy of `state`, run (to its
        end, or `n_steps` steps); the grid's models and points are the tries, in order. The values move by Newton's
        method on measure(model) - target, with a Jacobian from one finite difference per setting (`delta`), then
        Broyden's update after each try.

        Parameters
        ----------
        config : Config
            A configuration with no axes; it holds the settings' starting values.
        state : State or None
            The starting state, copied for each try (None for case runs, which start from the configuration's
            starting model: `case_runs`).
        adjust : sequence of tuple, or of lists of tuples
            The settings: (group, name) for a scalar, or for every element of a vector setting (the same value for
            each kind card); (group, name, i) for element i of one. A list of them is one value set in each of its
            places, such as X on every kind card and in the starting model's rescaling:
            [('run', 'envelope_x'), ('unmapped', 'rsclx', 0)].
        measure : callable
            measure(model) -> the values to match, from a model that has run (its history, its state).
        target, tolerance : sequence of float
            The values to match, and how close each must come (a float: the same for all).
        delta : float or sequence of float, optional
            Each setting's step for the finite differences.
        max_tries : int, optional
            Runs before the calibration gives up (YREC's solar calibration: 14 cycles).
        n_steps : int, optional
            Steps per run; None: each run to its end.
        make_model : callable, optional
            make_model(config, state) -> Model, or an object with Model's run() and history (a test's stand-in;
            `case_runs(folder)` for whole case runs, each try a CaseRun).
        processes : int, optional
            Runs at once, for whole case runs: the finite differences' (one per setting), which do not depend on one
            another. The tries and their order are the same as with 1.

        Returns
        -------
        Grid
            Its models and points (keyed by each setting's tuple, the first of a list) the tries;
            `calibrated` the try that matched, or None after `max_tries`.

        """
        from pyrec.runner import run_points
        if config.is_grid():
            raise ValueError('Grid.calibrate: a configuration with no axes')
        places = [[tuple(k) for k in a] if isinstance(a, list) else [tuple(a)] for a in adjust]
        keys = [p[0] for p in places]                # each value's name in `points`: the first of its places
        target_ = np.asarray(target, dtype=float)
        tol = np.broadcast_to(np.asarray(tolerance, dtype=float), target_.shape)
        dx = np.broadcast_to(np.asarray(delta, dtype=float), (len(keys),))

        def value(key: tuple) -> float:
            v = config.get(key[0], key[1])
            if v is None:
                raise ValueError(f'Grid.calibrate: {key[0]}.{key[1]} is not set in the configuration')
            if len(key) == 2 and isinstance(v, (list, tuple, np.ndarray)):
                if len(set(v)) != 1:
                    raise ValueError(f'Grid.calibrate: {key[0]}.{key[1]} holds different values, {list(v)}: name one '
                                     'element, or start from equal ones')
                return float(v[0])
            return float(v[key[2]] if len(key) == 3 else v)

        def with_values(x: np.ndarray) -> Config:
            c = config.copy()
            for key, v in ((key, v) for p, v in zip(places, x) for key in p):
                group = c.settings.setdefault(key[0], {})
                old = c.get(key[0], key[1])
                if len(key) == 3:
                    vector = list(old)
                    vector[key[2]] = float(v)
                    group[key[1]] = vector
                elif isinstance(old, (list, tuple, np.ndarray)):
                    group[key[1]] = [float(v)] * len(old)
                else:
                    group[key[1]] = float(v)
            return c

        new = cls.__new__(cls)
        new.config, new.models, new.points, new.calibrated, new.errors = config, [], [], None, {}

        def tries(xs: list[np.ndarray]) -> list[np.ndarray]:
            """The tries at each of xs, run (at once where asked for): measure - target for each, up to one that
            matches."""
            models = [make_model(with_values(x), state.copy() if state is not None else None) for x in xs]
            if processes != 1 and not all(isinstance(m, CaseRun) for m in models):
                raise ValueError('Grid.calibrate: processes is for whole case runs (make_model=case_runs(folder))')
            if processes == 1:
                done = _run_each(models, n_steps)
            else:
                run_points(lambda k: models[k].run(n_steps), len(models), _count(processes), 'raise')
                done = iter(models)
            out = []
            for x, model in zip(xs, done):
                new.models.append(model)
                new.points.append({key: float(v) for key, v in zip(keys, x)})
                out.append(np.asarray(measure(model), dtype=float) - target_)
                if np.all(np.abs(out[-1]) <= tol):
                    new.calibrated = model
                    break
            return out

        # Step 1: the start, and one try per setting for the Jacobian.
        starts = [[value(k) for k in p] for p in places]
        for p, v in zip(places, starts):
            if not np.allclose(v, v[0], rtol=1e-9, atol=0.0):
                raise ValueError(f'Grid.calibrate: one value for {p}, which start from different ones, {v}')
        x = np.array([v[0] for v in starts])
        r = tries([x])[0]
        if new.calibrated is not None:
            return new
        near = [x + dx[i] * (np.arange(len(keys)) == i) for i in range(len(keys))]
        differences = tries(near)
        if new.calibrated is not None:
            return new
        jac = np.column_stack([(ri - r) / dx[i] for i, ri in enumerate(differences)])

        # Step 2: Newton's steps, the Jacobian updated after each (Broyden), until a try matches.
        while len(new.models) < max_tries:
            step = np.linalg.lstsq(jac, -r, rcond=None)[0]
            r1 = tries([x + step])[0]
            if new.calibrated is not None:
                break
            jac += np.outer(r1 - r - jac @ step, step) / (step @ step)
            x, r = x + step, r1
        return new

    @classmethod
    def from_models(cls, config: Config, models: list[Model], mode: str = 'product') -> Grid:
        """A Grid of models already run (pyrec.runner.run on a configuration with axes), one per point."""

        new = cls.__new__(cls)
        new.config = config
        new.models = models
        new.points = [{(g, n): c.get(g, n) for g, n, _ in config.axes()} for c in config.expand(mode)]
        new.calibrated = None
        new.errors = {}
        return new

    def run(self, n_steps: int | None = None, processes: int = 1, on_error: str = 'raise') -> list[Outcome | None]:
        """Run the models; their histories stay on each model.

        Parameters
        ----------
        n_steps : int, optional
            Steps per model; None: each to its end (a case run's only choice).
        processes : int, optional
            Runs at once, for a grid of case runs (`Grid(config, None, make_model=case_runs(folder))`), each in a
            child process of its own; 0 or less: one per core this process may use. Models of this process share its
            translated modules, so they run one after another.
        on_error : str, optional
            A run that stops with an error stops no other; then 'raise' that error, or 'keep' it in `errors`.

        Returns
        -------
        list of Outcome or None
            How each run ended; None where it stopped with an error.

        """
        from pyrec.runner import run_points
        if processes != 1 and not all(isinstance(m, CaseRun) for m in self.models):
            raise ValueError("Grid.run: the models share this process's translated modules, so they run one after "
                             'another; a grid of case runs, Grid(config, None, make_model=case_runs(folder)), runs in '
                             'parallel')
        outcomes, self.errors = run_points(lambda i: self.models[i].run(n_steps), len(self.models),
                                           _count(processes), on_error)
        return outcomes


def _run_each(models: list, n_steps: int | None):
    """The models, each run just before it is taken."""

    for model in models:
        model.run(n_steps)
        yield model


def _count(processes: int) -> int:
    """The runs at once: `processes`, or one per core this process may use where it is 0 or less."""

    if processes > 0:
        return processes
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)


class CaseRun:
    """A grid's point, or a try of Grid.calibrate, that is a whole case run: run() runs its
    configuration through pyrec.runner.run, in its own folder and a child process (so that the translated modules
    start afresh for each), and keeps what the run returns.

    Attributes
    ----------
    config : Config
        The try's configuration.
    output : Path
        The run's folder.
    model : Model or None
        The Model pyrec.runner.run returned (None before the run).
    history, state, files
        The run's history, final State, and YREC's output files (the Model's), once it has run.

    """

    def __init__(self, config: Config, output: str | Path, **run_options) -> None:
        self.config = config
        self.output = Path(output)
        self.options = run_options
        self.model = None

    def run(self, n_steps: int | None = None) -> Outcome:
        """The case run, to its end; a case is cut short by its configuration (run.models_per_kind_card), so
        n_steps must be None."""

        if n_steps is not None:
            raise ValueError('CaseRun.run: a case runs to its end; cut it with run.models_per_kind_card')
        from pyrec.runner import run as run_case
        self.model = run_case(self.config, self.output, process='child', **self.options)
        return Outcome.END

    @property
    def history(self):
        return self.model.history if self.model is not None else None

    @property
    def state(self):
        return self.model.state if self.model is not None else None

    @property
    def files(self) -> dict:
        return getattr(self.model, 'files', {}) if self.model is not None else {}


def case_runs(output: str | Path, name: str = 'try', **run_options) -> Callable[[Config, State | None], CaseRun]:
    """The make_model of Grid and Grid.calibrate for whole case runs: run i goes in `output`/<name>_NNN, with
    pyrec.runner.run's options (yrec_input, yrec_start, private_start, screen, families, launcher, ...).

    Examples: a solar calibration of the mixing length, X, and Z (each on every kind card, X and Z in the starting
    model's rescaling too), from a solar model's configuration that ends at the Sun's age, and a grid of masses, eight
    runs at once. `folders` names YREC's input and starting models (or set YREC_INPUT and YREC_START). The tables made
    for one Z (`opacity.surface_table_z`, `eos.opal2006_table`) stay the configuration's: near enough for a
    calibration's small changes, not for a grid in Z (docs/options.md)::

        config = Config.load('tutorials/yaml/Test_solarGS98_dif.yaml')
        folders = {'yrec_input': 'yrec/input', 'yrec_start': 'yrec/startmodels', 'private_start': True}
        x = [('run', 'envelope_x'), ('unmapped', 'rsclx')]
        z = [('run', 'envelope_z'), ('unmapped', 'rsclz')]
        grid = Grid.calibrate(config, None, [('convection', 'mixing_length'), x, z], sun_and_z_over_x_measure,
                              (0.0, 0.0, 0.0231), (5e-6, 5e-6, 2e-5), delta=(0.02, 0.002, 0.0005), processes=3,
                              make_model=case_runs('calibration', **folders))
        config.settings['unmapped']['rsclm'] = {'axis': [[0.9], [1.0], [1.1]]}
        grid = Grid(config, None, make_model=case_runs('masses', 'mass', **folders))
        grid.run(processes=8, on_error='keep')

    """
    counter = itertools.count()

    def make(config: Config, state: State | None) -> CaseRun:
        return CaseRun(config, Path(output) / f"{name}_{next(counter):03d}", **run_options)
    return make


def sun_measure(model) -> tuple[float, float]:
    """log L and log R in solar units at the run's last row (its history's 'log_luminosity' and 'log_radius'),
    the solar calibration's values, matched against (0, 0) at the Sun's age."""

    h = model.history
    return float(h['log_luminosity'][-1]), float(h['log_radius'][-1])


def sun_and_z_over_x_measure(model) -> tuple[float, float, float]:
    """sun_measure's two values and the surface's Z/X at the run's last row: a solar calibration of the mixing length,
    X, and Z together, matched against (0, 0, the mixture's Z/X) at the Sun's age."""

    h = model.history
    return (*sun_measure(model), float(h['surface_z'][-1] / h['surface_x'][-1]))


def teff_at_log_g(log_g: float) -> Callable[[object], tuple[float]]:
    """A measure for an RGB calibration: log Teff where the giant branch reaches `log_g`, interpolated linearly in
    log g between the two rows around it, on the rows after the main sequence (those with a helium core,
    history's 'he_core_mass' > 0) and before log g first rises again (the bump or the tip)."""

    def measure(model) -> tuple[float]:
        h = model.history
        g, t, core = h['log_g'], h['log_teff'], h['he_core_mass']
        rows = np.flatnonzero(core > 0.0)
        if rows.size < 2:
            raise ValueError('teff_at_log_g: the run has no giant branch (no helium core in its history)')
        for i, j in zip(rows[:-1], rows[1:]):
            if g[j] > g[i]:
                break
            if g[j] <= log_g <= g[i]:
                w = (g[i] - log_g) / (g[i] - g[j]) if g[i] != g[j] else 0.0
                return (float(t[i] + w * (t[j] - t[i])),)
        raise ValueError(f'teff_at_log_g: the giant branch does not reach log g = {log_g}')
    return measure
