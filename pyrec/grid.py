"""Many stars above the Model: a grid of Models.

Classes
-------
Grid : One Model per point of a configuration's grid axes.

A calibration is a feature of the Grid (Grid.calibrate): Its tries are the grid's points, each a Model run with some
settings changed (a solar calibration's mixing length and X, say) until what it measures (L and R at the Sun's age)
matches a target. YREC's own solar and star calibrations, between the kind cards of one run, are pyrec.calibration's.

"""

from __future__ import annotations

from collections.abc import Callable, Sequence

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

    Methods
    -------
    calibrate : A calibration: settings changed, try by try, until a run matches a target.
    from_models : A Grid of models already run.
    run : Run every model (serially; parallel processes not yet).

    """

    def __init__(self, config: Config, state: State, mode: str = 'product',
                 make_model: Callable[[Config, State], Model] = Model) -> None:
        self.config = config
        axes = config.axes()
        configs = config.expand(mode)
        self.models = [make_model(c, state.copy()) for c in configs]
        self.points = [{(g, n): c.get(g, n) for g, n, _ in axes} for c in configs]
        self.calibrated = None

    @classmethod
    def calibrate(cls, config: Config, state: State, adjust: Sequence[tuple],
                  measure: Callable[[Model], Sequence[float]], target: Sequence[float],
                  tolerance: float | Sequence[float], *, delta: float | Sequence[float] = 0.01, max_tries: int = 15,
                  n_steps: int | None = None, make_model: Callable[[Config, State], Model] = Model) -> Grid:
        """A calibration: the settings `adjust` changed until a Model run from `state` matches `target`.

        Each try is a Model made from a copy of `config` with the settings' values and a copy of `state`, run (to its
        end, or `n_steps` steps); the grid's models and points are the tries, in order. The values move by Newton's
        method on measure(model) - target, with a Jacobian from one finite difference per setting (`delta`), then
        Broyden's update after each try.

        Parameters
        ----------
        config : Config
            A configuration with no axes; it holds the settings' starting values.
        state : State
            The starting state, copied for each try.
        adjust : sequence of tuple
            The settings: (group, name) for a scalar, (group, name, i) for element i of a vector setting.
        measure : callable
            measure(model) -> the values to match, from a model that has run (its history, its state).
        target, tolerance : sequence of float
            The values to match, and how close each must come (a float: the same for all).
        delta : float or sequence of float, optional
            Each setting's step for the finite differences.
        max_tries : int, optional
            Runs before the calibration gives up (YREC's solar calibration: 15).
        n_steps : int, optional
            Steps per run; None: each run to its end.
        make_model : callable, optional
            make_model(config, state) -> Model (a test's stand-in).

        Returns
        -------
        Grid
            Its models and points the tries; `calibrated` the try that matched, or None after `max_tries`.

        """
        if config.is_grid():
            raise ValueError('Grid.calibrate: a configuration with no axes')
        keys = [tuple(a) for a in adjust]
        target_ = np.asarray(target, dtype=float)
        tol = np.broadcast_to(np.asarray(tolerance, dtype=float), target_.shape)
        dx = np.broadcast_to(np.asarray(delta, dtype=float), (len(keys),))

        def value(key: tuple) -> float:
            v = config.get(key[0], key[1])
            if v is None:
                raise ValueError(f'Grid.calibrate: {key[0]}.{key[1]} is not set in the configuration')
            return float(v[key[2]] if len(key) == 3 else v)

        def with_values(x: np.ndarray) -> Config:
            c = config.copy()
            for key, v in zip(keys, x):
                group = c.settings.setdefault(key[0], {})
                if len(key) == 3:
                    vector = list(c.get(key[0], key[1]))
                    vector[key[2]] = float(v)
                    group[key[1]] = vector
                else:
                    group[key[1]] = float(v)
            return c

        new = cls.__new__(cls)
        new.config, new.models, new.points, new.calibrated = config, [], [], None

        def run(x: np.ndarray) -> np.ndarray:
            model = make_model(with_values(x), state.copy())
            model.run(n_steps)
            new.models.append(model)
            new.points.append({key: float(v) for key, v in zip(keys, x)})
            r = np.asarray(measure(model), dtype=float) - target_
            if np.all(np.abs(r) <= tol):
                new.calibrated = model
            return r

        # Step 1: the start, and one try per setting for the Jacobian.
        x = np.array([value(k) for k in keys])
        r = run(x)
        if new.calibrated is not None:
            return new
        jac = np.empty((target_.size, len(keys)))
        for i in range(len(keys)):
            xi = x.copy()
            xi[i] += dx[i]
            ri = run(xi)
            if new.calibrated is not None:
                return new
            jac[:, i] = (ri - r) / dx[i]

        # Step 2: Newton's steps, the Jacobian updated after each (Broyden), until a try matches.
        while len(new.models) < max_tries:
            step = np.linalg.lstsq(jac, -r, rcond=None)[0]
            r1 = run(x + step)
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
        return new

    def run(self, n_steps: int | None = None, processes: int = 1) -> list[Outcome]:
        """Run the models; their histories stay on each model (one table keyed by the axes: later)."""

        if processes != 1:
            raise NotImplementedError('Grid.run: parallel processes')
        return [m.run(n_steps) for m in self.models]
