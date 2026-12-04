"""Many stars, and calibrations: thin stubs above the Model.

Classes
-------
Grid : One Model per point of a configuration's grid axes.
Calibration : Adjusts one model's mixing length and helium until it matches a target.

"""

from __future__ import annotations

from collections.abc import Callable

from pyrec_oop.config import Config
from pyrec_oop.model import Model, Outcome
from pyrec_oop.state import State


class Grid:
    """One Model per grid point (Config.expand); YREC's kind cards are a small grid.

    Attributes
    ----------
    config : Config
        The configuration with its axes.
    models : list of Model
        One per point, each from a copy of the starting state.
    points : list of dict
        Each model's axis values, {(group, name): value}.

    Methods
    -------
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

    @classmethod
    def from_models(cls, config: Config, models: list[Model], mode: str = 'product') -> Grid:
        """A Grid of models already run (pyrec_oop.runner.run on a configuration with axes), one per point."""

        new = cls.__new__(cls)
        new.config = config
        new.models = models
        new.points = [{(g, n): c.get(g, n) for g, n, _ in config.axes()} for c in config.expand(mode)]
        return new

    def run(self, n_steps: int | None = None, processes: int = 1) -> list[Outcome]:
        """Run the models; their histories stay on each model (one table keyed by the axes: later)."""

        if processes != 1:
            raise NotImplementedError('Grid.run: parallel processes')
        return [m.run(n_steps) for m in self.models]


class Calibration:
    """Adjusts the mixing length and helium of one model until it matches the Sun or a star.

    Attributes
    ----------
    model : Model
    target : dict
        For example {'log_luminosity': 0.0, 'log_radius': 0.0, 'age': 4.57}.

    """

    def __init__(self, model: Model, target: dict) -> None:
        self.model = model
        self.target = target

    def run(self) -> Model:
        """The calibrated model."""

        raise NotImplementedError('Calibration.run: to wrap pyrec setcal, chkcal, setscal, chkscal')
