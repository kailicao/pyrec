"""Where a family's data hold: the ranges it declares (`Family.domain`), its mixture of metals, and a stop for the run
that leaves them.

YREC extrapolates its opacity tables below their first density and beyond their last, and says nothing. A family can
declare its tables' ranges, and a run given `OutsideDomain` among its stops ends (or warns) at the first model with a
shell outside every range that a family declares:

    pyrec.run(config, output, stops=[OutsideDomain()])

A family that declares nothing (`domain()` gives None, the default) is not checked.

Classes
-------
Domain : A family's ranges and mixture.
OutsideDomain : A stop (or a warning) at the first shell that a family's domain does not cover.

Functions
---------
check_mixtures : Raise if two families declare different mixtures.

"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pyrec.model import Model
    from pyrec.physics import Physics
    from pyrec.state import State

# What a range can be of: each quantity at the shells, from the State. log_r is log10 of R = rho / T6^3, the opacity
# tables' density.
QUANTITIES = {
    'log_temperature': lambda s, j: s.log_temperature[j],
    'log_density': lambda s, j: s.log_density[j],
    'log_pressure': lambda s, j: s.log_pressure[j],
    'log_r': lambda s, j: s.log_density[j] - 3.0 * (s.log_temperature[j] - 6.0),
    'x': lambda s, j: s.composition[1, j],
    'z': lambda s, j: s.composition[3, j],
}


@dataclass(frozen=True)
class Domain:
    """Where a family's data hold.

    Attributes
    ----------
    ranges : tuple of dict
        Each a table: {quantity: (lowest, highest)}, the quantities of `QUANTITIES`, the ends included; a quantity it
        does not name is not limited. A point is covered if one table covers it.
    mixture : str
        The metals' mixture ('GS98', 'AGSS09'); empty: not declared.

    """

    ranges: tuple[Mapping[str, tuple[float, float]], ...] = ()
    mixture: str = ''

    def __post_init__(self) -> None:
        unknown = {q for table in self.ranges for q in table} - set(QUANTITIES)
        if unknown:
            raise ValueError(f'Domain: {sorted(unknown)}: a range is of {", ".join(QUANTITIES)}')

    def covers(self, state: State) -> np.ndarray:
        """Whether each shell, center to surface, is covered, shape (n_shells,)."""

        j = np.arange(1, state.n_shells + 1)
        if not self.ranges:
            return np.ones(state.n_shells, dtype=bool)
        covered = np.zeros(state.n_shells, dtype=bool)
        for table in self.ranges:
            inside = np.ones(state.n_shells, dtype=bool)
            for quantity, (lowest, highest) in table.items():
                value = QUANTITIES[quantity](state, j)
                inside &= (value >= lowest) & (value <= highest)      # a NaN is outside
            covered |= inside
        return covered


class OutsideDomain:
    """A stop: at the first model with a shell that a family's declared domain does not cover, the kind card ends, with
    a line that names the family, the shell, and its values. The interior's shells are checked, after each step; not
    the atmosphere and the envelope outside the last shell.

    Parameters
    ----------
    families : list of str, optional
        The families checked, by name ('opacity', ...); None: each that declares a domain.
    warn : bool
        True: a warning, once for each family, and the run goes on.

    Attributes
    ----------
    found : dict
        {family: the line}, for each family found outside its domain.

    """

    outcome = 'end_kind'

    def __init__(self, families: list[str] | None = None, warn: bool = False) -> None:
        self.families = families
        self.warn = warn
        self.found: dict[str, str] = {}

    def __call__(self, model: Model) -> bool:
        installed = model.physics.families()
        unknown = set(self.families or ()) - set(installed)
        if unknown:
            raise ValueError(f'OutsideDomain: no family {sorted(unknown)} (there are {", ".join(installed)})')
        s = model.state
        for name in self.families or installed:
            domain = installed[name].domain()
            if domain is None or name in self.found:
                continue
            covered = domain.covers(s)
            if covered.all():
                continue
            shell = int(np.flatnonzero(~covered)[0]) + 1
            values = ', '.join(f'{q} = {float(QUANTITIES[q](s, shell)):.4f}'
                               for q in QUANTITIES if any(q in table for table in domain.ranges))
            line = (f'model {s.model_number}: {np.count_nonzero(~covered)} of {s.n_shells} shells outside the domain '
                    f'of {name} ({type(installed[name]).__name__}), the first, {shell}, at {values}')
            self.found[name] = line
            if not self.warn:
                print(line)
                return True
            warnings.warn(line, stacklevel=2)
        return False

    def __repr__(self) -> str:
        return f'OutsideDomain(families={self.families}, warn={self.warn})'


def check_mixtures(physics: Physics) -> str:
    """The one mixture that the families declare ('' if none does); a ValueError that names them if there are two."""

    declared = {}
    for name, family in physics.families().items():
        domain = family.domain()
        if domain is not None and domain.mixture:
            declared[name] = domain.mixture
    if len(set(declared.values())) > 1:
        raise ValueError('the families are of different mixtures: '
                         + ', '.join(f'{name} {mixture}' for name, mixture in declared.items()))
    return next(iter(declared.values()), '')
