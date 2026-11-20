"""A run's settings: YAML grouped by family, lists as grid axes, and the converter from YREC's namelists.

Any setting may be a single value or a list. Each setting given as a list is
an axis of a grid; the grid's points are every combination of the axes
('product') or the axes taken together element by element ('zip'). A setting
that is itself a list (the schema's `ndim`: 1 for YREC's ATIME and the
per-kind-card arrays, 2 for HTOLER) is an axis only when its lists nest one
level deeper (a list of lists; a list of matrices).

The schema here is a SKETCH: a few settings per family, each with YREC's name,
to show the layout; the converter maps the rest under 'unmapped' until the
schema covers every namelist member.

Classes
-------
Setting : One setting of the schema: YREC's name, default, units, dimensions.
Config : The settings, nested by group; loading, grid axes, expansion.

Functions
---------
load_yaml : Read a YAML file with yaml.safe_load (PyYAML needed).
from_namelists : Converter outline: YREC's CONTROL and PHYSICS namelists to a settings dict.

Constants
---------
SCHEMA : The settings by group (families, 'run', 'output'), as Setting entries.
YREC_TO_SETTING : YREC's name (lower case) to (group, setting).
UNMAPPED : The group of namelist members the schema does not cover yet (never grid axes).

"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Setting:
    """One setting of the schema.

    Attributes
    ----------
    yrec : str
        YREC's namelist name, lower case ('' when YREC hard-codes the value).
    default : Any
        The default; None means YREC's default (pyrec's nmlpar_mod at conversion).
    units : str
    ndim : int
        0 for a single value; 1 for a setting that is itself a list (ATIME), 2 for a matrix
        (HTOLER). A value is an axis when it nests one level deeper than ndim.
    per_kind_card : bool
        Whether YREC gives one value per kind card (NMLPAR_MOD's (50) arrays).

    """

    yrec: str
    default: Any = None
    units: str = ''
    ndim: int = 0
    per_kind_card: bool = False


# A sketch: a few settings per group, YREC's names (pyrec's parmin: _CONTROL, _PHYSICS).
SCHEMA: dict[str, dict[str, Setting]] = {
    'run': {
        'n_kind_cards': Setting('numrun', 1),
        'models_per_kind_card': Setting('nmodls', None, ndim=1, per_kind_card=True),
        'kind': Setting('kindrn', None, ndim=1, per_kind_card=True),
        'end_age': Setting('endage', None, 'Gyr', ndim=1, per_kind_card=True),
        'end_central_x': Setting('end_xcen', None, 'mass fraction', ndim=1, per_kind_card=True),
        'fixed_timestep': Setting('setdt', None, 'yr', ndim=1, per_kind_card=True),
        'envelope_x': Setting('xenv0a', None, 'mass fraction', ndim=1, per_kind_card=True),
        'envelope_z': Setting('zenv0a', None, 'mass fraction', ndim=1, per_kind_card=True),
        'retry_failed_step': Setting('', False),       # not YREC's: off reproduces YREC (stop)
    },
    'eos': {'opal2006': Setting('lopale06'), 'scv': Setting('lscv')},
    'opacity': {'alexander2006': Setting('lalex06'), 'conductive_potekhin': Setting('lcondopacp'),
                'pure_z': Setting('lpurez')},
    'atmosphere': {'t_tau_relation': Setting('kttau')},
    'network': {'old_neutrino_losses': Setting('lnulos1'), 'extended_cno': Setting('lexcom')},
    'convection': {'mixing_length': Setting('cmixla', None, 'pressure scale heights', ndim=1,
                                            per_kind_card=True),
                   'core_overshoot': Setting('lovstc'), 'core_overshoot_alpha': Setting('alphac'),
                   'semiconvection': Setting('lsemic')},
    'diffusion': {'helium': Setting('ldify'), 'metals': Setting('ldifz'), 'thoul': Setting('lthoul')},
    'rotation': {'enabled': Setting('lrot'), 'iterations': Setting('itdif1'),
                 'saturation_omega': Setting('wmax')},
    'mass_loss': {'enabled': Setting('lmdot'), 'rate': Setting('dmdt0', None, 'M_sun yr^-1'),
                  'solar_wind': Setting('lsolwind')},
    'solver': {'iterations_level1': Setting('niter1'), 'iterations_level2': Setting('niter2'),
               'iterations_level3': Setting('niter3'), 'iterations_level4': Setting('niter4'),
               'tolerances': Setting('htoler', None, ndim=2),
               'correction_start': Setting('fcorr0'), 'correction_increment': Setting('fcorri'),
               'extrapolate_first_guess': Setting('lnews')},
    'timestep': {'limits': Setting('atime', None, ndim=1)},
    'rezoner': {},
    'output': {'track': Setting('ltrack'), 'milne': Setting('lmilne')},
}

UNMAPPED = 'unmapped'  # The converter's group for members the schema does not cover yet.

YREC_TO_SETTING: dict[str, tuple[str, str]] = {s.yrec: (group, name) for group, settings in SCHEMA.items()
                                               for name, s in settings.items() if s.yrec}


def load_yaml(path: str | Path) -> dict:
    """Read a YAML configuration with yaml.safe_load.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    dict
        The settings, nested by group.

    Raises
    ------
    ImportError
        If PyYAML is not installed.

    """
    try:
        import yaml
    except ImportError as err:
        raise ImportError('pyrec_oop: reading YAML needs PyYAML (pip install pyyaml)') from err
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _depth(value: Any) -> int:
    """How deep lists nest in a value (0 for a scalar; the first element decides)."""

    depth = 0
    while isinstance(value, list):
        depth += 1
        value = value[0] if value else None
    return depth


def _ndim(group: str, name: str) -> int:
    """The schema's ndim of a setting (0 for a setting not in the schema)."""

    setting = SCHEMA.get(group, {}).get(name)
    return setting.ndim if setting else 0


class Config:
    """A run's settings, nested by group ('run', the families, 'output').

    Attributes
    ----------
    settings : dict
        {group: {setting: value}}; unknown settings are kept as given.

    Methods
    -------
    load : From a YAML file.
    get : One setting, or its schema default.
    axes : The grid axes: settings given as lists.
    expand : One Config per grid point.
    is_grid : Whether any setting is an axis.
    copy : A deep copy.

    """

    MODES = ('product', 'zip')  # How grid axes combine.

    def __init__(self, settings: dict | None = None) -> None:
        self.settings = copy.deepcopy(settings or {})

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """A Config from a YAML file (`load_yaml`)."""

        return cls(load_yaml(path))

    def get(self, group: str, name: str) -> Any:
        """The setting's value, or the schema's default (None: YREC's)."""

        if name in self.settings.get(group, {}):
            return self.settings[group][name]
        setting = SCHEMA.get(group, {}).get(name)
        return setting.default if setting else None

    def axes(self) -> list[tuple[str, str, list]]:
        """The grid axes, in the order given.

        Returns
        -------
        list of (group, name, values)
            A setting whose lists nest one level deeper than its schema's ndim (a scalar
            given as a list, a vector as a list of lists, a matrix as a list of matrices).

        """
        out = []
        for group, values in self.settings.items():
            if group == UNMAPPED:  # YREC's raw values, as read: never axes.
                continue
            for name, value in (values or {}).items():
                if _depth(value) == _ndim(group, name) + 1:
                    out.append((group, name, value))
        return out

    def is_grid(self) -> bool:
        """Whether the configuration describes a grid (any axis)."""

        return bool(self.axes())

    def expand(self, mode: str = 'product') -> list[Config]:
        """One single-model Config per grid point.

        Parameters
        ----------
        mode : str, optional
            'product' (every combination, the last axis fastest) or 'zip' (element by element;
            the axes must have the same length).

        Returns
        -------
        list of Config
            [self.copy()] when there is no axis.

        """
        if mode not in self.MODES:
            raise ValueError(f"mode {mode!r}: expected one of {self.MODES}")
        axes = self.axes()
        if not axes:
            return [self.copy()]

        # Step 1: the points, as tuples of values, one per axis.
        lists = [values for _, _, values in axes]
        if mode == 'zip':
            if len({len(v) for v in lists}) != 1:
                raise ValueError('zip: the axes must have the same length')
            points = list(zip(*lists))
        else:
            points = list(itertools.product(*lists))

        # Step 2: one Config per point, each axis replaced by its value.
        out = []
        for point in points:
            settings = copy.deepcopy(self.settings)
            for (group, name, _), value in zip(axes, point):
                settings[group][name] = value
            out.append(Config(settings))
        return out

    def copy(self) -> Config:
        """A deep copy."""

        return Config(self.settings)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Config) and self.settings == other.settings

    def __repr__(self) -> str:
        return f"Config({self.settings!r})"


def _plain(value: Any, kind_cards: int, per_kind_card: bool) -> Any:
    """A namelist value as YAML-ready Python: arrays without index 0, per-kind-card arrays cut to the cards used."""

    if isinstance(value, np.ndarray):
        if value.ndim == 1:
            value = value[1:kind_cards + 1] if per_kind_card else value[1:]
        else:
            value = value[(slice(1, None),) * value.ndim]
        return value.tolist()
    if isinstance(value, list):
        return value[1:kind_cards + 1] if per_kind_card else value[1:]
    if isinstance(value, np.generic):
        return value.item()
    return value


def from_namelists(control: str | Path, physics: str | Path) -> dict:
    """Converter OUTLINE: YREC's two namelist files to a settings dict grouped as SCHEMA.

    Reads with pyrec's own reader (`pyrec.parmin._read_namelist`, read-only) into copies of
    the modules' defaults, so that pyrec's state is not changed. Only the reading and the
    grouping are done; PARMIN's derived values (DERIVED namelist) and its checks are not.

    Parameters
    ----------
    control, physics : str or Path
        The CONTROL (.nml1) and PHYSICS (.nml2) namelist files.

    Returns
    -------
    dict
        {group: {setting: value}} for the settings in SCHEMA, plus 'unmapped':
        {yrec_name: value} for every other namelist member read.

    """
    from pyrec import parmin

    # Step 1: snapshots of the owners' defaults (pyrec's modules are not written).
    owners = parmin._owners(SimpleNamespace())
    snapshot = {}
    for where, owner in owners.items():
        if where == 'arg':
            names = [n for w, n in parmin._CONTROL + parmin._PHYSICS if w == 'arg']
            snapshot[where] = SimpleNamespace(**{n: '' for n in names})
        else:
            snapshot[where] = SimpleNamespace(**{n: copy.deepcopy(getattr(owner, n))
                                                 for w, n in parmin._CONTROL + parmin._PHYSICS if w == where})

    # Step 2: read both namelists into the snapshots.
    parmin._read_namelist(str(control), 'CONTROL', parmin._CONTROL, snapshot)
    parmin._read_namelist(str(physics), 'PHYSICS', parmin._PHYSICS, snapshot)

    # Step 3: group by SCHEMA; the rest under 'unmapped'.
    kind_cards = int(snapshot['nml'].numrun)
    out: dict = {group: {} for group in SCHEMA}
    out[UNMAPPED] = {}
    for where, name in parmin._CONTROL + parmin._PHYSICS:
        value = getattr(snapshot[where], name)
        if name in YREC_TO_SETTING:
            group, setting = YREC_TO_SETTING[name]
            out[group][setting] = _plain(value, kind_cards, SCHEMA[group][setting].per_kind_card)
        else:
            out[UNMAPPED][name] = _plain(value, kind_cards, False)
    return out
