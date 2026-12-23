"""A run's settings: YAML grouped by family, lists as grid axes, and the converter from YREC's namelists.

Any setting may be a single value or a list. Each setting given as a list is
an axis of a grid; the grid's points are every combination of the axes
('product') or the axes taken together element by element ('zip'). A setting
that is itself a list (the schema's `ndim`: 1 for YREC's ATIME and the
per-kind-card arrays, 2 for HTOLER) is an axis only when its lists nest one
level deeper (a list of lists; a list of matrices).

The schema here is a SKETCH: a few settings per family, each with YREC's name,
to show the layout; the converter maps the rest under 'unmapped'. The completed
schema (pyrec.schema_table) names every other member; the converter uses it
when asked (`complete`), and its keys are accepted in any configuration.

Classes
-------
Setting : One setting of the schema: YREC's name, default, units, dimensions.
Config : The settings, nested by group; loading, grid axes, expansion.

Functions
---------
load_yaml : Read a YAML file with yaml.safe_load (PyYAML needed).
save_yaml : Write settings as YAML (yaml.safe_dump).
from_namelists : The converter: YREC's CONTROL and PHYSICS namelists to a settings dict (`complete`: every member
    by the completed schema's names, pyrec.schema_table).
table_setting : The completed schema's Setting for a key the sketch does not hold.
namelists_to_yaml : The converter, to a YAML file (only the members the namelists change).
to_namelists : The writer: a Config as YREC's CONTROL and PHYSICS namelist files.
namelist_values : A Config's settings as the namelist members they set, for the translated parmin.
checked_values : namelist_values, each value checked against its member's type and shape.
defaults : The namelist members' defaults, as the translated modules hold them before any run.

Constants
---------
SCHEMA : The settings by group (families, 'run', 'output'), as Setting entries.
YREC_TO_SETTING : YREC's name (lower case) to (group, setting).
UNMAPPED : The group of namelist members the schema does not cover yet (a grid axis only when marked {axis: [...]}).
AXIS : The key that marks an unmapped member as a grid axis.

"""

from __future__ import annotations

import copy
import itertools
import os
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
        The default; None means YREC's default (the translated nmlpar_mod at conversion).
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


# A sketch: a few settings per group, YREC's names (the translated parmin: _CONTROL, _PHYSICS).
SCHEMA: dict[str, dict[str, Setting]] = {
    'run': {
        'n_kind_cards': Setting('numrun', 1),
        'models_per_kind_card': Setting('nmodls', None, ndim=1, per_kind_card=True),
        'kind': Setting('kindrn', None, ndim=1, per_kind_card=True),
        'end_age': Setting('endage', None, 'yr', ndim=1, per_kind_card=True),
        'end_central_x': Setting('end_xcen', None, 'mass fraction', ndim=1, per_kind_card=True),
        'fixed_timestep': Setting('setdt', None, 'yr', ndim=1, per_kind_card=True),
        'envelope_x': Setting('xenv0a', None, 'mass fraction', ndim=1, per_kind_card=True),
        'envelope_z': Setting('zenv0a', None, 'mass fraction', ndim=1, per_kind_card=True),
        'retry_failed_step': Setting('', True),        # YREC's retry (main.f); off: the run stops at the first failure
        # The maximum number of shells (YREC's JSON, a constant of its build): a case run's process takes it, as
        # PYREC_SHELLS, before the modules load (pyrec.runner).
        'max_shells': Setting('', 5000),
    },
    'eos': {'opal2006': Setting('lopale06'), 'scv': Setting('lscv')},
    'opacity': {'alexander2006': Setting('lalex06'), 'conductive_potekhin': Setting('lcondopacp'),
                'pure_z': Setting('lpurez'),
                # the tables' files (YREC's paths, {YREC_INPUT}/...): OP's or OPAL's interior table (GS98.OP17,
                # GS98hz, ...) and the molecular table
                'interior_table': Setting('fliv95'), 'molecular_table': Setting('falex06')},
    'atmosphere': {'t_tau_relation': Setting('kttau')},
    'network': {'old_neutrino_losses': Setting('lnulos1'), 'extended_cno': Setting('lexcom'),
                # The starting model's C, N, and O (STARIN, from PARMIN's checks): with set_cno_mixture 1, a preset
                # mixture by name, or 'CUS' and the three fractions of Z given here (a grid over them gives each
                # model its own birth C and N).
                'set_cno_mixture': Setting('isetmix'), 'cno_mixture': Setting('amix'),
                'cno_carbon': Setting('frac_c', None, 'fraction of Z'),
                'cno_nitrogen': Setting('frac_n', None, 'fraction of Z'),
                'cno_oxygen': Setting('frac_o', None, 'fraction of Z')},
    'convection': {'mixing_length': Setting('cmixla', None, 'pressure scale heights', ndim=1,
                                            per_kind_card=True),
                   'core_overshoot': Setting('lovstc'), 'core_overshoot_alpha': Setting('alphac'),
                   'semiconvection': Setting('lsemic')},
    # helium and metals (LDIFY, LDIFZ) turn settling on; thoul (LTHOUL) only chooses Thoul et al.'s coefficients
    # for it in the older routines, so a case with thoul alone has no settling (YREC's PARMIN sets LTHOUL itself
    # with LDIFZ).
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
    # Not namelist members: where a run finds YREC's inputs and starting models and writes its output (the
    # placeholders {YREC_INPUT}, {YREC_START}, {YREC_OUTPUT} in the file names); unset, the environment's.
    'paths': {'input': Setting('', None), 'start': Setting('', None), 'output': Setting('', None)},
}

UNMAPPED = 'unmapped'  # The converter's group for members the schema does not cover yet.
AXIS = 'axis'  # An unmapped member as a grid axis: {axis: [value, value, ...]}, each value as the member takes it.


def _is_marked_axis(value: Any) -> bool:
    """Whether an unmapped member's value marks it as a grid axis ({axis: [values]}, the only key)."""

    return isinstance(value, dict) and set(value) == {AXIS} and isinstance(value[AXIS], (list, tuple)) \
        and len(value[AXIS]) > 0

YREC_TO_SETTING: dict[str, tuple[str, str]] = {s.yrec: (group, name) for group, settings in SCHEMA.items()
                                               for name, s in settings.items() if s.yrec}


def _table() -> dict[tuple[str, str], str]:
    """The completed schema's keys (pyrec.schema_table): {(group, setting): yrec}; empty without the table."""
    try:
        from pyrec.schema_table import TABLE
    except ImportError:          # the table left out: the sketch alone
        return {}
    return {(group, setting): yrec for yrec, (group, setting, _) in TABLE.items()}


def table_setting(group: str, name: str) -> Setting | None:
    """The completed schema's Setting for a key the sketch does not hold (its units from the table; its ndim and
    whether it is per kind card from the member's default), or None."""
    yrec = _table().get((group, name))
    if yrec is None:
        return None
    from pyrec.schema_table import TABLE
    default = next(v for (where, n), v in defaults().items() if n == yrec)
    ndim = int(np.ndim(default)) if not isinstance(default, list) else 1
    per_kind_card = ndim == 1 and len(default) == 51 and not isinstance(default, list)
    return Setting(yrec, None, TABLE[yrec][2], ndim, per_kind_card)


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
        raise ImportError('pyrec: reading YAML needs PyYAML (pip install pyyaml)') from err
    with open(path) as f:
        return yaml.safe_load(f) or {}


def save_yaml(settings: dict, path: str | Path, header: str = '') -> Path:
    """Write settings as YAML (yaml.safe_dump, in the given order; lists of scalars on one line).

    Parameters
    ----------
    settings : dict
        {group: {setting: value}}, plain Python values.
    path : str or Path
    header : str, optional
        Comment lines written first ('# ' added to each).

    Returns
    -------
    Path

    """
    import yaml
    path = Path(path)
    text = ''.join(f"# {line}\n" if line else '#\n' for line in header.splitlines())
    groups = {g: v for g, v in _python(settings).items() if v}
    text += yaml.safe_dump(groups, sort_keys=False, default_flow_style=None, width=110)
    path.write_text(text)
    return path


def _python(value: Any) -> Any:
    """A value as plain Python, for YAML and the run's process: NumPy scalars and arrays as Python numbers and
    lists, tuples as lists, paths as strings; dicts and lists element by element."""

    if isinstance(value, dict):
        return {key: _python(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_python(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return value


def _depth(value: Any) -> int:
    """How deep lists nest in a value (0 for a scalar; the first element decides; an array or a tuple counts as
    a list)."""

    depth = 0
    while isinstance(value, (list, tuple, np.ndarray)):
        depth += 1
        value = value[0] if len(value) else None
    return depth


def _ndim(group: str, name: str) -> int:
    """The schema's ndim of a setting (0 for a setting not in the schema)."""

    setting = SCHEMA.get(group, {}).get(name) or table_setting(group, name)
    return setting.ndim if setting else 0


class Config:
    """A run's settings, nested by group ('run', the families, 'output').

    Attributes
    ----------
    settings : dict
        {group: {setting: value}}; unknown settings are kept as given (a run refuses them).

    Methods
    -------
    load : From a YAML file.
    from_namelists : From YREC's namelist files.
    save : To a YAML file.
    get : One setting, or its schema default.
    axes : The grid axes: settings given as lists.
    expand : One Config per grid point.
    is_grid : Whether any setting is an axis.
    copy : A deep copy.

    """

    MODES = ('product', 'zip')  # How grid axes combine.

    def __init__(self, settings: dict | None = None) -> None:
        # Plain Python (NumPy values converted), so that the settings can be saved and handed to a new process; an
        # empty group (a YAML key with nothing under it, None) is an empty dict.
        self.settings = {group: {} if values is None else values
                         for group, values in _python(copy.deepcopy(settings or {})).items()}
        self.source = ''   # the YAML file it was read from, if any

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """A Config from a YAML file (`load_yaml`); `source` keeps the path. A relative folder under `paths`
        is taken relative to the YAML file's folder."""

        config = cls(load_yaml(path))
        config.source = str(path)
        paths = config.settings.get('paths')
        if isinstance(paths, dict):
            for key, value in paths.items():
                if isinstance(value, str) and value and not Path(value).expanduser().is_absolute():
                    paths[key] = str(Path(path).resolve().parent / value)
        return config

    @classmethod
    def from_namelists(cls, control: str | Path, physics: str | Path) -> Config:
        """A Config from YREC's two namelist files: only the members they change (`from_namelists`)."""

        return cls(from_namelists(control, physics, changed_only=True))

    def save(self, path: str | Path, header: str = '') -> Path:
        """Write the settings as YAML (`save_yaml`)."""

        return save_yaml(self.settings, path, header)

    def get(self, group: str, name: str) -> Any:
        """The setting's value, or the schema's default (None: YREC's)."""

        values = self.settings.get(group) or {}
        if name in values:
            return values[name]
        setting = SCHEMA.get(group, {}).get(name)
        return setting.default if setting else None

    def axes(self) -> list[tuple[str, str, list]]:
        """The grid axes, in the order given.

        Returns
        -------
        list of (group, name, values)
            A setting whose lists nest one level deeper than its schema's ndim (a scalar
            given as a list, a vector as a list of lists, a matrix as a list of matrices), and an
            unmapped member (YREC's name, as the converter keeps it) given as {axis: [values]}, each
            value as the member itself takes it (in YAML: `rsclz: {axis: [[0.0165], [0.02]]}`).

        """
        out = []
        for group, values in self.settings.items():
            if group == 'paths':  # the folders: never axes
                continue
            for name, value in (values or {}).items():
                if group == UNMAPPED:  # YREC's raw values, as read: an axis only when marked {axis: [...]}
                    if _is_marked_axis(value):
                        out.append((group, name, list(value[AXIS])))
                elif _depth(value) == _ndim(group, name) + 1:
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

        new = Config(self.settings)
        new.source = self.source
        return new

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


_DEFAULTS: dict | None = None   # defaults(): the members' values before any run in this process


def defaults() -> dict:
    """The namelist members' defaults, as the translated modules hold them before any run.

    Taken at the first call (pyrec.runner calls it before a run, since a run changes the modules), and
    kept for the process.

    Returns
    -------
    dict
        {(where, name): value} for every member of parmin's _CONTROL and _PHYSICS, a deep copy ('arg', the
        table files PARMIN takes as arguments: '').

    """
    global _DEFAULTS
    if _DEFAULTS is None:
        from pyrec._translated.io import parmin
        owners = parmin._owners(SimpleNamespace())
        _DEFAULTS = {(where, name): '' if where == 'arg' else copy.deepcopy(getattr(owners[where], name))
                     for where, name in parmin._CONTROL + parmin._PHYSICS}
    return _DEFAULTS


def _same(a: Any, b: Any) -> bool:
    """Whether two namelist values are equal (arrays element by element, bits for floats' sake by ==)."""

    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def _trimmed(value: Any, default: Any, kind_cards: int, per_kind_card: bool) -> Any:
    """A vector's value without index 0 and without the entries after the last one that differs from the
    default (at least the kind cards used, for a per-kind-card setting); other values as `_plain`."""

    if isinstance(value, (np.ndarray, list)) and np.ndim(value) == 1:
        last = max((i for i in range(1, len(value)) if not _same(value[i], default[i])), default=0)
        if per_kind_card:
            last = max(last, kind_cards)
        return _plain(value, last, True)
    return _plain(value, kind_cards, False)


def from_namelists(control: str | Path, physics: str | Path, changed_only: bool = False,
                   complete: bool = False) -> dict:
    """The converter: YREC's two namelist files to a settings dict grouped as SCHEMA.

    Reads with the translated code's own reader (`pyrec._translated.io.parmin._read_namelist`, read-only) into
    copies of the modules' defaults (`defaults`), so that the translated modules are not changed. Only the reading
    and the grouping are done; PARMIN's derived values (DERIVED namelist) and its checks are
    left to the run, as with the namelists.

    Parameters
    ----------
    control, physics : str or Path
        The CONTROL (.nml1) and PHYSICS (.nml2) namelist files.
    changed_only : bool, optional
        Only the members whose values differ from the defaults, each vector up to its last
        changed entry (at least the kind cards used, for the per-kind-card settings): the
        smallest configuration that sets the same values (`namelist_values`). Default: every
        member, vectors cut to the kind cards used (per-kind-card) or whole.
    complete : bool, optional
        Group every member, those the sketch leaves out by the completed schema's names (pyrec.schema_table), so
        that nothing is left under 'unmapped'. Default: the sketch's groups and 'unmapped'.

    Returns
    -------
    dict
        {group: {setting: value}} for the settings in SCHEMA, plus 'unmapped':
        {yrec_name: value} for every other namelist member read (with `complete`, none).

    """
    from pyrec._translated.io import parmin

    # Step 1: copies of the owners' defaults (the translated modules are not written).
    base = defaults()
    snapshot: dict = {}
    for (where, name), value in base.items():
        snapshot.setdefault(where, SimpleNamespace())
        setattr(snapshot[where], name, copy.deepcopy(value))

    # Step 2: read both namelists into the snapshots.
    parmin._read_namelist(str(control), 'CONTROL', parmin._CONTROL, snapshot)
    parmin._read_namelist(str(physics), 'PHYSICS', parmin._PHYSICS, snapshot)

    # Step 3: group by SCHEMA; the rest under 'unmapped'.
    kind_cards = int(snapshot['nml'].numrun)
    out: dict = {group: {} for group in SCHEMA}
    out[UNMAPPED] = {}
    table = {yrec: key for key, yrec in _table().items()} if complete else {}
    for where, name in parmin._CONTROL + parmin._PHYSICS:
        value = getattr(snapshot[where], name)
        if changed_only and _same(value, base[(where, name)]):
            continue
        if name in YREC_TO_SETTING:
            group, setting = YREC_TO_SETTING[name]
            per_kind_card = SCHEMA[group][setting].per_kind_card
        elif name in table:
            group, setting = table[name]
            out.setdefault(group, {})
            per_kind_card = table_setting(group, setting).per_kind_card
        else:
            group, setting, per_kind_card = UNMAPPED, name, False
        if changed_only:
            out[group][setting] = _trimmed(value, base[(where, name)], kind_cards, per_kind_card)
        else:
            out[group][setting] = _plain(value, kind_cards, per_kind_card)
    if changed_only:
        out = {group: values for group, values in out.items() if values}
    return out


def namelists_to_yaml(control: str | Path, physics: str | Path, path: str | Path, complete: bool = False) -> Path:
    """The converter to a YAML file: the members the namelists change (`from_namelists`, changed_only; with
    `complete`, every member by the completed schema's names).

    Returns
    -------
    Path
        The YAML file written.

    """
    settings = from_namelists(control, physics, changed_only=True, complete=complete)
    header = (f"Converted from YREC's namelists {Path(control).name} and {Path(physics).name} by "
              "pyrec.config.namelists_to_yaml:\nonly the members they change from the defaults"
              + ("." if complete else "; 'unmapped' holds YREC's names the schema does not cover yet."))
    return save_yaml(settings, path, header)


def namelist_values(config: Config) -> list[tuple[str, str, Any]]:
    """A Config's settings as the namelist members they set, for the translated parmin (`parmin.apply_settings`).

    Parameters
    ----------
    config : Config
        A single model's settings (no grid axes): SCHEMA's groups and 'unmapped' (YREC's names,
        lower case); 'paths' is not a namelist member and is left out.

    Returns
    -------
    list of (where, name, value)
        In the namelists' order; a vector's value from index 1 on.

    Raises
    ------
    KeyError
        For a setting the schema does not know, or a YREC name that is not a namelist member.

    """
    from pyrec._translated.io import parmin
    where_of = {name: where for where, name in parmin._CONTROL + parmin._PHYSICS}
    given: dict[str, Any] = {}
    for group, values in config.settings.items():
        if group == 'paths':
            unknown = sorted(set(values or {}) - set(SCHEMA['paths']))
            if unknown:
                raise KeyError(f"paths.{unknown[0]}: not a folder of the configuration "
                               f"({', '.join(SCHEMA['paths'])})")
            continue
        if not values:
            continue
        for name, value in values.items():
            if group == UNMAPPED:
                yrec = name.lower()
            elif name in SCHEMA.get(group, {}) and SCHEMA[group][name].yrec:
                yrec = SCHEMA[group][name].yrec
            elif name in SCHEMA.get(group, {}):
                continue       # the schema's own (retry_failed_step): no namelist member
            elif (group, name) in _table():
                yrec = _table()[(group, name)]
            else:
                raise KeyError(f"{group}.{name}: not a setting of the schema (pyrec.config.SCHEMA)")
            if yrec not in where_of:
                raise KeyError(f"{group}.{name}: {yrec} is not a namelist member")
            if yrec in given:
                raise KeyError(f"{group}.{name}: {yrec} given twice")
            given[yrec] = value
    return [(where_of[name], name, given[name]) for _, name in parmin._CONTROL + parmin._PHYSICS
            if name in given]


def _fortran(value: Any) -> str:
    """One value as a namelist file writes it: logicals as .TRUE./.FALSE., strings in double quotes (a quote
    doubled), reals as Python's shortest round-trip form with a D exponent (the same double read back)."""
    if isinstance(value, (bool, np.bool_)):
        return '.TRUE.' if value else '.FALSE.'
    if isinstance(value, str):
        return '"' + value.replace('"', '""') + '"'
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    text = repr(float(value))
    if text in ('inf', '-inf', 'nan'):
        return {'inf': 'Infinity', '-inf': '-Infinity', 'nan': 'NaN'}[text]
    mantissa, _, exponent = text.partition('e')
    if '.' not in mantissa:
        mantissa += '.0'
    return f"{mantissa}D{int(exponent or 0)}"


def to_namelists(config: Config, control: str | Path, physics: str | Path, header: str = '') -> tuple[Path, Path]:
    """The writer: a Config (one model's settings, no grid axes) as YREC's CONTROL and PHYSICS namelist files.

    Each member the Config sets is written where its value differs from the default (a vector or matrix entry by
    entry, by its indices), so that YREC's reader, or pyrec's, gives every member the value the Config gives it;
    `from_namelists` on the files written gives the Config's values back. The values are checked first
    (`checked_values`). File names keep their placeholders ({YREC_INPUT}, {YREC_START}, {YREC_OUTPUT}).

    Parameters
    ----------
    config : Config
    control, physics : str or Path
        The files to write (.nml1, .nml2).
    header : str, optional
        Comment lines at the top of each file.

    Returns
    -------
    (Path, Path)
        The two files written.

    """
    from pyrec._translated.io import parmin
    values = checked_values(config)
    snapshot: dict = {}
    base = defaults()
    for (where, name), value in base.items():
        snapshot.setdefault(where, SimpleNamespace())
        setattr(snapshot[where], name, copy.deepcopy(value))
    parmin.apply_settings(values, snapshot)
    given = {name for _, name, _ in values}
    lines: dict[str, list[str]] = {'CONTROL': [], 'PHYSICS': []}
    for group, members in (('CONTROL', parmin._CONTROL), ('PHYSICS', parmin._PHYSICS)):
        for where, name in members:
            if name not in given:
                continue
            value, default = getattr(snapshot[where], name), base[(where, name)]
            if isinstance(value, (np.ndarray, list)):
                arr, ref = np.asarray(value, dtype=object), np.asarray(default, dtype=object)
                for index in itertools.product(*(range(1, n) for n in arr.shape[::-1])):
                    index = index[::-1]             # Fortran's order: the first index fastest
                    if not _same(arr[index], ref[index]):
                        lines[group].append(f" {name.upper()}({','.join(map(str, index))}) = "
                                            f"{_fortran(arr[index])}")
            elif not _same(value, default):
                lines[group].append(f" {name.upper()} = {_fortran(value)}")
    out = []
    for path, group in ((Path(control), 'CONTROL'), (Path(physics), 'PHYSICS')):
        text = ''.join(f"! {line}\n" for line in header.splitlines()) + f" ${group}\n"
        text += ''.join(line + '\n' for line in lines[group]) + " $END\n"
        path.write_text(text)
        out.append(path)
    return out[0], out[1]


def setting_keys(config: Config) -> dict[str, str]:
    """Each namelist member a Config sets (YREC's name, lower case) and the key that sets it ('group.name')."""

    out = {}
    for group, values in config.settings.items():
        for name in (values or {}) if group != 'paths' else ():
            if group == UNMAPPED:
                out[name.lower()] = f"{group}.{name}"
            elif SCHEMA.get(group, {}).get(name) and SCHEMA[group][name].yrec:
                out[SCHEMA[group][name].yrec] = f"{group}.{name}"
            elif (group, name) in _table():
                out[_table()[(group, name)]] = f"{group}.{name}"
    return out


def checked_values(config: Config) -> list[tuple[str, str, Any]]:
    """`namelist_values`, each value checked against the type and shape of the member it sets (stored into copies
    of the defaults by `parmin.apply_settings`, so that the translated modules are not written).

    Raises
    ------
    KeyError
        As `namelist_values`.
    ValueError
        For a value of the wrong type or shape, naming the configuration's key and YREC's member.

    """
    from pyrec._translated.io import parmin
    values = namelist_values(config)
    keys = setting_keys(config)
    snapshot: dict = {}
    for (where, name), value in defaults().items():
        snapshot.setdefault(where, SimpleNamespace())
        setattr(snapshot[where], name, copy.deepcopy(value))
    for group, settings in SCHEMA.items():       # the schema's own settings (retry_failed_step): their type
        for name, setting in settings.items():
            given = (config.settings.get(group) or {}).get(name)
            if group != 'paths' and not setting.yrec and given is not None \
                    and type(given) is not type(setting.default):
                raise ValueError(f"{group}.{name}: a {type(setting.default).__name__} expected, {given!r} given")
    cards = config.get('run', 'n_kind_cards')
    for group, settings in config.settings.items():       # every setting with a value a kind card, by its schema's name
        for name, given in (settings.items() if group != 'unmapped' and isinstance(settings, dict) else ()):
            setting = SCHEMA.get(group, {}).get(name) or table_setting(group, name)
            if setting is not None and setting.per_kind_card and isinstance(given, (list, tuple)) and cards \
                    and len(given) > cards:
                raise ValueError(f"{group}.{name}: {len(given)} values for {cards} kind card(s): one value a card; "
                                 f"for a grid, a list of such lists ({name}: [[...], [...]])")
    for where, name, value in values:
        try:
            parmin.apply_settings([(where, name, value)], snapshot)
        except ValueError as err:
            raise ValueError(f"{keys.get(name, name)}: {err}") from None
    return values
