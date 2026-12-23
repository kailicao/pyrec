"""A run's history: one row per step, plus full snapshots (NPZ) at chosen steps.

The rows hold the star's global values after each step (the State's, and a few
derived ones: the photospheric radius, the central and surface composition), so
that a run's tracks come as NumPy arrays (`History.column`, `history['age']`);
YREC's own track format (WRTOUT's .track) is still written by the run as text.

A row is added after the step's last stage, once the time step (HTIMER) has set the length of the *next* step,
as main.f writes its track (HTIMER at line 1105, WRTOUT at 1138): 'step_years' and 'timestep' are that next
step's length (at a fixed end age, the step floored to reach it), the same values as the .track file's. The step
that produced row i is therefore row i-1's: age[i] - age[i-1] = step_years[i-1] * 1e-9 within a kind card
(np.diff(history['age']) gives the steps taken, in Gyr).

Classes
-------
History : Per-step rows and snapshot paths.

Constants
---------
ROW_FIELDS : The State fields each row records by default.
DERIVED_FIELDS : The values each row adds, computed from the State.
UNITS : Each column's units.
DESCRIPTIONS : What each column holds.

"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from pyrec.state import State

# The State fields of a row.
ROW_FIELDS = ('model_number', 'kind_card', 'age', 'step_years', 'timestep', 'mass', 'log_luminosity', 'log_teff',
              'n_shells')

# The values a row adds (`_derived`).
DERIVED_FIELDS = ('log_radius', 'radius', 'log_g', 'central_x', 'central_y', 'central_z', 'central_log_temperature',
                  'central_log_density', 'central_log_pressure', 'surface_x', 'surface_y', 'surface_z',
                  'surface_c12', 'surface_c13', 'surface_n14', 'surface_li7', 'he_core_mass', 'h_shell_base_mass',
                  'envelope_base_mass')

UNITS = {
    'model_number': '', 'kind_card': '', 'age': 'Gyr', 'step_years': 'yr', 'timestep': 's', 'mass': 'M_sun',
    'log_luminosity': 'log10 L_sun', 'log_teff': 'log10 K', 'n_shells': '', 'log_radius': 'log10 R_sun',
    'radius': 'R_sun', 'central_x': 'mass fraction', 'central_y': 'mass fraction', 'central_z': 'mass fraction',
    'central_log_temperature': 'log10 K', 'central_log_density': 'log10 g cm^-3',
    'central_log_pressure': 'log10 dyn cm^-2', 'surface_x': 'mass fraction', 'surface_y': 'mass fraction',
    'surface_z': 'mass fraction', 'log_g': 'log10 cm s^-2', 'surface_c12': 'mass fraction',
    'surface_c13': 'mass fraction', 'surface_n14': 'mass fraction', 'surface_li7': 'mass fraction',
    'he_core_mass': 'M_sun', 'h_shell_base_mass': 'M_sun',
    'envelope_base_mass': 'M_sun', 'mass_not_lost': 'M_sun',
}

DESCRIPTIONS = {
    'model_number': "YREC's model number after the step", 'kind_card': 'the kind card (run) the step belongs to',
    'age': 'the age after the step',
    'step_years': "the next step's length (DDAGE, as HTIMER sets it after this step; the .track file's), "
                  'not the step that produced the row',
    'timestep': "the next step's length in seconds (DELTS), as 'step_years'",
    'mass': 'the total mass', 'log_luminosity': 'the surface luminosity', 'log_teff': 'the effective temperature',
    'n_shells': 'the number of shells', 'log_radius': 'the photospheric radius, from L and Teff',
    'radius': 'the photospheric radius, from L and Teff', 'central_x': 'X at the center (shell 1)',
    'central_y': 'Y at the center', 'central_z': 'Z at the center', 'central_log_temperature': 'T at the center',
    'central_log_density': 'the density at the center', 'central_log_pressure': 'the pressure at the center',
    'surface_x': 'X at the surface (the last shell)', 'surface_y': 'Y at the surface', 'surface_z': 'Z at the surface',
    'log_g': "the surface gravity, from the total mass and the photospheric radius (the .track's Log_g)",
    'surface_c12': 'carbon-12 at the surface', 'surface_c13': 'carbon-13 at the surface',
    'surface_n14': 'nitrogen-14 at the surface',
    'surface_li7': 'lithium-7 at the surface (zero unless the run follows the light elements, LEXCOM)',
    'he_core_mass': "the helium core's mass: the mass inside the middle of the H-burning shell (the .track's "
                    'MHshell_mid); zero while there is no shell',
    'h_shell_base_mass': "the mass inside the H-burning shell's inner edge (the .track's MHshell_base); zero while "
                         'there is no shell',
    'envelope_base_mass': "the mass inside the base of the surface convection zone (the mass of the structure, "
                          "10**log_total_mass, less the .track's Mco_env); zero in a fully convective star, that "
                          'whole mass without such a zone',
    'mass_not_lost': "with MassLossFromConvectionZone alone: what the wind's formula gives over a step left without "
                     'mass loss, 0 on the others; its sum is the run\'s',
}


def _derived(state: State) -> dict:
    """The derived values of a row: the photospheric radius from L and Teff (as main.f's solar calibration
    computes it: log R = (log L + log L_sun - log 4 pi - log sigma - 4 log Teff) / 2 - log R_sun), and the
    central (shell 1) and surface (shell m) values; log g as wrtout.f computes it (GL = CGL + STOTAL - 2 RL, RL the
    photospheric radius in log10 cm); the surface's C12, C13, N14, and Li7 (HCOMP rows 5, 6, 7, and 14); and the
    H-burning shell's masses as wrtout.f's SSS1 and SSS2 (HS1 at JXBEG and JXMID over CMSUN, zero without LSHELL);
    and the mass inside the surface convection zone's base (`_envelope_base_mass`)."""

    from pyrec._translated.io import constants_mod as c
    comp = state.composition
    m = min(max(int(state.n_shells), 1), comp.shape[1] - 1)   # a State whose shells are not filled: its last
    log_r_cm = 0.5 * (state.log_luminosity + c.clsunl - c.c4pil - c.csigl - 4.0 * state.log_teff)
    log_r = log_r_cm - c.crsunl
    shell = bool(state.burning_shell) and c.cmsun > 0.0
    return {'log_radius': float(log_r), 'radius': float(10.0 ** log_r),
            'log_g': float(c.cgl + state.log_total_mass - 2.0 * log_r_cm),
            'central_x': float(comp[1, 1]), 'central_y': float(comp[2, 1]), 'central_z': float(comp[3, 1]),
            'central_log_temperature': float(state.log_temperature[1]),
            'central_log_density': float(state.log_density[1]),
            'central_log_pressure': float(state.log_pressure[1]),
            'surface_x': float(comp[1, m]), 'surface_y': float(comp[2, m]), 'surface_z': float(comp[3, m]),
            'surface_c12': float(comp[5, m]), 'surface_c13': float(comp[6, m]), 'surface_n14': float(comp[7, m]),
            'surface_li7': float(comp[14, m]),
            'he_core_mass': float(state.shell_mass[state.shell_middle] / c.cmsun) if shell else 0.0,
            'h_shell_base_mass': float(state.shell_mass[state.shell_begin] / c.cmsun) if shell else 0.0,
            'envelope_base_mass': _envelope_base_mass(state)}


def _envelope_base_mass(state: State) -> float:
    """The mass (M_sun) inside the base of the surface convection zone, as wrtout.f places it (HSB, lines 262-272):
    where nabla_rad - nabla_ad changes sign, linear in mass between the shells JENV - 1 and JENV."""

    from pyrec._translated.io import constants_mod as c
    if not c.cmsun > 0.0:
        return 0.0
    base = int(state.envelope_base_shell)
    if base >= state.n_shells:                                     # no surface convection zone
        return float(math.exp(c.cln * state.log_total_mass) / c.cmsun)
    if base <= 1:                                                  # fully convective
        return 0.0
    grad = state.shell_gradients
    below = grad[1, base - 1] - grad[3, base - 1]
    above = grad[1, base] - grad[3, base]
    fraction = below / (below - above) if below != above else 0.5
    m = state.shell_mass
    return float((m[base - 1] + fraction * (m[base] - m[base - 1])) / c.cmsun)


class History:
    """Per-step summaries and NPZ snapshots.

    Attributes
    ----------
    rows : list of dict
        One per step: ROW_FIELDS from the State, plus any values given (the
        controls' settings, so that a run can be reproduced).
    snapshots : list of (int, Path)
        Model numbers and the files of their full snapshots.

    Methods
    -------
    append : Add a step's row.
    snapshot : Save the State in NPZ and record its path.
    column : One column as an array (also history[name]).
    names : The columns.
    arrays : Every column as an array.
    to_npz : The table as arrays in one NPZ file.
    from_npz : The table back from its NPZ file.
    copy : A deep copy (snapshot files are shared, not copied).

    """

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.snapshots: list[tuple[int, Path]] = []

    def append(self, state: State, **values) -> dict:
        """Add a row from the state and any extra values (controls' settings, central values, ...).

        Returns
        -------
        dict
            The row added.

        """
        row = {name: getattr(state, name) for name in ROW_FIELDS}
        row.update(_derived(state))
        row.update(values)
        self.rows.append(row)
        return row

    def snapshot(self, state: State, path: str | Path) -> Path:
        """Save the full state (State.to_npz) and record the file."""

        path = Path(path)
        state.to_npz(path)
        self.snapshots.append((state.model_number, path))
        return path

    def column(self, name: str) -> np.ndarray:
        """One column over the steps, shape (n_rows,); NaN at the steps that have no value (a control may return a
        column on some steps only)."""

        values = [row.get(name) for row in self.rows]
        if any(v is None for v in values):
            values = [np.nan if v is None else v for v in values]
        return np.array(values)

    @property
    def names(self) -> list[str]:
        """The columns, in the order the steps first give them."""

        return list(dict.fromkeys(name for row in self.rows for name in row))

    def arrays(self) -> dict[str, np.ndarray]:
        """Every column as an array, {name: shape (n_rows,)}."""

        return {name: self.column(name) for name in self.names}

    def __getitem__(self, name: str) -> np.ndarray:
        """history['age']: one column (`column`)."""

        if self.rows and not any(name in row for row in self.rows):
            raise KeyError(f"{name}: not a column of the history ({', '.join(self.names)})")
        return self.column(name)

    def to_npz(self, path: str | Path) -> None:
        """The table, one array per column."""

        np.savez(path, **self.arrays())

    @classmethod
    def from_npz(cls, path: str | Path) -> History:
        """A history from `to_npz`'s file (its rows rebuilt; no snapshots)."""

        new = cls()
        with np.load(path, allow_pickle=False) as npz:
            columns = {name: npz[name].tolist() for name in npz.files}
        n = len(next(iter(columns.values()))) if columns else 0
        new.rows = [{name: values[i] for name, values in columns.items()} for i in range(n)]
        return new

    def copy(self) -> History:
        """A deep copy of the rows; snapshot files are shared."""

        new = History()
        new.rows = copy.deepcopy(self.rows)
        new.snapshots = list(self.snapshots)
        return new

    def __len__(self) -> int:
        return len(self.rows)
