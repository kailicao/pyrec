"""A run's history: one row per step, plus full snapshots (NPZ) at chosen steps.

A thin stub: the rows' columns and YREC's track format (WRTOUT's .track) come
when the output is wrapped.

Classes
-------
History : Per-step rows and snapshot paths.

Constants
---------
ROW_FIELDS : The State fields each row records by default.

"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from pyrec_oop.state import State

# The State fields of a row (a sketch; YREC's .track has more, from WRTOUT).
ROW_FIELDS = ('model_number', 'age', 'timestep', 'mass', 'log_luminosity', 'log_teff', 'n_shells')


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
    column : One column as an array.
    to_npz : The table as arrays in one NPZ file.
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
        row['central_x'] = float(state.composition[1, 1])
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
        """One column over the steps, shape (n_rows,)."""

        return np.array([row.get(name) for row in self.rows])

    def to_npz(self, path: str | Path) -> None:
        """The table, one array per column (the columns of the first row)."""

        names = list(self.rows[0]) if self.rows else []
        np.savez(path, **{name: self.column(name) for name in names})

    def copy(self) -> History:
        """A deep copy of the rows; snapshot files are shared."""

        new = History()
        new.rows = copy.deepcopy(self.rows)
        new.snapshots = list(self.snapshots)
        return new

    def __len__(self) -> int:
        return len(self.rows)
