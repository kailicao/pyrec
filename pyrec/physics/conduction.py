"""Another table of the electron conductive opacity, as an opacity family: YREC's opacity (radiative, then
1/kappa = 1/kappa_rad + 1/kappa_cond with LCONDOPACP) with the conductive part interpolated in a table of one's own
instead of Potekhin's `condall06.d`, such as Cassisi et al.'s (2021) update of it for the degenerate cores of red
giants.

The 2021 tables (Cassisi, Potekhin, Salaris & Pietrinferni, A&A, 654, A149) are at
https://www.ioffe.ru/astro/conduct/condint.html and are read as they are: condtab21_I.dat (without Blouin et al.'s
correction for hydrogen and helium), condtab21nd.dat (with it), and condtab21wd.dat and condtab21sd.dat (with it damped
weakly and strongly toward strong degeneracy).

The table has the format and the grid sizes of `condall06.d` (condopacp.f): a title line, then for each of the
MAXZ = 15 ion charges a line with Z and the MAXT = 19 values of log T, followed by MAXR = 64 lines, each log rho and
log10 K (the thermal conductivity, cgs) at the 19 temperatures. YREC's interpolation is used on it unchanged (cubic in
log rho and log T, linear in log Z_ion: condopacp's kernel), the table passed in the opacity kernel's data in place of
condopacp's; `plain` (YREC's own path, for the points the kernel leaves) takes it through condopacp's arrays, put
back after each call. A table on another grid needs condopacp's dimensions generalized first, and is refused.

Classes
-------
ConductiveTable : The table's arrays as condopacp holds them.
ConductiveOpacity : YREC's opacity with another conductive table.

Functions
---------
read_conductive_table : A table in condall06.d's format, read as condopacp reads it.
blouin_2020 : A table with Blouin et al.'s (2020) correction for hydrogen and helium.

"""

from __future__ import annotations

import math
from pathlib import Path
from typing import ClassVar, NamedTuple

import numpy as np

from pyrec._translated.opacity import condopacp as _cm
from pyrec.physics.opacity import Opacity


class ConductiveTable(NamedTuple):
    """condopacp's arrays (index 0 unused): at (MAXT + 1,) log T; ar (MAXR + 1,) log rho; az (MAXZ + 1,) log10 Z_ion;
    akap (MAXT + 1, MAXR + 1, MAXZ + 1) log10 K."""

    at: np.ndarray
    ar: np.ndarray
    az: np.ndarray
    akap: np.ndarray

    def shifted(self, dlog_k) -> ConductiveTable:
        """The same table with log10 K + dlog_k (a number, or an array broadcast against akap's (T, rho, Z) shape)."""
        akap = self.akap.copy()
        akap[1:, 1:, 1:] += dlog_k
        return self._replace(akap=akap)


def read_conductive_table(path) -> ConductiveTable:
    """A table in condall06.d's format (the module's docstring), read as condopacp.f reads it: the title line
    skipped, then list-directed numbers (Fortran's D exponents taken)."""
    lines = Path(path).read_text().splitlines()
    numbers = [float(v.replace('D', 'E').replace('d', 'e')) for line in lines[1:]
               for v in line.replace(',', ' ').split()]
    at = np.zeros(_cm.MAXT + 1)
    ar = np.zeros(_cm.MAXR + 1)
    az = np.zeros(_cm.MAXZ + 1)
    akap = np.zeros((_cm.MAXT + 1, _cm.MAXR + 1, _cm.MAXZ + 1))
    need = _cm.MAXZ * (1 + _cm.MAXR) * (1 + _cm.MAXT)
    if len(numbers) < need:
        raise ValueError(f'{path}: {len(numbers)} numbers, condopacp\'s grid needs {need} (MAXZ = {_cm.MAXZ}, '
                         f'MAXT = {_cm.MAXT}, MAXR = {_cm.MAXR})')
    k = 0
    for iz in range(1, _cm.MAXZ + 1):
        az[iz] = math.log10(numbers[k])
        at[1:] = numbers[k + 1:k + 1 + _cm.MAXT]
        k += 1 + _cm.MAXT
        for ir in range(1, _cm.MAXR + 1):
            ar[ir] = numbers[k]
            akap[1:, ir, iz] = numbers[k + 1:k + 1 + _cm.MAXT]
            k += 1 + _cm.MAXT
    return ConductiveTable(at, ar, az, akap)


# Blouin et al. (2020), by Z_ion: alpha, a, b, log rho_0, log T_0, sigma_rho, sigma_T (as in MESA's kap, condint.f90).
BLOUIN = {1: (-0.52, 2.0, 10.0, 5.45, 8.40, 5.14, 0.45), 2: (-0.46, 1.25, 2.5, 6.50, 8.57, 6.20, 0.55)}


def blouin_2020(table: ConductiveTable) -> ConductiveTable:
    """The table with the conductivity of hydrogen and helium corrected at moderate coupling and moderate degeneracy.

    Blouin et al. (2020, ApJ, 899, 46) fit the ratio of their conductivity to Cassisi et al.'s (2007), the table's, by
    1 + g H(g), where g is a tilted Gaussian in log rho and log T and H a smooth step that cuts it off below g = 1/2.
    MESA applies the same fit by default. Between hydrogen, helium, and lithium, YREC's interpolation in log Z_ion
    blends the corrected and the uncorrected tables, as MESA's.

    Parameters
    ----------
    table : ConductiveTable
        Potekhin's table as YREC has it (`read_conductive_table`).

    Returns
    -------
    ConductiveTable

    """
    shift = np.zeros((_cm.MAXT, _cm.MAXR, _cm.MAXZ))
    for charge, (alpha, a, b, log_rho_0, log_t_0, sigma_rho, sigma_t) in BLOUIN.items():
        rho, t = table.ar[None, 1:] - log_rho_0, table.at[1:, None] - log_t_0
        g = a * np.exp(-((t * math.cos(alpha) + rho * math.sin(alpha)) / sigma_t)**2
                       - ((t * math.sin(alpha) - rho * math.cos(alpha)) / sigma_rho)**2)
        step = 0.5 * np.tanh(b * (g - 0.5)) + 0.5
        shift[:, :, np.isclose(table.az[1:], math.log10(charge))] = np.log10(1.0 + g * step)[:, :, None]
    return table.shifted(shift)


class ConductiveOpacity(Opacity):
    """YREC's opacity with the conductive part from `table` (the module's docstring); needs LCONDOPACP (YREC's
    Potekhin branch), whose table it replaces.

    Parameters
    ----------
    table : ConductiveTable, str, or Path
        The table, or a file in condall06.d's format.

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("getopac.f:getopac", "condopacp.f:condopacp"),
                                                   "plain": ("getopac.f:getopac", "condopacp.f:condopacp")}

    def __init__(self, table):
        super().__init__()
        self.table = table if isinstance(table, ConductiveTable) else read_conductive_table(table)

    def _check(self) -> None:
        from pyrec._translated.io import nmlpar_mod
        if not nmlpar_mod.lcondopacp:
            raise ValueError('ConductiveOpacity replaces the table of YREC\'s Potekhin branch: set LCONDOPACP '
                             '(opacity: conductive_potekhin: true)')

    def kernel_args(self):
        self._check()
        t = self.table
        return super().kernel_args()._replace(at=t.at, ar=t.ar, az=t.az, akap=t.akap)

    def plain(self, log_density, log_temperature, x, z, composition, ionization):
        self._check()
        if _cm.krun != _cm.KRUN_READ:          # YREC's table read first, so that the swap below is not undone
            super().plain(log_density, log_temperature, x, z, composition, ionization)
        keep = (_cm.at.copy(), _cm.ar.copy(), _cm.az.copy(), _cm.akap.copy())
        t = self.table
        try:
            _cm.at[:], _cm.ar[:], _cm.az[:], _cm.akap[:] = t.at, t.ar, t.az, t.akap
            return super().plain(log_density, log_temperature, x, z, composition, ionization)
        finally:
            _cm.at[:], _cm.ar[:], _cm.az[:], _cm.akap[:] = keep
