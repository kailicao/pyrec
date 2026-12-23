"""MESA's photosphere tables (atm_option = 'table', atm_table = 'photosphere') as a surface-pressure table that YREC
reads: its Kurucz option (KTTAU = 3, FATM) takes log P where T = Teff on 57 temperatures and 11 gravities, and MESA's
tables hold the gas pressure at the same points, for eight Z.

    c.settings['atmosphere'] = {'t_tau_relation': 3}
    c.settings['unmapped']['fatm'] = write_table('photosphere.tab', z=0.0164)

The pressure is the gas's and the radiation's at Teff, as MESA adds them. Between the Z of the tables, log P goes by a
cubic through the four nearest in log Z (MESA: a monotonic cubic in P); beyond them, the end's table. YREC interpolates
in log Teff and log g, with its own splines, and turns to a gray atmosphere above log Teff = 3.95, as with its own
tables. Only MESA's data files are read, no library.

Functions
---------
read_tables : MESA's tables: [Z], Teff, log g, and the gas pressure.
write_table : One Z's table in YREC's format.

"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

A_RAD = 7.565733e-15                 # radiation constant, erg cm^-3 K^-4
Z_SUN = 0.0179492                    # MESA's Z for [Z] = 0 in these tables (GN93)
# The temperatures (K) and log g of YREC's Kurucz tables.
TEFF = np.concatenate([np.arange(3500.0, 10000.0, 250.0), np.arange(10000.0, 13000.0, 500.0),
                       np.arange(13000.0, 36000.0, 1000.0), [37500.0, 40000.0]])
LOG_G = np.arange(0.0, 5.1, 0.5)


def read_tables(folder: str | Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """MESA's photosphere tables.

    Parameters
    ----------
    folder : str or pathlib.Path, optional
        MESA's data/atm_data; that of PYREC_MESA_DIR, unless given.

    Returns
    -------
    tuple of np.ndarray
        [Z] (rising), Teff (K), log g, and the gas pressure (dyn cm^-2) by Z, Teff, and log g; NaN outside the range
        each file gives as valid.

    """
    folder = Path(folder or Path(os.environ['PYREC_MESA_DIR']) / 'data' / 'atm_data')
    z, pressure = [], []
    for path in folder.glob('Z[mp][0-9][0-9].tbl'):
        lines = path.read_text().splitlines()
        z.append(float(lines[1].split('=')[1].split()[0]))
        valid = np.array(lines[1].split('RANGE:')[1].split(), dtype=int)
        body = np.array([line.split() for line in lines[3:]], dtype=np.float64)
        body[:, 1:][np.arange(1, len(body) + 1)[:, None] > valid] = np.nan
        pressure.append(body)
    if not z:
        raise FileNotFoundError(f'no photosphere tables (Zp00.tbl and others) in {folder}')
    order = np.argsort(z)
    header = lines[2].replace('log g =', ' ').split('@')[1].split()
    pressure = np.array(pressure)[order]
    return np.array(z)[order], pressure[0, :, 0], np.array(header, dtype=np.float64), pressure[:, :, 1:]


def write_table(path: str | Path, z: float, folder: str | Path | None = None) -> str:
    """MESA's photosphere table at Z, in the format of YREC's Kurucz tables.

    Parameters
    ----------
    path : str or pathlib.Path
        The file to write.
    z : float
        The star's Z.
    folder : str or pathlib.Path, optional
        As read_tables'.

    Returns
    -------
    str
        The file's absolute path, for `unmapped.fatm` (FATM).

    """
    log_z, teff, log_g, gas = read_tables(folder)
    column = np.searchsorted(log_g, LOG_G)
    if not np.array_equal(log_g[column], LOG_G):
        raise ValueError("MESA's photosphere tables no longer have the log g of YREC's Kurucz tables")
    log_p = np.log10(gas[:, :, column] + A_RAD / 3.0 * teff[:, None]**4)
    # MESA's temperatures are YREC's, but for 37500 K: linear in log Teff there.
    hi = np.searchsorted(teff, TEFF)
    lo = np.where(teff[hi] == TEFF, hi, hi - 1)
    part = np.log(TEFF / teff[lo]) / np.log(teff[hi] / teff[hi - 1])
    log_p = log_p[:, lo] + part[:, None] * (log_p[:, hi] - log_p[:, lo])
    at = min(max(np.log10(z / Z_SUN), log_z[0]), log_z[-1])
    first = min(max(int(np.searchsorted(log_z, at)) - 2, 0), len(log_z) - 4)
    near = log_z[first:first + 4]
    weight = [np.prod([(at - b) / (a - b) for b in near if b != a]) for a in near]
    log_p = np.tensordot(weight, log_p[first:first + 4], axes=1)
    log_p[np.isnan(log_p)] = -999.0                      # YREC's mark for no value

    def rows(values):
        return ''.join(''.join(f'{v:16.8E}' for v in values[i:i + 4]) + '\n' for i in range(0, len(values), 4))
    path = Path(path).resolve()
    path.write_text(f' LOG ABUND:{at:16.8E}\n LOG TEFF:\n{rows(np.log10(TEFF))} LOG G:\n{rows(LOG_G)} LOG PRESSURE:\n'
                    + ''.join(rows(p) for p in log_p))
    return str(path)
