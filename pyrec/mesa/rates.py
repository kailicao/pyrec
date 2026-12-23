"""MESA's raw reaction rates (shim_rates.f90), and the factors that pyrec.physics.rates.TabulatedRates takes from them:
MESA's rate of each of YREC's reactions 1-7 divided by YREC's own, against log T; and the same factors from the NACRE
II tables MESA's data holds (Xu et al. 2013), which MESA's defaults do not use.

MESA's rates module is set up as MESA's star sets it up with its star_job defaults (reactions.list, the default JINA
REACLIB, MESA's rate_tables, no Suzuki or special weak rates), and MESA's raw rate of a reaction is its unscreened
rate, N_A <sigma v> for a two-body reaction. The screening stays YREC's: The factors multiply YREC's unscreened rates,
and YREC's screening applies to the result.

NACRE II's tables (`data/rates_data/rate_tables/r_*_nacreII.dat` in MESA r26.04.1: N_A <sigma v> against T8) cover
four of YREC's reactions, He3+He3, C12+p, C13+p, and N14+p; p+p, He3+He4, and O16+p have none there. They are read
without MESA's library, log10 N_A <sigma v> linear in log T between the table's nodes (MESA itself fits the rate with
its monotone cubic in T8), so the values are the table's at its nodes.

Data
----
MESA_REACTION : YREC's reactions 1-7 by pyrec's name -> MESA's reaction.
NACRE2_TABLE : The four reactions NACRE II's tables in MESA's data cover, by pyrec's name -> the table's file.

Functions
---------
init : MESA's rates module set up (once per process).
raw_rate : MESA's raw rate of a reaction at each log T.
rate_factors : The factors (log10) on YREC's rates that give MESA's, for TabulatedRates.
nacre2_rate : NACRE II's N_A <sigma v> of a reaction at each log T, from MESA's data.
nacre2_factors : The factors (log10) on YREC's rates that give NACRE II's, for TabulatedRates.

"""

from __future__ import annotations

import ctypes
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from pyrec.mesa import library, mesa_dir, setup

# YREC's reactions (pyrec.physics.rates.REACTIONS) -> MESA's: the two-body reaction that YREC's rate stands for.
MESA_REACTION = {'p+p': 'r_h1_h1_wk_h2', 'he3+he3': 'r_he3_he3_to_h1_h1_he4', 'he3+he4': 'r_he3_ag_be7',
                 'c12+p': 'r_c12_pg_n13', 'c13+p': 'r_c13_pg_n14', 'n14+p': 'r_n14_pg_o15',
                 'o16+p': 'r_o16_pg_f17'}

NACRE2_TABLE = {'he3+he3': 'r_he3_he3_to_h1_h1_he4_nacreII.dat', 'c12+p': 'r_c12_pg_n13_nacreII.dat',
                'c13+p': 'r_c13_pg_n14_nacreII.dat', 'n14+p': 'r_n14_pg_o15_nacreII.dat'}

_READY = False


def init() -> None:
    """MESA's rates module set up as MESA's star sets it up (once per process; pyrec.mesa.setup first)."""
    global _READY
    if _READY:
        return
    setup()
    ierr = ctypes.c_int(0)
    library().pyrec_mesa_rates_init(ctypes.byref(ierr))
    if ierr.value != 0:
        raise RuntimeError(f"MESA's rates_init failed (ierr {ierr.value})")
    _READY = True


def raw_rate(reaction: str, log_t) -> np.ndarray:
    """MESA's raw rate of a reaction at each log T.

    Parameters
    ----------
    reaction : str
        MESA's name of the reaction (`r_c12_pg_n13`), or pyrec's (`c12+p`, MESA_REACTION).
    log_t : array_like
        log10 T (K).

    Returns
    -------
    numpy.ndarray
        MESA's unscreened rate (N_A <sigma v>, cm^3 mol^-1 s^-1, for a two-body reaction) at each log T.

    """
    init()
    lib = library()
    name = MESA_REACTION.get(reaction, reaction).encode()
    ir = lib.pyrec_mesa_rates_id(ctypes.c_char_p(name), ctypes.c_int(len(name)))
    if ir <= 0:
        raise KeyError(f'MESA has no reaction {name.decode()}')
    t = np.ascontiguousarray(np.atleast_1d(np.asarray(log_t, dtype=np.float64)))
    out = np.zeros_like(t)
    ierr = ctypes.c_int(0)
    p = ctypes.POINTER(ctypes.c_double)
    lib.pyrec_mesa_rates_raw(ctypes.c_int(ir), ctypes.c_int(t.size), t.ctypes.data_as(p), out.ctypes.data_as(p),
                             ctypes.byref(ierr))
    if ierr.value != 0:
        raise RuntimeError(f"MESA's get_raw_rate failed for {name.decode()} (ierr {ierr.value})")
    return out


def rate_factors(names, log_t) -> dict:
    """The factors (log10) on YREC's rates that give MESA's, for TabulatedRates: over YREC's rates as the case whose
    setup came last runs them, its SSTANDARD included (pyrec.physics.rates.factor_table), so they hold for that
    case, or one with the same SSTANDARD.

    Parameters
    ----------
    names : iterable of str
        pyrec's names of the reactions (MESA_REACTION's keys).
    log_t : array_like
        The table's log T grid.

    Returns
    -------
    dict
        {name: log10 of MESA's rate over the case's at each log T}, TabulatedRates' `factors`.

    """
    from pyrec.physics.rates import factor_table
    return {n: factor_table(n, log_t, raw_rate(n, log_t)) for n in names}


def _nacre2_table(reaction: str) -> tuple[np.ndarray, np.ndarray]:
    """A NACRE II table of MESA's data: log10 T and log10 N_A <sigma v> at its nodes (MESA's format: lines starting
    with '#', the number of rows, then T8 and the rate on each row, as raw_rates.f90's get_interp_table reads it).

    """

    if reaction not in NACRE2_TABLE:
        raise KeyError(f'no NACRE II table in MESA\'s data for {reaction} (those there: {sorted(NACRE2_TABLE)})')
    path = Path(mesa_dir()) / 'data' / 'rates_data' / 'rate_tables' / NACRE2_TABLE[reaction]
    lines = [ln.split() for ln in path.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith('#')]
    n = int(lines[0][0])
    rows = np.array([[float(v) for v in ln[:2]] for ln in lines[1:n + 1]])
    return np.log10(rows[:, 0]) + 8.0, np.log10(rows[:, 1])


def nacre2_rate(reaction: str, log_t: ArrayLike) -> np.ndarray:
    """NACRE II's N_A <sigma v> of a reaction at each log T, from MESA's data (the module's docstring).

    Parameters
    ----------
    reaction : str
        pyrec's name of the reaction (NACRE2_TABLE's keys).
    log_t : array_like
        log10 T (K), within the table's range.

    Returns
    -------
    numpy.ndarray, shape: `(len(log_t),)`, dtype: ``float64``
        N_A <sigma v> (cm^3 mol^-1 s^-1) at each log T: the table's at its nodes, log10 of it linear in log T between.

    Raises
    ------
    KeyError
        For a reaction with no NACRE II table in MESA's data.
    ValueError
        For a log T outside the table.

    """

    lt, lr = _nacre2_table(reaction)
    t = np.atleast_1d(np.asarray(log_t, dtype=np.float64))
    if t.min() < lt[0] or t.max() > lt[-1]:
        raise ValueError(f'{reaction}: NACRE II\'s table runs from log T {lt[0]:.4f} to {lt[-1]:.4f}')
    return 10.0 ** np.interp(t, lt, lr)


def nacre2_factors(names: Iterable[str], log_t: ArrayLike) -> dict:
    """The factors (log10) on YREC's rates that give NACRE II's, for TabulatedRates: over YREC's rates as the case
    whose setup came last runs them, its SSTANDARD included (pyrec.physics.rates.factor_table), so they hold for that
    case, or one with the same SSTANDARD.

    Parameters
    ----------
    names : iterable of str
        pyrec's names of the reactions (NACRE2_TABLE's keys).
    log_t : array_like
        The table's log T grid, within each reaction's NACRE II table.

    Returns
    -------
    dict
        {name: log10 of NACRE II's rate over the case's at each log T}, TabulatedRates' `factors`.

    """

    from pyrec.physics.rates import factor_table
    return {n: factor_table(n, log_t, nacre2_rate(n, log_t)) for n in names}
