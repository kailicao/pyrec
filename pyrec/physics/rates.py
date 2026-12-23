"""Tabulated factors on YREC's reaction rates, as a network family: each reaction's rate multiplied by a factor
tabulated against log T, so that a run takes another compilation's rates (NACRE II's, MESA's defaults) as their ratio
to YREC's.

The reactions are YREC's 1-7, the pp chain's and the CN cycle's proton captures, which YREC scales by the namelist's
SSTANDARD. In the energy generation (engeb.f), this family multiplies those factors, at each point, by its tables'
factors at the point's log T, and adds each factor's logarithmic slope to the rate's temperature derivative in
d eps / d ln T (PET = sum over reactions of DG_i DRATT_i; the factor adds DG_i d ln f_i / d ln T). The burning
computes its rates on its own (mix.f's call of RATES, shell by shell): there the factors multiply the rates RATES
stores (HR1-HR7) at each shell's log T, before the burning (mix.set_rate_factors, around `burn`). Not covered: the
alpha captures and the triple-alpha reaction (8, 10-12), which have no SSTANDARD; Be7's electron capture, which
RATES folds into a branching; rotation's own burning (rotmix.f's call of RATES); the timestep's estimate of the
burning (xtime.f's call of RATES); and the neutrino fluxes of main.f's output block, which call engeb directly.

A factor table is the ratio of the rate wanted to YREC's own as the case runs it, SSTANDARD included: The factors
multiply the case's SSTANDARD, so a factor of 1 leaves the run as it is. YREC's rate of reaction i is
rate_i = rho N_A (N_A <sigma v>_i) / (A_a A_b (1 + delta_ab)) e^U_i SSTANDARD_i per gram per second, less the
nuclei's mass fractions, which YREC multiplies in later (a + b the reaction's nuclei, U_i the screening), so a
tabulated N_A <sigma v> gives the factor through `yrec_rate`, YREC's unscreened
N_A <sigma v> at a log T without SSTANDARD (taken from the kernel itself; the nuclei's masses: `MASSES`, integers,
as an assumption still to check against YREC's constants), times the case's SSTANDARD_i (`factor_table`). The
factors therefore hold for the case whose setup made them, or one with the same SSTANDARD: with LNEWNUC, YREC sets
SSTANDARD_i to the namelist's S-factors over the reference rates' (0.5 for N14+p, S0 = 1.66 keV b against 3.32).

Classes
-------
TabulatedRates : YREC's network with tabulated factors on reactions 1-7.

Functions
---------
yrec_rate : YREC's unscreened N_A <sigma v> of a reaction at log T, without SSTANDARD (after a case's setup).
factor_table : The factor (log10) against log T that turns the case's rate into a tabulated N_A <sigma v>.

"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from pyrec._translated.network.engeb import SP_1EM12    # engeb.f's 1.E-12, a single-precision constant
from pyrec.physics.network import Network
from pyrec.support import accel

_default_point = Network.point       # the default's kernel, by a module-level name (the chains copy the globals)

# YREC's reactions that SSTANDARD scales, by name -> index of SSTANDARD (engeb.f).
REACTIONS = {'p+p': 1, 'he3+he3': 2, 'he3+he4': 3, 'c12+p': 4, 'c13+p': 5, 'n14+p': 6, 'o16+p': 7}
# The nuclei's masses (amu) and whether the two are alike, for N_A <sigma v> (integers: an assumption to check).
MASSES = {'p+p': (1.0, 1.0, 2.0), 'he3+he3': (3.0, 3.0, 2.0), 'he3+he4': (3.0, 4.0, 1.0), 'c12+p': (12.0, 1.0, 1.0),
          'c13+p': (13.0, 1.0, 1.0), 'n14+p': (14.0, 1.0, 1.0), 'o16+p': (16.0, 1.0, 1.0)}
_N_A = 6.02214076e23


@accel.njit(_nrt=False)
def _interp(log_t, table, t):
    """Linear in log T, clipped at the ends: (log10 f, d log10 f / d log10 T)."""
    n = log_t.shape[0]
    if t <= log_t[0]:
        return table[0], 0.0
    if t >= log_t[n - 1]:
        return table[n - 1], 0.0
    i = 0
    while log_t[i + 1] < t:
        i += 1
    s = (table[i + 1] - table[i]) / (log_t[i + 1] - log_t[i])
    return table[i] + s * (t - log_t[i]), s


@accel.njit(_nrt=False)
def _scale(sstandard, base, which, log_t, tables, t, slopes):
    """sstandard[which[k]] = base[which[k]] * f_k(t); slopes[k] = d ln f_k / d ln T."""
    for k in range(which.shape[0]):
        lf, s = _interp(log_t, tables[k], t)
        sstandard[which[k]] = base[which[k]] * 10.0 ** lf
        slopes[k] = s


class TabulatedRates(Network):
    """YREC's network with tabulated factors on reactions 1-7, in the energy and the burning (the module's docstring).

    Parameters
    ----------
    factors : dict
        Reaction name (`REACTIONS`) -> log10 of the factor on YREC's rate, an array on `log_t`.
    log_t : array_like
        The tables' log10 T (K), increasing; the factors are linear in log T between, constant beyond.

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("engeb.f:engeb",), "plain": ("engeb.f:engeb",)}

    def __init__(self, factors: dict, log_t):
        super().__init__()
        unknown = set(factors) - set(REACTIONS)
        if unknown:
            raise ValueError(f'reactions {sorted(unknown)}: the factors apply to {sorted(REACTIONS)}')
        self.log_t = np.ascontiguousarray(log_t, dtype=np.float64)
        names = sorted(factors, key=REACTIONS.get)
        self.which = np.array([REACTIONS[n] for n in names], dtype=np.int64)
        self.tables = np.ascontiguousarray([np.broadcast_to(np.asarray(factors[n], dtype=np.float64),
                                                            self.log_t.shape) for n in names])
        self.names = names
        if not np.isfinite(self.tables).all():
            raise ValueError('a rate factor that is not finite: the tables hold log10 of the factor, and a factor can '
                             'only be made where YREC sets the rate (above TCUT(1), log T = 6.5 by default)')

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, composition, shell, rates, data):
        d, base, which, log_t, tables, slopes = data
        _scale(d.sstandard, base, which, log_t, tables, log_temperature, slopes)
        r = _default_point(log_density, log_temperature, composition, shell, rates, d)
        if r[7] - r[10] <= SP_1EM12:               # SUM1 before the losses (ENU): engeb's derivatives are 0
            return r
        extra = 0.0
        for k in range(which.shape[0]):
            i = which[k]
            if i < d.dg.shape[0]:
                extra += d.dg[i] * slopes[k]
        return (r[0], r[1], r[2], r[3], r[4], r[5], r[6] + extra, r[7], r[8], r[9], r[10], r[11])

    def kernel_args(self, saved=None):
        d = super().kernel_args(saved)
        base = np.array(d.sstandard, dtype=np.float64)
        d = d._replace(sstandard=base.copy())      # the family's own copy, scaled point by point
        return (d, base, self.which, self.log_t, self.tables, np.zeros(self.which.shape[0]))

    def kernel_args_out(self, data) -> None:
        super().kernel_args_out(data[0])

    def _grid_data(self):
        d, *rest = self.kernel_args()
        return (d._replace(taucz=0.0), *rest)

    def burn(self, state, start, timestep, level=1, zones=None):
        from pyrec._translated.convection import mix as _mix
        _mix.set_rate_factors(self.which, self.log_t, self.tables)
        try:
            super().burn(state, start, timestep, level, zones)
        finally:
            _mix.set_rate_factors(np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros((0, 0)))

    def plain(self, log_density, log_temperature, composition, shell, rates):
        from pyrec._translated.io import nmlpar_mod
        from pyrec._translated.network import engeb as _engeb
        keep = nmlpar_mod.sstandard.copy()
        slopes = np.zeros(self.which.shape[0])
        try:
            _scale(nmlpar_mod.sstandard, keep, self.which, self.log_t, self.tables, float(log_temperature), slopes)
            r = list(super().plain(log_density, log_temperature, composition, shell, rates))
        finally:
            nmlpar_mod.sstandard[:] = keep
        if r[7] - r[10] > SP_1EM12:                # as `point`
            r[6] += float(sum(_engeb.dg[i] * s for i, s in zip(self.which, slopes) if i < _engeb.dg.shape[0]))
        return tuple(r)


def yrec_rate(name: str, log_t) -> np.ndarray:
    """YREC's unscreened N_A <sigma v> (cm^3 mol^-1 s^-1) of reaction `name` at each log T, without
    SSTANDARD: engeb at a solar composition and rho = 1 g cm^-3 (more where the rate is below engeb's floor,
    1e-5), its rate divided by rho, the screening factor e^U, and SSTANDARD, and converted by `MASSES` (the module's
    docstring); 0 where engeb sets none. Needs a case's setup."""
    from pyrec._translated.network import engeb as _engeb
    i = REACTIONS[name]
    a, b, alike = MASSES[name]
    net = Network()
    comp = np.zeros((16, 2))
    comp[1, 1], comp[2, 1], comp[4, 1], comp[5, 1], comp[6, 1] = 0.7, 0.28, 1e-4, 3e-3, 4e-5
    comp[7, 1], comp[9, 1] = 1e-3, 9e-3
    out = []
    for t in np.atleast_1d(np.asarray(log_t, dtype=np.float64)):
        value = 0.0
        for dl in (0.0, 3.0, 6.0, 9.0):           # engeb zeroes a rate below 1e-5: raise rho until it is above
            net.plain(dl, float(t), comp, 1, tuple(np.zeros(3) for _ in range(15)))
            if _engeb.rate[i] > 0.0:
                value = _engeb.rate[i] / (10.0 ** dl * np.exp(_engeb.utot[i]) * _engeb_sstandard(i))
                break
        out.append(value * a * b * alike / _N_A)
    return np.array(out)


def _engeb_sstandard(i: int) -> float:
    from pyrec._translated.io import nmlpar_mod
    return float(nmlpar_mod.sstandard[i])


def factor_table(name: str, log_t, n_a_sigma_v) -> np.ndarray:
    """log10 of the factor on YREC's rate of reaction `name`, as the case runs it (its SSTANDARD included), that gives
    the tabulated N_A <sigma v> at each log T. Needs the case's setup (the module's docstring). Where YREC sets no rate
    (at or below TCUT(1), log T = 6.5 by default) there is none to multiply, and a ValueError names the temperatures.

    """

    case_rate = yrec_rate(name, log_t) * _engeb_sstandard(REACTIONS[name])
    if not (case_rate > 0.0).all():
        none = np.atleast_1d(np.asarray(log_t, dtype=np.float64))[case_rate <= 0.0]
        raise ValueError(f'{name}: YREC sets no rate at log T = {none.tolist()}, so no factor on it exists; start the '
                         'table above TCUT(1) (6.5 by default)')
    return np.log10(np.asarray(n_a_sigma_v, dtype=np.float64) / case_rate)
