"""An extra energy source or sink, as a network family: YREC's energy generation plus a term of one's own,
eps_x = A rho^a T^b (erg g^-1 s^-1; A < 0 a sink, such as an extra cooling of the degenerate core), where
log_t_min < log T <= log_t_max, added to the net energy SUM1 and, as a eps_x and b eps_x, to its derivatives
d eps / d ln rho and d eps / d ln T (PEP, PET). The burning is YREC's: The term changes the energy, not the
composition, and the luminosities by source in the output (coefft's TLUMX) sum only the reactions. A = 0 returns the
kernel's result itself (YREC's run to the bit).

The power law covers parametrized cooling and heating terms; another form is a subclass whose `point` adds its own term
to the default's result, as this one's does, with its settings in `kernel_args`.

Classes
-------
ExtraEnergy : YREC's network with an extra energy term.

"""

from __future__ import annotations

from typing import ClassVar

from pyrec.physics.network import Network
from pyrec.support import accel

_default_point = Network.point       # the default's kernel, by a module-level name (the chains copy the globals)


@accel.njit(inline="always", _nrt=False)
def _term(log_density, log_temperature, a_coef, a_rho, b_t, log_t_min, log_t_max):
    """eps_x = A rho^a T^b inside the window, else 0."""
    if log_temperature <= log_t_min or log_temperature > log_t_max:
        return 0.0
    return a_coef * 10.0 ** (a_rho * log_density + b_t * log_temperature)


class ExtraEnergy(Network):
    """YREC's network with eps_x = A rho^a T^b added where log_t_min < log T <= log_t_max (the module's docstring).

    Parameters
    ----------
    coefficient : float
        A (erg g^-1 s^-1 at rho = 1 g cm^-3, T = 1 K); negative for a sink.
    density_exponent, temperature_exponent : float
        a and b.
    log_t_min, log_t_max : float, optional
        The window in log10 T (K); default everywhere the solver calls the network, which is above TCUT(1)
        (network.log_t_thresholds' first entry, 6.5 by default): In cooler shells of a run the term is not added,
        whatever the window, though a call of the family on arrays adds it there.

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("engeb.f:engeb",), "plain": ("engeb.f:engeb",)}

    def __init__(self, coefficient: float, density_exponent: float = 0.0, temperature_exponent: float = 0.0,
                 log_t_min: float = -1.0e99, log_t_max: float = 1.0e99):
        super().__init__()
        self.settings = (float(coefficient), float(density_exponent), float(temperature_exponent), float(log_t_min),
                         float(log_t_max))

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, composition, shell, rates, data):
        d, a_coef, a_rho, b_t, lo, hi = data
        r = _default_point(log_density, log_temperature, composition, shell, rates, d)
        if a_coef == 0.0:
            return r
        e = _term(log_density, log_temperature, a_coef, a_rho, b_t, lo, hi)
        if e == 0.0:
            return r
        return (r[0], r[1], r[2], r[3], r[4], r[5] + a_rho * e, r[6] + b_t * e, r[7] + e, r[8], r[9], r[10], r[11])

    def kernel_args(self, saved=None):
        return (super().kernel_args(saved),) + self.settings

    def kernel_args_out(self, data) -> None:
        super().kernel_args_out(data[0])

    def _grid_data(self):
        d, *rest = self.kernel_args()
        return (d._replace(taucz=0.0), *rest)

    def plain(self, log_density, log_temperature, composition, shell, rates):
        r = super().plain(log_density, log_temperature, composition, shell, rates)
        a_coef, a_rho, b_t, lo, hi = self.settings
        e = 0.0 if a_coef == 0.0 else getattr(_term, "py_func", _term)(float(log_density), float(log_temperature),
                                                                       a_coef, a_rho, b_t, lo, hi)
        if e == 0.0:
            return r
        out = list(r)
        out[5] += a_rho * e
        out[6] += b_t * e
        out[7] += e
        return tuple(out)
