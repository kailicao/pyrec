"""A scale factor on the neutrino losses, as a network family (the degenerate core's physics of the red-giant branch:
a factor on the thermal neutrino losses).

YREC's energy generation (engeb.f) adds the neutrino losses last, above TCUT(5): ENU (negative) to the net energy
SUM1, and its derivatives to PEP and PET (Itoh et al. 1996 through NEUTRINO with LNULOS1, else the old fits). Both
come out of the kernel already summed, so this family takes the losses' share as the difference between the kernel
with them and without them (TCUT(5) raised past every point, in a copy of the data), and scales that share:
eps = eps_without + f (eps_with - eps_without), and so for d eps / d ln rho; ENU is f ENU. The nuclear part before
the losses is the same in both calls (the same inputs, the same thresholds), so the difference is the losses' term.
d eps / d ln T is scaled the same way: with LNULOS1 too, the difference is the losses' term, since pyrec follows
engeb.f as YREC's pull request #76 left it (PET = PET + DSNUDT; 7be4133 writes PEP + DSNUDT). f = 1 returns the kernel's
result itself (YREC's run to the bit), f = 0 YREC's without the losses.

Not covered: the losses written to the .snu file and the screen by main.f's output block, which calls engeb itself.

Classes
-------
ScaledNeutrinos : YREC's network with its neutrino losses multiplied by a factor.

"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from pyrec.physics.network import Network
from pyrec.support import accel

_default_point = Network.point       # the default's kernel, by a module-level name (the chains copy the globals)

_NO_LOSSES = 1.0e99                  # TCUT(5) past every point: engeb adds no losses


def _scaled_py(r, q, f):
    """The result r with its losses' share (r - q in SUM1, PEP, PET) multiplied by f, and ENU by f."""
    g = f - 1.0
    return (r[0], r[1], r[2], r[3], r[4], r[5] + g * (r[5] - q[5]), r[6] + g * (r[6] - q[6]),
            r[7] + g * (r[7] - q[7]), r[8], r[9], f * r[10], r[11])


_scaled = accel.njit(_scaled_py, inline="always", _nrt=False)


class ScaledNeutrinos(Network):
    """YREC's network with its neutrino losses multiplied by `factor` (the module's docstring).

    Parameters
    ----------
    factor : float
        The factor on the losses (1: YREC's; 0: none), in the energy and its derivatives.

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("engeb.f:engeb",), "plain": ("engeb.f:engeb",)}

    def __init__(self, factor: float):
        super().__init__()
        self.factor = float(factor)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, composition, shell, rates, data):
        d, d_off, f = data
        if f == 1.0 or log_temperature <= d.tcut[5]:
            return _default_point(log_density, log_temperature, composition, shell, rates, d)
        # Without the losses first, so that what the kernel leaves in the data (its saved scalars) is the full call's.
        q = _default_point(log_density, log_temperature, composition, shell, rates, d_off)
        r = _default_point(log_density, log_temperature, composition, shell, rates, d)
        return _scaled(r, q, f)

    def kernel_args(self, saved=None):
        d = super().kernel_args(saved)
        tcut = np.array(d.tcut, dtype=np.float64)
        tcut[5] = _NO_LOSSES
        return (d, d._replace(tcut=tcut), self.factor)

    def kernel_args_out(self, data) -> None:
        super().kernel_args_out(data[0])

    def _grid_data(self):
        d, d_off, f = self.kernel_args()
        return (d._replace(taucz=0.0), d_off._replace(taucz=0.0), f)

    def plain(self, log_density, log_temperature, composition, shell, rates):
        from pyrec._translated.io import nmlpar_mod
        if self.factor == 1.0 or log_temperature <= nmlpar_mod.tcut[5]:
            return super().plain(log_density, log_temperature, composition, shell, rates)
        keep = float(nmlpar_mod.tcut[5])
        try:                                       # without the losses first, as `point`
            nmlpar_mod.tcut[5] = _NO_LOSSES
            q = super().plain(log_density, log_temperature, composition, shell, rates)
        finally:
            nmlpar_mod.tcut[5] = keep
        r = super().plain(log_density, log_temperature, composition, shell, rates)
        # plain's 11 results (no status): as _scaled, with a 0 in the status's place
        return _scaled_py(tuple(r) + (0,), tuple(q) + (0,), self.factor)[:11]
