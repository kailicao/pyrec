"""A tabulated equation of state blended into YREC's over a range of density, as an EOS family: the frame for the
degenerate core's EOS of one's own choice (Potekhin & Chabrier 2010, or Skye). Neither table is in YREC's input, so
the family takes any table in the form below, and its tests use a table made from YREC's own EOS.

The blend follows YREC's own ramp from its EOS to OPAL 2006 (eqstat2.f, the LRAMP branch): with a weight w between 0
and 1, each of DL, BETA, RMU, AMU, EMU, QDT, QDP, QCP, and DELA moves from YREC's value toward the table's by w (DL =
DL + w (DL_table - DL)), D = 10^DL, BETAI = 1 / BETA, and BETA14 = 1 - BETA, as the ramp sets them. The second
derivatives (QDTT to QCPP), ETA, the ionization, and the messages stay YREC's, as they do in the ramp. w rises
linearly from 0 at `log_density[0]` to 1 at `log_density[1]` in YREC's log rho at the point, and is 0 outside the
table.

The table is for one composition, the core's (say, a helium core with its metals): the family does not read the
point's X and Z, so it is blended in only where the density range says, which is the user's to set so that it holds
only the core. A table is made from any EOS family on a grid by `table_from`.

Classes
-------
BlendedEOS : YREC's EOS with a table blended in above a density.

Functions
---------
table_from : A table in BlendedEOS's form, from an EOS family evaluated on a grid.

Constants
---------
TABLE_FIELDS : The table's quantities, in order.

"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from pyrec.physics.eos import EOS
from pyrec.support import accel

# The table's quantities (EOSResult's names), in its first index's order: those YREC's ramp to OPAL 2006 moves.
TABLE_FIELDS = ('log_density', 'beta', 'gas_constant_over_mu', 'ions_per_mass', 'electrons_per_mass',
                'dlnrho_dlnt', 'dlnrho_dlnp', 'cp', 'nabla_ad')

_default_point = EOS.point               # the default's kernels, by module-level names (the chains copy the globals)
_default_hints = EOS.update_hints


def _bilinear_py(table, k, i, j, a, b):
    """Quantity k of the table, bilinear between (i, j) and (i + 1, j + 1) at fractions a (log T) and b (log P)."""
    return ((1.0 - a) * ((1.0 - b) * table[k, i, j] + b * table[k, i, j + 1])
            + a * ((1.0 - b) * table[k, i + 1, j] + b * table[k, i + 1, j + 1]))


_bilinear = accel.njit(_bilinear_py, inline="always", _nrt=False)


def _blend_py(r, log_temperature, log_pressure, log_t, log_p, table, rho_lo, rho_hi):
    """r (YREC's EOS: point's 28 values or plain's 22, the first 21 alike) with the table blended in (the module's
    docstring)."""
    dl0 = r[2]
    if dl0 <= rho_lo:
        return r
    w = 1.0 if dl0 >= rho_hi else (dl0 - rho_lo) / (rho_hi - rho_lo)
    nt = log_t.shape[0]
    npr = log_p.shape[0]
    if not (log_t[0] <= log_temperature <= log_t[nt - 1] and log_p[0] <= log_pressure <= log_p[npr - 1]):
        return r
    # Bilinear on the regular grid.
    ft = (log_temperature - log_t[0]) / (log_t[1] - log_t[0])
    fp = (log_pressure - log_p[0]) / (log_p[1] - log_p[0])
    i = min(int(ft), nt - 2)
    j = min(int(fp), npr - 2)
    a = ft - i
    b = fp - j
    dl = dl0 + w * (_bilinear(table, 0, i, j, a, b) - dl0)
    beta = r[4] + w * (_bilinear(table, 1, i, j, a, b) - r[4])
    return ((r[0], r[1], dl, 10.0 ** dl, beta, 1.0 / beta, 1.0 - beta,
             r[7] + w * (_bilinear(table, 2, i, j, a, b) - r[7]), r[8] + w * (_bilinear(table, 3, i, j, a, b) - r[8]),
             r[9] + w * (_bilinear(table, 4, i, j, a, b) - r[9]), r[10],
             r[11] + w * (_bilinear(table, 5, i, j, a, b) - r[11]),
             r[12] + w * (_bilinear(table, 6, i, j, a, b) - r[12]),
             r[13] + w * (_bilinear(table, 7, i, j, a, b) - r[13]),
             r[14] + w * (_bilinear(table, 8, i, j, a, b) - r[14])) + r[15:])


_blend = accel.njit(_blend_py, inline="always", _nrt=False)


class BlendedEOS(EOS):
    """YREC's EOS with a tabulated one blended in above a density (the module's docstring).

    Parameters
    ----------
    log_t, log_p : array_like of float64, shapes (nt,) and (np,)
        The table's log10 T (K) and log10 P (dyn cm^-2), each evenly spaced and increasing, at least 2 points.
    table : array_like of float64, shape (9, nt, np)
        The table's quantities (TABLE_FIELDS) at each (log T, log P).
    log_density : (float, float)
        log10 rho (g cm^-3) where the blend starts (w = 0) and where it is whole (w = 1); equal ends make a step.

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("eqstat2.f:eqstat2",), "update_hints": (),
                                                   "plain": ("eqstat.f:eqstat",)}

    def __init__(self, log_t, log_p, table, log_density):
        super().__init__()
        self.log_t = np.ascontiguousarray(log_t, dtype=np.float64)
        self.log_p = np.ascontiguousarray(log_p, dtype=np.float64)
        self.table = np.ascontiguousarray(table, dtype=np.float64)
        lo, hi = (float(v) for v in log_density)
        nt, npr = self.log_t.shape[0], self.log_p.shape[0]
        if nt < 2 or npr < 2 or self.table.shape != (len(TABLE_FIELDS), nt, npr):
            raise ValueError(f"BlendedEOS: table of shape ({len(TABLE_FIELDS)}, {nt}, {npr}) wanted, "
                             f"got {self.table.shape}")
        for name, ax in (('log_t', self.log_t), ('log_p', self.log_p)):
            step = np.diff(ax)
            if not (np.all(step > 0.0) and np.allclose(step, step[0], rtol=1e-9, atol=0.0)):
                raise ValueError(f"BlendedEOS: {name} must be evenly spaced and increasing")
        if hi < lo:
            raise ValueError("BlendedEOS: log_density is (start, whole), start <= whole")
        self.rho_lo = lo
        self.rho_hi = hi if hi > lo else np.nextafter(lo, np.inf)    # a step: w = 1 just above the start

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt, dlnrho_dlnp,
              cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x, debye_y, debye_z,
              scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, data):
        """YREC's kernel, then the table blended in (`_blend`)."""
        d, log_t, log_p, table, rho_lo, rho_hi = data
        r = _default_point(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt,
                           dlnrho_dlnp, cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x,
                           debye_y, debye_z, scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, d)
        return _blend(r, log_temperature, log_pressure, log_t, log_p, table, rho_lo, rho_hi)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def update_hints(result, hints, data):
        _default_hints(result, hints, data[0])

    def kernel_args(self) -> tuple:
        return (super().kernel_args(), self.log_t, self.log_p, self.table, self.rho_lo, self.rho_hi)

    def plain(self, *args):
        """The translated eqstat (`EOS.plain`), then the table blended in (args[0] and args[2]: log T and log P)."""
        r = super().plain(*args)
        return _blend_py(r, float(args[0]), float(args[2]), self.log_t, self.log_p, self.table, self.rho_lo,
                         self.rho_hi)


def table_from(eos, log_t, log_p, x: float, z: float) -> np.ndarray:
    """The table (TABLE_FIELDS, shape (9, len(log_t), len(log_p))) of an EOS family at (x, z) on the grid, each
    log T's row from low P to high (the family's __call__, which needs a case's tables loaded: pyrec.setup)."""
    tt, pp = np.meshgrid(np.asarray(log_t, dtype=np.float64), np.asarray(log_p, dtype=np.float64), indexing='ij')
    res = eos(pp, tt, x, z)
    return np.stack([np.asarray(getattr(res, name), dtype=np.float64) for name in TABLE_FIELDS])
