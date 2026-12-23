"""The equation of state of a core that burns helium, as an EOS family. YREC's OPAL 2006 table is for one Z, the
envelope's, and gives a point of any Z that table's density; in a core where helium turns into carbon and oxygen, the
density at fixed P and T should rise by up to 25 percent, and does not (the site's page of eqstat2.f, bug 2).

`HeliumCoreEOS` keeps OPAL's departure from YREC's own EOS, taken at the table's Z, and moves YREC's own EOS to the
point's Z, where the excess metals count as YREC has them (as carbon; with LDIFZ, as more of the envelope's mix):

    q = q_own(X, Z) + [q(X, Z_t) - q_own(X, Z_t)],    q = log rho, 1 / A of the ions and electrons, d ln rho / d ln T,
                                                      d ln rho / d ln P, cp, nabla_ad,

with q_own the EOS without OPAL (Saha, the relativistic degenerate gas, SCV) and Z_t the table's Z, or the envelope's at
the run's start if larger, plus `excess`. Where OPAL does not reach, the bracket is 0 and q is YREC's own; on the ramp
at the table's edge the bracket carries the ramp's weight. At Z <= Z_t the point is YREC's EOS to the bit, so a run is
unchanged until helium burns (or metals settle past `excess`), and q is continuous at Z_t. R / mu follows from the
density, and the second derivatives are those of q_own, as YREC's are its own under OPAL (but where `LNUMDERIV`
differentiates OPAL's). The atmosphere keeps YREC's EOS whatever its Z: Metals that reach the surface make a step there,
1e-3 to 3e-3 in log rho for Z 0.02 above Z_t. On arrays, a few densities at log T below 7.1 and log P above 24 are NaN
or far off (log rho near 14, nabla_ad near 0): YREC's own EOS finds another root there from the start it is given.

Classes
-------
HeliumCoreEOS : YREC's EOS, with OPAL's table corrected for the metals that helium burning makes.

"""

from __future__ import annotations

from typing import ClassVar

from pyrec._translated.convection import comp_mod
from pyrec._translated.eos import debhu_mod, eos06misc_mod
from pyrec._translated.io import nmlpar_mod
from pyrec.physics.eos import EOS
from pyrec.support import accel

_default_point = EOS.point               # the default's kernels, by module-level names (the chains copy the globals)
_default_hints = EOS.update_hints


def _moved_py(own, own_t, full_t):
    """full_t (the EOS at Z_t; the first 21 values, alike in `point` and `plain`) moved by own - own_t."""
    dl = own[2] + (full_t[2] - own_t[2])
    d = 10.0 ** dl
    return ((full_t[0], full_t[1], dl, d, full_t[4], full_t[5], full_t[6], full_t[4] * full_t[1] / (d * full_t[0]),
             own[8] + (full_t[8] - own_t[8]), own[9] + (full_t[9] - own_t[9]), own[10],
             own[11] + (full_t[11] - own_t[11]), own[12] + (full_t[12] - own_t[12]),
             own[13] + (full_t[13] - own_t[13]), own[14] + (full_t[14] - own_t[14]),
             own[15], own[16], own[17], own[18], own[19], own[20]))


_moved = accel.njit(_moved_py, inline="always", _nrt=False)


@accel.njit(_nrt=False)
def _at(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt, dlnrho_dlnp, cp,
        nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x, debye_y, debye_z, scv_stencil_t,
        scv_stencil_p, opal_k3, opal_l2, saha_guess, opal, d):
    """YREC's kernel at a Z, with OPAL or without: one compiled function for the three calls."""
    data = d[:8] + (d[8] and opal,) + d[9:]
    return _default_point(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt,
                          dlnrho_dlnp, cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x,
                          debye_y, debye_z, scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, data)


class HeliumCoreEOS(EOS):
    """YREC's EOS, with OPAL 2006's table, which is for one Z, corrected where helium has burned into metals (the
    module's docstring). Without OPAL (`eos: opal2006`) it is YREC's EOS.

    Parameters
    ----------
    excess : float, optional
        The Z above the table's from which the correction applies; positive, and small, since q is continuous
        there but its slope in Z is not.

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("eqstat2.f:eqstat2",), "update_hints": (),
                                                   "plain": ("eqstat.f:eqstat",)}

    def __init__(self, excess: float = 1e-3):
        super().__init__()
        if not 0.0 < excess < 1.0:
            raise ValueError("HeliumCoreEOS: excess is a mass fraction, above 0 and below 1")
        self.excess = float(excess)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt, dlnrho_dlnp,
              cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x, debye_y, debye_z,
              scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, data):
        """YREC's kernel; above Z_t, three calls of it (`_moved`): without OPAL at Z_t, and from its density with OPAL
        there, whose hints are kept, and without at the point's own Z, last, for the ionization it leaves."""
        d, zt = data
        if in_atmosphere or z <= zt or not d[8]:
            return _at(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt,
                       dlnrho_dlnp, cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x, debye_y,
                       debye_z, scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, True, d)
        # The Debye-Hueckel term's C, N, and O: the point's own at Z, and as much less at Z_t as the metals are. In a
        # run the module holds the point's; a call on arrays gives them in its composition.
        zdh, sti = d[20].zdh, d[19].sti
        kept = zdh[1], zdh[2], zdh[3]
        c, n, o = kept
        if composition[5] + composition[9] > 0.0:
            c = composition[5] + composition[6]
            n = composition[7] + composition[8]
            o = composition[9] + composition[10] + composition[11]
        zdh[1], zdh[2], zdh[3] = c * zt / z, n * zt / z, o * zt / z
        own_t = _at(log_temperature, log_pressure, log_density, x, zt, composition, ionization, dlnrho_dlnt,
                    dlnrho_dlnp, cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x,
                    debye_y + (z - zt), debye_z - (z - zt), scv_stencil_t, scv_stencil_p, opal_k3, opal_l2,
                    saha_guess, False, d)
        full_t = _at(log_temperature, log_pressure, own_t[2], x, zt, composition, ionization, dlnrho_dlnt,
                     dlnrho_dlnp, cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x,
                     debye_y + (z - zt), debye_z - (z - zt), scv_stencil_t, scv_stencil_p, opal_k3, opal_l2,
                     saha_guess, True, d)
        opal = sti[12], sti[13], sti[14], sti[15]            # what esac06 says of its call, which the next one clears
        zdh[1], zdh[2], zdh[3] = c, n, o
        own = _at(log_temperature, log_pressure, own_t[2], x, z, composition, ionization, dlnrho_dlnt,
                  dlnrho_dlnp, cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x, debye_y,
                  debye_z, scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, False, d)
        sti[12], sti[13], sti[14], sti[15] = opal
        zdh[1], zdh[2], zdh[3] = kept
        return _moved(own, own_t, full_t) + (full_t[21], full_t[22], full_t[23],
                                             full_t[24] | own[24] | own_t[24], full_t[25], full_t[26],
                                             full_t[27])

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def update_hints(result, hints, data):
        _default_hints(result, hints, data[0])

    def kernel_args(self) -> tuple:
        return (super().kernel_args(), self.metals_from())

    def metals_from(self) -> float:
        """Z_t: the Z above which the correction applies."""
        return max(float(comp_mod.zenv), float(eos06misc_mod.zz[1])) + self.excess

    def plain(self, *args):
        """The translated eqstat (`EOS.plain`), called as `point` calls the kernel (args[4], args[7], and args[27]:
        log rho's start, Z, and LATMO)."""
        zt = self.metals_from()
        z = float(args[7])
        if args[27] or z <= zt or not nmlpar_mod.lopale06:
            return super().plain(*args)
        at_t = args[:7] + (zt,) + args[8:]
        debye, zdh = (debhu_mod.yydh, debhu_mod.zzdh), debhu_mod.zdh.copy()
        try:
            debhu_mod.yydh, debhu_mod.zzdh = debye[0] + (z - zt), debye[1] - (z - zt)
            debhu_mod.zdh[:] = zdh * zt / z
            nmlpar_mod.lopale06 = False
            own_t = super().plain(*at_t)
            nmlpar_mod.lopale06 = True
            full_t = super().plain(*at_t[:4], own_t[2], *at_t[5:])
            nmlpar_mod.lopale06 = False
            debhu_mod.yydh, debhu_mod.zzdh = debye
            debhu_mod.zdh[:] = zdh
            own = super().plain(*args[:4], own_t[2], *args[5:])          # last, for the ionization it leaves
        finally:
            nmlpar_mod.lopale06 = True
            debhu_mod.yydh, debhu_mod.zzdh = debye
            debhu_mod.zdh[:] = zdh
        return _moved_py(own, own_t, full_t) + (full_t[21],)
