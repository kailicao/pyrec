"""The convection family's default: YREC's mixing-length gradient (tpgrad.f), zones (convec.f, oversh.f), and mixing
(mix.f, sconvec.f, mixcz.f), wrapping pyrec's routines unchanged (the bit-for-bit rule: README,
The object-oriented version). OOP convection (Nov 18, 2026).

Names: the point's arguments map to YREC's (tpgrad.f) one to one (NAMES below); the stage methods read and write
State's fields, whose YREC names are in State's metadata.

Classes
-------
Convection : The default: pyrec's tpgrad kernel as `point`, tpgrad as `plain`; MIX's flags, convec, sconvec, MIX's
    zone means, and mixcz as stage methods.

Constants
---------
NAMES : The family's names -> YREC's.

"""

from __future__ import annotations

import functools
from typing import ClassVar

import numpy as np

from pyrec_oop import accel
from pyrec_oop.convection import dpmix_mod
from pyrec_oop.io import nmlpar_mod
from pyrec_oop.convection import tpgrad as _tpgrad
from pyrec_oop.convection.tpgrad import _tpgrad_nb
from pyrec_oop.physics import ConvectionBase
from pyrec_oop.state import State

# The family's names -> YREC's (tpgrad.f, and the stage routines' State fields), for the glossary.
NAMES = {
    "log_temperature": "TL", "temperature": "T", "log_pressure": "PL", "pressure": "P", "density": "D",
    "log_radius": "RL", "log_mass": "SL", "luminosity": "B", "kappa": "O", "dlnrho_dlnt": "QDT",
    "dlnrho_dlnp": "QDP", "dlnkappa_dlnt": "QOT", "dlnkappa_dlnrho": "QOD", "cp": "QCP", "nabla_ad": "DELA",
    "d2lnrho_dlnt2": "QDTT", "d2lnrho_dlnt_dlnp": "QDTP", "dnabla_ad_dlnt": "QAT", "dnabla_ad_dlnp": "QAP",
    "dnabla_dlnt": "QACT", "dnabla_dlnp": "QACP", "dnabla_dlnr": "QACR", "dcp_dlnt": "QCPT",
    "dcp_dlnp": "QCPP", "want_derivatives": "LDERIV", "distortion_fp": "FPL", "distortion_ft": "FTL",
    "mixing_length": "CMIXL", "overshoot_point": "IOVIM", "nabla": "DEL", "nabla_rad": "DELR",
    "convective_velocity": "VEL", "convective": "LCONV", "log_teff": "TEFFL",
    # (dnabla_dlnt, dnabla_dlnp, dnabla_dlnr: in and out, as TPGRAD's QACT, QACP, QACR are; returned as passed in
    # where the kernel sets none)
    # kernel_args (tpgrad.ConvectionData): constants_mod's CLN, CLSUNL, CGL, CDELRL, CMIXL2, CMIXL3, CC13; nmlpar_mod's
    # LADOV, TGCUT, SPOTF, SPOTX, LSDEPTH (the spots); dpmix_mod's IOV1, IOV2 (the overshoot region's shells); and
    # TEFFL, log Teff as the chain's caller passes it (pyrec_oop.families.convection_args), read only with spots.
}


@functools.cache
def _yrec_fields() -> dict[str, str]:
    """State's field names by YREC's name (worked out once a process: a stage method reads it at every step; read
    only)."""
    return {meta["yrec"]: name for name, meta in State.fields()}


class Convection(ConvectionBase):
    """YREC's convection (tpgrad.f): the Schwarzschild test, then in convective regions the mixing-length cubic for
    the actual gradient and the convective velocity (Cox and Giuli's form), adiabatic above TGCUT and in an adiabatic
    overshoot region (LADOV); the zones by convec.f (overshoot by oversh.f), the composition by mix.f (with
    semiconvection, sconvec.f), and the full mixing of the zones by mixcz.f.

    `point` is pyrec's tpgrad kernel (tpgrad._tpgrad_nb, unchanged) on the family's data (tpgrad.data_in(): the
    constants and settings); its status 1 (the negative square root's stop, the cubic's non-convergence) goes to
    `plain`, pyrec's tpgrad, as in pyrec. The kernel holds the spots' correction (SPOTF, SPOTX,
    LSDEPTH; Nov 20, 2026), so `serves()` is always True.

    """

    # The pyrec routines (file.f:routine) and stage kernels (module.kernel) each stage method wraps, for the
    # generated tree (Nov 18, 2026).
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"mixing_flags": ("mix.f:mix",), "zones": ("convec.f:convec",),
                                                   "semiconvection": ("sconvec.f:sconvec",),
                                                   "mix_zones_mean": ("mix.f:mix",),
                                                   "mix_zones": ("mixcz.f:mixcz",)}

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_temperature, temperature, log_pressure, pressure, density, log_radius, log_mass, luminosity, kappa,
              dlnrho_dlnt, dlnrho_dlnp, dlnkappa_dlnt, dlnkappa_dlnrho, cp, nabla_ad, d2lnrho_dlnt2,
              d2lnrho_dlnt_dlnp, dnabla_ad_dlnt, dnabla_ad_dlnp, dnabla_dlnt, dnabla_dlnp, dnabla_dlnr,
              dcp_dlnt, dcp_dlnp, want_derivatives, distortion_fp, distortion_ft, mixing_length, overshoot_point, data):
        """tpgrad's kernel (pyrec_oop.convection.tpgrad._tpgrad_nb, unchanged) on the family's data: (DEL, DELR, QACT,
        QACP, QACR, VEL, LCONV, status)."""
        d = data
        return _tpgrad_nb(log_temperature, temperature, log_pressure, pressure, density, log_radius, log_mass,
                          luminosity, kappa, dlnrho_dlnt, dlnrho_dlnp, dlnkappa_dlnt, dlnkappa_dlnrho, cp, nabla_ad,
                          d2lnrho_dlnt2, d2lnrho_dlnt_dlnp, dnabla_ad_dlnt, dnabla_ad_dlnp, dnabla_dlnt,
                          dnabla_dlnp, dnabla_dlnr, dcp_dlnt, dcp_dlnp, want_derivatives, distortion_fp,
                          distortion_ft, mixing_length, d.cln, d.clsunl, d.cgl, d.cdelrl, d.cmixl2, d.cmixl3,
                          d.cc13, d.ladov, overshoot_point, d.iov1, d.iov2, d.tgcut, d.teffl, d.spotf, d.spotx,
                          d.lsdepth)

    def kernel_args(self):
        return _tpgrad.data_in()

    def serves(self) -> bool:
        return True                    # the spots (SPOTF) are in the kernel (Nov 20, 2026)

    def plain(self, *args, overshoot_point: int | None = None):
        """pyrec's tpgrad (33 arguments, 7 results); with overshoot_point, DPMIX_MOD's IOVIM is set for the call and
        restored after (pyrec's callers set it themselves and leave it)."""
        if overshoot_point is None:
            return _tpgrad.tpgrad(*args)
        old = dpmix_mod.iovim
        dpmix_mod.iovim = overshoot_point
        try:
            return _tpgrad.tpgrad(*args)
        finally:
            dpmix_mod.iovim = old

    # --- Stage methods, on State (thin wrappers of pyrec's routines, YREC's arguments from State's fields;
    # driven by Model) ---

    def mixing_flags(self, state: State, level: int, out: np.ndarray | None = None) -> np.ndarray:
        """mix.f's convection flags used for mixing, LCC (Fortran lines 124-168): pyrec's mix.mix_flags. With deep
        mixing (DPENV < 1, level > 1), every shell convective from the center to the mass fraction DPENV; otherwise
        the true flags (state.convective). out: the flags' array; None: MIX's own LCC (pyrec's mix.lcc)."""
        from pyrec_oop.convection import mix as _mix
        flags = _mix.lcc if out is None else out
        _mix.mix_flags(state.shell_mass, state.log_total_mass, state.convective, state.n_shells, level, flags)
        return flags

    def zones(self, state: State, flags: np.ndarray | None = None, out=None):
        """convec (with oversh): the convective and mixed zones.

        With flags and out None, as main.f lines 1016-1036 call it: in place on State (mixed_zones,
        mixed_zones_old, radiative_zones, the zone counts, core_shell, envelope_base_shell); returns None.

        Otherwise as MIX calls it (mix.f lines 170-171 and 476-480): from the flags given (None: state.convective)
        into out's arrays (pyrec_oop.mixing.Zones; its two shells and counts are CONVEC's inputs), the State's zone
        fields untouched; returns the zones (mixing.Zones)."""
        from pyrec_oop.convection.convec import convec
        if flags is None and out is None:
            f = _yrec_fields()
            g = lambda y: getattr(state, f[y])                      # noqa: E731
            jcore, jenv, nrzone, nzone, nzone0 = convec(
                g("hcomp"), g("hd"), g("hp"), g("hr"), g("hs"), g("ht"), g("lc"), g("m"), g("mrzone"), g("mxzone"),
                g("mxzon0"), g("jcore"), g("jenv"), g("nrzone"), g("nzone"), g("nzone0"))
            for y, v in (("jcore", jcore), ("jenv", jenv), ("nrzone", nrzone), ("nzone", nzone),
                         ("nzone0", nzone0)):
                setattr(state, f[y], v)
            return None
        from pyrec_oop.mixing import Zones, level1_zones
        if out is None:
            out = level1_zones(state)
        jcore, jenv, nrzone, nzone, nzone0 = convec(
            state.composition, state.log_density, state.log_pressure, state.log_radius, state.log_mass,
            state.log_temperature, state.convective if flags is None else flags, state.n_shells, out.radiative,
            out.mixed, out.mixed_before, out.core_shell, out.envelope_base_shell, out.n_radiative, out.n_mixed,
            out.n_mixed_before)
        return Zones(out.radiative, nrzone, out.mixed, nzone, out.mixed_before, nzone0, jcore, jenv)

    def semiconvection(self, state: State, zones, timestep: float, level: int):
        """mix.f's semiconvection (Fortran lines 353-359): with LSEMIC at level > 1, pyrec's sconvec, which merges
        mixed zones in place (zones.mixed); returns the zones with their new count (the same zones otherwise).
        sconvec changes no composition."""
        if not (nmlpar_mod.lsemic and level > 1):
            return zones
        from pyrec_oop.convection.sconvec import sconvec
        nzone = sconvec(timestep, state.composition, state.log_density, state.luminosity, state.log_pressure,
                        state.log_radius, state.log_mass, state.log_temperature, state.n_shells, zones.mixed,
                        zones.n_mixed, state.log_teff, state.mixing_length)
        return zones._replace(n_mixed=nzone)

    def mix_zones_mean(self, state: State, zones, level: int) -> None:
        """mix.f's DO 100 (Fortran lines 360-398): with LSEMIC or at level 1, each mixed zone set to its
        mass-weighted mean (pyrec's mix.mix_zones_mean, its kernel when compiled), the network's species (NSPEC:
        15 with LEXCOM, else 11)."""
        if not (nmlpar_mod.lsemic or level == 1):
            return
        from pyrec_oop.convection import mix as _mix
        nspec = 15 if nmlpar_mod.lexcom else 11
        (_mix._mix_zones_mean_nb if accel.USE_NUMBA else _mix.mix_zones_mean)(
            state.composition, state.mass_between_centers, zones.mixed, zones.n_mixed, nspec, _mix.xsum)

    def deep_mixing(self, level: int) -> bool:
        """Whether MIX finds the zones again with the true flags after mixing (mix.f lines 476-480): deep mixing,
        DPENV < 1, at level > 1."""
        return bool(nmlpar_mod.dpenv < 1.0 and level > 1)

    def mix_zones(self, state: State) -> None:
        """mixcz: the convection zones mixed fully (after the structure converged, main.f lines 975-977), in place
        on State's composition."""
        from pyrec_oop.convection.mixcz import mixcz
        f = _yrec_fields()
        mixcz(state.composition, getattr(state, f["hs2"]), getattr(state, f["lc"]), getattr(state, f["m"]))
