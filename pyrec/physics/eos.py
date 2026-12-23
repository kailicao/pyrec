"""The EOS family's default: YREC's equation of state (eqstat, eqstat2: Saha below TSCUT, the relativistic degenerate
gas above, the blend between, SCV with LSCV, OPAL 2006 replacing or blended in its table), wrapping the translated
kernels unchanged (the bit-for-bit rule: docs/design.md, Bit for bit).

Names: the family's arguments and results map to YREC's (eqstat.f, eqstat2.f, eqsaha.f) one to one (NAMES below);
State.saha_guess is eqsaha's SAVE'd E, SAHEX1, SAHEX2.

Classes
-------
EOS : The default: the translated eqstat2 kernel (eqsaha, eqrelv, eqscve, oeqos06 with esac06, rhoofp06, quadeos06,
    t6rinteos06, gmass06; mu, eqbound06).

Constants
---------
NAMES : The family's names -> YREC's.

"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from pyrec.support import accel
from pyrec._translated.convection import comp_mod
from pyrec._translated.eos import debhu_mod
from pyrec._translated.eos import eos06misc_mod
from pyrec._translated.eos import eqstat as _eqstat
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.eos import scveos_mod
from pyrec._translated.eos.eqstat2 import _eqstat2_kv
from pyrec.family import needs_setup
from pyrec.physics import EOSBase

# The family's names -> YREC's (eqstat.f's arguments; scveos_mod, eos06misc_mod, debhu_mod; eqsaha.f's SAVE), for
# the glossary.
NAMES = {
    # point's arguments (log_density, dlnrho_dlnt, dlnrho_dlnp, cp, nabla_ad: in and out, as EQSTAT's DL, QDT, QDP,
    # QCP, DELA are; on entry the starting guess or the value an earlier call left, among the results the value)
    "log_temperature": "TL", "log_pressure": "PL", "log_density": "DL", "x": "X", "z": "Z",
    "composition": "HCOMP(:, J)",
    "ionization": "FXION", "dlnrho_dlnt": "QDT", "dlnrho_dlnp": "QDP", "want_derivatives": "LDERIV",
    "in_atmosphere": "LATMO", "saha_iterations": "KSAHA", "debye_x": "XXDH", "debye_y": "YYDH", "debye_z": "ZZDH",
    "scv_stencil_t": "IDTSCV", "scv_stencil_p": "IDP", "opal_k3": "K3", "opal_l2": "L2",
    "saha_guess": "E, SAHEX1, SAHEX2",
    # results (EOS_POINT_FIELDS; log_density, dlnrho_dlnt, dlnrho_dlnp above)
    "temperature": "T", "pressure": "P", "density": "D", "beta": "BETA",
    "beta_inverse": "BETAI", "radiation_term": "BETA14", "gas_constant_over_mu": "RMU", "ions_per_mass": "AMU",
    "electrons_per_mass": "EMU", "degeneracy": "ETA", "cp": "QCP",
    "nabla_ad": "DELA", "d2lnrho_dlnt2": "QDTT", "d2lnrho_dlnt_dlnp": "QDTP", "dnabla_ad_dlnt": "QAT",
    "dnabla_ad_dlnp": "QAP", "dcp_dlnt": "QCPT", "dcp_dlnp": "QCPP", "messages": "(pyrec: the kernel's flags)",
    "opal_status": "(pyrec: esac06's status)", "opal_density": "(pyrec: esac06's last density)",
    "opal_t6": "(pyrec: esac06's last T6)",
}


class EOS(EOSBase):
    """YREC's equation of state: the Saha equations below TSCUT and the relativistic degenerate gas above it, blended
    between, with the SCV tables (LSCV) and then OPAL 2006 (LOPALE06) in their place where they cover the point. A point
    outside every table keeps YREC's own result. `point` is eqstat2's kernel, with the Saha guess passed in.
    The site's page The families, section `eos`, has its regions, settings, options, and known bugs."""

    # Its tables and settings live in the translated modules, which the translated setup fills; kernel_args() is
    # eqstat.eos_args() (the constants and settings, then esac06's arrays and eqstat2's as named tuples). `point` serves
    # every call unless LNUMDERIV asks for numerical second derivatives (`serves`); the rest, and every call outside the
    # compiled chains, is the translated plain eqstat (`plain`). The search guesses (hints) are scveos_mod's IDTSCV, IDP
    # and eos06misc_mod's K3, L2.

    # The translated routines (file.f:routine) each method wraps, for the generated tree and the site.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("eqstat2.f:eqstat2",), "update_hints": (),
                                                   "plain": ("eqstat.f:eqstat",)}

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt, dlnrho_dlnp,
              cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x, debye_y, debye_z,
              scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, data):
        """eqstat2's kernel (pyrec._translated.eos.eqstat2._eqstat2_kv, unchanged but for the guess) at one point, as
        eqstat and coefft call it (T, BETA, ... passed as zero): its 28 values (EOS_POINT_FIELDS). YREC's EOS reads X
        and Z, with the envelope's metal mixture (data's XENV, ZENV, AMUENV, FXENV), not `composition`."""
        (cln, ca3, cgas, cmkh, clni, tscut, ldifz, lscv, lopale06, ldh, etadh0, etadh1, xenv, zenv, amuenv, cdh, _, _,
         _, es, gs) = data
        return _eqstat2_kv(log_temperature, 0.0, log_pressure, 0.0, log_density, 0.0, x, z, 0.0, 0.0, 0.0,
                           ionization, 0.0, 0.0, 0.0, 0.0, dlnrho_dlnt, dlnrho_dlnp, cp, nabla_ad, 0.0, 0.0,
                           0.0, 0.0, 0.0, 0.0, want_derivatives, in_atmosphere, saha_iterations, cln, ca3, cgas, cmkh,
                           clni, tscut, ldifz, lscv, lopale06, ldh, etadh0, etadh1, xenv, zenv, amuenv, cdh, debye_x,
                           debye_y, debye_z, scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, es, gs, saha_guess)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def update_hints(result, hints, data):
        """The search guesses after a call, as eqstat._eqstat_k and coefft carry them: the SCV stencil it returns,
        and OPAL's K3, L2 from esac06's st when esac06 set them."""
        hints[0] = result[22]
        hints[1] = result[23]
        st = data[19].sti
        if st[13] != 0:
            hints[2] = st[8]
            hints[3] = st[3]

    def kernel_args(self) -> tuple:
        needs_setup(type(self).__name__)
        return _eqstat.eos_args()

    def check_mixture(self) -> None:
        if comp_mod.amuenv == 0.0:
            raise RuntimeError(f"{type(self).__name__}: no surface mixture, which the Yale EOS reads; set "
                               "run.envelope_x and run.envelope_z in the configuration given to pyrec.setup (or "
                               "unmapped.rsclx and rsclz, for a card that rescales)")

    def hints_in(self) -> np.ndarray:
        return np.array([scveos_mod.idtscv, scveos_mod.idp, eos06misc_mod.k3, eos06misc_mod.l2], dtype=np.int64)

    def hints_out(self, hints: np.ndarray) -> None:
        scveos_mod.idtscv, scveos_mod.idp, eos06misc_mod.k3, eos06misc_mod.l2 = (int(h) for h in hints)

    def debye_composition(self) -> np.ndarray:
        return np.array([debhu_mod.xxdh, debhu_mod.yydh, debhu_mod.zzdh], dtype=np.float64)

    def serves(self, log_temperature: float, x: float, z: float) -> bool:
        return not nmlpar_mod.lnumderiv

    def plain(self, *args):
        """The translated eqstat (29 arguments, 22 returns), which reads eqsaha's guess from eqsaha.sv."""
        return _eqstat.eqstat(*args)
