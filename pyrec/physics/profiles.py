"""Profiles: the physics families evaluated on a State's shells, corresponding to YREC's PHYSIC (physic.f). Called where
STARIN, HPOINT, and GETW called physic (through pyrec/support/hook.py's `profiles`). Bit for bit with the translated
physic: the same calls in the same order, with the EOS, opacity, and convection reached through the installed families'
`plain` code, then the mean molecular weight (`composition`) and the shear-stability limit with the diffusivity and
viscosity (`shear`).

Functions
---------
profiles : The EOS, opacity, and convection at every shell of a State, then mu, the diffusivity and viscosity, and
    the shear limit.
pyrec_out : the translated code's arrays that physic filled (scrtch_mod's SDEL, SO, SVEL; temp_mod's CP, SQDT), as
    `out`.

Variables
---------
_saved : physic's SAVE'd locals, kept from call to call as physic kept them: KSAHA (the EOS's Saha count, passed in
    and returned) and FXION (the ionization fractions the EOS writes and the opacity reads). A work value: physic never
    initializes or reads KSAHA itself (a question on the map site's physic.f page).

"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from pyrec.physics import composition as _composition
from pyrec.physics import shear as _shear

# The module's names -> YREC's (physic.f), for the glossary.
NAMES = {"log_mass": "HS", "log_temperature": "HT", "log_pressure": "HP", "log_radius": "HR", "luminosity": "HL",
         "composition": "HCOMP", "log_density": "HD", "distortion_fp": "FP", "distortion_ft": "FT",
         "mean_gravity": "HG", "convective": "LC", "n_shells": "M", "log_teff": "TEFFL", "mixing_length": "CMIXL",
         "nabla_rad": "SDEL(1, :)", "nabla": "SDEL(2, :)", "nabla_ad": "SDEL(3, :)", "kappa": "SO", "cp": "CP",
         "dlnrho_dlnt": "SQDT", "convective_velocity": "SVEL", "mean_molecular_weight": "HAMU",
         "shear_limit": "QWRMAX"}

_saved = SimpleNamespace(saha_iterations=0, ionization=np.zeros(4))


def pyrec_out() -> SimpleNamespace:
    """The translated code's arrays that physic filled, as `profiles`' `out`: `gradients` (SDEL, rows 1-3: nabla_rad,
    nabla, nabla_ad), `kappa` (SO), `convective_velocity` (SVEL), `cp` (CP), `dlnrho_dlnt` (SQDT). The diffusivity and
    viscosity (VISCOS) read SO and CP from these."""
    from pyrec._translated.solver import scrtch_mod
    from pyrec._translated.rotation import temp_mod
    return SimpleNamespace(gradients=scrtch_mod.sdel, kappa=scrtch_mod.so, convective_velocity=scrtch_mod.svel,
                           cp=temp_mod.cp, dlnrho_dlnt=temp_mod.sqdt)


def profiles(state, physics, out: SimpleNamespace | None = None) -> None:
    """The physics at every shell of `state` (physic.f lines 81-188), in place.

    For each shell 1..n_shells, in order: the Debye-Hueckel composition (with LDH), the EOS (`physics.eos.plain`,
    without derivatives, outside the atmosphere), the opacity (`physics.opacity.plain`), and the gradients
    (`physics.convection.plain`, the shell as the overshoot point); then the mean molecular weight, the thermal
    diffusivity and viscosity, and the largest dOmega/dln r stable against shear.

    Parameters
    ----------
    state : State, or a State-like namespace
        Read: log_mass, log_temperature, log_pressure, log_radius, luminosity, composition, log_density,
        distortion_fp, distortion_ft, mean_gravity, n_shells, log_teff, mixing_length. Written: convective (the
        convection flags), mean_molecular_weight, thermal_diffusivity, viscosity, shear_limit.
    physics : Physics, or a namespace with eos, opacity, convection
        The installed families.
    out : SimpleNamespace, optional
        Where the shells' gradients, opacity, convective velocity, c_P, and dlnrho/dlnT go (`pyrec_out()`'s
        arrays by default, which the translated VISCOS and its other readers use).

    """
    from pyrec._translated.convection import comp2_mod, comp_mod, dpmix_mod
    o = pyrec_out() if out is None else out
    s = state
    m = s.n_shells
    hcomp = s.composition
    sdel = o.gradients
    fxion = _saved.ionization

    # Step 1: the EOS, the opacity, and the gradients at every shell (physic.f lines 81-142): with Numba and the
    # installed families, through pyrec._translated.solver.physic's chain, which leaves to _shell, from
    # the stage where it stopped, the shells its kernels do not cover; else shell by shell in _shell.
    if _chain_ok(physics):
        from pyrec._translated.solver import physic as _physic
        im = 1
        while im <= m:
            stage, im, _saved.saha_iterations = _physic.chain(
                im, m, _saved.saha_iterations, s.log_mass, s.log_temperature, s.log_pressure, s.log_radius,
                s.luminosity, hcomp, s.log_density, s.distortion_fp, s.distortion_ft, s.log_teff, s.mixing_length,
                s.convective, sdel, o.kappa, o.cp, o.dlnrho_dlnt, o.convective_velocity, fxion)
            if stage == 0:
                break
            _shell(s, o, physics, im, stage, _physic._buf)
            im += 1
    else:
        for im in range(1, m + 1):
            _shell(s, o, physics, im)
    # physic leaves DPMIX_MOD's IOVIM at the last shell, and coefft's kernel starts from it: kept for the bits.
    dpmix_mod.iovim = m

    # Step 2: the mean molecular weight (physic.f lines 120-132; independent of step 1's results).
    _composition.mean_molecular_weight(hcomp, m, comp_mod.xenv, comp2_mod.yenv, comp_mod.zenv, comp2_mod.y3env,
                                       comp_mod.amuenv, out=s.mean_molecular_weight)

    # Step 3: the diffusivity and viscosity (VISCOS, lines 144-146), then the shear limit (lines 147-188).
    _shear.diffusivity_viscosity(hcomp, s.log_density, s.log_temperature, m, s.thermal_diffusivity, s.viscosity)
    _shear.stability_limit(s.log_mass, s.log_pressure, s.log_density, s.mean_gravity, s.convective, sdel[2],
                           sdel[3], m, out=s.shear_limit)


def _shell(s, o: SimpleNamespace, physics, im: int, stage: int = 1, buf: np.ndarray | None = None) -> None:
    """Step 1 of profiles at shell im (physic.f lines 81-142), the plain code: the Debye-Hueckel composition, the EOS,
    the opacity, and the gradients; from `stage` on when solver.physic's chain did the first part (2: the EOS, with a
    message or a status to handle here; 3: the EOS, and the opacity's kernel stopped; 4: the EOS and the opacity, and
    TPGRAD's kernel sent the shell to the plain code), the chain's results in buf."""
    from pyrec.support import accel
    from pyrec._translated.eos import debhu_mod
    from pyrec._translated.io import nmlpar_mod
    from pyrec._translated.eos import eqstat as eqstat_mod
    hcomp = s.composition
    sdel = o.gradients
    fxion = _saved.ionization
    eos, opacity, convection = physics.eos, physics.opacity, physics.convection
    sl = s.log_mass[im]
    tl = s.log_temperature[im]
    pl = s.log_pressure[im]
    rl = s.log_radius[im]
    b = s.luminosity[im]
    x = hcomp[1, im]
    z = hcomp[3, im]
    dl = s.log_density[im]
    fpl = s.distortion_fp[im]
    ftl = s.distortion_ft[im]
    if stage <= 1 and nmlpar_mod.ldh:                         # the Debye-Hueckel correction (lines 98-107)
        debhu_mod.xxdh = hcomp[1, im]
        debhu_mod.yydh = hcomp[2, im] + hcomp[4, im]
        debhu_mod.zzdh = hcomp[3, im]
        debhu_mod.zdh[1] = hcomp[5, im] + hcomp[6, im]
        debhu_mod.zdh[2] = hcomp[7, im] + hcomp[8, im]
        debhu_mod.zdh[3] = hcomp[9, im] + hcomp[10, im] + hcomp[11, im]
    if stage <= 1:
        (t, p, dl, d, _, _, _, _, _, _, _, qdt, qdp,
         qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, _saved.saha_iterations) = eos.plain(
            tl, 0.0, pl, 0.0, dl, 0.0, x, z, 0.0, 0.0, 0.0, fxion, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            False, False, _saved.saha_iterations)
    else:
        # The chain's EOS call (stage 2: its messages, scveos_mod's stencil, and esac06's finish first); without
        # derivatives, eqstat returns QDTT ... QCPP as passed in, zero.
        if stage == 2:
            eqstat_mod.eos_tail(buf, tl, pl, x, z, fxion)
        (t, p, dl, d, _, _, _, _, _, _, _, qdt, qdp, qcp, dela) = buf[:15].tolist()
        qdtt = qdtp = qat = qap = qcpt = qcpp = 0.0
        _saved.saha_iterations = int(buf[21])
    if stage <= 2:
        kappa, _, qod, qot = opacity.plain(dl, tl, x, z, np.ascontiguousarray(hcomp[:, im]), fxion)
    elif stage == 3:
        # The opacity's kernel stopped (condopacp): the plain code, as getopac itself does (as coefft's _point).
        accel.USE_NUMBA = False
        try:
            kappa, _, qod, qot = opacity.plain(dl, tl, x, z, np.ascontiguousarray(hcomp[:, im]), fxion)
        finally:
            accel.USE_NUMBA = accel.HAVE_NUMBA
    else:
        kappa, _, qod, qot = buf[28:32].tolist()
    (dele, delr, _, _, _, vel, lconv) = convection.plain(
        tl, t, pl, p, d, rl, sl, b, kappa, qdt, qdp, qot, qod, qcp, 0.0,
        0.0, dela, qdtt, qdtp, qat, qap, 0.0, 0.0, 0.0, qcpt, qcpp,
        0.0, False, False, fpl, ftl, s.log_teff, s.mixing_length, overshoot_point=im)
    s.convective[im] = lconv
    sdel[1, im] = delr
    sdel[2, im] = dele
    sdel[3, im] = dela
    o.kappa[im] = kappa
    o.cp[im] = qcp
    o.dlnrho_dlnt[im] = qdt
    o.convective_velocity[im] = vel


def _chain_ok(physics) -> bool:
    """Whether step 1 runs through solver.physic's chain: Numba, the families passed being the installed ones (whose
    kernels the chain calls), and their `serves` (pyrec.support.hook.chains_serve, as coefft's kernel_ok)."""
    from pyrec.support import accel, hook as families
    return bool(accel.USE_NUMBA and physics.eos is families.eos() and physics.opacity is families.opacity()
                and physics.convection is families.convection() and families.chains_serve())
