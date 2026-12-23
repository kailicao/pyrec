"""Diffusive mixing (pyrec.mixing.diffuse) and the exponential overshoot of MIST's form (pyrec.physics.overshoot), not
in YREC: the diffusion step on a State made by hand (each species' mass kept, the species' sum kept at every shell,
only the interfaces with D > 0 mixing, a strong D giving the mass-weighted mean), the overshoot's coefficients on a
made-up convective core (zero inside, D_0 at the boundary, decaying by exp(-2 dr / (f H_P)), cut at D_min), and a
helium-burning example run with the overshoot in place of YREC's step overshoot."""

import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyrec.mixing import diffuse
from pyrec.state import State

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAHB = YREC / 'examples' / 'run_from_zahb_to_tahb' / 'ZAHB_m1p0feh+0p0_TAHB'
M = 30


def _star():
    """A made-up star of M shells: mass and radius rising outward, density falling; X = 0.3 below shell 15, 0.7
    above (Y the rest, Z = 0.02); C12 = 1e-3 everywhere."""
    s = State(jmax=40)
    s.n_shells = M
    j = np.arange(1, M + 1)
    s.log_mass[j] = np.log10(2.0e33 * j / M)
    s.log_radius[j] = np.log10(7.0e10 * (j / M) ** 0.6)
    s.log_density[j] = 2.0 - 3.0 * j / M
    s.log_pressure[j] = 17.0 - 5.0 * j / M
    x = np.where(j <= 15, 0.3, 0.7)
    s.composition[1, j] = x
    s.composition[3, j] = 0.02
    s.composition[2, j] = 1.0 - x - 0.02
    s.composition[5, j] = 1.0e-3
    return s


def _masses(s):
    j = np.arange(1, M + 1)
    m = 10.0 ** s.log_mass[j]
    edges = np.concatenate(([0.0], 0.5 * (m[:-1] + m[1:]), [m[-1]]))
    return np.diff(edges)


def test_diffuse_keeps_each_species_mass_and_mixes_to_the_mean():
    s = _star()
    dm = _masses(s)
    before = s.composition[1:16, 1:M + 1] @ dm
    d = np.zeros(41)
    d[1:M] = 1.0e20
    diffuse(s, d, 1.0e16, 15)
    after = s.composition[1:16, 1:M + 1] @ dm
    assert np.allclose(after, before, rtol=1e-12, atol=1e-30)
    assert np.allclose(s.composition[1:16, 1:M + 1].sum(axis=0), 1.0 + 1.0e-3, rtol=0, atol=1e-13)
    x = s.composition[1, 1:M + 1]
    assert np.ptp(x) < 1e-6 and x[0] == pytest.approx(before[0] / dm.sum(), rel=1e-6)


def test_diffuse_mixes_only_where_d_is_positive():
    s = _star()
    keep = s.composition.copy()
    d = np.zeros(41)
    d[15] = 1.0e14                                       # between shells 15 and 16 only
    diffuse(s, d, 1.0e13, 15)
    changed = np.flatnonzero((s.composition[1] != keep[1])[1:M + 1]) + 1
    assert list(changed) == [15, 16]
    assert s.composition[1, 15] > 0.3 and s.composition[1, 16] < 0.7
    assert np.allclose(s.composition[5], keep[5], rtol=1e-14, atol=0.0)   # a species with no gradient stays


def test_overshoot_coefficients_on_a_convective_core(monkeypatch):
    from pyrec._translated.io import constants_mod
    from pyrec.physics.overshoot import ExponentialOvershoot, overshoot_coefficients
    monkeypatch.setattr(constants_mod, 'cgl', math.log10(6.674e-8))
    s = _star()
    s.mixing_length = 1.9
    j = np.arange(1, M + 1)
    s.convective[j] = j <= 15
    grads = np.zeros((4, 41))
    grads[1, j] = np.where(j <= 15, 0.5, 0.3)            # nabla_rad
    grads[3, j] = 0.4                                     # nabla_ad: the boundary halfway between shells 15 and 16
    vel = np.zeros(41)
    vel[j] = np.where(j <= 15, 1.0e5, 0.0)
    out = SimpleNamespace(gradients=grads, convective_velocity=vel)
    f, f0 = 0.3, 0.05                                      # large, so that several interfaces of the coarse grid mix
    d = overshoot_coefficients(s, f, f0, 1.0e-2, 'all', out=out)
    assert not d[1:15].any()                              # nothing inside the core
    r = 10.0 ** s.log_radius[j]
    p, rho = 10.0 ** s.log_pressure[j], 10.0 ** s.log_density[j]
    hp = p / (rho * 6.674e-8 * 10.0 ** s.log_mass[j] / r ** 2)
    rb, hpb = 0.5 * (r[14] + r[15]), 0.5 * (hp[14] + hp[15])
    r0 = rb - f0 * hpb
    d0 = 1.9 * hpb * 1.0e5 / 3.0                          # the zone's velocity: r0 lies past its last shell
    assert r0 > r[14]
    rmid = 0.5 * (r[:-1] + r[1:])
    k = np.arange(15, M)                                  # the interfaces from the boundary outward
    want = d0 * np.exp(-2.0 * (rmid[k - 1] - r0) / (f * hpb))
    want[want < 1.0e-2] = 0.0
    first_zero = np.flatnonzero(want == 0.0)
    if first_zero.size:
        want[first_zero[0]:] = 0.0
    assert np.allclose(d[15:M], want, rtol=1e-12, atol=0.0)
    assert d[15] > 0.0 and np.all(np.diff(d[15:M]) <= 0.0)
    assert not overshoot_coefficients(s, f, f0, 1.0e-2, 'envelope', out=out).any()   # a core, not an envelope
    with pytest.raises(ValueError):
        ExponentialOvershoot(f=0.0, f0=0.01)


def test_overshoot_picks_the_zone_at_each_boundary(monkeypatch):
    # A convective core (shells 1 to 8), a convective shell (16 to 20), and a convective envelope (26 to 30):
    # 'core' overshoots only from the core's top, 'envelope' only below the envelope's base.
    from pyrec._translated.io import constants_mod
    from pyrec.physics.overshoot import overshoot_coefficients
    monkeypatch.setattr(constants_mod, 'cgl', math.log10(6.674e-8))
    s = _star()
    s.mixing_length = 1.9
    j = np.arange(1, M + 1)
    conv = (j <= 8) | ((j >= 16) & (j <= 20)) | (j >= 26)
    s.convective[j] = conv
    grads = np.zeros((4, 41))
    grads[1, j] = np.where(conv, 0.5, 0.3)
    grads[3, j] = 0.4
    vel = np.zeros(41)
    vel[j] = np.where(conv, 1.0e5, 0.0)
    out = SimpleNamespace(gradients=grads, convective_velocity=vel)
    core = overshoot_coefficients(s, 0.02, 0.005, 1.0e-2, 'core', out=out)
    env = overshoot_coefficients(s, 0.02, 0.005, 1.0e-2, 'envelope', out=out)
    every = overshoot_coefficients(s, 0.02, 0.005, 1.0e-2, 'all', out=out)
    assert core[8] > 0.0 and not core[13:].any()          # the core's top alone, not the shell's edges (15, 20)
    assert env[25] > 0.0 and not env[:23].any()           # the envelope's base alone
    assert every[15] > 0.0 and every[20] > 0.0            # 'all' takes the shell's two edges too

    # The core's and the envelope's overshoot, each with its own f and f0, in one family: each boundary's own values.
    from pyrec.physics import overshoot as module
    monkeypatch.setattr('pyrec.physics.profiles.pyrec_out', lambda: out)
    both = np.zeros(41)
    module.ExponentialOvershoot(core=(0.02, 0.005), envelope=(0.04, 0.01)).mixing_coefficients(s, 1.0e13, both)
    wider = overshoot_coefficients(s, 0.04, 0.01, 1.0e-2, 'envelope', out=out)
    assert np.array_equal(both, np.maximum(core, wider)) and wider[25] != env[25]
    alone = np.zeros(41)
    module.ExponentialOvershoot(envelope=(0.02, 0.005)).mixing_coefficients(s, 1.0e13, alone)
    assert np.array_equal(alone, env)
    for bad in ({}, {'f': 0.02}, {'f': 0.02, 'f0': 0.005, 'core': (0.02, 0.005)}, {'core': (0.0, 0.005)},
                {'which': 'core', 'core': (0.02, 0.005)}, {'f': 0.02, 'f0': 0.005, 'which': 'shell'}):
        with pytest.raises(ValueError):
            module.ExponentialOvershoot(**bad)


def _core_star(share):
    """The star with a convective core of 15 shells, its boundary at `share` of the way from shell 15 to 16, and what
    the overshoot reads (profiles.pyrec_out)."""
    s = _star()
    s.mixing_length = 1.9
    j = np.arange(1, M + 1)
    s.convective[j] = j <= 15
    grads = np.zeros((4, 41))
    grads[1, j] = np.where(j <= 15, 0.4 + 0.1 * share, 0.4 - 0.1 * (1.0 - share))
    grads[3, j] = 0.4
    vel = np.zeros(41)
    vel[j] = np.where(j <= 15, 1.0e5, 0.0)
    return s, SimpleNamespace(gradients=grads, convective_velocity=vel)


def test_the_overshoot_reaches_the_zone_wherever_the_boundary_lies(monkeypatch):
    # The interface between the zone's last shell and the next always has a coefficient, or the region beyond would
    # exchange nothing with the zone; as the boundary moves from shell to shell, it changes only by the decay over
    # the distance from the boundary to the interface, at most half of this coarse star's spacing (a factor of 7).
    from pyrec._translated.io import constants_mod
    from pyrec.physics.overshoot import overshoot_coefficients
    monkeypatch.setattr(constants_mod, 'cgl', math.log10(6.674e-8))
    d = []
    for share in (0.05, 0.25, 0.5, 0.75, 0.95):
        s, out = _core_star(share)
        d.append(overshoot_coefficients(s, 0.3, 0.05, 1.0e-2, 'core', out=out)[15])
        assert not overshoot_coefficients(s, 0.3, 0.05, 1.0e-2, 'core', out=out)[1:15].any()
    assert min(d) > 0.1 * max(d)
    d = []                                         # f0 = 0: the zone's velocity, not one falling to the shell's 0
    for share in (0.05, 0.5, 0.95, 0.999):
        s, out = _core_star(share)
        d.append(overshoot_coefficients(s, 0.3, 0.0, 1.0e-2, 'core', out=out)[15])
    assert min(d) > 0.1 * max(d)


def test_the_composition_operator_holds_the_zones_mixed(monkeypatch):
    # advance_composition gives the diffusion the coefficients with the zones' interfaces held mixed.
    import pyrec.mixing as mixing
    s, seen = _star(), []
    zones = SimpleNamespace(mixed=np.array([[0, 0, 0], [0, 1, 15]]), n_mixed=1, envelope_base_shell=M)

    def coefficients(state, timestep, d):
        d[15] = 1.0e9
    nothing = SimpleNamespace(burn=lambda *a, **k: None, renormalize=lambda *a: None,
                              burn_deuterium=lambda *a, **k: None)
    convection = SimpleNamespace(mixing_flags=lambda *a, **k: None, zones=lambda *a, **k: zones,
                                 semiconvection=lambda *a: zones, mix_zones_mean=lambda *a: None,
                                 mixing_coefficients=coefficients, deep_mixing=lambda level: False,
                                 mixing_coefficients_before_burning=lambda *a: None)
    monkeypatch.setattr(mixing, 'write_mixed_zones', lambda z: None)
    monkeypatch.setattr(mixing, 'diffuse', lambda state, d, *a: seen.append(d.copy()))
    mixing.advance_composition(s, SimpleNamespace(convection=convection, network=nothing,
                                                  diffusion=lambda *a, **k: None), 1.0e14, 1)
    assert len(seen) == 1 and (seen[0][1:15] == mixing.ZONE_D).all() and seen[0][15] == 1.0e9


def test_a_zone_stays_mixed_during_the_diffusion():
    # Fuel drawn into a core of 15 shells through its edge, over one time split into 1, 10, or 100 steps: with the
    # zone held mixed, what it gains does not depend on the steps by more than backward Euler's own error, and the
    # zone is uniform.
    from pyrec.mixing import hold_zones_mixed
    dm = _masses(_star())
    gained = {}
    for held in (True, False):
        for steps in (1, 10, 100):
            s = _star()
            for _ in range(steps):
                d = np.zeros(41)
                d[15:18] = 1.0e9, 1.0e8, 1.0e7
                if held:
                    hold_zones_mixed(d, SimpleNamespace(mixed=np.array([[0, 0, 0], [0, 1, 15]]), n_mixed=1))
                diffuse(s, d, 1.0e14 / steps, 15)
                x = s.composition[1, 1:16]
                if held:
                    assert np.ptp(x) < 1e-6
                s.composition[1, 1:16] = x @ dm[:15] / dm[:15].sum()          # MIX's instant mixing, each step
            gained[held, steps] = s.composition[1, 1] - 0.3
    assert gained[True, 1] == pytest.approx(gained[True, 100], rel=0.1)
    assert gained[False, 1] < 0.6 * gained[True, 1]                            # without it, the zone's last shell alone


def test_yrecs_convection_adds_no_coefficients():
    from pyrec.physics.convection import Convection
    s = _star()
    d = np.zeros(41)
    Convection().mixing_coefficients(s, 1.0e13, d)
    assert not d.any()


@pytest.mark.skipif(not ZAHB.with_suffix('.nml1').exists(), reason="YREC's examples not found (set YREC)")
def test_a_run_with_exponential_overshoot(tmp_path):
    """The helium-burning example from its ZAHB start, YREC's step overshoot off, with and without the exponential
    overshoot (f = 0.016, f0 = 0.008): the runs finish, and the overshoot changes the composition beyond the core."""
    import pyrec
    from pyrec import config as cfg
    from pyrec.physics.overshoot import ExponentialOvershoot

    def settings():
        c = cfg.from_namelists(ZAHB.with_suffix('.nml1'), ZAHB.with_suffix('.nml2'), changed_only=True)
        c['run']['models_per_kind_card'] = [10, 10, 4]
        c['convection']['core_overshoot'] = False
        c['unmapped']['lovste'] = False
        c['unmapped']['lstore'] = False
        return c

    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    plain = pyrec.run(settings(), tmp_path / 'plain', **opts)
    over = pyrec.run(settings(), tmp_path / 'over', families={'convection': ExponentialOvershoot(0.016, 0.008)},
                     **opts)
    a, b = plain.state, over.state
    assert a.n_shells > 0 and b.n_shells > 0
    assert np.isfinite(b.composition[1:16, 1:b.n_shells + 1]).all()
    assert not np.array_equal(a.composition[2, 1:a.n_shells + 1], b.composition[2, 1:b.n_shells + 1])


def test_yrecs_own_overshoot_at_the_same_boundary_warns(monkeypatch):
    import warnings

    import pytest

    from pyrec._translated.io import nmlpar_mod
    from pyrec.physics.overshoot import ExponentialOvershoot
    monkeypatch.setattr(nmlpar_mod, 'lovstc', True)
    monkeypatch.setattr(nmlpar_mod, 'lovste', False)
    with pytest.warns(UserWarning, match='core_overshoot: false'):
        ExponentialOvershoot(0.016, 0.008)._warn_of_yrecs_own()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        ExponentialOvershoot(envelope=(0.0174, 0.0087))._warn_of_yrecs_own()
