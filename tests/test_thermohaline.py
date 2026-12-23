"""Thermohaline mixing (pyrec.physics.thermohaline): the coefficient against the formula by hand, where it acts and
where it does not, and what it does to an inversion of the mean molecular weight."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import pyrec.physics.thermohaline as module
from pyrec._translated.io import constants_mod
from pyrec.mixing import couplings, diffuse
from pyrec.physics.thermohaline import Thermohaline, end_of_step, mean_molecular_weight, thermohaline_coefficients
from pyrec.state import State

M = 30


@pytest.fixture
def star(monkeypatch):
    """A radiative star of 30 shells, convective from shell 25; 3He falls by 1e-3 from shell 12 inward to 10, burned to
    4He and two protons: mu increases outward there."""
    monkeypatch.setattr(constants_mod, 'csigl', math.log10(5.67051e-5))
    s = State(jmax=40)
    s.n_shells = M
    j = np.arange(1, M + 1)
    s.log_mass[j] = np.log10(2.0e33 * j / M)
    s.log_radius[j] = np.log10(7.0e10 * (j / M) ** 0.6)
    s.log_density[j] = 2.0 - 3.0 * j / M
    s.log_pressure[j] = 17.0 - 5.0 * j / M
    s.log_temperature[j] = 7.3 - 1.5 * j / M
    burned = 1.0e-3 * np.clip((12.0 - j) / 2.0, 0.0, 1.0)
    s.composition[4, j] = 1.5e-3 - burned
    s.composition[1, j] = 0.7 + burned / 3.0                         # 2 3He (6 units of mass) to 4He and two protons
    s.composition[3, j] = 0.02
    s.composition[5, j] = 0.003
    s.composition[2, j] = 1.0 - s.composition[1, j] - s.composition[3, j] - s.composition[4, j]
    s.convective[j] = j >= 25
    out = SimpleNamespace(gradients=np.zeros((4, 41)), kappa=np.full(41, 0.5), cp=np.full(41, 3.5e8),
                          dlnrho_dlnt=np.full(41, -1.0))
    out.gradients[2, j] = np.where(j >= 25, 0.4, 0.25)
    out.gradients[3, j] = 0.4
    return s, out


def test_the_mean_molecular_weight():
    x = np.zeros((16, 2))
    x[1], x[2] = 0.7, 0.3
    assert mean_molecular_weight(x) == pytest.approx(1.0 / (2.0 * 0.7 + 0.75 * 0.3))
    x[1], x[2], x[3], x[5] = 0.0, 0.0, 1.0, [1.0, 0.0]                 # pure 12C; metals without rows
    assert mean_molecular_weight(x) == pytest.approx([12.0 / 7.0, 2.0])


def test_the_coefficient_by_hand_and_where_it_acts(star):
    s, out = star
    d = thermohaline_coefficients(s, 1000.0, out=out)
    assert list(np.flatnonzero(d)) == [10, 11]                       # the two interfaces across which mu rises outward
    mu = [1.0 / (2.0 * s.composition[1, k] + 0.75 * s.composition[2, k] + s.composition[4, k] + 0.5 * 0.017
                 + 7.0 / 12.0 * 0.003) for k in (10, 11)]
    nabla_mu = math.log(mu[1] / mu[0]) / (math.log(10.0) * (s.log_pressure[11] - s.log_pressure[10]))
    kt = np.mean([16.0 * 5.67051e-5 * 10.0 ** (3.0 * s.log_temperature[k]) / (3.0 * 0.5 * 10.0 ** (
        2.0 * s.log_density[k]) * 3.5e8) for k in (10, 11)])
    assert nabla_mu < 0.0 and d[10] == pytest.approx(1000.0 * kt * nabla_mu / (0.25 - 0.4), rel=1e-9)
    s.composition[:, 1:M + 1] = s.composition[:, M:0:-1]               # mu falls outward: stable
    assert not thermohaline_coefficients(s, 1000.0, out=out)[1:12].any()
    s.composition[:, 1:M + 1] = s.composition[:, M:0:-1]
    s.convective[1:M + 1] = True
    assert not thermohaline_coefficients(s, 1000.0, out=out).any()


def test_it_flattens_the_inversion_and_keeps_each_species(star, monkeypatch):
    s, out = star
    monkeypatch.setattr(module, 'last_structure', lambda: out)
    before = s.composition.copy()
    j = np.arange(1, M + 1)
    mass = 10.0 ** s.log_mass[j]
    dm = np.diff(np.concatenate(([0.0], 0.5 * (mass[:-1] + mass[1:]), [mass[-1]])))
    d = np.zeros(41)
    Thermohaline(1000.0).mixing_coefficients_before_burning(s, 1.0, d)
    diffuse(s, d, 3.15e7 * 1.0e10, 15)
    mu = mean_molecular_weight(s.composition[:, 10:13])
    assert np.ptp(mu) < 0.2 * np.ptp(mean_molecular_weight(before[:, 10:13]))
    assert s.composition[1:16, j] @ dm == pytest.approx(before[1:16, j] @ dm, rel=1e-12)
    assert s.composition[4, 13] < before[4, 13]                       # the mixed layer has grown outward


def test_it_goes_with_an_overshoot(star, monkeypatch):
    s, out = star
    monkeypatch.setattr(module, 'last_structure', lambda: out)

    class Other:
        def mixing_coefficients(self, state, timestep, d):
            d[10] += 5.0
    family, before, after = Thermohaline(2.0, overshoot=Other()), np.zeros(41), np.zeros(41)
    family.mixing_coefficients_before_burning(s, 1.0, before)
    family.mixing_coefficients(s, 1.0, after)                          # the overshoot's stay after the burning
    assert before[10] > 0.0 and list(np.flatnonzero(after)) == [10] and after[10] == 5.0
    with pytest.raises(ValueError):
        Thermohaline(0.0)


def test_the_layer_reaches_the_convection_zone(star):
    # The inversion moved to the zone's base, between shells 24 (radiative) and 25 (convective): the interface takes the
    # radiative shell's values, whatever the convective shell's arrays hold, and nothing is infinite where c_P is 0.
    s, out = star
    s.composition[:, 23:M + 1] = s.composition[:, 9:17]
    out.cp[25:] = 0.0
    out.gradients[3, 25] = out.gradients[2, 25]
    d = thermohaline_coefficients(s, 100.0, out=out)
    assert np.isfinite(d).all() and d[24] > 0.0 and not d[25:].any()
    kt = (16.0 * 5.67051e-5 * 10.0 ** (3.0 * s.log_temperature[24])
          / (3.0 * 0.5 * 10.0 ** (2.0 * s.log_density[24]) * 3.5e8))
    mu = mean_molecular_weight(s.composition[:, 24:26])
    nabla_mu = math.log(mu[1] / mu[0]) / (math.log(10.0) * (s.log_pressure[25] - s.log_pressure[24]))
    assert d[24] == pytest.approx(100.0 * kt * nabla_mu / (0.25 - 0.4), rel=1e-9)
    out.cp[:] = 0.0                                                    # before the run's first structure
    assert not thermohaline_coefficients(s, 100.0, out=out).any()


def test_the_arrays_are_the_solvers():
    # c_P and d ln rho / d ln T come from coefft (each iteration), not from physic (the starting model alone).
    from pyrec._translated.io import pulse1_mod
    from pyrec._translated.solver import scrtch_mod
    o = module.last_structure()
    assert o.cp is scrtch_mod.scp and o.dlnrho_dlnt is pulse1_mod.pqdt and o.kappa is scrtch_mod.so


def test_the_steps_end_solves_its_equation():
    # The residual of each shell, and the limit of many short steps with D taken at each one's start.
    n = 60
    start = 1.6 - 1.0e-4 * np.clip((np.arange(n) - 20) / 5.0, 0.0, 1.0)
    dm, linear, own = np.ones(n), np.zeros(n - 1), np.full(n - 1, 5.0e8)
    linear[50:] = 1.0e40                                               # a mixed zone
    w = end_of_step(start, dm, linear, own)

    def flux(x, per_step=1.0):
        d = np.where(linear > 1.0, 0.0, linear) + own * np.maximum(np.log(x[:-1] / x[1:]), 0.0)
        return per_step * d * (x[:-1] - x[1:])
    residual = w - start + np.diff(np.concatenate(([0.0], flux(w), [0.0])))
    assert np.abs(residual[:50]).max() < 1e-11 and np.ptp(w[50:]) < 1e-14
    assert abs(residual[50:].sum()) < 1e-11 and w.sum() == pytest.approx(start.sum(), rel=1e-13)
    assert w[45] > start[45] + 1e-6                                     # reached far beyond one shell in one step
    linear[:] = 0.0
    one = start
    for _ in range(200):
        one = end_of_step(one, dm, linear, own / 200)
    x, parts = start.copy(), 40000
    for _ in range(parts):
        x = x - np.diff(np.concatenate(([0.0], flux(x, 1.0 / parts), [0.0])))
    assert one == pytest.approx(x, abs=2e-7)                           # of a step of 1e-4


def test_the_composition_follows_the_steps_end_and_reaches_the_zone(star, monkeypatch):
    # One long step: the composition diffused with the coefficients given holds the 1 / mu they were computed for, and
    # the zone's surface has lost 3He to the layer where it burned.
    s, out = star
    monkeypatch.setattr(module, 'last_structure', lambda: out)
    before, step, j = s.composition.copy(), 3.15e7 * 1.0e10, np.arange(1, M + 1)
    d = np.zeros(41)
    Thermohaline(1.0e6).mixing_coefficients_before_burning(s, step, d)
    dm, coupling = couplings(s, step)
    linear = np.where((j[:-1] >= 25), 1.0e25, 0.0)
    end = end_of_step(1.0 / mean_molecular_weight(before[:, j]), dm, coupling * linear,
                      coupling * module._per_log_mu(s, 1.0e6))
    d[25:30] = np.maximum(d[25:30], 1.0e25)
    diffuse(s, d, step, 15)
    assert 1.0 / mean_molecular_weight(s.composition[:, j]) == pytest.approx(end, rel=1e-9)
    assert s.composition[4, 30] < before[4, 30] - 1.0e-6 and np.ptp(s.composition[4, 25:31]) < 1e-12


def test_it_warns_where_no_inversion_can_form(star, monkeypatch):
    from pyrec._translated.io import nmlpar_mod
    s, out = star
    monkeypatch.setattr(module, 'last_structure', lambda: out)
    monkeypatch.setattr(nmlpar_mod, 'niter3', 0)
    monkeypatch.setattr(nmlpar_mod, 'niter4', 0)
    with pytest.warns(UserWarning, match='iterations_level3'):
        Thermohaline(12.0).mixing_coefficients_before_burning(s, 1.0, np.zeros(41))


def test_the_mixing_comes_before_the_burning(star, monkeypatch):
    # The burning reads the diffused start-of-step composition, and the next level finds the start's own again.
    import pyrec.mixing as mixing
    s, out = star
    monkeypatch.setattr(module, 'last_structure', lambda: out)
    monkeypatch.setattr(mixing, 'write_mixed_zones', lambda z: None)
    s.old_composition[:, :M + 1] = s.composition[:, :M + 1]
    start, seen = s.composition[:, :M + 1].copy(), []
    zones = SimpleNamespace(mixed=np.array([[0, 0, 0], [0, 25, 30]]), n_mixed=1, envelope_base_shell=25)
    network = SimpleNamespace(burn=lambda *a, **k: seen.append(s.old_composition[:, :M + 1].copy()),
                              renormalize=lambda *a: None, burn_deuterium=lambda *a, **k: None)
    family = Thermohaline(1000.0, substeps=1)
    for name in ('mixing_flags', 'mix_zones_mean'):
        monkeypatch.setattr(family, name, lambda *a, **k: None)
    for name in ('zones', 'semiconvection'):
        monkeypatch.setattr(family, name, lambda *a, **k: zones)
    monkeypatch.setattr(family, 'deep_mixing', lambda level: False)
    mixing.advance_composition(s, SimpleNamespace(convection=family, network=network, diffusion=lambda *a, **k: None),
                               3.15e17, 3)
    assert seen[0][4, 10] > start[4, 10] + 1.0e-5 and np.array_equal(seen[0], s.composition[:, :M + 1])
    assert np.array_equal(s.old_composition[:, :M + 1], start)


def test_the_light_elements_burn_outside_a_core_without_hydrogen(monkeypatch):
    # YREC's loop stops at the center, where the Be9 rate is 0 without hydrogen, so that Li mixed into the interior
    # stays; past the core, it burns: outright above 1e7 K, at its rate below.
    from pyrec._translated.io import nmlpar_mod
    from pyrec._translated.network import liburn, lirate88, newrat_mod, oldrat_mod
    from pyrec.physics.network import Network
    m, li = 20, 7.0e-12
    monkeypatch.setattr(nmlpar_mod, 'lovste', False)
    monkeypatch.setattr(lirate88, 'lirate88', lambda *a: None)
    seen = {}

    def loop(timestep, composition, *a):
        seen['rates'] = newrat_mod.rbe9[1:m + 1].copy(), oldrat_mod.rbe90[1:m + 1].copy()
    monkeypatch.setattr(liburn, 'liburn', loop)
    s = State(jmax=40)
    s.n_shells = m
    s.composition[14, 1:m + 1] = li
    rate = np.where(np.arange(1, m + 1) > 8, 1.0e-15, 0.0)
    for past in (False, True):
        newrat_mod.rbe9[1:m + 1], oldrat_mod.rbe90[1:m + 1] = rate, rate
        net = Network()
        assert net.light_elements_past_core is False
        net.light_elements_past_core = past
        net.light_elements(s, None, 1.0e13)
        for r in seen['rates']:
            assert np.array_equal(r[8:], rate[8:]) and ((r[:8] > 1.0e-32).all() if past else not r[:8].any())


def test_substeps_split_the_mixing_and_the_burning(star, monkeypatch):
    # Each part takes its share of the step and starts from the one before; the start-of-step composition comes back.
    import pyrec.mixing as mixing
    s, out = star
    monkeypatch.setattr(module, 'last_structure', lambda: out)
    s.old_composition[:, :M + 1] = s.composition[:, :M + 1]
    start, steps = s.composition.copy(), []

    def burn(state, _, timestep, level, zones):
        assert np.array_equal(state.old_composition[:, 1:M + 1], state.composition[:, 1:M + 1])
        steps.append((timestep, state.composition[4, 8]))
        state.composition[4, 1:10] *= 0.5
    zones = SimpleNamespace(mixed=np.array([[0, 0, 0], [0, 25, 30]]), n_mixed=1)
    family = Thermohaline(1.0e6, substeps=4)
    mixing._burn_after_mixing(s, family, SimpleNamespace(burn=burn), 8.0e15, 3, zones, np.zeros(41))
    assert [t for t, _ in steps] == [2.0e15] * 4 and s.composition[4, 9] < start[4, 9]
    assert np.array_equal(s.old_composition[:, 1:M + 1], start[:, 1:M + 1])
    for bad in (0, 1.5):
        with pytest.raises(ValueError):
            Thermohaline(1.0, substeps=bad)


def _deuterium_step(s, out, monkeypatch, deuterium, family):
    """advance_composition with the real deuterium burning (1e-3 per Gyr, above log T = 6.5) and no other."""

    import pyrec.mixing as mixing
    from pyrec._translated.io import nmlpar_mod
    from pyrec._translated.network import deuter_mod
    from pyrec.physics.network import Network
    monkeypatch.setattr(module, 'last_structure', lambda: out)
    monkeypatch.setattr(nmlpar_mod, 'lexcom', True)
    monkeypatch.setattr(nmlpar_mod, 'lmdot', False)
    monkeypatch.setattr(nmlpar_mod, 'tcut', np.full(6, 6.5))
    monkeypatch.setattr(constants_mod, 'csecyr', 3.15e7)
    for name in ('drate', 'drate0'):
        monkeypatch.setattr(deuter_mod, name, np.full_like(getattr(deuter_mod, name), 1.0e-3))
    s.composition[12, 1:M + 1] = deuterium
    s.mass_between_centers[1:M + 1] = couplings(s, 1.0)[0]
    s.old_composition[:, :M + 1] = s.composition[:, :M + 1]
    z = mixing.level1_zones(s)
    zones = z._replace(mixed=z.mixed.copy(), n_mixed=1, radiative=z.radiative.copy(), n_radiative=1)
    zones.mixed[1, 1:3], zones.radiative[1, 1:3] = (25, M), (1, 24)
    for name, value in (('mixing_flags', None), ('zones', zones), ('semiconvection', zones), ('mix_zones_mean', None),
                        ('deep_mixing', False)):
        monkeypatch.setattr(family, name, lambda *a, _value=value, **k: _value, raising=False)
    monkeypatch.setattr(mixing, 'write_mixed_zones', lambda zones: None)
    net = Network()
    for name in ('burn', 'renormalize'):
        monkeypatch.setattr(net, name, lambda *a, **k: None)
    mixing.advance_composition(s, SimpleNamespace(convection=family, network=net, diffusion=lambda *a, **k: None),
                               3.0e17, 3)
    return net


@pytest.mark.parametrize('deuterium', [5.0e-12, 5.0e-11])
def test_the_deuterium_burning_keeps_the_mixing(star, monkeypatch, deuterium):
    # DBURN sets 3He anew from the start-of-step composition wherever D is 1e-11 or more: The mixing stays, and with
    # it the star's 3He and D (3 units of mass of 3He for 2 of D burned).
    s, out = star
    dm, _ = couplings(s, 1.0)
    before = s.composition[4, 1:M + 1].copy()
    net = _deuterium_step(s, out, monkeypatch, deuterium, Thermohaline(1.0e6))
    after, burned = s.composition[4, 1:M + 1], deuterium - s.composition[12, 1:M + 1]
    assert after[-1] < before[-1] * 0.99
    made = 1.5 * burned if deuterium > 1.0e-11 else 0.0 * burned
    assert dm @ after == pytest.approx(dm @ (before + made), rel=1.0e-12)
    assert net.light_elements_past_core is True


def test_the_light_elements_flag_holds_when_the_last_part_mixes_nothing(star, monkeypatch):
    s, out = star
    family = Thermohaline(1.0e6, substeps=4)
    own, calls = family.mixing_coefficients_before_burning, []

    def first_only(state, timestep, out):
        calls.append(timestep)
        if len(calls) <= 2:                                   # the test for any mixing, and the first part
            own(state, timestep, out)
    monkeypatch.setattr(family, 'mixing_coefficients_before_burning', first_only)
    import pyrec.mixing as mixing
    monkeypatch.setattr(mixing, 'hold_zones_mixed', lambda *a: None)
    assert _deuterium_step(s, out, monkeypatch, 0.0, family).light_elements_past_core is True and len(calls) == 5


def test_a_retry_puts_back_the_structure_the_mixing_reads(monkeypatch):
    # YREC's own mixing reads none of it, so that nothing is kept or put back for it.
    from pyrec import driver
    from pyrec.physics.convection import Convection
    from pyrec.physics.overshoot import ExponentialOvershoot
    assert not driver._mixes(Convection())
    assert driver._mixes(Thermohaline(100.0)) and driver._mixes(ExponentialOvershoot(0.016, 0.008))
    arrays = driver._mixing_reads()
    kept = [(a, a.copy()) for a in arrays]
    model = SimpleNamespace(yrec_retry_saved=(False, False, 0, False), retry_structure=kept, retries=1,
                            state=SimpleNamespace(model_number=1, timestep=1.0))
    monkeypatch.setattr(driver.io, 'write', lambda *a: None)
    monkeypatch.setattr(constants_mod, 'csecyr', 3.15e7)
    for a in arrays:
        a[...] = 7.0
    driver.yrec_retry(model)
    assert all(np.array_equal(a, start) for a, start in kept)
