"""MassLossFromConvectionZone (pyrec.physics.mass_loss): YREC's mass loss where the star has a surface convection zone
to take it from, no loss where it has none (YREC stops there), and accretion left to YREC."""

import math

import numpy as np
import pytest

import pyrec.physics.mass_loss as module
from pyrec._translated.io import constants_mod, nmlpar_mod
from pyrec.physics.mass_loss import MassLoss, MassLossFromConvectionZone
from pyrec.state import State

JMAX, M = 40, 30


@pytest.fixture
def star(monkeypatch):
    """A 1.5 solar-mass star of 30 shells with the Sun's radius, L = 10, and Reimers' wind on; the translated
    MASSLOSS replaced by a recorder."""
    c = constants_mod
    monkeypatch.setattr(c, 'csecyr', 3.15576e7)
    monkeypatch.setattr(c, 'crsun', 6.9598e10)
    monkeypatch.setattr(c, 'clsunl', math.log10(3.8515e33))
    monkeypatch.setattr(c, 'c4pil', math.log10(4.0 * math.pi))
    monkeypatch.setattr(c, 'csigl', math.log10(5.67051e-5))
    for name, value in (('lmdot', True), ('lreimer', True), ('creim', -8.0e-14), ('dmdt0', 0.0)):
        monkeypatch.setattr(nmlpar_mod, name, value)
    calls = []

    def massloss(*args):
        calls.append(args)
        return 0.5 * args[2], args[11], True, args[17], -0.5, False
    monkeypatch.setattr(module, 'massloss', massloss)
    s = State(jmax=JMAX)
    s.n_shells, s.mass, s.log_total_mass = M, 1.5, math.log10(1.5 * 1.9891e33)
    s.log_luminosity = 1.0
    s.log_teff = 0.25 * (1.0 + c.clsunl - c.c4pil - c.csigl - 2.0 * math.log10(c.crsun))      # one solar radius
    s.mass_between_centers[1:M + 1] = 10.0 ** s.log_total_mass / M
    s.new_fitting_point = True
    return s, calls


def test_a_star_with_a_convection_zone_loses_mass_as_yrecs(star):
    s, calls = star
    s.envelope_base_shell = 20
    family, same = MassLossFromConvectionZone(), s.copy()
    assert family(s, 4.0) == 2.0 and len(calls) == 1
    assert family.step_values == {'mass_not_lost': 0.0}
    assert MassLoss()(same, 4.0) == 2.0
    assert all(np.array_equal(a, b) for a, b in zip(*calls))          # MASSLOSS called with the same values


def test_no_loss_without_a_convection_zone(star):
    s, calls = star
    before = (s.mass, s.log_total_mass, s.mass_between_centers.copy())
    s.envelope_base_shell = M                                        # YREC's MDOT stops the run here
    family = MassLossFromConvectionZone()
    assert family(s, 3.15576e13) == 3.15576e13 and not calls
    assert (s.mass, s.log_total_mass) == before[:2] and np.array_equal(s.mass_between_centers, before[2])
    assert s.new_fitting_point is False
    assert family.step_values['mass_not_lost'] == pytest.approx(8.0e-14 * 10.0 / 1.5 * 1.0e6, rel=1e-12)    # 1 Myr
    s.envelope_base_shell = 28                                       # a tenth of the mass: thin for a `least` of 0.2
    assert MassLossFromConvectionZone(least=0.2)(s, 4.0) == 4.0 and not calls
    assert family(s, 4.0) == 2.0 and len(calls) == 1


def test_accretion_and_no_mass_change_are_yrecs(star, monkeypatch):
    s, calls = star
    s.envelope_base_shell = M
    family = MassLossFromConvectionZone()
    monkeypatch.setattr(nmlpar_mod, 'lreimer', False)
    monkeypatch.setattr(nmlpar_mod, 'dmdt0', 1.0e-10)                 # accretion
    family(s, 4.0)
    monkeypatch.setattr(nmlpar_mod, 'lmdot', False)
    family(s, 4.0)
    assert len(calls) == 2 and family.step_values == {'mass_not_lost': 0.0}
    with pytest.raises(ValueError):
        MassLossFromConvectionZone(least=1.0)


def test_a_retried_steps_mass_not_lost_is_counted_once(star):
    # The Model's stage run twice in one step, as after a failed structure: the row gets the accepted try's value.
    from types import SimpleNamespace

    from pyrec.model import Model
    s, _ = star
    s.envelope_base_shell = M
    model = SimpleNamespace(ages=True, state=s, control_values={}, physics=SimpleNamespace(
        mass_loss=MassLossFromConvectionZone()))
    given = []
    for step in (3.15576e13, 0.5 * 3.15576e13):
        s.timestep = step
        Model._stage_mass_loss(model)
        given.append(model.control_values['mass_not_lost'])
    assert given[1] == pytest.approx(0.5 * given[0], rel=1e-12) and given[0] > 0.0
