"""Fast tests of the numerics families: names, the State bridge, findsh through the rezoner, YREC's stops and its
rule for aging a step, the Model's use of them. No whole run, no compiled chain. The stage methods' bytes against the
translated model loop (main.step()) are checked by whole runs (the ZAMS case, with and without the families).

    PYTHONPATH=. python -m pytest -q tests/test_numerics.py
"""

import dataclasses

import numpy as np
import pytest

from pyrec._translated.rezoner import findsh as findsh_mod
from pyrec._translated.control import main as pm
from pyrec._translated.io import nmlpar_mod as nml
from pyrec._translated.control import runloop_mod as rl_
from pyrec._translated.io import sound_mod
from pyrec.support import bridge
from pyrec import model, numerics
from pyrec.numerics import rezoner
from pyrec.numerics import solver
from pyrec.numerics import timestep
from pyrec.config import Config
from pyrec.model import Model, Outcome, yrec_stops
from pyrec.state import State

RNG = np.random.default_rng(7)


def random_pyrec_state() -> pm.MainLocals:
    s = pm.MainLocals()
    for f in dataclasses.fields(s):
        v = getattr(s, f.name)
        if isinstance(v, np.ndarray):
            if v.dtype == bool:
                v[...] = RNG.random(v.shape) < 0.5
            elif v.dtype.kind == 'i':
                v[...] = RNG.integers(0, 100, v.shape)
            else:
                v[...] = RNG.normal(size=v.shape)
        elif isinstance(v, bool):
            setattr(s, f.name, bool(RNG.random() < 0.5))
        elif isinstance(v, int):
            setattr(s, f.name, int(RNG.integers(1, 100)))
        elif isinstance(v, float):
            setattr(s, f.name, float(RNG.normal()))
    s.m = 50
    return s


# --- Names ------------------------------------------------------------------------------------------------------


def test_names():
    assert issubclass(solver.Solver, numerics.SolverBase)
    assert issubclass(timestep.Timestep, numerics.TimestepBase)
    assert issubclass(rezoner.Rezoner, numerics.RezonerBase)
    for old in ('StructureSolver', 'TimeStep'):
        assert not hasattr(numerics, old)
    yrec = numerics.Numerics.yrec()
    assert [type(f).__name__ for f in yrec.families().values()] == ['Solver', 'Timestep', 'Rezoner']
    fields = {name for name, _ in State.fields()}
    for mod in (solver, timestep, rezoner):
        assert mod.NAMES and all(isinstance(v, str) and v for v in mod.NAMES.values())
        # a descriptive name that is a State field maps to that field's YREC name
        for k, v in mod.NAMES.items():
            if k in fields:
                assert dict(State.fields())[k]['yrec'] == v, (mod.__name__, k)


def test_base_methods_raise():
    base = numerics.RezonerBase()
    with pytest.raises(NotImplementedError):
        base.locate_zones(State(jmax=5))
    with pytest.raises(NotImplementedError):
        numerics.SolverBase()(State(jmax=5), None, None, 1.0)
    assert numerics.TimestepBase().ages(State(jmax=5)) is True


# --- The bridge ---------------------------------------------------------------------------------------------------


def test_bridge_view_shares_and_copy_does_not():
    s = random_pyrec_state()
    v = bridge.view(s)
    c = bridge.view(s, copy=True)
    assert v.log_mass is s.hs and v.composition is s.hcomp
    from pyrec._translated.solver import oldmod_mod
    assert v.old_log_pressure is oldmod_mod.hpo
    assert c.log_mass is not s.hs and c.log_mass.tobytes() == s.hs.tobytes()
    assert c.equals(v)


def test_bridge_round_trip_keeps_bits_and_types():
    from pyrec._translated.convection import comp_mod
    from pyrec._translated.timestep import entrop_mod
    s = random_pyrec_state()
    saved = (comp_mod.senv, entrop_mod.htt0.copy())
    try:
        comp_mod.senv = np.float64(-0.0)                 # a NumPy scalar, and -0.0
        st = bridge.view(s, copy=True)
        assert type(st.envelope_fit_mass) is np.float64
        st.n_shells = 77
        st.log_mass[3] = 123.0
        st.log_t_rate[5] = 9.5
        bridge.back(st, s)
        assert s.m == 77 and s.hs[3] == 123.0 and entrop_mod.htt0[5] == 9.5
        assert type(comp_mod.senv) is np.float64 and np.signbit(comp_mod.senv)
        assert bridge.view(s, copy=True).equals(st)
    finally:
        comp_mod.senv = saved[0]
        entrop_mod.htt0[...] = saved[1]


def test_bridge_covers_main_state():
    yrec = {y for _, y in bridge.MAIN_FIELDS}
    left = [f.name for f in dataclasses.fields(pm.MainLocals) if f.name not in yrec]
    assert left == ['fpatm', 'fpenv', 'fpmod']          # the pulsation files' names: Config's (framework)


# --- findsh through the rezoner -----------------------------------------------------------------------------------


@pytest.mark.parametrize('central_x', [0.7, 1e-6])
def test_locate_zones_is_findsh(central_x, monkeypatch):
    monkeypatch.setattr(nml, 'atime', np.array([0.0, 1e-4] + [0.0] * 14))
    s = random_pyrec_state()
    m = s.m
    s.hcomp[1, 1:m + 1] = np.linspace(central_x, 0.7, m)
    s.hl[1:m + 1] = np.cumsum(RNG.random(m))
    s.lc[1:m + 1] = False
    s.lc[1:6] = True
    s.lc[m - 8:m + 1] = True
    st = bridge.view(s, copy=True)
    rezoner.Rezoner().locate_zones(st)
    want = findsh_mod.findsh(s.hcomp, s.hl, s.lc, m, s.jcore, s.jenv, s.jxbeg, s.jxend, s.jxmid, s.lshell)
    got = (st.core_shell, st.envelope_base_shell, st.shell_begin, st.shell_end, st.shell_middle, st.burning_shell)
    assert got == want
    assert got[0] == 5 and got[1] == m - 8
    assert got[5] is (central_x <= 1e-4)


# --- YREC's stops and aging -----------------------------------------------------------------------------------------


@pytest.fixture
def kind_card_2(monkeypatch):
    """Settings as the ZAMS case's kind card 2 (END_XCEN 0.7146), the others off."""
    n = 11
    monkeypatch.setattr(rl_, 'lendag', np.array([False, False, True] + [False] * (n - 3)))
    monkeypatch.setattr(rl_, 'iresca', np.array([0, 2, 0] + [0] * (n - 3)))
    for name in ('endage', 'end_dcen', 'end_ycen'):
        monkeypatch.setattr(nml, name, np.zeros(n))
    xcen = np.zeros(n)
    xcen[2] = 0.7146
    monkeypatch.setattr(nml, 'end_xcen', xcen)
    monkeypatch.setattr(nml, 'lcalst', False)
    monkeypatch.setattr(nml, 'lpulse', False)
    monkeypatch.setattr(nml, 'l_zerodt_prems', False)
    monkeypatch.setattr(sound_mod, 'lsound', False)


class _M:
    def __init__(self, st):
        self.state = st


def test_stops_central_x(kind_card_2, capsys):
    st = State(jmax=10)
    st.kind_card = 2
    st.pulse_output = True
    st.composition[1, 1] = 0.7150
    stops = yrec_stops(Config())
    assert [type(x).__name__ for x in stops] == ['EndAge', 'CentralAbundance', 'StarCalibration']
    assert not any(x(_M(st)) for x in stops)
    st.composition[1, 1] = 0.71337
    met = next(x for x in stops if x(_M(st)))
    assert type(met).__name__ == 'CentralAbundance' and met.outcome == 'end_kind'
    # the line of the Fortran's screen output on the ZAMS case (the reference run's stdout.txt)
    assert capsys.readouterr().out == 'CENTRAL X   0.7134E+00 BELOW STOP VALUE   0.7146E+00\n'
    assert nml.lpulse is True and sound_mod.lsound is True and st.rotation_summary is True


def test_stops_end_age_skips_the_rest(kind_card_2, monkeypatch, capsys):
    endage = np.zeros(11)
    endage[2] = 4.568e9
    monkeypatch.setattr(nml, 'endage', endage)
    st = State(jmax=10)
    st.kind_card = 2
    st.age = 4.568
    st.composition[1, 1] = 0.5                       # also below END_XCEN: not checked after ENDAGE
    met = next(x for x in yrec_stops() if x(_M(st)))
    assert type(met).__name__ == 'EndAge'
    assert capsys.readouterr().out == ''


def test_stops_no_lendag(kind_card_2):
    st = State(jmax=10)
    st.kind_card = 1                                 # kind card 1: LENDAG false, nothing stops
    st.composition[1, 1] = 0.0
    assert not any(x(_M(st)) for x in yrec_stops())


def test_ages(kind_card_2):
    st = State(jmax=10)
    st.kind_card, st.model_number = 2, 5
    assert timestep.ages(st) is True
    st.kind_card = 1                                 # IRESCA 2: a rescaled model relaxed, not aged ...
    st.log_temperature[1] = 7.0
    assert timestep.ages(st) is False
    st.log_temperature[1] = 6.5                      # ... unless pre-main-sequence (log Tc < 6.6)
    assert timestep.ages(st) is True
    st.model_number = -1
    assert timestep.ages(st) is False


# --- The Model with the numerics' interface -------------------------------------------------------------------------


def test_model_passes_negative_timestep_when_not_aging():
    calls = []

    class Sol(numerics.SolverBase):
        def __call__(self, state, start, physics, dt):
            calls.append(dt)
            return numerics.SolveResult(True, 1)

    class TS(numerics.TimestepBase):
        def __call__(self, state, start):
            return abs(state.timestep)

        def ages(self, state):
            return state.model_number > 0

    class Rez(numerics.RezonerBase):
        def __call__(self, state):
            pass

    m = Model(Config(), State(jmax=4), numerics=numerics.Numerics(solver=Sol(), timestep=TS(), rezoner=Rez()))
    m.state.timestep = 3.0
    m._stage_start()
    m._stage_structure()
    m.state.model_number = 1
    m._stage_start()
    m._stage_structure()
    assert calls == [-3.0, 3.0]


def test_model_stopped_by_first_met():
    class A:
        outcome = 'end_kind'
        n = 0

        def __call__(self, model):
            A.n += 1
            return True

    class B(A):
        def __call__(self, model):
            raise AssertionError('checked after a met stop')

    m = Model(Config(), State(jmax=4))
    m.numerics.timestep = type('TS', (numerics.TimestepBase,), {'__call__': lambda self, s, st: 1.0})()
    m.stops = [A(), B()]
    m.start = m.state.copy()
    m._stage_timestep()
    assert m._outcome is Outcome.END and isinstance(m.stopped_by, A)
    assert model.yrec_stops is not None
