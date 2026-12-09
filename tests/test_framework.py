"""Unit tests of the framework: State, Model's copy, hooks and retry, Config, the namelist converter.

Run from the repository: PYTHONPATH=. python -m pytest -q tests/test_framework.py
"""

import os
from pathlib import Path

import numpy as np
import pytest

from pyrec import Config, Grid, Model, Outcome, State, StepFailed
from pyrec.config import from_namelists
from pyrec.model import STAGES
from pyrec.numerics import Numerics, RezonerBase, SolveResult, SolverBase, TimestepBase
from pyrec.physics import ConvectionBase, DiffusionBase, MassLossBase, NetworkBase, Physics, RotationBase
from pyrec.state import name_table, name_table_markdown

JMAX = 50  # A small State for the tests.
# YREC's clone beside the repository, or the environment variable YREC (as scripts/record_calls.py).
SAMPLE = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec')) / 'sample_cases' / 'lowerMS'
SAMPLE_STEM = 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'


def random_state(seed: int = 0) -> State:
    """A State with every field random (arrays) or set (scalars)."""

    rng = np.random.default_rng(seed)
    s = State(jmax=JMAX)
    for name, meta in State.fields():
        value = getattr(s, name)
        if meta['shape']:
            if value.dtype == np.bool_:
                value[...] = rng.random(value.shape) < 0.5
            elif value.dtype == np.int64:
                value[...] = rng.integers(-100, 100, value.shape)
            else:
                value[...] = rng.standard_normal(value.shape)
        elif meta['dtype'] is float:
            setattr(s, name, float(rng.standard_normal()))
        elif meta['dtype'] is int:
            setattr(s, name, int(rng.integers(0, 1000)))
        elif meta['dtype'] is bool:
            setattr(s, name, bool(rng.random() < 0.5))
        else:
            setattr(s, name, f"text{seed}")
    return s


# --- State ------------------------------------------------------------------------------------------------------

def test_state_allocates_shapes():
    s = State(jmax=JMAX)
    assert s.log_mass.shape == (JMAX + 1,)
    assert s.composition.shape == (16, JMAX + 1)
    assert s.henyey_a.shape == (5, 3, JMAX + 1)
    assert s.convective.dtype == np.bool_ and s.mixed_zones.dtype == np.int64


def test_state_copy_is_deep_and_equal():
    s = random_state()
    c = s.copy()
    assert s.equals(c)
    for name, meta in State.fields():
        if meta['shape']:
            assert getattr(c, name) is not getattr(s, name)
    c.composition[1, 3] += 1e-16 * max(1.0, abs(c.composition[1, 3]))
    assert not s.equals(c) and s.differences(c) == ['composition']


def test_state_equality_is_byte_for_byte():
    s = State(jmax=JMAX)
    c = s.copy()
    c.age = -0.0                       # 0.0 and -0.0 differ in bits
    assert c.differences(s) == ['age']
    c.age = 0.0
    c.n_shells = 0
    c.log_mass[5] = np.nan
    s.log_mass[5] = np.nan             # the same NaN bits are equal
    assert s.equals(c)
    c.model_number = 0.0               # a float where an int belongs differs
    assert c.differences(s) == ['model_number']


def test_state_npz_round_trip(tmp_path):
    s = random_state(1)
    path = tmp_path / 'state.npz'
    s.to_npz(path)
    t = State.from_npz(path)
    assert s.equals(t)
    assert type(t.model_number) is int and type(t.diverged) is bool and type(t.age) is float
    assert t.jmax == JMAX


def test_name_table_covers_every_field():
    rows = name_table()
    assert len(rows) == len(State.fields())
    yrec = [r['yrec'] for r in rows]
    assert len(yrec) == len(set(yrec)), 'each YREC name maps to one field'
    assert all(r['role'] for r in rows)
    assert name_table_markdown().count('\n') == len(rows) + 2


# --- Model with stand-in families ---------------------------------------------------------------------------------

class Log:
    """Records the families' calls in order."""

    def __init__(self):
        self.calls = []


def stand_in(log: Log, fail_times: int = 0) -> tuple[Physics, Numerics]:
    """Physics and numerics whose families only record their calls (the solver fails `fail_times` times)."""

    class ML(MassLossBase):
        def __call__(self, state, timestep):
            log.calls.append('mass_loss')
            return timestep

    class Net(NetworkBase):
        def burn(self, state, start, timestep, level=1, zones=None):
            log.calls.append('burn')
            state.composition[1, 1] -= 1e-3

        def burn_deuterium(self, state, start, timestep, zones=None):
            log.calls.append('deuterium')

        def renormalize(self, state):
            log.calls.append('clean')

        def save_start(self, state):
            log.calls.append('save_start')

        def light_elements(self, state, start, timestep):
            log.calls.append('light')

    class Conv(ConvectionBase):
        # YREC's MIX, block by block: the composition operator (pyrec.mixing) calls these in its order.
        def mixing_flags(self, state, level, out=None):
            log.calls.append('flags')
            return state.convective

        def zones(self, state, flags=None, out=None):
            log.calls.append('zones')
            return out

        def semiconvection(self, state, zones, timestep, level):
            return zones

        def mix_zones_mean(self, state, zones, level):
            log.calls.append('mean')

        def deep_mixing(self, level):
            return False

    class Dif(DiffusionBase):
        def __call__(self, state, start, timestep, mixing=None, flags=None, envelope_base_shell=None):
            log.calls.append('settle')

    class Rot(RotationBase):
        def __call__(self, state, start, timestep):
            log.calls.append('rotation')

    class Rez(RezonerBase):
        def __call__(self, state):
            log.calls.append('rezone')

        def locate_zones(self, state):
            log.calls.append('edges')

        def restore_fitting_point(self, state):
            log.calls.append('fit')

    failures = [fail_times]

    class Sol(SolverBase):
        def __call__(self, state, start, physics, timestep):
            log.calls.append(f"solve {timestep:g}")
            physics.rotation(state, start, timestep)    # rotation inside the structure stage
            if failures[0] > 0:
                failures[0] -= 1
                return SolveResult(False, 7)
            state.age += timestep
            return SolveResult(True, 3)

    class TS(TimestepBase):
        def __call__(self, state, start):
            log.calls.append('timestep')
            return state.timestep

        def advance_age(self, state):
            log.calls.append('age')

    physics = Physics(mass_loss=ML(), network=Net(), convection=Conv(), diffusion=Dif(), rotation=Rot())
    return physics, Numerics(solver=Sol(), timestep=TS(), rezoner=Rez())


def new_model(log: Log, config: Config | None = None, fail_times: int = 0) -> Model:
    s = random_state(2)
    s.timestep, s.age, s.model_number = 1.0, 0.0, 0
    s.composition[1, 1] = 0.7
    physics, numerics = stand_in(log, fail_times)
    return Model(config or Config(), s, physics, numerics)


def test_model_runs_stages_in_order_with_hooks():
    log = Log()
    m = new_model(log)
    m.hooks.append(lambda model, stage: log.calls.append(f"hook {stage}"))
    m.controls.append(lambda model: log.calls.append('control'))
    assert m.model() is Outcome.NEXT
    assert log.calls == ['control', 'hook controls', 'hook start', 'mass_loss', 'hook mass_loss',
                         'save_start', 'flags', 'zones', 'burn', 'mean', 'settle', 'clean', 'deuterium', 'age',
                         'hook composition', 'rezone', 'hook rezone',
                         'solve 1', 'rotation', 'hook structure', 'edges', 'zones', 'light', 'fit', 'hook zones',
                         'timestep', 'hook timestep']
    assert [s for s, _ in STAGES] == [c[5:] for c in log.calls if c.startswith('hook ')]
    assert m.state.model_number == 1 and len(m.history) == 1


def test_hook_pauses_and_model_resumes():
    log = Log()
    m = new_model(log)
    seen = []

    def pause_after_rezone(model, stage):
        seen.append(stage)
        if stage == 'rezone':
            assert model.state.age == 0.0     # the structure not yet solved: the arrays can be plotted here
            return True
        return None

    m.hooks.append(pause_after_rezone)
    assert m.model() is Outcome.PAUSED and m.paused_at == 'rezone'
    assert m.model() is Outcome.NEXT and m.paused_at is None
    assert seen == [s for s, _ in STAGES]
    assert m.state.model_number == 1


def test_stops_end_the_run():
    log = Log()
    m = new_model(log)
    m.stops.append(lambda model: model.state.composition[1, 1] < 0.6985)
    assert m.run(n_steps=10) is Outcome.END
    assert m.state.model_number == 2


def test_failed_step_stops_when_retries_are_off():
    log = Log()
    m = new_model(log, Config({'run': {'retry_failed_step': False}}), fail_times=1)
    with pytest.raises(StepFailed):
        m.model()


def test_failed_step_retried_from_start_by_default():
    log = Log()
    m = new_model(log, fail_times=2)
    x0 = m.state.composition[1, 1]
    assert m.model() is Outcome.NEXT
    assert [c for c in log.calls if c.startswith('solve')] == ['solve 1', 'solve 0.5', 'solve 0.25']
    assert m.retries == 2
    # Each retry burns again from the start's composition, not from the failed attempt's.
    assert m.state.composition[1, 1] == x0 - 1e-3


def test_copy_is_independent():
    log = Log()
    m = new_model(log)
    m.controls.append(lambda model: None)
    m.model()
    b = m.copy()
    assert b.physics is m.physics and b.numerics is m.numerics
    assert b.state.equals(m.state) and b.start.equals(m.start)
    assert b.state is not m.state and b.history is not m.history and b.config is not m.config
    b.state.log_temperature[3] += 1.0
    b.config.settings['run'] = {'retry_failed_step': False}
    b.controls.append(lambda model: None)
    b.model()
    assert len(b.history) == 2 and len(m.history) == 1
    assert m.state.log_temperature[3] != b.state.log_temperature[3]
    assert m.config.get('run', 'retry_failed_step') is True and len(m.controls) == 1


def test_copy_mid_run_runs_on_identically():
    # The test of "what lives where": copy a model mid-run, run both on, compare byte for byte.
    log = Log()
    m = new_model(log)
    m.run(n_steps=2)
    b = m.copy()
    m.run(n_steps=3)
    b.run(n_steps=3)
    assert m.state.equals(b.state) and m.history.rows == b.history.rows


# --- Config -------------------------------------------------------------------------------------------------------

def test_config_yaml_and_grid(tmp_path):
    pytest.importorskip('yaml')
    path = Path(__file__).parent / 'example.yaml'
    c = Config.load(path)
    assert c.get('solver', 'iterations_level2') == 20
    assert c.get('run', 'end_central_x') == [0.7146]           # a vector: not an axis
    axes = c.axes()
    assert [(g, n) for g, n, _ in axes] == [('convection', 'mixing_length'), ('diffusion', 'helium')]
    points = c.expand()
    assert len(points) == 6 and not any(p.is_grid() for p in points)
    assert [(p.get('convection', 'mixing_length'), p.get('diffusion', 'helium')) for p in points][:3] == \
        [([1.8], False), ([1.8], True), ([1.9], False)]


def test_config_zip_and_scalars():
    c = Config({'convection': {'mixing_length': [[1.8], [2.0]], 'core_overshoot': True},
                'diffusion': {'helium': [False, True]}})
    pts = c.expand('zip')
    assert [(p.get('convection', 'mixing_length'), p.get('diffusion', 'helium')) for p in pts] == \
        [([1.8], False), ([2.0], True)]
    assert all(p.get('convection', 'core_overshoot') is True for p in pts)
    with pytest.raises(ValueError):
        Config({'diffusion': {'helium': [False, True], 'metals': [True]}}).expand('zip')
    single = Config({'solver': {'iterations_level2': 20}})
    assert not single.is_grid() and single.expand() == [single]
    assert single.get('run', 'retry_failed_step') is True      # the schema's default


def test_grid_builds_one_model_per_point():
    log = Log()
    c = Config({'diffusion': {'helium': [False, True]}})
    g = Grid(c, State(jmax=JMAX))
    assert len(g.models) == 2 and g.points == [{('diffusion', 'helium'): False}, {('diffusion', 'helium'): True}]
    assert g.models[0].state is not g.models[1].state
    del log


class SolarStandIn:
    """A stand-in Model for Grid.calibrate: its run gives L and R as smooth functions of the mixing length and X."""

    def __init__(self, config: Config, state: State) -> None:
        self.config, self.state = config, state
        self.measured: tuple[float, float] | None = None

    def run(self, n_steps: int | None = None) -> Outcome:
        a = self.config.get('convection', 'mixing_length')[0]
        x = self.config.get('run', 'envelope_x')[0]
        self.measured = (2.0 - 2.5 * x + 0.05 * a + 0.02 * a * x, 0.3 * x + 0.4 / a)
        return Outcome.END


def test_grid_calibrate_matches_the_target():
    c = Config({'convection': {'mixing_length': [1.8]}, 'run': {'envelope_x': [0.70]}})
    target = (0.30, 0.43)
    g = Grid.calibrate(c, State(jmax=JMAX), [('convection', 'mixing_length', 0), ('run', 'envelope_x', 0)],
                       lambda m: m.measured, target, 1e-8, delta=(0.01, 0.001), make_model=SolarStandIn)
    assert g.calibrated is g.models[-1] and len(g.models) == len(g.points) <= 15
    assert np.allclose(g.calibrated.measured, target, atol=1e-8)
    a, x = g.points[-1][('convection', 'mixing_length', 0)], g.points[-1][('run', 'envelope_x', 0)]
    assert g.calibrated.config.get('convection', 'mixing_length') == [a] and 1.0 < a < 3.0 and 0.6 < x < 0.8
    assert c.get('convection', 'mixing_length') == [1.8]    # the configuration given is not changed
    with pytest.raises(ValueError):
        Grid.calibrate(Config({'convection': {'mixing_length': [[1.8], [2.0]]}}), State(jmax=JMAX),
                       [('convection', 'mixing_length', 0)], lambda m: m.measured, (0.3,), 1e-8)


@pytest.mark.skipif(not (SAMPLE / f"{SAMPLE_STEM}.nml1").exists(), reason='YREC sample case not found')
def test_converter_reads_the_solar_case():
    pytest.importorskip('pyrec')
    out = from_namelists(SAMPLE / f"{SAMPLE_STEM}.nml1", SAMPLE / f"{SAMPLE_STEM}.nml2")
    assert out['run']['n_kind_cards'] >= 1
    assert len(out['run']['end_central_x']) == out['run']['n_kind_cards']
    assert isinstance(out['solver']['iterations_level2'], int)
    assert len(out['unmapped']) > 100
    assert out['solver']['tolerances'] and isinstance(out['solver']['tolerances'][0], list)  # a matrix (ndim 2)
    assert Config(out).axes() == []                            # one model: no axis


def test_matrix_setting_is_an_axis_only_as_a_list_of_matrices():
    m = [[1.0, 2.0], [3.0, 4.0]]
    assert Config({'solver': {'tolerances': m}}).axes() == []
    assert len(Config({'solver': {'tolerances': [m, m]}}).expand()) == 2
