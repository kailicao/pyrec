"""The entry point pyrec.run(config): a case from YAML (pyrec/runner.py, pyrec/config.py, parmin's
settings).

Quick tests (a few seconds; the run test about 20 s on a warm Numba cache, 2-3 min into an empty one):

- the converter's YAML of every case of YREC's test suite (and the ZAMS sample case), read back and stored by
  parmin.apply_settings into copies of the modules' defaults, sets exactly what parmin's namelist reader sets from
  the namelist files: every member, bit for bit;
- the configuration's checks: an unknown setting or YREC name is refused; 'paths' and the schema's own settings
  (retry_failed_step) set no namelist member;
- History's columns and their NPZ round trip;
- values, files, and the process's state: the values' types and shapes checked; the private start tree the runner's own,
  and what the run writes there kept; the process's state restored after a failure; relative file names; the
  configuration's NumPy values; the run's configuration reaching the running Model; a run made by
  pyrec._translated.control.main itself; the `paths` group; the command's message for a file that is not there; the
  check after an install (most with the translated main replaced by a stand-in, so that they take no time);
- a run's start-up: the ZAMS sample case cut to three models, run in a new process through pyrec.run, returns a
  Model with three rows of history and writes YREC's track file with them.

    YREC=<the clone> python -m pytest tests/test_run_config.py     # from a working folder under build/

"""

import copy
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyrec import config as cfg
from pyrec.config import Config
from pyrec.history import History

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'
CASES = sorted((YREC / 'testsuite').glob('*.nml1')) + [ZAMS.with_suffix('.nml1')]


def _snapshot():
    """Copies of the namelist members' owners, at their defaults."""

    out = {}
    for (where, name), value in cfg.defaults().items():
        out.setdefault(where, SimpleNamespace())
        setattr(out[where], name, copy.deepcopy(value))
    return out


def _equal(a, b):
    if isinstance(a, np.ndarray):
        return a.dtype == np.asarray(b).dtype and np.array_equal(a, b) and a.tobytes() == np.asarray(b).tobytes()
    return type(a) is type(b) and a == b


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
@pytest.mark.parametrize('nml1', CASES, ids=[p.stem for p in CASES])
def test_yaml_sets_what_the_namelists_set(nml1, tmp_path):
    from pyrec._translated.io import parmin
    nml2 = nml1.with_suffix('.nml2')
    # The namelists, read as a run reads them.
    by_namelist = _snapshot()
    parmin._read_namelist(str(nml1), 'CONTROL', parmin._CONTROL, by_namelist)
    parmin._read_namelist(str(nml2), 'PHYSICS', parmin._PHYSICS, by_namelist)
    # The converter's YAML, read back and stored as a run from YAML stores it.
    path = cfg.namelists_to_yaml(nml1, nml2, tmp_path / 'case.yaml')
    config = Config.load(path)
    assert not config.is_grid()
    by_yaml = _snapshot()
    parmin.apply_settings(cfg.namelist_values(config), by_yaml)
    differ = [name for where, name in parmin._CONTROL + parmin._PHYSICS
              if not _equal(getattr(by_namelist[where], name), getattr(by_yaml[where], name))]
    assert differ == []


def test_unknown_settings_are_refused():
    with pytest.raises(KeyError):
        cfg.namelist_values(Config({'convection': {'mixing_lenght': [1.8]}}))
    with pytest.raises(KeyError):
        cfg.namelist_values(Config({'unmapped': {'not_a_member': 1}}))
    with pytest.raises(KeyError):   # the same member twice: by its schema name and by YREC's
        cfg.namelist_values(Config({'solver': {'iterations_level2': 20}, 'unmapped': {'niter2': 30}}))
    values = cfg.namelist_values(Config({'run': {'retry_failed_step': False}, 'paths': {'output': '/tmp'},
                                         'solver': {'iterations_level2': 20}, 'unmapped': {'NITER3': 0}}))
    assert values == [('nml', 'niter2', 20), ('nml', 'niter3', 0)]


def test_apply_settings_types_and_vectors():
    from pyrec._translated.io import parmin
    owners = _snapshot()
    parmin.apply_settings([('nml', 'niter2', 20.0), ('nml', 'cmixla', [1.8, 2]), ('loc', 'descrip', ['a']),
                           ('nml', 'htoler', [[1e-5]]), ('nml', 'lrot', True)], owners)
    nml = owners['nml']
    assert nml.niter2 == 20 and type(nml.niter2) is int
    assert nml.cmixla[1] == 1.8 and nml.cmixla[2] == 2.0 and nml.cmixla[3] == cfg.defaults()[('nml', 'cmixla')][3]
    assert owners['loc'].descrip[1] == 'a'
    assert nml.htoler[1, 1] == 1e-5 and nml.htoler[1, 2] == cfg.defaults()[('nml', 'htoler')][1, 2]
    assert nml.lrot is True
    with pytest.raises(ValueError):
        parmin.apply_settings([('nml', 'htoler', [1e-5])], owners)
    with pytest.raises(KeyError):
        parmin.apply_settings([('nml', 'xyz', 1)], owners)


def test_config_yaml_round_trip(tmp_path):
    settings = {'run': {'n_kind_cards': 2, 'end_age': [0.0, 4.57e9]}, 'convection': {'mixing_length': [1.8, 1.8]},
                'solver': {'tolerances': [[6e-05, 9e5], [4.5e-05, 5e5]]}, 'unmapped': {'descrip': ['a, b', 'c']},
                'paths': {'output': str(tmp_path)}}
    path = Config(settings).save(tmp_path / 'c.yaml', header='a test')
    back = Config.load(path)
    assert back == Config(settings) and back.source == str(path)
    assert path.read_text().startswith('# a test\n')


def test_history_columns_and_npz(tmp_path):
    h = History()
    h.rows = [{'age': 0.1, 'log_teff': 3.76}, {'age': 0.2, 'log_teff': 3.77}]
    assert np.array_equal(h['age'], [0.1, 0.2]) and h.names == ['age', 'log_teff']
    with pytest.raises(KeyError):
        h['radius_typo']
    h.to_npz(tmp_path / 'h.npz')
    assert History.from_npz(tmp_path / 'h.npz').rows == h.rows


def test_history_columns_that_some_steps_lack(tmp_path):
    # A control may return a column on some steps only: NaN on the others, here and through the file of a child run.
    h = History()
    h.rows = [{'age': 1.0, 'alpha': 1.8}, {'age': 2.0}, {'age': 3.0, 'late': 5}]
    h.to_npz(tmp_path / 'h.npz')
    for table in (h, History.from_npz(tmp_path / 'h.npz')):
        assert table.names == ['age', 'alpha', 'late']
        assert np.array_equal(table['alpha'], [1.8, np.nan, np.nan], equal_nan=True)
        assert np.array_equal(table['late'], [np.nan, np.nan, 5.0], equal_nan=True)


def test_a_longer_list_than_the_kind_cards_is_refused():
    settings = {'run': {'n_kind_cards': 2}, 'convection': {'mixing_length': [1.7, 1.8, 1.9]}}
    with pytest.raises(ValueError, match='3 values for 2 kind card'):
        cfg.checked_values(Config(settings))
    settings['convection']['mixing_length'] = [1.7, 1.8]
    cfg.checked_values(Config(settings))
    settings['run']['rescale_mass'] = [0.9, 1.0, 1.1]                      # a name of the completed schema's
    with pytest.raises(ValueError, match='rescale_mass: 3 values'):
        cfg.checked_values(Config(settings))


@pytest.mark.parametrize('inherited, shells, wanted', [
    ('', '', None), ('base', '', 'base'), ('base', '5000', 'base'), ('base', '8000', 'base/shells8000'),
    ('base/shells8000', '8000', 'base/shells8000'), ('base/shells8000', '5000', 'base'),
    ('base/shells8000', '', 'base'), ('base/shells8000', '6000', 'base/shells6000')])
def test_each_shell_count_has_its_numba_cache(tmp_path, inherited, shells, wanted):
    # Also for a child process, which inherits the parent's folder.
    env = {k: v for k, v in os.environ.items() if k not in ('NUMBA_CACHE_DIR', 'PYREC_SHELLS')}
    if inherited:
        env['NUMBA_CACHE_DIR'] = str(tmp_path / inherited)
    if shells:
        env['PYREC_SHELLS'] = shells
    env['PYTHONPATH'] = str(Path(cfg.__file__).resolve().parents[1])
    done = subprocess.run([sys.executable, '-c', 'import os, pyrec.support.accel, numba; '
                           'print(os.environ.get("NUMBA_CACHE_DIR"), numba.config.CACHE_DIR)'],
                          env=env, capture_output=True, text=True, check=True)
    folder = str(tmp_path / wanted) if wanted else 'None'
    assert done.stdout.split()[0] == folder
    if wanted:
        assert done.stdout.split()[1] == folder


def test_a_family_of_the_calling_script_is_refused_with_the_reason(tmp_path, monkeypatch):
    import __main__
    from pyrec import runner
    from pyrec.physics.opacity import Opacity

    class Mine(Opacity):
        pass
    Mine.__module__, Mine.__qualname__ = '__main__', 'Mine'
    monkeypatch.setattr(__main__, 'Mine', Mine, raising=False)
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **k: pytest.fail('the child was started'))
    folders = {'YREC_INPUT': '.', 'YREC_START': '.', 'YREC_OUTPUT': str(tmp_path)}
    with pytest.raises(ValueError, match='a file of its own'):
        runner._run_child(Config({}), folders, None, {'families': {'opacity': Mine()}})


def test_a_reused_folder_never_gives_the_earlier_model(tmp_path, monkeypatch):
    from pyrec import runner
    from pyrec.state import State
    (tmp_path / 'pyrec_model').mkdir()
    State(jmax=10).to_npz(tmp_path / 'pyrec_model' / 'state.npz')
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0))
    folders = {'YREC_INPUT': '.', 'YREC_START': '.', 'YREC_OUTPUT': str(tmp_path)}
    assert runner._run_child(Config({}), folders, None) is None


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_run_starts_from_yaml(tmp_path):
    import pyrec
    settings = cfg.from_namelists(ZAMS.with_suffix('.nml1'), ZAMS.with_suffix('.nml2'), changed_only=True)
    settings['run']['models_per_kind_card'] = [2, 1]          # the rescaling, then one evolved model
    settings['unmapped']['lstore'] = False
    model = pyrec.run(settings, tmp_path / 'run', yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels',
                      process='child')
    assert len(model.history) == 3
    assert list(model.history['kind_card']) == [1, 1, 2]
    teff = model.history['log_teff']
    assert np.all(np.isfinite(teff)) and 3.6 < teff[-1] < 3.7     # pre-main sequence
    track = model.files['track']
    assert track.exists() and track.is_relative_to(tmp_path)
    assert (tmp_path / 'run' / 'screen.txt').read_text().count('CONTROL namelist :  (configuration)') == 1
    assert not (tmp_path / 'run' / 'pyrec_start_tree').exists()   # the private start tree is removed
    # The history's step is the next step's (as the .track file's): the step taken is the previous row's.
    age, step = model.history['age'], model.history['step_years']
    assert (age[2] - age[1]) * 1e9 == pytest.approx(step[1], rel=1e-9)


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_run_warns_of_deuterium_that_nothing_uses_up(tmp_path, recwarn):
    """Without extended_cno (LEXCOM), YREC burns the starting model's deuterium without using it up."""
    import pyrec
    from pyrec.driver import warn_of_unspent_deuterium
    settings = cfg.from_namelists(ZAMS.with_suffix('.nml1'), ZAMS.with_suffix('.nml2'), changed_only=True)
    settings['run']['models_per_kind_card'] = [2, 1]
    settings['unmapped']['lstore'] = False
    settings['unmapped']['ffirst'] = '{YREC_START}/dbl/m1000gs98z018804_Dbl.first'
    where = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    assert settings['network'].pop('extended_cno') is True
    with pytest.warns(UserWarning, match='never used up'):
        model = pyrec.run(settings, tmp_path / 'off', **where)
    assert model.state.composition[12, 1] > 1e-6
    assert 'never used up' in (tmp_path / 'off' / 'screen.txt').read_text()
    recwarn.clear()
    warn_of_unspent_deuterium(model.state.composition[12, 1], True)
    warn_of_unspent_deuterium(0.0, False)
    assert not recwarn


def test_unmapped_member_as_a_marked_axis():
    settings = {'run': {'n_kind_cards': 1}, 'unmapped': {'rsclz': {'axis': [[0.0165], [0.02]]}, 'lstore': True,
                                                          'descrip': ['a', 'b']}}
    config = Config(settings)
    assert config.axes() == [('unmapped', 'rsclz', [[0.0165], [0.02]])]
    points = config.expand()
    assert [p.settings['unmapped']['rsclz'] for p in points] == [[0.0165], [0.02]]
    assert all(p.settings['unmapped']['descrip'] == ['a', 'b'] and not p.is_grid() for p in points)
    assert not Config({'unmapped': {'rsclz': [[0.0165], [0.02]]}}).is_grid()   # unmarked: a value, as read


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_grid_of_case_runs_in_parallel_over_an_unmapped_member(tmp_path):
    """A grid over an unmapped member (LSTORE: the .store file written or not), its two points run at once:
    each point's run in its own folder, the same history on both (LSTORE changes no physics), and the .store
    file written only where LSTORE is on (empty on the other)."""
    import pyrec
    from pyrec.grid import Grid
    settings = cfg.from_namelists(ZAMS.with_suffix('.nml1'), ZAMS.with_suffix('.nml2'), changed_only=True)
    settings['run']['models_per_kind_card'] = [2, 1]
    settings['unmapped']['lstore'] = {'axis': [False, True]}
    grid = pyrec.run(settings, tmp_path / 'grid', yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels',
                     processes=2)
    assert isinstance(grid, Grid) and len(grid.models) == 2
    assert [p[('unmapped', 'lstore')] for p in grid.points] == [False, True]
    a, b = grid.models
    assert a.output == tmp_path / 'grid' / 'point_000' and b.output == tmp_path / 'grid' / 'point_001'
    assert a.history.rows == b.history.rows and len(a.history) == 3
    size = [Path(m.files['store']).stat().st_size if Path(m.files['store']).exists() else 0 for m in grid.models]
    assert size[0] == 0 and size[1] > 0          # YREC opens the .store file either way; it writes it with LSTORE


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_grid_run_drives_case_runs_through_a_launcher_and_keeps_a_failed_point(tmp_path):
    """Grid.run on a grid of case runs, three points at once, each started through a launcher (a script that
    leaves a line in a file and runs the command after it): two run, and the one whose opacity table
    does not exist fails alone, its error kept."""
    from pyrec.grid import CaseRun, Grid, case_runs
    from pyrec.model import Outcome
    settings = cfg.from_namelists(ZAMS.with_suffix('.nml1'), ZAMS.with_suffix('.nml2'), changed_only=True)
    settings['run']['models_per_kind_card'] = [2, 1]
    config = Config(settings)
    table = config.get('opacity', 'interior_table')
    config.settings['opacity']['interior_table'] = [table, str(tmp_path / 'no-such-table'), table]
    launcher = tmp_path / 'launcher'
    launcher.write_text(f'#!/bin/sh\necho started >> "{tmp_path}/started"\nexec "$@"\n')
    launcher.chmod(0o755)
    grid = Grid(config, None, make_model=case_runs(tmp_path / 'grid', 'point', yrec_input=YREC / 'input',
                                                   yrec_start=YREC / 'startmodels', launcher=[str(launcher)]))
    assert all(isinstance(m, CaseRun) for m in grid.models)
    assert grid.run(processes=3, on_error='keep') == [Outcome.END, None, Outcome.END], grid.errors
    assert (tmp_path / 'started').read_text() == 'started\n' * 3
    assert list(grid.errors) == [1] and isinstance(grid.errors[1], RuntimeError)
    assert len(grid.models[0].history) == 3 and grid.models[0].history.rows == grid.models[2].history.rows
    assert grid.models[1].history is None
    assert (tmp_path / 'grid' / 'point_002').is_dir()


def test_run_points_raises_the_first_error_after_every_point():
    from pyrec.runner import run_points
    seen = []

    def one(i):
        seen.append(i)
        if i in (1, 2):
            raise RuntimeError(f'point {i}')
        return i
    with pytest.raises(RuntimeError, match='point 1'):
        run_points(one, 4, 2)
    assert sorted(seen) == [0, 1, 2, 3]
    assert run_points(one, 4, 2, 'keep')[0] == [0, None, None, 3]
    with pytest.raises(ValueError):
        run_points(one, 4, 2, 'ignore')


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_grid_calibrate_on_case_runs(tmp_path):
    """Grid.calibrate with whole case runs (case_runs): the ZAMS case cut to five models, the evolving card's mixing
    length found again from the log Teff that a run at 1.9 gives, starting from 1.7."""
    import pyrec
    from pyrec.grid import Grid, case_runs
    settings = cfg.from_namelists(ZAMS.with_suffix('.nml1'), ZAMS.with_suffix('.nml2'), changed_only=True)
    settings['run']['models_per_kind_card'] = [2, 3]
    settings['unmapped']['lstore'] = False
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels')
    truth = copy.deepcopy(settings)
    truth['convection']['mixing_length'] = [truth['convection']['mixing_length'][0], 1.9]
    target = float(pyrec.run(truth, tmp_path / 'truth', process='child', **opts).history['log_teff'][-1])
    start = copy.deepcopy(settings)
    start['convection']['mixing_length'] = [start['convection']['mixing_length'][0], 1.7]
    grid = Grid.calibrate(Config(start), None, [('convection', 'mixing_length', 1)],
                          lambda m: (m.history['log_teff'][-1],), (target,), 1e-6, delta=0.05, max_tries=8,
                          make_model=case_runs(tmp_path / 'cal', **opts))
    assert grid.calibrated is not None, [p for p in grid.points]
    assert grid.points[-1][('convection', 'mixing_length', 1)] == pytest.approx(1.9, abs=2e-3)
    assert (tmp_path / 'cal' / 'try_000').is_dir()


_SETUP_SCRIPT = '''
import sys, json
import numpy as np
from pyrec import config as cfg
import pyrec
from pyrec.physics.opacity import Opacity
stem, out, start = sys.argv[1:4]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
pyrec.setup(settings, output=out, yrec_start=start)
result = Opacity()(np.array([-6.0 + 3.0 * 2.0, 0.0]), np.array([8.0, 8.0]), 0.7, 0.02)
print(json.dumps({'log_kappa': [float(v) for v in result.log_kappa]}))
'''


def _op17_entry(path, x, z, log_t, log_r):
    """log kappa of an OPAL-format table file at a node (the table of composition X, Z; the row log T; the column
    log R), read from the text."""
    lines = Path(path).read_text().splitlines()
    starts = [k for k, ln in enumerate(lines) if ln.lstrip().startswith('TABLE #')]
    for k in [k for k in starts if k > starts[0] + 200]:
        comp = {p.split('=')[0]: float(p.split('=')[1]) for p in lines[k].split() if p[:2] in ('X=', 'Z=')}
        if abs(comp['X'] - x) > 1e-6 or abs(comp['Z'] - z) > 1e-6:
            continue
        j = k + 1
        while not lines[j].lstrip().startswith('logT'):
            j += 1
        columns = [float(v) for v in lines[j].split()[1:]]
        for row in lines[j + 1:]:
            vals = row.split()
            if vals and vals[0].replace('.', '', 1).isdigit() and float(vals[0]) == log_t:
                return float(vals[1 + columns.index(log_r)])
    raise KeyError((x, z, log_t, log_r))


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_setup_loads_the_tables_for_an_evaluation_outside_a_run(tmp_path):
    """pyrec.setup in a new process (the ZAMS case's settings), then YREC's opacity evaluated on its own at
    log T = 8.0, log R = -6.0 (rho = 1 g/cm^3), X = 0.7, Z = 0.02: the OPAL table's entry there (GS98.OP17, the
    table of X = 0.7, Z = 0.02), to 1e-3 dex, since the point is a node of the table's grid and neither the molecular
    nor the conductive opacity reaches it."""
    import json
    import subprocess
    import sys
    script = tmp_path / 'setup_probe.py'
    script.write_text(_SETUP_SCRIPT)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env['YREC_INPUT'] = str(YREC / 'input')
    command = [sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC / 'startmodels')]
    done = subprocess.run(command, env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])['log_kappa'][0]
    table = YREC / 'input' / 'opacity' / 'atomic' / 'legacy' / 'opal95' / 'GS98.OP17'
    assert got == pytest.approx(_op17_entry(table, 0.7, 0.02, 8.0, -6.0), abs=1e-3)


def _zams_cut(models_evolved):
    settings = cfg.from_namelists(ZAMS.with_suffix('.nml1'), ZAMS.with_suffix('.nml2'), changed_only=True)
    settings['run']['models_per_kind_card'] = [2, models_evolved]
    settings['unmapped']['lstore'] = False
    return settings


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_case_run_with_a_users_family(tmp_path):
    """A case run with a user's opacity family (pyrec.user_families.ScaledOpacity) in a child process: a factor of 1
    gives the default's run to the last bit (history and .track), a factor of 1.5 another star."""
    import pyrec
    from pyrec.user_families import ScaledOpacity
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    default = pyrec.run(_zams_cut(3), tmp_path / 'default', **opts)
    same = pyrec.run(_zams_cut(3), tmp_path / 'same', families={'opacity': ScaledOpacity(1.0)}, **opts)
    other = pyrec.run(_zams_cut(3), tmp_path / 'other', families={'opacity': ScaledOpacity(1.5)}, **opts)
    assert same.history.rows == default.history.rows
    assert Path(same.files['track']).read_bytes() == Path(default.files['track']).read_bytes()
    assert other.history['log_teff'][-1] != default.history['log_teff'][-1]
    with pytest.raises(ValueError):
        pyrec.run(_zams_cut(1), tmp_path / 'bad', families={'opacty': ScaledOpacity(1.0)}, process='child',
                  yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels')


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_case_run_with_a_users_control_stop_and_hook(tmp_path):
    """A control that swaps the opacity at a model (the chains generated anew mid-run), a stop, and a hook, in one
    case run: the rows before the swap are the default run's, those from it on differ, the run ends at the stop's
    model, and every row carries the hook's column."""
    import pyrec
    from pyrec.user_families import MarkRows, ScaledOpacity, StopAtModel, SwapFamilyAt
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    default = pyrec.run(_zams_cut(6), tmp_path / 'default', **opts)
    first = int(default.history['model_number'][0])
    swap, stop = first + 4, first + 6
    model = pyrec.run(_zams_cut(10), tmp_path / 'user', controls=[SwapFamilyAt(swap, 'opacity', ScaledOpacity(1.5))],
                      stops=[StopAtModel(stop)], hooks=[MarkRows('hooked', 1)], **opts)
    numbers = model.history['model_number']
    assert numbers[-1] == stop and list(model.history['hooked']) == [1] * len(numbers)
    before = [i for i, n in enumerate(numbers) if n < swap]
    assert before and all(model.history['log_teff'][i] == default.history['log_teff'][i] for i in before)
    assert model.history['log_teff'][-1] != default.history['log_teff'][len(numbers) - 1]


@pytest.mark.skipif(not (YREC / 'testsuite').is_dir(), reason='YREC clone not found (set YREC)')
def test_starting_cno_mixture_as_settings_and_axes():
    """The starting model's CNO mixture (ISETMIX, AMIX, FRAC_C, FRAC_N, FRAC_O) is the network group's, and a list
    of carbon fractions makes a grid whose points each set FRAC_C."""
    stem = YREC / 'testsuite' / 'Test_solarAAG21_dif'
    c = cfg.from_namelists(stem.with_suffix('.nml1'), stem.with_suffix('.nml2'))
    assert {'set_cno_mixture', 'cno_mixture', 'cno_carbon', 'cno_nitrogen', 'cno_oxygen'} <= set(c['network'])
    assert not {'isetmix', 'amix', 'frac_c', 'frac_n', 'frac_o'} & set(c['unmapped'])
    c['network'].update(set_cno_mixture=1, cno_mixture='CUS', cno_carbon=[0.15, 0.2])
    grid = Config(c)
    assert grid.axes() == [('network', 'cno_carbon', [0.15, 0.2])]
    points = grid.expand()
    values = [{name.lower(): v for _, name, v in cfg.checked_values(p)} for p in points]
    assert [v['frac_c'] for v in values] == [0.15, 0.2] and all(v['amix'] == 'CUS' for v in values)


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_case_run_with_opals_interior_table(tmp_path):
    """The opacity group's interior_table (FLIV95): OPAL's GS98 table in place of OP's runs, to another star."""
    import pyrec
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    op = _zams_cut(3)
    assert op['opacity']['interior_table'].endswith('op05/GS98.OP17')
    opal = _zams_cut(3)
    opal['opacity']['interior_table'] = '{YREC_INPUT}/opacity/atomic/opal/GS98hz'
    a = pyrec.run(op, tmp_path / 'op', **opts)
    b = pyrec.run(opal, tmp_path / 'opal', **opts)
    assert len(b.history['log_teff']) == len(a.history['log_teff'])
    assert b.history['log_teff'][-1] != a.history['log_teff'][-1]


_RECORDER_MODULE = '''
import numpy as np
from pyrec.physics.opacity import Opacity
from pyrec.support import accel

_default_point = Opacity.point          # the default's kernel, by a module-level name (the chains copy the globals)


class Recorder(Opacity):
    """YREC's opacity, recording what reaches its kernel: calls whose composition's X or Z is not the call's x or z,
    the largest C12 seen, the largest C12 seen below log T = 4.5 (the envelope and atmosphere), and the calls."""

    def __init__(self):
        super().__init__()
        self.rec = np.zeros(4)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        d, rec = data
        if composition[1] != x or composition[3] != z:
            rec[0] += 1.0
        rec[1] = max(rec[1], composition[5])
        if log_temperature < 4.5:
            rec[2] = max(rec[2], composition[5])
        rec[3] += 1.0
        return _default_point(log_density, log_temperature, x, z, composition, ionization, d)

    def kernel_args(self):
        return (super().kernel_args(), self.rec)

    def kernel_args_out(self, data):
        super().kernel_args_out(data[0])
'''

_RECORDER_SCRIPT = '''
import sys, json
import pyrec
from pyrec import config as cfg
from opacity_recorder import Recorder

stem, out, start, inputs = sys.argv[1:5]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
settings['run']['models_per_kind_card'] = [2, 3]
settings['unmapped']['lstore'] = False
family = Recorder()
model = pyrec.run(settings, out, yrec_input=inputs, yrec_start=start, process='here', families={'opacity': family})
print(json.dumps({'rec': [float(v) for v in family.rec], 'track': str(model.files['track'])}))
'''


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_opacity_takes_the_full_composition(tmp_path):
    """An opacity family's kernel gets the point's composition (HCOMP's column; in the envelope and atmosphere, X and
    Z with the surface point's other species): every call's composition holds its X and Z, C12 arrives in the
    interior and below log T = 4.5, and passing it changes no bit of the run (the .track of a family that records
    it and returns YREC's opacity is the default run's)."""
    import json
    import subprocess
    import sys
    import pyrec
    script = tmp_path / 'recorder.py'
    script.write_text(_RECORDER_SCRIPT)
    (tmp_path / 'opacity_recorder.py').write_text(_RECORDER_MODULE)      # a kernel must be importable by name
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    command = [sys.executable, str(script), str(ZAMS), str(tmp_path / 'rec'), str(YREC / 'startmodels'),
               str(YREC / 'input')]
    done = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    mismatched, c12, c12_envelope, calls = got['rec']
    assert calls > 1000 and mismatched == 0
    assert 1e-4 < c12 < 1e-2 and 1e-4 < c12_envelope < 1e-2
    default = pyrec.run(_zams_cut(3), tmp_path / 'default', yrec_input=YREC / 'input',
                        yrec_start=YREC / 'startmodels', process='child')
    assert Path(got['track']).read_bytes() == Path(default.files['track']).read_bytes()


def test_which_opacity_families_take_every_point(monkeypatch):
    """The chains send every point to a family's kernel unless it keeps the default's `serves` (YREC's test)."""
    from pyrec.physics import OpacityBase
    from pyrec.physics.opacity import Opacity
    from pyrec.support import hook
    from pyrec.user_families import ScaledOpacity

    class OwnServes(Opacity):
        def serves(self, log_temperature, x, z):
            return True

    class FromBase(OpacityBase):
        pass

    for family, everywhere in ((Opacity(), False), (ScaledOpacity(2.0), False), (hook.PyrecOpacity(), False),
                               (OwnServes(), True), (FromBase(), True)):
        monkeypatch.setitem(hook._installed, 'opacity', family)
        assert hook.opacity_everywhere() is everywhere


def test_envelope_composition_takes_the_surface_species():
    from pyrec.support import hook
    comp = np.zeros((16, 5))
    comp[:, 4] = np.arange(16) * 1e-3
    saved = hook._surface.copy()
    try:
        hook.set_surface(comp, 4)
        env = hook.envelope_composition(0.7, 0.02)
        assert env[1] == 0.7 and env[2] == 1.0 - 0.7 - 0.02 and env[3] == 0.02
        assert list(env[4:]) == list(comp[4:, 4])
    finally:
        hook._surface[:] = saved


def test_envelope_composition_follows_the_shell_count_of_a_run():
    # In a run: main.f's arrays before the models, the State's surface point during them (the rezoner changes its
    # shell count, not main.f's M), and a starting model just read before main.f has its M.
    from types import SimpleNamespace
    from pyrec.state import State
    from pyrec.support import hook
    s = State(jmax=20)
    s.composition[5, 1:21] = np.arange(1, 21) * 1e-3                    # C12 tells the shell
    ps = SimpleNamespace(hcomp=s.composition, m=10)
    s.n_shells = 10
    saved = hook._surface.copy(), hook._source, hook._start

    def shell():
        return round(hook.envelope_composition(0.7, 0.02)[5] / 1e-3)
    try:
        hook.surface_from(ps)
        assert shell() == 10
        hook.surface_from_state(s)
        s.n_shells = 7                                                  # rezoned within a stage
        assert shell() == 7
        s.n_shells = 13
        assert shell() == 13
        hook.surface_from(ps)
        hook.set_surface(s.composition, 4)                              # starin, with main.f's M still 10
        assert shell() == 4
        ps.m = 5
        assert shell() == 5
        hook.surface_from(None)
        hook.surface_from_state(s)                                      # no run: the last copy
        assert shell() == 4
    finally:
        hook._surface[:], hook._source, hook._start = saved



_FIRST_ENVELOPE_SCRIPT = '''
import sys, json
import pyrec
from pyrec import config as cfg
from pyrec.support import hook
stem, out, yrec_input, start = sys.argv[1:5]
smallest = []
surface_now = hook._surface_now


def recording():
    """The hook's surface composition, as the envelope's calls and the chains read it; the smallest sum of the
    species beyond X, Y, and Z kept."""
    r = surface_now()
    total = float(r[4:].sum())
    if not smallest or total < smallest[0]:
        smallest[:] = [total]
    return r


hook._surface_now = recording
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
settings['run']['models_per_kind_card'] = [2, 1]
settings['unmapped']['lstore'] = False
try:
    pyrec.run(settings, out, yrec_input=yrec_input, yrec_start=start)
finally:
    with open(out + '.json', 'w') as f:
        json.dump({'smallest': smallest[0] if smallest else None}, f)
'''


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_the_first_envelope_call_takes_the_starting_models_surface(tmp_path):
    """Every read of the surface composition the envelope takes for the species beyond X, Y, and Z
    (pyrec.support.hook._surface_now: the envelope's opacity calls and the chains' EOS work arrays) finds the model's
    surface, not the zeros the hook holds before a Model's stage loads the State: STARIN's own envelope (GETTAU,
    before main.f has the model's M) included. The ZAMS case's starting model holds He3, C12, N14, and O16 at its
    surface."""
    import json
    import subprocess
    import sys
    script = tmp_path / 'first_envelope.py'
    script.write_text(_FIRST_ENVELOPE_SCRIPT)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    out = tmp_path / 'out'
    command = [sys.executable, str(script), str(ZAMS), str(out), str(YREC / 'input'), str(YREC / 'startmodels')]
    done = subprocess.run(command, env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    smallest = json.loads(Path(str(out) + '.json').read_text())['smallest']
    assert smallest is not None and smallest > 1e-4, smallest


GIANT = YREC / 'testsuite' / 'Test_m1p0feh+0p0GS98_base_HeIgnite'
# The history's columns for the red giant branch, under the .track file's names (wrtout.f writes both).
GIANT_COLUMNS = {'log_g': 'Log_g', 'surface_c12': 'C12_sur', 'surface_c13': 'C13_sur', 'surface_n14': 'N14_sur',
                 'surface_li7': 'Li7_sur', 'he_core_mass': 'MHshell_mid', 'h_shell_base_mass': 'MHshell_base'}


def _track_columns(path):
    """A .track file (ITRVER = 0) as {column: array}, from its 'Step' header line."""
    names, rows = None, []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if s.startswith('Step'):
            names = s.split()
        elif s and not s.startswith('#') and names:
            rows.append([float(v) for v in s.split()[:len(names)]])
    return {name: np.array([r[j] for r in rows]) for j, name in enumerate(names)}


@pytest.mark.skipif(not GIANT.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_history_rows_for_the_red_giant_branch(tmp_path):
    """The giant's columns of the history (log g, the surface's C12, C13, N14, and Li7, the helium core's mass)
    against the .track file that the same run writes, over five models from the TAMS: the .track rounds to nine
    significant digits (FORMAT 1499, E17.8), so each value agrees to that."""
    import pyrec
    settings = cfg.from_namelists(GIANT.with_suffix('.nml1'), GIANT.with_suffix('.nml2'), changed_only=True)
    settings['run']['models_per_kind_card'] = [5]
    settings['unmapped']['lstore'] = False
    model = pyrec.run(settings, tmp_path / 'run', yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels',
                      process='child')
    track = _track_columns(model.files['track'])
    assert np.array_equal(track['Step'], model.history['model_number'])
    assert model.history['he_core_mass'][-1] > 0.1          # a giant with a helium core and an H-burning shell
    for name, column in GIANT_COLUMNS.items():
        np.testing.assert_allclose(model.history[name], track[column], rtol=1e-8, atol=1e-30, err_msg=name)
    base = model.history['envelope_base_mass']                      # the .track gives the convective envelope's mass
    assert np.all((base > 0.0) & (base < 1.0))
    # wrtout.f takes it from HSTOT, which this starting model holds 5e-5 below its mass label (no mass is lost here).
    total = 10.0 ** model.state.log_total_mass / 1.9891e33
    np.testing.assert_allclose(total - base, track['Mco_env'], rtol=0.0, atol=2e-9)


# --- Values, files, and the process's state ------------------------------------------------------------------------


def test_values_checked_against_the_members_types():
    from pyrec._translated.io import parmin
    owners = _snapshot()
    parmin.apply_settings([('nml', 'lrot', 'T'), ('nml', 'lmdot', '.true.'), ('nml', 'ldify', 'F'),
                           ('nml', 'lsemic', '.false.'), ('nml', 'dmdt0', '1d-12'), ('nml', 'wmax', '1e-5'),
                           ('nml', 'niter2', 20.0), ('nml', 'endage', np.array([1.0, 2.0]))], owners)
    nml = owners['nml']
    assert nml.lrot is True and nml.lmdot is True and nml.ldify is False and nml.lsemic is False
    assert nml.dmdt0 == 1e-12 and nml.wmax == 1e-5 and nml.niter2 == 20 and nml.endage[2] == 2.0
    bad = [('nml', 'lrot', 1), ('nml', 'lrot', 'yes'), ('nml', 'lrot', None), ('loc', 'ffirst', None),
           ('nml', 'endage', [None, 4.57e9]), ('nml', 'kindrn', [3.5]), ('nml', 'niter2', 3.7),
           ('nml', 'niter2', True), ('nml', 'anewcp', False), ('loc', 'descrip', 'AB'),
           ('loc', 'descrip', ['a', 'b', 'c']), ('nml', 'endage', 4.57e9), ('nml', 'htoler', [[[1.0]]]),
           ('nml', 'cmixla', [1.8] * 60)]
    for where, name, value in bad:
        if (where, name) not in cfg.defaults():
            where = next(w for w, n in cfg.defaults() if n == name)
        before = copy.deepcopy(getattr(owners[where], name))
        with pytest.raises(ValueError, match=name):
            parmin.apply_settings([('nml', 'niter3', 7), (where, name, value)], owners)
        assert _equal(getattr(owners[where], name), before) and nml.niter3 != 7   # nothing stored
    with pytest.raises(ValueError, match=r'rotation\.enabled'):     # the error names the configuration's key
        cfg.checked_values(Config({'rotation': {'enabled': 'yes'}}))
    with pytest.raises(ValueError, match=r'run\.retry_failed_step'):
        cfg.checked_values(Config({'run': {'retry_failed_step': 'F'}}))


@pytest.fixture
def stand_in(monkeypatch):
    """The translated main replaced by a stand-in that records the process's state and may write a file or fail."""

    import pyrec._translated.control.main
    from pyrec.support import hook as families
    from pyrec._translated.io import parmin
    from pyrec import driver
    seen, act = {}, {}

    def fake_main():
        seen.update(cwd=os.getcwd(), env={v: os.environ.get(v) for v in ('YREC_START', 'YREC_OUTPUT')},
                    settings=parmin.settings, config=driver.RUN_CONFIG)
        if 'write' in act:
            path = Path(os.environ['YREC_START']) / act['write']
            path.write_text('written by the run')
        if 'fail' in act:
            raise act['fail']

    monkeypatch.setattr(pyrec._translated.control.main, 'main', fake_main)
    monkeypatch.setattr(pyrec._translated.control.main, 'started', False)
    monkeypatch.setattr(families, 'driver', lambda: SimpleNamespace(model=SimpleNamespace()))
    return seen, act


def _start(tmp_path):
    start = tmp_path / 'models'
    (start / 'dbl').mkdir(parents=True)
    (start / 'dbl' / 'm.first').write_text('a starting model')
    (start / 'tams').mkdir()
    (start / 'tams' / 'm.last').write_text('the shared copy')
    return start


def test_a_stop_without_a_status_raises_but_the_runs_end_does_not(tmp_path, stand_in, monkeypatch):
    """YREC's STOP for a star below the Allard table has no exit status: the run raises, naming the routine. The run's
    own end is a STOP without a status too (main_summary), and returns the Model."""
    import pyrec
    from pyrec._translated.atmosphere import alsurfp
    from pyrec._translated.control import main
    start = _start(tmp_path)
    options = dict(yrec_input=tmp_path, yrec_start=start, screen=None, process='here')
    settings = {'unmapped': {'ffirst': '{YREC_START}/dbl/m.first'}}
    monkeypatch.setattr(main, 'main', alsurfp._error_exit)
    with pytest.raises(RuntimeError, match='stopped the run in alsurfp'):
        pyrec.run(settings, tmp_path / 'cut', **options)
    end = {'__name__': main.__name__}
    exec('def summary():\n    raise SystemExit', end)
    monkeypatch.setattr(main, 'main', end['summary'])
    assert pyrec.run(settings, tmp_path / 'whole', **options) is not None


def test_private_start_tree_is_the_runners_own(tmp_path, stand_in):
    import pyrec
    seen, act = stand_in
    start, out = _start(tmp_path), tmp_path / 'out'
    (out / 'start').mkdir(parents=True)
    (out / 'start' / 'keep.txt').write_text('the user\'s')
    settings = {'unmapped': {'flast': '{YREC_START}/tams/m.last', 'ffirst': '{YREC_START}/dbl/m.first'}}
    act['write'] = 'tams/m.last'
    model = pyrec.run(settings, out, yrec_input=tmp_path, yrec_start=start, screen=None, process='here')
    assert (out / 'start' / 'keep.txt').read_text() == 'the user\'s'           # a folder of the user's: untouched
    assert seen['env']['YREC_START'] == str(out / 'pyrec_start_tree') and not (out / 'pyrec_start_tree').exists()
    assert (start / 'tams' / 'm.last').read_text() == 'the shared copy'       # the shared models: not written
    # The file the run wrote into the tree: kept in the output folder, and model.files names it.
    assert model.files['last'] == (out / 'tams' / 'm.last').resolve()
    assert model.files['last'].read_text() == 'written by the run'
    # A folder of the tree's name that the runner did not make is refused, and left as it is.
    (out / 'pyrec_start_tree').mkdir()
    with pytest.raises(FileExistsError):
        pyrec.run(settings, out, yrec_input=tmp_path, yrec_start=start, screen=None, process='here')
    assert (out / 'pyrec_start_tree').is_dir()
    # The starting models inside the output folder, or the output folder inside them: refused.
    with pytest.raises(ValueError, match='overlap'):
        pyrec.run(settings, start, yrec_input=tmp_path, yrec_start=start, screen=None, process='here')
    with pytest.raises(ValueError, match='overlap'):
        pyrec.run(settings, tmp_path, yrec_input=tmp_path, yrec_start=tmp_path / 'pyrec_start_tree',
                  screen=None, process='here')
    assert (start / 'dbl' / 'm.first').exists()


def test_process_state_restored_after_a_failure(tmp_path, stand_in):
    import pyrec
    import pyrec._translated.control.main
    from pyrec._translated.io import parmin
    from pyrec import driver, runner
    seen, act = stand_in
    start, out = _start(tmp_path), tmp_path / 'out'
    cwd, env = os.getcwd(), {v: os.environ.get(v) for v in ('YREC_INPUT', 'YREC_START', 'YREC_OUTPUT')}

    def unchanged():
        assert os.getcwd() == cwd and {v: os.environ.get(v) for v in env} == env
        assert parmin.settings is None and driver.RUN_CONFIG is None and not runner.ran()
        assert not (out / 'pyrec_start_tree').exists()

    with pytest.raises(FileNotFoundError):         # the screen's folder does not exist
        pyrec.run({}, out, yrec_input=tmp_path, yrec_start=start, screen='logs/screen.txt', process='here')
    unchanged()
    act['fail'] = ZeroDivisionError('inside the run')
    with pytest.raises(ZeroDivisionError):
        pyrec.run({}, out, yrec_input=tmp_path, yrec_start=start, screen=None, process='here')
    unchanged()
    with pytest.raises(ValueError, match='lrot'):  # a wrong value: refused before anything changes
        pyrec.run({'unmapped': {'lrot': 'maybe'}}, out, yrec_input=tmp_path, yrec_start=start, process='here')
    unchanged()


def test_relative_file_names_and_the_runs_configuration(tmp_path, stand_in, monkeypatch):
    import pyrec
    seen, act = stand_in
    start, out, here = _start(tmp_path), tmp_path / 'out', tmp_path / 'caller'
    here.mkdir()
    monkeypatch.chdir(here)
    config = Config({'run': {'retry_failed_step': True},
                     'unmapped': {'ftrack': 'case.track', 'fshort': '{YREC_OUTPUT}/case.short'}})
    model = pyrec.run(config, out, yrec_input=tmp_path, yrec_start=start, screen=None, process='here')
    values = {name: value for _, name, value in seen['settings'][1]}
    assert values['ftrack'] == str(here / 'case.track')                # as python -m pyrec takes it
    assert values['fshort'] == '{YREC_OUTPUT}/case.short'               # placeholders: as given
    assert seen['cwd'] == str(out.resolve())
    assert model.files['track'] == here / 'case.track' and model.files['short'] == out.resolve() / 'case.short'
    # The running Model's configuration: the run's (retry_failed_step reaches Model._stage_structure).
    assert seen['config'] is config and seen['config'].get('run', 'retry_failed_step') is True


def test_driver_model_takes_the_runs_configuration(monkeypatch):
    from pyrec import driver
    config = Config({'run': {'retry_failed_step': True}})
    made = {}
    monkeypatch.setattr(driver, 'Model', lambda c, *a, **k: made.setdefault('m', SimpleNamespace(config=c)))
    monkeypatch.setattr(driver.Physics, 'yrec', staticmethod(lambda: None))
    monkeypatch.setattr(driver.Numerics, 'yrec', staticmethod(lambda: None))
    monkeypatch.setattr(driver, 'yrec_stops', lambda: [])
    monkeypatch.setattr(driver, 'RUN_CONFIG', config)
    assert driver.YRECDriver().model.config is config


def test_a_run_by_pyrec_main_is_seen(monkeypatch, tmp_path):
    import pyrec._translated.control.main
    from pyrec.support import npyio
    from pyrec import runner
    monkeypatch.setattr(pyrec._translated.control.main, 'started', False)
    assert not runner.ran()

    def stop():
        raise RuntimeError('stopped at the start')

    monkeypatch.setattr(npyio, 'io_modes_from_env', stop)
    with pytest.raises(RuntimeError, match='stopped at the start'):
        pyrec._translated.control.main.main()                          # a run started directly, not through pyrec.run
    assert runner.ran()
    with pytest.raises(RuntimeError, match='run a case already'):
        runner.run({}, tmp_path, yrec_input=tmp_path, yrec_start=tmp_path, process='here')


def test_command_names_a_missing_file(tmp_path, monkeypatch, capsys):
    from pyrec.__main__ import main
    monkeypatch.chdir(tmp_path)                 # no yrec8.nml1 here
    for args, name in (([], 'yrec8.nml1'), (['missing.yaml'], 'missing.yaml')):
        with pytest.raises(SystemExit) as e:
            main(args)
        err = capsys.readouterr().err
        assert e.value.code == 1 and f'no such file: {name}' in err and 'YREC_INPUT' in err


def test_check_after_install(tmp_path, monkeypatch, capsys):
    from pyrec import selfcheck
    track = tmp_path / 'a.track'
    track.write_bytes(b'# YREC v202602 (any)\n# header\n 1 2\n 3 4\n')
    digest, rows, last = selfcheck.track_digest(track)
    track.write_bytes(b'# YREC v202602 (other)\n# header\n 1 2\n 3 4\n')
    assert selfcheck.track_digest(track) == (digest, 2, '3 4') and rows == 2 and last == '3 4'
    monkeypatch.delenv('YREC_START', raising=False)
    assert selfcheck.main() == 2 and 'YREC_START' in capsys.readouterr().err
    if not (YREC / 'input').is_dir():
        pytest.skip("YREC's clone not found")
    monkeypatch.setenv('YREC_INPUT', str(YREC / 'input'))
    monkeypatch.setenv('YREC_START', str(YREC / 'startmodels'))
    assert selfcheck.main() == 0, capsys.readouterr().out


def test_numpy_values_and_axes(tmp_path):
    config = Config({'convection': {'mixing_length': [np.float64(1.8)] * 2, 'core_overshoot_alpha': np.float64(0.2)},
                     'run': {'end_age': np.array([0.0, 4.57e9])}, 'paths': {'output': tmp_path}})
    assert type(config.get('convection', 'core_overshoot_alpha')) is float
    back = Config.load(config.save(tmp_path / 'c.yaml'))                # what a run's new process reads
    assert back == config and not back.is_grid()
    grid = Config({'convection': {'core_overshoot_alpha': np.linspace(0.1, 0.3, 3)}})
    assert grid.is_grid() and [c.get('convection', 'core_overshoot_alpha') for c in grid.expand()] == [0.1, 0.2, 0.3]
    from pyrec.config import _depth
    assert _depth(np.zeros(3)) == 1 and _depth((1.0, 2.0)) == 1


def test_paths_group(tmp_path):
    with pytest.raises(KeyError, match='paths.inputs'):
        cfg.namelist_values(Config({'paths': {'inputs': '/x'}}))
    empty = Config({'paths': None, 'solver': None})
    assert empty.get('paths', 'output') is None and cfg.namelist_values(empty) == []
    (tmp_path / 'cases').mkdir()
    path = tmp_path / 'cases' / 'c.yaml'
    path.write_text('paths:\n  output: runs/a\n  start: /abs/start\n  input:\n')
    loaded = Config.load(path)
    assert loaded.get('paths', 'output') == str(tmp_path.resolve() / 'cases' / 'runs' / 'a')
    assert loaded.get('paths', 'start') == '/abs/start' and loaded.get('paths', 'input') is None


def test_a_family_written_from_nothing():
    # pyrec.user_families.KramersOpacity (docs/families.md): the formula, its derivatives, point against plain.
    from pyrec.user_families import KramersOpacity
    fam = KramersOpacity()
    ld, lt = np.array([-2.0, 0.0, 1.5]), np.array([6.0, 6.5, 7.2])
    r = fam(ld, lt, 0.7, 0.02)
    ff = 3.68e22 * 0.98 * 1.7 * 10.0 ** (ld - 3.5 * lt)
    assert np.allclose(r.kappa, 0.34 + ff, rtol=1e-14, atol=0.0)
    h = 1e-6
    up, dn = fam(ld + h, lt, 0.7, 0.02), fam(ld - h, lt, 0.7, 0.02)
    assert np.allclose(r.dlnkappa_dlnrho, (up.log_kappa - dn.log_kappa) / (2 * h), rtol=1e-6)
    up, dn = fam(ld, lt + h, 0.7, 0.02), fam(ld, lt - h, 0.7, 0.02)
    assert np.allclose(r.dlnkappa_dlnt, (up.log_kappa - dn.log_kappa) / (2 * h), rtol=1e-6)
    p = fam.plain(1.5, 7.2, 0.7, 0.02, np.zeros(16), np.zeros(4))
    assert p == (r.kappa[2], r.log_kappa[2], r.dlnkappa_dlnrho[2], r.dlnkappa_dlnt[2])
