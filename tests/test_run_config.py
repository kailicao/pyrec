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
