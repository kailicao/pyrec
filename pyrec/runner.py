"""A run from a configuration: the translated main with the settings from YAML, returning the Model and its history.

`run(config)` runs one case as `python -m pyrec NML1 NML2` does, with the settings taken from the
configuration (a YAML file, a dict, or a Config) instead of the namelist files: they are stored where the
namelist reader would store them (`pyrec._translated.io.parmin.settings`, `parmin.apply_settings`), and the rest of the
run (PARMIN's derived values and checks, the tables, the kind cards, the steps, YREC's output files) is the same
code. The paths to YREC's inputs, starting models, and output come from the arguments, the configuration's
`paths`, or the environment (YREC_INPUT, YREC_START, YREC_OUTPUT), in that order.

The translated modules hold a run's state, so one process runs one case: the first run in a process runs here (its Model
is the running one, bound to the translated code's arrays), and each later one in a new Python process, which saves the
final State and the history in NPZ for this process to load (`process`).

Functions
---------
run : One case from a configuration (or a grid of cases, one per point); its Model.
setup : The tables loaded for an evaluation outside a run (main.f's start alone), in this process.
prepare_start : A private tree of the starting models in the run's folder (as the map site's bugcheck_run.sh makes).
save_written : The files a run wrote into the private tree, copied to the output folder.
remove_start : Remove a private tree the runner made.
ran : Whether this process has started a run.
run_points : The points of a grid, each in a process of its own, several at once.
main : The command line for a YAML file: python -m pyrec CONFIG.yaml [options] (pyrec.__main__).

"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

from pyrec import config as cfg
from pyrec.config import Config
from pyrec.family import PointFailure
from pyrec.history import History

# The private tree of the starting models: a folder of the runner's own in the run's folder, and the marker file
# that shows the runner made it (a folder of that name without the marker is never removed or written).
_TREE = 'pyrec_start_tree'
_MARK = '.made_by_pyrec_runner'

# The file names (namelist members, lower case) a run may write; in the starting models' folder each such file
# is copied into the private tree, so that the run does not write into the shared one.
_WRITTEN = ('flast', 'fstor', 'ftrack', 'fshort', 'fpmod', 'fpenv', 'fpatm', 'fmodpt', 'fsnu', 'fscomp', 'fdebug',
            'fmilne', 'fstch')

# The output files a Model's `files` names (namelist member -> key).
_FILES = {'ftrack': 'track', 'fshort': 'short', 'fstor': 'store', 'flast': 'last', 'fpmod': 'pmod',
          'fpenv': 'penv', 'fpatm': 'patm', 'fsnu': 'snu', 'fmodpt': 'full'}

_PLACEHOLDERS = ('YREC_INPUT', 'YREC_START', 'YREC_OUTPUT')


def ran() -> bool:
    """Whether this process has started a run (the translated main, from here or directly): the translated
    modules then hold its state, so a later run goes to a new process."""

    main_module = sys.modules.get('pyrec._translated.control.main')
    return bool(getattr(main_module, 'started', False))


def _as_config(config: str | Path | dict | Config) -> Config:
    if isinstance(config, Config):
        return config
    if isinstance(config, dict):
        return Config(config)
    return Config.load(config)


def _folders(config: Config, output, yrec_input, yrec_start) -> dict[str, str]:
    """YREC_INPUT, YREC_START, YREC_OUTPUT: the argument, else the configuration's paths, else the environment
    (else, for the output, the current folder)."""

    out = {}
    for var, given, key in (('YREC_INPUT', yrec_input, 'input'), ('YREC_START', yrec_start, 'start'),
                            ('YREC_OUTPUT', output, 'output')):
        value = given or config.get('paths', key) or os.environ.get(var) or (os.getcwd() if key == 'output' else '')
        if not value:
            raise ValueError(f"run: no {key} folder: pass {key if key == 'output' else 'yrec_' + key}=..., set "
                             f"paths.{key} in the configuration, or the environment variable {var}")
        out[var] = str(Path(value).expanduser().resolve())
    return out


def _is_file_member(name: str) -> bool:
    """Whether a namelist member is a file name (a CHARACTER member F...)."""

    return name.startswith('f') and isinstance(cfg.defaults().get(_where(name)), str)


def _where(name: str) -> tuple[str, str] | None:
    from pyrec._translated.io import parmin
    return next(((w, n) for w, n in parmin._CONTROL + parmin._PHYSICS if n == name), None)


def _file_names(config: Config) -> dict[str, str]:
    """The configuration's file names (F... members), unexpanded."""

    return {name: value for _, name, value in cfg.namelist_values(config)
            if isinstance(value, str) and _is_file_member(name)}


def _relative(value: str) -> bool:
    """Whether a file name is relative (neither a placeholder's nor an absolute path; not empty)."""

    value = value.strip()
    return bool(value) and not value.startswith('{') and not os.path.isabs(value)


def _absolute_names(values: list, cwd: str) -> list:
    """The settings with each relative file name taken relative to `cwd`, the folder the run was called from, as a
    run from the namelists (python -m pyrec NML1 NML2) takes it; the run itself works in the output folder."""

    return [(where, name, os.path.join(cwd, value.strip()) if isinstance(value, str) and _is_file_member(name)
             and _relative(value) else value) for where, name, value in values]


def _real_path(value: str, folders: dict[str, str], cwd: str) -> Path:
    """A file name as the run opens it: the placeholder at its start replaced (parmin's expand_value), a relative
    name taken relative to `cwd`."""

    value = value.strip()
    for var in _PLACEHOLDERS:
        if value.startswith('{' + var + '}'):
            value = folders[var] + value[len(var) + 2:]
            break
    return Path(cwd, value).resolve()


def _owned(tree: Path) -> bool:
    return tree.is_dir() and not tree.is_symlink() and (tree / _MARK).is_file()


def prepare_start(source: str | Path, folder: str | Path, config: Config) -> Path:
    """A private tree of the starting models: links to `source`'s files in `folder`/pyrec_start_tree, with a real,
    writable copy of each file the case writes there (a name '{YREC_START}/...' other than FFIRST), so that
    no run writes into the shared models (pyrec-map's bugcheck_run.sh).

    The tree is the runner's own (a marker file in it): one left by an earlier run is replaced, while a folder of
    that name that the runner did not make is never touched (FileExistsError). A source inside the tree, or a
    tree inside the source, is refused (ValueError).

    Returns
    -------
    Path
        The tree, to be YREC_START.

    """
    source, tree = Path(source).expanduser().resolve(), Path(folder).expanduser().resolve() / _TREE
    if source == tree or tree in source.parents or source in tree.parents:
        raise ValueError(f"run: the private start tree {tree} and the starting models' folder {source} overlap; "
                         "choose an output folder outside the starting models (or private_start=False)")
    if not source.is_dir():
        raise FileNotFoundError(f"run: the starting models' folder {source} does not exist")
    if tree.exists() or tree.is_symlink():
        if not _owned(tree):
            raise FileExistsError(f"run: {tree} exists and was not made by pyrec's runner; it is left as it is "
                                  "(move it, or choose another output folder)")
        remove_start(tree)
    shutil.copytree(source, tree, symlinks=False, copy_function=os.symlink)
    (tree / _MARK).write_text("A private tree of the starting models, made by pyrec.runner; removed after "
                              "the run.\n")
    for name, value in _file_names(config).items():
        if name in _WRITTEN and name != 'ffirst' and value.startswith('{YREC_START}/'):
            path = tree / value[len('{YREC_START}/'):]
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                target = path.resolve()
                path.unlink()
                shutil.copyfile(target, path)
    return tree


def save_written(tree: Path, output: Path) -> dict[str, Path]:
    """The files a run wrote into its private start tree (each real file there: the copies `prepare_start` made
    and any new file), copied to the same place under the output folder, so that they outlive the tree.

    Returns
    -------
    dict
        {path relative to the tree: its copy}.

    """
    out = {}
    for path in sorted(tree.rglob('*')):
        if path.is_symlink() or not path.is_file() or path == tree / _MARK:
            continue
        rel = path.relative_to(tree)
        dest = output / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink():
            dest.unlink()
        shutil.copyfile(path, dest)
        out[str(rel)] = dest
    return out


def remove_start(tree: Path) -> None:
    """Remove a private start tree, only if the runner made it (links are removed, never their targets)."""

    if _owned(tree):
        shutil.rmtree(tree)


def _model_files(config: Config, folders: dict[str, str], cwd: str, tree: Path | None,
                 output: Path) -> dict[str, Path]:
    """The output files a Model names, as absolute paths; a file written into the private start tree as its copy
    in the output folder (`save_written`)."""

    out = {}
    for name, value in _file_names(config).items():
        if name in _FILES:
            if tree is not None and value.strip().startswith('{YREC_START}/'):
                out[_FILES[name]] = (output / value.strip()[len('{YREC_START}/'):]).resolve()
            else:
                out[_FILES[name]] = _real_path(value, folders, cwd)
    return out


def _run_here(config: Config, values: list, folders: dict[str, str], screen, extras: dict | None = None) -> object:
    """The translated main with the configuration's settings, in this process; returns the run's Model (the one
    pyrec.driver.YRECDriver runs every kind card with).

    The process's state (the working folder, YREC_INPUT/START/OUTPUT, parmin.settings, the driver's
    configuration) is changed only inside try/finally, so that it is restored whatever happens."""

    from pyrec.support import hook as families
    from pyrec._translated.io import iounits_mod, parmin
    from pyrec import driver
    cfg.defaults()                       # the defaults, before the run changes the modules
    label = config.source or '(configuration)'
    cwd = os.getcwd()
    values = _absolute_names(values, cwd)
    saved_env = {var: os.environ.get(var) for var in folders}
    code, cut_short = 0, None
    try:
        with contextlib.ExitStack() as stack:
            if screen is not None:
                stream = stack.enter_context(open(screen, 'w'))
                stack.enter_context(contextlib.redirect_stdout(stream))
            os.environ.update(folders)
            os.chdir(folders['YREC_OUTPUT'])    # files YREC names without a folder (Csound.dat) go to the run's folder
            parmin.settings = (label, values)
            driver.RUN_CONFIG = config          # the running Model's configuration (run.retry_failed_step)
            driver.RUN_EXTRAS = extras or None  # the user's families, controls, hooks, and stops
            try:
                from pyrec._translated.control.main import main as pyrec_main
                pyrec_main()
            except SystemExit as stop:      # YREC's STOP
                code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
                cut_short = None if code else _stopped_in(stop)
            except PointFailure as failure:     # outside the solver (the burning, the time step), nothing retries it
                raise RuntimeError('run: a family could not evaluate a point outside the solver: '
                                   f'{failure}') from failure
            finally:
                sys.stdout.flush()
                for unit in list(iounits_mod._units):
                    iounits_mod.close(unit)
    finally:
        parmin.settings = None
        driver.RUN_CONFIG = None
        driver.RUN_EXTRAS = None
        os.chdir(cwd)
        for var, value in saved_env.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value
    if code:
        raise RuntimeError(f"run: pyrec stopped with code {code}" + (f" (the screen: {screen}; its last lines: "
                                                                     f"{_last_lines(screen)})" if screen else ''))
    if cut_short:
        raise RuntimeError(f"run: YREC's rules stopped the run in {cut_short}"
                           + (f" (the screen: {screen})" if screen else ''))
    drv = families.driver()
    if drv is None:
        warnings.warn('run: no Model (PYREC_FAMILIES=0, PYREC_MODEL=0, or PYREC_STAGES runs the translated model '
                      'loop, main.step()); '
                      'the output files are written', stacklevel=3)
        return None
    return drv.model


def _last_lines(screen, n: int = 3) -> str:
    """The last lines of the run's screen text that say something, where a STOP's reason is."""
    try:
        lines = [line.strip() for line in Path(screen).read_text(errors='replace').splitlines()]
    except OSError:
        return ''
    return ' / '.join([line for line in lines if line][-n:])


def _stopped_in(stop: SystemExit) -> str | None:
    """The module whose STOP without a status ended the run, or None at the run's own end (main_summary's STOP). Some
    of YREC's stops for a point outside a table carry no status (ALSURFP, T6RINTEOS06)."""
    trace = stop.__traceback__
    while trace is not None and trace.tb_next is not None:
        trace = trace.tb_next
    where = trace.tb_frame.f_globals.get('__name__', '') if trace is not None else ''
    if not where.startswith('pyrec._translated.') or where == 'pyrec._translated.control.main':
        return None
    return where.rsplit('.', 1)[-1]


def _run_child(config: Config, folders: dict[str, str], screen, extras: dict | None = None,
               launcher: list | tuple = ()) -> object:
    """The same run in a new Python process; the final State and the history loaded from its NPZ files. The user's
    families, controls, hooks, and stops go to it by pickle (pyrec_extras.pkl in the run's folder). `launcher`: words
    put before the process's command."""

    from pyrec.model import Model
    from pyrec.state import State
    out = Path(folders['YREC_OUTPUT'])
    out.mkdir(parents=True, exist_ok=True)
    settings = config.copy()
    settings.settings.setdefault('paths', {}).update(
        input=folders['YREC_INPUT'], start=folders['YREC_START'], output=folders['YREC_OUTPUT'])
    path = out / 'pyrec_config.yaml'
    settings.save(path, header=f"The configuration of this run (from {config.source or 'a dict'}).")
    saved = out / 'pyrec_model'
    for name in ('state.npz', 'history.npz'):          # an earlier run's in the same folder, never this one's result
        (saved / name).unlink(missing_ok=True)
    env = dict(os.environ)
    shells = (config.settings.get('run') or {}).get('max_shells')     # given: else the environment's, or 5000
    if shells is not None:
        env['PYREC_SHELLS'] = str(int(shells))     # read by dimensions_mod when the child's modules load
    root = str(Path(__file__).resolve().parents[1])
    env['PYTHONPATH'] = root + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    command = [*map(str, launcher), sys.executable, '-m', 'pyrec', str(path), '--start-as-is', '--save', str(saved),
               '--label', config.source or '(configuration)']
    if extras:
        import pickle
        try:
            payload = pickle.dumps(extras)
        except (pickle.PicklingError, AttributeError, TypeError) as err:
            raise ValueError('run: the families, controls, hooks, or stops cannot go to a child process by pickle '
                             f'({err}); define their classes and functions at the top of a module') from None
        if b'__main__' in payload:
            raise ValueError('run: a family, control, hook, or stop is defined in the script or notebook that calls '
                             'this run, which a child process cannot import; put its class in a file of its own '
                             '(a module on PYTHONPATH) and import it from there')
        (out / 'pyrec_extras.pkl').write_bytes(payload)
        command += ['--extras', str(out / 'pyrec_extras.pkl')]
    with open(screen, 'w') if screen is not None else contextlib.nullcontext() as stream:
        done = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT if stream else None)
    if done.returncode:
        raise RuntimeError(f"run: the run's process stopped with code {done.returncode}"
                           + (f" (the screen: {screen})" if screen else ''))
    if not (saved / 'state.npz').exists():
        return None
    model = Model(config, State.from_npz(saved / 'state.npz'))
    model.history = History.from_npz(saved / 'history.npz')
    return model


def _other_shells(config: Config) -> bool:
    """Whether the configuration's run.max_shells differs from the shells this process's modules were loaded with."""
    shells = (config.settings.get('run') or {}).get('max_shells')
    if shells is None:
        return False
    from pyrec._translated.io import dimensions_mod
    return int(shells) != dimensions_mod.json


def _set_surface_mixture() -> None:
    """The surface's mixture and the tables made for it, as STARIN sets them from the starting model (Fortran lines
    915-962): the Yale EOS's ion sum and Debye-Hueckel terms, the SCV EOS's table, and the opacity's at the surface X.
    Here X and Z are what the first kind card rescales the model to (RSCLX, RSCLZ), else its labels, XENV0A and ZENV0A;
    without a Z, nothing is set."""

    from pyrec._translated.control import runloop_mod
    from pyrec._translated.convection import comp2_mod, comp_mod
    from pyrec._translated.eos import debhu_mod
    from pyrec._translated.eos.setscv import setscv
    from pyrec._translated.io import nmlpar_mod as nml
    from pyrec._translated.io.starin import ATOMWT
    from pyrec._translated.opacity.surfopac import surfopac
    x, z = (float(rescal if rescal > 0.0 else label) for rescal, label in
            ((runloop_mod.rescal[2, 1], nml.xenv0a[1]), (runloop_mod.rescal[3, 1], nml.zenv0a[1])))
    if z <= 0.0:
        return
    v = np.array(nml.vnew[:13], dtype=np.float64)
    v *= z / (v[1:7].sum() + v[8:12].sum())
    v[7], v[12] = x, 1.0 - x - z
    debhu_mod.xxdh, debhu_mod.yydh, debhu_mod.zzdh = x, 1.0 - x - z, z
    debhu_mod.zdh[1:4] = v[6], v[9], v[8]                  # C, N, and O
    v[1:] /= ATOMWT[1:13]
    comp_mod.xenv = comp_mod.xnew = x
    comp_mod.zenv = comp_mod.znew = z
    comp2_mod.yenv = 1.0 - x - z
    comp_mod.amuenv = float(v[1:].sum())
    comp_mod.fxenv[1:] = v[1:] / comp_mod.amuenv
    surfopac(x)
    if nml.lscv:
        setscv()


def setup(config: str | Path | dict | Config, *, yrec_input: str | Path | None = None,
          yrec_start: str | Path | None = None, output: str | Path | None = None,
          screen: str | Path | None = 'setup_screen.txt') -> None:
    """The tables loaded for an evaluation outside a run: main.f's start alone (PARMIN with the configuration's
    settings, then SETUPS, which reads the tables the settings name), in this process, so that the families can be
    evaluated on their own (an opacity on a grid of density and temperature: `Opacity()(log_rho, log_t, x, z)`). The
    surface's mixture, which a run takes from its starting model, is the first kind card's: what it rescales
    the model to (unmapped.rsclx, rsclz), else its labels (run.envelope_x, envelope_z).

    Parameters
    ----------
    config : str, Path, dict, or Config
        The configuration whose tables are wanted (a case's YAML file, say); its starting model is not read.
    yrec_input, yrec_start : str or Path, optional
        YREC's input tables (YREC_INPUT) and starting models (YREC_START), else paths.input, paths.start, or the
        environment. PARMIN opens the starting model as it reads the settings, as in a run, so it must exist; it is
        opened through a private tree of the starting models in `output` (`prepare_start`), removed afterwards, so
        that nothing is written into YREC_START.
    output : str or Path, optional
        A folder for the files the setup opens (YREC_OUTPUT; the .short file the settings name, say), else
        paths.output, the environment's YREC_OUTPUT, or the current folder.
    screen : str or Path or None, optional
        The setup's screen text: a file (relative to `output`), or None for this process's standard output.

    Notes
    -----
    The translated modules then hold the configuration's settings and tables, as a run's do after its setup: like a
    run in this process (`run(process='here')`), it is once per process, and a later run goes to a child
    process (`run`'s default; `process='here'` is refused). The tables are read as a run reads them (PYREC_TABLES_IO:
    binary copies by default).

    """
    config = _as_config(config)
    if ran():
        raise RuntimeError("setup: this process has set up or run a case already (the translated modules hold its "
                           "state); set up in a new process")
    if _other_shells(config):
        raise ValueError("setup: run.max_shells differs from this process's shells; set PYREC_SHELLS before pyrec is "
                         "imported")
    from pyrec._translated.control import main as m
    from pyrec._translated.io import iounits_mod, parmin
    from pyrec.support import npyio
    values = cfg.checked_values(config)
    cfg.defaults()
    cwd = os.getcwd()
    values = _absolute_names(values, cwd)
    folders = _folders(config, output, yrec_input, yrec_start)
    out = Path(folders['YREC_OUTPUT'])
    out.mkdir(parents=True, exist_ok=True)
    saved_env = {var: os.environ.get(var) for var in folders}
    tree = prepare_start(folders['YREC_START'], out, config)
    folders['YREC_START'] = str(tree)
    try:
        with contextlib.ExitStack() as stack:
            if screen is not None:
                stream = stack.enter_context(open(out / screen, 'w'))
                stack.enter_context(contextlib.redirect_stdout(stream))
            os.environ.update(folders)
            os.chdir(out)
            parmin.settings = (config.source or '(configuration)', values)
            m.started = True                     # the modules hold this configuration's state from here on
            tables_io, output_io = npyio.io_modes_from_env()
            npyio.start(tables_io, record=output_io == "npy")
            try:
                m.main_setup(m.MainLocals())
                _set_surface_mixture()
            except SystemExit as stop:           # YREC's STOP (a table that is not there)
                for unit in list(iounits_mod._units):
                    iounits_mod.close(unit)
                where = _stopped_in(stop) if stop.code is None else None
                raise RuntimeError((f"setup: YREC's rules stopped it in {where}" if where
                                    else f"setup: pyrec stopped with code {stop.code}")
                                   + (f" (the screen: {out / screen})" if screen is not None else '')) from None
            finally:
                sys.stdout.flush()
    finally:
        parmin.settings = None
        os.chdir(cwd)
        for var, value in saved_env.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value
        remove_start(tree)


def run_points(one, n_points: int, processes: int, on_error: str = 'raise') -> tuple[list, dict]:
    """one(i) for each point of a grid, `processes` at once (each a child process of its own; the threads here only
    wait on them): the results in the grid's order, None where a point failed, and {i: the error}. A point's failure
    stops no other point; with on_error='raise' the first point's error is raised once all have run."""

    if on_error not in ('raise', 'keep'):
        raise ValueError(f"on_error {on_error!r}: expected 'raise' or 'keep'")
    errors: dict = {}

    def guarded(i: int):
        try:
            return one(i)
        except Exception as err:       # noqa: BLE001 (whatever stops one run, the others go on; raised or kept below)
            errors[i] = err
            return None
    if processes == 1:
        results = [guarded(i) for i in range(n_points)]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, min(processes, n_points))) as pool:
            results = list(pool.map(guarded, range(n_points)))
    if errors and on_error == 'raise':
        first = min(errors)
        errors[first].add_note(f'grid: point {first} ({len(errors)} of {n_points} points failed)')
        raise errors[first]
    return results, dict(sorted(errors.items()))


def run(config: str | Path | dict | Config, output: str | Path | None = None, *, yrec_input: str | Path | None = None,
        yrec_start: str | Path | None = None, private_start: bool = True, screen: str | Path | None = 'screen.txt',
        process: str = 'auto', mode: str = 'product', processes: int = 1, families: dict | None = None,
        controls: list | tuple = (), hooks: list | tuple = (), stops: list | tuple = (),
        launcher: list | tuple = (), on_error: str = 'raise'):
    """One case from a configuration (or one per grid point); its Model, with the run's history.

    Parameters
    ----------
    config : str, Path, dict, or Config
        A YAML file, the settings as a dict ({group: {setting: value}}), or a Config.
    output : str or Path, optional
        The run's folder, YREC_OUTPUT (else the configuration's paths.output, the environment's YREC_OUTPUT,
        or the current folder).
    yrec_input, yrec_start : str or Path, optional
        YREC's input tables (YREC_INPUT) and starting models (YREC_START): else paths.input, paths.start, or
        the environment.
    private_start : bool, optional
        Run from a private tree of the starting models in the run's folder (`prepare_start`, in
        `output`/pyrec_start_tree; removed after the run, the files the run wrote there first copied to the same
        place under `output`), so that the shared models are never written (default). False: YREC_START as given.
    screen : str or Path or None, optional
        The screen's text: a file (relative to the run's folder; default 'screen.txt'), or None for this
        process's standard output.
    process : str, optional
        'here' (this process; once per process), 'child' (a new Python process), or 'auto' (here for the first
        run in a process, then a child).
    mode : str, optional
        How a grid's axes combine ('product' or 'zip'; Config.expand).
    processes : int, optional
        A grid's points run at once (default 1, one after another): each point then runs in a child process of
        its own ('child', whatever `process` says), so that the translated modules' state is never shared; 0 or
        less means one per core the process may use.
    families : dict, optional
        Families in place of YREC's defaults, by name ({'opacity': MyOpacity()}; the names of Physics and
        Numerics): the running Model is made with them, and the compiled chains are generated from them.
    controls, hooks, stops : sequence, optional
        The user's controls (control(model), before each step, after YREC's own), hooks (hook(model, stage) after
        each stage; True pauses, which a case run resumes at once), and stops (stop(model) -> True ends the kind card,
        beside YREC's), on the running Model (pyrec.model).
        In a child process (process='child', a grid's points, `processes`), these are sent by pickle: each object's
        class (and each function) must be importable by name, defined at the top of a module, not in a function
        or in a notebook's cell.
    launcher : sequence of str, optional
        Words put before the command of each child process: a program that runs the command after it, such as one that
        waits for a free core or sets a limit (`['nice', '-n', '5']`). With a launcher every run is a child process.
    on_error : str, optional
        What a grid does with a point whose run stops with an error, once every point has run: 'raise' (default) that
        error, or 'keep' the grid, with None in the point's place in `models` and the error in `errors`.

    Returns
    -------
    Model, or Grid
        The Model after the run: `model.history` the run's tracks (`model.history['log_teff']`, one row per
        step; its 'step_years' and 'timestep' are the next step's length, as YREC's track file holds it:
        pyrec.history), `model.state` the final State, `model.files` YREC's output files ('track', 'short',
        'store', 'last', ...; absolute paths), `model.output` the run's folder.

    Notes
    -----
    The settings are checked before the run (`config.checked_values`): a value of the wrong type or shape is refused
    with an error naming its key. A relative file name in the configuration (ftrack: 'case.track') is taken
    relative to the folder `run` is called from, as `python -m pyrec NML1 NML2` takes it from the namelists; the
    run itself works in the output folder (where YREC's unnamed files, such as Csound.dat, go). A relative folder under
    `paths` in a YAML file is relative to that file's folder. A Grid (one Model per point, each run in
        `output`/point_NNN) when some setting is a list (Config.axes).

    """
    config = _as_config(config)
    extras = {key: value for key, value in (('families', families), ('controls', controls), ('hooks', hooks),
                                            ('stops', stops)) if value}
    if families:                             # the names checked here, before any run starts
        import dataclasses
        from pyrec.numerics import Numerics
        from pyrec.physics import Physics
        known = [f.name for f in dataclasses.fields(Physics)] + [f.name for f in dataclasses.fields(Numerics)]
        unknown = sorted(set(families) - set(known))
        if unknown:
            raise ValueError(f"run: no family {', '.join(map(repr, unknown))} (the families: {', '.join(known)})")
    if config.is_grid():
        from pyrec.grid import Grid
        base = Path(output or config.get('paths', 'output') or os.environ.get('YREC_OUTPUT') or os.getcwd())
        points = config.expand(mode)
        # The cores this process may use (Linux; elsewhere the machine's count).
        cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
        n = processes if processes > 0 else cores

        def one(i: int):
            return run(points[i], base / f"point_{i:03d}", yrec_input=yrec_input, yrec_start=yrec_start,
                       private_start=private_start, screen=screen, process=process if n == 1 else 'child',
                       launcher=launcher, **extras)
        models, errors = run_points(one, len(points), n, on_error)
        grid = Grid.from_models(config, models, mode)
        grid.errors = errors
        return grid
    if launcher:
        process = 'child'
    if process not in ('auto', 'here', 'child'):
        raise ValueError(f"process {process!r}: expected 'auto', 'here', or 'child'")
    if process == 'here' and ran():
        raise RuntimeError("run: this process has run a case already (the translated modules hold its state); "
                           "use process='child' or 'auto'")
    if process == 'here' and _other_shells(config):
        from pyrec._translated.io import dimensions_mod
        raise RuntimeError(f"run: run.max_shells is {config.settings['run']['max_shells']}, but this process's modules "
                           f"were loaded with {dimensions_mod.json} shells; use process='child' or 'auto'")
    values = cfg.checked_values(config)      # every value checked before anything is changed
    folders = _folders(config, output, yrec_input, yrec_start)
    cwd = os.getcwd()
    out = Path(folders['YREC_OUTPUT'])
    out.mkdir(parents=True, exist_ok=True)
    tree = None
    screen_path = None if screen is None else out / screen
    try:
        if private_start:
            tree = prepare_start(folders['YREC_START'], out, config)
            folders['YREC_START'] = str(tree)
        if process == 'child' or (process == 'auto' and (ran() or _other_shells(config))):
            model = _run_child(config, folders, screen_path, extras, launcher)
            if model is not None:
                # the child's own warning is in its screen file; what it warns of stays in the star
                from pyrec.driver import warn_of_unspent_deuterium
                warn_of_unspent_deuterium(model.state.composition[12, 1], bool(config.get('network', 'extended_cno')))
        else:
            model = _run_here(config, values, folders, screen_path, extras)
    finally:
        if tree is not None:
            try:
                save_written(tree, out)
            finally:
                remove_start(tree)
    if model is not None:
        model.config = config
        model.output = out
        model.files = _model_files(config, folders, cwd, tree, out)
    return model


def main(argv: list[str] | None = None) -> None:
    """python -m pyrec CONFIG.yaml: one case, the screen on standard output, as from the namelists."""

    parser = argparse.ArgumentParser(prog='python -m pyrec', description=main.__doc__)
    parser.add_argument('config', help='the YAML configuration')
    parser.add_argument('--output', help='the run folder (YREC_OUTPUT); default: paths.output, $YREC_OUTPUT, or .')
    parser.add_argument('--start-as-is', action='store_true',
                        help='use YREC_START as given (no private tree of the starting models)')
    parser.add_argument('--save', help='a folder for the final State and the history (state.npz, history.npz)')
    parser.add_argument('--label', help='printed where the namelists\' paths would be (default: the YAML path)')
    parser.add_argument('--extras', help='a pickle of the families, controls, hooks, and stops (pyrec.run sends it '
                                         'to a child process)')
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if args.label:
        config.source = args.label
    extras = {}
    if args.extras:
        import pickle
        extras = pickle.loads(Path(args.extras).read_bytes())
    model = run(config, args.output, private_start=not args.start_as_is, screen=None, process='here', **extras)
    if args.save and model is not None:
        save = Path(args.save)
        save.mkdir(parents=True, exist_ok=True)
        model.state.to_npz(save / 'state.npz')
        model.history.to_npz(save / 'history.npz')

