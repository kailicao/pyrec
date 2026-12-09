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
prepare_start : A private tree of the starting models in the run's folder (as the map site's bugcheck_run.sh makes).
save_written : The files a run wrote into the private tree, copied to the output folder.
remove_start : Remove a private tree the runner made.
ran : Whether this process has started a run.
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

from pyrec import config as cfg
from pyrec.config import Config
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


def _run_here(config: Config, values: list, folders: dict[str, str], screen) -> object:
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
    code = 0
    try:
        with contextlib.ExitStack() as stack:
            if screen is not None:
                stream = stack.enter_context(open(screen, 'w'))
                stack.enter_context(contextlib.redirect_stdout(stream))
            os.environ.update(folders)
            os.chdir(folders['YREC_OUTPUT'])    # files YREC names without a folder (Csound.dat) go to the run's folder
            parmin.settings = (label, values)
            driver.RUN_CONFIG = config          # the running Model's configuration (run.retry_failed_step)
            try:
                from pyrec._translated.control.main import main as pyrec_main
                pyrec_main()
            except SystemExit as stop:      # YREC's STOP
                code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
            finally:
                sys.stdout.flush()
                for unit in list(iounits_mod._units):
                    iounits_mod.close(unit)
    finally:
        parmin.settings = None
        driver.RUN_CONFIG = None
        os.chdir(cwd)
        for var, value in saved_env.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value
    if code:
        raise RuntimeError(f"run: pyrec stopped with code {code}" + (f" (the screen: {screen})" if screen else ''))
    drv = families.driver()
    if drv is None:
        warnings.warn('run: no Model (PYREC_FAMILIES=0, PYREC_MODEL=0, or PYREC_STAGES runs the translated model '
                      'loop, main.step()); '
                      'the output files are written', stacklevel=3)
        return None
    return drv.model


def _run_child(config: Config, folders: dict[str, str], screen) -> object:
    """The same run in a new Python process; the final State and the history loaded from its NPZ files."""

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
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[1])
    env['PYTHONPATH'] = root + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    command = [sys.executable, '-m', 'pyrec', str(path), '--start-as-is', '--save', str(saved),
               '--label', config.source or '(configuration)']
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


def run(config: str | Path | dict | Config, output: str | Path | None = None, *, yrec_input: str | Path | None = None,
        yrec_start: str | Path | None = None, private_start: bool = True, screen: str | Path | None = 'screen.txt',
        process: str = 'auto', mode: str = 'product'):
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
    if config.is_grid():
        from pyrec.grid import Grid
        base = Path(output or config.get('paths', 'output') or os.environ.get('YREC_OUTPUT') or os.getcwd())
        points = config.expand(mode)
        models = [run(point, base / f"point_{i:03d}", yrec_input=yrec_input, yrec_start=yrec_start,
                      private_start=private_start, screen=screen, process=process) for i, point in enumerate(points)]
        return Grid.from_models(config, models, mode)
    if process not in ('auto', 'here', 'child'):
        raise ValueError(f"process {process!r}: expected 'auto', 'here', or 'child'")
    if process == 'here' and ran():
        raise RuntimeError("run: this process has run a case already (the translated modules hold its state); "
                           "use process='child' or 'auto'")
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
        if process == 'child' or (process == 'auto' and ran()):
            model = _run_child(config, folders, screen_path)
        else:
            model = _run_here(config, values, folders, screen_path)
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
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if args.label:
        config.source = args.label
    model = run(config, args.output, private_start=not args.start_as_is, screen=None, process='here')
    if args.save and model is not None:
        save = Path(args.save)
        save.mkdir(parents=True, exist_ok=True)
        model.state.to_npz(save / 'state.npz')
        model.history.to_npz(save / 'history.npz')

