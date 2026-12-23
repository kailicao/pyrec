"""The common parts of PyREC's tutorial notebooks: running a case, reading its output, comparing, plotting.

A notebook runs one case of YREC's test suite or examples from its YAML configuration (`run_case`), reads the run's
history from YREC's `.track` file (`read_track`) and, where a plot needs it, the stored profiles from the
`.store` file (`read_store_profiles`), compares every output file with a run of the Fortran
(`compare_outputs`), and draws the outlines' standard plots (`plot_hr`, `plot_vs_age`, `plot_xy`,
`plot_central_abundances`, `plot_convection`, `plot_profile`), each returning its matplotlib figure.

`run_case` is the only place that knows how a run starts: `pyrec.run(config)` when the pyrec on the path has it,
else `python -m pyrec NML1 NML2` on the namelists the YAML was converted from (a pyrec older than pyrec.run); the
Fortran from the same namelists. The namelist route and the Fortran's run go through this repository's
`bench/run_case.sh` (YREC_INPUT, YREC_START as a private tree of links, YREC_OUTPUT the run folder). The Fortran to
compare with is YREC with the pull requests' fixes pyrec reproduces (docs/differences.md), built as bench/README.md
says.

Environment (all optional; the defaults assume this repository beside the YREC clone):
    YREC            the YREC clone whose input/ and startmodels/ a run reads (default: ../../yrec, beside this
                    repository)
    PYREC_TABLES, NUMBA_CACHE_DIR    pyrec's tables and Numba's cache
    TUTORIAL_PYREC  the folder holding the pyrec package to run (default: the installed package's, else this
                    repository); PYREC_PATH is read where TUTORIAL_PYREC is not set
    BUGCHECK_RUN    the script that runs a case (default: bench/run_case.sh, in this repository)
    BUILD           a folder of earlier runs that find_output also searches (its tutorial-runs/, bench/, ...)
    YREC_EXE        the Fortran executable (default: $YREC/src/yrec, as bench/ takes it)
    TUTORIAL_OUTPUTS  extra folders (os.pathsep-separated) that `find_output` searches for a case's files
The notebooks read two more: TUTORIAL_RUNS, the folder of their runs (default: runs/ beside them), and
TUTORIAL_RUN_FORTRAN=1, which runs the Fortran too rather than looking for its files.

"""

from __future__ import annotations

import filecmp
import importlib
import importlib.util
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                      # this repository, which holds the pyrec package
PROJECT = REPO.parent                   # the project folder: the repository beside yrec/
BUGCHECK_RUN = Path(os.environ.get('BUGCHECK_RUN') or REPO / 'bench' / 'run_case.sh')
SCRATCH = Path(os.environ.get('BUILD') or HERE / 'runs')

# Where finished runs of a case may already be, in order of preference (find_output takes the first folder
# with a hit): the tutorials' own runs, the benchmarks' Fortran runs, the recordings' runs, YREC's examples,
# and earlier development runs last (all but the first under $BUILD).
OUTPUT_ROOTS = [HERE / 'runs', SCRATCH / 'tutorial-runs', SCRATCH / 'bench', SCRATCH / 'record',
                SCRATCH / 'yrec' / 'examples', SCRATCH / 'dev-runs']

# Files in a run folder that are not YREC's output (the run's own records), left out of comparisons.
NOT_OUTPUT = re.compile(r'^(start|stdout\.txt|status\.txt|probe\.log|screen\.txt|npz_to_text\.log|history\.npz|'
                        r'state\.npz|pyrec_.*)$')
# The screen: the Fortran's (run_case.sh's stdout.txt) and pyrec.run's (screen.txt), compared as one entry.
SCREENS = ('stdout.txt', 'screen.txt')
# Files that hold the run folder's path, so may differ between two runs in that alone.
PATH_FILES = ('.short', 'screen.txt', 'stdout.txt')
# The private tree of starting models inside a run folder: run_case.sh's 'start', pyrec.run's
# 'pyrec_start_tree' (the starting model's path is echoed in .short), taken as one.
START_TREE = re.compile(r'<RUN>/(?:start|pyrec_start_tree)/')


# ---------------------------------------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------------------------------------

def yrec_root() -> Path:
    """The YREC clone a run reads its tables and starting models from ($YREC, else yrec/ beside this repository)."""
    return Path(os.environ.get('YREC') or PROJECT / 'yrec')


def load_config(yaml_path: str | Path) -> dict:
    """The YAML configuration as a dict ({group: {setting: value}})."""
    import yaml
    with open(yaml_path) as f:
        return yaml.safe_load(f) or {}


def namelists_of(yaml_path: str | Path) -> tuple[Path, Path]:
    """The two namelist files a YAML file was converted from, as its header comment names them: paths in
    YREC's clone ('# yrec/testsuite/X.nml1'), else bare file names ('... X.nml1 and X.nml2'), looked up in
    the clone's testsuite/ and sample_cases/ (both resolved against `yrec_root()`). Used only by the
    namelist routes of `run_case`."""
    header = []
    with open(yaml_path) as f:
        for line in f:
            if not line.startswith('#'):
                break
            header.append(line)
    text = ''.join(header)
    found = [yrec_root() / m for m in re.findall(r'#\s*yrec/(\S+\.nml[12])\s*$', text, re.M)]
    if len(found) != 2:
        found = []
        for name in re.findall(r'([^\s/]+\.nml[12])\b', text):
            hits = [p for d in ('testsuite', 'sample_cases') for p in (yrec_root() / d).rglob(name)]
            if hits:
                found.append(hits[0])
    if len(found) != 2:
        raise ValueError(f'{yaml_path}: the header does not name the two namelist files')
    return found[0], found[1]


def _kind_cards(config: dict) -> int:
    return int(config.get('run', {}).get('n_kind_cards', 1) or 1)


def key_settings(config: dict, names: list[str]) -> dict:
    """The settings named (YREC's names, any case, or 'group.setting'), as {group: {setting: value}}: the
    schema's name where it has one, else YREC's name under 'unmapped'. Per-kind-card arrays are cut to the
    run's kind cards. Names the configuration does not hold are left out."""
    _on_path(_pyrec_path())
    try:
        from pyrec.config import YREC_TO_SETTING
    except ImportError:
        YREC_TO_SETTING = {}
    n = _kind_cards(config)
    out: dict[str, dict] = {}
    for name in names:
        if '.' in name:
            group, setting = name.split('.', 1)
        elif name.lower() in YREC_TO_SETTING:
            group, setting = YREC_TO_SETTING[name.lower()]
        else:
            group, setting = 'unmapped', name.lower()
        if setting not in config.get(group, {}):
            continue
        value = config[group][setting]
        if isinstance(value, list) and len(value) == 50:   # YREC's per-kind-card arrays, (50)
            value = value[:n]
        out.setdefault(group, {})[setting] = value
    return out


def show_settings(settings: dict) -> None:
    """Print settings as YAML, as a user writes them."""
    import yaml
    print(yaml.safe_dump(settings, sort_keys=False, default_flow_style=None, width=100).rstrip())


def show_families(config: dict) -> None:
    """Print the configuration's family groups (everything but YREC's members not in the schema yet)."""
    show_settings({k: v for k, v in config.items() if k != 'unmapped' and v not in ({}, None)})


def output_files(config: dict, out_dir: str | Path) -> dict[str, Path]:
    """YREC's output files the configuration names (FTRACK, FSHORT, FSTOR, ...) in the run folder, by kind
    ('track', 'short', 'store', 'last', 'pmod', 'penv', 'patm', 'snu', 'full')."""
    kinds = {'ftrack': 'track', 'fshort': 'short', 'fstor': 'store', 'flast': 'last', 'fpmod': 'pmod',
             'fpenv': 'penv', 'fpatm': 'patm', 'fsnu': 'snu', 'fmodpt': 'full'}
    raw = config.get('unmapped', {})
    files = {}
    for member, kind in kinds.items():
        value = raw.get(member) or ''
        if value.startswith('{YREC_OUTPUT}/'):
            files[kind] = Path(out_dir) / value[len('{YREC_OUTPUT}/'):]
        elif value and not value.startswith('{'):
            files[kind] = Path(out_dir) / value
    return files


def run_folder(path: str | Path, config: dict) -> Path:
    """The run folder (YREC_OUTPUT) that holds an output file of this configuration (its .track, say), found
    by taking off the subfolders the configuration's paths put it in."""
    path = Path(path)
    rel = output_files(config, Path('/'))
    for f in rel.values():
        if f.suffix == path.suffix:
            depth = len(f.relative_to('/').parts) - 1
            return path.parents[depth] if depth else path.parent
    return path.parent


# ---------------------------------------------------------------------------------------------------------
# Running a case
# ---------------------------------------------------------------------------------------------------------

@dataclass
class RunResult:
    """A finished run: its folder, YREC's output files there, and how it went."""
    engine: str
    out_dir: Path
    files: dict = field(default_factory=dict)
    exit_code: int = 0
    seconds: float = 0.0
    route: str = ''          # 'pyrec.run', 'python -m pyrec (namelists)', or 'fortran (namelists)'
    model: object = None     # pyrec.run's Model (its history), when that route ran

    def __repr__(self) -> str:
        return (f'RunResult({self.engine} via {self.route}: exit {self.exit_code}, {self.seconds:.1f} s, '
                f'{self.out_dir})')


def _pyrec_path() -> Path:
    """The folder holding the pyrec to run: $TUTORIAL_PYREC or $PYREC_PATH, else the installed package's, else
    this repository."""
    for var in ('TUTORIAL_PYREC', 'PYREC_PATH'):
        if os.environ.get(var):
            return Path(os.environ[var])
    spec = importlib.util.find_spec('pyrec')
    if spec is not None and spec.origin:
        return Path(spec.origin).resolve().parents[1]
    return REPO


def _on_path(path: Path) -> None:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _pyrec_run():
    """pyrec.run from the pyrec at `_pyrec_path()`, or None where that pyrec has no run (import guarded)."""
    _on_path(_pyrec_path())
    try:
        pyrec = importlib.import_module('pyrec')
    except ImportError:
        return None
    return getattr(pyrec, 'run', None)


def _make_output_dirs(config: dict, out_dir: Path) -> None:
    for path in output_files(config, out_dir).values():
        path.parent.mkdir(parents=True, exist_ok=True)


def _bugcheck_run(exe: str | Path, nml1: Path, nml2: Path, out_dir: Path) -> tuple[int, float]:
    """BUGCHECK_RUN (bench/run_case.sh) EXE NML1 NML2 OUT_DIR, with YREC = yrec_root(); its exit code and seconds."""
    env = dict(os.environ, YREC=str(yrec_root()))
    t0 = time.time()
    subprocess.run(['bash', str(BUGCHECK_RUN), str(exe), str(nml1), str(nml2), str(out_dir)], env=env, check=False)
    status = out_dir / 'status.txt'
    code = -1
    if status.exists():
        parts = status.read_text().split()     # "exit N seconds S"
        code = int(parts[1])
    return code, time.time() - t0


def _pyrec_main_exe(out_dir: Path) -> Path:
    """A one-line executable that runs `python -m pyrec NML1 NML2` with this Python and the chosen pyrec."""
    exe = out_dir.parent / f'.{out_dir.name}-pyrec-main.sh'
    exe.write_text('#!/bin/bash\n'
                   f'export PYTHONPATH={_pyrec_path()}${{PYTHONPATH:+:$PYTHONPATH}}\n'
                   f'exec {sys.executable} -m pyrec "$@"\n')
    exe.chmod(0o755)
    return exe


def run_case(yaml_path: str | Path, out_dir: str | Path, engine: str = 'pyrec', *,
             namelists: tuple[str | Path, str | Path] | None = None, fortran_exe: str | Path | None = None,
             use_namelists: bool = False) -> RunResult:
    """Run one case into a fresh folder: the one function that knows how a run starts.

    Parameters
    ----------
    yaml_path : the case's YAML configuration.
    out_dir : the run folder (YREC_OUTPUT); YREC's output files land there under the paths the YAML names.
    engine : 'pyrec' or 'fortran'.
    namelists : the case's .nml1 and .nml2 (default: those the YAML's header names, in `yrec_root()`); read
        only by the namelist routes (the Fortran, and pyrec where it has no `run` yet).
    fortran_exe : the Fortran executable (default $YREC_EXE, else $YREC/src/yrec).
    use_namelists : run pyrec from the namelists even where pyrec.run exists (a check of the two routes).

    Returns
    -------
    RunResult : the folder, the output files, the exit code and time, the route taken, and, from
        pyrec.run, its Model (whose `history` holds the run's tracks). A run that YREC's rules stop has exit code 1
        and no Model; its files are there up to the stop.

    """
    yaml_path = Path(yaml_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(yaml_path)
    _make_output_dirs(config, out_dir)
    files = output_files(config, out_dir)
    nml1, nml2 = (Path(namelists[0]), Path(namelists[1])) if namelists else (None, None)

    if engine == 'fortran':
        exe = Path(fortran_exe or os.environ.get('YREC_EXE') or yrec_root() / 'src' / 'yrec')
        if not exe.exists():
            raise FileNotFoundError(f'the Fortran executable {exe} (set YREC_EXE)')
        nml1, nml2 = (nml1, nml2) if nml1 else namelists_of(yaml_path)
        code, seconds = _bugcheck_run(exe, nml1, nml2, out_dir)
        return RunResult('fortran', out_dir, files, code, seconds, 'fortran (namelists)')
    if engine != 'pyrec':
        raise ValueError(f"engine {engine!r}: 'pyrec' or 'fortran'")

    run = None if use_namelists else _pyrec_run()
    if run is not None:
        y = yrec_root()
        t0 = time.time()
        # A later run in this process starts a child Python (pyrec.run's process='auto'); it finds this pyrec
        # through PYTHONPATH.
        os.environ['PYTHONPATH'] = os.pathsep.join(
            [str(_pyrec_path())] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                                    if p and p != str(_pyrec_path())])
        code, model = 0, None
        try:
            model = run(str(yaml_path), output=out_dir, yrec_input=y / 'input', yrec_start=y / 'startmodels',
                        private_start=True, screen='screen.txt')
        except RuntimeError as stop:             # YREC's own stop: the files up to it stay, with no Model
            code = 1
            print(stop)
        seconds = time.time() - t0
        (out_dir / 'status.txt').write_text(f'exit {code} seconds {seconds:.1f}\n')
        if model is not None and getattr(model, 'files', None):
            files = {k: Path(v) for k, v in model.files.items()}
        return RunResult('pyrec', out_dir, files, code, seconds, 'pyrec.run', model)
    # Interim: pyrec without run(config); the namelists the YAML came from.
    nml1, nml2 = (nml1, nml2) if nml1 else namelists_of(yaml_path)
    code, seconds = _bugcheck_run(_pyrec_main_exe(out_dir), nml1, nml2, out_dir)
    return RunResult('pyrec', out_dir, files, code, seconds, 'python -m pyrec (namelists)')


def find_output(case: str, suffix: str = ".track", roots: list | None = None) -> Path | None:
    """A finished run's file for a case (CASE + suffix): in $TUTORIAL_OUTPUTS's folders first, then in
    `roots` (default OUTPUT_ROOTS), the most recent file in the first folder that has one; None if none."""
    search = [Path(p) for p in os.environ.get('TUTORIAL_OUTPUTS', '').split(os.pathsep) if p]
    search += [Path(p) for p in (roots or OUTPUT_ROOTS)]
    for root in search:
        if root.is_dir():
            hits = [p for p in root.rglob(case + suffix) if p.is_file() and p.stat().st_size > 0]
            if hits:
                return max(hits, key=lambda p: p.stat().st_mtime)
    return None


# ---------------------------------------------------------------------------------------------------------
# Reading YREC's output
# ---------------------------------------------------------------------------------------------------------

class Track(dict):
    """A run's history from its .track file: column name -> NumPy array (one value per model), in the header's
    order; `meta` holds the header's version, total mass, initial X and Z, mixing length, and description."""

    def __init__(self, columns: dict, meta: dict) -> None:
        super().__init__(columns)
        self.meta = meta

    @property
    def columns(self) -> list[str]:
        return list(self)

    @property
    def n_models(self) -> int:
        return len(next(iter(self.values()))) if dict.__len__(self) else 0

    def last(self) -> dict:
        """The last model's values."""
        return {k: v[-1] for k, v in self.items()}

    def __repr__(self) -> str:
        return f"Track({self.n_models} models, {len(self.keys())} columns, {self.meta.get('description', '')!r})"


_TOKEN = re.compile(r'\*+|[-+]?\d*\.\d+(?:[EeDd][-+]?\d+|[-+]\d{3})?|[-+]?\d+')
_FLOAT_FIX = re.compile(r'(?<=\d)([+-]\d{3})$')     # Fortran's Ew.d with a 3-digit exponent drops the E


def _number(text: str) -> float:
    text = text.strip()
    if not text or set(text) == {'*'}:               # an overflowed field
        return np.nan
    try:
        return float(text)
    except ValueError:
        try:
            return float(_FLOAT_FIX.sub(r'E\1', text).replace('D', 'E'))
        except ValueError:
            return np.nan


def read_track(path: str | Path) -> Track:
    """A .track file (ITRVER = 0, wrthead.f's format 1504) as a Track: {column: array}.

    The header's names are not aligned with the fields (the data's 3-digit exponents make them wider), so
    each row is cut into Fortran numbers by pattern, which also parts two fields that touch (a negative
    number filling its field) and reads an exponent written without its E ('1.0-100'). Fortran's overflowed
    fields ('*****') read as NaN, as does a row with the wrong number of fields; 'Step' and 'Shls' are
    integers.
    """
    lines = Path(path).read_text().splitlines()
    meta: dict = {'path': str(path), 'description': ''}
    header = None
    rows = []
    for line in lines:
        if line.startswith('#'):
            m = re.match(r'#Version=\s*(\d+)\s+Mtot/Msun =\s*(\S+)\s+Initial: X =\s*(\S+) Z =\s*(\S+)'
                         r'\s+Mix. length =\s*(\S+)', line)
            if m:
                meta.update(version=int(m.group(1)), mass=float(m.group(2)), x=float(m.group(3)),
                            z=float(m.group(4)), mixing_length=float(m.group(5)))
            elif 'DESCRIPTION OF RUN' in line or re.match(r'#\s+:', line):
                meta['description'] = (meta['description'] + ' ' + line.split(':', 1)[1].strip()).strip()
            elif line.startswith('# YREC'):
                meta['code'] = line[2:].strip()
            continue
        if not line.strip():
            continue
        if header is None:
            header = line
            continue
        rows.append(line)
    if header is None:
        raise ValueError(f'{path}: no column header (is ITRVER 0?)')
    names = header.split()
    data = np.full((len(rows), len(names)), np.nan)
    for i, row in enumerate(rows):
        values = [_number(tok) for tok in _TOKEN.findall(row)]
        if len(values) == len(names):
            data[i] = values
    columns = {}
    for j, name in enumerate(names):
        col = data[:, j]
        columns[name] = col.astype(int) if name in ('Step', 'Shls') and np.isfinite(col).all() else col
    return Track(columns, meta)


# pyrec.run's history columns under the .track file's names.
HISTORY_TO_TRACK = {
    'model_number': 'Step', 'n_shells': 'Shls', 'age': 'Age_gyr', 'mass': 'Mass_msun',
    'log_luminosity': 'LogL_lsun', 'log_teff': 'log_Teff', 'log_radius': 'LogR_rsun',
    'central_x': 'X_cen', 'central_y': 'Y_cen', 'central_z': 'Z_cen', 'central_log_temperature': 'LogT_cen',
    'central_log_density': 'LogD_cen', 'central_log_pressure': 'logP_cen',
    'surface_x': 'X_sur', 'surface_y': 'Y_sur', 'surface_z': 'Z_sur',
    'log_g': 'Log_g', 'surface_c12': 'C12_sur', 'surface_c13': 'C13_sur', 'surface_n14': 'N14_sur',
    'surface_li7': 'Li7_sur', 'he_core_mass': 'MHshell_mid', 'h_shell_base_mass': 'MHshell_base',
}


def history_track(model, track_path: str | Path | None) -> Track:
    """The run's tracks for the plots: each column from pyrec.run's history (`model.history`) where it has
    the column, the .track file's otherwise, under the .track's names. The two are matched by model number
    (the history's `model_number`, the track's `Step`); where they do not match, or there is no Model (the
    Fortran, a dry run), the .track alone. `meta['from_history']` lists the columns taken from the history."""
    track = read_track(track_path) if track_path and Path(track_path).exists() else None
    history = getattr(model, 'history', None) if model is not None else None
    if history is None or not len(getattr(history, 'names', [])):
        if track is None:
            raise FileNotFoundError(f'no history and no .track file ({track_path})')
        track.meta['from_history'] = []
        return track
    hist = {name: np.asarray(history[name]) for name in history.names}
    if track is not None and not np.array_equal(np.asarray(track['Step']), hist['model_number']):
        track.meta['from_history'] = []
        track.meta['note'] = 'the history and the .track hold different models; the .track used'
        return track
    columns = dict(track) if track is not None else {}
    meta = dict(track.meta) if track is not None else {'path': str(track_path), 'description': ''}
    taken = []
    for name, col in HISTORY_TO_TRACK.items():
        if name in hist:
            columns[col] = hist[name]
            taken.append(col)
    meta['from_history'] = taken
    return Track(columns, meta)


def read_store_profiles(path: str | Path) -> dict[int, dict[str, np.ndarray]]:
    """A .store file's profiles: {model number: {column: array over the shells}}, columns as its header line
    (MODEL SHELL MASS RADIUS ... VTOT); T/F columns as booleans. The run's settings (the two '#' lines) are
    under the key 'settings' of each profile as text. A .store in YREC's model-dump layout (MOD2 records, no MODEL
    header line, as the 3 M\u2609 giants write) has no profile table: {} is returned."""
    lines = Path(path).read_text().splitlines()
    if not any(line.lstrip().startswith('MODEL') for line in lines):
        return {}
    settings = [line for line in lines if line.startswith('#')]
    names = None
    by_model: dict[int, list[list[str]]] = {}
    for line in lines:
        if line.startswith('#') or not line.strip():
            continue
        if names is None or line.lstrip().startswith('MODEL'):
            names = line.split()
            continue
        parts = line.split()
        if len(parts) != len(names):
            continue                                    # a row whose fields touch: left out
        by_model.setdefault(int(parts[0]), []).append(parts)
    profiles = {}
    for model, rows in by_model.items():
        table = list(zip(*rows))
        prof: dict = {}
        for name, col in zip(names, table):
            if col[0] in ('T', 'F'):
                prof[name] = np.array([c == 'T' for c in col])
            else:
                prof[name] = np.array([_number(c) for c in col])
        prof['settings'] = '\n'.join(settings)
        profiles[model] = prof
    return profiles


# ---------------------------------------------------------------------------------------------------------
# Comparing two runs
# ---------------------------------------------------------------------------------------------------------

def _files(root: Path) -> list[str]:
    out = []
    for p in sorted(root.rglob('*')):
        rel = p.relative_to(root)
        if any(NOT_OUTPUT.match(part) for part in rel.parts) or not p.is_file() or p.name.startswith('.'):
            continue
        out.append(str(rel))
    return out


def _same_but_paths(a: Path, b: Path, dir_a: Path, dir_b: Path) -> bool:
    """Whether two text files are equal once each run folder's path is replaced by one placeholder (and,
    since a path's length shifts what follows it, runs of blanks are taken as one)."""
    def norm(path: Path, root: Path) -> str:
        text = path.read_text(errors='replace')
        for r in {str(root), str(root.resolve())}:
            text = text.replace(r, '<RUN>')
        text = START_TREE.sub('<RUN>/<START>/', text)
        return re.sub(r'[ \t]+', ' ', text)
    return norm(a, dir_a) == norm(b, dir_b)


def compare_outputs(dir_a: str | Path, dir_b: str | Path, quiet: bool = False) -> dict[str, str]:
    """Every output file of run folder A against the same file in B, byte for byte ('same'); the .short file
    and the screen may differ only in the run folders' paths ('same but paths'); otherwise 'DIFFERS', or
    'MISSING' in B ('EXTRA' for a file only in B). Prints a table unless quiet; returns {file: verdict}."""
    dir_a, dir_b = Path(dir_a), Path(dir_b)
    files_a, files_b = _files(dir_a), _files(dir_b)
    result = {}
    for rel in files_a:
        a, b = dir_a / rel, dir_b / rel
        if not b.exists():
            result[rel] = 'MISSING'
        elif filecmp.cmp(a, b, shallow=False):
            result[rel] = 'same'
        elif rel.endswith(PATH_FILES) and _same_but_paths(a, b, dir_a, dir_b):
            result[rel] = 'same but paths'
        else:
            result[rel] = 'DIFFERS'
    for rel in files_b:
        if rel not in result:
            result[rel] = 'EXTRA'
    screens = [d / name for d in (dir_a, dir_b) for name in SCREENS if (d / name).is_file()]
    screen_a = next((p for p in screens if p.parent == dir_a), None)
    screen_b = next((p for p in screens if p.parent == dir_b), None)
    if screen_a and screen_b:                      # shown, not counted by outputs_equal
        result['(screen)'] = _screen_verdict(screen_a, screen_b, dir_a, dir_b)
    if not quiet:
        width = max((len(k) for k in result), default=4)
        for rel, verdict in result.items():
            print(f'{rel:<{width}}  {verdict}')
        files = {k: v for k, v in result.items() if not k.startswith('(')}
        bad = [k for k, v in files.items() if v not in ('same', 'same but paths')]
        print(f'\n{len(files) - len(bad)} of {len(files)} output files equal'
              + ('' if not bad else f'; differ: {bad}'))
    return result


def _screen_verdict(a: Path, b: Path, dir_a: Path, dir_b: Path) -> str:
    """The two screens: 'same', 'same but paths', or how many lines differ once the run folders' paths are
    replaced (a run from YAML prints the configuration's path where YREC prints the two namelists')."""
    if filecmp.cmp(a, b, shallow=False):
        return 'same'
    if _same_but_paths(a, b, dir_a, dir_b):
        return 'same but paths'
    def lines(path: Path, root: Path) -> list[str]:
        text = path.read_text(errors='replace')
        for r in {str(root), str(root.resolve())}:
            text = text.replace(r, '<RUN>')
        return [re.sub(r'[ \t]+', ' ', line) for line in text.splitlines()]
    import difflib
    la, lb = lines(a, dir_a), lines(b, dir_b)
    only_a = [x for x in difflib.ndiff(la, lb) if x.startswith('- ')]
    only_b = [x for x in difflib.ndiff(la, lb) if x.startswith('+ ')]
    namelist = sum('namelist :' in x for x in only_a)
    ieee = sum('floating-point exceptions are signalling' in x for x in only_a)
    other = max(len(only_a), len(only_b)) - namelist - ieee
    parts = [f'{namelist} namelist lines (the YAML path printed instead)'] if namelist else []
    if ieee:
        parts.append("gfortran's closing note on floating-point exceptions, only in the Fortran's")
    parts.append(f'{other} other lines')
    return 'differ: ' + ', '.join(parts)


def outputs_equal(result: dict[str, str]) -> bool:
    """Whether compare_outputs found every output file equal (byte for byte, or but for paths); the screen,
    shown as '(screen)', is not counted."""
    files = {k: v for k, v in result.items() if not k.startswith('(')}
    return bool(files) and all(v in ('same', 'same but paths') for v in files.values())


# ---------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------

LABELS = {
    'Age_gyr': 'Age (Gyr)', 'LogL_lsun': r'$\log L/L_\odot$', 'LogR_rsun': r'$\log R/R_\odot$',
    'log_Teff': r'$\log T_\mathrm{eff}$ (K)', 'Log_g': r'$\log g$', 'LogT_cen': r'$\log T_\mathrm{c}$',
    'LogD_cen': r'$\log \rho_\mathrm{c}$', 'logP_cen': r'$\log P_\mathrm{c}$', 'Eta_cen': r'$\eta_\mathrm{c}$',
    'Mco_core': r'convective core mass ($M_\odot$)', 'Mco_env': r'surface convection zone, mass',
    'Rco_env': r'surface convection zone base, radius', 'Mass_msun': r'$M/M_\odot$',
}


def _as_tracks(tracks) -> dict[str, Track]:
    """A single Track, or {label: Track}, as {label: Track}."""
    if isinstance(tracks, Track):
        return {tracks.meta.get('label') or Path(tracks.meta.get('path', 'run')).stem: tracks}
    return dict(tracks)


def _label(col: str) -> str:
    return LABELS.get(col, col)


def _figure(n_panels: int = 1, sharex: bool = True):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(n_panels, 1, figsize=(7, 2.6 + 2.2 * n_panels), sharex=sharex, squeeze=False)
    return fig, list(axes[:, 0])


def _auto_log(ax, values: list[np.ndarray]) -> None:
    v = np.concatenate([x[np.isfinite(x)] for x in values]) if values else np.array([])
    if v.size and (v > 0).all() and v.max() / v.min() > 1e3:
        ax.set_yscale('log')
        if v.max() / v.min() > 1e12:                       # the first models' near-zero values
            ax.set_ylim(bottom=v.max() * 1e-12)


def plot_hr(tracks, color_by: str | None = 'Age_gyr', title: str = ''):
    """The HR diagram: log_Teff (increasing to the left) against LogL_lsun; one track colored by `color_by`
    (None for a line), several overlaid as lines."""
    import matplotlib.pyplot as plt
    tracks = _as_tracks(tracks)
    fig, (ax,) = _figure(1)
    if len(tracks) == 1 and color_by:
        (label, t), = tracks.items()
        ax.plot(t['log_Teff'], t['LogL_lsun'], color='0.75', lw=0.8, zorder=1)
        sc = ax.scatter(t['log_Teff'], t['LogL_lsun'], c=t[color_by], s=6, cmap='viridis', zorder=2)
        fig.colorbar(sc, ax=ax, label=_label(color_by))
        ax.set_title(title or label)
    else:
        for label, t in tracks.items():
            ax.plot(t['log_Teff'], t['LogL_lsun'], lw=1.2, label=label)
            ax.plot(t['log_Teff'][-1], t['LogL_lsun'][-1], 'o', ms=4, color=ax.lines[-1].get_color())
        ax.legend(fontsize=8)
        ax.set_title(title)
    ax.invert_xaxis()
    ax.set_xlabel(_label('log_Teff'))
    ax.set_ylabel(_label('LogL_lsun'))
    fig.tight_layout()
    plt.close(fig)
    return fig


def _groups(columns: list[str]) -> list[list[str]]:
    """Columns sharing a panel: those with the same suffix (_lsun, _neut, _snu, _cen, _sur, ...)."""
    groups: dict[str, list[str]] = {}
    for col in columns:
        key = col.rsplit('_', 1)[-1] if '_' in col else col
        if col.startswith('Log') or col.startswith('log'):
            key = col                                      # a logarithm gets its own panel
        groups.setdefault(key, []).append(col)
    return list(groups.values())


def plot_xy(tracks, x: str, columns: list[str] | str, logx: bool = False, title: str = '',
            panels: list[list[str]] | None = None):
    """Columns against column x, one panel per group of columns (`_groups`, or `panels` given), each track
    a line style per run; a log y axis where a panel's values span more than three decades."""
    import matplotlib.pyplot as plt
    tracks = _as_tracks(tracks)
    columns = [columns] if isinstance(columns, str) else list(columns)
    panels = panels or _groups(columns)
    fig, axes = _figure(len(panels))
    styles = ['-', '--', ':', '-.']
    for ax, cols in zip(axes, panels):
        values = []
        for k, (label, t) in enumerate(tracks.items()):
            for i, col in enumerate(cols):
                if col not in t:
                    continue
                name = col if len(tracks) == 1 else f'{col}, {label}'
                ax.plot(t[x], t[col], styles[k % len(styles)], color=f'C{i}', lw=1.2, label=name)
                values.append(np.asarray(t[col], float))
        _auto_log(ax, values)
        ax.set_ylabel(_label(cols[0]) if len(cols) == 1 else ', '.join(cols), fontsize=9)
        if len(cols) > 1 or len(tracks) > 1:
            ax.legend(fontsize=7)
    if logx:
        axes[-1].set_xscale('log')
    axes[-1].set_xlabel(_label(x))
    axes[0].set_title(title)
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_vs_age(tracks, columns: list[str] | str, logx: bool = False, title: str = '', panels=None):
    """Columns against Age_gyr (log age with logx, for the pre-main sequence)."""
    return plot_xy(tracks, 'Age_gyr', columns, logx=logx, title=title, panels=panels)


def plot_central_abundances(tracks, logx: bool = False, title: str = 'Central abundances'):
    """X_cen, Y_cen, and Z_cen against age, in one panel."""
    return plot_vs_age(tracks, ['X_cen', 'Y_cen', 'Z_cen'], logx=logx, title=title,
                       panels=[['X_cen', 'Y_cen', 'Z_cen']])


def plot_convection(tracks, logx: bool = False, title: str = 'Convection zones'):
    """The convection zones' boundaries against age: the convective core's mass (Mco_core) and the surface
    convection zone's mass (Mco_env) in one panel, the radius of its base (Rco_env) in another."""
    return plot_vs_age(tracks, ['Mco_core', 'Mco_env', 'Rco_env'], logx=logx, title=title,
                       panels=[['Mco_core', 'Mco_env'], ['Rco_env']])


def plot_timestep(tracks, title: str = 'The timestep'):
    """The timestep, the age difference between successive models (years), against the model number."""
    import matplotlib.pyplot as plt
    tracks = _as_tracks(tracks)
    fig, (ax,) = _figure(1)
    for label, t in tracks.items():
        dt = np.diff(t['Age_gyr']) * 1e9
        ax.plot(t['Step'][1:], np.where(dt > 0, dt, np.nan), lw=1.1, label=label)
    ax.set_yscale('log')
    ax.set_xlabel('model number (Step)')
    ax.set_ylabel('timestep (yr)')
    if len(tracks) > 1:
        ax.legend(fontsize=7)
    ax.set_title(title)
    fig.tight_layout()
    plt.close(fig)
    return fig


def last_values(tracks, columns: list[str]) -> None:
    """Print the last model's values of the columns, one row per track."""
    tracks = _as_tracks(tracks)
    width = max(len(k) for k in tracks)
    print(' ' * width + ''.join(f'{c:>16}' for c in ['Age_gyr'] + list(columns)))
    for label, t in tracks.items():
        print(f'{label:<{width}}' + ''.join(f'{t[c][-1]:16.6g}' if c in t else f'{"-":>16}'
                                             for c in ['Age_gyr'] + list(columns)))


def plot_profile(profiles: dict, x: str, columns: list[str] | str, models: list[int] | None = None,
                 title: str = ''):
    """Profiles from read_store_profiles: columns against column x, one line per stored model (default:
    every stored model), one panel per column."""
    import matplotlib.pyplot as plt
    columns = [columns] if isinstance(columns, str) else list(columns)
    models = models or sorted(profiles)
    fig, axes = _figure(len(columns))
    for ax, col in zip(axes, columns):
        for m in models:
            p = profiles[m]
            ax.plot(p[x], p[col], lw=1.1, label=f'model {m}')
        ax.set_ylabel(col)
        ax.legend(fontsize=7)
    axes[-1].set_xlabel(x)
    axes[0].set_title(title)
    fig.tight_layout()
    plt.close(fig)
    return fig
