"""Binary input tables and recorded output: the NPY path of a run (not in YREC; new machinery).

A run chooses its I/O at setup, inputs and outputs apart: `PYREC_TABLES_IO=npy` (the default) reads binary copies of the
tables, `text` YREC's text tables; `PYREC_OUTPUT_IO=text` (the default) writes YREC's text files as the Fortran does,
`npy` records the output instead of formatting it. `PYREC_IO` sets both at once (`text`: the faithful path, as the
Fortran; `npy`: the run's timed part neither parses nor formats text), and the two variables above override it. Either
way every output file is byte-identical. The translated main() reads the variables and calls start(); the setting lives
in this module and is read only by plain Python (the table readers and iounits_mod), never inside a Numba kernel.

Inputs: A table reader on the NPY path calls cached_table() with the text file(s) it reads, the module arrays and
scalars its parsing fills, and the parsing itself. When a binary copy exists in the tables folder (`PYREC_TABLES`,
default ``~/.cache/pyrec/tables``), the targets are filled from it (arrays in place, so that references other modules
hold stay valid); when it does not, the reader parses the text as on the text path and writes the copy. A copy is named
by the reader, its table version, and the SHA-256 of the text file(s) and of the module arrays the parsing reads; the
hash of a file is found through an index of (path, size, mtime) in the same folder, so that a run hashes a table only
when the file is new or has changed (the solar case's seven files: 16 ms to hash at every run, 0.3 ms through the
index). The messages a parse writes (to a unit or the screen) are kept in the copy and written (or recorded) again when
the copy is used. When the tables folder cannot be written (a read-only home, a full disk), the reader parses the text,
as on the text path, and says so once on stderr. The `check` mode (scripts/tables_to_npy.py --check) parses the text and
compares it with the copies.

Outputs: On the NPY path, iounits_mod records each OPEN, CLOSE, REWIND, and WRITE of a file unit as an event instead
of writing the file, and the screen (sys.stdout) is recorded the same way; the routines whose formatting costs most
record their values instead (record_call(): putmodel2, stitch's profile lines, and wrtout's summary and track
lines), and the converter calls them again on those values. At the run's end (finish(), or at exit) the events go
to one NPZ file (`PYREC_NPZ`, default ``pyrec_output.npz`` in the run's folder). replay() (scripts/npz_to_text.py)
writes YREC's text files from it: the same events in the same order, through iounits_mod and the same formatting
code, so that the bytes cannot drift. A run on the NPY path that reads back a file it has written stops with an
error (the solar case does not).

Classes
-------
Recorder : The run's events (writes, screen text, opens, closes, rewinds, and recorded calls), saved as NPZ.
Screen : sys.stdout's stand-in while recording: its text goes to the Recorder.

Functions
---------
io_modes_from_env : The run's modes for the tables and the output, from the environment.
start : Set the run's I/O mode; on the NPY path, start recording.
finish : Save the recorded events (once) and stop recording.
recording : Whether output is being recorded.
record_call : Record a call of an output routine (its arguments and the module values it reads).
tables_dir : The binary tables' folder.
file_hash : A file's SHA-256, through the (path, size, mtime) index.
manifest, manifest_entry : A set of tables' manifest, and a text file's name in it.
fetch : Fetch a set's file from its address, its checksum checked.
cached_table : Fill a reader's targets from a binary copy, or parse the text and write the copy.
load_events : Read a recorded run's NPZ.
replay : Write the text files and the screen of a recorded run.

Constants
---------
IO_ENV, TABLES_IO_ENV, OUTPUT_IO_ENV : The environment variables of the modes: both, the tables', the output's.
TABLES_ENV, OUTPUT_ENV : The environment variables of the tables' folder and the output's file.
IO_MODES : The modes, `text` and `npy`.
DEFAULT_TABLES_IO, DEFAULT_OUTPUT_IO : The modes used when no variable is set.
COPY_VERSION : The version of the binary copies' layout (part of each copy's key).
DEFAULT_TABLES, DEFAULT_OUTPUT : The folder and the file used when the variables are not set.
WRITE, SCREEN, OPEN, CLOSE, REWIND, CALL : The kinds of event.
REPLAY_ROUTINES : The routines recorded as calls, and the functions the converter calls (`module:function`).
ROUTINE_IDS : Their order (a call event's unit).
LOG_VERSION : The version of the NPZ's layout.
INDEX_NAME : The index of the tables' hashes, in the tables' folder.
MANIFEST_NAME : A set of tables' manifest, in the tables' folder (scripts/tables_set.py): each text file's path under
    YREC's input/, its SHA-256 and size, and the copies, with theirs, so that a run finds a copy without the text.
URL_ENV : The environment variable of the address a missing copy is fetched from (a set's files under it).
SCREEN_UNIT, STAR_UNIT : The unit of the screen's events, and Fortran's unit '*' as stored.

"""

import atexit
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from pyrec.support import layout

IO_ENV = "PYREC_IO"
TABLES_IO_ENV = "PYREC_TABLES_IO"
OUTPUT_IO_ENV = "PYREC_OUTPUT_IO"
TABLES_ENV = "PYREC_TABLES"
OUTPUT_ENV = "PYREC_NPZ"
IO_MODES = ("text", "npy")
DEFAULT_TABLES_IO = "npy"
DEFAULT_OUTPUT_IO = "text"
COPY_VERSION = 2     # 2: a copy holds its parse's messages whatever the output's mode
DEFAULT_TABLES = Path("~/.cache/pyrec/tables")
DEFAULT_OUTPUT = "pyrec_output.npz"
INDEX_NAME = "index.json"
MANIFEST_NAME = "manifest.json"
URL_ENV = "PYREC_TABLES_URL"
LOG_VERSION = 1
SCREEN_UNIT = 6      # the unit of the screen events
STAR_UNIT = -1       # Fortran's unit '*', as stored

# The kinds of event.
WRITE, SCREEN, OPEN, CLOSE, REWIND, CALL = range(6)

# The routines recorded as calls: the converter calls these functions on the recorded arguments.
REPLAY_ROUTINES = {
    "putmodel2": "pyrec._translated.io.putmodel2:putmodel2",
    "stitch_lines": "pyrec._translated.io.stitch:stitch_lines",
    "wrtout_write": "pyrec._translated.io.wrtout:wrtout_write",
}
ROUTINE_IDS = list(REPLAY_ROUTINES)   # a call event's unit is its routine's place here

mode = "text"                    # the tables' mode (start()): text, npy, or check
recorder = None                  # the Recorder while recording, else None
checked = []                     # (reader, copy, result) of each table checked in the `check` mode
used = []                        # (reader, copy, "loaded" or "written") of each binary copy used on the NPY path
_warned = False                  # whether the tables folder's failure has been said (once a run)


# --- The run's mode -----------------------------------------------------------------------------------------------

def _env_mode(name: str, default: str) -> str:
    """One mode variable's value (`default` when unset or empty)."""
    value = os.environ.get(name, "").strip().lower() or default
    if value not in IO_MODES:
        raise SystemExit(f"pyrec: {name}={value!r}: expected one of {', '.join(IO_MODES)}")
    return value


def io_modes_from_env() -> tuple[str, str]:
    """The run's modes for the tables and the output: `PYREC_TABLES_IO` and `PYREC_OUTPUT_IO`, else `PYREC_IO` for
    both, else the defaults (binary tables, text output).

    Returns
    -------
    tables : str
        `text` or `npy`.
    output : str
        `text` or `npy`.

    """
    both = _env_mode(IO_ENV, "") if os.environ.get(IO_ENV, "").strip() else None
    tables = _env_mode(TABLES_IO_ENV, both or DEFAULT_TABLES_IO)
    output = _env_mode(OUTPUT_IO_ENV, both or DEFAULT_OUTPUT_IO)
    return tables, output


def start(io_mode: str, output: str | None = None, record: bool | None = None) -> None:
    """Set the tables' mode, and start recording the output when asked.

    Parameters
    ----------
    io_mode : str
        The tables' mode: `text` or `npy`; `check` (scripts/tables_to_npy.py) parses the text tables and compares
        them with their binary copies.
    output : str or None
        The NPZ file of the recorded output (`PYREC_NPZ`, else DEFAULT_OUTPUT in the current folder).
    record : bool or None
        Whether to record the output (None: when io_mode is `npy`, the whole NPY path).

    """
    global mode, recorder
    if io_mode not in IO_MODES + ("check",):
        raise ValueError(f"unknown I/O mode {io_mode!r}")
    mode = io_mode
    if record is None:
        record = io_mode == "npy"
    if record and recorder is None:
        path = Path(output or os.environ.get(OUTPUT_ENV) or DEFAULT_OUTPUT).resolve()
        recorder = Recorder(path)
        recorder.capture_screen()
        atexit.register(finish)


def finish() -> Path | None:
    """Save the recorded events to their NPZ file (once) and stop recording.

    Returns
    -------
    Path or None
        The file written, or None when nothing was recorded.

    """
    global recorder
    rec = recorder
    if rec is None:
        return None
    recorder = None
    rec.release_screen()
    rec.save()
    return rec.path


def recording() -> bool:
    """Whether output is being recorded (the NPY path)."""
    return recorder is not None


def record_call(routine: str, args: dict, state: dict | None = None) -> None:
    """Record a call of an output routine, to be called again by the converter.

    Parameters
    ----------
    routine : str
        A key of REPLAY_ROUTINES.
    args : dict
        The arguments by name: arrays (copied here), or int, float, bool, or str values.
    state : dict or None
        Module values the routine reads, as {'module.name': value} (set by the converter before the call).

    """
    recorder.call(routine, args, state or {})


# --- Recording ----------------------------------------------------------------------------------------------------

class Screen:
    """sys.stdout's stand-in while recording: what is printed becomes SCREEN events, in order with the rest.

    Parameters
    ----------
    rec : Recorder
        The recorder the text goes to.

    """

    encoding = "utf-8"

    def __init__(self, rec: "Recorder") -> None:
        self.rec = rec

    def write(self, text: str) -> int:
        """Record text as printed (and print it too when the recorder only listens: Recorder.tee)."""
        self.rec.text(SCREEN, SCREEN_UNIT, text)
        if self.rec.tee and self.rec._stdout is not None:
            self.rec._stdout.write(text)
        return len(text)

    def flush(self) -> None:
        """Nothing to flush."""

    def isatty(self) -> bool:
        """Not a terminal."""
        return False


class Recorder:
    """The run's events, in order: writes to units, screen text, opens, closes, rewinds, and recorded calls.

    Parameters
    ----------
    path : Path
        The NPZ file the events are saved to.

    Attributes
    ----------
    kinds, units, refs : list of int
        Each event's kind, unit (for a call, the routine's place in ROUTINE_IDS), and index (into texts, or, for a
        call, into its routine's calls).
    texts : list of str
        The text events' texts (a record's text; for an open, the file name and status joined by a NUL).
    calls : dict
        For each routine, the recorded calls: (arguments, module values) pairs.
    written : set
        The units written to, and the file names they hold (a read of one stops the run).
    tee : bool
        Whether the writes also happen (a table's parse heard while the output is written as text), rather than
        being recorded instead.

    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.kinds = []
        self.units = []
        self.refs = []
        self.texts = []
        self.calls = {}
        self.written = set()
        self.names = {}
        self.tee = False
        self._stdout = None

    def capture_screen(self) -> None:
        """Send sys.stdout to this recorder."""
        sys.stdout.flush()
        self._stdout = sys.stdout
        sys.stdout = Screen(self)

    def release_screen(self) -> None:
        """Give sys.stdout back."""
        if self._stdout is not None and isinstance(sys.stdout, Screen):
            sys.stdout = self._stdout
        self._stdout = None

    def text(self, kind: int, unit, text: str) -> None:
        """Record a WRITE, SCREEN, OPEN, CLOSE, or REWIND event."""
        self.kinds.append(kind)
        self.units.append(STAR_UNIT if unit == '*' else unit)
        self.refs.append(len(self.texts))
        self.texts.append(text)
        if kind == WRITE:
            self.written.add(unit)
            name = self.names.get(unit)
            if name is not None:
                self.written.add(name)
        elif kind == OPEN:
            name = text.split("\0")[0]
            self.names[unit] = name
            if name in self.written:
                self.written.add(unit)
            else:
                self.written.discard(unit)

    def call(self, routine: str, args: dict, state: dict) -> None:
        """Record a call: its arguments (arrays copied) and the module values it reads."""
        if routine not in REPLAY_ROUTINES:
            raise KeyError(f"no converter for {routine!r}")
        args = {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in args.items()}
        calls = self.calls.setdefault(routine, [])
        self.kinds.append(CALL)
        self.units.append(ROUTINE_IDS.index(routine))
        self.refs.append(len(calls))
        calls.append((args, state))

    def mark(self) -> int:
        """The number of events so far."""
        return len(self.kinds)

    def events_since(self, n: int) -> list:
        """The text events recorded since mark() returned n, as (kind, unit, text) triples."""
        return [(self.kinds[i], self.units[i], self.texts[self.refs[i]])
                for i in range(n, len(self.kinds)) if self.kinds[i] != CALL]

    def save(self) -> None:
        """Write the events to self.path as NPZ (uncompressed)."""
        arrays = {
            "log_version": np.array(LOG_VERSION),
            "cwd": np.array(os.getcwd()),
            "kinds": np.array(self.kinds, dtype=np.int8),
            "units": np.array(self.units, dtype=np.int64),
            "refs": np.array(self.refs, dtype=np.int64),
        }
        arrays.update(_pack_texts(self.texts, "text"))
        for routine, calls in self.calls.items():
            arrays.update(_pack_calls(routine, calls))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, self.path)


def _pack_texts(texts: list, prefix: str) -> dict:
    """Texts as one UTF-8 byte array and the offsets of each text in it."""
    encoded = [t.encode("utf-8") for t in texts]
    offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
    np.cumsum([len(b) for b in encoded], out=offsets[1:])
    return {f"{prefix}.bytes": np.frombuffer(b"".join(encoded), dtype=np.uint8),
            f"{prefix}.offsets": offsets}


def _unpack_texts(data, prefix: str) -> list:
    """The texts packed by _pack_texts."""
    blob = data[f"{prefix}.bytes"].tobytes()
    offsets = data[f"{prefix}.offsets"].tolist()
    return [blob[offsets[i]:offsets[i + 1]].decode("utf-8") for i in range(len(offsets) - 1)]


def _pack_calls(routine: str, calls: list) -> dict:
    """One routine's recorded calls as arrays: each array argument's values joined end to end with each call's
    shape; each scalar argument (and module value) as a 1-D array of one value per call."""
    out = {}
    names = list(calls[0][0])
    state_names = list(calls[0][1])
    out[f"{routine}/args"] = np.array(names)
    out[f"{routine}/state"] = np.array(state_names, dtype=str)
    for name in names:
        values = [args[name] for args, _ in calls]
        if isinstance(values[0], np.ndarray):
            out[f"{routine}/{name}.data"] = np.concatenate([v.ravel() for v in values])
            out[f"{routine}/{name}.shape"] = np.array([v.shape for v in values], dtype=np.int64)
        else:
            out[f"{routine}/{name}"] = np.array(values)
    for name in state_names:
        out[f"{routine}/state/{name}"] = np.array([state[name] for _, state in calls])
    return out


def _unpack_calls(data, routine: str) -> list:
    """The recorded calls of one routine, as (arguments, module values) pairs of Python values and arrays."""
    names = data[f"{routine}/args"].tolist()
    state_names = data[f"{routine}/state"].tolist()
    columns = {}
    ncalls = None
    for name in names:
        if f"{routine}/{name}.data" in data:
            flat = data[f"{routine}/{name}.data"]
            shapes = data[f"{routine}/{name}.shape"]
            sizes = np.prod(shapes, axis=1) if shapes.shape[1] else np.ones(len(shapes), dtype=np.int64)
            starts = np.concatenate([[0], np.cumsum(sizes)])
            columns[name] = [flat[starts[i]:starts[i + 1]].reshape(shapes[i]) for i in range(len(shapes))]
        else:
            columns[name] = data[f"{routine}/{name}"].tolist()
        ncalls = len(columns[name])
    states = {name: data[f"{routine}/state/{name}"].tolist() for name in state_names}
    return [({name: columns[name][i] for name in names}, {name: states[name][i] for name in state_names})
            for i in range(ncalls or 0)]


# --- Binary tables ------------------------------------------------------------------------------------------------

def tables_dir() -> Path:
    """The binary tables' folder: `PYREC_TABLES`, else DEFAULT_TABLES (created when needed)."""
    return Path(os.environ.get(TABLES_ENV) or DEFAULT_TABLES).expanduser()


def _read_index(folder: Path) -> dict:
    """The (path, size, mtime) index of the tables' hashes; empty if missing or unreadable."""
    try:
        return json.loads((folder / INDEX_NAME).read_text())
    except (OSError, ValueError):
        return {}


def file_hash(path: str, index: dict | None = None) -> tuple[str, bool]:
    """A file's SHA-256, taken from the index when its size and mtime are unchanged, else computed.

    Parameters
    ----------
    path : str
        The file.
    index : dict or None
        The index ({absolute path: [size, mtime_ns, sha256]}), updated in place when the hash is computed.

    Returns
    -------
    sha : str
        The hex digest.
    computed : bool
        Whether the file was read (the index had no valid entry).

    """
    full = str(Path(path).resolve())
    st = os.stat(full)
    entry = None if index is None else index.get(full)
    if entry is not None and entry[0] == st.st_size and entry[1] == st.st_mtime_ns:
        return entry[2], False
    with open(full, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if index is not None:
        index[full] = [st.st_size, st.st_mtime_ns, sha]
    return sha, True


_manifests: dict = {}


def manifest(folder: Path) -> dict:
    """The tables folder's manifest (MANIFEST_NAME), read once; empty if there is none."""
    key = str(folder)
    if key not in _manifests:
        try:
            _manifests[key] = json.loads((folder / MANIFEST_NAME).read_text())
        except (OSError, ValueError):
            _manifests[key] = {}
    return _manifests[key]


def manifest_entry(path: str, folder: Path) -> str | None:
    """The manifest's name for a text file (its path under YREC's input/): the longest that ends the path."""
    p = "/" + Path(path).as_posix().lstrip("/")
    names = [rel for rel in manifest(folder).get("files", {}) if p.endswith("/" + rel)]
    return max(names, key=len) if names else None


def _text_hash(path: str, index: dict, folder: Path) -> tuple[str, bool]:
    """A text file's SHA-256: the file's own, else (no file: a run without YREC's tables) the manifest's."""
    if os.path.exists(path):
        return file_hash(path, index)
    rel = manifest_entry(path, folder)
    if rel is None:
        raise FileNotFoundError(f"{path}: no such table, and none of that name in the tables' manifest "
                                f"({folder / MANIFEST_NAME})")
    return manifest(folder)["files"][rel]["sha256"], False


def fetch(name: str, folder: Path, url: str | None = None) -> Path:
    """Fetch a set's file (a copy, or a text file under text/) into the tables folder from `url` (default URL_ENV),
    its SHA-256 checked against the manifest's; the file's path.

    Raises
    ------
    FileNotFoundError
        Without an address, or when the manifest does not list the file.
    ValueError
        When the fetched file's SHA-256 is not the manifest's (the file is not kept).

    """
    import urllib.request
    url = url or os.environ.get(URL_ENV)
    entry = manifest(folder).get("copies", {}).get(name) or manifest(folder).get("text", {}).get(name)
    if not url or entry is None:
        raise FileNotFoundError(f"{name}: not in {folder}, and no address to fetch it from ({URL_ENV}) or no entry "
                                f"for it in the manifest")
    target = folder / name
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url.rstrip("/") + "/" + name, headers={"User-Agent": "pyrec"})
    tmp = target.with_name(f".{target.name}.{os.getpid()}.part")
    with urllib.request.urlopen(request, timeout=120) as r, open(tmp, "wb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: r.read(1 << 20), b""):
            digest.update(block)
            f.write(block)
    if digest.hexdigest() != entry["sha256"]:
        tmp.unlink()
        raise ValueError(f"{name}: fetched from {url}, but its SHA-256 is not the manifest's")
    os.replace(tmp, target)
    return target


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    """Write a file through a temporary name in its folder, then rename it (safe when runs share the folder)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp{path.suffix}")
    write(tmp)
    os.replace(tmp, path)


def cached_table(reader: str, version: int, paths: list, targets: dict, parse: Callable[[], None],
                 inputs: tuple = ()) -> bool:
    """Fill a table reader's targets from its binary copy, or parse the text and write the copy (NPY path only).

    On the text path, parse() runs and nothing else happens.

    Parameters
    ----------
    reader : str
        The reader's name (the copy's name starts with it).
    version : int
        The reader's table version, raised when its parsing or its targets change.
    paths : list of str
        The text file(s) the parsing reads.
    targets : dict
        The values the parsing fills, {name: (module, attribute)}: arrays (filled in place) or scalars.
    parse : callable
        The parsing, as on the text path (no arguments).
    inputs : tuple of np.ndarray
        Module arrays the parsing reads (their bytes are part of the copy's key).

    Returns
    -------
    bool
        True when the targets came from a binary copy, False when the text was parsed.

    """
    global recorder
    if mode not in ("npy", "check"):
        parse()
        return False
    folder = tables_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        _warn_folder(folder, err)
        parse()
        return False
    index = _read_index(folder)
    key = hashlib.sha256(f"{reader}:{version}:{COPY_VERSION}".encode())
    changed = False
    missing = [p for p in paths if not os.path.exists(p)]
    for path in paths:
        sha, computed = _text_hash(path, index, folder)
        changed |= computed
        key.update(sha.encode())
    for arr in inputs:
        key.update(np.ascontiguousarray(arr).tobytes())
    copy = folder / f"{reader}-v{version}-{key.hexdigest()[:24]}.npz"
    if changed:
        try:
            _write_atomic(folder / INDEX_NAME, lambda p: p.write_text(json.dumps(index, indent=0)))
        except OSError as err:
            _warn_folder(folder, err)

    # The check (scripts/tables_to_npy.py --check): the text parsed, its values compared with the copy's.
    if mode == "check":
        parse()
        checked.append((reader, copy, _compare_targets(copy, targets)))
        return False

    # Without the text (a run on a set of tables alone), the copy is the only source: fetched when missing.
    if missing and not copy.exists():
        fetch(copy.name, folder)

    # A binary copy: the targets filled from it, its messages recorded again.
    if copy.exists():
        with np.load(copy) as data:
            if _fill_targets(data, targets):
                used.append((reader, copy, "loaded"))
                if "events.kinds" in data:
                    texts = _unpack_texts(data, "events")
                    events = [('*' if unit == STAR_UNIT else unit, kind, text) for kind, unit, text
                              in zip(data["events.kinds"].tolist(), data["events.units"].tolist(), texts)]
                    for unit, kind, text in events:
                        if recorder is not None:
                            recorder.text(kind, unit, text)
                        else:
                            _do_event(kind, unit, text)
                return True

    if missing:
        raise FileNotFoundError(f"{copy.name} does not fit {reader}'s targets, and its text is missing: {missing}")

    # No copy (or one that does not fit): parse the text, then write the copy. The parse's messages are kept in
    # the copy: recorded with the output, or, when the output is written as text, heard by a recorder that lets
    # the writes happen (tee).
    tee = None
    if recorder is None:
        tee = Recorder(Path(os.devnull))
        tee.tee = True
        recorder = tee
        tee.capture_screen()
    n0 = recorder.mark()
    try:
        parse()
    finally:
        events = recorder.events_since(n0)
        if tee is not None:
            tee.release_screen()
            recorder = None
    arrays = {f"t/{name}": np.array(getattr(mod, attr)) for name, (mod, attr) in targets.items()}
    arrays["source"] = np.array([str(Path(p).resolve()) for p in paths])
    if events:
        arrays["events.kinds"] = np.array([e[0] for e in events], dtype=np.int8)
        arrays["events.units"] = np.array([STAR_UNIT if e[1] == '*' else e[1] for e in events], dtype=np.int64)
        arrays.update(_pack_texts([e[2] for e in events], "events"))
    try:
        _write_atomic(copy, lambda p: np.savez(p, **arrays))
    except OSError as err:
        _warn_folder(folder, err)
        return False
    used.append((reader, copy, "written"))
    return False


def _warn_folder(folder: Path, err: OSError) -> None:
    """Say once on stderr that the tables folder cannot be used (the run goes on with the text tables)."""
    global _warned
    if not _warned:
        _warned = True
        print(f"pyrec: binary tables not written to {folder} ({err.strerror or err}); reading the text tables "
              f"(set {TABLES_ENV} to a writable folder, or {TABLES_IO_ENV}=text)", file=sys.stderr)


def _do_event(kind: int, unit, text: str) -> None:
    """A recorded text event done for real, as the converter does it (a copy's messages, when the output is written
    as text)."""
    from pyrec._translated.io import iounits_mod
    if kind == WRITE:
        iounits_mod.write(unit, text)
    elif kind == SCREEN:
        sys.stdout.write(text)
    elif kind == OPEN:
        name, status = text.split("\0")
        iounits_mod.open(unit, name, status=status)
    elif kind == CLOSE:
        iounits_mod.close(unit)
    elif kind == REWIND:
        iounits_mod.rewind(unit)


def _compare_targets(copy: Path, targets: dict) -> str:
    """Whether the targets' values (just parsed) equal a binary copy's, bit for bit: `equal`, `missing` (no copy),
    or the names that differ."""
    if not copy.exists():
        return "missing"
    differ = []
    with np.load(copy) as data:
        for name, (mod, attr) in targets.items():
            key = f"t/{name}"
            value = np.array(getattr(mod, attr))
            if (key not in data or data[key].dtype != value.dtype or data[key].shape != value.shape
                    or data[key].tobytes() != value.tobytes()):
                differ.append(name)
    return "equal" if not differ else "differs: " + ", ".join(differ)


def _fill_targets(data, targets: dict) -> bool:
    """Fill the targets from a copy's arrays: arrays in place, scalars set as Python values. False (and nothing
    changed) if the copy does not hold every target with the same shape and dtype."""
    loaded = {}
    for name, (mod, attr) in targets.items():
        key = f"t/{name}"
        if key not in data:
            return False
        value = data[key]
        current = getattr(mod, attr)
        if isinstance(current, np.ndarray):
            if value.shape != current.shape or value.dtype != current.dtype:
                return False
        elif value.shape != ():
            return False
        loaded[name] = value
    for name, (mod, attr) in targets.items():
        current = getattr(mod, attr)
        if isinstance(current, np.ndarray):
            current[...] = loaded[name]
        else:
            setattr(mod, attr, type(current)(loaded[name].item()))
    return True


# --- The converter ------------------------------------------------------------------------------------------------

def load_events(path: str) -> tuple[dict, list]:
    """Read a recorded run's NPZ.

    Parameters
    ----------
    path : str
        The NPZ file written by finish().

    Returns
    -------
    info : dict
        `cwd`, the run's folder (fort.N files are written there), and `log_version`.
    events : list of tuple
        (kind, unit, text) for a text event; (CALL, routine, (arguments, module values)) for a call.

    """
    with np.load(path) as data:
        info = {"cwd": str(data["cwd"]), "log_version": int(data["log_version"])}
        if info["log_version"] != LOG_VERSION:
            raise ValueError(f"{path}: layout version {info['log_version']}, expected {LOG_VERSION}")
        texts = _unpack_texts(data, "text")
        kinds = data["kinds"].tolist()
        units = data["units"].tolist()
        refs = data["refs"].tolist()
        calls = {ROUTINE_IDS[u]: _unpack_calls(data, ROUTINE_IDS[u])
                 for u in set(units[i] for i in range(len(kinds)) if kinds[i] == CALL)}
    events = []
    for kind, unit, ref in zip(kinds, units, refs):
        if kind == CALL:
            events.append((CALL, ROUTINE_IDS[unit], calls[ROUTINE_IDS[unit]][ref]))
        else:
            events.append((kind, '*' if unit == STAR_UNIT else unit, texts[ref]))
    return info, events


def replay(path: str, move: tuple | None = None, screen=None) -> int:
    """Write the text files and the screen of a recorded run: its events in order, through iounits_mod, with the
    recorded calls made again on their arguments (the same formatting code as the text path).

    Parameters
    ----------
    path : str
        The NPZ file written by the run.
    move : tuple of (str, str) or None
        (FROM, TO): file names starting with FROM are written under TO instead (the texts are not changed).
    screen : file or None
        Where the screen's text goes (sys.stdout when None).

    Returns
    -------
    int
        The number of events replayed.

    """
    from pyrec._translated.io import iounits_mod

    global mode
    if recorder is not None:
        raise RuntimeError("replay() while recording")
    mode = "text"
    info, events = load_events(path)
    functions = {}
    for routine, target in REPLAY_ROUTINES.items():
        module, name = target.split(":")
        functions[routine] = (module, name)
    out = screen if screen is not None else sys.stdout
    cwd = info["cwd"]
    if move is not None and cwd.startswith(move[0]):
        cwd = move[1] + cwd[len(move[0]):]
    old_cwd = os.getcwd()
    old_stdout = sys.stdout
    os.chdir(cwd)
    sys.stdout = out
    iounits_mod.lazy_open(True)
    try:
        for kind, unit, payload in events:
            if kind == WRITE:
                iounits_mod.write(unit, payload)
            elif kind == SCREEN:
                out.write(payload)
            elif kind == OPEN:
                name, status = payload.split("\0")
                if move is not None and name.startswith(move[0]):
                    name = move[1] + name[len(move[0]):]
                iounits_mod.open(unit, name, status=status)
            elif kind == CLOSE:
                iounits_mod.close(unit)
            elif kind == REWIND:
                iounits_mod.rewind(unit)
            else:
                args, state = payload
                for qual, value in state.items():
                    mod_name, attr = qual.rsplit(".", 1)
                    setattr(layout.module(mod_name), attr, value)
                module, name = functions[unit]
                getattr(importlib.import_module(module), name)(**args)
    finally:
        for unit in list(iounits_mod._units):
            iounits_mod.close(unit)
        iounits_mod.lazy_open(False)
        sys.stdout.flush()
        sys.stdout = old_stdout
        os.chdir(old_cwd)
    return len(events)
