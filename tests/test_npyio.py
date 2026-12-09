"""Tests of the NPY path (pyrec/support/npyio.py): binary table copies and recorded output.

    python -m pytest tests/test_npyio.py      # about 3 s; the table tests skip without the YREC clone's input

Functions
---------
test_table_copies : Each table's binary copy loads to arrays equal, bit for bit, to the text's parse.
test_replay_matches_text : Output recorded and replayed (putmodel2, stitch's lines, wrtout's lines, plain writes,
    a rewind, and the screen) is byte for byte the text path's.
test_io_modes_from_env : The switches: binary tables and text output by default; PYREC_IO sets both; each of the
    two variables overrides it.
test_copy_keeps_messages : With binary tables and text output, a parse's messages are written as on the text path,
    kept in the copy, and written again, the same, when the copy is used.
test_unwritable_folder : A tables folder that cannot be made: the text parsed, the run goes on, one warning.
test_old_opened_read_only : A file opened with STATUS='OLD' cannot be written.
test_fortran_real : A real read as gfortran reads it, in every form (iounits_mod.fortran_real).

"""

import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from pyrec._translated.eos import ccr_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.eos import eos06misc_mod
from pyrec._translated.io import iounits_mod
from pyrec.support import npyio
from pyrec._translated.eos import readcoeos06
from pyrec._translated.io import setups
from pyrec._translated.io import stitch
from pyrec._translated.io import wrtout
from pyrec._translated.io.putmodel2 import putmodel2

# The YREC clone's tables (the project folder's layout: ../yrec beside the repository), or YREC_INPUT.
YREC_INPUT = Path(os.environ.get("YREC_INPUT",
                                Path(os.environ.get("YREC", Path(__file__).resolve().parents[2] / "yrec")) / "input"))
FERMI = YREC_INPUT / "eos/yale/FERMI.TAB"
OPAL06 = YREC_INPUT / "eos/opal2006/EOSOPAL06Z0.016492"
EOS_UNIT = 49    # IOPALE in YREC
SHORT_UNIT = 98  # a scratch unit for the readers' messages
JSHELLS = 40     # the synthetic model's shells


def _snapshot(targets: dict) -> dict:
    """Copies of the targets' current values."""
    return {name: np.array(getattr(mod, attr)) for name, (mod, attr) in targets.items()}


def _restore(targets: dict, saved: dict) -> None:
    """The targets set back to saved values."""
    for name, (mod, attr) in targets.items():
        if isinstance(getattr(mod, attr), np.ndarray):
            getattr(mod, attr)[...] = saved[name]
        else:
            setattr(mod, attr, type(getattr(mod, attr))(saved[name].item()))


def _scramble(targets: dict) -> None:
    """The targets' arrays filled with NaN (or -1) and their scalars zeroed, so that a load must refill them."""
    for name, (mod, attr) in targets.items():
        value = getattr(mod, attr)
        if isinstance(value, np.ndarray):
            value[...] = np.nan if value.dtype.kind == "f" else -1
        else:
            setattr(mod, attr, type(value)(0))


@pytest.mark.parametrize("reader", ["setups_fermi", "readcoeos06"])
def test_table_copies(reader: str, tmp_path: Path, monkeypatch) -> None:
    """A table's binary copy loads to arrays equal bit for bit to the text's parse (through cached_table, as the
    reader calls it): parse on the text path, write the copy on the NPY path, scramble, load the copy, compare."""
    if reader == "setups_fermi":
        if not FERMI.exists():
            pytest.skip(f"no {FERMI}")
        targets = {"dval": (ccr_mod, "dval"), "etat8": (ccr_mod, "etat8"), "dtable": (ccr_mod, "dtable")}
        paths = [str(FERMI)]

        def parse():
            setups.setups_read_fermi(str(FERMI))
        inputs = ()
    else:
        if not OPAL06.exists():
            pytest.skip(f"no {OPAL06}")
        targets = readcoeos06._table_targets()
        paths = [str(OPAL06)]
        monkeypatch.setattr(iounits_mod, "iopale", EOS_UNIT)

        def parse():
            iounits_mod.open(EOS_UNIT, str(OPAL06), status="OLD")
            readcoeos06._read_tables(EOS_UNIT, SHORT_UNIT)
            iounits_mod.close(EOS_UNIT)
        inputs = (eos06misc_mod.nta, eos06misc_mod.index, np.array([readcoeos06.j]))
    saved = _snapshot(targets)
    monkeypatch.setenv(npyio.TABLES_ENV, str(tmp_path))
    try:
        # Step 1: The text path's parse.
        npyio.start("text")
        assert npyio.cached_table(reader, 1, paths, targets, parse, inputs) is False
        parsed = _snapshot(targets)

        # Step 2: The NPY path, no copy yet: the text parsed again, from the same state, and the copy written (it
        # holds the whole arrays, so their elements the parse does not reach keep the state before it).
        npyio.start("npy", record=False)
        _restore(targets, saved)
        assert npyio.cached_table(reader, 1, paths, targets, parse, inputs) is False
        assert len(list(tmp_path.glob(f"{reader}-v1-*.npz"))) == 1

        # Step 3: The NPY path with the copy: loaded, not parsed (a parse would fail here).
        _scramble(targets)
        assert npyio.cached_table(reader, 1, paths, targets, lambda: pytest.fail("parsed"), inputs) is True
        loaded = _snapshot(targets)
        for name in targets:
            assert loaded[name].dtype == parsed[name].dtype and loaded[name].shape == parsed[name].shape, name
            assert loaded[name].tobytes() == parsed[name].tobytes(), name
    finally:
        npyio.start("text")
        _restore(targets, saved)


def _model(rng: np.random.Generator) -> dict:
    """putmodel2's arguments for a synthetic model of JSHELLS shells (wide ranges, negative zeros, huge and tiny
    abundances), arrays sized beyond M as in a run."""
    n = JSHELLS + 11
    hcomp = rng.uniform(0, 1, (16, n)) * 10.0 ** rng.integers(-120, 3, (16, n))
    hcomp[5, 3] = -0.0
    hcomp[6, 4] = 0.0
    return dict(
        bl=0.123456789, cfenv=rng.normal(size=10), cmixl=1.7076, dage=rng.uniform(0, 2e5), ddage=1234.5, ftri=-1.0,
        hcomp=hcomp, hd=rng.normal(size=n), hl=rng.normal(size=n) * 1e33, hp=rng.normal(size=n) * 17,
        hr=rng.normal(size=n) * 10, hs=rng.normal(size=n) * 33, hstot=33.3, ht=rng.normal(size=n) * 7,
        iwrite=97, ishort=SHORT_UNIT, jcore=1, jenv=30, lc=rng.integers(0, 2, n).astype(bool), lexcom=True,
        lrot=False, m=JSHELLS, model=23, omega=rng.normal(size=n) * 1e-6, ps=rng.normal(size=4),
        rs=rng.normal(size=4), smass=1.0, teffl=3.76, tlumx=rng.uniform(0, 1, 9), tril=rng.normal(size=4),
        trit=rng.normal(size=4), ts=rng.normal(size=4), atm="EDD ", eos="SCDHO6", hik="OP95", ldify=False,
        ldifz=True, ldisk=False, linstb=False, ljdot0=False, alok="NONE", lovstc=True, lovste=False, lovstm=False,
        lpurez=True, lsemic=False, compmix="GS98", pdisk=0.0, tdisk=0.0, wmax=0.0)


def _write_all(folder: Path, rng_seed: int) -> None:
    """The output sequence both paths run: two models to a .last-like unit with a rewind between (as wrtlst), a
    stitched block, a track and summary line, plain writes, and screen text."""
    rng = np.random.default_rng(rng_seed)
    iounits_mod.open(97, str(folder / "a.last"), status="UNKNOWN")
    iounits_mod.open(SHORT_UNIT, str(folder / "a.short"), status="UNKNOWN")
    iounits_mod.open(96, str(folder / "a.store"), status="UNKNOWN")
    for model in (23, 24):
        args = _model(rng)
        args["model"] = model
        putmodel2(**args)
        iounits_mod.write(SHORT_UNIT, f" DUMPED MODEL{model:5d}  FILE 97")
        print(f"{model:6d}  #SHELLS={JSHELLS:4d}")
        iounits_mod.rewind(97)
    block = stitch.StitchLines(5)
    for k in range(5):
        block.set62(k, 23, k + 1, *rng.normal(size=7), bool(k % 2), True, False, False, rng.uniform(0, 1, 16))
        block.f63[k] = rng.normal(size=22) * 10.0 ** rng.integers(-50, 50, 22)
        block.f64[k] = rng.normal(size=11)
    block.write(96)
    wrtout._write(SHORT_UNIT, "model", [23, 0], [1.0, 0.7, 0.0165, 1e-5, 2345.0])
    wrtout._write(96, "1499", [23, JSHELLS], rng.normal(size=81) * 10.0 ** rng.integers(-120, 120, 81))
    iounits_mod.write(SHORT_UNIT, "\n " + "*" * 127)
    for unit in (96, 97, SHORT_UNIT):
        iounits_mod.close(unit)


def test_replay_matches_text(tmp_path: Path, monkeypatch) -> None:
    """Recorded output, replayed by the converter (npyio.replay, as scripts/npz_to_text.py), gives the text path's
    files and screen byte for byte."""
    monkeypatch.setattr(constants_mod, "clsun", 3.8418e33)
    text_dir, npy_dir = tmp_path / "text", tmp_path / "npy"
    text_dir.mkdir()
    npy_dir.mkdir()

    # Step 1: The text path, its screen captured.
    screen_text = io.StringIO()
    stdout = sys.stdout
    sys.stdout = screen_text
    try:
        npyio.start("text")
        _write_all(text_dir, 7)
    finally:
        sys.stdout = stdout

    # Step 2: The NPY path: recorded (nothing written but the empty files), then replayed.
    npyio.start("npy", output=str(tmp_path / "rec.npz"))
    try:
        _write_all(npy_dir, 7)
    finally:
        npyio.finish()
        npyio.start("text")
    assert all(f.stat().st_size == 0 for f in npy_dir.iterdir())
    screen_npy = io.StringIO()
    npyio.replay(str(tmp_path / "rec.npz"), screen=screen_npy)

    # Step 3: The same bytes.
    for name in ("a.last", "a.short", "a.store"):
        assert (npy_dir / name).read_bytes() == (text_dir / name).read_bytes(), name
    assert screen_npy.getvalue() == screen_text.getvalue()
    assert (text_dir / "a.last").read_text().count("MOD2") == 1


@pytest.mark.parametrize("env, expected", [
    ({}, ("npy", "text")),
    ({"PYREC_IO": "text"}, ("text", "text")),
    ({"PYREC_IO": "npy"}, ("npy", "npy")),
    ({"PYREC_IO": "npy", "PYREC_OUTPUT_IO": "text"}, ("npy", "text")),
    ({"PYREC_IO": "text", "PYREC_TABLES_IO": "npy"}, ("npy", "text")),
    ({"PYREC_TABLES_IO": "text", "PYREC_OUTPUT_IO": "npy"}, ("text", "npy")),
])
def test_io_modes_from_env(env: dict, expected: tuple, monkeypatch) -> None:
    """The switches: the defaults, PYREC_IO for both, and each variable overriding it."""
    for name in (npyio.IO_ENV, npyio.TABLES_IO_ENV, npyio.OUTPUT_IO_ENV):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert npyio.io_modes_from_env() == expected
    monkeypatch.setenv(npyio.OUTPUT_IO_ENV, "binary")
    with pytest.raises(SystemExit):
        npyio.io_modes_from_env()


def _messages_case(tmp_path: Path, run: str, mode: str, record: bool | None = None) -> tuple:
    """A synthetic table reader whose parse writes two lines to a unit and one to the screen, called through
    cached_table in the given mode; returns (the unit's file, the screen, whether a copy was used)."""
    table = tmp_path / "table.txt"
    if not table.exists():
        table.write_text("1.5 2.5 3.5\n")
    holder = type("Holder", (), {})()
    holder.values = np.zeros(3)
    targets = {"values": (holder, "values")}
    folder = tmp_path / run
    folder.mkdir(exist_ok=True)
    out = folder / "messages.txt"
    unit = 77

    def parse():
        holder.values[...] = np.array(table.read_text().split(), dtype=float)
        iounits_mod.write(unit, " TABLE READ")
        iounits_mod.write(unit, f" VALUES {holder.values.sum():8.3f}")
        print(" TABLE READ, ON THE SCREEN")

    screen = io.StringIO()
    stdout = sys.stdout
    sys.stdout = screen
    try:
        npyio.start(mode, record=record)
        iounits_mod.open(unit, str(out), status="UNKNOWN")
        used = npyio.cached_table("synthetic", 1, [str(table)], targets, parse)
        iounits_mod.close(unit)
    finally:
        sys.stdout = stdout
        npyio.start("text")
    assert holder.values.tolist() == [1.5, 2.5, 3.5]
    return out.read_bytes(), screen.getvalue(), used


def test_copy_keeps_messages(tmp_path: Path, monkeypatch) -> None:
    """Binary tables with text output: the parse's messages written as on the text path when the copy is made, and
    written again, the same, when it is loaded."""
    monkeypatch.setenv(npyio.TABLES_ENV, str(tmp_path / "tables"))
    text = _messages_case(tmp_path, "text", "text")
    first = _messages_case(tmp_path, "first", "npy", record=False)
    second = _messages_case(tmp_path, "second", "npy", record=False)
    assert text[2] is False and first[2] is False and second[2] is True
    assert first[:2] == text[:2] and second[:2] == text[:2]
    assert b"VALUES" in text[0] and "SCREEN" in text[1]


def test_unwritable_folder(tmp_path: Path, monkeypatch, capsys) -> None:
    """A tables folder that cannot be made (a file stands in its way): the text is parsed, as on the text path, and
    one warning goes to stderr."""
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv(npyio.TABLES_ENV, str(blocker / "tables"))
    monkeypatch.setattr(npyio, "_warned", False)
    text = _messages_case(tmp_path, "text", "text")
    for run in ("a", "b"):
        result = _messages_case(tmp_path, run, "npy", record=False)
        assert result == text
    assert capsys.readouterr().err.count("binary tables not written") == 1


def test_old_opened_read_only(tmp_path: Path) -> None:
    """A file opened with STATUS='OLD' (an input) is opened for reading only: a write fails and the file stays."""
    path = tmp_path / "input.d"
    path.write_text(" 1 2 3\n")
    unit = 78
    iounits_mod.open(unit, str(path), status="OLD")
    try:
        assert iounits_mod.read(unit) == " 1 2 3"
        with pytest.raises(io.UnsupportedOperation):
            iounits_mod.write(unit, " CHANGED")
    finally:
        iounits_mod.close(unit)
    assert path.read_text() == " 1 2 3\n"


# Fields and the values gfortran 13.2 reads from them with (F16.2) and list-directed (*) input (checked by a program
# reading each string both ways): an exponent written without its letter, as Fortran writes one of three digits; Q and
# D exponents; blanks ignored; implied decimals in a field without a decimal point, with an exponent or without; IEEE
# infinity.
_FORTRAN_REALS = [
    ('0.94922915-297', 2, '0x1.3dd8938be4f40p-987'), ('1.5+300', 2, '0x1.1eb2d66005835p+997'),
    ('1.5Q2', 2, '0x1.2c00000000000p+7'), ('15E1', 2, '0x1.8000000000000p+0'), ('15E1', 0, '0x1.2c00000000000p+7'),
    ('1.5d0', 2, '0x1.8000000000000p+0'), (' 1. 5E 2', 2, '0x1.2c00000000000p+7'), ('-.5', 2, '-0x1.0000000000000p-1'),
    ('12345', 2, '0x1.edccccccccccdp+6'), ('12345', 0, '0x1.81c8000000000p+13'),
    ('-1.5-3', 2, '-0x1.89374bc6a7efap-10'),
    ('7.', 2, '0x1.c000000000000p+2'), ('Inf', 2, 'inf'), ('    ', 2, '0x0.0p+0'),
]


@pytest.mark.parametrize("text,decimals,value", _FORTRAN_REALS)
def test_fortran_real(text: str, decimals: int, value: str) -> None:
    """iounits_mod.fortran_real reads every form of a real that gfortran's formatted and list-directed input reads,
    to the same double; a field gfortran refuses (an exponent letter without digits) raises ValueError."""
    got = iounits_mod.fortran_real(text, decimals)
    assert (got.hex() if value != 'inf' else str(got)) == value
    with pytest.raises(ValueError):
        iounits_mod.fortran_real('1.5e')
