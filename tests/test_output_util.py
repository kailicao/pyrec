"""Unit tests of the translated routines' E-format helpers against gfortran's own output.

Fortran's Ew.d edit descriptor writes a mantissa in [0.1, 1) under the default scale factor 0P (0.12345E+01) and one
digit before the point under 1P (1.2345E+00); Python's `{:w.dE}` equals 1PEw.d only. Each output file that writes a 0P
field has its own helper (each routine its own copy), and wrtout.py has one with a scale argument. This file checks all
of them against gfortran on 4,017 values under 12 widths (48,204 fields) (docs/checks/replays-setup-output.md, Fortran's
E fields without `1P`).

How: A small Fortran program reads the values (raw doubles, stream access) and writes each under every format, one
field a line; it is compiled with gfortran at test time (the test is skipped without gfortran). Each helper must give
gfortran's text exactly, field for field. The values are random over exponents -120 to 120 (a fixed seed) and edge
cases: zeros of both signs, exact rounding ties, values that round up to the next power of ten, exponents beyond 99,
the smallest normal and subnormal doubles.

    python -m pytest tests/test_output_util.py      # from any folder (gfortran on the path)

Functions
---------
values : The 4,017 test values.
gfortran_fields : gfortran's text of every value under each format.

Tests
-----
test_e0_helpers : the eleven 0P helpers against gfortran's Ew.d.
test_wrtout_e : wrtout._e (1P, and 0P on fields wide enough) against gfortran.
test_putmodel2_e1 : putmodel2._e1 against gfortran's 1PEw.d (two-digit exponents, fields wide enough).
test_e0_column : putmodel2._e0_column equals _e0 field by field.
test_e0_block : putmodel2._e0_block equals _e0(x, 16, 8) field by field, or declines (None) where _e0's other branches
    apply.
test_format60_kernel : putmodel2's kernel for the shell table (_format60, _fixed_field, _e_field) equals the %-formats
    and _e0 field by field, exact ties and the values beside a power of ten included, or declines.
test_list_real : iounits_mod.list_real against gfortran's list-directed WRITE of REAL(8) values.
test_a_nan_or_an_infinity_is_written_as_gfortran_writes_it : the fields of a value that is not finite, by itself,
    in every writer of an Ew.d field, and in a record that Python's formats wrote.
test_list_items : iounits_mod.list_items against gfortran's list-directed WRITE of texts, integers, and reals.
test_bsstep_treats_a_nan_error_as_the_fortran : bsstep's largest scaled error with a NaN among them, against
    bsstep.f compiled by gfortran: whether the step is accepted.
test_a_stop_of_getopac_is_in_the_short_file : GETOPAC's reason for a stop is written to ISHORT, and shown.

"""

import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from pyrec._translated.io import calcad, parmin, putmodel2, putstore, starin, stitch, wrtmod  # noqa: E402
from pyrec._translated.atmosphere import envint  # noqa: E402
from pyrec._translated.timestep import htimer  # noqa: E402
from pyrec._translated.control import main  # noqa: E402
from pyrec._translated.eos import readcoeos06  # noqa: E402
from pyrec._translated.io import wrtout  # noqa: E402

SEED = 20261115
N_RANDOM = 4000
# (w, d) of the formats checked: those in YREC's FORMATs on the output path, plus narrow fields where gfortran drops
# the leading 0 (w = d + 6) of a negative value.
FORMATS = ((16, 8), (23, 16), (12, 4), (13, 5), (14, 6), (11, 3), (16, 9), (10, 3), (9, 2), (24, 16), (7, 1), (11, 5))

# The 0P helpers, one per output file (docs/checks/replays-setup-output.md, Fortran's E fields without `1P`).
E0_HELPERS = {
    "stitch._e0": stitch._e0,
    "putmodel2._e0": putmodel2._e0,
    "starin._e": starin._e,
    "wrtmod._e0": wrtmod._e0,
    "main._e0p": main._e0p,
    "htimer._htimer_e0p": htimer._htimer_e0p,
    "parmin._e0": parmin._e0,
    "putstore._e0p": putstore._e0p,
    "calcad._e0p": calcad._e0p,
    "envint._e0p": envint._e0p,
    "readcoeos06._e0p": readcoeos06._e0p,
}

PROGRAM = """\
      PROGRAM EFMT
      IMPLICIT NONE
      INTEGER N, NF, I, J, W(32), D(32)
      DOUBLE PRECISION, ALLOCATABLE :: X(:)
      CHARACTER(LEN=32) FMT
      OPEN(10, FILE='formats.txt', STATUS='OLD')
      READ(10, *) N, NF
      READ(10, *) (W(J), D(J), J = 1, NF)
      CLOSE(10)
      ALLOCATE(X(N))
      OPEN(11, FILE='values.bin', ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD')
      READ(11) X
      CLOSE(11)
      OPEN(12, FILE='out0p.txt', STATUS='REPLACE')
      OPEN(13, FILE='out1p.txt', STATUS='REPLACE')
      DO J = 1, NF
         WRITE(FMT, '(A,I0,A,I0,A)') '(E', W(J), '.', D(J), ')'
         DO I = 1, N
            WRITE(12, FMT) X(I)
         END DO
         WRITE(FMT, '(A,I0,A,I0,A)') '(1PE', W(J), '.', D(J), ')'
         DO I = 1, N
            WRITE(13, FMT) X(I)
         END DO
      END DO
      CLOSE(12)
      CLOSE(13)
      END PROGRAM EFMT
"""


def values() -> np.ndarray:
    """The test values: edge cases, then random values with a fixed seed.

    Returns
    -------
    x : ndarray, shape (4017,), float64
    """
    edges = [0.0, -0.0, 1.0, -1.0, 0.1, 0.125, 1.25, 2.5, -0.375, 1.0625, 9.5, 99.5, 0.95, 0.99999999995,
             9.99999999999999e99, 1.0e100, 2.2250738585072014e-308]
    rng = np.random.default_rng(SEED)
    mant = rng.uniform(1.0, 10.0, N_RANDOM) * rng.choice([-1.0, 1.0], N_RANDOM)
    expo = rng.integers(-120, 121, N_RANDOM)
    return np.concatenate([np.array(edges), mant * 10.0 ** expo.astype(float)])


@pytest.fixture(scope="module")
def gfortran_fields(tmp_path_factory) -> dict:
    """gfortran's text of every value under each format: {(scale, w, d): list of str}."""
    if shutil.which("gfortran") is None:
        pytest.skip("gfortran not found")
    work = tmp_path_factory.mktemp("efmt")
    x = values()
    x.astype("<f8").tofile(work / "values.bin")
    (work / "formats.txt").write_text(f"{len(x)} {len(FORMATS)}\n" + " ".join(f"{w} {d}" for w, d in FORMATS) + "\n")
    (work / "efmt.f").write_text(PROGRAM)
    subprocess.run(["gfortran", "-O2", "-ffixed-line-length-132", "-o", "efmt", "efmt.f"], cwd=work, check=True)
    subprocess.run(["./efmt"], cwd=work, check=True)
    fields = {}
    for scale, name in ((0, "out0p.txt"), (1, "out1p.txt")):
        lines = (work / name).read_text().split("\n")
        for j, (w, d) in enumerate(FORMATS):
            fields[scale, w, d] = lines[j * len(x):(j + 1) * len(x)]
    return fields


def _mismatches(helper, x: np.ndarray, w: int, d: int, expected: list, skip=None) -> list:
    """The (value, helper's text, gfortran's text) where the two differ, skipping values where skip(v) is True."""
    out = []
    for v, ref in zip(x.tolist(), expected):
        if skip is not None and skip(v):
            continue
        got = helper(v, w, d)
        if got != ref:
            out.append((v, got, ref))
    return out


@pytest.mark.parametrize("name", sorted(E0_HELPERS))
def test_e0_helpers(name, gfortran_fields):
    """Each 0P helper gives gfortran's Ew.d on every value and format (4,017 x 12 fields)."""
    x = values()
    bad = []
    for w, d in FORMATS:
        bad += [(w, d) + m for m in _mismatches(E0_HELPERS[name], x, w, d, gfortran_fields[0, w, d])]
    assert not bad, f"{name}: {len(bad)} fields differ, first {bad[:5]}"


def test_wrtout_e(gfortran_fields):
    """wrtout._e under 1P on every field, and under 0P where the field holds the leading 0 (w >= d + 7: the narrow 0P
    field, where gfortran drops the 0 and wrtout writes '*'s, is not on wrtout's path;
    docs/checks/replays-setup-output.md)."""
    x = values()
    bad = []
    for w, d in FORMATS:
        bad += [(1, w, d) + m for m in _mismatches(wrtout._e, x, w, d, gfortran_fields[1, w, d])]
        if w >= d + 7:
            bad += [(0, w, d) + m for m in _mismatches(lambda v, w, d: wrtout._e(v, w, d, scale=0), x, w, d,
                                                       gfortran_fields[0, w, d])]
    assert not bad, f"{len(bad)} fields differ, first {bad[:5]}"


def test_putmodel2_e1(gfortran_fields):
    """putmodel2._e1 (Python's E format) is gfortran's 1PEw.d where the exponent has two digits (beyond 99,
    gfortran drops the E; the run's values never get there) and the field holds a negative value (w >= d + 7; in a
    narrower field gfortran writes '*'s and Python widens the field; putmodel2's formats are all wide enough)."""
    x = values()

    def big(v):
        return v != 0 and abs(int(f"{v:.16E}".split("E")[1])) >= 99

    bad = []
    for w, d in (f for f in FORMATS if f[0] >= f[1] + 7):
        bad += [(w, d) + m for m in _mismatches(putmodel2._e1, x, w, d, gfortran_fields[1, w, d], skip=big)]
    assert not bad, f"{len(bad)} fields differ, first {bad[:5]}"


def test_e0_column():
    """_e0_column equals _e0 field by field: each value twice (shared formatting) and both zeros (never shared)."""
    x = values().tolist()
    column = x + x + [0.0, -0.0, 0.0]
    for w, d in ((16, 8), (11, 5)):
        assert putmodel2._e0_column(column, w, d) == [putmodel2._e0(v, w, d) for v in column]


def test_e0_block():
    """_e0_block (the shell table's 0PE16.8 columns at once) equals _e0(x, 16, 8) field by field, zeros of both signs
    and roundings up to the next decade included; it declines (None) for an exponent of three digits or a result beyond
    E+99, which _e0's other branches write."""
    rng = np.random.default_rng(20261120)
    x = values()
    x = x[np.abs(x) < 9.0e97]
    x = x[(x == 0) | (np.abs(x) > 1.0e-99)]
    extra = [0.0, -0.0, 9.99999995e-5, -9.99999995e-5, 9.999999949e-5, 1.0, -1.0, 0.1, 1.0e-99, -1.0e-99, 5.0e97]
    more = (rng.normal(size=120000) * 10.0 ** rng.uniform(-94.0, 94.0, 120000)).tolist()
    flat = np.array(x.tolist() + extra + more)
    flat = flat[: flat.size // 12 * 12]
    a = flat.reshape(-1, 12).T.copy()                       # 12 columns, a shell per column of a.T
    got = putmodel2._e0_block(a)
    assert got == ["".join(putmodel2._e0(v, 16, 8) for v in row) for row in a.T.tolist()]
    for v in (1.0e-101, -1.0e-101, 9.99999999e98, 1.0e99):
        assert putmodel2._e0_block(np.array([[v]])) is None


def test_format60_kernel():
    """putmodel2's kernel for the shell table writes each field as the %-formats and _e0 do: F18.14, F12.9, 1PE24.16,
    and 0PE16.8, on random values, zeros of both signs, exact ties (dyadic values and odd halves of the last digit), and
    the values beside each power of ten; it declines (False, None) only what they write differently or it does not
    cover. Whole tables too, against FORMAT_60 row by row."""
    from pyrec.support import accel
    if not accel.USE_NUMBA:
        pytest.skip("the kernel needs Numba")
    rng = np.random.default_rng(20261202)
    t, out = putmodel2._work60, np.zeros((1, 32), dtype=np.uint8)

    def text(w):
        return out[0, :w].tobytes().decode("ascii")

    def check(values):
        for x in values:
            for w, d in ((18, 14), (12, 9)):
                want = "%*.*f" % (w, d, x) if math.isfinite(x) else ""
                if putmodel2._fixed_field(out, 0, 0, w, d, x, t):
                    assert text(w) == want, (x, w, d)
                else:
                    assert not math.isfinite(x) or len(want) > w or abs(x) >= 1.0e4, (x, w, d)
            if putmodel2._e_field(out, 0, 0, 24, 17, True, x, t):
                assert text(24) == "%24.16E" % x, x
            else:
                assert not math.isfinite(x) or abs(x) >= 9.999999999999999e16 or abs(x) < 1.1e-99, x
            if putmodel2._e_field(out, 0, 0, 16, 8, False, x, t):
                assert text(16) == putmodel2._e0(x, 16, 8), x
            else:                                            # exponents of three digits are written
                assert not math.isfinite(x) or abs(x) >= 9.9999999e7, x

    edge = [0.0, 0.5, 1.5, 2.5, 0.125, 1e-14, 5e-15, 1.5e-14, 2.5e-14, 4.9999999999999996e-15, 5e-10, 1e-16,
            0.99999999999999995, 9.999999999999999, 999.99999999999999, 9999.0, 1e4, 1e16, 9.9999999999999999e16, 1e17,
            99999999.5, 99999999.4, 1e8, 9.99999995e7, 5e-324, 2.2250738585072014e-308, 1e-99, 9.99999995e-100,
            1e-100, 1.7976931348623157e308, float("inf"), float("nan"), 0.1, 0.3, 1.0, 9.5, 99.5, 0.095, 2.0 ** -60,
            3 * 2.0 ** -55, 1e22]
    check(edge + [-v for v in edge])
    n = 60000
    check((rng.normal(size=n) * 10.0 ** rng.uniform(-110, 20, n)).tolist())
    check((rng.normal(size=n) * 10.0 ** rng.uniform(-323, -95, n)).tolist())          # down to the subnormals
    check((rng.integers(1, 2 ** 52, n) * 5e-324).tolist())                            # subnormals
    check((10.0 ** rng.integers(-323, -98, n) * rng.choice([1, 1 - 2.0 ** -53, 1 + 2.0 ** -52], n)).tolist())
    check(rng.uniform(-40, 40, n).tolist())
    check((rng.integers(-10 ** 17, 10 ** 17, n) / 2.0 ** rng.integers(0, 70, n)).tolist())
    check((10.0 ** rng.integers(-99, 17, n) * rng.choice([1, 1 - 2.0 ** -53, 1 + 2.0 ** -52], n)).tolist())
    check(((rng.integers(0, 10 ** 9, n) * 2 + 1) / 2.0 / 10.0 ** rng.integers(0, 15, n)).tolist())

    for m in (1, 7, 300):
        k = m + 1
        hs, hr, hp, ht, hd = (rng.uniform(-30, 40, k) for _ in range(5))
        hl = rng.normal(size=k) * 10.0 ** rng.uniform(-12, 5, k)
        omega = np.where(rng.random(k) < 0.5, 0.0, 10.0 ** rng.uniform(-12, -2, k))
        hcomp = np.abs(rng.normal(size=(16, k)) * 10.0 ** rng.uniform(-40, 0, (16, k)))
        hcomp[1:4] = rng.uniform(0, 1, (3, k))
        hcomp[rng.random((16, k)) < 0.05] = 0.0
        lc = rng.random(k) < 0.3

        def table():
            e0 = [[putmodel2._e0(v, 16, 8) for v in hcomp[j, 1:k].tolist()] for j in range(4, 16)]
            rows = zip(range(1, k), hs[1:k].tolist(), hr[1:k].tolist(), hl[1:k].tolist(), hp[1:k].tolist(),
                       ht[1:k].tolist(), hd[1:k].tolist(), omega[1:k].tolist(), [putmodel2._l1(f) for f in lc[1:k]],
                       hcomp[1, 1:k].tolist(), hcomp[2, 1:k].tolist(), hcomp[3, 1:k].tolist(), *e0)
            return "\n".join([putmodel2.FORMAT_60 % row for row in rows])

        assert putmodel2._format60(m, hs, hr, hl, hp, ht, hd, omega, lc, hcomp) == table()
    # Shells the kernel declines are written by the %-format, line by line, and the kernel resumes: exponents of three
    # digits (a helium-burning core's abundances), in single shells, in a run of shells, and in the first and last
    # shells.
    hl[3] = 1.0e-120
    hcomp[4:16, 10:60] *= 1.0e-130
    hcomp[7, 1] = 3.0e-111
    hcomp[15, m] = 5e-324
    assert putmodel2._format60(m, hs, hr, hl, hp, ht, hd, omega, lc, hcomp) == table()
    hs[5] = 1.0e6                                            # a field too narrow: the whole table to the %-formats
    assert putmodel2._format60(m, hs, hr, hl, hp, ht, hd, omega, lc, hcomp) is None


def test_list_real():
    """iounits_mod.list_real against gfortran 13.2's list-directed WRITE of REAL(8) values (`write(*,*) 'X', v`),
    recorded on OSC's Cardinal cluster; 200,000 random values also matched there."""
    from pyrec._translated.io.iounits_mod import list_real
    cases = [(10.862256063373710, '   10.862256063373710     '), (-10395705.381181145, '  -10395705.381181145     '),
             (0.0, '   0.0000000000000000     '), (-1.0, '  -1.0000000000000000     '),
             (0.1, '  0.10000000000000001     '), (0.099999, '   9.9999000000000005E-002'),
             (1e16, '   10000000000000000.     '), (1e17, '   1.0000000000000000E+017'),
             (1.234e-5, '   1.2340000000000000E-005'), (-3.5e200, '  -3.5000000000000001E+200'),
             (99999999999999999.0, '   1.0000000000000000E+017')]
    for value, text in cases:
        assert list_real(value) == text, (value, list_real(value), text)


def test_a_nan_or_an_infinity_is_written_as_gfortran_writes_it():
    """The fields of a value that is not finite, against gfortran 13.2's: by itself, in every writer of an Ew.d field
    (one that failed on it ended the run where YREC goes on), and in a record that Python's formats wrote."""
    import importlib
    from pyrec._translated.io import iounits_mod
    fields = [(math.nan, ('**', 'NaN', ' NaN', '     NaN', '      NaN')),
              (math.inf, ('**', 'Inf', ' Inf', 'Infinity', ' Infinity')),
              (-math.inf, ('**', '***', '-Inf', '    -Inf', '-Infinity'))]
    for value, texts in fields:
        assert tuple(iounits_mod.not_finite(value, w) for w in (2, 3, 4, 8, 9)) == texts
    writers = [('atmosphere.envint', '_e0p'), ('control.main', '_e0p'), ('eos.readcoeos06', '_e0p'),
               ('io.calcad', '_e0p'), ('io.parmin', '_e0'), ('io.putmodel2', '_e0'),
               ('io.putstore', '_e0p'), ('io.starin', '_e'), ('io.stitch', '_e0'),
               ('io.wrtmod', '_e0'), ('io.wrtout', '_e'), ('solver.crrect', '_e'), ('timestep.htimer', '_htimer_e0p')]
    for module, name in writers:
        write = getattr(importlib.import_module('pyrec._translated.' + module), name)
        for value, _ in fields:
            assert write(value, 14, 6) == iounits_mod.not_finite(value, 14), (module, value)
    assert iounits_mod._named(f"X={math.nan:10.6f}{-math.inf:14.3E}{math.inf:9.1f}  nano /inf/nan INFO") == (
        "X=       NaN     -Infinity Infinity  nano /inf/nan INFO")
    assert iounits_mod._named(f"{1.0:8.4f}{math.inf:8.5f}{2.0:8.4f}") == "  1.0000Infinity  2.0000"


def test_list_items():
    """iounits_mod.list_items against gfortran 13.2's list-directed WRITE of texts, integers, and reals together."""
    from pyrec._translated.io.iounits_mod import list_items
    assert list_items('#X, LogL/Lsun at R* =', 0.71961003, 0.16939739395428011, '|') == (
        ' #X, LogL/Lsun at R* =  0.71961003000000001       0.16939739395428011      |')
    assert list_items(' Setup next run, NK, X =', 4, 0.7, '|') == (
        '  Setup next run, NK, X =           4  0.69999999999999996      |')
    assert list_items('A', 'B', 7, 'C', math.nan, '|') == ' AB           7 C                       NaN |'
    assert list_items(5, '|') == '           5 |'


def test_bsstep_treats_a_nan_error_as_the_fortran():
    """bsstep's largest scaled error with a NaN among them, against bsstep.f compiled by gfortran 13.2 at -O3: whether
    the step is accepted (below 1). The patterns are those where the rules one could take differ."""
    from pyrec._translated.atmosphere.bsstep import _largest
    nan = math.nan
    accepted = {(.5, nan, .5): True, (nan, .5, .5): True, (nan, 5., .5): True, (nan, nan, .5): True,
                (5., nan, .5): False, (.5, .5, nan): False, (.5, nan, nan): False, (nan, .5, nan): False,
                (nan, nan, nan): False, (.5, .5, .5): True, (.5, 5., .5): False}
    for errors, accept in accepted.items():
        for largest in (_largest, getattr(_largest, 'py_func', _largest)):
            assert bool(largest(np.array([0., *errors]), 3) < 1.) == accept, errors
    assert [bool(_largest(np.array([0., e, .5, .5]), 1) < 1.) for e in (.5, 5., nan)] == [True, False, False]


def test_a_stop_of_getopac_is_in_the_short_file(tmp_path, monkeypatch, capsys):
    """GETOPAC's reason for a stop is written to ISHORT (list-directed), and shown."""
    from pyrec._translated.io import iounits_mod
    from pyrec._translated.opacity import getopac
    monkeypatch.setattr(iounits_mod, 'ishort', 977)
    iounits_mod.open(977, str(tmp_path / 'x.short'))
    with pytest.raises(SystemExit) as stop:
        getopac._stop(3, 'NO OPACITY TABLE CHOSEN', ' RUN STOPPED. X Z TL=', .7, .02, 6.5)
    iounits_mod.close(977)
    text = (' NO OPACITY TABLE CHOSEN RUN STOPPED. X Z TL=  0.69999999999999996        2.0000000000000000E-002'
            '   6.5000000000000000     ')
    assert stop.value.code == 3
    assert (tmp_path / 'x.short').read_text().rstrip('\n') == text and text in capsys.readouterr().err
