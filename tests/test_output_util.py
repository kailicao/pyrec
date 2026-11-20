"""Unit tests of pyrec's E-format helpers against gfortran's own output.

Fortran's Ew.d edit descriptor writes a mantissa in [0.1, 1) under the default scale factor 0P (0.12345E+01) and one
digit before the point under 1P (1.2345E+00); Python's `{:w.dE}` equals 1PEw.d only. Each output file that writes a
0P field has its own helper (each routine its own copy), and wrtout.py has one with a scale
argument. The final review of Nov 15 (tests/results.md) checked all of them against gfortran on 4,017 values
under 12 widths (48,204 fields); this file is that check as a test.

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

"""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from pyrec import calcad, envint, htimer, main, parmin, putmodel2, putstore, readcoeos06, starin, stitch, wrtmod  # noqa: E402
from pyrec import wrtout  # noqa: E402

SEED = 20261115
N_RANDOM = 4000
# (w, d) of the formats checked: those in YREC's FORMATs on the output path, plus narrow fields where gfortran drops
# the leading 0 (w = d + 6) of a negative value.
FORMATS = ((16, 8), (23, 16), (12, 4), (13, 5), (14, 6), (11, 3), (16, 9), (10, 3), (9, 2), (24, 16), (7, 1), (11, 5))

# The 0P helpers, one per output file (tests/results.md, Nov 15, 2026: the final review).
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
    """wrtout._e under 1P on every field, and under 0P where the field holds the leading 0 (w >= d + 7: the narrow
    0P field, where gfortran drops the 0 and wrtout writes '*'s, is not on wrtout's path; tests/results.md, Nov 15,
    2026: the final review)."""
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
