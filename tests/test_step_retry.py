"""A negative surface luminosity in CRRECT (YREC's DLOG10 gives a NaN there): the equation of state then gives a NaN,
and MAIN retries the step with half its length and goes on, as YREC does. YREC 9568e13 (gfortran 13.2) was seen to do
so in a run whose corrections left the luminosity negative: five retries, then its own message.

The run is a new process of its own (about 20 s on a warm Numba cache, 2-3 min into an empty one).

    YREC=<the clone> python -m pytest tests/test_step_retry.py     # from a working folder under build/

"""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pyrec.crrect import _log10, _nan

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'

# The ZAMS case with the surface's luminosity made negative once, at the 40th call of CRRECT that solves the interior.
_SCRIPT = """
import inspect
import sys
from pyrec import main as driver
crrect, names, calls = driver.crrect, list(inspect.signature(driver.crrect).parameters), [0]


def patched(*args):
    a = dict(zip(names, args))
    if a['niter'] > 0:
        calls[0] += 1
        if calls[0] == 40:
            a['hl'][a['m']] = -a['hl'][a['m']]
    return crrect(*args)


driver.crrect = patched
driver.main()
"""


def test_log10_and_nan():
    """Fortran's DLOG10 of a negative number and of zero, and its spelling of a NaN."""

    assert math.isnan(_log10(-1.0)) and _log10(0.0) == -math.inf and _log10(2.0) == math.log10(2.0)
    assert _nan(f'{math.nan:9.2E}{math.nan:10.5f}') == '      NaN       NaN'


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_negative_surface_luminosity_retries_the_step(tmp_path):
    """One retry, and the run reaches the ZAMS."""

    script = tmp_path / 'run.py'
    script.write_text(_SCRIPT)
    exe = tmp_path / 'exe.sh'
    exe.write_text(f'#!/bin/bash\nexec {sys.executable} {script} "$@"\n')
    exe.chmod(0o755)
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / 'run'
    subprocess.run(['bash', str(root / 'bench' / 'run_case.sh'), str(exe), str(ZAMS.with_suffix('.nml1')),
                    str(ZAMS.with_suffix('.nml2')), str(out)], timeout=1800, check=False,
                   env={**os.environ, 'YREC': str(YREC), 'PYTHONPATH': str(root)})
    assert (out / 'status.txt').read_text().startswith('exit 0'), (out / 'stdout.txt').read_text()[-3000:]
    short = next(out.rglob('*.short')).read_text(errors='replace')
    assert short.count('FAILED TO CONVERGE; RETRY') == 1 and 'EQUATION OF STATE GAVE NaN AT SHELL' in short
    assert 'nan' not in short


def _coefft_at_one_point(monkeypatch, coefft, eqstat):
    """COEFFT's plain code on a star of one shell, with `eqstat` for its equation of state."""
    import inspect

    import numpy as np
    monkeypatch.setattr(coefft.accel, 'USE_NUMBA', False)
    monkeypatch.setattr(coefft, 'eqstat', eqstat)
    names = list(inspect.signature(coefft.coefft).parameters)
    scalars = dict(delts=1.0e10, m=1, latmo=False, lderiv=True, lmix=False, locond=True, ksaha=0, jenv=1,
                   teffl=3.76, cmixl=1.9, ieosnan=0)
    arrays = {n: np.full(4, 1.0) for n in names if n not in scalars}
    arrays.update(tlumx=np.zeros(9), hcomp=np.full((16, 4), 0.01), hkerot=np.zeros(4), hkeroto=np.zeros(4),
                  hmax=np.zeros(8), lc=np.zeros(4, dtype=bool))
    return coefft.coefft(*(scalars[n] if n in scalars else arrays[n] for n in names))


def test_coefft_keeps_its_saved_values_from_call_to_call(monkeypatch):
    """COEFFT's locals are SAVE'd: at the first shell, the equation of state takes D, QCP, DELA, QDT, QDP, and the
    second derivatives as the last call left them (EQRELV returns them so where it does not converge), also when that
    call ended at a shell with a NaN."""
    import numpy as np
    from pyrec import coefft
    monkeypatch.setattr(coefft, '_cs', np.zeros(coefft.NCS))
    seen = []

    def eqstat(*args):
        seen.append(args)
        nan = float('nan')
        #      t    p    dl   d    beta betai b14  rmu  amu  emu  eta  qdt  qdp  qcp  dela qdtt ... qcpp, ksaha
        return (1.0, 1.0, 0.5, 3.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, -1.1, 1.2, 1.3, nan, 1.4, 1.5, 1.6, 1.7, 1.8,
                1.9, 0)
    for _ in range(2):
        assert _coefft_at_one_point(monkeypatch, coefft, eqstat)[-1] == 1          # the shell with the NaN
    first, second = seen
    # EQSTAT's arguments: ..., D (6th), ..., QDT, QDP, QCP, DELA, QDTT, QDTP, QAT, QAP, QCPT, QCPP (17th to 26th).
    assert first[5] == 0.0 and first[16:26] == (0.0,) * 10
    assert second[5] == 3.0 and second[16:19] == (-1.1, 1.2, 1.3) and second[19] != second[19]
    assert second[20:26] == (1.4, 1.5, 1.6, 1.7, 1.8, 1.9)


def test_the_short_files_reals_are_written_as_gfortran_writes_them():
    """1PEw.d of CRRECT's lines: checked against gfortran 13.2 (an exponent of three digits, infinities, NaN)."""
    import math
    from pyrec.crrect import _e
    assert [_e(v, 9, 2) for v in (1.234e100, -1.234e100, 1.234e-105, -1.5e3, 0.0, math.inf, -math.inf, math.nan)] == [
        ' 1.23+100', '-1.23+100', ' 1.23-105', '-1.50E+03', ' 0.00E+00', ' Infinity', '-Infinity', '      NaN']


def test_a_file_that_may_not_be_written_is_read(tmp_path):
    """An OPEN with no STATUS of a read-only file connects it for reading, as gfortran's runtime does."""
    from pyrec import iounits_mod
    table = tmp_path / 'table.dat'
    table.write_text('1.0\n')
    table.chmod(0o444)
    iounits_mod.open(97, table)
    try:
        assert iounits_mod._file(97).readline() == '1.0\n'
    finally:
        iounits_mod.close(97)
