"""What a step does when the solver cannot go on: a network or an opacity family that fails at a point, and a negative
surface luminosity (YREC's DLOG10 gives a NaN there). In both, the step is retried with half its length, as YREC
retries it (main.f), and the run stops with YREC's own message when no retry is left. Also what COEFFT keeps between
calls, CRRECT's reals, and read-only files.

Each run is a new process of its own (about 20 s on a warm Numba cache, 2-3 min into an empty one).

    YREC=<the clone> python -m pytest tests/test_step_failures.py     # from a working folder under build/

"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'
pytestmark = pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')

_FAMILY = """
import numpy as np
from pyrec.family import PointFailure
from pyrec.physics.network import Network
from pyrec.support import accel

from pyrec.user_families import ScaledOpacity

_default_point = Network.point
_scaled_point = ScaledOpacity.point


class FailingNetwork(Network):
    # YREC's network, but its kernel reports one call (the 15,000th) as one it does not serve; its plain code then gives
    # YREC's results, or fails too.

    def __init__(self, plain_serves):
        super().__init__()
        self.calls = np.zeros(1, dtype=np.int64)
        self.plain_serves = plain_serves
        self.failures = 0

    @staticmethod
    @accel.njit(inline='always', _nrt=False)
    def point(log_density, log_temperature, composition, shell, rates, data):
        d, calls = data
        calls[0] += 1
        if calls[0] == 15000:
            nan = np.nan
            return (nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, 1)
        return _default_point(log_density, log_temperature, composition, shell, rates, d)

    @staticmethod
    @accel.njit(inline='always', _nrt=False)
    def serves(log_temperature, data):
        return True

    def kernel_args(self, saved=None):
        return (super().kernel_args(saved), self.calls)

    def kernel_args_out(self, data):
        super().kernel_args_out(data[0])

    def plain(self, *args):
        self.failures += 1
        if not self.plain_serves:
            raise PointFailure('a test')
        return super().plain(*args)


class FailingOpacity(ScaledOpacity):
    # YREC's opacity, but its kernel does not serve one call (the 15,000th), and its plain code then gives a NaN.

    def __init__(self):
        super().__init__(1.0)
        self.calls = np.zeros(2, dtype=np.int64)
        self.failures = 0

    @staticmethod
    @accel.njit(inline='always', _nrt=False)
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        d, calls = data
        calls[0] += 1
        if calls[0] == 15000:
            calls[1] = 1
            return np.nan, np.nan, np.nan, np.nan, 1
        return _scaled_point(log_density, log_temperature, x, z, composition, ionization, d)

    def serves(self, log_temperature, x, z):
        return True

    def kernel_args(self):
        return (super().kernel_args(), self.calls)

    def kernel_args_out(self, data):
        super().kernel_args_out(data[0])

    def plain(self, *args):
        if self.calls[1]:
            self.calls[1] = 0
            self.failures += 1
            return (float('nan'),) * 4
        return super().plain(*args)
"""

_SCRIPT = """
import json
import sys
from pathlib import Path
import pyrec
from failing_network import FailingNetwork, FailingOpacity
from pyrec import config as cfg
from pyrec.user_families import KramersOpacity
case, out, yrec, which = sys.argv[1:5]
settings = cfg.from_namelists(case + '.nml1', case + '.nml2', changed_only=True)
if which != 'kramers':
    settings['run']['models_per_kind_card'] = [2, 12]
network = FailingNetwork(which == 'served')
opacity = FailingOpacity()
families = {'default': None, 'kramers': {'opacity': KramersOpacity()},
            'opacity': {'opacity': opacity}}.get(which, {'network': network})
stop = ''
rows = []
try:
    model = pyrec.run(settings, out, yrec_input=Path(yrec) / 'input', yrec_start=Path(yrec) / 'startmodels',
                      process='here', families=families)
    rows = [[r['age'], r['log_luminosity'], r['log_teff']] for r in model.history.rows]
except RuntimeError as err:
    stop = str(err)
print(json.dumps(dict(rows=rows, stop=stop, failures=network.failures + opacity.failures)))
"""


def _run(tmp_path, which):
    """The script's run in a new process: its result, and the text of its .short file."""

    script = tmp_path / 'run.py'
    script.write_text(_SCRIPT)
    (tmp_path / 'failing_network.py').write_text(_FAMILY)
    out = tmp_path / which
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(out), str(YREC), which],
                          capture_output=True, text=True, timeout=1800, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1]), next(out.rglob('*.short')).read_text(errors='replace')


def test_a_network_familys_failure_retries_the_step(tmp_path):
    """A network family whose kernel does not serve one point: where its plain code gives YREC's results, the run is
    YREC's to the last bit; where that fails too, the step is retried with half its length, and the run goes on with
    finite values."""

    default, _ = _run(tmp_path, 'default')
    served, _ = _run(tmp_path, 'served')
    assert served['failures'] == 1 and served['rows'] == default['rows']
    failed, short = _run(tmp_path, 'failed')
    assert failed['failures'] == 1 and not failed['stop']
    assert short.count('USER FAMILY FAILED AT SHELL') == 1
    assert short.count('FAILED TO CONVERGE; RETRY 1') == 1 and 'RETRY 2' not in short
    assert len(failed['rows']) == len(default['rows']) and failed['rows'] != default['rows']
    assert all(v == v and abs(v) < 1e10 for row in failed['rows'] for v in row)


def test_an_opacity_familys_nan_retries_the_step(tmp_path):
    """An opacity family that gives a NaN at one point of the interior: the step is retried with half its length."""

    failed, short = _run(tmp_path, 'opacity')
    assert failed['failures'] == 1 and not failed['stop']
    assert short.count('USER FAMILY FAILED AT SHELL') == 1
    assert short.count('FAILED TO CONVERGE; RETRY 1') == 1 and 'RETRY 2' not in short
    assert all(v == v and abs(v) < 1e10 for row in failed['rows'] for v in row)


def test_a_negative_surface_luminosity_retries_the_step(tmp_path):
    """KramersOpacity in the ZAMS case, whose corrections leave the surface's luminosity negative: YREC built with the
    same opacity (9568e13, gfortran 13.2) gives a NaN in its log L, then in the equation of state, retries the step
    five times, and stops with its own message, and so does pyrec."""

    result, short = _run(tmp_path, 'kramers')
    assert result['stop'] and not result['rows']
    assert [f'RETRY {k} WITH' in short for k in range(1, 7)] == [True] * 5 + [False]
    assert short.count('EQUATION OF STATE GAVE NaN AT SHELL') == 6
    assert 'MODEL FAILED TO CONVERGE' in short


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
    from pyrec._translated.solver import coefft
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
    from pyrec._translated.solver.crrect import _e
    assert [_e(v, 9, 2) for v in (1.234e100, -1.234e100, 1.234e-105, -1.5e3, 0.0, math.inf, -math.inf, math.nan)] == [
        ' 1.23+100', '-1.23+100', ' 1.23-105', '-1.50E+03', ' 0.00E+00', ' Infinity', '-Infinity', '      NaN']


def test_a_file_that_may_not_be_written_is_read(tmp_path):
    """An OPEN with no STATUS of a read-only file connects it for reading, as gfortran's runtime does."""
    from pyrec._translated.io import iounits_mod
    table = tmp_path / 'table.dat'
    table.write_text('1.0\n')
    table.chmod(0o444)
    iounits_mod.open(97, table)
    try:
        assert iounits_mod._file(97).readline() == '1.0\n'
        with pytest.raises(SystemExit) as stop:                  # a write: the run-time error, status 2
            iounits_mod.write(97, '2.0')
        assert stop.value.code == 2
    finally:
        iounits_mod.close(97)
