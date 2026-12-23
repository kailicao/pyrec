"""The JAX opacity family (pyrec.physics.jax_opacity, an option): YREC's default tabulated after pyrec.setup and
interpolated in JAX, checked against the default and against itself. Skipped without JAX or YREC's clone.

In a new process (pyrec.setup loads the tables into the translated modules): the sample ZAMS case's settings, the
default grid tabulated, then 1000 random points of the interior tables' range off the nodes (log T 4.5 to 7.8,
log R -7.5 to 0.5, X 0.05 to 0.78, Z 0.012 to 0.028). Measured on Cardinal (Dec 17, 2026, 2789 such points): log
kappa within 0.0018 dex of the default's at the median and 0.016 at the 95th percentile; dlnkappa_dlnrho within
0.0011 and 0.014; dlnkappa_dlnt within 0.009 and 0.075. The tolerances below are about twice those.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

jax = pytest.importorskip('jax')

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'

_SCRIPT = '''
import json, sys
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec.physics.opacity import Opacity
from pyrec.physics import jax_opacity as jo
stem, out, start = sys.argv[1:4]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
settings['run']['models_per_kind_card'] = [2, 5]
settings['unmapped']['lstore'] = False
pyrec.setup(settings, output=out, yrec_start=start)
grid = jo.tabulate()
fam = jo.JaxOpacity(grid)
rng = np.random.default_rng(7)
n = 1000
lt = rng.uniform(4.5, 7.8, n); lr = rng.uniform(-7.5, 0.5, n)
x = rng.uniform(0.05, 0.78, n); z = rng.uniform(0.012, 0.028, n)
ld = lr + 3.0 * lt - 18.0
ref = Opacity()(ld, lt, x, z)
lk, dr, dt = fam.evaluate(ld, lt, x, z)
h = 1e-6
fd_r = (fam.evaluate(ld + h, lt, x, z)[0] - fam.evaluate(ld - h, lt, x, z)[0]) / (2 * h)
fd_t = (fam.evaluate(ld, lt + h, x, z)[0] - fam.evaluate(ld, lt - h, x, z)[0]) / (2 * h)
one = fam.plain(ld[0], lt[0], x[0], z[0], None, None)
import jax
g = np.asarray(jax.grad(lambda tab: fam.function(tab, ld[0], lt[0], x[0], z[0]))(fam.table))
i, j, k, m = 1, 6, 9, 40
node = fam.evaluate(grid.log_r[k] + 3.0 * grid.log_t[m] - 18.0, grid.log_t[m], grid.x[j], grid.z[i])[0]
e, er, et = np.abs(lk - ref.log_kappa), np.abs(dr - ref.dlnkappa_dlnrho), np.abs(dt - ref.dlnkappa_dlnt)
import pickle
again = pickle.loads(pickle.dumps(fam))
same = float(np.max(np.abs(again.evaluate(ld[:50], lt[:50], x[:50], z[:50])[0] - lk[:50])))
runs = {}
for label, fams in (('default', None), ('jax', {'opacity': fam})):
    h = pyrec.run(settings, out + '-' + label, families=fams, yrec_start=start, process='child').history
    runs[label] = [len(h['age']), float(np.asarray(h['log_luminosity'])[-1])]
print(json.dumps({
    'logk': [float(np.median(e)), float(np.percentile(e, 95))],
    'drho': [float(np.median(er)), float(np.percentile(er, 95))],
    'dt': [float(np.median(et)), float(np.percentile(et, 95))],
    'fd': [float(np.max(np.abs(fd_r - dr))), float(np.max(np.abs(fd_t - dt)))],
    'plain': [float(one[1] - lk[0]), float(one[0] - 10.0 ** lk[0]), float(one[2] - dr[0]), float(one[3] - dt[0])],
    'table_grad': [int(np.count_nonzero(g)), float(g.sum())],
    'node': float(abs(node - grid.log_kappa[i, j, k, m])), 'pickled': same, 'runs': runs}))
'''


@pytest.fixture(scope='module')
def measured(tmp_path_factory):
    if not ZAMS.with_suffix('.nml1').exists():
        pytest.skip('YREC clone not found (set YREC)')
    tmp = tmp_path_factory.mktemp('jax_opacity')
    script = tmp / 'probe.py'
    script.write_text(_SCRIPT)
    env = dict(os.environ)
    jax_dir = str(Path(jax.__file__).resolve().parents[1])         # JAX's own folder, wherever it is installed
    env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), jax_dir,
                                         env.get('PYTHONPATH', '')])
    env['YREC_INPUT'] = str(YREC / 'input')
    command = [sys.executable, str(script), str(ZAMS), str(tmp / 'out'), str(YREC / 'startmodels')]
    done = subprocess.run(command, env=env, capture_output=True, text=True, cwd=tmp)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_jax_family_follows_the_default_opacity(measured):
    """log kappa and its two logarithmic derivatives against YREC's default, off the grid's nodes."""
    assert measured['logk'][0] < 0.004 and measured['logk'][1] < 0.035
    assert measured['drho'][0] < 0.003 and measured['drho'][1] < 0.03
    assert measured['dt'][0] < 0.02 and measured['dt'][1] < 0.15


def test_the_jax_derivatives_are_the_interpolants_own(measured):
    """JAX's derivatives against central differences of the same interpolant (h = 1e-6 in log rho and log T)."""
    assert max(measured['fd']) < 1e-6


def test_the_jax_family_holds_its_table_at_the_nodes(measured):
    """At a node, the interpolant is the tabulated value; the plain call is the vectorized one."""
    assert measured['node'] < 1e-12
    assert max(abs(v) for v in measured['plain']) < 1e-12 * 10.0 ** 3


def test_the_gradient_with_respect_to_the_table(measured):
    """d log kappa / d table at a point: the 4 x 4 x 2 x 2 weights of the interpolation, which sum to 1."""
    count, total = measured['table_grad']
    assert count == 64
    assert total == pytest.approx(1.0, abs=1e-12)


def test_a_case_run_with_the_jax_family(measured):
    """The family pickled and back gives the same values, so a run's child process takes it; five models of the ZAMS
    case run with it, within 0.02 dex of YREC's opacity in log L (0.006 on Cardinal, Dec 17, 2026).

    """

    assert measured['pickled'] == 0.0
    (n_default, l_default), (n_jax, l_jax) = measured['runs']['default'], measured['runs']['jax']
    assert n_jax == n_default
    assert abs(l_jax - l_default) < 0.02
