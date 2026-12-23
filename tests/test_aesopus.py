"""The ÆSOPUS opacity family (pyrec.physics.aesopus): the reader on a made-up file in MESA's layout, the
interpolation (exact where it should be), and the family outside a run and in a case run. No real ÆSOPUS table has
been read: the layout is MESA's reader's (the module's docstring)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from pyrec.physics.aesopus import AesopusOpacity, AesopusTable, _combine, composition_factors, evaluate, read_h5

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'

LOG_T = np.arange(3.0, 4.51, 0.05)
LOG_R = np.arange(-8.0, 1.01, 0.5)
ZS = np.array([0.01, 0.02, 0.04])
XS = np.array([0.6, 0.7, 0.8])
F_CO = np.array([-0.4, 0.0, 0.4])
F_C = np.array([-0.5, 0.0, 0.5])
F_N = np.array([-0.5, 0.0, 0.5, 1.0])
REFS = np.array([-0.4, -0.8, -1.4])
A = dict(c=-1.0, r=0.3, t=-0.7, rr=0.04, tt=-0.2, rt=0.05, x=0.5, co=0.1, cc=0.2, n=0.05, z=0.3)


def _f(lr, lt, x, fco, fc, fn, z, a=A):
    """The made-up log10 kappa: quadratic in log R and log T (a cross term included), linear in the rest and in
    log10 Z."""
    return (a['c'] + a['r'] * lr + a['t'] * lt + a['rr'] * lr ** 2 + a['tt'] * lt ** 2 + a['rt'] * lr * lt
            + a['x'] * x + a['co'] * fco + a['cc'] * fc + a['n'] * fn + a['z'] * np.log10(z))


def _grad(lr, lt):
    a = A
    return a['r'] + 2 * a['rr'] * lr + a['rt'] * lt, a['t'] + 2 * a['tt'] * lt + a['rt'] * lr


def _scale(k):
    """Table k's f axes: the base axes stretched by 1 + 0.15 k, so that each Z has axes of its own (as in MESA's
    files), each covering the base's."""
    return 1.0 + 0.15 * k


def _table(fn=_f):
    kaps = []
    for k, z in enumerate(ZS):
        s = _scale(k)
        ax = np.ix_(F_N * s, F_C * s, F_CO * s, XS, LOG_R, LOG_T)
        kaps.append(np.broadcast_to(fn(ax[4], ax[5], ax[3], ax[2], ax[1], ax[0], z),
                                    (F_N.size, F_C.size, F_CO.size, XS.size, LOG_R.size, LOG_T.size)))
    f_co, f_c, f_n = (np.stack([a * _scale(k) for k in range(ZS.size)]) for a in (F_CO, F_C, F_N))
    return AesopusTable(LOG_T, LOG_R, ZS, XS, f_co, f_c, f_n, REFS, np.ascontiguousarray(np.stack(kaps)))


def _write_h5(path, t):
    """t in MESA's layout, as a Fortran writer leaves it (h5py's shape the reverse of Fortran's)."""
    h5py = pytest.importorskip('h5py')
    with h5py.File(path, 'w') as f:
        f['logTs'], f['logRs'], f['Zs'], f['Zsun'] = t.log_t, t.log_r, t.z, 0.0134
        f['fCO_ref'], f['fC_ref'], f['fN_ref'] = t.refs
        for k, z in enumerate(t.z):
            g = f.create_group(f'{z:8.6f}')
            g['Xs'], g['fCOs'], g['fCs'], g['fNs'] = t.x, t.f_co[k], t.f_c[k], t.f_n[k]
            g['kap'] = t.kap[k].transpose()


def _composition(x, z, fco, fc, fn):
    """A composition (HCOMP's layout) whose factors at Z = z are fco, fc, fn: X_C in C12, X_N in N14, X_O in O16."""
    xc = z * 10 ** (fc + REFS[1])
    xo = xc / 10 ** (fco + REFS[0])
    xn = z * 10 ** (fn + REFS[2])
    comp = np.zeros(16)
    comp[1], comp[2], comp[3] = x, 1 - x - z, z
    comp[5], comp[7], comp[9] = xc, xn, xo
    return comp


def test_read_h5_and_the_npy_files(tmp_path):
    t = _table()
    _write_h5(tmp_path / 'made_up.h5', t)
    got = read_h5(tmp_path / 'made_up.h5')
    for a, b in zip(got, t):
        assert np.array_equal(a, b)
    back = AesopusTable.load(got.save(tmp_path / 'npy'))
    for a, b in zip(back, t):
        assert np.array_equal(a, b)


def test_one_f_axis_for_every_z():
    """A table given one set of f axes (1-D) is the table with those axes at every Z (per_z), in `load` and in the
    family alike."""
    t = _table()
    one = t._replace(f_co=F_CO, f_c=F_C, f_n=F_N)
    per = one.per_z()
    assert per.f_co.shape == (ZS.size, F_CO.size) and np.array_equal(per.f_n[-1], F_N)
    assert np.array_equal(AesopusOpacity(one).table.f_c, per.f_c)


def test_composition_factors():
    comp = _composition(0.7, 0.02, 0.1, -0.2, 0.3)
    assert np.allclose(composition_factors(comp, 0.02, REFS), (0.1, -0.2, 0.3), atol=1e-12)
    # at another table's Z, fC and fN shift by log10 of the ratio (MESA's code: X_C / Z, X_N / Z)
    assert np.allclose(composition_factors(comp, 0.04, REFS), (0.1, -0.2 - np.log10(2), 0.3 - np.log10(2)),
                       atol=1e-12)


@pytest.mark.parametrize('cubic', [True, False])
def test_interpolation_is_exact_where_it_should_be(cubic):
    """Cubic: exact (value and derivatives) on a function quadratic in log R and log T and linear in X, the factors,
    and log10 Z; linear: exact on one bilinear in log R and log T. Points off the nodes, in every direction."""
    a = dict(A) if cubic else dict(A, rr=0.0, tt=0.0)
    t = _table(lambda *v: _f(*v, a=a))
    rng = np.random.default_rng(1)
    for _ in range(200):
        lt = rng.uniform(3.0, 4.5)
        lr = rng.uniform(-8.0, 1.0)
        x, z = rng.uniform(0.6, 0.8), 10 ** rng.uniform(-2.0, np.log10(0.04))
        fco, fc, fn = rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.6)
        comp = _composition(x, z, fco, fc, fn)
        f, dr, dt, inside = evaluate(tuple(t), lr + 3 * lt - 18, lt, x, z, comp, cubic)
        assert inside
        assert f == pytest.approx(_f(lr, lt, x, fco, fc, fn, z, a=a), abs=1e-10)
        gr = a['r'] + 2 * a['rr'] * lr + a['rt'] * lt
        gt = a['t'] + 2 * a['tt'] * lt + a['rt'] * lr
        assert (dr, dt) == pytest.approx((gr, gt), abs=1e-9)


def test_clipped_axes_and_a_point_outside():
    t = _table()
    lt, lr = 3.52, -3.3
    dl = lr + 3 * lt - 18
    ends = (t.f_co[-1, -1], t.f_c[-1, -1], t.f_n[-1, -1])          # the last Z's own axes' ends
    at_end = evaluate(tuple(t), dl, lt, 0.8, 0.04, _composition(0.8, 0.04, *ends), True)
    beyond = evaluate(tuple(t), dl, lt, 0.95, 0.09, _composition(0.95, 0.09, 0.9, 0.9, 1.5), True)
    assert beyond[:3] == pytest.approx(at_end[:3], abs=1e-12)       # X, Z, and the factors clipped at their ends
    assert evaluate(tuple(t), 2.0 + 3 * lt - 18, lt, 0.7, 0.02, _composition(0.7, 0.02, 0, 0, 0), True)[3] is False
    assert evaluate(tuple(t), dl, 4.6, 0.7, 0.02, _composition(0.7, 0.02, 0, 0, 0), True)[3] is False


def test_the_ramp_to_yrecs_opacity():
    """Below t_low the table's (its derivatives turned to rho and T: dlnk/dlnT = d/dlogT - 3 d/dlogR), above t_high
    YREC's, between YREC's own ramp (kappa linear in log T); YREC's where the table does not reach."""
    yrec = (10.0 ** 0.5, 0.5, 0.2, -1.0)
    below = _combine(0.1, 0.3, 2.0, True, yrec, 3.9, 4.0, 4.1)
    assert below == pytest.approx((10 ** 0.1, 0.1, 0.3, 2.0 - 0.9))
    assert _combine(0.1, 0.3, 2.0, True, yrec, 4.1, 4.0, 4.1) == yrec
    assert _combine(0.1, 0.3, 2.0, False, yrec, 3.5, 4.0, 4.1) == yrec
    mid = _combine(0.1, 0.3, 2.0, True, yrec, 4.05, 4.0, 4.1)
    assert mid[0] == pytest.approx(0.5 * (10 ** 0.5 + 10 ** 0.1)) and mid[3] == pytest.approx(0.5 * (-1.0 + 1.1))


_FAMILY_SCRIPT = '''
import sys, json
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec.physics.opacity import Opacity
from pyrec.physics.aesopus import AesopusOpacity, AesopusTable
stem, out, start, folder, shift = sys.argv[1:6]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
pyrec.setup(settings, output=out, yrec_start=start)
# a table made from YREC's own opacity (shifted by `shift` dex), on one X and Z: the ZAMS case's envelope
lt = np.arange(3.0, 4.51, 0.05)
lr = np.arange(-8.0, 1.01, 0.25)
T, R = np.meshgrid(lt, lr, indexing='ij')
x, z = 0.71961003, 0.01649314
kap = Opacity()((R + 3 * T - 18).ravel(), T.ravel(), x, z).log_kappa.reshape(T.shape).T + float(shift)
table = AesopusTable(lt, lr, np.array([z]), np.array([x]), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(3),
                     kap.reshape(1, 1, 1, 1, 1, lr.size, lt.size).copy())
table.save(folder)
fam = AesopusOpacity(table)
comp = np.zeros(16)
comp[1], comp[2], comp[3] = x, 1 - x - z, z
probe = {}
for t in (3.6, 3.95, 4.05, 4.3):
    dl = -3.0 + 3 * t - 18
    a = fam(np.array([dl]), np.array([t]), x, z, composition=comp)
    b = Opacity()(np.array([dl]), np.array([t]), x, z)
    c = fam.plain(dl, t, x, z, comp, np.array([0.0, 1.0, 1.0, 1.0]))
    probe[str(t)] = [float(a.log_kappa[0]), float(b.log_kappa[0]), float(c[1])]
print(json.dumps(probe))
'''


def _family_probe(tmp_path, shift):
    import json
    import subprocess
    script = tmp_path / 'aesopus_probe.py'
    script.write_text(_FAMILY_SCRIPT)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env['YREC_INPUT'] = str(YREC / 'input')
    folder = tmp_path / f'table{shift}'
    command = [sys.executable, str(script), str(ZAMS), str(tmp_path / f'out{shift}'), str(YREC / 'startmodels'),
               str(folder), str(shift)]
    done = subprocess.run(command, env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    return folder, json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_the_family_outside_a_run_and_in_a_case_run(tmp_path):
    """A table made of YREC's own opacity plus 0.1 dex (the ZAMS case's envelope X and Z; TMOLMIN 4.0, TMOLMAX 4.1):
    outside a run, the family gives the table's below 4.0 (YREC's + 0.1 at a node), YREC's above 4.1, YREC's ramp
    between, `point` and `plain` alike; in a case run (child processes), a table of YREC's own opacity gives nearly
    YREC's star (the interpolation alone differs), and the shifted table a cooler one."""
    import pyrec
    from pyrec.physics.aesopus import AesopusOpacity
    folder, probe = _family_probe(tmp_path, 0.1)
    fam, yrec, plain = probe['3.6']
    assert fam == pytest.approx(yrec + 0.1, abs=2e-3) and plain == pytest.approx(fam, abs=1e-12)
    fam, yrec, plain = probe['4.3']
    assert fam == yrec and plain == pytest.approx(fam, abs=1e-12)
    fam, yrec, plain = probe['4.05']
    assert yrec < fam < yrec + 0.1 and plain == pytest.approx(fam, abs=1e-12)
    same, _ = _family_probe(tmp_path, 0.0)
    from test_run_config import _zams_cut
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    default = pyrec.run(_zams_cut(3), tmp_path / 'default', **opts)
    near = pyrec.run(_zams_cut(3), tmp_path / 'near', families={'opacity': AesopusOpacity(same)}, **opts)
    shifted = pyrec.run(_zams_cut(3), tmp_path / 'shifted', families={'opacity': AesopusOpacity(folder)}, **opts)
    teff = [m.history['log_teff'][-1] for m in (default, near, shifted)]
    assert abs(teff[1] - teff[0]) < 2e-3 and teff[2] < teff[0] - 2e-3, teff
