"""A model for GYRE (pyrec.gyre): a run's last .store model written in GYRE's format, its layout (the header,
19 columns, radius and mass increasing), its units (hydrostatic equilibrium, dP/dr = -rho g, from the file's own
columns), and N^2 (positive through the radiative envelope, about 0 in the convective core), on the suite's 2 M_sun
case at the main sequence (Dec 16, 2026)."""

import os
from pathlib import Path

import numpy as np
import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
TWO = YREC / 'testsuite' / 'Test_m2p0_feh+0p0_vzams150_NoJNoMix_TAMS'


@pytest.mark.skipif(not TWO.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_gyre_model_from_the_store(tmp_path):
    import pyrec
    from pyrec import config as cfg
    from pyrec.gyre import G, points, read_store, write_gyre
    s = cfg.from_namelists(TWO.with_suffix('.nml1'), TWO.with_suffix('.nml2'), changed_only=True)
    s['run']['models_per_kind_card'] = [2]
    s['rotation']['enabled'] = False
    s['unmapped'].update(lstore=True, lstch=True, lstatm=True, lstenv=True)   # the .store with envelope and atmosphere
    run = pyrec.run(s, tmp_path / 'run', yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels',
                    process='child')
    store = Path(run.files['store'])
    models = read_store(store)
    assert models, store
    m = models[-1]
    n = write_gyre(m, tmp_path / 'model.gyre')
    lines = (tmp_path / 'model.gyre').read_text().splitlines()
    head = lines[0].split()
    assert int(head[0]) == n == len(lines) - 1 and int(head[4]) == 100
    rows = np.array([[float(v) for v in line.split()] for line in lines[1:]])
    assert rows.shape[1] == 19 and np.array_equal(rows[:, 0], np.arange(1, n + 1))
    r, mass, p, rho, n2 = rows[:, 1], rows[:, 2], rows[:, 4], rows[:, 6], rows[:, 8]
    # mass increasing, but for rounding at the seam of interior and envelope (the envelope's masses are its own)
    assert np.all(np.diff(r) > 0) and np.all(np.diff(mass) >= -1e-12 * mass[1:])
    assert float(head[2]) == r[-1] and float(head[1]) == mass[-1]
    # Hydrostatic equilibrium from the file's own columns: the units hold together.
    mid = slice(5, n - 5)
    dpdr = np.gradient(p, r)[mid]
    g = G * mass[mid] / r[mid] ** 2
    err = np.abs(dpdr + rho[mid] * g) / (rho[mid] * g)
    assert np.median(err) < 1e-2, np.median(err)
    # N^2 (by the .store's flags): positive through the radiative envelope below its outer layers, small in the
    # convective core.
    conv = m['CONVECTIVE'][points(m)]
    radiative = ~conv & (r < 0.9 * r[-1]) & (r > 0.1 * r[-1])
    assert conv[:5].all() and radiative.sum() > 50
    assert np.mean(n2[radiative] > 0) > 0.95, np.mean(n2[radiative] > 0)
    core = conv & (r < 0.5 * r[-1])
    assert np.median(np.abs(n2[core])) < 0.05 * np.median(n2[radiative])


def test_the_period_spacing_of_a_known_cavity():
    """N = a r in a model of constant pressure, m proportional to r^3, and ln rho = -a^2 R^3 r^2 / (2 G M): the
    integral of N dr / r is a times the cavity's radius, all of the star or up to a surface convection zone's base."""
    from pyrec.gyre import G, period_spacing
    radius, mass, a = 7.0e10, 2.0e33, 5.0e-14
    r = np.linspace(0.004, 1.0, 400) * radius
    model = {'RADIUS': np.log10(r), 'MASS': np.log10(mass * (r / radius) ** 3), 'PRESSURE': np.full(r.size, 15.0),
             'DENSITY': -a ** 2 * radius ** 3 * r ** 2 / (2.0 * G * mass) / np.log(10.0),
             'GAM1': np.full(r.size, 5.0 / 3.0), 'CONVECTIVE': np.zeros(r.size, dtype=bool)}
    exact = 2.0 * np.pi ** 2 / np.sqrt(2.0) / (a * radius)
    assert period_spacing(model) == pytest.approx(exact, rel=5e-3)
    assert period_spacing(model, degree=2) == pytest.approx(exact / np.sqrt(3.0), rel=5e-3)
    model['CONVECTIVE'] = r > 0.7 * radius
    lost = dict(model, GAM1=np.where(np.arange(r.size) == 50, np.nan, model['GAM1']))
    with pytest.raises(ValueError, match='not finite at 1 radiative'):
        period_spacing(lost)
    assert period_spacing(model) == pytest.approx(exact / 0.7, rel=5e-3)
    model['CONVECTIVE'][:] = True
    assert np.isnan(period_spacing(model))


def test_the_file_as_gyres_own_reader_takes_it(tmp_path):
    # pygyre, GYRE's authors' package (python -m pip install pygyre), reads each column under the name of what
    # write_gyre put there.
    pygyre = pytest.importorskip('pygyre')
    from pyrec.gyre import G, L_SUN, write_gyre
    r = np.linspace(1.0e9, 7.0e10, 200)
    k = np.arange(1.0, r.size + 1.0)
    model = {'RADIUS': np.log10(r), 'MASS': np.log10(2.0e33 * (r / r[-1]) ** 2), 'LUMINOSITY': 0.5 + 1.0e-3 * k,
             'PRESSURE': 17.0 - 0.02 * k, 'TEMPERATURE': 7.0 - 0.01 * k, 'DENSITY': 2.0 - 0.01 * k,
             'DEL': 0.2 + 1.0e-4 * k,
             'GAM1': 1.6 + 1.0e-4 * k, 'DELAD': 0.4 - 1.0e-4 * k, 'DLNRHODLNT': -1.0 - 1.0e-4 * k, 'OPACITY': k,
             'E_NUC': 10.0 * k, 'E_NEU': -1.0 * k, 'OMEGA': 1.0e-6 * k}
    n = write_gyre(model, tmp_path / 'model.gyre')
    t = pygyre.read_model(str(tmp_path / 'model.gyre'))
    assert len(t) == n == r.size and t.meta['n'] == n and t.meta['version'] == 100
    want = {'r': r, 'M_r': 10.0 ** model['MASS'], 'L_r': model['LUMINOSITY'] * L_SUN, 'P': 10.0 ** model['PRESSURE'],
            'T': 10.0 ** model['TEMPERATURE'], 'rho': 10.0 ** model['DENSITY'], 'nabla': model['DEL'],
            'Gamma_1': model['GAM1'], 'nabla_ad': model['DELAD'], 'upsilon_T': -model['DLNRHODLNT'],
            'kap': model['OPACITY'], 'eps': 9.0 * k, 'Omega_rot': model['OMEGA']}
    for name, values in want.items():
        assert np.array(t[name]) == pytest.approx(values, rel=1.0e-14), name
    g = G * want['M_r'] / r ** 2
    slope = np.log(10.0) * k.size / (r[-1] - r[0]) * (k.size - 1) / k.size            # d k / d r times ln 10
    assert np.array(t['N^2']) == pytest.approx(g * slope * (0.01 - 0.02 / model['GAM1']), rel=1.0e-9)
    assert (t.meta['M_star'], t.meta['R_star']) == pytest.approx((2.0e33, 7.0e10))
