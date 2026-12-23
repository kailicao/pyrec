"""Another conductive-opacity table (pyrec.physics.conduction.ConductiveOpacity): the reader gives condopacp's own
arrays from YREC's condall06.d; that table gives YREC's opacity to the bit; a table with the conductivity scaled
changes 1/kappa by exactly the conductive term's change (1/kappa = 1/kappa_rad + 1/kappa_cond, kappa_cond inversely
as K); `point` and `plain` agree; and a case run takes the table; and Blouin et al.'s correction (`blouin_2020`)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'
TAHB = YREC / 'testsuite' / 'Test_m1p0feh+0p0_GN93_TAHB'
CONDALL = YREC / 'input' / 'opacity' / 'conductive' / 'potekhin' / 'condall06.d'

_PROBE = '''
import sys, json
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec._translated.opacity import condopacp as cm
from pyrec.physics.opacity import Opacity
from pyrec.physics import FULLY_IONIZED
from pyrec.physics.conduction import ConductiveOpacity, read_conductive_table
stem, out, start, condall = sys.argv[1:5]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
pyrec.setup(settings, output=out, yrec_start=start)
dl = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 4.5])
tl = np.array([7.2, 7.4, 7.6, 7.8, 7.9, 7.0])
x, z = 0.0, 0.02
base = Opacity()
r1 = base(dl, tl, x, z)
cm_arrays = (cm.at.copy(), cm.ar.copy(), cm.az.copy(), cm.akap.copy())
t = read_conductive_table(condall)
same_arrays = all(np.array_equal(a, b) for a, b in zip(t, cm_arrays))
same = ConductiveOpacity(t)(dl, tl, x, z)
k2 = ConductiveOpacity(t.shifted(np.log10(2.0)))(dl, tl, x, z)
k4 = ConductiveOpacity(t.shifted(np.log10(4.0)))(dl, tl, x, z)
lin = (1 / k4.kappa - 1 / k2.kappa) / (2 * (1 / k2.kappa - 1 / r1.kappa)) - 1
fam = ConductiveOpacity(t.shifted(np.log10(2.0)))
comp = np.zeros(16)
comp[2], comp[3] = 0.98, 0.02
p = fam.plain(dl[3], tl[3], x, z, comp, FULLY_IONIZED.copy())
put_back = all(np.array_equal(a, b) for a, b in zip((cm.at, cm.ar, cm.az, cm.akap), cm_arrays))
print(json.dumps({'same_arrays': same_arrays, 'same': all(np.array_equal(a, b) for a, b in zip(r1, same)),
                  'lin': float(np.max(np.abs(lin))), 'cond_share': (r1.kappa / k2.kappa - 1).tolist(),
                  'plain': [float(p[0]), float(k2.kappa[3]), float(p[3]), float(k2.dlnkappa_dlnt[3])],
                  'put_back': put_back}))
'''


@pytest.mark.skipif(not CONDALL.exists(), reason='YREC clone not found (set YREC)')
def test_blouins_correction():
    # log10(1 + a) at the center of each element's fit, nothing far from it, and nothing for the heavier ions.
    from pyrec.physics.conduction import BLOUIN, blouin_2020, read_conductive_table
    table = read_conductive_table(CONDALL)
    centers = np.linspace(8.0, 9.0, table.at.size - 1), np.linspace(5.0, 7.0, table.ar.size - 1)
    for charge, (_, a, _, log_rho_0, log_t_0, _, _) in BLOUIN.items():
        at, ar = table.at.copy(), table.ar.copy()
        at[1:], ar[1:] = centers
        at[5], ar[9] = log_t_0, log_rho_0
        shift = blouin_2020(table._replace(at=at, ar=ar)).akap - table.akap
        assert shift[5, 9, charge] == pytest.approx(np.log10(1.0 + a), abs=0.012)
    # Off the center the fit is tilted: along (dlog rho, dlog T) = (1, tan(-alpha)) for hydrogen the ridge falls by the
    # wide width, sigma_rho, and across it by the narrow one.
    alpha, a, _, log_rho_0, log_t_0, sigma_rho, _ = BLOUIN[1]
    at, ar = table.at.copy(), table.ar.copy()
    at[1:], ar[1:] = np.linspace(1.0, 2.0, at.size - 1), np.linspace(-2.0, -1.0, ar.size - 1)
    at[5], ar[9] = log_t_0 - np.sin(alpha), log_rho_0 + np.cos(alpha)
    shift = blouin_2020(table._replace(at=at, ar=ar)).akap - table.akap
    assert shift[5, 9, 1] == pytest.approx(np.log10(1.0 + a * np.exp(-1.0 / sigma_rho**2)), abs=0.001)
    shift = blouin_2020(table).akap - table.akap
    assert np.array_equal(table.az[1:3], np.log10([1.0, 2.0])) and (shift[1:, 1:, 1:3] >= 0.0).all()
    assert not shift[:, :, 3:].any() and np.abs(shift[1:4]).max() < 0.01                  # log T up to 3.7
    # Against the 2021 tables of Cassisi et al. (condtab21nd.dat minus condtab21_I.dat, three decimals): by Z and log
    # rho, the correction at log T = 7.667 and 8.
    published = {1: {5.0: (0.265, 0.452), 5.75: (0.0, 0.180), 6.0: (0.0, 0.002)},
                 2: {5.0: (0.306, 0.307), 5.75: (0.126, 0.312), 6.0: (0.058, 0.266), 6.75: (0.004, 0.046)}}
    for charge, by_density in published.items():
        for log_rho, values in by_density.items():
            i = int(np.flatnonzero(table.ar == log_rho)[-1])
            assert shift[15:17, i, charge] == pytest.approx(values, abs=0.0015), (charge, log_rho)


@pytest.mark.skipif(not CONDALL.exists(), reason='YREC clone not found (set YREC)')
def test_the_table_outside_a_run(tmp_path):
    script = tmp_path / 'cond_probe.py'
    script.write_text(_PROBE)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env['YREC_INPUT'] = str(YREC / 'input')
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC / 'startmodels'),
                           str(CONDALL)], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    r = json.loads(done.stdout.strip().splitlines()[-1])
    assert r['same_arrays'] and r['same'] and r['put_back'], r
    assert max(r['cond_share']) > 0.1 and r['lin'] < 1e-9, r           # conduction matters, and enters exactly
    assert r['plain'][0] == pytest.approx(r['plain'][1], rel=1e-12) and r['plain'][2] == pytest.approx(r['plain'][3],
                                                                                                        rel=1e-10)


def _tahb(models):
    from pyrec import config as cfg
    s = cfg.from_namelists(TAHB.with_suffix('.nml1'), TAHB.with_suffix('.nml2'), changed_only=True)
    s['run']['models_per_kind_card'] = [10, models]
    s['unmapped']['lstore'] = False
    return s


@pytest.mark.skipif(not TAHB.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_case_run_with_a_table(tmp_path):
    """The suite's 1 M_sun horizontal-branch case, five models: YREC's own table read by the family gives the
    default's .track byte for byte; the conductivity doubled, another star."""
    import numpy as np
    import pyrec
    from pyrec.physics.conduction import ConductiveOpacity, read_conductive_table
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    t = read_conductive_table(CONDALL)
    default = pyrec.run(_tahb(5), tmp_path / 'default', **opts)
    same = pyrec.run(_tahb(5), tmp_path / 'same', families={'opacity': ConductiveOpacity(t)}, **opts)
    other = pyrec.run(_tahb(5), tmp_path / 'other', families={'opacity': ConductiveOpacity(t.shifted(np.log10(2.0)))},
                      **opts)
    assert Path(same.files['track']).read_bytes() == Path(default.files['track']).read_bytes()
    assert Path(other.files['track']).read_bytes() != Path(default.files['track']).read_bytes()
