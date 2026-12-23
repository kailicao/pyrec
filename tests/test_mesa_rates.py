"""MESA's rates through pyrec's wrapper (pyrec.mesa.rates): each of YREC's reactions 1-7 has its MESA reaction, MESA's
raw rates rise with T, MESA's rate over YREC's reference rate (YREC's without SSTANDARD) stays near 1, so that the two
codes' conventions for N_A <sigma v> agree (no factor 2 for the reactions of like nuclei), and, with the factors
TabulatedRates takes, the kernel the runs call gives MESA's rates, whatever the case's SSTANDARD (the sample ZAMS
case's, with LNEWNUC, halves YREC's N14+p). Skips without the built wrapper (PYREC_MESA_LIB, PYREC_MESA_DIR:
pyrec/mesa/build.sh).

"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'
HAVE = (Path(os.environ.get('PYREC_MESA_LIB', '/nonexistent')) / 'libpyrec_mesa.so').is_file() and \
    bool(os.environ.get('PYREC_MESA_DIR'))
skip = pytest.mark.skipif(not HAVE, reason='no MESA wrapper (PYREC_MESA_LIB, PYREC_MESA_DIR: pyrec/mesa/build.sh)')

_PROBE = '''
import sys, json
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec.mesa import rates
from pyrec.physics.network import Network
from pyrec.physics.rates import REACTIONS, TabulatedRates, yrec_rate
from pyrec._translated.io import nmlpar_mod
stem, out, yrec = sys.argv[1:4]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
pyrec.setup(settings, output=out, yrec_input=yrec + '/input', yrec_start=yrec + '/startmodels')
t = np.array([6.8, 7.0, 7.2, 7.4])
names = list(rates.MESA_REACTION)
reference = {n: np.log10(rates.raw_rate(n, t) / yrec_rate(n, t)).tolist() for n in names}
# At a node of the factors' grid (log T 7.2, rho 100 g cm^-3, a solar mixture), the kernel's rate with the factors over
# its rate without, times YREC's rate as the case runs it (SSTANDARD included), against MESA's rate.
c = np.zeros((16, 1))
c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[9] = 0.7, 0.28, 0.02, 1e-4, 3e-3, 4e-5, 1e-3, 9e-3
lt, dl = np.array([7.2]), np.array([2.0])
default = Network()(dl, lt, c).rates
tabulated = TabulatedRates(rates.rate_factors(names, t), t)(dl, lt, c).rates
in_run = {}
for n in names:
    i = REACTIONS[n]
    case_rate = float(yrec_rate(n, lt)[0]) * float(nmlpar_mod.sstandard[i])
    in_run[n] = float(tabulated[i - 1][0] / default[i - 1][0]) * case_rate / float(rates.raw_rate(n, lt)[0])
print(json.dumps(dict(reference=reference, in_run=in_run, sstandard_n14p=float(nmlpar_mod.sstandard[6]))))
'''


@skip
def test_mesa_raw_rates_rise_with_temperature():
    from pyrec.mesa import rates
    t = np.array([6.8, 7.0, 7.2, 7.4])
    for name in rates.MESA_REACTION:
        r = rates.raw_rate(name, t)
        assert np.all(r > 0.0) and np.all(np.diff(r) > 0.0), (name, r)


@skip
@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_mesa_rates_over_yrec_and_in_a_run(tmp_path):
    """MESA's rates within a factor 1.5 of YREC's reference rates, and, with rate_factors' factors, MESA's rates in the
    kernel to 1e-12, on a case whose SSTANDARD is not 1 (N14+p's 0.5).

    """

    script = tmp_path / 'probe.py'
    script.write_text(_PROBE)
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC)],
                          capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stderr[-2000:]
    import json
    r = json.loads(done.stdout.strip().splitlines()[-1])
    assert len(r['reference']) == 7
    for name, f in r['reference'].items():
        assert np.all(np.abs(np.asarray(f)) < np.log10(1.5)), (name, f)    # within a factor 1.5 of YREC's reference
    assert r['sstandard_n14p'] == 0.5
    for name, ratio in r['in_run'].items():
        assert abs(ratio - 1.0) < 1e-12, (name, ratio)                      # the run's rate is MESA's


_NACRE = '''
import sys, json
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec.mesa import rates
from pyrec.physics.rates import TabulatedRates
stem, out, yrec = sys.argv[1:4]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
pyrec.setup(settings, output=out, yrec_input=yrec + '/input', yrec_start=yrec + '/startmodels')
nodes = {n: [v.tolist() for v in rates._nacre2_table(n)] for n in rates.NACRE2_TABLE}
at_nodes = {n: rates.nacre2_rate(n, nodes[n][0][3:8]).tolist() for n in rates.NACRE2_TABLE}
published = rates.nacre2_rate('n14+p', np.log10([1.5e7, 2.0e7, 3.0e7])).tolist()
t = np.array([6.95, 7.1, 7.25, 7.4])
f = rates.nacre2_factors(list(rates.NACRE2_TABLE), t)
TabulatedRates(f, t)
errors = []
for call in (lambda: rates.nacre2_rate('p+p', t), lambda: rates.nacre2_rate('n14+p', [6.5])):
    try:
        call()
    except (KeyError, ValueError) as e:
        errors.append(type(e).__name__)
factors = {n: v.tolist() for n, v in f.items()}
print(json.dumps(dict(nodes=nodes, at_nodes=at_nodes, published=published, factors=factors, errors=errors)))
'''


@skip
@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_nacre2_tables_from_mesas_data(tmp_path):
    """NACRE II's four tables in MESA's data (rates.nacre2_rate): the table's rate at its nodes, factors on YREC's
    rates that TabulatedRates takes, within a factor 2 of the case's between log T 6.95 and 7.4, and no table for p+p
    or below a table's range. The N14+p values pinned are those of MESA's file, which were checked against NACRE II's
    published ones on Dec 17, 2026 (Xu et al. 2013, Nucl. Phys. A 918, 61, Table 33, the adopted rate at T9 = 0.015,
    0.02, and 0.03): the test checks the reader, not the table.

    """

    script = tmp_path / 'nacre.py'
    script.write_text(_NACRE)
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC)],
                          capture_output=True, text=True, timeout=1800, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    import json
    r = json.loads(done.stdout.strip().splitlines()[-1])
    assert set(r['factors']) == {'he3+he3', 'c12+p', 'c13+p', 'n14+p'}
    for name, (_, log_rate) in r['nodes'].items():
        assert np.allclose(np.log10(r['at_nodes'][name]), log_rate[3:8], rtol=0.0, atol=1e-12), name
        assert np.all(np.abs(r['factors'][name]) < np.log10(2.0)), (name, r['factors'][name])
    assert r['errors'] == ['KeyError', 'ValueError']
    assert np.allclose(r['published'], [6.82e-19, 1.59e-16, 1.45e-13], rtol=1e-12, atol=0.0)
