"""Tabulated factors on YREC's reaction rates (pyrec.physics.rates.TabulatedRates): factors of 1 give YREC's
network to the bit, a factor of 2 on the CN cycle's captures doubles its energy, a factor's slope enters
d eps / d ln T, `point` and `plain` agree, and a case run takes the factors."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'

_PROBE = '''
import sys, json
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec.physics.network import Network
from pyrec.physics.rates import TabulatedRates, yrec_rate
stem, out, start = sys.argv[1:4]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
pyrec.setup(settings, output=out, yrec_start=start)
log_t = np.array([6.0, 8.0])
tl = np.array([6.9, 7.0, 7.1, 7.2, 7.3, 7.4])
dl = np.full(tl.size, 2.0)
comp = np.zeros((16, tl.size))
comp[1], comp[2], comp[4], comp[5], comp[6], comp[7], comp[9] = 0.7, 0.28, 1e-4, 3e-3, 4e-5, 1e-3, 9e-3
default = Network()(dl, tl, comp)
ones = TabulatedRates({n: np.zeros(2) for n in ('p+p', 'he3+he3', 'he3+he4', 'c12+p', 'c13+p', 'n14+p', 'o16+p')},
                      log_t)(dl, tl, comp)
cn = TabulatedRates({n: np.full(2, np.log10(2.0)) for n in ('c12+p', 'c13+p', 'n14+p', 'o16+p')}, log_t)(dl, tl, comp)
# a factor 10^(5 (log T - 7)) on p+p: slope 5; d eps / d ln T against a central difference in log T
k = 5.0
steep = TabulatedRates({'p+p': k * (log_t - 7.0)}, log_t)
h = 1e-4
t0 = np.array([7.0])
d0 = np.array([2.0])
c0 = comp[:, 1:2]
def eps(fam, t):
    return float(fam(d0, np.array([t]), c0).epsilon[0])
fd = {name: (eps(f, 7.0 + h) - eps(f, 7.0 - h)) / (2 * h * np.log(10.0)) for name, f in
      (('default', Network()), ('steep', steep))}
pet = {'default': float(Network()(d0, t0, c0).depsilon_dlnt[0]), 'steep': float(steep(d0, t0, c0).depsilon_dlnt[0])}
cm = np.zeros((16, 2))
cm[:, 1] = c0[:, 0]
plain = steep.plain(2.0, 7.0, cm, 1, tuple(np.zeros(2) for _ in range(15)))
print(json.dumps({
    'same': all(np.array_equal(a, b, equal_nan=True) for a, b in zip(default, ones)),
    'cno_ratio': (cn.epsilon_cno / default.epsilon_cno).tolist(),
    'pp_same': np.array_equal(cn.epsilon_pp1, default.epsilon_pp1),
    'fd': fd, 'pet': pet, 'plain_pet': float(plain[6]), 'plain_eps': float(plain[7]), 'eps_steep': eps(steep, 7.0),
    'yrec_pp': yrec_rate('p+p', [7.0]).tolist(), 'yrec_c12p': yrec_rate('c12+p', [7.3]).tolist()}))
'''


def test_a_factor_that_is_not_finite_is_refused(monkeypatch):
    import numpy as np
    from pyrec.physics import rates
    for bad in (np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError, match='not finite'):
            rates.TabulatedRates({'n14+p': [bad, 0.0]}, [6.0, 8.0])
    monkeypatch.setattr(rates, 'yrec_rate', lambda name, log_t: np.array([0.0, 1.0]))    # YREC's below TCUT(1): none
    monkeypatch.setattr(rates, '_engeb_sstandard', lambda i: 1.0)
    with pytest.raises(ValueError, match=r'log T = \[6.0\]'):
        rates.factor_table('n14+p', [6.0, 8.0], [1.0, 1.0])


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_tabulated_rate_factors_outside_a_run(tmp_path):
    script = tmp_path / 'rates_probe.py'
    script.write_text(_PROBE)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env['YREC_INPUT'] = str(YREC / 'input')
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC / 'startmodels')],
                          env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    r = json.loads(done.stdout.strip().splitlines()[-1])
    assert r['same']                                             # factors of 1: YREC's network to the bit
    assert r['cno_ratio'] == pytest.approx([2.0] * 6, rel=1e-12) and r['pp_same']
    # the slope's term: the family's d eps / d ln T matches the difference as well as YREC's own does
    err = {n: abs(r['pet'][n] - r['fd'][n]) / abs(r['fd'][n]) for n in ('default', 'steep')}
    assert r['fd']['steep'] > 1.5 * r['fd']['default'] and err['steep'] < max(2 * err['default'], 1e-3), (r, err)
    assert r['plain_pet'] == pytest.approx(r['pet']['steep'], rel=1e-12)
    assert r['plain_eps'] == pytest.approx(r['eps_steep'], rel=1e-12)
    # YREC's unscreened N_A <sigma v> (integer masses): positive, of the expected order at these temperatures
    assert 1e-21 < r['yrec_pp'][0] < 1e-18 and 1e-16 < r['yrec_c12p'][0] < 1e-12, r


def _two_solar_masses():
    """The suite's 2 M_sun case from its ZAMS model, rotation off, eight models: the CN cycle's main sequence."""
    from pyrec import config as cfg
    stem = YREC / 'testsuite' / 'Test_m2p0_feh+0p0_vzams150_NoJNoMix_TAMS'
    s = cfg.from_namelists(stem.with_suffix('.nml1'), stem.with_suffix('.nml2'), changed_only=True)
    s['run']['models_per_kind_card'] = [8]
    s['rotation']['enabled'] = False
    s['unmapped']['lstore'] = False
    return s


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_case_run_with_rate_factors(tmp_path):
    """Factors of 1 give the default's run to the last bit (.track); a factor of 2 on the CN cycle's captures (2 M_sun,
    the main sequence) gives another star, whose burning follows its energy: the hydrogen burned at the center per
    unit of energy released stays YREC's to 10% (with the factors in the energy alone it falls to 0.75 of YREC's;
    Dec 16, 2026)."""
    import numpy as np
    import pyrec
    from pyrec.physics.rates import TabulatedRates
    from test_run_config import _zams_cut
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    log_t = np.array([6.0, 8.0])
    default = pyrec.run(_zams_cut(3), tmp_path / 'default', **opts)
    same = pyrec.run(_zams_cut(3), tmp_path / 'same', families={'network': TabulatedRates({'p+p': np.zeros(2)}, log_t)},
                     **opts)
    assert Path(same.files['track']).read_bytes() == Path(default.files['track']).read_bytes()
    cn = {n: np.full(2, np.log10(2.0)) for n in ('c12+p', 'c13+p', 'n14+p', 'o16+p')}
    yrec2 = pyrec.run(_two_solar_masses(), tmp_path / 'yrec2', **opts)
    other = pyrec.run(_two_solar_masses(), tmp_path / 'other', families={'network': TabulatedRates(cn, log_t)}, **opts)
    assert other.history['log_teff'][-1] != yrec2.history['log_teff'][-1]

    def per_energy(m):
        x = np.asarray(m.history['central_x'])
        e = np.sum(10.0 ** np.asarray(m.history['log_luminosity'])[1:] * np.asarray(m.history['step_years'])[1:])
        return (x[0] - x[-1]) / e
    ratio = per_energy(other) / per_energy(yrec2)
    assert 0.9 < ratio < 1.1, ratio
