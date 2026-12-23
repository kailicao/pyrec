"""A factor on the neutrino losses (pyrec.physics.neutrinos.ScaledNeutrinos): a factor of 1 gives YREC's network to the
bit; the losses' share of eps, d eps / d ln rho, and d eps / d ln T scales linearly with the factor, the share being
ENU itself, with both of YREC's loss treatments (LNULOS1); `point` and `plain` agree; and a case run in a
helium-burning core takes it (Dec 16, 2026)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'
TAHB = YREC / 'testsuite' / 'Test_m1p0feh+0p0_GN93_TAHB'

_PROBE = '''
import sys, json
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec._translated.io import nmlpar_mod
from pyrec.physics.network import Network
from pyrec.physics.neutrinos import ScaledNeutrinos
stem, out, start = sys.argv[1:4]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
pyrec.setup(settings, output=out, yrec_start=start)
tl = np.array([7.6, 7.8, 8.0, 8.1, 7.9, 8.05])
dl = np.array([4.0, 4.5, 5.0, 5.5, 6.0, 4.2])
comp = np.zeros((16, tl.size))
comp[2], comp[3], comp[5], comp[9] = 0.98, 0.02, 0.004, 0.009
res = {}
for lnulos1 in (True, False):
    nmlpar_mod.lnulos1 = lnulos1
    r = {f: ScaledNeutrinos(f)(dl, tl, comp) for f in (0.0, 1.0, 2.0)}
    d = Network()(dl, tl, comp)
    k = {}
    k['same'] = all(np.array_equal(a, b, equal_nan=True) for a, b in zip(d, r[1.0]))
    for name in ('epsilon', 'depsilon_dlnrho', 'depsilon_dlnt'):
        lo, one, two = (getattr(r[f], name) for f in (0.0, 1.0, 2.0))
        share = one - lo
        k[name] = float(np.max(np.abs((two - one) - share) / np.abs(share)))
        k[name + '_share'] = float(np.min(np.abs(share)))
    k['share_is_enu'] = float(np.max(np.abs((r[1.0].epsilon - r[0.0].epsilon) - r[1.0].epsilon_neutrino)
                                     / np.abs(r[1.0].epsilon_neutrino)))
    k['enu'] = (bool(np.all(r[0.0].epsilon_neutrino == 0.0))
                and bool(np.all(r[2.0].epsilon_neutrino == 2.0 * r[1.0].epsilon_neutrino)))
    cm = np.zeros((16, 2))
    cm[:, 1] = comp[:, 2]
    p = ScaledNeutrinos(2.0).plain(float(dl[2]), float(tl[2]), cm, 1, tuple(np.zeros(2) for _ in range(15)))
    k['plain'] = [float(p[7]), float(r[2.0].epsilon[2]), float(p[6]), float(r[2.0].depsilon_dlnt[2])]
    res[str(lnulos1)] = k
print(json.dumps(res))
'''


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_the_factor_outside_a_run(tmp_path):
    script = tmp_path / 'nu_probe.py'
    script.write_text(_PROBE)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env['YREC_INPUT'] = str(YREC / 'input')
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC / 'startmodels')],
                          env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    res = json.loads(done.stdout.strip().splitlines()[-1])
    for branch, k in res.items():
        assert k['same'], branch                                    # a factor of 1: YREC's network to the bit
        for name in ('epsilon', 'depsilon_dlnrho', 'depsilon_dlnt'):
            assert k[name + '_share'] > 0.0 and k[name] < 1e-9, (branch, name, k)
        assert k['share_is_enu'] < 1e-9 and k['enu'], (branch, k)
        assert k['plain'][0] == pytest.approx(k['plain'][1], rel=1e-12), (branch, k)
        assert k['plain'][2] == pytest.approx(k['plain'][3], rel=1e-12), (branch, k)


def _tahb(models):
    from pyrec import config as cfg
    s = cfg.from_namelists(TAHB.with_suffix('.nml1'), TAHB.with_suffix('.nml2'), changed_only=True)
    s['run']['models_per_kind_card'] = [10, models]
    s['unmapped']['lstore'] = False
    return s


@pytest.mark.skipif(not TAHB.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_case_run_with_a_factor(tmp_path):
    """The suite's 1 M_sun horizontal-branch case, five models into core helium burning: a factor of 1 gives the
    default's .track byte for byte, a factor of 3 another star."""
    import pyrec
    from pyrec.physics.neutrinos import ScaledNeutrinos
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    default = pyrec.run(_tahb(5), tmp_path / 'default', **opts)
    one = pyrec.run(_tahb(5), tmp_path / 'one', families={'network': ScaledNeutrinos(1.0)}, **opts)
    three = pyrec.run(_tahb(5), tmp_path / 'three', families={'network': ScaledNeutrinos(3.0)}, **opts)
    assert Path(one.files['track']).read_bytes() == Path(default.files['track']).read_bytes()
    assert Path(three.files['track']).read_bytes() != Path(default.files['track']).read_bytes()
