"""An extra energy source or sink (pyrec.physics.extra_energy.ExtraEnergy): A = 0 gives YREC's network to the bit;
the term A rho^a T^b and its slopes a eps_x and b eps_x enter eps, d eps / d ln rho, and d eps / d ln T inside the log T
window only, the neutrino losses untouched; `point` and `plain` agree; and a case run takes it (Dec 16, 2026)."""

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
from pyrec.physics.network import Network
from pyrec.physics.extra_energy import ExtraEnergy
stem, out, start = sys.argv[1:4]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
pyrec.setup(settings, output=out, yrec_start=start)
tl = np.array([6.0, 6.5, 7.0, 7.2, 7.8, 8.1])
dl = np.array([0.0, 1.0, 2.0, 2.0, 4.0, 5.0])
comp = np.zeros((16, tl.size))
comp[1], comp[2], comp[3], comp[5], comp[9] = 0.7, 0.28, 0.02, 0.003, 0.009
d = Network()(dl, tl, comp)
zero = ExtraEnergy(0.0, 1.0, 2.0)(dl, tl, comp)
a, b, coef = 1.5, -2.0, -1.0e12
x = ExtraEnergy(coef, a, b, 6.2, 8.0)(dl, tl, comp)
want = np.where((tl > 6.2) & (tl <= 8.0), coef * 10.0 ** (a * dl + b * tl), 0.0)
cm = np.zeros((16, 2))
cm[:, 1] = comp[:, 3]
p = ExtraEnergy(coef, a, b, 6.2, 8.0).plain(float(dl[3]), float(tl[3]), cm, 1, tuple(np.zeros(2) for _ in range(15)))
def rel(x, d, want):   # x = d + want, in the units of the largest of the three (the difference loses digits)
    return float(np.max(np.abs(x - d - want) / np.maximum(np.maximum(np.abs(x), np.abs(d)), np.abs(want) + 1e-300)))
print(json.dumps({'same': all(np.array_equal(u, v, equal_nan=True) for u, v in zip(d, zero)),
                  'eps': rel(x.epsilon, d.epsilon, want), 'pep': rel(x.depsilon_dlnrho, d.depsilon_dlnrho, a * want),
                  'pet': rel(x.depsilon_dlnt, d.depsilon_dlnt, b * want),
                  'outside': bool(x.epsilon[0] == d.epsilon[0] and x.epsilon[5] == d.epsilon[5]),
                  'nu_same': bool(np.array_equal(x.epsilon_neutrino, d.epsilon_neutrino)),
                  'plain': [float(p[7]), float(x.epsilon[3])]}))
'''


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_the_term_outside_a_run(tmp_path):
    script = tmp_path / 'x_probe.py'
    script.write_text(_PROBE)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env['YREC_INPUT'] = str(YREC / 'input')
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC / 'startmodels')],
                          env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    r = json.loads(done.stdout.strip().splitlines()[-1])
    assert r['same'] and r['outside'] and r['nu_same'], r
    assert max(r['eps'], r['pep'], r['pet']) < 1e-14, r
    assert r['plain'][0] == pytest.approx(r['plain'][1], rel=1e-12), r


def _tahb(models):
    from pyrec import config as cfg
    s = cfg.from_namelists(TAHB.with_suffix('.nml1'), TAHB.with_suffix('.nml2'), changed_only=True)
    s['run']['models_per_kind_card'] = [10, models]
    s['unmapped']['lstore'] = False
    return s


@pytest.mark.skipif(not TAHB.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_case_run_with_a_term(tmp_path):
    """The suite's 1 M_sun horizontal-branch case, five models: A = 0 gives the default's .track byte for byte; a sink
    in the core (log T > 7.5), another star."""
    import pyrec
    from pyrec.physics.extra_energy import ExtraEnergy
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    default = pyrec.run(_tahb(5), tmp_path / 'default', **opts)
    zero = pyrec.run(_tahb(5), tmp_path / 'zero', families={'network': ExtraEnergy(0.0, 1.0, 1.0)}, **opts)
    sink = pyrec.run(_tahb(5), tmp_path / 'sink', families={'network': ExtraEnergy(-1.0, 0.0, 0.0, 7.5)}, **opts)
    assert Path(zero.files['track']).read_bytes() == Path(default.files['track']).read_bytes()
    assert Path(sink.files['track']).read_bytes() != Path(default.files['track']).read_bytes()
