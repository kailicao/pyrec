"""The EOS's consistency test (pyrec.physics.eos_checks): exact (to the differences' h^2) on an analytic ideal gas with
radiation, and YREC's EOS measured against it in three regimes (Dec 16, 2026, at 0.005 dex: the derivatives and
nabla_ad to 3e-4 or better in the interior and the core, integrability to 3e-4 there; in the envelope at log T 4.0
to 4.06, the integrability residual is 1.5e-2 at both spacings tried, an inconsistency of the EOS there)."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyrec.physics.eos_checks import consistency

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'
R, A_RAD, MU = 8.314462618e7, 7.5657e-15, 0.6


def _rho(p, t):
    return (p - A_RAD * t ** 4 / 3) * MU / (R * t)


def _entropy(p, t):
    rho = _rho(p, t)
    return R / MU * (1.5 * np.log(t) - np.log(rho)) + 4 * A_RAD * t ** 3 / (3 * rho)


class IdealGasRadiation:
    """An EOS family's call for an ideal gas with radiation: rho, delta, alpha, and c_P from the analytic entropy."""

    def __call__(self, lp, lt, x, z, want_derivatives=False, composition=None):
        p, t = 10.0 ** lp, 10.0 ** lt
        rho = _rho(p, t)
        e = 1e-6
        h = np.log1p(e) - np.log1p(-e)
        delta = -(np.log(_rho(p, t * (1 + e))) - np.log(_rho(p, t * (1 - e)))) / h
        alpha = (np.log(_rho(p * (1 + e), t)) - np.log(_rho(p * (1 - e), t))) / h
        cp = (_entropy(p, t * (1 + e)) - _entropy(p, t * (1 - e))) / h
        return SimpleNamespace(log_density=np.log10(rho), density=rho, dlnrho_dlnt=-delta, dlnrho_dlnp=alpha, cp=cp,
                               nabla_ad=p * delta / (rho * t * cp))


@pytest.mark.parametrize('lp0, lt0', [(15.0, 6.5), (14.5, 7.0)])
def test_the_checks_converge_on_a_consistent_eos(lp0, lt0):
    """Gas-dominated and with radiation: every residual falls as h^2, to 1e-3 or less at 0.005 dex."""
    worst = {}
    for h in (0.02, 0.005):
        c = consistency(IdealGasRadiation(), lp0 + h * np.arange(12), lt0 + h * np.arange(12), 0.7, 0.02)
        worst[h] = max(float(np.nanmax(np.abs(getattr(c, k)))) for k in ('delta', 'alpha', 'maxwell'))
    assert worst[0.005] < 1e-3 and worst[0.005] < worst[0.02] / 8, worst


_PROBE = '''
import sys, json
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec.physics.eos import EOS
from pyrec.physics.eos_checks import consistency
stem, out, start = sys.argv[1:4]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
pyrec.setup(settings, output=out, yrec_start=start)
res = {}
for name, lp0, lt0 in (('envelope', 6.0, 4.0), ('interior', 15.0, 6.5), ('core', 17.2, 7.2)):
    c = consistency(EOS(), lp0 + 0.005 * np.arange(12), lt0 + 0.005 * np.arange(12), 0.7, 0.0165)
    res[name] = {k: float(np.nanmax(np.abs(getattr(c, k)))) for k in ('delta', 'alpha', 'nabla_ad', 'maxwell')}
print(json.dumps(res))
'''


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_yrecs_eos_measured(tmp_path):
    script = tmp_path / 'eos_probe.py'
    script.write_text(_PROBE)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env['YREC_INPUT'] = str(YREC / 'input')
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC / 'startmodels')],
                          env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    r = json.loads(done.stdout.strip().splitlines()[-1])
    for regime in ('interior', 'core'):
        assert max(r[regime].values()) < 1e-3, r
    assert r['envelope']['nabla_ad'] < 1e-3 and r['envelope']['maxwell'] < 5e-2, r
