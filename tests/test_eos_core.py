"""The EOS of a helium-burning core (pyrec.physics.eos_core.HeliumCoreEOS): YREC's EOS to the bit up to the table's Z;
above it the density follows the metals as MESA's EOS has them (values of MESA r26.04.1 at one point, written below);
YREC's own EOS where OPAL does not reach; its derivatives those of its density; and `point` and `plain` alike."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
TAHB = YREC / 'testsuite' / 'Test_m1p0feh+0p0_GN93_TAHB'
LOG_P, LOG_T = 20.2166, 8.0733          # the center of that case's star as helium burns
MESA = {0.1: 4.3163, 0.2: 4.3256, 0.5: 4.3550, 0.8: 4.3862, 0.9999: 4.4082}    # log rho there, C and O by equal parts

_PROBE = '''
import json, sys
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec._translated.convection import comp_mod
from pyrec.physics.eos import EOS
from pyrec.physics.eos_core import HeliumCoreEOS
stem, out, yrec, log_p, log_t = *sys.argv[1:4], float(sys.argv[4]), float(sys.argv[5])
pyrec.setup(cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True), output=out,
            yrec_input=yrec + '/input', yrec_start=yrec + '/startmodels')
new, old = HeliumCoreEOS(), EOS()
zt = new.metals_from()
rho = lambda e, p, t, z: float(e(p, t, 0.0, z).log_density)
res = {'zenv': comp_mod.zenv, 'rho': {z: rho(new, log_p, log_t, z) for z in (0.1, 0.2, 0.5, 0.8, 0.9999)}}
p, t = np.linspace(6.0, 22.0, 9), np.linspace(3.8, 8.0, 9)
same = [(old(p, t, 0.7, comp_mod.zenv), new(p, t, 0.7, comp_mod.zenv)), (old(p, t, 0.0, zt), new(p, t, 0.0, zt))]
res['same'] = all(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True) for o, n in same for a, b in zip(o, n))
res['step'] = rho(new, log_p, log_t, zt + 1e-9) - rho(old, log_p, log_t, zt)
near = (20.2, 8.25)                                       # on OPAL's ramp in T, where a start at log rho = 0 fails
res['ramp'] = [rho(new, *near, zt + 1e-9) - rho(old, *near, zt), rho(new, *near, 0.98) - rho(old, *near, zt)]
new(log_p, log_t, 0.0, 0.5)
res['hints'] = [int(new.kernel_args()[0][19].sti[k]) for k in (13, 8, 3)]
old(log_p, log_t, 0.0, zt)
res['hints_old'] = [int(old.kernel_args()[19].sti[k]) for k in (13, 8, 3)]
res['beyond'] = rho(new, 21.5, 8.35, 0.5) - rho(old, 21.5, 8.35, 0.5)        # above OPAL's 2e8 K
h, z = 1e-3, 0.5
r, r0 = new(log_p, log_t, 0.0, z), old(log_p, log_t, 0.0, z)
res['second'] = [float(r0.dnabla_ad_dlnt), float(r.dnabla_ad_dlnt), int(r0.messages)]
res['dlnt'] = [float(r.dlnrho_dlnt), (rho(new, log_p, log_t + h, z) - rho(new, log_p, log_t - h, z)) / (2 * h)]
res['dlnp'] = [float(r.dlnrho_dlnp), (rho(new, log_p + h, log_t, z) - rho(new, log_p - h, log_t, z)) / (2 * h)]
res['gas'] = float(r.gas_constant_over_mu * r.density * r.temperature / (r.beta * r.pressure)) - 1.0
f = np.zeros(4)
q = new.plain(log_t, 0.0, log_p, 0.0, 4.3, 0.0, 0.0, z, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
              0.0, 0.0, 0.0, 0.0, 0.0, True, False, 0)
res['plain'] = [[float(q[k]), float(v)] for k, v in ((2, r.log_density), (9, r.electrons_per_mass), (13, r.cp),
                                                     (14, r.nabla_ad), (17, r.dnabla_ad_dlnt))]
print(json.dumps(res))
'''


@pytest.mark.skipif(not TAHB.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_helium_burning_core(tmp_path):
    script = tmp_path / 'probe.py'
    script.write_text(_PROBE)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    done = subprocess.run([sys.executable, str(script), str(TAHB), str(tmp_path / 'out'), str(YREC), str(LOG_P),
                           str(LOG_T)], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    res = json.loads(done.stdout.strip().splitlines()[-1])
    assert res['same'], res
    for z, rho in MESA.items():
        assert res['rho'][str(z)] == pytest.approx(rho, abs=0.005), (z, res)
    assert abs(res['step']) < 1e-6 and abs(res['beyond']) < 1e-9, res
    assert abs(res['ramp'][0]) < 1e-6 and 0.05 < res['ramp'][1] < 0.12, res
    assert res['hints'] == res['hints_old'] and res['hints'][0] != 0, res
    for key in ('dlnt', 'dlnp'):
        assert res[key][0] == pytest.approx(res[key][1], rel=0.01), res
    assert abs(res['gas']) < 1e-12, res
    assert res['second'][0] == pytest.approx(res['second'][1], rel=1e-7) and res['second'][0] < -0.01, res
    assert res['second'][2] == 0, res
    for a, b in res['plain']:
        assert a == pytest.approx(b, rel=1e-7), res


def test_the_excess_is_checked():
    from pyrec.physics.eos_core import HeliumCoreEOS
    with pytest.raises(ValueError):
        HeliumCoreEOS(excess=0.0)
