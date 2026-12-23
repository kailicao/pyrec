"""A tabulated EOS blended into YREC's (pyrec.physics.eos_blend.BlendedEOS), with tables made from YREC's own EOS
(no Potekhin & Chabrier or Skye table is in YREC's input): below the blend's density and outside the table, YREC's
EOS to the bit; at the table's nodes with the whole weight, YREC's values back; halfway up the density range, half of
a shift the table carries; `point` and `plain` alike; and a case run with a blend that never applies gives the
default's .track byte for byte (Dec 16, 2026)."""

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
from pyrec.physics.eos import EOS
from pyrec.physics.eos_blend import BlendedEOS, table_from, TABLE_FIELDS
stem, out, start = sys.argv[1:4]
settings = cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True)
pyrec.setup(settings, output=out, yrec_start=start)
x, z = 0.7, 0.02
lt = 6.8 + 0.05 * np.arange(11)
lp = 16.0 + 0.05 * np.arange(31)
tab = table_from(EOS(), lt, lp, x, z)
res = {}
nodes_t, nodes_p = np.meshgrid(lt[2:9:3], lp[5:26:5], indexing='ij')
d = EOS()(nodes_p, nodes_t, x, z)
dl = np.asarray(d.log_density)
# The whole weight everywhere: YREC's values back at the nodes.
whole = BlendedEOS(lt, lp, tab, (-50.0, -50.0))(nodes_p, nodes_t, x, z)
res['nodes'] = max(float(np.max(np.abs(np.asarray(getattr(whole, f)) - np.asarray(getattr(d, f)))
                             / np.maximum(np.abs(np.asarray(getattr(d, f))), 1e-300))) for f in TABLE_FIELDS)
# No weight (the blend starts above every point) and outside the table: YREC's EOS to the bit.
none = BlendedEOS(lt, lp, tab + 1.0, (50.0, 51.0))(nodes_p, nodes_t, x, z)
outside = BlendedEOS(lt + 3.0, lp, tab + 1.0, (-50.0, -50.0))(nodes_p, nodes_t, x, z)
res['none'] = all(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True) for a, b in zip(d, none))
res['outside'] = all(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True) for a, b in zip(d, outside))
# Halfway up the density range, at one node: half of a shift of 0.01 in log rho.
shifted = tab.copy()
shifted[0] += 0.01
k = (1, 2)
half = BlendedEOS(lt, lp, shifted, (dl[k] - 1.0, dl[k] + 1.0))(nodes_p[k], nodes_t[k], x, z)
res['half'] = float(np.asarray(half.log_density) - dl[k])
res['beta14'] = float(np.asarray(half.radiation_term) - (1.0 - np.asarray(half.beta)))
# plain (the translated eqstat's interface) against point, off the nodes.
b = BlendedEOS(lt, lp, shifted, (dl[k] - 1.0, dl[k] + 1.0))
tl, pl = 7.013, 16.537
pt = b(pl, tl, x, z)
f = np.zeros(4)
r = b.plain(tl, 0.0, pl, 0.0, float(pt.log_density), 0.0, x, z, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, False, 0)
res['plain'] = [float(r[2]), float(pt.log_density), float(r[13]), float(pt.cp)]
print(json.dumps(res))
'''


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_the_blend_outside_a_run(tmp_path):
    script = tmp_path / 'blend_probe.py'
    script.write_text(_PROBE)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env['YREC_INPUT'] = str(YREC / 'input')
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC / 'startmodels')],
                          env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    res = json.loads(done.stdout.strip().splitlines()[-1])
    assert res['nodes'] < 1e-9, res                       # the table's own values back at its nodes
    assert res['none'] and res['outside'], res            # no weight, or off the table: YREC's to the bit
    assert res['half'] == pytest.approx(0.005, abs=1e-9), res
    assert res['beta14'] == 0.0, res                      # BETA14 = 1 - BETA, as YREC's ramp to OPAL 2006 sets it
    assert res['plain'][0] == pytest.approx(res['plain'][1], abs=1e-12), res
    assert res['plain'][2] == pytest.approx(res['plain'][3], rel=1e-12), res


def test_the_table_is_checked():
    import numpy as np
    from pyrec.physics.eos_blend import BlendedEOS
    lt, lp = np.linspace(7.0, 8.0, 5), np.linspace(16.0, 18.0, 9)
    with pytest.raises(ValueError):
        BlendedEOS(lt, lp, np.zeros((9, 9, 5)), (0.0, 1.0))           # the axes swapped
    with pytest.raises(ValueError):
        BlendedEOS(np.array([7.0, 7.1, 7.3]), lp, np.zeros((9, 3, 9)), (0.0, 1.0))   # not evenly spaced
    with pytest.raises(ValueError):
        BlendedEOS(lt, lp, np.zeros((9, 5, 9)), (1.0, 0.0))           # the range reversed


def _tahb(models):
    from pyrec import config as cfg
    s = cfg.from_namelists(TAHB.with_suffix('.nml1'), TAHB.with_suffix('.nml2'), changed_only=True)
    s['run']['models_per_kind_card'] = [10, models]
    s['unmapped']['lstore'] = False
    return s


_CORE_TABLE = '''
import sys
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec.physics.eos import EOS
from pyrec.physics.eos_blend import table_from
stem, out, start, npz = sys.argv[1:5]
pyrec.setup(cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True), output=out, yrec_start=start)
lt, lp = 7.5 + 0.02 * np.arange(41), 19.0 + 0.05 * np.arange(71)
np.savez(npz, lt=lt, lp=lp, table=table_from(EOS(), lt, lp, 0.0, 0.02))
'''


@pytest.mark.skipif(not TAHB.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_case_run_with_a_blend(tmp_path):
    """The suite's 1 M_sun horizontal-branch case, five models into core helium burning: a blend that starts above
    every density of the star gives the default's .track byte for byte; YREC's own EOS for a helium core (X = 0,
    Z = 0.02), tabulated and blended in above log rho 3, changes the star, by little."""
    import numpy as np
    import pyrec
    from pyrec.physics.eos_blend import BlendedEOS
    script = tmp_path / 'core_table.py'
    script.write_text(_CORE_TABLE)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env['YREC_INPUT'] = str(YREC / 'input')
    npz = tmp_path / 'core.npz'
    done = subprocess.run([sys.executable, str(script), str(TAHB), str(tmp_path / 'tab'), str(YREC / 'startmodels'),
                           str(npz)], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    t = np.load(npz)
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    default = pyrec.run(_tahb(5), tmp_path / 'default', **opts)
    never = pyrec.run(_tahb(5), tmp_path / 'never', families={'eos': BlendedEOS(t['lt'], t['lp'], t['table'],
                                                                                 (12.0, 13.0))}, **opts)
    assert Path(never.files['track']).read_bytes() == Path(default.files['track']).read_bytes()
    core = pyrec.run(_tahb(5), tmp_path / 'core', families={'eos': BlendedEOS(t['lt'], t['lp'], t['table'],
                                                                                (3.0, 3.5))}, **opts)
    assert Path(core.files['track']).read_bytes() != Path(default.files['track']).read_bytes()
    la, lb = np.asarray(default.history['log_luminosity']), np.asarray(core.history['log_luminosity'])
    assert la.shape == lb.shape and np.max(np.abs(lb - la)) < 1e-2
