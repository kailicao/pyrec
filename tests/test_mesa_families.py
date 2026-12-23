"""pyrec's MESA families (pyrec.mesa.families): MesaOpacity's compiled `point` and `plain` give MESA's kap_get through
the wrapper (pyrec.mesa.kap); MesaEOS's density is eosPT_get's at the gas pressure, its second derivatives agree with
central differences of its own first ones, its ionization fractions are YREC's, and, after a case's setup, it stays
within 1% of YREC's EOS from the Sun's center to its photosphere, and its one setup a process refuses a second inlist;
pyrec's ÆSOPUS reader gives MESA's values on MESA's own table; a degenerate core's table for BlendedEOS made from
MesaEOS; a short case run with both families goes through and stays near YREC's star, and one with MESA's AGSS09
opacities; MesaScreening's energy and its derivatives at the Sun's core, and a short case run with it. Skips without
the built wrapper (PYREC_MESA_LIB, PYREC_MESA_DIR: pyrec/mesa/build.sh).

"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'
HAVE = (Path(os.environ.get('PYREC_MESA_LIB', '/nonexistent')) / 'libpyrec_mesa.so').is_file() and \
    bool(os.environ.get('PYREC_MESA_DIR'))
skip = pytest.mark.skipif(not HAVE, reason='no MESA wrapper (PYREC_MESA_LIB, PYREC_MESA_DIR: pyrec/mesa/build.sh)')

# (log T, log P) from the solar center to the envelope, and (log rho, log T) for the opacity.
TP = np.array([(7.19, 17.37), (7.0, 16.6), (6.8, 15.8), (6.5, 14.6), (6.2, 13.4), (5.8, 11.8), (5.2, 9.6),
               (4.6, 7.0), (4.2, 5.4)])
RT = np.array([(2.05, 7.19), (0.0, 6.5), (-2.0, 6.0), (-5.0, 4.6), (-7.0, 4.0), (-8.0, 3.7)])


def _composition(x, z):
    c = np.zeros(16)
    c[1], c[2], c[3] = x, 1.0 - x - z, z
    return c


@skip
def test_mesa_opacity_point_and_plain_give_kap_get():
    from pyrec.mesa import kap, species_fractions
    from pyrec.mesa.families import MesaOpacity
    fam = MesaOpacity()
    data = fam.kernel_args()
    comp = _composition(0.70, 0.018)
    for lr, lt in RT:
        want = kap.kap(lr, lt, species_fractions(comp))
        got = MesaOpacity.point(lr, lt, 0.70, 0.018, comp, np.zeros(4), data)
        assert got[4] == 0 and got[0] == want[0] and got[2] == want[1] and got[3] == want[2], (lr, lt, got, want)
        assert got[1] == pytest.approx(np.log10(want[0]), rel=1e-15)
        assert fam.plain(lr, lt, 0.70, 0.018, comp, np.zeros(4)) == got[:4]


_AESOPUS_PROBE = """
import json
from pathlib import Path
import numpy as np
from pyrec.mesa import kap, mesa_dir, species_fractions
from pyrec.physics.aesopus import evaluate, read_h5
t = read_h5(Path(mesa_dir()) / 'data' / 'kap_data' / 'AESOPUS_AGSS09.h5')
x, z = 0.7, 0.02
kap.init('a09', 'AESOPUS', 'AESOPUS_AGSS09.h5', z)
c = np.zeros(16)
fco, fc, fn = t.refs
c[1], c[2], c[3] = x, 1.0 - x - z, z
c[5], c[7], c[9] = z * 10 ** fc, z * 10 ** fn, z * 10 ** fc / 10 ** fco
out = []
for lt in (3.30, 3.50, 3.60, 3.70):
    for lr in (-6.0, -4.0, -2.0, 0.0):
        ld = lr + 3 * lt - 18
        k = kap.kap(ld, lt, species_fractions(c))[0]
        out.append((evaluate(tuple(t), ld, lt, x, z, c, True)[0], float(np.log10(k))))
print(json.dumps(out))
"""


@skip
def test_aesopus_reader_on_mesas_file(tmp_path):
    """pyrec's AESOPUS reader (pyrec.physics.aesopus) on MESA's own AESOPUS_AGSS09.h5, whose Z tables each have their
    own fCO, fC, fN axes: at a table's Z (MESA reads its AESOPUS table at Zbase, here the point's Z), a node of X,
    the reference C, N, O, and nodes of log R and log T below 3.80 (MESA's opacity there is the table's), pyrec's
    value is MESA's kap_get's to the file's float32 precision."""
    import json
    import subprocess
    script = tmp_path / 'aesopus_probe.py'
    script.write_text(_AESOPUS_PROBE)
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stderr[-2000:]
    pairs = json.loads(done.stdout.strip().splitlines()[-1])
    assert len(pairs) == 16
    for ours, mesa in pairs:
        assert ours == pytest.approx(mesa, abs=1e-6)


_SKYE_PROBE = """
import json, sys
from pathlib import Path
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec.mesa import eos as meos, species_fractions
from pyrec.mesa.families import MesaEOS
from pyrec.physics.eos import EOS
from pyrec.physics.eos_blend import BlendedEOS, TABLE_FIELDS, table_from
case, out, yrec = sys.argv[1:4]
pyrec.setup(cfg.from_namelists(case + '.nml1', case + '.nml2', changed_only=True), output=Path(out),
            yrec_input=Path(yrec) / 'input', yrec_start=Path(yrec) / 'startmodels')
x, z = 0.0, 0.02
lt = np.round(np.arange(7.3, 8.101, 0.2), 10)
lp = np.round(np.arange(19.0, 23.001, 0.5), 10)
table = table_from(MesaEOS(), lt, lp, x, z)
tt, pp = np.meshgrid(lt, lp, indexing='ij')
b = BlendedEOS(lt, lp, table, (3.0, 3.5))(pp.ravel(), tt.ravel(), x, z)
m = MesaEOS()(pp.ravel(), tt.ravel(), x, z)
whole = np.asarray(EOS()(pp.ravel(), tt.ravel(), x, z).log_density) >= 3.5
diff = {n: float(np.max(np.abs((np.asarray(getattr(b, n)) - np.asarray(getattr(m, n)))[whole])
                        / np.maximum(1.0, np.abs(np.asarray(getattr(m, n))[whole])))) for n in TABLE_FIELDS}
c = np.zeros(16)
c[2], c[3], c[9] = 1.0 - z, z, z
# the total pressure as the gas pressure: radiation's is below 1e-4 of it at these two points
skye = [float(meos.eos_pt(p, t, species_fractions(c))[3][-3]) for t, p in ((7.3, 19.0), (8.1, 23.0))]
print(json.dumps(dict(nonfinite=int((~np.isfinite(table)).sum()), whole=int(whole.sum()), diff=diff, skye=skye)))
"""


@skip
@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_blended_eos_table_from_mesa(tmp_path):
    """A degenerate helium core's table for BlendedEOS (pyrec.physics.eos_blend) made from MesaEOS by table_from: MESA
    takes it from Skye (its default for these densities), and where the blend is whole the family gives MESA's values
    at the table's nodes.

    """

    import json
    import subprocess
    script = tmp_path / 'skye_probe.py'
    script.write_text(_SKYE_PROBE)
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC)],
                          capture_output=True, text=True, timeout=1800, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    r = json.loads(done.stdout.strip().splitlines()[-1])
    assert r['nonfinite'] == 0 and r['whole'] > 0
    assert all(v < 1e-5 for v in r['diff'].values()), r['diff']
    assert r['skye'] == [1.0, 1.0]


@pytest.fixture
def yrec_constants(monkeypatch):
    """What YREC's EOS asks for before an evaluation on arrays: its constants and a surface's mixture (the ions per unit
    mass). MESA's result needs neither."""
    from pyrec._translated.convection import comp_mod
    from pyrec._translated.io import constants_mod
    monkeypatch.setattr(constants_mod, 'cln', np.log(10.0))
    monkeypatch.setattr(comp_mod, 'amuenv', 0.77)


@skip
def test_mesa_eos_density_and_second_derivatives(yrec_constants):
    from pyrec.mesa import eos, species_fractions
    from pyrec.mesa.families import _CRAD, MesaEOS
    fam = MesaEOS()
    x, z = 0.70, 0.018
    r = fam(TP[:, 1], TP[:, 0], x, z)
    xa = species_fractions(_composition(x, z))
    for k, (lt, lp) in enumerate(TP):
        pgas = 10.0 ** lp - _CRAD * 10.0 ** (4 * lt) / 3.0
        assert r.log_density[k] == pytest.approx(eos.eos_pt(np.log10(pgas), lt, xa)[0], abs=1e-12)
        assert r.beta[k] == pytest.approx(pgas / 10.0 ** lp, rel=1e-12)
    h, ln10 = 1e-3, np.log(10.0)
    for k, (lt, lp) in enumerate(TP):
        d = fam(np.array([lp, lp, lp, lp + h, lp - h]), np.array([lt, lt + h, lt - h, lt, lt]), x, z)
        central = {'d2lnrho_dlnt2': (d.dlnrho_dlnt[1] - d.dlnrho_dlnt[2]) / (2 * h * ln10),
                   'd2lnrho_dlnt_dlnp': (d.dlnrho_dlnt[3] - d.dlnrho_dlnt[4]) / (2 * h * ln10),
                   'dcp_dlnt': np.log(d.cp[1] / d.cp[2]) / (2 * h * ln10),
                   'dcp_dlnp': np.log(d.cp[3] / d.cp[4]) / (2 * h * ln10),
                   'dnabla_ad_dlnt': np.log(d.nabla_ad[1] / d.nabla_ad[2]) / (2 * h * ln10),
                   'dnabla_ad_dlnp': np.log(d.nabla_ad[3] / d.nabla_ad[4]) / (2 * h * ln10)}
        for name, want in central.items():
            got = getattr(d, name)[0]
            assert got == pytest.approx(want, rel=2e-3, abs=2e-6), (lt, lp, name, got, want)


_NEAR_YREC = """
import json, sys
from pathlib import Path
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec.mesa import eos
from pyrec.mesa.families import MesaEOS
from pyrec.physics.eos import EOS
stem, out, yrec, tests = sys.argv[1:5]
sys.path.insert(0, tests)
from test_mesa_families import TP, _composition
pyrec.setup(cfg.from_namelists(stem + '.nml1', stem + '.nml2', changed_only=True), output=out,
            yrec_input=yrec + '/input', yrec_start=yrec + '/startmodels')
x, z = 0.70, 0.018
c = np.repeat(_composition(x, z)[:, None], len(TP), axis=1)
m = MesaEOS()(TP[:, 1], TP[:, 0], x, z, composition=c)
y = EOS()(TP[:, 1], TP[:, 0], x, z, composition=c)
rel = {k: (np.asarray(getattr(m, k)) / np.asarray(getattr(y, k)) - 1.0).tolist()
       for k in ('dlnrho_dlnt', 'dlnrho_dlnp', 'cp', 'nabla_ad')}
rel['density'] = (10.0 ** (np.asarray(m.log_density) - np.asarray(y.log_density)) - 1.0).tolist()
ion = [MesaEOS()(TP[:, 1], TP[:, 0], x, z).ionization, EOS()(TP[:, 1], TP[:, 0], x, z).ionization]
raised = []
for inlist in ('', Path(out) / 'another.inlist'):
    try:
        eos.init(str(inlist) if inlist else '')
        raised.append(False)
    except RuntimeError:
        raised.append(True)
print(json.dumps(dict(rel=rel, raised=raised, ionization=[v.tolist() for v in ion])))
"""


@skip
@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_mesa_eos_near_yrecs_and_its_one_setup(tmp_path):
    """After a case's setup, MesaEOS's density, its derivatives, cp, and nabla_ad stay within 1% of YREC's EOS at
    the points from the Sun's center to its photosphere (within 0.3% on Cardinal, Dec 17, 2026); and MESA's eos, set
    up once a process, takes a later call with no inlist as it is and refuses another inlist. MesaEOS's ionization
    fractions are YREC's EOS's at each point (MESA gives none; YREC's conductive opacity reads them): One that left them
    as it found them, as before the fix of Dec 17, 2026, gives 0 here; in a run, the last fractions YREC's EOS had set.

    """

    import json
    import subprocess
    script = tmp_path / 'near.py'
    script.write_text(_NEAR_YREC)
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC),
                           str(Path(__file__).resolve().parent)], capture_output=True, text=True, timeout=1800,
                          check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    r = json.loads(done.stdout.strip().splitlines()[-1])
    for name, values in r['rel'].items():
        assert np.all(np.abs(values) < 0.01), (name, values)
    assert r['raised'] == [False, True]
    got, want = (np.array(v) for v in r['ionization'])
    assert np.ptp(want[0]) > 0.0                                  # the fractions change along the points
    assert np.allclose(got, want, rtol=1e-10, atol=1e-12)


@skip
@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_case_run_with_mesa_eos_and_opacity(tmp_path):
    """Five models of the ZAMS case in child processes: YREC's families, then MESA's EOS and opacity; MESA's
    physics changes the star, by less than 0.01 dex in L, R, and Teff. Then MESA's AGSS09 opacities (the `a09`
    tables and Ferguson's `lowT_fa05_a09p`), which YREC's input does not hold, with YREC's EOS: a run that goes
    through, to another star.

    """

    import pyrec
    from pyrec.mesa.families import MesaEOS, MesaOpacity
    from test_run_config import _zams_cut
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    default = pyrec.run(_zams_cut(5), tmp_path / 'default', **opts)
    mesa = pyrec.run(_zams_cut(5), tmp_path / 'mesa', families={'eos': MesaEOS(), 'opacity': MesaOpacity()}, **opts)
    a, b = default.history, mesa.history
    assert len(a['log_teff']) == len(b['log_teff'])
    for name in ('log_teff', 'log_luminosity', 'log_radius'):
        assert abs(b[name][-1] - a[name][-1]) < 1e-2, name
    assert b['log_luminosity'][-1] != a['log_luminosity'][-1]
    a09 = MesaOpacity(kap_file_prefix='a09', kap_lowT_prefix='lowT_fa05_a09p')
    c = pyrec.run(_zams_cut(5), tmp_path / 'a09', families={'opacity': a09}, **opts).history
    assert len(c['log_teff']) == len(a['log_teff'])
    for name in ('log_teff', 'log_luminosity', 'log_radius'):
        assert abs(c[name][-1] - a[name][-1]) < 5e-2, name
    assert c['log_luminosity'][-1] != b['log_luminosity'][-1]


_SCREEN_PROBE = """
import json, sys
from pathlib import Path
import numpy as np
import pyrec
from pyrec import config as cfg
from pyrec.mesa.families import MesaScreening
from pyrec.physics.network import Network
case, out, yrec = sys.argv[1:4]
pyrec.setup(cfg.from_namelists(case + '.nml1', case + '.nml2', changed_only=True), output=Path(out),
            yrec_input=Path(yrec) / 'input', yrec_start=Path(yrec) / 'startmodels')
c = np.zeros(16)
c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[9] = 0.35, 0.63, 0.02, 1e-5, 2e-5, 1e-6, 0.012, 0.008
c = c[:, None]
h = 1e-5
r = {}
names = ('p+p', 'he3+he3', 'he3+he4', 'c12+p', 'c13+p', 'n14+p', 'o16+p')
fams = {'yrec': Network(), 'chugunov': MesaScreening(), 'salpeter': MesaScreening(mode='salpeter'),
        'ones': MesaScreening({n: np.zeros(2) for n in names}, np.array([6.0, 8.0]))}
for name, f in fams.items():
    def eps(dl, tl):
        return float(f(np.array([dl]), np.array([tl]), c).epsilon[0])
    a = f(np.array([2.167]), np.array([7.186]), c)
    r[name] = dict(eps=float(a.epsilon[0]), pet=float(a.depsilon_dlnt[0]), pep=float(a.depsilon_dlnrho[0]),
                   fd_t=(eps(2.167, 7.186 + h) - eps(2.167, 7.186 - h)) / (2 * h * np.log(10.0)),
                   fd_d=(eps(2.167 + h, 7.186) - eps(2.167 - h, 7.186)) / (2 * h * np.log(10.0)))
cm = np.zeros((16, 2))
cm[:, 1] = c[:, 0]
plain = fams['chugunov'].plain(2.167, 7.186, cm, 1, tuple(np.zeros(2) for _ in range(15)))
r['plain_eps'] = float(plain[7])
print(json.dumps(r))
"""


@skip
@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_mesa_screening_at_the_suns_core(tmp_path):
    """MesaScreening at a point of the Sun's core: MESA's default screening (Chugunov et al. 2007) lowers the energy
    from YREC's weak screening by 2 to 6%, MESA's Salpeter screening stays within 1% of YREC's, factors of 1 on the
    rates change nothing, PET and PEP agree with central differences of the energy, and `plain` gives `point`'s.

    """

    import json
    import subprocess
    script = tmp_path / 'screen_probe.py'
    script.write_text(_SCREEN_PROBE)
    done = subprocess.run([sys.executable, str(script), str(ZAMS), str(tmp_path / 'out'), str(YREC)],
                          capture_output=True, text=True, timeout=1800, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    r = json.loads(done.stdout.strip().splitlines()[-1])
    assert 0.94 < r['chugunov']['eps'] / r['yrec']['eps'] < 0.98, r
    assert abs(r['salpeter']['eps'] / r['yrec']['eps'] - 1.0) < 0.01, r
    assert r['ones']['eps'] == r['chugunov']['eps'] and r['ones']['pet'] == r['chugunov']['pet'], r
    for name in ('chugunov', 'salpeter'):
        assert abs(r[name]['pet'] / r[name]['fd_t'] - 1.0) < 1e-3, (name, r[name])
        assert abs(r[name]['pep'] / r[name]['fd_d'] - 1.0) < 1e-3, (name, r[name])
    assert r['plain_eps'] == r['chugunov']['eps']


@skip
@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_case_run_with_mesa_screening(tmp_path):
    """Five models of the ZAMS case in child processes with MESA's screening, alone and with factors of 1 on the
    rates (MESA's rates' path): both go through, to the same star, which differs from YREC's by less than 0.01 dex
    in L, R, and Teff.

    """

    import pyrec
    from pyrec.mesa.families import MesaScreening
    from test_run_config import _zams_cut
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    default = pyrec.run(_zams_cut(5), tmp_path / 'default', **opts).history
    screened = pyrec.run(_zams_cut(5), tmp_path / 'screened', families={'network': MesaScreening()}, **opts).history
    names = ('p+p', 'he3+he3', 'he3+he4', 'c12+p', 'c13+p', 'n14+p', 'o16+p')
    ones = MesaScreening({n: np.zeros(2, dtype=np.float64) for n in names}, np.array([6.0, 8.0]))
    both = pyrec.run(_zams_cut(5), tmp_path / 'both', families={'network': ones}, **opts).history
    assert len(screened['log_teff']) == len(default['log_teff'])
    for name in ('log_teff', 'log_luminosity', 'log_radius'):
        assert abs(screened[name][-1] - default[name][-1]) < 1e-2, name
        assert both[name][-1] == screened[name][-1], name
    assert screened['log_luminosity'][-1] != default['log_luminosity'][-1]
