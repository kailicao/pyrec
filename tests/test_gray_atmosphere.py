"""The atmosphere's T-tau relation alone (pyrec.physics.atmosphere.GrayAtmosphere): a Hopf function q(tau) given as a
function or a number gives YREC's own relations back, Eddington's to the last bit and Krishna Swamy's to its table's
interpolation, in a case run with the integrands' kernels (Dec 16, 2026)."""

import os
from pathlib import Path

import numpy as np
import pytest

from pyrec.physics.atmosphere import GrayAtmosphere, eddington, hopf_table, krishna_swamy

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'


def test_the_table_and_its_end():
    """The atmosphere ends where tau + q = 4/3: Eddington's tau = 2/3, Krishna Swamy's 0.312156330 (qatm.f, envint.f);
    q(0) is the function's own; a constant table gives its constant exactly."""
    from pyrec._translated.atmosphere.qatm import hopf_q
    e = hopf_table(eddington)
    assert abs(e[2] - np.log10(2.0 / 3.0)) < 1e-12 and e[3] == 2.0 / 3.0
    assert all(hopf_q(e, v) == 2.0 / 3.0 for v in (-12.0, -3.3, 0.0, 0.7, 5.0))
    k = hopf_table(krishna_swamy)
    assert abs(k[2] - np.log10(0.312156330)) < 1e-7 and abs(k[3] - 0.55) < 1e-15
    log_tau = np.linspace(-6, 2, 1001) + 0.000317          # off the nodes
    q = np.array([hopf_q(k, v) for v in log_tau])
    assert np.max(np.abs(q - krishna_swamy(10.0 ** log_tau))) < 3e-7
    with pytest.raises(ValueError):
        hopf_table(eddington, log_tau=[-1.0, -0.5, 0.2])


def test_temperature_follows_the_relation():
    g = GrayAtmosphere(krishna_swamy)
    lt = np.array([-4.0, -1.0, np.log10(0.312156330), 1.0])
    want = 3.76 - 0.031235 + 0.25 * np.log10(10.0 ** lt + krishna_swamy(10.0 ** lt))
    assert np.allclose(g.temperature(lt, 3.76), want, rtol=0, atol=1e-7)
    assert abs(g.temperature(g.hopf[2], 3.76) - 3.76) < 1e-4    # T = Teff at the end, to YREC's 0.031235


def _cut(kttau, models_evolved=3):
    from pyrec import config as cfg
    s = cfg.from_namelists(ZAMS.with_suffix('.nml1'), ZAMS.with_suffix('.nml2'), changed_only=True)
    s['run']['models_per_kind_card'] = [2, models_evolved]
    s['unmapped']['lstore'] = False
    s.setdefault('atmosphere', {})['t_tau_relation'] = kttau
    return s


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_case_run_with_its_own_relation(tmp_path):
    """Eddington's q = 2/3 with YREC's end gives the KTTAU = 0 run to the last bit (.track); Krishna Swamy's function
    gives the KTTAU = 1 run to 1e-6 in log L and log Teff, where the two relations differ by more than 1e-4."""
    import pyrec
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    edd = pyrec.run(_cut(0), tmp_path / 'edd', **opts)
    mine = pyrec.run(_cut(0), tmp_path / 'mine', families={'atmosphere': GrayAtmosphere(2.0 / 3.0,
                                                                                      log_tau_end=-0.176091259)},
                     **opts)
    assert Path(mine.files['track']).read_bytes() == Path(edd.files['track']).read_bytes()
    ks = pyrec.run(_cut(1), tmp_path / 'ks', **opts)
    ks_mine = pyrec.run(_cut(0), tmp_path / 'ks_mine', families={'atmosphere': GrayAtmosphere(krishna_swamy)}, **opts)
    for key in ('log_teff', 'log_luminosity'):
        a = np.asarray(ks.history[key])
        b = np.asarray(ks_mine.history[key])
        assert np.max(np.abs(a - b)) < 1e-6, (key, a - b)
        assert np.max(np.abs(a - np.asarray(edd.history[key]))) > 1e-4, key
