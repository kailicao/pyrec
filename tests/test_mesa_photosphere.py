"""pyrec.mesa.photosphere: MESA's photosphere tables written in the format of YREC's Kurucz tables, on made-up files in
MESA's layout (the values at the nodes, between two Z, at 37500 K, and outside the valid range) and through a
configuration, and, where MESA's data are installed (PYREC_MESA_DIR), against YREC's own Kurucz table where the two
should be near.

"""

import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pyrec.config import Config, to_namelists  # noqa: E402
from pyrec.mesa.photosphere import A_RAD, LOG_G, TEFF, Z_SUN, read_tables, write_table  # noqa: E402

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
MESA = Path(os.environ.get('PYREC_MESA_DIR', '/nonexistent')) / 'data' / 'atm_data'
GRID_TEFF = np.unique(np.concatenate([np.arange(2000.0, 10000.0, 250.0), np.arange(10000.0, 13000.0, 500.0),
                                      np.arange(13000.0, 51000.0, 1000.0)]))
GRID_LOG_G = np.arange(-0.5, 5.6, 0.5)


def _values(path):
    """log P by Teff and log g, as YREC reads them."""
    return np.array(Path(path).read_text().split('LOG PRESSURE:')[1].split(), dtype=float).reshape(57, 11)


def _made_up(folder):
    # log Pgas = 1 + 0.6 log g + log(Teff / 5000) - 0.2 [Z] at every point; at log g = -0.5, 0, 0.5, only 10 Teff valid.
    for name, z in (('Zm20', -2.0), ('Zm10', -1.0), ('Zm05', -0.5), ('Zp00', 0.0), ('Zp05', 0.5)):
        gas = 10.0**(1.0 + 0.6 * GRID_LOG_G + np.log10(GRID_TEFF / 5000.0)[:, None] - 0.2 * z)
        valid = ''.join(f'{n:4d}' for n in [10] * 3 + [len(GRID_TEFF)] * 10)
        head = '#Teff(K)| Pgas@' + ''.join(f'  log g ={g:5.2f} ' for g in GRID_LOG_G)
        rows = [f'{t:15.7E}' + ''.join(f'{p:15.7E}' for p in row) for t, row in zip(GRID_TEFF, gas)]
        (folder / f'{name}.tbl').write_text('\n'.join(
            ['#Table Version   5',
             f'#[Z/Z_SOLAR]={z:5.2f} [A/Fe]= 0.0 GN93     | VALID RANGE:{valid}', head, *rows]) + '\n')


@pytest.mark.parametrize('at', [0.0, -0.3, 0.9])
def test_the_table_holds_the_pressure_at_yrecs_points(tmp_path, at):
    _made_up(tmp_path)
    log_p = _values(write_table(tmp_path / 'out.tab', Z_SUN * 10.0**at, tmp_path))
    gas = 10.0**(1.0 + 0.6 * LOG_G + np.log10(TEFF / 5000.0)[:, None] - 0.2 * min(at, 0.5))     # clipped at 0.5
    true = np.log10(gas + A_RAD / 3.0 * TEFF[:, None]**4)
    cool = TEFF < 8000.0                                    # where the radiation, not a power law, is a small part
    assert np.abs(log_p - true)[cool][:, 2:].max() < 3.0e-4
    if at == 0.0:
        assert np.abs(log_p - true)[:-2, 2:].max() < 1.0e-6 and abs(log_p[-2, 10] - true[-2, 10]) < 1.0e-3
    assert (log_p[:4, :2] > 0.0).all() and (log_p[4:, :2] == -999.0).all()                     # 10 Teff from 2000 K


def test_a_configuration_takes_the_table(tmp_path):
    # As the module's docstring gives it: the two members reach YREC's namelists.
    c = Config.load(ROOT / 'tutorials' / 'yaml' / 'Test_solarGS98_base.yaml')
    _made_up(tmp_path)
    c.settings['atmosphere'] = {'t_tau_relation': 3}
    c.settings['unmapped']['fatm'] = write_table(tmp_path / 'photosphere.tab', Z_SUN, tmp_path)
    control, physics = (p.read_text() for p in to_namelists(c, tmp_path / 'a.nml1', tmp_path / 'a.nml2'))
    assert str(tmp_path / 'photosphere.tab') in control + physics
    assert re.search(r'(?mi)^\s*KTTAU\s*=\s*3\b', control + physics)


def test_a_folder_without_the_tables_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match='Zp00'):
        read_tables(tmp_path)


@pytest.mark.skipif(not MESA.is_dir(), reason="no MESA data (PYREC_MESA_DIR)")
def test_mesas_table_is_near_yrecs_kurucz_table(tmp_path):
    ours = write_table(tmp_path / 'out.tab', Z_SUN)
    kurucz = YREC / 'input' / 'atmos' / 'kurucz' / 'atmk1990p00.tab'
    a, b = _values(ours), _values(kurucz)
    assert Path(ours).read_text().split('LOG PRESSURE')[0].split('LOG TEFF')[1] == \
        kurucz.read_text().split('LOG PRESSURE')[0].split('LOG TEFF')[1]
    giants = slice(2, 7), slice(1, 8)                       # 4000 to 5000 K, log g 0.5 to 3.5
    assert np.abs(a - b)[giants].max() < 0.05
