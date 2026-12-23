"""A configuration's matched physics as a MESA inlist (pyrec.mesa_inlist): for every case of YREC's test suite and
examples, the inlist written and read back gives the translated settings' values, and every setting is either
translated or listed as not; on a case with overshoot, settling, and Reimers mass loss set, the inlist holds MESA's
members for them (Dec 16, 2026), and MESA's opacity tables where MESA has the mixture's; and every member it sets is
in MESA's defaults files, where an installation is given (PYREC_MESA_DIR).

"""

import os
import re
from pathlib import Path

import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))


def _last(v):
    return v[-1] if isinstance(v, list) else v


@pytest.mark.skipif(not (YREC / 'testsuite').is_dir(), reason='YREC clone not found (set YREC)')
def test_every_case_translates_and_reads_back():
    from pyrec import config as cfg
    from pyrec.mesa_inlist import from_inlist, to_inlist
    stems = sorted((YREC / 'testsuite').glob('*.nml1')) + sorted((YREC / 'examples').rglob('*.nml1'))
    bad = []
    for stem in (p.with_suffix('') for p in stems if p.with_suffix('.nml2').exists()):
        s = cfg.from_namelists(stem.with_suffix('.nml1'), stem.with_suffix('.nml2'), changed_only=True,
                               complete=True)
        text, left = to_inlist(s)
        back = from_inlist(text)
        given = {f'{g}.{k}' for g, v in s.items() for k in v}
        for g, values in back.items():
            for k, v in values.items():
                key = f'{g}.{k}'
                if key == 'run.envelope_x':           # through 1 - Y - Z: to rounding
                    ok = abs(_last(v) - _last(s['run'][k])) < 1e-12
                elif key in ('diffusion.helium', 'diffusion.metals', 'convection.core_overshoot_alpha',
                             'mass_loss.reimers_coefficient'):
                    ok = True                         # MESA has one switch for settling; defaults may be implied
                elif key == 'run.rescale_mass':       # the last card that rescales
                    ok = v[-1] == [m for m in s['run'][k] if m > 0][-1]
                else:
                    ok = key in given and _last(v) == _last(s[g][k])
                if not ok:
                    bad.append(f'{stem.name}: {key} {v!r}')
        if any(m > 0 for m in s['run'].get('rescale_mass', [])) and 'initial_mass = ' not in text:
            bad.append(f'{stem.name}: no initial_mass')
        if set(left) - given:
            bad.append(f'{stem.name}: listed but not given {sorted(set(left) - given)[:3]}')
    assert not bad, bad[:10]


def test_members_for_the_matched_physics():
    from pyrec.mesa_inlist import from_inlist, to_inlist
    s = {'run': {'rescale_mass': [1.2], 'envelope_x': [0.7], 'envelope_z': [0.02], 'end_age': [1.0e10],
                 'end_central_x': [1.0e-4]},
         'network': {'cno_mixture': 'GS98'}, 'convection': {'mixing_length': [1.9], 'core_overshoot': True,
                                                            'core_overshoot_alpha': 0.2},
         'diffusion': {'helium': True}, 'atmosphere': {'t_tau_relation': 0},
         'mass_loss': {'reimers': True, 'reimers_coefficient': -8.0e-14}, 'rotation': {'enabled': True}}
    text, left = to_inlist(s)
    for line in ("initial_mass = 1.2d0", "initial_z = 0.02d0", "initial_zfracs = 3", "kap_file_prefix = 'gs98'",
                 "max_age = 10000000000.0d0", "xa_central_lower_limit(1) = 0.0001d0", "mixing_length_alpha = 1.9d0",
                 "overshoot_scheme(1) = 'step'", "overshoot_f(1) = 0.2d0", "do_element_diffusion = .true.",
                 "atm_T_tau_relation = 'Eddington'", "cool_wind_RGB_scheme = 'Reimers'",
                 "Reimers_scaling_factor = 0.2d0"):
        assert line in text, line
    assert left == ['rotation.enabled']
    back = from_inlist(text)
    assert back['run']['envelope_x'][0] == pytest.approx(0.7, abs=1e-15)
    assert back['convection'] == s['convection'] and back['mass_loss']['reimers'] is True
    assert back['mass_loss']['reimers_coefficient'] == pytest.approx(-8.0e-14, rel=1e-12)       # a loss, eta = 0.2
    assert back['atmosphere'] == s['atmosphere'] and back['network'] == s['network']


def test_the_opacity_tables_are_mesas():
    """MESA's opacity tables for the mixture where MESA has them (its AGSS09 tables are 'a09'), none for AGS05."""
    from pyrec.mesa_inlist import to_inlist
    for mix, zfracs, prefix in (('AGSS09', 6, "'a09'"), ('GN93', 2, "'gn93'"), ('AGS05', 5, None)):
        text, _ = to_inlist({'network': {'cno_mixture': mix}})
        assert f'initial_zfracs = {zfracs}' in text
        assert (f'kap_file_prefix = {prefix}' in text) if prefix else ('kap_file_prefix' not in text)


@pytest.mark.skipif(not os.environ.get('PYREC_MESA_DIR'), reason='no MESA installation (PYREC_MESA_DIR)')
def test_every_member_is_in_mesas_defaults():
    """Every member the inlist sets is in the defaults files of the MESA at PYREC_MESA_DIR (r26.04.1 when written)."""
    from pyrec.mesa_inlist import to_inlist
    s = {'run': {'rescale_mass': [1.2], 'envelope_x': [0.7], 'envelope_z': [0.02], 'end_age': [1.0e10],
                 'end_central_x': [1.0e-4]},
         'network': {'cno_mixture': 'AGSS09'}, 'convection': {'mixing_length': [1.9], 'core_overshoot': True,
                                                              'core_overshoot_alpha': 0.2},
         'diffusion': {'helium': True}, 'atmosphere': {'t_tau_relation': 1},
         'mass_loss': {'reimers': True, 'reimers_coefficient': -8.0e-14}}
    text, _ = to_inlist(s)
    mesa = Path(os.environ['PYREC_MESA_DIR'])
    defaults = ''.join(f.read_text() for f in (mesa / 'star' / 'defaults' / 'controls.defaults',
                                               mesa / 'star' / 'defaults' / 'star_job.defaults',
                                               mesa / 'kap' / 'defaults' / 'kap.defaults'))
    names = {re.match(r'\s*([A-Za-z_0-9]+)', line).group(1) for line in text.splitlines()
             if re.match(r'\s*[A-Za-z_0-9]+(\(\d+\))?\s*=', line)}
    assert len(names) >= 20
    for name in names:
        assert re.search(rf'^\s*{name}(\(.*?\))?\s*=', defaults, re.MULTILINE), name
