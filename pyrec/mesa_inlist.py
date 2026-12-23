"""A configuration's matched physics as a MESA inlist, and back: the settings that YREC and MESA both have, translated
by name, and a list of those that have no counterpart.

The translation covers the start (mass, X, Z, the mixture of the metals), the stops (age, central X), convection
(the mixing length, core overshoot as MESA's step overshoot), settling, the atmosphere's T-tau relation, and Reimers
mass loss. Every other setting of the configuration is listed as not translated, and MESA's own choices (its equation
of state, its network, its opacity tables' files) are left to MESA's defaults: a matched run sets those by hand.

The inlist's member names, and the values it writes, are MESA r26.04.1's, checked against its
`star/defaults/controls.defaults`, `star_job.defaults`, and `kap/defaults/kap.defaults` (Dec 17, 2026; they were
written from MESA r22.11.1 as recalled, and all but one value, the opacity tables' prefix for AGSS09, held). The two
codes' definitions also differ where the names agree:
YREC's mixing length and MESA's (Cox's MLT, MESA's default) are not the same alpha, YREC's step overshoot starts at
the Schwarzschild boundary where MESA's starts f0 inside it, and the composition of the metals is MESA's
`initial_zfracs` by name only.

Functions
---------
to_inlist : A Config's matched settings as MESA inlist text, with the settings not translated.
from_inlist : The matched settings of a MESA inlist as a pyrec settings dict.

Constants
---------
ZFRACS : YREC's mixture names (AMIX) and MESA's initial_zfracs numbers.
KAP_PREFIX : YREC's mixture names and MESA's opacity tables (kap_file_prefix), where MESA has the mixture's.

"""

from __future__ import annotations

import re
from typing import Any

from pyrec.config import Config

ZFRACS = {'GN93': 2, 'GS98': 3, 'AGS05': 5, 'AGSS09': 6}
KAP_PREFIX = {'GN93': 'gn93', 'GS98': 'gs98', 'AGSS09': 'a09'}     # MESA has no AGS05 tables: its default stays

# YREC's T-tau relations (KTTAU) and MESA's atm_T_tau_relation.
# Reimers' formula: eta times this times L R / M in solar units, solar masses a year. YREC's CREIM is the product,
# negative for a loss.
REIMERS = -4.0e-13

_T_TAU = {0: 'Eddington', 1: 'Krishna_Swamy'}


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return '.true.' if v else '.false.'
    if isinstance(v, str):
        return f"'{v}'"
    if isinstance(v, float):
        return repr(v).replace('e', 'd') if 'e' in repr(v) else repr(v) + 'd0'
    return str(v)


def _last(value: Any) -> Any:
    """A per-kind-card value's last entry (the run's final card), or the value."""
    return value[-1] if isinstance(value, list) and value else value


def to_inlist(config: Config | dict) -> tuple[str, list[str]]:
    """The settings both codes have, as MESA inlist text (&star_job, &kap, &controls), and the configuration's keys
    not translated ('group.setting').

    Per-kind-card settings take the run's last card (the mass, the last card that rescales). The initial Y
    is 1 - X - Z of the envelope's X and Z.
    """
    s = config.settings if isinstance(config, Config) else config
    get = lambda g, k: (s.get(g) or {}).get(k)   # noqa: E731
    star_job: list[tuple[str, Any]] = []
    kap: list[tuple[str, Any]] = []
    controls: list[tuple[str, Any]] = []
    used: set[str] = set()

    mass = get('run', 'rescale_mass') or get('unmapped', 'rsclm')
    if isinstance(mass, list):                  # the last card that rescales (the others hold 0 or less)
        mass = next((v for v in reversed(mass) if isinstance(v, (int, float)) and v > 0), None)
    if isinstance(mass, (int, float)) and mass > 0:
        controls.append(('initial_mass', float(mass)))
        used |= {'run.rescale_mass', 'unmapped.rsclm'}
    x, z = _last(get('run', 'envelope_x')), _last(get('run', 'envelope_z'))
    if isinstance(z, (int, float)):
        controls.append(('initial_z', float(z)))
        kap.append(('Zbase', float(z)))
        used.add('run.envelope_z')
        if isinstance(x, (int, float)):
            controls.append(('initial_y', 1.0 - float(x) - float(z)))
            used.add('run.envelope_x')
    mix = get('network', 'cno_mixture')
    if isinstance(mix, str) and mix.strip().upper() in ZFRACS:
        star_job.append(('initial_zfracs', ZFRACS[mix.strip().upper()]))
        if mix.strip().upper() in KAP_PREFIX:
            kap.append(('kap_file_prefix', KAP_PREFIX[mix.strip().upper()]))
        used.add('network.cno_mixture')
    age = _last(get('run', 'end_age'))
    if isinstance(age, (int, float)) and age > 0:
        controls.append(('max_age', float(age)))
        used.add('run.end_age')
    xc = _last(get('run', 'end_central_x'))
    if isinstance(xc, (int, float)) and xc > 0:
        controls += [('xa_central_lower_limit_species(1)', 'h1'), ('xa_central_lower_limit(1)', float(xc))]
        used.add('run.end_central_x')
    alpha = _last(get('convection', 'mixing_length'))
    if isinstance(alpha, (int, float)):
        controls.append(('mixing_length_alpha', float(alpha)))
        used.add('convection.mixing_length')
    if get('convection', 'core_overshoot'):
        a = get('convection', 'core_overshoot_alpha')
        controls += [('overshoot_scheme(1)', 'step'), ('overshoot_zone_type(1)', 'burn_H'),
                     ('overshoot_zone_loc(1)', 'core'), ('overshoot_bdy_loc(1)', 'top'),
                     ('overshoot_f(1)', float(a or 0.0)), ('overshoot_f0(1)', 0.0)]
        used |= {'convection.core_overshoot', 'convection.core_overshoot_alpha'}
    if get('diffusion', 'helium') or get('diffusion', 'metals'):
        controls.append(('do_element_diffusion', True))
        used |= {'diffusion.helium', 'diffusion.metals'}
    kttau = get('atmosphere', 't_tau_relation')
    if kttau in _T_TAU:
        controls += [('atm_option', 'T_tau'), ('atm_T_tau_relation', _T_TAU[kttau]),
                     ('atm_T_tau_opacity', 'iterated')]
        used.add('atmosphere.t_tau_relation')
    if get('mass_loss', 'reimers') or get('unmapped', 'lreimer'):
        rates = [v for v in (get('mass_loss', 'reimers_coefficient'), get('unmapped', 'creim')) if v is not None]
        controls += [('cool_wind_RGB_scheme', 'Reimers'),
                     ('Reimers_scaling_factor', float(f'{rates[0] / REIMERS:.12g}') if rates else 1.0)]
        used |= {'mass_loss.reimers', 'mass_loss.reimers_coefficient', 'unmapped.lreimer', 'unmapped.creim'}

    text = ['! Written by pyrec.mesa_inlist.to_inlist: the settings YREC and MESA both have; MESA\'s defaults for the',
            '! rest. The member names are to be checked against MESA\'s defaults files (the module\'s docstring).', '']
    for name, members in (('star_job', star_job), ('kap', kap), ('controls', controls)):
        text.append(f'&{name}')
        text += [f'   {k} = {_value(v)}' for k, v in members]
        text += [f'/ ! end of {name} namelist', '']
    left = sorted(f'{g}.{k}' for g, values in s.items() if g != 'paths' for k in (values or {})
                  if f'{g}.{k}' not in used)
    return '\n'.join(text), left


def from_inlist(text: str) -> dict:
    """The matched settings of a MESA inlist (the members to_inlist writes) as a pyrec settings dict: a single kind
    card; the envelope's X from initial_y and initial_z."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        line = re.sub(r"!.*$", '', line).strip()
        m = re.match(r"([A-Za-z_]\w*(?:\(\d+\))?)\s*=\s*(.+)$", line)
        if m:
            values[m.group(1).lower()] = m.group(2).strip().rstrip(',')

    def num(k):
        return float(values[k].lower().replace('d', 'e'))

    def word(k):
        return values[k].strip("'\"")

    out: dict = {}
    put = lambda g, k, v: out.setdefault(g, {}).__setitem__(k, v)   # noqa: E731
    if 'initial_mass' in values:
        put('run', 'rescale_mass', [num('initial_mass')])
    if 'initial_z' in values:
        put('run', 'envelope_z', [num('initial_z')])
        if 'initial_y' in values:
            put('run', 'envelope_x', [1.0 - num('initial_y') - num('initial_z')])
    if 'initial_zfracs' in values:
        names = {v: k for k, v in ZFRACS.items()}
        n = int(values['initial_zfracs'])
        if n in names:
            put('network', 'cno_mixture', names[n])
    if 'max_age' in values:
        put('run', 'end_age', [num('max_age')])
    if values.get('xa_central_lower_limit_species(1)', '').strip("'\"") == 'h1':
        put('run', 'end_central_x', [num('xa_central_lower_limit(1)')])
    if 'mixing_length_alpha' in values:
        put('convection', 'mixing_length', [num('mixing_length_alpha')])
    if values.get('overshoot_scheme(1)', '').strip("'\"") == 'step':
        put('convection', 'core_overshoot', True)
        put('convection', 'core_overshoot_alpha', num('overshoot_f(1)'))
    if values.get('do_element_diffusion', '').lower().strip('.') == 'true':
        put('diffusion', 'helium', True)
        put('diffusion', 'metals', True)
    if 'atm_t_tau_relation' in values:
        rel = {v: k for k, v in _T_TAU.items()}.get(word('atm_t_tau_relation'))
        if rel is not None:
            put('atmosphere', 't_tau_relation', rel)
    if values.get('cool_wind_rgb_scheme', '').strip("'\"") == 'Reimers':
        put('mass_loss', 'reimers', True)
        eta = num('reimers_scaling_factor')
        if eta is not None:
            put('mass_loss', 'reimers_coefficient', REIMERS * eta)
    return out
