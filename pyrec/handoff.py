"""From the tip of the red-giant branch to the zero-age horizontal branch, past the helium flash: a handoff, not an
evolution through the flash.

YREC does not follow the flash: its red-giant runs stop at helium ignition (the suite's `HeIgnite` case) or before
(the suite's red-giant case stops at model 9399 in YREC itself), and its horizontal-branch runs start from a stored
ZAHB model rescaled to the star (the examples' `run_from_zahb_to_tahb`: rescale cards, KINDRN = 2, with the total
mass RSCLM, the helium core's mass RSCLCM, and the envelope's X and Z, RSCLX and RSCLZ, then an evolve card). The
handoff joins the two: it reads the star at the end of a red-giant run (its total mass, helium core, and surface X
and Z, from the run's history) and writes them into a ZAHB case's rescale cards. What the flash changes is left out,
as in YREC's own ZAHB runs: the mass lost on the way (set the tip's mass lower by hand, or with a mass-loss rate on
the red giant branch), the carbon the flash makes in the core, and the envelope's mixing.

Functions
---------
tip : The star at the end of a red-giant run (a Model with its history).
tip_from_track : The same from a run's .track file (a run that ends with YREC's own stop gives no Model).
zahb_settings : A ZAHB case's settings with its rescale cards set to a tip.

"""

from __future__ import annotations

import copy
from typing import Any


def tip(model: Any) -> dict:
    """The star at the end of a run: {'mass', 'he_core_mass' (M_sun), 'surface_x', 'surface_z', 'age' (Gyr),
    'log_luminosity'}, from the last row of the Model's history (pyrec.history)."""
    h = model.history
    out = {k: float(h[k][-1]) for k in ('mass', 'he_core_mass', 'surface_x', 'surface_z', 'age', 'log_luminosity')}
    if out['he_core_mass'] <= 0.0:
        raise ValueError("handoff: the run's last model has no helium core (no hydrogen-burning shell)")
    return out


_TRACK = {'mass': 'Mass_msun', 'he_core_mass': 'MHshell_mid', 'surface_x': 'X_sur', 'surface_z': 'Z_sur',
          'age': 'Age_gyr', 'log_luminosity': 'LogL_lsun'}


def tip_from_track(path) -> dict:
    """`tip`'s values from the last row of a .track file (WRTOUT's format, ITRVER 0: the header line that names the
    columns, from Step on, then one row per model): for a red-giant run that ends with YREC's own stop, as the test
    suite's HeIgnite case does when log T leaves the opacity tables at the ignition, so that pyrec.run returns no
    Model."""
    names, last = None, None
    with open(path) as fh:
        for line in fh:
            words = line.lstrip('#').split()
            if words[:1] == ['Step']:
                names = words
            elif names and line[:1] != '#' and len(words) == len(names):
                last = words
    if names is None or last is None:
        raise ValueError(f"handoff: no column names or no model in {path}")
    out = {k: float(last[names.index(col)].replace('D', 'E')) for k, col in _TRACK.items()}
    if out['he_core_mass'] <= 0.0:
        raise ValueError("handoff: the run's last model has no helium core (no hydrogen-burning shell)")
    return out


def zahb_settings(star: dict, zahb: dict, mass_lost: float = 0.0) -> dict:
    """A ZAHB case's settings (a dict as pyrec.config.from_namelists gives it, the sketch's groups and 'unmapped'),
    with every rescale card (KINDRN = 2) set to the star: the total mass less `mass_lost` (M_sun, taken from the
    envelope), the helium core's mass, and the surface X and Z.

    Raises
    ------
    ValueError
        When the case has no rescale card, or the core would hold the whole star.
    """
    s = copy.deepcopy(zahb)
    kinds = list(s.get('run', {}).get('kind') or [])
    cards = [i for i, k in enumerate(kinds) if k == 2]
    if not cards:
        raise ValueError("handoff: the ZAHB case has no rescale card (run.kind = 2)")
    mass = star['mass'] - mass_lost
    if star['he_core_mass'] >= mass:
        raise ValueError(f"handoff: a core of {star['he_core_mass']:.4f} M_sun in a star of {mass:.4f} M_sun")
    n = len(kinds)
    un = s.setdefault('unmapped', {})
    for key, value in (('rsclm', mass), ('rsclcm', star['he_core_mass']), ('rsclx', star['surface_x']),
                       ('rsclz', star['surface_z'])):
        v = list(un.get(key) or [-1.0] * n)
        v += [-1.0] * (n - len(v))
        for i in cards:
            v[i] = float(value)
        un[key] = v
    for key, value in (('envelope_x', star['surface_x']), ('envelope_z', star['surface_z'])):
        s['run'][key] = [float(value)] * n          # the envelope's labels, as the cards rescale it
    return s
