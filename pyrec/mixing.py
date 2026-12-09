"""The composition over a step, through the families: YREC's MIX (mix.f lines 115-505) in its order, block by block,
each block a family's method.

MIX is called at level 1 by main.f (line 785, on a step that ages the star, before rezoning) and at levels 3 and 4
by CRRECT (crrect.f lines 151-162, after the composition is reset to the start of the step). `advance_composition`
is that one sequence for every level, so that a family replaced for the composition stage is the same at levels 3
and 4. It calls three families (convection, network, diffusion), so it lives beside them, not inside one: the
composition stage (Model) and the solver (its levels 3 and 4) call it.

The zones are a work value: MIX finds them anew in every call, and nothing of one call reaches the next. They land
where YREC keeps them, given by the caller in `zones_out`: at level 1, MXZONE and MXZON0 are main's (State's
mixed_zones, mixed_zones_old); at levels 3 and 4, MXZONE is main's and MXZON0 CRRECT's own; MRZONE is MIX's own at
every level (RADIATIVE_ZONES, a work array). The caller then keeps JCORE and JENV as YREC does: at level 1 in the
State (core_shell, envelope_base_shell), at levels 3 and 4 as CRRECT's own (solver_core_shell,
solver_envelope_base_shell).

Classes
-------
Zones : The zones MIX finds (CONVEC's results): radiative, mixed with and without overshoot, the core's edge, and
    the surface convection zone's base.

Functions
---------
advance_composition : MIX's sequence through the families.
write_mixed_zones : MIX's line of the mixed zones in .short (format 110).

Constants
---------
RADIATIVE_ZONES : MIX's own MRZONE, the radiative zones' work array.
SEQUENCE : MIX's blocks, in order, with mix.f's lines and the family method each calls.

"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from pyrec.state import State

RADIATIVE_ZONES = np.zeros((14, 3), dtype=np.int64)  # MIX's MRZONE(13,2), index 0 unused: a work array

# MIX's blocks in order: (mix.f's lines, what it does, the family method that does it), for the generated tree
# (scripts/compiled_tree.py) and the map site's design pages.
SEQUENCE = (
    ('115-122', 'NSPEC and DDAGE', 'the caller (network.n_species; DDAGE = DELTS / CSECYR)'),
    ('124-168', 'the convection flags used for mixing (deep mixing, DPENV)', 'convection.mixing_flags'),
    ('170-171', 'the zones, with overshoot', 'convection.zones'),
    ('173-351', 'the rates; implicit burning (KEMCOM); at level 1, explicit burning (EQBURN)', 'network.burn'),
    ('353-359', 'semiconvection (LSEMIC, level > 1)', 'convection.semiconvection'),
    ('360-398', "each mixed zone to its mean (LSEMIC or level 1)", 'convection.mix_zones_mean'),
    ('399-403', 'the mixed zones written to .short', 'write_mixed_zones'),
    ('405-465', 'gravitational settling (LDIFY)', 'diffusion'),
    ('466-475', 'the abundances clipped to [0, 1], Y the rest', 'network.renormalize'),
    ('476-480', 'deep mixing: the zones again with the true flags', 'convection.zones'),
    ('481-505', 'deuterium burning (LEXCOM)', 'network.burn_deuterium'),
)


class Zones(NamedTuple):
    """The zones MIX finds (CONVEC's results), a work value.

    Attributes
    ----------
    radiative : np.ndarray, shape `(14, 3)`, dtype int64
        The radiative zones' first and last shells (YREC's MRZONE), rows 1..n_radiative.
    n_radiative : int
        NRZONE.
    mixed : np.ndarray, shape `(13, 3)`, dtype int64
        The mixed zones with overshoot (MXZONE), rows 1..n_mixed.
    n_mixed : int
        NZONE.
    mixed_before : np.ndarray, shape `(13, 3)`, dtype int64
        The convection zones without overshoot (MXZON0).
    n_mixed_before : int
        NZONE0.
    core_shell : int
        The convective core's edge (JCORE).
    envelope_base_shell : int
        The surface convection zone's base (JENV).

    As `zones_out` (the caller's), its arrays are where the zones are written and its two shells the caller's
    current JCORE and JENV (which CONVEC takes and sets); its counts are not read.

    """

    radiative: np.ndarray
    n_radiative: int
    mixed: np.ndarray
    n_mixed: int
    mixed_before: np.ndarray
    n_mixed_before: int
    core_shell: int
    envelope_base_shell: int


def level1_zones(state: State) -> Zones:
    """The zones' places at level 1 (main.f's call of MIX): MIX's own MRZONE, main's MXZONE and MXZON0 (State's
    mixed_zones, mixed_zones_old), main's JCORE and JENV."""
    return Zones(RADIATIVE_ZONES, 0, state.mixed_zones, 0, state.mixed_zones_old, 0, state.core_shell,
                 state.envelope_base_shell)


def write_mixed_zones(zones: Zones) -> None:
    """MIX's line of the mixed zones in .short (format 110, mix.f lines 399-403), when there is one."""
    if zones.n_mixed >= 1:
        from pyrec._translated.io import iounits_mod
        from pyrec._translated.convection.mix import mix_zone_line
        iounits_mod.write(iounits_mod.ishort, mix_zone_line(zones.mixed, zones.n_mixed))


def advance_composition(state: State, physics, timestep: float, level: int, zones_out: Zones | None = None,
                        flags_out: np.ndarray | None = None) -> Zones:
    """YREC's MIX (mix.f 115-505), in its order, through the families: the composition over the step, in place.

    Parameters
    ----------
    state : State
        composition changed in place (and settling_on, when settling switches itself off); reads the structure
        (log_density, luminosity, log_pressure, log_radius, log_mass, shell_mass, mass_between_centers,
        log_total_mass, log_temperature, convective, n_shells, log_teff, mixing_length) and old_composition (YREC's
        HCOMPP, the start-of-step composition the burning reads).
    physics : Physics
        The families: convection (flags, zones, semiconvection, the zones' means), network (burning, the
        abundances' clean-up, deuterium), diffusion (settling).
    timestep : float
        s (DELTS).
    level : int
        The iteration level (ITLVL): 1 from the composition stage, 3 or 4 from the solver.
    zones_out : Zones or None
        Where the zones land and the caller's current JCORE and JENV (see Zones); None: level 1's places
        (level1_zones).
    flags_out : np.ndarray or None
        The convection flags' array for mixing (MIX's LCC); None: the convection family's own.

    Returns
    -------
    Zones
        The zones after MIX (after the deep-mixing CONVEC when it ran): the caller keeps JCORE and JENV from them.

    """
    conv, net = physics.convection, physics.network
    out = level1_zones(state) if zones_out is None else zones_out
    flags = conv.mixing_flags(state, level, out=flags_out)                       # 124-168
    zones = conv.zones(state, flags, out=out._replace(n_radiative=0, n_mixed=0, n_mixed_before=0))  # 170-171
    net.burn(state, None, timestep, level, zones=zones)                          # 173-351
    zones = conv.semiconvection(state, zones, timestep, level)                   # 353-359
    conv.mix_zones_mean(state, zones, level)                                     # 360-398
    write_mixed_zones(zones)                                                     # 399-403
    physics.diffusion(state, None, timestep, flags=flags,                        # 405-465
                      envelope_base_shell=zones.envelope_base_shell)
    net.renormalize(state)                                                       # 466-475
    if conv.deep_mixing(level):                                                  # 476-480
        zones = conv.zones(state, state.convective, out=zones)
    net.burn_deuterium(state, None, timestep, zones=zones)                       # 481-505
    return zones
