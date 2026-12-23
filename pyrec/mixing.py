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
hold_zones_mixed : A coefficient inside the convective zones that keeps each uniform during the diffusion.
diffuse : The composition diffused over a step with the families' diffusion coefficients (none in YREC).
couplings : The masses and the interfaces' geometry of that diffusion.
write_mixed_zones : MIX's line of the mixed zones in .short (format 110).

Constants
---------
RADIATIVE_ZONES : MIX's own MRZONE, the radiative zones' work array.
SEQUENCE : MIX's blocks, in order, with mix.f's lines and the family method each calls.
ZONE_D : The diffusion coefficient (cm^2 s^-1) inside a convective zone during the diffusion.

"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from pyrec.state import State
from pyrec.support import accel

RADIATIVE_ZONES = np.zeros((14, 3), dtype=np.int64)  # MIX's MRZONE(13,2), index 0 unused: a work array
ZONE_D = 1.0e25   # far above any convective D (about 1e14 to 1e17): a zone mixes within any step, as MIX mixes it

# MIX's blocks in order: (mix.f's lines, what it does, the family method that does it), for the generated tree
# (scripts/compiled_tree.py) and the map site's design pages.
SEQUENCE = (
    ('115-122', 'NSPEC and DDAGE', 'the caller (network.n_species; DDAGE = DELTS / CSECYR)'),
    ('124-168', 'the convection flags used for mixing (deep mixing, DPENV)', 'convection.mixing_flags'),
    ('170-171', 'the zones, with overshoot', 'convection.zones'),
    ('(pyrec)', "diffusive mixing of the start-of-step composition with the convection family's coefficients for it "
     "(pyrec.mixing.diffuse; none in YREC's default)", 'convection.mixing_coefficients_before_burning'),
    ('173-351', 'the rates; implicit burning (KEMCOM); at level 1, explicit burning (EQBURN)', 'network.burn'),
    ('353-359', 'semiconvection (LSEMIC, level > 1)', 'convection.semiconvection'),
    ('360-398', "each mixed zone to its mean (LSEMIC or level 1)", 'convection.mix_zones_mean'),
    ('399-403', 'the mixed zones written to .short', 'write_mixed_zones'),
    ('(pyrec)', "diffusive mixing with the convection family's coefficients (pyrec.mixing.diffuse; none in YREC's "
     "default)", 'convection.mixing_coefficients'),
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
    early = np.zeros(state.log_mass.shape[0])                                    # pyrec: mixing before the burning
    conv.mixing_coefficients_before_burning(state, timestep, early)
    diffused = bool(early.any())                      # before the parts of the step, which fill `early` anew
    if diffused:
        _burn_after_mixing(state, conv, net, timestep, level, zones, early)
    else:
        net.burn(state, None, timestep, level, zones=zones)                      # 173-351
    zones = conv.semiconvection(state, zones, timestep, level)                   # 353-359
    conv.mix_zones_mean(state, zones, level)                                     # 360-398
    write_mixed_zones(zones)                                                     # 399-403
    coefficients = np.zeros(state.log_mass.shape[0])                             # pyrec: diffusive mixing
    conv.mixing_coefficients(state, timestep, coefficients)
    if coefficients.any():
        hold_zones_mixed(coefficients, zones)
        diffuse(state, coefficients, timestep, getattr(net, 'n_species', 15))
    diffused = diffused or bool(coefficients.any())
    if diffused:
        net.light_elements_past_core = True  # Network.light_elements
    physics.diffusion(state, None, timestep, flags=flags,                        # 405-465
                      envelope_base_shell=zones.envelope_base_shell)
    net.renormalize(state)                                                       # 466-475
    if conv.deep_mixing(level):                                                  # 476-480
        zones = conv.zones(state, state.convective, out=zones)
    if diffused:
        _burn_deuterium_mixed(state, net, timestep, zones)
    else:
        net.burn_deuterium(state, None, timestep, zones=zones)                   # 481-505
    return zones


def _burn_deuterium_mixed(state: State, net, timestep: float, zones: Zones) -> None:
    """The deuterium burned after a diffusive mixing. DBURN sets X, 3He, and D from state.old_composition and the
    deuterium burned, so with the start-of-step composition there it would undo the mixing in the shells it burns, and
    not in the others: It reads the composition as mixed instead (whose D nothing has burned yet)."""

    j = slice(1, state.n_shells + 1)
    kept = state.old_composition[:, j].copy()
    try:
        state.old_composition[:, j] = state.composition[:, j]
        net.burn_deuterium(state, None, timestep, zones=zones)
    finally:
        state.old_composition[:, j] = kept


def _burn_after_mixing(state: State, conv, net, timestep: float, level: int, zones: Zones,
                       coefficients: np.ndarray) -> None:
    """The start-of-step composition diffused, then burned: the burning reads state.old_composition, which holds the
    diffused one during the burning and its own again after it, since a later level starts from it. With the family's
    mixing_substeps above 1, that many parts of the step in turn, each mixed (its coefficients anew) and burned."""

    j = slice(1, state.n_shells + 1)
    kept = state.old_composition[:, j].copy()
    n = conv.mixing_substeps
    try:
        for _ in range(n):
            if n > 1:
                coefficients[:] = 0.0
                conv.mixing_coefficients_before_burning(state, timestep / n, coefficients)
            hold_zones_mixed(coefficients, zones)
            diffuse(state, coefficients, timestep / n, getattr(net, 'n_species', 15))
            state.old_composition[:, j] = state.composition[:, j]
            net.burn(state, None, timestep / n, level, zones=zones)
    finally:
        state.old_composition[:, j] = kept


def hold_zones_mixed(coefficients: np.ndarray, zones: Zones) -> None:
    """The interfaces inside each mixed zone given ZONE_D, in place, so that a zone stays uniform while the
    composition diffuses across its edges: Without it, the region beyond an edge exchanges with the zone's last shell
    alone during the step, and what it gains depends on that shell's mass and on the number of steps."""

    for first, last in zones.mixed[1:zones.n_mixed + 1, 1:3]:
        if last > first >= 1:
            coefficients[first:last] = np.maximum(coefficients[first:last], ZONE_D)


def couplings(state: State, timestep: float) -> tuple[np.ndarray, np.ndarray]:
    """The implicit diffusion's masses and geometry: dm (g), the mass each shell's point stands for, shape (n_shells,),
    and the interfaces' couplings per unit D, (4 pi r^2 rho)^2 timestep / (the mass between the points), shape
    (n_shells - 1,)."""

    j = np.arange(1, state.n_shells + 1)
    mass = 10.0 ** state.log_mass[j]
    area_rho = 4.0 * np.pi * (10.0 ** state.log_radius[j]) ** 2 * 10.0 ** state.log_density[j]
    edges = np.concatenate(([0.0], 0.5 * (mass[:-1] + mass[1:]), [mass[-1]]))
    return edges[1:] - edges[:-1], (0.5 * (area_rho[:-1] + area_rho[1:])) ** 2 * timestep / (mass[1:] - mass[:-1])


def diffuse(state: State, coefficients: np.ndarray, timestep: float, n_species: int = 15) -> None:
    """The composition diffused over a step, in place: dX/dt = d/dm (sigma dX/dm) for each species, sigma =
    (4 pi r^2 rho)^2 D, implicit in time (backward Euler), with no flux through the center or the surface point.

    Each shell j stands for the mass between the midpoints to its neighbors (from the center for the first, to the
    surface point for the last); the interface between shells j and j + 1 takes D = coefficients[j] (cm^2 s^-1) and
    sigma from the mean of the two shells' 4 pi r^2 rho. Each species' mass, sum over j of X_j dm_j, is kept, and so is
    the sum of the species at every shell. Only the interfaces with D > 0 mix.

    Parameters
    ----------
    state : State
        composition (rows 1..n_species) changed in place; reads log_mass, log_radius, log_density, n_shells.
    coefficients : np.ndarray
        D by interface, shape (len(state.log_mass),): coefficients[j] between shells j and j + 1 (index 0 and
        n_shells unused).
    timestep : float
        s.
    n_species : int
        The composition's rows mixed (1..n_species).

    """
    m = state.n_shells
    dm, coupling = couplings(state, timestep)
    a = coupling * coefficients[1:m]
    comp = np.ascontiguousarray(state.composition[1:n_species + 1, 1:m + 1].T)
    _solve(dm, a, comp, np.empty(m), np.empty(m), np.empty(m))
    state.composition[1:n_species + 1, 1:m + 1] = comp.T


@accel.njit(_nrt=False)
def _solve(dm: np.ndarray, a: np.ndarray, x: np.ndarray, e: np.ndarray, u: np.ndarray, d: np.ndarray) -> None:
    """(dm_j + a_{j-1} + a_j) X_j' - a_{j-1} X_{j-1}' - a_j X_{j+1}' = dm_j X_j for every column of x (shells by rows),
    in place: the Thomas algorithm on the rows divided by dm_j (so that a shell with no coupling keeps its values to
    the bit), with u_j = a_j / (dm_j w_j) the upper coefficient after elimination and e_j = 1 - u_j carried as its
    own quotient rather than as a difference (the couplings of a star reach 1e40 and more, where 1 - u would cancel);
    e, u, and d work arrays of the shells' length."""
    n = dm.shape[0]
    for k in range(x.shape[1]):
        for i in range(n):
            lo = a[i - 1] / dm[i] if i > 0 else 0.0
            hi = a[i] / dm[i] if i < n - 1 else 0.0
            g = 1.0 + lo * e[i - 1] if i > 0 else 1.0       # the diagonal after elimination, less hi
            w = g + hi
            e[i] = g / w
            u[i] = hi / w
            d[i] = (x[i, k] + lo * d[i - 1]) / w if i > 0 else x[i, k] / w
        x[n - 1, k] = d[n - 1]
        for i in range(n - 2, -1, -1):
            x[i, k] = d[i] + u[i] * x[i + 1, k]
