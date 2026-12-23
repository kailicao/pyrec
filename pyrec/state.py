"""The star at one moment: plain arrays over the shells and scalars.

Every value a run carries from one step to the next, and that changes later results, lives here (docs/design.md,
`Model` and State); a family's cache (rebuildable) and work arrays (scratch inside one computation) do not. Each
field has a descriptive name and records, in its metadata, YREC's name (lower case, as the translated code writes
it), where YREC keeps it (main.f's locals or a module), its units, and its role; `name_table()` exports the mapping
for the glossary.

Arrays keep the translated routines' conventions, so that the default families can wrap those routines unchanged and
stay byte-identical: one more element in each dimension, index 0 unused, and Fortran's index order
(`composition[k, j]` for `HCOMP(K, J)`).

Classes
-------
State : The star at one moment; copy, NPZ round trip, exact comparison.

Functions
---------
name_table : The fields' mapping to YREC's names, as rows for the glossary.
name_table_markdown : The same as a Markdown table.

Constants
---------
JSON : YREC's maximum number of shells (DIMENSIONS_MOD).
SHELLS : The placeholder for JSON + 1 in a field's shape.
ROLES : The roles a field can have, with what each means.
NPZ_FORMAT : The version of the NPZ layout written by `State.to_npz`.

"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pyrec._translated.io import dimensions_mod

JSON = dimensions_mod.json   # The maximum number of shells (DIMENSIONS_MOD's json: 5000, or PYREC_SHELLS).
SHELLS = 'S'         # In a shape: JSON + 1 (index 0 unused).
NPZ_FORMAT = 1       # The NPZ layout's version.

# The roles of the fields. 'work' and 'run' fields are kept in State for now, so that the default families' wrappers
# of the translated routines stay byte-identical; whether they belong here is open.
ROLES = {
    'star': 'the star now: structure, composition, rotation, and its scalars',
    'old': "YREC's start-of-step copies, on the new shells after rezoning",
    'carried': 'other values a step leaves for the next (rates of change, light elements, overturn)',
    'work': "solver work arrays YREC keeps in main.f's locals (maybe not state)",
    'run': 'run control: kind card, counters, output switches (maybe Model or Config)',
}


def _array(yrec: str, shape: tuple, units: str, meaning: str, *, dtype: type = np.float64, module: str = 'main',
           role: str = 'star', unsure: str = '', initial: tuple | None = None, attr: str = '') -> dataclasses.Field:
    """A field holding an array, allocated by `State.__post_init__`.

    Parameters
    ----------
    yrec : str
        YREC's name, in lower case.
    shape : tuple of int or str
        The shape as the translated code allocates it; SHELLS stands for JSON + 1.
    units, meaning : str
        The units ('' for none) and what the array holds.
    dtype : type, optional
        np.float64, np.int64 or np.bool_.
    module : str, optional
        Where YREC keeps it: 'main' (main.f's locals) or a module's name.
    role : str, optional
        A key of ROLES.
    unsure : str, optional
        Why the field's place or meaning is unsure ('' when sure).
    initial : tuple, optional
        The values a new State starts with (YREC's DATA), instead of zeros.
    attr : str, optional
        The array's name in the translated module when it is not YREC's name (eqsaha's `sv`, engeb's `_ssv`).

    Returns
    -------
    dataclasses.Field

    """
    return field(default=None, metadata=dict(yrec=yrec, shape=shape, dtype=dtype, units=units, meaning=meaning,
                                             module=module, role=role, unsure=unsure, initial=initial,
                                             attr=attr or yrec))


def _scalar(yrec: str, default, units: str, meaning: str, *, module: str = 'main', role: str = 'star',
            unsure: str = '', attr: str = '') -> dataclasses.Field:
    """A field holding a scalar (float, int, bool or str); arguments as `_array`."""

    return field(default=default, metadata=dict(yrec=yrec, shape=(), dtype=type(default), units=units,
                                                meaning=meaning, module=module, role=role, unsure=unsure,
                                                attr=attr or yrec))


@dataclass(eq=False)
class State:
    """The star at one moment (YREC's names in each field's metadata).

    Arrays over the shells have shape (jmax + 1,), index 0 unused; the
    composition has shape (16, jmax + 1), species 1..15 (X, Y, Z, then the
    tracked isotopes). Fields left as None are allocated as zeros.

    Attributes
    ----------
    jmax : int
        The maximum number of shells (YREC's JSON, default 5000); the number
        in use is `n_shells`.
    (others) : see each field's metadata, or `name_table()`.

    Methods
    -------
    copy : A deep copy.
    equals : Whether two states are byte-for-byte equal.
    differences : The names of the fields that differ.
    to_npz, from_npz : Save and load, exactly.
    fields : The fields' names and metadata.

    """

    jmax: int = JSON

    # --- The star: structure (main.f's locals) ----------------------------------------------------------------
    log_mass: np.ndarray = _array('hs', (SHELLS,), 'log10 g', 'mass inside each shell')
    luminosity: np.ndarray = _array('hl', (SHELLS,), 'L_sun', 'luminosity at each shell',
                                    unsure='units from oldmod_mod.hlo/hlsuro (L/L_sun); to check')
    log_radius: np.ndarray = _array('hr', (SHELLS,), 'log10 cm', 'radius of each shell')
    log_pressure: np.ndarray = _array('hp', (SHELLS,), 'log10 dyn cm^-2', 'pressure')
    log_temperature: np.ndarray = _array('ht', (SHELLS,), 'log10 K', 'temperature')
    log_density: np.ndarray = _array('hd', (SHELLS,), 'log10 g cm^-3', 'density')
    convective: np.ndarray = _array('lc', (SHELLS,), '', 'whether each shell is convective', dtype=np.bool_)
    composition: np.ndarray = _array('hcomp', (16, SHELLS), 'mass fraction',
                                     'X, Y, Z, then the tracked isotopes (HCOMP(K, J))')
    shell_mass: np.ndarray = _array('hs1', (SHELLS,), 'g', 'mass of each shell (unlogged)')
    mass_between_centers: np.ndarray = _array('hs2', (SHELLS,), 'g', 'mass between shell centers')

    # --- The star: rotation -------------------------------------------------------------------------------------
    omega: np.ndarray = _array('omega', (SHELLS,), 'rad s^-1', 'angular velocity')
    moment_of_inertia: np.ndarray = _array('hi', (SHELLS,), 'g cm^2', 'moment of inertia of each shell')
    specific_angular_momentum: np.ndarray = _array('hjm', (SHELLS,), 'cm^2 s^-1', 'j of each shell')
    rotational_energy: np.ndarray = _array('hkerot', (SHELLS,), 'erg', 'rotational kinetic energy of each shell',
                                           unsure='units not checked')
    rotational_energy_old: np.ndarray = _array('hkeroto', (SHELLS,), 'erg', 'the same at the start of the step',
                                               role='old', unsure='units not checked')
    distortion_fp: np.ndarray = _array('fp', (SHELLS,), '', 'distortion term f_P (FPFT)')
    distortion_ft: np.ndarray = _array('ft', (SHELLS,), '', 'distortion term f_T (FPFT)')
    equivalent_radius: np.ndarray = _array('r0', (SHELLS,), 'cm', 'radius r_0 of each equipotential')
    radau_eta2: np.ndarray = _array('eta2', (SHELLS,), '', "eta_2 from Radau's equation")
    dinertia_domega: np.ndarray = _array('qiw', (SHELLS,), '', 'dI / dOmega of each shell (GETROT, MOMI)',
                                         unsure='units not checked')
    mean_gravity: np.ndarray = _array('hg', (SHELLS,), 'cm s^-2', 'mean gravity <g> on the equipotential')
    angular_momentum_start_iteration: np.ndarray = _array('hjm0', (SHELLS,), 'cm^2 s^-1',
                                               'start-of-step j for the structure-rotation iteration',
                                               role='old', unsure='a copy of start? (formerly COMMON/ORIGSTART/)')
    composition_start_iteration: np.ndarray = _array('hcompp0', (16, SHELLS), 'mass fraction',
                                                     'start-of-step composition for that iteration', role='old',
                                                     unsure='a copy of start? (formerly COMMON/ORIGSTART/)')

    # --- The star: small arrays ---------------------------------------------------------------------------------
    luminosity_by_source: np.ndarray = _array('tlumx', (9,), 'L_sun', 'luminosities by source (pp I-III, CNO, ...)',
                                              unsure='units not checked')
    envelope_triangle_log_l: np.ndarray = _array('tril', (4,), 'log10 L_sun', 'envelope triangle: log L')
    envelope_triangle_log_teff: np.ndarray = _array('trit', (4,), 'log10 K', 'envelope triangle: log Teff')
    envelope_triangle_log_p: np.ndarray = _array('ps', (4,), 'log10 dyn cm^-2', 'envelope triangle: P at the fit')
    envelope_triangle_log_t: np.ndarray = _array('ts', (4,), 'log10 K', 'envelope triangle: T at the fit')
    envelope_triangle_log_r: np.ndarray = _array('rs', (4,), 'log10 cm', 'envelope triangle: r at the fit')
    envelope_fit_coefficients: np.ndarray = _array('cfenv', (10,), '', "the envelope's fit coefficients")
    envelope_mixture: np.ndarray = _array('v', (13,), 'mol g^-1',
                                          'the surface mixture: mass fraction over atomic weight, 12 elements (STARIN)',
                                          role='run')
    mixed_zones: np.ndarray = _array('mxzone', (13, 3), 'shell index', 'mixed zones (bottom, top)', dtype=np.int64)
    mixed_zones_old: np.ndarray = _array('mxzon0', (13, 3), 'shell index', 'mixed zones before', dtype=np.int64,
                                         role='old')
    radiative_zones: np.ndarray = _array('mrzone', (14, 3), 'shell index', 'radiative zones', dtype=np.int64)

    # --- Solver work arrays kept in main.f's locals -------------------------------------------------------------
    henyey_c: np.ndarray = _array('hhc', (SHELLS,), '', "CRRECT's work array", role='work')
    henyey_a: np.ndarray = _array('hha', (5, 3, SHELLS), '', "CRRECT's work array", role='work')
    henyey_b: np.ndarray = _array('hhb', (5, SHELLS), '', "CRRECT's work array", role='work')
    first_guess_log_p_rate: np.ndarray = _array('hpp', (SHELLS,), '', "CRRECT's work array (log P)", role='work',
                                                unsure='read by step_store_rates: carried?')
    first_guess_log_t_rate: np.ndarray = _array('htt', (SHELLS,), '', "CRRECT's work array (log T)", role='work',
                                                unsure='read by step_store_rates: carried?')
    max_correction: np.ndarray = _array('hmax', (5,), '', "CRRECT's largest corrections", role='work')
    max_correction_shell: np.ndarray = _array('nhmax', (5,), 'shell index', 'where they are', dtype=np.int64,
                                              role='work')
    stored_envelope_point: np.ndarray = _array(
        'estore', (5,), 'log10 (dyn cm^-2, K, cm, m/M)',
        'log P, T, r, and m/M at one point of an envelope, from which the rezoner makes a new outer shell', role='work')
    surface_equations: np.ndarray = _array('hsrf', (7,), '', "the surface equations' coefficients (log r, then L)",
                                              role='work')

    # --- The star: scalars --------------------------------------------------------------------------------------
    log_luminosity: float = _scalar('bl', 0.0, 'log10 L_sun', 'surface luminosity')
    log_teff: float = _scalar('teffl', 0.0, 'log10 K', 'effective temperature')
    mass: float = _scalar('smass', 0.0, 'M_sun', 'total mass')
    log_total_mass: float = _scalar('hstot', 0.0, 'log10 g', 'total mass')
    age: float = _scalar('dage', 0.0, 'Gyr', 'age')
    step_years: float = _scalar('ddage', 0.0, 'yr', 'the step')
    timestep: float = _scalar('delts', 0.0, 's', 'the time step')
    timestep_htimer: float = _scalar('deltsh', 0.0, 's', "HTIMER's time step")
    timestep_previous: float = _scalar('delts0', 0.0, 's', 'the previous time step')
    envelope_triangle_orientation: float = _scalar('ftri', 0.0, '',
                                                   "the envelope triangle's orientation: +1 or -1, changed by a flip")
    max_omega_change: float = _scalar('dwmax', 0.0, '', 'largest change of Omega (HTIMER)', unsure='units')
    log_g: float = _scalar('gl', 0.0, 'log10 cm s^-2', 'surface gravity (WRTOUT: CGL + STOTAL - 2 RL)')
    total_angular_momentum: float = _scalar('sjtot', 0.0, 'g cm^2 s^-1', 'total angular momentum')
    total_rotational_energy: float = _scalar('skerot', 0.0, 'erg', 'total rotational kinetic energy')
    envelope_fit_mass_old: float = _scalar('senvold', 0.0, 'log10(m/M)', 'the previous fitting point',
                                           role='carried')
    convective_velocity: float = _scalar('vel', 0.0, 'cm s^-1',
                                         "convective velocity at STARIN's last TPGRAD call (the surface shell)")
    mixing_length: float = _scalar('cmixl', 0.0, 'pressure scale heights', 'mixing length alpha')
    mass_for_output: float = _scalar('xmsol', 0.0, 'M_sun', 'the mass kept for the output', role='run')
    n_shells: int = _scalar('m', 0, '', 'number of shells in use')
    model_number: int = _scalar('model', 0, '', 'the model number')
    core_shell: int = _scalar('jcore', 0, 'shell index', 'H-burning shell / core edge', unsure='meaning per FINDSH')
    envelope_base_shell: int = _scalar('jenv', 0, 'shell index', 'base of the surface convection zone')
    envelope_base_shell_start: int = _scalar('jenv0', 0, 'shell index', 'the same at the step start', role='old')
    shell_begin: int = _scalar('jxbeg', 0, 'shell index', 'H-burning shell: inner edge')
    shell_end: int = _scalar('jxend', 0, 'shell index', 'H-burning shell: outer edge')
    shell_middle: int = _scalar('jxmid', 0, 'shell index', 'H-burning shell: middle')
    n_radiative_zones: int = _scalar('nrzone', 0, '', "CONVEC's radiative zones")
    n_mixed_zones: int = _scalar('nzone', 0, '', "CONVEC's mixed zones")
    n_mixed_zones_old: int = _scalar('nzone0', 0, '', 'the same before', role='old')
    iterations_done: int = _scalar('itdone', 0, '', "CRRECT's iterations done", role='work')
    unused_ikut: int = _scalar('ikut', 0, '', "STARIN's IKUT: set to 0 and read nowhere", role='work')
    stored_envelope_corner: int = _scalar('istore', 0, 'corner index',
                                          'the corner whose envelope gave stored_envelope_point (0: none)', role='work')
    in_atmosphere: bool = _scalar('latmo', False, '', "CRRECT's flag (whether an EOS call is in the atmosphere)",
                                  role='work')
    want_derivatives: bool = _scalar('lderiv', False, '', "CRRECT's flag (whether derivatives are wanted)", role='work')
    mixed: bool = _scalar('lmix', False, '', "CRRECT's flag", role='work')
    conductive_opacity: bool = _scalar('locond', False, '', "CRRECT's flag", role='work')
    new_envelope: bool = _scalar('lnew', False, '', 'a new envelope triangle is needed')
    burning_shell: bool = _scalar('lshell', False, '', 'a H-burning shell exists')
    new_fitting_point: bool = _scalar('lnewfit', False, '', 'the fitting point moved (accretion)')
    rotation_summary: bool = _scalar('lprt0', False, '', 'rotation summary printed', role='run')
    diverged: bool = _scalar('large', False, '', 'the iteration diverged')
    reset: bool = _scalar('lreset', False, '', "HPOINT's reset flag")

    # --- Run control kept in State for now --------------------------------------------------------------------
    kind_card: int = _scalar('nk', 0, '', 'the kind card', role='run')
    pass_number: int = _scalar('modeln', 0, '', 'the pass of its model loop', role='run')
    next_output_age: int = _scalar('nao', 1, '', 'the next of the ages AGEOUT', role='run')
    computed: bool = _scalar('lpunch', False, '', 'a model was calculated', role='run')
    pulse_output: bool = _scalar('lsavpu', False, '', 'LPULSE as read', role='run')
    star_calibration: bool = _scalar('lstar', False, '', "the star calibration's flag", role='run')
    star_matched: bool = _scalar('lpassr', False, '', 'the star is matched', role='run')
    star_calibration_log_radius: float = _scalar('alri', 0.0, 'log10 R_sun',
                                                "the star calibration: the previous model's log R", role='run')
    pulse_last_l: float = _scalar('pol1', 0.0, '', "PDIST's last point", role='run')
    pulse_last_t: float = _scalar('pot1', 0.0, '', "PDIST's last point", role='run')
    pulse_last_age: float = _scalar('poa1', 0.0, '', "PDIST's last point", role='run')
    pulse_length: float = _scalar('polen', 0.0, '', "PDIST's last point", role='run')
    mixture_name: str = _scalar('compmix', '', '', "the mixture's name", role='run')

    # --- YREC's start-of-step copies on the new shells (OLDMOD_MOD and the rest) ----------------------------------
    old_log_pressure: np.ndarray = _array('hpo', (SHELLS,), 'log10 dyn cm^-2', 'old log P', module='oldmod_mod',
                                          role='old')
    old_log_temperature: np.ndarray = _array('hto', (SHELLS,), 'log10 K', 'old log T', module='oldmod_mod', role='old')
    old_log_radius: np.ndarray = _array('hro', (SHELLS,), 'log10 cm', 'old log r', module='oldmod_mod', role='old')
    old_luminosity: np.ndarray = _array('hlo', (SHELLS,), 'L_sun', 'old L', module='oldmod_mod', role='old')
    old_log_density: np.ndarray = _array('hdo', (SHELLS,), 'log10 g cm^-3', 'old log rho (also HPOINT scratch)',
                                         module='oldmod_mod', role='old')
    old_composition: np.ndarray = _array('hcompp', (16, SHELLS), 'mass fraction', 'old composition',
                                         module='oldmod_mod', role='old')
    old_log_mass: np.ndarray = _array('hss', (SHELLS,), 'log10 g', 'old mass coordinates', module='oldmod_mod',
                                      role='old', unsure='units not stated in the glossary')
    old_convective: np.ndarray = _array('lco', (SHELLS,), '', 'old convective flags', dtype=np.bool_,
                                        module='oldmod_mod', role='old')
    old_convective_rotation: np.ndarray = _array('lczo', (SHELLS,), '', 'old convective flags for GETROT',
                                                 dtype=np.bool_, module='oldmod_mod', role='old',
                                                 unsure='what it flags, as against lco')
    old_log_teff: float = _scalar('tefflo', 0.0, 'log10 K', 'old log Teff', module='oldmod_mod', role='old')
    old_surface_luminosity: float = _scalar('hlsuro', 0.0, 'L_sun', 'old surface L', module='oldmod_mod', role='old')
    old_omega: np.ndarray = _array('wold', (SHELLS,), 'rad s^-1', 'old Omega', module='oldrot_mod', role='old')
    old_specific_angular_momentum: np.ndarray = _array('hjx', (SHELLS,), 'cm^2 s^-1', 'old j', module='oldrot_mod',
                                                       role='old')
    old_moment_of_inertia: np.ndarray = _array('hio', (SHELLS,), 'g cm^2', 'old I (read nowhere)',
                                               module='oldrot_mod', role='old')
    old_mean_gravity: np.ndarray = _array('hgo', (SHELLS,), 'cm s^-2', 'old <g>', module='oldrot_mod', role='old')
    old_equivalent_radius: np.ndarray = _array('r0x', (SHELLS,), 'cm', 'old r_0', module='oldrot_mod', role='old')
    old_radau_eta2: np.ndarray = _array('eta2x', (SHELLS,), '', 'old eta_2', module='oldrot_mod', role='old')
    old_li6_rate: np.ndarray = _array('rli60', (SHELLS,), 's^-1', 'old 6Li proton-capture rate', module='oldrat_mod',
                                      role='old')
    old_li7_rate: np.ndarray = _array('rli70', (SHELLS,), 's^-1', 'old 7Li rate', module='oldrat_mod', role='old')
    old_be9_rate: np.ndarray = _array('rbe90', (SHELLS,), 's^-1', 'old 9Be rate', module='oldrat_mod', role='old')
    old_deuterium_rate: np.ndarray = _array('drate0', (SHELLS,), 's^-1', 'old deuterium burning rate',
                                            module='deuter_mod', role='old', unsure='units not checked')
    # OLDPHY_MOD and OLDROT2_MOD (old physics for rotational mixing) are left out for now.

    # --- Carried rates and values -------------------------------------------------------------------------------
    log_t_rate: np.ndarray = _array('htt0', (SHELLS,), 's^-1', 'd log T / dt over the last step',
                                    module='entrop_mod', role='carried')
    log_p_rate: np.ndarray = _array('hpp0', (SHELLS,), 's^-1', 'd log P / dt', module='entrop_mod', role='carried')
    luminosity_rate: np.ndarray = _array('hll0', (SHELLS,), 's^-1', 'relative dL / dt', module='entrop_mod',
                                         role='carried')
    log_r_rate: np.ndarray = _array('hrr0', (SHELLS,), 's^-1', 'd log r / dt', module='entrop_mod', role='carried')
    cz_base_radius_start: float = _scalar('rbase0', 0.0, 'cm', 'convection-zone base at the step start',
                                          module='prevcz_mod', role='carried')
    li6_burning_old: float = _scalar('bli6old', 0.0, 'ln s^-1', 'CZ-averaged 6Li rate, previous step',
                                     module='prevcz_mod', role='carried')
    li7_burning_old: float = _scalar('bli7old', 0.0, 'ln s^-1', 'the same for 7Li', module='prevcz_mod',
                                     role='carried')
    be9_burning_old: float = _scalar('bbe9old', 0.0, 'ln s^-1', 'the same for 9Be', module='prevcz_mod',
                                     role='carried')
    light_burning_stored: bool = _scalar('lbliold', False, '', 'the three hold end-of-step rates',
                                         module='prevcz_mod', role='carried')
    envelope_base_shell_end: int = _scalar('jenvos', 0, 'shell index', "the envelope's base at the step end",
                                           module='prevcz_mod', role='carried')
    overturn_time: float = _scalar('taucz', 0.0, 's', 'convective overturn time', module='ovrtrn_mod', role='carried')
    overturn_time_start: float = _scalar('taucz0', 0.0, 's', 'the same at the step start', module='ovrtrn_mod',
                                         role='carried')
    log_p_photosphere: float = _scalar('pphot', 0.0, 'log10 dyn cm^-2', 'photospheric P', module='ovrtrn_mod',
                                       role='carried')
    log_p_photosphere_start: float = _scalar('pphot0', 0.0, 'log10 dyn cm^-2', 'the same at the step start',
                                             module='ovrtrn_mod', role='carried')
    wind_step_fraction: float = _scalar('fracstep', 0.0, '', 'fraction of the step for the wind', module='ovrtrn_mod',
                                        role='carried')
    overshoot_start: float = _scalar('pscal0', 0.0, 'cm', 'overshoot distance at the step start', module='liov_mod',
                                     role='carried')
    overshoot_end: float = _scalar('pscal1', 0.0, 'cm', 'overshoot distance at the step end', module='liov_mod',
                                   role='carried')
    envelope_fit_mass: float = _scalar('senv', 0.0, 'log10(m/M)', 'the envelope fitting point', module='comp_mod',
                                       role='carried')
    log_total_mass_comp: float = _scalar('stotal', 0.0, 'log10 g', 'log M (COMP_MOD copy of hstot)',
                                         module='comp_mod', role='carried', unsure='duplicate of log_total_mass?')
    surface_x_table: float = _scalar('xnew', 0.0, 'mass fraction', 'surface X of the current surface opacity table',
                                     module='comp_mod', role='carried', unsure='a cache of the opacity family?')
    surface_z_table: float = _scalar('znew', 0.0, 'mass fraction', 'surface Z of the same', module='comp_mod',
                                     role='carried', unsure='a cache of the opacity family?')
    age_total: float = _scalar('sage', 0.0, 'Gyr', 'total age for disk locking', module='disk_mod', role='carried',
                               unsure='duplicate of age?')
    # eqsaha's SAVE'd Newton starting guess, carried from one EOS call to the next; it changes later results (the
    # order check: docs/speed.md, "coefft's points are not independent"), so it is State, passed into the EOS
    # kernels.
    saha_guess: np.ndarray = _array('e, sahex1, sahex2', (3,), '',
                                    "Saha's starting guess: electrons per atom, He+ and He++ fractions (eqsaha.f's "
                                    "SAVE'd E, SAHEX1, SAHEX2; the translated eqsaha.sv, the kernels' ssv)",
                                    module='eqsaha', role='carried', initial=(0.1, 0.0, 0.0), attr='sv')

    # Found by the copy test (pyrec.driver): HTIMER switches the structure criterion off near the ZAMS for the rest of
    # the run (htimer.f lines 96-104, a setting written by the run), so the switch carries results from step to step.
    structure_timestep_on: bool = _scalar('lptime', True, '', "whether HTIMER's structure criterion (PTIME) is on "
                                          '(the setting LPTIME, switched off for good near the ZAMS)',
                                          module='nmlpar_mod', role='carried')

    # MIX switches settling off for the rest of the run once the central X is below XMIN (mix.f lines 413-416, a
    # setting written by the run), so the switch carries results.
    settling_on: bool = _scalar('ldify', False, '', 'whether gravitational settling is on (the setting LDIFY, '
                                'switched off for good below XMIN)', module='nmlpar_mod', role='carried')
    # Found by the copy test on the solar model: the stops ask for the pulsation and sound-speed output on the run's
    # last model by setting LPULSE and SOUND's LSOUND (main.f lines 622-624 and the end-of-run stops), and nothing in
    # the run sets them back, so a copy made before the original's last model must not take them from it.
    pulse_output_now: bool = _scalar('lpulse', False, '', 'whether the pulsation output is written for this model '
                                     '(the setting LPULSE, set by PDIST, the stops, and the chosen ages)',
                                     module='nmlpar_mod', role='carried')
    sound_output_now: bool = _scalar('lsound', False, '', "whether the sound-speed output is written (SOUND's LSOUND, "
                                     'set by the stops)', module='sound_mod', role='carried')
    # Found by the copy test on the rotating solar model with settling (Test_solarGS98_difrotmixper18p4d1p0): COEFFT
    # leaves each shell's gradients and energy generation in SCRTCH_MOD, and the next step reads them before COEFFT
    # sets them again (ROTMIX, MICRODIFF, and LIBURN the gradients, HPOINT the energy terms), so a copy must carry
    # them; the three together, and no smaller set of SCRTCH_MOD's arrays, make the copy's run the original's.
    shell_gradients: np.ndarray = _array('sdel', (4, SHELLS), '', "the shells' gradients at the last COEFFT: 1 "
                                         'nabla_rad, 2 nabla, 3 nabla_ad', module='scrtch_mod', role='carried')
    shell_nuclear_energy: np.ndarray = _array('sesum', (SHELLS,), 'erg g^-1 s^-1', "the shells' nuclear energy "
                                              'generation at the last COEFFT', module='scrtch_mod', role='carried')
    shell_energy_terms: np.ndarray = _array('seg', (8, SHELLS), '', "the shells' energy terms at the last COEFFT: 1-5 "
                                            'fractions of the nuclear energy, 6 neutrinos, 7 gravitational',
                                            module='scrtch_mod', role='carried')

    # CRRECT's own JENV (SAVE): set by MIX at levels 3 and 4 and passed to COEFFT at every level, so at levels 1 and 2
    # the previous step's (crrect.f's suspected bug 1 on the map site; COEFFT reads it only with accretion); JCORE
    # beside it, written and not read.
    solver_envelope_base_shell: int = _scalar('jenv (crrect)', 0, 'shell index',
                                              "the surface convection zone's base as CRRECT keeps it (its SAVE'd "
                                              "JENV, from MIX at levels 3 and 4)", module='crrect', role='carried',
                                              attr='jenv')
    solver_core_shell: int = _scalar('jcore (crrect)', 0, 'shell index',
                                     "the core's edge as CRRECT keeps it (its SAVE'd JCORE, from MIX at levels 3 "
                                     'and 4; read nowhere)', module='crrect', role='work', attr='jcore')

    # Found by the copy test: the opacity tables interpolated to the surface composition are rebuilt only when the
    # composition moves by more than a tolerance (getalex06.f: 1D-8 in X or Z; getopal95.f: 1D-4 in X), so the table
    # a run built earlier serves later points, and its bits reach later results: carried values, not a cache.
    molecular_opacity_table: np.ndarray = _array('capalex06', (86, 20), 'log10 cm^2 g^-1',
                                                 "Ferguson et al. 2005 (ALEX06) molecular log kappa at "
                                                 "(molecular_table_x, molecular_table_z) (ALEX06TAB)",
                                                 module='alot06_mod', role='carried')
    molecular_table_x: float = _scalar('xe', 0.0, 'mass fraction', "the X of molecular_opacity_table",
                                       module='alot06_mod', role='carried')
    molecular_table_z: float = _scalar('ze', 0.0, 'mass fraction', "the Z of molecular_opacity_table",
                                       module='alot06_mod', role='carried')
    surface_opal_table: np.ndarray = _array('cappae', (71, 20), 'log10 cm^2 g^-1',
                                            "OPAL 1995 log kappa at X = surface_opal_table_x, Z = ZTAB (OP95XTAB)",
                                            module='llot95e_mod', role='carried')
    surface_opal_table_x: float = _scalar('xop95', 0.0, 'mass fraction', "the X of surface_opal_table",
                                          module='llot95e_mod', role='carried')

    # --- The network's carried values, physic's derived profiles ------------------------------------------------
    network_saved: np.ndarray = _array('ssv', (18,), '', "engeb's SAVE'd scalars (F1-F4, RHO, T9, T9M1, T9M12, "
                                       'T9M13, T9M23, T9P13, TM1, XXL8, Z58, Z28, BE7PROTON, BE7ELECTRON, CONVERT)',
                                       module='engeb', role='carried', attr='_ssv',
                                       unsure='read only below TCUT(1) (stale there: the suspected bug on engeb.f\'s '
                                              'page); changes the neutrino-flux output when TCUT(1) > 6')
    mean_molecular_weight: np.ndarray = _array('hamu', (SHELLS,), '', 'mean molecular weight, fully ionized (PHYSIC)',
                                               module='temp_mod')
    thermal_diffusivity: np.ndarray = _array('thdif', (SHELLS,), 'cm^2 s^-1', 'radiative thermal diffusivity (VISCOS)',
                                             module='temp_mod', unsure='units not checked')
    viscosity: np.ndarray = _array('visc', (SHELLS,), 'cm^2 s^-1', 'kinematic viscosity (VISCOS)', module='temp_mod',
                                   unsure='units not checked')
    shear_limit: np.ndarray = _array('qwrmax', (SHELLS,), 'rad s^-1',
                                     'largest dOmega/dln r stable against shear (PHYSIC)', module='dwmax_mod',
                                     unsure='units not checked')

    # ------------------------------------------------------------------------------------------------------------

    def __post_init__(self) -> None:
        # Step 1: allocate every array left as None, as zeros of its shape and dtype.
        for f in dataclasses.fields(self):
            meta = f.metadata
            if meta and meta['shape'] and getattr(self, f.name) is None:
                shape = tuple(self.jmax + 1 if s == SHELLS else s for s in meta['shape'])
                setattr(self, f.name, np.zeros(shape, dtype=meta['dtype']))
                if meta.get('initial') is not None:         # YREC's DATA
                    getattr(self, f.name)[...] = meta['initial']

    @classmethod
    def fields(cls) -> list[tuple[str, dict]]:
        """The fields with metadata (all but `jmax`), as (name, metadata) pairs in order."""

        return [(f.name, dict(f.metadata)) for f in dataclasses.fields(cls) if f.metadata]

    def assign(self, other: State, names: tuple[str, ...] | None = None) -> None:
        """Other's values into this State, in place: arrays copied into this State's own arrays (so that
        whatever shares them, the translated modules and their kernels' tuples, sees the new values), scalars set.
        With names, only those fields."""

        arrays, scalars = self._names()
        if names is not None:
            arrays = [n for n in arrays if n in names]
            scalars = [n for n in scalars if n in names]
        for name in arrays:
            np.copyto(getattr(self, name), getattr(other, name))
        for name in scalars:
            setattr(self, name, getattr(other, name))

    def copy(self) -> State:
        """A deep copy: every array copied, scalars as they are."""

        return dataclasses.replace(self, **{name: getattr(self, name).copy() for name in self._names()[0]})

    @classmethod
    def _names(cls) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The names of the array fields and of the scalar fields, in order (worked out once: copy and assign run
        at every step)."""

        if '_NAMES' not in cls.__dict__:
            fields = cls.fields()
            cls._NAMES = (tuple(n for n, meta in fields if meta['shape']),
                          tuple(n for n, meta in fields if not meta['shape']))
        return cls._NAMES

    def differences(self, other: State) -> list[str]:
        """The fields whose values differ byte for byte (dtype, shape, and bytes; type for scalars).

        Parameters
        ----------
        other : State

        Returns
        -------
        list of str
            The names of the differing fields; empty when the states are equal.

        """
        out = [] if self.jmax == other.jmax else ['jmax']
        for name, _ in self.fields():
            a, b = getattr(self, name), getattr(other, name)
            if not _same_bytes(a, b):
                out.append(name)
        return out

    def equals(self, other: State) -> bool:
        """Whether two states are byte-for-byte equal (NaNs equal if their bits are; 0.0 differs from -0.0)."""

        return not self.differences(other)

    def to_npz(self, path: str | Path) -> None:
        """Save every field, exactly, in one uncompressed NPZ file.

        Parameters
        ----------
        path : str or Path
            The file; NumPy adds '.npz' if missing.

        """
        data = {'__format__': np.int64(NPZ_FORMAT), 'jmax': np.int64(self.jmax)}
        for name, _ in self.fields():
            data[name] = np.asarray(getattr(self, name))
        np.savez(path, **data)

    @classmethod
    def from_npz(cls, path: str | Path) -> State:
        """Load a state saved by `to_npz`; scalars come back as Python bool, int, float or str.

        Parameters
        ----------
        path : str or Path

        Returns
        -------
        State

        """
        with np.load(path, allow_pickle=False) as npz:
            if int(npz['__format__']) != NPZ_FORMAT:
                raise ValueError(f"{path}: NPZ format {int(npz['__format__'])}, expected {NPZ_FORMAT}")
            values = {'jmax': int(npz['jmax'])}
            for name, meta in cls.fields():
                arr = npz[name]
                values[name] = arr.copy() if meta['shape'] else meta['dtype'](arr[()])
        return cls(**values)


def _same_bytes(a, b) -> bool:
    """Whether two field values are equal byte for byte."""

    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype
                and a.shape == b.shape and a.tobytes() == b.tobytes())
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return np.float64(a).tobytes() == np.float64(b).tobytes()
    return a == b


def name_table() -> list[dict]:
    """The fields' mapping to YREC's names, for the glossary.

    Returns
    -------
    list of dict
        One per field, in order: 'name', 'yrec', 'module', 'shape', 'units', 'role', 'meaning', 'unsure'.

    """
    rows = []
    for name, meta in State.fields():
        shape = ', '.join('JSON' if s == SHELLS else str(s - 1) for s in meta['shape'])
        rows.append(dict(name=name, yrec=meta['yrec'], module=meta['module'], shape=f"({shape})" if shape else '',
                         units=meta['units'], role=meta['role'], meaning=meta['meaning'], unsure=meta['unsure']))
    return rows


def name_table_markdown() -> str:
    """The mapping as a Markdown table (Fortran shapes: JSON for the shells, sizes without the arrays' extra
    element)."""

    lines = ['| pyrec | YREC | Where | Shape | Units | Role | Meaning | Unsure |',
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in name_table():
        lines.append(f"| `{r['name']}` | `{r['yrec']}` | {r['module']} | {r['shape']} | {r['units']} | {r['role']} "
                     f"| {r['meaning']} | {r['unsure']} |")
    return '\n'.join(lines) + '\n'
