"""The physics families: what the star is made of and how it behaves.

Each base class fixes one `__call__` (inputs, outputs, shapes, units); a new
piece of physics is a subclass, or any callable with the same signature.
A case run (pyrec.run, the command) installs YREC's defaults, or the
families passed to it (`pyrec.run(config, families={'opacity': ...})`; one
family for each slot: docs/status.md, Built since Dec 8, 2026).
The defaults wrap the translated routines (ROUTINES) and stay byte-identical.

Local families (eos, opacity, atmosphere, network's rates, convection's
gradient) work on arrays and can be evaluated without a model (plot an opacity
on a grid of rho and T). Stage methods (the network's `burn`, the convection's
`mix_zones_mean`, the diffusion's, rotation's, and mass loss's `__call__`) take
the State and change it in place.

Thermodynamic variables are log10, as in YREC: converting to linear values and
back would change the last bits.

Classes
-------
EOSBase : The equation of state.
OpacityBase : Rosseland mean opacities.
AtmosphereBase : Atmosphere, envelope, and the outer boundary condition (the integrands compiled).
NetworkBase : Reaction rates, energy generation, neutrinos; burning over a step.
NetworkResult : The network's outputs on arrays.
ConvectionBase : The temperature gradient (compiled), convective zones, overshoot, mixing.
ConvectionResult : The gradient's outputs.
DiffusionBase : Microscopic diffusion and settling.
RotationBase : Transport of angular momentum and rotational mixing.
MassLossBase : Winds, braking, accretion.
Physics : The bundle of the eight.

YREC's defaults, one module each in this folder (eos.py, ..., mass_loss.py), loaded by name on first use: EOS,
Opacity, Atmosphere, Network, Convection, Diffusion, Rotation, MassLoss. Beside them, the modules that serve them:
profiles.py (the physics on every shell), composition.py (the mean molecular weight), shear.py (the shear limit).

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from pyrec.family import Family, PointFailure
from pyrec.state import State
from pyrec.support import accel


# The EOS's result fields, in the order of the kernels' first 21 values (eqstat's TL ... QCPP
# returns after T); EOS_POINT_FIELDS names all 28 values `point` returns.
EOS_FIELDS = ('temperature', 'pressure', 'log_density', 'density', 'beta', 'beta_inverse', 'radiation_term',
              'gas_constant_over_mu', 'ions_per_mass', 'electrons_per_mass', 'degeneracy', 'dlnrho_dlnt',
              'dlnrho_dlnp', 'cp', 'nabla_ad', 'd2lnrho_dlnt2', 'd2lnrho_dlnt_dlnp', 'dnabla_ad_dlnt',
              'dnabla_ad_dlnp', 'dcp_dlnt', 'dcp_dlnp')
EOS_POINT_FIELDS = EOS_FIELDS + ('saha_iterations', 'scv_stencil_t', 'scv_stencil_p', 'messages', 'opal_status',
                                 'opal_density', 'opal_t6')


class EOSResult(NamedTuple):
    """The EOS's outputs on n points, each np.ndarray (the inputs' broadcast shape), float64 unless said.

    temperature, pressure : T (K) and P (dyn cm^-2) (YREC's T, P).
    log_density, density : log10 rho and rho, g cm^-3 (DL, D).
    beta, beta_inverse : the gas pressure fraction P_gas / P and 1 / beta (BETA, BETAI).
    radiation_term : 4 (1 - beta) / beta (BETA14; 1 - beta where OPAL 2006 replaces the result).
    gas_constant_over_mu : R / mu, erg g^-1 K^-1 (RMU).
    ions_per_mass, electrons_per_mass : ions and free electrons per atomic mass unit (AMU, EMU).
    degeneracy : the electron degeneracy parameter (ETA; 0 where Saha is used).
    dlnrho_dlnt, dlnrho_dlnp : d ln rho / d ln T at fixed P, d ln rho / d ln P at fixed T (QDT, QDP).
    cp : the specific heat at constant pressure, erg g^-1 K^-1 (QCP).
    nabla_ad : the adiabatic gradient (DELA).
    d2lnrho_dlnt2, d2lnrho_dlnt_dlnp, dnabla_ad_dlnt, dnabla_ad_dlnp, dcp_dlnt, dcp_dlnp : the second derivatives
        (QDTT, QDTP, QAT, QAP, QCPT, QCPP), with `want_derivatives` only (else 0).
    ionization : shape (3,) + the inputs' shape: the H+, He+, He++ fractions (FXION(1..3)).
    saha_iterations : int64, the Newton iterations counted so far (KSAHA, cumulative over the points).
    messages, opal_status : int64, the kernel's message flags (1 beta < 0, 2 Saha not converged, 4 the relativistic
        gas not converged, 8 OPAL's table failed, 16 SCV stopped) and esac06's status (0 when fine).
    """

    temperature: np.ndarray
    pressure: np.ndarray
    log_density: np.ndarray
    density: np.ndarray
    beta: np.ndarray
    beta_inverse: np.ndarray
    radiation_term: np.ndarray
    gas_constant_over_mu: np.ndarray
    ions_per_mass: np.ndarray
    electrons_per_mass: np.ndarray
    degeneracy: np.ndarray
    dlnrho_dlnt: np.ndarray
    dlnrho_dlnp: np.ndarray
    cp: np.ndarray
    nabla_ad: np.ndarray
    d2lnrho_dlnt2: np.ndarray
    d2lnrho_dlnt_dlnp: np.ndarray
    dnabla_ad_dlnt: np.ndarray
    dnabla_ad_dlnp: np.ndarray
    dcp_dlnt: np.ndarray
    dcp_dlnp: np.ndarray
    ionization: np.ndarray
    saha_iterations: np.ndarray
    messages: np.ndarray
    opal_status: np.ndarray


def _species_first(composition, shape: tuple[int, ...]) -> np.ndarray:
    """A `composition` argument as (16, n): 16 species (index 0 unused) for every point of `shape`, or per point."""

    comp = np.asarray(composition, dtype=np.float64)
    if comp.shape == (16,):
        return np.repeat(comp[:, None], int(np.prod(shape, dtype=np.int64)), axis=1)
    if comp.shape != (16, *shape):
        raise ValueError(f"composition of shape (16,) or {(16, *shape)} wanted (species first, index 0 unused), "
                         f"got {comp.shape}")
    return comp.reshape(16, -1)


# EOSResult's quantities that follow from the density, which are NaN where there is none.
_FROM_DENSITY = [EOS_FIELDS.index(name) for name in EOS_FIELDS
                 if name not in ('temperature', 'pressure', 'beta', 'beta_inverse', 'radiation_term', 'ions_per_mass')]


@accel.njit(_nrt=False)
def _ionized_gas(log_temperature, log_pressure, x, z):
    """log10 rho of the ideal ionized gas, beside its radiation: a start for the EOS's iteration."""
    t = 10.0**log_temperature
    gas = max(10.0**log_pressure - 2.5219e-15 * t**4, 1e-3 * 10.0**log_pressure)
    return np.log10(gas / (8.3145e7 * t * (0.75 + 1.25 * x - 0.25 * z)))


def _eos_grid_body(eosk, hintk, log_temperature, log_pressure, x, z, composition, derivatives, debye, hints,
                   saha_guess, data, served, out, ionization, counters, fxion, comp):
    """The EOS on n points through the kernel eosk (a family's point), in order, carrying eqsaha's starting guess
    (saha_guess) and the family's hints (hintk: the kernel's stencil and table guesses) from each point to the next,
    as the translated eqstat called point by point does: out[0:21, i] the 21 values, ionization[0:3, i] FXION(1..3),
    counters[0:3, i] KSAHA, the message flags, esac06's status; KSAHA carried in counters[0, i]; composition[:, i]
    the point's composition, copied into the work array comp for the kernel. Points not served[i]
    are skipped (the caller runs `plain` on them, after this loop). Compiled through gen.make_chain (eosk, hintk bound
    to the family's kernels), or run as Python for a plain family."""
    ksaha = 0
    for i in range(log_temperature.shape[0]):
        if served[i]:
            fxion[1] = 0.0
            fxion[2] = 0.0
            fxion[3] = 0.0
            for k in range(comp.shape[0]):
                comp[k] = composition[k, i]
            start = 0.0                      # the density's start, as the envelope's integration passes it
            for _ in range(2):
                v = eosk(log_temperature[i], log_pressure[i], start, x[i], z[i], comp, fxion, 0.0, 0.0, 0.0, 0.0,
                         derivatives, False, ksaha, debye[0, i], debye[1, i], debye[2, i], hints[0], hints[1], hints[2],
                         hints[3], saha_guess, data)
                if v[14] > 0.0 and not v[24] & 4:
                    break
                # The relativistic gas's iteration found no density from there (messages' bit 4; far from log rho = 0),
                # and OPAL's table, where it holds, replaces all but the second derivatives: once more from the ideal
                # ionized gas's density.
                start = _ionized_gas(log_temperature[i], log_pressure[i], x[i], z[i])
            # The 21 values one by one: v mixes floats and ints, so it cannot be indexed in a loop (Numba).
            out[0, i] = v[0]
            out[1, i] = v[1]
            out[2, i] = v[2]
            out[3, i] = v[3]
            out[4, i] = v[4]
            out[5, i] = v[5]
            out[6, i] = v[6]
            out[7, i] = v[7]
            out[8, i] = v[8]
            out[9, i] = v[9]
            out[10, i] = v[10]
            out[11, i] = v[11]
            out[12, i] = v[12]
            out[13, i] = v[13]
            out[14, i] = v[14]
            out[15, i] = v[15]
            out[16, i] = v[16]
            out[17, i] = v[17]
            out[18, i] = v[18]
            out[19, i] = v[19]
            out[20, i] = v[20]
            ionization[0, i] = fxion[1]
            ionization[1, i] = fxion[2]
            ionization[2, i] = fxion[3]
            ksaha = v[21]
            counters[0, i] = v[21]
            counters[1, i] = v[24]
            counters[2, i] = v[25]
            hintk(v, hints, data)


class EOSBase(Family):
    """The equation of state: density and thermodynamic quantities at (log T, log P) and composition.

    Room for later families (docs/design.md, Room to grow): the inputs carry the point's full
    composition, not only YREC's X and Z with one metal mixture per run, so that a family blending several EOSs over
    any composition fits this interface; the outputs include every derivative the solver uses (the first and second
    derivatives of ln rho, cp, and nabla_ad), so that a family can supply them its own way (tables, automatic
    differentiation). The default reads X and Z only and is byte-identical to the translated code.

    The hot path is the static method `point`, compiled (Numba: pyrec's accel.njit options, `inline='always'`,
    `_nrt=False`) in a compiled family, a plain function in a plain one. Its convention is YREC's EQSTAT2 at one point,
    as the translated code's compiled chains call it (coefft's loop, the envelope's qatm/qenv through eqstat._eqstat_k):

        point(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt, dlnrho_dlnp,
              cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x, debye_y, debye_z,
              scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, data) -> 28 values (EOS_POINT_FIELDS)

    - log_temperature, log_pressure: log10 T (K), log10 P (dyn cm^-2) (YREC's TL, PL: logs keep the bits);
      log_density, dlnrho_dlnt, dlnrho_dlnp, cp, nabla_ad: in and out, as YREC's DL, QDT, QDP, QCP, DELA: on entry
      the starting values (the relativistic gas's Newton iteration starts from DL) or the values an earlier call left
      (in the atmosphere, LATMO, YREC's Saha EOS leaves QDT, QDP, QCP, DELA as they are, and SCV's table sets them
      only where it covers the point: qatm passes its SAVE'd values), among the results the values; x, z: the H and
      metal mass fractions (YREC's X, Z).
    - composition: np.ndarray (16,), the point's mass fractions in State.composition's layout (HCOMP(:, J): index 0
      unused, 1 X, 2 Y, 3 Z, then the tracked isotopes). coefft's loop passes the shell's column; the envelope's
      chain passes the model's surface species with its own X, 1 - X - Z, and Z (hook.envelope_composition).
    - ionization: np.ndarray (4,), FXION, set (H+, He+, He++ in [1..3]).
    - want_derivatives (LDERIV): also the second derivatives; in_atmosphere (LATMO): a point of the atmosphere's
      integration; saha_iterations (KSAHA): the count so
      far, returned increased.
    - debye_x, debye_y, debye_z: the Debye-Hueckel composition (debhu_mod's XXDH, YYDH, ZZDH; coefft sets them
      point by point with LDH).
    - scv_stencil_t, scv_stencil_p, opal_k3, opal_l2: the tables' search guesses carried from call to call
      (scveos_mod's IDTSCV, IDP; eos06misc_mod's K3, L2); a run that reset them at every point kept every output
      (docs/speed.md, One thread), so they are the family's (a cache), passed through the chain as the translated
      code does.
    - saha_guess: np.ndarray (3,), eqsaha's starting guess [E, SAHEX1, SAHEX2], read and set: State.saha_guess,
      since it changes results (docs/design.md, `Model` and State).
    - data = kernel_args(): the family's settings and tables, as one tuple of scalars and named tuples of arrays (no
      globals, no structrefs).

    It returns the 21 values of EOSResult (EOS_FIELDS), then KSAHA, the two SCV stencil guesses, the message flags,
    esac06's status, and its density and T6 (for the translated plain tail code: eqstat.eos_tail).

    Methods
    -------
    __call__ : The EOS on arrays, without a model (compiled loop over the points in order; Python with a warning
        for a plain family).
    kernel_args : The kernel's data.
    hints_in, hints_out : The search guesses (scv_stencil_t, scv_stencil_p, opal_k3, opal_l2) from and back to
        where the family keeps them.
    update_hints : Static (compiled with `point`): the guesses after one call, from its result.
    debye_composition : The Debye-Hueckel X, Y, Z used without a model.
    serves : Whether `point` serves the calls (any point); default True.
    plain : The family's own code for one call, with pyrec._translated.eos.eqstat.eqstat's 29 arguments and 22 returns.

    """

    NAME = 'eos'
    ROUTINES = ('eqstat', 'eqstat2', 'oeqos06', 'eqscve', 'eqsaha')
    _evaluators: dict = {}

    @staticmethod
    def point(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt, dlnrho_dlnp,
              cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x, debye_y, debye_z,
              scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, data):
        raise NotImplementedError("EOSBase.point: the family's hot path")

    @staticmethod
    def update_hints(result, hints, data):
        """The search guesses after a call: hints[0:2] = the SCV stencil it returns (default; a family whose tables
        need more overrides this, compiled with point's options)."""
        hints[0] = result[22]
        hints[1] = result[23]

    @property
    def kernel(self):
        return type(self).point

    @property
    def is_compiled(self) -> bool:
        from pyrec.support.gen import is_compiled
        return is_compiled(type(self).point)

    def kernel_args(self) -> tuple:
        return ()

    def hints_in(self) -> np.ndarray:
        """The search guesses, int64 (4,); default zeros."""
        return np.zeros(4, dtype=np.int64)

    def hints_out(self, hints: np.ndarray) -> None:
        """Keep the search guesses after an evaluation (default: nothing)."""

    def check_mixture(self) -> None:
        """RuntimeError where an evaluation on arrays lacks the surface's mixture and the family reads it; default: it
        reads none."""

    def debye_composition(self) -> np.ndarray:
        """XXDH, YYDH, ZZDH for an evaluation without a model; default zeros."""
        return np.zeros(3)

    def serves(self, log_temperature: float, x: float, z: float) -> bool:
        return True

    def plain(self, *args):
        raise NotImplementedError

    def __call__(self, log_pressure, log_temperature, x, z, saha_guess: np.ndarray | None = None,
                 want_derivatives: bool = True, composition: np.ndarray | None = None) -> EOSResult:
        """The EOS on arrays, without a model: the points in order (C order of the broadcast inputs), each starting
        Saha's Newton iteration from the last point's result, as a run does.

        Parameters
        ----------
        log_pressure, log_temperature : array_like of float64
            log10 P (dyn cm^-2) and log10 T (K); broadcast together with x and z.
        x, z : array_like of float64
            Hydrogen and metal mass fractions.
        saha_guess : np.ndarray of float64, shape (3,), optional
            eqsaha's starting guess, read and set in place (a State's saha_guess); default a new one at YREC's DATA
            (0.1, 0, 0).
        want_derivatives : bool, optional
            Also the second derivatives (LDERIV), as coefft asks; default True.
        composition : array_like of float64, shape (16,) or (16,) + the inputs' broadcast shape, optional
            The full composition, for every point or per point (State.composition's layout, from index 1);
            default X, 1 - X - Z, Z and zeros. With it, the Yale EOS's Debye-Hueckel term takes each
            point's X, Y, Z; without it, the module's (after `pyrec.setup`, the surface's; in a run, the last shell's).

        Returns
        -------
        EOSResult
            With NaN for the density, and for all that follows from it, at a point where the EOS finds none.

        """
        arrs = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (log_pressure, log_temperature, x, z)))
        shape = arrs[0].shape
        pl, tl, xx, zz = (np.array(a).ravel() for a in arrs)
        n = pl.shape[0]
        guess = np.array([0.1, 0.0, 0.0]) if saha_guess is None else saha_guess
        keys, inv = np.unique(np.stack([tl, xx, zz]), axis=1, return_inverse=True)
        served = np.array([self.serves(*map(float, k)) for k in keys.T], dtype=np.bool_)[inv.ravel()]
        out = np.full((21, n), np.nan)
        ion = np.full((3, n), np.nan)
        counters = np.zeros((3, n), dtype=np.int64)
        fxion = np.zeros(4)
        if composition is None:
            comps = np.zeros((16, n))
            comps[1] = xx
            comps[2] = 1.0 - xx - zz
            comps[3] = zz
        else:
            comps = np.ascontiguousarray(_species_first(composition, shape))
        comp = np.zeros(comps.shape[0])
        hints = self.hints_in()
        debye = (np.repeat(self.debye_composition()[:, None], n, axis=1) if composition is None
                 else np.stack([comps[1], comps[2] + comps[4], comps[3]]))
        data = self.kernel_args()
        self.check_mixture()
        try:
            if self.is_compiled:
                key = (type(self).point, type(self).update_hints)
                f = self._evaluators.get(key)
                if f is None:
                    from pyrec.support.gen import make_chain
                    f = self._evaluators[key] = make_chain(_eos_grid_body, {'eosk': type(self).point,
                                                                            'hintk': type(self).update_hints})
                f(tl, pl, xx, zz, comps, want_derivatives, debye, hints, guess, data, served, out, ion, counters, fxion,
                  comp)
            else:
                self.warn_if_plain()
                _eos_grid_body(type(self).point, type(self).update_hints, tl, pl, xx, zz, comps, want_derivatives,
                               debye, hints, guess, data, served, out, ion, counters, fxion, comp)
        finally:
            self.hints_out(hints)
        for i in np.flatnonzero(~served):
            fx = np.zeros(4)
            try:
                start = _ionized_gas(tl[i], pl[i], xx[i], zz[i])
                r = self.plain(tl[i], 0.0, pl[i], 0.0, start, 0.0, xx[i], zz[i], 0.0, 0.0, 0.0, fx, 0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, want_derivatives, False, 0)
            except (NotImplementedError, SystemExit):
                continue
            out[:, i] = r[:21]
            ion[:, i] = fx[1:4]
        lost = ~(out[14] > 0.0) | np.isnan(out[2]) | (counters[1] & 4 != 0)
        out[np.ix_(_FROM_DENSITY, lost)] = np.nan
        return EOSResult(*(o.reshape(shape) for o in out), ion.reshape((3,) + shape),
                         *(c.reshape(shape) for c in counters))


class OpacityResult(NamedTuple):
    """The opacity's outputs, each np.ndarray of float64, the inputs' broadcast shape.

    kappa : cm^2 g^-1 (YREC's O).
    log_kappa : log10 kappa (OL).
    dlnkappa_dlnrho, dlnkappa_dlnt : the logarithmic derivatives (QOD, QOT).
    """

    kappa: np.ndarray
    log_kappa: np.ndarray
    dlnkappa_dlnrho: np.ndarray
    dlnkappa_dlnt: np.ndarray


# Fully ionized H and He (H+, He+, He2+ in [1..3], index 0 unused, as YREC's FXION): the default for an evaluation
# without a model; the conductive opacity's weights read it (condopacpint).
FULLY_IONIZED = np.array([0.0, 1.0, 0.0, 1.0])


def _grid_body(opk, log_density, log_temperature, x, z, composition, fxion, data, served, out, status):
    """The opacity on n points through the kernel opk (a family's point): out[0:4, i] = kappa, log10 kappa,
    dlnkappa_dlnrho, dlnkappa_dlnt, status[i] the kernel's status, for the points served[i]; the rest left as they are.
    Compiled through gen.make_chain (opk bound to the family's kernel), or run as Python for a plain family."""
    for i in range(log_density.shape[0]):
        if served[i]:
            o, ol, qod, qot, st = opk(log_density[i], log_temperature[i], x[i], z[i], composition[i], fxion, data)
            out[0, i] = o
            out[1, i] = ol
            out[2, i] = qod
            out[3, i] = qot
            status[i] = st


class OpacityBase(Family):
    """Rosseland mean opacities (radiative and conductive).

    The hot path is the static method `point`, compiled (Numba: pyrec's accel.njit options, `inline='always'`,
    `_nrt=False`) in a compiled family, a plain function in a plain one:

        point(log_density, log_temperature, x, z, composition, ionization, data) -> (kappa, log_kappa,
                                                                dlnkappa_dlnrho, dlnkappa_dlnt, status)

    with log_density, log_temperature log10 rho (g cm^-3) and log10 T (K) (YREC's DL, TL: logs keep the bits), x, z the
    mass fractions, composition the point's mass fractions in YREC's HCOMP layout (shape (16,), index 0 unused: X, Y,
    Z, He3, C12, C13, N14, N15, O16, O17, O18, H2, Li6, Li7, Be9; in the envelope and atmosphere, which know X and Z
    only, X, 1 - X - Z, and Z with the other species of the model's surface point), ionization the ionization fractions
    (YREC's FXION, shape (4,)), and `data` = kernel_args(): the family's settings, tables, and saved state, as a named
    tuple of scalars and arrays (no globals, no structrefs). status is 0, or nonzero where the kernel does not serve
    the point (the caller then uses `plain`). The translated code's chains call `point` through generated source
    (gen.make_chains; pyrec/support/hook.py). Which points reach `point` there: YREC's own test of the points its
    kernel serves (getopac.fast_path) for the default and the families derived from it that keep its `serves`; every
    point for any other family, which returns a nonzero status where its kernel does not serve the point. The plain
    code's calls (a point the chains send back, a run without Numba, the start model) go to the family's `plain`.

    Methods
    -------
    __call__ : The opacity on arrays, without a model (compiled loop over the points; Python with a warning for a
        plain family).
    kernel_args, kernel_args_out : The kernel's data, read in (and the saved state written back after the calls).
    serves : Whether `point` serves the points at a T, X, Z (any rho); default True (the chains, as above, read only
        whether a family keeps the default's).
    plain : The family's own code for a point `point` does not serve; default: not available (NaN).

    """

    NAME = 'opacity'
    ROUTINES = ('getopac', 'getopal95', 'getalex06', 'gtpurz', 'condopacpint')
    _evaluators: dict = {}

    @staticmethod
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        raise NotImplementedError('OpacityBase.point: the family\'s hot path')

    @property
    def kernel(self):
        return type(self).point

    @property
    def is_compiled(self) -> bool:
        from pyrec.support.gen import is_compiled
        return is_compiled(type(self).point)

    def kernel_args(self) -> tuple:
        return ()

    def kernel_args_out(self, data: tuple) -> None:
        """Write the saved state the kernel changed back where the family keeps it (default: nothing)."""

    def serves(self, log_temperature: float, x: float, z: float) -> bool:
        return True

    def plain(self, log_density: float, log_temperature: float, x: float, z: float, composition: np.ndarray,
              ionization: np.ndarray) -> tuple[float, float, float, float]:
        raise NotImplementedError

    def __call__(self, log_density, log_temperature, x, z, ionization: np.ndarray | None = None,
                 composition=None) -> OpacityResult:
        """The opacity and its logarithmic derivatives, on arrays (no model needed).

        Parameters
        ----------
        log_density, log_temperature : array_like of float64
            log10 rho (g cm^-3) and log10 T (K); broadcast together with x and z.
        x, z : array_like of float64
            Hydrogen and metal mass fractions.
        ionization : np.ndarray of float64, shape (4,), optional
            Ionization fractions (FXION) (index 0 unused); default FULLY_IONIZED.
        composition : array_like of float64, shape (16,) or (16,) + the inputs' broadcast shape, optional
            The mass fractions in HCOMP's layout (`point`), species first, as the EOS's and State.composition's: one for
            every point, or one per point; default X, 1 - X - Z, and Z alone.

        Returns
        -------
        OpacityResult
            NaN where neither `point` nor `plain` serves the point.

        """
        arrs = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (log_density, log_temperature, x, z)))
        shape = arrs[0].shape
        dl, tl, xx, zz = (np.array(a).ravel() for a in arrs)
        n = dl.shape[0]
        fx = FULLY_IONIZED if ionization is None else np.ascontiguousarray(ionization, dtype=np.float64)
        if composition is None:
            comp = np.zeros((n, 16))
            comp[:, 1], comp[:, 2], comp[:, 3] = xx, 1.0 - xx - zz, zz
        else:
            comp = np.ascontiguousarray(_species_first(composition, shape).T)
        keys, inv = np.unique(np.stack([tl, xx, zz]), axis=1, return_inverse=True)
        served = np.array([self.serves(*map(float, k)) for k in keys.T], dtype=np.bool_)[inv.ravel()]
        out = np.full((4, n), np.nan)
        status = np.zeros(n, dtype=np.int64)
        data = self.kernel_args()
        try:
            if self.is_compiled:
                f = self._evaluators.get(type(self).point)
                if f is None:
                    from pyrec.support.gen import make_chain
                    f = self._evaluators[type(self).point] = make_chain(_grid_body, {'opk': type(self).point})
                f(dl, tl, xx, zz, comp, fx, data, served, out, status)
            else:
                self.warn_if_plain()
                _grid_body(type(self).point, dl, tl, xx, zz, comp, fx, data, served, out, status)
        finally:
            self.kernel_args_out(data)
        for i in np.flatnonzero(~served | (status != 0)):
            try:
                out[:, i] = self.plain(dl[i], tl[i], xx[i], zz[i], comp[i], fx)
            except (NotImplementedError, SystemExit):
                out[:, i] = np.nan
        return OpacityResult(*(o.reshape(shape) for o in out))


class AtmosphereBase(Family):
    """The atmosphere and envelope integration: the outer boundary condition at the fitting point.

    The hot path is the integrand, two static methods over one point, compiled in a compiled family:

        atmosphere_point(log_tau, integrated, slopes, distortion_fp, log_g, in_atmosphere, want_derivatives,
                         save_for_output, log_teff, x, z, cf, ci, ctx) -> stage
        envelope_point(log_pressure, integrated, slopes, luminosity, distortion_fp, distortion_ft, in_atmosphere,
                       want_derivatives, save_for_output, log_teff, x, z, cf, ci, ctx) -> stage

    the right-hand sides of the atmosphere's integration in log tau (d log P / d log tau into slopes[1]; integrated[1] =
    log P) and of the envelope's in log P (d log(m/M), d log T, d log r / d log P into slopes[1:4]; integrated[1:4] =
    log(m/M), log T, log r), with YREC's calling convention (qatm.f, qenv.f: X0, Y, DYDX, ...): cf, ci the chain's small
    float and integer arrays (RL, qatm's saved TL; the counters), ctx the chain's context (bsstep.Chain: the EOS's, the
    opacity's, and the convection's data, `kernel_args()`'s settings, work arrays). stage is 0 when done, else where the
    kernel stopped for the plain code (qenv.STAGE_*). The translated integrator (mmid._deriv_k, in the envelope's chain)
    calls them through generated source (gen.make_chains; pyrec/support/hook.py).

    Methods
    -------
    kernel_args : The integrands' settings (constants, the T-tau relation, the mixing length relayed by envint).
    atmosphere_plain, envelope_plain : One derivative call from Python (qatm, qenv), the kernel's fallback.
    integrate : The atmosphere and envelope integrated to the fitting point (envint, YREC's arguments).
    __call__ : The fitting point's log P, log T, log r for a surface (L, Teff), without a model.
    atmosphere_derivatives, envelope_derivatives : The integrands on arrays of points, without a model.
    boundary : The outer boundary condition on State (the default: surfbc's triangle), for use on its own: the solver
        calls the translated surfbc, not this method.
    envelope_profile : The envelope and atmosphere integrated again at fixed steps, for the .store profile (stitch's
        integration; the output is pyrec.output).

    Room for other boundary conditions (docs/design.md, Room to grow): nothing in the base fixes
    YREC's choices. The T-tau relation (KTTAU), the model-atmosphere tables, the fitting mass, and the triangle fit
    are the default's settings and method, carried in its `kernel_args()` and State, not in the signatures; another
    family (a different T-tau relation or table set, a photosphere condition at tau = 2/3, an irradiated or
    accreting surface) implements the same methods. What the solver needs is the fitting point's log P, log T, log r
    as functions of the surface's L and Teff with their derivatives (the default's plane fit gives them); the
    integrands are the default's way of computing that, so a family need not have them (its `is_compiled` then
    says only whether what it has is compiled). Narrower for now, because the translated code's chains call them so: the
    integrands' composition is X and Z (as the translated EOS and opacity take it), and their calling convention is the
    chain's (cf, ci, ctx).

    """

    NAME = 'atmosphere'
    ROUTINES = ('surfbc', 'envint', 'qatm', 'qenv', 'surfp', 'alsurfp')

    @staticmethod
    def atmosphere_point(log_tau, integrated, slopes, distortion_fp, log_g, in_atmosphere, want_derivatives,
                         save_for_output, log_teff, x, z, cf, ci, ctx):
        raise NotImplementedError('AtmosphereBase.atmosphere_point: the atmosphere\'s integrand')

    @staticmethod
    def envelope_point(log_pressure, integrated, slopes, luminosity, distortion_fp, distortion_ft, in_atmosphere,
                       want_derivatives, save_for_output, log_teff, x, z, cf, ci, ctx):
        raise NotImplementedError('AtmosphereBase.envelope_point: the envelope\'s integrand')

    @property
    def kernel(self):
        return type(self).envelope_point

    @property
    def is_compiled(self) -> bool:
        from pyrec.support.gen import is_compiled
        return is_compiled(type(self).atmosphere_point) and is_compiled(type(self).envelope_point)

    def kernel_args(self) -> tuple:
        return ()

    def __call__(self, log_luminosity: float, log_teff: float, log_total_mass: float, x: float, z: float,
                 mixing_length: float, distortion_fp: float = 1.0,
                 distortion_ft: float = 1.0) -> tuple[float, float, float]:
        """Integrate the atmosphere and envelope down to the fitting point (the fitting mass is the run's, SENV).

        Parameters
        ----------
        log_luminosity : float
            log10 L / L_sun.
        log_teff : float
            log10 Teff, K.
        log_total_mass : float
            log10 M, g.
        x, z : float
            The envelope's X and Z.
        mixing_length : float
            In pressure scale heights.
        distortion_fp, distortion_ft : float
            The rotational distortion factors f_P, f_T at the surface (FPL, FTL; 1 without rotation).

        Returns
        -------
        log_pressure, log_temperature, log_radius : float
            At the fitting point (dyn cm^-2, K, cm; log10).

        """
        return super().__call__(log_luminosity, log_teff, log_total_mass, x, z, mixing_length, distortion_fp,
                                distortion_ft)

    def boundary(self, state: State, x: float, z: float, distortion_fp: float, distortion_ft: float,
                 expected_fit_log_pressure: float,
                 counters: tuple[int, int, int]) -> tuple[tuple[int, int, int], bool]:
        """An outer boundary condition, in place on State (the solver does not call it yet): for the default, the
        envelope triangle and the plane fit (State's envelope_fit_coefficients) that give the fitting point's log P,
        log T, log r and their derivatives in log L and log Teff. counters are YREC's call counters (KSAHA, KENV,
        KATM)."""
        raise NotImplementedError('AtmosphereBase.boundary: to wrap the translated surfbc')


class NetworkResult(NamedTuple):
    """The network's outputs at n points, each np.ndarray of float64, shape (n,) (rates: (15, n)). YREC's names
    (engeb.f) in network.NAMES.

    epsilon : nuclear energy generation net of neutrinos, erg g^-1 s^-1 (SUM1).
    depsilon_dlnrho, depsilon_dlnt : its derivatives d epsilon / d ln rho, d epsilon / d ln T (PEP, PET).
    epsilon_pp1, epsilon_pp2, epsilon_pp3, epsilon_cno, epsilon_triple_alpha : by branch (EPP1-3, ECN, E3AL).
    epsilon_alpha_capture : alpha captures (EALPCA).
    epsilon_neutrino : neutrino losses (ENU, negative).
    be7_mass_fraction : the Be7 mass fraction (BE7MASSFRACTION; 0 unless solar neutrinos are computed).
    rates : the family's per-point rates, by row (rate_names; YREC's default: the 13 reaction rates per Gyr per amu
        and the two branchings, HR1-HR13, HF1, HF2).
    """

    epsilon: np.ndarray
    depsilon_dlnrho: np.ndarray
    depsilon_dlnt: np.ndarray
    epsilon_pp1: np.ndarray
    epsilon_pp2: np.ndarray
    epsilon_pp3: np.ndarray
    epsilon_cno: np.ndarray
    epsilon_triple_alpha: np.ndarray
    epsilon_alpha_capture: np.ndarray
    epsilon_neutrino: np.ndarray
    be7_mass_fraction: np.ndarray
    rates: np.ndarray


# The composition rows YREC's network reads (State.composition's species: X, Y, 3He, 12C, 13C, 14N, 16O, 18O, D).
NETWORK_SPECIES = (1, 2, 4, 5, 6, 7, 9, 11, 12)
# YREC's per-point rates (engeb.f's HR1-HR13, HF1, HF2).
YREC_RATE_NAMES = tuple(f"HR{i}" for i in range(1, 14)) + ("HF1", "HF2")
# The point's results, in the kernel's order (engeb's), mapped to NetworkResult's fields.
_POINT_ORDER = ('epsilon_pp1', 'epsilon_pp2', 'epsilon_pp3', 'epsilon_cno', 'epsilon_triple_alpha', 'depsilon_dlnrho',
                'depsilon_dlnt', 'epsilon', 'be7_mass_fraction', 'epsilon_alpha_capture', 'epsilon_neutrino')


def _network_grid_body(npt, nsv, start, log_density, log_temperature, comp, rates, data, out, status):
    """The network on points start.. through the kernel npt (a family's point), in order, until a point its `serves`
    (nsv) rejects: point i is shell i + 1 of comp (a composition array with column 0 unused) and of the rate arrays;
    out[0:11, i] the point's results in the kernel's order, status[i] its status. Returns the first point not served
    (n when all were). Compiled through gen.make_chain (npt, nsv bound to the family's static methods), or run as
    Python for a plain family."""
    n = log_density.shape[0]
    for i in range(start, n):
        tl = log_temperature[i]
        if not nsv(tl, data):
            return i
        r = npt(log_density[i], tl, comp, i + 1, rates, data)
        out[0, i] = r[0]
        out[1, i] = r[1]
        out[2, i] = r[2]
        out[3, i] = r[3]
        out[4, i] = r[4]
        out[5, i] = r[5]
        out[6, i] = r[6]
        out[7, i] = r[7]
        out[8, i] = r[8]
        out[9, i] = r[9]
        out[10, i] = r[10]
        status[i] = r[11]
    return n


class NetworkBase(Family):
    """Nuclear reactions, energy generation, and neutrino losses; burning over a step.

    The hot path is the static method `point`, compiled (Numba: pyrec's accel.njit options, `inline='always'`,
    `_nrt=False`) in a compiled family, a plain function in a plain one:

        point(log_density, log_temperature, composition, shell, rates, data)
            -> (epsilon_pp1, epsilon_pp2, epsilon_pp3, epsilon_cno, epsilon_triple_alpha, depsilon_dlnrho,
                depsilon_dlnt, epsilon, be7_mass_fraction, epsilon_alpha_capture, epsilon_neutrino, status)

    with log10 rho (g cm^-3) and log10 T (K) (YREC's DL, TL), `composition` the whole composition array
    (State.composition's layout, species by row; the family reads the rows it needs, `species`, at column `shell`:
    a network of any size reads its own rows, with no copy), `shell` the point's index (YREC's IU: the column read,
    where the rates go in `rates`, and the deuterium limit in a surface convection zone), `rates` a tuple of the
    family's per-point rate arrays (`rate_names`; set at `shell`), and `data` = kernel_args(): the family's settings,
    tables, work arrays, and saved state, as a named tuple (no globals, no structrefs). The size and species are the
    family's data, not the base's constants: a larger network, other rates, screening, or neutrino losses are a
    subclass with its own `species`, `rate_names`, and kernel (docs/design.md, Room to grow).
    status is 0, or nonzero where the kernel does not serve the point (the caller then uses `plain`).
    `serves(log_temperature, data) -> bool`, a compiled static method too, tells beforehand (the chains' fast-path
    test). The translated code's chains (coefft's loop) call both through generated source (gen.make_chains;
    pyrec/support/hook.py: `network_point`, `network_serves`).

    Methods
    -------
    __call__ : The energy generation and rates on arrays, without a model (compiled loop over the points; Python with
        a warning for a plain family).
    kernel_args, kernel_args_out : The kernel's data, read in (and the saved state written back after the calls).
    plain : The family's own code for a point `point` does not serve.
    burn, burn_deuterium, renormalize : The composition burned over the step (with the convection's zones), and its
        abundances cleaned up, in place (MIX's blocks, through pyrec.mixing.advance_composition).
    light_elements_start, light_elements : The light elements' rates at the start of the step, and their burning
        over the step (after rotation), in place.

    """

    NAME = 'network'
    ROUTINES = ('engeb', 'rates', 'kemcom', 'liburn', 'sneut')
    _evaluators: dict = {}
    species: tuple[int, ...] = NETWORK_SPECIES     # the composition rows the family reads (data, per family)
    rate_names: tuple[str, ...] = YREC_RATE_NAMES  # its per-point rate arrays, in `rates`' order

    @staticmethod
    def point(log_density, log_temperature, composition, shell, rates, data):
        raise NotImplementedError("NetworkBase.point: the family's hot path")

    @staticmethod
    def serves(log_temperature, data):
        return True

    @property
    def kernel(self):
        return type(self).point

    @property
    def is_compiled(self) -> bool:
        from pyrec.support.gen import is_compiled
        return is_compiled(type(self).point) and is_compiled(type(self).serves)

    def kernel_args(self) -> tuple:
        return ()

    def kernel_args_out(self, data: tuple) -> None:
        """Write the saved state the kernel changed back where the family keeps it (default: nothing)."""

    def plain(self, log_density: float, log_temperature: float, composition: np.ndarray, shell: int,
              rates: tuple) -> tuple:
        """The point's results (the kernel's first 11) by the family's own code, with point's arguments but data;
        default: not available. A point the family cannot evaluate either raises pyrec.family.PointFailure: In
        the solver, the iteration ends as failed and the step is retried; elsewhere, the run ends with an error."""
        raise NotImplementedError

    def _grid_data(self) -> tuple:
        """The data for an evaluation without a model (default: kernel_args())."""
        return self.kernel_args()

    def __call__(self, log_density, log_temperature, composition) -> NetworkResult:
        """The energy generation, its derivatives, and the reaction rates on arrays (no model needed).

        The points are taken in order, as a run's calls are: a family's saved state (YREC's engeb keeps some values
        from the point before below TCUT(1)) is carried from point to point.

        Parameters
        ----------
        log_density, log_temperature : array_like of float64, shape (n,)
            log10 rho (g cm^-3) and log10 T (K).
        composition : array_like of float64, shape (n_species + 1, n)
            Mass fractions by State.composition's rows (row 0 unused; the family's `species` read: YREC's X 1, Y 2,
            3He 4, 12C 5, 13C 6, 14N 7, 16O 9, 18O 11, D 12).

        Returns
        -------
        NetworkResult
            NaN where neither `point` nor `plain` serves the point.

        """
        dl = np.ascontiguousarray(log_density, dtype=np.float64).ravel()
        tl = np.ascontiguousarray(log_temperature, dtype=np.float64).ravel()
        comp = np.asarray(composition, dtype=np.float64)
        n = dl.shape[0]
        cm = np.zeros((comp.shape[0], n + 1))              # column 0 unused: point i is shell i + 1
        cm[:, 1:] = comp.reshape(comp.shape[0], n)
        rates = tuple(np.zeros(n + 1) for _ in self.rate_names)
        out = np.full((11, n), np.nan)
        status = np.zeros(n, dtype=np.int64)
        f = None
        if self.is_compiled:
            key = (type(self).point, type(self).serves)
            f = self._evaluators.get(key)
            if f is None:
                from pyrec.support.gen import make_chain
                f = self._evaluators[key] = make_chain(_network_grid_body,
                                                       {'npt': type(self).point, 'nsv': type(self).serves})
        else:
            self.warn_if_plain()
        start = 0
        while start < n:
            data = self._grid_data()
            try:
                if f is not None:
                    i = f(start, dl, tl, cm, rates, data, out, status)
                else:
                    i = _network_grid_body(type(self).point, type(self).serves, start, dl, tl, cm, rates, data, out,
                                           status)
            finally:
                self.kernel_args_out(data)
            if i >= n:
                break
            try:
                out[:, i] = self.plain(dl[i], tl[i], cm, i + 1, rates)
            except (NotImplementedError, SystemExit, PointFailure):
                out[:, i] = np.nan
            start = i + 1
        for i in np.flatnonzero(status != 0):
            try:
                out[:, i] = self.plain(dl[i], tl[i], cm, i + 1, rates)
            except (NotImplementedError, SystemExit, PointFailure):
                out[:, i] = np.nan
        res = {k: out[j] for j, k in enumerate(_POINT_ORDER)}
        return NetworkResult(rates=np.stack([r[1:] for r in rates]), **res)

    def burn(self, state: State, start: State | None, timestep: float, level: int = 1, zones=None) -> None:
        """Burn the composition over the step, in place (MIX's burning, between the convection's zones and its
        mixing): the rates at every shell above TCUT(1), then the implicit burning (or the explicit one at
        level 1) over the radiative shells and the mixed zones.

        Parameters
        ----------
        state : State
            composition changed in place; reads log_density, log_temperature, mass_between_centers, n_shells, and
            old_composition (YREC's HCOMPP: the start-of-step composition, saved after mass loss and rezoned with the
            shells; not `start`'s, which is copied before mass loss on the old shells).
        start : State or None
            The start of the step (not read by YREC's default).
        timestep : float
            s.
        level : int
            CRRECT's iteration level (ITLVL): 1 burns explicitly too.
        zones : pyrec.mixing.Zones or None
            The zones MIX found (pyrec.mixing.advance_composition passes them); None: the State's zone fields
            (n_radiative_zones, radiative_zones, n_mixed_zones, mixed_zones).

        """
        raise NotImplementedError('NetworkBase.burn: to wrap the translated mix_burn (rates, kemcom, eqburn)')

    def burn_deuterium(self, state: State, start: State | None, timestep: float, zones=None) -> None:
        """Burn deuterium over the step, in place (MIX's last block, after mixing and settling); zones as `burn`'s.
        With zones (pyrec.mixing.advance_composition's call), only when the network tracks deuterium."""
        raise NotImplementedError('NetworkBase.burn_deuterium: to wrap the translated mix_dburn (dburn)')

    def renormalize(self, state: State) -> None:
        """The abundances after mixing and settling, in place (MIX's clean-up): each clipped to [0, 1], the rest to
        the dominant species (YREC: Z at most 1 - X - 3He, Y the rest)."""
        raise NotImplementedError('NetworkBase.renormalize: to wrap the translated mix_clean')

    def light_elements_start(self, state: State) -> None:
        """The light elements at the start of the step, before the solver (YREC, with LEXCOM: the surface convection
        zone's base and overshoot distance at the start, and the burning rates from the saved model). The structure
        stage calls it on every step; default: nothing (a network without light elements)."""

    def light_elements(self, state: State, start: State | None, timestep: float) -> None:
        """Burn Li and Be over the step, in place (after rotation and the zones)."""
        raise NotImplementedError('NetworkBase.light_elements')

    def light_elements_due(self, state: State, timestep: float) -> bool:
        """Whether this step burns the light elements after the structure (the Model then calls
        convection.zones and light_elements). Default True."""
        return True

    def save_start(self, state: State) -> None:
        """The start-of-step composition of the network's species into state.old_composition (YREC's
        HCOMPP, saved after mass loss, before MIX). Default: every species row."""
        n = state.n_shells
        state.old_composition[:, 1:n + 1] = state.composition[:, 1:n + 1]


class ConvectionResult(NamedTuple):
    """The gradient's outputs at each point, np.ndarray, the inputs' broadcast shape (YREC's names: tpgrad.f).

    nabla : the actual gradient d ln T / d ln P (DEL).
    nabla_rad : the radiative gradient (DELR).
    dnabla_dlnt, dnabla_dlnp, dnabla_dlnr : its logarithmic derivatives (QACT, QACP, QACR; with want_derivatives).
    convective_velocity : the convective velocity, cm s^-1 (VEL; 0 where radiative).
    convective : whether the point is convective (LCONV), bool.
    status : 0 where the compiled kernel served the point, 1 where the plain code did.
    """

    nabla: np.ndarray
    nabla_rad: np.ndarray
    dnabla_dlnt: np.ndarray
    dnabla_dlnp: np.ndarray
    dnabla_dlnr: np.ndarray
    convective_velocity: np.ndarray
    convective: np.ndarray
    status: np.ndarray


# The point's inputs of ConvectionBase.point, in order (YREC's names in pyrec.physics.convection.NAMES).
CONVECTION_INPUTS = ('log_temperature', 'temperature', 'log_pressure', 'pressure', 'density', 'log_radius',
                     'log_mass', 'luminosity', 'kappa', 'dlnrho_dlnt', 'dlnrho_dlnp', 'dlnkappa_dlnt',
                     'dlnkappa_dlnrho', 'cp', 'nabla_ad', 'd2lnrho_dlnt2', 'd2lnrho_dlnt_dlnp', 'dnabla_ad_dlnt',
                     'dnabla_ad_dlnp', 'dnabla_dlnt', 'dnabla_dlnp', 'dnabla_dlnr', 'dcp_dlnt', 'dcp_dlnp')


def _convection_grid_body(cvk, v, derivatives, fpl, ftl, mixing_length, overshoot_point, data, out, status):
    """The gradient on n points through the kernel cvk (a family's point): v[0:24, i] the inputs (CONVECTION_INPUTS),
    out[0:7, i] = DEL, DELR, QACT, QACP, QACR, VEL, LCONV (as 0/1), status[i] the kernel's status. Compiled through
    gen.make_chain (cvk bound to the family's kernel), or run as Python for a plain family."""
    for i in range(v.shape[1]):
        r = cvk(v[0, i], v[1, i], v[2, i], v[3, i], v[4, i], v[5, i], v[6, i], v[7, i], v[8, i], v[9, i], v[10, i],
                v[11, i], v[12, i], v[13, i], v[14, i], v[15, i], v[16, i], v[17, i], v[18, i], v[19, i], v[20, i],
                v[21, i], v[22, i], v[23, i], derivatives, fpl[i], ftl[i], mixing_length[i], overshoot_point[i], data)
        out[0, i] = r[0]
        out[1, i] = r[1]
        out[2, i] = r[2]
        out[3, i] = r[3]
        out[4, i] = r[4]
        out[5, i] = r[5]
        out[6, i] = 1.0 if r[6] else 0.0
        status[i] = r[7]


class ConvectionBase(Family):
    """The temperature gradient, convective zones, overshoot, semiconvection, and mixing.

    The hot path is the static method `point`, compiled in a compiled family (Numba: `inline='always'`,
    `_nrt=False`), the gradient at one point by mixing-length theory:

        point(log_temperature, temperature, log_pressure, pressure, density, log_radius, log_mass, luminosity, kappa,
              dlnrho_dlnt, dlnrho_dlnp, dlnkappa_dlnt, dlnkappa_dlnrho, cp, nabla_ad, d2lnrho_dlnt2,
              d2lnrho_dlnt_dlnp, dnabla_ad_dlnt, dnabla_ad_dlnp, dnabla_dlnt, dnabla_dlnp, dnabla_dlnr,
              dcp_dlnt, dcp_dlnp, want_derivatives, distortion_fp, distortion_ft, mixing_length, overshoot_point, data)
            -> (nabla, nabla_rad, dnabla_dlnt, dnabla_dlnp, dnabla_dlnr, convective_velocity, convective, status)

    with YREC's units (tpgrad.f: logs base 10, cgs, L in L_sun, log_mass log10 g); dnabla_dlnt, dnabla_dlnp, dnabla_dlnr
    are in and out (YREC's QACT, QACP, QACR), returned as passed in where the kernel sets none; overshoot_point is the
    shell index for the adiabatic-overshoot test (YREC's IOVIM, -1 for none); `data` = kernel_args(), the family's
    settings as one named tuple. status is 0, or 1 where the plain code must do the point (`plain`: a stop, the cubic's
    non-convergence). The translated code's chains (coefft's loop, qenv's kernel) call `point` through generated source
    (gen.make_chains; pyrec/support/hook.py).

    Methods
    -------
    __call__ : The gradient on arrays, without a model (compiled loop; Python with a warning for a plain family).
    kernel_args : The kernel's settings.
    serves : Whether `point` serves the run's settings (else every call is `plain`).
    plain : The family's code for one point from Python (YREC's tpgrad arguments and results).
    mixing_flags, zones, semiconvection, mix_zones_mean, deep_mixing : Stage methods, on State: MIX's convection
        part (pyrec.mixing.advance_composition calls them in MIX's order); zones also serves the zones stage.
    mix_zones : Stage method: the convection zones mixed fully (after the structure converged).
    mixing_coefficients : Stage method: the diffusion coefficients by interface, which other mixing processes add
        to (default: none).
    mixing_coefficients_before_burning : Stage method: the same for mixing that is to come before the step's burning.

    Room for other convection and mixing (docs/design.md, Room to grow): the gradient's variant
    (Böhm-Vitense's MLT as in YREC, Cox and Giuli's form, Henyey's, Canuto-Mazzitelli's, a time-dependent model) is the
    family's, chosen by the class and its `data`, not by the signature: `point` takes the local state and the EOS's and
    opacity's derivatives, and returns the gradient, its derivatives (the solver's Jacobian), and the velocity. Mixing
    enters as diffusion coefficients (`mixing_coefficients`), which overshoot variants, semiconvection, thermohaline
    mixing, and rotation can each add to (pyrec.mixing.diffuse applies them); YREC's default mixes the zones instantly
    instead (MIX, MIXCZ) and adds none. Narrower for now, because the translated code's chains call it so: `point`
    takes no composition gradient (thermohaline, Ledoux), no previous velocity or time step (time-dependent
    convection), and its 24 inputs are tpgrad's.

    """

    NAME = 'convection'
    ROUTINES = ('tpgrad', 'convec', 'oversh', 'sconvec', 'mix', 'mixcz')
    _evaluators: dict = {}

    @staticmethod
    def point(log_temperature, temperature, log_pressure, pressure, density, log_radius, log_mass, luminosity, kappa,
              dlnrho_dlnt, dlnrho_dlnp, dlnkappa_dlnt, dlnkappa_dlnrho, cp, nabla_ad, d2lnrho_dlnt2,
              d2lnrho_dlnt_dlnp, dnabla_ad_dlnt, dnabla_ad_dlnp, dnabla_dlnt, dnabla_dlnp, dnabla_dlnr, dcp_dlnt,
              dcp_dlnp, want_derivatives, distortion_fp, distortion_ft, mixing_length, overshoot_point, data):
        raise NotImplementedError('ConvectionBase.point: the family\'s hot path')

    @property
    def kernel(self):
        return type(self).point

    @property
    def is_compiled(self) -> bool:
        from pyrec.support.gen import is_compiled
        return is_compiled(type(self).point)

    def kernel_args(self) -> tuple:
        return ()

    def serves(self) -> bool:
        return True

    def plain(self, *args, overshoot_point: int | None = None):
        """One point from Python, with YREC's tpgrad arguments and results (33 in, 7 out); overshoot_point, when
        given, is the shell index for the overshoot test (else the caller set it where the family reads it)."""
        raise NotImplementedError

    def __call__(self, want_derivatives: bool = True, distortion_fp=1.0, distortion_ft=1.0, mixing_length=1.0,
                 overshoot_point=-1,
                 log_teff: float = 0.0, **inputs) -> ConvectionResult:
        """The gradient at each point, on arrays (no model needed).

        Parameters
        ----------
        want_derivatives : bool
            Whether the gradient's derivatives are wanted (YREC's LDERIV).
        distortion_fp, distortion_ft, mixing_length, overshoot_point : array_like
            Broadcast with the inputs (overshoot_point an integer, -1 for none).
        log_teff : float
            log10 Teff, read only with spots (SPOTF).
        **inputs : array_like of float64
            CONVECTION_INPUTS by name (dnabla_dlnt, dnabla_dlnp, dnabla_dlnr, as passed in, default to 0),
            broadcast together.

        Returns
        -------
        ConvectionResult
            NaN where neither `point` nor `plain` serves the point.

        """
        names = CONVECTION_INPUTS
        unknown = set(inputs) - set(names)
        if unknown:
            raise TypeError(f'{type(self).__name__}(): unknown inputs {sorted(unknown)}')
        vals = [inputs.get(n, 0.0) for n in names] + [distortion_fp, distortion_ft, mixing_length, overshoot_point]
        arrs = np.broadcast_arrays(*(np.asarray(v) for v in vals))
        shape = arrs[0].shape
        flat = [np.ascontiguousarray(a).ravel() for a in arrs]
        v = np.ascontiguousarray(np.stack([a.astype(np.float64) for a in flat[:24]]))
        fp, ft, cm = (a.astype(np.float64) for a in flat[24:27])
        iov = flat[27].astype(np.int64)
        n = v.shape[1]
        out = np.full((7, n), np.nan)
        status = np.zeros(n, dtype=np.int64)
        if self.serves():
            data = self.kernel_args()
            if 'teffl' in getattr(data, '_fields', ()):          # the spots read log Teff from the data
                data = data._replace(teffl=float(log_teff))
            if self.is_compiled:
                f = self._evaluators.get(type(self).point)
                if f is None:
                    from pyrec.support.gen import make_chain
                    f = self._evaluators[type(self).point] = make_chain(_convection_grid_body,
                                                                        {'cvk': type(self).point})
                f(v, bool(want_derivatives), fp, ft, cm, iov, data, out, status)
            else:
                self.warn_if_plain()
                _convection_grid_body(type(self).point, v, bool(want_derivatives), fp, ft, cm, iov, data, out, status)
        else:
            status[:] = 1
        for i in np.flatnonzero(status != 0):
            try:
                r = self.plain(*v[:14, i].tolist(), 0.0, 0.0, float(v[14, i]), *v[15:24, i].tolist(), 0.0,
                               bool(want_derivatives), False, float(fp[i]), float(ft[i]), float(log_teff), float(cm[i]),
                               overshoot_point=int(iov[i]))
            except (NotImplementedError, SystemExit, ArithmeticError):
                out[:, i] = np.nan                       # neither the kernel nor the plain code serves the point
                continue
            out[0:6, i] = r[0:6]
            out[6, i] = 1.0 if r[6] else 0.0
        res = [o.reshape(shape) for o in out]
        res[6] = res[6] == 1.0
        return ConvectionResult(*res, status.reshape(shape))

    def mixing_flags(self, state: State, level: int, out: np.ndarray | None = None) -> np.ndarray:
        """The convection flags used for mixing over the step (MIX's LCC): the true flags, or with deep mixing
        everything out to a mass fraction. out: the array (None: the family's own); returns it."""

        raise NotImplementedError('ConvectionBase.mixing_flags: to wrap the translated mix_flags')

    def zones(self, state: State, flags: np.ndarray | None = None, out=None):
        """Find the convective and mixed zones (with overshoot).

        With flags and out None (the zones stage): in place on State (mixed_zones, radiative_zones, the counts,
        core_shell, envelope_base_shell), returning None. Otherwise (pyrec.mixing.advance_composition): from the flags
        (None: state.convective) into out's arrays (pyrec.mixing.Zones), returning the zones."""

        raise NotImplementedError('ConvectionBase.zones: to wrap the translated convec, oversh')

    def semiconvection(self, state: State, zones, timestep: float, level: int):
        """Semiconvection over the step (MIX's, after burning): returns the zones, merged where it mixes."""

        raise NotImplementedError('ConvectionBase.semiconvection: to wrap the translated sconvec')

    def mix_zones_mean(self, state: State, zones, level: int) -> None:
        """Mix each mixed zone to its mass-weighted mean, in place (MIX's, after burning and semiconvection)."""

        raise NotImplementedError('ConvectionBase.mix_zones_mean: to wrap the translated mix_zones_mean')

    def deep_mixing(self, level: int) -> bool:
        """Whether the zones are found again with the true flags after mixing (MIX's deep mixing)."""

        raise NotImplementedError('ConvectionBase.deep_mixing')

    def mix_zones(self, state: State) -> None:
        """Mix the convection zones fully, in place (after the structure converged; YREC's MIXCZ)."""

        raise NotImplementedError('ConvectionBase.mix_zones: to wrap the translated mixcz')

    def mixing_coefficients(self, state: State, timestep: float, out: np.ndarray) -> None:
        """Add this family's diffusion coefficients (cm^2 s^-1) to out, by interface (out[j] between shells j and
        j + 1; shape (jmax + 1,)), so that several mixing processes add to one array, which pyrec.mixing.diffuse
        applies after the zones are mixed (advance_composition). Default: nothing, since YREC mixes the zones
        instantly (MIX, MIXCZ); pyrec.physics.overshoot.ExponentialOvershoot adds MIST's overshoot."""

    # The parts of a step in which mixing before the burning and the burning alternate (pyrec.mixing).
    mixing_substeps = 1

    def mixing_coefficients_before_burning(self, state: State, timestep: float, out: np.ndarray) -> None:
        """A hook: as `mixing_coefficients`, for mixing applied to the start-of-step composition before it burns: the
        choice for mixing that carries fuel into shells where it burns within a step, whose abundance at the step's
        end is then the burned-down one that the energy rate needs (pyrec.physics.thermohaline). Default: nothing."""


class DiffusionBase(Family):
    """Microscopic diffusion and gravitational settling.

    Open to other treatments (docs/design.md, Room to grow): the stage takes the State whole and an optional `mixing`
    array of diffusion coefficients by interface (cm^2 s^-1), which other mixing (rotational, thermohaline, overshoot as
    diffusion) can add to; `coefficients(state)` gives the family's own, so that a combined mixing family can sum them.
    YREC's default settles with its own coefficients only (mixing must be None).
    """

    NAME = 'diffusion'
    ROUTINES = ('microdiff', 'grsett')

    def __call__(self, state: State, start: State, timestep: float, mixing: np.ndarray | None = None,
                 flags: np.ndarray | None = None, envelope_base_shell: int | None = None) -> None:
        """Settle (and diffuse) the composition over the step, in place (MIX's settling, between mixing and the
        clean-up), when state.settling_on (which the family may switch off).

        Parameters
        ----------
        state : State
            Its composition is changed in place.
        start : State
            The start of the step.
        timestep : float
            s.
        mixing : np.ndarray of float64, shape (JSON + 1,), optional
            Extra diffusion coefficients by interface, cm^2 s^-1, added to the family's own.
        flags : np.ndarray of bool, shape (JSON + 1,), optional
            The convection flags used for mixing over the step (the convection's mixing_flags; YREC's LCC).
        envelope_base_shell : int, optional
            The surface convection zone's base from the zones found before mixing (YREC: MIX's first CONVEC).

        """
        return super().__call__(state, start, timestep)

    def coefficients(self, state: State) -> np.ndarray | None:
        """The family's diffusion coefficients by interface, cm^2 s^-1 (None where it does not expose them)."""
        return None


class RotationBase(Family):
    """Transport of angular momentum, rotational mixing, and the distortion terms.

    Open to other treatments (docs/design.md, Room to grow): the stage takes the State whole; the angular-momentum loss
    at the surface (`torque`) and the mixing it causes (`mixing_coefficients`, diffusion coefficients other families can
    add to) are separate methods, so that a family can change transport, loss, or mixing alone. YREC's default (GETW)
    does the three together in one routine, so its stage is one call and the two methods are not exposed
    (NotImplementedError).
    """

    NAME = 'rotation'
    ROUTINES = ('getrot', 'getw', 'seculr', 'rotmix', 'vcirc', 'wind', 'mwind', 'cowind', 'mcowind')

    def __call__(self, state: State, start: State, timestep: float) -> None:
        """Evolve Omega and j over the step (transport and surface loss), mix, and update the distortion terms, in
        place (inside the structure stage, in its structure-rotation iteration).

        Parameters
        ----------
        state : State
            omega, specific_angular_momentum, composition, distortion_fp, ... changed in place.
        start : State
            The start of the step.
        timestep : float
            s.

        """
        return super().__call__(state, start, timestep)

    def torque(self, state: State) -> float:
        """The angular-momentum loss rate at the surface, g cm^2 s^-2 (a wind or disk law)."""
        raise NotImplementedError(f'{type(self).__name__}.torque')

    def mixing_coefficients(self, state: State) -> np.ndarray:
        """The rotational mixing's diffusion coefficients by interface, cm^2 s^-1 (for the composition)."""
        raise NotImplementedError(f'{type(self).__name__}.mixing_coefficients')


class MassLossBase(Family):
    """Mass loss and accretion (accretion is mass loss with the other sign); the magnetized wind's torque is the
    rotation family's.

    Open to other recipes (docs/design.md, Room to grow): `rate(state)` is the signed mass change rate (negative for
    winds, positive for accretion), and the stage applies it; the recipe is the family's, not the base's (Reimers, a
    scaled solar wind, a constant rate, accretion with its own composition). YREC's default (MASSLOSS) chooses the
    recipe and applies it in one routine, so its `rate` is not exposed (NotImplementedError).
    """

    NAME = 'mass_loss'
    ROUTINES = ('massloss', 'mdot')

    def __call__(self, state: State, timestep: float) -> float:
        """Change the star's mass over the step, in place (stage 3).

        Parameters
        ----------
        state : State
            mass, log_total_mass, the outer shells (and their composition, for accretion), and envelope_fit_mass
            changed in place.
        timestep : float
            s; YREC's MASSLOSS may shorten it (not yet decided: returned, or a State field).

        Returns
        -------
        float
            The time step after mass loss, s.

        """
        return super().__call__(state, timestep)

    def rate(self, state: State) -> float:
        """The signed mass change rate, g s^-1 (negative: loss; positive: accretion)."""
        raise NotImplementedError(f'{type(self).__name__}.rate')


@dataclass
class Physics:
    """The eight physics families. Each attribute a Family, or any callable with its signature.

    Attributes
    ----------
    eos, opacity, atmosphere, network, convection, diffusion, rotation, mass_loss : Family
        Default: each base class (whose methods raise NotImplementedError); Physics.yrec() gives YREC's defaults.

    Methods
    -------
    yrec : YREC's physics, the eight defaults.
    families : The families by name.

    """

    eos: EOSBase = field(default_factory=EOSBase)
    opacity: OpacityBase = field(default_factory=OpacityBase)
    atmosphere: AtmosphereBase = field(default_factory=AtmosphereBase)
    network: NetworkBase = field(default_factory=NetworkBase)
    convection: ConvectionBase = field(default_factory=ConvectionBase)
    diffusion: DiffusionBase = field(default_factory=DiffusionBase)
    rotation: RotationBase = field(default_factory=RotationBase)
    mass_loss: MassLossBase = field(default_factory=MassLossBase)

    @classmethod
    def yrec(cls) -> Physics:
        """YREC's physics: the defaults EOS, Opacity, Atmosphere, Network, Convection, Diffusion, Rotation,
        MassLoss (they import the translated routines)."""

        from pyrec.physics.atmosphere import Atmosphere
        from pyrec.physics.convection import Convection
        from pyrec.physics.diffusion import Diffusion
        from pyrec.physics.eos import EOS
        from pyrec.physics.mass_loss import MassLoss
        from pyrec.physics.network import Network
        from pyrec.physics.opacity import Opacity
        from pyrec.physics.rotation import Rotation
        return cls(eos=EOS(), opacity=Opacity(), atmosphere=Atmosphere(), network=Network(), convection=Convection(),
                   diffusion=Diffusion(), rotation=Rotation(), mass_loss=MassLoss())

    def families(self) -> dict[str, Family]:
        """The families by name, in the attributes' order."""

        return dict(vars(self))


# YREC's defaults, one module each in this folder, are loaded by their class names on first use
# (`from pyrec.physics import EOS`), so that importing the base classes does not import YREC's routines.
_DEFAULTS = {"EOS": "eos", "Opacity": "opacity", "Atmosphere": "atmosphere", "Network": "network",
             "Convection": "convection", "Diffusion": "diffusion", "Rotation": "rotation", "MassLoss": "mass_loss"}


def __getattr__(name):
    if name in _DEFAULTS:
        import importlib
        return getattr(importlib.import_module(f"pyrec.physics.{_DEFAULTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
