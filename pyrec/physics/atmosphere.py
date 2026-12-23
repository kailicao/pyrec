"""The atmosphere family's default: YREC's atmosphere and envelope integration (envint.f, its integrands qatm.f and
qenv.f, the tables' surfp.f and alsurfp.f) and the outer boundary condition (surfbc.f), wrapping the translated
routines unchanged (the bit-for-bit rule: docs/design.md, Bit for bit).

stitch.f is split: its integration (the envelope and atmosphere integrated again at fixed output steps)
is this family's `envelope_profile`; its text lines and derived profiles are pyrec.output.

Names: the integrands keep YREC's calling convention (the chain's arrays and context), and the private chain bodies
YREC's names; NAMES maps the family's argument names to YREC's, per routine where qatm's and qenv's differ (X0, the
elements of Y).

Classes
-------
Atmosphere : The default: qatm's and qenv's kernels as the integrands; envint, surfbc wrapped.
GrayAtmosphere : The default with a gray T-tau relation of one's own (its Hopf function q(tau)).

Functions
---------
cons_in : The integrands' settings (the chain's `cons`), from the modules.
hopf_table : A Hopf function as the integrands' table.
eddington, krishna_swamy : YREC's two Hopf functions (KTTAU 0 and 1).

Constants
---------
NAMES : The family's names -> YREC's.

"""

from __future__ import annotations

import functools
import math
from typing import ClassVar

import numpy as np

from pyrec._translated.io import constants_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.atmosphere import qatm as _qatm
from pyrec._translated.atmosphere import qenv as _qenv
from pyrec.family import needs_setup
from pyrec.physics import AtmosphereBase
from pyrec.state import State

# The family's names -> YREC's (qatm.f, qenv.f, envint.f, surfbc.f), for the glossary.
NAMES = {
    # the integrands' arguments, per routine where qatm's and qenv's differ (X0 and Y's elements)
    "log_tau": "X0 (qatm)", "log_pressure": "Y(1) (qatm); X0 (qenv)", "log_mass_fraction": "Y(1) (qenv)",
    "log_temperature": "Y(2) (qenv)", "log_radius": "Y(3) (qenv)", "integrated": "Y", "slopes": "DYDX",
    "luminosity": "B", "distortion_fp": "FPL", "distortion_ft": "FTL", "log_g": "GL", "in_atmosphere": "LATMO",
    "want_derivatives": "LDERIV", "save_for_output": "LSAVE", "log_teff": "TEFFL", "x": "X", "z": "Z",
    # envint's and surfbc's
    "log_luminosity": "BL", "log_total_mass": "HSTOT", "mixing_length": "CMIXL", "expected_fit_log_pressure": "PLIM",
    "fit_point": "IE", "pulsation_output": "LPULPT",
    # kernel_args (cons_in): constants_mod's CLN, C4PIL, CGL, CLSUNL, CDELRL, CMIXL2, CMIXL3, CC13, CC23; comp_mod's
    # STOTAL; qenvmix_mod's CMIXLQ (envint's CMIXL); nmlpar_mod's KTTAU; atmos_mod's HRAS.
}


def cons_in() -> tuple:
    """The integrands' settings, the chain's `cons` (bsstep.Chain.open reads them at each open): the constants, the
    star's log M (STOTAL) and the mixing length envint relays (CMIXLQ), the T-tau relation (KTTAU, HRAS)."""
    return _qatm.cons_in()


@functools.cache
def _yrec_fields() -> dict[str, str]:
    """State's field names by YREC's name (worked out once a process: a stage method reads it at every step; read
    only)."""
    return {meta["yrec"]: name for name, meta in State.fields()}


def _deriv_grid_body(dk, which, start, x0, y1, y2, y3, b, fpl, ftl, gl, latmo, lderiv, teffl, x, z, cf, ci, ctx,
                     yw, dydx, out, stage):
    """The integrand at points start.. through dk (the chain's derivative, mmid._deriv_k as generated: `which` 0 the
    atmosphere's, 1 the envelope's): out[0:3, i] = dydx[1:4]; returns the index of the first point the kernel left to
    the plain code (stage[i] its stage), or the number of points. Compiled through gen.make_chain (dk bound)."""
    n = x0.shape[0]
    for i in range(start, n):
        yw[1] = y1[i]
        yw[2] = y2[i]
        yw[3] = y3[i]
        st = dk(which, x0[i], yw, dydx, b[i], fpl[i], ftl[i], gl[i], latmo, lderiv, False, teffl[i], x[i], z[i], cf,
                ci, ctx)
        stage[i] = st
        if st != 0:
            return i
        out[0, i] = dydx[1]
        out[1, i] = dydx[2]
        out[2, i] = dydx[3]
    return n


class Atmosphere(AtmosphereBase):
    """The star's outer layers: a gray atmosphere from a T-tau relation, or a table's pressure at the photosphere, then
    the envelope integrated inward to the interior's outermost shell. A run takes its two integrands and
    `envelope_profile` from here; the solver's boundary condition is still the translated SURFBC's, so overriding
    `boundary` changes no run.
    The site's page The families, section `atmosphere`, has the triangle of envelopes, the settings, the ways to
    change the boundary, and the known bugs."""

    # The integrands are the translated kernels themselves (qatm._qatm_k, qenv._qenv_k, unchanged): in the generated
    # chains they are bound to their generated copies, so that the EOS, the opacity, and the convection they call are
    # the installed families' (gen.make_chains). Their fallbacks (a path the kernels leave to the plain code) are the
    # translated qatm and qenv (`atmosphere_plain`, `envelope_plain`).

    # The translated routines (file.f:routine) each method wraps, for the generated tree and the site.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {
        "atmosphere_point": ("qatm.f:qatm",), "envelope_point": ("qenv.f:qenv",),
        "atmosphere_plain": ("qatm.f:qatm",), "envelope_plain": ("qenv.f:qenv",),
        "integrate": ("envint.f:envint",), "__call__": ("envint.f:envint",),
        "atmosphere_derivatives": ("qatm.f:qatm",), "envelope_derivatives": ("qenv.f:qenv",),
        "boundary": ("surfbc.f:surfbc",), "envelope_profile": ("stitch.f:stitch", "envint.f:envint")}

    atmosphere_point = staticmethod(_qatm._qatm_k)
    envelope_point = staticmethod(_qenv._qenv_k)
    atmosphere_plain = staticmethod(_qatm.qatm)
    envelope_plain = staticmethod(_qenv.qenv)
    _evaluators: dict = {}

    def kernel_args(self) -> tuple:
        return cons_in()

    # --- The integration ---

    def integrate(self, *args):
        """The translated envint, YREC's 23 arguments and 5 results (envint.envint's docstring)."""
        from pyrec._translated.atmosphere.envint import envint
        return envint(*args)

    def __call__(self, log_luminosity: float, log_teff: float, log_total_mass: float, x: float, z: float,
                 mixing_length: float, distortion_fp: float = 1.0, distortion_ft: float = 1.0,
                 expected_fit_log_pressure: float = 0.0, fit_point: int = 1) -> tuple[float, float, float]:
        """The fitting point's log P, log T, log r for a surface (L, Teff), with the run's settings and fitting mass
        (comp_mod's SENV) as the translated modules hold them: envint with LSBC, as surfbc calls it (b = L, the radius
        from L and Teff, log g from M and R). expected_fit_log_pressure is the expected log P at the fitting point
        (PLIM: the model's HP(M)); fit_point the triangle's entry written (1-3). See AtmosphereBase.__call__."""
        needs_setup(type(self).__name__)
        c = constants_mod
        b = math.exp(c.cln * log_luminosity)
        rl = 0.5 * (log_luminosity + c.clsunl - 4.0 * log_teff - c.c4pil - c.csigl)
        gl = c.cgl + log_total_mass - rl - rl
        ps = np.zeros(4)
        ts = np.zeros(4)
        rs = np.zeros(4)
        estore = np.zeros(5)
        self.integrate(b, distortion_fp, distortion_ft, gl, log_total_mass, fit_point, False, True,
                       expected_fit_log_pressure, rl, log_teff, x, z, estore, 0, 0, 0, 0, ps, rs, ts, False,
                       mixing_length)
        return float(ps[fit_point]), float(ts[fit_point]), float(rs[fit_point])

    # --- The integrands on arrays, without a model ---

    def _derivatives(self, which: int, x0, y1, y2, y3, luminosity, fpl, ftl, log_g, log_teff, x, z, lderiv: bool,
                     latmo: bool) -> np.ndarray:
        from pyrec.support import hook as families
        from pyrec._translated.atmosphere.bsstep import Chain
        if families.atmosphere() is not self:
            raise RuntimeError(f"{type(self).__name__}: evaluated through the installed chains; install it first "
                               "(pyrec.support.hook.install(atmosphere=...))")
        arrs = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64)
                                     for v in (x0, y1, y2, y3, luminosity, fpl, ftl, log_g, log_teff, x, z)))
        shape = arrs[0].shape
        x0, y1, y2, y3, b, fp, ft, gl, te, xx, zz = (np.ascontiguousarray(a).ravel() for a in arrs)
        n = x0.shape[0]
        out = np.full((3, n), np.nan)
        stage = np.zeros(n, dtype=np.int64)
        yw = np.zeros(4)
        dydx = np.zeros(4)
        dk = families.chains()._deriv_k
        f = self._evaluators.get(dk)
        if f is None:
            from pyrec.support.gen import is_compiled, make_chain
            if is_compiled(dk):
                f = make_chain(_deriv_grid_body, {"dk": dk})
            else:
                self.warn_if_plain()
                f = lambda *a: _deriv_grid_body(dk, *a)        # noqa: E731
            self._evaluators[dk] = f
        ch = Chain(which)
        try:
            i = 0
            while i < n:
                i = int(f(which, i, x0, y1, y2, y3, b, fp, ft, gl, bool(latmo), bool(lderiv), te, xx, zz, ch.cf,
                          ch.ci, ch.ctx, yw, dydx, out, stage))
                if i < n:
                    # The plain code from the kernel's stage, as bsstep.Chain.deriv does.
                    yw[1], yw[2], yw[3] = y1[i], y2[i], y3[i]
                    ch._finish(int(stage[i]), float(x0[i]), yw, dydx, float(b[i]), float(fp[i]), float(ft[i]),
                               float(gl[i]), bool(latmo), bool(lderiv), False, float(te[i]), float(xx[i]),
                               float(zz[i]))
                    out[:, i] = dydx[1:4]
                    i += 1
            ch._put(False)
        finally:
            ch.close()
        return out.reshape((3,) + shape), stage.reshape(shape)

    def atmosphere_derivatives(self, log_tau, log_pressure, log_teff, log_g, x, z, distortion_fp=1.0,
                               want_derivatives: bool = True, in_atmosphere: bool = True):
        """d log P / d log tau at each point (qatm), through the installed chain's derivative, without a model.

        Returns
        -------
        dlogp_dlogtau : np.ndarray of float64
            The inputs' broadcast shape.
        stage : np.ndarray of int64
            0 where the kernel did the point, else the stage it left to the plain code (qenv.STAGE_*).

        """
        out, stage = self._derivatives(0, log_tau, log_pressure, 0.0, 0.0, 0.0, distortion_fp, 1.0, log_g, log_teff,
                                       x, z, want_derivatives, in_atmosphere)
        return out[0], stage

    def envelope_derivatives(self, log_pressure, log_mass_fraction, log_temperature, log_radius, luminosity, log_teff,
                             x, z, distortion_fp=1.0, distortion_ft=1.0, want_derivatives: bool = True,
                             in_atmosphere: bool = True):
        """d log(m/M), d log T, d log r / d log P at each point (qenv), through the installed chain's derivative,
        without a model. log_mass_fraction is log10(m/M) (y[1]); luminosity in L_sun.

        Returns
        -------
        slopes : np.ndarray of float64, shape (3,) + the inputs' broadcast shape
        stage : np.ndarray of int64
            As atmosphere_derivatives'.

        """
        return self._derivatives(1, log_pressure, log_mass_fraction, log_temperature, log_radius, luminosity,
                                 distortion_fp, distortion_ft, 0.0, log_teff, x, z, want_derivatives, in_atmosphere)

    # --- Stage methods (thin wrappers of the translated routines on State's fields, driven by Model) ---

    def boundary(self, state: State, x: float, z: float, distortion_fp: float, distortion_ft: float,
                 expected_fit_log_pressure: float,
                 counters: tuple[int, int, int]) -> tuple[tuple[int, int, int], bool]:
        """surfbc on State, for use on its own (the solver calls the translated surfbc): the envelope
        triangle (state's envelope_triangle_*), its plane fit (envelope_fit_coefficients), and the flags, in place
        on State. counters = (KSAHA, KENV, KATM).

        Returns
        -------
        counters : (int, int, int)
        flipped : bool
            LFLP: whether an envelope was integrated again (after a flip, a new triangle, or a reset alike).

        """
        from pyrec._translated.atmosphere.surfbc import surfbc
        f = _yrec_fields()
        g = lambda y: getattr(state, f[y])                      # noqa: E731
        ksaha, kenv, katm = counters
        (ftri, istore, lnew, lreset, ksaha, kenv, katm, lflp) = surfbc(
            g("trit"), g("tril"), g("cfenv"), g("ps"), g("ts"), g("rs"), g("ftri"), g("istore"), g("estore"),
            g("lnew"), g("lreset"), ksaha, kenv, katm, g("hstot"), g("bl"), g("teffl"), x, z, distortion_fp,
            distortion_ft, False, expected_fit_log_pressure, g("lc"), g("m"), g("cmixl"))
        for y, v in (("ftri", ftri), ("istore", istore), ("lnew", lnew), ("lreset", lreset)):
            setattr(state, f[y], v)
        return (ksaha, kenv, katm), lflp

    def envelope_profile(self, log_luminosity: float, log_teff: float, log_total_mass: float, distortion_fp: float,
                         distortion_ft: float, x: float, z: float, expected_fit_log_pressure: float,
                         surface_convective: bool, mixing_length: float, pulsation_output: bool) -> None:
        """stitch's integration (stitch.f lines 140-189): the envelope and atmosphere integrated again at fixed
        output steps (envint without the boundary condition), into envstruct_mod's and atmstruct_mod's profiles,
        which pyrec.output writes. As in stitch.f, the namelist's steps (ATMBEG, ..., ENVMAX) are set to the
        output steps for the integration and restored after it (YREC's pull request #78)."""
        c = constants_mod
        nml = nmlpar_mod
        saved = (nml.atmbeg, nml.atmmin, nml.atmmax, nml.envbeg, nml.envmin, nml.envmax)
        # The output steps (Fortran lines 140-155).
        nml.atmbeg = nml.atmstp
        nml.atmmin = nml.atmstp
        nml.atmmax = nml.atmstp
        nml.envbeg = nml.envstp
        nml.envmin = nml.envstp
        nml.envmax = nml.envstp
        # The envelope's surface values, and the integration (Fortran lines 156-180).
        b = math.exp(c.cln * log_luminosity)
        rl = 0.5 * (log_luminosity + c.clsunl - 4.0 * log_teff - c.c4pil - c.csigl)
        gl = c.cgl + log_total_mass - rl - rl
        # Question (stitch.f's page): tests lc[m], where STARIN tests jenv == m.
        if surface_convective and nml.spotf != 0.0 and nml.spotx != 1.0:
            ateffl = log_teff - 0.25 * math.log10(nml.spotf * nml.spotx**4.0 + 1.0 - nml.spotf)
        else:
            ateffl = log_teff
        self.integrate(b, distortion_fp, distortion_ft, gl, log_total_mass, 0, True, False, expected_fit_log_pressure,
                       rl, ateffl, x, z, np.zeros(5), 0, 0, 0, 0, np.zeros(4), np.zeros(4), np.zeros(4),
                       pulsation_output, mixing_length)
        nml.atmbeg, nml.atmmin, nml.atmmax, nml.envbeg, nml.envmin, nml.envmax = saved


def eddington(tau):
    """Eddington's Hopf function, q = 2/3 (KTTAU = 0)."""
    return np.full(np.shape(tau), 2.0 / 3.0)


def krishna_swamy(tau):
    """Krishna Swamy's (1966, ApJ 145, 176), as qatm.f writes it (KTTAU = 1)."""
    tau = np.asarray(tau, dtype=np.float64)
    return 1.39 - 0.815 * np.exp(-2.54 * tau) - 0.025 * np.exp(-30.0 * tau)


def hopf_table(hopf, log_tau=None, log_tau_end: float | None = None) -> np.ndarray:
    """A Hopf function as the integrands' table (qatm.hopf_q's layout): q tabulated at the nodes `log_tau` (log10 tau,
    evenly spaced; default -10 to 3 by 0.001: Krishna Swamy's function to 2e-7), log10 tau at T = Teff (default:
    where tau + q(tau) = 4/3, by bisection on the table), and q(0).

    hopf : a callable q(tau) on arrays, or a number (a constant q).
    """
    grid = np.arange(-10.0, 3.0 + 1e-9, 0.001) if log_tau is None else np.asarray(log_tau, dtype=np.float64)
    step = (grid[-1] - grid[0]) / (grid.size - 1)
    if not np.allclose(np.diff(grid), step, rtol=1e-9, atol=0.0):
        raise ValueError('hopf_table: the nodes must be evenly spaced in log10 tau')
    fn = hopf if callable(hopf) else (lambda tau: np.full(np.shape(tau), float(hopf)))
    q = np.asarray(fn(10.0 ** grid), dtype=np.float64)
    q0 = float(np.asarray(fn(np.zeros(1)), dtype=np.float64)[0])
    table = np.concatenate(([grid[0], step, 0.0, q0], q))
    if log_tau_end is None:
        from pyrec._translated.atmosphere.qatm import hopf_q
        lo, hi = grid[0], grid[-1]
        if 10.0 ** lo + hopf_q(table, lo) > 4.0 / 3.0 or 10.0 ** hi + hopf_q(table, hi) < 4.0 / 3.0:
            raise ValueError('hopf_table: tau + q(tau) does not reach 4/3 inside the nodes')
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if 10.0 ** mid + hopf_q(table, mid) < 4.0 / 3.0:
                lo = mid
            else:
                hi = mid
        log_tau_end = 0.5 * (lo + hi)
    table[2] = log_tau_end
    return table


class GrayAtmosphere(Atmosphere):
    """YREC's atmosphere and envelope with a gray T-tau relation of one's own: T^4 = (3/4) Teff^4 (tau + q(tau)),
    q the Hopf function (Eddington's 2/3, Krishna Swamy's, a fit to a model atmosphere's), given as a function or a
    number and tabulated in log10 tau (hopf_table). The integrands are the default's (qatm's and qenv's kernels), which
    read the table from the chain's settings (`kernel_args`), and envint takes the atmosphere's start and end from it
    (q(0); tau where T = Teff), so the EOS, the opacity, and the convection stay the installed families'.

    It replaces the relation KTTAU 0 to 2 choose; with a model-atmosphere table (KTTAU 3 to 5), the table is used where
    it covers the surface and this relation elsewhere, as YREC's gray fallback. The .store header's ATM still names
    KTTAU's relation.

    Parameters
    ----------
    hopf : callable or float
        q(tau), on arrays of tau, or a constant.
    log_tau : array_like, optional
        The table's nodes in log10 tau, evenly spaced (default -10 to 3 by 0.001).
    log_tau_end : float, optional
        log10 tau where the atmosphere ends (T = Teff); default where tau + q(tau) = 4/3. (YREC writes Eddington's as
        -0.176091259, the 4/3 condition's -0.17609125905568124; pass YREC's for its run to the bit.)

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = Atmosphere.WRAPS

    def __init__(self, hopf=2.0 / 3.0, log_tau=None, log_tau_end: float | None = None):
        self.hopf = hopf_table(hopf, log_tau, log_tau_end)

    def kernel_args(self) -> tuple:
        return cons_in()[:-1] + (self.hopf,)

    def temperature(self, log_tau, log_teff):
        """log10 T at log10 tau for log10 Teff, the relation the integrand uses."""
        from pyrec._translated.atmosphere.qatm import hopf_q
        lt = np.asarray(log_tau, dtype=np.float64)
        q = np.vectorize(lambda v: hopf_q(self.hopf, float(v)))(lt)
        return log_teff - 0.031235 + 0.25 * np.log10(10.0 ** lt + q)
