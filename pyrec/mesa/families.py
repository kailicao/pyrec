"""pyrec's families that take one ingredient of the physics from MESA (the wrappers of pyrec.mesa), for runs that
plug MESA's defaults into YREC's physics one at a time.

MesaOpacity's compiled `point` calls MESA's kap (shim_kap.f90) through ctypes, which Numba compiles to a direct call:
MESA's eos and kap at each point, about 20 microseconds on OSC's Cardinal. Numba does not cache a function that
calls a ctypes function (its address belongs to the process), so a run with a MESA family compiles its chains anew
in each process. MESA is set up in the process that installs the family (`kernel_args`), with the family's
settings, once per process.

Classes
-------
MesaOpacity : MESA's opacity (radiative and conductive, kap_get), in place of YREC's.
MesaEOS : MESA's equation of state (eosPT_get), in place of YREC's.
MesaScreening : MESA's screening (Chugunov et al. 2007 by default) in place of YREC's on reactions 1-7, with
    tabulated factors on their rates optionally (pyrec.physics.rates.TabulatedRates).

"""

from __future__ import annotations

import ctypes
import math
from typing import ClassVar

import numpy as np

from pyrec._translated.convection import mix as _mix
from pyrec._translated.network import engeb as _engeb
from pyrec._translated.network.engeb import SP_1EM12
from pyrec.domain import Domain
from pyrec.mesa import SPECIES, eos, kap, library, setup
from pyrec.physics import EOSBase, OpacityBase
from pyrec.physics.eos import EOS
from pyrec.physics.network import Network
from pyrec.physics.rates import TabulatedRates, _scale
from pyrec.support import accel
from pyrec.support.hook import PointFailure

_P = ctypes.POINTER(ctypes.c_double)
_yrec_point = EOS.point             # YREC's EOS kernel, by a module-level name (the chains copy the globals)
_default_point = Network.point       # YREC's network kernel, likewise


def _function(name: str, argtypes: list):
    f = getattr(library(), name)
    f.argtypes = argtypes
    f.restype = None
    return f


try:
    _kap_get = _function('pyrec_mesa_kap_get', [ctypes.c_double, ctypes.c_double, _P, _P, _P, _P,
                                                ctypes.POINTER(ctypes.c_int)])
    _eos_pt = _function('pyrec_mesa_eos_pt', [ctypes.c_double, ctypes.c_double, _P, _P, _P, _P, _P, _P, _P,
                                              ctypes.POINTER(ctypes.c_int)])
    _screen = _function('pyrec_mesa_screen', [ctypes.c_double] * 5 + [ctypes.c_int, _P, _P, _P, _P, ctypes.c_int,
                                                                      _P, _P, _P, ctypes.POINTER(ctypes.c_int)])
    library().pyrec_mesa_crad.restype = ctypes.c_double
    _CRAD = float(library().pyrec_mesa_crad())
except RuntimeError:          # no library: the families raise when they are made (their __init__)
    _kap_get = _eos_pt = _screen = None
    _CRAD = 0.0

# MESA's basic results used here (eos_def's i_* less one).
_I_ETA, _I_GRAD_AD, _I_CHI_RHO, _I_CHI_T, _I_CP, _I_LNFREE_E = 5, 6, 7, 8, 9, 4
# The species' mass numbers (pyrec.mesa.SPECIES), for the ions per unit mass.
_MASS_NUMBER = np.array([1.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0])


@accel.njit(inline="always", _nrt=False)
def _species(composition, xa):
    """pyrec.mesa.species_fractions, into xa (compiled)."""
    xc = composition[5] + composition[6]
    xn = composition[7] + composition[8]
    xo = composition[9] + composition[10] + composition[11]
    xa[0] = composition[1]
    xa[1] = composition[4]
    xa[2] = composition[2]
    xa[3] = xc
    xa[4] = xn
    xa[5] = xo
    xa[6] = 0.0
    xa[7] = max(composition[3] - xc - xn - xo, 0.0)
    s = 0.0
    for i in range(8):
        s += xa[i]
    for i in range(8):
        xa[i] /= s


class MesaOpacity(OpacityBase):
    """MESA's opacity in place of YREC's: kap_get, radiative and conductive (MESA's electron conduction on by
    default), with the free electrons and the degeneracy from MESA's eos at the point, on the point's composition
    mapped onto MESA's eight species (pyrec.mesa.species_fractions). It serves every point; one where MESA's kap fails
    gives NaN, and in the interior the step is then retried with half its length.

    Parameters
    ----------
    **settings
        pyrec.mesa.kap.init's: kap_file_prefix, kap_lowT_prefix, aesopus_filename, zbase, use_type2, and other
        controls of MESA's &kap namelist; MESA's defaults for the rest (Type 2 off).

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("getopac.f:getopac",), "plain": ("getopac.f:getopac",)}

    def __init__(self, **settings):
        super().__init__()
        if _kap_get is None:
            library()                    # raises with how to build the library
        self.settings = dict(settings)

    def domain(self) -> Domain:
        """The mixture alone, as `kap_file_prefix` names it (MESA's default is GS98): MESA blends its tables with
        formulas beyond them."""

        prefix = self.settings.get('kap_file_prefix', 'gs98')
        named = {'gn93': 'GN93', 'gs98': 'GS98', 'a09': 'AGSS09'}
        return Domain(mixture=next((mixture for part, mixture in named.items() if part in prefix), ''))

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        xa, out, err = data
        _species(composition, xa)
        _kap_get(log_density, log_temperature, xa.ctypes, out[0:].ctypes, out[1:].ctypes, out[2:].ctypes,
                 err.ctypes)
        if err[0] != 0 or not out[0] > 0.0:
            return np.nan, np.nan, np.nan, np.nan, 1
        return out[0], np.log10(out[0]), out[1], out[2], 0

    def kernel_args(self) -> tuple:
        kap.init(**self.settings)
        return (np.zeros(len(SPECIES)), np.zeros(3), np.zeros(1, dtype=np.int32))

    def plain(self, log_density, log_temperature, x, z, composition, ionization):
        """`point`'s first four values (the compiled kernel, so that the two agree to the last bit)."""
        r = type(self).point(float(log_density), float(log_temperature), float(x), float(z),
                             np.ascontiguousarray(composition, dtype=np.float64), ionization, self.kernel_args())
        return tuple(float(v) for v in r[:4])


class MesaEOS(EOSBase):
    """MESA's equation of state in place of YREC's: eosPT_get at the point's gas pressure (P less MESA's radiation
    pressure, a T^4 / 3) and T, on the point's composition mapped onto MESA's eight species
    (pyrec.mesa.species_fractions), with MESA's default controls (or an inlist's). It replaces YREC's whole result,
    as YREC's OPAL 2006 table does where it covers a point (oeqos06.f), and serves every point:

    - QDP = 1 / chi_rho and QDT = -chi_T / chi_rho (MESA's chi_rho, chi_T, of the total pressure), QCP = MESA's c_P,
      DELA = MESA's grad_ad, ETA = MESA's eta;
    - BETA = P_gas / P, BETAI = 1 / BETA, BETA14 = 4 (1 - BETA) / BETA (eqstat2.f's), RMU = P_gas / (rho T);
    - AMU = the ions per unit mass (sum of X_i / A_i over the species, in units of the atomic mass unit), EMU = MESA's
      free electrons per nucleon (exp(lnfree_e));
    - with `want_derivatives`, the second derivatives as YREC defines them (eqrelv.f): QDTT, QDTP the derivatives of
      QDT in ln T at constant P and in ln P at constant T, QCPT, QCPP and QAT, QAP those of ln c_P and ln grad_ad,
      from MESA's partial derivatives in ln rho and ln T (d/dlnT|_P = d/dlnT|_rho + QDT d/dlnrho|_T,
      d/dlnP|_T = QDP d/dlnrho|_T); without, zeros, as YREC's.

    The ionization fractions (FXION) are YREC's: MESA does not give its H+, He+, He++ fractions, and YREC's
    conductive opacity weighs hydrogen and helium by them (condopacpint.f), so YREC's EOS is called first at each
    point for them (and for its Saha guess), its result otherwise unused. Left as they came, the fractions were those
    of whatever point YREC's EOS last served, and the solar case at 4.57 Gyr came out 0.08 dex brighter than with
    YREC's EOS; with them, MESA's EOS changes it by about 0.003 dex at 0.1 Gyr (Dec 17, 2026). The Saha counter and the
    tables' search guesses are left as they come. A point MESA's eos cannot serve (P at or below the radiation
    pressure, or MESA's ierr) gives NaN, and the step is retried with half
    its length.

    Parameters
    ----------
    inlist : str, optional
        An inlist file with MESA's &eos namelist (pyrec.mesa.eos.init); '' for MESA's defaults. MESA's eos takes one
        setup a process, which MesaOpacity's kap shares: With an inlist, MesaEOS must set it up first, or the call
        raises.

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("eqstat2.f:eqstat2",), "update_hints": (),
                                                   "plain": ("eqstat.f:eqstat",)}

    def __init__(self, inlist: str = ''):
        super().__init__()
        if _eos_pt is None:
            library()                    # raises with how to build the library
        self.inlist = inlist
        self._yrec = EOS()               # for the ionization fractions (above)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt, dlnrho_dlnp,
              cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x, debye_y, debye_z,
              scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, data):
        yrec_data, xa, out, res, d_dlnd, d_dlnt, err, crad = data
        _yrec_point(log_temperature, log_pressure, log_density, x, z, composition, ionization, dlnrho_dlnt,
                    dlnrho_dlnp, cp, nabla_ad, want_derivatives, in_atmosphere, saha_iterations, debye_x, debye_y,
                    debye_z, scv_stencil_t, scv_stencil_p, opal_k3, opal_l2, saha_guess, yrec_data)
        nan = np.nan
        t = 10.0 ** log_temperature
        p = 10.0 ** log_pressure
        prad = crad * ((t * t) * (t * t)) / 3.0
        err[0] = 1
        if p > prad:
            _species(composition, xa)
            _eos_pt(np.log10(p - prad), log_temperature, xa.ctypes, out[0:].ctypes, out[1:].ctypes,
                    out[2:].ctypes, res.ctypes, d_dlnd.ctypes, d_dlnt.ctypes, err.ctypes)
        if err[0] != 0:
            return (t, p, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan,
                    nan, saha_iterations, scv_stencil_t, scv_stencil_p, 0, 0, 0.0, 0.0)
        dl = out[0]
        d = 10.0 ** dl
        beta = (p - prad) / p
        ions = 0.0
        for i in range(xa.shape[0]):
            ions += xa[i] / _MASS_NUMBER[i]
        chr_ = res[_I_CHI_RHO]
        cht = res[_I_CHI_T]
        qdp = 1.0 / chr_
        qdt = -cht / chr_
        qcp = res[_I_CP]
        dela = res[_I_GRAD_AD]
        qdtt = 0.0
        qdtp = 0.0
        qat = 0.0
        qap = 0.0
        qcpt = 0.0
        qcpp = 0.0
        if want_derivatives:
            # QDT's derivatives in ln rho and ln T, from chi_rho's and chi_T's.
            dqdt_d = (-d_dlnd[_I_CHI_T] + cht * d_dlnd[_I_CHI_RHO] / chr_) / chr_
            dqdt_t = (-d_dlnt[_I_CHI_T] + cht * d_dlnt[_I_CHI_RHO] / chr_) / chr_
            qdtt = dqdt_t + qdt * dqdt_d
            qdtp = qdp * dqdt_d
            qcpt = (d_dlnt[_I_CP] + qdt * d_dlnd[_I_CP]) / qcp
            qcpp = qdp * d_dlnd[_I_CP] / qcp
            qat = (d_dlnt[_I_GRAD_AD] + qdt * d_dlnd[_I_GRAD_AD]) / dela
            qap = qdp * d_dlnd[_I_GRAD_AD] / dela
        return (t, p, dl, d, beta, 1.0 / beta, 4.0 * (1.0 - beta) / beta, beta * p / (d * t), ions,
                np.exp(res[_I_LNFREE_E]), res[_I_ETA], qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp,
                saha_iterations, scv_stencil_t, scv_stencil_p, 0, 0, 0.0, 0.0)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def update_hints(result, hints, data):
        """No search guesses: they stay as they are."""
        pass

    def check_mixture(self) -> None:
        self._yrec.check_mixture()

    def kernel_args(self) -> tuple:
        eos.init(self.inlist)
        n = len(eos.result_names())
        return (self._yrec.kernel_args(), np.zeros(len(SPECIES), dtype=np.float64), np.zeros(3, dtype=np.float64),
                np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64),
                np.zeros(1, dtype=np.int32), _CRAD)

    def plain(self, tl, t, pl, p, dl, d, x, z, beta, betai, beta14, fxion, rmu, amu, emu, eta, qdt, qdp, qcp, dela,
              qdtt, qdtp, qat, qap, qcpt, qcpp, lderiv, latmo, ksaha):
        """eqstat's 29 arguments and 22 returns (pyrec._translated.eos.eqstat.eqstat), from `point` on the composition
        the envelope's chain takes: the model's surface species, with X, 1 - X - Z, and Z the call's
        (hook.envelope_composition). The calls that reach it are the envelope's integration's, the output's, and the
        few interior points the chains hand back (120 in the solar case's first 32 models), whose own CNO eqstat's
        arguments do not carry; without lderiv, qdtt ... qcpp come back as passed in, as eqstat's do.

        """

        from pyrec.support import hook
        comp = hook.envelope_composition(float(x), float(z))
        r = type(self).point(float(tl), float(pl), float(dl), float(x), float(z), comp, fxion, float(qdt), float(qdp),
                             float(qcp), float(dela), bool(lderiv), bool(latmo), int(ksaha), 0.0, 0.0, 0.0, 0, 0, 0,
                             0, np.zeros(3), self.kernel_args())
        second = tuple(float(v) for v in r[15:21]) if lderiv else (qdtt, qdtp, qat, qap, qcpt, qcpp)
        return tuple(float(v) for v in r[:15]) + second + (int(ksaha),)


# YREC's reactions 1-7 (pyrec.physics.rates.REACTIONS): the two nuclei's charges and mass numbers, for MESA.
_SCREEN_Z1 = np.array([1.0, 2.0, 2.0, 6.0, 6.0, 7.0, 8.0])
_SCREEN_A1 = np.array([1.0, 3.0, 3.0, 12.0, 13.0, 14.0, 16.0])
_SCREEN_Z2 = np.array([1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0])
_SCREEN_A2 = np.array([1.0, 3.0, 4.0, 1.0, 1.0, 1.0, 1.0])
_SCREENING_MODES = {'chugunov': 0, 'extended': 1, 'salpeter': 2}     # pyrec_mesa_screen's modes
_N_SCREENED = 7                      # reactions 1-7
_LN10 = math.log(10.0)


def _screen_work() -> tuple:
    """The arrays _screen_ratios works in.

    Returns
    -------
    tuple
        xfrac, utot, dscr, dsct (engeb's layout, 14 each), MESA's ln f and its two slopes (7 each), MESA's ierr
        (int32, 1), the nuclei (four arrays of 7), and the results: ln f_MESA - U_YREC and the differences of the
        slopes in ln T and ln rho (8 each, [1..7]).

    """

    def f8(n: int) -> np.ndarray:
        return np.zeros(n, dtype=np.float64)

    return (f8(14), f8(14), f8(14), f8(14), f8(_N_SCREENED), f8(_N_SCREENED), f8(_N_SCREENED),
            np.zeros(1, dtype=np.int32), _SCREEN_Z1, _SCREEN_A1, _SCREEN_Z2, _SCREEN_A2, f8(_N_SCREENED + 1),
            f8(_N_SCREENED + 1), f8(_N_SCREENED + 1))


@accel.njit(inline="always", _nrt=False)
def _screen_ratios(dl: float, tl: float, x: float, y: float, xhe3: float, xc12: float, xc13: float, xn14: float,
                   xo16: float, xo18: float, xh2: float, cln: float, cc13: float, cc23: float, weakscreening: float,
                   mode: int, w: tuple) -> int:
    """MESA's screening against YREC's for reactions 1-7 at a point.

    w[12][i] = ln f_MESA - U_i, and w[13][i] and w[14][i] the differences of their derivatives in ln T and in ln rho.
    U_i, DSCT_i, and DSCR_i as engeb.f computes them (Fortran lines 507-533 and 618-710; RATES's the same, without
    deuterium: xh2 = 0); MESA's from the same composition sums (abar = 1 / AMU, zbar = EMU / AMU, z2bar = ZET / AMU),
    so that only the screening's formula changes. Returns MESA's ierr (0: done), also left in w[7][0].

    """

    xfrac, utot, dscr, dsct, lnf, lnf_t, lnf_d, err, z1, a1, z2, a2, ratio, slope_t, slope_d = w
    for i in range(14):
        xfrac[i] = 0.0
    xfrac[2] = x
    xfrac[3] = xh2
    xfrac[5] = xhe3
    xfrac[6] = y
    xfrac[7] = xc12
    xfrac[8] = xc13
    xfrac[9] = xn14
    xfrac[10] = xo16
    xfrac[11] = xo18
    amu, emu, xtr, zet = _engeb._engeb_comp_sums_nb(xfrac)
    rho = math.exp(cln * dl)
    t9 = math.exp(cln * (tl - 9.0))
    t9m1 = 1.0 / t9
    t9m32 = t9m1 * (1.0 / math.sqrt(t9))
    rwe = math.exp(cln * dl) * emu
    pfmc2 = 1.017677e-4 * rwe**cc23
    fprf = _engeb._engeb_fprf_nb(5.92986 * t9m1 * (math.sqrt(1.0 + pfmc2) - 1.0))
    xxl = 5.9426e-6 * t9m32 * math.sqrt(rho * amu)
    zcurl = math.sqrt((zet + fprf * emu) / amu)
    zbar = emu / amu
    _engeb._engeb_screen_nb(xxl * zcurl, xxl**cc23, xxl**0.86, xtr, amu, zbar, zcurl**0.58, zbar**0.28, zbar**cc13,
                            weakscreening, utot, dscr, dsct)
    _screen(math.exp(cln * tl), rho, 1.0 / amu, zbar, zet / amu, _N_SCREENED, z1.ctypes, a1.ctypes, z2.ctypes,
            a2.ctypes, mode, lnf.ctypes, lnf_t.ctypes, lnf_d.ctypes, err.ctypes)
    if err[0] != 0:
        return err[0]
    for i in range(1, _N_SCREENED + 1):
        ratio[i] = lnf[i - 1] - utot[i]
        slope_t[i] = lnf_t[i - 1] - dsct[i]
        slope_d[i] = lnf_d[i - 1] - dscr[i]
    return 0


@accel.njit(_nrt=False)
def _shell_ratios(hd: np.ndarray, ht: np.ndarray, hcomp: np.ndarray, m: int, tcut1: float, cln: float, cc13: float,
                  cc23: float, weakscreening: float, mode: int, w: tuple, table: np.ndarray) -> None:
    """log10 of MESA's screening over YREC's in each shell above TCUT(1), into table[k, i] (reaction k + 1, shell i),
    as RATES screens the burning's rates there: from the shell's density, temperature, and composition at the call.
    Stops at a failure of MESA's, its ierr left in w[7][0].

    """

    for i in range(1, m + 1):
        if ht[i] <= tcut1:
            break
        e = _screen_ratios(hd[i], ht[i], hcomp[1, i], hcomp[2, i], hcomp[4, i], hcomp[5, i], hcomp[6, i],
                           hcomp[7, i], hcomp[9, i], hcomp[11, i], 0.0, cln, cc13, cc23, weakscreening, mode, w)
        if e != 0:
            return
        for k in range(_N_SCREENED):
            table[k, i] = w[12][k + 1] / _LN10


class MesaScreening(TabulatedRates):
    """MESA's screening in place of YREC's on reactions 1-7 (the pp chain's and the CN cycle's proton captures).

    Each rate is multiplied by f_MESA / e^U, U YREC's screening exponent (weak screening below WEAKSCREENING, the
    suite's 30, so everywhere) and f_MESA MESA's screening factor by its `mode` (Chugunov et al. 2007, MESA's
    default), from the same composition sums. Optionally, tabulated factors on the rates too (TabulatedRates's), for a
    run with both MESA's rates and MESA's screening.

    In the energy generation, the factor goes into SSTANDARD at each point, and its slopes into d eps / d ln T and
    d eps / d ln rho (PET and PEP, sums of DG_i times the rates' slopes). In the burning, the factor in each shell
    multiplies the rates RATES stores (HR1-HR7), from the shell's density, temperature, and composition at the call,
    which RATES reads too (mix.set_shell_rate_factors). Not covered, as for TabulatedRates: the alpha captures and the
    triple-alpha reaction (8, 10-12), Be7's electron capture (SSTANDARD 15), which YREC does not screen, and Be7 + p
    (16), which YREC screens apart from reactions 1-7 and which keeps YREC's screening here; rotation's
    own burning (rotmix.f's call of RATES); the timestep's estimate of the burning (xtime.f's call of RATES); and the
    neutrino fluxes of main.f's output block.

    Parameters
    ----------
    factors : dict, optional
        As TabulatedRates's: reaction name -> log10 of the factor on YREC's rate, on `log_t`. None: no factors.
    log_t : array_like, optional
        The factors' log10 T (K); needed with `factors`.
    mode : str
        MESA's screening: 'chugunov' (default, MESA's), 'extended', or 'salpeter'.

    Attributes
    ----------
    mode : str
        MESA's screening, as given.

    Static Methods
    --------------
    point : engeb's kernel with MESA's screening (and the factors) on reactions 1-7.

    Methods
    -------
    kernel_args : TabulatedRates's arguments, with MESA set up, the mode, and the work arrays.
    shell_factors : log10 of each reaction's factor in each shell, from a state.
    burn : mix.f's burning with the shells' factors.
    plain : `point`'s 11 results, on the translated engeb module's saved scalars.

    """

    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"point": ("engeb.f:engeb",), "plain": ("engeb.f:engeb",),
                                                   "burn": ("mix.f:mix",)}

    def __init__(self, factors: dict | None = None, log_t: np.ndarray | None = None, mode: str = 'chugunov'):
        if _screen is None:
            library()                    # raises with how to build the library
        if mode not in _SCREENING_MODES:
            raise ValueError(f'mode {mode!r}: one of {sorted(_SCREENING_MODES)}')
        super().__init__(factors or {}, np.array([0.0, 1.0]) if log_t is None else log_t)
        if not factors:                  # no factors: a table of no rows, two-dimensional as the kernel types it
            self.tables = np.zeros((0, self.log_t.shape[0]), dtype=np.float64)
        self.mode = mode

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density: float, log_temperature: float, composition: np.ndarray, shell: int, rates: tuple,
              data: tuple) -> tuple:
        """engeb's kernel (Network.point) with SSTANDARD 1-7 times MESA's screening over YREC's (and the tabulated
        factors) at the point, and the factors' slopes added to PEP and PET: the 11 results and status (1: MESA's
        screening failed).

        """

        d, base, which, log_t, tables, slopes, mode, w = data
        c = composition
        j = shell
        burning = log_temperature > d.tcut[1]
        if burning:
            e = _screen_ratios(log_density, log_temperature, c[1, j], c[2, j], c[4, j], c[5, j], c[6, j], c[7, j],
                               c[9, j], c[11, j], c[12, j], d.cln, d.cc13, d.cc23, d.weakscreening, mode, w)
            if e != 0:
                return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 1)
            _scale(d.sstandard, base, which, log_t, tables, log_temperature, slopes)
            for i in range(1, _N_SCREENED + 1):
                tabulated = d.sstandard[i] if _listed(which, i) else base[i]
                d.sstandard[i] = tabulated * math.exp(w[12][i])
        r = _default_point(log_density, log_temperature, composition, shell, rates, d)
        if not burning or r[7] - r[10] <= SP_1EM12:          # SUM1 before the losses (ENU): engeb's derivatives are 0
            return r
        extra_t = 0.0
        extra_d = 0.0
        for i in range(1, _N_SCREENED + 1):
            extra_t += d.dg[i] * w[13][i]
            extra_d += d.dg[i] * w[14][i]
        for k in range(which.shape[0]):
            extra_t += d.dg[which[k]] * slopes[k]
        return (r[0], r[1], r[2], r[3], r[4], r[5] + extra_d, r[6] + extra_t, r[7], r[8], r[9], r[10], r[11])

    def kernel_args(self, saved: np.ndarray | None = None) -> tuple:
        """TabulatedRates's arguments, after MESA's setup, with the mode and the work arrays."""

        setup()
        return super().kernel_args(saved) + (_SCREENING_MODES[self.mode], _screen_work())

    def shell_factors(self, state: object) -> np.ndarray:
        """log10 of each reaction's factor (1-7: MESA's screening over YREC's, plus the tabulated factor) in each
        shell above TCUT(1), shape (7, shells + 1), from the state's density, temperature, and composition.

        """

        from pyrec._translated.io import constants_mod as c
        from pyrec._translated.io import nmlpar_mod as nml
        setup()                                  # MESA's constants, which Chugunov's screening reads
        table = np.zeros((_N_SCREENED, state.log_temperature.shape[0]), dtype=np.float64)
        w = _screen_work()
        _shell_ratios(state.log_density, state.log_temperature, state.composition, int(state.n_shells),
                      float(nml.tcut[1]), float(c.cln), float(c.cc13), float(c.cc23), float(nml.weakscreening),
                      _SCREENING_MODES[self.mode], w, table)
        if w[7][0] != 0:
            raise RuntimeError(f"MESA's screening failed (ierr {int(w[7][0])})")
        for k, i in enumerate(self.which):
            for j in range(1, int(state.n_shells) + 1):
                if state.log_temperature[j] <= nml.tcut[1]:
                    break
                table[i - 1, j] += _interp_log10(self.log_t, self.tables[k], float(state.log_temperature[j]))
        return table

    def burn(self, state: object, start: object, timestep: float, level: int = 1, zones: object = None) -> None:
        """mix.f's burning (Network.burn) with the shells' factors on HR1-HR7 (`shell_factors`)."""

        setup()
        _mix.set_shell_rate_factors(np.arange(1, _N_SCREENED + 1, dtype=np.int64), self.shell_factors(state))
        try:
            super(TabulatedRates, self).burn(state, start, timestep, level, zones)
        finally:
            _mix.set_rate_factors(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64),
                                  np.zeros((0, 0), dtype=np.float64))

    def plain(self, log_density: float, log_temperature: float, composition: np.ndarray, shell: int,
              rates: tuple) -> tuple:
        """`point`'s 11 results (the compiled kernel, on the translated engeb module's saved scalars); where MESA's
        screening fails, hook.PointFailure, which has the solver retry the step (and ends a run elsewhere)."""

        data = self.kernel_args()
        r = type(self).point(float(log_density), float(log_temperature), np.ascontiguousarray(composition),
                             int(shell), rates, data)
        self.kernel_args_out(data)
        if r[11] != 0:
            raise PointFailure(f"MESA's screening failed at log rho {log_density:.4f}, log T {log_temperature:.4f}")
        return tuple(r[:11])


@accel.njit(inline="always", _nrt=False)
def _listed(which: np.ndarray, i: int) -> bool:
    """Whether reaction i has a tabulated factor."""

    for k in range(which.shape[0]):
        if which[k] == i:
            return True
    return False


def _interp_log10(log_t: np.ndarray, table: np.ndarray, t: float) -> float:
    """TabulatedRates's factor (log10) at log T t: linear between the nodes, constant beyond."""

    return float(np.interp(t, log_t, table))
