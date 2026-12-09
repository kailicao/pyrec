"""Python version of oeqos06.f (YREC 7be4133): the interface to the 2006 OPAL equation of state (LLP, October 17,
2006).

Functions
---------
oeqos06_derivs : dln rho/dln P, dln rho/dln T, c_P, and nabla_ad from the OPAL quantities EOS(5..9).
oeqos06_beta : The radiation pressure fraction beta and its relatives, and rmu.
oeqos06 : From log T and log P, the density and the derivatives (the routine; its kernel's path when
    accel.USE_NUMBA, through `_oeqos06_fast`).

The utilities' kernels are `_<name>_nb`; the routine's EOS part is one kernel, `_oeqos06_nb` (rhoofp06's and
esac06's kernels; `_oeqos06_s` takes the module arrays from esac06's structure), which eqstat2's kernel calls
directly.
The kernels are compiled without Numba's reference counting (`_nrt=False`): They allocate nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured). `_oeqos06_s` too: It reads the arrays from esac06.eos_tuple().

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.eos import eos06misc_mod
from pyrec._translated.eos import esac06 as esac06_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.eos.esac06 import _esac06_nb, esac06
from pyrec._translated.eos.mu import mu
from pyrec._translated.eos.rhoofp06 import _rhoofp06_nb, rhoofp06

# The table's dimensions (unused here) (Fortran line 51).
MX, MV, NR, NT = 5, 10, 169, 197
IORDER = 9                 # All first and second order data (Fortran line 80).
IRAD = 1                   # Radiation added (Fortran line 83).
T6_MIN = 0.001870          # The table's range in T6 (Fortran line 89).
T6_MAX = 200.0
RHO_FAIL = -998.0          # rhoofp06 failed at or below this (its -999; Fortran line 95).
A_RAD3 = 2.521971383e-3    # a/3 in the units of T6 and P12 (Fortran line 118).


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def oeqos06_derivs(eos: np.ndarray) -> tuple[float, float, float, float]:
    """The derivatives from the OPAL quantities (Fortran lines 111–116).

    Parameters
    ----------
    eos : np.ndarray, shape: `(MV + 1,)`, dtype: ``float64``
        eos06misc_mod.eos: EOS(5) dE/dT6 at constant volume, EOS(6) dlog P/dlog rho at constant T6, EOS(7) dlog
        P/dlog T6 at constant rho, EOS(8) Gamma_1, EOS(9) Gamma_2/(Gamma_2 - 1).

    Returns
    -------
    qdp, qdt, qcp, dela : float
        dln rho/dln P at constant T, dln rho/dln T at constant P, c_P, and nabla_ad.

    """
    qdp = 1.0 / eos[6]
    qdt = -eos[7] / eos[6]
    qcp = 1.0e6 * eos[5] * eos[8] / eos[6]
    dela = 1.0 / eos[9]
    return qdp, qdt, qcp, dela


def oeqos06_beta(t: float, p: float, d: float, t6: float, p12: float) -> tuple[float, float, float, float]:
    """The radiation pressure fraction and the gas constant over mu (Fortran lines 118–121).

    Parameters
    ----------
    t, p, d : float
        T (K), P (dyn/cm^2), rho (g/cc).
    t6, p12 : float
        T in 10^6 K and P in 10^12 dyn/cm^2 (Mb).

    Returns
    -------
    beta14, beta, betai, rmu : float
        1 - beta = aT^4/3P, beta, 1/beta, and P beta/(rho T).

    """
    beta14 = (A_RAD3 * t6 * t6) * (t6 * t6 / p12)
    beta = 1.0 - beta14
    betai = 1.0 / beta
    rmu = p * beta / (d * t)
    return beta14, beta, betai, rmu


_oeqos06_derivs_nb = accel.njit(oeqos06_derivs, _nrt=False)
_oeqos06_beta_nb = accel.njit(oeqos06_beta, _nrt=False)


def oeqos06(t10: float, t: float, p10: float, p: float, d10: float, d: float, xc: float, z: float, beta: float,
            betai: float, beta14: float, rmu: float, amu: float, emu: float, qdt: float, qdp: float, qcp: float,
            dela: float) -> tuple[float, float, float, float, float, float, float, float, float, float,
                                  float, float, float, float, bool]:
    """From log T and log P, find the density in the 2006 OPAL tables (RHOOFP06, radiation included), the
    thermodynamic derivatives (ESAC06), the radiation pressure fraction, and the mean-molecular-weight terms (MU).

    Fails (alt1) outside T6_MIN <= T6 <= T6_MAX or where the table fails, so that the caller falls back on another
    equation of state.

    Translates: oeqos06.f#OEQOS06 (7be4133)

    Parameters
    ----------
    t10, p10 : float
        log10 T and log10 P.
    xc, z : float
        The composition: X and Z.
    t, p, d10, d, beta, betai, beta14, rmu, amu, emu, qdt, qdp, qcp, dela : float
        Set (passed in with any value; returned as passed where the Fortran leaves them).

    Returns
    -------
    t, p, d10, d, beta, betai, beta14, rmu, amu, emu, qdt, qdp, qcp, dela : float
        T and P unlogged, log rho and rho, beta = 1 - aT^4/3P, 1/beta and 1 - beta, the mean-molecular-weight
        terms, dln rho/dln T at constant P, dln rho/dln P at constant T, c_P, and nabla_ad.
    alt1 : bool
        True when the Fortran takes its alternate return (RETURN 1).

    """

    def out(alt1):
        return (t, p, d10, d, beta, betai, beta14, rmu, amu, emu, qdt, qdp,
                qcp, dela, alt1)

    if accel.USE_NUMBA:
        return _oeqos06_fast(t10, t, p10, p, d10, d, xc, z, beta, betai, beta14, rmu, amu, emu, qdt, qdp, qcp,
                             dela)

    # The options, the units, and the range (Fortran lines 80–91).
    iorder = IORDER
    irad = IRAD
    t = 10.0**t10
    p = 10.0**p10
    t6 = t / 1.0e6
    p12 = p / 1.0e12
    if t6 < T6_MIN or t6 > T6_MAX:
        return out(True)                                 # RETURN 1
    x = xc
    ztab = z  # noqa: F841  (unused in the Fortran too)

    # The density (Fortran lines 93–99).
    r = rhoofp06(x, t6, p12, irad)
    if r <= RHO_FAIL:
        return out(True)                                 # RETURN 1
    d = r
    d10 = math.log10(d)

    # The thermodynamic quantities (Fortran lines 101–102, 129–131).
    if esac06(x, t6, r, iorder, irad):
        iounits_mod.write(iounits_mod.ishort, " WARNNING... OPAL TBL FAIL")
        return out(True)                                 # label 999
    # Question (see the page): the pressure check is commented out
    # (Fortran lines 104–109).

    # The derivatives (Fortran lines 111–116).
    qdp, qdt, qcp, dela = oeqos06_derivs(eos06misc_mod.eos)

    # Radiation and the mean molecular weight (Fortran lines 118–126).
    beta14, beta, betai, rmu = oeqos06_beta(t, p, d, t6, p12)
    rmu2, amu, emu = mu(t, p, d, xc, z, 0.0, amu, emu, beta)
    if emu <= 0.0:
        emu = 0.0
        amu = rmu / constants_mod.cgas - emu
    return out(False)


def _oeqos06_fast(t10: float, t: float, p10: float, p: float, d10: float, d: float, xc: float, z: float,
                  beta: float, betai: float, beta14: float, rmu: float, amu: float, emu: float, qdt: float,
                  qdp: float, qcp: float, dela: float) -> tuple:
    """oeqos06 with its EOS part in one Numba kernel (_oeqos06_nb: rhoofp06 and esac06, and the derivatives); MU
    and the rest in Python, as in the plain code. Arguments and returns as oeqos06's.

    """

    esac06_mod.st[12:16] = 0
    (stage, t, p, d10, d, beta, betai, beta14, rmu, qdt, qdp, qcp, dela, status, rlast, t6) = _oeqos06_s(
        t10, p10, xc, d10, d, beta, betai, beta14, rmu, qdt, qdp, qcp, dela, esac06_mod.eos_tuple())
    if rlast != 0.0:                       # esac06 was called: the module scalars it set, its messages, a stop
        esac06_mod.finish(status, xc, t6, rlast)
    if stage == 3:
        iounits_mod.write(iounits_mod.ishort, " WARNNING... OPAL TBL FAIL")
    if stage != 0:
        return (t, p, d10, d, beta, betai, beta14, rmu, amu, emu, qdt, qdp, qcp, dela, True)
    rmu2, amu, emu = mu(t, p, d, xc, z, 0.0, amu, emu, beta)
    if emu <= 0.0:
        emu = 0.0
        amu = rmu / constants_mod.cgas - emu
    return (t, p, d10, d, beta, betai, beta14, rmu, amu, emu, qdt, qdp, qcp, dela, False)


@accel.njit(_nrt=False)
def _oeqos06_nb(t10: float, p10: float, xc: float, d10: float, d: float, beta: float, betai: float, beta14: float,
                rmu: float, qdt: float, qdp: float, qcp: float, dela: float, nra: np.ndarray, xz: np.ndarray,
                t6list: np.ndarray, t6a: np.ndarray, rho: np.ndarray, dfs: np.ndarray, dfsr: np.ndarray,
                dfsx: np.ndarray, xa: np.ndarray, esk: np.ndarray, esk2: np.ndarray, epl: np.ndarray, xx: np.ndarray,
                eos: np.ndarray, q: np.ndarray, h: np.ndarray, zz: np.ndarray, iri: np.ndarray, xx12: np.ndarray,
                xx13: np.ndarray, xx23: np.ndarray, xx1sq: np.ndarray, xx1pxx2: np.ndarray, frac: np.ndarray,
                eion: np.ndarray, anum: np.ndarray, amas: np.ndarray, st: np.ndarray, fs: np.ndarray, log_i: np.ndarray,
                log_f: np.ndarray) -> tuple:
    """The Numba kernel of oeqos06's EOS part: the plain code's operations up to MU, calling the kernels of rhoofp06
    and esac06 on the module arrays passed in.

    Parameters
    ----------
    t10, p10, xc, d10, d, beta, betai, beta14, rmu, qdt, qdp, qcp, dela : float
        As for oeqos06.
    nra : np.ndarray, shape: `(NT + 1,)`, dtype: ``int64``
        eos06misc_mod.nra.
    xz, t6list, ..., log_i, log_f : np.ndarray
        The module arrays of esac06.eos_arrays(), in its order (see esac06._esac06_nb).

    Returns
    -------
    tuple
        (stage, t, p, d10, d, beta, betai, beta14, rmu, qdt, qdp, qcp, dela, the status and density of the last
        esac06 call (0.0 if none), t6); stage is 0, or 1 (out of range), 2 (rhoofp06 failed, or a stop), 3
        (esac06's alternate return).

    """
    # The options, the units, and the range (Fortran lines 80–91).
    iorder = IORDER
    irad = IRAD
    t = 10.0**t10
    p = 10.0**p10
    t6 = t / 1.0e6
    p12 = p / 1.0e12
    if t6 < T6_MIN or t6 > T6_MAX:
        return 1, t, p, d10, d, beta, betai, beta14, rmu, qdt, qdp, qcp, dela, 0, 0.0, t6
    x = xc

    # The density (Fortran lines 93–99).
    r, status, rlast = _rhoofp06_nb(x, t6, p12, irad, nra, xz, t6list, t6a, rho, dfs, dfsr, dfsx, xa, esk, esk2,
                                    epl, xx, eos, q, h, zz, iri, xx12, xx13, xx23, xx1sq, xx1pxx2, frac, eion, anum,
                                    amas, st, fs, log_i, log_f)
    if r <= RHO_FAIL or status > 65:
        return 2, t, p, d10, d, beta, betai, beta14, rmu, qdt, qdp, qcp, dela, status, rlast, t6
    d = r
    d10 = math.log10(d)

    # The thermodynamic quantities (Fortran lines 101–102, 129–131).
    nlog = st[12]
    status = _esac06_nb(x, t6, r, iorder, irad, xz, t6list, t6a, rho, dfs, dfsr, dfsx, xa, esk, esk2, epl, xx, eos,
                        q, h, zz, iri, xx12, xx13, xx23, xx1sq, xx1pxx2, frac, eion, anum, amas, st, fs,
                        log_i[nlog:], log_f[nlog:])
    st[12] = nlog + st[12]
    if status != 0:
        return 3 if status < 66 else 2, t, p, d10, d, beta, betai, beta14, rmu, qdt, qdp, qcp, dela, status, r, t6

    # The derivatives (Fortran lines 111–116).
    qdp, qdt, qcp, dela = _oeqos06_derivs_nb(eos)

    # Radiation (Fortran lines 118–121); MU is left to the caller.
    beta14, beta, betai, rmu = _oeqos06_beta_nb(t, p, d, t6, p12)
    return 0, t, p, d10, d, beta, betai, beta14, rmu, qdt, qdp, qcp, dela, status, r, t6


@accel.njit(_nrt=False)
def _oeqos06_s(t10: float, p10: float, xc: float, d10: float, d: float, beta: float, betai: float, beta14: float,
               rmu: float, qdt: float, qdp: float, qcp: float, dela: float, s) -> tuple:
    """_oeqos06_nb with the module arrays taken from s (esac06.eos_tuple())."""
    return _oeqos06_nb(t10, p10, xc, d10, d, beta, betai, beta14, rmu, qdt, qdp, qcp, dela, s.nra, s.xz, s.t6list,
                       s.t6a, s.rho, s.dfs, s.dfsr, s.dfsx, s.xa, s.esk, s.esk2, s.epl, s.xx, s.eos, s.q, s.h, s.zz,
                       s.iri, s.xx12, s.xx13, s.xx23, s.xx1sq, s.xx1pxx2, s.frac, s.eion, s.anum, s.amas, s.sti, s.fs,
                       s.log_i, s.log_f)
