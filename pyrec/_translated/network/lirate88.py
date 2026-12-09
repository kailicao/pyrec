"""Python version of lirate88.f (YREC development, 7be4133).

Functions
---------
lirate88_rates : The rates at each point out to the cut, then zeros (loops 100 and 120).
lirate88 : The routine.

`lirate88_rates` has its kernel, `_lirate88_rates_nb`, compiled from the same source; `lirate88` runs it when
accel.USE_NUMBA (in plain Python, the loop took about 0.5 s of the solar run).

Constants
---------
TLIM : The cut in log T (DATA).

"""

import math
import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod  # noqa: F401  (JSON, the declared size)
from pyrec._translated.network import newrat_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod
from pyrec._translated.network import oldrat_mod

# DATA TLIM (Fortran line 51).
# Question (see the page): hard-coded cut in log T.
TLIM = 6.0


def lirate88_rates(ht: np.ndarray, hto: np.ndarray, hd_s: np.ndarray, hcomp_s: np.ndarray, ht_s: np.ndarray, m: int,
                   cln: float, cc13: float, cc23: float, sli6: float, sli7: float, sbe91: float, sbe92: float,
                   sbe93: float, r6: np.ndarray, r7: np.ndarray, r9: np.ndarray) -> None:
    """The rates of one set at each point out to the cut, and zeros from the cut outward (loops 100 and 120,
    Fortran lines 64–155).

    Parameters
    ----------
    ht, hto : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        log T of the model passed in and of the saved start-of-step model: the cut, where both are below TLIM.
    hd_s, ht_s : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        log rho and log T of the model the set is computed from (the routine's J: 1, the model passed in; 2, the
        saved one, OLDMOD_MOD's HDO and HTO).
    hcomp_s : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        Its composition (HCOMP, or OLDMOD_MOD's HCOMPP), row 1 = X.
    m : int
        The number of points.
    cln, cc13, cc23 : float
        CONSTANTS_MOD's ln 10, 1/3, and 2/3.
    sli6, sli7, sbe91, sbe92, sbe93 : float
        The user's scale factors (NMLPAR_MOD).
    r6, r7, r9 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The set filled, in place: Li6, Li7, and Be9's rates (NEWRAT_MOD's or OLDRAT_MOD's).

    """
    # The rates at each point out to the cut (loop 100, Fortran lines 64–139).
    i = m + 1  # the Fortran's I after loop 100 runs to its end
    for ii in range(1, m + 1):  # loop 100
        if ht[ii] < TLIM and hto[ii] < TLIM:
            i = ii
            break  # to label 110

        # rho X and T9 of the model the set is computed from (Fortran lines 66–72).
        rhox = math.exp(cln * hd_s[ii]) * hcomp_s[1, ii]
        t9 = math.exp(cln * (ht_s[ii] - 9.0))

        # Powers of T9 (Fortran lines 73–79).
        t913 = t9 ** cc13
        t923 = t913 * t913
        t943 = t923 * t923
        t953 = t943 * t913
        t932 = t9 ** 1.5
        t934 = t9 ** 7.5e-1

        # Li6(p,He3)alpha (Fortran lines 81–90).
        # Question (see the page): the old-typo notes in the Fortran's
        # comments on these coefficients.
        fli6 = (3.73e10 / t923 * math.exp(-8.413 / t913 - (t9 / 5.50) * (t9 / 5.50))
                * (1.0 + 0.050 * t913 - 0.061 * t923 - 0.021 * t9
                   + 0.006 * t943 + 0.005 * t953)
                + 1.33e10 / t932 * math.exp(-17.763 / t9)
                + 1.29e9 / t9 * math.exp(-21.820 / t9))

        # Li7(p,alpha)He4 (Fortran lines 92–100).
        t9a = t9 / (1.0 + 0.759 * t9)
        c56 = 1.25 * cc23
        fli7 = (1.096e9 / t923 * math.exp(-8.472 / t913)
                - 4.830e8 * t9a ** c56 / t932 * math.exp(-8.472 / t9a ** cc13)
                + 1.06e10 / t932 * math.exp(-30.442 / t9))

        # Be9(p,gamma)B10 (Fortran lines 102–108).
        fbe91 = (1.33e+07 / t923 * math.exp(-10.359 / t913 - (t9 / 0.846) * (t9 / 0.846))
                 * (1.0 + 4.0e-2 * t913 + 1.52 * t923 + 4.28e-1 * t9
                    + 2.15 * t943 + 1.54 * t953)
                 + 9.64e+4 / t932 * math.exp(-3.445 / t9)
                 + 2.72e+6 / t932 * math.exp(-10.62 / t9))

        # Be9(p,d)2He4 and Be9(p,alpha)Li6 (Fortran lines 110–120).
        fx = (2.11e+11 / t923 * math.exp(-10.359 / t913 - (t9 / 5.2e-1) * (t9 / 5.2e-1))
              * (1.0 + 4.0e-2 * t913 + 1.09 * t923 + 3.07e-1 * t9
                 + 3.21 * t943 + 2.3 * t953))
        ex = math.exp(-3.046 / t9) / t9
        fbe92 = fx + 5.79e+8 * ex + 8.5e+8 / t934 * math.exp(-5.8 / t9)
        fbe93 = fx + 4.51e+8 * ex + 6.7e+8 / t934 * math.exp(-5.16 / t9)

        # The user's scale factors, and the sum for Be9 (Fortran lines
        # 121–129).
        fli6 = sli6 * fli6
        fli7 = sli7 * fli7
        fbe91 = sbe91 * fbe91
        fbe92 = sbe92 * fbe92
        fbe93 = sbe93 * fbe93
        fsbe9 = fbe91 + fbe92 + fbe93

        # Times rho X, into the set filled (Fortran lines 130–138).
        r6[ii] = fli6 * rhox
        r7[ii] = fli7 * rhox
        r9[ii] = fsbe9 * rhox

    # label 110: zero the set filled, from the cut outward
    # (Fortran lines 140–155).
    for k in range(i, m + 1):  # loop 120
        r6[k] = 0.0
        r7[k] = 0.0
        r9[k] = 0.0


_lirate88_rates_nb = accel.njit(lirate88_rates, _nrt=False)


def lirate88(hcomp: np.ndarray, hd: np.ndarray, ht: np.ndarray, m: int, j: int) -> None:
    """Proton-burning rates of Li6, Li7 and Be9 (Caughlan & Fowler 1988).

    Each rate is the Caughlan-Fowler fit times its user scale factor and
    rho X. With ``j`` = 1 the rates come from the arguments (the model
    passed in) and fill the end-of-step set in ``newrat_mod``; with ``j`` =
    2 from the saved start-of-step model in ``oldmod_mod`` and fill the
    start-of-step set in ``oldrat_mod``. From the first point outward where
    both the new and old log T are below TLIM, the set being filled is
    zeroed.

    Translates: lirate88.f#LIRATE88 (7be4133)

    Parameters
    ----------
    hcomp : ndarray, shape (16, JSON + 1)
        Composition, ``hcomp[1, i]`` = X (used with ``j`` = 1).
    hd, ht : ndarray
        log rho and log T at each point, 1..m (with ``j`` = 2, ``ht``
        serves only for the cut).
    m : int
        Number of points.
    j : int
        1 for the model passed in (end of step), 2 for the saved
        start-of-step model.

    Sets ``newrat_mod.rli6, rli7, rbe9`` or ``oldrat_mod.rli60, rli70,
    rbe90``. Nothing is returned.

    """

    # Module data (Fortran lines 10–25).
    cln = constants_mod.cln
    cc13 = constants_mod.cc13
    cc23 = constants_mod.cc23
    rli6 = newrat_mod.rli6
    rli7 = newrat_mod.rli7
    rbe9 = newrat_mod.rbe9
    rli60 = oldrat_mod.rli60
    rli70 = oldrat_mod.rli70
    rbe90 = oldrat_mod.rbe90
    hto = oldmod_mod.hto

    # The rates at each point out to the cut, and zeros beyond it, into the
    # set this call fills, from the model passed in (j = 1) or the saved
    # start-of-step model (j = 2) (loops 100 and 120, Fortran lines 64–155).
    if j == 1:
        hd_s, hcomp_s, ht_s, r6, r7, r9 = hd, hcomp, ht, rli6, rli7, rbe9
    else:
        hd_s, hcomp_s, ht_s, r6, r7, r9 = oldmod_mod.hdo, oldmod_mod.hcompp, hto, rli60, rli70, rbe90
    n = nmlpar_mod
    (_lirate88_rates_nb if accel.USE_NUMBA else lirate88_rates)(ht, hto, hd_s, hcomp_s, ht_s, m, cln, cc13, cc23,
                                                                n.sli6, n.sli7, n.sbe91, n.sbe92, n.sbe93, r6, r7, r9)
