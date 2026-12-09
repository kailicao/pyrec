"""Python version of kemcom.f (YREC development, 7be4133): the implicit
solution of the CNO and pp burning network for one shell or one convection
zone.

Functions
---------
kemcom_mean_abund : The starting abundances: one shell's, or a zone's mass-weighted means.
kemcom_mean_rates : The rates: one shell's, or a zone's mass-weighted means.
kemcom_residuals : The network's residuals G_k (A(50..56)).
kemcom_jacobian : Its Jacobian, column by column (A(1..49)).
kemcom_prune : Small off-diagonal entries set to zero; whether any is left.
kemcom : The new abundances (the routine; its Numba kernel when accel.USE_NUMBA).
kernel_args : The module variables the kernel takes, in its order.

The kernel `_kemcom_nb` calls simeqc's kernel and returns a status (1: no convergence in KEMMAX iterations, or a
zero pivot in SIMEQC; the plain code then writes the message and stops the run); mix.py's burning chain calls it.

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod
from pyrec._translated.utilities.simeqc import _simeqc_nb
from pyrec._translated.utilities.simeqc import simeqc

# KEMCOM has SAVE: its work arrays are module-level. A(1..49) holds the
# Jacobian column by column, A(50..56) the residuals (once a separate
# array B, EQUIVALENCEd to it), which SIMEQC replaces by the Newton correction.
a = np.zeros(57)
w = np.zeros(8)
xsum = np.zeros(12)
gr = np.zeros(13)  # GR1..GR12 (the Fortran's scalars, held in one array; GR9 unused).
x0 = np.zeros(8)  # XPR, Y3R, YPR, X2R, X3R, X4R, X6R: the starting abundances in W's order (the Fortran's scalars).


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def kemcom_mean_abund(hcompp: np.ndarray, hs2: np.ndarray, ibegin: int, iend: int, xsum: np.ndarray) -> float:
    """The abundances at the start of the step: one shell's, or a zone's mass-weighted means (Fortran lines 97–119).

    Parameters
    ----------
    hcompp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        oldmod_mod.hcompp, the abundances at the start of the step.
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    ibegin, iend : int
        The zone's first and last shells.
    xsum : np.ndarray, shape: `(12,)`, dtype: ``float64``
        Filled in place: elements 1-11.

    Returns
    -------
    float
        WTSUM, the zone's mass (0 for one shell, where the Fortran leaves it unset).

    """
    wtsum = 0.0
    if ibegin != iend:
        for j in range(1, 12):                           # label 1
            xsum[j] = 0.0
        for i in range(ibegin, iend + 1):                # labels 5, 3
            wtsum = wtsum + hs2[i]
            for j in range(1, 12):
                xsum[j] = xsum[j] + hcompp[j, i] * hs2[i]
        for j in range(1, 12):                           # label 7
            xsum[j] = xsum[j] / wtsum
    else:
        for j in range(1, 12):                           # label 9
            xsum[j] = hcompp[j, ibegin]
    return wtsum


def kemcom_mean_rates(hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray, hr4: np.ndarray, hr5: np.ndarray,
                      hr6: np.ndarray, hr7: np.ndarray, hr8: np.ndarray, hr10: np.ndarray, hr11: np.ndarray,
                      hr12: np.ndarray, hf1: np.ndarray, hs2: np.ndarray, ibegin: int, iend: int, wtsum: float,
                      gr: np.ndarray) -> float:
    """The rates: one shell's, or a zone's mass-weighted means, summed in the Fortran's order (lines 150–223).

    Parameters
    ----------
    hr1 ... hr12, hf1 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The rates (no HR9) and the 15N + p branching ratio.
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    ibegin, iend : int
        The zone's first and last shells.
    wtsum : float
        The zone's mass (kemcom_mean_abund).
    gr : np.ndarray, shape: `(13,)`, dtype: ``float64``
        Filled in place: GR1..GR12 at their indices (GR9 left as it is).

    Returns
    -------
    float
        F3, the (mean) branching ratio.

    """
    if ibegin == iend:
        k = ibegin
        gr[1], gr[2], gr[3], gr[4] = hr1[k], hr2[k], hr3[k], hr4[k]
        gr[5], gr[6], gr[7], gr[8] = hr5[k], hr6[k], hr7[k], hr8[k]
        gr[10], gr[11], gr[12] = hr10[k], hr11[k], hr12[k]
        return hf1[ibegin]
    gr1 = gr2 = gr3 = gr4 = gr5 = gr6 = gr7 = gr8 = 0.0
    gr10 = gr11 = gr12 = 0.0
    f3 = 0.0
    for i in range(ibegin, iend + 1):                    # label 15
        gr1 = gr1 + hs2[i] * hr1[i]
        gr2 = gr2 + hs2[i] * hr2[i]
        gr3 = gr3 + hs2[i] * hr3[i]
        gr4 = gr4 + hs2[i] * hr4[i]
        gr5 = gr5 + hs2[i] * hr5[i]
        gr6 = gr6 + hs2[i] * hr6[i]
        gr7 = gr7 + hs2[i] * hr7[i]
        gr8 = gr8 + hs2[i] * hr8[i]
        gr10 = gr10 + hs2[i] * hr10[i]
        gr11 = gr11 + hs2[i] * hr11[i]
        gr12 = gr12 + hs2[i] * hr12[i]
        f3 = f3 + hs2[i] * hf1[i]
    gr[1] = gr1 / wtsum
    gr[2] = gr2 / wtsum
    gr[3] = gr3 / wtsum
    gr[4] = gr4 / wtsum
    gr[5] = gr5 / wtsum
    gr[6] = gr6 / wtsum
    gr[7] = gr7 / wtsum
    gr[8] = gr8 / wtsum
    gr[10] = gr10 / wtsum
    gr[11] = gr11 / wtsum
    gr[12] = gr12 / wtsum
    return f3 / wtsum


def kemcom_residuals(w: np.ndarray, x0: np.ndarray, gr: np.ndarray, f3: float, f4: float, delt: float,
                     a: np.ndarray) -> None:
    """The residuals G_k of the network (Fortran lines 264–284), with W(k)**2 and W(3)**3 as gfortran multiplies.

    Parameters
    ----------
    w : np.ndarray, shape: `(8,)`, dtype: ``float64``
        The abundances iterated: X, 3He, Y, 12C, 13C, 14N, 16O (index 0 unused).
    x0 : np.ndarray, shape: `(8,)`, dtype: ``float64``
        The starting abundances in w's order (XPR, Y3R, YPR, X2R, X3R, X4R, X6R).
    gr : np.ndarray, shape: `(13,)`, dtype: ``float64``
        GR1..GR12 at their indices.
    f3, f4 : float
        The 15N + p branching ratios (f4 = 1 - f3).
    delt : float
        The step in Gyr (DELT3 ... DELT16 are its multiples, computed here as at lines 135–140).
    a : np.ndarray, shape: `(57,)`, dtype: ``float64``
        Filled in place: A(50..56).

    """
    delt3 = 3.0 * delt
    delt4 = 4.0 * delt
    delt12 = 12.0 * delt
    delt13 = 13.0 * delt
    delt14 = 14.0 * delt
    delt16 = 16.0 * delt
    gr1, gr2, gr3, gr4, gr5, gr6 = gr[1], gr[2], gr[3], gr[4], gr[5], gr[6]
    gr7, gr8, gr10, gr11, gr12 = gr[7], gr[8], gr[10], gr[11], gr[12]
    a[50] = w[1] - x0[1] - delt * (-3.0 * gr1 * (w[1] * w[1]) + 2.0 * gr2 * (w[2] * w[2])
                                   - gr3 * w[2] * w[3] - gr4 * w[1] * w[4]
                                   - gr5 * w[1] * w[5]
                                   - 2.0 * w[1] * (gr6 * w[6] + gr7 * w[7]))
    a[51] = w[2] - x0[2] - delt3 * (gr1 * (w[1] * w[1]) - 2.0 * gr2 * (w[2] * w[2])
                                    - gr3 * w[2] * w[3])
    a[52] = w[3] - x0[3] - delt4 * (gr2 * (w[2] * w[2]) + gr3 * w[2] * w[3]
                                    + f3 * gr6 * w[6] * w[1] + gr7 * w[1] * w[7]
                                    - gr10 * w[3] * w[4] - gr8 * w[3] * w[5]
                                    - gr11 * w[3] * w[6]
                                    - 3.0 * gr12 * ((w[3] * w[3]) * w[3]))
    a[53] = w[4] - x0[4] - delt12 * (gr12 * ((w[3] * w[3]) * w[3]) - gr4 * w[1] * w[4]
                                     - gr10 * w[3] * w[4]
                                     + f3 * gr6 * w[1] * w[6])
    a[54] = w[5] - x0[5] - delt13 * (gr4 * w[1] * w[4] - gr5 * w[1] * w[5]
                                     - gr8 * w[3] * w[5])
    a[55] = w[6] - x0[6] - delt14 * (gr5 * w[1] * w[5] + gr7 * w[1] * w[7]
                                     - gr6 * w[1] * w[6] - gr11 * w[3] * w[6])
    a[56] = w[7] - x0[7] - delt16 * (f4 * gr6 * w[1] * w[6] + gr10 * w[3] * w[4]
                                     - gr7 * w[1] * w[7] + gr8 * w[3] * w[5])


def kemcom_jacobian(w: np.ndarray, gr: np.ndarray, f3: float, f4: float, delt: float, a: np.ndarray) -> None:
    """The Jacobian of the residuals, column by column: A(1..7) is d G / d X, ... (Fortran lines 290–346).

    Parameters
    ----------
    w : np.ndarray, shape: `(8,)`, dtype: ``float64``
        The abundances iterated (as kemcom_residuals).
    gr : np.ndarray, shape: `(13,)`, dtype: ``float64``
        GR1..GR12 at their indices.
    f3, f4 : float
        The 15N + p branching ratios.
    delt : float
        The step in Gyr.
    a : np.ndarray, shape: `(57,)`, dtype: ``float64``
        Filled in place: A(1..49).

    """
    delt3 = 3.0 * delt
    delt4 = 4.0 * delt
    delt12 = 12.0 * delt
    delt13 = 13.0 * delt
    delt14 = 14.0 * delt
    delt16 = 16.0 * delt
    gr1, gr2, gr3, gr4, gr5, gr6 = gr[1], gr[2], gr[3], gr[4], gr[5], gr[6]
    gr7, gr8, gr10, gr11, gr12 = gr[7], gr[8], gr[10], gr[11], gr[12]
    a[1] = 1.0 + delt * (6.0 * gr1 * w[1] + gr4 * w[4] + gr5 * w[5]
                         + 2.0 * (gr6 * w[6] + gr7 * w[7]))
    a[2] = -2.0 * delt3 * gr1 * w[1]
    a[3] = -delt4 * (f3 * gr6 * w[6] + gr7 * w[7])
    a[4] = -delt12 * (f3 * gr6 * w[6] - gr4 * w[4])
    a[5] = -delt13 * (gr4 * w[4] - gr5 * w[5])
    a[6] = -delt14 * (gr5 * w[5] + gr7 * w[7] - gr6 * w[6])
    a[7] = -delt16 * (f4 * gr6 * w[6] - gr7 * w[7])

    a[8] = -delt * (4.0 * gr2 * w[2] - gr3 * w[3])
    a[9] = 1.0 + delt3 * (4.0 * gr2 * w[2] + gr3 * w[3])
    a[10] = -delt4 * (2.0 * gr2 * w[2] + gr3 * w[3])
    a[11] = 0.0
    a[12] = 0.0
    a[13] = 0.0
    a[14] = 0.0

    a[15] = delt * gr3 * w[2]
    a[16] = delt3 * gr3 * w[2]
    a[17] = 1.0 - delt4 * (gr3 * w[2] - gr10 * w[4] - gr8 * w[5]
                           - gr11 * w[6] - 9.0 * gr12 * (w[3] * w[3]))
    a[18] = -delt12 * (3.0 * gr12 * (w[3] * w[3]) - gr10 * w[4])
    a[19] = delt13 * gr8 * w[5]
    a[20] = delt14 * gr11 * w[6]
    a[21] = -delt16 * (gr10 * w[4] + gr8 * w[5])

    a[22] = delt * gr4 * w[1]
    a[23] = 0.0
    a[24] = delt4 * gr10 * w[3]
    a[25] = 1.0 + delt12 * (gr4 * w[1] + gr10 * w[3])
    a[26] = -delt13 * gr4 * w[1]
    a[27] = 0.0
    a[28] = -delt16 * gr10 * w[3]

    a[29] = delt * gr5 * w[1]
    a[30] = 0.0
    a[31] = delt4 * gr8 * w[3]
    a[32] = 0.0
    a[33] = 1.0 + delt13 * (gr5 * w[1] + gr8 * w[3])
    a[34] = -delt14 * gr5 * w[1]
    a[35] = -delt16 * gr8 * w[3]

    a[36] = 2.0 * delt * gr6 * w[1]
    a[37] = 0.0
    a[38] = -delt4 * (f3 * gr6 * w[1] - gr11 * w[3])
    a[39] = -delt12 * f3 * gr6 * w[1]
    a[40] = 0.0
    a[41] = 1.0 + delt14 * (gr6 * w[1] + gr11 * w[3])
    a[42] = -f4 * delt16 * gr6 * w[1]

    a[43] = 2.0 * delt * gr7 * w[1]
    a[44] = 0.0
    a[45] = -delt4 * gr7 * w[1]
    a[46] = 0.0
    a[47] = 0.0
    a[48] = -delt14 * gr7 * w[1]
    a[49] = 1.0 + delt16 * gr7 * w[1]


def kemcom_prune(a: np.ndarray) -> int:
    """Zero the small off-diagonal entries of the Jacobian (the diagonal is every 8th, from 1) (lines 349–359).

    Parameters
    ----------
    a : np.ndarray, shape: `(57,)`, dtype: ``float64``
        A(1..49) changed in place.

    Returns
    -------
    int
        J1J: 1 if any off-diagonal entry is left (then SIMEQC solves), else 0.

    """
    j1j = 0
    j2j = 1
    for i in range(1, 50):                               # label 20
        if i == j2j:
            j2j = j2j + 8
        elif abs(a[i]) < 1.0e-8:
            a[i] = 0.0
        else:
            j1j = 1
    return j1j


_kemcom_mean_abund_nb = accel.njit(kemcom_mean_abund, _nrt=False)
_kemcom_mean_rates_nb = accel.njit(kemcom_mean_rates, _nrt=False)
_kemcom_residuals_nb = accel.njit(kemcom_residuals, _nrt=False)
_kemcom_jacobian_nb = accel.njit(kemcom_jacobian, _nrt=False)
# inline='always': compiled into the calling kernel (a hot chain's small function).
_kemcom_prune_nb = accel.njit(inline='always')(kemcom_prune)


def kemcom(ht: np.ndarray, ibegin: int, iend: int, hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray, hr4: np.ndarray,
           hr5: np.ndarray, hr6: np.ndarray, hr7: np.ndarray, hr8: np.ndarray, hr10: np.ndarray, hr11: np.ndarray,
           hr12: np.ndarray, hf1: np.ndarray, hs2: np.ndarray, hcomp: np.ndarray, ddage: float) -> None:
    """New abundances of H, 3He, 4He, 12C, 13C, 14N and 16O after one step.

    Solves the network implicitly by Newton iteration (VandenBerg's
    notes), for one radiative shell (IBEGIN = IEND) or one convection zone
    (mass-weighted means of abundances and rates); 18O is updated
    explicitly afterwards.

    Translates: kemcom.f#KEMCOM (7be4133)

    Parameters
    ----------
    ht : array
        log T.
    ibegin, iend : int
        First and last shell of the zone.
    hr1 ... hr12, hf1 : arrays
        Reaction rates (per Gyr per amu, without composition factors) and
        the 15N + p branching ratio.
    hs2 : array
        Shell masses.
    hcomp : array
        Abundances; elements 1-7, 9 and 11 set for shells IBEGIN..IEND.
    ddage : float
        Time step (years).

    """

    if accel.USE_NUMBA:
        if _kemcom_nb(ht, ibegin, iend, hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr10, hr11, hr12, hf1, hs2, hcomp,
                      ddage, *kernel_args()) == 0:
            return
        # Status 1: no convergence, or a zero pivot in SIMEQC. Nothing the plain code reads was changed (hcomp is
        # set only after convergence); it reruns the call and writes the message before it stops the run.

    nml = nmlpar_mod
    hcompp = oldmod_mod.hcompp

    # Abundances at the start of the step, mixed over a zone (Fortran lines
    # 97–119).
    wtsum = kemcom_mean_abund(hcompp, hs2, ibegin, iend, xsum)

    # Too cool to burn: homogenize only (Fortran lines 121–128).
    if ht[ibegin] < nml.tcut[1]:
        for i in range(ibegin, iend + 1):                # labels 13, 11
            for j in range(1, 12):
                hcomp[j, i] = xsum[j]
        return                                           # GOTO 200

    # The step in Gyr (Fortran lines 134–143; its multiples DELT3 ...
    # DELT16 in the utilities).
    delt = ddage * 1.0e-9
    dcmin = nml.cmin
    icon = 0

    # The rates: the shell's, or the zone's mass-weighted means (Fortran
    # lines 148–223; GR9, GR13 are set to zero and unused).
    f3 = kemcom_mean_rates(hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr10, hr11, hr12, hf1, hs2, ibegin, iend, wtsum,
                           gr)
    f4 = 1.0 - f3

    # Starting abundances (note the order of w: X, 3He, Y, 12C, 13C, 14N,
    # 16O = HCOMP elements 1, 4, 2, 5, 6, 7, 9) (Fortran lines 227–233).
    x0[1] = xsum[1]
    x0[2] = xsum[4]
    x0[3] = xsum[2]
    x0[4] = xsum[5]
    x0[5] = xsum[6]
    x0[6] = xsum[7]
    x0[7] = xsum[9]

    # First guess: the shell below, or the shell itself for the first one
    # (Fortran lines 238–254).
    # Question (see the page): the comment's ITLVL no longer exists.
    k = ibegin - 1 if ibegin != 1 else ibegin
    w[1] = hcomp[1, k]
    w[2] = hcomp[4, k]
    w[3] = hcomp[2, k]
    w[4] = hcomp[5, k]
    w[5] = hcomp[6, k]
    w[6] = hcomp[7, k]
    w[7] = hcomp[9, k]

    while True:                                          # label 10
        # Residuals G_k and the Jacobian (Fortran lines 264–346).
        kemcom_residuals(w, x0, gr, f3, f4, delt, a)
        kemcom_jacobian(w, gr, f3, f4, delt, a)

        # Zero small off-diagonal entries; solve only if any is left
        # (Fortran lines 349–360).
        # Question (see the page): without SIMEQC the correction is the
        # residual itself, not divided by the diagonal.
        if kemcom_prune(a) != 0:
            simeqc(a, 8, 7)

        # Newton update (Fortran lines 362–373).
        bigb = 0.0
        bigd = 0.0
        for i in range(1, 8):                            # label 30
            w[i] = w[i] - a[49 + i]
            if abs(a[49 + i]) >= bigd:
                bigd = abs(a[49 + i])
            if w[i] < dcmin:
                w[i] = 0.0
            else:
                xb = abs(a[49 + i] / w[i])
                if xb >= bigb:
                    bigb = xb

        # The convergence test (Fortran lines 374–389).
        if bigd >= nml.abstol or bigb >= nml.reltol:
            icon = icon + 1
            if icon >= nml.kemmax:
                # Suspected bug (see the page): the message says 50, the
                # limit is KEMMAX.
                iounits_mod.write(iounits_mod.ishort,
                                  " " + ">" * 39 + "<" * 40 + "\n"
                                  " ERROR IN SUBROUTINE KEMCOM\n"
                                  f" UNABLE TO SOLVE FOR NEW ABUNDANCES IN SHELL{ibegin:4d}\n"
                                  " RUN STOPPED AFTER 50 ATTEMPTS")  # format 1000
                raise SystemExit(1)    # STOP 1, the run-time error code
            continue                                     # GOTO 10
        break

    # 18O explicitly (Fortran line 393). Question (see the page): production
    # only.
    xo18 = xsum[11] + 18.0 * delt * gr[11] * w[3] * w[6]

    # Z: reset, or the zone's mean (Fortran lines 395–399).
    # Question (see the page): the threshold 5e-7 is hard-coded.
    if hcompp[1, iend] < 5.0e-7:
        z = 1.0 - w[1] - w[2] - w[3]
    else:
        z = xsum[3]

    # The new abundances for every shell of the zone (Fortran lines
    # 400–410). Question (see the page): elements 8 and 10 are not mixed.
    for iu in range(ibegin, iend + 1):                   # label 40
        hcomp[1, iu] = w[1]
        hcomp[4, iu] = w[2]
        hcomp[2, iu] = w[3]
        hcomp[5, iu] = w[4]
        hcomp[6, iu] = w[5]
        hcomp[7, iu] = w[6]
        hcomp[9, iu] = w[7]
        hcomp[3, iu] = z
        hcomp[11, iu] = xo18
    # label 200


def kernel_args() -> tuple:
    """The module variables and work arrays `_kemcom_nb` takes after its arguments, in its order.

    Returns
    -------
    tuple
        oldmod_mod.hcompp; kemcom's work arrays a, w, xsum, gr, x0 (set in place, as the plain code sets them);
        nmlpar_mod.tcut (array), cmin, abstol, reltol (floats), kemmax (int).

    """
    nml = nmlpar_mod
    return (oldmod_mod.hcompp, a, w, xsum, gr, x0, nml.tcut, nml.cmin, nml.abstol, nml.reltol, nml.kemmax)


@accel.njit(_nrt=False)
def _kemcom_nb(ht: np.ndarray, ibegin: int, iend: int, hr1: np.ndarray, hr2: np.ndarray, hr3: np.ndarray,
               hr4: np.ndarray, hr5: np.ndarray, hr6: np.ndarray, hr7: np.ndarray, hr8: np.ndarray, hr10: np.ndarray,
               hr11: np.ndarray, hr12: np.ndarray, hf1: np.ndarray, hs2: np.ndarray, hcomp: np.ndarray, ddage: float,
               hcompp: np.ndarray, a: np.ndarray, w: np.ndarray, xsum: np.ndarray, gr: np.ndarray, x0: np.ndarray,
               tcut: np.ndarray, cmin: float, abstol: float, reltol: float, kemmax: int) -> int:
    """kemcom's kernel: the plain body's operations, compiled, calling simeqc's kernel.

    Parameters
    ----------
    ht, hr1 ... hr12, hf1, hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        As the routine's arguments.
    ibegin, iend : int
        The zone's first and last shells.
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The abundances; set in place for shells ibegin..iend after convergence.
    ddage : float
        The step (years).
    hcompp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        oldmod_mod.hcompp.
    a, w, xsum, gr, x0 : np.ndarray, shapes: `(57,)`, `(8,)`, `(12,)`, `(13,)`, `(8,)`, dtype: ``float64``
        kemcom's work arrays, set in place.
    tcut : np.ndarray, shape: `(6,)`, dtype: ``float64``
        nmlpar_mod.tcut.
    cmin, abstol, reltol : float
        nmlpar_mod's abundance floor and tolerances.
    kemmax : int
        nmlpar_mod.kemmax, the most iterations.

    Returns
    -------
    int
        0, or 1 (no convergence in kemmax iterations, or a zero pivot in SIMEQC: hcomp unchanged, the plain code
        reruns the call and stops the run).

    """
    # Fortran lines 97–128.
    wtsum = _kemcom_mean_abund_nb(hcompp, hs2, ibegin, iend, xsum)
    if ht[ibegin] < tcut[1]:
        for i in range(ibegin, iend + 1):                # labels 13, 11
            for j in range(1, 12):
                hcomp[j, i] = xsum[j]
        return 0                                         # GOTO 200

    # Fortran lines 134–223.
    delt = ddage * 1.0e-9
    dcmin = cmin
    icon = 0
    f3 = _kemcom_mean_rates_nb(hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr10, hr11, hr12, hf1, hs2, ibegin, iend,
                               wtsum, gr)
    f4 = 1.0 - f3

    # Fortran lines 227–254.
    x0[1] = xsum[1]
    x0[2] = xsum[4]
    x0[3] = xsum[2]
    x0[4] = xsum[5]
    x0[5] = xsum[6]
    x0[6] = xsum[7]
    x0[7] = xsum[9]
    k = ibegin - 1 if ibegin != 1 else ibegin
    w[1] = hcomp[1, k]
    w[2] = hcomp[4, k]
    w[3] = hcomp[2, k]
    w[4] = hcomp[5, k]
    w[5] = hcomp[6, k]
    w[6] = hcomp[7, k]
    w[7] = hcomp[9, k]

    while True:                                          # label 10
        # Fortran lines 264–360.
        _kemcom_residuals_nb(w, x0, gr, f3, f4, delt, a)
        _kemcom_jacobian_nb(w, gr, f3, f4, delt, a)
        if _kemcom_prune_nb(a) != 0:
            if _simeqc_nb(a, 8, 7) != 0:
                return 1                                 # label 1010 in SIMEQC: the plain code stops

        # Fortran lines 362–373.
        bigb = 0.0
        bigd = 0.0
        for i in range(1, 8):                            # label 30
            w[i] = w[i] - a[49 + i]
            if abs(a[49 + i]) >= bigd:
                bigd = abs(a[49 + i])
            if w[i] < dcmin:
                w[i] = 0.0
            else:
                xb = abs(a[49 + i] / w[i])
                if xb >= bigb:
                    bigb = xb

        # Fortran lines 374–389.
        if bigd >= abstol or bigb >= reltol:
            icon = icon + 1
            if icon >= kemmax:
                return 1                                 # the message and STOP 1, in the plain code
            continue                                     # GOTO 10
        break

    # Fortran lines 393–410.
    xo18 = xsum[11] + 18.0 * delt * gr[11] * w[3] * w[6]
    if hcompp[1, iend] < 5.0e-7:
        z = 1.0 - w[1] - w[2] - w[3]
    else:
        z = xsum[3]
    for iu in range(ibegin, iend + 1):                   # label 40
        hcomp[1, iu] = w[1]
        hcomp[4, iu] = w[2]
        hcomp[2, iu] = w[3]
        hcomp[5, iu] = w[4]
        hcomp[6, iu] = w[5]
        hcomp[7, iu] = w[6]
        hcomp[9, iu] = w[7]
        hcomp[3, iu] = z
        hcomp[11, iu] = xo18
    return 0
