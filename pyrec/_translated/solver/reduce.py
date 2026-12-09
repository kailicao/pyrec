"""Python version of reduce.f (YREC 7be4133): one step of the Henyey
elimination, for the pair of shells (i-1, i).

Functions
---------
reduce : One elimination step (the routine; its kernel when accel.USE_NUMBA).
_reduce_nb : reduce's Numba kernel, the same operations compiled (called by coefft's).

Variables
---------
q : The work matrix Q(4,4) (SAVE).

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod

# The work matrix Q(4,4) (SAVE; only columns 1-2 are used).
q = np.zeros((5, 5))


def reduce(i: int, hha: np.ndarray, hhb: np.ndarray, hl: np.ndarray, hmax: np.ndarray, hp: np.ndarray, hr: np.ndarray,
           hs: np.ndarray, ht: np.ndarray, qp0: float, qp: float, qpr0: float, qpr: float, qpp0: float, qpp: float,
           qt0: float, qt: float, qtr0: float, qtr: float, qtl0: float, qtl: float, qtp0: float, qtp: float,
           qtt0: float, qtt: float, qr0: float, qr: float, qrr0: float, qrr: float, qrp0: float, qrp: float,
           qrt0: float, qrt: float, ql0: float, ql: float, qlp0: float, qlp: float, qlt0: float, qlt: float) -> None:
    """Form the residuals of the four trapezoidal difference equations
    (P, T, R, L) between shells i-1 and i, and eliminate the unknowns of
    shell i-1, leaving x_k = HHB(k,i) - HHA(k,1,i) dP_i - HHA(k,2,i) dT_i
    for x = (dP_{i-1}, dT_{i-1}, dR_i, dL_i).

    Translates: reduce.f#REDUCE (7be4133)

    Parameters
    ----------
    i : int
        The shell.
    hha : np.ndarray, shape: `(5, 3, JSON + 1)`, dtype: ``float64``
        Set in place at shell i (read at i-1): the eliminated coefficients.
    hhb : np.ndarray, shape: `(5, JSON + 1)`, dtype: ``float64``
        Set in place at shell i (read at i-1): the right-hand sides.
    hl, hp, hr, hs, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model: L, log P, log r, the mass coordinate, and log T.
    hmax : np.ndarray, shape: `(5,)`, dtype: ``float64``
        Updated in place: the largest residuals, hmax[1..4].
    qp0, qp, qpr0, qpr, qpp0, qpp, qt0, qt, qtr0, qtr, qtl0, qtl, qtp0, qtp, qtt0, qtt : float
        The P and T equations' right-hand sides at i-1 (...0) and at i, and their derivatives (qpr is d f_P / d R,
        and so on).
    qr0, qr, qrr0, qrr, qrp0, qrp, qrt0, qrt, ql0, ql, qlp0, qlp, qlt0, qlt : float
        The same for the R and L equations.

    """
    if accel.USE_NUMBA:
        _reduce_nb(i, hha, hhb, hl, hmax, hp, hr, hs, ht, qp0, qp, qpr0, qpr, qpp0, qpp, qt0, qt, qtr0, qtr, qtl0, qtl,
                   qtp0, qtp, qtt0, qtt, qr0, qr, qrr0, qrr, qrp0, qrp, qrt0, qrt, ql0, ql, qlp0, qlp, qlt0, qlt,
                   constants_mod.cln, q)
        return

    # Residuals of the trapezoidal rule (Fortran lines 31–41).
    sd05 = 0.5 * (hs[i] - hs[i - 1])
    hhb[1, i] = sd05 * (qp0 + qp) - (hp[i] - hp[i - 1])
    hmax[1] = max(hmax[1], abs(hhb[1, i]))
    hhb[2, i] = sd05 * (qt0 + qt) - (ht[i] - ht[i - 1])
    hmax[2] = max(hmax[2], abs(hhb[2, i]))
    hhb[3, i] = sd05 * (qr0 + qr) - (hr[i] - hr[i - 1])
    hmax[3] = max(hmax[3], abs(hhb[3, i]))
    hhb[4, i] = sd05 * (ql0 + ql) - (hl[i] - hl[i - 1])
    hmax[4] = max(hmax[4], abs(hhb[4, i]))
    sd05 = sd05 * constants_mod.cln

    # Columns 1 and 2: substitute dR_{i-1}, dL_{i-1} from the last call
    # (Fortran lines 42–58, 61–62).
    pivot = -sd05 * qpr0
    q[1, 1] = (-1.0 - sd05 * qpp0) - pivot * hha[3, 1, i - 1]
    q[1, 2] = - pivot * hha[3, 2, i - 1]
    hhb[1, i] = hhb[1, i] - pivot * hhb[3, i - 1]
    pivot = -sd05 * qtr0
    pivotb = -sd05 * qtl0
    q[2, 1] = (-sd05 * qtp0 - pivot * hha[3, 1, i - 1]
               - pivotb * hha[4, 1, i - 1])
    q[2, 2] = ((-1.0 - sd05 * qtt0) - pivot * hha[3, 2, i - 1]
               - pivotb * hha[4, 2, i - 1])
    hhb[2, i] = hhb[2, i] - pivot * hhb[3, i - 1] - pivotb * hhb[4, i - 1]
    pivot = -1.0 - sd05 * qrr0
    q[3, 1] = -sd05 * qrp0 - pivot * hha[3, 1, i - 1]
    q[3, 2] = -sd05 * qrt0 - pivot * hha[3, 2, i - 1]
    hhb[3, i] = hhb[3, i] - pivot * hhb[3, i - 1]
    q[4, 1] = -sd05 * qlp0 + hha[4, 1, i - 1]
    q[4, 2] = -sd05 * qlt0 + hha[4, 2, i - 1]
    hhb[4, i] = hhb[4, i] + hhb[4, i - 1]
    hha[4, 1, i] = -sd05 * qlp
    hha[4, 2, i] = -sd05 * qlt

    # Pivot on row 4 and column 6 (dL_i) (Fortran lines 63–68).
    pivot = -sd05 * qtl
    q[2, 1] = q[2, 1] - pivot * q[4, 1]
    q[2, 2] = q[2, 2] - pivot * q[4, 2]
    hhb[2, i] = hhb[2, i] - pivot * hhb[4, i]
    hha[2, 1, i] = -sd05 * qtp - pivot * hha[4, 1, i]
    hha[2, 2, i] = (1.0 - sd05 * qtt) - pivot * hha[4, 2, i]

    # Pivot on row 3 and column 5 (dR_i) (Fortran lines 69–88).
    div = 1.0 / (1.0 - sd05 * qrr)
    q[3, 1] = q[3, 1] * div
    q[3, 2] = q[3, 2] * div
    hhb[3, i] = hhb[3, i] * div
    div = -sd05 * div
    hha[3, 1, i] = div * qrp
    hha[3, 2, i] = div * qrt
    pivot = -sd05 * qpr
    q[1, 1] = q[1, 1] - pivot * q[3, 1]
    q[1, 2] = q[1, 2] - pivot * q[3, 2]
    hhb[1, i] = hhb[1, i] - pivot * hhb[3, i]
    hha[1, 1, i] = (1.0 - sd05 * qpp) - pivot * hha[3, 1, i]
    hha[1, 2, i] = - pivot * hha[3, 2, i]
    pivot = -sd05 * qtr
    q[2, 1] = q[2, 1] - pivot * q[3, 1]
    q[2, 2] = q[2, 2] - pivot * q[3, 2]
    hhb[2, i] = hhb[2, i] - pivot * hhb[3, i]
    hha[2, 1, i] = hha[2, 1, i] - pivot * hha[3, 1, i]
    hha[2, 2, i] = hha[2, 2, i] - pivot * hha[3, 2, i]

    # Pivot on row 2 and column 4 (dT_{i-1}) (Fortran lines 89–101).
    # Question (see the page): no check for a zero pivot.
    div = 1.0 / q[2, 2]
    q[2, 1] = q[2, 1] * div
    hhb[2, i] = hhb[2, i] * div
    hha[2, 1, i] = hha[2, 1, i] * div
    hha[2, 2, i] = hha[2, 2, i] * div
    for j in range(1, 5):
        if j == 2:
            continue
        q[j, 1] = q[j, 1] - q[j, 2] * q[2, 1]
        hhb[j, i] = hhb[j, i] - q[j, 2] * hhb[2, i]
        hha[j, 1, i] = hha[j, 1, i] - q[j, 2] * hha[2, 1, i]
        hha[j, 2, i] = hha[j, 2, i] - q[j, 2] * hha[2, 2, i]

    # Pivot on row 1 and column 3 (dP_{i-1}) (Fortran lines 102–111).
    div = 1.0 / q[1, 1]
    hhb[1, i] = hhb[1, i] * div
    hha[1, 1, i] = hha[1, 1, i] * div
    hha[1, 2, i] = hha[1, 2, i] * div
    for j in range(2, 5):
        hhb[j, i] = hhb[j, i] - q[j, 1] * hhb[1, i]
        hha[j, 1, i] = hha[j, 1, i] - q[j, 1] * hha[1, 1, i]
        hha[j, 2, i] = hha[j, 2, i] - q[j, 1] * hha[1, 2, i]


@accel.njit(_nrt=False)
def _reduce_nb(i: int, hha: np.ndarray, hhb: np.ndarray, hl: np.ndarray, hmax: np.ndarray, hp: np.ndarray,
               hr: np.ndarray, hs: np.ndarray, ht: np.ndarray, qp0: float, qp: float, qpr0: float, qpr: float,
               qpp0: float, qpp: float, qt0: float, qt: float, qtr0: float, qtr: float, qtl0: float, qtl: float,
               qtp0: float, qtp: float, qtt0: float, qtt: float, qr0: float, qr: float, qrr0: float, qrr: float,
               qrp0: float, qrp: float, qrt0: float, qrt: float, ql0: float, ql: float, qlp0: float, qlp: float,
               qlt0: float, qlt: float, cln: float, q: np.ndarray) -> None:
    """reduce's kernel: the same operations, compiled (docs/conventions.md, Numba), the work matrix q and CLN
    (constants_mod) passed in, the other arguments as reduce's; callable from other kernels (coefft's)."""
    # Residuals of the trapezoidal rule (Fortran lines 31–41).
    sd05 = 0.5 * (hs[i] - hs[i - 1])
    hhb[1, i] = sd05 * (qp0 + qp) - (hp[i] - hp[i - 1])
    hmax[1] = max(hmax[1], abs(hhb[1, i]))
    hhb[2, i] = sd05 * (qt0 + qt) - (ht[i] - ht[i - 1])
    hmax[2] = max(hmax[2], abs(hhb[2, i]))
    hhb[3, i] = sd05 * (qr0 + qr) - (hr[i] - hr[i - 1])
    hmax[3] = max(hmax[3], abs(hhb[3, i]))
    hhb[4, i] = sd05 * (ql0 + ql) - (hl[i] - hl[i - 1])
    hmax[4] = max(hmax[4], abs(hhb[4, i]))
    sd05 = sd05 * cln

    # Columns 1 and 2: substitute dR_{i-1}, dL_{i-1} from the last call
    # (Fortran lines 42–58, 61–62).
    pivot = -sd05 * qpr0
    q[1, 1] = (-1.0 - sd05 * qpp0) - pivot * hha[3, 1, i - 1]
    q[1, 2] = - pivot * hha[3, 2, i - 1]
    hhb[1, i] = hhb[1, i] - pivot * hhb[3, i - 1]
    pivot = -sd05 * qtr0
    pivotb = -sd05 * qtl0
    q[2, 1] = (-sd05 * qtp0 - pivot * hha[3, 1, i - 1]
               - pivotb * hha[4, 1, i - 1])
    q[2, 2] = ((-1.0 - sd05 * qtt0) - pivot * hha[3, 2, i - 1]
               - pivotb * hha[4, 2, i - 1])
    hhb[2, i] = hhb[2, i] - pivot * hhb[3, i - 1] - pivotb * hhb[4, i - 1]
    pivot = -1.0 - sd05 * qrr0
    q[3, 1] = -sd05 * qrp0 - pivot * hha[3, 1, i - 1]
    q[3, 2] = -sd05 * qrt0 - pivot * hha[3, 2, i - 1]
    hhb[3, i] = hhb[3, i] - pivot * hhb[3, i - 1]
    q[4, 1] = -sd05 * qlp0 + hha[4, 1, i - 1]
    q[4, 2] = -sd05 * qlt0 + hha[4, 2, i - 1]
    hhb[4, i] = hhb[4, i] + hhb[4, i - 1]
    hha[4, 1, i] = -sd05 * qlp
    hha[4, 2, i] = -sd05 * qlt

    # Pivot on row 4 and column 6 (dL_i) (Fortran lines 63–68).
    pivot = -sd05 * qtl
    q[2, 1] = q[2, 1] - pivot * q[4, 1]
    q[2, 2] = q[2, 2] - pivot * q[4, 2]
    hhb[2, i] = hhb[2, i] - pivot * hhb[4, i]
    hha[2, 1, i] = -sd05 * qtp - pivot * hha[4, 1, i]
    hha[2, 2, i] = (1.0 - sd05 * qtt) - pivot * hha[4, 2, i]

    # Pivot on row 3 and column 5 (dR_i) (Fortran lines 69–88).
    div = 1.0 / (1.0 - sd05 * qrr)
    q[3, 1] = q[3, 1] * div
    q[3, 2] = q[3, 2] * div
    hhb[3, i] = hhb[3, i] * div
    div = -sd05 * div
    hha[3, 1, i] = div * qrp
    hha[3, 2, i] = div * qrt
    pivot = -sd05 * qpr
    q[1, 1] = q[1, 1] - pivot * q[3, 1]
    q[1, 2] = q[1, 2] - pivot * q[3, 2]
    hhb[1, i] = hhb[1, i] - pivot * hhb[3, i]
    hha[1, 1, i] = (1.0 - sd05 * qpp) - pivot * hha[3, 1, i]
    hha[1, 2, i] = - pivot * hha[3, 2, i]
    pivot = -sd05 * qtr
    q[2, 1] = q[2, 1] - pivot * q[3, 1]
    q[2, 2] = q[2, 2] - pivot * q[3, 2]
    hhb[2, i] = hhb[2, i] - pivot * hhb[3, i]
    hha[2, 1, i] = hha[2, 1, i] - pivot * hha[3, 1, i]
    hha[2, 2, i] = hha[2, 2, i] - pivot * hha[3, 2, i]

    # Pivot on row 2 and column 4 (dT_{i-1}) (Fortran lines 89–101).
    # Question (see the page): no check for a zero pivot.
    div = 1.0 / q[2, 2]
    q[2, 1] = q[2, 1] * div
    hhb[2, i] = hhb[2, i] * div
    hha[2, 1, i] = hha[2, 1, i] * div
    hha[2, 2, i] = hha[2, 2, i] * div
    for j in range(1, 5):
        if j == 2:
            continue
        q[j, 1] = q[j, 1] - q[j, 2] * q[2, 1]
        hhb[j, i] = hhb[j, i] - q[j, 2] * hhb[2, i]
        hha[j, 1, i] = hha[j, 1, i] - q[j, 2] * hha[2, 1, i]
        hha[j, 2, i] = hha[j, 2, i] - q[j, 2] * hha[2, 2, i]

    # Pivot on row 1 and column 3 (dP_{i-1}) (Fortran lines 102–111).
    div = 1.0 / q[1, 1]
    hhb[1, i] = hhb[1, i] * div
    hha[1, 1, i] = hha[1, 1, i] * div
    hha[1, 2, i] = hha[1, 2, i] * div
    for j in range(2, 5):
        hhb[j, i] = hhb[j, i] - q[j, 1] * hhb[1, i]
        hha[j, 1, i] = hha[j, 1, i] - q[j, 1] * hha[1, 1, i]
        hha[j, 2, i] = hha[j, 2, i] - q[j, 1] * hha[1, 2, i]
