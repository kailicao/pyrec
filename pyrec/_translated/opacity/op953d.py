"""Python version of op953d.f (YREC 7be4133): the OPAL95 opacity from the
table at the model's Z.

Functions
---------
op953d_extrap : Log kappa extrapolated in log R beyond the table's edge (Fortran lines 54–68).
op953d : The routine (its Numba kernel when accel.USE_NUMBA).
_op953d_nb : The kernel; getopal95's kernel calls it directly.

Constants
---------
NWK : The rows of the kernel's work array (the five local arrays, each of 5).

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.opacity import llot95_mod
from pyrec._translated.opacity import op95interp_mod

# The Fortran's local arrays (SAVE).
c = np.zeros(5)
qc = np.zeros(5)
cc = np.zeros(5)
cct = np.zeros(5)
ccd = np.zeros(5)
NWK = 5                     # the kernel's work array's rows (c, qc, cc, cct, ccd)
_wk = np.zeros((NWK, 5))    # the kernel's work array, for this routine's own call


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def op953d_extrap(c: np.ndarray, qc: np.ndarray, lextl: bool, lexth: bool, lexh: np.ndarray, rho_t63l: float,
                  rho_t63ll: float, rlh: np.ndarray) -> None:
    """Outside the table in rho: log kappa at the four T extrapolated with the slope at the edge (Fortran lines
    54–68).

    Parameters
    ----------
    c : np.ndarray, shape: `(5,)`, dtype: ``float64``
        Log kappa at the four T (index 0 unused); changed in place.
    qc : np.ndarray, shape: `(5,)`, dtype: ``float64``
        Dlog kappa/dlog R at the four T.
    lextl, lexth : bool
        op95interp_mod's LEXTL (below the table in R, at every T) and LEXTH (above it at some T).
    lexh : np.ndarray, shape: `(5,)`, dtype: ``bool``
        op95interp_mod's LEXH: above the table at that T (index 0 unused).
    rho_t63l, rho_t63ll : float
        op95interp_mod's log R = log(rho/T6^3) and the table's lowest log R.
    rlh : np.ndarray, shape: `(5,)`, dtype: ``float64``
        op95interp_mod's RLH: the table's highest log R at each T.

    """
    if lextl:
        deltar = rho_t63l - rho_t63ll
        for i in range(1, 5):
            c[i] = c[i] + deltar * qc[i]
    elif lexth:
        for i in range(1, 5):
            if lexh[i]:
                deltar = rho_t63l - rlh[i]
                c[i] = c[i] + deltar * qc[i]


_op953d_extrap_nb = accel.njit(op953d_extrap, _nrt=False)


def op953d(o: float, ol: float, qod: float, qot: float) -> tuple[float, float, float, float]:
    """Get the OPAL95 opacity from the table pre-interpolated to the
    model's Z (MHP 7/98): as OP952D (log R, then log T) for each of the four
    nearest X tables, then four-point interpolation in X, with the indices
    and weights GETOPAL95 left in op95interp_mod.

    Translates: op953d.f#OP953D (7be4133)

    Parameters
    ----------
    o, ol, qod, qot : float
        Output only (passed in with any value).

    Returns
    -------
    o, ol, qod, qot : float
        kappa, log10 kappa, dlog kappa/dlog rho, and dlog kappa/dlog T (at
        constant rho).

    """

    im = op95interp_mod
    if accel.USE_NUMBA:
        return _op953d_nb(im.jx, im.jt, im.jd, im.bd, im.bdd, im.bt, im.btt, im.bx, im.lextl, im.lexth, im.lexh,
                          im.rho_t63l, im.rho_t63ll, im.rlh, llot95_mod.cappa, _wk)
    cappa = llot95_mod.cappa

    # Find the opacity at each of the 4 nearby values of X (Fortran lines 39–75).
    for j in range(1, 5):
        ix = im.jx[1, j]
        # For each X, log kappa and its slope in log R at four values of T
        # (Fortran lines 42–52).
        for i in range(1, 5):
            it = im.jt + i - 1
            id_ = im.jd[i]
            c[i] = (im.bd[i, 1] * cappa[ix, it, id_]
                    + im.bd[i, 2] * cappa[ix, it, id_ + 1]
                    + im.bd[i, 3] * cappa[ix, it, id_ + 2]
                    + im.bd[i, 4] * cappa[ix, it, id_ + 3])
            qc[i] = (im.bdd[i, 1] * cappa[ix, it, id_]
                     + im.bdd[i, 2] * cappa[ix, it, id_ + 1]
                     + im.bdd[i, 3] * cappa[ix, it, id_ + 2]
                     + im.bdd[i, 4] * cappa[ix, it, id_ + 3])

        # Outside the table in rho: extrapolate with the slope at the edge
        # (Fortran lines 54–68).
        op953d_extrap(c, qc, im.lextl, im.lexth, im.lexh, im.rho_t63l, im.rho_t63ll, im.rlh)

        # Interpolate in T (Fortran lines 70–74).
        cc[j] = (im.bt[1] * c[1] + im.bt[2] * c[2] + im.bt[3] * c[3]
                 + im.bt[4] * c[4])
        cct[j] = (im.btt[1] * c[1] + im.btt[2] * c[2] + im.btt[3] * c[3]
                  + im.btt[4] * c[4])
        ccd[j] = (im.bt[1] * qc[1] + im.bt[2] * qc[2] + im.bt[3] * qc[3]
                  + im.bt[4] * qc[4])

    # Interpolate in X (Fortran lines 77–84).
    bx = im.bx
    ol = bx[1, 1] * cc[1] + bx[1, 2] * cc[2] + bx[1, 3] * cc[3] + bx[1, 4] * cc[4]
    qot = (bx[1, 1] * cct[1] + bx[1, 2] * cct[2] + bx[1, 3] * cct[3]
           + bx[1, 4] * cct[4])
    qod = (bx[1, 1] * ccd[1] + bx[1, 2] * ccd[2] + bx[1, 3] * ccd[3]
           + bx[1, 4] * ccd[4])

    # From the derivative at fixed R to the derivative at fixed rho
    # (Fortran lines 86–87).
    qot = qot - 3.0 * qod
    o = 10.0**ol
    return o, ol, qod, qot


# --- The Numba kernel (accel.py) -----------------------------------------------------------------------------------
# The statements above, with op95interp_mod's state and the table passed in (the module's arrays are read only).

@accel.njit(_nrt=False)
def _op953d_nb(jx: np.ndarray, jt: int, jd: np.ndarray, bd: np.ndarray, bdd: np.ndarray, bt: np.ndarray,
            btt: np.ndarray, bx: np.ndarray, lextl: bool, lexth: bool, lexh: np.ndarray, rho_t63l: float,
            rho_t63ll: float, rlh: np.ndarray, cappa: np.ndarray, wk: np.ndarray) -> tuple[float, float, float, float]:
    """op953d's kernel (Fortran lines 39–87): op95interp_mod's stencil and weights (jx ... rlh, as the module
    names them) and llot95_mod's CAPPA passed in, read only; returns (o, ol, qod, qot) as op953d. The local arrays
    C, QC, CC, CCT, CCD are the rows of wk (shape `(NWK, 5)` or more, ``float64``), passed in so that the kernel
    allocates nothing (it runs without reference counting in the chains)."""
    c = wk[0]
    qc = wk[1]
    cc = wk[2]
    cct = wk[3]
    ccd = wk[4]
    for j in range(1, 5):
        ix = jx[1, j]
        for i in range(1, 5):
            it = jt + i - 1
            id_ = jd[i]
            c[i] = (bd[i, 1] * cappa[ix, it, id_]
                    + bd[i, 2] * cappa[ix, it, id_ + 1]
                    + bd[i, 3] * cappa[ix, it, id_ + 2]
                    + bd[i, 4] * cappa[ix, it, id_ + 3])
            qc[i] = (bdd[i, 1] * cappa[ix, it, id_]
                     + bdd[i, 2] * cappa[ix, it, id_ + 1]
                     + bdd[i, 3] * cappa[ix, it, id_ + 2]
                     + bdd[i, 4] * cappa[ix, it, id_ + 3])
        _op953d_extrap_nb(c, qc, lextl, lexth, lexh, rho_t63l, rho_t63ll, rlh)
        cc[j] = (bt[1] * c[1] + bt[2] * c[2] + bt[3] * c[3]
                 + bt[4] * c[4])
        cct[j] = (btt[1] * c[1] + btt[2] * c[2] + btt[3] * c[3]
                  + btt[4] * c[4])
        ccd[j] = (bt[1] * qc[1] + bt[2] * qc[2] + bt[3] * qc[3]
                  + bt[4] * qc[4])
    ol = bx[1, 1] * cc[1] + bx[1, 2] * cc[2] + bx[1, 3] * cc[3] + bx[1, 4] * cc[4]
    qot = (bx[1, 1] * cct[1] + bx[1, 2] * cct[2] + bx[1, 3] * cct[3]
           + bx[1, 4] * cct[4])
    qod = (bx[1, 1] * ccd[1] + bx[1, 2] * ccd[2] + bx[1, 3] * ccd[3]
           + bx[1, 4] * ccd[4])
    qot = qot - 3.0 * qod
    o = 10.0**ol
    return o, ol, qod, qot
