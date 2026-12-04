"""Python version of op954d.f (YREC development, 7be4133): the OPAL 1995
opacity from the full set of tables, by interpolation in Z, X, T and R.

Functions
---------
op954d : The routine (OP954D): op954d_core on the modules' values.
op954d_core : Its arithmetic, every array and scalar an argument; with Numba, compiled from the same source as
    `_op954d_nb`, which getopal95's kernel calls on its 4D path (Nov 20, 2026: in plain Python, the 4D path took
    most of a diffusion run's time, once settling had moved Z off the surface table's).

"""

import numpy as np

from pyrec_oop import accel
from pyrec_oop.opacity import llot95a_mod
from pyrec_oop.opacity import op95interp_mod

# OP954D has SAVE: its work arrays are kept between calls.
c = np.zeros(5)
qc = np.zeros(5)
cc = np.zeros(5)
cct = np.zeros(5)
ccd = np.zeros(5)
cz = np.zeros(5)
czt = np.zeros(5)
czd = np.zeros(5)


def op954d(o: float, ol: float, qod: float, qot: float) -> tuple[float, float, float, float]:
    """The OPAL95 opacity at the current point from the full set of tables
    (MHP 7/98): the log R and log T interpolation of OP952D for each of the
    4 x 4 nearest (Z, X) tables, then four-point interpolation in X and in
    Z, with the indices and weights GETOPAL95 left in OP95INTERP_MOD.

    Translates: op954d.f#OP954D (7be4133)

    Arguments: o, ol, qod, qot (set only; any value).

    Returns (o, ol, qod, qot): the opacity kappa, log10 kappa, and
    dlog kappa/dlog rho and dlog kappa/dlog T at constant rho.

    """

    ip = op95interp_mod
    core = _op954d_nb if accel.USE_NUMBA else op954d_core   # the kernel from plain callers too (Nov 20, 2026)
    return core(llot95a_mod.nz, ip.jz, ip.jx, ip.jt, ip.jd, ip.bd, ip.bdd, ip.bt, ip.btt, ip.bx, ip.bz, ip.lextl,
                ip.lexth, ip.lexh, ip.rho_t63l, ip.rho_t63ll, ip.rlh, llot95a_mod.cappa2, c, qc, cc, cct, ccd, cz, czt,
                czd)


def op954d_core(nz: np.ndarray, jz: int, jx: np.ndarray, jt: int, jd: np.ndarray, bd: np.ndarray, bdd: np.ndarray,
                bt: np.ndarray, btt: np.ndarray, bx: np.ndarray, bz: np.ndarray, lextl: bool, lexth: bool,
                lexh: np.ndarray, rho_t63l: float, rho_t63ll: float, rlh: np.ndarray, cappa2: np.ndarray,
                c: np.ndarray, qc: np.ndarray, cc: np.ndarray, cct: np.ndarray, ccd: np.ndarray, cz: np.ndarray,
                czt: np.ndarray, czd: np.ndarray) -> tuple[float, float, float, float]:
    """OP954D's arithmetic, as op954d: op95interp_mod's indices, weights, and flags, llot95a_mod's NZ and CAPPA2, and
    the routine's SAVE'd work arrays (C ... CZD, each of 5) as arguments, so that the same source compiles as a
    kernel. Returns (o, ol, qod, qot).

    Translates: op954d.f#OP954D (7be4133)

    """

    # Find the opacity at each of the 4 nearby values of Z (Fortran lines 44–100).
    for k in range(1, 5):
        # Suspected bug (see LL95TBL's page): at Z = 0.08 and 0.1 the slot
        # of X = 0 holds a table at X = 1-Z of the previous Z.
        iz = nz[jz + k - 1]
        # Find the opacity at each of the 4 nearby values of X (Fortran lines 47–90).
        for j in range(1, 5):
            ixz = jx[k, j] + iz
            # For each X, kappa at 4 values of T (Fortran lines 50–64).
            for i in range(1, 5):
                it = jt + i - 1
                # For each T, kappa at 4 values of R.
                id_ = jd[i]
                # log kappa at the desired rho for each of the 4 T.
                c[i] = (bd[i, 1] * cappa2[ixz, it, id_]
                        + bd[i, 2] * cappa2[ixz, it, id_ + 1]
                        + bd[i, 3] * cappa2[ixz, it, id_ + 2]
                        + bd[i, 4] * cappa2[ixz, it, id_ + 3])
                # dlog kappa/dlog R for each of the 4 T.
                qc[i] = (bdd[i, 1] * cappa2[ixz, it, id_]
                         + bdd[i, 2] * cappa2[ixz, it, id_ + 1]
                         + bdd[i, 3] * cappa2[ixz, it, id_ + 2]
                         + bdd[i, 4] * cappa2[ixz, it, id_ + 3])

            # Rho outside the table: extrapolate linearly with the
            # derivative at the boundary (Fortran lines 66–80).
            if lextl:
                deltar = rho_t63l - rho_t63ll
                for i in range(1, 5):
                    c[i] = c[i] + deltar * qc[i]
            elif lexth:
                for i in range(1, 5):
                    if lexh[i]:
                        deltar = rho_t63l - rlh[i]
                        c[i] = c[i] + deltar * qc[i]

            # Interpolate in T: log kappa, dlog kappa/dlog T, and
            # dlog kappa/dlog R (Fortran lines 82–89).
            cc[j] = bt[1] * c[1] + bt[2] * c[2] + bt[3] * c[3] + bt[4] * c[4]
            cct[j] = (btt[1] * c[1] + btt[2] * c[2] + btt[3] * c[3]
                      + btt[4] * c[4])
            ccd[j] = (bt[1] * qc[1] + bt[2] * qc[2] + bt[3] * qc[3]
                      + bt[4] * qc[4])

        # Interpolate in X: log kappa, QOT and QOD (Fortran lines 92–99).
        cz[k] = (bx[k, 1] * cc[1] + bx[k, 2] * cc[2] + bx[k, 3] * cc[3]
                 + bx[k, 4] * cc[4])
        czt[k] = (bx[k, 1] * cct[1] + bx[k, 2] * cct[2] + bx[k, 3] * cct[3]
                  + bx[k, 4] * cct[4])
        czd[k] = (bx[k, 1] * ccd[1] + bx[k, 2] * ccd[2] + bx[k, 3] * ccd[3]
                  + bx[k, 4] * ccd[4])

    # Interpolate in Z (Fortran lines 102–109).
    ol = bz[1] * cz[1] + bz[2] * cz[2] + bz[3] * cz[3] + bz[4] * cz[4]
    qot = bz[1] * czt[1] + bz[2] * czt[2] + bz[3] * czt[3] + bz[4] * czt[4]
    qod = bz[1] * czd[1] + bz[2] * czd[2] + bz[3] * czd[3] + bz[4] * czd[4]

    # From the derivative at fixed R to the derivative at fixed rho
    # (Fortran lines 111–112).
    qot = qot - 3.0 * qod
    o = 10.0**ol
    return o, ol, qod, qot


_op954d_nb = accel.njit(op954d_core, _nrt=False)
