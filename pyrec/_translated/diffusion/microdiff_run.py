"""Python version of microdiff_run.f (YREC 7be4133): one species diffused
over one step on the equally spaced grid, for MICRODIFF.

Functions
---------
microdiff_run : The routine (MICRODIFF_RUN): microdiff_run_core, compiled with Numba (accel.USE_NUMBA), plain
    otherwise, then its lines written.
microdiff_run_core : Its arithmetic, every array and namelist value an argument, each iteration's DXMAX and IMAX
    returned for the caller to write (format 90); with Numba, compiled from the same source as `_microdiff_run_nb`,
    calling the kernels of microdiff_cod, lax_wendrof1, lax_wendrof2, get_imp_diffco, and tridiag_gs (these
    loops in plain Python took a fifth of a diffusion run's settling time).

"""

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.diffusion import gravez_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.diffusion import microdiff_cod as microdiff_cod_m
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.diffusion import tridiag_gs as tridiag_gs_m
from pyrec._translated.diffusion.get_imp_diffco import _get_imp_diffco_nb, get_imp_diffco
from pyrec._translated.diffusion.lax_wendrof1 import _lax_wendrof1_nb, lax_wendrof1_core
from pyrec._translated.diffusion.lax_wendrof2 import _lax_wendrof2_nb, lax_wendrof2_core
from pyrec._translated.diffusion.microdiff_cod import _microdiff_cod_nb, microdiff_cod_core
from pyrec._translated.diffusion.tridiag_gs import _tridiag_gs_nb, tridiag_gs_core

JSON = dimensions_mod.json

# The Fortran's local arrays (SAVE).
ed = np.zeros(JSON + 1)
ed_h = np.zeros(JSON + 1)
ed_orig = np.zeros(JSON + 1)
ed_orig_h = np.zeros(JSON + 1)
ed_p = np.zeros(JSON + 1)
ed_prime = np.zeros(JSON + 1)
ecod1 = np.zeros(JSON + 1)
ecod1_h = np.zeros(JSON + 1)
ecod2 = np.zeros(JSON + 1)
ecod2_h = np.zeros(JSON + 1)
eqcod2x_h = np.zeros(JSON + 1)
alpha = np.zeros(JSON + 1)
a = np.zeros(JSON + 1)
b = np.zeros(JSON + 1)
c = np.zeros(JSON + 1)


def microdiff_run(dr: float, dt: float, stot: float, npt: int, em: np.ndarray, er: np.ndarray, eden: np.ndarray,
                  etem: np.ndarray, ehqpr: np.ndarray, edelr: np.ndarray, espec: np.ndarray, edxdr: np.ndarray,
                  em_h: np.ndarray, er_h: np.ndarray, eden_h: np.ndarray, etem_h: np.ndarray, ehqpr_h: np.ndarray,
                  edelr_h: np.ndarray, espec_h: np.ndarray, edxdr_h: np.ndarray, thea: float, thez: float,
                  j: int) -> None:
    """Diffuse species column j over one step on the equal grid: the
    advective term by the two-step Lax-Wendroff scheme, then the diffusive
    term implicitly (a tridiagonal solve, iterated up to NITER_GS times to
    the tolerance GRTOL). Replaces espec[j, 1..npt] by the change in the
    abundance.

    Translates: microdiff_run.f#MICRODIFF_RUN (7be4133)

    Arguments: the spacing dr; dt and stot in Bahcall and Loeb's units;
    npt grid points; the grid variables em, er, eden, etem, ehqpr, edelr
    and their midpoint versions (_h, npt - 1 of them); the abundances
    espec[k, i] and espec_h[k, i] (k = 1..3); the hydrogen gradient edxdr,
    edxdr_h (set by MICRODIFF_COD on the hydrogen call); the species'
    weight thea, charge thez and column j. Arrays have index 0 unused.

    Sets in place: espec[j, i] (the change), espec_h[j, i] (the half-step
    abundances), edxdr, edxdr_h. Returns nothing.

    """

    nml = nmlpar_mod
    mc = microdiff_cod_m
    cod_saved = (mc.atomwt, mc.zspec, mc.xfrac, mc.concen, mc.tcl, mc.tap, mc.tat, mc.tac, mc.facs, mc.aps, mc.ats,
                 mc.ahs, mc.ads, mc.hydcon)
    its_dx = np.zeros(max(nml.niter_gs, 0) + 1)
    its_imax = np.zeros(max(nml.niter_gs, 0) + 1, dtype=np.int64)
    kernel = _microdiff_run_nb if accel.USE_NUMBA else microdiff_run_core
    nit, converged, dxmax, imax, stop = kernel(
        dr, dt, stot, npt, em, er, eden, etem, ehqpr, edelr, espec, edxdr, em_h, er_h, eden_h, etem_h, ehqpr_h,
        edelr_h, espec_h, edxdr_h, thea, thez, j, constants_mod.c4pi, nml.niter_gs, nml.grtol, nml.fgry, nml.fgrz,
        constants_mod.cc13, nml.ldifz, gravez_mod.ecod1z, gravez_mod.ez_h, gravez_mod.ecod1z_h, gravez_mod.ez, ed,
        ed_h, ed_orig, ed_orig_h, ed_p, ed_prime, ecod1, ecod1_h, ecod2, ecod2_h, eqcod2x_h, alpha, a, b, c,
        tridiag_gs_m.gama, cod_saved, its_dx, its_imax)

    # Each iteration's line (format 90), then the stop of TRIDIAG_GS or the message of no convergence (Fortran
    # lines 184–196).
    ishort = iounits_mod.ishort
    for it in range(1, nit + 1):
        iounits_mod.write(ishort, f" ITERATION {it:3d} DXMAX "
                          f"{its_dx[it]:10.2E} IMAX {its_imax[it]:4d}")     # format 90
    if stop:
        raise SystemExit('#TRIDIA:SINGULAR MATRIX')
    if not converged:
        text = (f" MICRODIFF FAILED TO CONVERGE TO WITHIN "
                f"{nml.grtol:9.3E} IN {nml.niter_gs:3d}"
                f"ITERATIONS\n LAST ITERATION CHANGE IN D {dxmax:9.3E}"
                f" IN EQUALLY SPACED SHELL {imax:5d}")     # format 110
        iounits_mod.write(iounits_mod.iowr, text)
        iounits_mod.write(ishort, text)


def microdiff_run_core(dr: float, dt: float, stot: float, npt: int, em: np.ndarray, er: np.ndarray,
                       eden: np.ndarray, etem: np.ndarray, ehqpr: np.ndarray, edelr: np.ndarray, espec: np.ndarray,
                       edxdr: np.ndarray, em_h: np.ndarray, er_h: np.ndarray, eden_h: np.ndarray,
                       etem_h: np.ndarray, ehqpr_h: np.ndarray, edelr_h: np.ndarray, espec_h: np.ndarray,
                       edxdr_h: np.ndarray, thea: float, thez: float, j: int, c4pi: float, niter_gs: int,
                       grtol: float, fgry: float, fgrz: float, cc13: float, ldifz: bool, ecod1z: np.ndarray,
                       ez_h: np.ndarray, ecod1z_h: np.ndarray, ez: np.ndarray, ed: np.ndarray, ed_h: np.ndarray,
                       ed_orig: np.ndarray, ed_orig_h: np.ndarray, ed_p: np.ndarray, ed_prime: np.ndarray,
                       ecod1: np.ndarray, ecod1_h: np.ndarray, ecod2: np.ndarray, ecod2_h: np.ndarray,
                       eqcod2x_h: np.ndarray, alpha: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray,
                       gama: np.ndarray, cod_saved: tuple, its_dx: np.ndarray, its_imax: np.ndarray) -> tuple:
    """MICRODIFF_RUN's arithmetic, as microdiff_run: C4PI, the namelist's NITER_GS, GRTOL, FGRY, FGRZ, LDIFZ, CC13,
    gravez_mod's arrays, the routine's SAVE'd arrays, TRIDIAG_GS's GAMA, and MICRODIFF_COD's SAVE'd arrays
    (cod_saved, in microdiff_cod_core's order) as arguments. Each iteration's DXMAX and IMAX go into its_dx[it] and
    its_imax[it] (shape `(NITER_GS + 1,)`), for the caller's lines.

    Translates: microdiff_run.f#MICRODIFF_RUN (7be4133)

    Returns
    -------
    nit : int
        The iterations done.
    converged : bool
        Whether the last one met GRTOL.
    dxmax, imax : float, int
        The last iteration's largest change and its point.
    stop : int
        1 where TRIDIAG_GS stopped (a zero pivot; the caller raises), else 0.

    """

    # Dummy vectors for the diffusing element (Fortran lines 73–80).
    for i in range(1, npt):
        ed[i] = espec[j, i]
        ed_h[i] = espec_h[j, i]
    ed[npt] = espec[j, npt]

    # Its original run (Fortran lines 82–91).
    # Question (see the page): the comments name light elements.
    for i in range(1, npt):
        ed_orig[i] = ed[i]
        ed_orig_h[i] = ed_h[i]
    ed_orig[npt] = ed[npt]

    # LDOLI: the Lax-Wendroff routines do not use the old metal vectors
    # (Fortran lines 93–95).
    ldoli = True

    # Coefficients at the grid points (Fortran lines 97–102).
    microdiff_cod_core(npt, espec, er, eden, etem, ehqpr, edelr, ecod1, ecod2, edxdr, thea, thez, j, fgry, fgrz, cc13,
                       *cod_saved)

    # Lax-Wendroff, first half step: the change at the midpoints, and the
    # half-step abundances (Fortran lines 104–117).
    lax_wendrof1_core(dt, ecod1, em, npt, stot, ed_h, ldoli, c4pi, ldifz, ecod1z, ez_h)
    for i in range(1, npt):
        espec_h[j, i] = ed_orig_h[i] + ed_h[i]

    # Coefficients at the npt - 1 midpoints, from the provisional solution
    # (Fortran lines 119–125).
    npt2 = npt - 1
    microdiff_cod_core(npt2, espec_h, er_h, eden_h, etem_h, ehqpr_h, edelr_h, ecod1_h, ecod2_h, edxdr_h, thea, thez, j,
                       fgry, fgrz, cc13, *cod_saved)

    # Lax-Wendroff, full step at the points (Fortran lines 127–133).
    lax_wendrof2_core(dt, ecod1_h, em_h, ed, npt, stot, ldoli, c4pi, ldifz, ecod1z_h, ez)

    # The implicit term: ed_p is the abundance at the start of the step,
    # ed_prime the abundance without the second term (Fortran lines
    # 135–143).
    for i in range(1, npt + 1):
        ed_p[i] = ed_orig[i]
        ed_prime[i] = ed[i]

    # ALPHA, the factor in front of the diffusion coefficients (Fortran
    # lines 144–150).
    fac = c4pi * dt / dr
    alpha[1] = fac / em_h[1]
    for i in range(2, npt):
        alpha[i] = fac / (em_h[i] - em_h[i - 1])
    alpha[npt] = fac / (stot - em_h[npt - 1])

    # The iteration for the new run of abundances (Fortran lines 151–197).
    # Question (see the page): every iteration solves the same system.
    # Suspected bug (see the page): with NITER_GS = 0 the Fortran prints
    # DXMAX and IMAX left from an earlier call; here they are 0.
    converged = False
    dxmax = 0.0
    imax = 0
    nit = 0
    for it in range(1, niter_gs + 1):        # loop 100
        # The change at the midpoints (Fortran lines 153–157).
        # Suspected bug (see the page): midpoint i is taken between points
        # i-1 and i here, between i and i+1 in MICRODIFF_MTE.
        for i in range(2, npt + 1):
            ed_h[i] = 0.5 * (ed[i] + ed[i - 1] - ed_p[i] - ed_p[i - 1])

        # Store the current run in ed_p, and zero eqcod2x_h, used only by
        # GRSETT (Fortran lines 158–166).
        for i in range(1, npt):
            ed_p[i] = ed[i]
            eqcod2x_h[i] = 0.0
        ed_p[npt] = ed[npt]

        # The tridiagonal system and its solution (Fortran lines 167–174).
        get_imp_diffco(alpha, ecod2_h, ed_h, eqcod2x_h, a, b, c, npt)
        if tridiag_gs_core(a, b, c, ed_prime, npt, ed, gama):
            return nit, converged, dxmax, imax, 1

        # The convergence test (Fortran lines 176–190).
        # Suspected bug (see the page): the largest signed change, not
        # |change|.
        dxmax = 0.0
        imax = 0
        for i in range(1, npt + 1):
            dx = ed[i] - ed_p[i]
            if dx > dxmax:
                dxmax = dx
                imax = i
        # Format 90, written by the caller.
        nit = it
        its_dx[it] = dxmax
        its_imax[it] = imax
        if dxmax < grtol:
            converged = True
            break                                           # GOTO 120

    # Not converged (Fortran lines 192–196): the message, written by the caller.

    # Label 120: the change in the diffused element (Fortran lines
    # 199–202).
    for i in range(1, npt + 1):
        espec[j, i] = ed[i] - ed_orig[i]
    return nit, converged, dxmax, imax, 0


_microdiff_run_nb = accel.njit_as(microdiff_run_core, microdiff_cod_core=_microdiff_cod_nb,
                                  lax_wendrof1_core=_lax_wendrof1_nb, lax_wendrof2_core=_lax_wendrof2_nb,
                                  get_imp_diffco=_get_imp_diffco_nb, tridiag_gs_core=_tridiag_gs_nb)
