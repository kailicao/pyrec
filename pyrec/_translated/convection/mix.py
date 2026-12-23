"""Python version of mix.f (YREC 7be4133): the composition over one time
step (burning, mixing, semiconvection, settling, deuterium).

Functions
---------
mix_zone_line : The line of format 110 (the mixed zones), as gfortran writes it.
mix_zones_mean : Each convection zone mixed to its mass-weighted mean (DO 100).
mix_clean : The abundances clipped to [0, 1], Z and Y renormalized (DO 180).
mix_burn : The burning rates and the implicit or explicit burning over the zones (Fortran lines 173–351).
mix_dburn : Deuterium burning over the zones (Fortran lines 481–505).
mix_flags : The convection flags used for mixing, LCC (Fortran lines 124–168).
mix_settle : Gravitational settling, the IF (LDIFY) block (Fortran lines 405–465).
mix : The composition over one step (the routine): the sequence of the blocks above.
set_rate_factors : Factors on the burning's rates by log T, from a network family (none by default).
set_shell_rate_factors : Factors on the burning's rates shell by shell, from a network family.

`mix_burn` and `mix_dburn` run as one compiled chain each when accel.USE_NUMBA (`_mix_burn_nb`, calling the kernels
of rates, deutrate, kemcom with simeqc, and eqburn; `_mix_dburn_nb`, calling dburn's), so that a call of mix costs
two kernel calls instead of a Python call for every shell (rates, deutrate) and zone (kemcom, eqburn, dburn).

"""

import math

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import constants_mod
from pyrec._translated.network import deuter_mod
from pyrec._translated.network import dburn as dburn_m
from pyrec._translated.network import deutrate as deutrate_m
from pyrec._translated.network import eqburn as eqburn_m
from pyrec._translated.network import kemcom as kemcom_m
from pyrec._translated.network import rates as rates_m
from pyrec._translated.io import dimensions_mod
from pyrec._translated.io import iounits_mod
from pyrec.support import libmvec
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod
from pyrec._translated.convection.convec import convec
from pyrec._translated.network.dburn import dburn
from pyrec._translated.network.deutrate import deutrate
from pyrec._translated.network.eqburn import eqburn
from pyrec._translated.diffusion.grsett import grsett
from pyrec._translated.network.kemcom import kemcom
from pyrec._translated.diffusion.microdiff import microdiff
from pyrec._translated.network.rates import rates
from pyrec._translated.convection.sconvec import sconvec

JSON = dimensions_mod.json

# The Fortran's local arrays (SAVE): the burning rates, d ln P/dr, the zone
# lists and the convection flags used for mixing (LCC).
hr1 = np.zeros(JSON + 1)
hr2 = np.zeros(JSON + 1)
hr3 = np.zeros(JSON + 1)
hr4 = np.zeros(JSON + 1)
hr5 = np.zeros(JSON + 1)
hr6 = np.zeros(JSON + 1)
hr7 = np.zeros(JSON + 1)
hr8 = np.zeros(JSON + 1)
hr9 = np.zeros(JSON + 1)
hr10 = np.zeros(JSON + 1)
hr11 = np.zeros(JSON + 1)
hr12 = np.zeros(JSON + 1)
hr13 = np.zeros(JSON + 1)
hf1 = np.zeros(JSON + 1)
hf2 = np.zeros(JSON + 1)
hqpr = np.zeros(JSON + 1)
xsum = np.zeros(16)
mrzone = np.zeros((14, 3), dtype=int)
lcc = np.zeros(JSON + 1, dtype=bool)


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def mix_zone_line(mxzone: np.ndarray, nzone: int) -> str:
    """FORMAT(' ZONES MIXED IN ORDER--',12('(',I5,',',I5,') ')) for zones 1..nzone (Fortran lines 401–402).

    gfortran writes a group's character edits up to its next data edit descriptor: with fewer than 12 zones, the
    line ends in the next group's '(' (a format's processing stops only at a data edit descriptor, as oversh.py's
    zone lines). MXZONE has 12 rows, so the format never reverts to a second record.

    Parameters
    ----------
    mxzone : np.ndarray, shape: `(13, 3)`, dtype: ``int``
        The zones' first and last shells (index 0 unused).
    nzone : int
        The number of zones, 1-12.

    Returns
    -------
    str
        The line, without its newline.

    """
    line = " ZONES MIXED IN ORDER--" + "".join(f"({mxzone[i, 1]:5d},{mxzone[i, 2]:5d}) " for i in range(1, nzone + 1))
    if nzone % 12:
        line += "("
    return line


def mix_zones_mean(hcomp: np.ndarray, hs2: np.ndarray, mxzone: np.ndarray, nzone: int, nspec: int,
                   xsum: np.ndarray) -> None:
    """Mix each convection zone (shells I1..I2) to its mass-weighted mean (DO 100, Fortran lines 369–397).

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The abundances, species 1..nspec set in place over each zone.
    hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The shell masses.
    mxzone : np.ndarray, shape: `(13, 3)`, dtype: ``int``
        The zones' first and last shells.
    nzone, nspec : int
        The numbers of zones and of species.
    xsum : np.ndarray, shape: `(16,)`, dtype: ``float64``
        Work array (mix's SAVE'd XSUM), set in place.

    """
    for j in range(1, nzone + 1):  # DO 100
        i1 = mxzone[j, 1]
        i2 = mxzone[j, 2]
        if i1 != 1 and i1 >= i2:
            continue
        wtsum = 0.0
        for i in range(1, nspec + 1):
            xsum[i] = 0.0
        for jj in range(i1, i2 + 1):
            wtsum = wtsum + hs2[jj]
            for i in range(1, nspec + 1):
                xsum[i] = xsum[i] + hcomp[i, jj] * hs2[jj]
        for i in range(1, nspec + 1):
            xsum[i] = xsum[i] / wtsum
        for jj in range(i1, i2 + 1):
            for i in range(1, nspec + 1):
                hcomp[i, jj] = xsum[i]


def mix_clean(hcomp: np.ndarray, m: int, nspec: int) -> None:
    """Clip the abundances to [0, 1], cap Z at 1 - X - 3He, and set Y to the rest (DO 180, Fortran lines 468–475).

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The abundances, set in place for shells 1..m.
    m, nspec : int
        The numbers of shells and of species.

    """
    for i in range(1, m + 1):  # DO 180
        for j in range(1, nspec + 1):
            # A NaN becomes 0, as MAX makes it in the references' Fortran build (gfortran 13.2, -O3, whose SSE
            # maximum returns the 0; -O0 keeps the NaN): docs/status.md, the class exercises.
            h = hcomp[j, i]
            hcomp[j, i] = max(h, 0.0) if h == h else 0.0
            hcomp[j, i] = min(hcomp[j, i], 1.0)
        hcomp[3, i] = min(hcomp[3, i], 1.0 - hcomp[1, i] - hcomp[4, i])
        hcomp[2, i] = 1.0 - hcomp[1, i] - hcomp[3, i] - hcomp[4, i]


_mix_zones_mean_nb = accel.njit(mix_zones_mean, _nrt=False)
_mix_clean_nb = accel.njit(mix_clean, _nrt=False)


def mix_flags(hs1: np.ndarray, hstot: float, lc: np.ndarray, m: int, itlvl: int, lcc: np.ndarray) -> None:
    """The convection flags used for mixing, LCC (Fortran lines 124–168): with deep mixing (DPENV < 1, itlvl > 1)
    every shell convective from the center out to the mass fraction DPENV, then the true flags; otherwise the true
    flags.

    Parameters
    ----------
    hs1 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The masses (g) at the shells.
    hstot : float
        log10 of the total mass (g).
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convection flags.
    m, itlvl : int
        The number of shells and the iteration level.
    lcc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        Set in place for shells 1..m (mix's SAVE'd LCC, or the caller's work array).

    """
    c = constants_mod
    nml = nmlpar_mod
    # Question (see the page): from the centre, though the comment says from
    # the surface.
    if nml.dpenv < 1.0 and itlvl > 1:
        hsmax = nml.dpenv * math.exp(c.cln * hstot)
        for i in range(1, m + 1):
            if hs1[i] > hsmax:
                for j in range(i, m + 1):
                    lcc[j] = lc[j]
                break  # GOTO 5
            else:
                lcc[i] = True
        # A variant using a fraction of the peak luminosity is commented out in
        # the Fortran (MHP 1/95).
    else:
        lcc[1:m + 1] = lc[1:m + 1]  # (a copy, as the Fortran's loop)


def mix(delts: float, hcomp: np.ndarray, hd: np.ndarray, hl: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray,
        hs1: np.ndarray, hs2: np.ndarray, hstot: float, ht: np.ndarray, itlvl: int, lc: np.ndarray, m: int,
        ddage: float, jcore: int, jenv: int, mxzone: np.ndarray, mxzon0: np.ndarray, teffl: float,
        cmixl: float) -> tuple[float, int, int]:
    """Update the composition hcomp over the step delts (s): find the
    convection zones, compute the burning rates, burn implicitly (KEMCOM)
    or, at itlvl = 1, explicitly (EQBURN), treat semiconvection, mix the
    convection zones, settle (MICRODIFF or GRSETT), clean up the abundances
    and burn deuterium.

    Translates: mix.f#MIX (7be4133)

    Arguments: the model (hd, hl, hp, hr, hs = log m, hs1 = m, hs2 = shell
    masses, log total mass hstot, ht, convection flags lc, m shells), the
    composition hcomp[k, j], the iteration level itlvl, teffl and the
    mixing length cmixl. Arrays have index 0 unused. Sets in place: hcomp,
    the zone lists mxzone and mxzon0, and
    deuter_mod.drate; may set nmlpar_mod.ldify to False.

    Returns (ddage, jcore, jenv): the step in years and the edges of the
    central and surface convection zones.

    The routine is the sequence of its blocks, each a function of this module (mix_flags, convec, mix_burn, sconvec,
    mix_zones_mean, mix_zone_line, mix_settle, mix_clean, mix_dburn). The `Model` runs pyrec.mixing.advance_composition
    instead, which follows the same order with each block done by a family (convection, network, or diffusion).

    """

    c = constants_mod
    nml = nmlpar_mod

    # NSPEC: the number of species tracked (Fortran lines 115–120).
    if nml.lexcom:
        nspec = 15
    else:
        nspec = 11

    # DDAGE: the step in years (Fortran lines 121–122).
    ddage = delts / c.csecyr

    # Deep mixing: DPENV mixes the star to the mass fraction DPENV (Fortran
    # lines 124–168).
    mix_flags(hs1, hstot, lc, m, itlvl, lcc)

    # Convection zones with and without overshoot (Fortran lines 170–171).
    jcore, jenv, nrzone, nzone, nzone0 = convec(
        hcomp, hd, hp, hr, hs, ht, lcc, m, mrzone, mxzone, mxzon0,
        jcore, jenv, 0, 0, 0)

    # Burning rates and burning (Fortran lines 173–351).
    mix_burn(hcomp, hd, ht, hs2, m, itlvl, ddage, nrzone, nzone, mxzone)

    # Semiconvection, if applicable (Fortran lines 353–359).
    if nml.lsemic:
        if itlvl > 1:
            nzone = sconvec(delts, hcomp, hd, hl, hp, hr, hs, ht, m, mxzone,
                            nzone, teffl, cmixl)

    # Mix each convection zone (shells I1..I2) to its mass-weighted mean
    # (Fortran lines 360–398).
    if nml.lsemic or itlvl == 1:
        (_mix_zones_mean_nb if accel.USE_NUMBA else mix_zones_mean)(hcomp, hs2, mxzone, nzone, nspec, xsum)

    # The mixed regions (Fortran lines 399–403).
    if nzone >= 1:
        iounits_mod.write(iounits_mod.ishort, mix_zone_line(mxzone, nzone))  # format 110

    # Microscopic diffusion (Bahcall and Loeb) (MHP 12/89) (Fortran lines
    # 405–465).
    if nml.ldify:
        mix_settle(delts, hcomp, hd, hp, hr, hs, hs1, hstot, ht, lc, lcc, m, jenv)

    # Clean up small anomalies (negative abundances ...) (Fortran lines
    # 466–475).
    (_mix_clean_nb if accel.USE_NUMBA else mix_clean)(hcomp, m, nspec)

    # Reset JENV, JCORE for deep mixing, with the true flags (MHP 1/95)
    # (Fortran lines 476–480).
    if nml.dpenv < 1.0 and itlvl > 1:
        jcore, jenv, nrzone, nzone, nzone0 = convec(
            hcomp, hd, hp, hr, hs, ht, lc, m, mrzone, mxzone, mxzon0,
            jcore, jenv, nrzone, nzone, nzone0)

    # Deuterium burning (MHP 5/02) (Fortran lines 481–505).
    if nml.lexcom:
        mix_dburn(hcomp, ht, hs2, m, ddage, nrzone, nzone, mxzone)

    return ddage, jcore, jenv


def mix_settle(delts: float, hcomp: np.ndarray, hd: np.ndarray, hp: np.ndarray, hr: np.ndarray, hs: np.ndarray,
               hs1: np.ndarray, hstot: float, ht: np.ndarray, lc: np.ndarray, lcc: np.ndarray, m: int,
               jenv: int) -> None:
    """Gravitational settling, the IF (LDIFY) block (labels 130–170, Fortran lines 405–465): off for the rest of
    the run below XMIN; otherwise NSTEP substeps of MICRODIFF (LNEWDIF) or GRSETT, limited by the helium settling
    time at the outer boundary.

    Parameters
    ----------
    delts : float
        The step (s).
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The abundances, settled in place.
    hd, hp, hr, hs, hs1, ht : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The model: log10 rho, log10 P, log10 r, log10 m, m (g), log10 T.
    hstot : float
        log10 of the total mass (g).
    lc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convection flags (the surface's tells whether settling is meaningful).
    lcc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``bool``
        The convection flags used for mixing (MIX's LCC, from mix_flags), which MICRODIFF and GRSETT read.
    m : int
        The number of shells.
    jenv : int
        The base of the surface convection zone from MIX's first CONVEC (the outer boundary's search starts there).

    Sets nmlpar_mod.ldify to False below XMIN, as the Fortran does.

    """
    c = constants_mod
    nml = nmlpar_mod

    # Settling off below XMIN (Fortran lines 413–416).
    # Question (see the page): settling stops for good below XMIN.
    if hcomp[1, 1] < nml.xmin:
        nml.ldify = False
        return  # GOTO 170

    # Fortran lines 417–420. DO 130 is vectorized: EXP is libmvec's vector
    # exp but on an odd last iteration (Fortran line 419).
    stot = math.exp(c.cln * hstot)
    (_pressure_gradient_nb if accel.USE_NUMBA else _pressure_gradient)(m, hd, hs, hr, hp, hqpr, c.cln, c.cgl)

    # The outer boundary: the surface convection zone, or the first point
    # (inward from JENV) where Y exceeds YMIN (Fortran lines 421–438).
    # Question (see the page): YMIN as the documentation describes it.
    if not lc[m]:
        # A warning only (DBG 2/92).
        iounits_mod.write(iounits_mod.ishort,
                          " NO SURFACE CZ - DIFFUSION NOT MEANINGFUL")
        return
    for j in range(jenv, 0, -1):  # DO 140
        if hcomp[2, j] > nml.ymin:
            break  # GOTO 150
    else:
        return  # Y < YMIN for the whole star

    # FM: the mass fraction above the outer point; TSCALE: the helium
    # settling time there (Michaud et al. 1984) (Fortran lines 440–454).
    # Question (see the page): the substep bound.
    fm = (stot - hs1[j]) / stot
    tscale = 4.348e21 * c.csecyr * fm / math.exp(c.cln * 1.5 * ht[j])
    dtmax = nml.dt_gs * tscale
    nstep = int(delts / dtmax)
    if math.fmod(delts, dtmax) != 0.0 or nstep == 0:
        nstep = nstep + 1
    dt = delts / float(nstep)

    # The substeps (Fortran lines 455–463).
    # Question (see the page): LCC, not the mixed-zone flags.
    for ns in range(1, nstep + 1):  # DO 160
        if nml.lnewdif:
            microdiff(dt, hcomp, hqpr, hr, hd, hs1, ht, lcc, m, stot)
        else:
            grsett(dt, hcomp, hqpr, hr, hd, hs1, ht, lcc, m, stot)


def mix_burn(hcomp: np.ndarray, hd: np.ndarray, ht: np.ndarray, hs2: np.ndarray, m: int, itlvl: int, ddage: float,
             nrzone: int, nzone: int, mxzone: np.ndarray, mrzone: np.ndarray | None = None,
             hcompp: np.ndarray | None = None) -> None:
    """The burning rates at every shell above TCUT(1) and the burning over the radiative shells and the convection
    zones: implicit (KEMCOM), or explicit at itlvl = 1 (EQBURN) (Fortran lines 173–351).

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The abundances, updated in place.
    hd, ht, hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        log10 rho, log10 T, and the shell masses.
    m, itlvl : int
        The number of shells and the iteration level.
    ddage : float
        The step (years).
    nrzone, nzone : int
        The numbers of radiative zones (mix's module array mrzone) and of convection zones.
    mxzone : np.ndarray, shape: `(13, 3)`, dtype: ``int``
        The convection zones' first and last shells.
    mrzone : np.ndarray, shape: `(14, 3)`, dtype: ``int``, optional
        The radiative zones; None: mix's own (the module array, as MIX passes it).
    hcompp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``, optional
        The start-of-step composition KEMCOM and EQBURN read; None: oldmod_mod.hcompp, where they read it.

    Sets mix's rate arrays (hr1 ... hf2), deuter_mod.drate (and drate0 at itlvl = 1), and kemcom's and eqburn's work
    arrays, as the routines they call.

    """
    if mrzone is None:
        mrzone = globals()['mrzone']
    if hcompp is not None and hcompp is not oldmod_mod.hcompp:
        keep = oldmod_mod.hcompp       # the routines read oldmod_mod.hcompp: this call's, then the module's again
        oldmod_mod.hcompp = hcompp
        try:
            return mix_burn(hcomp, hd, ht, hs2, m, itlvl, ddage, nrzone, nzone, mxzone, mrzone)
        finally:
            oldmod_mod.hcompp = keep
    if accel.USE_NUMBA:
        st, ibegin, iend = _mix_burn_nb(hcomp, hd, ht, hs2, m, itlvl, ddage, nrzone, nzone, mrzone, mxzone,
                                         *_burn_args())
        if st != 0:
            # KEMCOM's kernel did not converge (or SIMEQC met a zero pivot) for this zone: the plain call writes
            # the message and stops the run, from the same state (everything before it done as the plain code).
            kemcom(ht, ibegin, iend, hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr10, hr11, hr12, hf1, hs2, hcomp, ddage)
            raise RuntimeError(f"mix: kemcom's kernel stopped at shells {ibegin}-{iend}; its plain code did not")
        rates_m.state_out(_rates_ssv)
        return
    nml = nmlpar_mod
    drate = deuter_mod.drate

    # Burning rates (HR1 - HR13, HF1, HF2), down to the cutoff TCUT(1)
    # (Fortran lines 173–237).
    if nml.lmdot and nml.dmdt0 > 0.0:
        xh2test = max(hcomp[12, m], nml.compacc[12])
    else:
        xh2test = hcomp[12, m]
    i_cut = m + 1  # label 20: the first shell below the cutoff
    for i in range(1, m + 1):  # DO 10
        if ht[i] <= nml.tcut[1]:
            i_cut = i
            break
        dl = hd[i]
        tl = ht[i]
        x = hcomp[1, i]
        y = hcomp[2, i]
        xhe3 = hcomp[4, i]
        xc12 = hcomp[5, i]
        xc13 = hcomp[6, i]
        xn14 = hcomp[7, i]
        xo16 = hcomp[9, i]
        xo18 = hcomp[11, i]
        rates(dl, tl, x, y, xhe3, xc12, xc13, xn14, xo16, xo18, i,
              hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11,
              hr12, hr13, hf1, hf2)
        # The deuterium burning rate (MHP 5/02).
        if xh2test > 1.0e-11:
            deutrate(dl, tl, x, i, itlvl)
        else:
            drate[i] = 0.0
    for ii in range(i_cut, m + 1):  # DO 21: zero rates in cooler shells
        for arr in (hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10,
                    hr11, hr12, hr13, hf1, hf2):
            arr[ii] = 0.0
        drate[ii] = 0.0
    # Not in the Fortran: a network family's factors on the rates (pyrec.physics.rates; none by default).
    if _rf_idx.shape[0]:
        _apply_rate_factors((hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13), ht, i_cut,
                            _rf_idx, _rf_logt, _rf_tab)

    # Implicit burning: shell by shell in radiative zones (until the
    # cutoff), zone by zone in convection zones (which KEMCOM homogenizes)
    # (Fortran lines 243–273).
    done = False
    for k in range(1, nrzone + 1):  # DO 40
        for j in range(mrzone[k, 1], mrzone[k, 2] + 1):
            if ht[j] <= nml.tcut[1]:
                done = True  # GOTO 45
                break
            ibegin = j
            iend = j
            kemcom(ht, ibegin, iend, hr1, hr2, hr3, hr4, hr5, hr6,
                   hr7, hr8, hr10, hr11, hr12, hf1, hs2, hcomp, ddage)
        if done:
            break
    for k in range(1, nzone + 1):  # DO 50
        ibegin = mxzone[k, 1]
        iend = mxzone[k, 2]
        kemcom(ht, ibegin, iend, hr1, hr2, hr3, hr4, hr5, hr6,
               hr7, hr8, hr10, hr11, hr12, hf1, hs2, hcomp, ddage)

    # ITLVL = 1: explicit H and He burning with equilibrium He3 and CN,
    # overwriting X (H burning) and Z, C12, O16 (He burning); DT in Gyr,
    # as the rates are per Gyr (Fortran lines 279–351).
    # Question (see the page): the equilibrium predictor.
    if itlvl == 1:
        dt = ddage * 1.0e-9
        done = False
        for k in range(1, nrzone + 1):
            for j in range(mrzone[k, 1], mrzone[k, 2] + 1):
                if ht[j] <= nml.tcut[1]:
                    done = True  # GOTO 60
                    break
                ibegin = j
                iend = j
                (dcdt, dodt, dxdt, dydt, xc12, xo16, x, z) = eqburn(
                    hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr10, hr12, hs2, ht,
                    ibegin, iend, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                if dxdt != 0.0:
                    hcomp[1, j] = x + dxdt * dt
                if dydt != 0.0:
                    hcomp[3, j] = z - dydt * dt
                    hcomp[5, j] = xc12 + dcdt * dt
                    hcomp[9, j] = xo16 + dodt * dt
            if done:
                break
        # label 60. Convection zones.
        for k in range(1, nzone + 1):
            ibegin = mxzone[k, 1]
            iend = mxzone[k, 2]
            (dcdt, dodt, dxdt, dydt, xc12, xo16, x, z) = eqburn(
                hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr10, hr12, hs2, ht,
                ibegin, iend, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            if dxdt != 0.0:
                x = x + dxdt * dt
                for i in range(ibegin, iend + 1):
                    hcomp[1, i] = x
            if dydt != 0.0:
                z = z - dydt * dt
                xc12 = xc12 + dcdt * dt
                xo16 = xo16 + dodt * dt
                for i in range(ibegin, iend + 1):
                    hcomp[3, i] = z
                    hcomp[5, i] = xc12
                    hcomp[9, i] = xo16


def mix_dburn(hcomp: np.ndarray, ht: np.ndarray, hs2: np.ndarray, m: int, ddage: float, nrzone: int, nzone: int,
              mxzone: np.ndarray, mrzone: np.ndarray | None = None, hcompp: np.ndarray | None = None) -> None:
    """Deuterium burning over the radiative shells above TCUT(1) and the convection zones (Fortran lines 481–505).

    Parameters
    ----------
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The abundances; H, 3He, and D updated in place.
    ht, hs2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        log10 T and the shell masses.
    m : int
        The number of shells.
    ddage : float
        The step (years).
    nrzone, nzone : int
        The numbers of radiative zones (mix's module array mrzone) and of convection zones.
    mxzone : np.ndarray, shape: `(13, 3)`, dtype: ``int``
        The convection zones' first and last shells.
    mrzone, hcompp : np.ndarray, optional
        As mix_burn's (None: mix's own MRZONE; oldmod_mod.hcompp, which DBURN reads).

    """
    if mrzone is None:
        mrzone = globals()['mrzone']
    if hcompp is not None and hcompp is not oldmod_mod.hcompp:
        keep = oldmod_mod.hcompp       # DBURN reads oldmod_mod.hcompp: this call's, then the module's again
        oldmod_mod.hcompp = hcompp
        try:
            return mix_dburn(hcomp, ht, hs2, m, ddage, nrzone, nzone, mxzone, mrzone)
        finally:
            oldmod_mod.hcompp = keep
    if accel.USE_NUMBA:
        _mix_dburn_nb(hcomp, ht, hs2, m, ddage, nrzone, nzone, mrzone, mxzone, nmlpar_mod.tcut,
                      *dburn_m.kernel_args())
        return
    nml = nmlpar_mod
    # Fortran lines 481–505.
    # Question (see the page): the units of DRATE.
    dt = ddage * 1.0e-9
    done = False
    for k in range(1, nrzone + 1):
        for j in range(mrzone[k, 1], mrzone[k, 2] + 1):
            if ht[j] <= nml.tcut[1]:
                done = True  # GOTO 190
                break
            ibegin = j
            iend = j
            dburn(ibegin, iend, m, hs2, hcomp, dt)
        if done:
            break
    for k in range(1, nzone + 1):
        ibegin = mxzone[k, 1]
        iend = mxzone[k, 2]
        dburn(ibegin, iend, m, hs2, hcomp, dt)


_rates_ssv = np.zeros(2, dtype=np.float64)  # rates's SAVE'd F1, F3 for the chain (rates_m.state_in/state_out).

# Not in the Fortran: factors on the burning's rates, from a network family (pyrec.physics.rates.TabulatedRates):
# the reactions' numbers (HR1 - HR13), a log T grid, and log10 of each reaction's factor on it; or, with an empty
# grid, log10 of each reaction's factor in each shell (set_shell_rate_factors). Empty: none.
_rf_idx = np.zeros(0, dtype=np.int64)
_rf_logt = np.zeros(0)
_rf_tab = np.zeros((0, 0))


def set_rate_factors(idx: np.ndarray, log_t: np.ndarray, table: np.ndarray) -> None:
    """Set the factors on the burning's rates (empty arrays: none), for the calls that follow."""
    global _rf_idx, _rf_logt, _rf_tab
    _rf_idx = np.ascontiguousarray(idx, dtype=np.int64)
    _rf_logt = np.ascontiguousarray(log_t, dtype=np.float64)
    _rf_tab = np.ascontiguousarray(table, dtype=np.float64).reshape(len(_rf_idx), len(_rf_logt))


def set_shell_rate_factors(idx: np.ndarray, table: np.ndarray) -> None:
    """Set the factors on the burning's rates shell by shell (table[k, i]: log10 of reaction idx[k]'s factor in
    shell i, the shells' order of HR1 - HR13), for the calls that follow; set_rate_factors with empty arrays clears
    them.

    """

    global _rf_idx, _rf_logt, _rf_tab
    _rf_idx = np.ascontiguousarray(idx, dtype=np.int64)
    _rf_logt = np.zeros(0, dtype=np.float64)
    _rf_tab = np.ascontiguousarray(table, dtype=np.float64)
    if _rf_tab.ndim != 2 or _rf_tab.shape[0] != len(_rf_idx):
        raise ValueError('set_shell_rate_factors: table must have one row per reaction')


@accel.njit(_nrt=False)
def _apply_rate_factors(hrs, ht, i_cut, idx, log_t, table):
    """HR<idx[k]> times 10^table[k](log T), linear in log T and constant beyond the grid, in the shells above the
    cutoff (1 .. i_cut - 1); with an empty grid, times 10^table[k, i] in shell i.

    """

    n = log_t.shape[0]
    for k in range(idx.shape[0]):
        hr = hrs[idx[k] - 1]
        for i in range(1, i_cut):
            t = ht[i]
            if n == 0:
                lf = table[k, i]
            elif t <= log_t[0]:
                lf = table[k, 0]
            elif t >= log_t[n - 1]:
                lf = table[k, n - 1]
            else:
                j = 0
                while log_t[j + 1] < t:
                    j += 1
                lf = table[k, j] + (table[k, j + 1] - table[k, j]) * (t - log_t[j]) / (log_t[j + 1] - log_t[j])
            hr[i] = hr[i] * 10.0 ** lf


def _burn_args() -> tuple:
    """The arrays and module variables `_mix_burn_nb` takes after mrzone, mxzone, in its order.

    Returns
    -------
    tuple
        mix's rate arrays hr1 ... hr13, hf1, hf2; rates's SAVE'd F1, F3 and its module variables
        (rates.kernel_args()); deutrate's (deutrate.kernel_args()); kemcom's (kemcom.kernel_args()); eqburn's work
        arrays xsum, gr; nmlpar_mod.lmdot (bool), dmdt0 (float), compacc (array); the rates' factors
        (set_rate_factors; empty by default).

    """
    ssv = rates_m.state_in()
    _rates_ssv[:] = ssv
    nml = nmlpar_mod
    return (hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13, hf1, hf2, _rates_ssv,
            *rates_m.kernel_args(), *deutrate_m.kernel_args(), *kemcom_m.kernel_args(), eqburn_m.xsum, eqburn_m.gr,
            bool(nml.lmdot), nml.dmdt0, nml.compacc, _rf_idx, _rf_logt, _rf_tab)


@accel.njit(_nrt=False)
def _mix_burn_nb(hcomp, hd, ht, hs2, m, itlvl, ddage, nrzone, nzone, mrzone, mxzone,
                 hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13, hf1, hf2, rssv,
                 qqs0ee, qs0e, sstandard, tcut, cc13, cc23, cln, fc12, fo16, weakscreening, rwk,
                 drate, drate0, jcz, taucz, cln_d, cc13_d, cavog,
                 hcompp, ka, kw, kxsum, kgr, kx0, ktcut, cmin, abstol, reltol, kemmax,
                 exsum, egr, lmdot, dmdt0, compacc, rf_idx, rf_logt, rf_tab) -> tuple:
    """mix_burn's chain: its plain code's operations, compiled, calling the kernels of rates, deutrate, kemcom (with
    simeqc's), and eqburn.

    Parameters
    ----------
    hcomp, hd, ht, hs2, m, itlvl, ddage, nrzone, nzone : as mix_burn
        The model, the step, and the zone counts.
    mrzone, mxzone : np.ndarray, shapes: `(14, 3)`, `(13, 3)`, dtype: ``int``
        The radiative and convection zones.
    hr1 ... hr13, hf1, hf2 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        mix's rate arrays, set in place.
    rssv : np.ndarray, shape: `(2,)`, dtype: ``float64``
        rates's SAVE'd F1, F3, read and set.
    qqs0ee ... weakscreening, rwk : rates.kernel_args()
        rates's module variables and its kernel's work array.
    drate ... cavog : deutrate.kernel_args()
        deutrate's (drate, drate0 set in place).
    hcompp ... kemmax : kemcom.kernel_args()
        kemcom's (its work arrays set in place).
    exsum, egr : np.ndarray, shapes: `(12,)`, `(13,)`, dtype: ``float64``
        eqburn's work arrays.
    lmdot : bool
        nmlpar_mod.lmdot.
    dmdt0 : float
        nmlpar_mod.dmdt0.
    compacc : np.ndarray, dtype: ``float64``
        nmlpar_mod.compacc.

    Returns
    -------
    tuple of int
        (status, ibegin, iend): status 1 when kemcom's kernel stopped at the zone ibegin..iend (the caller runs the
        plain kemcom there, which stops the run); else (0, 0, 0).

    """
    # Burning rates (HR1 - HR13, HF1, HF2), down to the cutoff TCUT(1)
    # (Fortran lines 173–237).
    if lmdot and dmdt0 > 0.0:
        xh2test = max(hcomp[12, m], compacc[12])
    else:
        xh2test = hcomp[12, m]
    i_cut = m + 1  # label 20: the first shell below the cutoff
    for i in range(1, m + 1):  # DO 10
        if ht[i] <= tcut[1]:
            i_cut = i
            break
        dl = hd[i]
        tl = ht[i]
        x = hcomp[1, i]
        rates_m._rates_nb(dl, tl, x, hcomp[2, i], hcomp[4, i], hcomp[5, i], hcomp[6, i], hcomp[7, i], hcomp[9, i],
                          hcomp[11, i], i, hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13, hf1,
                          hf2, rssv, qqs0ee, qs0e, sstandard, tcut, cc13, cc23, cln, fc12, fo16, weakscreening, rwk)
        # The deuterium burning rate (MHP 5/02).
        if xh2test > 1.0e-11:
            deutrate_m._deutrate_nb(dl, tl, x, i, itlvl, drate, drate0, jcz, taucz, cln_d, cc13_d, cavog)
        else:
            drate[i] = 0.0
    for ii in range(i_cut, m + 1):  # DO 21: zero rates in cooler shells
        hr1[ii] = 0.0
        hr2[ii] = 0.0
        hr3[ii] = 0.0
        hr4[ii] = 0.0
        hr5[ii] = 0.0
        hr6[ii] = 0.0
        hr7[ii] = 0.0
        hr8[ii] = 0.0
        hr9[ii] = 0.0
        hr10[ii] = 0.0
        hr11[ii] = 0.0
        hr12[ii] = 0.0
        hr13[ii] = 0.0
        hf1[ii] = 0.0
        hf2[ii] = 0.0
        drate[ii] = 0.0

    # Not in the Fortran: a network family's factors on the rates (pyrec.physics.rates; none by default).
    if rf_idx.shape[0]:
        _apply_rate_factors((hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13), ht, i_cut,
                            rf_idx, rf_logt, rf_tab)

    # Implicit burning (Fortran lines 243–273).
    done = False
    for k in range(1, nrzone + 1):  # DO 40
        for j in range(mrzone[k, 1], mrzone[k, 2] + 1):
            if ht[j] <= tcut[1]:
                done = True  # GOTO 45
                break
            if kemcom_m._kemcom_nb(ht, j, j, hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr10, hr11, hr12, hf1, hs2,
                                   hcomp, ddage, hcompp, ka, kw, kxsum, kgr, kx0, ktcut, cmin, abstol, reltol,
                                   kemmax) != 0:
                return 1, j, j
        if done:
            break
    for k in range(1, nzone + 1):  # DO 50
        ibegin = mxzone[k, 1]
        iend = mxzone[k, 2]
        if kemcom_m._kemcom_nb(ht, ibegin, iend, hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr10, hr11, hr12, hf1, hs2,
                               hcomp, ddage, hcompp, ka, kw, kxsum, kgr, kx0, ktcut, cmin, abstol, reltol,
                               kemmax) != 0:
            return 1, ibegin, iend

    # ITLVL = 1: explicit H and He burning (Fortran lines 279–351).
    if itlvl == 1:
        dt = ddage * 1.0e-9
        done = False
        for k in range(1, nrzone + 1):
            for j in range(mrzone[k, 1], mrzone[k, 2] + 1):
                if ht[j] <= tcut[1]:
                    done = True  # GOTO 60
                    break
                (dcdt, dodt, dxdt, dydt, xc12, xo16, x, z) = eqburn_m._eqburn_nb(
                    hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr10, hr12, hs2, ht, j, j, 0.0, 0.0, 0.0, 0.0, hcompp, exsum,
                    egr, tcut)
                if dxdt != 0.0:
                    hcomp[1, j] = x + dxdt * dt
                if dydt != 0.0:
                    hcomp[3, j] = z - dydt * dt
                    hcomp[5, j] = xc12 + dcdt * dt
                    hcomp[9, j] = xo16 + dodt * dt
            if done:
                break
        # label 60. Convection zones.
        for k in range(1, nzone + 1):
            ibegin = mxzone[k, 1]
            iend = mxzone[k, 2]
            (dcdt, dodt, dxdt, dydt, xc12, xo16, x, z) = eqburn_m._eqburn_nb(
                hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr10, hr12, hs2, ht, ibegin, iend, 0.0, 0.0, 0.0, 0.0, hcompp,
                exsum, egr, tcut)
            if dxdt != 0.0:
                x = x + dxdt * dt
                for i in range(ibegin, iend + 1):
                    hcomp[1, i] = x
            if dydt != 0.0:
                z = z - dydt * dt
                xc12 = xc12 + dcdt * dt
                xo16 = xo16 + dodt * dt
                for i in range(ibegin, iend + 1):
                    hcomp[3, i] = z
                    hcomp[5, i] = xc12
                    hcomp[9, i] = xo16
    return 0, 0, 0


@accel.njit(_nrt=False)
def _mix_dburn_nb(hcomp, ht, hs2, m, ddage, nrzone, nzone, mrzone, mxzone, tcut,
                  hcompp, drate, drate0, fmassacc, compacc, lmdot, dmdt0) -> None:
    """mix_dburn's chain: its plain code's operations, compiled, calling dburn's kernel.

    Parameters
    ----------
    hcomp, ht, hs2, m, ddage, nrzone, nzone, mrzone, mxzone : as mix_dburn and _mix_burn_nb
        The model, the step, and the zones.
    tcut : np.ndarray, shape: `(6,)`, dtype: ``float64``
        nmlpar_mod.tcut.
    hcompp ... dmdt0 : dburn.kernel_args()
        dburn's module variables.

    """
    dt = ddage * 1.0e-9
    done = False
    for k in range(1, nrzone + 1):
        for j in range(mrzone[k, 1], mrzone[k, 2] + 1):
            if ht[j] <= tcut[1]:
                done = True  # GOTO 190
                break
            dburn_m._dburn_nb(j, j, m, hs2, hcomp, dt, hcompp, drate, drate0, fmassacc, compacc, lmdot, dmdt0)
        if done:
            break
    for k in range(1, nzone + 1):
        dburn_m._dburn_nb(mxzone[k, 1], mxzone[k, 2], m, hs2, hcomp, dt, hcompp, drate, drate0, fmassacc, compacc,
                          lmdot, dmdt0)


def _pressure_gradient(m: int, hd: np.ndarray, hs: np.ndarray, hr: np.ndarray, hp: np.ndarray, hqpr: np.ndarray,
                       cln: float, cgl: float) -> None:
    """d ln P/dr = -G m rho / (r^2 P) by shell (DO 130; Fortran line 419), with libmvec's EXP where the Fortran's
    loop is vectorized; compiled as `_pressure_gradient_nb`."""
    for i in range(1, m + 1):
        if _vector_loop(1, m, i):
            hqpr[i] = -_vexp(cln * (hd[i] + cgl + hs[i] - 2.0 * hr[i] - hp[i]))
        else:
            hqpr[i] = -math.exp(cln * (hd[i] + cgl + hs[i] - 2.0 * hr[i] - hp[i]))


# The kernel's libmvec names (the ctypes function, or the scalar one without libmvec), rebound to the kernels' below.
_vexp = libmvec.exp
_vector_loop = libmvec.vector_loop
_pressure_gradient_nb = accel.njit_as(_pressure_gradient, _vexp=libmvec.exp_nb, _vector_loop=libmvec.vector_loop_nb)
