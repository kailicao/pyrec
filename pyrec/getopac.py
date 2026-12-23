"""Python version of getopac.f (YREC development, 7be4133): the opacity and its logarithmic derivatives at a given
rho, T, X, and Z.

Functions
---------
getopac_ramp : The ramp between the molecular and the interior opacity (Fortran lines 174–187).
getopac_hubbard_lampe : The Hubbard-Lampe fit to the conductive opacity (Fortran lines 206–211).
getopac_add_conductive : The radiative and conductive opacities added, 1/O = 1/OX + 1/OC (Fortran lines 215–222).
getopac : The routine (its Numba kernel when accel.USE_NUMBA and fast_path).
fast_path : Whether the kernel's paths serve a call.
kernel : The kernel's call, the module scalars written back.
_getopac_nb : The kernel, for the chain the solar run takes.
OpacityData, data_in, kernel_args, data_out, _getopac_point : The kernel's arguments as one named tuple (Nov 18,
    2026), and the kernel on it, which the chains call as `opacity_point`.
_stop : A message, then STOP.

The utilities' kernels are `_<name>_nb`, compiled from the same source; the routine's plain body and its kernel call
them both.

"""

import collections
import math
import sys

import numpy as np

from pyrec import accel
from pyrec import alot06_mod
from pyrec import comp_mod
from pyrec import condopacp as _cm
from pyrec import constants_mod
from pyrec import iounits_mod
from pyrec import galot06_mod
from pyrec import getopal95 as _g95
from pyrec import newopac_mod
from pyrec import nmlpar_mod
from pyrec.condopacpint import _condopacpint_nb, condopacpint
from pyrec.getalex06 import _getalex06_nb, getalex06
from pyrec.getopal95 import _getopal95_nb, getopal95
from pyrec import gtpurz as _gtpurz_m
from pyrec.gtpurz import _gtpurz_nb, gtpurz

Z_HEBURN = 0.1  # Above this Z (and TL_HEBURN), the pure-Z table is blended in (0.1D0, Fortran line 109).
TL_HEBURN = 7.0  # log T (K) above which, with Z > Z_HEBURN, the pure-Z table is blended in (7.0D0, line 109).
ZIT = 0.1  # The OPAL95 tables' largest Z, where the blend with the pure-Z table starts (0.1D0, line 119).
Z_MAX = 0.12  # The largest Z served without the pure-Z table (0.12D0, line 140).
TL_HL_MIN = 4.2  # log T (K) below which no Hubbard-Lampe conductive opacity is added (4.2D0, line 200).
ALEX06_XZ_TOL = 1.0e-8  # getalex06 re-tabulates when X or Z moves by more (1.0D-8, getalex06.f line 29).

def _stop(code: int, *items) -> None:
    """WRITE(ISHORT,*) the message to the run's short output, then STOP with the exit code: 3 for an input error (no
    table chosen), 1 for a run-time error. The message goes to standard error too, where YREC says STOP alone."""

    text = iounits_mod.list_items(*items)
    iounits_mod.write(iounits_mod.ishort, text)
    print(text, file=sys.stderr)
    sys.exit(code)


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def getopac_ramp(tl: float, tmolmin: float, tmolmax: float, o: float, qod: float, qot: float, so: float,
                 sol: float, sqod: float, sqot: float) -> tuple[float, float, float, float]:
    """The ramp between the molecular and the interior opacity, below TMOLMAX (Fortran lines 174–187).

    Parameters
    ----------
    tl : float
        log10 T (K), at most tmolmax (the caller's test, line 173).
    tmolmin, tmolmax : float
        nmlpar_mod's TMOLMIN, TMOLMAX (namelist settings, passed in): the ramp's ends in log T.
    o, qod, qot : float
        The interior opacity and its derivatives dlog kappa/dlog rho, dlog kappa/dlog T.
    so, sol, sqod, sqot : float
        The molecular opacity, its log10, and its derivatives.

    Returns
    -------
    o, ol, qod, qot : float
        The blend (weight (TL - TMOLMIN)/(TMOLMAX - TMOLMIN) on the interior), or the molecular values below TMOLMIN.

    """
    if tl >= tmolmin:
        rmpwt = (tl - tmolmin) / (tmolmax - tmolmin)
        o = rmpwt * o + (1.0 - rmpwt) * so
        ol = math.log10(o)
        qod = rmpwt * qod + (1.0 - rmpwt) * sqod
        qot = rmpwt * qot + (1.0 - rmpwt) * sqot
    else:
        o = so
        ol = sol
        qod = sqod
        qot = sqot
    return o, ol, qod, qot


def getopac_hubbard_lampe(dl: float, tl: float, x: float) -> tuple[float, float, float]:
    """The Hubbard-Lampe fit to the conductive opacity (Fortran lines 206–211).

    Parameters
    ----------
    dl, tl : float
        log10 rho (g/cm^3) and log10 T (K).
    x : float
        The hydrogen mass fraction.

    Returns
    -------
    oc, qodc, qotc : float
        The conductive opacity and its derivatives dlog kappa/dlog rho, dlog kappa/dlog T.

    """
    cond = (math.log10(1.0 - 0.6 * x) - 14.6196
            - (3.5853 + 0.1386 * dl) * dl
            + (5.1324 - 0.3219 * tl) * tl + 0.3901 * dl * tl)
    oc = 10.0 ** cond
    qodc = 0.3901 * tl - 0.2772 * dl - 3.5853
    qotc = 0.3901 * dl - 0.6438 * tl + 5.1324
    return oc, qodc, qotc


def getopac_add_conductive(o: float, qod: float, qot: float, oc: float, qodc: float,
                           qotc: float) -> tuple[float, float, float, float]:
    """The radiative and conductive opacities added as 1/O = 1/OX + 1/OC, with their derivatives (Fortran lines
    215–222).

    Parameters
    ----------
    o, qod, qot : float
        The radiative opacity and its derivatives dlog kappa/dlog rho, dlog kappa/dlog T.
    oc, qodc, qotc : float
        The conductive opacity and its derivatives.

    Returns
    -------
    o, ol, qod, qot : float
        The total opacity, its log10, and its derivatives.

    """
    ox = o
    qodx = qod
    qotx = qot
    o = ox * oc / (ox + oc)
    ol = math.log10(o)
    qod = qodx + qodc - (ox * qodx + oc * qodc) / (ox + oc)
    qot = qotx + qotc - (ox * qotx + oc * qotc) / (ox + oc)
    return o, ol, qod, qot


_getopac_ramp_nb = accel.njit(getopac_ramp, _nrt=False)
_getopac_hubbard_lampe_nb = accel.njit(getopac_hubbard_lampe, _nrt=False)
_getopac_add_conductive_nb = accel.njit(getopac_add_conductive, _nrt=False)


def getopac(dl: float, tl: float, x: float, z: float, o: float, ol: float, qod: float, qot: float,
            fxion: np.ndarray) -> tuple[float, float, float, float]:
    """Opacity and its logarithmic derivatives for a given rho, T, X, Z.

    Combines the molecular (Alexander 2006) and interior (OPAL 1995)
    tables with a ramp between TMOLMIN and TMOLMAX, interpolates towards
    the pure-metal table in metal-rich helium-burning cores, and adds
    conductive opacity (Potekhin, or the Hubbard-Lampe fit).

    Translates: getopac.f#GETOPAC (7be4133)

    Parameters
    ----------
    dl, tl : float
        log10 density (g/cm^3) and log10 temperature (K).
    x, z : float
        Hydrogen and metal mass fractions.
    o, ol, qod, qot : float
        Output only (passed in with any value).
    fxion : np.ndarray, shape: `(4,)`, dtype: ``float64``
        Ionization fractions fxion[1..3] (index 0 unused), passed to the
        conductive opacity.

    Returns
    -------
    o, ol, qod, qot : float
        kappa, log10 kappa, dlog kappa/dlog rho, dlog kappa/dlog T.

    """

    nml = nmlpar_mod

    # The Numba kernel (accel.py), for the paths the solar run takes (fast_path); a stop in condopacp, or any other
    # path, runs the plain code below.
    if accel.USE_NUMBA and fast_path(dl, tl, x, z):
        r = kernel(dl, tl, x, z, fxion)
        if r is not None:
            return r

    # Get atmosphere (molecular) opacity (Fortran lines 78–95).
    lgotatm = False
    if tl <= nml.tmolmax:
        if nml.lalex06:
            so, sol, sqod, sqot = getalex06(dl, tl, x, z, 0.0, 0.0, 0.0, 0.0)
            lgotatm = True
        else:
            _stop(3, 'NO MOLECULAR OPACITY TABLE CHOSEN',
                  ' RUN STOPPED. X Z TL=', x, z, tl)

    # Get interior opacity if needed (else go to label 1000) (Fortran line 101).
    if not (tl < nml.tmolmin and lgotatm):

        if z > Z_HEBURN and tl > TL_HEBURN:
            # Helium-burning region: interpolate towards the pure-Z table
            # (Fortran lines 109–138).
            if not nml.lpurez:
                # Suspected bug (see the page): the message still says
                # 5 x 10^7 K although the threshold is now log T > 7.0.
                _stop(1, ' ERROR: Z>0.10 T > 5 X 10^7 K',
                      ' NEED PURE Z TABLE TO CONTINUE. Z,LOG T=', z, tl)
            oz, olz, qodz, qotz = gtpurz(dl, tl, 0.0, 0.0, 0.0, 0.0)
            if nml.lopal95:
                # Interpolate to the maximum Z in the table.
                zit = ZIT
                o, ol, qod, qot = getopal95(dl, tl, x, zit, o, ol, qod, qot)
            else:
                _stop(3, 'NO OPACITY TABLE CHOSEN',
                      ' RUN STOPPED. X Z TL=', x, z, tl)
            slope = (ol - olz) / (zit - 1.0)
            ol = olz + (z - 1.0) * slope
            o = 10.0 ** ol
            slope = (qod - qodz) / (zit - 1.0)
            qod = qodz + (z - 1.0) * slope
            slope = (qot - qotz) / (zit - 1.0)
            qot = qotz + (z - 1.0) * slope

        # Z too large, or Z outside a single table (Fortran lines 140–147).
        # Suspected bug (see the page): with OPAL 1995 off, the second
        # test turns the "no table chosen" input error into this stop.
        elif (z > Z_MAX or (abs(z - comp_mod.zenv) > nml.optol
                           and not newopac_mod.l2z and not nml.lopal95)):
            _stop(1, ' Z>0.12 T < 10^7 K',
                  ' OUTSIDE OPAL OPACITY TABLE RANGE OR Z',
                  ' OUTSIDE SINGLE TABLE USED.Z,ZENV,LOG T=',
                  z, comp_mod.zenv, tl)

        # OPAL 1995 (Fortran lines 154–155).
        elif nml.lopal95:
            o, ol, qod, qot = getopal95(dl, tl, x, z, o, ol, qod, qot)

        else:
            # Final trap: should not be able to get here (Fortran lines 162–166).
            _stop(3, 'NO OPACITY TABLE CHOSEN',
                  ' RUN STOPPED. X Z TL=', x, z, tl)

    # label 1000: ramp between surface and interior opacity (Fortran lines 173–188).
    if lgotatm and tl <= nml.tmolmax:
        o, ol, qod, qot = getopac_ramp(tl, nml.tmolmin, nml.tmolmax, o, qod, qot, so, sol, sqod, sqot)

    # Conductive opacity correction: Potekhin (Fortran lines 190–195).
    if nml.lcondopacp:
        # Potekhin conductive opacity.
        oc, ocl, qodc, qotc, lcondo = condopacpint(
            dl, tl, x, z, 0.0, 0.0, 0.0, 0.0, fxion, False)
    else:
        lcondo = False

    if not lcondo:
        # No Potekhin opacity: try Hubbard-Lampe (Fortran lines 197–213).
        # Question (see the page): this fallback is silent.
        if tl < TL_HL_MIN:
            return o, ol, qod, qot
        elif dl < 2.0 * tl - 13.0:
            return o, ol, qod, qot
        else:
            oc, qodc, qotc = getopac_hubbard_lampe(dl, tl, x)

    # Save the radiative opacity, then add the opacities: 1/O = 1/OX + 1/OC
    # (Fortran lines 215–222).
    return getopac_add_conductive(o, qod, qot, oc, qodc, qotc)


# --- The Numba kernel (accel.py) -----------------------------------------------------------------------------------
#
# One kernel for the chain the solar run takes: getalex06 (without ALEX06TAB), getopal95 (its 2D and 3D paths),
# condopacpint, and condopacp with cinterp3 and hunt, so that a call of getopac costs one call from Python. The
# module arrays are passed in (changed in place); the module scalars go in small arrays (getalex06's IT and ID,
# getopal95's ist and fst, condopacp's guesses) and are written back here. fast_path() sends every other case
# (a new X or Z for the molecular table, the 4D path forced for the acoustic-depth output, the stops, condopacp's
# table not yet read) to the plain code. OPAL 1995's 4D path (Z off the table's, as under settling) and the
# helium-burning path (the pure-Z table, gtpurz's kernel, blended with OPAL 1995 at Z = ZIT) are in the kernel since
# Nov 20, 2026.

def fast_path(dl: float, tl: float, x: float, z: float) -> bool:
    """True when the kernel's paths serve the call (as the plain code would branch: Fortran lines 78–155, 190).

    Parameters
    ----------
    dl, tl, x, z : float
        getopac's arguments.

    Returns
    -------
    bool
        False for a new X or Z of the molecular table, the helium-burning path, the stops, OPAL95's paths its own
        fast_path leaves out, and condopacp's table not yet read.

    """
    nml = nmlpar_mod
    lgotatm = tl <= nml.tmolmax
    if lgotatm:
        a = alot06_mod
        if not nml.lalex06 or abs(z - a.ze) > ALEX06_XZ_TOL or abs(x - a.xe) > ALEX06_XZ_TOL:
            return False
    if not (tl < nml.tmolmin and lgotatm):
        if z > Z_HEBURN and tl > TL_HEBURN:
            if not nml.lpurez:                        # the helium-burning path's stop (in the kernel since Nov 20)
                return False
        elif z > Z_MAX or (abs(z - comp_mod.zenv) > nml.optol and not newopac_mod.l2z and not nml.lopal95):
            return False
        if not nml.lopal95 or not _g95.fast_path(tl, z):
            return False
    if nml.lcondopacp and _cm.krun != _cm.KRUN_READ:
        return False
    return True


_ga = np.zeros(2, dtype=np.int64)      # reused at each call: alot06_mod's IT, ID; condopacp's guesses
_guess = np.zeros(3, dtype=np.int64)


def kernel(dl: float, tl: float, x: float, z: float, fxion: np.ndarray) -> tuple | None:
    """The kernel's call, the module scalars written back.

    Parameters
    ----------
    dl, tl, x, z : float
        getopac's arguments.
    fxion : np.ndarray, shape: `(4,)`, dtype: ``float64``
        The ionization fractions (index 0 unused).

    Returns
    -------
    tuple of float, or None
        (o, ol, qod, qot), or None after a stop in condopacp (the plain code then reruns the call).

    """
    nml = nmlpar_mod
    a = alot06_mod
    ga, guess = _ga, _guess
    ga[0] = a.it
    ga[1] = a.id
    ist, fst = _g95.state_in()
    guess[0] = _cm.iz
    guess[1] = _cm.it
    guess[2] = _cm.ir
    o, ol, qod, qot, status = _getopac_nb(dl, tl, x, z, fxion, nml.tmolmin, nml.tmolmax, nml.lcondopacp,
                                          a.capalex06, galot06_mod.tgr06, galot06_mod.r0gr06, constants_mod.cln, ga,
                                          *_g95.kernel_args(), ist, fst, _cm.at, _cm.ar, _cm.az, _cm.akap, guess,
                                          _gtpurz_m.data_in())
    a.it, a.id = ga.tolist()
    _g95.state_out(ist, fst)
    _cm.iz, _cm.it, _cm.ir = guess.tolist()
    return None if status else (o, ol, qod, qot)


@accel.njit(_nrt=False)
def _getopac_nb(dl: float, tl: float, x: float, z: float, fxion: np.ndarray, tmolmin: float, tmolmax: float,
                lcondopacp: bool, capalex06: np.ndarray, tgr06: np.ndarray, r0gr06: np.ndarray, cln: float,
                ga: np.ndarray, jx: np.ndarray, jd: np.ndarray, bt: np.ndarray, btt: np.ndarray, bd: np.ndarray,
                bdd: np.ndarray, bx: np.ndarray, rlh: np.ndarray, lexh: np.ndarray, tgr: np.ndarray, r0gr: np.ndarray,
                xxg: np.ndarray, cappa: np.ndarray, cappa2: np.ndarray, cappae: np.ndarray, ztab: np.ndarray,
                xop95: np.ndarray, zzg: np.ndarray, nz: np.ndarray, bz: np.ndarray, wk: np.ndarray, ist: np.ndarray,
                fst: np.ndarray, at: np.ndarray, ar: np.ndarray, az: np.ndarray, akap: np.ndarray,
                guess: np.ndarray, pz: tuple) -> tuple:
    """getopac's kernel on the solar run's paths (Fortran lines 78–101, 154–155, 173–222).

    Parameters
    ----------
    dl, tl, x, z, fxion
        getopac's arguments.
    tmolmin, tmolmax, lcondopacp
        nmlpar_mod's settings (passed in, never read as globals).
    capalex06, tgr06, r0gr06, cln, ga
        getalex06's kernel arguments (alot06_mod's table, galot06_mod's grids, ln 10, and IT, ID in ga, changed in
        place).
    jx ... fst
        getopal95's kernel arguments (getopal95.kernel_args(), its work array wk last, then its saved state in
        ist, fst); getalex06's kernel uses the same work array (getalex06.NWK <= getopal95.NWK rows).
    at, ar, az, akap, guess
        condopacp's table and its saved guesses IZ, IT, IR (changed in place).
    pz
        The helium-burning path's data (gtpurz.data_in(): LPUREZ, gtpurz's tables and work arrays; Nov 20, 2026).

    Returns
    -------
    o, ol, qod, qot : float
        As getopac's.
    status : int
        0, or a stop (condopacp's, gtpurz's, or no pure-Z table: the plain code reruns the call).

    """
    o = 0.0
    ol = 0.0
    qod = 0.0
    qot = 0.0
    so = 0.0
    sol = 0.0
    sqod = 0.0
    sqot = 0.0
    lgotatm = False
    if tl <= tmolmax:
        so, sol, sqod, sqot = _getalex06_nb(dl, tl, capalex06, tgr06, r0gr06, cln, ga, wk)
        lgotatm = True
    if not (tl < tmolmin and lgotatm):
        if z > Z_HEBURN and tl > TL_HEBURN:
            # The helium-burning region (Fortran lines 109-138, as the plain code; Nov 20, 2026): the pure-Z
            # table, OPAL 1995 at Z = ZIT, and the linear blend between them in Z. A stop is the plain code's.
            if not pz.lpurez:
                return o, ol, qod, qot, 1
            oz, olz, qodz, qotz, st = _gtpurz_nb(dl, tl, pz.tollog, pz.zot, pz.numtz, pz.numrsz, pz.zslaoll,
                                                 pz.zsrhol, pz.zsdorl, pz.top, pz.tr, pz.tdor, pz.dodr, pz.top1,
                                                 pz.tt, pz.tdot, pz.u)
            if st != 0:
                return o, ol, qod, qot, 1
            zit = ZIT
            o, ol, qod, qot = _getopal95_nb(dl, tl, x, zit, jx, jd, bt, btt, bd, bdd, bx, rlh, lexh, tgr, r0gr, xxg,
                                            cappa, cappa2, cappae, ztab, xop95, zzg, nz, bz, wk, ist, fst)
            slope = (ol - olz) / (zit - 1.0)
            ol = olz + (z - 1.0) * slope
            o = 10.0 ** ol
            slope = (qod - qodz) / (zit - 1.0)
            qod = qodz + (z - 1.0) * slope
            slope = (qot - qotz) / (zit - 1.0)
            qot = qotz + (z - 1.0) * slope
        else:
            o, ol, qod, qot = _getopal95_nb(dl, tl, x, z, jx, jd, bt, btt, bd, bdd, bx, rlh, lexh, tgr, r0gr, xxg,
                                            cappa, cappa2, cappae, ztab, xop95, zzg, nz, bz, wk, ist, fst)
    if lgotatm and tl <= tmolmax:
        o, ol, qod, qot = _getopac_ramp_nb(tl, tmolmin, tmolmax, o, qod, qot, so, sol, sqod, sqot)
    oc = 0.0
    qodc = 0.0
    qotc = 0.0
    if lcondopacp:
        oc, ocl, qodc, qotc, lcondo, status = _condopacpint_nb(dl, tl, x, z, fxion, at, ar, az, akap, guess)
        if status != 0:
            return o, ol, qod, qot, status
    else:
        lcondo = False
    if not lcondo:
        if tl < TL_HL_MIN:
            return o, ol, qod, qot, 0
        elif dl < 2.0 * tl - 13.0:
            return o, ol, qod, qot, 0
        else:
            oc, qodc, qotc = _getopac_hubbard_lampe_nb(dl, tl, x)
    o, ol, qod, qot = _getopac_add_conductive_nb(o, qod, qot, oc, qodc, qotc)
    return o, ol, qod, qot, 0


# --- The kernel's arguments as one named tuple (Nov 18, 2026) -------------------------------------------------------
#
# The compiled chains (coefft's loop, physic's, the envelope's) call the opacity as
# `opacity_point(dl, tl, x, z, fxion, data)`, bound to _getopac_point below. `data` holds what _getopac_nb takes after
# (dl, tl, x, z, fxion), in its order: the settings (nmlpar_mod's TMOLMIN, TMOLMAX, LCONDOPACP; constants_mod's CLN),
# the tables, and the saved state in
# small arrays (alot06_mod's IT, ID in ga; getopal95's ist, fst; condopacp's guesses IZ, IT, IR), which data_out()
# writes back to the modules, as getopac.kernel does.

OPACITY_FIELDS = ("tmolmin", "tmolmax", "lcondopacp", "cln", "capalex06", "tgr06", "r0gr06", "ga", "jx", "jd", "bt",
                  "btt", "bd", "bdd", "bx", "rlh", "lexh", "tgr", "r0gr", "xxg", "cappa", "cappa2", "cappae", "ztab",
                  "xop95", "zzg", "nz", "bz", "wk", "ist", "fst", "at", "ar", "az", "akap", "guess", "purez")
OpacityData = collections.namedtuple("OpacityData", OPACITY_FIELDS)


def data_in(ga: np.ndarray, guess: np.ndarray) -> OpacityData:
    """_getopac_nb's arguments after (dl, tl, x, z, fxion), the module scalars it sets read into ga and guess (int64,
    shapes `(2,)` and `(3,)`, the caller's) and getopal95's ist, fst; data_out() writes them back."""
    nml = nmlpar_mod
    a = alot06_mod
    ga[0] = a.it
    ga[1] = a.id
    ist, fst = _g95.state_in()
    guess[0] = _cm.iz
    guess[1] = _cm.it
    guess[2] = _cm.ir
    return OpacityData(nml.tmolmin, nml.tmolmax, nml.lcondopacp, constants_mod.cln, a.capalex06, galot06_mod.tgr06,
                       galot06_mod.r0gr06, ga, *_g95.kernel_args(), ist, fst, _cm.at, _cm.ar, _cm.az, _cm.akap, guess,
                       _gtpurz_m.data_in())


# The arrays data_in() fills for the chains (coefft, physic, the envelope's), shared as one set: the values they
# carry live in the modules' scalars, which data_out() writes back.
_ga = np.zeros(2, dtype=np.int64)        # alot06_mod's IT, ID
_guess = np.zeros(3, dtype=np.int64)     # condopacp's IZ, IT, IR


def kernel_args() -> OpacityData:
    """data_in() on getopac's own arrays: the chains' opacity data."""
    return data_in(_ga, _guess)


def data_out(d: OpacityData) -> None:
    """The module scalars of data_in()'s arrays written back (alot06_mod's IT, ID; getopal95's; condopacp's guesses)."""
    alot06_mod.it, alot06_mod.id = d.ga.tolist()
    _g95.state_out(d.ist, d.fst)
    _cm.iz, _cm.it, _cm.ir = d.guess.tolist()


@accel.njit(inline="always", _nrt=False)
def _getopac_point(dl: float, tl: float, x: float, z: float, fxion: np.ndarray, d: OpacityData) -> tuple:
    """getopac's kernel on data_in()'s tuple: (O, OL, QOD, QOT, status), as _getopac_nb."""
    return _getopac_nb(dl, tl, x, z, fxion, d.tmolmin, d.tmolmax, d.lcondopacp, d.capalex06, d.tgr06, d.r0gr06, d.cln,
                       d.ga, d.jx, d.jd, d.bt, d.btt, d.bd, d.bdd, d.bx, d.rlh, d.lexh, d.tgr, d.r0gr, d.xxg, d.cappa,
                       d.cappa2, d.cappae, d.ztab, d.xop95, d.zzg, d.nz, d.bz, d.wk, d.ist, d.fst, d.at, d.ar, d.az,
                       d.akap, d.guess, d.purez)
