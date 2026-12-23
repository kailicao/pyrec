"""Python version of main.f (YREC 7be4133 with its pull requests' fixes): YREC's main program, which reads the run's
settings, sets up the tables, and evolves the starting model of each kind card (one run of a job: a starting model and
what to do with it) model by model.

main() is the program, a sequence of blocks that are this module's functions; step() is one pass of its model loop.
main.f's locals that the loop uses are held in a MainLocals, so that a model can be advanced from saved working
variables; it is not the star's `State` (pyrec/state.py), which the `Model` advances. Module variables stay in their
modules. Within step(), the MainLocals' fields are read into locals of the same names at the top and written back at
the end, so that the body reads as the Fortran does.

Classes
-------
MainLocals : main()'s locals that a model's step reads or sets: the model, its work arrays, and the kind card's
    settings.

Functions
---------
main : The program: settings and tables, the kind-card loop around step(), the calibrations (the whole file); it
    reads the I/O modes first (npyio: text or binary tables, text or recorded output).
main_setup : main.f's start: the version, PARMIN, SETUPS (Fortran lines 357–380).
main_setup_calibration : The starting estimates of the solar and star calibrations (Fortran lines 377–400).
main_start_kind : The top of the kind-card loop: the kind card's settings and starting model (Fortran lines 405–611).
step : One pass of the model loop (DO 100): advances the model one step (Fortran lines 616–1190).
main_end_kind : The end of a kind card: the last model stored, when asked (Fortran lines 1194–1199).
main_check_calibration : The calibrations' checks at the end of a kind card (Fortran lines 1205–1247).
main_summary : The solar calibration's summary, then STOP (Fortran lines 1256–1296).
step_save_comp : The composition at the step's start (Fortran lines 776–783, loops 33 and 32).
step_first_guess : The structure's first guess: the rates zeroed, or the model extrapolated (Fortran lines 880–909).
step_store_rates : The structure's rates of change over the step, for the next first guess (Fortran lines 943–950).
_e0p : Fortran's Ew.d edit descriptor without 1P (formats 101–106).

The three step_* functions have kernels, `_<name>_nb`, compiled by Numba from the same source (as plain loops, they
took most of step()'s own 0.8 s in the solar run); step() runs them when accel.USE_NUMBA.

Constants
---------
NEXT, END_KIND, RESCALE : How a step ends: the next model; the kind card done (GOTO 110); the star rescaled (GOTO 200).

"""

import math
from dataclasses import dataclass, field

import numpy as np

from pyrec.support import accel
from pyrec._translated.io import acdpth_mod
from pyrec._translated.io import cent_mod
from pyrec._translated.atmosphere import cenv_mod
from pyrec._translated.io import constants_mod
from pyrec._translated.solver import ctol_mod
from pyrec._translated.network import deuter_mod
from pyrec._translated.io import dimensions_mod
from pyrec._translated.mass_loss import disk_mod
from pyrec._translated.timestep import entrop_mod
from pyrec.support import hook as families  # the stage families
from pyrec._translated.network import fluxes_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.io import label_mod
from pyrec._translated.convection import liov_mod
from pyrec._translated.io import nmlpar_mod
from pyrec.support import npyio
from pyrec._translated.solver import oldmod_mod
from pyrec._translated.mass_loss import ovrtrn_mod
from pyrec._translated.network import prevcz_mod
from pyrec._translated.control import runloop_mod
from pyrec._translated.io import sound_mod
from pyrec._translated.control.chkcal import chkcal
from pyrec._translated.control.chkscal import chkscal
from pyrec._translated.convection.convec import convec
from pyrec._translated.solver.crrect import crrect
from pyrec._translated.network.engeb import engeb
from pyrec._translated.rezoner.findsh import findsh
from pyrec._translated.rotation.fpft import fpft
from pyrec._translated.rezoner.getnewenv import getnewenv
from pyrec._translated.rezoner.hpoint import hpoint
from pyrec._translated.timestep.htimer import htimer
from pyrec._translated.convection.mix import mix
from pyrec._translated.convection.mixcz import mixcz
from pyrec._translated.io.parmin import parmin
from pyrec._translated.io.pdist import pdist
from pyrec._translated.io.putstore import putstore
from pyrec._translated.control.setcal import setcal
from pyrec._translated.control.setscal import setscal
from pyrec._translated.io.setups import setups
from pyrec._translated.io.starin import starin
from pyrec._translated.control.stepsave import stepsave
from pyrec._translated.control.version import setversion
from pyrec._translated.io.wrthead import wrthead
from pyrec._translated.io.wrtlst import wrtlst
from pyrec._translated.io.wrtout import wrtout

JSON = dimensions_mod.json

# Not in the Fortran: whether main() has started in this process (pyrec's run then runs a case in a new process).
started = False

# How a step ends (the model loop's exits).
NEXT = 0       # the next model (label 100)
END_KIND = 1   # a stop condition met: the kind card is done (GOTO 110)
RESCALE = 2    # the star of given Teff and L rescaled (CHKSCAL's LPASSR): the next kind card (GOTO 200)
NSPEC = 11        # the species saved at the step's start (Fortran line 777) ...
NSPEC_EXCOM = 15  # ... or with LEXCOM (line 778).


def _shells(dtype: type = float) -> np.ndarray:
    """An array over the shells, index 0 unused (JSON + 1 elements)."""
    return np.zeros(JSON + 1, dtype=dtype)


def _array(*shape: int, dtype: type = float):
    """A dataclass field holding a new zero array of this shape (Fortran's dimensions plus one each)."""
    return field(default_factory=lambda: np.zeros(shape, dtype=dtype))


# The most retries of a step that fails to converge (the step retry's NCUTMX).
NCUTMX = 5


def _e0p(v: float, w: int, d: int) -> str:
    """Fortran's Ew.d edit descriptor under the default scale factor 0P (0.ddd form, two exponent digits).

    Parameters
    ----------
    v : float
        The value.
    w, d : int
        The field's width and the digits after the point.

    Returns
    -------
    str
        The field, right-justified to w characters ('*' * w if too narrow).
    """
    if not math.isfinite(v):
        return iounits_mod.not_finite(v, w)
    # The mantissa rounded once, by Python's correctly rounded E format; the leading 0 dropped where
    # the field is too narrow, the E dropped for an exponent beyond 99, as gfortran does.
    m, ex = f"{v:.{d - 1}E}".split('E')
    sign = '-' if m.startswith('-') else ''
    digits = m.lstrip('-').replace('.', '')
    ex = 0 if v == 0 else int(ex) + 1
    exp = f"E{ex:+03d}" if abs(ex) <= 99 else f"{ex:+04d}"
    text = f"{sign}0.{digits}{exp}"
    if len(text) > w:
        text = f"{sign}.{digits}{exp}"
    return text.rjust(w) if len(text) <= w and abs(ex) <= 999 else '*' * w


@dataclass
class MainLocals:
    """main.f's locals that its model loop reads or sets, at the top of a pass
    (Fortran's names in lower case; arrays with one more element in each
    dimension, index 0 unused, as everywhere in pyrec). Not the star's
    `State` (pyrec/state.py): main()'s working variables.

    The scalars main() leaves undefined until a callee sets them start at 0
    or False (Fortran leaves them undefined). Locals used only before or after
    the model loop (the table files' names, the solar calibration's
    bookkeeping, the neutrino table's work arrays) stay main()'s own.

    Attributes
    ----------
    hs, hl, hr, hp, ht, hd : np.ndarray of float, shape (JSON + 1,)
        The model: log mass, luminosity, log radius, log pressure, log
        temperature, log density of each shell.
    lc : np.ndarray of bool, shape (JSON + 1,)
        Whether each shell is convective.
    hcomp : np.ndarray of float, shape (16, JSON + 1)
        The composition (X, Y, Z, the light elements, the CNO isotopes).
    hs1, hs2 : np.ndarray of float, shape (JSON + 1,)
        Each shell's mass (g, unlogged) and the mass between shell centers.
    hhc, hhb, hha, hpp, htt, hmax, nhmax, estore, hsrf : np.ndarray
        CRRECT's work arrays (shapes (JSON + 1,), (5, JSON + 1),
        (5, 3, JSON + 1), (JSON + 1,), (JSON + 1,), (5,), (5,) int, (5,),
        (7,)).
    fp, ft, omega, hi, hjm, hkerot, r0, eta2, qiw, hg, hkeroto : np.ndarray of float, shape (JSON + 1,)
        Rotation: the distortion terms, angular velocity, moment of
        inertia, angular momentum, rotational kinetic energy, and the rest.
    tlumx, tril, trit, ps, ts, rs, cfenv, v : np.ndarray of float
        The luminosities by source (9,), the envelope triangle (4,) each,
        the envelope's fit coefficients (10,), and STARIN's V (13,).
    hjm0, hcompp0 : np.ndarray of float, shapes (JSON + 1,), (16, JSON + 1)
        The start-of-step j and composition when structure and rotation are
        iterated (YREC's former COMMON/ORIGSTART/).
    mxzone, mxzon0, mrzone : np.ndarray of int, shapes (13, 3), (13, 3), (14, 3)
        The mixed and radiative zones.
    bl, teffl, smass, hstot : float
        log L, log Teff, the mass (solar units), log total mass.
    dage, ddage : float
        The age (Gyr) and the step (yr).
    delts, deltsh, delts0 : float
        The time step (s), HTIMER's, and the previous one.
    ftri, dwmax, gl, sjtot, skerot, senvold, vel, cmixl, xmsol : float
        The rest of the model's scalars, the mixing length, and the mass
        kept for the output (YREC's former COMMON/PULSE/).
    pol1, pot1, poa1, polen : float
        PDIST's last pulsation-output point.
    alri : float
        The calibration of a star of given Teff and L (YREC's former
        COMMON/CALSTAR/, with lstar and lpassr).
    ikut, istore, jcore, jenv, jenv0, jxbeg, jxend, jxmid, m, model : int
        The model's indices: the shells, the convection zones' edges, the
        H-burning shell, the model number.
    nrzone, nzone, nzone0, itdone : int
        CONVEC's zone counts and CRRECT's iterations done.
    nk, modeln, nao : int
        The kind card, the pass of its model loop, and the next of the
        ages AGEOUT (DATA NAO/1/).
    latmo, lderiv, lmix, locond, lnew, lshell, lnewfit, lprt0, large, lreset : bool
        The model's flags (CRRECT's, the shell's, the fitting point's,
        the rotation summary's, divergence).
    lpunch, lsavpu, lstar, lpassr : bool
        A model was calculated; LPULSE as read; the star calibration's flags.
    compmix : str
        The mixture's name.
    fpatm, fpenv, fpmod : str
        The pulsation output's files (PARMIN's).

    """

    # The model and its work arrays.
    hs: np.ndarray = field(default_factory=_shells)
    hl: np.ndarray = field(default_factory=_shells)
    hr: np.ndarray = field(default_factory=_shells)
    hp: np.ndarray = field(default_factory=_shells)
    ht: np.ndarray = field(default_factory=_shells)
    hd: np.ndarray = field(default_factory=_shells)
    lc: np.ndarray = field(default_factory=lambda: _shells(bool))
    hcomp: np.ndarray = _array(16, JSON + 1)
    hs1: np.ndarray = field(default_factory=_shells)
    hs2: np.ndarray = field(default_factory=_shells)
    hhc: np.ndarray = field(default_factory=_shells)
    hha: np.ndarray = _array(5, 3, JSON + 1)
    hhb: np.ndarray = _array(5, JSON + 1)
    hpp: np.ndarray = field(default_factory=_shells)
    htt: np.ndarray = field(default_factory=_shells)
    fp: np.ndarray = field(default_factory=_shells)
    ft: np.ndarray = field(default_factory=_shells)
    omega: np.ndarray = field(default_factory=_shells)
    hi: np.ndarray = field(default_factory=_shells)
    hjm: np.ndarray = field(default_factory=_shells)
    hkerot: np.ndarray = field(default_factory=_shells)
    r0: np.ndarray = field(default_factory=_shells)
    eta2: np.ndarray = field(default_factory=_shells)
    qiw: np.ndarray = field(default_factory=_shells)
    hg: np.ndarray = field(default_factory=_shells)
    hkeroto: np.ndarray = field(default_factory=_shells)
    tlumx: np.ndarray = _array(9)
    tril: np.ndarray = _array(4)
    trit: np.ndarray = _array(4)
    ps: np.ndarray = _array(4)
    ts: np.ndarray = _array(4)
    rs: np.ndarray = _array(4)
    cfenv: np.ndarray = _array(10)
    estore: np.ndarray = _array(5)
    hmax: np.ndarray = _array(5)
    nhmax: np.ndarray = _array(5, dtype=int)
    hsrf: np.ndarray = _array(7)
    v: np.ndarray = _array(13)
    hjm0: np.ndarray = field(default_factory=_shells)
    hcompp0: np.ndarray = _array(16, JSON + 1)
    mxzone: np.ndarray = _array(13, 3, dtype=int)
    mxzon0: np.ndarray = _array(13, 3, dtype=int)
    mrzone: np.ndarray = _array(14, 3, dtype=int)

    # Scalars: the model's, then the kind card's and the run's.
    bl: float = 0.0
    dage: float = 0.0
    ddage: float = 0.0
    delts: float = 0.0
    deltsh: float = 0.0
    delts0: float = 0.0
    ftri: float = 0.0
    hstot: float = 0.0
    smass: float = 0.0
    teffl: float = 0.0
    dwmax: float = 0.0
    gl: float = 0.0
    sjtot: float = 0.0
    skerot: float = 0.0
    senvold: float = 0.0
    vel: float = 0.0
    cmixl: float = 0.0
    xmsol: float = 0.0
    pol1: float = 0.0
    pot1: float = 0.0
    poa1: float = 0.0
    polen: float = 0.0
    alri: float = 0.0
    ikut: int = 0
    istore: int = 0
    jcore: int = 0
    jenv: int = 0
    jenv0: int = 0
    jxbeg: int = 0
    jxend: int = 0
    jxmid: int = 0
    m: int = 0
    model: int = 0
    nrzone: int = 0
    nzone: int = 0
    nzone0: int = 0
    itdone: int = 0
    nk: int = 0
    modeln: int = 0
    nao: int = 1
    latmo: bool = False
    lderiv: bool = False
    lmix: bool = False
    locond: bool = False
    lnew: bool = False
    lshell: bool = False
    lnewfit: bool = False
    lprt0: bool = False
    large: bool = False
    lreset: bool = False
    lpunch: bool = False
    lsavpu: bool = False
    lstar: bool = False
    lpassr: bool = False
    compmix: str = ''
    fpatm: str = ''
    fpenv: str = ''
    fpmod: str = ''


def step(s: MainLocals) -> int:
    """One pass of main.f's model loop (DO 100, model s.modeln of kind card
    s.nk): mass loss, mixing and burning, rezoning, the four levels of CRRECT
    (with rotation), light elements, the next time step, the output, and the
    stop conditions.

    Translates: main.f#(file level), lines 616–1190 (7be4133 with its pull requests' fixes)

    Parameters
    ----------
    s : MainLocals
        main()'s working variables at the top of the pass; its arrays are
        changed in place and its scalars set, as the Fortran's locals are.

    Returns
    -------
    int
        NEXT (the next model), END_KIND (a stop condition met: GOTO 110),
        or RESCALE (CHKSCAL's LPASSR: GOTO 200).

    """

    c = constants_mod
    nml = nmlpar_mod
    io = iounits_mod
    rl_ = runloop_mod
    ent = entrop_mod
    old = oldmod_mod

    # main()'s locals, from the state: the arrays (the same objects, changed in
    # place), then the scalars (written back at the end).
    hs, hl, hr, hp, ht, hd = s.hs, s.hl, s.hr, s.hp, s.ht, s.hd
    lc, hcomp, hs1, hs2, hhc = s.lc, s.hcomp, s.hs1, s.hs2, s.hhc
    hha, hhb, hpp, htt = s.hha, s.hhb, s.hpp, s.htt
    fp, ft, omega, hi, hjm = s.fp, s.ft, s.omega, s.hi, s.hjm
    hkerot, r0, eta2, qiw, hg, hkeroto = s.hkerot, s.r0, s.eta2, s.qiw, s.hg, s.hkeroto
    tlumx, tril, trit, ps, ts, rs, cfenv = s.tlumx, s.tril, s.trit, s.ps, s.ts, s.rs, s.cfenv
    estore, hmax, nhmax, hsrf, v = s.estore, s.hmax, s.nhmax, s.hsrf, s.v
    hjm0, hcompp0, mxzone, mxzon0, mrzone = s.hjm0, s.hcompp0, s.mxzone, s.mxzon0, s.mrzone
    bl, dage, ddage, delts, deltsh, delts0 = s.bl, s.dage, s.ddage, s.delts, s.deltsh, s.delts0
    ftri, hstot, smass, teffl, dwmax, gl = s.ftri, s.hstot, s.smass, s.teffl, s.dwmax, s.gl
    sjtot, skerot, senvold, vel = s.sjtot, s.skerot, s.senvold, s.vel
    cmixl, xmsol, alri = s.cmixl, s.xmsol, s.alri
    pol1, pot1, poa1, polen = s.pol1, s.pot1, s.poa1, s.polen
    ikut, istore, jcore, jenv, jenv0 = s.ikut, s.istore, s.jcore, s.jenv, s.jenv0
    jxbeg, jxend, jxmid, m, model = s.jxbeg, s.jxend, s.jxmid, s.m, s.model
    nrzone, nzone, nzone0, itdone = s.nrzone, s.nzone, s.nzone0, s.itdone
    nk, modeln, nao = s.nk, s.modeln, s.nao
    latmo, lderiv, lmix, locond, lnew = s.latmo, s.lderiv, s.lmix, s.locond, s.lnew
    lshell, lnewfit, lprt0, large, lreset = s.lshell, s.lnewfit, s.lprt0, s.large, s.lreset
    lpunch, lsavpu, lstar, lpassr = s.lpunch, s.lsavpu, s.lstar, s.lpassr
    compmix, fpatm, fpenv, fpmod = s.compmix, s.fpatm, s.fpenv, s.fpmod

    def _crrect(niter, lsbc, itlvl):
        """The four calls to CRRECT (below) differ only in NITER,
        LSBC and ITLVL; the other arguments are main's current values."""
        return crrect(
            delts, m, niter, lfini, large, lnew, lreset, lsbc,
            trit, tril, cfenv, ps, ts, rs, ftri, istore, estore,
            hstot, bl, teffl, hd, hha, hhb, hhc, hl, hmax, hp,
            hpp, hr, hs, hs1, hs2, hsrf, ht, htt, hcomp, lc,
            nhmax, tlumx, latmo, lderiv, lmix, locond,
            fp, ft, eta2, omega, r0, itdone, hg, hi, hjm, itlvl,
            mxzone, qiw, hkerot, hkeroto, cmixl)

    # The stage families (pyrec/support/hook.py) take the state as a pyrec State; main()'s scalars go
    # into s before a family's stage and come back after (the arrays are s's own, changed in place).
    rez, sol, tst = families.stage("rezoner"), families.stage("solver"), families.stage("timestep")

    def _put():
        s.bl, s.dage, s.ddage, s.delts, s.deltsh, s.delts0 = bl, dage, ddage, delts, deltsh, delts0
        s.ftri, s.hstot, s.smass, s.teffl, s.dwmax, s.gl = ftri, hstot, smass, teffl, dwmax, gl
        s.sjtot, s.skerot, s.senvold, s.vel = sjtot, skerot, senvold, vel
        s.cmixl, s.xmsol, s.alri = cmixl, xmsol, alri
        s.pol1, s.pot1, s.poa1, s.polen = pol1, pot1, poa1, polen
        s.ikut, s.istore, s.jcore, s.jenv, s.jenv0 = ikut, istore, jcore, jenv, jenv0
        s.jxbeg, s.jxend, s.jxmid, s.m, s.model = jxbeg, jxend, jxmid, m, model
        s.nrzone, s.nzone, s.nzone0, s.itdone = nrzone, nzone, nzone0, itdone
        s.nk, s.modeln, s.nao = nk, modeln, nao
        s.latmo, s.lderiv, s.lmix, s.locond, s.lnew = latmo, lderiv, lmix, locond, lnew
        s.lshell, s.lnewfit, s.lprt0, s.large, s.lreset = lshell, lnewfit, lprt0, large, lreset
        s.lpunch, s.lsavpu, s.lstar, s.lpassr = lpunch, lsavpu, lstar, lpassr
        s.compmix, s.fpatm, s.fpenv, s.fpmod = compmix, fpatm, fpenv, fpmod

    def _get():
        nonlocal bl, dage, ddage, delts, deltsh, delts0, ftri, hstot, smass, teffl, dwmax, gl, sjtot, skerot, senvold
        nonlocal vel, cmixl, xmsol, alri, pol1, pot1, poa1, polen, ikut, istore, jcore, jenv, jenv0, jxbeg, jxend, jxmid
        nonlocal m, model, nrzone, nzone, nzone0, itdone, nk, modeln, nao, latmo, lderiv, lmix, locond, lnew, lshell
        nonlocal lnewfit, lprt0, large, lreset, lpunch, lsavpu, lstar, lpassr, compmix, fpatm, fpenv, fpmod
        bl, dage, ddage, delts, deltsh, delts0 = s.bl, s.dage, s.ddage, s.delts, s.deltsh, s.delts0
        ftri, hstot, smass, teffl, dwmax, gl = s.ftri, s.hstot, s.smass, s.teffl, s.dwmax, s.gl
        sjtot, skerot, senvold, vel = s.sjtot, s.skerot, s.senvold, s.vel
        cmixl, xmsol, alri = s.cmixl, s.xmsol, s.alri
        pol1, pot1, poa1, polen = s.pol1, s.pot1, s.poa1, s.polen
        ikut, istore, jcore, jenv, jenv0 = s.ikut, s.istore, s.jcore, s.jenv, s.jenv0
        jxbeg, jxend, jxmid, m, model = s.jxbeg, s.jxend, s.jxmid, s.m, s.model
        nrzone, nzone, nzone0, itdone = s.nrzone, s.nzone, s.nzone0, s.itdone
        nk, modeln, nao = s.nk, s.modeln, s.nao
        latmo, lderiv, lmix, locond, lnew = s.latmo, s.lderiv, s.lmix, s.locond, s.lnew
        lshell, lnewfit, lprt0, large, lreset = s.lshell, s.lnewfit, s.lprt0, s.large, s.lreset
        lpunch, lsavpu, lstar, lpassr = s.lpunch, s.lsavpu, s.lstar, s.lpassr
        compmix, fpatm, fpenv, fpmod = s.compmix, s.fpatm, s.fpenv, s.fpmod

    def _stage(call):
        _put()
        st = families.state_view(s)
        result = call(st)
        families.state_back(st, s)
        _get()
        return result

    # Fortran lines 617–620.
    if nml.lrwsh:
        io.rewind(io.ishort)

    # Pulsation output on the last model of the run (Fortran lines 622–624).
    if modeln == nml.nmodls[nk] and nk == nml.numrun:
        nml.lpulse = lsavpu

    # Pulsation output at chosen ages (AGEOUT), for the steps before
    # and after each (JVS 02/11) (Fortran lines 633–663).
    a = acdpth_mod
    if a.lacout:
        a.ladon = True
    else:
        a.ladon = False
    if a.lacout:
        if a.ljwrt:
            print('LJWRT on')
            nml.lpulse = lsavpu
            nao = nao + 1
            a.lclcd = True
            a.ljlast = False
            a.ljwrt = False
        elif not a.ljwrt:
            a.lclcd = False
        if nao < 6:
            if (dage + ddage / 1.0e9 - a.ageout[nao] <= 0.0
                    and dage + 2.0 * ddage / 1.0e9
                    - a.ageout[nao] >= 0.0
                    and not a.ljwrt):
                print('AGEOUT reached')
                nml.lpulse = lsavpu
                a.lclcd = True
                a.ljlast = True
                a.ljwrt = True

    # The end-of-card flags as they are before the step is found to land on ENDAGE: a retried step, at a smaller
    # time step, no longer lands there (the step retry).
    lsoundsv = sound_mod.lsound
    lpulsesv = nml.lpulse

    # At the final age, pulsation output and sound speed (MHP 10/24) (Fortran lines 676–681).
    if (rl_.lendag[nk] and nml.endage[nk] > 0.0
            and abs(nml.endage[nk] - dage * 1.0e9 - ddage) <= 1.0):
        nml.lpulse = lsavpu
        sound_mod.lsound = True

    # Fortran lines 687–691.
    if nml.lpout:
        pol1, pot1, poa1, polen = pdist(
            pol1, pot1, poa1, polen, bl, teffl, modeln, nk, fpatm,
            fpenv, fpmod, dage)

    # The model at the start of the step, kept by STEPSAVE so that a step that fails to converge can be retried from
    # it (the step retry; Fortran lines 693–703).
    ncut = 0
    lage = False  # set at each pass below, and read only after a failed one
    stepsave(False, hcomp, hd, hg, hi, hjm, hkerot, hkeroto, hl, hp, hpp, hr, hs, hs1, hs2, ht, htt, hhc, omega, qiw,
             r0, eta2, fp, ft, cfenv, tlumx, tril, trit, ps, ts, rs, estore, v, bl, dage, ddage, delts, delts0, deltsh,
             ftri, hstot, sjtot, skerot, smass, teffl, vel, senvold, mxzone, mxzon0, mrzone, istore, jcore, jenv, m,
             model, nzone, nrzone, jxbeg, jxend, jxmid, lc, lnew, lshell, lreset)

    # Label 15: the step, from STARIN (after a failure) to the end
    # of the rotation iterations. GOTO 15 is `continue` below.
    while True:
        # "STARIN called here for timestep cutting": a step that fails to converge is retried from the saved model,
        # with the time step halved at each retry, up to NCUTMX times; only then does STARIN stop the run. A step
        # that does not age the model (LAGE false) is not retried, since its solve would be the same (the step
        # retry; before it, STARIN stopped the run at the first failure; Fortran lines 704–729).
        if large and lage and ncut < NCUTMX:
            (bl, dage, ddage, delts, delts0, deltsh, ftri, hstot, sjtot, skerot, smass, teffl, vel, senvold, istore,
             jcore, jenv, m, model, nzone, nrzone, jxbeg, jxend, jxmid, lnew, lshell, lreset) = stepsave(
                True, hcomp, hd, hg, hi, hjm, hkerot, hkeroto, hl, hp, hpp, hr, hs, hs1, hs2, ht, htt, hhc, omega, qiw,
                r0, eta2, fp, ft, cfenv, tlumx, tril, trit, ps, ts, rs, estore, v, bl, dage, ddage, delts, delts0,
                deltsh, ftri, hstot, sjtot, skerot, smass, teffl, vel, senvold, mxzone, mxzon0, mrzone, istore, jcore,
                jenv, m, model, nzone, nrzone, jxbeg, jxend, jxmid, lc, lnew, lshell, lreset)
            sound_mod.lsound = lsoundsv
            nml.lpulse = lpulsesv
            ncut = ncut + 1
            delts = delts * 0.5**ncut
            deltsh = abs(delts)
            io.write(io.ishort, f" MODEL{io.iw(model + 1, 7)} FAILED TO CONVERGE; RETRY{io.iw(ncut, 2)} WITH TIME STEP"
                                f"{delts / c.csecyr:12.4E} YR")                    # format 16
            large = False
        # With LARGE still set, STARIN prints RUN STOPPED and stops (Fortran lines 730–747).
        if large:
            (bl, dage, ddage, delts, deltsh, ftri, hstot, ikut,
             istore, lnew, m, model, sjtot, skerot,
             smass, teffl, vel, compmix) = starin(
                bl, cfenv, dage, ddage, delts, deltsh, eta2, fp, ft,
                ftri, hcomp, hd, hi, hjm, hkerot, hl, hp, hr, hs,
                hs1, hs2, hstot, ht, ikut, istore, jenv, large, lc,
                lnew, m, model, nk, omega, ps, qiw, r0,
                rs, sjtot, skerot, smass, teffl, tlumx, tril, trit,
                ts, vel, hg, v, cmixl, compmix)
            if omega[1] == 0 and nml.lrot:
                print('LROT set to TRUE, but OMEGA(1) = 0. Stopping.'
                      ' Initialize rotation rates or set LROT to'
                      ' FALSE.')  # format 18
                raise SystemExit(3)
        lpunch = True

        # Age the model, unless the kind card only relaxes a
        # rescaled model (pre-main-sequence models, log Tc < 6.6,
        # still age as a failsafe, unless L_ZERODT_PREMS is set)
        # (Fortran lines 762–770).
        # Question (see the page): the 6.6.
        if rl_.iresca[nk] != 2 and model >= 0:
            lage = True
        elif (not nml.l_zerodt_prems and model >= 0
              and ht[1] < 6.6):
            lage = True
        else:
            lage = False
        lnewfit = False

        # Mass loss, mixing and the age (Fortran lines 771–791).
        if lage:
            # Mass loss.
            # The mass-loss family, on a State-like view (its scalars read back).
            fv = families.view(
                log_luminosity=bl, age=dage, composition=hcomp, log_density=hd, specific_angular_momentum=hjm,
                log_pressure=hp, log_radius=hr, log_mass=hs, shell_mass=hs1, mass_between_centers=hs2,
                log_total_mass=hstot, log_temperature=ht, envelope_base_shell=jenv, new_envelope=lnew, n_shells=m,
                omega=omega, mass=smass, log_teff=teffl, envelope_fit_mass_old=senvold, new_fitting_point=lnewfit)
            delts = families.stage("mass_loss")(fv, delts)
            hstot, lnew, smass, senvold, lnewfit = (fv.log_total_mass, fv.new_envelope, fv.mass,
                                                    fv.envelope_fit_mass_old, fv.new_fitting_point)
            # The composition at the start of the step.
            nspec = NSPEC
            if nml.lexcom:
                nspec = NSPEC_EXCOM
            if accel.USE_NUMBA:
                _step_save_comp_nb(m, nspec, hcomp, old.hcompp)
            else:
                step_save_comp(m, nspec, hcomp, old.hcompp)
            # Mixing, burning and settling.
            itlvl = 1
            ddage, jcore, jenv = mix(
                delts, hcomp, hd, hl, hp, hr, hs, hs1, hs2, hstot, ht,
                itlvl, lc, m, ddage, jcore, jenv, mxzone, mxzon0,
                teffl, cmixl)
            ddage = delts / c.csecyr
            dage = dage + 1.0e-9 * ddage

        if rez is not None:  # the rezone stage (main.f 813-846) by the installed family
            _stage(rez)
        else:
            # Rezone, except for He-flash runs, which only keep the old
            # model for PTIME (Fortran lines 813–840).
            if not nml.lkuthe:
                m, lreset, jcore, jenv, sjtot, skerot = hpoint(
                    m, hstot, hs, hs1, hs2, ht, hp, hr, lc, hl, hd,
                    hcomp, ps, rs, estore, istore, lreset, jxbeg, model,
                    lshell, jcore, jenv, omega, eta2, r0, hi, hjm,
                    hkerot, sjtot, skerot, fp, ft, hg, qiw, teffl, cmixl)
                deuter_mod.jcz = jenv
            else:
                for i in range(1, m + 1):
                    old.hpo[i] = hp[i]
                    old.hto[i] = ht[i]
                    old.hro[i] = hr[i]
                    old.hlo[i] = hl[i]
                    old.hdo[i] = hd[i]
                old.tefflo = teffl
                old.hlsuro = hl[m]

            # Fortran lines 842–846.
            if nml.lrot:
                for i in range(1, m + 1):
                    hkeroto[i] = hkerot[i]

        if sol is not None:  # the structure stage (main.f 849-1060) by the installed family
            _stage(families.stage("network").light_elements_start)   # main.f 849-866, before the solver
            result = _stage(lambda st: sol(st, None, None, delts if lage else -abs(delts)))
            if not result.converged:
                continue                              # go to 15 (large set)
            break

        # Light elements at the start of the step (Fortran lines 849–866).
        if nml.lexcom:
            prevcz_mod.rbase0 = 0.0
            jenv0 = jenv
            if nml.lovste:
                liov_mod.pscal0 = nml.alphae * math.exp(
                    c.clndp * (hp[jenv] + 2.0 * hr[jenv] - hd[jenv]
                               - c.cgl - hs[jenv]))
            else:
                liov_mod.pscal0 = 0.0
            # J = 2: the start-of-step rates, from the saved model. By the network family (which sets JENV0,
            # RBASE0, and PSCAL0 again, as above).
            families.stage("network").light_elements_start(families.view(
                composition=hcomp, log_density=hd, log_temperature=ht, n_shells=m, envelope_base_shell=jenv,
                log_pressure=hp, log_radius=hr, log_mass=hs))

        # Flags for CRRECT: LNEW0, a new envelope triangle on the
        # first iteration; LFINI, converged; LARGE, diverged (Fortran lines 874–879).
        if nml.lnew0:
            lnew = True
        if not lage:
            delts = -abs(delts)
        ctol_mod.fcorr = abs(nml.fcorr0) - nml.fcorri
        itdone = 0
        large = False
        lfini = False

        # First guess of the structure (Fortran lines 880–909).
        first_guess = _step_first_guess_nb if accel.USE_NUMBA else step_first_guess
        first_guess(m, not (not nml.lnews or delts <= 0.0), delts, htt, hpp, ht, hp, hl, hr, hhc, ent.htt0, ent.hpp0,
                    ent.hll0, ent.hrr0)

        # Level 1: the previous envelope triangle (Fortran lines 914–928).
        niter = nml.niter1
        lsbc = False
        itlvl = 1
        (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
         latmo, lderiv, lmix, locond, itdone) = _crrect(
            niter, lsbc, itlvl)
        if large:
            continue                              # go to 15

        # Level 2: check the surface boundary condition (Fortran lines 929–940).
        lsbc = True
        niter = nml.niter2
        itlvl = 2
        (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
         latmo, lderiv, lmix, locond, itdone) = _crrect(
            niter, lsbc, itlvl)
        if large:
            continue                              # go to 15

        # Store the rates of change for the next step's guess (Fortran lines 943–950).
        if delts > 0.0:
            store_rates = _step_store_rates_nb if accel.USE_NUMBA else step_store_rates
            store_rates(m, delts, htt, hpp, hl, hr, old.hlo, old.hro, ent.htt0, ent.hpp0, ent.hll0, ent.hrr0)

        # Level 3 (Fortran lines 952–966).
        lsbc = False
        niter = nml.niter3
        itlvl = 3
        (lfini, large, lnew, lreset, lsbc, ftri, istore, bl, teffl,
         latmo, lderiv, lmix, locond, itdone) = _crrect(
            niter, lsbc, itlvl)
        if large:
            continue                              # go to 15
        if not nml.lrot:
            nml.itdif1 = 1

        # With rotation, iterate between structure and rotation
        # ITDIF1 times from the start-of-step j and composition (Fortran lines 972–989).
        if nml.itdif1 > 1:
            for i in range(1, m + 1):
                hjm0[i] = hjm[i]
                for j in range(1, 16):
                    hcompp0[j, i] = old.hcompp[j, i]
        goto15 = False
        for itrot in range(1, nml.itdif1 + 1):
            if itrot > 1:
                for i in range(1, m + 1):
                    for j in range(1, 16):
                        old.hcompp[j, i] = hcompp0[j, i]

            # Level 4: repeats the iteration between mixing and
            # structure (not for models where semiconvection matters,
            # where it oscillates; for high-precision work such as
            # solar models) (7/91) (Fortran lines 990–1014).
            # Question (see the page): what level 4 is for; operator splitting.
            niter = nml.niter4
            lsbc = False
            itlvl = 4
            (lfini, large, lnew, lreset, lsbc, ftri, istore, bl,
             teffl, latmo, lderiv, lmix, locond,
             itdone) = _crrect(niter, lsbc, itlvl)
            if not lfini:
                # Not converged: treat as diverged.
                large = True
                goto15 = True
                break

            # Converged: fully mix the convection zones (LIMIX, so that
            # the correct gradients are used) (G. Somers 6/14) (Fortran lines 1025–1027).
            limix = True  # noqa: F841  (unused in the Fortran too)
            mixcz(hcomp, hs2, lc, m)

            # The total age, for disk locking (MHP 9/94); rotation (Fortran lines 1031–1060).
            disk_mod.sage = dage
            if nml.lrot:
                if itrot > 1:
                    for i in range(1, m + 1):
                        hjm[i] = hjm0[i]
                # Print the rotation summary at the final age.
                if (rl_.lendag[nk] and nml.endage[nk] > 0.0
                        and abs(nml.endage[nk] - dage * 1.0e9
                                - ddage) <= 1.0):
                    lprt0 = True
                else:
                    lprt0 = False
                # The new Omega: transport and wind loss.
                # The distortion terms (FPFT) too. By the rotation family, on a State-like view.
                fv = families.view(
                    log_luminosity=bl, max_omega_change=dwmax, distortion_fp=fp, distortion_ft=ft, composition=hcomp,
                    log_density=hd, specific_angular_momentum=hjm, luminosity=hl, log_pressure=hp, log_radius=hr,
                    log_mass=hs, shell_mass=hs1, mass_between_centers=hs2, log_total_mass=hstot,
                    log_temperature=ht, convective=lc, n_shells=m, mass=smass, log_teff=teffl, radau_eta2=eta2,
                    mean_gravity=hg, moment_of_inertia=hi, omega=omega, dinertia_domega=qiw, equivalent_radius=r0,
                    envelope_base_shell_start=jenv0, mixing_length=cmixl, rotation_summary=lprt0)
                families.stage("rotation")(fv, None, delts)
                bl, dwmax, jenv0 = fv.log_luminosity, fv.max_omega_change, fv.envelope_base_shell_start

        if goto15:
            continue                              # go to 15
        break

    # The H-burning shell and convection-zone edges again (Fortran lines 1063–1064).
    if rez is not None:  # findsh by the rezoner (locate_zones)
        _stage(rez.locate_zones)
    else:
        jcore, jenv, jxbeg, jxend, jxmid, lshell = findsh(
            hcomp, hl, lc, m, jcore, jenv, jxbeg, jxend, jxmid, lshell)

    # Light-element burning (with rotational mixing, GETW does it) (Fortran lines 1066–1086).
    if nml.lexcom and model >= 0 and delts > 0.0:
        if not nml.lrot or not nml.linstb:
            jcore, jenv, nrzone, nzone, nzone0 = convec(
                hcomp, hd, hp, hr, hs, ht, lc, m, mrzone, mxzone,
                mxzon0, jcore, jenv, nrzone, nzone, nzone0)
            jenv1 = jenv
            if nml.lovste:
                liov_mod.pscal1 = nml.alphae * math.exp(
                    c.clndp * (hp[jenv] + 2.0 * hr[jenv] - hd[jenv]
                               - c.cgl - hs[jenv]))
            else:
                liov_mod.pscal1 = 0.0
            # J = 1: the end-of-step rates, from the new model.
            families.stage("network").light_elements(families.view(  # the network family
                composition=hcomp, log_density=hd, log_temperature=ht, n_shells=m, log_radius=hr, shell_mass=hs1,
                mass_between_centers=hs2, envelope_base_shell=jenv1, envelope_base_shell_start=jenv0), None, delts)

    # Restore the earlier fitting point after accretion (MHP 07/02) (Fortran lines 1089–1097).
    if rez is not None:  # the fitting point by the rezoner
        _stage(rez.restore_fitting_point)
    elif lnewfit:
        senvold, sjtot, skerot, m, lnew = getnewenv(
            senvold, hcomp, hd, hl, hp, hr, hs, hs1, hs2, hstot, ht,
            lc, eta2, hi, hjm, qiw, r0, hkerot, bl, sjtot, skerot,
            teffl, m, lnew, cmixl)
        fpft(hd, hr, hs, m, omega, eta2, fp, ft, hg, r0)
        lnewfit = False

    # The time step for the next model (HTIMER also locates the
    # H-burning shell) (Fortran lines 1101–1107).
    if tst is not None:  # the time step (main.f 1101-1125) by the installed family
        _stage(tst)
    else:
        delts = abs(delts)
        delts0 = delts
        delts, deltsh, ddage, dwmax = htimer(
            delts, deltsh, m, hd, hl, hs1, hs2, ht, hcomp, jcore, jxmid,
            tlumx, dage, ddage, nk, hp, hr, omega, dwmax, jxbeg, teffl)

        # At a fixed final age, write the previous step, floored at 1D-3
        # of the age (DAGE in Gyr), rather than the clipped last one, so
        # that the sequence can be continued (Fortran lines 1112–1125).
        if rl_.lendag[nk] and nml.endage[nk] > 0.0:
            if nml.endage[nk] - dage * 1.0e9 <= 1.0:
                delts = max(delts0, 1.0e-3 * dage * 1.0e9 * c.csecyr)
                ddage = delts / c.csecyr
            else:
                delts0 = delts
        else:
            delts0 = delts

    # The model number, and the output driver (Fortran lines 1126–1142).
    if rl_.iresca[nk] != 2:
        model = model + 1
    # The last model of the last run, flagged for the pulsation model (WRTMOD) by the same tests that end the run
    # below: its model count, its end age, and its central D, X, and Y (YREC's pull request #77).
    rl_.lplast = nk == nml.numrun and (modeln == nml.nmodls[nk] or (
        rl_.lendag[nk] and ((nml.endage[nk] > 0.0 and (nml.endage[nk] - dage * 1.0e9) <= 1.0)
                            or (nml.end_dcen[nk] > 0.0 and hcomp[12, 1] < nml.end_dcen[nk])
                            or (nml.end_xcen[nk] > 0.0 and hcomp[1, 1] < nml.end_xcen[nk])
                            or (nml.end_ycen[nk] > 0.0 and hcomp[2, 1] < nml.end_ycen[nk]))))
    gl, lpunch = wrtout(
        hcomp, hd, hl, hp, hr, hs, hs1, ht, lc, m, model, dage,
        ddage, smass, teffl, bl, gl, lshell, jxbeg, jxmid, jxend,
        jcore, jenv, tlumx, trit, tril, ps, ts, rs, cfenv, ftri,
        hstot, omega, lpunch, fp, ft, eta2, r0, hjm, hi, sjtot,
        skerot, hs2, cmixl, xmsol, compmix)
    rl_.lplast = False

    # Stop conditions (MHP 10/24) (Fortran lines 1148–1176).
    # Suspected bug (see the page): LENDAG is set only for KINDRN = 1.
    if tst is not None:  # YREC's stops (pyrec.model.yrec_stops), with the time step's family
        outcome = {'next': NEXT, 'end_kind': END_KIND, 'rescale': RESCALE}[_stage(families.stop_outcome)]
    else:
        outcome = NEXT
        if (rl_.lendag[nk] and nml.endage[nk] > 0.0
                and (nml.endage[nk] - dage * 1.0e9) <= 1.0):
            outcome = END_KIND                                # go to 110
        else:
            lend_kind = False
            if (rl_.lendag[nk] and nml.end_dcen[nk] > 0.0
                    and hcomp[12, 1] < nml.end_dcen[nk]):
                print(f"CENTRAL D {_e0p(hcomp[12, 1], 12, 4)} BELOW STOP VALUE "
                      f"{_e0p(nml.end_dcen[nk], 12, 4)}")            # format 104
                lend_kind = True
            if (rl_.lendag[nk] and nml.end_xcen[nk] > 0.0
                    and hcomp[1, 1] < nml.end_xcen[nk]):
                print(f"CENTRAL X {_e0p(hcomp[1, 1], 12, 4)} BELOW STOP VALUE "
                      f"{_e0p(nml.end_xcen[nk], 12, 4)}")            # format 105
                lend_kind = True
            if (rl_.lendag[nk] and nml.end_ycen[nk] > 0.0
                    and hcomp[2, 1] < nml.end_ycen[nk]):
                print(f"CENTRAL Y {_e0p(hcomp[2, 1], 12, 4)} BELOW STOP VALUE "
                      f"{_e0p(nml.end_ycen[nk], 12, 4)}")            # format 106
                lend_kind = True
            if lend_kind:
                nml.lpulse = lsavpu
                sound_mod.lsound = True
                lprt0 = True
                outcome = END_KIND                            # go to 110

            # Is the model near the desired Teff and L? If not, rescale and
            # try again (Fortran lines 1178–1187).
            elif nml.lcalst and not lstar:
                if nk % 2 == 0:
                    if modeln == 1:
                        teffi = 10.0**teffl  # noqa: F841  (unused in the Fortran too)
                    else:
                        alri, lstar, lpassr = chkscal(bl, teffl, dage, nk,
                                                      alri, lstar, lpassr)
                        if lpassr:
                            outcome = RESCALE                 # go to 200

    # The scalars back into the state (label 100, or the exits to 110 and 200).
    s.bl, s.dage, s.ddage, s.delts, s.deltsh, s.delts0 = bl, dage, ddage, delts, deltsh, delts0
    s.ftri, s.hstot, s.smass, s.teffl, s.dwmax, s.gl = ftri, hstot, smass, teffl, dwmax, gl
    s.sjtot, s.skerot, s.senvold, s.vel = sjtot, skerot, senvold, vel
    s.cmixl, s.xmsol, s.alri = cmixl, xmsol, alri
    s.pol1, s.pot1, s.poa1, s.polen = pol1, pot1, poa1, polen
    s.ikut, s.istore, s.jcore, s.jenv, s.jenv0 = ikut, istore, jcore, jenv, jenv0
    s.jxbeg, s.jxend, s.jxmid, s.m, s.model = jxbeg, jxend, jxmid, m, model
    s.nrzone, s.nzone, s.nzone0, s.itdone = nrzone, nzone, nzone0, itdone
    s.nk, s.modeln, s.nao = nk, modeln, nao
    s.latmo, s.lderiv, s.lmix, s.locond, s.lnew = latmo, lderiv, lmix, locond, lnew
    s.lshell, s.lnewfit, s.lprt0, s.large, s.lreset = lshell, lnewfit, lprt0, large, lreset
    s.lpunch, s.lsavpu, s.lstar, s.lpassr = lpunch, lsavpu, lstar, lpassr
    s.compmix, s.fpatm, s.fpenv, s.fpmod = compmix, fpatm, fpenv, fpmod
    return outcome


def main() -> None:
    """YREC's main program: settings and tables, then for each kind card
    the starting model and the model loop (step(), one model each), with
    the solar and stellar calibrations around it.

    Translates: main.f#(file level) (7be4133 with its pull requests' fixes)

    No arguments; it ends with STOP (SystemExit). The program is the sequence of its blocks, each a function of this
    module (main_setup, main_setup_calibration, main_start_kind, the model loop, main_end_kind, main_check_calibration,
    main_summary). pyrec.driver.YRECDriver.run_job runs the same sequence, with each kind card's model loop by a
    `Model` and the calibrations by pyrec.calibration.Calibration.

    """
    # Not in the Fortran: this process has started a run (the translated modules hold its state from here on).
    global started
    started = True

    # The model, its work arrays, and the scalars the loop uses (MainLocals: 0 or
    # False where the Fortran leaves them undefined; NAO from DATA NAO/1/).
    s = MainLocals()
    # The run's I/O, not in the Fortran (npyio): the tables read from binary copies (PYREC_TABLES_IO=npy, the
    # default) or from YREC's text; the output written as YREC's text files (PYREC_OUTPUT_IO=text, the default) or
    # recorded as NPZ; PYREC_IO sets both. Chosen here and passed to nothing compiled.
    tables_io, output_io = npyio.io_modes_from_env()
    npyio.start(tables_io, record=output_io == "npy")
    # The driver (a Model with YREC's families, installed here) runs the job: the setup, the kind-card loop with
    # each kind card's model loop by a Model, the calibrations; None: this module's own blocks and the translated
    # model loop, step() (PYREC_FAMILIES=0, PYREC_MODEL=0, or PYREC_STAGES set).
    drv = families.driver()
    if drv is not None:
        drv.run_job(s)                                    # ends with STOP
        return

    main_setup(s)
    cal = main_setup_calibration(s)

    # The kind-card loop (DO 200) (Fortran lines 405–1247).
    for nk in range(1, nmlpar_mod.numrun + 1):
        main_start_kind(s, nk)

        # The model loop (DO 100): one evolutionary step each, step() (Fortran lines 616–1190).
        goto200 = False
        for modeln in range(1, nmlpar_mod.nmodls[nk] + 1):
            s.modeln = modeln
            outcome = step(s)
            if outcome == END_KIND:
                break                                     # go to 110
            if outcome == RESCALE:
                goto200 = True
                break                                     # go to 200
        # label 100 (end of the model loop)
        if goto200:
            continue                                      # go to 200
        main_end_kind(s)
        if main_check_calibration(s, nk, cal):
            break                                         # go to 250
        # label 200
    else:
        # DO 200 completed (or ran no iteration): Fortran leaves NK at
        # max(1, NUMRUN + 1), which label 250's block below reads (Fortran
        # lines 1282–1284); Python's for leaves nk at numrun (unset for no
        # iteration). The exits to label 250 above keep nk as it was.
        nk = max(1, nmlpar_mod.numrun + 1)
    main_summary(s, nk, cal)


def main_setup(s: MainLocals) -> None:
    """main.f's start (Fortran lines 357–380): the version, PARMIN, SETUPS, the age factor.

    Parameters
    ----------
    s : MainLocals
        main()'s working variables: PDIST's file names, LPUNCH, and LSAVPU set.

    """
    nml = nmlpar_mod
    io = iounits_mod

    # Start: the version; IOWR (PARMIN sets it again) (Fortran lines 359–363).
    yrecver, githash = setversion('', '')
    io.iowr = 9
    # LPUNCH is true once the first model is calculated.
    s.lpunch = False

    # Read the run's parameters; it returns the table files' names (Fortran lines 365–367).
    (falex06, fallard, fatm, ffermi, fliv95, s.fpatm, s.fpenv, s.fpmod, fpurez,
     fscvh, fscvhe, fscvz) = parmin('', '', '', '', '', '', '', '', '', '',
                                    '', '', yrecver, githash)

    # Constants and tables (Fortran lines 370–371).
    setups(falex06, fallard, fatm, ffermi, fliv95, fpurez, fscvh, fscvhe,
           fscvz)

    # The Monte Carlo option is removed: one pass, the age factor 1 (Fortran lines 377–380).
    s.lsavpu = nml.lpulse

def main_setup_calibration(s: MainLocals) -> dict:
    """The calibrations' setup (Fortran lines 377–400): the solar calibration's starting estimates (SETCAL), the star
    calibration's (SETSCAL).

    Parameters
    ----------
    s : MainLocals
        main()'s working variables: the star calibration's values set.

    Returns
    -------
    dict
        The solar calibration's values, which main.f keeps in its locals from kind card to kind card: lsol, iconv,
        xguess, aguess, the derivatives dldx, drdx, dlda, drda, LPTIME and KTTAU as read (lptimesv, kttausv), and
        rll (log R/Rsun at the last check).

    """
    nml = nmlpar_mod
    rl_ = runloop_mod
    # DATA DLDX,DRDX,DLDA,DRDA,LSOL/4*0.0D0,.FALSE./ (explicit, since
    # SETCAL may never run while LSOL is still tested at the end).
    cal = dict(lsol=False, iconv=0, xguess=0.0, aguess=0.0, dldx=0.0, drdx=0.0, dlda=0.0, drda=0.0,
               lptimesv=False, kttausv=0, rll=0.0)
    # The Monte Carlo option is removed: one pass, the age factor 1 (Fortran lines 377–380).
    facage = 1.0

    # Automatic solar calibration: starting estimates of alpha and X (Fortran lines 386–395).
    if nml.lcals:
        cal['lsol'] = setcal(facage, cal['lsol'])
        cal['iconv'] = 1
        cal['xguess'] = rl_.rescal[2, 1]
        cal['aguess'] = nml.cmixla[1]
        cal['lptimesv'] = nml.lptime   # LPTIME, KTTAU restored at each cycle
        cal['kttausv'] = nml.kttau
    else:
        cal['iconv'] = 0

    # Calibration of a star of given Teff and L (Fortran lines 398–400).
    if nml.lcalst:
        s.alri, s.lstar, s.lpassr = setscal(s.alri, s.lstar, s.lpassr)
    return cal


def main_start_kind(s: MainLocals, nk: int) -> None:
    """The top of the kind-card loop (Fortran lines 405–611): the kind card's settings, its starting model (STARIN),
    the stop conditions it already meets disabled, the output files' headers, the zones' edges, the first time step,
    and the rates of change zeroed.

    Parameters
    ----------
    s : MainLocals
        main()'s working variables, set in place.
    nk : int
        The kind card.

    """
    c = constants_mod
    nml = nmlpar_mod
    io = iounits_mod
    rl_ = runloop_mod
    ent = entrop_mod
    s.nk = nk
    sound_mod.lsound = False
    label_mod.xenv0 = nml.xenv0a[nk]
    label_mod.zenv0 = nml.zenv0a[nk]
    s.cmixl = nml.cmixla[nk]
    cenv_mod.lsenv0 = nml.lsenv0a[nk]
    cenv_mod.senv0 = nml.senv0a[nk]
    s.lreset = False
    s.large = False
    s.sjtot = 0.0
    s.skerot = 0.0

    # Read in (or keep) the starting model (Fortran lines 421–436).
    (s.bl, s.dage, s.ddage, s.delts, s.deltsh, s.ftri, s.hstot, s.ikut, s.istore, s.lnew,
     s.m, s.model, s.sjtot, s.skerot, s.smass, s.teffl, s.vel,
     s.compmix) = starin(
        s.bl, s.cfenv, s.dage, s.ddage, s.delts, s.deltsh, s.eta2, s.fp, s.ft, s.ftri,
        s.hcomp, s.hd, s.hi, s.hjm, s.hkerot, s.hl, s.hp, s.hr, s.hs, s.hs1, s.hs2, s.hstot, s.ht,
        s.ikut, s.istore, s.jenv, s.large, s.lc, s.lnew, s.m, s.model, nk, s.omega, s.ps,
        s.qiw, s.r0, s.rs, s.sjtot, s.skerot, s.smass, s.teffl, s.tlumx, s.tril,
        s.trit, s.ts, s.vel, s.hg, s.v, s.cmixl, s.compmix)
    if s.omega[1] == 0 and nml.lrot:
        print('LROT set to TRUE, but OMEGA(1) = 0. Stopping.'
              ' Initialize rotation rates or set LROT to FALSE.')
        raise SystemExit(3)

    # Disable stop conditions the starting model already meets (Fortran lines 438–468).
    hcomp = s.hcomp
    if rl_.lendag[nk]:
        if nml.end_dcen[nk] > 0.0 and hcomp[12, 1] < nml.end_dcen[nk]:
            nml.end_dcen[nk] = -nml.end_dcen[nk]
            msg = (f"STARTING D {_e0p(hcomp[12, 1], 12, 4)} BELOW STOP VALUE "
                   f"{_e0p(nml.end_dcen[nk], 12, 4)} STOP DISABLED.")  # 101
            print(msg)
            io.write(io.ishort, msg)
        if nml.end_xcen[nk] > 0.0 and hcomp[1, 1] < nml.end_xcen[nk]:
            nml.end_xcen[nk] = -nml.end_xcen[nk]
            msg = (f"STARTING X {_e0p(hcomp[1, 1], 12, 4)} BELOW STOP VALUE "
                   f"{_e0p(nml.end_xcen[nk], 12, 4)} STOP DISABLED.")  # 102
            print(msg)
            io.write(io.ishort, msg)
        if nml.end_ycen[nk] > 0.0 and hcomp[2, 1] < nml.end_ycen[nk]:
            nml.end_ycen[nk] = -nml.end_ycen[nk]
            msg = (f"STARTING Y {_e0p(hcomp[2, 1], 12, 4)} BELOW STOP VALUE "
                   f"{_e0p(nml.end_ycen[nk], 12, 4)} STOP DISABLED.")  # 103
            print(msg)
            io.write(io.ishort, msg)

    # The neutrino table, switched off (MHP 2/04); unused (Fortran lines 469–558).
    lnutab = False
    if lnutab:
        be7m = np.zeros(JSON + 1)
        fluxi0 = np.zeros((11, JSON + 1))
        hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12, hr13 = (np.zeros(JSON + 1) for _ in range(13))
        hf1, hf2 = np.zeros(JSON + 1), np.zeros(JSON + 1)
        iu = 0   # IU is never set in the Fortran, but passed to ENGEB (unused block).
        hs, hs1, hs2, hd, ht, hr, m = s.hs, s.hs1, s.hs2, s.hd, s.ht, s.hr, s.m
        # Weights and masses: HS1, the shell centres (g, unlogged);
        # HS2, the shells' masses (g).
        ds3 = math.exp(c.cln * hs[1])
        ds2 = -ds3
        for i in range(2, m + 1):
            ds1 = ds2
            ds2 = ds3
            ds3 = math.exp(c.cln * hs[i])
            hs1[i - 1] = ds2
            hs2[i - 1] = 0.5 * (ds3 - ds1)
        hs1[m] = ds3
        hs2[m] = math.exp(c.cln * s.hstot) - 0.5 * (ds2 + ds3)
        pdt = -1.0  # noqa: F841  (unused in the Fortran too)
        pdp = 1.0  # noqa: F841  (unused in the Fortran too)
        for j in range(1, 11):
            fluxes_mod.fluxtot[j] = 0.0
            for k in range(1, m + 1):
                fluxi0[j, k] = 0.0
        for i in range(1, m + 1):
            dl = hd[i]
            tl = ht[i]
            if tl < 6.0:
                break                                 # go to 666
            x = hcomp[1, i]
            y = hcomp[2, i]
            z = hcomp[3, i]  # noqa: F841  (unused in the Fortran too)
            xhe3 = hcomp[4, i]
            xc12 = hcomp[5, i]
            xc13 = hcomp[6, i]
            xn14 = hcomp[7, i]
            xn15 = hcomp[8, i]  # noqa: F841  (unused in the Fortran too)
            xo16 = hcomp[9, i]
            xo17 = hcomp[10, i]  # noqa: F841  (unused in the Fortran too)
            xo18 = hcomp[11, i]
            xh2 = 0.0  # Fortran: undefined here
            (epp1, epp2, epp3, ecn, e3al, pep, pet, sum1,
             be7massfraction, ealpca, enu) = engeb(
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dl, tl, x, y,
                xhe3, xc12, xc13, xn14, xo16, xo18, xh2, iu, hr1, hr2,
                hr3, hr4, hr5, hr6, hr7, hr8, hr9, hr10, hr11, hr12,
                hr13, hf1, hf2, 0.0, 0.0, 0.0)
            be7m[i] = be7massfraction
            # From erg/g/s to erg/s for each shell.
            for j in range(1, 11):
                fluxi0[j, i] = fluxes_mod.flux[j] * hs2[i]
                fluxes_mod.fluxtot[j] = (fluxes_mod.fluxtot[j]
                                         + fluxi0[j, i])
            print(f"{i:5d}" + f"{hs2[i]:10.3E}"
                  + "".join(f"{fluxi0[j, i]:10.3E}"
                            for j in range(1, 11)))  # format 911
        # label 666
        io.write(76, "".join(f"{fluxes_mod.fluxtot[i]:10.3E}"
                             for i in range(1, 11)))  # format 222
        for j in range(1, 11):
            for i in range(1, m + 1):
                fluxi0[j, i] = fluxi0[j, i] / fluxes_mod.fluxtot[j]
        for i in range(1, m + 1):
            t6 = math.exp(c.cln * (ht[i] - 6.0))
            if t6 < 5.0:
                break                                 # go to 141
            rhoe = hd[i] + math.log10((1.0 + hcomp[1, i]) / 2.0)
            fm = hs2[i] / 1.9891e33
            fr = math.exp(c.cln * hr[i]) / c.crsun
            io.write(76, f"{fr:9.5f}{t6:7.3f}{rhoe:6.3f}"
                     + "".join(f"{q:10.3E}" for q in (
                         fm, be7m[i], fluxi0[1, i], fluxi0[5, i],
                         fluxi0[6, i], fluxi0[7, i], fluxi0[8, i],
                         fluxi0[4, i], fluxi0[2, i],
                         fluxi0[3, i])))  # format 145
        # label 141

    # Mass in solar units, kept for the output (formerly COMMON/PULSE/) (Fortran lines 560–563).
    s.xmsol = s.smass
    # Store the starting convection-zone properties (MHP 08/02).
    deuter_mod.jcz = s.jenv
    ovrtrn_mod.taucz = 0.0

    # Headers of the output files (Fortran line 565).
    wrthead(s.smass, s.cmixl, nk)

    # For deciding when to dump pulsation output (Fortran lines 568–571).
    s.pol1 = s.bl
    s.pot1 = s.teffl
    s.poa1 = s.dage
    s.polen = 0.0

    # Time-step cutting needs a model in unit ILAST, or it will crash:
    # copy the initial model there (Fortran lines 573–582).
    if nml.lkuthe:
        # Question (see the page): still needed? Only if LPUNCH, and before FINDSH.
        if s.lpunch:
            iwrite = io.ilast
            wrtlst(iwrite, s.hcomp, s.hd, s.hl, s.hp, s.hr, s.hs, s.ht, s.lc, s.trit, s.tril,
                   s.ps, s.ts, s.rs, s.cfenv, s.ftri, s.tlumx, s.jcore, s.jenv, s.model, s.m,
                   s.smass, s.teffl, s.bl, s.hstot, s.dage, s.ddage, s.omega, s.cmixl,
                   s.compmix)

    # The H-burning shell and the convection-zone edges (Fortran lines 586–587).
    s.jcore, s.jenv, s.jxbeg, s.jxend, s.jxmid, s.lshell = findsh(
        s.hcomp, s.hl, s.lc, s.m, s.jcore, s.jenv, s.jxbeg, s.jxend, s.jxmid, s.lshell)

    # The first time step (Fortran lines 592–596).
    s.delts, s.deltsh, s.ddage, s.dwmax = htimer(
        s.delts, s.deltsh, s.m, s.hd, s.hl, s.hs1, s.hs2, s.ht, s.hcomp, s.jcore, s.jxmid,
        s.tlumx, s.dage, s.ddage, nk, s.hp, s.hr, s.omega, s.dwmax, s.jxbeg, s.teffl)
    s.delts0 = s.delts

    # Zero the rates of change for the first guess (Fortran lines 598–603).
    for i in range(1, s.m + 1):
        ent.htt0[i] = 0.0
        ent.hpp0[i] = 0.0
        ent.hll0[i] = 0.0
        ent.hrr0[i] = 0.0

    # Light-element rates of the surface zone: LIBURN recomputes the
    # start rates until it has stored end rates (LBLIOLD) (Fortran lines 609–611).
    if nml.lexcom:
        prevcz_mod.lbliold = False


def main_end_kind(s: MainLocals) -> None:
    """The end of a kind card (label 110, Fortran lines 1194–1199): the last model stored (PUTSTORE), when asked.

    Parameters
    ----------
    s : MainLocals
        main()'s working variables (LPUNCH reset).

    """
    nml = nmlpar_mod
    # Label 110: store the last model in ISTOR if asked (Fortran lines 1194–1199).
    if nml.lstore and nml.lstpch and s.lpunch:
        putstore(s.hcomp, s.hd, s.hl, s.hp, s.hr, s.hs, s.ht, s.lc, s.trit, s.tril, s.ps, s.ts,
                 s.rs, s.cfenv, s.ftri, s.tlumx, s.jcore, s.jenv, s.model, s.m, s.smass,
                 s.teffl, s.bl, s.hstot, s.dage, s.ddage, s.omega, s.hs1, s.eta2, s.r0, s.fp,
                 s.ft, s.hjm, s.hi, s.cmixl, s.xmsol, s.compmix)
        s.lpunch = False


def main_check_calibration(s: MainLocals, nk: int, cal: dict) -> bool:
    """The calibrations at the end of a kind card (Fortran lines 1205–1247): the solar calibration's check every
    third kind card (CHKCAL), and the star calibration's match.

    Parameters
    ----------
    s : MainLocals
        main()'s working variables.
    nk : int
        The kind card.
    cal : dict
        The solar calibration's values (main_setup_calibration), updated in place.

    Returns
    -------
    bool
        True to leave the kind-card loop (GOTO 250): the calibration converged or gave up, or the star matched.

    """
    c = constants_mod
    nml = nmlpar_mod
    io = iounits_mod
    # The solar calibration, in three kind cards (MHP 1/93, 5/96) (Fortran lines 1205–1244).
    if nml.lcals:
        acdpth_mod.ladon = False   # calcad off, for speed (JVS)
        if nk % 3 == 0:
            rll = cal['rll'] = (0.5 * (s.bl + c.clsunl - c.c4pil - c.csigl
                          - 4.0 * s.teffl) - c.crsunl)
            # The solar Z/X as an observable (MHP 06/13).
            solzx = s.hcomp[3, s.m] / s.hcomp[1, s.m]
            cal['dldx'], cal['drdx'], cal['dlda'], cal['drda'], cal['lsol'] = chkcal(
                s.bl, rll, nk, solzx, cal['dldx'], cal['drdx'], cal['dlda'], cal['drda'], cal['lsol'])
            nml.lptime = cal['lptimesv']
            nml.kttau = cal['kttausv']
            if cal['lsol']:
                return True                                 # go to 250
            else:
                cal['iconv'] = cal['iconv'] + 1
                # Stop after 15 attempts (the Fortran comment still says
                # 10) (MHP 6/97).
                if cal['iconv'] >= 15:
                    return True                             # go to 250
                if nml.lpulse:
                    # The pulsation output is not final yet: rewind.
                    io.rewind(io.iopmod)
                    io.rewind(io.iopenv)
                    io.rewind(io.iopatm)

    # The star of given Teff and L is matched (Fortran line 1247).
    if nml.lcalst and s.lstar and nk % 2 == 0:
        return True                                         # go to 250
    return False


def main_summary(s: MainLocals, nk: int, cal: dict) -> None:
    """Label 250 (Fortran lines 1256–1296): the solar calibration's summary in the neutrino file, then STOP.

    Parameters
    ----------
    s : MainLocals
        main()'s working variables.
    nk : int
        The kind card the loop ended at (max(1, NUMRUN + 1) when it ran through).
    cal : dict
        The solar calibration's values (main_setup).

    """
    nml = nmlpar_mod
    io = iounits_mod
    rl_ = runloop_mod
    # Label 250: the solar calibration's summary (Fortran lines 1256–1294).
    if nml.lcals and nml.lsnu and cal['lsol']:
        hcomp, m = s.hcomp, s.m
        for unit in (io.ilast, io.ifirst, io.idebug, io.itrack, io.ishort,
                     io.imodpt, io.istor):
            io.rewind(unit)
        ztox = hcomp[3, m] / hcomp[1, m]
        # Runs needed, initial X and alpha, final dL/dX, dR/dX, dL/dalpha,
        # dR/dalpha.
        io.write(io.isnu, f" {cal['iconv']:2d}{cal['xguess']:10.6f}{cal['aguess']:10.6f}"
                 f"{cal['dldx']:11.4E}{cal['drdx']:11.4E}{cal['dlda']:11.4E}"
                 f"{cal['drda']:11.4E}")                          # format 1518
        # Neutrino fluxes (see ENGEB).
        io.write(io.isnu, f" {fluxes_mod.clsnu:8.3f}{fluxes_mod.gasnu:8.3f}"
                 + "".join(f"{fluxes_mod.fluxtot[i]:10.3E}"
                           for i in range(1, 11)))         # format 1516
        # Structure: Tc, rho_c, Pc, Xc, Zc.
        tcen = 10.0**(cent_mod.tcenter - 6.0)
        pcen = 10.0**(cent_mod.pcenter - 17.0)
        dcen = 10.0**cent_mod.dcenter
        io.write(io.isnu, f" {tcen:7.3f}{dcen:7.2f}{pcen:6.3f}"
                 f"{hcomp[1, 1]:8.5f}{hcomp[3, 1]:8.5f}")  # format 1517
        # Initial alpha, Y, Z; final L, R.
        yini = 1.0 - rl_.rescal[2, nk - 2] - rl_.rescal[3, nk - 2]
        zini = rl_.rescal[3, nk - 2]
        io.write(io.isnu, f"{nml.cmixla[nk]:7.4f}{yini:8.5f}{zini:8.5f}"
                 f"{s.bl:10.3E}{cal['rll']:10.3E}")               # format 1521
        # The convection zone's base (R, M), surface Y, Z and Z/X.
        io.write(io.isnu, f"{cent_mod.czsurf_r:8.5f}{cent_mod.czsurf_m:9.6f}"
                 f"{hcomp[2, m]:8.5f}{hcomp[3, m]:8.5f}"
                 f"{ztox:9.6f}")                           # format 1522
        # Energy generation fractions: pp I, II, III, CNO, gravitational.
        io.write(io.isnu, "".join(f"{s.tlumx[j]:10.3E}"
                                  for j in (1, 2, 3, 4, 7)))  # format 1523
    # Fortran line 1296; on the NPY path, the recorded output saved first.
    npyio.finish()
    raise SystemExit  # STOP


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def step_save_comp(m: int, nspec: int, hcomp: np.ndarray, hcompp: np.ndarray) -> None:
    """The composition at the step's start (Fortran lines 779–783, loops 33 and 32).

    Parameters
    ----------
    m, nspec : int
        The number of shells; of species saved (NSPEC or NSPEC_EXCOM).
    hcomp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        The composition, hcomp[species, shell].
    hcompp : np.ndarray, shape: `(16, JSON + 1)`, dtype: ``float64``
        Set in place, species 1..nspec of shells 1..m: oldmod_mod's copy.

    """
    for i in range(1, m + 1):
        for j in range(1, nspec + 1):
            hcompp[j, i] = hcomp[j, i]


def step_first_guess(m: int, extrapolate: bool, delts: float, htt: np.ndarray, hpp: np.ndarray, ht: np.ndarray,
                     hp: np.ndarray, hl: np.ndarray, hr: np.ndarray, hhc: np.ndarray, htt0: np.ndarray,
                     hpp0: np.ndarray, hll0: np.ndarray, hrr0: np.ndarray) -> None:
    """The structure's first guess for the step (Fortran lines 880–909): the rates of change zeroed (loop 20,
    without LNEWS or for DELTS <= 0), or the model extrapolated from the previous step's rates (loop 30).

    Parameters
    ----------
    m : int
        The number of shells.
    extrapolate : bool
        LNEWS and DELTS > 0: loop 30; else loop 20.
    delts : float
        The time step (s).
    htt, hpp : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        Set in place: the changes of log T and log P over the step.
    ht, hp, hl, hr : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        log T, log P, L, and log r: changed in place by loop 30.
    hhc : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        Set in place to zero: the gravothermal energy.
    htt0, hpp0, hll0, hrr0 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        entrop_mod's rates of change: read by loop 30, zeroed by loop 20.

    """
    if not extrapolate:
        # Loop 20: zero the entropy and gravitational energy terms (Fortran lines 881–892).
        for i in range(1, m + 1):
            htt[i] = 0.0
            hpp[i] = 0.0
            htt0[i] = 0.0
            hpp0[i] = 0.0
            hll0[i] = 0.0
            hrr0[i] = 0.0
            hhc[i] = 0.0
    else:
        # Loop 30: extrapolate from the previous model's rates (Fortran lines 893–909).
        for i in range(1, m + 1):
            dt = htt0[i] * delts
            dp = hpp0[i] * delts
            dl = hl[i] * hll0[i] * delts
            dr = hrr0[i] * delts
            htt[i] = dt
            hpp[i] = dp
            ht[i] = ht[i] + dt
            hp[i] = hp[i] + dp
            hl[i] = hl[i] + dl
            hr[i] = hr[i] + dr
            hhc[i] = 0.0


def step_store_rates(m: int, delts: float, htt: np.ndarray, hpp: np.ndarray, hl: np.ndarray, hr: np.ndarray,
                     hlo: np.ndarray, hro: np.ndarray, htt0: np.ndarray, hpp0: np.ndarray, hll0: np.ndarray,
                     hrr0: np.ndarray) -> None:
    """The structure's rates of change over the step, for the next step's first guess (Fortran lines 943–950, loop
    27; called for DELTS > 0).

    Parameters
    ----------
    m : int
        The number of shells.
    delts : float
        The time step (s), positive.
    htt, hpp, hl, hr : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        The changes of log T and log P over the step; L and log r.
    hlo, hro : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        oldmod_mod's L and log r at the step's start.
    htt0, hpp0, hll0, hrr0 : np.ndarray, shape: `(JSON + 1,)`, dtype: ``float64``
        Set in place: entrop_mod's rates of change.

    """
    for ii in range(1, m + 1):
        htt0[ii] = htt[ii] / delts
        hpp0[ii] = hpp[ii] / delts
        hll0[ii] = (2.0 * (hl[ii] - hlo[ii])
                    / (hl[ii] + hlo[ii]) / delts)
        hrr0[ii] = (hr[ii] - hro[ii]) / delts


_step_save_comp_nb = accel.njit(step_save_comp)
_step_first_guess_nb = accel.njit(step_first_guess)
_step_store_rates_nb = accel.njit(step_store_rates)


if __name__ == "__main__":  # the program is pyrec's command, which imports this module once
    raise SystemExit("pyrec: run a case with python -m pyrec NML1 NML2")

