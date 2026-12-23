"""Python version of bsstep.f (YREC 7be4133): one Bulirsch-Stoer step, and
the driver of the envelope's compiled chain.

Classes
-------
Chain : The envelope chain's driver: its context, one derivative call, and one step of envint's integration.

Functions
---------
bsstep : The routine, plain (the derivative routine passed as a function).

The kernels: `_bsstep_k` (the routine, resumable after a stopped derivative call) and `_step_k` (bsstep and the
derivative at the step's end, as envint calls them).

"""

from collections.abc import Callable

import numpy as np

from pyrec.support import accel
from pyrec.support import hook as families
from pyrec._translated.eos import eqstat as eqstat_mod
from pyrec._translated.atmosphere import intpar_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.atmosphere import mmid as mmid_mod
from pyrec._translated.io import pulse1_mod
from pyrec._translated.atmosphere import qatm as qatm_mod
from pyrec._translated.atmosphere import qenv as qenv_mod
from pyrec._translated.atmosphere import ratext as ratext_mod
from pyrec._translated.atmosphere.mmid import _deriv_k, _mmid_k, mmid
from pyrec._translated.atmosphere.qenv import STAGE_DONE
from pyrec._translated.atmosphere.ratext import _ratext_nb, ratext

# Fortran line 26.
ONE = 1.0
SHRINK = 0.95
GROW = 1.2

# DATA NSEQ: the number of midpoint substeps of each sequence, index 0
# unused (Fortran line 30).
NSEQ = np.array([0, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96])


@accel.njit(_nrt=False)
def _largest(err: np.ndarray, nv: int) -> float:
    """The largest of the NV scaled errors (1 in the atmosphere, 3 in the envelope). With a NaN among them the result is
    gfortran's for ERRMAX = DMAX1(ERRMAX, ...) at -O3, which compares the second with the first, then with the third,
    and keeps the later operand when either is a NaN (checked against gfortran 13.2 on every pattern of a small, a
    large, and a NaN error; the Fortran language leaves the case open)."""
    if nv == 1:
        return err[1]
    e = err[2] if err[2] > err[1] else err[1]
    return e if e > err[3] else err[3]


def bsstep(y: np.ndarray, dydx: np.ndarray, nv: int, x0: float, htry: float, eps: float, yscal: np.ndarray, hdid: float,
           hnext: float, deriv: Callable, b: float, fpl: float, ftl: float, gl: float, latmo: bool, lderiv: bool,
           locond: bool, lsave: bool, rl: float, teffl: float, x: float, z: float, kount: int, ksaha: int,
           err: np.ndarray) -> tuple[float, float, float, float, int, int]:
    """One Bulirsch-Stoer step (modified midpoint plus rational
    extrapolation) of the 3 envelope variables, with step-size control.

    Translates: bsstep.f#BSSTEP (7be4133)

    Arguments: y, dydx (arrays of 3, index 0 unused) at x0; the trial step
    htry; the tolerance eps; the scales yscal; the derivative routine deriv
    (qatm or qenv); the stellar quantities b ... ksaha passed on to deriv.
    Arrays changed in place: y (advanced), err (the scaled error of each
    variable).

    Returns (x0, hdid, hnext, rl, kount, ksaha): the advanced independent
    variable, the step taken and the suggested next step, then rl and the
    counters as deriv (through mmid) leaves them. The hdid and hnext passed
    in are not used.

    """

    # The local arrays (Fortran lines 27–28).
    yerr = np.zeros(4)
    ysav = np.zeros(4)
    dysav = np.zeros(4)
    yseq = np.zeros(4)

    # Save the starting values (Fortran lines 32–37).
    h = htry
    xsav = x0
    for i in range(1, nv + 1):
        ysav[i] = y[i]
        dysav[i] = dydx[i]

    # Up to IMAX sequences of midpoint steps, extrapolated to zero step;
    # accept the step once the error is below eps (Fortran lines 38–61).
    while True:  # label 20
        for i in range(1, intpar_mod.imax + 1):
            rl, kount, ksaha = mmid(ysav, dysav, nv, xsav, h, NSEQ[i], yseq,
                                    deriv, b, fpl, ftl, gl, latmo, lderiv,
                                    locond, lsave, rl, teffl, x, z, kount,
                                    ksaha)
            xest = (h / NSEQ[i]) * (h / NSEQ[i])   # (H/NSEQ(I))**2, squared as gfortran does
            ratext(i, xest, yseq, y, yerr, nv, intpar_mod.nuse)
            for j in range(1, nv + 1):
                err[j] = abs(yerr[j] / yscal[j])
            errmax = _largest(err, nv) / eps
            if errmax < ONE:
                x0 = x0 + h
                hdid = h
                if i == intpar_mod.nuse:
                    hnext = h * SHRINK
                elif i == intpar_mod.nuse - 1:
                    hnext = h * GROW
                else:
                    hnext = h * float(NSEQ[intpar_mod.nuse - 1]) / float(NSEQ[i])
                return x0, hdid, hnext, rl, kount, ksaha

        # All IMAX sequences failed: shrink the step and retry (Fortran
        # lines 62–72).
        h = 0.25 * h / 2.0**int((intpar_mod.imax - intpar_mod.nuse) // 2)
        # Suspected bug (see the page): this tests x (the hydrogen
        # abundance), not the independent variable x0.
        if x + h == x:
            _underflow(x, h)


def _underflow(x: float, h: float) -> None:
    """The step size underflowed: the message, and STOP 1 (Fortran lines 64–70)."""
    text = (f" ERROR IN BSSTEP: STEP SIZE UNDERFLOW AT X{x:14.6E}"
            f" H{h:12.3E}\n RUN STOPPED")  # format 900
    print(text)
    iounits_mod.write(iounits_mod.ishort, text)
    raise SystemExit(1)    # STOP 1, the run-time error code


# --- The Numba kernels: the envelope's integration step, compiled from bsstep down ----------------------------------
#
# One step of envint's integration (bsstep, then the derivative at the step's end, which envint calls next) runs as
# one kernel, _step_k: bsstep's operations (_bsstep_k) calling mmid's (_mmid_k), ratext's, and the derivative's
# kernel (qatm's or qenv's, by a flag), which call the EOS (eqstat's dispatch over eqstat2's kernel), opacity, and
# gradient kernels. Python runs only at envint's level, once a step (Chain.step). A derivative call the kernels do
# not cover stops the step (qenv.py: the stages): Chain writes the module state back, the plain code does that call
# (qatm._qatm_plain, qenv._qenv_plain, from the stage), and the step resumes after it, its state kept in Chain's
# arrays (bf, bi, sx; mmid's ym and yn; ratext's tableau; the work arrays below), as coefft.py's kernel resumes
# after a point.

STATUS_UNDERFLOW = 9    # _bsstep_k's status when the step size underflowed
WHERE_MMID = 1          # _step_k's stop inside mmid
WHERE_END = 2           # _step_k's stop at the derivative after the step
NCF, NCI = 6, 4         # Chain's cf (RL, qatm's TL, QDT, QDP, QCP, DELA) and ci (KOUNT, KSAHA, calls since the last
#                         put, calls begun)
NBF, NBI = 5, 2         # Chain's bf (H, XSAV, the new X0, HDID, HNEXT) and bi (I, mmid's calls done)

# bsstep's work arrays for its kernel (index 0 unused), kept between a stop and the resumption.
_ysav = np.zeros(4)
_dysav = np.zeros(4)
_yseq = np.zeros(4)
_yerr = np.zeros(4)


@accel.njit(_nrt=False)
def _bsstep_k(resume: int, y: np.ndarray, dydx: np.ndarray, nv: int, x0: float, htry: float, eps: float,
              yscal: np.ndarray, err: np.ndarray, which: int, b: float, fpl: float, ftl: float, gl: float,
              latmo: bool, lderiv: bool, lsave: bool, teffl: float, x: float, z: float, cf: np.ndarray,
              ci: np.ndarray, ctx: tuple, bf: np.ndarray, bi: np.ndarray, ysav: np.ndarray, dysav: np.ndarray,
              yseq: np.ndarray, yerr: np.ndarray, ym: np.ndarray, yn: np.ndarray, sx: np.ndarray, rx: np.ndarray,
              rd: np.ndarray, rfx: np.ndarray, imax: int, nuse: int) -> int:
    """bsstep's operations, or their continuation after a stopped derivative call.

    Parameters
    ----------
    resume : int
        0 to start; 1 to resume after the plain code did the derivative call mmid stopped at (bf[0:2] hold H and
        XSAV, bi[0:2] the sequence I and the calls mmid has done).
    y, dydx, nv, x0, htry, eps, yscal
        As bsstep's (arrays: shape `(4,)`, ``float``, index 0 unused; y advanced in place).
    err : np.ndarray, shape: `(4,)`, dtype: ``float``
        Set: the scaled error of each variable.
    which, b ... ctx
        The derivative's flag and arguments (mmid._deriv_k).
    bf : np.ndarray, shape: `(NBF,)`, dtype: ``float``
        H, XSAV (at a stop); the new X0, HDID, HNEXT (when done); H (at an underflow).
    bi : np.ndarray, shape: `(NBI,)`, dtype: ``int64``
        I and mmid's calls done, at a stop.
    ysav, dysav, yseq, yerr : np.ndarray, shape: `(4,)`, dtype: ``float``
        bsstep's work arrays (_ysav ...), kept between a stop and the resumption.
    ym, yn, sx
        mmid's (mmid._mmid_k).
    rx, rd, rfx
        ratext's SAVE'd tableau (ratext._ratext_nb).
    imax, nuse : int
        intpar_mod's IMAX and NUSE.

    Returns
    -------
    int
        STAGE_DONE when the step is done, STATUS_UNDERFLOW when the step size underflowed, else the stage of the
        derivative call mmid stopped at.

    """
    # Save the starting values, or take up the stopped sequence (Fortran lines 32–37).
    if resume == 0:
        h = htry
        xsav = x0
        for i in range(1, nv + 1):
            ysav[i] = y[i]
            dysav[i] = dydx[i]
        i = 1
        after = 0
    else:
        h = bf[0]
        xsav = bf[1]
        i = bi[0]
        after = bi[1]
    # Up to IMAX sequences of midpoint steps, extrapolated to zero step (Fortran lines 38–61).
    while True:
        while i <= imax:
            stage = _mmid_k(after, ysav, dysav, nv, xsav, h, NSEQ[i], yseq, ym, yn, sx, which, b, fpl, ftl, gl,
                            latmo, lderiv, lsave, teffl, x, z, cf, ci, ctx)
            if stage != STAGE_DONE:
                bf[0] = h
                bf[1] = xsav
                bi[0] = i
                bi[1] = int(sx[1])
                return stage
            after = 0
            xest = (h / NSEQ[i]) * (h / NSEQ[i])
            _ratext_nb(i, xest, yseq, y, yerr, nv, nuse, rx, rd, rfx)
            for j in range(1, nv + 1):
                err[j] = abs(yerr[j] / yscal[j])
            errmax = _largest(err, nv) / eps
            if errmax < ONE:
                bf[2] = x0 + h
                bf[3] = h
                if i == nuse:
                    bf[4] = h * SHRINK
                elif i == nuse - 1:
                    bf[4] = h * GROW
                else:
                    bf[4] = h * float(NSEQ[nuse - 1]) / float(NSEQ[i])
                return STAGE_DONE
            i += 1
        # All IMAX sequences failed: shrink the step and retry (Fortran lines 62–72).
        h = 0.25 * h / 2.0**((imax - nuse) // 2)
        if x + h == x:
            bf[0] = h
            return STATUS_UNDERFLOW
        i = 1


@accel.njit(_nrt=False)
def _step_k(resume: int, y: np.ndarray, dydx: np.ndarray, nv: int, x0: float, htry: float, eps: float,
            yscal: np.ndarray, err: np.ndarray, which: int, b: float, fpl: float, ftl: float, gl: float, latmo: bool,
            lderiv: bool, lsave: bool, teffl: float, x: float, z: float, cf: np.ndarray, ci: np.ndarray, ctx: tuple,
            bf: np.ndarray, bi: np.ndarray, ysav: np.ndarray, dysav: np.ndarray, yseq: np.ndarray, yerr: np.ndarray,
            ym: np.ndarray, yn: np.ndarray, sx: np.ndarray, rx: np.ndarray, rd: np.ndarray, rfx: np.ndarray,
            imax: int, nuse: int) -> tuple[int, int]:
    """One step of envint's integration: bsstep (resume 0 or 1, as _bsstep_k), then the derivative at the new X0,
    into dydx (envint's next call).

    Returns
    -------
    stage, where : int, int
        (STAGE_DONE, 0) when done; (STATUS_UNDERFLOW, 0) at an underflow; (stage, WHERE_MMID) when mmid's
        derivative call stopped, (stage, WHERE_END) when the one at the step's end did.

    """
    stage = _bsstep_k(resume, y, dydx, nv, x0, htry, eps, yscal, err, which, b, fpl, ftl, gl, latmo, lderiv, lsave,
                      teffl, x, z, cf, ci, ctx, bf, bi, ysav, dysav, yseq, yerr, ym, yn, sx, rx, rd, rfx, imax, nuse)
    if stage == STATUS_UNDERFLOW:
        return STATUS_UNDERFLOW, 0
    if stage != STAGE_DONE:
        return stage, WHERE_MMID
    stage = _deriv_k(which, bf[2], y, dydx, b, fpl, ftl, gl, latmo, lderiv, lsave, teffl, x, z, cf, ci, ctx)
    if stage != STAGE_DONE:
        return stage, WHERE_END
    return STAGE_DONE, 0


class Chain:
    """The envelope chain's driver, for qatm's (which = 0) or qenv's (1) integration.

    Between open() and close(), the module state of the EOS and the opacity is in the chain's arrays: nothing else
    may call them. A derivative call the kernels stop at is done by the plain code between close() and open().
    Run-time settings (the namelist's, the modules') are read by open() and passed to the kernels as arguments.

    Attributes
    ----------
    which : int
        0 for qatm, 1 for qenv.
    cf : np.ndarray, shape: `(NCF,)`, dtype: ``float``
        RL; qatm's SAVE'd TL, QDT, QDP, QCP, DELA (qatm.eqsv).
    ci : np.ndarray, shape: `(NCI,)`, dtype: ``int64``
        KOUNT (KATM or KENV), KSAHA, the calls done since the last put, the calls begun (qenv.test_stop).
    bf, bi : np.ndarray, shapes: `(NBF,)`, `(NBI,)`, dtypes: ``float``, ``int64``
        bsstep's kernel's state (_bsstep_k).
    sx : np.ndarray, shape: `(2,)`, dtype: ``float``
        mmid's kernel's state (_mmid_k).
    r, out, fxion : np.ndarray, shapes: `(qenv.NR,)`, `(qenv.NOUT,)`, `(4,)`, dtype: ``float``
        The EOS's values, the slots of module scalars, the ionization fractions.
    eist : np.ndarray, shape: `(eqstat.EIST,)`, dtype: ``int64``
        The chain's EOS state.
    gop, ctx : tuple
        getopac's kernel's arguments (qenv.gop_in), and the context the kernels take.

    Methods
    -------
    open : Read the modules into the context.
    close : Write the chain's EOS and opacity state back to the modules.
    deriv : One derivative call (for qatm and qenv).
    step : One step of envint's integration (bsstep and the derivative after it).

    """

    def __init__(self, which: int):
        self.which = which
        self.cf = np.zeros(NCF)
        self.ci = np.zeros(NCI, dtype=np.int64)
        self.bf = np.zeros(NBF)
        self.bi = np.zeros(NBI, dtype=np.int64)
        self.sx = np.zeros(2)                          # mmid's X0; the call stopped at
        self.r = np.zeros(qenv_mod.NR)
        self.out = np.zeros(qenv_mod.NOUT)
        self.fxion = np.zeros(4)
        self.eist = np.zeros(eqstat_mod.EIST, dtype=np.int64)
        self.open()

    def open(self) -> None:
        """Read the modules into the context (the EOS state, getopac's state, the constants and settings, the
        slots)."""
        eqstat_mod.eos_in(self.eist)
        self.gop = qenv_mod.gop_in()
        cons = families.atmosphere().kernel_args()    # the integrands' settings (qatm.cons_in)
        tpg = families.convection_args(0.0)           # the installed convection family's data
        # The EOS context is (eqstat.eos_args(), the EOS family's data, eqsaha's guess) (hook.py).
        self.ctx = (families.eos_chain_args(), self.eist, qenv_mod.opac_args(), self.gop, tpg, cons, self.fxion,
                    self.r, self.out, qenv_mod.test_stop)
        self._teffl = None                            # the convection data's TEFFL not yet set (ctx_for)
        self.cf[1] = qatm_mod.tl
        self.cf[2:6] = qatm_mod.eqsv
        self.ci[2] = 0
        (qatm_mod if self.which == 0 else qenv_mod).get(self.out)

    def ctx_for(self, teffl: float) -> tuple:
        """The context with the convection family's data for log Teff `teffl` (families.convection_args: the spots'
        correction reads it), rebuilt only when teffl changes."""
        if teffl != self._teffl:
            self._teffl = teffl
            c = self.ctx
            self.ctx = c[:4] + (families.convection_args(teffl),) + c[5:]
        return self.ctx

    def close(self) -> None:
        """Write the chain's EOS and opacity state back to the modules."""
        eqstat_mod.eos_out(self.eist)
        qenv_mod.gop_out(self.gop)

    def _put(self, lsave: bool) -> None:
        """Write the slots of the kernels' last derivative call to the modules, if a call was done since the
        last put."""
        if self.ci[2] > 0:
            if self.which == 0:
                qatm_mod.put(self.out, lsave, float(self.cf[1]), self.cf[2:6])
            else:
                qenv_mod.put(self.out, lsave)
            self.ci[2] = 0

    def _finish(self, stage: int, x0: float, y: np.ndarray, dydx: np.ndarray, b: float, fpl: float, ftl: float,
                gl: float, latmo: bool, lderiv: bool, lsave: bool, teffl: float, x: float, z: float) -> None:
        """The derivative call the kernel stopped at, by the plain code from its stage."""
        self._put(lsave or pulse1_mod.lpumod)
        self.close()
        args = (x0, y, dydx, b, fpl, ftl, gl, latmo, lderiv, False, lsave, float(self.cf[0]), teffl, x, z,
                int(self.ci[0]), int(self.ci[1]), stage, self.r.copy(), self.fxion.copy())
        if self.which == 0:
            self.ci[0], self.ci[1] = qatm_mod._qatm_plain(*args)
        else:
            self.cf[0], self.ci[0], self.ci[1] = qenv_mod._qenv_plain(*args)
        self.open()

    def deriv(self, x0: float, y: np.ndarray, dydx: np.ndarray, b: float, fpl: float, ftl: float, gl: float,
              latmo: bool, lderiv: bool, lsave: bool, rl: float, teffl: float, x: float, z: float, kount: int,
              ksaha: int) -> tuple[float, int, int]:
        """DERIV(X0, Y, DYDX, ...) through the kernel: (rl, kount, ksaha)."""
        lsv = bool(lsave or pulse1_mod.lpumod)
        cf, ci = self.cf, self.ci
        cf[0] = rl
        ci[0] = kount
        ci[1] = ksaha
        # The installed families' chain (hook.py).
        stage = families.chains()._deriv_k(self.which, x0, y, dydx, b, fpl, ftl, gl, latmo, lderiv, lsv, teffl, x, z,
                                           cf, ci, self.ctx_for(teffl))
        if stage != STAGE_DONE:
            self._finish(stage, x0, y, dydx, b, fpl, ftl, gl, latmo, lderiv, lsave, teffl, x, z)
        self._put(lsv)
        return float(cf[0]), int(ci[0]), int(ci[1])

    def step(self, y: np.ndarray, dydx: np.ndarray, nv: int, x0: float, htry: float, eps: float, yscal: np.ndarray,
             err: np.ndarray, b: float, fpl: float, ftl: float, gl: float, latmo: bool, lderiv: bool, lsave: bool,
             rl: float, teffl: float, x: float, z: float, kount: int, ksaha: int) -> tuple:
        """BSSTEP's call and the derivative at the step's end, as envint makes them: (x0, hdid, hnext, rl, kount,
        ksaha), y advanced and dydx its derivative."""
        lsv = bool(lsave or pulse1_mod.lpumod)
        cf, ci, bf = self.cf, self.ci, self.bf
        cf[0] = rl
        ci[0] = kount
        ci[1] = ksaha
        resume = 0
        step_k = families.chains()._step_k     # the installed families' chain (hook.py)
        while True:
            stage, where = step_k(resume, y, dydx, nv, x0, htry, eps, yscal, err, self.which, b, fpl, ftl, gl, latmo,
                                   lderiv, lsv, teffl, x, z, cf, ci, self.ctx_for(teffl), bf, self.bi, _ysav,
                                   _dysav, _yseq, _yerr, mmid_mod.ym, mmid_mod.yn, self.sx, ratext_mod.x, ratext_mod.d,
                                   ratext_mod.fx, intpar_mod.imax, intpar_mod.nuse)
            if stage == STAGE_DONE:
                break
            if stage == STATUS_UNDERFLOW:
                self._put(lsv)
                self.close()
                _underflow(x, float(bf[0]))
            if where == WHERE_MMID:
                self._finish(stage, float(self.sx[0]), mmid_mod.yn, _yseq, b, fpl, ftl, gl, latmo, lderiv, lsave,
                             teffl, x, z)
                resume = 1
            else:
                self._finish(stage, float(bf[2]), y, dydx, b, fpl, ftl, gl, latmo, lderiv, lsave, teffl, x, z)
                break
        self._put(lsv)
        return float(bf[2]), float(bf[3]), float(bf[4]), float(cf[0]), int(ci[0]), int(ci[1])
