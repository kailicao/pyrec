"""Python version of stepsave.f (YREC 7be4133 with its pull requests' fixes; the file is new in kc-step-retry):
keeps the model at the start of a time step and puts it back when the step fails to converge, so that main can retry
the step with a smaller time step (main.f, label 15).

Functions
---------
stepsave : Saves the model at the step's start, or restores it for a retry (the whole file).

Called from main only, as in the Fortran: with lrestore false just before label 15, at the start of each step, to save;
with lrestore true at label 15, when the step is to be retried, to restore. The saved copies, the Fortran's SAVE'd
locals, are kept in `_saved`. main's own variables are the arguments: its arrays are copied in place, and its scalars,
which a Python function cannot change in its caller, are returned. The module variables (the previous model in
oldmod_mod and entrop_mod, JCZ, TAUCZ, SAGE, LMDOT, and LDIFY) are reached through their modules. The end-of-card flags
LSOUND and LPULSE are saved earlier in the step, so main keeps and restores them itself.

"""

import numpy as np

from pyrec._translated.network import deuter_mod
from pyrec._translated.mass_loss import disk_mod
from pyrec._translated.timestep import entrop_mod
from pyrec._translated.io import nmlpar_mod
from pyrec._translated.solver import oldmod_mod
from pyrec._translated.mass_loss import ovrtrn_mod

# The module arrays saved with main's: the previous model (ENTROP_MOD, OLDMOD_MOD).
_MODULE_ARRAYS = ((entrop_mod, ("htt0", "hpp0", "hll0", "hrr0")),
                  (oldmod_mod, ("hpo", "hto", "hro", "hlo", "hdo", "hcompp", "hss", "lco", "lczo")))
# The module scalars saved with them, in the Fortran's order.
_MODULE_SCALARS = ((oldmod_mod, "tefflo"), (oldmod_mod, "hlsuro"), (deuter_mod, "jcz"), (ovrtrn_mod, "taucz"),
                   (disk_mod, "sage"), (nmlpar_mod, "lmdot"), (nmlpar_mod, "ldify"))

# The saved copies (the Fortran's SAVE'd locals): "arrays", main's arrays in the order of the arguments; "modules",
# {(module, name): copy}; "scalars", main's scalars in the order of the arguments; "module_scalars", as
# _MODULE_SCALARS. Empty until the first save.
_saved: dict = {}


def stepsave(lrestore: bool, hcomp: np.ndarray, hd: np.ndarray, hg: np.ndarray, hi: np.ndarray, hjm: np.ndarray,
             hkerot: np.ndarray, hkeroto: np.ndarray, hl: np.ndarray, hp: np.ndarray, hpp: np.ndarray, hr: np.ndarray,
             hs: np.ndarray, hs1: np.ndarray, hs2: np.ndarray, ht: np.ndarray, htt: np.ndarray, hhc: np.ndarray,
             omega: np.ndarray, qiw: np.ndarray, r0: np.ndarray, eta2: np.ndarray, fp: np.ndarray, ft: np.ndarray,
             cfenv: np.ndarray, tlumx: np.ndarray, tril: np.ndarray, trit: np.ndarray, ps: np.ndarray, ts: np.ndarray,
             rs: np.ndarray, estore: np.ndarray, v: np.ndarray, bl: float, dage: float, ddage: float, delts: float,
             delts0: float, deltsh: float, ftri: float, hstot: float, sjtot: float, skerot: float, smass: float,
             teffl: float, vel: float, senvold: float, mxzone: np.ndarray, mxzon0: np.ndarray, mrzone: np.ndarray,
             istore: int, jcore: int, jenv: int, m: int, model: int, nzone: int, nrzone: int, jxbeg: int, jxend: int,
             jxmid: int, lc: np.ndarray, lnew: bool, lshell: bool, lreset: bool) -> tuple[
                 float, float, float, float, float, float, float, float, float, float, float, float, float, float,
                 int, int, int, int, int, int, int, int, int, int, bool, bool, bool]:
    """Save the model at the start of a time step (lrestore false), or put it back for a retry (lrestore true).

    Translates: stepsave.f#STEPSAVE (7be4133 with its pull requests' fixes; new in kc-step-retry)

    Arguments: lrestore; main's arrays hcomp to v, mxzone, mxzon0, mrzone, and lc (index 0 unused; copied when
    saving, overwritten in place when restoring); main's scalars bl to senvold, istore to jxmid, and lnew, lshell,
    lreset, in the Fortran's order.

    Returns the scalars (bl, dage, ddage, delts, delts0, deltsh, ftri, hstot, sjtot, skerot, smass, teffl, vel,
    senvold, istore, jcore, jenv, m, model, nzone, nrzone, jxbeg, jxend, jxmid, lnew, lshell, lreset): as given when
    saving, as saved when restoring.

    """

    arrays = (hcomp, hd, hg, hi, hjm, hkerot, hkeroto, hl, hp, hpp, hr, hs, hs1, hs2, ht, htt, hhc, omega, qiw, r0,
              eta2, fp, ft, cfenv, tlumx, tril, trit, ps, ts, rs, estore, v, mxzone, mxzon0, mrzone, lc)
    scalars = (bl, dage, ddage, delts, delts0, deltsh, ftri, hstot, sjtot, skerot, smass, teffl, vel, senvold, istore,
               jcore, jenv, m, model, nzone, nrzone, jxbeg, jxend, jxmid, lnew, lshell, lreset)

    # Save: main's arrays and scalars, then the module variables (Fortran lines 67–150).
    if not lrestore:
        _saved["arrays"] = [a.copy() for a in arrays]
        _saved["modules"] = {(mod, name): getattr(mod, name).copy() for mod, names in _MODULE_ARRAYS
                             for name in names}
        _saved["scalars"] = scalars
        _saved["module_scalars"] = tuple(getattr(mod, name) for mod, name in _MODULE_SCALARS)
        return scalars

    # Restore (Fortran lines 151–235).
    for a, sv in zip(arrays, _saved["arrays"]):
        a[...] = sv
    for (mod, name), sv in _saved["modules"].items():
        getattr(mod, name)[...] = sv
    for (mod, name), sv in zip(_MODULE_SCALARS, _saved["module_scalars"]):
        setattr(mod, name, sv)
    return _saved["scalars"]
