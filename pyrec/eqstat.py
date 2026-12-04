"""Python version of eqstat.f (YREC 7be4133): the front end to the equation of state, with numerical second
derivatives.

Functions
---------
eqstat : The routine (eqstat2 through its kernel when Numba runs).
eos_args : The EOS's scalars and structures a chain of kernels passes to eqstat2's kernel.
eos_in, eos_out : A chain's EOS state (EIST) from and to the modules.
eos_tail : The plain lines after a chain's EOS call that has a message or a status.

The kernels: `_eqstat_k` (the dispatch without numerical derivatives, for chains: qatm.py, qenv.py) and
`_eqstat_forced` (for the tests' forced stops).

Its kernels are compiled without Numba's reference counting (`_nrt=False`), as the block's others (esac06.py): They
read eqstat2's and esac06's arrays from the named tuples eos_args() holds, and allocate nothing.

Module variables
----------------
ksahax, kssahax : The SAVE'd counters of the derivative calls (ksahax never set, the Fortran's misspelling).

"""

import math

import numpy as np

from pyrec import accel
from pyrec import comp_mod
from pyrec import constants_mod
from pyrec import debhu_mod
from pyrec import eos06misc_mod
from pyrec import eqrelv as eqrelv_mod
from pyrec import eqsaha as eqsaha_mod
from pyrec import eqstat2 as eqstat2_mod
from pyrec import esac06 as esac06_mod
from pyrec import iounits_mod
from pyrec import nmlpar_mod
from pyrec import scveos_mod
from pyrec.eqscve import eqscve
from pyrec.eqstat2 import eqstat2
from pyrec.eqstat2 import _eos_point as eos_point  # the chain's EOS

# SAVE: the counters of the derivative calls. ksahax is never set from
# ksaha, because of the misspelled kssahax (see the page's suspected bug).
ksahax = 0
kssahax = 0


def eqstat(tl: float, t: float, pl: float, p: float, dl: float, d: float, x: float, z: float, beta: float, betai: float,
           beta14: float, fxion: np.ndarray, rmu: float, amu: float, emu: float, eta: float, qdt: float, qdp: float,
           qcp: float, dela: float, qdtt: float, qdtp: float, qat: float, qap: float, qcpt: float, qcpp: float,
           lderiv: bool, latmo: bool, ksaha: int) -> tuple[float, float, float, float, float, float, float, float,
           float, float, float, float, float, float, float, float, float, float, float, float, float, int]:
    """Call EQSTAT2, the equation of state, at the point; with lderiv and nmlpar_mod.lnumderiv, first compute the
    second derivatives by central differences from four calls at log T +- 3e-4 and log P +- 1.5e-3.

    Translates: eqstat.f#EQSTAT (7be4133)

    Parameters
    ----------
    tl, pl : float
        log10 T and log10 P.
    dl, d : float
        Starting guesses of log10 rho and rho.
    x, z : float
        The mass fractions of hydrogen and of the metals.
    t, p, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp : float
        Set (passed in with any value).
    fxion : np.ndarray, shape: `(4,)`, dtype: ``float64``
        Changed in place: the H+, He+, He++ fractions (index 0 unused).
    lderiv : bool
        Second derivatives wanted.
    latmo : bool
        In the atmosphere (passed to EQSAHA).
    ksaha : int
        EQSAHA's iteration counter, updated.

    Returns
    -------
    tuple
        (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap, qcpt,
        qcpp, ksaha). The Fortran also assigns TL and PL, but only back to their own values, so they are not
        returned. Without lderiv, qdtt ... qcpp come back as passed in.

    """

    global ksahax, kssahax
    cln = constants_mod.cln

    # Keep the point's TL and PL (Fortran lines 82–85).
    plo = pl
    tlo = tl
    latmox = latmo
    # Suspected bug (see the page): the misspelled kssahax leaves ksahax
    # unset.
    kssahax = ksaha

    if lderiv and nmlpar_mod.lnumderiv:
        # Central differences, error of order h**2: the steps (Fortran
        # lines 87–106).
        dpl = 0.150      # the approximate table intervals
        dtl = 0.030
        dpl = dpl * 0.01  # empirically, scaling the intervals down by 100
        dtl = dtl * 0.01  # seemed to work best
        dpl2 = 2.0 * dpl
        dtl2 = 2.0 * dtl

        dl1 = dl  # start the table lookups from the called values
        d1 = d

        # Derivatives with respect to T (Fortran lines 108–125).
        ttl = tl + dtl
        t = 10.0 ** ttl
        lderiv2 = False
        (t, p, dl1, d1, beta, betai, beta14, rmu, amu, emu, eta, qdt1,
         qdp1, qcp1, dela1, _, _, _, _, _, _, ksahax) = eqstat2(
            ttl, t, pl, p, dl1, d1, x, z, beta, betai, beta14, fxion, rmu,
            amu, emu, eta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, lderiv2, latmox, ksahax)

        ttl = tl - dtl
        t = 10.0 ** ttl
        lderiv2 = False
        (t, p, dl1, d1, beta, betai, beta14, rmu, amu, emu, eta, qdt2,
         qdp2, qcp2, dela2, _, _, _, _, _, _, ksahax) = eqstat2(
            ttl, t, pl, p, dl1, d1, x, z, beta, betai, beta14, fxion, rmu,
            amu, emu, eta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, lderiv2, latmox, ksahax)
        qdtt1 = (qdt1 - qdt2) / dtl2 / cln
        qcpt1 = (math.log10(qcp1) - math.log10(qcp2)) / dtl2
        qat1 = (math.log10(dela1) - math.log10(dela2)) / dtl2
        tl = tlo
        t = 10.0 ** tlo  # restore the original T

        # Derivatives with respect to P (Fortran lines 127–143).
        ppl = pl + dpl
        p = 10.0 ** ppl
        lderiv2 = False
        (t, p, dl1, d1, beta, betai, beta14, rmu, amu, emu, eta, qdt1,
         qdp1, qcp1, dela1, _, _, _, _, _, _, ksahax) = eqstat2(
            tl, t, ppl, p, dl1, d1, x, z, beta, betai, beta14, fxion, rmu,
            amu, emu, eta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, lderiv2, latmox, ksahax)
        ppl = pl - dpl
        p = 10.0 ** ppl
        lderiv2 = False
        (t, p, dl1, d1, beta, betai, beta14, rmu, amu, emu, eta, qdt2,
         qdp2, qcp2, dela2, _, _, _, _, _, _, ksahax) = eqstat2(
            tl, t, ppl, p, dl1, d1, x, z, beta, betai, beta14, fxion, rmu,
            amu, emu, eta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, lderiv2, latmox, ksahax)
        pl = plo
        p = 10.0 ** plo  # restore the original P
        qdtp1 = (qdt1 - qdt2) / dpl2 / cln
        qcpp1 = (math.log10(qcp1) - math.log10(qcp2)) / dpl2
        qap1 = (math.log10(dela1) - math.log10(dela2)) / dpl2

        # Fortran lines 145–150.
        qdtt = qdtt1
        qdtp = qdtp1
        qat = qat1
        qap = qap1
        qcpp = qcpp1
        qcpt = qcpt1

    # Restore the original TL and PL (Fortran lines 153–154).
    tl = tlo
    pl = plo

    # The call at the point (Fortran lines 156–172).
    if lderiv and not nmlpar_mod.lnumderiv:
        # Derivatives wanted, none numerical: EQSTAT2's analytic ones.
        lderiv2 = True
        (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp,
         qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha) = eqstat2(
            tl, t, pl, p, dl, d, x, z, beta, betai, beta14, fxion, rmu,
            amu, emu, eta, qdt, qdp, qcp, dela, qdtt, qdtp, qat, qap,
            qcpt, qcpp, lderiv2, latmo, ksaha)
    else:
        # Numerical derivatives already in hand, or none needed: the
        # second derivatives go to dummies so they cannot overwrite them.
        lderiv2 = False
        (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp,
         qcp, dela, _, _, _, _, _, _, ksaha) = eqstat2(
            tl, t, pl, p, dl, d, x, z, beta, betai, beta14, fxion, rmu,
            amu, emu, eta, qdt, qdp, qcp, dela, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, lderiv2, latmo, ksaha)

    return (t, p, dl, d, beta, betai, beta14, rmu, amu, emu, eta, qdt, qdp,
            qcp, dela, qdtt, qdtp, qat, qap, qcpt, qcpp, ksaha)



# --- The dispatch as a kernel, for chains (the envelope's derivative kernels, qatm.py and qenv.py) ----------------
#
# _eqstat_k is eqstat's dispatch without numerical derivatives (the chain's callers check LNUMDERIV): one call of
# eqstat2's kernel, LDERIV as passed. The module scalars a chain of calls carries are in an integer array (EIST):
# scveos_mod's IDTSCV and IDP, eos06misc_mod's K3 and L2 (brought forward from esac06's st after each call, as the
# next call reads them), esac06's flags st[13:16] OR'ed over the calls, and KSSAHAX. eos_in() fills it, eos_out()
# writes it back (esac06.finish called once for the merged flags), as coefft.py's kernel does. A call with a message
# or a status stops the chain (stop true): its 28 values are left for eos_tail(), the plain code's lines.

EIST = 8      # idtscv, idp, k3, l2, f13, f14, f15, kssahax


def eos_args() -> tuple:
    """The scalars eqstat2's kernel reads that the envelope's chain does not change, and its two groups of module
    arrays, as named tuples (esac06.eos_tuple, eqstat2.eq2_tuple: a structure inside this tuple would make Numba type
    the chain's whole context in Python at each call)."""
    c = constants_mod
    nml = nmlpar_mod
    cmp = comp_mod
    dh = debhu_mod
    return (c.cln, c.ca3, c.cgas, c.cmkh, c.clni, nml.tscut, nml.ldifz, nml.lscv, nml.lopale06, nml.ldh,
            nml.etadh0, nml.etadh1, cmp.xenv, cmp.zenv, cmp.amuenv, dh.cdh, dh.xxdh, dh.yydh, dh.zzdh,
            esac06_mod.eos_tuple(), eqstat2_mod.eq2_tuple())


def chain_args() -> tuple:
    """The envelope chain's EOS context (bsstep.Chain.open, _eqstat_k's `ea`): eos_args() twice (the chain's own
    reads, and the data of `eos_point`, eqstat2's kernel), eqsaha's starting guess, carried from call to call, and the
    work array for the point's composition (HCOMP's layout, shape (16,))."""
    return (eos_args(), eos_args(), eqsaha_mod.sv, np.zeros(16))


def eos_in(ist: np.ndarray) -> None:
    """The chain's integer state from the modules (EIST)."""
    m = eos06misc_mod
    ist[0] = scveos_mod.idtscv
    ist[1] = scveos_mod.idp
    ist[2] = m.k3
    ist[3] = m.l2
    ist[4] = 0
    ist[5] = 0
    ist[6] = 0
    ist[7] = -1


def eos_out(ist: np.ndarray) -> None:
    """The chain's integer state back to the modules: scveos_mod's stencil, eqstat's KSSAHAX (if a call was made),
    and esac06's module scalars as the last call to set each left them (esac06.finish, no messages)."""
    global kssahax
    idtscv, idp, _, _, f13, f14, f15, kx = ist.tolist()
    scveos_mod.idtscv, scveos_mod.idp = idtscv, idp
    if kx >= 0:
        kssahax = kx
    if f13 or f14 or f15:
        st = esac06_mod.st
        st[12] = 0
        st[13] = f13
        st[14] = f14
        st[15] = f15
        esac06_mod.finish(0, 0.0, 0.0, 0.0)


def eos_tail(r: np.ndarray, tl: float, pl: float, x: float, z: float, fxion: np.ndarray) -> None:
    """What eqstat2's wrapper does after its kernel, for a call that stopped the chain: the messages, scveos_mod's
    stencil, and esac06.finish, from the kernel's 28 values in r (eqstat2._eqstat2_fast's lines, in its order; the
    earlier calls' esac06 flags were merged into st by the kernel and their module scalars written back by
    eos_out)."""
    scv = scveos_mod
    flags = int(r[24])
    status, rlast, t6 = int(r[25]), float(r[26]), float(r[27])
    if flags & 1:
        fo = eqstat2_mod.fo
        # list-directed (eqstat2.f lines 159-162)
        iounits_mod.write(iounits_mod.ishort, " EQSTAT2: BETA is negative: TL,PL,BETA,1-BETA"
                                              + "".join(iounits_mod.list_real(v) for v in
                                                        (tl, pl, float(fo[0]), 1.0 - float(fo[0]))))
    if flags & 2:
        eqsaha_mod._failure(tl, pl)
    if flags & 4:
        eqrelv_mod._failure(tl, pl)
    if flags & 16:
        eqscve(tl, r[0], r[1], r[2], r[3], x, z, r[4], fxion, r[11], r[12], r[13], r[14], False)
        raise RuntimeError("eqstat2's kernel: eqscve stopped, the plain code did not")
    scv.idtscv, scv.idp = int(r[22]), int(r[23])
    st = esac06_mod.st
    if rlast != 0.0:
        esac06_mod.finish(status, x, t6, rlast)
    elif st[13] or st[14] or st[15]:
        esac06_mod.finish(0, 0.0, 0.0, 0.0)
    if flags & 8:
        iounits_mod.write(iounits_mod.ishort, " WARNNING... OPAL TBL FAIL")


@accel.njit(_nrt=False)
def _eqstat_k(tl: float, pl: float, x: float, z: float, fxion: np.ndarray, lderiv: bool, latmo: bool, ksaha: int,
              qdt: float, qdp: float, qcp: float, dela: float, ea: tuple, ist: np.ndarray, r: np.ndarray) -> bool:
    """eqstat's dispatch without numerical derivatives, through eqstat2's kernel, for a chain.

    Parameters
    ----------
    tl, pl, x, z, lderiv, latmo, ksaha
        As eqstat's; T, P, DL, D, and the second derivatives passed in are zero, as qatm and qenv pass them.
    qdt, qdp, qcp, dela : float
        QDT, QDP, QCP, DELA passed in: qatm's SAVE'd values, which with LATMO the EOS may leave as they are (qatm.eqsv);
        zero from qenv, whose EOS call sets them.
    fxion : np.ndarray, shape: `(4,)`, dtype: ``float``
        Set: the ionization fractions (index 0 unused).
    ea : tuple
        chain_args(): (eos_args(), the data of `eos_point`, eqsaha's starting guess, a composition array of shape
        (16,)); the first is the chain's own (its Debye-Hueckel X, Y, Z and esac06's flags),
        the others go to `eos_point`. The envelope's composition is X and Z only (qenv's and qatm's arguments), so
        the composition array gets X, 1 - X - Z, Z in [1:4] and zeros after.
    ist : np.ndarray, shape: `(EIST,)`, dtype: ``int64``
        The chain's EOS state, read and updated.
    r : np.ndarray, shape: `(28,)` or more, dtype: ``float``
        Set: eqstat2's 22 values, then IDTSCV, IDP, the message flags, esac06's status, density, and T6. Without
        LDERIV, eqstat passes zeros for QDTT ... QCPP and keeps them, so r[15:21] are zero.

    Returns
    -------
    bool
        True when the call has a message or a status for the plain code (eos_tail); the earlier calls' esac06
        flags are then merged into st.

    """
    ec, data, ssv, comp = ea                        # the chain's context, eos_point's data, the guess
    comp[1] = x                                     # the envelope's composition, as far as it is known
    comp[2] = 1.0 - x - z
    comp[3] = z
    xxdh = ec[16]
    yydh = ec[17]
    zzdh = ec[18]
    ist[7] = ksaha                                  # KSSAHAX = KSAHA (eqstat's misspelling)
    # Through `eos_point` (_eos_point, eqstat2's kernel at one point).
    v = eos_point(tl, pl, 0.0, x, z, comp, fxion, qdt, qdp, qcp, dela, lderiv, latmo, ksaha, xxdh, yydh, zzdh, ist[0],
                  ist[1], ist[2], ist[3], ssv, data)
    r[0] = v[0]
    r[1] = v[1]
    r[2] = v[2]
    r[3] = v[3]
    r[4] = v[4]
    r[5] = v[5]
    r[6] = v[6]
    r[7] = v[7]
    r[8] = v[8]
    r[9] = v[9]
    r[10] = v[10]
    r[11] = v[11]
    r[12] = v[12]
    r[13] = v[13]
    r[14] = v[14]
    if lderiv:
        r[15] = v[15]
        r[16] = v[16]
        r[17] = v[17]
        r[18] = v[18]
        r[19] = v[19]
        r[20] = v[20]
    else:
        r[15] = 0.0
        r[16] = 0.0
        r[17] = 0.0
        r[18] = 0.0
        r[19] = 0.0
        r[20] = 0.0
    r[21] = v[21]
    r[22] = v[22]
    r[23] = v[23]
    r[24] = v[24]
    r[25] = v[25]
    r[26] = v[26]
    r[27] = v[27]
    st = ec[19].sti
    if v[24] != 0 or v[25] != 0 or st[12] != 0:
        st[13] = st[13] | ist[4]
        st[14] = st[14] | ist[5]
        st[15] = st[15] | ist[6]
        ist[4] = 0
        ist[5] = 0
        ist[6] = 0
        return True
    ist[0] = v[22]
    ist[1] = v[23]
    if st[13] != 0:
        ist[4] = 1
        ist[2] = st[8]
        ist[3] = st[3]
    if st[14] != 0:
        ist[5] = 1
    if st[15] != 0:
        ist[6] = 1
    return False


@accel.njit(_nrt=False)
def _eqstat_forced(ea: tuple, ist: np.ndarray) -> None:
    """For the tests (qenv.test_stop): a call that succeeded made to stop the chain as a message would, its esac06
    flags merged into st (as _eqstat_k does before it returns true)."""
    st = ea[0][19].sti                              # ea as _eqstat_k's
    st[13] = st[13] | ist[4]
    st[14] = st[14] | ist[5]
    st[15] = st[15] | ist[6]
    ist[4] = 0
    ist[5] = 0
    ist[6] = 0
