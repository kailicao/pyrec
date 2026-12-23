"""Python version of esac06.f (YREC development, 7be4133): interpolation of the OPAL 2006 equation-of-state tables in
X, T6, and rho, and their one-time setup.

Functions
---------
esac06_xindex : The bisection for the X tables (label 8).
esac06_rindex : The bisection in rho (label 12 to 13).
esac06_tindex : The bisection in T6 along T6LIST(1, .) (label 11 to 14).
esac06 : Interpolate the tables at (X, T6, rho) (the routine; its Numba kernel when accel.USE_NUMBA).
seteos06 : The one-time setup: the index map, the X values, and the tables read (readcoeos06).
eos_arrays, eos_state : The module arrays the EOS kernels take, as a tuple or as one structure (EosState).
eos_tuple : The same arrays and nra, nta as a named tuple (EosTuple), for a chain's context.
finish : After a kernel's esac06 (or a chain of them): the module scalars written back, the messages, a stop.

The utilities' kernels are `_<name>_nb`; the routine's kernel is `_esac06_nb` (`_esac06_s` takes the module arrays
from the structure), which rhoofp06's, oeqos06's, and eqstat2's kernels call directly. `_out_of_table`,
`_empty_region`, and `_z_mismatch` write the messages of labels 62, 65, and 66; `_write_log` and `_log` carry a
kernel's messages to the wrapper.

The kernels are compiled without Numba's reference counting (`_nrt=False`): They allocate nothing, and the
count's atomic increment and decrement of each array passed at each call was most of the OPAL kernels' gap to
gfortran's code (measured). `_esac06_s` too: It reads the arrays from the named tuple eos_tuple().
The callers pass the named tuples (esac06.eos_tuple, eqstat2.eq2_tuple), which a kernel reads without reference
counting; a structure's fields would need it, and its constructor is compiled anew in every run (about 0.9 s), so the
structures (eos_state) serve only scripts/bench_eos.py's timings.

Module variables
----------------
frac, moles : SAVE'd locals (gmass06's number fractions and particles per nucleus).
st, fs, log_i, log_f : The module scalars a kernel sets, and its messages, for finish().

"""

import collections

import numpy as np

from pyrec.support import accel
from pyrec._translated.eos import aeos06_mod
from pyrec._translated.eos import eeeos06_mod
from pyrec._translated.eos import eos06misc_mod
from pyrec._translated.eos import gmass06 as gmass06_mod
from pyrec._translated.io import iounits_mod
from pyrec._translated.eos import quadeos06 as quadeos06_mod
from pyrec._translated.eos.gmass06 import _gmass06_nb, gmass06
from pyrec._translated.eos.quadeos06 import _quadeos06_nb, quadeos06
from pyrec._translated.eos.radsub06 import _radsub06_nb, radsub06
from pyrec._translated.eos.readcoeos06 import _e0p, readcoeos06
from pyrec._translated.eos.t6rinteos06 import _stop as _t6rinteos06_stop
from pyrec._translated.eos.t6rinteos06 import _t6rinteos06_nb, t6rinteos06

MX = 5                    # X tables
MV = 10                   # quantities
NR = 169                  # densities
NT = 197                  # temperatures
APROP = 83.14511          # gas constant, 1e12 erg / mole / 1e6 K (DATA)
ID = "OPALEOS/ESAC06:"
XTOL = 1.0e-7             # The tolerance on X and T6 at the grid points (Fortran lines 273, 293, 394).
XH_ZERO = 1.0e-6          # Below this X, the X = 0 table alone (Fortran line 286).
RHO_TOL = 1.0e-15         # The tolerance on rho at the second density (Fortran line 395).
EMPTY = 1.0e30            # A stencil sum above this is in the empty region (Fortran lines 357–386).
EMPTY_SUM1 = 1.0e25       # The 2x2 sum below which the stencil is moved back (Fortran line 384).
PROBLEM = 1.0e20          # An interpolated value above this is reported (Fortran lines 436, 457).
ESACT_MAX = 1.0e15        # t6rinteos06's stop (its kernel's status 99).
# The kernel's statuses: the labels of the Fortran's alternate returns (62, 65) and stops (66; 67 for the tables'
# Z; 99 for t6rinteos06's).
OUT_OF_TABLE, EMPTY_REGION, Z_MISMATCH, ZTAB_MISMATCH, T6RINT_STOP = 62, 65, 66, 67, 99

# Locals kept between calls (SAVE).
frac = np.zeros(8)
moles = 0.0

# For the Numba kernels (accel.py): the module scalars a kernel sets (st: mf, midx, l1-l4, k1-k4, ip, iq, then the
# number of messages, and three flags: whether some call of the chain set st[0:12], esact, moles; fs: esact, moles),
# and the messages it leaves for the wrapper to write (one row each, the first LOGN).
LOGN = 16
st = np.zeros(16, dtype=np.int64)
fs = np.zeros(2)
log_i = np.zeros((LOGN, 8), dtype=np.int64)
log_f = np.zeros((LOGN, 6))


# --- Utilities (each routine its own copies) --------------------------------------------------------------------


def esac06_xindex(xh: float, xa: np.ndarray, imd: int) -> tuple[int, int]:
    """The bisection for the X tables (label 8, Fortran lines 269–279).

    Parameters
    ----------
    xh : float
        The hydrogen mass fraction.
    xa : np.ndarray, shape: `(MX + 1,)`, dtype: ``float64``
        aeos06_mod.xa, the tables' X (index 0 unused).
    imd : int
        IMD before the loop (returned unchanged if the loop does not run).

    Returns
    -------
    ihi, imd : int
        The upper index of the bracket, and the last midpoint.

    """
    ilo = 2
    ihi = MX
    while ihi - ilo > 1:                           # label 8
        imd = (ihi + ilo) // 2
        if xh <= xa[imd] + XTOL:
            ihi = imd
        else:
            ilo = imd
    return ihi, imd


def esac06_rindex(slr: float, rho: np.ndarray, imd: int) -> tuple[int, int]:
    """The bisection in rho (label 12 to 13, Fortran lines 295–310).

    Parameters
    ----------
    slr : float
        The density, g/cc.
    rho : np.ndarray, shape: `(NR + 1,)`, dtype: ``float64``
        aeos06_mod.rho, increasing with its index.
    imd : int
        IMD before the loop.

    Returns
    -------
    ihi, imd : int
        I at label 13 (the upper index of the bracket, or a grid point equal to slr), and the last midpoint.

    """
    ilo = 2
    ihi = NR
    while ihi - ilo > 1:                           # label 12
        imd = (ihi + ilo) // 2
        if slr == rho[imd]:
            ihi = imd
            break                                  # go to 13
        if slr <= rho[imd]:
            ihi = imd
        else:
            ilo = imd
    return ihi, imd


def esac06_tindex(t6: float, t6list: np.ndarray, imd: int) -> tuple[int, int, int]:
    """The bisection in T6 along T6LIST(1, .), from the top (label 11 to 14, Fortran lines 318–333).

    Parameters
    ----------
    t6 : float
        The temperature in 10^6 K.
    t6list : np.ndarray, shape: `(NR + 1, NT + 1)`, dtype: ``float64``
        aeos06_mod.t6list; row 1 is read, decreasing with its index.
    imd : int
        IMD before the loop.

    Returns
    -------
    ilo, ihi, imd : int
        I at label 14 (ILO), and IHI and IMD, which the message at K3 = 0 writes.

    """
    ilo = NT
    ihi = 2
    while ilo - ihi > 1:                           # label 11
        imd = (ihi + ilo) // 2
        if t6 == t6list[1, imd]:
            ilo = imd
            break                                  # go to 14
        if t6 <= t6list[1, imd]:
            ihi = imd
        else:
            ilo = imd
    return ilo, ihi, imd


_esac06_xindex_nb = accel.njit(esac06_xindex, _nrt=False)
_esac06_rindex_nb = accel.njit(esac06_rindex, _nrt=False)
_esac06_tindex_nb = accel.njit(esac06_tindex, _nrt=False)


def esac06(xh: float, t6: float, r: float, iorder: int, irad: int) -> bool:
    """Interpolate the OPAL 2006 EOS tables in X (overlapping quadratics), then T6 and rho (t6rinteos06), and scale
    the results; the quantities go to eos06misc_mod.eos.

    Translates: esac06.f#ESAC06 (7be4133)

    Parameters
    ----------
    xh : float
        The hydrogen mass fraction X.
    t6 : float
        The temperature in 10^6 K.
    r : float
        The density, g/cc.
    iorder : int
        How many quantities (9 for all first and second order data).
    irad : int
        1 to add radiation (radsub06), 0 not to.

    Returns
    -------
    bool
        alt1, True when the Fortran takes its alternate return (*): out of the table (label 62) or in its empty
        region (label 65).

    """

    global moles
    a = aeos06_mod
    e = eeeos06_mod
    m = eos06misc_mod
    io = iounits_mod

    # Check the options (Fortran lines 229–236).
    if iorder > 9:
        # Suspected bug (see the page): warns, but goes on.
        io.write(io.ishort, f"{ID} iorder cannot exceed 9")
    if irad != 0 and irad != 1:
        io.write(io.ishort, f"{ID} Irad must be 0 or 1")
        raise SystemExit(f"{ID} Irad must be 0 or 1")
    if accel.USE_NUMBA:
        st[12:16] = 0
        status = _esac06_s(xh, t6, r, iorder, irad, eos_tuple())  # the named tuple: no constructor to compile
        return finish(status, xh, t6, r)

    # Copies of the arguments, and Z from the table, every call (the tables
    # are read by seteos06) (Fortran lines 237–258).
    xxi = xh  # noqa: F841  (unused in the Fortran too)
    ri = r  # noqa: F841  (unused in the Fortran too)
    slt = t6
    slr = r
    z = m.zz[1]

    # Is the point within the grid? (t6a decreases with its index.)
    # (Fortran lines 261–264.)
    if slt > a.t6a[1] or slt < a.t6a[NT] or slr < a.rho[1] or slr > a.rho[NR]:
        return _out_of_table(slt, slr)             # go to 62

    # Bisection for the X tables mf, mg, mh, mi (Fortran lines 268–293).
    i, imd = esac06_xindex(xh, a.xa, 0)
    a.mf = i - 2
    mg = i - 1
    mh = i
    mi = i + 1
    mf2 = mi
    if xh < XH_ZERO:
        a.mf = 1
        mg = 1
        mh = 1
        mi = 2
        mf2 = 1
    if xh <= a.xa[2] + XTOL or xh >= a.xa[MX - 2] - XTOL:
        mf2 = mh
    mf = a.mf

    # Bisection in rho: l1 ... l4 (Fortran lines 295–316).
    i, imd = esac06_rindex(slr, a.rho, imd)        # label 13
    m.l1 = i - 2
    m.l2 = i - 1
    m.l3 = i
    m.l4 = m.l3 + 1
    iqu = 3
    if m.l4 > NR:
        iqu = 2

    # Bisection in T6 (along t6list(1, .)): k1 ... k4 (Fortran lines 318–342).
    ilo, ihi, imd = esac06_tindex(t6, a.t6list, imd)
    i = ilo                                        # label 14
    m.k1 = i - 2
    m.k2 = i - 1
    m.k3 = i
    m.k4 = m.k3 + 1
    ipu = 3
    if m.k4 > NT:
        ipu = 2
    if m.k3 == 0:
        io.write(io.ishort, f"{ID} ihi,ilo,imd{ihi:5d}{ilo:5d}{imd:5d}")

    # Does the stencil avoid the empty region (values above 1e30)?
    # (Fortran lines 345–380.)
    sum1 = 0.0
    sum2 = 0.0
    sum23 = 0.0
    sum33 = 0.0
    l1, k1 = m.l1, m.k1
    for midx in range(mf, mf2 + 1):
        a.midx = midx
        for ir in range(l1, l1 + 2):
            for it in range(k1, k1 + 2):
                sum1 = sum1 + a.xz[midx, 1, it, ir]
        for ir in range(l1, l1 + 3):
            for it in range(k1, k1 + 3):
                sum2 = sum2 + a.xz[midx, 1, it, ir]
        if ipu == 3:
            for ir in range(l1, l1 + 3):
                for it in range(k1, k1 + ipu + 1):
                    sum23 = sum23 + a.xz[midx, 1, it, ir]
        else:
            sum23 = 2.0 * EMPTY
        if iqu == 3:
            for ir in range(l1, l1 + 4):
                for it in range(k1, k1 + ipu + 1):
                    sum33 = sum33 + a.xz[midx, 1, it, ir]
        else:
            sum33 = 2.0 * EMPTY
    a.midx = max(mf, mf2 + 1)                      # the value the Fortran's DO leaves

    # Choose the largest stencil allowed (Fortran lines 381–405).
    m.iq = 2
    m.ip = 2
    shifted = False
    if sum2 > EMPTY:
        if sum1 < EMPTY_SUM1:
            # Move the stencil back by one in T6 and rho, used as 3x3
            # without a new check.
            m.k1 = m.k3 - 3
            m.k2 = m.k1 + 1
            m.k3 = m.k2 + 1
            m.l1 = m.l3 - 3
            m.l2 = m.l1 + 1
            m.l3 = m.l2 + 1
            shifted = True                         # go to 15
        else:
            return _empty_region(xh, t6, r)        # go to 65
    if not shifted:
        if sum23 < EMPTY:
            m.ip = 3
        if sum33 < EMPTY:
            m.iq = 3
        if t6 >= a.t6list[1, 2] + XTOL:
            m.ip = 2
        if slr <= a.rho[2] + RHO_TOL:
            m.iq = 2
        if m.l3 == NR or m.k3 == NT:
            m.iq = 2
            m.ip = 2

    # label 15: for each quantity, interpolate in X, then in T6 and rho
    # (Fortran lines 407–476).
    l1, k1, ip, iq = m.l1, m.k1, m.ip, m.iq
    for iv in range(1, iorder + 1):

        # The table values of quantity iv (Fortran lines 408–419).
        for midx in range(mf, mf2 + 1):
            a.midx = midx
            is_ = 0
            for ir in range(l1, l1 + iq + 1):
                for it in range(k1, k1 + ip + 1):
                    e.epl[midx, it, ir] = a.xz[midx, iv, it, ir]
                    is_ = 1
        a.midx = max(mf, mf2 + 1)

        # The tables' Z must agree (Fortran lines 420–425).
        if m.zz[mg] != m.zz[mf] or m.zz[mh] != m.zz[mf]:
            io.write(io.ishort,
                     f"{ID}Z does not match Z in OEOS06 files you are using")
            raise SystemExit(
                f"{ID}Z does not match Z in OEOS06 files you are using")
        if z != m.zz[mf]:
            _z_mismatch(mf, xh, t6, r, z)          # go to 66 (stops)

        # A quadratic through the tables mf, mg, mh (Fortran lines 426–444).
        is_ = 0
        iw = 1
        for ir in range(l1, l1 + iq + 1):
            for it in range(k1, k1 + ip + 1):
                if mf2 == 1:
                    a.esk[it, ir] = e.epl[mf, it, ir]
                    continue                       # go to 46
                a.esk[it, ir] = quadeos06(
                    is_, iw, xh, e.epl[mf, it, ir], e.epl[mg, it, ir],
                    e.epl[mh, it, ir], e.xx[mf], e.xx[mg], e.xx[mh])
                if a.esk[it, ir] > PROBLEM:
                    io.write(io.ishort, f"{ID} problem it,ir,l3,k3,iq,ip="
                             f"{it:5d}{ir:5d}{m.l3:5d}{m.k3:5d}"
                             f"{iq:5d}{ip:5d}")
                    io.write(io.ishort, "".join(
                        f"{_e0p(e.epl[ms, it, ir], 12, 4)}"
                        for ms in range(mf, mf + 3)))
                is_ = 1

        # A second quadratic through mg, mh, mi, blended linearly (Fortran
        # lines 446–465).
        if mi == mf2:
            is_ = 0
            iw = 1
            dixr = (e.xx[mh] - xh) * a.dfsx[mh]
            for ir in range(l1, l1 + iq + 1):          # loop 47
                for it in range(k1, k1 + ip + 1):
                    a.esk2[it, ir] = quadeos06(
                        is_, iw, xh, e.epl[mg, it, ir], e.epl[mh, it, ir],
                        e.epl[mi, it, ir], e.xx[mg], e.xx[mh], e.xx[mi])
                    # Suspected bug (see the page): tests esk, not esk2.
                    if a.esk[it, ir] > PROBLEM:
                        io.write(io.ishort, f"{ID} problem it,ir,l3,k3,iq,ip="
                                 f"{it:5d}{ir:5d}{m.l3:5d}{m.k3:5d}"
                                 f"{iq:5d}{ip:5d}")
                        io.write(io.ishort, "".join(
                            f"{_e0p(e.epl[ms, it, ir], 12, 4)}"
                            for ms in range(mg, mg + 3)))
                    a.esk[it, ir] = (a.esk[it, ir] * dixr
                                     + a.esk2[it, ir] * (1.0 - dixr))
                    is_ = 1

        # Interpolate in T6 and rho (overlapping quadratics on 4x4)
        # (Fortran lines 467–475).
        is_ = 0
        t6rinteos06(slr, slt)
        m.eos[iv] = m.esact

    # Unscale: P was tabulated as P/(T6 rho), E as E/T6; then c_V, or the
    # radiation (Fortran lines 477–486).
    # Suspected bug (see the page): with iorder < 5, eos(2) and eos(5) are
    # left from an earlier call, and are rescaled again here.
    p0 = t6 * r
    m.eos[m.iri[1]] = m.eos[m.iri[1]] * p0
    m.eos[m.iri[2]] = m.eos[m.iri[2]] * t6
    tmass, moles, eground, fracz = gmass06(xh, z, moles, 0.0, 0.0, frac)
    if irad == 1:
        radsub06(irad, t6, r, moles, tmass)
    else:
        m.eos[m.iri[5]] = m.eos[m.iri[5]] * moles * APROP / tmass
    return False


def _out_of_table(slt: float, slr: float) -> bool:
    """Label 62: write the message and take the alternate return (Fortran
    lines 488–491).

    """

    a = aeos06_mod
    io = iounits_mod
    io.write(io.ishort, f" {ID} T6/LogR outside of table range (62)")
    io.write(io.ishort, iounits_mod.list_items("slt, t6a(1),t6a(nt):", slt, a.t6a[1], a.t6a[NT]))
    io.write(io.ishort, iounits_mod.list_items("slr, rho(1), rho(nr):", slr, a.rho[1], a.rho[NR]))
    return True


def _empty_region(xh: float, t6: float, r: float) -> bool:
    """Label 65: write the message and take the alternate return (Fortran
    lines 492–494).

    """

    io = iounits_mod
    io.write(io.ishort, f" {ID}T6/log rho in empty region of table (65)")
    io.write(io.ishort, f"xh,t6,r={_e0p(xh, 12, 4)}{_e0p(t6, 12, 4)}{_e0p(r, 12, 4)}")
    return True


def _z_mismatch(mf: int, xh: float, t6: float, r: float, z: float) -> None:
    """Label 66: the tables' Z differs from Z; write and stop (Fortran lines
    495–500).

    """

    m = eos06misc_mod
    io = iounits_mod
    io.write(io.ishort, f" {ID} Z does not match Z in EOSdata* files you "
             "are using (66)")
    io.write(io.ishort, f"mf,zz(mf)={mf:5d}{_e0p(m.zz[mf], 12, 4)}")
    # Suspected bug (see the page): ip, iq printed under the heading iq, ip.
    io.write(io.ishort, f"  iq,ip,k3,l3,xh,t6,r,z= {m.ip:5d}{m.iq:5d}"
             f"{m.k3:5d}{m.l3:5d}{_e0p(xh, 12, 4)}{_e0p(t6, 12, 4)}{_e0p(r, 12, 4)}{_e0p(z, 12, 4)}")
    raise SystemExit("ESAC06: Z does not match Z in EOSdata* files (66)")


def seteos06() -> None:
    """One-time setup of the OPAL 2006 EOS, called by setups when lopale06 is set: map index into iri, copy the X
    values into xx, and read the table (the file is opened by parmin).

    Translates: esac06.f#SETEOS06 (7be4133)

    Notes
    -----
    Sets eos06misc_mod.iri, eeeos06_mod.xx, and, through readcoeos06, the tables. Returns nothing.

    """

    # Map index into iri, copy xa into xx, read the tables (Fortran lines
    # 532–540).
    m = eos06misc_mod
    for i in range(1, 11):
        for j in range(1, 11):
            if m.index[i] == j:
                m.iri[i] = j
    for i in range(1, MX + 1):
        eeeos06_mod.xx[i] = aeos06_mod.xa[i]
    readcoeos06()


# --- The Numba kernel (accel.py) -----------------------------------------------------------------------------------

def eos_arrays() -> tuple:
    """The module arrays the EOS kernels take, in their order (after the
    routine's own arguments): the tables and grids (aeos06_mod), the
    workspaces (eeeos06_mod, eos06misc_mod), quadeos06's cache, gmass06's
    arrays, and this file's SAVE'd frac and the kernels' outputs.

    """

    a = aeos06_mod
    m = eos06misc_mod
    c = quadeos06_mod
    g = gmass06_mod
    return (a.xz, a.t6list, a.t6a, a.rho, a.dfs, a.dfsr, a.dfsx, a.xa, a.esk, a.esk2, eeeos06_mod.epl,
            eeeos06_mod.xx, m.eos, m.q, m.h, m.zz, m.iri, c.xx12, c.xx13, c.xx23, c.xx1sq, c.xx1pxx2, frac,
            g.eion, g.anum, g.amas, st, fs, log_i, log_f)


# The module arrays as one structure (accel.ArrayGroup), for the kernels' callers: eos_arrays() and eos06misc_mod's nra
# and nta (for rhoofp06's and eqbound06's kernels); st is named sti (a field named st clashes with the name structref's
# generated constructor uses).
EOS_FIELDS = ("xz", "t6list", "t6a", "rho", "dfs", "dfsr", "dfsx", "xa", "esk", "esk2", "epl", "xx", "eos", "q", "h",
              "zz", "iri", "xx12", "xx13", "xx23", "xx1sq", "xx1pxx2", "frac", "eion", "anum", "amas", "sti", "fs",
              "log_i", "log_f", "nra", "nta")
if accel.HAVE_NUMBA:
    from numba.core import types as _nbtypes
    from numba.experimental import structref as _structref

    @_structref.register
    class EosStateType(_nbtypes.StructRef):
        pass

    class EosState(_structref.StructRefProxy):
        pass

    _structref.define_proxy(EosState, EosStateType, list(EOS_FIELDS))
    _eos_state = accel.ArrayGroup(EosState, lambda: eos_arrays() + (eos06misc_mod.nra, eos06misc_mod.nta))


def eos_state() -> object:
    """The EOS block's module arrays as one structure (EOS_FIELDS), for the kernels."""
    return _eos_state.get()


# The same arrays as a named tuple, for a chain's context (eqstat.eos_args): Numba types a tuple passed from Python by
# a fast fingerprint of its items, which a structure inside the tuple defeats (it then types the whole context in
# Python, about 0.3 ms a call of envint's loops; docs/speed.md), while a named tuple of arrays keeps it.
EosTuple = collections.namedtuple("EosTuple", EOS_FIELDS)


def eos_tuple() -> tuple:
    """The EOS block's module arrays as a named tuple (EOS_FIELDS, the fields of eos_state()), for a chain's context."""
    return EosTuple(*eos_arrays(), eos06misc_mod.nra, eos06misc_mod.nta)


@accel.njit(_nrt=False)
def _esac06_s(xh: float, t6: float, r: float, iorder: int, irad: int, s) -> int:
    """_esac06_nb with the module arrays taken from s (eos_tuple(), or the structure eos_state())."""
    return _esac06_nb(xh, t6, r, iorder, irad, s.xz, s.t6list, s.t6a, s.rho, s.dfs, s.dfsr, s.dfsx, s.xa, s.esk,
                      s.esk2, s.epl, s.xx, s.eos, s.q, s.h, s.zz, s.iri, s.xx12, s.xx13, s.xx23, s.xx1sq, s.xx1pxx2,
                      s.frac, s.eion, s.anum, s.amas, s.sti, s.fs, s.log_i, s.log_f)


def finish(status: int, xh: float, t6: float, r: float) -> bool:
    """After a kernel's esac06, or a chain of them (rhoofp06, oeqos06): write back the module scalars, write the
    messages, and stop or return alt1 as the Fortran does for the last call's status.

    Each module scalar that some call of the chain set is written back with the value the last call to set it left
    (a call that ends at label 62 sets none, at 65 all but esact and moles, so an earlier call's stand). The caller
    sets st[12:16] to 0 before the kernel.

    Parameters
    ----------
    status : int
        The last esac06 call's status (0, or a label: OUT_OF_TABLE ... T6RINT_STOP).
    xh, t6, r : float
        The last call's arguments (for the messages).

    Returns
    -------
    bool
        alt1, as esac06 returns it.

    """

    global moles
    a = aeos06_mod
    m = eos06misc_mod
    v = st.tolist()
    if v[13]:
        a.mf, a.midx = v[0], v[1]
        m.l1, m.l2, m.l3, m.l4, m.k1, m.k2, m.k3, m.k4, m.ip, m.iq = v[2:12]
    if v[14] or v[15]:
        w = fs.tolist()
        if v[14]:
            m.esact = w[0]
        if v[15]:
            moles = w[1]
    if v[12]:
        _write_log(v[12])
    if status == 0:
        return False
    if status in (OUT_OF_TABLE, EMPTY_REGION):
        return True
    if status == Z_MISMATCH:
        _z_mismatch(a.mf, xh, t6, r, m.zz[1])
    if status == ZTAB_MISMATCH:
        iounits_mod.write(iounits_mod.ishort, f"{ID}Z does not match Z in OEOS06 files you are using")
        raise SystemExit(f"{ID}Z does not match Z in OEOS06 files you are using")
    if status == T6RINT_STOP:
        _t6rinteos06_stop()
    raise RuntimeError(f"esac06's kernel: status {status}")


def _write_log(n: int) -> None:
    """The messages a kernel left in log_i and log_f, written as the plain
    code writes them, in order.

    """

    io = iounits_mod
    for k in range(min(n, LOGN)):
        kind = log_i[k, 0]
        if kind == 1:
            ihi, ilo, imd = log_i[k, 1:4].tolist()
            io.write(io.ishort, f"{ID} ihi,ilo,imd{ihi:5d}{ilo:5d}{imd:5d}")
        elif kind == 2:
            it, ir, l3, k3, iq, ip = log_i[k, 1:7].tolist()
            io.write(io.ishort, f"{ID} problem it,ir,l3,k3,iq,ip={it:5d}{ir:5d}{l3:5d}{k3:5d}{iq:5d}{ip:5d}")
            io.write(io.ishort, "".join(f"{_e0p(y, 12, 4)}" for y in log_f[k, 0:3].tolist()))
        elif kind == 4:
            slt, slr = log_f[k, 0:2].tolist()
            _out_of_table(slt, slr)
        elif kind == 5:
            xh, t6, r = log_f[k, 0:3].tolist()
            _empty_region(xh, t6, r)
    if n > LOGN:
        io.write(io.ishort, f"{ID} ({n - LOGN} more messages not written)")


@accel.njit(_nrt=False)
def _log(st: np.ndarray, log_i: np.ndarray, log_f: np.ndarray, kind: int, i1: int, i2: int, i3: int, i4: int, i5: int,
         i6: int, f1: float, f2: float, f3: float) -> None:
    """A message for the wrapper to write (finish)."""
    n = st[12]
    if n < log_i.shape[0]:
        log_i[n, 0] = kind
        log_i[n, 1] = i1
        log_i[n, 2] = i2
        log_i[n, 3] = i3
        log_i[n, 4] = i4
        log_i[n, 5] = i5
        log_i[n, 6] = i6
        log_f[n, 0] = f1
        log_f[n, 1] = f2
        log_f[n, 2] = f3
    st[12] = n + 1


@accel.njit(_nrt=False)
def _esac06_nb(xh: float, t6: float, r: float, iorder: int, irad: int, xz: np.ndarray, t6list: np.ndarray,
               t6a: np.ndarray, rho: np.ndarray, dfs: np.ndarray, dfsr: np.ndarray, dfsx: np.ndarray, xa: np.ndarray,
               esk: np.ndarray, esk2: np.ndarray, epl: np.ndarray, xx: np.ndarray, eos: np.ndarray, q: np.ndarray,
               h: np.ndarray, zz: np.ndarray, iri: np.ndarray, xx12: np.ndarray, xx13: np.ndarray, xx23: np.ndarray,
               xx1sq: np.ndarray, xx1pxx2: np.ndarray, frac: np.ndarray, eion: np.ndarray, anum: np.ndarray,
               amas: np.ndarray, st: np.ndarray, fs: np.ndarray, log_i: np.ndarray, log_f: np.ndarray) -> int:
    """The Numba kernel of esac06: the plain code's operations, in its order, on the module arrays passed in.

    Parameters
    ----------
    xh, t6, r, iorder, irad : float or int
        As for esac06.
    xz, t6list, t6a, rho, dfs, dfsr, dfsx, xa, esk, esk2 : np.ndarray, dtype: ``float64``
        aeos06_mod's tables, grids, and workspaces (esk, esk2 changed in place).
    epl, xx : np.ndarray, dtype: ``float64``
        eeeos06_mod's arrays (epl changed in place).
    eos, q, h, zz : np.ndarray, dtype: ``float64``
        eos06misc_mod's arrays (eos, q, h changed in place).
    iri : np.ndarray, shape: `(11,)`, dtype: ``int64``
        eos06misc_mod.iri.
    xx12, xx13, xx23, xx1sq, xx1pxx2 : np.ndarray, shape: `(31,)`, dtype: ``float64``
        quadeos06's cache.
    frac, eion, anum, amas : np.ndarray, dtype: ``float64``
        This file's frac and gmass06's arrays.
    st, fs : np.ndarray, shapes: `(16,)` and `(2,)`, dtypes: ``int64`` and ``float64``
        Filled: the module scalars the kernel sets (with a flag for each group, st[13:16]).
    log_i, log_f : np.ndarray, shapes: `(n, 8)` and `(n, 6)`
        Filled: the messages (st[12] counts them, also those beyond the rows).

    Returns
    -------
    int
        0, or the label of the Fortran's alternate return (62, 65), or of its stop (66; 67 for the tables' Z; 99
        for t6rinteos06's).

    """
    # Copies of the arguments, and Z from the table (Fortran lines 237–258).
    st[12] = 0
    slt = t6
    slr = r
    z = zz[1]

    # Is the point within the grid? (Fortran lines 261–264.)
    if slt > t6a[1] or slt < t6a[NT] or slr < rho[1] or slr > rho[NR]:
        _log(st, log_i, log_f, 4, 0, 0, 0, 0, 0, 0, slt, slr, 0.0)
        return OUT_OF_TABLE

    # Bisection for the X tables mf, mg, mh, mi (Fortran lines 268–293).
    i, imd = _esac06_xindex_nb(xh, xa, 0)
    mf = i - 2
    mg = i - 1
    mh = i
    mi = i + 1
    mf2 = mi
    if xh < XH_ZERO:
        mf = 1
        mg = 1
        mh = 1
        mi = 2
        mf2 = 1
    if xh <= xa[2] + XTOL or xh >= xa[MX - 2] - XTOL:
        mf2 = mh

    # Bisection in rho: l1 ... l4 (Fortran lines 295–316); IMD starts from 0 here (it is read only in the message
    # at K3 = 0, after the bisection in T6 has set it).
    i, imd = _esac06_rindex_nb(slr, rho, 0)
    l1 = i - 2
    l2 = i - 1
    l3 = i
    l4 = l3 + 1
    iqu = 3
    if l4 > NR:
        iqu = 2

    # Bisection in T6: k1 ... k4 (Fortran lines 318–342).
    ilo, ihi, imd = _esac06_tindex_nb(t6, t6list, imd)
    i = ilo
    k1 = i - 2
    k2 = i - 1
    k3 = i
    k4 = k3 + 1
    ipu = 3
    if k4 > NT:
        ipu = 2
    if k3 == 0:
        _log(st, log_i, log_f, 1, ihi, ilo, imd, 0, 0, 0, 0.0, 0.0, 0.0)

    # Does the stencil avoid the empty region? (Fortran lines 345–380.)
    sum1 = 0.0
    sum2 = 0.0
    sum23 = 0.0
    sum33 = 0.0
    for midx in range(mf, mf2 + 1):
        for ir in range(l1, l1 + 2):
            for it in range(k1, k1 + 2):
                sum1 = sum1 + xz[midx, 1, it, ir]
        for ir in range(l1, l1 + 3):
            for it in range(k1, k1 + 3):
                sum2 = sum2 + xz[midx, 1, it, ir]
        if ipu == 3:
            for ir in range(l1, l1 + 3):
                for it in range(k1, k1 + ipu + 1):
                    sum23 = sum23 + xz[midx, 1, it, ir]
        else:
            sum23 = 2.0 * EMPTY
        if iqu == 3:
            for ir in range(l1, l1 + 4):
                for it in range(k1, k1 + ipu + 1):
                    sum33 = sum33 + xz[midx, 1, it, ir]
        else:
            sum33 = 2.0 * EMPTY
    midx = max(mf, mf2 + 1)

    # Choose the largest stencil allowed (Fortran lines 381–405).
    iq = 2
    ip = 2
    shifted = False
    if sum2 > EMPTY:
        if sum1 < EMPTY_SUM1:
            k1 = k3 - 3
            k2 = k1 + 1
            k3 = k2 + 1
            l1 = l3 - 3
            l2 = l1 + 1
            l3 = l2 + 1
            shifted = True
        else:
            st[0] = mf
            st[1] = midx
            st[2] = l1
            st[3] = l2
            st[4] = l3
            st[5] = l4
            st[6] = k1
            st[7] = k2
            st[8] = k3
            st[9] = k4
            st[10] = ip
            st[11] = iq
            st[13] = 1
            _log(st, log_i, log_f, 5, 0, 0, 0, 0, 0, 0, xh, t6, r)
            return EMPTY_REGION
    if not shifted:
        if sum23 < EMPTY:
            ip = 3
        if sum33 < EMPTY:
            iq = 3
        if t6 >= t6list[1, 2] + XTOL:
            ip = 2
        if slr <= rho[2] + RHO_TOL:
            iq = 2
        if l3 == NR or k3 == NT:
            iq = 2
            ip = 2
    st[0] = mf
    st[2] = l1
    st[3] = l2
    st[4] = l3
    st[5] = l4
    st[6] = k1
    st[7] = k2
    st[8] = k3
    st[9] = k4
    st[10] = ip
    st[11] = iq
    st[1] = midx
    st[13] = 1

    # label 15: for each quantity, interpolate in X, then in T6 and rho (Fortran lines 407–476).
    esact = 0.0
    for iv in range(1, iorder + 1):

        # The table values of quantity iv (Fortran lines 408–419).
        for midx in range(mf, mf2 + 1):
            for ir in range(l1, l1 + iq + 1):
                for it in range(k1, k1 + ip + 1):
                    epl[midx, it, ir] = xz[midx, iv, it, ir]
        midx = max(mf, mf2 + 1)

        # The tables' Z must agree (Fortran lines 420–425).
        if zz[mg] != zz[mf] or zz[mh] != zz[mf]:
            st[1] = midx
            return ZTAB_MISMATCH
        if z != zz[mf]:
            st[1] = midx
            return Z_MISMATCH

        # A quadratic through the tables mf, mg, mh (Fortran lines 426–444).
        is_ = 0
        iw = 1
        for ir in range(l1, l1 + iq + 1):
            for it in range(k1, k1 + ip + 1):
                if mf2 == 1:
                    esk[it, ir] = epl[mf, it, ir]
                    continue
                esk[it, ir] = _quadeos06_nb(is_, iw, xh, epl[mf, it, ir], epl[mg, it, ir], epl[mh, it, ir],
                                            xx[mf], xx[mg], xx[mh], xx12, xx13, xx23, xx1sq, xx1pxx2)
                if esk[it, ir] > PROBLEM:
                    _log(st, log_i, log_f, 2, it, ir, l3, k3, iq, ip,
                         epl[mf, it, ir], epl[mf + 1, it, ir], epl[mf + 2, it, ir])
                is_ = 1
        # A second quadratic through mg, mh, mi, blended linearly (Fortran lines 446–465).
        if mi == mf2:
            is_ = 0
            iw = 1
            dixr = (xx[mh] - xh) * dfsx[mh]
            for ir in range(l1, l1 + iq + 1):
                for it in range(k1, k1 + ip + 1):
                    esk2[it, ir] = _quadeos06_nb(is_, iw, xh, epl[mg, it, ir], epl[mh, it, ir], epl[mi, it, ir],
                                                 xx[mg], xx[mh], xx[mi], xx12, xx13, xx23, xx1sq, xx1pxx2)
                    if esk[it, ir] > PROBLEM:
                        _log(st, log_i, log_f, 2, it, ir, l3, k3, iq, ip,
                             epl[mg, it, ir], epl[mg + 1, it, ir], epl[mg + 2, it, ir])
                    esk[it, ir] = esk[it, ir] * dixr + esk2[it, ir] * (1.0 - dixr)
                    is_ = 1

        # Interpolate in T6 and rho (overlapping quadratics on 4x4) (Fortran lines 467–475).
        esact = _t6rinteos06_nb(slr, slt, esk, rho, t6a, dfs, dfsr, h, q, l1, l2, l3, l4, k1, k2, k3, k4, ip, iq,
                                xx12, xx13, xx23, xx1sq, xx1pxx2)
        if esact > ESACT_MAX:
            st[1] = midx
            fs[0] = esact
            st[14] = 1
            return T6RINT_STOP
        eos[iv] = esact
    st[1] = midx
    if iorder >= 1:
        fs[0] = esact
        st[14] = 1

    # Unscale: P was tabulated as P/(T6 rho), E as E/T6; then c_V, or the radiation (Fortran lines 477–486).
    p0 = t6 * r
    eos[iri[1]] = eos[iri[1]] * p0
    eos[iri[2]] = eos[iri[2]] * t6
    tmass, moles, eground, fracz = _gmass06_nb(xh, z, frac, eion, anum, amas)
    fs[1] = moles
    st[15] = 1
    if irad == 1:
        _radsub06_nb(irad, t6, r, moles, tmass, eos, iri)
    else:
        eos[iri[5]] = eos[iri[5]] * moles * APROP / tmass
    return 0
