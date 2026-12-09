"""Unit tests of the envelope chain's small utilities, on the recordings of tests/test_envelope.py.

Functions
---------
test_opac_ok : qenv._opac_ok against getopac.fast_path, on a grid of log T and Z around a recorded call.
test_eqstat_k : eqstat._eqstat_k against eqstat.eqstat (plain dispatch, eqstat2's kernel), on recorded calls.
test_hra_nb : hra._hra_nb against the f2py-isolated Fortran HRA, on a grid of optical depths.
test_tpgrad_cubic, test_tpgrad_derivs : tpgrad.py's utilities against tpgrad.f's lines (with the Fortran-lines
    harness of tests/test_opacity_util.py).
test_surfbc_plane : surfbc.py's plane fit against surfbc.f lines 237–262.

Each compares to the last bit. The routine-level tests (every recorded call through the chain, against the Fortran)
are in tests/test_envelope.py.

    python -m pytest tests/test_env_util.py

"""

import numpy as np

import test_envelope as te
import record_calls as rc
from pyrec.support import accel

NGRID = 601          # log T points of the fast-path grid
TL_RANGE = (3.0, 9.5)  # log T (K) of the grid, past both ends of the opacity tables
NCALLS = 40          # recorded qenv calls for the EOS test
TAUS = np.logspace(-6.0, 2.0, 81)  # optical depths for hra


def _set_from(name, i=0):
    """The module state of recorded call i of `name` set in the translated modules (tables included); returns the
    dump."""
    d = te.fill(te.load(te.dumps_of(name)[i]), name)
    te.ext_of(name)
    rc.set_pyrec(d)
    return d


def check_opac_ok():
    """{(log T, Z, table read): (kernel's answer, fast_path's)} where they differ."""
    from pyrec._translated.opacity import condopacp, getopac
    from pyrec._translated.atmosphere import qenv
    d = _set_from("qenv")
    x, z = float(d["in__x"]), float(d["in__z"])
    bad = {}
    for read in (False, True):
        if read:
            te.prime_condopacp()
        else:
            condopacp.krun = -1
        op = qenv.opac_args()
        for zz in (z, z * 1.001, 0.11, 0.13):
            for tl in np.linspace(*TL_RANGE, NGRID):
                a = bool(qenv._opac_ok(float(tl), x, zz, op))
                b = bool(getopac.fast_path(0.0, float(tl), x, zz))
                if a != b:
                    bad[(float(tl), zz, read)] = (a, b)
    return bad


def check_eqstat_k():
    """[(call, what differs)] between eqstat._eqstat_k and eqstat.eqstat on the first NCALLS recorded qenv calls
    (each from its recorded state, eqsaha's SAVE'd guess the same for both)."""
    from pyrec._translated.eos import eqsaha, eqstat
    bad = []
    te.reset_state()
    for i in range(min(NCALLS, len(te.dumps_of("qenv")))):
        d = _set_from("qenv", i)
        y = d["in__y"]                                # the dump's arrays start at the Fortran's index 1
        tl, pl, x, z = float(y[1]), float(d["in__x0"]), float(d["in__x"]), float(d["in__z"])
        ksaha = int(d["in__ksaha"])
        sv = eqsaha.sv.copy()
        ist = np.zeros(eqstat.EIST, dtype=np.int64)
        eqstat.eos_in(ist)
        r = np.zeros(32)
        f1 = np.zeros(4)
        # The EOS family's arguments: the context, the data, the guess, the composition.
        ea = (eqstat.eos_args(), eqstat.eos_args(), eqsaha.sv, np.zeros(16))
        stop = eqstat._eqstat_k(tl, pl, x, z, f1, True, False, ksaha, 0.0, 0.0, 0.0, 0.0, ea, ist, r)
        eqsaha.sv[...] = sv
        f2 = np.zeros(4)
        v = eqstat.eqstat(tl, 0.0, pl, 0.0, 0.0, 0.0, x, z, 0.0, 0.0, 0.0, f2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, False, ksaha)
        if stop:
            bad.append((i, "the kernel stopped (a message or a status)"))
            continue
        got = r[:22].copy()
        want = np.array([float(t) for t in v])
        if not np.array_equal(got, want):
            bad.append((i, f"values {np.flatnonzero(got != want).tolist()}"))
        if not np.array_equal(f1, f2):
            bad.append((i, "fxion"))
    return bad


def check_hra_nb():
    """The optical depths where hra._hra_nb and the Fortran HRA differ."""
    from pyrec._translated.atmosphere import hra
    ext = te.ext_of("hra")
    return [float(t) for t in TAUS if hra._hra_nb(float(t)) != float(ext.hra(float(t))[0])]      # f2py: (HRA, TAU)


try:
    import pytest
    skip = pytest.mark.skipif(not te.have_dumps() or not accel.HAVE_NUMBA,
                              reason="no recordings in build/record/g2/dumps, or no Numba")

    @skip
    def test_opac_ok():
        bad = check_opac_ok()
        assert not bad, list(bad.items())[:5]

    @skip
    def test_eqstat_k():
        bad = check_eqstat_k()
        assert not bad, bad[:5]

    @skip
    def test_hra_nb():
        bad = check_hra_nb()
        assert not bad, bad[:5]
except ImportError:  # run as a script without pytest
    pass


# --- Group 2's utilities against the Fortran lines they translate ---------------------------------------------------

def _util_tests():
    """The tests of tpgrad's and surfbc's utilities (defined here so that the harness is imported only with pytest)."""
    import shutil
    import pytest
    import test_opacity_util as tu
    from pyrec._translated.atmosphere import surfbc as surfbc_m
    from pyrec._translated.convection import tpgrad as tpgrad_m

    needs = pytest.mark.skipif(shutil.which("gfortran") is None, reason="gfortran not found")
    tpgrad_head = (11, 75)  # tpgrad.f: USE PUALPHA_MOD ... SAVE.
    surfbc_head = (13, 81)  # surfbc.f: USE DIMENSIONS_MOD ... SAVE.
    n_rows = 2000

    @needs
    def test_tpgrad_cubic():
        """tpgrad_cubic against tpgrad.f lines 169–180 (with the GOTO 30 caught after them): small and large A3."""
        rng = np.random.default_rng(20261115 + 20)
        rows = []
        for k in range(n_rows):
            phi2 = 10.0 ** rng.uniform(-4.0, 8.0)
            phiphi = 1.0 / (1.0 + rng.uniform(0.05, 2.0) * phi2)
            rows.append([10.0 ** rng.uniform(-5.0, 4.0), phi2, phiphi, 1.0 / 3.0])
        args = {n: ("REAL*8", "") for n in ("A1", "PHI2", "PHIPHI", "V", "A3", "VP", "CONVR")}
        post = "\n".join(["      CONVR = 0.0D0", "      GOTO 31", "   30 CONVR = 1.0D0", "   31 CONTINUE"])
        fort = tu.fortran("tpgrad.f", tpgrad_head, [(169, 180)], args, ["A1", "PHI2", "PHIPHI", "CC13"],
                          ["V", "A3", "VP", "CONVR"], rows, extra="      REAL*8 CONVR", post=post)
        plain, numba = tu._sides(tpgrad_m.tpgrad_cubic, rows)
        tu._check(fort, plain, numba)

    @needs
    def test_tpgrad_derivs():
        """tpgrad_derivs against tpgrad.f lines 206–235, on random convective points, spotted (S < 1) or not."""
        rng = np.random.default_rng(20261115 + 21)
        names = ["QAT", "QAP", "DELA", "QOD", "QDT", "QOT", "QDP", "DELR", "DELDEL", "CMIXL2", "PHI2", "PHIPHI",
                 "QCPT", "QCPP", "QDTT", "QDTP", "A1", "A3", "V", "VP", "DDEL", "DEL", "SPFAC", "DSPFT"]
        rows = []
        for _ in range(n_rows):
            r = list(rng.uniform(-2.0, 2.0, len(names)))
            r[2], r[7], r[8] = rng.uniform(0.1, 0.4), rng.uniform(0.4, 10.0), rng.uniform(1e-6, 5.0)
            r[4] = -rng.uniform(0.5, 2.0)  # QDT = -delta
            r[16], r[17], r[18], r[19] = 10.0 ** rng.uniform(-3.0, 3.0, 4)
            r[21] = rng.uniform(0.1, 0.6)
            r[22], r[23] = (1.0, 0.0) if rng.uniform() < 0.25 else (rng.uniform(0.5, 1.0), rng.uniform(-0.5, 0.5))
            rows.append(r)
        args = {n: ("REAL*8", "") for n in names if n != "CMIXL2"}
        args.update({n: ("REAL*8", "") for n in ("QACT", "QACP", "QACR")})
        fort = tu.fortran("tpgrad.f", tpgrad_head, [(206, 235)], args, names, ["QACT", "QACP", "QACR"], rows)
        plain, numba = tu._sides(tpgrad_m.tpgrad_derivs, rows)
        tu._check(fort, plain, numba)

    @needs
    def test_surfbc_plane():
        """surfbc_plane against surfbc.f lines 237–262, on non-degenerate triangles (the degenerate ones stop)."""
        rng = np.random.default_rng(20261115 + 22)
        rows = []
        for _ in range(n_rows):
            ts = 4.5 + rng.uniform(-0.2, 0.2, 3)
            ps = 7.0 + rng.uniform(-1.0, 1.0, 3)
            rows.append([ps, ts, 10.8 + rng.uniform(-0.1, 0.1, 3), 3.76 + rng.uniform(-0.01, 0.01, 3),
                         rng.uniform(-0.1, 0.1, 3)])
        args = {n: ("REAL*8", d) for n, d in (("PS", "3"), ("TS", "3"), ("RS", "3"), ("TRIT", "3"), ("TRIL", "3"),
                                              ("CFENV", "9"))}
        fort = tu.fortran("surfbc.f", surfbc_head, [(237, 262)], args, ["PS", "TS", "RS", "TRIT", "TRIL"],
                          ["CFENV"], rows)
        out = []
        for r in rows:
            cf = np.zeros(10)
            assert surfbc_m.surfbc_plane(*[tu._p(a) for a in r], cf) == 0
            out.append(cf[1:])
        out = np.array(out)
        tu._check(fort, out, out)  # plain only: surfbc runs once or twice a model, as plain Python

    return test_tpgrad_cubic, test_tpgrad_derivs, test_surfbc_plane


try:
    test_tpgrad_cubic, test_tpgrad_derivs, test_surfbc_plane = _util_tests()
except ImportError:  # run as a script without pytest
    pass


if __name__ == "__main__":
    print("opac_ok:", check_opac_ok() or "agrees")
    print("eqstat_k:", check_eqstat_k() or "agrees")
    print("hra_nb:", check_hra_nb() or "agrees")
