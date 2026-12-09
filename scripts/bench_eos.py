"""Micro-benchmark of the OPAL 2006 EOS kernels against gfortran's -O3 code, warm, on the recorded calls.

Not a translation of a Fortran file. Each kernel is called from a compiled Numba loop over the recorded inputs (no
Python between calls), and the Fortran routines from tests/test_eos06.py's driver (build/bench/bench, linked to the
-O3 objects of build/f2py/obj), on the same inputs and module state. Each timing is the best of several repeats,
since the machine may be shared. A checksum of the results (the driver's CHK) is compared, so that both sides did
the same work.

    python scripts/bench_eos.py [--repeat N] [--kinds 1,2,3]

Kinds: 1 esac06 (1,503 calls, ten models); 2 oeqos06 (378 calls, ten models); 3 oeqos06 then eqbound06 (every call
of model 150); 4 eqstat2's kernel, compiled end to end, on model 23's first N_EQ2 calls in order (build/record/eos2seq),
with the module state of the model's first call, against EQSTAT2 called by a driver of its own (BENCH_EQ2_F, below,
in build/bench/; the module state written by pyrec and read by the driver).
"""

import argparse
import os
import sys
import time

import numba
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))

import test_eos06 as T  # noqa: E402
from pyrec._translated.eos import aeos06_mod, eos06misc_mod  # noqa: E402
from pyrec._translated.eos import esac06 as esac06_mod  # noqa: E402
from pyrec._translated.eos.eqbound06 import _eqbound06_nb  # noqa: E402
from pyrec._translated.eos.eqstat2 import _eqstat2_k  # noqa: E402
from pyrec._translated.eos.esac06 import _esac06_nb, _esac06_s  # noqa: E402
from pyrec._translated.eos.oeqos06 import _oeqos06_s  # noqa: E402

LABELS = {1: "esac06 (10 models)", 2: "oeqos06 (10 models)", 3: "oeqos06 + eqbound06 (model 150)",
          4: "eqstat2 kernel (model 23, in order)"}
N_EQ2 = 3000  # eqstat2 calls of model 23 timed (of 8,963)


@numba.njit
def _loop_esac06(a: np.ndarray, nrep: int, s) -> float:
    """esac06's kernel through its structure (_esac06_s) on each row of a (xh, t6, r, iorder, irad), nrep times; the
    sum of eos[1]."""
    chk = 0.0
    for _ in range(nrep):
        for i in range(a.shape[0]):
            s.sti[12] = 0
            _esac06_s(a[i, 0], a[i, 1], a[i, 2], int(a[i, 3]), int(a[i, 4]), s)
            chk += s.eos[1]
    return chk


@numba.njit
def _loop_esac06_direct(a: np.ndarray, nrep: int, xz: np.ndarray, t6list: np.ndarray, t6a: np.ndarray,
                        rho: np.ndarray, dfs: np.ndarray, dfsr: np.ndarray, dfsx: np.ndarray, xa: np.ndarray,
                        esk: np.ndarray, esk2: np.ndarray, epl: np.ndarray, xx: np.ndarray, eos: np.ndarray,
                        q: np.ndarray, h: np.ndarray, zz: np.ndarray, iri: np.ndarray, xx12: np.ndarray,
                        xx13: np.ndarray, xx23: np.ndarray, xx1sq: np.ndarray, xx1pxx2: np.ndarray, frac: np.ndarray,
                        eion: np.ndarray, anum: np.ndarray, amas: np.ndarray, st: np.ndarray, fs: np.ndarray,
                        log_i: np.ndarray, log_f: np.ndarray) -> float:
    """esac06's kernel called with the arrays themselves, as rhoofp06's and oeqos06's kernels call it; as above."""
    chk = 0.0
    for _ in range(nrep):
        for i in range(a.shape[0]):
            st[12] = 0
            _esac06_nb(a[i, 0], a[i, 1], a[i, 2], int(a[i, 3]), int(a[i, 4]), xz, t6list, t6a, rho, dfs, dfsr, dfsx,
                       xa, esk, esk2, epl, xx, eos, q, h, zz, iri, xx12, xx13, xx23, xx1sq, xx1pxx2, frac, eion,
                       anum, amas, st, fs, log_i, log_f)
            chk += eos[1]
    return chk


@numba.njit
def _loop_oeqos06(a: np.ndarray, nrep: int, kind: int, s, rho: np.ndarray, t6a: np.ndarray, nta: np.ndarray,
                  nra: np.ndarray) -> float:
    """oeqos06's kernel (and eqbound06's, kind 3) on each row of a (t10, p10, xc, z, t, dl), nrep times; the sum of
    d10 (and fac)."""
    chk = 0.0
    for _ in range(nrep):
        for i in range(a.shape[0]):
            s.sti[12] = 0
            r = _oeqos06_s(a[i, 0], a[i, 1], a[i, 2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, s)
            chk += r[3]
            if kind == 3:
                # eqbound06 reads ESAC06's last k3 and l2 (st[8], st[3]), as the module scalars after finish().
                fac, ltab, lramp = _eqbound06_nb(a[i, 4], a[i, 5], 0.0, False, False, rho, t6a, nta, nra,
                                                 s.sti[8], s.sti[3])
                chk += fac
    return chk


@numba.njit
def _loop_eqstat2(a: np.ndarray, nrep: int, sc: np.ndarray, fl: np.ndarray, fxion: np.ndarray, es, gs) -> float:
    """eqstat2's kernel on each row of a (its 29 arguments but fxion, in order; booleans and KSAHA as floats), nrep
    times, with the module scalars sc (cln ... zzdh) and flags fl (ldifz, lscv, lopale06, ldh); scveos_mod's
    stencil and ESAC06's k3, l2 carried from call to call as the wrapper does. The sum of d."""
    chk = 0.0
    idtscv = 0
    idp = 0
    for _ in range(nrep):
        for i in range(a.shape[0]):
            v = a[i]
            r = _eqstat2_k(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], fxion, v[11], v[12],
                           v[13], v[14], v[15], v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23], v[24],
                           v[25] != 0.0, v[26] != 0.0, int(v[27]), sc[0], sc[1], sc[2], sc[3], sc[4], sc[5],
                           fl[0], fl[1], fl[2], fl[3], sc[6], sc[7], sc[8], sc[9], sc[10], sc[11], sc[12],
                           sc[13], sc[14], idtscv, idp, es.sti[8], es.sti[3], es, gs)
            idtscv = r[22]
            idp = r[23]
            chk += r[3]
    return chk


BENCH_EQ2_F = """\
!    bencheq2.f: generated by pyrec's scripts/bench_eos.py. Times YREC's EQSTAT2 (linked from the -O3 objects) on
!    calls recorded from the solar run: the OPAL tables read by SETEOS06, the other module state read from a file
!    pyrec wrote, then each call made NREP times in order.
      PROGRAM BENCHEQ2
      USE IOUNITS_MOD
      USE CONSTANTS_MOD
      USE COMP_MOD
      USE NMLPAR_MOD
      USE SCVEOS_MOD
      USE CCR_MOD
      USE DEBHU_MOD
      IMPLICIT NONE
      INTEGER*4 N, NREP, I, K, KSAHA, LF(4)
      INTEGER*8 C0, C1, RATE
      REAL*8, ALLOCATABLE :: A(:,:)
      REAL*8 V(28), FXION(3), CHK, SC(15)
      LOGICAL*4 LDERIV, LATMO
      CHARACTER*512 FN
      CALL GET_COMMAND_ARGUMENT(1, FN)
      IOPALE = 49
      ISHORT = 6
      OPEN(IOPALE, FILE=TRIM(FN), STATUS='OLD')
      CALL SETEOS06
      CALL GET_COMMAND_ARGUMENT(2, FN)
      OPEN(10, FILE=TRIM(FN), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD')
      READ(10) N, NREP, LF
      READ(10) SC
      CLN = SC(1)
      CA3 = SC(2)
      CGAS = SC(3)
      CMKH = SC(4)
      CLNI = SC(5)
      TSCUT = SC(6)
      ETADH0 = SC(7)
      ETADH1 = SC(8)
      XENV = SC(9)
      ZENV = SC(10)
      AMUENV = SC(11)
      CDH = SC(12)
      XXDH = SC(13)
      YYDH = SC(14)
      ZZDH = SC(15)
      LDIFZ = LF(1) .NE. 0
      LSCV = LF(2) .NE. 0
      LOPALE06 = LF(3) .NE. 0
      LDH = LF(4) .NE. 0
      READ(10) FXENV, TLOGX, TABLEX, TABLEY, SMIX, TABLEZ, TABLENV, NPTSX, IDTSCV, IDP, DVAL, ETAT8, DTABLE,
     &         IDEN, ZDH, DHNUE
      ALLOCATE(A(28, N))
      READ(10) A
      CLOSE(10)
      CHK = 0D0
      FXION = 0D0
      CALL SYSTEM_CLOCK(C0, RATE)
      DO K = 1, NREP
      DO I = 1, N
         V = A(:, I)
         LDERIV = V(26) .NE. 0D0
         LATMO = V(27) .NE. 0D0
         KSAHA = NINT(V(28))
         CALL EQSTAT2(V(1), V(2), V(3), V(4), V(5), V(6), V(7), V(8), V(9), V(10), V(11), FXION, V(12), V(13),
     &                V(14), V(15), V(16), V(17), V(18), V(19), V(20), V(21), V(22), V(23), V(24), V(25), LDERIV,
     &                LATMO, KSAHA)
         CHK = CHK + V(6)
      ENDDO
      ENDDO
      CALL SYSTEM_CLOCK(C1)
      WRITE(*, '(ES14.6, 1X, ES24.16)') DBLE(C1 - C0) / DBLE(RATE) / DBLE(N) / DBLE(NREP), CHK
      END PROGRAM BENCHEQ2
"""


def eqstat2_fortran(a: np.ndarray, nrep: int) -> tuple[float, float]:
    """Seconds a call of the Fortran EQSTAT2 on the rows a, with the translated modules' state (set by eqstat2_inputs),
    and the driver's checksum."""
    import subprocess
    from pyrec._translated.eos import ccr_mod, debhu_mod, scveos_mod
    from pyrec._translated.convection import comp_mod
    from pyrec._translated.io import constants_mod, nmlpar_mod
    w = os.path.join(T.BUILD, "bench")
    exe = os.path.join(w, "bencheq2")
    if not os.path.isfile(exe):
        open(os.path.join(w, "bencheq2.f"), "w").write(BENCH_EQ2_F)
        obj = os.path.join(T.BUILD, "f2py", "obj")
        subprocess.run(["gfortran", "-O3", "-ffixed-line-length-132", f"-I{obj}", "bencheq2.f", f"-L{obj}",
                        "-lyrec", "-o", "bencheq2"], cwd=w, check=True)
    c, nml, cmp, dh, sv, cc = constants_mod, nmlpar_mod, comp_mod, debhu_mod, scveos_mod, ccr_mod
    sc = [c.cln, c.ca3, c.cgas, c.cmkh, c.clni, nml.tscut, nml.etadh0, nml.etadh1, cmp.xenv, cmp.zenv,
          cmp.amuenv, dh.cdh, dh.xxdh, dh.yydh, dh.zzdh]
    path = os.path.join(w, "inputs4.bin")
    with open(path, "wb") as f:
        np.array([len(a), nrep, nml.ldifz, nml.lscv, nml.lopale06, nml.ldh], dtype="<i4").tofile(f)
        np.array(sc, dtype="<f8").tofile(f)
        for v, dt in ((cmp.fxenv, "<f8"), (sv.tlogx, "<f8"), (sv.tablex, "<f8"), (sv.tabley, "<f8"),
                      (sv.smix, "<f8"), (sv.tablez, "<f8"), (sv.tablenv, "<f8"), (sv.nptsx, "<i4"),
                      (np.array(sv.idtscv), "<i4"), (np.array(sv.idp), "<i4"), (cc.dval, "<f8"),
                      (cc.etat8, "<f8"), (cc.dtable, "<f8"), (cc.iden, "<i4"), (dh.zdh, "<f8"), (dh.dhnue, "<f8")):
            u = T.rc.unpad(v) if np.ndim(v) else v
            np.asfortranarray(np.asarray(u).astype(dt)).ravel(order="F").tofile(f)
        np.asfortranarray(a.T).ravel(order="F").astype("<f8").tofile(f)   # A(28, N): each call's 28 together
    out = subprocess.run([exe, T.EOSFILE, path], cwd=w, capture_output=True, text=True, check=True).stdout.split()
    return float(out[-2]), float(out[-1])


def eqstat2_inputs() -> tuple:
    """Rows of eqstat2's arguments for kind 4, the module state set from model 23's first call."""
    import test_eqstat as Q
    files = [f for f in Q.dumps_of("eqstat2", Q.SEQ) if "_m00023_" in f][:N_EQ2]
    d0 = T.load(files[0])
    T.set_state({**{f"in__{k}": v for k, v in Q.lean_inputs(files[0]).items()}, **d0})
    args, _ = Q.arg_names("eqstat2")
    rows = []
    for f in files:
        d = T.load(f)
        rows.append([float(d[f"in__{k}"]) for k in args if k != "fxion"])
    return np.array(rows)


def eqstat2_time(a: np.ndarray, nrep: int) -> tuple[float, float]:
    """Seconds a call of eqstat2's kernel loop, and its checksum."""
    from pyrec._translated.convection import comp_mod
    from pyrec._translated.io import constants_mod, nmlpar_mod
    from pyrec._translated.eos import debhu_mod, eqsaha
    from pyrec._translated.eos import eqstat2 as eq2
    c, nml, cmp, dh = constants_mod, nmlpar_mod, comp_mod, debhu_mod
    sc = np.array([c.cln, c.ca3, c.cgas, c.cmkh, c.clni, nml.tscut, nml.etadh0, nml.etadh1, cmp.xenv, cmp.zenv,
                   cmp.amuenv, dh.cdh, dh.xxdh, dh.yydh, dh.zzdh], dtype=float)
    fl = np.array([nml.ldifz, nml.lscv, nml.lopale06, nml.ldh])
    eqsaha.sv[:] = (0.1, 0.0, 0.0)
    t0 = time.perf_counter()
    chk = _loop_eqstat2(a, nrep, sc, fl, np.zeros(4), esac06_mod.eos_tuple(), eq2.eq2_tuple())
    return (time.perf_counter() - t0) / nrep / len(a), chk


def numba_time(kind: int, rows: list, nrep: int, direct: bool = False) -> tuple[float, float]:
    """Seconds a call of the kernel loop, and its checksum (kind 1: through the structure, or direct)."""
    a = np.zeros((len(rows), 8))
    for i, r in enumerate(rows):
        a[i, :len(r)] = r
    s = esac06_mod.eos_tuple()  # the named tuple, as the translated callers pass it
    t0 = time.perf_counter()
    if kind == 1 and direct:
        chk = _loop_esac06_direct(a, nrep, *esac06_mod.eos_arrays())
    elif kind == 1:
        chk = _loop_esac06(a, nrep, s)
    else:
        m = eos06misc_mod
        chk = _loop_oeqos06(a, nrep, kind, s, aeos06_mod.rho, aeos06_mod.t6a, m.nta, m.nra)
    return (time.perf_counter() - t0) / nrep / len(rows), chk


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repeat", type=int, default=5, help="repeats; the best is kept")
    p.add_argument("--kinds", default="1,2,3")
    p.add_argument("--no-fortran", action="store_true")
    a = p.parse_args()
    for kind in (int(k) for k in a.kinds.split(",")):
        if kind == 4:
            rows = eqstat2_inputs()
            tf, cf = (None, None) if a.no_fortran else min(eqstat2_fortran(rows, 20) for _ in range(a.repeat))
            eqstat2_time(rows, 1)
            tn, cn = min(eqstat2_time(rows, 20) for _ in range(a.repeat))
            ratio = f"{tn / tf:5.2f}" if tf else "  -  "
            tfs = f"{tf * 1e6:7.3f}" if tf else "   -   "
            print(f"{LABELS[kind]:34s} {len(rows):5d} calls: Fortran {tfs} us, Numba kernel {tn * 1e6:7.3f} us, "
                  f"ratio {ratio}; checksums {cf!r} {cn!r}", flush=True)
            continue
        rows, comp, d = T._inputs(kind)
        T.set_state(d)
        nrep = max(1, 300000 // len(rows))
        tf = None
        if not a.no_fortran:
            tf = min(T.bench_fortran(kind, rows, comp, nrep) for _ in range(a.repeat))
        T.set_state(d)
        numba_time(kind, rows, 1)                                   # compile or load
        tn = min(numba_time(kind, rows, nrep)[0] for _ in range(a.repeat))
        ratio = f"{tn / tf:5.2f}" if tf else "  -  "
        tfs = f"{tf * 1e6:7.3f}" if tf else "   -   "
        print(f"{LABELS[kind]:34s} {len(rows):5d} calls: Fortran {tfs} us, Numba kernel {tn * 1e6:7.3f} us, "
              f"ratio {ratio}", flush=True)
        if kind == 1:
            numba_time(kind, rows, 1, True)
            tn = min(numba_time(kind, rows, nrep, True)[0] for _ in range(a.repeat))
            ratio = f"{tn / tf:5.2f}" if tf else "  -  "
            print(f"{'esac06, arrays passed directly':34s} {len(rows):5d} calls: Fortran {tfs} us, Numba kernel "
                  f"{tn * 1e6:7.3f} us, ratio {ratio}", flush=True)


if __name__ == "__main__":
    main()
