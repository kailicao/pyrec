"""Fill Numba's cache before a first run, in several processes at once: optional, for a new computer or a cleared
cache.

    python3 scripts/warmup.py [-j N] [SIGNATURES]
    python3 scripts/warmup.py record OUT NML1 NML2
    python3 scripts/warmup.py merge OUT IN [IN ...]

pyrec compiles each kernel the first time a run reaches it, one after another, and keeps it in Numba's cache
(NUMBA_CACHE_DIR, else Numba's default) for later runs. So a first run into an empty cache spends most of its time
compiling: about three minutes for the ZAMS sample case, against about 11 seconds once the cache is full. This script
compiles every kernel YREC's 51 test-suite cases use, from their recorded signatures, in N processes at once
(default: the cores this process may use), the kernels with the most signatures first. On 16 cores it takes about 82
seconds, set by the largest kernel (the envelope's integration loop, with its whole chain of callees), after which a
run loads its kernels instead of compiling them, with the same results. A run never needs it: Without it, the first
run compiles what it uses.

On main, fill the cache where the runs will find it (the same NUMBA_CACHE_DIR): The families' generated chains
(pyrec_oop.gen) write their sources inside the cache, and Numba names a source folder's cache by that folder's path, so
a filled cache copied or moved elsewhere compiles the chains again. legacy has no generated chains.

The signatures are scripts/warmup-signatures.pkl, recorded by `record` (one case, run as `python -m
pyrec_oop.control.main NML1 NML2` on main, `python -m pyrec.main NML1 NML2` on legacy, in this process, its compiled
kernels' signatures written at exit) and joined by `merge`. They hold Numba's types, so they serve the Numba version
they were recorded with (the file says which); with another, the kernels whose signatures no longer load or compile are
left to the first run, and the script says how many. Recorded again when the kernels' arguments change.
"""

import importlib
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "warmup-signatures.pkl"
sys.path.insert(0, str(HERE.parent))  # this repository's pyrec, when it is not installed
# The branch's package: pyrec_oop on main (its run pyrec_oop.control.main), pyrec on legacy (pyrec.main).
PKG = "pyrec_oop" if (HERE.parent / "pyrec_oop" / "control" / "main.py").exists() else "pyrec"
MAIN = "pyrec_oop.control.main" if PKG == "pyrec_oop" else "pyrec.main"


def _prefixes() -> tuple[str, ...]:
    return PKG, "_gen_"  # _gen_: the families' generated chains (pyrec_oop.gen), on the branch that has them


def _chains() -> None:
    """The families' generated chain modules, written (and put on sys.path) as a run writes them; nothing where the
    branch has no families."""
    try:
        families = importlib.import_module(f"{PKG}.families")
    except ImportError:
        return
    if hasattr(families, "chains"):
        families.chains()


def record(out: str, nml1: str, nml2: str) -> None:
    import atexit
    import runpy

    def dump():
        import numba
        from numba.core.registry import CPUDispatcher
        sigs = {}
        for name, mod in list(sys.modules.items()):
            if mod is None or not name.startswith(_prefixes()):
                continue
            for v in list(vars(mod).values()):
                if isinstance(v, CPUDispatcher) and v.signatures:
                    f = v.py_func
                    sigs.setdefault((f.__module__, f.__qualname__), set()).update(v.signatures)
        with open(out, "wb") as fh:
            pickle.dump({"numba": numba.__version__, "kernels": sigs}, fh)
        print(f"warmup record: {len(sigs)} kernels, {sum(map(len, sigs.values()))} signatures -> {out}",
              file=sys.stderr)

    atexit.register(dump)
    sys.argv = [MAIN, nml1, nml2]
    runpy.run_module(MAIN, run_name="__main__")


def merge(out: str, inputs: list[str]) -> None:
    versions, sigs = set(), {}
    for p in inputs:
        with open(p, "rb") as fh:
            d = pickle.load(fh)
        versions.add(d["numba"])
        for k, s in d["kernels"].items():
            sigs.setdefault(k, set()).update(s)
    if len(versions) != 1:
        sys.exit(f"warmup merge: recorded with several Numba versions ({', '.join(sorted(versions))})")
    with open(out, "wb") as fh:
        pickle.dump({"numba": versions.pop(), "kernels": {k: sorted(s, key=str) for k, s in sorted(sigs.items())}}, fh)
    print(f"warmup merge: {len(inputs)} files, {len(sigs)} kernels, {sum(map(len, sigs.values()))} signatures -> {out}")


def _work(items):
    importlib.import_module(PKG)  # SVML off, and accel's compile changes in place, before any kernel compiles
    importlib.import_module(f"{PKG}.accel")
    _chains()
    done, failed = [], 0
    for (modname, qual), sigs in items:
        t0 = time.time()
        try:
            mod = importlib.import_module(modname)
            disp = next((v for v in vars(mod).values() if getattr(v, "py_func", None) is not None
                         and v.py_func.__qualname__ == qual and hasattr(v, "compile")), None)
            if disp is None:
                failed += 1
                continue
            for sig in sigs:
                disp.compile(sig)
        except Exception:  # a kernel changed since the recording: the first run compiles it
            failed += 1
            continue
        done.append((time.time() - t0, f"{modname}.{qual}"))
    return done, failed


def compile_all(path: str, n: int) -> None:
    import numba
    try:
        with open(path, "rb") as fh:
            d = pickle.load(fh)
    except Exception as e:  # recorded with another Numba whose types do not load
        sys.exit(f"warmup: {path} does not load ({type(e).__name__}); nothing compiled, the first run compiles")
    if d["numba"] != numba.__version__:
        print(f"warmup: signatures recorded with Numba {d['numba']}, this is {numba.__version__}; trying them")
    items = sorted(d["kernels"].items(), key=lambda kv: (-len(kv[1]), kv[0]))
    n = max(1, min(n, len(items)))
    t = time.time()
    _chains()  # written once here, so that the processes do not write the same files at once
    with mp.get_context("spawn").Pool(n) as pool:
        parts = pool.map(_work, [items[i::n] for i in range(n)])
    times = sorted((x for done, _ in parts for x in done), reverse=True)
    failed = sum(f for _, f in parts)
    print("the slowest to compile, s:", ", ".join(f"{name} {secs:.1f}" for secs, name in times[:5]))
    print(f"warmup: {len(times)} of {len(items)} kernels compiled into "
          f"{os.environ.get('NUMBA_CACHE_DIR') or 'the default cache'} in {time.time() - t:.1f} s with {n} processes"
          + (f"; {failed} left to the first run" if failed else ""))


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["record"] and len(args) == 4:
        record(*args[1:])
    elif args[:1] == ["merge"] and len(args) >= 3:
        merge(args[1], args[2:])
    elif args[:1] not in (["record"], ["merge"]):
        n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        if args[:1] == ["-j"]:
            n, args = int(args[1]), args[2:]
        compile_all(args[0] if args else str(DEFAULT), n)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
