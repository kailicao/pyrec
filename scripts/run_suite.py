"""Run pyrec's test suite with every test file in a process of its own, several files at once, and resume a run cut off.

The test files cannot share one process: test_envelope.py and test_structure.py subclass and reassign
record_calls.Sandbox at import, so that files run together fail on each other's sandboxes (tests/conftest.py). This
script runs each file as `python -m pytest -q -p no:cacheprovider FILE`, N files at once, the longest first, so that
the suite takes about as long as its longest file when N is large enough.

    python3 ../pyrec/scripts/run_suite.py -j <cores>                       # the full suite: every tests/test_*.py
    python3 ../pyrec/scripts/run_suite.py --quick -j <cores>               # the quick tests (PYREC_QUICK=1)
    python3 ../pyrec/scripts/run_suite.py --quick -j 2 test_npyio test_eos_util
    python3 ../pyrec/scripts/run_suite.py -j 8 --out suite-coefft -- -x -k coefft  # pytest's arguments after --

Run it from build/ in the project folder, as above, or from a folder under it with the path to scripts/ changed, as
the tests always run in a working folder (a Fortran routine writing to a unit no one opened writes fort.N there); the
environment (PYREC_QUICK, PYREC_PLAIN, NUMBA_CACHE_DIR, PYTHONPATH, ...) passes through to every file, with the
repository's root put first on PYTHONPATH (so that pyrec imports from a fresh clone). Each file runs on one thread:
OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, and NUMBA_NUM_THREADS are set to 1 unless already set.

Logs: one per file, `<out>/<file>.log` (pytest's output, then a line `[run_suite] exit=… seconds=… peak_mb=…`),
written as the file finishes (a file in progress writes `<file>.log.part`, renamed when it ends), so a run cut off
loses only the files in progress. Rerun with the same --out to resume: every file whose log records a finished
result (pytest's summary line: passed, failed, skipped, or no tests) is skipped and said so, and its earlier result
counts in the summary; --fresh ignores the old logs. One summary line per file (passed, failed, skipped, seconds,
peak memory where /usr/bin/time exists), then the totals; the exit status is 1 if any file failed.

Options:
    --quick      the quick tests: each file in the quick tier (PYREC_QUICK=1; tests/conftest.py)
    -j N         files at once (default: SLURM_CPUS_ON_NODE if set, else the CPU count)
    --out DIR    the run folder for the logs (default: suite-logs/ in the working folder)
    --fresh      run every file again, ignoring the logs already in DIR
    files        test files by name (test_eos06, test_eos06.py, or a path); default: every tests/test_*.py
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TESTS = REPO / "tests"
TIME = "/usr/bin/time"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")

# Seconds per file in the full suite on an empty cache of Nov 19, 2026 (a busy machine): the order the files start
# in, longest first. A file not listed starts last.
SECONDS = {
    "test_envelope": 1119, "test_eqstat": 721, "test_opacity": 355, "test_eos06": 178, "test_evolution": 113,
    "test_structure": 112, "test_step": 93, "test_setup_io": 39, "test_atmconv": 19, "test_evolution_util": 13,
    "test_eos_family": 13, "test_output_util": 11, "test_env_util": 11, "test_netcomp": 5, "test_structure_util": 4,
    "test_npyio": 3, "test_eos_util": 2, "test_opacity_util": 2, "test_numerics": 1, "test_framework": 1,
}

# pytest's last line: "12 passed, 3 skipped in 4.56s (0:00:04)", with or without the "=" bars of a verbose run.
SUMMARY = re.compile(r"^=*\s*((?:\d+ (?:passed|failed|skipped|errors?|deselected|xfailed|xpassed|warnings?)"
                     r"(?:, )?)+|no tests ran) in [\d.]+s(?: \([\d:]+\))?\s*=*$")
COUNT = re.compile(r"(\d+) (passed|failed|skipped|errors?)")
FOOTER = re.compile(r"^\[run_suite\] exit=(-?\d+) seconds=([\d.]+) peak_mb=(\S+)$")

print_lock = threading.Lock()


def finished(log: Path) -> dict | None:
    """The result a file's log records, or None if the log is missing or holds no pytest summary line.

    Returns
    -------
    dict or None
        passed, failed, skipped (ints; errors count as failed), seconds (float), peak (str), rc (int).

    """
    if not log.is_file():
        return None
    lines = log.read_text(errors="replace").splitlines()
    summary = next((ln for ln in reversed(lines) if SUMMARY.match(ln.strip())), None)
    if summary is None:
        return None
    res = {"passed": 0, "failed": 0, "skipped": 0, "seconds": 0.0, "peak": "?", "rc": 0}
    for n, kind in COUNT.findall(summary):
        res["failed" if kind.startswith("error") else kind] += int(n)
    foot = next((FOOTER.match(ln) for ln in reversed(lines) if FOOTER.match(ln)), None)
    if foot:
        res["rc"], res["seconds"], res["peak"] = int(foot.group(1)), float(foot.group(2)), foot.group(3)
    elif res["failed"]:
        res["rc"] = 1
    return res


def line(name: str, res: dict, note: str = "") -> str:
    """One summary line for a file."""
    state = "FAILED" if res["failed"] or res["rc"] not in (0, 5) else "ok"
    peak = f"{int(res['peak']) / 1024:.2f} GB" if res["peak"].isdigit() else "peak ?"
    return (f"{state:6s} {name:24s} {res['passed']:4d} passed {res['failed']:3d} failed {res['skipped']:3d} skipped "
            f"{res['seconds']:8.1f} s  {peak}{note}")


def run_one(path: Path, out: Path, pytest_args: list[str], env: dict) -> dict:
    """Run one test file in its own process; its log is renamed from .part to .log when it ends."""
    name = path.stem
    part, log, tf = out / f"{name}.log.part", out / f"{name}.log", out / f"{name}.time.part"
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path), *pytest_args]
    if os.access(TIME, os.X_OK):
        cmd = [TIME, "-f", "%M", "-o", str(tf), *cmd]
    t0 = time.time()
    with open(part, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    seconds = time.time() - t0
    peak = "?"
    if tf.is_file():
        digits = re.findall(r"^\d+$", tf.read_text(), re.M)
        peak = str(int(digits[-1]) // 1024) if digits else "?"
        tf.unlink()
    with open(part, "a") as f:
        f.write(f"\n[run_suite] exit={rc} seconds={seconds:.1f} peak_mb={peak}\n")
    os.replace(part, log)
    res = finished(log) or {"passed": 0, "failed": 0, "skipped": 0, "seconds": seconds, "peak": peak, "rc": rc}
    if rc not in (0, 5) and not res["failed"]:
        res["failed"] = 1     # pytest stopped without a summary of failures (an import error, a crash)
    res["rc"] = rc
    with print_lock:
        print(line(name, res), flush=True)
    return res


def resolve(names: list[str]) -> list[Path]:
    """The test files named (stem, file name, or path), or every tests/test_*.py."""
    if not names:
        return sorted(TESTS.glob("test_*.py"))
    paths = []
    for n in names:
        p = Path(n)
        name = n if n.endswith(".py") else n + ".py"
        for q in (p, REPO / n, TESTS / Path(name).name):  # as given, from the repository, or a bare name
            if q.is_file():
                p = q
                break
        if not p.is_file():
            sys.exit(f"run_suite.py: no test file {n}")
        paths.append(p.resolve())
    return paths


def main() -> int:
    argv = sys.argv[1:]
    pytest_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, pytest_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    default_j = int(os.environ.get("SLURM_CPUS_ON_NODE") or os.cpu_count() or 1)
    ap.add_argument("-j", type=int, default=default_j, help=f"files at once (default {default_j})")
    ap.add_argument("--out", default="suite-logs", help="the run folder for the logs (default suite-logs/)")
    ap.add_argument("--quick", action="store_true", help="the quick tests (PYREC_QUICK=1)")
    ap.add_argument("--fresh", action="store_true", help="ignore the logs already in the run folder")
    ap.add_argument("files", nargs="*", help="test files (default: every tests/test_*.py)")
    a = ap.parse_args(argv)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(resolve(a.files), key=lambda p: (-SECONDS.get(p.stem, 0), p.stem))
    env = dict(os.environ)
    for v in THREAD_VARS:
        env.setdefault(v, "1")
    env["PYTHONPATH"] = os.pathsep.join([str(REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    if a.quick:
        env["PYREC_QUICK"] = "1"

    results, todo = {}, []
    for p in files:
        res = None if a.fresh else finished(out / f"{p.stem}.log")
        if res is None:
            todo.append(p)
        else:
            results[p.stem] = res
    quick = env.get("PYREC_QUICK", "").strip() not in ("", "0")
    print(f"run_suite: {len(files)} files, {len(todo)} to run, {a.j} at once, logs in {out}"
          f"{' (quick tier)' if quick else ''}", flush=True)
    for name, res in results.items():
        print(line(name, res, "  (skipped: finished in an earlier run, log kept)"), flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, a.j)) as pool:
        futures = {p.stem: pool.submit(run_one, p, out, pytest_args, env) for p in todo}
        for name, fut in futures.items():
            results[name] = fut.result()

    total = {k: sum(r[k] for r in results.values()) for k in ("passed", "failed", "skipped")}
    bad = sorted(n for n, r in results.items() if r["failed"] or r["rc"] not in (0, 5))
    print(f"run_suite: {total['passed']} passed, {total['failed']} failed, {total['skipped']} skipped in "
          f"{len(results)} files ({len(results) - len(todo)} from earlier logs); {time.time() - t0:.0f} s"
          + (f"; failed: {', '.join(bad)}" if bad else ""), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
