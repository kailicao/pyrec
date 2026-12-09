"""Compare the Fortran's gprof profile with pyrec's profile, case by case, for the main routines.

    python3 bench/fprof_cmp.py $BENCH_OUT/fortran_profile $BENCH_OUT/profile $BENCH_OUT/timing/times.tsv

For each case with both profiles: the Fortran's seconds in a routine and everything it calls (gprof's call graph: the
share of the profiled time, times the Fortran's wall seconds of the speed table) beside pyrec's exclusive seconds of
the same routine (profile_run.py: a kernel's callees are inside it), and pyrec's seconds over the Fortran's. gprof
does not sample system calls, and -pg slows small routines, so the Fortran's column is an estimate. The routines
compared are ROUTINES, those that took the most time in the speed measurements (docs/speed.md); add others as
needed.
"""

import os
import re
import sys

from prof_sum import read_case

ROUTINES = ["coefft", "envint", "microdiff_run", "putmodel2", "hpoint", "mix", "wrtout", "crrect"]


def fortran_shares(path: str) -> tuple[float, dict[str, float]]:
    """Return (profiled seconds, {routine: inclusive share in percent}) from gprof's output."""
    shares, total = {}, 0.0
    with open(path) as fh:
        for row in fh:
            m = re.match(r"\[\d+\]\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(?:[\d+]+\s+)?(\w+?)_? \[", row)
            if m:
                shares[m.group(4).lower()] = float(m.group(1))
                if m.group(4) == "MAIN_":
                    total = float(m.group(2)) + float(m.group(3))
    return total, shares


def main() -> None:
    """Print the comparison."""
    fdir, pdir, tsv = sys.argv[1:4]
    times = {}
    with open(tsv) as fh:
        for row in fh:
            c = row.split("\t")
            times[c[0]] = (float(c[1]), float(c[2]))
    tot = {r: [0.0, 0.0] for r in ROUTINES}
    print("case; then per routine: Fortran s (estimate) / pyrec s")
    for name in sorted(times, key=lambda n: -times[n][0]):
        f, p = os.path.join(fdir, name + ".txt"), os.path.join(pdir, name + ".md")
        if not (os.path.exists(f) and os.path.exists(p)):
            continue
        ftot, shares = fortran_shares(f)
        main_share = shares.get("main_", 100.0) or 100.0
        whole, _, routines = read_case(p)
        cells = []
        for r in ROUTINES:
            fs = shares.get(r, 0.0) / main_share * times[name][0]
            ps = routines.get(f"{r}.{r}", 0.0)
            tot[r][0] += fs
            tot[r][1] += ps
            if max(fs, ps) >= 0.03 * whole:
                cells.append(f"{r} {fs:.0f}/{ps:.0f}")
        head = f"{name[5:40]:36s} F {times[name][0]:4.0f} P {times[name][1]:4.0f} (gprof {ftot:4.0f}) "
        print(head + "; ".join(cells))
    print("\nsums over these cases: routine, Fortran s (estimate), pyrec s, difference")
    for r in ROUTINES:
        print(f"{r:14s} {tot[r][0]:7.0f} {tot[r][1]:7.0f} {tot[r][1] - tot[r][0]:+7.0f}")


if __name__ == "__main__":
    main()
