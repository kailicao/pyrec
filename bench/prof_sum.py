"""Sum pyrec's profiles (scripts/profile_run.py's tables) over the cases of a folder.

    python3 bench/prof_sum.py $BENCH_OUT/profile [$BENCH_OUT/timing/times.tsv] [N]

Prints the groups and the top N routines (default 45) by exclusive seconds summed over all cases, each with its share
of the summed run time and the case where it is largest; then one line a case (the run's seconds, the Fortran's from
TIMES_TSV when given, and its four largest routines).

Functions
---------
read_case : One case's whole-run seconds, groups, and routines.
main : The tables.
"""

import collections
import glob
import os
import sys


def read_case(path: str) -> tuple[float, dict[str, float], dict[str, float]]:
    """Return (whole-run seconds, {group: seconds}, {routine: exclusive seconds}) of one profile table."""
    whole, groups, routines, part = 0.0, {}, {}, 0
    with open(path) as fh:
        for row in fh:
            if row.startswith("Whole run:"):
                whole = float(row.split()[2])
            elif row.startswith("| Group"):
                part = 1
            elif row.startswith("| Routine"):
                part = 2
            elif row.startswith("| ") and not row.startswith("| ---"):
                cells = [c.strip() for c in row.strip().strip("|").split("|")]
                if part == 1:
                    groups[cells[0]] = float(cells[1].replace(",", ""))
                elif part == 2:
                    routines[cells[0]] = float(cells[2].replace(",", ""))
    return whole, groups, routines


def main() -> None:
    """Print the summed tables and the per-case lines."""
    folder = sys.argv[1]
    times = {}
    if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
        with open(sys.argv[2]) as fh:
            for row in fh:
                c = row.split("\t")
                times[c[0]] = (float(c[1]), float(c[2]))
    top = int(sys.argv[3]) if len(sys.argv) > 3 else 45
    gsum: collections.Counter[str] = collections.Counter()
    rsum: collections.Counter[str] = collections.Counter()
    rmax: dict[str, tuple[float, str]] = {}
    total = 0.0
    cases = []
    for path in sorted(glob.glob(os.path.join(folder, "*.md"))):
        name = os.path.basename(path)[:-3]
        whole, groups, routines = read_case(path)
        total += whole
        gsum.update(groups)
        rsum.update(routines)
        for r, s in routines.items():
            if s > rmax.get(r, (0.0, ""))[0]:
                rmax[r] = (s, name)
        cases.append((name, whole, routines))
    print(f"{len(cases)} cases, {total:.0f} s in all\n\n## groups")
    for g, s in gsum.most_common():
        print(f"{s:9.1f} s {100 * s / total:5.1f}%  {g}")
    print("\n## routines (exclusive seconds over all cases; largest in)")
    for r, s in rsum.most_common(top):
        print(f"{s:9.1f} s {100 * s / total:5.1f}%  {r:42s} {rmax[r][0]:7.1f} s in {rmax[r][1]}")
    print("\n## cases (profiled s; Fortran s and pyrec s of the speed table; the four largest routines)")
    for name, whole, routines in sorted(cases, key=lambda c: -c[1]):
        f, p = times.get(name, (0.0, 0.0))
        best = sorted(routines.items(), key=lambda kv: -kv[1])[:4]
        largest = "; ".join(f"{r.split('.')[-1]} {s:.0f}" for r, s in best)
        print(f"{whole:7.1f} {f:5.0f} {p:5.0f}  {name[5:48]:43s} " + largest)


if __name__ == "__main__":
    main()
