"""compare.py FORTRAN_DIR PYREC_DIR: every file the Fortran wrote (recursively, start/ and the run's own files left
out) against pyrec's, one line each: same, DIFFERS, or MISSING. In .short files both run folders' paths are masked and
the blanks before a closing quote removed, since YREC's 256-character file names pad paths of different lengths
differently."""

import os
import re
import sys

OWN = ("stdout.txt", "status.txt", "case.txt", "probe.log")


def main() -> None:
    fd, pd = sys.argv[1:3]
    for root, dirs, files in os.walk(fd):
        dirs[:] = [d for d in dirs if not (root == fd and d == "start")]
        for f in sorted(files):
            r = os.path.relpath(os.path.join(root, f), fd)
            if r in OWN:
                continue
            q = os.path.join(pd, r)
            if not os.path.exists(q):
                print("MISSING", r)
                continue
            with open(os.path.join(fd, r), "rb") as a, open(q, "rb") as b:
                x, y = a.read(), b.read()
            if r.endswith(".short"):
                x, y = x.replace(fd.encode(), b"@"), y.replace(pd.encode(), b"@")
                x, y = re.sub(rb' +"', b'"', x), re.sub(rb' +"', b'"', y)
            print("same" if x == y else "DIFFERS", r)


if __name__ == "__main__":
    main()
