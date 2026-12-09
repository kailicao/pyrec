"""Write YREC's text files from a run whose output was recorded (PYREC_OUTPUT_IO=npy,
or PYREC_IO=npy), after the run and untimed.

The run recorded its output in one NPZ file (`pyrec_output.npz` in its folder, or `PYREC_NPZ`; pyrec/support/npyio.py):
each OPEN, CLOSE, REWIND, and WRITE of a file unit, the screen's text, and the arguments of the routines whose
formatting costs most (putmodel2, stitch's profile lines). This script replays them in order through pyrec's own
iounits_mod and the same routines, so that the files are those the text path writes (.track, .full, .last, .store,
.snu, .short, Csound.dat), and the screen's text goes to standard output or to --screen.

  python scripts/npz_to_text.py RUN/pyrec_output.npz --screen RUN/stdout.txt
  python scripts/npz_to_text.py RUN/pyrec_output.npz --move /old/run /new/copy   # write under another folder

The files are written where the run named them (the namelists' paths; fort.N files in the run's folder); with
--move FROM TO, a name starting with FROM is written under TO instead (the text inside the files, such as the run
folder's path in the .short file, is not changed). The run's own stdout.txt, on the NPY path, holds only what went
to standard error.

Functions
---------
main : The command line.

"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyrec.support import npyio  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    """The command line: replay a recorded run's NPZ into its text files.

    Parameters
    ----------
    argv : list[str] or None
        The arguments (sys.argv[1:] when None).

    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("npz", type=Path, help="the run's recorded output (pyrec_output.npz)")
    ap.add_argument("--screen", type=Path, help="the file for the screen's text (default: standard output)")
    ap.add_argument("--move", nargs=2, metavar=("FROM", "TO"), help="write names starting with FROM under TO")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    if args.screen is not None:
        with open(args.screen, "w") as screen:
            n = npyio.replay(str(args.npz.resolve()), move=tuple(args.move) if args.move else None, screen=screen)
    else:
        n = npyio.replay(str(args.npz.resolve()), move=tuple(args.move) if args.move else None)
    print(f"npz_to_text: {n} events replayed in {time.perf_counter() - t0:.2f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
