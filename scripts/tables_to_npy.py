"""Write the binary copies of the YREC text tables a case reads, or check them against the text (the NPY path's
inputs; pyrec/support/npyio.py).

A run reads each table from its binary copy (PYREC_TABLES_IO=npy, the default) in the tables folder (`PYREC_TABLES`,
default ``~/.cache/pyrec/tables``), and writes the copy itself when it is missing, so this script is optional: It
does the conversion ahead of a timed run, or after a table or a reader has changed. It runs the case's setup as a
run does (parmin, then setups, which calls every table reader the namelists switch on) on the NPY path without
recording output, with the case's output files sent to a temporary folder.

  python scripts/tables_to_npy.py NML1 NML2            # write the copies that are missing
  python scripts/tables_to_npy.py NML1 NML2 --check    # parse the text again; compare with the copies bit for bit

The namelists' placeholders are filled from `YREC_INPUT` and `YREC_START` when set, else from the YREC clone
(--yrec, default ../yrec beside this repository: the project folder's layout); `YREC_OUTPUT` is a temporary folder.
The copies' names, and the readers covered, are in npyio's notes and docs/conventions.md (The NPY path).

Functions
---------
main : The command line.

"""

import argparse
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> None:
    """The command line: the case's setup on the NPY path (or the check), then the copies listed.

    Parameters
    ----------
    argv : list[str] or None
        The arguments (sys.argv[1:] when None).

    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("nml", nargs=2, type=Path, help="the case's two namelists")
    ap.add_argument("--check", action="store_true", help="parse the text tables and compare them with the copies")
    ap.add_argument("--yrec", type=Path, default=ROOT.parent / "yrec", help="the YREC clone (default ../yrec)")
    args = ap.parse_args(argv)
    nml = [str(p.resolve()) for p in args.nml]

    # Step 1: The placeholders' folders; the outputs go to a temporary folder, the current folder too.
    os.environ.setdefault("YREC_INPUT", str(args.yrec / "input"))
    os.environ.setdefault("YREC_START", str(args.yrec / "startmodels"))
    with tempfile.TemporaryDirectory(prefix="pyrec-tables-") as tmp:
        os.environ["YREC_OUTPUT"] = tmp
        os.chdir(tmp)

        # Step 2: The setup, as main() runs it (Fortran lines 351–363), on the NPY path without recording; the
        # screen's text is dropped.
        from pyrec._translated.io import iounits_mod
        from pyrec.support import npyio
        from pyrec._translated.io.parmin import parmin
        from pyrec._translated.io.setups import setups
        from pyrec._translated.control.version import setversion
        npyio.start("check" if args.check else "npy", record=False)
        sys.argv = ["pyrec"] + nml
        with contextlib.redirect_stdout(io.StringIO()):
            yrecver, githash = setversion("", "")
            iounits_mod.iowr = 9
            files = parmin("", "", "", "", "", "", "", "", "", "", "", "", yrecver, githash)
            (falex06, fallard, fatm, ffermi, fliv95, _, _, _, fpurez, fscvh, fscvhe, fscvz) = files
            setups(falex06, fallard, fatm, ffermi, fliv95, fpurez, fscvh, fscvhe, fscvz)
        for unit in list(iounits_mod._units):
            iounits_mod.close(unit)
        os.chdir(ROOT)

    # Step 3: What was done, table by table.
    print(f"tables folder: {npyio.tables_dir()}")
    if args.check:
        for reader, copy, result in npyio.checked:
            print(f"{reader:14s} {result:10s} {copy.name}")
        if any(result != "equal" for _, _, result in npyio.checked):
            sys.exit(1)
    else:
        for reader, copy, result in npyio.used:
            print(f"{reader:14s} {'already there' if result == 'loaded' else 'written':14s} {copy.name}")


if __name__ == "__main__":
    main()
