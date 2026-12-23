"""The command: one case of YREC, run by pyrec.

    python -m pyrec NML1 NML2              YREC's two namelist files, as YREC's own program takes them (either
                                           left out: yrec8.nml1 and yrec8.nml2 in the current folder, as YREC)
    python -m pyrec CONFIG.yaml [options]  one YAML file (pyrec.config), with the options listed by --help
    python -m pyrec --check                the check after an install: one short case against a frozen reference
                                           (pyrec.selfcheck)
    python -m pyrec --version              pyrec's version and commit, and the YREC commit it translates, to record
                                           with a run (pyrec.provenance)

An installed package also has the command `pyrec`, which takes the same arguments. Both forms run the same code: The
YAML's settings are stored where the namelist reader stores them (pyrec.runner), and the run goes on from there.
YREC's output files go to the folders the namelists or the YAML name; the screen goes to standard output.
"""

import sys

MISSING = """The namelist files are the command's two arguments (yrec8.nml1 and yrec8.nml2 in the current folder when
they are left out). YREC's tables and starting models are read from the paths the namelists give: {YREC_INPUT}/... and
{YREC_START}/... take the environment's YREC_INPUT and YREC_START, a YREC clone's input/ and startmodels/ (the README,
Install); unset, they are ../../input and ../../startmodels from the current folder."""

USAGE = """usage: python -m pyrec NML1 NML2
       python -m pyrec CONFIG.yaml [--output DIR] [--start-as-is] [--save DIR] [--label TEXT]
       python -m pyrec --check
       python -m pyrec --version

One case of YREC: from YREC's two namelist files, or from one YAML file (python -m pyrec CONFIG.yaml --help lists
its options); --check runs one short case against a frozen reference; --version prints pyrec's version and commit and
the YREC commit it translates, to record with a run."""


def _is_yaml(path: str) -> bool:
    return path.lower().endswith((".yaml", ".yml"))


def main(argv: list[str] | None = None) -> None:
    """Run the case the arguments name (sys.argv's by default); see the module's docstring. A file that is not there
    ends the run with its name and where pyrec looks (MISSING), exit status 1."""
    try:
        _run(sys.argv[1:] if argv is None else list(argv))
    except FileNotFoundError as e:
        print(f"pyrec: no such file: {e.filename}\n{MISSING}", file=sys.stderr)
        raise SystemExit(1) from e


def _run(args: list[str]) -> None:
    if args and _is_yaml(args[0]):
        from pyrec import runner
        runner.main(args)
        return
    if args[:1] in (["-h"], ["--help"]):
        print(USAGE)
        return
    if args == ["--version"]:
        from pyrec import provenance
        print(provenance.text())
        return
    if args == ["--check"]:
        from pyrec import selfcheck
        raise SystemExit(selfcheck.main())
    if len(args) > 2 or any(a.startswith("-") for a in args):
        print(USAGE, file=sys.stderr)
        raise SystemExit(2)
    # YREC's namelist reader (pyrec._translated.io.parmin) takes the files from sys.argv
    sys.argv = [sys.argv[0], *args]
    from pyrec._translated.control import main as program
    program.main()


if __name__ == "__main__":
    main()
