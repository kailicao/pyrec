# The checks

How pyrec is checked against YREC's Fortran, one page per subject, each opening with what it checks, how to run it, and its latest result. The speed is on its own page, [../speed.md](../speed.md).

The latest results below are of Dec 3, 2026, against YREC at 7be4133 without the pull requests' fixes ([the differences](../differences.md)). Against the fixed Fortran (Dec 8, 2026, on the same cluster): YREC's 51 test-suite cases and the nine made-up cases identical, every file, from an empty Numba cache, and the test suite 534 passed, 0 failed, and 17 skipped ([status](../status.md)).

- **[Whole runs](whole-runs.md).** pyrec runs a case from start to end, and every file it writes is compared with the Fortran's, byte for byte: YREC's 51 test-suite cases, nine made-up cases that reach paths the suite does not, the 1 M☉ sample case to the ZAMS, and the solar model to the Sun's age. Latest (Dec 3, 2026, on the Ohio Supercomputer Center's (OSC's) Cardinal cluster): all 51 cases, the 9 made-up cases, and the ZAMS case identical, and the 50 notebooks of the cases the Fortran finishes all working. The page also says what "identical" sets aside, what bit-for-bit agreement takes, and the computers the checks ran on.
- **[The replays](replays.md).** Each routine a run reaches, replayed on calls recorded from the Fortran's run, through the Fortran file isolated with f2py and through pyrec, plain and compiled, every output compared to the last bit; with the step test, the replays of the test suite's families, and the package's own tests. Latest (Dec 3, 2026, an empty Numba cache): in the first pass, 514 passed, 17 were skipped (the plain Python's), and 17 failed, all in files whose recordings hold the path of their build folder; those five files pass when run with that folder (63 tests). The page says how the harness records, isolates, and compares, and how to run the suite.
- **The replays of the solar path, by group:** On every recorded call, every routine agrees with the Fortran to the last bit, and each kernel with its plain code.
  - [The equations of state](replays-eos.md): OPAL 2006, and `eqstat` with `eqstat2`, Saha, SCV, and the relativistic gas.
  - [The opacities](replays-opacity.md): `getopac` and its chain, the conductive opacities, and the table readers.
  - [The envelope and the starting model](replays-envelope.md): `envint`'s two integration loops, compiled end to end, the atmosphere, and the starting model.
  - [The structure](replays-structure.md): `coefft`, `crrect`, `engeb`, the rezoning, and the spline routines, with `coefft`'s pulsation output.
  - [The evolution](replays-evolution.md): the nuclear rates, the burning network, mixing, the time step, and lithium.
  - [Setup and output](replays-setup-output.md): `parmin`, the files written, and Fortran's `Ew.d` fields against gfortran itself.
