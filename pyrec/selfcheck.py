"""The check after an install: one short case of YREC's test suite against a frozen reference.

`python -m pyrec --check` (or `pyrec --check`) runs Test_m0p3feh+0p0GS98_base_ZAMS, a 0.3 solar-mass star from the
pre-main sequence to the zero-age main sequence, from the namelists in pyrec/check/. YREC's tables and starting models
come from YREC_INPUT and YREC_START, the starting models through a private copy, so that nothing is written into the
clone; the run's files go to a temporary folder. Its .track is then compared with the reference (check/reference.json):
the file's SHA-256 with its version line dropped, the same from YREC at 7be4133 with its three pull requests merged and
from pyrec, on Linux x86-64 (reference.json says with what). Identical: exit status 0. Otherwise the track's rows and
last row are printed beside the reference's, exit status 1; on another platform or with other libraries, the last digits
may differ (docs/checks/whole-runs.md, Bit for bit on every computer). The first run into an empty Numba cache compiles
for a few minutes.
"""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent / 'check'
CASE = 'Test_m0p3feh+0p0GS98_base_ZAMS'


def track_digest(path: str | Path) -> tuple[str, int, str]:
    """A .track's SHA-256 with its version line ("# YREC v...") dropped, its count of rows, and its last row."""

    lines = [line for line in Path(path).read_bytes().splitlines(keepends=True) if not line.startswith(b'# YREC v')]
    rows = [line for line in lines if not line.startswith(b'#')]
    return hashlib.sha256(b''.join(lines)).hexdigest(), len(rows), rows[-1].decode().strip() if rows else ''


def main() -> int:
    """Run the case and compare it with the reference; the exit status (0 identical, 1 different, 2 not run)."""

    ref = json.loads((HERE / 'reference.json').read_text())
    missing = [name for name in ('YREC_INPUT', 'YREC_START') if not os.environ.get(name)]
    if missing:
        print(f"pyrec --check: {' and '.join(missing)} not set; YREC_INPUT and YREC_START name a YREC clone's input/ "
              "and startmodels/ (the README, Install)", file=sys.stderr)
        return 2
    import pyrec
    from pyrec.config import Config
    print(f'pyrec --check: running {CASE} (a few minutes the first time, while Numba compiles)')
    with tempfile.TemporaryDirectory(prefix='pyrec-check-') as tmp:
        config = Config.from_namelists(HERE / f'{CASE}.nml1', HERE / f'{CASE}.nml2')
        pyrec.run(config, tmp, yrec_input=os.environ['YREC_INPUT'], yrec_start=os.environ['YREC_START'])
        digest, rows, last = track_digest(Path(tmp) / f'{CASE}.track')
    if digest == ref['sha256']:
        print(f'pyrec --check: identical to the reference ({rows} models)')
        return 0
    print(f"pyrec --check: the track differs from the reference ({ref['made_by']})\n"
          f"  rows: {rows}, the reference's {ref['rows']}\n  last row:      {last}\n"
          f"  the reference: {ref['last_row']}\n"
          "  With other libraries than the reference's (glibc, NumPy, Numba) the last digits can differ; to\n"
          "  tell that from a broken install, in a clone of pyrec run BENCH_CASES=pyrec/check bench/survey.sh\n"
          "  with YREC_EXE set to YREC built here: it runs the case by both and compares every file.")
    return 1
