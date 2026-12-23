"""The writer from a configuration to YREC's namelists (pyrec.config.to_namelists) and the completed schema
(pyrec.schema_table): every case of YREC's test suite and examples, converted by the sketch's names and by the
completed schema's (nothing left unmapped), saved as YAML, loaded, written, and read again, gives every namelist
member the same value; and YREC's Fortran, run on the written files of the ZAMS case, writes the same files as on the
case's own (Dec 16, 2026)."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'
EXE = os.environ.get('YREC_EXE', '')


def _cases():
    out = sorted((YREC / 'testsuite').glob('*.nml1')) + sorted((YREC / 'examples').rglob('*.nml1'))
    return [p.with_suffix('') for p in out if p.with_suffix('.nml2').exists()]


def _equal(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return type(a) is type(b) and a == b


@pytest.mark.skipif(not (YREC / 'testsuite').is_dir(), reason='YREC clone not found (set YREC)')
def test_every_case_reads_back(tmp_path):
    from pyrec import config as cfg
    cases = _cases()
    assert len(cases) >= 51
    bad = []
    for stem in cases:
        try:
            given = cfg.from_namelists(stem.with_suffix('.nml1'), stem.with_suffix('.nml2'), changed_only=True)
        except (KeyError, ValueError, SystemExit) as err:          # a case YREC's reader takes and pyrec's does not
            bad.append(f'{stem.name}: read: {err}')
            continue
        full = cfg.from_namelists(stem.with_suffix('.nml1'), stem.with_suffix('.nml2'))
        # the sketch's groups with 'unmapped', and the completed schema's names (nothing left unmapped), each
        # through a YAML file
        complete = cfg.from_namelists(stem.with_suffix('.nml1'), stem.with_suffix('.nml2'), changed_only=True,
                                      complete=True)
        if complete.get('unmapped'):
            bad.append(f"{stem.name}: unmapped {sorted(complete['unmapped'])[:5]}")
        for label, settings in (('sketch', given), ('complete', complete)):
            cfg.save_yaml(settings, tmp_path / 'case.yaml')
            config = cfg.Config(cfg.load_yaml(tmp_path / 'case.yaml'))
            c, p = cfg.to_namelists(config, tmp_path / 'case.nml1', tmp_path / 'case.nml2')
            again = cfg.from_namelists(c, p)
            if not _equal(full, again):
                diff = [f'{g}.{k}' for g in full for k in full[g] if not _equal(full[g][k], again.get(g, {}).get(k))]
                bad.append(f'{stem.name} ({label}): {diff[:5]}')
    assert not bad, bad


@pytest.mark.skipif(not (EXE and ZAMS.with_suffix('.nml1').exists()), reason='YREC_EXE or the YREC clone not set')
def test_the_fortran_runs_the_written_files(tmp_path):
    from pyrec import config as cfg
    bench = Path(__file__).resolve().parents[1] / 'bench'
    given = cfg.from_namelists(ZAMS.with_suffix('.nml1'), ZAMS.with_suffix('.nml2'), changed_only=True)
    written = tmp_path / 'written'
    written.mkdir()
    c, p = cfg.to_namelists(cfg.Config(given), written / f'{ZAMS.name}.nml1', written / f'{ZAMS.name}.nml2')
    env = dict(os.environ, YREC=str(YREC))
    for name, (n1, n2) in {'own': (ZAMS.with_suffix('.nml1'), ZAMS.with_suffix('.nml2')), 'written': (c, p)}.items():
        subprocess.run(['bash', str(bench / 'run_case.sh'), EXE, str(n1), str(n2), str(tmp_path / name)], env=env,
                       check=True)
    done = subprocess.run(['python3', str(bench / 'compare.py'), str(tmp_path / 'own'), str(tmp_path / 'written')],
                          capture_output=True, text=True)
    lines = [ln for ln in done.stdout.splitlines() if ln.split()[:1] in (['DIFFERS'], ['MISSING'])]
    lines = [ln for ln in lines if 'stdout.txt' not in ln and 'status.txt' not in ln]
    same = [ln for ln in done.stdout.splitlines() if ln.startswith('same')]
    assert same and not lines, done.stdout
