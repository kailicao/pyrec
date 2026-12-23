"""Accretion (LMDOT with DMDT0 > 0) and the older settling routines (LNEWDIF = .FALSE.), which no case of YREC's test
suite runs, against YREC's own runs.

Each case is one of YREC's test cases with a few namelist members changed (CASES), run by pyrec here and by the
Fortran (9568e13, gfortran 13.2 -O3, glibc 2.34) once; the Fortran's track and .store file are kept as digests
(SHA-256), so a case passes only where pyrec's agree to the last character. With `AccretingRezoner` the reference is
the Fortran with the same change made in getnewenv.f: the shells it adds take their own values as the old ones.

Tests
-----
test_as_the_fortran : Each case's track and .store file.
test_the_step_of_an_accreting_star : YREC's step falls at every model of an accreting star; the option's does not.
test_the_allard_tables_warnings : alsurfp's lines, which accretion with a gray atmosphere writes at every step.

"""

import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pytest

import pyrec
from pyrec import config as cfg
from pyrec.numerics.rezoner import AccretingRezoner
from pyrec.support import libmvec

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
SUITE = YREC / 'testsuite'
pytestmark = pytest.mark.skipif(not SUITE.exists(), reason='YREC clone not found (set YREC)')
# The digests are those of a build whose libmvec has exp, log, and pow but no log10 (glibc 2.22 to 2.34).
same_libm = pytest.mark.skipif(not libmvec.HAVE_LIBMVEC or libmvec.HAVE_LOG10,
                               reason='the digests are for glibc without a vector log10 (before 2.35)')

LOW, SUN = 'Test_m0p3feh+0p0GS98_base_ZAMS', 'Test_m1p0feh+0p0GS98_base_TAMS'
ROTATING, SETTLING = 'Test_solarGS98_difrotmixper18p4d0p1', 'Test_solarGS98_dif'
OLD_SETTLING = {'LNEWDIF': '.FALSE.', 'LDIFLI': '.FALSE.'}
# Each: YREC's case, models, the PHYSICS members changed, the rezoner, the digests of the track and of the .store.
CASES = {
    'accretion': (LOW, 40, {'LMDOT': '.TRUE.', 'DMDT0': '1.0D-9'}, None, ('010a84153171ee97', '4dcf2a6848adde73')),
    'accretion, solid body': (ROTATING, 150, {'LMDOT': '.TRUE.', 'DMDT0': '1.0D-10', 'WALPCZ': '0.0'},
                              AccretingRezoner, ('59e38b09db36259a', 'c3d3dc4cce6b3ccd')),
    'accretion, 1 Msun': (SUN, 150, {'LMDOT': '.TRUE.', 'DMDT0': '1.0D-11'}, AccretingRezoner,
                          ('3b55f583ba261e42', '1ecd69f876746010')),
    'settling, pairs of species': (SETTLING, 560, {**OLD_SETTLING, 'ILAMBDA': '4'}, None,
                                   ('c1a1b838c19f1330', 'cc6466a1d5f79f8c')),
    'settling, Noerdlinger': (SETTLING, 560, {**OLD_SETTLING, 'ILAMBDA': '2', 'LDIFZ': '.FALSE.',
                                              'LTHOUL': '.FALSE.'}, None, ('4d167536b7f1cd6b', 'eedb5d530d621acf')),
}


def _set(text, name, value):
    """The namelist's text with one member set: its line replaced, or added at the top."""
    line = f' {name} = {value}'
    new, n = re.subn(rf'(?mi)^\s*{re.escape(name)}\s*=.*$', line, text)
    return new if n else re.sub(r'(?m)^(\s*\$\w+.*)$', lambda m: f'{m.group(1)}\n{line}', text, count=1)


def _run(name, folder):
    case, models, physics, rezoner, _ = CASES[name]
    one, two = ((SUITE / f'{case}.nml{i}').read_text() for i in (1, 2))
    one = _set(one, 'NMODLS(2)', models)
    for member, value in physics.items():
        two = _set(two, member, value)
    (folder / 'case.nml1').write_text(one)
    (folder / 'case.nml2').write_text(two)
    settings = cfg.from_namelists(folder / 'case.nml1', folder / 'case.nml2', changed_only=True)
    return pyrec.run(settings, folder / 'out', families={'rezoner': rezoner()} if rezoner else None, process='child',
                     yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', private_start=True)


def _digest(path, comments):
    lines = path.read_text().splitlines(keepends=True)
    return hashlib.sha256(''.join(x for x in lines if comments or x[0] != '#').encode()).hexdigest()[:16]


@same_libm
@pytest.mark.parametrize('name', list(CASES))
def test_as_the_fortran(name, tmp_path):
    files = _run(name, tmp_path).files
    assert (_digest(files['track'], False), _digest(files['store'], True)) == CASES[name][-1]


def test_the_step_of_an_accreting_star(tmp_path):
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    yrecs = _run('accretion', tmp_path / 'a').history
    ours = _run('accretion, 1 Msun', tmp_path / 'b').history
    steps = np.diff(yrecs['age'])
    assert np.all(steps[5:] < steps[4:-1])                                        # shorter at every model
    steps = np.diff(ours['age'])
    assert steps[-1] > 10.0 * steps[5]
    assert ours['mass'][-1] > 1.0 and np.all(np.diff(ours['mass']) >= 0.0)


def test_the_allard_tables_warnings(monkeypatch, capsys):
    # The numbers as gfortran's list-directed WRITE gives them (a small program, gfortran 13.2).
    from pyrec._translated.atmosphere import alsurfp as module
    written = []
    monkeypatch.setattr(module.iounits_mod, 'write', lambda unit, text: written.append(text))
    a1, a2 = module.alatm01_mod, module.alatm02_mod
    monkeypatch.setattr(a2, 'tefflmax', 4.0)
    monkeypatch.setattr(a2, 'tefflmin', 3.0)
    for name in ('glxmin', 'glxmax'):                                             # no table loaded
        monkeypatch.setattr(a2, name, 0.0)
    assert module.alsurfp(3.5, -0.05, False, False)
    line = '     GLXmin,GL,GLXmax;    0.0000000000000000       -5.0000000000000003E-002   0.0000000000000000     '
    assert written[-1] == line and line in capsys.readouterr().out
    # Inside the table's range in log g, outside a row's own.
    monkeypatch.setattr(a2, 'glxmin', 0.0)
    monkeypatch.setattr(a2, 'glxmax', 6.0)
    monkeypatch.setattr(module, 'locate', lambda xs, n, x, j: 2)
    monkeypatch.setattr(a1, 'nteff', 10)
    for name, value in (('iglmin', 1), ('iglmax', 8), ('glmin', 3.5), ('glmax', 5.5)):
        monkeypatch.setattr(a2, name, np.full(12, value))
    assert module.alsurfp(3.5, 3.3, False, False)
    assert written[-1] == ('     GLmin,GL,GLmax;    3.5000000000000000        3.2999999999999998        '
                           '5.5000000000000000     ')
