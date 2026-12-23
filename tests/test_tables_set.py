"""A set of input tables (scripts/tables_set.py): built from a case, a run on it alone (no YREC tables) gives the run
with YREC's tables to the bit; a set's copy missing from the tables folder is fetched from its address and checked."""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
YREC = Path(os.environ.get('YREC', ROOT.parent / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'
sys.path.insert(0, str(ROOT / 'scripts'))


@pytest.fixture(scope='module')
def zams_set(tmp_path_factory):
    import tables_set
    base = tmp_path_factory.mktemp('set')
    cases = base / 'cases'
    cases.mkdir()
    for suffix in ('.nml1', '.nml2'):
        (cases / ZAMS.with_suffix(suffix).name).symlink_to(ZAMS.with_suffix(suffix))
    out = base / 'tables'
    man = tables_set.build(out, YREC, [cases], jobs=1)
    return out, man


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_run_on_the_set_alone(zams_set, tmp_path, monkeypatch):
    import pyrec
    import tables_set
    from test_run_config import _zams_cut
    out, man = zams_set
    assert not man['failed_setups'] and man['copies'] and man['text']
    assert tables_set.check(out) == []
    assert not (out / 'text' / 'opacity' / 'atomic' / 'op05' / 'GS98.OP17').exists()      # the copy replaces it
    default = pyrec.run(_zams_cut(2), tmp_path / 'default', yrec_input=YREC / 'input',
                        yrec_start=YREC / 'startmodels', process='child')
    monkeypatch.setenv('PYREC_TABLES', str(out))
    alone = pyrec.run(_zams_cut(2), tmp_path / 'alone', yrec_input=out / 'text', yrec_start=YREC / 'startmodels',
                      process='child')
    assert Path(alone.files['track']).read_bytes() == Path(default.files['track']).read_bytes()


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_fetching_a_set(zams_set, tmp_path):
    import tables_set
    from pyrec.support import npyio
    out, man = zams_set
    url = out.resolve().as_uri()
    got = tmp_path / 'fetched'
    assert tables_set.fetch_all(url, got) == len(man['copies']) + len(man['text'])
    assert tables_set.check(got) == []
    # a copy whose bytes are not the manifest's is refused, and not kept
    bad = tmp_path / 'bad'
    shutil.copytree(out, bad)
    name = sorted(man['copies'])[0]
    (bad / name).write_bytes(b'not the table')
    target = tmp_path / 'target'
    target.mkdir()
    shutil.copyfile(out / 'manifest.json', target / 'manifest.json')
    with pytest.raises(ValueError):
        npyio.fetch(name, target, bad.resolve().as_uri())
    assert not (target / name).exists()
    assert json.loads((target / 'manifest.json').read_text())['copies'][name]['sha256'] == man['copies'][name]['sha256']
