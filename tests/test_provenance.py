"""pyrec.provenance and the command's --version: pyrec's version and commit beside the YREC commit it translates."""

import subprocess
import sys
from pathlib import Path

from pyrec import provenance

ROOT = Path(__file__).resolve().parent.parent


def test_describe_names_both_codes():
    d = provenance.describe()
    assert d['yrec_commit'] == '7be4133' and 'pull requests' in d['yrec_fixes']
    assert d['version']                                   # installed, or this checkout's pyproject
    if (ROOT / '.git').exists():
        assert d['commit'] and len(d['commit']) == 12 and d['changed'] in (True, False)


def test_command_prints_it():
    out = subprocess.run([sys.executable, '-m', 'pyrec', '--version'], capture_output=True, text=True, cwd=ROOT,
                         timeout=120)
    assert out.returncode == 0
    lines = out.stdout.splitlines()
    assert lines[0].startswith('pyrec ') and lines[1].startswith('pyrec commit: ') and 'YREC 7be4133' in lines[2]


def test_a_git_install_gives_its_commit(tmp_path, monkeypatch):
    """The commit pip records for an install from a Git address (PEP 610), for the copy of the package that runs."""

    info = tmp_path / 'pyrec-0.0.0.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: pyrec\nVersion: 0.0.0\n')
    (info / 'direct_url.json').write_text('{"url": "https://github.com/kailicao/pyrec", "vcs_info": '
                                          '{"vcs": "git", "commit_id": "0123456789abcdef0123456789abcdef01234567"}}')
    (tmp_path / 'pyrec').mkdir()
    dist = provenance.metadata.PathDistribution(info)
    monkeypatch.setattr(provenance.metadata, 'distribution', lambda name: dist)
    assert provenance._installed_commit(tmp_path) == '0123456789ab'
    assert provenance._installed_commit(ROOT) is None                 # not the copy that runs
    (info / 'direct_url.json').write_text('{"url": "file:///a/folder", "dir_info": {}}')
    assert provenance._installed_commit(tmp_path) is None
