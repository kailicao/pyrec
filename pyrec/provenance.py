"""What a run is to be cited with: pyrec's own version and commit, and the YREC commit it translates.

pyrec's output names YREC's commit, as YREC's does (`version.GIT_HASH`, the translated 7be4133), not pyrec's, so a
run records pyrec's commit itself: `python -m pyrec --version` prints both, and `describe()` returns them. In a
checkout the commit is git's; in a package that pip installed from a Git address, it is the one pip recorded
(direct_url.json, PEP 610), so that no build dependency is needed for it.

Functions
---------
describe : pyrec's version, its commit and whether the checkout has changes, and the YREC commit it translates.
text : The same as lines of text.
"""

from __future__ import annotations

import json
import subprocess
from importlib import metadata
from pathlib import Path

FIXES = 'the fixes of three pull requests to its development branch (kc-wrong-results, kc-wrong-output, kc-step-retry)'


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _installed_commit(root: Path) -> str | None:
    """The commit pip recorded when it installed the package in `root` from a Git address; None for any other
    install."""

    try:
        dist = metadata.distribution('pyrec')
        if Path(dist.locate_file('pyrec')).resolve() != root / 'pyrec':     # another copy than the one running
            return None
        commit = json.loads(dist.read_text('direct_url.json') or '{}').get('vcs_info', {}).get('commit_id')
    except (metadata.PackageNotFoundError, OSError, ValueError):
        return None
    return commit[:12] if commit else None


def describe() -> dict:
    """pyrec's version (the installed package's, or pyproject's when run from a checkout), its commit and whether the
    checkout has uncommitted changes, and YREC's. In a package installed from a Git address, the commit is the one pip
    recorded, and changes are not known (None); in one installed any other way, both are None.

    Returns
    -------
    dict
        version, commit, changed, yrec_commit, yrec_fixes.

    """
    from pyrec._translated.control import version as yrec_version
    root = Path(__file__).resolve().parent.parent
    try:
        version = metadata.version('pyrec')
    except metadata.PackageNotFoundError:
        version = None
        if (root / 'pyproject.toml').is_file():
            import tomllib
            with open(root / 'pyproject.toml', 'rb') as f:
                version = tomllib.load(f).get('project', {}).get('version')
    top = _git(root, 'rev-parse', '--show-toplevel')
    # Only pyrec's own checkout: a copy of the package inside another repository is not that repository's commit.
    commit = _git(root, 'rev-parse', '--short=12', 'HEAD') if top and Path(top).resolve() == root else None
    status = _git(root, 'status', '--porcelain', '--untracked-files=no', '--', 'pyrec') if commit else None
    if commit is None:
        commit = _installed_commit(root)
    return dict(version=version, commit=commit, changed=None if status is None else bool(status),
                yrec_commit=yrec_version.GIT_HASH, yrec_fixes=FIXES)


def text() -> str:
    """describe() as lines, for the command's --version."""
    d = describe()
    if d['commit'] is None:
        commit = 'not known: neither a git checkout nor installed from a Git address (record the source)'
    else:
        commit = d['commit'] + (', with uncommitted changes to the package' if d['changed'] else '')
    return (f"pyrec {d['version'] or '(not installed)'}\n"
            f"pyrec commit: {commit}\n"
            f"translates YREC {d['yrec_commit']}, with {d['yrec_fixes']}")
