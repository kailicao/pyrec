"""The maximum number of shells set at run time (run.max_shells, PYREC_SHELLS): the ZAMS case with 6000 shells
writes YREC's files byte for byte, its State's arrays 6001 long; with the mesh's spacings divided by 12, the model
needs more than 5000 shells, which YREC's count refuses and a larger count takes; and a run in this process with a
count other than the modules' is refused (Dec 16, 2026)."""

import os
from pathlib import Path

import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'
FINER = ('tol_dm_max', 'tol_dp_env_max', 'tol_dp_czbase_max', 'tol_dp_core_max', 'tol_dl_max')


def _case(models, shells=None, finer=1.0):
    from pyrec import config as cfg
    s = cfg.from_namelists(ZAMS.with_suffix('.nml1'), ZAMS.with_suffix('.nml2'), changed_only=True)
    s['run']['models_per_kind_card'] = [models] * len(s['run']['models_per_kind_card'])
    if shells is not None:
        s['run']['max_shells'] = shells
    for k in FINER:
        s['unmapped'][k] = s['unmapped'][k] / finer
    return s


def _run(tmp_path, name, settings):
    import pyrec
    return pyrec.run(settings, tmp_path / name, yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels',
                     process='child', screen='screen.txt')


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_more_shells_same_files(tmp_path):
    default = _run(tmp_path, 'runa', _case(3))
    more = _run(tmp_path, 'runb', _case(3, 6000))
    for key in ('track', 'last', 'short'):      # the .short echoes the run's folder: the names masked
        a, b = (Path(m.files[key]).read_bytes().replace(f'/{n}/'.encode(), b'/run_/')
                for m, n in ((default, 'runa'), (more, 'runb')))
        assert a == b, key
    assert more.state.log_pressure.shape[-1] == 6001 and default.state.log_pressure.shape[-1] == 5001


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_a_finer_mesh_needs_more_shells(tmp_path):
    with pytest.raises(RuntimeError):
        _run(tmp_path, 'refused', _case(3, None, 12.0))
    screen = (tmp_path / 'refused' / 'screen.txt').read_text()
    assert 'EXCEEEDS JSON   5000' in screen          # YREC's stop (HPOINT), in its own spelling
    fine = _run(tmp_path, 'fine', _case(3, 20000, 12.0))
    assert fine.state.n_shells > 5000, (fine.state.n_shells, screen[-2000:])


def test_this_process_refuses_another_count(tmp_path):
    import pyrec
    from pyrec._translated.io import dimensions_mod
    with pytest.raises(RuntimeError, match='max_shells'):
        pyrec.run({'run': {'max_shells': dimensions_mod.json + 1}}, tmp_path, yrec_input=tmp_path,
                  yrec_start=tmp_path, process='here')


def test_other_shell_counts_get_their_own_numba_cache(tmp_path):
    # Numba takes JSON as a constant when it compiles a kernel, so a run with another count uses its own cache.
    import os
    import subprocess
    import sys
    code = ("import numba, os; import pyrec.support.accel; "
            "print(numba.config.CACHE_DIR); print(os.environ['NUMBA_CACHE_DIR'])")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for shells, want in (('6000', str(tmp_path / 'shells6000')), ('5000', str(tmp_path))):
        env = dict(os.environ, PYREC_SHELLS=shells, NUMBA_CACHE_DIR=str(tmp_path), PYTHONPATH=root)
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=300)
        assert out.returncode == 0, out.stderr
        assert out.stdout.split() == [want, want], (shells, out.stdout)
