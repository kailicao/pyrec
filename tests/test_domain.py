"""Declared domains (pyrec.domain): which shells a domain covers, the stop at the first model outside one, the
mixtures' check, and YREC's opacity's own ranges in a run."""

import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pyrec
from pyrec import config as cfg
from pyrec.domain import Domain, OutsideDomain, check_mixtures
from pyrec.family import Family
from pyrec.state import State

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
ZAMS = YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS'


# YREC's opacity, declared to hold only up to log T = 7: a module of its own, which the run's process imports.
_NARROW = """
from pyrec.domain import Domain
from pyrec.physics.opacity import Opacity

class NarrowOpacity(Opacity):
    def domain(self):
        return Domain(({'log_temperature': (3.0, 7.0)},), mixture='GS98')
"""


def _state(log_t, log_rho):
    s = State(jmax=10)
    s.n_shells = m = len(log_t)
    s.log_temperature[1:m + 1], s.log_density[1:m + 1] = log_t, log_rho
    s.composition[1, 1:m + 1], s.composition[3, 1:m + 1] = 0.7, 0.02
    return s


def _model(s, **domains):
    def family(domain):
        f = Family()
        f.domain = lambda: domain
        return f
    families = {name: family(domain) for name, domain in domains.items()}
    return SimpleNamespace(state=s, physics=SimpleNamespace(families=lambda: families))


def test_what_a_domain_covers():
    s = _state([7.2, 7.0, 6.0, 5.0, np.nan], [2.0, 1.0, 0.0, -6.0, 0.0])
    # log R = 2 - 3.6 = -1.6, -2, 0, -3 at the shells.
    assert list(Domain(({'log_temperature': (5.0, 7.0)},)).covers(s)) == [False, True, True, True, False]
    assert list(Domain(({'log_r': (-2.0, -1.0)},)).covers(s)) == [True, True, False, False, False]
    both = Domain(({'log_temperature': (7.0, 8.0)}, {'log_temperature': (4.0, 6.5), 'log_density': (-1.0, 1.0)}))
    assert list(both.covers(s)) == [True, True, True, False, False]
    assert Domain(mixture='GS98').covers(s).all()
    with pytest.raises(ValueError, match='log_g'):
        Domain(({'log_g': (0.0, 1.0)},))


def test_the_stop_and_the_warning(capsys):
    s = _state([7.2, 7.0, 6.0], [2.0, 1.0, 0.0])
    narrow, wide = Domain(({'log_temperature': (6.5, 7.1)},)), Domain(({'log_temperature': (5.0, 8.0)},))
    assert not OutsideDomain()(_model(s, eos=None, opacity=wide))
    stop = OutsideDomain()
    assert stop(_model(s, eos=wide, opacity=narrow)) and list(stop.found) == ['opacity']
    assert '2 of 3 shells outside the domain of opacity (Family), the first, 1, at log_temperature = 7.2000' \
        in capsys.readouterr().out
    assert not OutsideDomain(families=['eos'])(_model(s, eos=wide, opacity=narrow))
    with pytest.raises(ValueError, match='kappa'):
        OutsideDomain(families=['kappa'])(_model(s, eos=wide))
    gentle, model = OutsideDomain(warn=True), _model(s, opacity=narrow)
    with pytest.warns(UserWarning, match='opacity'):
        assert not gentle(model)
    assert not gentle(model)                              # said once


def test_the_mixtures():
    s = _state([7.0], [1.0])
    gs98, agss09 = Domain(mixture='GS98'), Domain(mixture='AGSS09')
    assert check_mixtures(_model(s, eos=None, opacity=gs98, atmosphere=Domain()).physics) == 'GS98'
    assert check_mixtures(_model(s, eos=None).physics) == ''
    with pytest.raises(ValueError, match='opacity GS98, atmosphere AGSS09'):
        check_mixtures(_model(s, opacity=gs98, atmosphere=agss09).physics)


@pytest.mark.skipif(not ZAMS.with_suffix('.nml1').exists(), reason='YREC clone not found (set YREC)')
def test_in_a_run(tmp_path, monkeypatch):
    # The Sun's forebear on the ZAMS is within YREC's tables; with the opacity declared to log T = 7 its run ends at
    # the first model whose center is hotter, and what it wrote until then is YREC's.
    (tmp_path / 'narrow_opacity.py').write_text(_NARROW)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setenv('PYTHONPATH', str(tmp_path) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    NarrowOpacity = importlib.import_module('narrow_opacity').NarrowOpacity
    settings = cfg.from_namelists(str(ZAMS) + '.nml1', str(ZAMS) + '.nml2', changed_only=True)
    options = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', private_start=True)
    whole = pyrec.run(settings, tmp_path / 'whole', stops=[OutsideDomain()], process='child', **options)
    short = pyrec.run(settings, tmp_path / 'short', stops=[OutsideDomain()], families={'opacity': NarrowOpacity()},
                      process='child', **options)
    tracks = [model.files['track'].read_text().splitlines() for model in (whole, short)]
    assert whole.history['age'][-1] > short.history['age'][-1]
    assert 0 < len(tracks[1]) < len(tracks[0])
    hot = np.flatnonzero(np.asarray(whole.history['central_log_temperature']) > 7.0)
    assert len(short.history['age']) == hot[0] + 1
