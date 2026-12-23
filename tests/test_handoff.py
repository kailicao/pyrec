"""The handoff from the tip of the red-giant branch to the ZAHB (pyrec.handoff): the suite's 1 M_sun case run to
helium ignition (where it stops, as in YREC, when log T leaves the opacity tables), its last model read from its
track, and the examples' 1 M_sun ZAHB case rescaled to it: the rescaled model has the
tip's total mass, helium core, and surface X and Z, and its evolve card burns helium in the core. The red-giant run
takes about 8 minutes (Dec 16, 2026)."""

import os
from pathlib import Path

import pytest

YREC = Path(os.environ.get('YREC', Path(__file__).resolve().parents[2] / 'yrec'))
RGB = YREC / 'testsuite' / 'Test_m1p0feh+0p0GS98_base_HeIgnite'
ZAHB = YREC / 'examples' / 'run_from_zahb_to_tahb' / 'ZAHB_m1p0feh+0p0_TAHB'


def test_settings_from_a_tip():
    from pyrec.handoff import zahb_settings
    star = {'mass': 0.98, 'he_core_mass': 0.47, 'surface_x': 0.70, 'surface_z': 0.018}
    zahb = {'run': {'kind': [2, 2, 1], 'envelope_x': [0.7], 'envelope_z': [0.02]},
            'unmapped': {'rsclx': [0.7, 0.7], 'rsclcm': [-1.0, 0.44]}}
    s = zahb_settings(star, zahb, mass_lost=0.2)
    assert s['unmapped']['rsclm'] == [0.78, 0.78, -1.0] and s['unmapped']['rsclcm'] == [0.47, 0.47, -1.0]
    assert s['unmapped']['rsclx'] == [0.7, 0.7, -1.0] and s['unmapped']['rsclz'] == [0.018, 0.018, -1.0]
    assert s['run']['envelope_z'] == [0.018] * 3 and zahb['unmapped']['rsclcm'] == [-1.0, 0.44]
    with pytest.raises(ValueError):
        zahb_settings(star, {'run': {'kind': [1]}})
    with pytest.raises(ValueError):
        zahb_settings(star, zahb, mass_lost=0.6)


@pytest.mark.skipif(not (RGB.with_suffix('.nml1').exists() and ZAHB.with_suffix('.nml1').exists()),
                    reason='YREC clone not found (set YREC)')
def test_from_helium_ignition_to_the_zahb(tmp_path):
    import pyrec
    from pyrec import config as cfg
    from pyrec.handoff import tip_from_track, zahb_settings
    opts = dict(yrec_input=YREC / 'input', yrec_start=YREC / 'startmodels', process='child')
    rgb = cfg.from_namelists(RGB.with_suffix('.nml1'), RGB.with_suffix('.nml2'), changed_only=True)
    rgb['unmapped']['lstore'] = False
    with pytest.raises(RuntimeError):            # the case ends as YREC's does: log T past the OPAL tables
        pyrec.run(rgb, tmp_path / 'rgb', **opts)
    star = tip_from_track(tmp_path / 'rgb' / f'{RGB.name}.track')
    assert 0.4 < star['he_core_mass'] < 0.5 < star['mass'] <= 1.0
    zahb = cfg.from_namelists(ZAHB.with_suffix('.nml1'), ZAHB.with_suffix('.nml2'), changed_only=True)
    zahb['run']['models_per_kind_card'] = [10, 10, 5]
    zahb['unmapped']['lstore'] = False
    hb = pyrec.run(zahb_settings(star, zahb), tmp_path / 'zahb', **opts)
    h = hb.history
    rescaled = [i for i, k in enumerate(h['kind_card']) if k == 2][-1]      # the second rescale card's last model
    assert h['mass'][rescaled] == pytest.approx(star['mass'], rel=1e-6)
    assert h['he_core_mass'][rescaled] == pytest.approx(star['he_core_mass'], abs=5e-3)
    assert h['surface_x'][rescaled] == pytest.approx(star['surface_x'], abs=1e-6)
    assert h['surface_z'][rescaled] == pytest.approx(star['surface_z'], abs=1e-6)
    assert h['kind_card'][-1] == 3 and h['age'][-1] > h['age'][rescaled]
    assert h['central_y'][-1] < h['central_y'][rescaled]
