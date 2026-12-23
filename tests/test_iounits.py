"""iounits_mod's OPEN: a file that cannot be opened stops the run as gfortran's runtime does (exit status 2), unless
the OPEN has an ERR= branch (ALFILEIN's, the one in YREC), which then takes it; and Fw.d fields that overflow."""

import pytest

from pyrec._translated.io import iounits_mod


def test_missing_file_stops_the_run(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        iounits_mod.open(97, tmp_path / 'missing.dat', status='OLD')
    assert e.value.code == 2
    assert "Fortran runtime error: Cannot open file" in capsys.readouterr().err


def test_err_branch_takes_the_failure(tmp_path):
    with pytest.raises(FileNotFoundError):
        iounits_mod.open(97, tmp_path / 'missing.dat', status='OLD', err=True)


def test_alfilein_takes_its_err_branch(tmp_path, monkeypatch, capsys):
    from pyrec._translated.atmosphere import alfilein

    class Stop(Exception):
        pass

    def stop():
        raise Stop

    monkeypatch.setattr(alfilein, '_error_exit', stop)
    with pytest.raises(Stop):
        alfilein.alfilein(str(tmp_path / 'missing.dat'))
    assert "ALFILEIN: Allard File OPEN Failure" in capsys.readouterr().out


def test_fw_overflows_to_asterisks():
    assert iounits_mod.fw(-10.0, 9, 6) == '*********'
    assert iounits_mod.fw(0.5, 9, 6) == ' 0.500000'
