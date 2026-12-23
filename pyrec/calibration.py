"""YREC's calibrations around the kind cards (main.f outside its model loop), wrapping the translated routines
unchanged.

The solar calibration (LCALS) runs the kind cards in threes and, after every third, compares the model's L and R with
the Sun's (CHKCAL), then rescales X and the mixing length for the next three, until it converges or gives up after 14
cycles (its counter starts at 1 and stops at 15); the star calibration (LCALST) matches a star of given Teff and L
(SETSCAL; CHKSCAL runs among the stops, pyrec.model.yrec_stops). Their values carried from kind card to kind card (the
solar calibration's estimates, derivatives, tries, and LPTIME, KTTAU as read) are the Calibration's, not the State's:
they belong to the run, not to the star. YREC's example Test_solarcal_noGS_norot sets LCALS, and no case sets LCALST;
both are checked against the translated main() only.

Classes
-------
Calibration : The calibrations' setup, check after each kind card, and summary.

"""

from __future__ import annotations

from typing import ClassVar


class Calibration:
    """YREC's calibrations around the kind cards, by the translated routines unchanged: the solar one adjusts X and the
    mixing length (and Z, if asked) in cycles of three cards, the star one adjusts X in pairs of cards. `Grid.calibrate`
    is pyrec's own, for any settings and targets.
    The site's page The families, section `calibration`, has the lines to run them, where the result is, the
    settings, and the known bugs.

    Attributes
    ----------
    values : dict
        The solar calibration's values (pyrec._translated.control.main.main_setup_calibration's): lsol, iconv, xguess,
        aguess, dldx, drdx, dlda, drda, lptimesv, kttausv, rll."""

    # The translated routines each method wraps, for the generated tree.
    WRAPS: ClassVar[dict[str, tuple[str, ...]]] = {"start": ("setcal.f:setcal", "setscal.f:setscal"),
                                                   "check": ("chkcal.f:chkcal",), "summary": ()}

    def __init__(self) -> None:
        self.values: dict = {}

    def start(self, ps) -> None:
        """The calibrations' setup (main.f 377-400): SETCAL with LCALS, SETSCAL with LCALST."""
        from pyrec._translated.control.main import main_setup_calibration
        self.values = main_setup_calibration(ps)

    def check(self, ps, nk: int) -> bool:
        """After kind card nk (main.f 1205-1247): True to end the kind-card loop (the solar calibration converged or
        gave up; the star matched)."""
        from pyrec._translated.control.main import main_check_calibration
        return main_check_calibration(ps, nk, self.values)

    def summary(self, ps, nk: int) -> None:
        """The solar calibration's summary (main.f 1256-1294), then the run's end (STOP: SystemExit)."""
        from pyrec._translated.control.main import main_summary
        main_summary(ps, nk, self.values)
