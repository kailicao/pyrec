# Options: how to turn each on

What pyrec can do beyond YREC's own settings, or that takes more than one of them. A run that asks for none of these is YREC's, byte for byte. Each example starts from

```python
import pyrec
from pyrec.config import Config

c = Config.load("tutorials/yaml/Test_solarGS98_base.yaml")                 # two kind cards, as YREC calls the parts of a run
folders = dict(yrec_input="yrec/input", yrec_start="yrec/startmodels")     # YREC's files; or set YREC_INPUT, YREC_START
```

The [families' page](families.md) says what a family is and how to write one; one family fills a slot, so two of one row of its table are not combined by naming both.

## Overshoot, undershooting, and thermohaline mixing

```python
from pyrec.physics.overshoot import ExponentialOvershoot
from pyrec.physics.thermohaline import Thermohaline
from pyrec.user_families import StopAtModel

c.settings["convection"]["core_overshoot"] = False           # YREC's own step overshoot, on in this case
c.settings["convection"]["envelope_overshoot"] = False
over = ExponentialOvershoot(core=(0.016, 0.008), envelope=(0.0174, 0.0087))      # (f, f0), in pressure scale heights
model = pyrec.run(c, "out_overshoot", families={"convection": over}, **folders)

giant = Config.load("tutorials/yaml/Test_m1p0feh+0p0GS98_base_HeIgnite.yaml")       # 1 solar mass, up the giant branch
giant.settings["solver"]["iterations_level3"] = 40            # 0 in this case; thermohaline mixing needs it (below)
giant.settings["convection"].update(core_overshoot=False, envelope_overshoot=False)
model = pyrec.run(giant, "out_both", families={"convection": Thermohaline(100.0, overshoot=over)},
                  stops=[StopAtModel(9000)], **folders)       # before the model at which YREC stops (below)
```

Thermohaline mixing acts on the small fall of the mean molecular weight that 3He leaves where it burns, which YREC's models hold only with `solver.iterations_level3` (NITER3) above 0; at 0 the run warns and nothing is mixed. The layer forms on the red giant branch, above its bump: Before it, a run is the same with the family as without.

The mixing and the burning alternate within a step, in `substeps` parts (8, unless given), and the error falls as their number grows. For a star of 1 solar mass and solar composition (tracks with settings of their own, not the case above: the trend is what they show), 12C/13C at log g = 1.02 (34.5 without the mixing):

| `substeps` | C = 100 | C = 1000 |
|---|---|---|
| 1 | 24.0 | 17.4 |
| 4 | 21.2 | 14.0 |
| 8 | 20.4 | 12.8 |
| 32 | 19.7 | 11.4 |

More parts cost little: The runs take the same time to within the spread between runs. The light elements burn once a step, so Li7 depends on the step's length whatever `substeps` is; try shorter steps for it.

Li7 follows the mixing too: Once a family's diffusive mixing has acted, the light elements burn in the whole radiative interior; YREC's own loop stops at a center without hydrogen. Not so with rotation and its instabilities (`LROT` and `LINSTB`), where GETW burns them by YREC's own loop.

With YREC's own overshoot left on at the same boundary, both act, and the run warns. A control, `pyrec.user_families.SwapFamilyAt(model_number, "convection", other)`, changes the strength along the track.

## The wind on the red giant branch

```python
c.settings["mass_loss"] = {"enabled": True, "reimers": True, "reimers_coefficient": -8.0e-14}      # eta = 0.2
```

The coefficient is YREC's CREIM, Reimers' eta times -4e-13 (solar masses a year, for L, R, and M in solar units): negative for a loss; a positive one adds mass. Without `reimers`, `mass_loss.rate` is the constant rate, with the same sign. YREC stops a run with mass loss where the star has no surface convection zone (above about 1.2 solar masses on the main sequence); `families={"mass_loss": MassLossFromConvectionZone()}` (`pyrec.physics.mass_loss`) leaves those steps without it, and the history's column `mass_not_lost` says how much.

## A star that gains mass

```python
from pyrec.numerics.rezoner import AccretingRezoner

c.settings["mass_loss"] = {"enabled": True, "rate": 1.0e-9}                # solar masses a year
model = pyrec.run(c, "out", families={"rezoner": AccretingRezoner()}, **folders)
```

What the star accretes is `mass_loss.accreted_composition` (YREC's `COMPACC`, 15 mass fractions; by default near the Sun's). With YREC's own rezoner, the time step falls by `TIME_MAX_DT_FRAC` at every model and the run dies within about 80 (`AccretingRezoner` says why). YREC's accretion is experimental: The accreted matter's entropy does not enter the structure, it needs a surface convection zone, and in a rotating star convective to its center `WALPCZ` must be 0 (with -1 the center turns faster than breakup and the run stops, with or without accretion; with -2 and accretion it stops as well, sooner).

## What the history holds for a giant

One row a model: `log_g`, `he_core_mass`, `envelope_base_mass` (its smallest value over the first dredge-up is where the dredge-up leaves its step in composition), and the surface's `surface_c12`, `surface_c13`, `surface_n14`, and `surface_li7`. `pyrec.history.DESCRIPTIONS` and `UNITS` describe every column.

**A run that YREC stops returns no history:** The suite's giant, `Test_m1p0feh+0p0GS98_base_HeIgnite`, stops near helium ignition (at model 9399 with YREC's physics), so `pyrec.run` raises an error at its end. Either stop it before (`stops=[StopAtModel(9000)]`, from `pyrec.user_families`), or catch the `RuntimeError` and read the `.track` file in the run's folder, which is whole up to the stop (its helium core is the column `MHshell_mid`; `read_track` in `tutorials/tutorial_utils.py` reads it).

## The period spacing of gravity modes, and a model for GYRE

```python
from pyrec.gyre import period_spacing, read_store, write_gyre

c.settings["unmapped"].update(lstore=True, lstch=True, lstenv=True, lstatm=True, nprtmod=20)      # every 20th model stored
model = pyrec.run(c, "out_store", **folders)
stars = read_store(model.files["store"])
print(period_spacing(stars[-1]))                     # l = 1, in seconds
write_gyre(stars[-1], "last.gyre")
```

A .store file grows by about 0.8 MB a model of 1000 points.

## Grids in parallel

```python
c.settings["convection"]["mixing_length"] = [[1.7, 1.7], [1.8, 1.8]]        # a list of the cards' lists is an axis
grid = pyrec.run(c, "grid", processes=2, on_error="keep", **folders)        # grid.models, grid.points, grid.errors
```

Each point is a process of its own with one thread. With `on_error="keep"`, a point that stops leaves its error in `grid.errors` and the others go on; `launcher=[...]` puts a program before each run's command (one that waits for a free core, say).

**A new Z** is more than one setting: `run.envelope_z`; the rescaling of the starting model (`unmapped.rsclz`, with `rsclx`); the table for the surface's opacity (`opacity.surface_table_z`, YREC's ZOPAL951); and the equation of state's table, a file per Z (`eos.opal2006_table`).

## Calibrations

`pyrec.grid.Grid.calibrate` adjusts settings until a measure of the run matches: the docstring of `pyrec.grid.case_runs` has a solar calibration as an example. The first tries are the start and one per setting, so three settings take at least four runs. The measures: `sun_measure` (L and R), `sun_and_z_over_x_measure` (with the surface Z/X, for a case with settling), and `teff_at_log_g` (the giant branch's temperature). `grid.calibrated` is the run that matched, or None; `grid.points[-1]` its settings.

## Rates, neutrinos, opacities, and MESA's physics

The table on the [families' page](families.md) names them. Each goes into its slot:

```python
from pyrec.mesa.families import MesaEOS                 # needs PYREC_MESA_DIR and PYREC_MESA_LIB (the README, Install)
from pyrec.physics.eos_core import HeliumCoreEOS
from pyrec.physics.neutrinos import ScaledNeutrinos

model = pyrec.run(c, "out_mesa_eos", families={"eos": MesaEOS()}, **folders)
model = pyrec.run(c, "out_neutrinos", families={"network": ScaledNeutrinos(1.2)}, **folders)
model = pyrec.run(c, "out_core", families={"eos": HeliumCoreEOS()}, **folders)
```

**For a star that burns helium in its core,** `HeliumCoreEOS` (or `MesaEOS`) matters: YREC's OPAL table holds one Z, and gives a core of carbon and oxygen the density of helium, by which core helium burning lasts up to 1.9 times as long. It is YREC's equation of state to the bit until the metals pass the table's Z by `excess` (0.001 by default).

A family of one's own with a compiled kernel is compiled at its first run, with the loops that call it, and cached after that.

## The equation of state and the opacity on arrays

```python
import numpy as np
from pyrec.physics.eos import EOS
from pyrec.physics.opacity import Opacity

pyrec.setup(c, output="setup", **folders)                                   # once a process; the files it opens go there
log_t = np.array([5.0, 6.5, 7.18])                                          # log10 T, K
eos = EOS()(np.array([11.0, 14.7, 17.37]), log_t, 0.72, 0.0165)             # log10 P (dyn cm^-2) first; X and Z
kappa = Opacity()(eos.log_density, log_t, 0.72, 0.0165).kappa               # log10 rho (g cm^-3) first; cm^2 g^-1
```

`eos.log_density` is -2.060, 0.070, and 2.053, and `kappa` 5.95e4, 14.39, and 1.290. The first call of each compiles it (half a minute). Both take `composition=`, 16 mass fractions with the species first (index 0 unused; X, Y, Z, 3He, then the isotopes of `State.composition`), for all the points or one set per point; YREC's own read X and Z alone. Without `pyrec.setup`, both raise an error. A density is NaN where the equation of state finds none.

**The opacity is extrapolated beyond its tables' densities without a message:** `Opacity().domain().ranges` gives the ranges, for a mask on a grid, and `OutsideDomain` ([families](families.md#where-a-familys-data-hold)) watches a run.

## What to distrust

YREC's physics is reproduced with its faults, but for the 38 the three pull requests fix. The [site](https://kailicao.github.io/pyrec-map/)'s page of suspected bugs lists what running YREC showed; YREC's own list is its `KNOWN_ISSUES.md`. What bears on results most:

- **Core helium burning with OPAL's equation of state** (above).
- **A configuration written from nothing:** What it leaves out takes the default in YREC's code, which is seldom what YREC's users run. In 198 of YREC's cases, 52 settings have one value throughout, and it is not the default (the conductive opacities, the opacities of pure metals, the nuclear rates' version, and several tolerances among them). Load one of `tutorials/yaml/` and change it.
- **Deuterium without `extended_cno`:** The setting is off by default, as in YREC. A starting model that holds deuterium (those at the birthline do) then burns it without using it up, and the star never reaches the main sequence. A run warns; set `network: {extended_cno: true}`, as all of YREC's cases do.
- **Mass loss and accretion:** No case of YREC's suite has either. Accretion is experimental (above).
- **YREC's own equation of state near log T = 4.0** is not consistent thermodynamically ([status](status.md)), and leaves GAM1 = NaN in some models' .store file (its `KNOWN_ISSUES.md`, issue 31); `period_spacing` then raises.
- **The Allard atmospheres at [Fe/H] other than 0:** The suite's three cases read the table's [Fe/H] = 0 rows.
- **Opacities outside the tables' densities** (above).
- **The rates in rotating stars:** The light elements that rotation's routines burn do not read `TabulatedRates`.
- **The GYRE files** were read by GYRE's authors' own Python reader, not by GYRE.
- **MESA's equation of state in very-low-mass stars:** Of nine cases from 0.03 to 0.30 solar masses, the two lightest stop at their first models and one, of 0.30 at [Fe/H] = +0.5, cools far too much, for a reason not found.
