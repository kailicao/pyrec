# PyREC's tutorial notebooks

Each notebook runs one case, one of YREC's 56 test-suite cases, its 1 M☉ sample case, or one of its examples, from its YAML configuration, checks every output file against a run of YREC's Fortran, and draws the plots that the case teaches with. The notebooks are stored unexecuted.

## What is here

- `CASE.ipynb`: the 64 notebooks, one for each of the 56 test-suite cases, one for the sample case (1.1), and seven for YREC's examples (E.1 to E.7), in the order of their numbers below.
- `yaml/`: the cases' configurations, converted from YREC's namelists by `pyrec.config.namelists_to_yaml`, keeping only what each case changes from the defaults, so that a notebook shows what its case chooses. One setting reads oddly: Every case holds `diffusion: {thoul: true}`, since YREC's sample namelists set `LTHOUL`, but `thoul` only chooses Thoul et al.'s coefficients for settling; settling itself is on only with `helium` or `metals` (`LDIFY`, `LDIFZ`), so a case named "no diffusion" (`noGS`, or YREC's "No diffusion") has none.
- `tutorial_utils.py`: the common parts:
  - running a case (`run_case`, the only place that knows how a run starts);
  - the run's tracks for the plots (`history_track`: each column from `pyrec.run`'s history where it has it, from the `.track` file otherwise);
  - reading the `.track` file (`read_track`) and the `.store` profiles (`read_store_profiles`);
  - comparing two run folders (`compare_outputs`);
  - the plots (`plot_hr`, `plot_vs_age`, `plot_xy`, `plot_central_abundances`, `plot_convection`, `plot_timestep`, `plot_profile`, `last_values`).
- `check_notebook.py NOTEBOOK`: whether an executed notebook is a working one, meaning that no cell ended in an error and every output file compared the same.

## The notebooks in order

Numbered by topic. The two marked \* are cases where YREC itself stops before the case's end (below).

| | Notebook | File |
|---|---|---|
| 1.1 | A Sun-like star from its birthline to the ZAMS | `SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS.ipynb` |
| 1.2 | The standard solar model to the Sun's age | `Test_solarGS98_base.ipynb` |
| 2.1 | Nuclear cross sections from Solar Fusion III | `Test_solarGS98_SF3.ipynb` |
| 2.2 | The Yale equation of state | `Test_solarGS98_yaleeos.ipynb` |
| 2.3 | A Kurucz model atmosphere | `Test_solarGS98_kurucz.ipynb` |
| 2.4 | An Allard (NextGen) model atmosphere | `Test_solarGS98_allard.ipynb` |
| 2.5 | Krishna Swamy's T–τ relation | `Test_solarGS98_KS_TAMS.ipynb` |
| 2.6 | The Castelli–Kurucz model atmospheres | `Test_solarGS98_KuruczCastelli_TAMS.ipynb` |
| 3.1 | A 1 M☉ star to core hydrogen exhaustion | `Test_m1p0feh+0p0GS98_base_TAMS.ipynb` |
| 3.2 | A fully convective 0.3 M☉ star to the ZAMS | `Test_m0p3feh+0p0GS98_base_ZAMS.ipynb` |
| 3.3 | The 0.3 M☉ star to the TAMS | `Test_m0p3feh+0p0GS98_base_TAMS.ipynb` |
| 3.4 | 0.1 M☉, a hard domain | `Test_m0p1feh+0p0GS98_base_ZAMS.ipynb` |
| 3.5 | A 3 M☉ star with a convective core | `Test_m3p0feh+0p0GS98_std25_TAMS.ipynb` |
| 3.6 | A 9 M☉ star to the TAMS | `Test_m9p0feh+0p0GS98_base_TAMS.ipynb` |
| 3.7 | The 9 M☉ star with the Yale EOS | `Test_m9p0feh+0p0GS98_yaleeos_TAMS.ipynb` |
| 4.1 | The SCV equation of state alone | `Test_m0p3feh+0p0GS98_scv_ZAMS.ipynb` |
| 4.2 | The Yale equation of state | `Test_m0p3feh+0p0GS98_yaleeos_ZAMS.ipynb` |
| 4.3 | An Allard atmosphere at 0.3 M☉ | `Test_m0p3feh+0p0GS98_allard_ZAMS.ipynb` |
| 4.4 | An Allard atmosphere at 0.1 M☉ | `Test_m0p1feh+0p0GS98_allard_ZAMS.ipynb` |
| 4.5 | An Allard atmosphere at [Fe/H] = +0.5 | `Test_m0p3feh+0p5GS98_Allard_ZAMS.ipynb` |
| 4.6 | An Allard atmosphere at [Fe/H] = −0.5 | `Test_m0p3feh-0p5GS98_Allard_ZAMS.ipynb` |
| 4.7 | An Allard atmosphere at [Fe/H] = −1.0 | `Test_m0p3feh-1p0GS98_Allard_ZAMS.ipynb` |
| 5.1 | Spots on a 1 M☉ star | `Test_m1p0feh+0p0GS98_spot25_ZAMS.ipynb` |
| 5.2 | Spots on a fully convective star | `Test_m0p3feh+0p0GS98_spot25_ZAMS.ipynb` |
| 5.3 | Spots at 0.1 M☉ | `Test_m0p1feh+0p0GS98_spot25_ZAMS.ipynb` |
| 6.1 | A 50 Jupiter-mass brown dwarf | `Test_m0p05feh+0p0GS98_allard_15Gyr.ipynb` |
| 6.2 | 30 Jupiter masses, and where a model ends | `Test_m0p03feh+0p0GS98_allard_15Gyr.ipynb` \* |
| 6.3 | Building a star at the hydrogen-burning limit | `Test_m0p08feh+0p0GS98_allardscv_15Gyr.ipynb` |
| 7.1 | The solar model with settling | `Test_solarGS98_dif.ipynb` |
| 7.2 | The AAG21 mixture | `Test_solarAAG21_dif.ipynb` |
| 7.3 | The Magg et al. 2022 mixture | `Test_solarM22M_dif.ipynb` |
| 7.4 | Magg22, settling, and a Kurucz atmosphere | `Test_solarM22M_difkur.ipynb` |
| 7.5 | Settling to the end of the main sequence | `Test_m1p0feh+0p0GS98_dif_TAMS.ipynb` |
| 7.6 | Settling scaled down | `Test_m1p0feh+0p0GS98_dif0p75_TAMS.ipynb` |
| 7.7 | Settling with a convective core | `Test_m1p4feh+0p0GS98_dif_TAMS.ipynb` |
| 8.1 | A 2 M☉ star rotating as a solid body | `Test_m2p0_feh+0p0_vzams150_IES1_TAMS.ipynb` |
| 8.2 | The original YREC mixing | `Test_m2p0_feh+0p0_vzams150_IES2_TAMS.ipynb` |
| 8.3 | Differential rotation | `Test_m2p0_feh+0p0_vzams150_DRIES2_TAMS.ipynb` |
| 8.4 | Mixing without angular-momentum transport | `Test_m2p0_feh+0p0_vzams150_NoJMixIES2_TAMS.ipynb` |
| 8.5 | No mixing, local conservation | `Test_m2p0_feh+0p0_vzams150_NoJNoMix_TAMS.ipynb` |
| 8.6 | A young Sun-like star, its disk, and its wind | `Test_m0p8feh+0p0GS98_rotp8p0d0p1mag1e4std_TAMS.ipynb` |
| 8.7 | A custom wind law | `Test_m0p8feh+0p0GS98_rotp8p0d0p1mag1e4cus_TAMS.ipynb` |
| 8.8 | No Rossby scaling | `Test_m0p8feh+0p0GS98_rotp8p0d0p1mag1e4norossby_TAMS.ipynb` |
| 8.9 | No wind | `Test_m0p8feh+0p0GS98_rotp8p0d0p1mag1e4nowind_TAMS.ipynb` |
| 8.10 | A rotating solar model | `Test_solarGS98_difrotmixper18p4d1p0.ipynb` |
| 8.11 | A short-lived disk | `Test_solarGS98_difrotmixper18p4d0p1.ipynb` |
| 8.12 | A solar model rotating as a solid body | `Test_solarGS98_difrotmixsolidper18p4d1p0.ipynb` |
| 9.1 | Up the red giant branch | `Test_m1p0feh+0p0GS98_base_HeIgnite.ipynb` \* |
| 9.2 | 3 M☉ through core helium burning | `Test_m3p0feh+0p0GS98_std25_ZAHB.ipynb` |
| 9.3 | 9 M☉ through core helium burning | `Test_m9p0feh+0p0GS98_base_TAHB.ipynb` |
| 9.4 | The same with the Yale EOS | `Test_m9p0feh+0p0GS98_yaleeos_TAHB.ipynb` |
| 9.5 | A horizontal-branch star | `Test_m1p0feh+0p0_GN93_TAHB.ipynb` |
| 9.6 | Rescaling the envelope mass | `Test_m0p95feh+0p0_GN93_TAHB.ipynb` |
| 9.7 | A metal-poor horizontal-branch star | `Test_m0p7feh-0p75_GN93_TAHB.ipynb` |
| 10.1 | Differentially rotating radiative regions | `Test_3Msolar_GS_rot_gray_OPALSCV_SF2_GS98_OP_CF10_RGp2diffrotI0.ipynb` |
| 10.2 | Solid-body rotation throughout | `Test_3Msolar_GS_rot_gray_OPALSCV_SF2_GS98_OP_CF10_RGp2diffrotI1.ipynb` |
| 10.3 | A solid core locked to the convection zone's base | `Test_3Msolar_GS_rot_gray_OPALSCV_SF2_GS98_OP_CF10_RGp2diffrotI3cz2.ipynb` |

### YREC's examples

One notebook for each folder of YREC's `examples/` that holds cases of YREC, running the folder's representative case (the 1 M☉ one where the folder is a grid of masses). Every case of the folders is checked against the Fortran by pyrec's whole-run checks, as the suite's are.

| | Notebook | Folder of `examples/` | File |
|---|---|---|---|
| E.1 | Nuclear reaction rates: a 1 M☉ star from the birthline to the ZAMS | `test_nuclear_reaction_rates/` | `Test_m1000_feh0_noGSstdpp_ZAMS.ipynb` |
| E.2 | A standard solar model without settling | `run_standard_solar_model/` | `Test_solar_noGS_norot.ipynb` |
| E.3 | A starting model: from a seed to a luminous Hayashi-track model | `run_from_seed_to_start/` | `m1000gs98z018804_prems.ipynb` |
| E.4 | From a starting model to the deuterium-burning birthline | `run_from_start_to_dbl/` | `m1000gs98z018804_Dbl.ipynb` |
| E.5 | From the birthline to the ZAMS | `run_from_dbl_to_zams/` | `Test_m1000_feh0_noGS_ZAMS.ipynb` |
| E.6 | Core helium burning of a solar-mass star | `run_from_zahb_to_tahb/` | `Solar_m1p0feh+0p0_PARSEC_TAHB.ipynb` |
| E.7 | A rotating 3 M☉ star to the end of the main sequence | `run_rotation_to_RG/` | `Test_3Msolar_GS_rot_gray_OPALSCV_SF2_GS98_OP_CF10_TAMS.ipynb` |

The other folders have none of their own. `giant_differential_rotation/` holds the cases of 10.1 to 10.3, which start from the end of E.7's case. `rotevol/` is a separate program, not a case of YREC. The class exercises (`class_exercises/`) have none either: Exercise 2's cases name their tables by paths relative to a class's own folders, and exercise 4's cases of 1 and 2 M☉ name their start models under `input/models/dbl_grid/`, which YREC's clone holds under `startmodels/dbl_grid/`, so YREC stops at the first file it cannot open, and pyrec stops there with it, with the same message and exit code 2; exercise 4's cases of 4 and 8 M☉ run.

## Running a notebook

The notebooks need Jupyter and Matplotlib beside pyrec: `pip install -e ".[tutorials]"` from the repository's folder. From this folder:

```bash
jupyter nbconvert --to notebook --execute --output-dir executed Test_solarGS98_base.ipynb
```

The first cell chooses the pyrec to run: `$TUTORIAL_PYREC` if it is set, else the installed package, else this repository, put on the path. `run_case` runs it through `pyrec.run(config)` and returns the run's `Model` with its files. The run goes into `runs/CASE/pyrec/`, or into `$TUTORIAL_RUNS/CASE/pyrec/`.

The comparison reads the Fortran's run from `runs/CASE/fortran/`. With `TUTORIAL_RUN_FORTRAN=1`, it makes that run first, using the executable `$YREC_EXE` (or else `$YREC/src/yrec`, the merged Fortran built as the [README](../README.md) gives it) and this repository's `bench/run_case.sh` (`$BUGCHECK_RUN`). Without a Fortran run, the comparison cell says "No Fortran run in runs/CASE/fortran" and compares nothing; pyrec's run and the plots are unaffected.

With `TUTORIAL_DRY=1`, the notebook skips the run and plots a stored run of the case instead (`find_output`, which searches `$TUTORIAL_OUTPUTS` first).

The comparison lists every output file, as identical byte for byte or as equal except for the run folder's path. It also compares the two screens (the Fortran's `stdout.txt` against pyrec's `screen.txt`) on a line of their own that is not counted, since their namelist lines always differ: a run from YAML prints the YAML file's path there.

A run reads YREC's tables and starting models from a clone of YREC: `$YREC`, or else `../../yrec` from this folder (where pyrec-map's layout puts it, beside this repository). Nothing of pyrec-map is needed: the Fortran's run, when it is made, uses this repository's `bench/run_case.sh`.

Two cases stop before their end in YREC itself, and pyrec stops with it, at the same model: `Test_m0p03feh+0p0GS98_allard_15Gyr` (6.2), as the center turns degenerate, and `Test_m1p0feh+0p0GS98_base_HeIgnite` (9.1), at model 9399 (both in YREC's `KNOWN_ISSUES.md`, issue 33). Both runs end with exit code 1, YREC's own stop, not a fault of pyrec.
