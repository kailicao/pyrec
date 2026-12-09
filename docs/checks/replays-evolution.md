# The replays of the evolution

What is checked: the evolution's routines on the solar path (group 4: the nuclear rates, the burning network, deuterium, mixing, the time step, lithium, and mass loss), each replayed on calls recorded from the Fortran's run of YREC's 1 M☉ sample case to the ZAMS, through the Fortran file isolated with f2py and through pyrec (`tests/test_evolution.py`); the utilities split out of the routines are unit-tested against the Fortran lines they translate (`tests/test_evolution_util.py`). How the replays work: [replays.md](replays.md).

How to run them, from the repository's folder (the recordings in `build/record/` beside it):

```bash
python3 scripts/run_suite.py -j 2 test_evolution test_evolution_util
```

**The latest result:** On every recorded call, every routine of the group agrees with the Fortran to the last bit, and each kernel with its plain code. The two files passed in the full suite of Dec 3, 2026 ([replays.md](replays.md)). Their counts when last listed file by file (on the first computer, an empty Numba cache): `test_evolution.py` 24 passed (14 routines, 7 controls, 3 stops), `test_evolution_util.py` 19 passed.

## The group

`rates`, `deutrate`, `simeqc`, `kemcom`, `eqburn`, `dburn`, `mix`, `mixcz`, `xtime`, `liburn` with `safedivexp`, `lirate88`, `ptime`, `htimer`, `massloss`, and 6 data modules, in the topic folders of `pyrec/_translated/` (`pyrec/support/layout.py` gives each file's). Recorded in `build/record/g4/` from the commands `scripts/gen_tests.py` writes (726 dumps, 1.2 GB; the track byte-identical).

## What the replays and the unit tests fixed

pyrec does what the Fortran does in these places, where a first translation did not:

- **`mix`'s format 110:** With fewer than 12 zones gfortran writes the next group's `(` before it stops (`mix_zone_line`), as in `oversh`'s zone lines.
- **`liburn.safedivexp`'s division by an underflowed `EXP`** gives Inf or NaN, as the Fortran does, where Python raised `ZeroDivisionError` (found by a unit test, on a path no recorded call reaches).
- **`ZNUC**1.58` in `rates` and `engeb`,** as gfortran computes it (I = 1 folded to 0, I = 2–13 through libmvec's `pow`).
- **Before the replays,** `scripts/precheck.py --fix` rewrote 45 integer powers and 4 libmvec loops in groups 4 and 5 (`rates`' loop 40, `mix`'s DO 130, and `wrtout`'s two moment-of-inertia sums); `rates`' loop over the 13 nuclei follows `engeb`'s; `tauintnew`'s `TAUCZ.GT.1.0E20` is a single-precision constant. A fresh reader checked the 31 changed hunks against gfortran `-O3`'s own output (`-fopt-info-vec`, `nm`, `objdump -dlr`): Every one reproduces gfortran's arithmetic, `wrtout`'s sums are in-order reductions, and its loop from `JENV` is not peeled. `main.py`'s `NK` after its kind-card loop is the Fortran's (`NUMRUN + 1` on completion).

## The kernels

`rates`, `deutrate`, `simeqc`, `kemcom` (calling `simeqc`'s), `eqburn`, `dburn`, and `mix`'s two chains (`_mix_burn_nb`: `rates` and `deutrate` at every shell, `kemcom`, `eqburn`; `_mix_dburn_nb`), with `mix_zones_mean` and `mix_clean`. A stop (a zero pivot, KEMMAX reached) returns a status, and the plain code reruns the call, writes the message, and stops; tested by forcing it. `pyrec/support/libmvec.py` has Numba-callable `exp_nb`, `log_nb`, `log10_nb`, `pow_nb`, and `vector_loop_nb` (the same bits as the ctypes functions on 200,000 random arguments of `exp` and 50,000 of `pow`), since a kernel that calls a ctypes function cannot be cached.

The loops of `mixcz` (`mixcz_find_zones`, `_zones_mean`, `_clean`), `ptime` (`ptime_max_changes`), `lirate88` (`lirate88_rates`), and `liburn` (loop 50 and loop 120 without accretion as kernels calling `ratext`'s; `liburn_mass_sums`) are kernels too. With accretion `liburn`'s zone runs plain, a path the solar run never takes; convergence failures are returned and their format 911 lines written by the plain code in order, checked on 24 forced models with 530 messages equal. `htimer`, `massloss`, and `xtime` stay plain.

## The utilities

18 utilities split out of the routines (`rates_screen`, `kemcom_jacobian`, and the like), each tested by `tests/test_evolution_util.py` against the Fortran lines it translates, on 2,000 random rows plus each branch's edges; also `kemcom`'s Jacobian against central differences of its residuals, `mix_zone_line` against gfortran's printed line, and `safedivexp` against `liburn`'s f2py extension. They caught one mismatch, `safedivexp`'s, which the replays cannot reach.

## Open

- **Paths the recordings do not reach:** `kemcom`'s and `simeqc`'s real stops; `mix` at ITLVL > 1, semiconvection, settling, deep mixing, and accretion in `dburn` ([replays.md](replays.md), Open).
