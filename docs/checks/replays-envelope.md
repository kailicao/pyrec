# The replays of the envelope and the starting model

What is checked: the envelope, the atmosphere, and the starting model on the solar path (group 2), each routine replayed on calls recorded from the Fortran's run of YREC's 1 M☉ sample case to the ZAMS, through the Fortran file isolated with f2py and through pyrec, with the envelope's two integration loops compiled end to end (`tests/test_envelope.py`); the utilities and the chain's pieces are unit-tested apart (`tests/test_env_util.py`). How the replays work: [replays.md](replays.md).

How to run them, from a working folder in `build/` beside the repository (`build/test-cwd-g2/`):

```bash
python -m pytest ../../pyrec/tests/test_envelope.py
python ../../pyrec/tests/test_envelope.py [names] [--m151] [--plain]   # as a script: the table below, side by side
```

**The latest result:** On every recorded call, every routine of the group agrees with the Fortran to the last bit, or, where state the Fortran keeps between calls makes the recording differ, with the Fortran's own replay exactly; the kernels agree with the plain code bit for bit. The two files passed in the full suite of Dec 3, 2026 ([replays.md](replays.md)). Their counts when last listed file by file (on the first computer, an empty Numba cache): `test_envelope.py` 24 passed (14 min 58 s), `test_env_util.py` 6 passed.

## The group

18 routine files (`envint`, `qatm`, `qenv`, `hra`, `bsstep`, `mmid`, `ratext`, `gettau`, `tauintnew`, `kspline`, `ksplint`, `surfbc`, `stitch`, `tpgrad`, `starin`, `getmodel2`, `rscale`, `findsh`) and 12 data modules (`alatm05_mod`, `atmprt_mod`, `atmstruct_mod`, `comp2_mod`, `comp_mod`, `envprt_mod`, `envstruct_mod`, `ovrtrn_mod`, `pualpha_mod`, `pulse2_mod`, `qenvmix_mod`, `temp2_mod`), in the topic folders of `pyrec/_translated/` (`pyrec/support/layout.py` gives each file's).

## The recordings

- **Where the envelope runs.** `qenv` is called only in the models where the envelope is integrated again, about 110 of the 268 (none in models 0 or 150, 1,300 to 7,600 calls in the others). So this group's models are 0, 22, 23, 59, 120, 149, 151, 200, 239, 270, 289, and model 151 stands for model 150 in the recording of every call.
- **`build/record/g2/`:** the command in the docstring of `tests/test_envelope.py` (every routine except `bsstep` and `mmid`, `ratext` as a child of `envint`, the twelve modules as snapshots; the EOS and opacity tables dumped only in each model's first call): 17,224 dumps (120 of them module snapshots), 917 MB, the track byte-identical to the reference run's. Calls: `kspline` and `ksplint` 807 each, `tpgrad` 2,050, `qatm` 624, `qenv` 576, `envint` 28 (with 12,158 `ratext` calls inside), `gettau`, `tauintnew`, and `findsh` 12 each, `surfbc` 11, `stitch` 2 (model 289, `putstore`), `starin` 2 (model 0), `getmodel2`, `rscale`, and `hra` 1 each.
- **`build/record/g2/m151/`:** `--set g2/m151 build 'kspline@100000' 'ksplint@100000' 'tpgrad@100000' "qenv+*@100000$L" "qatm+*@100000,4$L" --models 151`: every call of model 151 of `tpgrad` (3,926), `qenv` (1,738), `kspline` and `ksplint` (3 each), and every fourth of `qatm` (783); 6,453 dumps, 861 MB. `kspline` and `ksplint` are called almost only by `eqscve` (the SCV EOS of `eqstat2`'s chain), in the early models (the 7.3 million calls of the run fall in models 0 to about 60), so the ten models' 807 calls stand for them.
- **`bsstep` and `mmid` are not recorded on their own:** They take the derivative routine as an argument (`EXTERNAL DERIV`), and are tested inside `envint`, which calls them on every step of each recorded call.

## What the replays fixed

pyrec does what the Fortran does in these places, where a first translation did not:

1. **`starin` follows Fortran's precedence: `.NEQV.` binds less tightly than `.OR.`.** `IF(.NOT.LMIXL .OR. LEXCOM0.NEQV.LEXCOM)` is `(.NOT.LMIXL .OR. LEXCOM0) .NEQV. LEXCOM`; read the other way, it wrote the warning "ERROR IN SUBROUTINE STARIN ... USER PARAMETERS OF WRONG TYPE" that YREC does not write in the solar run (the start model's mixing length is 1.853, the run's 1.708: `LMIXL` is false, both `LEXCOM`s true). The line carries a `# Suspected bug` comment (the intent is probably `.NOT.LMIXL .OR. (LEXCOM0 .NEQV. LEXCOM)`). It is the only `.EQV.`/`.NEQV.` mixed with `.OR.` or `.AND.` in YREC's source.
2. **`getmodel2` reads each number in one correctly rounded conversion.** Taking the mantissa and multiplying it by `10.0 ** exponent` differs from gfortran's read in the last bit (6 of the start model's arrays: `hl`, `hcomp`, `cfenv`, `tlumx`, `ddage`, `wmax`, up to 2e-16 relative).
3. **gfortran's vectorized libm (libmvec),** through `pyrec/support/libmvec.py`. Found with `gfortran -O3 -fopt-info-vec` on each file of the group, and `nm` for `_ZGV` symbols: `gettau` (two loops, `EXP`, Fortran lines 144 and 166), `stitch` (`DEXP`, line 179), `rscale` (`EXP` and `LOG10` in loop 90, line 366), `starin` (`10.0D0**(2.0D0*HR(J))`, line 833, `_ZGVbN2vv_pow`). Each calls libmvec's function for the iterations gfortran sends through it (all but an odd last one: `libmvec.vector_loop(first, last, i)`). The loops of `rscale` and `starin` do not run in the solar run (the core-mass rescaling, `RESCAL(4)`; rotation); `gettau`'s and `stitch`'s run and agree.
4. **Integer powers by squaring,** as gfortran computes them: `ksplint` (`A**3`, `B**3`, `H**2`), `tpgrad` (`T**3`, `CMIXL**2`), `bsstep` (`(H/NSEQ(I))**2`), `envint` (`T**3`, `(T**2)**2`, `CHT**2`, five places), `stitch` (`OMEGA(I)**2`, `R0(I)**3`). Each agreed on the recorded calls already (`pow` is nearly always correctly rounded), but not by construction.

`starin` calls `physic`, which calls `viscos` (group 3): `viscos`'s integer powers as products make `starin` agree with the Fortran in every output.

## The tests

`tests/test_envelope.py`: every recorded call replayed through the f2py-isolated Fortran and through pyrec; every output compared with the run's, NaN-safe; pyrec against the f2py replay, output by output; the routines that write (`envint`, `gettau`, `surfbc`, `stitch`, `rscale`, `getmodel2`, `starin`) in `record_calls.py`'s sandbox, their texts compared Fortran against pyrec. The routines with kernels, their own or their callees' (`test_envelope.py`'s `KERNELS` and `NUMBA_SIDE`), are tested on the Numba path; the others (few calls, file I/O, or strings) on the plain path; `--plain` adds the plain path where Numba runs, and the comparison of the two to the last bit. `envint` is replayed through its chain, with every recorded call of `envint` (28), `qenv` (576, and 1,738 of model 151), `qatm` (624 and 783), `ratext` (12,158), `hra` (1), and their callers `gettau`, `surfbc`, and `starin`.

**The tables a dump leaves out are not all constant.** `scveos_mod`'s `tablex`, `tabley`, and `tablenv` (the SCV EOS tables, recomputed for the envelope's composition) change between models, and `esk` and `epl` are the EOS's work arrays: The test fills each dump from the first recorded call of the same routine in the same model (which holds them all; checked by a test).

**State a dump cannot hold.** `eqsaha` keeps its last solution as the next call's starting guess, `envint` keeps `TAUP`, `OP`, and `DP` from its last step (the atmosphere's first step reads them: `atmstruct_mod.atmor(1)`, the optical-depth step), and `ratext` its tableau between the calls of one step. So each side replays a routine's calls as one sequence, in the recorded order, the f2py extension from its initial state, pyrec from its own (every SAVE'd local of `eqsaha`, `envint`, `qatm`, `ratext`, `mmid`, `gettau`, `surfbc`, `stitch`, `starin` reset to its value at import before each side).

**The files read.** In the sandbox (a fresh folder per call), `condopacp`'s first call would find no table (its unit `IcondOpacP`, read once into SAVE'd locals) and `getmodel2` no start model on `IFIRST` (which the run's `parmin` opened): The test's `Sandbox` (a subclass of `record_calls.Sandbox`) leaves those two units closed and links `fort.75` and `fort.12` in the folder to the table and the start model. In a fresh process the envelope never reads `condopacp`'s table (every envelope point lies below log ρ = −6), so the kernels would send every derivative call to the plain code; the test reads the table first (`prime_condopacp`), and `test_chain_stops` keeps the unprimed case.

| Routine | Calls | f2py against the run | Plain against the run | Plain against f2py | Numba |
| --- | --- | --- | --- | --- | --- |
| `kspline` | 807 (+3, model 151) | 0 | 0 | 0 | 0, bit-identical |
| `ksplint` | 807 (+3) | 0 | 0 | 0 | 0, bit-identical |
| `hra` | 1 | 0 | 0 | 0 | (none) |
| `ratext` | 12,158 | 0 | 0 | 0 | (none) |
| `tpgrad` | 2,050 (+3,926) | 0 | 0 | 0 | 0, bit-identical |
| `findsh` | 12 | 0 | 0 | 0 | (none) |
| `tauintnew` | 12 | 0 | 0 | 0 | (none) |
| `qatm` | 624 (+783) | 2 outputs differ (hidden state) | the same 2, equal to f2py's | 0 | bit-identical |
| `qenv` | 576 (+1,738) | 1 output differs (hidden state) | the same 1 | 0 | bit-identical |
| `envint` (with `bsstep`, `mmid`, `ratext`, `qatm`, `qenv`) | 28 | 2 outputs differ (hidden state) | the same 2 | 0 | bit-identical |
| `gettau` | 12 | 2 (hidden state) | the same 2 | 0 | bit-identical |
| `surfbc` | 11 | 2 (hidden state) | the same 2 | 0 | bit-identical |
| `stitch` | 2 | 1 (hidden state) | the same 1 | 0 | (none) |
| `getmodel2` | 1 | 0 | 0 | 0 | (none) |
| `rscale` | 1 | 0 | 0 | 0 | (none) |
| `starin` | 2 | 1 (hidden state) | the same 1 | 0 | (none) |

`hra` and `ratext` have kernels and are tested on the Numba path; the table's columns were filled before their kernels existed, so their Numba cells say none. The outputs that differ from the recording on both sides: `ksaha` (the count of Saha iterations, from `eqsaha`'s starting guess), `atmprt_mod.afxion` (3e-10 absolute: the ionization fractions, the same), `atmstruct_mod.atmor` (the atmosphere's first optical-depth step, from `envint`'s SAVE'd `TAUP` and `OP`), and in `gettau`'s calls `envstruct_mod.envr(1)` (one element, 1.4e-10 in the run against 0 in both replays, also from `envint`'s SAVE'd state; not traced further). Texts: Every file and the screen agree, Fortran against pyrec, on every call. The twelve modules hold no DATA initializers to compare; their variables are compared as the routines' inputs and outputs.

**The chain's stops.** `test_chain_stops` takes `envint`'s first two calls with the n-th derivative call of each chain forced to stop at each stage, and step by step: 15 cases, equal to the last bit.

## The kernels

One call of `envint` runs each of its two integration loops (the atmosphere's and the envelope's) as one kernel call from Python (`envint.py`: `_atm_loop_k`, `_env_loop_k`; `bsstep.Chain`, the Python driver): the loop, `bsstep`'s step, `mmid`, `qatm`'s or `qenv`'s derivative, `eqstat`'s dispatch (`eqstat._eqstat_k`), `eqstat2`'s chain, `getopac`'s and `tpgrad`'s kernels, with `ratext` and `hra`. Where a step writes output (`LPRT` with `LSTATM` or `LSTENV` and not `LSTCH`), the loops run step by step through `Chain.step`; the pulsation file's points are kept inside the two loop kernels and written after them. A derivative call the kernels do not cover stops the loop at a stage (`getopac`'s fast path not taken; the EOS has a message or a status; `getopac`'s kernel stopped in `condopacp`; `tpgrad` sent the call back); the driver writes the module state back, `_qenv_plain` or `_qatm_plain` finishes that call from its stage, and the loop resumes inside or after `bsstep`'s step. Also kernels: `_kspline_nb`, `_ksplint_nb` (returns `(y, stop)`, the plain code writing the message and stopping), and `_tpgrad_nb` (the spots, `SPOTF` ≠ 0, the negative square root's stop, and the cubic's non-convergence sent to the plain code, by a status), and `gettau`'s two copy loops (`_gettau_interior_nb`, `_gettau_envelope_nb`, with libmvec's `exp`).

## The utilities

`tests/test_env_util.py`: `qenv._opac_ok` against `getopac.fast_path` on 601 log T × 4 Z, `eqstat._eqstat_k` against `eqstat.eqstat` on 40 recorded calls, `hra._hra_nb` against the Fortran on 81 optical depths, and three of the opacity utilities ([replays-opacity.md](replays-opacity.md)).

## Open

- `bsstep` and `mmid` are tested only inside `envint`.
- **Untested paths:** `tpgrad`'s spots (`SPOTF` ≠ 0, which the kernel sends to the plain code) and its two stops; `qatm`'s `KTTAU` 1 and 2; `rscale`'s core-mass rescaling and `starin`'s rotation (the libmvec loops there); `getyrec7` (the YREC7 model format).
