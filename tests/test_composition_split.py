"""MIX's sequence, as YREC runs it, against the translated mix and the families' composition operator, bit for bit,
with the switches the two whole runs do not set.

A run of YREC's code path (the translated main with PYREC_FAMILIES=0, so that the translated main.step and crrect call
mix) is stopped at its first calls of MIX: at level 1 in the 1 Msun ZAMS case, at levels 1, 3, and 4 in the solar model
(Test_solarGS98_base). At each, the translated code's whole state (every module's arrays and scalars, the call's arrays)
is saved, and for each variant of the switches (none; DPENV = 0.7; LSEMIC; LDIFY with GRSETT and with MICRODIFF; LMDOT
with DMDT0 > 0; DPENV, LSEMIC, and LDIFY together) three versions run from that state:

- the reference, `_ref_mix`: the translated MIX with the network's burn and the diffusion's settling, which its hooks
  call, written out, kept here frozen;
- the translated `mix.mix`;
- `pyrec.mixing.advance_composition` through YREC's families (Physics.yrec()), when the module exists.

Each leaves the translated code's state, the call's arrays, the returned values, and the lines written to the output
units; the three must agree to the last bit (an exception, by its type and text). Then the state is put back, and the
run goes on with the translated mix, until the calls checked are done. Python against Python: no Fortran runs.

The run happens in a child process (this file run as a script), so that the package's modules start fresh; the test
reads its report. It needs YREC's clone beside the repository (`../yrec`: the sample case, the test suite, the inputs
and start models) and takes about a minute or two.

Functions
---------
test_composition_split : The check, for both cases.

"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
YREC = Path(os.environ.get('YREC', REPO.parent / 'yrec'))
CASES = {
    'zams': (YREC / 'sample_cases' / 'lowerMS' / 'SamplelowerMS_m1p0feh+0p0GS98_base_ZAMS', 4),
    'solar': (YREC / 'testsuite' / 'Test_solarGS98_base', 7),
}
# The variants of the switches: (name, {nmlpar_mod name: value}); compacc's deuterium (12) is set with LMDOT.
VARIANTS = (
    ('none', {}),
    ('dpenv', {'dpenv': 0.7}),
    ('lsemic', {'lsemic': True}),
    ('ldify_grsett', {'ldify': True, 'lnewdif': False}),
    ('ldify_microdiff', {'ldify': True, 'lnewdif': True}),
    ('lmdot', {'lmdot': True, 'dmdt0': 1.0e-9}),
    ('dpenv_lsemic_ldify', {'dpenv': 0.7, 'lsemic': True, 'ldify': True, 'lnewdif': False}),
)
LARGE = 400_000      # module arrays above this many elements (the tables) are read only: not saved


# --- The reference: MIX with its hooks written out, frozen --------------------------------------------------------

def _ref_settle(delts, hcomp, hd, hp, hr, hs, hs1, hstot, ht, lc, m, jenv):
    """The reference's mix._settle (mix.f lines 405-465), reading MIX's LCC from pyrec._translated.convection.mix."""
    from pyrec._translated.io import constants_mod as c, iounits_mod, nmlpar_mod as nml
    from pyrec.support import libmvec
    from pyrec._translated.convection import mix as M
    from pyrec._translated.diffusion.grsett import grsett
    from pyrec._translated.diffusion.microdiff import microdiff
    if hcomp[1, 1] < nml.xmin:
        nml.ldify = False
        return
    stot = math.exp(c.cln * hstot)
    for i in range(1, m + 1):
        vexp = libmvec.exp if libmvec.vector_loop(1, m, i) else math.exp
        M.hqpr[i] = -vexp(c.cln * (hd[i] + c.cgl + hs[i] - 2.0 * hr[i] - hp[i]))
    if not lc[m]:
        iounits_mod.write(iounits_mod.ishort, " NO SURFACE CZ - DIFFUSION NOT MEANINGFUL")
        return
    for j in range(jenv, 0, -1):
        if hcomp[2, j] > nml.ymin:
            break
    else:
        return
    fm = (stot - hs1[j]) / stot
    tscale = 4.348e21 * c.csecyr * fm / math.exp(c.cln * 1.5 * ht[j])
    dtmax = nml.dt_gs * tscale
    nstep = int(delts / dtmax)
    if math.fmod(delts, dtmax) != 0.0 or nstep == 0:
        nstep = nstep + 1
    dt = delts / float(nstep)
    for _ in range(1, nstep + 1):
        if nml.lnewdif:
            microdiff(dt, hcomp, M.hqpr, hr, hd, hs1, ht, M.lcc, m, stot)
        else:
            grsett(dt, hcomp, M.hqpr, hr, hd, hs1, ht, M.lcc, m, stot)


def _ref_mix(delts, hcomp, hd, hl, hp, hr, hs, hs1, hs2, hstot, ht, itlvl, lc, m, ddage, jcore, jenv, mxzone, mxzon0,
             teffl, cmixl):
    """The reference mix (mix.f lines 115-505), its hooks written out as the defaults ran them: the network's burn
    (mix_burn with DDAGE = DELTS / CSECYR), the diffusion's settling (_ref_settle), the deuterium (mix_dburn)."""
    from pyrec.support import accel
    from pyrec._translated.io import constants_mod as c, iounits_mod, nmlpar_mod as nml
    from pyrec._translated.convection import mix as M
    from pyrec._translated.convection.convec import convec
    from pyrec._translated.convection.sconvec import sconvec
    nspec = 15 if nml.lexcom else 11
    ddage = delts / c.csecyr
    lcc = M.lcc
    if nml.dpenv < 1.0 and itlvl > 1:
        hsmax = nml.dpenv * math.exp(c.cln * hstot)
        for i in range(1, m + 1):
            if hs1[i] > hsmax:
                for j in range(i, m + 1):
                    lcc[j] = lc[j]
                break
            else:
                lcc[i] = True
    else:
        lcc[1:m + 1] = lc[1:m + 1]
    jcore, jenv, nrzone, nzone, nzone0 = convec(hcomp, hd, hp, hr, hs, ht, lcc, m, M.mrzone, mxzone, mxzon0, jcore,
                                                jenv, 0, 0, 0)
    M.mix_burn(hcomp, hd, ht, hs2, m, itlvl, delts / c.csecyr, nrzone, nzone, mxzone)
    if nml.lsemic:
        if itlvl > 1:
            nzone = sconvec(delts, hcomp, hd, hl, hp, hr, hs, ht, m, mxzone, nzone, teffl, cmixl)
    if nml.lsemic or itlvl == 1:
        (M._mix_zones_mean_nb if accel.USE_NUMBA else M.mix_zones_mean)(hcomp, hs2, mxzone, nzone, nspec, M.xsum)
    if nzone >= 1:
        iounits_mod.write(iounits_mod.ishort, M.mix_zone_line(mxzone, nzone))
    if nml.ldify:
        _ref_settle(delts, hcomp, hd, hp, hr, hs, hs1, hstot, ht, lc, m, jenv)
    (M._mix_clean_nb if accel.USE_NUMBA else M.mix_clean)(hcomp, m, nspec)
    if nml.dpenv < 1.0 and itlvl > 1:
        jcore, jenv, nrzone, nzone, nzone0 = convec(hcomp, hd, hp, hr, hs, ht, lc, m, M.mrzone, mxzone, mxzon0,
                                                    jcore, jenv, nrzone, nzone, nzone0)
    if nml.lexcom:
        M.mix_dburn(hcomp, ht, hs2, m, delts / c.csecyr, nrzone, nzone, mxzone)
    return ddage, jcore, jenv


# --- The child process: the run, stopped at MIX's calls --------------------------------------------------------------

class _Done(BaseException):
    """The calls checked are done: the run stops."""


def _module_state() -> dict:
    """Every pyrec module's arrays (but the large tables) and scalars, copied."""
    out = {}
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith('pyrec.'):
            continue
        for k, v in list(vars(mod).items()):
            if k.startswith('__'):
                continue
            if isinstance(v, np.ndarray):
                if v.size <= LARGE:
                    out[(name, k)] = v.copy()
            elif isinstance(v, (bool, int, float, str, np.generic)):
                out[(name, k)] = v
    return out


def _restore(saved: dict) -> None:
    for (name, k), v in saved.items():
        mod = sys.modules[name]
        cur = getattr(mod, k, None)
        if isinstance(v, np.ndarray):
            if isinstance(cur, np.ndarray) and cur.shape == v.shape and cur.dtype == v.dtype:
                if cur is not v:
                    cur[...] = v
            else:
                setattr(mod, k, v.copy())
        else:
            setattr(mod, k, v)


def _same(a, b) -> bool:
    """Equal to the last bit (arrays: shape, type, and bytes; floats: NaN equal to NaN; integers of any type)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)) \
            and not isinstance(a, (bool, np.bool_)) and not isinstance(b, (bool, np.bool_)):
        return int(a) == int(b)
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return type(a) is type(b) and a == b


def _differences(x: dict, y: dict) -> list:
    keys = set(x) | set(y)
    return sorted(str(k) for k in keys if k not in x or k not in y or not _same(x[k], y[k]))


def _child(case: str, out: str) -> None:
    import shutil
    stem, ncalls = CASES[case]
    work = Path(out).parent / f'run-{case}'
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    start = work / 'start'
    subprocess.run(['cp', '-rs', str(YREC / 'startmodels'), str(start)], check=True)
    os.environ.update(YREC_INPUT=str(YREC / 'input'), YREC_START=str(start), YREC_OUTPUT=str(work),
                      PYREC_FAMILIES='0', PYREC_IO='text')
    os.chdir(work)
    sys.argv = ['pyrec', f'{stem}.nml1', f'{stem}.nml2']

    from pyrec._translated.solver import crrect as crrect_m
    from pyrec._translated.io import iounits_mod, nmlpar_mod as nml
    from pyrec._translated.control import main as main_m
    from pyrec._translated.convection import mix as mix_m
    try:
        from pyrec import mixing
        from pyrec.physics import Physics
        physics = Physics.yrec()
    except ImportError:
        mixing = physics = None
    current = mix_m.mix
    lines: list = []
    real_write = iounits_mod.write

    def write(unit, text):
        if lines is not None and unit != 6 and unit != '*':
            lines.append((unit, text))
        return real_write(unit, text)

    iounits_mod.write = write
    report = []
    names = ('delts', 'hcomp', 'hd', 'hl', 'hp', 'hr', 'hs', 'hs1', 'hs2', 'hstot', 'ht', 'itlvl', 'lc', 'm',
             'ddage', 'jcore', 'jenv', 'mxzone', 'mxzon0', 'teffl', 'cmixl')

    def families(*args):
        """The composition operator through YREC's families, on a State-like view of MIX's arguments, the zones
        written where MIX's caller keeps them (mxzone, mxzon0 as passed; MRZONE, MIX's own)."""
        from types import SimpleNamespace
        from pyrec._translated.io import constants_mod
        from pyrec._translated.solver import oldmod_mod
        a = dict(zip(names, args))
        st = SimpleNamespace(
            composition=a['hcomp'], log_density=a['hd'], luminosity=a['hl'], log_pressure=a['hp'],
            log_radius=a['hr'], log_mass=a['hs'], shell_mass=a['hs1'], mass_between_centers=a['hs2'],
            log_total_mass=a['hstot'], log_temperature=a['ht'], convective=a['lc'], n_shells=a['m'],
            log_teff=a['teffl'], mixing_length=a['cmixl'], old_composition=oldmod_mod.hcompp,
            settling_on=bool(nml.ldify))
        out = mixing.Zones(mix_m.mrzone, 0, a['mxzone'], 0, a['mxzon0'], 0, a['jcore'], a['jenv'])
        zones = mixing.advance_composition(st, physics, a['delts'], a['itlvl'], out)
        return a['delts'] / constants_mod.csecyr, zones.core_shell, zones.envelope_base_shell

    versions = [('ref', _ref_mix), ('pyrec', current)] + ([('families', families)] if mixing is not None else [])

    def intercept(*args):
        n = len(report)
        if n >= ncalls * len(VARIANTS):
            raise _Done
        arrays = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
        saved = _module_state()
        for vname, setting in VARIANTS:
            results = {}
            for label, fn in versions:
                _restore(saved)
                for i, a in enumerate(args):
                    if isinstance(a, np.ndarray):
                        a[...] = arrays[i]
                for k, v in setting.items():
                    setattr(nml, k, v)
                if setting.get('lmdot'):
                    nml.compacc[12] = 2.0e-5
                del lines[:]
                try:
                    ret = list(fn(*args))
                except Exception as e:  # noqa: BLE001  (the versions must fail alike)
                    ret = [f'{type(e).__name__}: {e}']
                state = _module_state()
                state.update({('arg', names[i]): a.copy() for i, a in enumerate(args) if isinstance(a, np.ndarray)})
                state[('ret',)] = ret
                state[('lines',)] = list(lines)
                results[label] = state
            ref = results['ref']
            report.append({'case': case, 'call': n // len(VARIANTS),
                           'level': int(args[11]), 'variant': vname, 'ret': [str(x) for x in ref[('ret',)]],
                           'lines': len(ref[('lines',)]),
                           'diff': {label: _differences(ref, r) for label, r in results.items() if label != 'ref'}})
        _restore(saved)
        for i, a in enumerate(args):
            if isinstance(a, np.ndarray):
                a[...] = arrays[i]
        return current(*args)

    main_m.mix = intercept
    crrect_m.mix = intercept
    try:
        main_m.main()
    except _Done:
        pass
    except SystemExit:
        pass
    finally:
        iounits_mod.write = real_write
        lines = None
    Path(out).write_text(json.dumps(report, indent=1))


@pytest.mark.skipif(not (YREC / 'testsuite' / 'Test_solarGS98_base.nml1').exists(), reason="YREC's clone not found")
@pytest.mark.parametrize('case', sorted(CASES))
def test_composition_split(case, tmp_path):
    out = tmp_path / f'{case}.json'
    env = dict(os.environ, PYTHONPATH=str(REPO) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    r = subprocess.run([sys.executable, __file__, case, str(out)], env=env, capture_output=True, text=True,
                       timeout=3600)
    assert out.exists(), r.stdout[-3000:] + r.stderr[-3000:]
    report = json.loads(out.read_text())
    _, ncalls = CASES[case]
    assert len(report) == ncalls * len(VARIANTS), f'{len(report)} checks'
    bad = [x for x in report if any(x['diff'].values())]
    assert not bad, json.dumps(bad[:5], indent=1)
    levels = {x['level'] for x in report}
    assert levels == ({1} if case == 'zams' else {1, 3, 4}), levels


if __name__ == '__main__':
    _child(sys.argv[1], sys.argv[2])
