# Writing a family

A family is one piece of a star's physics or numerics: the equation of state, the opacity, the burning, the solver. A run holds one family in each of eleven slots, YREC's defaults unless the run is given others. This page says what a family provides, shows one written from nothing, and lists the families pyrec already holds. The design behind it is in [the design](design.md); the base classes' docstrings (`pyrec/physics/__init__.py`, `pyrec/numerics/__init__.py`) are the reference.

## The slots

| Slot | Base class | YREC's default | Other families in pyrec |
|---|---|---|---|
| `eos` | `EOSBase` | `physics.eos.EOS` | `physics.eos_blend.BlendedEOS` (a table blended in above a density), `physics.eos_core.HeliumCoreEOS` (OPAL's table corrected where helium burns to metals), `mesa.families.MesaEOS` (MESA's, optional) |
| `opacity` | `OpacityBase` | `physics.opacity.Opacity` | `physics.aesopus.AesopusOpacity`, `physics.conduction.ConductiveOpacity`, `user_families.ScaledOpacity`, `user_families.KramersOpacity`, `physics.jax_opacity.JaxOpacity` (in JAX, optional), `mesa.families.MesaOpacity` (MESA's, optional) |
| `atmosphere` | `AtmosphereBase` | `physics.atmosphere.Atmosphere` | `physics.atmosphere.GrayAtmosphere` |
| `network` | `NetworkBase` | `physics.network.Network` | `physics.neutrinos.ScaledNeutrinos`, `physics.rates.TabulatedRates` (with MESA's rates from `mesa.rates.rate_factors`, or NACRE II's from MESA's data by `mesa.rates.nacre2_factors`, optional), `physics.extra_energy.ExtraEnergy`, `mesa.families.MesaScreening` (MESA's screening, optional) |
| `convection` | `ConvectionBase` | `physics.convection.Convection` | `physics.overshoot.ExponentialOvershoot` (one f and f0, or the core's and the envelope's each with its own), `physics.thermohaline.Thermohaline` (alone or beside an overshoot's) |
| `diffusion`, `rotation` | `DiffusionBase`, `RotationBase` | `physics.diffusion.Diffusion`, `physics.rotation.Rotation` | none yet |
| `mass_loss` | `MassLossBase` | `physics.mass_loss.MassLoss` | `physics.mass_loss.MassLossFromConvectionZone` (no loss in a step where the star has no surface convection zone, where YREC stops) |
| `solver`, `timestep`, `rezoner` | `SolverBase`, `TimestepBase`, `RezonerBase` (`pyrec/numerics/`) | `numerics.solver.Solver`, `numerics.timestep.Timestep`, `numerics.rezoner.Rezoner` | `numerics.rezoner.AccretingRezoner` (for a star that gains mass) |

A run takes a family for any slot by name:

```python
import pyrec
from pyrec.physics.neutrinos import ScaledNeutrinos

model = pyrec.run('case.yaml', 'out', families={'network': ScaledNeutrinos(2.0)})
```

**Where your own class goes:** in a file that Python can import (`my_families.py`, in a folder on `PYTHONPATH`), not in the script or notebook that calls `pyrec.run`. A local family (its compiled chains import its kernel by name) is refused from the script at the first run; any other family, a control, a hook, or a stop would work in the first run, but every later one, and every point of a parallel grid, runs in a new process, which imports the class by its module's name.

**One family a slot.** The other families in a row of the table are alternatives, not additions: `ScaledNeutrinos`, `TabulatedRates`, and `ExtraEnergy` each take the `network` slot, so a run holds one of them. To have two at once, write a family that does both, for example a subclass of one whose `point` applies the other's change too; pyrec has no composition of families yet.

**MESA's physics** (`pyrec/mesa/`, optional): The families marked MESA's call MESA's own modules (eos, kap, rates, and its screening) through a small Fortran library compiled against a MESA installation (`pyrec/mesa/build.sh`, which names the installation and its SDK by `PYREC_MESA_DIR` and `PYREC_MESA_SDK`, never `MESA_DIR`); a run with one needs `PYREC_MESA_DIR` and `PYREC_MESA_LIB`, the library's folder. Their compiled `point` calls MESA through ctypes, so Numba does not cache the chains of a run that installs one: Each process compiles them anew (about 30 seconds). They change the physics by design, so their checks are against MESA itself and against YREC's physics, not to the bit (`tests/test_mesa_families.py`, `tests/test_mesa_rates.py`).

## Local families and stage families

The five **local families** (`eos`, `opacity`, `atmosphere`, `network`, `convection`) compute at one point at a time, and the compiled loops (the chains over the shells, and the atmosphere's and envelope's integrations) call them at every point. Four of their base classes fix a static method `point` (the signature, the units, and the results are in its docstring), which the chains call compiled; the atmosphere's fixes its two integrands instead (`atmosphere_point`, `envelope_point`). A local family also works on arrays without a model, after `pyrec.setup(config)` has loaded the tables YREC's defaults read: `Opacity()(log_rho, log_t, x, z)` ([an example](options.md#the-equation-of-state-and-the-opacity-on-arrays)). The order of the arguments is each method's own, as its docstring gives it: The EOS's `point` takes log T before log P, as YREC's EQSTAT does, and its `__call__` log P before log T. The other six (`diffusion`, `rotation`, `mass_loss`, `solver`, `timestep`, `rezoner`) are **stage families**: The `Model`'s stages call them on the `State` (each base class's `__call__`), the diffusion inside MIX, which runs more than once a step.

## A local family from nothing

`pyrec.user_families.KramersOpacity` is an opacity that uses nothing of YREC's: electron scattering and Kramers' free-free law. Its whole code is the pattern. It is for evaluations on a grid, and for the pattern itself: with no opacity of the atmosphere's ions and molecules, a case run with it does not converge (in the ZAMS case's first step, Dec 17, 2026).

```python
import math
from pyrec.physics import OpacityBase
from pyrec.support import accel


class KramersOpacity(OpacityBase):
    def __init__(self, kappa_ff: float = 3.68e22):
        super().__init__()
        self.kappa_ff = float(kappa_ff)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        (kappa_ff,) = data
        es = 0.2 * (1.0 + x)
        ff = kappa_ff * (1.0 - z) * (1.0 + x) * 10.0 ** (log_density - 3.5 * log_temperature)
        kappa = es + ff
        return kappa, math.log10(kappa), ff / kappa, -3.5 * ff / kappa, 0

    def kernel_args(self) -> tuple:
        return (self.kappa_ff,)

    def plain(self, log_density, log_temperature, x, z, composition, ionization):
        point = getattr(type(self).point, 'py_func', type(self).point)
        return point(log_density, log_temperature, x, z, composition, ionization, self.kernel_args())[:4]
```

What each part is for:

- **`point`** is a static method, compiled with `accel.njit(inline="always", _nrt=False)`: Numba's options for every kernel of pyrec, inlined into the chains, and with no arrays made inside (no runtime). It returns what `OpacityBase.point`'s docstring lists: kappa, log10 kappa, the two logarithmic derivatives, and a status (0: served).
- **`kernel_args()`** gives `point` its data: the family's settings and tables, as a tuple of scalars and arrays. A compiled function cannot read the family's attributes, so everything `point` needs goes through `data`.
- **`plain`** is the same computation for the calls outside the compiled chains (a point the chains send back, a run without Numba). Override `point` and `plain` together: A class with a `plain` alone inherits a `point` that still serves nearly every call, so its change is not seen (pyrec warns). Here it calls `point`'s Python function.
- **`serves`** (not needed here) says, in the array call, at which points `point` applies; the default, `True`, is every point. In a run, the chains send every point to the `point` of an opacity that is neither YREC's nor derived from it, whatever its `serves`, and its status says where it does not serve one (its `plain` then serves it). The other local families' `serves` have other roles, given in their base classes' docstrings: The network's is compiled and asked point by point, and the EOS's and the convection's say once a call whether the chains serve at all.
- **A point no code of the family serves:** The network's `plain` raises `PointFailure` (`pyrec.support.hook`); an opacity's gives NaN (caught in the interior, for a family with a `serves` of its own, not one that keeps `Opacity`'s). The solver then treats the step as one that did not converge: It is retried from its start with half its length, up to five times, as YREC retries a step whose equation of state gave a NaN, and the `.short` file says so (`USER FAMILY FAILED AT SHELL`). An array call gives NaN at that point.

A family derived from YREC's default (`ScaledOpacity`, in the same module) calls the default's kernel inside its own `point` and keeps the default's data beside its own: the same pattern, with YREC's work underneath.

```python
import math
from pyrec.physics.opacity import Opacity
from pyrec.support import accel

_default_point = Opacity.point           # by a module-level name, which the compiled chains can read


class ScaledOpacity(Opacity):
    def __init__(self, factor: float = 1.0):
        super().__init__()
        self.factor = float(factor)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        d, factor, log_factor = data
        o, ol, qod, qot, status = _default_point(log_density, log_temperature, x, z, composition, ionization, d)
        return o * factor, ol + log_factor, qod, qot, status

    def kernel_args(self):
        return (super().kernel_args(), self.factor, math.log10(self.factor))

    def kernel_args_out(self, data) -> None:
        super().kernel_args_out(data[0])

    def plain(self, log_density, log_temperature, x, z, composition, ionization):
        o, ol, qod, qot = super().plain(log_density, log_temperature, x, z, composition, ionization)
        return o * self.factor, ol + math.log10(self.factor), qod, qot
```

**`kernel_args_out(data)`** hands the kernel's saved state back to the module that keeps it. A family that puts the default's data beside its own must pass the default's part on, as here.

## A plain family

A family whose `point` is a plain Python function works too: pyrec warns once (`PlainFamilyWarning`), and every chain that calls it runs as plain Python, many times slower. It is the quickest way to try an idea; compile it once it works. `physics.jax_opacity.JaxOpacity` is a plain family by necessity, since JAX cannot be called from compiled code: YREC's opacity tabulated once and interpolated by JAX, whose derivatives (with respect to the point and to the table) are its reason to exist; its uses are evaluations and gradients outside a run.

## Stage families, controls, hooks, and stops

A stage family subclasses its base class and provides `__call__` with the signature its docstring gives; YREC's defaults (`pyrec/physics/diffusion.py` and the others) and `MassLossFromConvectionZone` are the stage families so far. A local family can also add to a stage's work: `ExponentialOvershoot` is a convection family whose `mixing_coefficients` gives diffusive mixing, which the composition's stage (MIX's work, `pyrec/mixing.py`) applies after the convective zones are mixed and before settling. What changes a run without being a piece of physics goes to `pyrec.run` as a control (a callable on the `Model` before each step, which may return values for the history row), a hook (after a stage), or a stop (which ends the kind card); `pyrec/user_families.py` has one of each.

## Where a family's data hold

A family can declare the ranges its tables cover, and its mixture of metals, by a `domain()` that gives a `pyrec.domain.Domain`: `Domain(ranges=({'log_temperature': (3.75, 8.7), 'log_r': (-8.0, 1.0)},), mixture='GS98')`, for one table; a point is covered if one of the tables covers it. Nothing is checked unless a run asks: `stops=[pyrec.domain.OutsideDomain()]` ends it at the first model with a shell outside a declared domain, in a line that names the family and the shell, and `OutsideDomain(warn=True)` warns once and goes on. `pyrec.domain.check_mixtures(physics)` raises an error when two families declare different mixtures.

YREC's opacity declares its two tables' ranges, `ConductiveOpacity` the same ones, and `MesaOpacity` its mixture. The other families declare nothing yet.

## Checking a family

- A family that changes nothing should give YREC's run byte for byte: `ScaledOpacity(1.0)` and `ScaledNeutrinos(1.0)` do, and their tests (`tests/test_run_config.py`, `tests/test_neutrinos.py`) show how to compare two runs' `.track` files.
- A family's derivatives can be checked against finite differences on a grid, as `tests/test_run_config.py`'s test of `KramersOpacity` does.
