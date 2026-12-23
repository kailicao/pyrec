"""Worked examples of what a user adds to a case run: a family in place of YREC's, a control, a stop, and a hook.

Each is passed to `pyrec.run` (`families=`, `controls=`, `stops=`, `hooks=`), and each is defined at the top of a
module, as anything sent to a run in a child process must be (by pickle). They are small on purpose: the pattern to
copy, and the objects the tests of these arguments run with.

    import pyrec
    from pyrec.user_families import ScaledOpacity, StopAtModel
    model = pyrec.run('case.yaml', 'out', families={'opacity': ScaledOpacity(1.1)}, stops=[StopAtModel(50)])

Classes
-------
ScaledOpacity : YREC's opacity times a constant factor (a family: a subclass with its own compiled `point`).
KramersOpacity : An opacity written from nothing (Kramers' free-free law and electron scattering): the base class's
    methods, and nothing of YREC's (docs/families.md).
SwapFamilyAt : A control that puts a family in place at a given model (the chains are generated anew with it).
StopAtModel : A stop that ends the kind card at a given model number.
MarkRows : A hook that adds a column to the history's rows.

"""

from __future__ import annotations

import math

from pyrec.physics import OpacityBase
from pyrec.physics.opacity import Opacity
from pyrec.support import accel

_default_point = Opacity.point           # by a module-level name, which the compiled chains can read


class ScaledOpacity(Opacity):
    """YREC's opacity (the default, getopac.f) times a constant factor; the logarithmic derivatives unchanged.

    The factor travels in the kernel's data, beside the default's (`kernel_args`), so that one compiled `point` serves
    every factor; a factor of 1 gives YREC's opacity to the last bit.

    """

    def __init__(self, factor: float = 1.0):
        super().__init__()
        self.factor = float(factor)
        self.log_factor = math.log10(self.factor)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        """The default's kernel on the default's data (data[0]), kappa times data[1] and log kappa plus data[2]."""
        d, factor, log_factor = data
        o, ol, qod, qot, status = _default_point(log_density, log_temperature, x, z, composition, ionization, d)
        return o * factor, ol + log_factor, qod, qot, status

    def kernel_args(self):
        return (super().kernel_args(), self.factor, self.log_factor)

    def kernel_args_out(self, data) -> None:
        super().kernel_args_out(data[0])

    def plain(self, log_density, log_temperature, x, z, composition, ionization):
        o, ol, qod, qot = super().plain(log_density, log_temperature, x, z, composition, ionization)
        return o * self.factor, ol + self.log_factor, qod, qot


class SwapFamilyAt:
    """A control: for the step that makes model `model_number` (the State's model number plus 1 when the step
    starts), the physics family `name` is replaced by `family`; the Model installs it before the step's next stage, so
    that the compiled chains are generated anew with it.

    """

    def __init__(self, model_number: int, name: str, family) -> None:
        self.model_number = int(model_number)
        self.name = name
        self.family = family

    def __call__(self, model) -> None:
        if model.state.model_number + 1 >= self.model_number and getattr(model.physics, self.name) is not self.family:
            setattr(model.physics, self.name, self.family)


class StopAtModel:
    """A stop: the kind card ends once the model number reaches `model_number`."""

    outcome = 'end_kind'

    def __init__(self, model_number: int) -> None:
        self.model_number = int(model_number)

    def __call__(self, model) -> bool:
        return model.state.model_number >= self.model_number


class MarkRows:
    """A hook: after the stage that adds the history's row ('timestep'), the row gets the column `name`, set to
    `value` (so that a run's rows show the hook ran at every step)."""

    def __init__(self, name: str = 'marked', value=True) -> None:
        self.name = name
        self.value = value

    def __call__(self, model, stage: str):
        if stage == 'timestep' and model.history.rows:
            model.history.rows[-1][self.name] = self.value
        return None


class KramersOpacity(OpacityBase):
    """kappa = 0.2 (1 + X) + kappa_ff (1 - Z) (1 + X) rho T^-3.5 (cm^2 g^-1): electron scattering and Kramers'
    free-free law, with `kappa_ff` 3.68e22 by default. An example of the methods a family provides (docs/families.md),
    not a physical model of a star's opacity: no bound-free, no molecules, no conduction.

    """

    def __init__(self, kappa_ff: float = 3.68e22):
        super().__init__()
        self.kappa_ff = float(kappa_ff)

    @staticmethod
    @accel.njit(inline="always", _nrt=False)
    def point(log_density, log_temperature, x, z, composition, ionization, data):
        """The opacity and its logarithmic derivatives at one point; status 0 (it serves every point)."""
        (kappa_ff,) = data
        es = 0.2 * (1.0 + x)
        ff = kappa_ff * (1.0 - z) * (1.0 + x) * 10.0 ** (log_density - 3.5 * log_temperature)
        kappa = es + ff
        return kappa, math.log10(kappa), ff / kappa, -3.5 * ff / kappa, 0

    def kernel_args(self) -> tuple:
        return (self.kappa_ff,)

    def plain(self, log_density, log_temperature, x, z, composition, ionization):
        point = getattr(type(self).point, 'py_func', type(self).point)     # the Python function, compiled or not
        return point(log_density, log_temperature, x, z, composition, ionization, self.kernel_args())[:4]
