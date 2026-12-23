"""The base of every family: compiled or plain, its kernel, and its chains.

A family holds read-only data (tables) and caches it can rebuild, never the star's state. Its hot path is a static
method of the derived class, compiled by Numba when `is_compiled`; a plain-Python family works too, with a speed
warning, and makes plain every compiled chain that would call it. (A compiled chain is a compiled loop that calls
several families at each point, such as the solver's loop over the shells calling eos, opacity, and convection.)

What is settled for a family's author: the four local families' base classes with a `point` (EOSBase, OpacityBase,
NetworkBase, ConvectionBase in pyrec.physics) fix its compiled signature and results, and their `plain`, `serves`,
`kernel_args()` (the data `point` takes, e.g. a named tuple of table arrays, and for the opacity and the network saved
state), and, for those two, `kernel_args_out()` (what a kernel's data hands back to the translated modules after a
chain); a subclass that keeps them is called from the compiled chains, which reach a family through generated source
(pyrec.support.gen). AtmosphereBase, the fifth local family's, fixes its two compiled integrands instead
(`atmosphere_point`, `envelope_point`). The stage families are called on the State by the Model's stages (each base
class's `__call__`). What is still open is marked INTERFACE POINT below: `kernel`, the generic `kernel_args()` of a
family outside those, and `chain_kernels()` (the kernels this family's own chains call, so that the generated tree,
scripts/compiled_tree.py's map of what is compiled, can show what becomes plain when one family is plain).

Classes
-------
Family : The base class of the eleven families.
PointFailure : Raised by a network family of the user's at a point it cannot evaluate.
PlainFamilyWarning : The warning a plain family on a compiled chain gives.

Functions
---------
needs_setup : An error where YREC's constants and tables have not been loaded.

"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyrec.domain import Domain


class PointFailure(ArithmeticError):
    """A network family of the user's cannot evaluate a point, by its kernel or its plain code: `plain` raises this, and
    the solver ends the iteration as failed, so that the step is retried with half its length, as where YREC's equation
    of state gives a NaN (coefft, crrect). Elsewhere (the burning, the time step's helium-burning limit) nothing is
    retried: The run ends with a RuntimeError that says so. YREC's own network never raises it."""


class PlainFamilyWarning(UserWarning):
    """A family without a compiled kernel: the chains that call it run plain (slow)."""


def needs_setup(name: str) -> None:
    """RuntimeError where this process holds no setup: YREC's constants are then 0 and its tables empty, and a default
    family evaluated on its own would return wrong numbers without a word."""

    from pyrec._translated.io import constants_mod
    if constants_mod.cln == 0.0:
        raise RuntimeError(f"{name}: YREC's constants and tables are not loaded in this process; call "
                           "pyrec.setup(config) first (a run loads its own)")


class Family:
    """The base class of the families (eos, opacity, ..., rezoner).

    Attributes
    ----------
    NAME : str
        The family's name ('eos', 'opacity', ...), set by each base class.
    ROUTINES : tuple of str
        The translated files whose behavior the default reproduces (the map
        site's family table).
    is_compiled : bool
        Whether `kernel` is a compiled (Numba) function; default False.
    kernel : callable or None
        The hot path, a static method of the derived class (compiled when
        is_compiled). INTERFACE POINT: its calling convention inside chains
        is not decided.

    Methods
    -------
    __call__ : The family's computation, on arrays (each base class fixes the signature).
    kernel_args : The read-only data the kernel takes (INTERFACE POINT).
    chain_kernels : The other families' kernels this family's chains call (INTERFACE POINT).
    domain : Where the family's data hold (pyrec.domain), or None.
    warn_if_plain : Warn once when a plain family sits on a compiled chain.

    """

    NAME = ''
    ROUTINES: tuple[str, ...] = ()
    is_compiled: bool = False
    kernel: Callable | None = None

    def __init_subclass__(cls, **kwargs) -> None:
        """Warn of a class with a `plain` of its own and the `point` of the family it derives from, which still serves
        nearly every call (a class with its own `kernel_args` changes what that `point` reads)."""

        super().__init_subclass__(**kwargs)
        home = next((b for b in cls.__mro__ if 'point' in vars(b)), None)
        own = vars(cls)
        if ('plain' in own and 'kernel_args' not in own and home is not None and home is not cls
                and not home.__name__.endswith('Base')):
            warnings.warn(f"{cls.__name__} overrides `plain` but not `point`, which serves nearly every call: its "
                          "change will not be seen; override both (docs/families.md)", stacklevel=2)

    def __call__(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__}: the {self.NAME} family's __call__ "
                                  f"(to wrap the translated {', '.join(self.ROUTINES)})")

    def kernel_args(self) -> tuple[Any, ...]:
        """INTERFACE POINT: the read-only arguments the kernel takes after the star's arrays.

        Returns
        -------
        tuple
            Tables and settings, as arrays or named tuples of arrays (no
            structrefs, no jitclass: docs/speed.md, The compiled chains); empty by default.

        """
        return ()

    def chain_kernels(self) -> dict[str, Callable | None]:
        """INTERFACE POINT: the kernels of other families this family's chains call, by family name.

        Returns
        -------
        dict of str to callable or None
            None for a family whose kernel is missing (the chain then runs
            plain); empty for a family that calls no other.

        """
        return {}

    def domain(self) -> Domain | None:
        """Where the family's data hold, and their mixture (pyrec.domain.Domain), for the checks a run asks for
        (pyrec.domain.OutsideDomain); None, the default: not declared. Called in a run, with its tables loaded."""

        return None

    def warn_if_plain(self) -> None:
        """Warn (once per class) that this family is plain Python, so its chains run slowly."""

        if not self.is_compiled:
            warnings.warn(f"{type(self).__name__} ({self.NAME}) is plain Python: the compiled chains that call it "
                          'run plain (slow)', PlainFamilyWarning, stacklevel=2)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(family={self.NAME!r}, compiled={self.is_compiled})"
