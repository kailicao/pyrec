"""The base of every family: compiled or plain, its kernel, and its chains.

A family holds read-only data (tables) and caches it can rebuild, never the
star's state. Its hot path is a static method of the
derived class, compiled by Numba when `is_compiled`; a plain-Python family
works too, with a speed warning, and makes plain every compiled chain that
would call it.

INTERFACE POINT, not decided: how a compiled family plugs into a compiled
chain (the solver's loop over the points calling eos, opacity, network, ...).
The options were prototyped (dispatcher arguments, generated source; the
latter is used, pyrec_oop.gen). Here only the hooks are fixed: `kernel` (the compiled hot path,
or None), `kernel_args()` (the read-only data the kernel takes as arguments,
e.g. a named tuple of table arrays), and `chain_kernels()` (the kernels this
family's own chains call, so that a generated tree can show what becomes
plain when one family is plain).

Classes
-------
Family : The base class of the eleven families.
PlainFamilyWarning : The warning a plain family on a compiled chain gives.

"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any


class PlainFamilyWarning(UserWarning):
    """A family without a compiled kernel: the chains that call it run plain (slow)."""


class Family:
    """The base class of the families (eos, opacity, ..., rezoner).

    Attributes
    ----------
    NAME : str
        The family's name ('eos', 'opacity', ...), set by each base class.
    ROUTINES : tuple of str
        The pyrec files whose behavior the default reproduces (the design
        page's family table).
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
    warn_if_plain : Warn once when a plain family sits on a compiled chain.

    """

    NAME = ''
    ROUTINES: tuple[str, ...] = ()
    is_compiled: bool = False
    kernel: Callable | None = None

    def __call__(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__}: the {self.NAME} family's __call__ "
                                  f"(to wrap pyrec's {', '.join(self.ROUTINES)})")

    def kernel_args(self) -> tuple[Any, ...]:
        """INTERFACE POINT: the read-only arguments the kernel takes after the star's arrays.

        Returns
        -------
        tuple
            Tables and settings, as arrays or named tuples of arrays (no
            structrefs, no jitclass: Numba lessons); empty by default.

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

    def warn_if_plain(self) -> None:
        """Warn (once per class) that this family is plain Python, so its chains run slowly."""

        if not self.is_compiled:
            warnings.warn(f"{type(self).__name__} ({self.NAME}) is plain Python: the compiled chains that call it "
                          'run plain (slow)', PlainFamilyWarning, stacklevel=2)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(family={self.NAME!r}, compiled={self.is_compiled})"
