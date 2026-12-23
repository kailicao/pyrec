"""Between the State (the star, pyrec.state) and the translated code's storage (main.MainLocals and the modules'
variables), for the default stage families.

The default families wrap the translated routines unchanged, and those routines read and write the translated modules
(oldmod_mod, entrop_mod, ...) besides their arguments. A State holds the module values a run carries (the fields whose
metadata names a module other than 'main'); a stage method loads them into the translated modules before calling the
translated routines (`load`) and reads them back after (`store`). Module values State does not hold (the settings in
nmlpar_mod, the routines' SAVE'd values, deuter_mod.jcz, ...) stay in the translated modules.

`view(ps)` gives a State whose arrays are the translated code's own (main.MainLocals's and the modules', no copy) and
whose scalars are copied, the run's path; `view(ps, copy=True)` a State of copies, standalone (for a check that a stage
method works on a State that shares nothing with the translated code; hook.STATE_COPY). `back(state, ps)` writes a State
into the translated code's storage (main.MainLocals and the modules). Scalars keep their Python or NumPy type both ways,
so that a round trip changes no bit and no type.

Functions
---------
view : A State over main.MainLocals and the translated modules.
back : A State written into main.MainLocals and the translated modules.
load : A State's module fields into the translated modules.
store : The translated modules into a State's module fields.

"""

from __future__ import annotations


import numpy as np

from pyrec.state import State
from pyrec.support import layout

# (State field, YREC name) of main.f's locals, and (State field, module, YREC name) of the module values.
MAIN_FIELDS = tuple((name, meta['yrec']) for name, meta in State.fields() if meta['module'] == 'main')
MODULE_FIELDS = tuple((name, meta['module'], meta.get('attr', meta['yrec'])) for name, meta in State.fields()
                      if meta['module'] != 'main')
_ARRAY = {name for name, meta in State.fields() if meta['shape']}
_modules: dict[str, object] = {}


def _module(name: str):
    mod = _modules.get(name)
    if mod is None:
        mod = _modules[name] = layout.module(name)
    return mod


_resolved: list[tuple[str, object, str, bool]] = []


def _fields() -> list[tuple[str, object, str, bool]]:
    """(State field, module object, attribute, is an array) of MODULE_FIELDS, the modules resolved once a process, so
    that load and store, called around every stage, look up no module by name."""
    if not _resolved:
        _resolved.extend((name, _module(mod), yrec, name in _ARRAY) for name, mod, yrec in MODULE_FIELDS)
    return _resolved


def _put(owner, attr: str, value, is_array: bool) -> None:
    """value into owner.attr: an array copied in place (unless it is the same object), a scalar set."""
    if is_array:
        cur = getattr(owner, attr)
        if cur is not value:
            np.copyto(cur, value)
    else:
        setattr(owner, attr, value)


def view(ps, copy: bool = False) -> State:
    """A State over the translated code's storage.

    Parameters
    ----------
    ps : pyrec._translated.control.main.MainLocals
        main.f's locals.
    copy : bool, optional
        False: the State's arrays are the translated code's own objects (main.MainLocals's and the modules');
        True: copies.

    Returns
    -------
    State

    """
    st = State.__new__(State)          # no allocation: every field set below
    st.jmax = len(ps.hs) - 1
    for name, yrec in MAIN_FIELDS:
        v = getattr(ps, yrec)
        setattr(st, name, v.copy() if copy and name in _ARRAY else v)
    for name, mod, yrec in MODULE_FIELDS:
        v = getattr(_module(mod), yrec)
        setattr(st, name, v.copy() if copy and name in _ARRAY else v)
    return st


def back(st: State, ps) -> None:
    """A State into the translated code's storage: main.MainLocals's fields and the modules' values (arrays in
    place)."""
    for name, yrec in MAIN_FIELDS:
        _put(ps, yrec, getattr(st, name), name in _ARRAY)
    load(st)


def load(st: State) -> None:
    """The State's module fields into the translated modules (arrays copied in place, unless already the same
    object)."""
    for name, mod, yrec, is_array in _fields():
        value = getattr(st, name)
        if is_array:
            cur = getattr(mod, yrec)
            if cur is not value:
                np.copyto(cur, value)
        else:
            setattr(mod, yrec, value)
    # engeb's SAVE'd scalars live in its array `_ssv` (State.network_saved); the module-level names the
    # plain code reads mirror it (engeb.state_out).
    _module('engeb').state_out(_module('engeb')._ssv)


def store(st: State) -> None:
    """The translated modules into the State's module fields (arrays copied in place, unless already the same
    object)."""
    for name, mod, yrec, is_array in _fields():
        value = getattr(mod, yrec)
        if is_array:
            cur = getattr(st, name)
            if cur is not value:
                np.copyto(cur, value)
        else:
            setattr(st, name, value)


class PyrecStorage:
    """Where a Model's State lives when YREC's default families run it: the translated code's own arrays.

    The default families wrap the translated routines, which read the translated modules' arrays and their compiled
    kernels' tuples (eqstat2's fixed arrays hold eqsaha.sv, the State's saha_guess). So the Model that runs binds its
    State to that storage: `view(ps)`, whose arrays are the translated code's own objects. Another Model (a copy) is
    bound by copying its values into those arrays in place (State.assign), never by rebinding a module's name, so that
    every alias (the kernels' tuples, the chains' arguments) keeps seeing the run's values; the Model bound before keeps
    its values in a copy. Around each stage the Model loads the State's module scalars into the translated modules and
    stores them back (`load`, `store`), since the translated routines read and set module scalars as well as arrays.

    Methods
    -------
    install : The Model's families into the hook (pyrec.support.hook.install).
    bind : Bind a Model's State to the translated code's storage.
    rebind : A new main.MainLocals (a kind card's start): the bound Model's State is a new view of it.
    load, store : The module scalars, State to the translated modules and back; store also checks that no module
        array was rebound.

    """

    def __init__(self, ps) -> None:
        self.ps = ps
        self.view: State | None = None
        self.bound = None

    def install(self, physics, numerics) -> None:
        """The families into the hook: the chains then call these instances' kernels (pyrec.support.hook)."""
        from pyrec.support import hook as families
        families.install(**physics.families(), **numerics.families())

    def rebind(self, model) -> None:
        """A kind card's start: the model's State becomes a view of main.MainLocals (its scalars, as main() set
        them)."""
        self.view = view(self.ps)
        model.state = self.view
        self.bound = model

    def bind(self, model) -> None:
        """Bind model's State to the translated code's storage (a no-op when it is bound): the Model bound before gets
        a copy of its values, then the model's values go into the translated code's arrays in place and its State
        becomes the view."""
        if self.bound is model and model.state is self.view:
            return
        if self.bound is not None and self.bound.state is self.view:
            self.bound.state = self.view.copy()
        if model.state is not self.view:
            self.view.assign(model.state)
            model.state = self.view
        load(self.view)
        self.bound = model

    def load(self, state: State) -> None:
        load(state)
        # The surface point's composition, which the envelope's opacity calls take for the species beyond X and Z.
        from pyrec.support import hook
        hook.set_surface(state.composition, state.n_shells)
        hook.surface_from_state(state)

    def store(self, state: State) -> None:
        if state is self.view:
            for name, mod, attr, is_array in _fields():
                if is_array and getattr(mod, attr) is not getattr(state, name):
                    raise RuntimeError(f"pyrec rebound {mod.__name__}.{attr}: the State no longer shares it")
        store(state)
