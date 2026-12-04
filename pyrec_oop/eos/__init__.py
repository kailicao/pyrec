"""The equation of state (the family `eos`): YREC's default of the family (default.py), and the routines it runs, one
module per YREC file, each with the Fortran's line ranges in its comments (pyrec_oop.layout).

The default's public names are loaded from default.py on first use (`from pyrec_oop.eos import EOS`), so that importing
a routine of this folder does not import the default.
"""

_DEFAULT = ('EOS', 'NAMES')


def __getattr__(name):
    if name in _DEFAULT:
        from pyrec_oop.eos import default
        return getattr(default, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
