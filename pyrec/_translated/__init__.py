"""YREC's routines translated to Python: one module per Fortran file, under the file's name, in folders by topic.

The folders are the topics of the documentation site pyrec-map ("Files by topic"), and pyrec.support.layout gives
each Fortran file's module. Each module cites the Fortran's line ranges in its comments; the variables of YREC's
Fortran modules are the `*_mod.py` modules. A hot routine keeps its plain Python body and has a kernel beside it,
`_<routine>_nb`, compiled by Numba (docs/conventions.md, Numba). control/main.py is YREC's main program.

A user works with the `Model` and its families (pyrec.physics, pyrec.numerics), whose default classes call these
routines unchanged; the folder is not meant to be called directly.
"""
