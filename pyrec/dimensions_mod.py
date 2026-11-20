"""Python version of dimensions_mod.f (YREC 7be4133): the maximum number of
shells, formerly PARAMETER(JSON=5000) in 108 files.

Variables
---------
JSON : int
    Maximum number of shells (PARAMETER JSON).
json : int
    The same, under the lower-case name the other modules read (kept: 45 files read it).

Translates: dimensions_mod.f#DIMENSIONS_MOD (7be4133)

Routines import this module and write ``dimensions_mod.json``; arrays of
shells get json + 1 elements, so that index 0 is unused.
"""

# Fortran line 42.
JSON = 5000     # maximum number of shells (PARAMETER)
json = JSON     # the name the other modules read
