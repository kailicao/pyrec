"""Python version of dimensions_mod.f (YREC 7be4133): the maximum number of
shells, formerly PARAMETER(JSON=5000) in 108 files.

Variables
---------
JSON : int
    Maximum number of shells (PARAMETER JSON; 5000, or the environment's PYREC_SHELLS, read on import).
json : int
    The same, under the lower-case name the other modules read (kept: 45 files read it).

Translates: dimensions_mod.f#DIMENSIONS_MOD (7be4133)

Routines import this module and write ``dimensions_mod.json``; arrays of
shells get json + 1 elements, so that index 0 is unused.
"""

# Fortran line 42.
import os

# The maximum number of shells (PARAMETER): YREC's 5000, or PYREC_SHELLS, read once, when the modules load (they size
# their arrays then); a case run's setting run.max_shells sets it for the run's process (pyrec.runner). Not in the
# Fortran, where JSON is a constant of the build.
JSON = int(os.environ.get('PYREC_SHELLS', '').strip() or 5000)
if JSON < 100:
    raise ValueError(f"PYREC_SHELLS={JSON}: at least 100 shells")
json = JSON     # the name the other modules read
