"""The shear-stability limit on dOmega/dln r (Endal & Sofia 1978) and the thermal diffusivity and viscosity it rests
on: physic.f's last part and its call of viscos.f, as a small module the rotation family calls (physic
is dropped). Bit for bit with pyrec's physic: the same operations in the same order, plain Python (physic runs
a few times a run), with pyrec's intrp2 and viscos unchanged.

Functions
---------
stability_limit : The largest stable dOmega/dln r at each interface (physic's QWRMAX).
diffusivity_viscosity : The radiative thermal diffusivity and kinematic viscosity by shell (pyrec's viscos).

"""

from __future__ import annotations

import math

import numpy as np

from pyrec import constants_mod
from pyrec import temp_mod
from pyrec.intrp2 import intrp2
from pyrec.viscos import viscos

# The module's names -> YREC's (physic.f), for the glossary.
NAMES = {"log_mass": "HS", "log_pressure": "HP", "log_density": "HD", "mean_gravity": "HG", "convective": "LC",
         "nabla": "SDEL(2, :)", "nabla_ad": "SDEL(3, :)", "n_shells": "M", "shear_limit": "QWRMAX",
         "thermal_diffusivity": "THDIF", "viscosity": "VISC"}


def stability_limit(log_mass: np.ndarray, log_pressure: np.ndarray, log_density: np.ndarray,
                    mean_gravity: np.ndarray, convective: np.ndarray, nabla: np.ndarray, nabla_ad: np.ndarray,
                    n_shells: int, out: np.ndarray | None = None) -> np.ndarray:
    """The largest dOmega/dln r stable against the shear instability at each interface im - 1/2 (physic.f lines
    147–188): 2 sqrt(rho/P (nabla_ad - nabla) g^2), from the quantities interpolated (four-point, in log m) to the
    interface's midpoint in log m; 0 between two convective shells and where the argument is not positive.

    Parameters
    ----------
    log_mass, log_pressure, log_density, mean_gravity : np.ndarray of float64, shape (JSON + 1,)
        log10 m (g), log10 P, log10 rho, and the mean gravity <g> (cm s^-2), by shell (index 0 unused).
    convective : np.ndarray of bool, shape (JSON + 1,)
        The convection flags.
    nabla, nabla_ad : np.ndarray of float64, shape (JSON + 1,)
        The actual and adiabatic temperature gradients by shell.
    n_shells : int
        The number of shells (M).
    out : np.ndarray of float64, shape (JSON + 1,), optional
        Where to write; elements 2..M set, the others left as they are (a new zero array by default).

    Returns
    -------
    np.ndarray
        `out`.

    """
    hs, hp, hd, hg, lc, m = log_mass, log_pressure, log_density, mean_gravity, convective, n_shells
    qwrmax = np.zeros(hs.shape[0]) if out is None else out
    hold = np.zeros(5)
    hf = np.zeros(5)
    cln = constants_mod.cln
    for im in range(2, m + 1):
        # Skip convective regions.
        if lc[im] and lc[im - 1]:
            qwrmax[im] = 0.0
            continue
        # The four points for the interpolation (physic.f lines 158–170).
        if im <= 2:
            k = 1
        elif im == m:
            k = m - 3
        else:
            k = im - 2
        for i in range(1, 5):
            hold[i] = hs[i + k - 1]
        # Interpolated to the interface, and the limit (physic.f lines 171–187).
        hsmid = 0.5 * (hs[im] + hs[im - 1])
        intrp2(hold, hf, hsmid)
        pmid = (hp[k] * hf[1] + hp[k + 1] * hf[2] + hp[k + 2] * hf[3]
                + hp[k + 3] * hf[4])
        dmid = (hd[k] * hf[1] + hd[k + 1] * hf[2] + hd[k + 2] * hf[3]
                + hd[k + 3] * hf[4])
        delmid = (nabla[k] * hf[1] + nabla[k + 1] * hf[2]
                  + nabla[k + 2] * hf[3] + nabla[k + 3] * hf[4])
        delamd = (nabla_ad[k] * hf[1] + nabla_ad[k + 1] * hf[2]
                  + nabla_ad[k + 2] * hf[3] + nabla_ad[k + 3] * hf[4])
        gmid = (hg[k] * hf[1] + hg[k + 1] * hf[2] + hg[k + 2] * hf[3]
                + hg[k + 3] * hf[4])
        temp = math.exp(cln * (dmid - pmid)) * (delamd - delmid) * (gmid * gmid)
        if temp > 0.0:
            qwrmax[im] = 2.0 * math.sqrt(temp)
        else:
            qwrmax[im] = 0.0
    return qwrmax


def diffusivity_viscosity(composition: np.ndarray, log_density: np.ndarray, log_temperature: np.ndarray,
                          n_shells: int, thermal_diffusivity: np.ndarray | None = None,
                          viscosity: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The radiative thermal diffusivity and kinematic viscosity by shell: pyrec's viscos, unchanged (it reads the
    opacity scrtch_mod.so and c_P temp_mod.cp, which the families' evaluation on the State sets, as physic did, and
    writes temp_mod.thdif and temp_mod.visc). Copied into thermal_diffusivity and viscosity when given (State's).

    Returns
    -------
    (thermal_diffusivity, viscosity) : np.ndarray of float64, shape (JSON + 1,)
        The given arrays, or temp_mod's.

    """
    viscos(composition, log_density, log_temperature, n_shells)
    if thermal_diffusivity is not None:
        thermal_diffusivity[...] = temp_mod.thdif
    if viscosity is not None:
        viscosity[...] = temp_mod.visc
    return (temp_mod.thdif if thermal_diffusivity is None else thermal_diffusivity,
            temp_mod.visc if viscosity is None else viscosity)
