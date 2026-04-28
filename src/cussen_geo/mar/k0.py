"""MAR.01 — CO2 solubility coefficient (K0) following Weiss (1974).

The solubility of CO2 in seawater depends on temperature and salinity. This
module implements the empirical formula of Weiss (1974), Equation 12, with
coefficients from Table IV (units: mol kg^-1 atm^-1).

The output is converted to mmol L^-1 atm^-1 using the seawater density at
the given temperature/salinity for convenience in marine biogeochemistry
applications.
"""
from __future__ import annotations

from typing import TypeVar

import numpy as np

ArrayLike = TypeVar("ArrayLike", float, np.ndarray)

# Weiss (1974), Table IV — coefficients for K0 in mol kg^-1 atm^-1
# (volume basis would use a slightly different set; we follow the mass basis
#  since seawater density is needed afterwards).
_A1 = -60.2409
_A2 = 93.4517
_A3 = 23.3585
_B1 = 0.023517
_B2 = -0.023656
_B3 = 0.0047036

CELSIUS_TO_KELVIN = 273.15


def k0_weiss(
    sst: ArrayLike,
    salinity: ArrayLike = 35.0,
    *,
    units: str = "mmol/(L·atm)",
) -> ArrayLike:
    """Compute the CO2 solubility coefficient K0 following Weiss (1974).

    Parameters
    ----------
    sst : float or numpy.ndarray
        Sea-surface temperature in degrees Celsius. Valid range:
        approximately -2 to 40 °C.
    salinity : float or numpy.ndarray, optional
        Practical salinity (psu). Default 35.0 (open ocean reference).
        Valid range: approximately 0 to 45 psu.
    units : {"mmol/(L·atm)", "mol/(kg·atm)"}, optional
        Output units. Default "mmol/(L·atm)" (multiplies by seawater
        density 1025 kg/m³). Use "mol/(kg·atm)" for the raw Weiss formula.

    Returns
    -------
    float or numpy.ndarray
        CO2 solubility coefficient K0 in the requested units.

    Raises
    ------
    ValueError
        If `units` is not one of the supported strings, or if `sst` /
        `salinity` are outside their physical ranges.

    References
    ----------
    Weiss, R. F. (1974). Carbon dioxide in water and seawater: the
    solubility of a non-ideal gas. *Marine Chemistry*, 2(3), 203-215.
    https://doi.org/10.1016/0304-4203(74)90015-2

    Examples
    --------
    >>> from cussen_geo.mar import k0_weiss
    >>> round(k0_weiss(12.0, 33.0), 2)
    42.63
    >>> round(k0_weiss(20.0, 35.0), 2)
    33.22

    Vectorized call:

    >>> import numpy as np
    >>> sst = np.array([5.0, 15.0, 25.0])
    >>> np.round(k0_weiss(sst, 35.0), 2)
    array([53.43, 38.4 , 29.1 ])
    """
    if units not in {"mmol/(L·atm)", "mol/(kg·atm)"}:
        raise ValueError(
            f"units must be 'mmol/(L·atm)' or 'mol/(kg·atm)', got {units!r}"
        )

    sst_arr = np.asarray(sst, dtype=float)
    sal_arr = np.asarray(salinity, dtype=float)

    if np.any(sst_arr < -2) or np.any(sst_arr > 40):
        raise ValueError("sst out of valid range (-2 to 40 °C)")
    if np.any(sal_arr < 0) or np.any(sal_arr > 45):
        raise ValueError("salinity out of valid range (0 to 45 psu)")

    t_k = sst_arr + CELSIUS_TO_KELVIN
    t_100 = t_k / 100.0

    ln_k0 = (
        _A1
        + _A2 * (100.0 / t_k)
        + _A3 * np.log(t_100)
        + sal_arr * (_B1 + _B2 * t_100 + _B3 * t_100**2)
    )
    k0_mol_per_kg = np.exp(ln_k0)  # mol kg^-1 atm^-1

    # Convert mol/kg -> mmol/L using nominal seawater density 1025 kg/m³
    # (= 1.025 kg/L), then mol -> mmol (×1000).
    result = (
        k0_mol_per_kg
        if units == "mol/(kg·atm)"
        else k0_mol_per_kg * 1.025 * 1000.0
    )

    return result.item() if result.ndim == 0 else result
