"""MAR.02 — Kelp Habitat Affinity Index (KHAI).

KHAI is a *proposed* index (Cussen, 2026) to quantify the suitability of
sea-surface temperature (SST) for *Macrocystis pyrifera* (giant kelp)
habitat. It uses a triangular kernel centred on a species-specific
optimum temperature, returning values in [0, 1] where 1 indicates
optimal conditions and 0 indicates unsuitable conditions.

Default parameters are tuned for the southeast Pacific (Chile/Patagonia)
based on the literature consensus that *M. pyrifera* in this region
thrives at ~12 °C with a tolerance window of about ±4 °C.

This index has not yet been validated against in-situ kelp distribution
data — please present it as "proposed, pending doctoral validation".
"""
from __future__ import annotations

from typing import TypeVar

import numpy as np

ArrayLike = TypeVar("ArrayLike", float, np.ndarray)


def khai(
    sst: ArrayLike,
    *,
    t_opt: float = 12.0,
    delta_t: float = 4.0,
) -> ArrayLike:
    r"""Kelp Habitat Affinity Index (proposed).

    Triangular suitability function centred on the optimum temperature
    ``t_opt`` with half-width ``delta_t``:

    .. math::

        \mathrm{KHAI}(T) = \max\!\left(0,\;
        1 - \frac{|T - T_{\mathrm{opt}}|}{\Delta T}\right)

    Parameters
    ----------
    sst : float or numpy.ndarray
        Sea-surface temperature in degrees Celsius.
    t_opt : float, optional
        Optimum SST for the kelp species (default 12.0 °C, calibrated for
        *Macrocystis pyrifera* in the southeast Pacific).
    delta_t : float, optional
        Half-width of the suitability window (default 4.0 °C). Outside
        ``[t_opt - delta_t, t_opt + delta_t]`` KHAI is zero.

    Returns
    -------
    float or numpy.ndarray
        KHAI values in [0, 1].

    Raises
    ------
    ValueError
        If ``delta_t`` is non-positive.

    Notes
    -----
    KHAI is a *proposed* index pending validation against in-situ kelp
    distribution observations. It is part of the Framework Cussen (FC)
    marine domain (MAR.02).

    References
    ----------
    Krause-Jensen, D. & Duarte, C. M. (2016). Substantial role of
    macroalgae in marine carbon sequestration. *Nature Geoscience*, 9,
    737-742. https://doi.org/10.1038/ngeo2790

    Examples
    --------
    >>> from cussen_geo.mar import khai
    >>> khai(12.0)
    1.0
    >>> khai(8.0)
    0.0
    >>> khai(14.0)
    0.5
    >>> khai(20.0)
    0.0

    Vectorized call:

    >>> import numpy as np
    >>> sst = np.array([10.0, 12.0, 14.0, 17.0])
    >>> khai(sst)
    array([0.5, 1. , 0.5, 0. ])
    """
    if delta_t <= 0:
        raise ValueError(f"delta_t must be positive, got {delta_t}")

    sst_arr = np.asarray(sst, dtype=float)
    affinity = 1.0 - np.abs(sst_arr - t_opt) / delta_t
    result = np.clip(affinity, 0.0, 1.0)

    return result.item() if result.ndim == 0 else result
