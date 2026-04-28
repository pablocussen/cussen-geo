"""CMPI — Cussen Mars Prospection Indices.

Three proposed spectral indices for Mars aqueous-mineral prospection
from CRISM (MRO) hyperspectral data:

- :func:`hmi` — Hydrated Mineral Index (CMPI-01)
- :func:`cbi` — Carbonate Bearing Index (CMPI-02)
- :func:`ahi` — Aqueous History Index (CMPI-03)

These build on standard CRISM summary parameters (Viviano-Beck et al.,
2014) and are *proposed by the author* (Cussen, 2026), pending
validation against Perseverance / Curiosity *in situ* measurements.
"""
from __future__ import annotations

import numpy as np

from cussen_geo.core import minmax_norm, safe_ratio


def hmi(
    bd1900r2: np.ndarray,
    bd2300: np.ndarray,
    r1330: np.ndarray,
    *,
    r1330_min: float = 0.01,
) -> np.ndarray:
    r"""Hydrated Mineral Index (CMPI-01).

    Geometric mean of two CRISM band-depth parameters normalized by the
    1.33 µm reflectance:

    .. math::

        \mathrm{HMI} = \frac{\sqrt{\max(0,\ \mathrm{BD1900r2})\,\cdot\,
                                   \max(0,\ \mathrm{BD2300})}}
                            {R_{1330}}

    The geometric mean requires both features to be present (rejecting
    atmospheric artefacts that activate only one band), and the
    normalization by R1330 removes albedo bias.

    Parameters
    ----------
    bd1900r2 : numpy.ndarray
        BD1900r2 (1.9 µm bound-water band depth, CRISM Viviano-Beck 2014).
    bd2300 : numpy.ndarray
        BD2300 (2.3 µm Fe/Mg-OH band depth).
    r1330 : numpy.ndarray
        Reflectance at 1.33 µm (albedo proxy).
    r1330_min : float, optional
        Pixels with R1330 below this threshold are returned as NaN
        (default ``0.01``).

    Returns
    -------
    numpy.ndarray
        HMI values. Higher = more confident hydrated-mineral detection.

    Examples
    --------
    >>> import numpy as np
    >>> hmi_val = hmi(np.array([0.04]), np.array([0.04]), np.array([0.20]))
    >>> round(float(hmi_val[0]), 3)
    0.2
    """
    bd1900_pos = np.maximum(np.asarray(bd1900r2, dtype=float), 0.0)
    bd2300_pos = np.maximum(np.asarray(bd2300, dtype=float), 0.0)
    r1330_a = np.asarray(r1330, dtype=float)
    r1330_safe = np.where(r1330_a > r1330_min, r1330_a, np.nan)
    return np.sqrt(bd1900_pos * bd2300_pos) / r1330_safe


def cbi(
    d2300: np.ndarray,
    min2295_2480: np.ndarray,
    r1330: np.ndarray,
    r2500: np.ndarray,
    *,
    r_min: float = 0.01,
) -> np.ndarray:
    r"""Carbonate Bearing Index (CMPI-02).

    Targets Mg-carbonate via the diagnostic absorption doublet at 2300
    and 2480 nm (Ehlmann et al., 2008):

    .. math::

        \mathrm{CBI} = \mathrm{D2300}\,\cdot\,\mathrm{MIN2295\_2480}
                       \,\cdot\,\frac{R_{1330}}{R_{2500}}

    The product of D2300 and MIN2295_2480 is highly specific to
    carbonate (both parameters respond to the doublet); the spectral
    slope ratio R1330/R2500 separates carbonate from pyroxene.

    Parameters
    ----------
    d2300 : numpy.ndarray
        D2300 CRISM parameter.
    min2295_2480 : numpy.ndarray
        MIN2295_2480 CRISM parameter.
    r1330, r2500 : numpy.ndarray
        Reflectances at 1.33 µm and 2.50 µm.
    r_min : float, optional
        Minimum reflectance for the slope ratio. Default ``0.01``.

    Returns
    -------
    numpy.ndarray
        CBI values. Higher = stronger carbonate signature.

    Examples
    --------
    >>> import numpy as np
    >>> cbi_val = cbi(np.array([0.05]), np.array([0.04]),
    ...                np.array([0.20]), np.array([0.10]))
    >>> round(float(cbi_val[0]), 4)
    0.004
    """
    d23_pos = np.maximum(np.asarray(d2300, dtype=float), 0.0)
    mn_pos = np.maximum(np.asarray(min2295_2480, dtype=float), 0.0)
    r1330_a = np.asarray(r1330, dtype=float)
    r2500_a = np.asarray(r2500, dtype=float)
    r1330_safe = np.where(r1330_a > r_min, r1330_a, np.nan)
    r2500_safe = np.where(r2500_a > r_min, r2500_a, np.nan)
    return d23_pos * mn_pos * safe_ratio(r1330_safe, r2500_safe)


def ahi(
    hmi_arr: np.ndarray,
    cbi_arr: np.ndarray,
    bd2300: np.ndarray,
    *,
    weights: tuple[float, float, float] = (0.40, 0.35, 0.25),
) -> np.ndarray:
    r"""Aqueous History Index (CMPI-03).

    Weighted composite of normalized hydration, carbonate and
    phyllosilicate signatures.

    .. math::

        \mathrm{AHI} = w_1\,\widehat{\mathrm{HMI}}
                      + w_2\,\widehat{\mathrm{CBI}}
                      + w_3\,\widehat{\mathrm{BD2300}}

    where :math:`\hat{x}` denotes min-max normalization and the default
    weights ``(0.40, 0.35, 0.25)`` reflect the relative diagnostic value
    of each component for aqueous-history reconstruction.

    Parameters
    ----------
    hmi_arr : numpy.ndarray
        HMI values (CMPI-01).
    cbi_arr : numpy.ndarray
        CBI values (CMPI-02).
    bd2300 : numpy.ndarray
        BD2300 CRISM parameter.
    weights : tuple of three floats, optional
        Component weights ``(w1, w2, w3)``. Should sum to 1.0
        (a warning will not be raised if they do not, to allow custom
        weighting schemes).

    Returns
    -------
    numpy.ndarray
        AHI values in approximately ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``weights`` does not have exactly three elements.

    Examples
    --------
    >>> import numpy as np
    >>> h = np.array([0.0, 0.5, 1.0])
    >>> c = np.array([0.0, 0.5, 1.0])
    >>> b = np.array([0.0, 0.5, 1.0])
    >>> np.round(ahi(h, c, b), 3)
    array([0. , 0.5, 1. ])
    """
    if len(weights) != 3:
        raise ValueError(f"weights must have exactly 3 elements, got {len(weights)}")
    w1, w2, w3 = weights
    bd2300_pos = np.maximum(np.asarray(bd2300, dtype=float), 0.0)
    return (
        w1 * minmax_norm(hmi_arr)
        + w2 * minmax_norm(cbi_arr)
        + w3 * minmax_norm(bd2300_pos)
    )
