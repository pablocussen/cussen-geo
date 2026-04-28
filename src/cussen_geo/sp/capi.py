"""CAPI — Cussen Analog Prospection Indices.

Three proposed indices for planetary analog site assessment from
Sentinel-2 / ASTER data:

- :func:`mas` — Mars Analog Similarity (CAPI-01)
- :func:`evi` — Evaporite Viability Index (CAPI-02)
- :func:`haz` — Habitable Zone Index (CAPI-03)

Designed for sites such as the Salar de Atacama, but applicable to any
arid mineralized terrain. *Proposed* indices (Cussen, 2026), pending
field validation.
"""
from __future__ import annotations

import numpy as np

from cussen_geo.core import minmax_norm, safe_ratio


def mas(
    feox: np.ndarray,
    clay: np.ndarray,
    sulfate: np.ndarray,
    *,
    weights: tuple[float, float, float] = (0.40, 0.35, 0.25),
) -> np.ndarray:
    r"""Mars Analog Similarity (CAPI-01).

    Weighted composite of three Mars-relevant mineral indicators:

    .. math::

        \mathrm{MAS} = w_1\,\widehat{\mathrm{FeOx}}
                      + w_2\,\widehat{\mathrm{Clay}}
                      + w_3\,\widehat{\mathrm{Sulfate}}

    where :math:`\hat{x}` is min-max normalized to ``[0, 1]`` and the
    default weights ``(0.40, 0.35, 0.25)`` reflect the relative
    prevalence of these mineral families on Mars.

    Parameters
    ----------
    feox : numpy.ndarray
        Iron-oxide indicator (e.g. Sentinel-2 B04/B02 ratio).
    clay : numpy.ndarray
        Clay/phyllosilicate indicator.
    sulfate : numpy.ndarray
        Sulfate indicator (e.g. SWIR contrast × albedo).
    weights : tuple of three floats, optional
        Component weights ``(w1, w2, w3)``.

    Returns
    -------
    numpy.ndarray
        MAS values in approximately ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``weights`` does not have exactly three elements.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.array([0.0, 0.5, 1.0])
    >>> np.round(mas(a, a, a), 2)
    array([0. , 0.5, 1. ])
    """
    if len(weights) != 3:
        raise ValueError(f"weights must have exactly 3 elements, got {len(weights)}")
    w1, w2, w3 = weights
    return (
        w1 * minmax_norm(feox) + w2 * minmax_norm(clay) + w3 * minmax_norm(sulfate)
    )


def evi(
    swir1: np.ndarray,
    swir2: np.ndarray,
    red: np.ndarray,
) -> np.ndarray:
    r"""Evaporite Viability Index (CAPI-02).

    Targets sulfate, chloride and perchlorate deposits via SWIR
    contrast combined with surface brightness.

    .. math::

        \mathrm{EVI} = \frac{R_{\mathrm{SWIR1}} - R_{\mathrm{SWIR2}}}
                            {R_{\mathrm{SWIR1}} + R_{\mathrm{SWIR2}}}
                       \,\cdot\,
                       \frac{R_{\mathrm{SWIR1}} + R_{\mathrm{Red}}}{2}

    For Sentinel-2: SWIR1 = B11 (1.61 µm), SWIR2 = B12 (2.20 µm),
    Red = B04 (0.665 µm).

    Parameters
    ----------
    swir1, swir2, red : numpy.ndarray
        Reflectances in the SWIR1, SWIR2 and Red bands (Sentinel-2
        B11, B12, B04 by default).

    Returns
    -------
    numpy.ndarray
        EVI values. Higher = brighter surfaces with stronger SWIR
        absorption (carbonate / sulfate / chloride).

    Examples
    --------
    >>> import numpy as np
    >>> evi_val = evi(np.array([0.4]), np.array([0.2]), np.array([0.5]))
    >>> round(float(evi_val[0]), 4)
    0.15
    """
    swir1_a = np.asarray(swir1, dtype=float)
    swir2_a = np.asarray(swir2, dtype=float)
    red_a = np.asarray(red, dtype=float)
    contrast = safe_ratio(swir1_a - swir2_a, swir1_a + swir2_a)
    brightness = (swir1_a + red_a) / 2.0
    return contrast * brightness


def haz(
    clay: np.ndarray,
    feox: np.ndarray,
    nir: np.ndarray,
    swir1: np.ndarray,
) -> np.ndarray:
    r"""Habitable Zone Index (CAPI-03).

    Identifies clay-rich, non-oxidized terrain with residual moisture —
    candidate hosts for subsurface microbial activity.

    .. math::

        \mathrm{HAZ} = \widehat{\mathrm{Clay}}
                       \,\cdot\,(1 - \widehat{\mathrm{FeOx}})
                       \,\cdot\,\widehat{\mathrm{NDMI}}

    where :math:`\widehat{\mathrm{NDMI}} = (\mathrm{NDMI} + 0.5)`
    rescaled to ``[0, 1]`` using min-max normalization, and
    :math:`\mathrm{NDMI} = (R_\mathrm{NIR} - R_\mathrm{SWIR1}) /
    (R_\mathrm{NIR} + R_\mathrm{SWIR1})`.

    Parameters
    ----------
    clay : numpy.ndarray
        Clay/phyllosilicate indicator.
    feox : numpy.ndarray
        Iron-oxide indicator.
    nir : numpy.ndarray
        Near-infrared reflectance (e.g. Sentinel-2 B08).
    swir1 : numpy.ndarray
        SWIR1 reflectance (e.g. Sentinel-2 B11).

    Returns
    -------
    numpy.ndarray
        HAZ values. Higher = stronger clay + moisture, weaker oxidation
        — best astrobiology targets.

    Examples
    --------
    >>> import numpy as np
    >>> # Synthetic case: clay-rich + low FeOx + moisture
    >>> haz_val = haz(np.array([1.0, 0.0]),  # clay
    ...                 np.array([0.0, 1.0]),  # feox
    ...                 np.array([0.5, 0.2]),  # NIR
    ...                 np.array([0.2, 0.4]))  # SWIR1
    >>> haz_val.shape
    (2,)
    """
    nir_a = np.asarray(nir, dtype=float)
    swir_a = np.asarray(swir1, dtype=float)
    clay_n = minmax_norm(clay)
    feox_n = minmax_norm(feox)
    ndmi = safe_ratio(nir_a - swir_a, nir_a + swir_a)
    ndmi_pos = np.clip((ndmi + 0.5) / 1.0, 0.0, 1.0)
    return clay_n * (1.0 - feox_n) * ndmi_pos
