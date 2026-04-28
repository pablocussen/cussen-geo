"""CASI — Cussen Asteroid Spectral Indices.

Three proposed indices for Near-Earth Object (NEO) resource prospection
from VNIR reflectance spectra:

- :func:`vmi` — Volatile Mining Index (CASI-01)
- :func:`mmi` — Metal Mining Index (CASI-02)
- :func:`mvi` — Mission Viability Index (CASI-03)

Designed for use with Bus-DeMeo taxonomy features (slope, BD1/BD2 band
depths, hydration). *Proposed* indices (Cussen, 2026), pending
validation against returned-sample analyses (Bennu / Ryugu).

Note
----
Validation against Bennu (OVIRS / Simon et al. 2020) and Ryugu (NIRS3 /
Kitazato et al. 2019, Yokoyama et al. 2022) shows that VMI tracks
volatile content for pristine surfaces but underestimates it on
thermally processed surfaces. A thermal correction factor is needed
before operational use.
"""
from __future__ import annotations

import numpy as np

from cussen_geo.core import minmax_norm


def vmi(
    hydration: np.ndarray,
    slope: np.ndarray,
    bd1_depth: np.ndarray,
    *,
    weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
    slope_min: float = -0.3,
    slope_max: float = 0.8,
    bd1_max: float = 0.4,
    hydration_max: float = 0.08,
) -> np.ndarray:
    r"""Volatile Mining Index (CASI-01).

    Probability of water and organic content — targets C-type and D-type
    asteroids:

    .. math::

        \mathrm{VMI} = w_1\,\widehat{\mathrm{hydration}}
                      + w_2\,(1 - \widehat{\mathrm{slope}})
                      + w_3\,(1 - \widehat{\mathrm{BD1}})

    High hydration band, flat-to-blue spectral slope, and absence of
    silicate features all indicate volatile-rich targets.

    Parameters
    ----------
    hydration : numpy.ndarray
        Strength of the 0.7 µm and/or 2.7 µm hydration features.
    slope : numpy.ndarray
        Spectral slope across VNIR (red slope = positive, blue = negative).
    bd1_depth : numpy.ndarray
        Band depth at 1 µm (silicate/pyroxene/olivine).
    weights : tuple of three floats, optional
        Component weights. Default ``(0.40, 0.30, 0.30)``.
    slope_min, slope_max : float, optional
        Bounds for slope normalization (default Bus-DeMeo training range).
    bd1_max : float, optional
        Upper bound for BD1 normalization. Default ``0.4``.
    hydration_max : float, optional
        Upper bound for hydration normalization. Default ``0.08``
        (8 % band depth, calibrated against Bennu OVIRS).

    Returns
    -------
    numpy.ndarray
        VMI values in approximately ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> # Pure C-type: high hydration, flat slope, no bands
    >>> v = vmi(np.array([0.08]), np.array([-0.1]), np.array([0.0]))
    >>> round(float(v[0]), 2)
    0.95
    """
    if len(weights) != 3:
        raise ValueError(f"weights must have exactly 3 elements, got {len(weights)}")
    w1, w2, w3 = weights
    hydra_n = np.clip(
        minmax_norm(np.asarray(hydration), vmin=0.0, vmax=hydration_max),
        0.0,
        1.0,
    )
    slope_n = np.clip(
        minmax_norm(np.asarray(slope), vmin=slope_min, vmax=slope_max),
        0.0,
        1.0,
    )
    bd1_n = np.clip(
        minmax_norm(np.asarray(bd1_depth), vmin=0.0, vmax=bd1_max),
        0.0,
        1.0,
    )
    return w1 * hydra_n + w2 * (1.0 - slope_n) + w3 * (1.0 - bd1_n)


def mmi(
    curvature: np.ndarray,
    slope: np.ndarray,
    bd1_depth: np.ndarray,
    bd2_depth: np.ndarray,
    *,
    weights: tuple[float, float, float] = (0.35, 0.30, 0.35),
    slope_min: float = -0.3,
    slope_max: float = 0.8,
    slope_optimum: float = 0.4,
    curv_max: float = 0.5,
    bd1_max: float = 0.4,
    bd2_max: float = 0.25,
) -> np.ndarray:
    r"""Metal Mining Index (CASI-02).

    Probability of Fe-Ni metal content — targets M-type and X-complex
    asteroids:

    .. math::

        \mathrm{MMI} = w_1\,\mathrm{flatness}
                      + w_2\,\mathrm{slope}_{\mathrm{moderate}}
                      + w_3\,(1 - \widehat{\mathrm{BD1}})
                            \,(1 - \widehat{\mathrm{BD2}})

    where ``flatness = 1 - |curvature|_norm`` and
    ``slope_moderate`` peaks at ``slope_optimum`` (default 0.4) — a
    moderate red slope characteristic of metallic surfaces.

    Parameters
    ----------
    curvature : numpy.ndarray
        Spectral curvature.
    slope : numpy.ndarray
        Spectral slope.
    bd1_depth, bd2_depth : numpy.ndarray
        Band depths at 1 µm and 2 µm.
    weights : tuple of three floats, optional
        Component weights. Default ``(0.35, 0.30, 0.35)``.

    Returns
    -------
    numpy.ndarray
        MMI values in approximately ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> # Pure M-type: featureless, moderate red slope
    >>> m = mmi(np.array([0.0]), np.array([0.4]),
    ...         np.array([0.0]), np.array([0.0]))
    >>> round(float(m[0]), 2)
    1.0
    """
    if len(weights) != 3:
        raise ValueError(f"weights must have exactly 3 elements, got {len(weights)}")
    w1, w2, w3 = weights
    curv_abs = np.abs(np.asarray(curvature))
    curv_n = np.clip(
        minmax_norm(curv_abs, vmin=0.0, vmax=curv_max), 0.0, 1.0
    )
    slope_n = np.clip(
        minmax_norm(np.asarray(slope), vmin=slope_min, vmax=slope_max),
        0.0,
        1.0,
    )
    slope_opt_n = (slope_optimum - slope_min) / (slope_max - slope_min)
    flatness = 1.0 - curv_n
    slope_moderate = 1.0 - np.abs(slope_n - slope_opt_n)
    bd1_n = np.clip(
        minmax_norm(np.asarray(bd1_depth), vmin=0.0, vmax=bd1_max),
        0.0,
        1.0,
    )
    bd2_n = np.clip(
        minmax_norm(np.asarray(bd2_depth), vmin=0.0, vmax=bd2_max),
        0.0,
        1.0,
    )
    no_bands = (1.0 - bd1_n) * (1.0 - bd2_n)
    return w1 * flatness + w2 * slope_moderate + w3 * no_bands


def mvi(
    vmi_arr: np.ndarray,
    mmi_arr: np.ndarray,
    delta_v: np.ndarray,
    *,
    delta_v_min: float = 4.5,
    decay_scale: float = 3.0,
) -> np.ndarray:
    r"""Mission Viability Index (CASI-03).

    Composite economic viability score combining the best resource
    score (VMI or MMI) with orbital accessibility:

    .. math::

        \mathrm{MVI} = \max(\mathrm{VMI},\,\mathrm{MMI})
                       \,\cdot\,\exp\!\left(
                       -\frac{\Delta v - \Delta v_{\min}}{s}\right)

    The exponential factor is clipped to ``[0, 1]``; targets at
    :math:`\Delta v \le \Delta v_{\min}` get the full resource score.

    Parameters
    ----------
    vmi_arr, mmi_arr : numpy.ndarray
        VMI and MMI scores.
    delta_v : numpy.ndarray
        Mission delta-v in km/s.
    delta_v_min : float, optional
        Reference delta-v for the most accessible NEOs. Default ``4.5``
        km/s (typical low-energy NEO transfer).
    decay_scale : float, optional
        Decay scale (km/s). Default ``3.0``.

    Returns
    -------
    numpy.ndarray
        MVI values in approximately ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> # High VMI, low delta-v
    >>> mvi_val = mvi(np.array([0.8]), np.array([0.2]), np.array([4.5]))
    >>> round(float(mvi_val[0]), 2)
    0.8
    """
    resource = np.maximum(np.asarray(vmi_arr), np.asarray(mmi_arr))
    accessibility = np.exp(-(np.asarray(delta_v, dtype=float) - delta_v_min) / decay_scale)
    accessibility = np.clip(accessibility, 0.0, 1.0)
    return resource * accessibility
