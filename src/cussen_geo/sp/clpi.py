"""CLPI — Cussen Lunar Prospection Indices.

Three proposed spectral indices for lunar resource prospection from M3
(Moon Mineralogy Mapper, Chandrayaan-1) hyperspectral data:

- :func:`mri` — Mafic Resource Index (CLPI-01)
- :func:`hpi` — Hydration Prospection Index (CLPI-02)
- :func:`opi` — Olivine Purity Index (CLPI-03)

These indices are *proposed by the author* (Cussen, 2026) and have not
been peer-reviewed. They build on standard mafic-mineral parameters
(IBD1000, IBD2000, R750) and band-depth analysis described in
Pieters et al. (2009) and follow-up M3 literature.
"""
from __future__ import annotations

import numpy as np

from cussen_geo.core import safe_ratio


def mri(
    ibd1000: np.ndarray,
    ibd2000: np.ndarray,
    r750: np.ndarray,
    *,
    r750_min: float = 0.01,
) -> np.ndarray:
    r"""Mafic Resource Index (CLPI-01).

    Combines the integrated band depths at 1 µm and 2 µm with the 750 nm
    reflectance to highlight fresh mafic exposures of prospection
    interest:

    .. math::

        \mathrm{MRI} = \frac{\mathrm{IBD1000}\,\cdot\,\mathrm{IBD2000}}
                            {R_{750}^{\,2}}

    High MRI values indicate strong mafic absorption at low albedo —
    typical of fresh, recently exposed mineral surfaces (impact ejecta,
    central peaks, fresh crater walls).

    Parameters
    ----------
    ibd1000 : numpy.ndarray
        Integrated band depth at 1 µm (mafic/pyroxene/olivine).
    ibd2000 : numpy.ndarray
        Integrated band depth at 2 µm (pyroxene).
    r750 : numpy.ndarray
        Reflectance at 750 nm (albedo proxy).
    r750_min : float, optional
        Minimum valid R750. Pixels below this are returned as NaN to
        avoid division-by-near-zero. Default ``0.01``.

    Returns
    -------
    numpy.ndarray
        MRI values. Higher = stronger mafic resource signature.

    Notes
    -----
    Proposed index, pending validation against Apollo/Luna sample
    returns and *in situ* mission data.

    Examples
    --------
    >>> import numpy as np
    >>> ibd1 = np.array([0.10, 0.15])
    >>> ibd2 = np.array([0.08, 0.12])
    >>> r750 = np.array([0.10, 0.15])
    >>> np.round(mri(ibd1, ibd2, r750), 3)
    array([0.8, 0.8])
    """
    r750_arr = np.asarray(r750, dtype=float)
    ibd1 = np.asarray(ibd1000, dtype=float)
    ibd2 = np.asarray(ibd2000, dtype=float)
    denom = np.where(r750_arr > r750_min, r750_arr**2, np.nan)
    return (ibd1 * ibd2) / denom


def hpi(
    r2600: np.ndarray,
    r2800: np.ndarray,
    r3000: np.ndarray,
) -> np.ndarray:
    r"""Hydration Prospection Index (CLPI-02).

    Normalized 2.8 µm band depth, indicative of OH/H₂O absorption:

    .. math::

        \mathrm{HPI} = 1 - \frac{R_{2800}}
                              {0.5\,(R_{2600} + R_{3000})}

    Positive HPI values indicate that the 2.8 µm reflectance falls below
    the linear continuum interpolated between 2.6 µm and 3.0 µm,
    signalling OH/H₂O absorption. Higher HPI = stronger hydration
    signature.

    Parameters
    ----------
    r2600, r2800, r3000 : numpy.ndarray
        Reflectance at 2.6 µm, 2.8 µm and 3.0 µm respectively.

    Returns
    -------
    numpy.ndarray
        HPI values. NaN where the continuum is non-positive.

    Examples
    --------
    >>> import numpy as np
    >>> # Strong hydration: 2.8 µm reflectance is below continuum
    >>> hpi(np.array([0.10]), np.array([0.08]), np.array([0.10]))
    array([0.2])
    """
    r2600_a = np.asarray(r2600, dtype=float)
    r2800_a = np.asarray(r2800, dtype=float)
    r3000_a = np.asarray(r3000, dtype=float)
    continuum = 0.5 * (r2600_a + r3000_a)
    return 1.0 - safe_ratio(r2800_a, continuum)


def opi(
    bd1_depth: np.ndarray,
    bd2_depth: np.ndarray,
    *,
    bd2_threshold: float = 0.05,
) -> np.ndarray:
    r"""Olivine Purity Index (CLPI-03).

    Exploits the diagnostic olivine signature: a strong absorption near
    1 µm with little or no absorption near 2 µm.

    .. math::

        \mathrm{OPI} = \mathrm{BD1\_depth} \,\cdot\,
                       \max\!\left(0,\ 1 - \frac{\mathrm{BD2\_depth}}
                                                 {\mathrm{BD2_{threshold}}}\right)

    Parameters
    ----------
    bd1_depth : numpy.ndarray
        Band depth at 1 µm (mafic).
    bd2_depth : numpy.ndarray
        Band depth at 2 µm (pyroxene).
    bd2_threshold : float, optional
        Threshold above which the 2 µm absorption is considered too
        strong for an olivine-dominated pixel. Default ``0.05``.

    Returns
    -------
    numpy.ndarray
        OPI values. Higher = more olivine-dominant pixel.

    Examples
    --------
    >>> import numpy as np
    >>> bd1 = np.array([0.20, 0.20, 0.20])
    >>> bd2 = np.array([0.00, 0.025, 0.05])  # weak/medium/strong 2 um
    >>> opi(bd1, bd2)
    array([0.2, 0.1, 0. ])
    """
    if bd2_threshold <= 0:
        raise ValueError(f"bd2_threshold must be positive, got {bd2_threshold}")
    bd1 = np.asarray(bd1_depth, dtype=float)
    bd2 = np.asarray(bd2_depth, dtype=float)
    suppression = np.maximum(0.0, 1.0 - bd2 / bd2_threshold)
    return bd1 * suppression
