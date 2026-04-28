"""Normalization helpers used across multiple index families."""
from __future__ import annotations

import numpy as np


def minmax_norm(
    values: np.ndarray | float,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    eps: float = 1e-10,
) -> np.ndarray:
    """Min-max normalization to ``[0, 1]``, ignoring NaN values.

    Parameters
    ----------
    values : array-like
        Input array.
    vmin, vmax : float, optional
        Explicit bounds. If ``None`` (default), the bounds are computed
        from the input array using ``np.nanmin`` / ``np.nanmax``.
    eps : float, optional
        Small value added to the denominator to avoid division by zero
        when ``vmin == vmax``. Default ``1e-10``.

    Returns
    -------
    numpy.ndarray
        Values normalized to ``[0, 1]``. Input NaNs propagate.

    Examples
    --------
    >>> import numpy as np
    >>> minmax_norm(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    array([0.  , 0.25, 0.5 , 0.75, 1.  ])

    >>> minmax_norm(np.array([1.0, 5.0]), vmin=0.0, vmax=10.0)
    array([0.1, 0.5])
    """
    arr = np.asarray(values, dtype=float)
    lo = float(np.nanmin(arr)) if vmin is None else float(vmin)
    hi = float(np.nanmax(arr)) if vmax is None else float(vmax)
    return (arr - lo) / (hi - lo + eps)


def safe_ratio(
    numerator: np.ndarray | float,
    denominator: np.ndarray | float,
    *,
    eps: float = 1e-10,
) -> np.ndarray:
    """Element-wise division with NaN where denominator is zero or negative.

    Parameters
    ----------
    numerator, denominator : array-like
        Inputs of broadcastable shape.
    eps : float, optional
        Threshold below which the denominator is considered invalid
        and the result is set to NaN. Default ``1e-10``.

    Returns
    -------
    numpy.ndarray
        ``numerator / denominator``, with NaN where the denominator is
        not strictly above ``eps``.

    Examples
    --------
    >>> import numpy as np
    >>> safe_ratio(np.array([1.0, 2.0, 3.0]), np.array([2.0, 0.0, 6.0]))
    array([0.5, nan, 0.5])
    """
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    return np.where(den > eps, num / np.where(den > eps, den, 1.0), np.nan)
