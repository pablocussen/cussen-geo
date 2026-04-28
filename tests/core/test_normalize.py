"""Tests for core.normalize helpers."""
from __future__ import annotations

import numpy as np
import pytest

from cussen_geo.core import minmax_norm, safe_ratio


class TestMinmaxNorm:
    def test_basic(self):
        result = minmax_norm(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        np.testing.assert_array_almost_equal(result, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_explicit_bounds(self):
        result = minmax_norm(np.array([1.0, 5.0]), vmin=0.0, vmax=10.0)
        np.testing.assert_array_almost_equal(result, [0.1, 0.5])

    def test_constant_input(self):
        result = minmax_norm(np.array([3.0, 3.0, 3.0]))
        # vmin == vmax, so denominator = eps -> output 0/eps = 0
        np.testing.assert_array_almost_equal(result, [0.0, 0.0, 0.0])

    def test_with_nan(self):
        result = minmax_norm(np.array([1.0, np.nan, 5.0]))
        assert np.isnan(result[1])
        assert result[0] == pytest.approx(0.0)
        assert result[2] == pytest.approx(1.0)


class TestSafeRatio:
    def test_basic(self):
        result = safe_ratio(np.array([1.0, 2.0, 3.0]),
                            np.array([2.0, 0.0, 6.0]))
        np.testing.assert_array_almost_equal(result, [0.5, np.nan, 0.5])

    def test_negative_denominator(self):
        result = safe_ratio(np.array([1.0]), np.array([-1.0]))
        assert np.isnan(result[0])

    def test_2d(self):
        num = np.array([[1.0, 2.0], [3.0, 4.0]])
        den = np.array([[2.0, 4.0], [6.0, 8.0]])
        result = safe_ratio(num, den)
        np.testing.assert_array_almost_equal(result, [[0.5, 0.5], [0.5, 0.5]])
