"""Tests for SP — CAPI (Cussen Analog Prospection Indices)."""
from __future__ import annotations

import numpy as np
import pytest

from cussen_geo.sp import evi, haz, mas


class TestMAS:
    def test_uniform_input(self):
        a = np.array([0.0, 0.5, 1.0])
        result = mas(a, a, a)
        np.testing.assert_array_almost_equal(result, [0.0, 0.5, 1.0])

    def test_invalid_weights(self):
        with pytest.raises(ValueError, match="weights must have exactly 3"):
            mas(np.array([0.5]), np.array([0.5]), np.array([0.5]),
                weights=(0.5,))

    def test_default_weights_sum_to_one(self):
        # With default weights, equal normalized inputs give equal output
        a = np.array([1.0, 0.0])
        result = mas(a, a, a)
        np.testing.assert_array_almost_equal(result, [1.0, 0.0])


class TestEVI:
    def test_high_swir1_low_swir2(self):
        # SWIR1 high, SWIR2 low -> high contrast
        result = evi(np.array([0.4]), np.array([0.2]), np.array([0.5]))
        # contrast = (0.4-0.2)/(0.4+0.2) = 1/3
        # brightness = (0.4+0.5)/2 = 0.45
        # EVI = 1/3 * 0.45 = 0.15
        assert result[0] == pytest.approx(0.15, rel=1e-3)

    def test_equal_swir(self):
        result = evi(np.array([0.3]), np.array([0.3]), np.array([0.5]))
        assert result[0] == pytest.approx(0.0)


class TestHAZ:
    def test_clay_no_oxide_with_moisture(self):
        # Clay rich, no FeOx, moisture
        result = haz(
            clay=np.array([1.0, 0.0]),
            feox=np.array([0.0, 1.0]),
            nir=np.array([0.5, 0.5]),
            swir1=np.array([0.2, 0.2]),
        )
        # First pixel: high HAZ, second: low
        assert result[0] > result[1]
        assert result[1] == pytest.approx(0.0)

    def test_no_clay_zero_haz(self):
        result = haz(
            clay=np.zeros(3),
            feox=np.zeros(3),
            nir=np.full(3, 0.5),
            swir1=np.full(3, 0.2),
        )
        np.testing.assert_array_almost_equal(result, np.zeros(3))
