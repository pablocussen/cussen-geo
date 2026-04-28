"""Tests for SP — CMPI (Cussen Mars Prospection Indices)."""
from __future__ import annotations

import numpy as np
import pytest

from cussen_geo.sp import ahi, cbi, hmi


class TestHMI:
    def test_both_bands_present(self):
        # BD1900 = BD2300 = 0.04, R1330 = 0.20 -> HMI = 0.04/0.20 = 0.20
        result = hmi(np.array([0.04]), np.array([0.04]), np.array([0.20]))
        assert result[0] == pytest.approx(0.20)

    def test_one_band_missing_zero(self):
        # If either band is 0, HMI = 0
        result = hmi(np.array([0.04]), np.array([0.0]), np.array([0.20]))
        assert result[0] == pytest.approx(0.0)

    def test_negative_clipped_to_zero(self):
        result = hmi(np.array([-0.05]), np.array([0.04]), np.array([0.20]))
        assert result[0] == pytest.approx(0.0)

    def test_low_albedo_filtered(self):
        result = hmi(np.array([0.04]), np.array([0.04]), np.array([0.005]))
        assert np.isnan(result[0])


class TestCBI:
    def test_basic(self):
        # D2300 * MIN * R1330/R2500
        result = cbi(np.array([0.05]), np.array([0.04]),
                     np.array([0.20]), np.array([0.10]))
        # 0.05 * 0.04 * (0.20/0.10) = 0.004
        assert result[0] == pytest.approx(0.004)

    def test_no_doublet(self):
        result = cbi(np.array([0.0]), np.array([0.04]),
                     np.array([0.20]), np.array([0.10]))
        assert result[0] == pytest.approx(0.0)

    def test_negative_inputs_clipped(self):
        result = cbi(np.array([-0.01]), np.array([0.04]),
                     np.array([0.20]), np.array([0.10]))
        assert result[0] == pytest.approx(0.0)


class TestAHI:
    def test_default_weights(self):
        # All inputs uniform -> output uniform
        h = np.array([0.0, 0.5, 1.0])
        c = np.array([0.0, 0.5, 1.0])
        b = np.array([0.0, 0.5, 1.0])
        result = ahi(h, c, b)
        np.testing.assert_array_almost_equal(result, [0.0, 0.5, 1.0])

    def test_invalid_weights(self):
        with pytest.raises(ValueError, match="weights must have exactly 3"):
            ahi(np.array([0.5]), np.array([0.5]), np.array([0.5]),
                weights=(0.5, 0.5))

    def test_custom_weights(self):
        # Only HMI matters: weights (1, 0, 0)
        h = np.array([0.0, 1.0])
        c = np.array([0.0, 0.0])
        b = np.array([0.0, 0.0])
        result = ahi(h, c, b, weights=(1.0, 0.0, 0.0))
        np.testing.assert_array_almost_equal(result, [0.0, 1.0])
