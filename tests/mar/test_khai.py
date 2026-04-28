"""Tests for MAR.02 — KHAI."""
from __future__ import annotations

import numpy as np
import pytest

from cussen_geo.mar import khai


class TestKhaiBasic:
    """Triangle kernel basic shape."""

    def test_at_optimum_returns_one(self):
        assert khai(12.0) == 1.0

    def test_at_lower_edge_returns_zero(self):
        # T_opt - delta_t = 12 - 4 = 8 °C
        assert khai(8.0) == 0.0

    def test_at_upper_edge_returns_zero(self):
        # T_opt + delta_t = 12 + 4 = 16 °C
        assert khai(16.0) == 0.0

    def test_below_window_returns_zero(self):
        assert khai(0.0) == 0.0
        assert khai(5.0) == 0.0

    def test_above_window_returns_zero(self):
        assert khai(20.0) == 0.0
        assert khai(30.0) == 0.0

    def test_half_distance_returns_half(self):
        # 12 + 2 = 14 -> distance 2/4 = 0.5 -> KHAI = 0.5
        assert khai(14.0) == pytest.approx(0.5)
        assert khai(10.0) == pytest.approx(0.5)


class TestKhaiSymmetry:
    """KHAI is symmetric around t_opt."""

    @pytest.mark.parametrize("offset", [0.5, 1.0, 1.5, 2.0, 3.0, 3.5])
    def test_symmetric_around_optimum(self, offset):
        cold = khai(12.0 - offset)
        warm = khai(12.0 + offset)
        assert cold == pytest.approx(warm)


class TestKhaiCustomParameters:
    """Custom t_opt and delta_t."""

    def test_warmer_species(self):
        # E.g. a tropical kelp at 25 °C ± 5
        assert khai(25.0, t_opt=25.0, delta_t=5.0) == 1.0
        assert khai(20.0, t_opt=25.0, delta_t=5.0) == pytest.approx(0.0)
        assert khai(30.0, t_opt=25.0, delta_t=5.0) == pytest.approx(0.0)

    def test_narrow_window(self):
        # Stenotherm with delta_t = 1 °C
        result = khai(12.5, t_opt=12.0, delta_t=1.0)
        assert result == pytest.approx(0.5)


class TestKhaiVectorized:
    def test_1d_array(self):
        sst = np.array([10.0, 12.0, 14.0, 17.0])
        result = khai(sst)
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_almost_equal(result, [0.5, 1.0, 0.5, 0.0])

    def test_2d_array(self):
        sst = np.array([[10.0, 12.0], [14.0, 16.0]])
        result = khai(sst)
        assert result.shape == (2, 2)
        np.testing.assert_array_almost_equal(result, [[0.5, 1.0], [0.5, 0.0]])

    def test_scalar_returns_python_float(self):
        result = khai(12.0)
        assert isinstance(result, float)


class TestKhaiValidation:
    def test_zero_delta_t_raises(self):
        with pytest.raises(ValueError, match="delta_t must be positive"):
            khai(12.0, delta_t=0.0)

    def test_negative_delta_t_raises(self):
        with pytest.raises(ValueError, match="delta_t must be positive"):
            khai(12.0, delta_t=-1.0)


class TestKhaiRange:
    """KHAI is always bounded in [0, 1]."""

    def test_random_inputs_stay_in_range(self):
        rng = np.random.default_rng(42)
        sst = rng.uniform(-5, 35, size=1000)
        result = khai(sst)
        assert (result >= 0.0).all()
        assert (result <= 1.0).all()
