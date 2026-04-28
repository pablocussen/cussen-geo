"""Tests for SP — CASI (Cussen Asteroid Spectral Indices)."""
from __future__ import annotations

import numpy as np
import pytest

from cussen_geo.sp import mmi, mvi, vmi


class TestVMI:
    def test_pure_C_type(self):
        # Hydrated, flat slope, no silicate bands -> high VMI
        result = vmi(
            hydration=np.array([0.08]),
            slope=np.array([-0.1]),
            bd1_depth=np.array([0.0]),
        )
        assert result[0] > 0.85

    def test_pure_S_type(self):
        # No hydration, red slope, deep BD1 -> low VMI
        result = vmi(
            hydration=np.array([0.0]),
            slope=np.array([0.5]),
            bd1_depth=np.array([0.30]),
        )
        assert result[0] < 0.3

    def test_invalid_weights(self):
        with pytest.raises(ValueError, match="weights must have exactly 3"):
            vmi(np.array([0.0]), np.array([0.0]), np.array([0.0]),
                weights=(0.5, 0.5))


class TestMMI:
    def test_pure_M_type(self):
        # Featureless, moderate slope, no bands
        result = mmi(
            curvature=np.array([0.0]),
            slope=np.array([0.4]),  # = slope_optimum
            bd1_depth=np.array([0.0]),
            bd2_depth=np.array([0.0]),
        )
        assert result[0] > 0.95

    def test_curved_band_rich(self):
        # High curvature, deep bands -> low MMI
        result = mmi(
            curvature=np.array([0.5]),
            slope=np.array([0.8]),
            bd1_depth=np.array([0.4]),
            bd2_depth=np.array([0.25]),
        )
        assert result[0] < 0.4

    def test_invalid_weights(self):
        with pytest.raises(ValueError, match="weights must have exactly 3"):
            mmi(np.array([0.0]), np.array([0.0]),
                np.array([0.0]), np.array([0.0]),
                weights=(0.5,))


class TestMVI:
    def test_high_score_low_dv(self):
        # High VMI + low delta-v -> high MVI
        result = mvi(
            vmi_arr=np.array([0.8]),
            mmi_arr=np.array([0.2]),
            delta_v=np.array([4.5]),
        )
        # exp(-(4.5-4.5)/3) = 1, so MVI = 0.8 * 1 = 0.8
        assert result[0] == pytest.approx(0.8)

    def test_high_dv_penalty(self):
        # Same resource, high delta-v -> reduced MVI
        result = mvi(
            vmi_arr=np.array([0.8]),
            mmi_arr=np.array([0.2]),
            delta_v=np.array([10.0]),
        )
        assert result[0] < 0.3

    def test_takes_max_of_vmi_mmi(self):
        # MVI uses the higher of (VMI, MMI)
        result = mvi(
            vmi_arr=np.array([0.3]),
            mmi_arr=np.array([0.7]),
            delta_v=np.array([4.5]),
        )
        assert result[0] == pytest.approx(0.7)
