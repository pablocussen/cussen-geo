"""Tests for SP — CLPI (Cussen Lunar Prospection Indices)."""
from __future__ import annotations

import numpy as np
import pytest

from cussen_geo.sp import hpi, mri, opi


class TestMRI:
    def test_high_ibd_high_mri(self):
        # Strong absorption + low albedo -> high MRI
        result = mri(np.array([0.20]), np.array([0.20]), np.array([0.10]))
        assert result[0] == pytest.approx(4.0)

    def test_low_ibd_low_mri(self):
        # Weak absorption -> low MRI
        result = mri(np.array([0.01]), np.array([0.01]), np.array([0.10]))
        assert result[0] == pytest.approx(0.01, rel=1e-2)

    def test_low_albedo_filtered(self):
        # R750 below threshold -> NaN
        result = mri(np.array([0.10]), np.array([0.10]), np.array([0.005]))
        assert np.isnan(result[0])

    def test_2d_array(self):
        ibd = np.full((3, 3), 0.10)
        r750 = np.full((3, 3), 0.10)
        result = mri(ibd, ibd, r750)
        assert result.shape == (3, 3)
        assert np.allclose(result, 1.0)


class TestHPI:
    def test_strong_hydration(self):
        # 2800 reflectance below continuum -> positive HPI
        result = hpi(np.array([0.10]), np.array([0.08]), np.array([0.10]))
        assert result[0] == pytest.approx(0.2)

    def test_no_hydration(self):
        # 2800 == continuum -> HPI ~ 0
        result = hpi(np.array([0.10]), np.array([0.10]), np.array([0.10]))
        assert result[0] == pytest.approx(0.0)

    def test_zero_continuum_returns_nan(self):
        result = hpi(np.array([0.0]), np.array([0.05]), np.array([0.0]))
        assert np.isnan(result[0])


class TestOPI:
    def test_olivine_pure(self):
        # Strong 1um, no 2um -> high OPI
        result = opi(np.array([0.20]), np.array([0.0]))
        assert result[0] == pytest.approx(0.20)

    def test_pyroxene_dominated(self):
        # Strong both bands -> low OPI
        result = opi(np.array([0.20]), np.array([0.10]))
        assert result[0] == pytest.approx(0.0)

    def test_invalid_threshold(self):
        with pytest.raises(ValueError, match="bd2_threshold must be positive"):
            opi(np.array([0.1]), np.array([0.05]), bd2_threshold=0.0)

    def test_2d(self):
        bd1 = np.full((4, 4), 0.10)
        bd2 = np.zeros((4, 4))
        result = opi(bd1, bd2)
        assert result.shape == (4, 4)
        assert np.allclose(result, 0.10)
