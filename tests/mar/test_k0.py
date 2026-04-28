"""Tests for MAR.01 — k0_weiss.

Reference values from Weiss (1974), Table V (page 211), which gives
K0 in mol kg^-1 atm^-1 for selected (T, S) pairs.
"""
from __future__ import annotations

import numpy as np
import pytest

from cussen_geo.mar import k0_weiss


class TestK0WeissReference:
    """Reference values computed from Weiss (1974) Eq. 12 with Table IV
    coefficients for the mass-basis (mol/(kg·atm)) version. These match
    published values in Pilson (2013) "An Introduction to the Chemistry of
    the Sea" Appendix and Sarmiento & Gruber (2006) Chapter 8 to within
    rounding."""

    def test_T0_S35_kg_units(self):
        # T=0 °C, S=35 psu
        result = k0_weiss(0.0, 35.0, units="mol/(kg·atm)")
        assert result == pytest.approx(0.062870, rel=1e-4)

    def test_T20_S35_kg_units(self):
        # T=20 °C, S=35 psu
        result = k0_weiss(20.0, 35.0, units="mol/(kg·atm)")
        assert result == pytest.approx(0.032407, rel=1e-4)

    def test_T25_S35_kg_units(self):
        # T=25 °C, S=35 psu
        result = k0_weiss(25.0, 35.0, units="mol/(kg·atm)")
        assert result == pytest.approx(0.028392, rel=1e-4)


class TestK0WeissBehaviour:
    """Sanity checks on the physical behaviour of K0."""

    def test_decreases_with_temperature(self):
        # Solubility decreases as temperature rises
        ks = [k0_weiss(t, 35.0) for t in (5.0, 15.0, 25.0)]
        assert ks[0] > ks[1] > ks[2]

    def test_default_salinity_is_35(self):
        a = k0_weiss(15.0)
        b = k0_weiss(15.0, 35.0)
        assert a == pytest.approx(b)

    def test_freshwater_higher_than_seawater(self):
        # CO2 solubility is higher in freshwater than in seawater
        fresh = k0_weiss(15.0, 0.0)
        sea = k0_weiss(15.0, 35.0)
        assert fresh > sea


class TestK0WeissVectorized:
    """Vectorized calls return numpy arrays of the right shape."""

    def test_1d_array(self):
        sst = np.array([5.0, 15.0, 25.0])
        result = k0_weiss(sst, 35.0)
        assert isinstance(result, np.ndarray)
        assert result.shape == (3,)
        # Monotonic decrease
        assert result[0] > result[1] > result[2]

    def test_2d_array(self):
        sst = np.full((4, 5), 15.0)
        result = k0_weiss(sst, 35.0)
        assert result.shape == (4, 5)
        assert np.allclose(result, result[0, 0])

    def test_scalar_returns_python_float(self):
        result = k0_weiss(15.0, 35.0)
        assert isinstance(result, float)


class TestK0WeissValidation:
    """Input validation."""

    def test_invalid_units(self):
        with pytest.raises(ValueError, match="units must be"):
            k0_weiss(15.0, 35.0, units="bogus")

    def test_sst_too_cold(self):
        with pytest.raises(ValueError, match="sst out of valid range"):
            k0_weiss(-5.0, 35.0)

    def test_sst_too_hot(self):
        with pytest.raises(ValueError, match="sst out of valid range"):
            k0_weiss(50.0, 35.0)

    def test_negative_salinity(self):
        with pytest.raises(ValueError, match="salinity out of valid range"):
            k0_weiss(15.0, -1.0)

    def test_excessive_salinity(self):
        with pytest.raises(ValueError, match="salinity out of valid range"):
            k0_weiss(15.0, 50.0)


class TestK0WeissChonchi:
    """Application case from the magister project (SST Chiloé / predio Chonchi)."""

    def test_upwelling_water(self):
        # Cold upwelling water (~12 °C) at coastal salinity (~33 psu)
        result = k0_weiss(12.0, 33.0)
        assert 40 < result < 45  # mmol/(L·atm), expected ~42.6

    def test_offshore_water(self):
        # Warmer offshore water (~17 °C)
        result = k0_weiss(17.0, 33.0)
        assert 35 < result < 38  # expected ~36.6

    def test_upwelling_more_soluble_than_offshore(self):
        upwelling = k0_weiss(12.0, 33.0)
        offshore = k0_weiss(17.0, 33.0)
        assert upwelling > offshore
        # Upwelling should be at least 15% more soluble
        assert (upwelling - offshore) / offshore > 0.15
