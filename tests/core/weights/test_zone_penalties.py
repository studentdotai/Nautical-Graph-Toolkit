#!/usr/bin/env python3
# Copyright (C) 2024-2025 Viktor Kolbasov <contact@studentdotai.com>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


"""
tests/core/weights/test_zone_penalties.py

Buffer-zone penalties.

Shared fixtures live in tests/core/weights/conftest.py.
"""

import numpy as np
import pytest
import geopandas as gpd
from shapely.geometry import LineString



# ─── TestZonePenalties ────────────────────────────────────────────────────────

class TestZonePenalties:
    """Tests for buffer zone → wt_zone_penalty conversion and compliance_zone consumption."""

    def test_apply_zone_penalties_gdf_maps_distances(self, weights_instance):
        """_apply_zone_penalties_gdf maps ft_buffer_zone_dist to configured wt_zone_penalty."""
        gdf = gpd.GeoDataFrame({
            'geometry': [
                LineString([(0, 0), (0.01, 0)]),
                LineString([(0.1, 0), (0.11, 0)]),
                LineString([(0.2, 0), (0.21, 0)]),
                LineString([(0.3, 0), (0.31, 0)]),
            ],
            'ft_buffer_zone_dist': [0.0, 3.0, 4.0, 12.0],
        }, crs="EPSG:4326")

        result = weights_instance._apply_zone_penalties_gdf(gdf)

        assert 'wt_zone_penalty' in result.columns
        # 0.0 NM = open water → no penalty
        assert result.loc[result['ft_buffer_zone_dist'] == 0.0, 'wt_zone_penalty'].iloc[0] == pytest.approx(1.0)
        # 3.0 NM = coastal zone → strongest penalty
        assert result.loc[result['ft_buffer_zone_dist'] == 3.0, 'wt_zone_penalty'].iloc[0] == pytest.approx(2.5)
        # 4.0 NM = contiguous zone
        assert result.loc[result['ft_buffer_zone_dist'] == 4.0, 'wt_zone_penalty'].iloc[0] == pytest.approx(2.0)
        # 12.0 NM = territorial waters → mildest restriction
        assert result.loc[result['ft_buffer_zone_dist'] == 12.0, 'wt_zone_penalty'].iloc[0] == pytest.approx(1.8)

    def test_apply_zone_penalties_gdf_no_column(self, weights_instance):
        """_apply_zone_penalties_gdf sets wt_zone_penalty=1.0 when ft_buffer_zone_dist is absent."""
        gdf = gpd.GeoDataFrame({
            'geometry': [LineString([(0, 0), (0.01, 0)])],
            'weight': [1000.0],
        }, crs="EPSG:4326")

        result = weights_instance._apply_zone_penalties_gdf(gdf)

        assert 'wt_zone_penalty' in result.columns
        np.testing.assert_allclose(result['wt_zone_penalty'], 1.0, err_msg='wt_zone_penalty')

    def test_compliance_zone_none_fallback_uses_wt_zone_penalty(self, weights_instance):
        """compliance_zone=None causes dynamic weights to use wt_zone_penalty column."""
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator

        # Build minimal vessel_params with compliance_zone=None
        vp = WeightCalculator.validate_vessel_params(
            {'draft': 5.0, 'compliance_zone': None},
            weights_instance._default_vessel,
        )
        assert vp['compliance_zone'] is None

        # Simulate edges GDF with pre-computed wt_zone_penalty
        gdf = gpd.GeoDataFrame({
            'geometry': [
                LineString([(0, 0), (0.01, 0)]),   # open water
                LineString([(0.1, 0), (0.11, 0)]), # coastal (3 NM zone)
            ],
            'weight': [1000.0, 1000.0],
            'ft_depth': [50.0, 50.0],
            'ft_buffer_zone_dist': [0.0, 3.0],
            'wt_zone_penalty': [1.0, 2.5],
            'wt_static_penalty': [1.0, 1.0],
            'wt_static_bonus': [0.0, 0.0],
            'wt_static_blocking': [1.0, 1.0],
            'wt_dir': [2.0, 2.0],
        }, crs="EPSG:4326")

        # Run dynamic weights in-memory on GDF directly
        result = weights_instance.calculate_dynamic_weights_gdf(gdf, vp)

        # Coastal edge should have higher penalty_factor than open-water edge
        open_water_pf = result.loc[result['ft_buffer_zone_dist'] == 0.0, 'penalty_factor'].iloc[0]
        coastal_pf = result.loc[result['ft_buffer_zone_dist'] == 3.0, 'penalty_factor'].iloc[0]
        assert coastal_pf > open_water_pf, (
            f"Coastal edge penalty_factor ({coastal_pf}) should exceed open-water ({open_water_pf})"
        )

    def test_compliance_zone_all_ones_no_zone_contribution(self, weights_instance):
        """compliance_zone=[1.0, 1.0, 1.0] produces no zone contribution to penalty_factor."""
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator

        vp = WeightCalculator.validate_vessel_params(
            {'draft': 5.0, 'compliance_zone': [1.0, 1.0, 1.0]},
            weights_instance._default_vessel,
        )
        assert vp['compliance_zone'] == [1.0, 1.0, 1.0]

        gdf = gpd.GeoDataFrame({
            'geometry': [
                LineString([(0, 0), (0.01, 0)]),
                LineString([(0.1, 0), (0.11, 0)]),
            ],
            'weight': [1000.0, 1000.0],
            'ft_depth': [50.0, 50.0],
            'ft_buffer_zone_dist': [0.0, 3.0],
            'wt_zone_penalty': [1.0, 2.5],
            'wt_static_penalty': [1.0, 1.0],
            'wt_static_bonus': [0.0, 0.0],
            'wt_static_blocking': [1.0, 1.0],
            'wt_dir': [2.0, 2.0],
        }, crs="EPSG:4326")

        result = weights_instance.calculate_dynamic_weights_gdf(gdf, vp)

        open_water_pf = result.loc[result['ft_buffer_zone_dist'] == 0.0, 'penalty_factor'].iloc[0]
        coastal_pf = result.loc[result['ft_buffer_zone_dist'] == 3.0, 'penalty_factor'].iloc[0]
        # With all-ones compliance, zone adds no restriction — penalty_factors should be equal
        assert coastal_pf == pytest.approx(open_water_pf, rel=1e-6)

    def test_compliance_zone_per_zone_selective(self, weights_instance):
        """compliance_zone=[2.5, 1.0, 1.0] affects only the 3.0 NM zone."""
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator

        vp = WeightCalculator.validate_vessel_params(
            {'draft': 5.0, 'compliance_zone': [2.5, 1.0, 1.0]},
            weights_instance._default_vessel,
        )

        gdf = gpd.GeoDataFrame({
            'geometry': [
                LineString([(0.0, 0), (0.01, 0)]),   # 3 NM — restricted
                LineString([(0.1, 0), (0.11, 0)]),   # 4 NM — unrestricted (1.0)
                LineString([(0.2, 0), (0.21, 0)]),   # 12 NM — unrestricted (1.0)
            ],
            'weight': [1000.0, 1000.0, 1000.0],
            'ft_depth': [50.0, 50.0, 50.0],
            'ft_buffer_zone_dist': [3.0, 4.0, 12.0],
            'wt_zone_penalty': [2.5, 1.8, 1.3],
            'wt_static_penalty': [1.0, 1.0, 1.0],
            'wt_static_bonus': [0.0, 0.0, 0.0],
            'wt_static_blocking': [1.0, 1.0, 1.0],
            'wt_dir': [2.0, 2.0, 2.0],
        }, crs="EPSG:4326")

        result = weights_instance.calculate_dynamic_weights_gdf(gdf, vp)

        coastal_pf = result.loc[result['ft_buffer_zone_dist'] == 3.0, 'penalty_factor'].iloc[0]
        contiguous_pf = result.loc[result['ft_buffer_zone_dist'] == 4.0, 'penalty_factor'].iloc[0]
        territorial_pf = result.loc[result['ft_buffer_zone_dist'] == 12.0, 'penalty_factor'].iloc[0]

        # 3.0 NM zone is restricted; 4.0 and 12.0 have multiplier=1.0 → same as each other
        assert coastal_pf > contiguous_pf
        assert contiguous_pf == pytest.approx(territorial_pf, rel=1e-6)

    def test_compliance_zone_clamped_to_min_one(self, weights_instance):
        """Values below 1.0 in compliance_zone are clamped to 1.0 (no bonus from zone)."""
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator

        vp = WeightCalculator.validate_vessel_params(
            {'draft': 5.0, 'compliance_zone': [0.5, -1.0, 0.0]},
            weights_instance._default_vessel,
        )
        # All values must be clamped to ≥ 1.0
        assert all(v >= 1.0 for v in vp['compliance_zone'])

    def test_compliance_zone_scalar_broadcast(self, weights_instance):
        """A scalar compliance_zone is broadcast to all three zones."""
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator

        vp = WeightCalculator.validate_vessel_params(
            {'draft': 5.0, 'compliance_zone': 2.0},
            weights_instance._default_vessel,
        )
        assert vp['compliance_zone'] == [2.0, 2.0, 2.0]
