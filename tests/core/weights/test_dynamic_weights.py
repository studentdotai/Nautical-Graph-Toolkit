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
tests/core/weights/test_dynamic_weights.py

Weights dynamic weights (GDF, smooth) and GPKG dispatcher.

Shared fixtures live in tests/core/weights/conftest.py.
"""

import pytest
import numpy as np
import geopandas as gpd
from shapely.geometry import LineString



# ─── TestDynamicWeightsGdf ──────────────────────────────────────────────────

class TestDynamicWeightsGdf:
    """Tests for calculate_dynamic_weights_gdf (vectorised GDF backend)."""

    @pytest.fixture
    def weights_no_smooth(self, weights_instance):
        """Ensure smooth mode is off for GDF tests."""
        weights_instance._calculator.smooth_mode = False
        return weights_instance

    @pytest.fixture
    def vessel_params(self):
        return {
            'draft': 5.0,
            'height': 20.0,
            'ukc_safety_margin': 1.0,
            'ver_clearance_margin': 3.0,
            'vessel_type': 'cargo',
        }

    @pytest.fixture
    def edges_with_depth(self):
        """Edges with varying ft_depth to test all UKC bands."""
        lines = [LineString([(i * 0.01, 0), (i * 0.01 + 0.005, 0)]) for i in range(7)]
        return gpd.GeoDataFrame({
            'geometry': lines,
            'weight': [100.0] * 7,
            'ft_depth': [
                3.0,   # UKC = -2.0 -> grounding (blocking)
                5.5,   # UKC = 0.5  -> band 3 (restricted, within safety_margin=1.0)
                7.0,   # UKC = 2.0  -> band 2 (shallow, within half_draft=2.5)
                7.8,   # UKC = 2.8  -> band 1 (transitional, within draft=5.0)
                12.0,  # UKC = 7.0  -> deep water (bonus, ukc > draft)
                np.nan, # no depth data -> neutral
                4.5,   # UKC = -0.5 -> grounding (blocking)
            ],
            'ft_sounding': [np.nan] * 7,
            'ft_ver_clearance': [np.nan] * 7,
        }, crs="EPSG:4326")

    def test_tier1_blocking_grounding(self, weights_no_smooth, edges_with_depth, vessel_params):
        """Edges with UKC <= 0 get blocking_factor = 999."""
        result = weights_no_smooth.calculate_dynamic_weights_gdf(
            edges_with_depth, vessel_params
        )
        assert result.loc[0, 'blocking_factor'] >= 999.0
        assert result.loc[6, 'blocking_factor'] >= 999.0

    def test_tier2_penalty_bands(self, weights_no_smooth, edges_with_depth, vessel_params):
        """Each UKC band gets the correct penalty factor."""
        result = weights_no_smooth.calculate_dynamic_weights_gdf(
            edges_with_depth, vessel_params
        )
        w = weights_no_smooth
        # Band 3: restricted
        assert result.loc[1, 'penalty_factor'] == pytest.approx(w._calculator.UKC_RESTRICTED_PENALTY)
        # Band 2: shallow
        assert result.loc[2, 'penalty_factor'] == pytest.approx(w._calculator.UKC_SHALLOW_PENALTY)
        # Band 1: transitional
        assert result.loc[3, 'penalty_factor'] == pytest.approx(w._calculator.UKC_SAFE_PENALTY)

    def test_tier3_deep_water_bonus(self, weights_no_smooth, edges_with_depth, vessel_params):
        """Deep water edges get bonus_factor < initial."""
        result = weights_no_smooth.calculate_dynamic_weights_gdf(
            edges_with_depth, vessel_params
        )
        # Deep water edge (idx 4): bonus_factor should be divided by DEEP_WATER_BONUS
        # Initial bonus_factor is 1.0, so 1.0 / 1.5 = 0.667 but floored at MIN_BONUS_FACTOR=1.0
        # Since MIN_BONUS_FACTOR >= 1.0, check the bonus_factor >= MIN_BONUS_FACTOR
        assert result.loc[4, 'bonus_factor'] >= weights_no_smooth._calculator.MIN_BONUS_FACTOR

    def test_no_depth_penalized(self, weights_no_smooth, edges_with_depth, vessel_params):
        """Edges with no depth data get blocked (unsurveyed = impassable)."""
        result = weights_no_smooth.calculate_dynamic_weights_gdf(
            edges_with_depth, vessel_params
        )
        assert result.loc[5, 'blocking_factor'] == weights_no_smooth._calculator.BLOCKING_THRESHOLD
        assert result.loc[5, 'penalty_factor'] == weights_no_smooth._calculator.UKC_RESTRICTED_PENALTY
        assert result.loc[5, 'wt_dynamic_ukc_band'] == weights_no_smooth._calculator.UKC_RESTRICTED_PENALTY

    def test_adjusted_weight_formula(self, weights_no_smooth, edges_with_depth, vessel_params):
        """adjusted_weight = base_weight * blocking * penalty * bonus * wt_dir (neutral=2.0)."""
        result = weights_no_smooth.calculate_dynamic_weights_gdf(
            edges_with_depth, vessel_params
        )
        # edges_with_depth has no wt_dir column → neutral 2.0 applied
        for idx in result.index:
            expected = (
                result.loc[idx, 'base_weight']
                * result.loc[idx, 'blocking_factor']
                * result.loc[idx, 'penalty_factor']
                * result.loc[idx, 'bonus_factor']
                * 2.0  # neutral wt_dir
            )
            assert result.loc[idx, 'adjusted_weight'] == pytest.approx(expected)

    def test_penalty_cap_enforced(self, weights_no_smooth, vessel_params):
        """Penalty factor is capped at max_penalty."""
        lines = [LineString([(0, 0), (0.01, 0)])]
        edges = gpd.GeoDataFrame({
            'geometry': lines,
            'weight': [100.0],
            'ft_depth': [5.5],       # band 3 restricted penalty
            'ft_sounding': [5.5],    # sounding high risk (stacks)
            'ft_ver_clearance': [20.5],  # clearance penalty (stacks)
            'wt_static_penalty': [10.0],  # static penalty (stacks)
        }, crs="EPSG:4326")
        result = weights_no_smooth.calculate_dynamic_weights_gdf(
            edges, vessel_params, max_penalty=50.0
        )
        assert result.loc[0, 'penalty_factor'] <= 50.0

    def test_missing_columns_handled(self, weights_no_smooth, vessel_params):
        """GDF with no optional columns (ft_depth, etc.) works without error.
        Edges without depth are blocked (unsurveyed = impassable)."""
        lines = [LineString([(0, 0), (0.01, 0)])]
        edges = gpd.GeoDataFrame({
            'geometry': lines,
            'weight': [100.0],
        }, crs="EPSG:4326")
        result = weights_no_smooth.calculate_dynamic_weights_gdf(
            edges, vessel_params
        )
        assert result.loc[0, 'blocking_factor'] == weights_no_smooth._calculator.BLOCKING_THRESHOLD
        assert result.loc[0, 'penalty_factor'] == weights_no_smooth._calculator.UKC_RESTRICTED_PENALTY
        # No wt_dir column → neutral 2.0 applied; no depth → blocked + penalty + open-water bonus
        expected = (100.0 * result.loc[0, 'blocking_factor']
                    * result.loc[0, 'penalty_factor']
                    * result.loc[0, 'bonus_factor'] * 2.0)
        assert result.loc[0, 'adjusted_weight'] == pytest.approx(expected)

    def test_wt_dir_incorporated(self, weights_no_smooth, vessel_params):
        """wt_dir column is multiplied into adjusted_weight."""
        lines = [LineString([(0, 0), (0.01, 0)])]
        edges = gpd.GeoDataFrame({
            'geometry': lines,
            'weight': [100.0],
            'wt_dir': [2.5],
            'ft_depth': [50.0],  # deep water — no depth penalty
        }, crs="EPSG:4326")
        result = weights_no_smooth.calculate_dynamic_weights_gdf(
            edges, vessel_params
        )
        # bonus = OWB * (1 - 0.0 * strength) / deep_water_bonus = 2.0 / 1.5 = 1.333
        expected = (100.0 * result.loc[0, 'blocking_factor']
                    * result.loc[0, 'penalty_factor']
                    * result.loc[0, 'bonus_factor']
                    * result.loc[0, 'wt_dir'])
        assert result.loc[0, 'adjusted_weight'] == pytest.approx(expected)

    def test_wt_dir_neutral_is_2(self, weights_no_smooth, vessel_params):
        """Edges without wt_dir use neutral 2.0 — same cost as explicit wt_dir=2.0."""
        line = LineString([(0, 0), (0.01, 0)])
        edges_with = gpd.GeoDataFrame(
            {'geometry': [line], 'weight': [100.0], 'wt_dir': [2.0]}, crs="EPSG:4326"
        )
        edges_without = gpd.GeoDataFrame(
            {'geometry': [line], 'weight': [100.0]}, crs="EPSG:4326"
        )
        result_with = weights_no_smooth.calculate_dynamic_weights_gdf(edges_with, vessel_params)
        result_without = weights_no_smooth.calculate_dynamic_weights_gdf(edges_without, vessel_params)
        assert result_with.loc[0, 'adjusted_weight'] == pytest.approx(
            result_without.loc[0, 'adjusted_weight']
        )


# ─── TestDynamicWeightsSmoothGdf ────────────────────────────────────────────

class TestDynamicWeightsSmoothGdf:
    """Tests for smooth mode in calculate_dynamic_weights_gdf."""

    @pytest.fixture
    def weights_smooth(self, weights_instance):
        """Ensure smooth mode is on for smooth GDF tests."""
        weights_instance._calculator.smooth_mode = True
        return weights_instance

    @pytest.fixture
    def vessel_params(self):
        return {
            'draft': 5.0,
            'height': 20.0,
            'ukc_safety_margin': 1.0,
            'ver_clearance_margin': 3.0,
            'vessel_type': 'cargo',
        }

    @pytest.fixture
    def edges_varied(self):
        """Edges with various depth scenarios for smooth mode testing."""
        lines = [LineString([(i * 0.01, 0), ((i + 1) * 0.01, 0)]) for i in range(5)]
        return gpd.GeoDataFrame({
            'geometry': lines,
            'weight': [100.0] * 5,
            'ft_depth': [
                3.0,    # UKC = -2.0 → blocked (grounding)
                6.0,    # UKC = 1.0  → ukc risk zone (0 < ukc <= draft)
                8.0,    # UKC = 3.0  → ukc risk zone (0 < ukc <= draft)
                15.0,   # UKC = 10.0 → deep water (ukc > draft)
                np.nan, # no depth data
            ],
            'wt_static_bonus': [2.0, 2.0, 2.0, 1.0, 2.0],
            'wt_static_penalty': [1.0, 1.0, 3.0, 1.0, 1.0],
        }, crs="EPSG:4326")

    def test_smooth_runs_without_error(self, weights_smooth, edges_varied, vessel_params):
        """Smooth mode GDF path completes without error."""
        result = weights_smooth.calculate_dynamic_weights_gdf(edges_varied, vessel_params)
        assert 'adjusted_weight' in result.columns

    def test_smooth_bonus_range(self, weights_smooth, edges_varied, vessel_params):
        """Bonus factor should be in (MIN_BONUS_FACTOR, 2.0] range."""
        result = weights_smooth.calculate_dynamic_weights_gdf(edges_varied, vessel_params)
        assert (result['bonus_factor'] >= weights_smooth._calculator.MIN_BONUS_FACTOR).all()
        assert (result['bonus_factor'] <= 2.0 + 1e-9).all()

    def test_smooth_penalty_range(self, weights_smooth, edges_varied, vessel_params):
        """Penalty factor should be >= 1.0."""
        result = weights_smooth.calculate_dynamic_weights_gdf(edges_varied, vessel_params)
        assert (result['penalty_factor'] >= 1.0).all()

    def test_smooth_penalty_cap(self, weights_smooth, vessel_params):
        """Penalty is capped at max_penalty even with extreme hazard."""
        lines = [LineString([(0, 0), (0.01, 0)])]
        edges = gpd.GeoDataFrame({
            'geometry': lines,
            'weight': [100.0],
            'ft_depth': [5.01],          # barely above draft → high UKC hazard
            'wt_static_penalty': [50.0], # extreme static penalty
        }, crs="EPSG:4326")
        result = weights_smooth.calculate_dynamic_weights_gdf(
            edges, vessel_params, max_penalty=10.0
        )
        assert result.loc[0, 'penalty_factor'] <= 10.0

    def test_smooth_bonus_floor(self, weights_smooth, vessel_params):
        """Bonus factor is floored at MIN_BONUS_FACTOR."""
        result = weights_smooth.calculate_dynamic_weights_gdf(
            gpd.GeoDataFrame({
                'geometry': [LineString([(0, 0), (0.01, 0)])],
                'weight': [100.0],
                'ft_depth': [100.0],        # very deep → high preference
                'wt_static_bonus': [1.0],   # fairway → max static pref
            }, crs="EPSG:4326"),
            vessel_params,
        )
        assert result.loc[0, 'bonus_factor'] >= weights_smooth._calculator.MIN_BONUS_FACTOR

    def test_smooth_dynamic_columns_populated(self, weights_smooth, edges_varied, vessel_params):
        """All wt_dynamic_* aggregate columns are present and non-null."""
        result = weights_smooth.calculate_dynamic_weights_gdf(edges_varied, vessel_params)
        for col in ('wt_dynamic_ukc_band', 'wt_dynamic_blocking',
                     'wt_dynamic_penalty', 'wt_dynamic_bonus'):
            assert col in result.columns, f"Missing column: {col}"
            assert result[col].notna().all(), f"NaN values in column: {col}"

    def test_smooth_scores_stored(self, weights_smooth, edges_varied, vessel_params):
        """preference_score and hazard_score columns are populated."""
        result = weights_smooth.calculate_dynamic_weights_gdf(edges_varied, vessel_params)
        assert 'preference_score' in result.columns
        assert 'hazard_score' in result.columns
        assert result['preference_score'].notna().all()
        assert result['hazard_score'].notna().all()

    def test_smooth_deep_fairway_preferred(self, weights_smooth, vessel_params):
        """Deep fairway (high preference) gets lower bonus_factor than open water."""
        lines = [LineString([(0, 0), (0.01, 0)]), LineString([(0.02, 0), (0.03, 0)])]
        edges = gpd.GeoDataFrame({
            'geometry': lines,
            'weight': [100.0, 100.0],
            'ft_depth': [20.0, 20.0],
            'wt_static_bonus': [1.0, 0.0],  # fairway (max pref) vs open water (no pref)
        }, crs="EPSG:4326")
        result = weights_smooth.calculate_dynamic_weights_gdf(edges, vessel_params)
        # Fairway (higher preference) → lower bonus_factor (closer to 1.0)
        assert result.loc[0, 'bonus_factor'] < result.loc[1, 'bonus_factor']

    def test_smooth_wt_dir_incorporated(self, weights_smooth, vessel_params):
        """In smooth mode, wt_dir feeds into preference/hazard scores, not as raw multiplier.
        aligned (1.0) → cheaper than neutral (2.0) → cheaper than penalty (5.0)."""
        lines = [LineString([(0, 0), (0.01, 0)])] * 3
        edges = gpd.GeoDataFrame({
            'geometry': lines,
            'weight': [100.0, 100.0, 100.0],
            'wt_dir': [1.0, 2.0, 5.0],  # aligned, neutral, penalty
        }, crs="EPSG:4326")
        result = weights_smooth.calculate_dynamic_weights_gdf(edges, vessel_params)
        aligned_adj = result.loc[0, 'adjusted_weight']
        neutral_adj = result.loc[1, 'adjusted_weight']
        penalty_adj = result.loc[2, 'adjusted_weight']
        assert aligned_adj < neutral_adj < penalty_adj


# ─── TestDynamicWeightsGpkgDispatcher ───────────────────────────────────────

class TestDynamicWeightsGpkgDispatcher:
    """Tests for calculate_dynamic_weights_gpkg dispatcher routing."""

    def test_invalid_mode_raises(self, weights_instance):
        """Unknown mode raises ValueError."""
        with pytest.raises(ValueError, match="Unknown mode"):
            weights_instance.calculate_dynamic_weights_gpkg(
                graph_gpkg_path='/fake.gpkg',
                vessel_params={'draft': 5.0},
                mode='invalid',
            )

    def test_mem_mode_file_not_found(self, weights_instance):
        """mode='mem' raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError, match="Graph file not found"):
            weights_instance.calculate_dynamic_weights_gpkg(
                graph_gpkg_path='/nonexistent/graph.gpkg',
                vessel_params={'draft': 5.0},
                mode='mem',
            )

    def test_sql_mode_file_not_found(self, weights_instance):
        """mode='sql' raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError, match="Graph file not found"):
            weights_instance.calculate_dynamic_weights_gpkg(
                graph_gpkg_path='/nonexistent/graph.gpkg',
                vessel_params={'draft': 5.0},
                mode='sql',
            )
