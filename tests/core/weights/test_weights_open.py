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
tests/core/weights/test_weights_open.py

WeightsOpen (ML-oriented flat columns): static, informational skip, dynamic, smooth.

Shared fixtures live in tests/core/weights/conftest.py.
"""

import pytest
import numpy as np
import geopandas as gpd
from shapely.geometry import LineString, Polygon

from nautical_graph_toolkit.core.weights import Weights, WeightsOpen


class TestWeightsOpenStaticGdf:
    """Verify WeightsOpen.apply_static_weights_gdf produces matching aggregated columns."""

    def test_aggregated_columns_match_weights(
        self, weights_instance, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """wt_static_blocking/penalty/bonus must be identical between Weights and WeightsOpen."""
        caution_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [caution_poly]}, crs="EPSG:4326"
        )
        layers = ['tssbnd']

        result_w = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=layers
        )
        result_wo = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=layers
        )

        for col in ('wt_static_blocking', 'wt_static_penalty', 'wt_static_bonus'):
            np.testing.assert_array_almost_equal(
                result_w[col].values, result_wo[col].values,
                err_msg=f"Column {col} mismatch between Weights and WeightsOpen"
            )

    def test_aggregated_columns_match_with_lndare(
        self, weights_instance, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """Parity check with LNDARE blocking layer."""
        land_poly = Polygon([
            (-0.001, -0.001), (0.005, -0.001), (0.005, 0.001), (-0.001, 0.001)
        ])

        result_w = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['lndare'], land_area_layer=land_poly
        )
        result_wo = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['lndare'], land_area_layer=land_poly
        )

        for col in ('wt_static_blocking', 'wt_static_penalty', 'wt_static_bonus'):
            np.testing.assert_array_almost_equal(
                result_w[col].values, result_wo[col].values,
                err_msg=f"Column {col} mismatch with LNDARE"
            )

    def test_wt_static_sources_not_in_output(
        self, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """WeightsOpen output must NOT contain wt_static_sources — flat columns instead."""
        caution_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [caution_poly]}, crs="EPSG:4326"
        )
        result = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['tssbnd']
        )
        assert 'wt_static_sources' not in result.columns, \
            "WeightsOpen should not expose wt_static_sources"
        assert 'wt_tssbnd' in result.columns, "Expected flat wt_tssbnd column"
        assert 'wt_tssbnd_n' in result.columns, "Expected flat wt_tssbnd_n column"

    def test_aggregated_columns_match_with_dangerous_layer(
        self, weights_instance, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """DANGEROUS layer (wrecks) → wt_static_blocking parity between Weights and WeightsOpen."""
        danger_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [danger_poly]}, crs="EPSG:4326"
        )
        r_w  = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['wrecks']
        )
        r_wo = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['wrecks']
        )
        for col in ('wt_static_blocking', 'wt_static_penalty', 'wt_static_bonus'):
            np.testing.assert_array_almost_equal(
                r_w[col].values, r_wo[col].values,
                err_msg=f"Column {col} mismatch (DANGEROUS layer)"
            )

    def test_blocking_tier_flat_column_populated(
        self, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """DANGEROUS layer → wt_wrecks / wt_wrecks_n flat columns hold blocking weight."""
        danger_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [danger_poly]}, crs="EPSG:4326"
        )
        result = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['wrecks']
        )
        assert 'wt_wrecks' in result.columns, "Expected wt_wrecks column"
        assert 'wt_wrecks_n' in result.columns, "Expected wt_wrecks_n column"
        assert result['wt_wrecks'].max() > 1.0, "Blocking layer should produce wt > 1.0"
        assert result['wt_wrecks_n'].max() == 1

    def test_postgis_signature_has_buffer_zone_params(self):
        """apply_static_weights_postgis must accept buffer_zones, save_buffer_zones, grid_schema, save_land_grid."""
        import inspect
        sig = inspect.signature(WeightsOpen.apply_static_weights_postgis)
        assert 'buffer_zones' in sig.parameters, "Missing buffer_zones param"
        assert 'save_buffer_zones' in sig.parameters, "Missing save_buffer_zones param"
        assert 'grid_schema' in sig.parameters, "Missing grid_schema param"
        assert 'save_land_grid' in sig.parameters, "Missing save_land_grid param"
        assert sig.parameters['buffer_zones'].default is False
        assert sig.parameters['save_buffer_zones'].default is False
        assert sig.parameters['grid_schema'].default == 'grid'
        assert sig.parameters['save_land_grid'].default is True

    def test_weights_postgis_signature_has_grid_params(self):
        """Weights.apply_static_weights_postgis must accept grid_schema and save_land_grid."""
        import inspect
        sig = inspect.signature(Weights.apply_static_weights_postgis)
        assert 'grid_schema' in sig.parameters, "Missing grid_schema param"
        assert 'save_land_grid' in sig.parameters, "Missing save_land_grid param"
        assert sig.parameters['grid_schema'].default == 'grid'
        assert sig.parameters['save_land_grid'].default is True

    def test_gpkg_signature_has_missing_params(self):
        """apply_static_weights_gpkg must accept save_land_grid, buffer_zones, save_buffer_zones."""
        import inspect
        sig = inspect.signature(WeightsOpen.apply_static_weights_gpkg)
        for param in ('save_land_grid', 'buffer_zones', 'save_buffer_zones'):
            assert param in sig.parameters, f"Missing {param} param"


class TestWeightsOpenFlatColumns:
    """Verify wt_{name} and wt_{name}_n flat columns are created correctly."""

    def test_flat_columns_created_for_layers(
        self, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """wt_{name} and wt_{name}_n columns must exist for each processed layer."""
        caution_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [caution_poly]}, crs="EPSG:4326"
        )
        result = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['tssbnd']
        )
        assert 'wt_tssbnd' in result.columns, "Expected wt_tssbnd column"
        assert 'wt_tssbnd_n' in result.columns, "Expected wt_tssbnd_n column"

    def test_flat_columns_have_correct_values(
        self, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """wt_{name} should contain the weight, wt_{name}_n should contain the count."""
        caution_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [caution_poly]}, crs="EPSG:4326"
        )
        result = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['tssbnd']
        )
        # Edge 0 should be affected (overlaps the polygon)
        affected_idx = result[result['wt_tssbnd_n'] > 0].index[0]
        tssbnd_class = weights_open_instance.classifier.get_classification('TSSBND')
        expected_weight = tssbnd_class['risk_multiplier']
        assert result.at[affected_idx, 'wt_tssbnd'] == pytest.approx(expected_weight)
        assert result.at[affected_idx, 'wt_tssbnd_n'] >= 1

    def test_unaffected_edges_have_neutral_values(
        self, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """Edges without spatial matches should have neutral flat column values."""
        caution_poly = Polygon([
            (-0.001, -0.001), (0.005, -0.001), (0.005, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [caution_poly]}, crs="EPSG:4326"
        )
        result = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['tssbnd']
        )
        # Edge 1 (at 0.1, 0.0) should not be affected
        unaffected = result[result['wt_tssbnd_n'] == 0]
        assert len(unaffected) == 1, "only edge 1 lies outside the caution polygon"
        assert unaffected['wt_tssbnd'].iloc[0] == pytest.approx(1.0)
        assert unaffected['wt_tssbnd_n'].iloc[0] == 0

    def test_lndare_flat_columns(
        self, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """LNDARE should produce wt_lndare and wt_lndare_n columns."""
        land_poly = Polygon([
            (-0.001, -0.001), (0.005, -0.001), (0.005, 0.001), (-0.001, 0.001)
        ])
        result = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['lndare'], land_area_layer=land_poly,
        )
        assert 'wt_lndare' in result.columns
        assert 'wt_lndare_n' in result.columns
        # The blocked edge should have blocking threshold weight and N=1
        blocked = result[result['wt_static_blocking'] > 1.0]
        if len(blocked) > 0:
            assert blocked['wt_lndare'].iloc[0] > 1.0
            assert blocked['wt_lndare_n'].iloc[0] == 1

    def test_multiple_layers_all_get_flat_columns(
        self, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """Each layer in static_layers should produce its own flat columns."""
        poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [poly]}, crs="EPSG:4326"
        )
        result = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['tssbnd', 'resare']
        )
        for ln in ('tssbnd', 'resare'):
            assert f'wt_{ln}' in result.columns, f"Missing wt_{ln}"
            assert f'wt_{ln}_n' in result.columns, f"Missing wt_{ln}_n"

    def test_flat_column_n_is_integer_dtype(
        self, weights_open_instance, sample_edges_gdf, mock_factory
    ):
        """wt_{name}_n must have integer dtype — not float64 — for GNN compatibility."""
        caution_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [caution_poly]}, crs="EPSG:4326"
        )
        result = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['tssbnd']
        )
        assert result['wt_tssbnd_n'].dtype in (np.int64, np.int32, int), (
            f"Expected integer dtype, got {result['wt_tssbnd_n'].dtype}"
        )


# ─── TestWeightsOpenInformationalSkip ────────────────────────────────────────

class TestWeightsOpenInformationalSkip:
    """WeightsOpen must skip INFORMATIONAL layers without I/O — same as Weights."""

    @pytest.mark.parametrize('layer', ['lights', 'airare', 'buisgl'])
    def test_informational_layer_not_loaded(
        self, weights_open_instance, sample_edges_gdf, mock_factory, layer
    ):
        """INFORMATIONAL layers must not trigger get_layer in WeightsOpen."""
        weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=[layer]
        )
        mock_factory.get_layer.assert_not_called()

    def test_informational_layer_flat_column_stays_neutral(
        self, weights_open_instance, sample_edges_gdf
    ):
        """INFORMATIONAL layer is skipped (no I/O), so its flat column stays at neutral value."""
        result = weights_open_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['lights']
        )
        # Column is pre-initialized with neutral 1.0 — never updated because the layer is skipped
        if 'wt_lights' in result.columns:
            np.testing.assert_allclose(result['wt_lights'], 1.0, err_msg="Skipped informational layer must stay neutral")
            np.testing.assert_allclose(result['wt_lights_n'], 0, err_msg="Skipped informational layer N must stay 0")


# ─── WeightsOpen Dynamic Tests ──────────────────────────────────────────────


class TestWeightsOpenDynamicGdf:
    """Verify WeightsOpen.calculate_dynamic_weights_gdf produces matching + tracking columns."""

    def test_matching_columns_match_parent(
        self, weights_instance, weights_open_instance, dynamic_edges_gdf
    ):
        """Aggregated dynamic columns must match between parent and WeightsOpen."""
        vp = {'draft': 5.0, 'height': 25.0}

        result_w = weights_instance.calculate_dynamic_weights_gdf(
            dynamic_edges_gdf.copy(), vp
        )
        result_wo = weights_open_instance.calculate_dynamic_weights_gdf(
            dynamic_edges_gdf.copy(), vp
        )

        for col in ('blocking_factor', 'penalty_factor', 'bonus_factor',
                     'adjusted_weight', 'base_weight',
                     'wt_dynamic_blocking', 'wt_dynamic_penalty', 'wt_dynamic_bonus',
                     'wt_dynamic_ukc_band'):
            np.testing.assert_array_almost_equal(
                result_w[col].values, result_wo[col].values,
                err_msg=f"Column {col} mismatch between Weights and WeightsOpen"
            )

        # ukc_meters may have NaN — compare where both are not NaN
        mask = result_w['ukc_meters'].notna()
        np.testing.assert_array_almost_equal(
            result_w.loc[mask, 'ukc_meters'].values,
            result_wo.loc[mask, 'ukc_meters'].values,
            err_msg="ukc_meters mismatch"
        )

    def test_individual_tracking_columns_exist(
        self, weights_open_instance, dynamic_edges_gdf
    ):
        """WeightsOpen-specific tracking columns must be present."""
        vp = {'draft': 5.0, 'height': 25.0}
        result = weights_open_instance.calculate_dynamic_weights_gdf(
            dynamic_edges_gdf.copy(), vp
        )
        for col in ('wt_dynamic_clearance', 'wt_dynamic_wrecks', 'wt_dynamic_obstrn',
                     'wt_dynamic_deep_water', 'wt_dynamic_anchorage'):
            assert col in result.columns, f"Missing WeightsOpen column: {col}"
        # wt_dynamic_sources must NOT be in WeightsOpen output
        assert 'wt_dynamic_sources' not in result.columns, \
            "WeightsOpen should not expose wt_dynamic_sources"

    def test_deep_water_tracking(
        self, weights_open_instance, dynamic_edges_gdf
    ):
        """Edge with UKC > draft should have wt_dynamic_deep_water set."""
        vp = {'draft': 5.0, 'height': 25.0}
        result = weights_open_instance.calculate_dynamic_weights_gdf(
            dynamic_edges_gdf.copy(), vp
        )
        # Edge 1: depth=35, UKC=30 > draft=5 → deep water
        assert result.iloc[1]['wt_dynamic_deep_water'] > 1.0, (
            "Edge 1 should have deep water bonus (DEEP_WATER_BONUS > 1.0 by config constraint)"
        )
        # Edge 0: depth=8, UKC=3 < draft=5 → no deep water
        assert result.iloc[0]['wt_dynamic_deep_water'] == pytest.approx(1.0), (
            "Edge 0 should NOT have deep water bonus"
        )

    def test_clearance_tracking_non_neutral(
        self, weights_open_instance, dynamic_edges_with_tracking
    ):
        """Edge with tight vertical clearance must have wt_dynamic_clearance > 1.0."""
        vp = {'draft': 5.0, 'height': 20.0}
        result = weights_open_instance.calculate_dynamic_weights_gdf(
            dynamic_edges_with_tracking.copy(), vp
        )
        assert result.iloc[0]['wt_dynamic_clearance'] > 1.0, (
            "Edge 0 has tight clearance (21m < height+safety) → clearance penalty > 1.0"
        )
        assert result.iloc[3]['wt_dynamic_clearance'] == pytest.approx(1.0), (
            "Edge 3 (neutral) must have clearance factor 1.0"
        )

    def test_hazard_tracking_non_neutral(
        self, weights_open_instance, dynamic_edges_with_tracking
    ):
        """Edge with sounding hazard must have wt_dynamic_wrecks > 1.0 (from WRECKS layer)."""
        vp = {'draft': 5.0, 'height': 20.0}
        result = weights_open_instance.calculate_dynamic_weights_gdf(
            dynamic_edges_with_tracking.copy(), vp
        )
        assert result.iloc[1]['wt_dynamic_wrecks'] > 1.0, (
            "Edge 1 has sounding risk via ft_sounding_wrecks (snd_ukc=2 within draft=5) → wrecks penalty > 1.0"
        )
        assert result.iloc[3]['wt_dynamic_wrecks'] == pytest.approx(1.0), (
            "Edge 3 (neutral) must have wrecks factor 1.0"
        )

    def test_anchorage_tracking_non_neutral(
        self, weights_open_instance, dynamic_edges_with_tracking
    ):
        """Edge with anchorage feature must have wt_dynamic_anchorage > 1.0."""
        vp = {'draft': 5.0, 'height': 20.0}
        result = weights_open_instance.calculate_dynamic_weights_gdf(
            dynamic_edges_with_tracking.copy(), vp
        )
        assert result.iloc[2]['wt_dynamic_anchorage'] > 1.0, (
            "Edge 2 has ft_anchorage=1.0 → anchorage bonus > 1.0"
        )
        assert result.iloc[3]['wt_dynamic_anchorage'] == pytest.approx(1.0), (
            "Edge 3 (neutral) must have anchorage factor 1.0"
        )


# ─── TestWeightsOpenSmoothGdf ─────────────────────────────────────────────────

class TestWeightsOpenSmoothGdf:
    """WeightsOpen + smooth_mode=True: same aggregated outputs as Weights, plus tracking cols."""

    @pytest.fixture
    def weights_open_smooth(self, weights_open_instance):
        weights_open_instance._calculator.smooth_mode = True
        return weights_open_instance

    @pytest.fixture
    def weights_smooth_ref(self, weights_instance):
        weights_instance._calculator.smooth_mode = True
        return weights_instance

    @pytest.fixture
    def edges_varied(self):
        """Same depth scenario as TestDynamicWeightsSmoothGdf for cross-class comparison."""
        lines = [LineString([(i * 0.01, 0), ((i + 1) * 0.01, 0)]) for i in range(5)]
        return gpd.GeoDataFrame({
            'geometry': lines,
            'weight': [100.0] * 5,
            'ft_depth': [3.0, 6.0, 8.0, 15.0, np.nan],
            'wt_static_bonus': [2.0, 2.0, 2.0, 1.0, 2.0],
            'wt_static_penalty': [1.0, 1.0, 3.0, 1.0, 1.0],
        }, crs="EPSG:4326")

    def test_smooth_runs_without_error(self, weights_open_smooth, edges_varied):
        vp = {'draft': 5.0, 'height': 20.0}
        result = weights_open_smooth.calculate_dynamic_weights_gdf(edges_varied.copy(), vp)
        assert isinstance(result, gpd.GeoDataFrame)
        assert len(result) == len(edges_varied)
        assert np.isfinite(result['adjusted_weight']).all()
        assert (result['adjusted_weight'] > 0).all()

    def test_smooth_tracking_columns_present(self, weights_open_smooth, edges_varied):
        """WeightsOpen-specific tracking columns must survive smooth mode."""
        vp = {'draft': 5.0, 'height': 20.0}
        result = weights_open_smooth.calculate_dynamic_weights_gdf(edges_varied.copy(), vp)
        for col in ('wt_dynamic_clearance', 'wt_dynamic_wrecks', 'wt_dynamic_obstrn',
                    'wt_dynamic_deep_water', 'wt_dynamic_anchorage'):
            assert col in result.columns, f"WeightsOpen smooth must produce {col}"

    def test_smooth_parity_with_weights(
        self, weights_smooth_ref, weights_open_smooth, edges_varied
    ):
        """Aggregated dynamic columns must match between Weights and WeightsOpen in smooth mode."""
        vp = {'draft': 5.0, 'height': 20.0}
        r_w  = weights_smooth_ref.calculate_dynamic_weights_gdf(edges_varied.copy(), vp)
        r_wo = weights_open_smooth.calculate_dynamic_weights_gdf(edges_varied.copy(), vp)
        for col in ('adjusted_weight', 'blocking_factor', 'penalty_factor', 'bonus_factor'):
            np.testing.assert_array_almost_equal(
                r_w[col].values, r_wo[col].values,
                err_msg=f"Smooth parity failed for column: {col}"
            )


# ─── TestPostgisTableManager ────────────────────────────────────────────────────
