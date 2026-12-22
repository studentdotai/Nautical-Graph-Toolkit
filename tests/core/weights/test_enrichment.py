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
tests/core/weights/test_enrichment.py

Feature enrichment (GDF) and INFORMATIONAL-layer pre-load skip.

Shared fixtures live in tests/core/weights/conftest.py.
"""

import pytest
import numpy as np
import geopandas as gpd
from shapely.geometry import LineString, Point, Polygon



# ─── TestEnrichEdgesWithFeaturesGdf ──────────────────────────────────────────

class TestEnrichEdgesWithFeaturesGdf:

    def test_raises_if_both_modes(self, weights_instance, sample_edges_gdf):
        with pytest.raises(ValueError, match="not both"):
            weights_instance.enrich_edges_with_features_gdf(
                edges_gdf=sample_edges_gdf,
                source_path='/some/path.gpkg',
            )

    def test_raises_if_neither_mode(self, weights_instance):
        with pytest.raises(ValueError, match="Provide edges_gdf"):
            weights_instance.enrich_edges_with_features_gdf()

    def test_raises_path_mode_missing_enc_data_path(self, weights_instance):
        with pytest.raises(ValueError, match="enc_data_path is required"):
            weights_instance.enrich_edges_with_features_gdf(
                source_path='/some/path.gpkg'
            )

    def test_gdf_mode_returns_geodataframe(self, weights_instance, sample_edges_gdf):
        result = weights_instance.enrich_edges_with_features_gdf(
            edges_gdf=sample_edges_gdf, feature_layers=[]
        )
        assert isinstance(result, gpd.GeoDataFrame)
        assert len(result) == len(sample_edges_gdf)
        assert result.crs == sample_edges_gdf.crs
        assert result.geometry.geom_equals(sample_edges_gdf.geometry).all()

    def test_gdf_mode_initializes_weight_columns(
        self, weights_instance, sample_edges_gdf
    ):
        result = weights_instance.enrich_edges_with_features_gdf(
            edges_gdf=sample_edges_gdf, feature_layers=[]
        )
        for col in ('base_weight', 'adjusted_weight', 'blocking_factor',
                    'penalty_factor', 'bonus_factor'):
            assert col in result.columns, f"Missing column: {col}"

    def test_gdf_mode_no_id_column(self, weights_instance, sample_edges_gdf):
        """id must not appear as a spurious column in GDF output (it is the index)."""
        result = weights_instance.enrich_edges_with_features_gdf(
            edges_gdf=sample_edges_gdf, feature_layers=[]
        )
        assert 'id' not in result.columns

    def test_empty_factory_leaves_ft_columns_absent(
        self, weights_instance, sample_edges_gdf
    ):
        # factory returns empty GDF for every layer → no ft_* columns populated
        result = weights_instance.enrich_edges_with_features_gdf(
            edges_gdf=sample_edges_gdf
        )
        ft_cols_with_data = [
            col for col in result.columns
            if col.startswith('ft_') and result[col].notna().any()
        ]
        assert len(ft_cols_with_data) == 0

    def test_factory_get_layer_called_for_feature_layers(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        weights_instance.enrich_edges_with_features_gdf(
            edges_gdf=sample_edges_gdf,
            feature_layers=['depare'],
        )
        called_layers = [call[0][0] for call in mock_factory.get_layer.call_args_list]
        assert 'depare' in called_layers

    def test_with_depth_data_populates_ft_depth(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        # Polygon covering edge 0, carrying depth attribute drval1=15.0
        depth_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        depth_gdf = gpd.GeoDataFrame(
            {'geometry': [depth_poly], 'drval1': [15.0]},
            crs="EPSG:4326",
        )
        mock_factory.get_layer.return_value = depth_gdf

        result = weights_instance.enrich_edges_with_features_gdf(
            edges_gdf=sample_edges_gdf,
            feature_layers=['depare'],
        )
        # depth polygon covers edge 0 only
        assert result['ft_depth'].iloc[0] == pytest.approx(15.0)
        assert np.isnan(result['ft_depth'].iloc[1])

    def test_include_sources_adds_ft_depth_sources(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        """include_sources=True must produce a ft_depth_sources JSON column."""
        import json
        depth_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        depth_gdf = gpd.GeoDataFrame(
            {
                'geometry': [depth_poly],
                'drval1': [15.0],
                'dsid_dsnm': ['US5OH14M'],
            },
            crs="EPSG:4326",
        )
        mock_factory.get_layer.return_value = depth_gdf

        result = weights_instance.enrich_edges_with_features_gdf(
            edges_gdf=sample_edges_gdf,
            feature_layers=['depare'],
            include_sources=True,
        )
        assert 'ft_depth_sources' in result.columns
        # The enriched edge should have a non-null JSON sources entry
        enriched = result['ft_depth_sources'].dropna()
        assert len(enriched) == 1, "only edge 0 intersects the depth polygon"
        parsed = json.loads(enriched.iloc[0])
        assert parsed == {"US5OH14M_depare": {"value": pytest.approx(15.0), "usage_band": 5}}

    def test_ft_orient_column_has_float_dtype(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        """ft_orient must be float64 so fiona writes REAL, not TEXT, to GeoPackage."""
        # Polygon covering edge 0, carrying orient=180.0
        orient_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        orient_gdf = gpd.GeoDataFrame(
            {'geometry': [orient_poly], 'orient': [180.0]},
            crs="EPSG:4326",
        )

        def _feature_loader(layer_name):
            if layer_name == 'fairwy':
                return orient_gdf
            return gpd.GeoDataFrame({'geometry': []}, crs="EPSG:4326")

        feature_layers_config = {
            'fairwy_orient': {
                'column': 'ft_orient',
                'attributes': ['orient'],
                'aggregation': 'first',
                'source_layer': 'fairwy',
                'dtype': float,
            }
        }
        edges = sample_edges_gdf.copy()
        edges['id'] = [0, 1]
        edges = edges.set_index('id')
        result_gdf, _ = weights_instance._enrich_edges_core_gdf(
            edges_gdf=edges,
            feature_layers_config=feature_layers_config,
            route_buffer=sample_edges_gdf.union_all().convex_hull.buffer(1.0),
            enc_names=None,
            soundg_buffer_meters=0,
            feature_loader=_feature_loader,
            include_sources=False,
        )
        assert 'ft_orient' in result_gdf.columns
        assert result_gdf['ft_orient'].dtype == np.float64

    def test_ft_orient_float_dtype_when_empty(
        self, weights_instance, sample_edges_gdf
    ):
        """ft_orient must be float64 even when no directional features match any edge."""
        feature_layers_config = {
            'fairwy_orient': {
                'column': 'ft_orient',
                'attributes': ['orient'],
                'aggregation': 'first',
                'source_layer': 'fairwy',
                'dtype': float,
            }
        }
        edges = sample_edges_gdf.copy()
        edges['id'] = [0, 1]
        edges = edges.set_index('id')
        # feature_loader returns empty GDF — no features match any edge
        result_gdf, _ = weights_instance._enrich_edges_core_gdf(
            edges_gdf=edges,
            feature_layers_config=feature_layers_config,
            route_buffer=sample_edges_gdf.union_all().convex_hull.buffer(1.0),
            enc_names=None,
            soundg_buffer_meters=0,
            feature_loader=lambda _: gpd.GeoDataFrame({'geometry': []}, crs="EPSG:4326"),
            include_sources=False,
        )
        assert 'ft_orient' in result_gdf.columns
        assert result_gdf['ft_orient'].dtype == np.float64


# ─── TestInformationalSkipPreLoad ─────────────────────────────────────────────

class TestInformationalSkipPreLoad:
    """INFORMATIONAL layers must be skipped before feature I/O in GDF backend."""

    @pytest.fixture
    def sample_edges(self):
        return gpd.GeoDataFrame(
            {
                'geometry': [LineString([(0, 0), (0.01, 0)])],
                'weight': [1000.0],
            },
            crs="EPSG:4326",
        )

    @pytest.mark.parametrize('layer', ['lights', 'airare', 'buisgl'])
    def test_informational_layer_not_loaded(self, weights_instance, sample_edges, mock_factory, layer):
        """INFORMATIONAL layers must not trigger get_layer — no I/O overhead."""
        weights_instance.apply_static_weights_gdf(
            sample_edges, static_layers=[layer]
        )
        mock_factory.get_layer.assert_not_called()

    def test_non_informational_layer_is_loaded(self, weights_instance, sample_edges, mock_factory):
        """DANGEROUS layers must trigger get_layer."""
        weights_instance.apply_static_weights_gdf(
            sample_edges, static_layers=['wrecks']
        )
        called_layers = [call[0][0] for call in mock_factory.get_layer.call_args_list]
        assert 'wrecks' in called_layers

    @pytest.mark.parametrize('method', ['fast', 'fine', 'auto'])
    def test_buffer_method_is_forwarded_to_calculator(
        self, weights_instance, sample_edges, mock_factory, mocker, method
    ):
        """buffer_method reaches the calculator unchanged (non-empty features, so the path is reached)."""
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [Point(0.005, 0.0)]}, crs="EPSG:4326"
        )
        spy = mocker.spy(weights_instance._calculator, 'apply_static_weights_vectorized')

        weights_instance.apply_static_weights_gdf(
            sample_edges, static_layers=['wrecks'], buffer_method=method
        )

        spy.assert_called_once()
        assert spy.call_args.kwargs['buffer_method'] == method
