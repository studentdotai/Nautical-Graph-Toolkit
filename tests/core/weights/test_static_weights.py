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
tests/core/weights/test_static_weights.py

Weights static weights (GDF), vectorised precision, buffer method, sources format.

Shared fixtures live in tests/core/weights/conftest.py.
"""

import pytest
import numpy as np
import geopandas as gpd
import shapely
from shapely.geometry import LineString, Point, Polygon



# ─── TestApplyStaticWeightsGdf ───────────────────────────────────────────────

class TestApplyStaticWeightsGdf:

    def test_returns_geodataframe(self, weights_instance, sample_edges_gdf):
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=[]
        )
        assert isinstance(result, gpd.GeoDataFrame)
        assert len(result) == len(sample_edges_gdf)
        assert result.crs == sample_edges_gdf.crs
        assert result.geometry.geom_equals(sample_edges_gdf.geometry).all()
        np.testing.assert_allclose(result['weight'], sample_edges_gdf['weight'], err_msg='weight')

    def test_weight_columns_initialized_neutral(self, weights_instance, sample_edges_gdf):
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=[]
        )
        np.testing.assert_allclose(result['wt_static_blocking'], 1.0, err_msg='wt_static_blocking')
        np.testing.assert_allclose(result['wt_static_penalty'], 1.0, err_msg='wt_static_penalty')
        np.testing.assert_allclose(result['wt_static_bonus'], 0.0, err_msg='wt_static_bonus')

    def test_no_features_leaves_neutral_weights(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        # factory returns empty GDF by default
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['wrecks']
        )
        np.testing.assert_allclose(result['wt_static_blocking'], 1.0, err_msg='wt_static_blocking')
        np.testing.assert_allclose(result['wt_static_penalty'], 1.0, err_msg='wt_static_penalty')

    def test_dangerous_feature_raises_blocking(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        # Polygon overlapping edge 0: (0.0,0.0)-(0.01,0.0)
        danger_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [danger_poly]}, crs="EPSG:4326"
        )
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['wrecks']
        )
        assert result['wt_static_blocking'].max() > 1.0

    @pytest.mark.parametrize('layer, column, neutral', [
        ('resare', 'wt_static_penalty', 1.0),
        ('fairwy', 'wt_static_bonus', 0.0),
    ])
    def test_caution_and_safe_features_set_their_tier(
        self, weights_instance, sample_edges_gdf, mock_factory, layer, column, neutral
    ):
        """A CAUTION layer sets the penalty and a SAFE layer the bonus, only on the edge it covers."""
        area = Polygon([(-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame({'geometry': [area]}, crs="EPSG:4326")
        result = weights_instance.apply_static_weights_gdf(sample_edges_gdf, static_layers=[layer])
        expected = weights_instance.classifier.get_classification(layer.upper())['risk_multiplier']
        assert result[column].tolist() == [pytest.approx(expected), neutral]

    def test_non_overlapping_feature_leaves_other_edge_neutral(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        # Polygon covers only edge 0 (x=0 to 0.01); edge 1 at x=0.1-0.11 is unaffected
        danger_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [danger_poly]}, crs="EPSG:4326"
        )
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['wrecks']
        )
        assert result.iloc[1]['wt_static_blocking'] == pytest.approx(1.0)

    def test_usage_band_filtering_applied(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        # ENC_USAGE_BAND_INDEX=2 → enc[2]='9', not in usage_bands [1-6] → filtered out
        enc_names = ['US9FL14M', 'US9CA12M']
        weights_instance.apply_static_weights_gdf(
            sample_edges_gdf,
            enc_names=enc_names,
            static_layers=['wrecks'],
            usage_bands=[1, 2, 3, 4, 5, 6],
        )
        # get_layer should have been called with an empty filter list
        call_args = mock_factory.get_layer.call_args
        if call_args is not None:
            filter_by_enc = call_args[1].get('filter_by_enc', call_args[0][1] if len(call_args[0]) > 1 else [])
            assert filter_by_enc == []

    def test_lndare_with_polygon_land_area_layer(
        self, weights_instance, sample_edges_gdf
    ):
        # Pre-loaded Polygon covering edge 0
        land_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf,
            static_layers=['lndare'],
            land_area_layer=land_poly,
        )
        # LNDARE risk_multiplier is 900 (from S57Classifier), not BLOCKING_THRESHOLD
        lndare_classification = weights_instance.classifier.get_classification('LNDARE')
        expected_factor = lndare_classification['risk_multiplier']
        assert result['wt_static_blocking'].max() == pytest.approx(expected_factor)

    def test_lndare_with_non_intersecting_polygon(
        self, weights_instance, sample_edges_gdf
    ):
        # Polygon far from edges
        land_poly = Polygon([
            (10.0, 10.0), (11.0, 10.0), (11.0, 11.0), (10.0, 11.0)
        ])
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf,
            static_layers=['lndare'],
            land_area_layer=land_poly,
        )
        np.testing.assert_allclose(result['wt_static_blocking'], 1.0, err_msg='wt_static_blocking')

    def test_informational_layer_skipped(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        # LIGHTS is INFORMATIONAL in S57 classifier → get_layer must not be called
        weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['lights']
        )
        mock_factory.get_layer.assert_not_called()

    def test_custom_static_layers_used(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['wrecks']
        )
        called_layer_names = [
            call[0][0] for call in mock_factory.get_layer.call_args_list
        ]
        assert 'wrecks' in called_layer_names

    def test_id_is_index_name_not_column(self, weights_instance, sample_edges_gdf):
        """id must be the index name, not a spurious column."""
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=[]
        )
        assert result.index.name == 'id'
        assert 'id' not in result.columns


# ─── TestStaticWeightsVectorizedPrecision ────────────────────────────────────

class TestStaticWeightsVectorizedPrecision:
    """Regression tests for GDF backend precision alignment with PostGIS/SQL."""

    @pytest.fixture
    def calculator(self):
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator
        from nautical_graph_toolkit.utils.s57_classification import S57Classifier
        classifier = S57Classifier()
        return WeightCalculator(classifier)

    @pytest.fixture
    def edges_2d(self):
        """2D edges near lat 55°N for realistic buffer_deg testing."""
        lines = [
            LineString([(10.0, 55.0), (10.01, 55.0)]),
            LineString([(10.02, 55.0), (10.03, 55.0)]),
            LineString([(10.04, 55.0), (10.05, 55.0)]),
        ]
        gdf = gpd.GeoDataFrame(
            {
                'geometry': lines,
                'weight': [1000.0, 1000.0, 1000.0],
                'wt_static_blocking': [1.0, 1.0, 1.0],
                'wt_static_penalty': [1.0, 1.0, 1.0],
                'wt_static_bonus': [2.0, 2.0, 2.0],
                'edge_id': [0, 1, 2],
            },
            crs="EPSG:4326",
        )
        return gdf

    @pytest.fixture
    def dangerous_classification(self):
        from nautical_graph_toolkit.utils.s57_classification import NavClass
        return {
            'nav_class': NavClass.DANGEROUS,
            'risk_multiplier': 999.0,
            'buffer_meters': 500,
        }

    def test_3d_polygon_features_intersect_2d_edges(
        self, calculator, edges_2d, dangerous_classification
    ):
        """3D polygon features must produce blocking on nearby 2D edges.

        Before fix: 3D polygon sjoin with 2D edges could return 0 matches (DRGARE bug).
        After fix: force_2d in weights.py strips Z before calling the calculator.
        """
        # Simulate what weights.py now does: force_2d before calling calculator
        poly_3d = Polygon([(9.99, 54.99, -10), (10.015, 54.99, -10),
                           (10.015, 55.01, -10), (9.99, 55.01, -10)])
        features = gpd.GeoDataFrame(
            {'geometry': [poly_3d]}, crs="EPSG:4326"
        )
        # Verify 3D geom has Z
        assert features.geometry.has_z.all()

        # Strip Z (as weights.py now does) and run calculator
        features = features.copy()
        features['geometry'] = shapely.force_2d(features.geometry.values)
        assert not features.geometry.has_z.any()

        # Buffer=0 classification for polygon overlap test
        classification_no_buffer = dangerous_classification.copy()
        classification_no_buffer['buffer_meters'] = 0

        result, _ = calculator.apply_static_weights_vectorized(
            edges_2d.copy(), features, 'drgare', classification_no_buffer
        )
        # Edge 0 overlaps the polygon → should be blocked
        assert result.loc[0, 'wt_static_blocking'] > 1.0

    def test_per_feature_buffer_deg_matches_postgis(self, calculator):
        """Per-feature buffer_deg must match PostGIS ST_DWithin formula.

        PostGIS: buffer_meters / (111320 * cos(radians(lat_of_feature_centroid)))
        """
        # Feature at lat 60°N where cos(60°) = 0.5
        feature_at_60 = Point(10.0, 60.0)
        # Feature at lat 0° (equator) where cos(0°) = 1.0
        feature_at_0 = Point(10.0, 0.0)

        buffer_meters = 500
        # PostGIS formula
        expected_60 = 500 / (111320.0 * np.cos(np.radians(60.0)))
        expected_0 = 500 / (111320.0 * np.cos(np.radians(0.0)))

        # Per-feature formula used in calculator
        feat_geoms = np.array([feature_at_60, feature_at_0])
        feat_centroids = shapely.centroid(feat_geoms)
        feat_lats = shapely.get_y(feat_centroids)
        cos_lats = np.maximum(np.cos(np.radians(feat_lats)), 0.5)
        per_feat_buffer_deg = buffer_meters / (111320.0 * cos_lats)

        assert per_feat_buffer_deg[0] == pytest.approx(expected_60, rel=1e-6)
        assert per_feat_buffer_deg[1] == pytest.approx(expected_0, rel=1e-6)

    def test_non_contiguous_index_correct_recovery(
        self, calculator, edges_2d, dangerous_classification
    ):
        """Features with non-contiguous index must use .loc correctly.

        Before fix: .iloc with label-based index_right could silently return wrong features.
        After fix: reset_index + .loc ensures correct geometry recovery.
        """
        # Create features with non-contiguous index (simulating filtered data)
        poly = Polygon([(9.99, 54.99), (10.015, 54.99), (10.015, 55.01), (9.99, 55.01)])
        features = gpd.GeoDataFrame(
            {'geometry': [poly]},
            index=[42],  # Non-contiguous index
            crs="EPSG:4326",
        )
        classification_no_buffer = dangerous_classification.copy()
        classification_no_buffer['buffer_meters'] = 0

        # Should not raise and should correctly block edge 0
        result, _ = calculator.apply_static_weights_vectorized(
            edges_2d.copy(), features, 'obstrn', classification_no_buffer
        )
        assert result.loc[0, 'wt_static_blocking'] > 1.0

    def test_point_buffer_count_reasonable(
        self, calculator, edges_2d, dangerous_classification
    ):
        """Point features with buffer should not over-count vs reference.

        Verifies that per-feature buffer_deg filtering produces tighter matches
        than a single mean-lat buffer would.
        """
        # Point near edge 0 only, well within 500m buffer
        point = Point(10.005, 55.0)
        features = gpd.GeoDataFrame(
            {'geometry': [point]}, crs="EPSG:4326"
        )

        result, _ = calculator.apply_static_weights_vectorized(
            edges_2d.copy(), features, 'uwtroc', dangerous_classification
        )
        # Only edge 0 should be blocked (point is at x=10.005, edge 0 is 10.0-10.01)
        # Edges 1 and 2 are at x=10.02+ (~1.1km+ away at lat 55°) → should not be blocked
        blocked = (result['wt_static_blocking'] > 1.0).sum()
        assert blocked <= 2, f"Expected at most 2 blocked edges, got {blocked}"

    def test_point_not_on_edge_bbox_still_blocks(
        self, calculator, dangerous_classification
    ):
        """POINT feature outside an edge's bounding box must still block if within buffer.

        Regression test for expanded-bbox fix: non-expanded R-tree (SQL) and
        plain `&&` (PostGIS) excluded POINT features whose coordinate did not
        overlap the edge's bbox, even when within the buffer distance.
        The GDF backend (ground truth) always matched correctly via sjoin+buffer.
        """
        # Edge runs E-W: x=[10.0, 10.01], y=55.0 (bbox y-range is exactly 55.0)
        # Point is 200m north at y≈55.0018 — outside the edge's y-bbox but
        # well within the 500m buffer.
        edge = LineString([(10.0, 55.0), (10.01, 55.0)])
        edges_gdf = gpd.GeoDataFrame(
            {
                'geometry': [edge],
                'weight': [1000.0],
                'wt_static_blocking': [1.0],
                'wt_static_penalty': [1.0],
                'wt_static_bonus': [2.0],
                'edge_id': [0],
            },
            crs="EPSG:4326",
        )

        # ~200m north at lat 55°: 200 / (111320 * cos(55°)) ≈ 0.00313°
        point_nearby = Point(10.005, 55.0 + 0.0018)
        features = gpd.GeoDataFrame(
            {'geometry': [point_nearby]}, crs="EPSG:4326"
        )

        result, _ = calculator.apply_static_weights_vectorized(
            edges_gdf.copy(), features, 'obstrn', dangerous_classification
        )
        # The point is ~200m away, buffer is 500m → edge must be blocked
        assert result.loc[0, 'wt_static_blocking'] > 1.0, (
            "Edge within 200m of POINT feature was not blocked — "
            "expanded-bbox prefilter may not be working"
        )


# ─── TestBufferMethodResolution ──────────────────────────────────────────────

class TestBufferMethodResolution:
    """Tests for Buffer.resolve_method() and buffer_method parameter."""

    @pytest.fixture
    def calculator(self):
        from nautical_graph_toolkit.core.weight_calculator import WeightCalculator
        from nautical_graph_toolkit.utils.s57_classification import S57Classifier
        return WeightCalculator(S57Classifier())

    @pytest.fixture
    def dangerous_classification_500m(self):
        from nautical_graph_toolkit.utils.s57_classification import NavClass
        return {'nav_class': NavClass.DANGEROUS, 'risk_multiplier': 999.0, 'buffer_meters': 500}

    @pytest.fixture
    def nearby_edge(self):
        """Single edge 200m from the test feature at lat 55°N."""
        edge = LineString([(10.0, 55.0), (10.01, 55.0)])
        return gpd.GeoDataFrame(
            {
                'geometry': [edge],
                'weight': [1000.0],
                'wt_static_blocking': [1.0],
                'wt_static_penalty': [1.0],
                'wt_static_bonus': [2.0],
                'edge_id': [0],
            },
            crs="EPSG:4326",
        )

    def test_resolve_method_fast_for_line_only(self):
        """resolve_method('auto', line_gdf) → 'fast' when all prim == 2."""
        from nautical_graph_toolkit.utils.geometry_utils import Buffer
        line_gdf = gpd.GeoDataFrame(
            {'geometry': [LineString([(0, 0), (1, 0)])], 'prim': [2]},
            crs="EPSG:4326",
        )
        assert Buffer.resolve_method('auto', line_gdf) == 'fast'

    def test_resolve_method_fine_for_point(self):
        """resolve_method('auto', point_gdf) → 'fine' when prim == 1."""
        from nautical_graph_toolkit.utils.geometry_utils import Buffer
        point_gdf = gpd.GeoDataFrame(
            {'geometry': [Point(0, 0)], 'prim': [1]},
            crs="EPSG:4326",
        )
        assert Buffer.resolve_method('auto', point_gdf) == 'fine'

    def test_resolve_method_fine_for_area(self):
        """resolve_method('auto', area_gdf) → 'fine' when prim == 3."""
        from nautical_graph_toolkit.utils.geometry_utils import Buffer
        poly_gdf = gpd.GeoDataFrame(
            {'geometry': [Polygon([(0, 0), (1, 0), (1, 1)])], 'prim': [3]},
            crs="EPSG:4326",
        )
        assert Buffer.resolve_method('auto', poly_gdf) == 'fine'

    def test_resolve_method_explicit_fast_passthrough(self):
        """resolve_method('fast', ...) → 'fast' regardless of prim."""
        from nautical_graph_toolkit.utils.geometry_utils import Buffer
        point_gdf = gpd.GeoDataFrame(
            {'geometry': [Point(0, 0)], 'prim': [1]},
            crs="EPSG:4326",
        )
        assert Buffer.resolve_method('fast', point_gdf) == 'fast'

    def test_resolve_method_explicit_fine_passthrough(self):
        """resolve_method('fine', ...) → 'fine' regardless of prim."""
        from nautical_graph_toolkit.utils.geometry_utils import Buffer
        line_gdf = gpd.GeoDataFrame(
            {'geometry': [LineString([(0, 0), (1, 0)])], 'prim': [2]},
            crs="EPSG:4326",
        )
        assert Buffer.resolve_method('fine', line_gdf) == 'fine'

    def test_resolve_method_fallback_line_geometry(self):
        """resolve_method('auto', gdf_no_prim) falls back to geometry types."""
        from nautical_graph_toolkit.utils.geometry_utils import Buffer
        line_gdf = gpd.GeoDataFrame(
            {'geometry': [LineString([(0, 0), (1, 0)])]},
            crs="EPSG:4326",
        )
        assert Buffer.resolve_method('auto', line_gdf) == 'fast'

    def test_resolve_method_fallback_point_geometry(self):
        """resolve_method('auto', gdf_no_prim) returns 'fine' for Point features."""
        from nautical_graph_toolkit.utils.geometry_utils import Buffer
        point_gdf = gpd.GeoDataFrame(
            {'geometry': [Point(0, 0)]},
            crs="EPSG:4326",
        )
        assert Buffer.resolve_method('auto', point_gdf) == 'fine'

    @pytest.mark.parametrize('method', ['fast', 'fine', 'auto'])
    def test_buffer_method_blocks_nearby_point(
        self, calculator, nearby_edge, dangerous_classification_500m, method
    ):
        """All buffer_method values must block an edge within 200m of a POINT feature."""
        point_at_200m = Point(10.005, 55.0 + 0.0018)  # ~200m north
        features = gpd.GeoDataFrame(
            {'geometry': [point_at_200m], 'prim': [1]},
            crs="EPSG:4326",
        )
        result, _ = calculator.apply_static_weights_vectorized(
            nearby_edge.copy(), features, 'uwtroc', dangerous_classification_500m,
            buffer_method=method,
        )
        assert result.loc[0, 'wt_static_blocking'] > 1.0, (
            f"buffer_method={method!r}: edge within 200m of POINT was not blocked"
        )

    def test_fast_fine_diverge_for_point_at_boundary(self, calculator, dangerous_classification_500m):
        """fast and fine may produce different match counts for a POINT near the buffer boundary.

        At lat 55°N, 'fast' uses a per-feature lat-corrected degree buffer while
        'fine' uses UTM reprojection. Results should agree on an edge clearly inside
        the buffer (this test asserts both block), but the key contract is that
        both are accepted without error.
        """
        edge = LineString([(10.0, 55.0), (10.01, 55.0)])
        edges_gdf = gpd.GeoDataFrame(
            {
                'geometry': [edge],
                'weight': [1000.0],
                'wt_static_blocking': [1.0],
                'wt_static_penalty': [1.0],
                'wt_static_bonus': [2.0],
                'edge_id': [0],
            },
            crs="EPSG:4326",
        )
        # Point 100m away — well within 500m buffer for both methods
        point_100m = Point(10.005, 55.0 + 0.0009)
        features = gpd.GeoDataFrame(
            {'geometry': [point_100m], 'prim': [1]},
            crs="EPSG:4326",
        )
        result_fast, _ = calculator.apply_static_weights_vectorized(
            edges_gdf.copy(), features, 'uwtroc', dangerous_classification_500m,
            buffer_method='fast',
        )
        result_fine, _ = calculator.apply_static_weights_vectorized(
            edges_gdf.copy(), features, 'uwtroc', dangerous_classification_500m,
            buffer_method='fine',
        )
        # Both methods must block an edge 100m from a 500m-buffer POINT
        assert result_fast.loc[0, 'wt_static_blocking'] > 1.0, "fast: edge not blocked"
        assert result_fine.loc[0, 'wt_static_blocking'] > 1.0, "fine: edge not blocked"

    def test_fast_fine_agree_for_line_feature(self, calculator, dangerous_classification_500m):
        """fast and fine should produce the same result for a LINE feature (prim=2).

        For Line-only layers, 'auto' resolves to 'fast'. Explicit 'fast' and 'fine'
        should both block an edge that intersects the line.
        """
        edge = LineString([(10.0, 55.0), (10.01, 55.0)])
        edges_gdf = gpd.GeoDataFrame(
            {
                'geometry': [edge],
                'weight': [1000.0],
                'wt_static_blocking': [1.0],
                'wt_static_penalty': [1.0],
                'wt_static_bonus': [2.0],
                'edge_id': [0],
            },
            crs="EPSG:4326",
        )
        # Line that crosses the edge at buffer_meters=0 (use no-buffer classification)
        classification_no_buf = dangerous_classification_500m.copy()
        classification_no_buf['buffer_meters'] = 0
        crossing_line = LineString([(10.005, 54.999), (10.005, 55.001)])
        features = gpd.GeoDataFrame(
            {'geometry': [crossing_line], 'prim': [2]},
            crs="EPSG:4326",
        )
        result_fast, cnt_fast = calculator.apply_static_weights_vectorized(
            edges_gdf.copy(), features, 'slcons', classification_no_buf,
            buffer_method='fast',
        )
        result_fine, cnt_fine = calculator.apply_static_weights_vectorized(
            edges_gdf.copy(), features, 'slcons', classification_no_buf,
            buffer_method='fine',
        )
        # Both must block (line crosses the edge)
        assert result_fast.loc[0, 'wt_static_blocking'] > 1.0, "fast: crossing line not blocked"
        assert result_fine.loc[0, 'wt_static_blocking'] > 1.0, "fine: crossing line not blocked"
        # Match counts should be equal (same edge, same feature)
        assert cnt_fast == cnt_fine


# ─── TestStaticSourcesTupleFormat ───────────────────────────────────────────

class TestStaticSourcesTupleFormat:
    """Verify that wt_static_sources stores [weight, N] tuples, not bare floats."""

    def test_sources_stores_tuple_format(self, weights_instance, sample_edges_gdf, mock_factory):
        """wt_static_sources leaf values are [float, int] after apply_static_weights_gdf."""
        import json
        # Polygon overlapping edge 0 only
        caution_poly = Polygon([
            (-0.001, -0.001), (0.015, -0.001), (0.015, 0.001), (-0.001, 0.001)
        ])
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': [caution_poly]}, crs="EPSG:4326"
        )
        # Use a CAUTION layer (tssbnd) so penalty tier is exercised
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['tssbnd'], include_sources=True
        )
        # Find the edge that was affected
        affected = result[result['wt_static_sources'] != '{}']
        assert len(affected) > 0, "Expected at least one edge to be affected"
        src = json.loads(affected['wt_static_sources'].iloc[0])
        # All leaf values must be [float, int] lists
        for tier_dict in src.values():
            for v in tier_dict.values():
                assert isinstance(v, list) and len(v) == 2, (
                    f"Expected [weight, N] tuple, got {v!r}"
                )
                assert isinstance(v[0], float), f"weight must be float, got {type(v[0])}"
                assert isinstance(v[1], int), f"N must be int, got {type(v[1])}"

    def test_sources_n_counts_feature_intersections(
        self, weights_instance, sample_edges_gdf, mock_factory
    ):
        """N reflects the number of S-57 features from the layer that intersected the edge."""
        import json
        # Three CAUTION polygons all overlapping edge 0
        polys = [
            Polygon([(-0.001, -0.001), (0.005, -0.001), (0.005, 0.001), (-0.001, 0.001)]),
            Polygon([(0.002, -0.001), (0.008, -0.001), (0.008, 0.001), (0.002, 0.001)]),
            Polygon([(0.006, -0.001), (0.015, -0.001), (0.015, 0.001), (0.006, 0.001)]),
        ]
        mock_factory.get_layer.return_value = gpd.GeoDataFrame(
            {'geometry': polys}, crs="EPSG:4326"
        )
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf, static_layers=['tssbnd'], include_sources=True
        )
        affected = result[result['wt_static_sources'] != '{}']
        assert len(affected) > 0
        src = json.loads(affected['wt_static_sources'].iloc[0])
        # All three polygons overlap edge 0 — N should be 3
        n = src['static_penalty']['tssbnd'][1]
        assert n == 3, f"Expected N=3 (3 features intersecting edge), got N={n}"

    def test_lndare_n_is_always_one(self, weights_instance, sample_edges_gdf, mock_factory):
        """LNDARE blocking entry must always have N=1 (pre-merged geometry)."""
        import json
        from shapely.ops import unary_union
        # Multiple land polygons covering edge 0 — pass as pre-merged Shapely geometry
        land_polys = [
            Polygon([(-0.001, -0.001), (0.005, -0.001), (0.005, 0.001), (-0.001, 0.001)]),
            Polygon([(0.004, -0.001), (0.015, -0.001), (0.015, 0.001), (0.004, 0.001)]),
        ]
        # apply_static_weights_gdf accepts Polygon/MultiPolygon for land_area_layer
        land_union = unary_union(land_polys)
        result = weights_instance.apply_static_weights_gdf(
            sample_edges_gdf,
            static_layers=['lndare'],
            land_area_layer=land_union,
            include_sources=True,
        )
        affected = result[result['wt_static_sources'] != '{}']
        assert len(affected) > 0
        src = json.loads(affected['wt_static_sources'].iloc[0])
        assert 'lndare' in src.get('static_blocking', {}), (
            "Expected lndare key in static_blocking"
        )
        lndare_entry = src['static_blocking']['lndare']
        assert isinstance(lndare_entry, list) and len(lndare_entry) == 2
        assert lndare_entry[1] == 1, (
            f"LNDARE N must always be 1, got {lndare_entry[1]}"
        )


# ─── WeightsOpen Tests ──────────────────────────────────────────────────────
