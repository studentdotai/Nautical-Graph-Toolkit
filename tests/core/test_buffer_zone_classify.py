"""Unit tests for build_buffer_zones_gdf edge classifier."""
import geopandas as gpd
import pytest
from shapely.geometry import LineString, box

from nautical_graph_toolkit.core.weights import BaseWeights


@pytest.fixture
def land_square():
    """Simple 0.1° × 0.1° land square near equator."""
    return box(10.0, 1.0, 10.1, 1.1)


@pytest.fixture
def edges_gdf(land_square):
    """Synthetic edges at known distances from land_square.

    Land is at (10.0–10.1, 1.0–1.1).
    - Edge A: on land (blocked by LNDARE → 0.0)
    - Edge B: ~1 NM from land (within 3 NM → 3.0)
    - Edge C: ~3.5 NM from land (within 4 NM → 4.0)
    - Edge D: ~8 NM from land (within 12 NM → 12.0)
    - Edge E: ~20 NM from land (open water → 0.0)

    1 NM ≈ 1/60° at equator.
    """
    lines = {
        "on_land": LineString([(10.02, 1.02), (10.08, 1.08)]),
        "1nm_away": LineString([(10.05, 1.1 + 1 / 60), (10.05, 1.1 + 1.5 / 60)]),
        "3_5nm_away": LineString([(10.05, 1.1 + 3.5 / 60), (10.05, 1.1 + 3.8 / 60)]),
        "8nm_away": LineString([(10.05, 1.1 + 8 / 60), (10.05, 1.1 + 8.3 / 60)]),
        "20nm_away": LineString([(10.05, 1.1 + 20 / 60), (10.05, 1.1 + 20.3 / 60)]),
    }
    return gpd.GeoDataFrame(
        {"name": list(lines.keys())},
        geometry=list(lines.values()),
        crs="EPSG:4326",
    )


@pytest.fixture
def weights_stub(mocker):
    """``BaseWeights`` spec'd mock carrying only the buffer-zone attributes the classifier reads."""
    w = mocker.MagicMock(spec=BaseWeights)
    w._buffer_zone_distances = [3.0, 4.0, 12.0]
    w._buffer_zone_mode = "fast"
    w._last_land_geom = None
    return w


def _zones(result):
    return result.set_index("name")["ft_buffer_zone_dist"]


class TestBuildBufferZonesGdf:
    """Tests for BaseWeights.build_buffer_zones_gdf."""

    @pytest.mark.parametrize(
        "edge, expected_zone_nm",
        [
            pytest.param("on_land", 0.0, id="on-land-already-blocked-by-LNDARE"),
            pytest.param("1nm_away", 3.0, id="1nm-in-3nm-zone"),
            pytest.param("3_5nm_away", 4.0, id="3.5nm-in-4nm-zone"),
            pytest.param("8nm_away", 12.0, id="8nm-in-12nm-zone"),
            pytest.param("20nm_away", 0.0, id="20nm-open-water"),
        ],
    )
    def test_zone_assignment(self, weights_stub, land_square, edges_gdf, edge, expected_zone_nm):
        """Each edge lands in the innermost zone containing it (0.0 = no zone)."""
        weights_stub._last_land_geom = land_square

        result = BaseWeights.build_buffer_zones_gdf(weights_stub, edges_gdf, land_square)

        assert len(result) == len(edges_gdf)
        assert _zones(result)[edge] == pytest.approx(expected_zone_nm, abs=1e-9)

    def test_fallback_to_last_land_geom(self, weights_stub, land_square, edges_gdf):
        """land_geometry=None falls back to _last_land_geom and gives the same zones."""
        weights_stub._last_land_geom = land_square

        fallback = BaseWeights.build_buffer_zones_gdf(weights_stub, edges_gdf, land_geometry=None)
        explicit = BaseWeights.build_buffer_zones_gdf(weights_stub, edges_gdf, land_square)

        assert _zones(fallback).to_dict() == _zones(explicit).to_dict()
        assert _zones(fallback)["1nm_away"] == pytest.approx(3.0)

    def test_no_land_geometry_raises(self, weights_stub, edges_gdf):
        """Should raise ValueError when no land geometry is available."""
        with pytest.raises(ValueError, match="No land geometry"):
            BaseWeights.build_buffer_zones_gdf(weights_stub, edges_gdf, land_geometry=None)

    def test_custom_distances(self, weights_stub, land_square, edges_gdf):
        """Custom zone distances override config: 1 NM and 3.5 NM → 5 NM zone, 8 NM → 15 NM zone."""
        result = BaseWeights.build_buffer_zones_gdf(
            weights_stub, edges_gdf, land_square, zone_distances_nm=[5.0, 15.0]
        )

        zones = _zones(result)
        assert set(zones.unique()) <= {0.0, 5.0, 15.0}
        assert zones["1nm_away"] == pytest.approx(5.0)
        assert zones["3_5nm_away"] == pytest.approx(5.0)
        assert zones["8nm_away"] == pytest.approx(15.0)
        assert zones["20nm_away"] == pytest.approx(0.0)

    def test_all_open_water(self, weights_stub):
        """All edges far from land should get 0.0."""
        weights_stub._buffer_zone_distances = [3.0]

        land = box(0.0, 0.0, 0.1, 0.1)
        edges = gpd.GeoDataFrame(
            geometry=[LineString([(50.0, 50.0), (50.1, 50.1)])],
            crs="EPSG:4326",
        )
        result = BaseWeights.build_buffer_zones_gdf(weights_stub, edges, land)
        assert result["ft_buffer_zone_dist"].iloc[0] == pytest.approx(0.0)

    def test_simplify_tolerance_passthrough(self, weights_stub, land_square, edges_gdf):
        """simplify_tolerance=0.0 (no simplification) still classifies every edge correctly."""
        result = BaseWeights.build_buffer_zones_gdf(
            weights_stub, edges_gdf, land_square, simplify_tolerance=0.0
        )
        assert _zones(result).to_dict() == pytest.approx(
            {"on_land": 0.0, "1nm_away": 3.0, "3_5nm_away": 4.0, "8nm_away": 12.0, "20nm_away": 0.0}
        )
