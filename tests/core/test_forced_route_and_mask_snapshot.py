"""``Route.forced_route``, navigability-mask loading and fillet rejection branches.

Real data: Golden Gate snapshot graph and ENC snapshot (``tests/conftest.py``). The land layer for the
mask tests is written to a temp GeoPackage from the ENC snapshot ``lndare`` layer (the same source the
production grid is built from) and compared with an independent ``shapely`` computation.
"""

from unittest.mock import MagicMock

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

from nautical_graph_toolkit.core.pathfinding_lite import (
    Astar,
    AstarImproved,
    AstarMaritime,
    AstarMaritimeSmooth,
    Route,
)


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def pass2(goldengate_routes):
    return [tuple(c) for c in goldengate_routes["pass2"]["coords"]]


@pytest.fixture(scope="module")
def route(goldengate_graph):
    return Route(goldengate_graph, data_manager=MagicMock())


@pytest.fixture(scope="module")
def land(goldengate_enc_factory):
    gdf = goldengate_enc_factory.get_layer("lndare")
    return gdf, unary_union(list(gdf.geometry))


@pytest.fixture
def land_gpkg(tmp_path, land):
    gdf, _ = land
    path = tmp_path / "graph.gpkg"
    gdf[["geometry"]].to_file(path, layer="land_grid", driver="GPKG")
    return path


def _smooth(graph, **kw):
    return AstarMaritimeSmooth(graph, sp_buffer_nm=0.5, **kw)


# --------------------------------------------------------------------------- forced_route

class TestForcedRoute:
    @pytest.mark.parametrize("impl", [Astar, AstarImproved])
    def test_waypoint_is_on_route_and_segments_chain(self, route, pass2, impl):
        dep, arr, wp = pass2[0], pass2[-1], pass2[len(pass2) // 2]
        res = route.forced_route(Point(dep), Point(arr), [wp], astar_impl=impl)
        assert res is not None
        assert res["waypoint_nodes"] == [dep, wp, arr]
        coords = list(res["route_geometry"].coords)
        assert coords[0] == dep and coords[-1] == arr and wp in coords
        segs = res["segment_info"]
        assert [s["segment_index"] for s in segs] == [0, 1]
        assert segs[0]["to_node"] == wp == segs[1]["from_node"]
        # the scout path is the two segments joined without a duplicated waypoint
        assert res["scout_path"].count(wp) == 1
        assert res["num_edges"] == len(res["scout_path"]) - 1
        assert sum(s["num_edges"] for s in segs) == res["num_edges"]
        assert res["total_distance_nm"] == pytest.approx(
            sum(s["distance_nm"] for s in segs), rel=1e-3)

    def test_edge_details_follow_the_graph_edges(self, route, goldengate_graph, pass2):
        dep, arr, wp = pass2[0], pass2[-1], pass2[len(pass2) // 2]
        res = route.forced_route(Point(dep), Point(arr), [wp], astar_impl=Astar)
        details = res["edge_details"]
        assert len(details) == res["num_edges"]
        assert [d["edge_index"] for d in details] == list(range(len(details)))
        assert {d["segment_index"] for d in details} == {0, 1}
        for d in details:
            src, tgt = (d["source_lon"], d["source_lat"]), (d["target_lon"], d["target_lat"])
            assert d["adjusted_weight"] == goldengate_graph[src][tgt]["adjusted_weight"]

    def test_collect_edge_stats_false_skips_details(self, route, pass2):
        res = route.forced_route(Point(pass2[0]), Point(pass2[-1]), [pass2[50]],
                                 astar_impl=Astar, collect_edge_stats=False)
        assert res["edge_details"] == [] and res["segment_info"]

    def test_no_waypoints_single_segment(self, route, pass2):
        res = route.forced_route(Point(pass2[0]), Point(pass2[-1]), [], astar_impl=Astar)
        assert res is not None
        assert "scout_path" not in res
        assert res["waypoint_nodes"] == [pass2[0], pass2[-1]]
        # one segment: the plain A* path (the real run's pass2 is the same route)
        (seg,) = res["segment_info"]
        assert seg["from_node"] == pass2[0] and seg["to_node"] == pass2[-1]
        assert res["num_edges"] == seg["num_edges"] == len(pass2) - 1

    def test_no_waypoints_improved(self, route, pass2):
        res = route.forced_route(Point(pass2[0]), Point(pass2[-1]), [],
                                 astar_impl=AstarImproved)
        assert res is not None and res["total_distance_nm"] > 0

    def test_point_waypoint_snaps_to_nearest_node(self, route, pass2):
        wp = pass2[100]
        res = route.forced_route(Point(pass2[0]), Point(pass2[-1]),
                                 [Point(wp[0] + 1e-6, wp[1] + 1e-6)], astar_impl=Astar)
        assert res["waypoint_nodes"][1] == wp

    def test_unknown_coordinate_waypoint_returns_none(self, route, pass2):
        assert route.forced_route(Point(pass2[0]), Point(pass2[-1]),
                                  [(-122.0, 37.0)], astar_impl=Astar) is None

    def test_unknown_integer_waypoint_returns_none(self, route, pass2):
        assert route.forced_route(Point(pass2[0]), Point(pass2[-1]), [12345],
                                  astar_impl=Astar) is None

    def test_unreachable_waypoint_returns_none(self, route, goldengate_graph, pass2):
        isolated = [n for n in goldengate_graph if goldengate_graph.degree(n) == 0]
        assert isolated
        res = route.forced_route(Point(pass2[0]), Point(pass2[-1]), [isolated[0]],
                                 astar_impl=Astar)
        assert res is None

    @pytest.mark.parametrize("impl", [AstarMaritime, AstarMaritimeSmooth])
    def test_maritime_with_waypoint(self, route, pass2, impl):
        dep, arr, wp = pass2[0], pass2[-1], pass2[len(pass2) // 2]
        res = route.forced_route(Point(dep), Point(arr), [wp], astar_impl=impl)
        assert res is not None
        assert res["scout_path"][0] == dep and res["scout_path"][-1] == arr
        assert wp in res["scout_path"]
        m = res["maritime_metrics"]
        assert res["summary_stats"]["pass_used"] == m["pass_used"]
        assert res["summary_stats"]["blocking_count"] == m["blocking_count"]
        assert ("shortcut_metadata" in res) or impl is AstarMaritime
        assert res["total_distance_nm"] > 0

    def test_maritime_without_waypoint(self, route, pass2):
        res = route.forced_route(Point(pass2[0]), Point(pass2[-1]), [],
                                 astar_impl=AstarMaritime)
        assert res is not None and "scout_path" not in res
        assert res["maritime_metrics"] is not None

    def test_smoothing_replaces_geometry_and_reports_fillets(self, route, pass2):
        plain = route.forced_route(Point(pass2[0]), Point(pass2[-1]), [pass2[100]],
                                   astar_impl=Astar)
        smooth = route.forced_route(Point(pass2[0]), Point(pass2[-1]), [pass2[100]],
                                    astar_impl=Astar, apply_smoothing=True)
        assert smooth["fillet_metadata"]
        assert list(smooth["route_geometry"].coords) != list(plain["route_geometry"].coords)
        assert smooth["smoothed_segments"]
        assert {s["type"] for s in smooth["smoothed_segments"]} <= {"leg", "arc"}

    def test_debug_export_written_for_smooth_impl(self, route, pass2, tmp_path):
        out = tmp_path / "dbg.gpkg"
        res = route.forced_route(Point(pass2[0]), Point(pass2[-1]), [pass2[100]],
                                 astar_impl=AstarMaritimeSmooth, debug_export_path=out)
        assert res is not None and out.exists()


# --------------------------------------------------------------------------- _load_land_grid

class TestLoadLandGrid:
    def test_reads_land_grid_layer_and_equals_union(self, goldengate_graph, land_gpkg, land):
        geom = _smooth(goldengate_graph, graph_path=land_gpkg)._load_land_grid()
        assert geom is not None
        assert geom.symmetric_difference(land[1]).area == pytest.approx(0, abs=1e-9)

    def test_land_area_layer_wins_over_land_grid(self, goldengate_graph, land_gpkg):
        small = gpd.GeoDataFrame(geometry=[box(-122.5, 37.8, -122.49, 37.81)], crs="EPSG:4326")
        small.to_file(land_gpkg, layer="land_area", driver="GPKG")
        geom = _smooth(goldengate_graph, graph_path=land_gpkg)._load_land_grid()
        assert geom.equals(box(-122.5, 37.8, -122.49, 37.81))

    def test_empty_land_area_falls_through_to_land_grid(self, goldengate_graph, land_gpkg, land):
        gpd.GeoDataFrame(geometry=[], crs="EPSG:4326").to_file(
            land_gpkg, layer="land_area", driver="GPKG")
        geom = _smooth(goldengate_graph, graph_path=land_gpkg)._load_land_grid()
        assert geom.symmetric_difference(land[1]).area == pytest.approx(0, abs=1e-9)

    def test_gpkg_without_land_layers(self, goldengate_graph, tmp_path):
        path = tmp_path / "other.gpkg"
        gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:4326").to_file(
            path, layer="nodes", driver="GPKG")
        assert _smooth(goldengate_graph, graph_path=path)._load_land_grid() is None

    def test_missing_file(self, goldengate_graph, tmp_path):
        assert _smooth(goldengate_graph, graph_path=tmp_path / "nope.gpkg")._load_land_grid() is None

    def test_corrupt_file_is_swallowed(self, goldengate_graph, tmp_path):
        bad = tmp_path / "bad.gpkg"
        bad.write_bytes(b"not a geopackage")
        assert _smooth(goldengate_graph, graph_path=bad)._load_land_grid() is None

    def test_no_source_returns_none(self, goldengate_graph):
        assert _smooth(goldengate_graph)._load_land_grid() is None

    def test_factory_without_land_table_falls_back_to_lndare(self, goldengate_graph,
                                                             goldengate_enc_factory):
        f = _smooth(goldengate_graph, data_factory=goldengate_enc_factory, graph_name="g",
                    enc_names=["US5OAKFF"])
        geom = f._load_land_grid()
        oracle = unary_union(list(goldengate_enc_factory.get_layer(
            "lndare", filter_by_enc=["US5OAKFF"]).geometry))
        assert geom is not None and geom.equals(oracle)


# --------------------------------------------------------------------------- mask geometries / mask

class TestNavigabilityMask:
    BUF = box(-122.50, 37.80, -122.42, 37.84)

    def test_without_sources_mask_is_the_buffer(self, goldengate_graph):
        f = _smooth(goldengate_graph, include_tss=False)
        assert f._build_navigability_mask(self.BUF) is self.BUF

    def test_loading_happens_once(self, goldengate_graph, land_gpkg):
        f = _smooth(goldengate_graph, use_land_grid=True, graph_path=land_gpkg, include_tss=False)
        f._load_mask_geometries()
        first = f._land_geom
        f._graph_path = None
        f._load_mask_geometries()
        assert f._land_geom is first and f._mask_loaded

    def test_land_is_subtracted(self, goldengate_graph, land_gpkg, land):
        f = _smooth(goldengate_graph, use_land_grid=True, graph_path=land_gpkg, include_tss=False)
        mask = f._build_navigability_mask(self.BUF)
        expected = self.BUF.difference(land[1])
        assert expected.area < self.BUF.area  # the box really contains land
        assert mask.geom_type in ("Polygon", "MultiPolygon")
        assert mask.symmetric_difference(expected).area == pytest.approx(0, abs=1e-9)
        assert not mask.intersects(land[1].buffer(-1e-9))

    def test_use_land_grid_false_ignores_a_land_layer(self, goldengate_graph, land_gpkg):
        f = _smooth(goldengate_graph, use_land_grid=False, graph_path=land_gpkg,
                    include_tss=False)
        assert f._build_navigability_mask(self.BUF) is self.BUF
        assert f._land_geom is None

    def test_missing_land_grid_warns_and_continues(self, goldengate_graph, tmp_path, caplog):
        f = _smooth(goldengate_graph, use_land_grid=True, graph_path=tmp_path / "x.gpkg",
                    include_tss=False)
        with caplog.at_level("WARNING"):
            assert f._build_navigability_mask(self.BUF) is self.BUF
        assert "no land grid found" in caplog.text

    def test_channel_layers_load_from_the_enc_factory(self, goldengate_graph,
                                                      goldengate_enc_factory):
        f = _smooth(goldengate_graph, data_factory=goldengate_enc_factory,
                    channel_layers=["tsslpt", "fairwy", "nonexistent_layer"])
        f._load_mask_geometries()
        # fairwy is empty in this snapshot, the unknown layer raises: only tsslpt is kept
        assert len(f._channel_geoms) == 1
        oracle = unary_union(list(goldengate_enc_factory.get_layer("tsslpt").geometry))
        assert f._channel_geoms[0].symmetric_difference(oracle).area == pytest.approx(0, abs=1e-12)

    def test_channels_are_unioned_with_the_buffer(self, goldengate_graph, goldengate_enc_factory):
        tss = unary_union(list(goldengate_enc_factory.get_layer("tsslpt").geometry))
        b = tss.representative_point().buffer(1e-6)
        f = _smooth(goldengate_graph, data_factory=goldengate_enc_factory,
                    channel_layers=["tsslpt"])
        mask = f._build_navigability_mask(b)
        assert mask.area > 10 * b.area
        # only the channel pieces connected to the buffer survive (disconnected ones are dropped)
        merged = unary_union([b, tss])
        parts = list(getattr(merged, "geoms", [merged]))
        expected = unary_union([p for p in parts if p.intersects(b)])
        assert len(parts) > 1  # the snapshot TSS really has pieces apart from the buffer
        assert mask.symmetric_difference(expected).area == pytest.approx(0, abs=1e-12)

    def test_disconnected_channel_fragments_are_dropped(self, goldengate_graph):
        f = _smooth(goldengate_graph, include_tss=False)
        f._mask_loaded = True
        far = box(-122.0, 37.0, -121.9, 37.1)
        touching = box(-122.42, 37.80, -122.40, 37.84)
        f._channel_geoms = [unary_union([far, touching])]
        mask = f._build_navigability_mask(self.BUF)
        assert mask.intersects(touching) and not mask.intersects(far)
        assert mask.geom_type == "Polygon"

    def test_non_polygonal_artifacts_are_removed(self, goldengate_graph):
        f = _smooth(goldengate_graph, include_tss=False)
        f._mask_loaded = True
        # a line sharing only a point with the buffer yields a GeometryCollection after union
        f._channel_geoms = [LineString([(-122.42, 37.84), (-122.30, 37.90)])]
        mask = f._build_navigability_mask(self.BUF)
        assert mask.geom_type == "Polygon"
        assert mask.symmetric_difference(self.BUF).area == pytest.approx(0, abs=1e-12)

    def test_empty_geometries_are_skipped(self, goldengate_graph):
        from shapely.geometry import Polygon
        f = _smooth(goldengate_graph, include_tss=False)
        f._mask_loaded = True
        f._channel_geoms = [Polygon()]
        f._land_geom = Polygon()
        mask = f._build_navigability_mask(self.BUF)
        assert mask.symmetric_difference(self.BUF).area == 0


# --------------------------------------------------------------------------- fillet rejection branches

def _corner(x, y, d=0.03):
    """Right-angle route corner (eastbound, then northbound) at (x + d, y)."""
    return LineString([(x, y), (x + d, y), (x + d, y + d)])


class TestFilletRejections:
    """Corners placed on the real graph: (-122.52, 37.81) is open water, (-122.52, 37.82) crosses
    real blocking edges (blocking_factor 999)."""

    FREE = _corner(-122.52, 37.81)
    BLOCKED = _corner(-122.52, 37.82)

    def test_open_water_corner_gets_an_arc(self, route):
        geom, meta, segs = route.apply_fillet_smoothing(self.FREE)
        assert meta[0]["fillet_applied"] is True
        assert any(s["type"] == "arc" for s in segs)
        assert len(geom.coords) > len(self.FREE.coords)

    def test_arc_over_blocking_edges_is_rejected(self, route):
        geom, meta, segs = route.apply_fillet_smoothing(self.BLOCKED)
        assert meta[0]["fillet_applied"] is False
        assert meta[0]["reason"] == "blocking intersection"
        assert list(geom.coords) == list(self.BLOCKED.coords)
        assert all(s["type"] == "leg" for s in segs)

    def test_degenerate_geometry_keeps_the_vertex(self, route, monkeypatch):
        monkeypatch.setattr(Route, "_compute_fillet", staticmethod(lambda *a: None))
        geom, meta, segs = route.apply_fillet_smoothing(self.FREE)
        assert meta[0]["fillet_applied"] is False
        assert meta[0]["reason"] == "geometry degenerate"
        assert list(geom.coords) == list(self.FREE.coords)
        assert all(s["type"] == "leg" for s in segs)
