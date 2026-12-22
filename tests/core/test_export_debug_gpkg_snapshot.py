"""``AstarMaritimeSmooth.export_debug_gpkg`` on the Golden Gate snapshot graph.

The 3-pass route is computed once between the endpoints of the real run's ``pass2`` route; the
debug GeoPackage is exported into a throw-away folder under ``<repo>/test_output`` (git-ignored,
removed at module teardown), read back with pyogrio and checked against the in-memory results and
against independent recomputations from the graph (shapely geometry tests, plain loops).
"""

import shutil
import tempfile
from pathlib import Path

import geopandas as gpd
import pyogrio
import pytest
from shapely.geometry import LineString, Point, shape

from nautical_graph_toolkit.core.pathfinding_lite import AstarMaritimeSmooth, Route

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_LAYERS = {
    "pass1_scout_path", "pass2_dijkstra_path", "pass3_smoothed_path", "corridor_polygon",
    "corridor_edges", "corridor_nodes", "tss_nodes", "obstacle_edges", "obstacle_nodes",
    "smoothing_buffer", "navigability_mask", "shortcut_segments", "metrics",
}


@pytest.fixture(scope="module")
def out_dir():
    base = REPO_ROOT / "test_output"
    base.mkdir(exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="export_debug_gpkg_", dir=base))
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="module")
def routed(goldengate_graph, goldengate_routes):
    c = goldengate_routes["pass2"]["coords"]
    finder = AstarMaritimeSmooth(goldengate_graph)
    route = finder.compute_route_maritime_smooth(Point(c[0]), Point(c[-1]))
    assert route is not None
    return finder, route


@pytest.fixture(scope="module")
def exported(routed, out_dir):
    path = out_dir / "nested" / "debug.gpkg"  # parent folder must be created
    assert routed[0].export_debug_gpkg(path) is True
    return path


def layer(path, name) -> gpd.GeoDataFrame:
    return pyogrio.read_dataframe(path, layer=name)


# --------------------------------------------------------------------------- layer set

def test_layer_set(exported):
    assert {n for n, _ in pyogrio.list_layers(exported)} == ALL_LAYERS


def test_without_tss_no_tss_layer(goldengate_graph, goldengate_routes, out_dir):
    c = goldengate_routes["pass2"]["coords"]
    f = AstarMaritimeSmooth(goldengate_graph, include_tss=False)
    assert f.compute_route_maritime_smooth(Point(c[0]), Point(c[-1])) is not None
    path = out_dir / "no_tss.gpkg"
    assert f.export_debug_gpkg(path) is True
    layers = {n for n, _ in pyogrio.list_layers(path)}
    assert "tss_nodes" not in layers and layers < ALL_LAYERS


# --------------------------------------------------------------------------- paths

class TestPathLayers:
    def test_pass2_equals_real_run_route(self, exported, goldengate_routes):
        geom = layer(exported, "pass2_dijkstra_path").geometry.iloc[0]
        real = goldengate_routes["pass2"]["coords"]
        assert [tuple(c) for c in geom.coords][1:-1] == pytest.approx([tuple(c) for c in real][1:-1])

    def test_pass3_equals_returned_route(self, routed, exported):
        # the returned route carries the caller's start/end points around the graph nodes
        nodes = [tuple(c) for c in list(routed[1].coords)[1:-1]]
        stored = [tuple(c) for c in layer(exported, "pass3_smoothed_path").geometry.iloc[0].coords]
        assert stored == pytest.approx(nodes)

    @pytest.mark.parametrize("name,num", [("pass1_scout_path", 1), ("pass2_dijkstra_path", 2),
                                          ("pass3_smoothed_path", 3)])
    def test_attributes_match_own_geometry(self, exported, name, num):
        row = layer(exported, name).iloc[0]
        assert row["pass"] == num
        assert row["node_count"] == len(row.geometry.coords)
        assert row["distance_nm"] == pytest.approx(Route._calculate_route_distance(row.geometry), abs=1e-4)

    def test_smoothing_never_lengthens_the_route(self, exported):
        d2 = layer(exported, "pass2_dijkstra_path").distance_nm.iloc[0]
        d3 = layer(exported, "pass3_smoothed_path").distance_nm.iloc[0]
        assert d3 <= d2 + 1e-6


# --------------------------------------------------------------------------- corridor / nodes

class TestCorridor:
    def test_polygon_and_buffer_attributes(self, routed, exported):
        finder = routed[0]
        poly = layer(exported, "corridor_polygon").iloc[0]
        assert poly.buffer_nm == finder.corridor_buffer_nm
        assert poly.area_sq_deg == pytest.approx(poly.geometry.area, abs=1e-8)
        buf = layer(exported, "smoothing_buffer").iloc[0]
        assert buf.buffer_nm == finder.sp_buffer_nm

    def test_corridor_edges_inside_polygon_and_complete(self, exported, goldengate_graph):
        poly = layer(exported, "corridor_polygon").geometry.iloc[0]
        edges = layer(exported, "corridor_edges")
        assert len(edges) > 0 and all(poly.intersects(g) for g in edges.geometry)
        stored = {((r.u_lon, r.u_lat), (r.v_lon, r.v_lat)) for r in edges.itertuples()}
        for u, v in stored:  # every exported edge exists, with its weight, in the graph
            assert goldengate_graph.has_edge(u, v)
        row = edges.iloc[0]
        assert row.adjusted_weight == pytest.approx(
            goldengate_graph[(row.u_lon, row.u_lat)][(row.v_lon, row.v_lat)]["adjusted_weight"])

    def test_corridor_nodes_are_graph_nodes_inside_polygon(self, exported, goldengate_graph):
        poly = layer(exported, "corridor_polygon").geometry.iloc[0]
        nodes = layer(exported, "corridor_nodes")
        assert len(nodes) > 0
        for r in nodes.itertuples():
            assert (r.lon, r.lat) in goldengate_graph
            assert poly.buffer(1e-9).contains(Point(r.lon, r.lat))

    def test_tss_nodes_flagged_and_in_graph(self, exported, goldengate_graph):
        tss = layer(exported, "tss_nodes")
        assert len(tss) > 0 and tss.is_tss.all()
        assert all((r.lon, r.lat) in goldengate_graph for r in tss.itertuples())


# --------------------------------------------------------------------------- obstacles

class TestObstacles:
    @pytest.fixture(scope="class")
    def expected(self, exported, goldengate_graph):
        """Independent oracle: edges intersecting the exported smoothing buffer with blocking_factor > 1."""
        buf = layer(exported, "smoothing_buffer").geometry.iloc[0]
        out = set()
        for u, v, d in goldengate_graph.edges(data=True):
            if d.get("blocking_factor", 0) <= 1:
                continue
            g = shape(d["geom"]) if d.get("geom") is not None else LineString([u, v])
            if buf.intersects(g):
                out.add((u, v))
        return out

    def test_obstacle_edges_match_oracle(self, exported, expected):
        got = layer(exported, "obstacle_edges")
        assert {((r.u_lon, r.u_lat), (r.v_lon, r.v_lat)) for r in got.itertuples()} == expected
        assert len(got) == len(expected) > 0

    def test_obstacle_rule_includes_partial_blocking(self, exported):
        """Rule is blocking_factor > 1 (not only hard blocks): real data holds 200 / 300 / 900 / 999."""
        vals = set(layer(exported, "obstacle_edges").blocking_factor.round(3))
        assert vals and min(vals) > 1.0
        assert vals <= {200.0, 300.0, 900.0, 999.0}
        assert vals & {200.0, 300.0}  # partial blockers are obstacles too

    def test_obstacle_edge_geometry_is_the_graph_edge_geom(self, exported, goldengate_graph):
        row = layer(exported, "obstacle_edges").iloc[0]
        d = goldengate_graph[(row.u_lon, row.u_lat)][(row.v_lon, row.v_lat)]
        assert row.geometry.equals_exact(shape(d["geom"]), 1e-9)

    def test_obstacle_nodes_are_endpoints_of_obstacle_edges(self, exported):
        edges = layer(exported, "obstacle_edges")
        ends = {(r.u_lon, r.u_lat) for r in edges.itertuples()} | {(r.v_lon, r.v_lat) for r in edges.itertuples()}
        nodes = layer(exported, "obstacle_nodes")
        assert {(r.lon, r.lat) for r in nodes.itertuples()} == ends


# --------------------------------------------------------------------------- shortcuts, mask, metrics

def test_shortcut_segments_match_metadata(routed, exported):
    meta = routed[0].get_shortcut_metadata()
    seg = layer(exported, "shortcut_segments")
    assert len(seg) == len(meta) > 0
    assert list(seg.is_shortcut) == [m["is_shortcut"] for m in meta]
    for g, m in zip(seg.geometry, meta):
        assert tuple(g.coords[0]) == pytest.approx(tuple(m["start"]))
        assert tuple(g.coords[-1]) == pytest.approx(tuple(m["end"]))


def test_navigability_mask_without_land_subtraction(exported):
    row = layer(exported, "navigability_mask").iloc[0]
    assert not row.has_land_subtraction  # no data factory / land grid in this run
    assert row.area_sq_deg == pytest.approx(row.geometry.area, abs=1e-8)


def test_metrics_row_is_flattened_metrics(routed, exported):
    mm = routed[0].get_maritime_metrics()
    row = layer(exported, "metrics").iloc[0]
    assert row.total_distance_nm == pytest.approx(mm["total_distance_nm"])
    assert row.pass_used == mm["pass_used"]
    for k, v in mm["corridor_stats"].items():
        assert row[f"corridor_{k}"] == pytest.approx(v)


# --------------------------------------------------------------------------- guard rails

def test_not_routed_returns_false_and_writes_nothing(goldengate_graph, out_dir):
    path = out_dir / "never.gpkg"
    assert AstarMaritimeSmooth(goldengate_graph).export_debug_gpkg(path) is False
    assert not path.exists()


def test_existing_file_is_overwritten(routed, out_dir):
    path = out_dir / "old.gpkg"
    gpd.GeoDataFrame([{"x": 1}], geometry=[Point(0, 0)], crs="EPSG:4326").to_file(
        path, layer="stale_layer", driver="GPKG")
    assert routed[0].export_debug_gpkg(path) is True
    layers = {n for n, _ in pyogrio.list_layers(path)}
    assert "stale_layer" not in layers and "metrics" in layers


def test_failed_layer_does_not_stop_the_others(routed, out_dir, monkeypatch):
    real = gpd.GeoDataFrame.to_file

    def flaky(self, filename, *a, **kw):
        if kw.get("layer") == "corridor_nodes":
            raise OSError("boom")
        return real(self, filename, *a, **kw)

    monkeypatch.setattr(gpd.GeoDataFrame, "to_file", flaky)
    path = out_dir / "partial.gpkg"
    assert routed[0].export_debug_gpkg(path) is True
    layers = {n for n, _ in pyogrio.list_layers(path)}
    assert layers == ALL_LAYERS - {"corridor_nodes"}


def test_edge_geom_falls_back_to_straight_line_for_invalid_geom(goldengate_graph, goldengate_routes, out_dir):
    """Obstacle edges with a missing or invalid 'geom' are drawn as LineString([u, v])."""
    c = goldengate_routes["pass2"]["coords"]
    g = goldengate_graph.copy()
    for u, v, d in g.edges(data=True):
        if d.get("blocking_factor", 0) > 1:
            d["geom"] = {"type": "Nonsense"}  # shape() raises
    f = AstarMaritimeSmooth(g)
    assert f.compute_route_maritime_smooth(Point(c[0]), Point(c[-1])) is not None
    path = out_dir / "fallback.gpkg"
    assert f.export_debug_gpkg(path) is True
    edges = layer(path, "obstacle_edges")
    assert len(edges) > 0
    for r in edges.itertuples():
        assert r.geometry.equals_exact(LineString([(r.u_lon, r.u_lat), (r.v_lon, r.v_lat)]), 1e-9)
