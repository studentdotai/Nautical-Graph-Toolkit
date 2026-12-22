"""Route I/O and waypoint-resolution tests (``Route.save_route/load_route/save_route_to_file/
save_detailed_route_to_file/_resolve_waypoint``).

Real data: the detailed route is computed by ``Route.detailed_route`` on the Golden Gate snapshot
graph (``tests/core/conftest.py``), between the endpoints of the real run's ``pass2`` route.
Exported files are read back with independent readers (pandas / pyogrio / json) and compared with
the in-memory result. The data manager is a recording stub: its contract is only
``save_route(route_geom=, route_name=, overwrite=)`` and ``load_route(name)``.
"""

import json

import pandas as pd
import pyogrio
import pytest
from shapely.geometry import LineString, Point

from nautical_graph_toolkit.core.pathfinding_lite import Astar, Route


class StubManager:
    """Recording in-memory data manager."""

    def __init__(self):
        self.routes = {}
        self.calls = []

    def save_route(self, route_geom, route_name, overwrite=False):
        self.calls.append((route_name, overwrite))
        if route_name in self.routes and not overwrite:
            raise ValueError("exists")
        self.routes[route_name] = route_geom

    def load_route(self, route_name):
        if route_name not in self.routes:
            raise KeyError(route_name)
        return self.routes[route_name]


@pytest.fixture(scope="module")
def graph_od(goldengate_graph, goldengate_routes):
    coords = goldengate_routes["pass2"]["coords"]
    return goldengate_graph, Point(coords[0]), Point(coords[-1])


@pytest.fixture(scope="module")
def detailed(graph_od):
    g, a, b = graph_od
    info = Route(g, StubManager()).detailed_route(a, b, astar_impl=Astar)
    assert info and info["edge_details"]
    return info


@pytest.fixture
def mgr():
    return StubManager()


@pytest.fixture
def route(graph_od, mgr):
    return Route(graph_od[0], mgr)


LINE = LineString([(-122.5, 37.8), (-122.45, 37.82), (-122.4, 37.81)])


# --------------------------------------------------------------------------- save_route / load_route

class TestSaveLoadRoute:
    def test_roundtrip_and_arguments_forwarded(self, route, mgr):
        assert route.save_route(LINE, "r1", overwrite=True) is True
        assert mgr.calls == [("r1", True)]
        assert route.load_route("r1").equals(LINE)

    def test_overwrite_defaults_to_false(self, route, mgr):
        route.save_route(LINE, "r1")
        assert mgr.calls == [("r1", False)]

    def test_manager_failure_returns_false(self, route):
        assert route.save_route(LINE, "r1") is True
        assert route.save_route(LINE, "r1") is False  # manager refuses duplicate

    def test_load_failure_returns_none(self, route):
        assert route.load_route("missing") is None


# --------------------------------------------------------------------------- _resolve_waypoint

class TestResolveWaypoint:
    @pytest.fixture
    def helper(self, graph_od):
        return Astar(graph_od[0])

    def test_int_id_uses_node_id_map(self, graph_od, helper):
        node = next(iter(graph_od[0].nodes))
        r = Route(graph_od[0], StubManager(), node_id_map={7: node})
        assert r._resolve_waypoint(7, helper) == node

    def test_unknown_int_id_raises_keyerror(self, route, helper):
        with pytest.raises(KeyError, match="Node ID 5"):
            route._resolve_waypoint(5, helper)

    def test_point_snaps_to_nearest_graph_node(self, graph_od, route, helper):
        g = graph_od[0]
        node = next(iter(g.nodes))
        got = route._resolve_waypoint(Point(node[0] + 1e-6, node[1] + 1e-6), helper)
        assert got == node and got in g

    def test_tuple_in_graph_is_returned_as_is(self, graph_od, route, helper):
        node = next(iter(graph_od[0].nodes))
        assert route._resolve_waypoint(node, helper) == node

    def test_tuple_not_in_graph_raises(self, route, helper):
        with pytest.raises(ValueError, match="not found in graph"):
            route._resolve_waypoint((0.0, 0.0), helper)


# --------------------------------------------------------------------------- save_route_to_file

class TestSaveRouteToFile:
    def test_geojson_auto_format(self, route, mgr, tmp_path):
        mgr.routes["r"] = LINE
        out = tmp_path / "sub" / "r.geojson"  # parent dir is created
        assert route.save_route_to_file("r", out) is True
        gdf = pyogrio.read_dataframe(out)
        assert len(gdf) == 1 and gdf.crs.to_epsg() == 4326
        assert gdf.geometry.iloc[0].equals_exact(LINE, 1e-9)
        assert gdf.route_name.iloc[0] == "r"
        assert gdf.distance_nm.iloc[0] == round(Route._calculate_route_distance(LINE), 2) > 0

    def test_gpkg_layer_and_custom_properties(self, route, mgr, tmp_path):
        mgr.routes["r"] = LINE
        out = tmp_path / "r.gpkg"
        props = {"vessel": "cargo", "route_name": "ignored"}
        assert route.save_route_to_file("r", out, layer_name="lyr", route_properties=props) is True
        gdf = pyogrio.read_dataframe(out, layer="lyr")
        assert gdf.vessel.iloc[0] == "cargo"
        assert gdf.route_name.iloc[0] == "r"  # always overridden with the real name
        assert props["route_name"] == "ignored"  # caller's dict untouched

    def test_explicit_format_overrides_extension(self, route, mgr, tmp_path):
        mgr.routes["r"] = LINE
        out = tmp_path / "r.dat"
        assert route.save_route_to_file("r", out, output_format="geojson") is True
        assert json.loads(out.read_text())["type"] == "FeatureCollection"

    def test_missing_route_returns_false_and_writes_nothing(self, route, tmp_path):
        out = tmp_path / "x.geojson"
        assert route.save_route_to_file("nope", out) is False
        assert not out.exists()

    @pytest.mark.parametrize("name,fmt", [("r.txt", "auto"), ("r.geojson", "csv")])
    def test_bad_format_returns_false(self, route, mgr, tmp_path, name, fmt):
        mgr.routes["r"] = LINE
        assert route.save_route_to_file("r", tmp_path / name, output_format=fmt) is False
        assert not (tmp_path / name).exists()


# --------------------------------------------------------------------------- save_detailed_route_to_file

class TestSaveDetailedRouteToFile:
    def test_csv_matches_edge_details(self, route, detailed, tmp_path):
        out = tmp_path / "d.csv"
        assert route.save_detailed_route_to_file(detailed, out) is True
        df = pd.read_csv(out)
        assert len(df) == detailed["num_edges"] == len(detailed["edge_details"])
        assert list(df.edge_id) == [e["edge_id"] for e in detailed["edge_details"]]
        assert df.adjusted_weight.sum() == pytest.approx(sum(e["adjusted_weight"] for e in detailed["edge_details"]))

    def test_gpkg_edges_and_route_layers(self, route, detailed, tmp_path):
        out = tmp_path / "d.gpkg"
        assert route.save_detailed_route_to_file(detailed, out) is True
        layers = {name for name, _ in pyogrio.list_layers(out)}
        assert layers == {"route_edges", "route"}  # no smoothed_segments without smoothing
        edges = pyogrio.read_dataframe(out, layer="route_edges")
        assert len(edges) == detailed["num_edges"]
        # each stored edge geometry joins source -> target of its record, in route order
        for geom, rec in zip(edges.geometry, detailed["edge_details"]):
            assert tuple(geom.coords[0]) == pytest.approx((rec["source_lon"], rec["source_lat"]))
            assert tuple(geom.coords[-1]) == pytest.approx((rec["target_lon"], rec["target_lat"]))
        rt = pyogrio.read_dataframe(out, layer="route")
        assert rt.feature_type.iloc[0] == "route"
        assert rt.distance_nm.iloc[0] == pytest.approx(detailed["total_distance_nm"])
        assert rt.geometry.iloc[0].equals_exact(detailed["route_geometry"], 1e-9)

    def test_gpkg_stores_edge_geom_dict_as_json_text(self, route, detailed, tmp_path):
        """Regression: the edge attribute named 'geom' (a dict) made every GPKG export fail (returned False)."""
        out = tmp_path / "d.gpkg"
        assert route.save_detailed_route_to_file(detailed, out) is True
        edges = pyogrio.read_dataframe(out, layer="route_edges")
        stored = json.loads(edges.geom_json.iloc[0])
        assert stored == json.loads(json.dumps(detailed["edge_details"][0]["geom"]))

    def test_custom_layer_name(self, route, detailed, tmp_path):
        out = tmp_path / "d.gpkg"
        assert route.save_detailed_route_to_file(detailed, out, layer_name="edges_x") is True
        assert "edges_x" in {n for n, _ in pyogrio.list_layers(out)}

    def test_geojson_without_smoothing_is_edge_file_only(self, route, detailed, tmp_path):
        out = tmp_path / "d.geojson"
        assert route.save_detailed_route_to_file(detailed, out) is True
        assert len(pyogrio.read_dataframe(out)) == detailed["num_edges"]
        assert not (tmp_path / "d_segments.geojson").exists()

    def test_geojson_with_smoothed_segments_writes_two_files(self, route, detailed, tmp_path):
        info = dict(detailed)
        info["smoothed_segments"] = [
            {"type": "leg", "coords": [(-122.5, 37.8), (-122.45, 37.81)], "distance_nm": 2.5, "bearing_deg": 70.0},
            {"type": "arc", "coords": [(-122.45, 37.81), (-122.44, 37.812), (-122.43, 37.81)],
             "radius_nm": 0.2, "turn_angle_deg": 30.0, "direction": "port"},
        ]
        out = tmp_path / "d.geojson"
        assert route.save_detailed_route_to_file(info, out) is True
        feats = json.loads(out.read_text())["features"]  # raw JSON: pyogrio masks a 'type' property
        assert [f["properties"]["type"] for f in feats] == ["leg", "arc"]
        assert [f["properties"]["seg_index"] for f in feats] == [0, 1]
        assert feats[0]["properties"]["bearing_deg"] == 70.0 and feats[1]["properties"]["direction"] == "port"
        edges = pyogrio.read_dataframe(tmp_path / "d_segments.geojson")
        assert len(edges) == detailed["num_edges"]

    def test_gpkg_with_smoothed_segments_adds_layer(self, route, detailed, tmp_path):
        info = dict(detailed)
        info["smoothed_segments"] = [
            {"type": "leg", "coords": [(-122.5, 37.8), (-122.45, 37.81)], "distance_nm": 2.5, "bearing_deg": 70.0}]
        out = tmp_path / "d.gpkg"
        assert route.save_detailed_route_to_file(info, out) is True
        assert "smoothed_segments" in {n for n, _ in pyogrio.list_layers(out)}

    def test_maritime_pass_used_is_recorded(self, route, detailed, tmp_path):
        info = dict(detailed, maritime_metrics={"pass_used": "pass2"})
        out = tmp_path / "d.gpkg"
        assert route.save_detailed_route_to_file(info, out) is True
        assert pyogrio.read_dataframe(out, layer="route").pass_used.iloc[0] == "pass2"

    @pytest.mark.parametrize("info", [None, {}, {"edge_details": []}])
    def test_no_edge_details_returns_false(self, route, tmp_path, info):
        out = tmp_path / "d.csv"
        assert route.save_detailed_route_to_file(info, out) is False
        assert not out.exists()

    def test_unknown_extension_returns_false(self, route, detailed, tmp_path):
        assert route.save_detailed_route_to_file(detailed, tmp_path / "d.xyz") is False

    def test_unsupported_explicit_format_returns_false(self, route, detailed, tmp_path):
        """Regression: only 'auto' was validated, so e.g. 'parquet' wrote nothing yet returned True."""
        out = tmp_path / "d.bin"
        assert route.save_detailed_route_to_file(detailed, out, output_format="parquet") is False
        assert not out.exists()
