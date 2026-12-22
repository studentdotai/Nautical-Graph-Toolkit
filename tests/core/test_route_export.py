"""Route export behaviour that the two ported test files do not check.

Covers every edge attribute of a real detailed route, the error for unsupported formats, and what a
repeated debug export does to other files and to the calculated route. Exported files are read back
with ``pyogrio``.
"""

import copy
import json
from pathlib import Path

import networkx as nx
import pyogrio
import pytest
from shapely.geometry import LineString, Point

from nautical_graph_toolkit.core.pathfinding_lite import AstarMaritimeSmooth, Route

LOGGER = "nautical_graph_toolkit.core.pathfinding_lite"


class NoManager:
    """Data manager stand-in: these tests never store a route."""

    save_route = load_route = None


@pytest.fixture(scope="module")
def ends(goldengate_routes):
    coords = goldengate_routes["pass2"]["coords"]
    return Point(coords[0]), Point(coords[-1])


@pytest.fixture(scope="module")
def smoothed(goldengate_graph, ends):
    """Detailed, smoothed route on the Golden Gate graph."""
    info = Route(goldengate_graph, NoManager()).detailed_route(
        *ends, astar_impl=AstarMaritimeSmooth, apply_smoothing=True)
    assert info and info["edge_details"] and info["smoothed_segments"]
    return info


@pytest.fixture
def small_route():
    """Route object and a made-up detailed route of one edge."""
    start, end = (-122.5, 37.8), (-122.4, 37.9)
    edge = {"source_lon": start[0], "source_lat": start[1], "target_lon": end[0], "target_lat": end[1], "edge_id": 1}
    info = {"edge_details": [edge], "route_geometry": LineString([start, end]), "total_distance_nm": 7.7, "num_edges": 1}
    return Route(nx.Graph([(start, end)]), NoManager()), info


def layer_names(path):
    return {name for name, _ in pyogrio.list_layers(path)}


# --------------------------------------------------------------------------- edge attributes

def test_every_attribute_of_a_real_route_is_exported(goldengate_graph, smoothed, tmp_path):
    before = copy.deepcopy(smoothed["edge_details"])
    out = tmp_path / "route.gpkg"
    assert Route(goldengate_graph, NoManager()).save_detailed_route_to_file(smoothed, out) is True

    assert layer_names(out) == {"route_edges", "route", "smoothed_segments"}
    edges = pyogrio.read_dataframe(out, layer="route_edges")
    attributes = set().union(*before)
    assert "geom" in attributes
    assert set(edges.columns) - {"geometry"} == attributes - {"geom"} | {"geom_json"}
    for name in ("adjusted_weight", "edge_id", "wt_static_sources"):
        assert list(edges[name]) == [edge[name] for edge in before]
    assert smoothed["edge_details"] == before  # the caller's data is not changed


def test_lists_and_dictionaries_are_stored_as_json(small_route, tmp_path):
    route, info = small_route
    values = {"sources": ["DEPARE", "it's"], "limits": {"min": 1.5, "tags": [1, None]}, "pair": (1, 2)}
    info["edge_details"][0].update(values)
    # The second edge lacks these attributes, as real edges often do.
    info["edge_details"].append({k: v for k, v in info["edge_details"][0].items() if k not in values})
    out = tmp_path / "route.gpkg"
    assert route.save_detailed_route_to_file(info, out) is True

    edges = pyogrio.read_dataframe(out, layer="route_edges")
    assert json.loads(edges.sources[0]) == values["sources"]
    assert json.loads(edges.limits[0]) == values["limits"]
    assert json.loads(edges.pair[0]) == [1, 2]
    assert edges[list(values)].iloc[1].isna().all()


# --------------------------------------------------------------------------- unsupported formats

@pytest.mark.parametrize("name,fmt", [("r.bin", "parquet"), ("r.gpkg", "GPKG"), ("r.xyz", "auto")])
def test_unsupported_format_names_the_supported_ones(small_route, tmp_path, caplog, name, fmt):
    route, info = small_route
    with caplog.at_level("ERROR", logger=LOGGER):
        assert route.save_detailed_route_to_file(info, tmp_path / "new" / name, output_format=fmt) is False
    assert all(f"'{supported}'" in caplog.text for supported in ("csv", "gpkg", "geojson"))
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- repeated debug export

def test_debug_export_leaves_other_files_alone(goldengate_graph, ends, tmp_path):
    finder = AstarMaritimeSmooth(goldengate_graph)
    assert finder.compute_route_maritime_smooth(*ends) is not None
    others = {tmp_path / "debug.txt": b"note", tmp_path / "debug_2.gpkg": b"other"}
    for path, content in others.items():
        path.write_bytes(content)
    out = tmp_path / "debug.gpkg"
    assert finder.export_debug_gpkg(out) is True
    assert finder.export_debug_gpkg(out) is True
    assert set(tmp_path.iterdir()) == {out, *others}
    assert all(path.read_bytes() == content for path, content in others.items())


def test_route_survives_a_debug_file_that_cannot_be_deleted(goldengate_graph, ends, tmp_path, monkeypatch, caplog):
    out = tmp_path / "debug.gpkg"
    out.write_bytes(b"open in another program")
    results = []
    export = AstarMaritimeSmooth.export_debug_gpkg

    def refuse(self, missing_ok=False):
        raise PermissionError("file is in use")

    def recording_export(self, path):
        results.append(export(self, path))
        return results[-1]

    monkeypatch.setattr(Path, "unlink", refuse)
    monkeypatch.setattr(AstarMaritimeSmooth, "export_debug_gpkg", recording_export)
    with caplog.at_level("WARNING", logger=LOGGER):
        info = Route(goldengate_graph, NoManager()).detailed_route(
            *ends, astar_impl=AstarMaritimeSmooth, debug_export_path=out)
    assert results == [False]
    assert info["route_geometry"] is not None and info["edge_details"]
    assert str(out) in caplog.text and "file is in use" in caplog.text
    assert out.read_bytes() == b"open in another program"
