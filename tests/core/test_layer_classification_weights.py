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

"""STORY-107: bridge and lock areas change the static weights of the edges they touch.

Their default classes used to be stored under lower-case names, so the upper-case lookup in
weighting skipped both layers. Charts and graphs are written to temporary GeoPackages; no real
chart contains these inland layers.
"""
import geopandas as gpd
import pytest
from shapely.geometry import LineString, box

from nautical_graph_toolkit.core.s57_data import ENCDataFactory
from nautical_graph_toolkit.core.weights import Weights

ENC_NAME = "US5XX01M"
# Edge 0 crosses a bridge area, edge 1 a lock area, edge 2 neither.
LAYERS = {"brgare": 0, "lokare": 1}


@pytest.fixture
def chart_and_graph(tmp_path):
    enc, graph = tmp_path / "enc.gpkg", tmp_path / "graph.gpkg"
    for layer, x in LAYERS.items():
        gpd.GeoDataFrame(
            {"dsid_dsnm": [ENC_NAME], "prim": [3]},
            geometry=[box(x + 0.004, -0.001, x + 0.006, 0.001)],
            crs="EPSG:4326",
        ).to_file(enc, layer=layer)
    gpd.GeoDataFrame(
        {"id": [0, 1, 2], "weight": [1.0, 1.0, 1.0]},
        geometry=[LineString([(x, 0), (x + 0.01, 0)]) for x in range(3)],
        crs="EPSG:4326",
    ).to_file(graph, layer="edges")
    return enc, graph


def _assert_only_touched_edges_change(edges):
    edges = edges.set_index("id").sort_index()
    assert edges.loc[0, "wt_static_blocking"] == 100.0  # bridge area: DANGEROUS, factor 100
    assert edges.loc[0, "wt_static_penalty"] == 1.0
    assert edges.loc[1, "wt_static_penalty"] == 30.0  # lock area: CAUTION, factor 30
    assert edges.loc[1, "wt_static_blocking"] == 1.0
    assert edges.loc[2, ["wt_static_blocking", "wt_static_penalty", "wt_static_bonus"]].tolist() == [1.0, 1.0, 0.0]


@pytest.mark.parametrize("mode", ["mem", "sql"])
def test_bridge_and_lock_areas_weight_only_the_edges_they_touch(chart_and_graph, mode, request):
    if mode == "sql":
        request.getfixturevalue("spatialite_available")  # skips when SpatiaLite cannot be loaded
    enc, graph = chart_and_graph
    Weights(ENCDataFactory(str(enc))).apply_static_weights_gpkg(
        graph_gpkg_path=str(graph),
        enc_data_path=str(enc),
        enc_names=[ENC_NAME],
        static_layers=list(LAYERS),
        mode=mode,
    )
    _assert_only_touched_edges_change(gpd.read_file(graph, layer="edges"))


def test_upper_case_layer_names_are_weighted_too(chart_and_graph):
    enc, graph = chart_and_graph
    edges = gpd.read_file(graph, layer="edges")
    result = Weights(ENCDataFactory(str(enc))).apply_static_weights_gdf(
        edges, enc_names=[ENC_NAME], static_layers=[name.upper() for name in LAYERS]
    )
    _assert_only_touched_edges_change(result.reset_index())
