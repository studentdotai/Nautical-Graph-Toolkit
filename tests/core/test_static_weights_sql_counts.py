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

"""STORY-108: static weighting in ``sql`` mode reports how many edges each layer changed.

Python's sqlite3 reports ``-1`` changed rows for an ``UPDATE`` that starts with ``WITH``. The summary
showed ``-1`` for every layer, and no layer was counted as applied.
"""
import geopandas as gpd
import pytest
from shapely.geometry import LineString, box

from nautical_graph_toolkit.core.s57_data import ENCDataFactory
from nautical_graph_toolkit.core.weights import Weights

ENC_NAME = "US5XX01M"
EDGES = 10
# Layer: (first edge, number of edges it touches, tier). One layer per UPDATE statement in weights.py.
LAYERS = {
    "brgare": (0, 1, "blocking"),   # DANGEROUS with a buffer
    "lndare": (1, 2, "blocking"),   # DANGEROUS without a buffer
    "achare": (3, 3, "penalty"),    # CAUTION with a buffer
    "lokare": (6, 1, "penalty"),    # CAUTION without a buffer
    "fairwy": (7, 2, "bonus"),      # SAFE
    "cblare": (50, 0, "penalty"),   # far away: touches no edge
}


@pytest.fixture
def chart_and_graph(tmp_path, spatialite_available):
    enc, graph = tmp_path / "enc.gpkg", tmp_path / "graph.gpkg"
    for layer, (first, count, _) in LAYERS.items():
        gpd.GeoDataFrame(
            {"dsid_dsnm": [ENC_NAME], "prim": [3]},
            geometry=[box(first + 0.004, -0.001, first + max(count, 1) - 1 + 0.006, 0.001)],
            crs="EPSG:4326",
        ).to_file(enc, layer=layer)
    gpd.GeoDataFrame(
        {"id": range(EDGES), "weight": [1.0] * EDGES},
        geometry=[LineString([(x, 0), (x + 0.01, 0)]) for x in range(EDGES)],
        crs="EPSG:4326",
    ).to_file(graph, layer="edges")
    return enc, graph


@pytest.mark.parametrize("buffer_method", ["fast", "fine"])
def test_summary_reports_the_edges_each_layer_changed(chart_and_graph, buffer_method):
    enc, graph = chart_and_graph
    summary = Weights(ENCDataFactory(str(enc))).apply_static_weights_gpkg(
        graph_gpkg_path=str(graph),
        enc_data_path=str(enc),
        enc_names=[ENC_NAME],
        static_layers=list(LAYERS),
        buffer_method=buffer_method,
        mode="sql",
    )

    expected = {
        layer: {"blocking": 0, "penalty": 0, "bonus": 0} | {tier: count}
        for layer, (_, count, tier) in LAYERS.items()
    }
    assert summary["layer_details"] == expected
    assert summary["layers_processed"] == len(LAYERS)
    assert summary["layers_applied"] == len(LAYERS) - 1  # all but the layer that touches nothing


def test_counts_match_the_weights_in_the_graph(chart_and_graph):
    """The counts agree with the edges that really carry a weight."""
    enc, graph = chart_and_graph
    Weights(ENCDataFactory(str(enc))).apply_static_weights_gpkg(
        graph_gpkg_path=str(graph),
        enc_data_path=str(enc),
        enc_names=[ENC_NAME],
        static_layers=list(LAYERS),
        mode="sql",
    )

    edges = gpd.read_file(graph, layer="edges").sort_values("id")
    assert (edges["wt_static_blocking"] > 1).tolist() == [i in (0, 1, 2) for i in range(EDGES)]
    assert (edges["wt_static_penalty"] > 1).tolist() == [i in (3, 4, 5, 6) for i in range(EDGES)]
    assert (edges["wt_static_bonus"] > 0).tolist() == [i in (7, 8) for i in range(EDGES)]


def test_a_failing_layer_reports_zero_and_does_not_affect_others(chart_and_graph, caplog):
    enc, graph = chart_and_graph
    broken = gpd.read_file(enc, layer="lokare").drop(columns="dsid_dsnm")
    broken.to_file(enc, layer="lokare")

    summary = Weights(ENCDataFactory(str(enc))).apply_static_weights_gpkg(
        graph_gpkg_path=str(graph), enc_data_path=str(enc), enc_names=[ENC_NAME],
        static_layers=["brgare", "lokare", "fairwy"], mode="sql",
    )

    assert summary["layer_details"] == {
        "brgare": {"blocking": 1, "penalty": 0, "bonus": 0},
        "lokare": {"blocking": 0, "penalty": 0, "bonus": 0},
        "fairwy": {"blocking": 0, "penalty": 0, "bonus": 2},
    }
    assert summary["layers_applied"] == 2
    assert "Failed to apply weights for 'lokare'" in caplog.text
