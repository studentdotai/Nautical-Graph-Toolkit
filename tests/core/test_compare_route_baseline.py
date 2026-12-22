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


"""``scripts/compare_route_baseline.py`` on a small made-up workflow run."""

import importlib.util
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare_route_baseline.py"
A, B, C = (0.0, 0.0), (0.0, 0.01), (0.01, 0.005)


@pytest.fixture
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("compare_route_baseline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.logging, "disable", lambda level: None)  # do not silence later tests
    return module


@pytest.fixture
def run_dir(tmp_path):
    """Going A to B directly costs 5, through C 2. The way back costs 1."""
    nodes = gpd.GeoDataFrame({"id": [0, 1, 2]}, geometry=[Point(p) for p in (A, B, C)], crs="EPSG:4326")
    nodes["x"], nodes["y"] = nodes.geometry.x, nodes.geometry.y
    rows = [(A, B, 5.0, "opposite"), (B, A, 1.0, "aligned"), (A, C, 1.0, None), (C, B, 1.0, None)]
    edges = gpd.GeoDataFrame(
        [{"source_x": u[0], "source_y": u[1], "target_x": v[0], "target_y": v[1], "weight": 1.0,
          "adjusted_weight": cost, "blocking_factor": 1.0, "penalty_factor": 1.0, "bonus_factor": 1.0,
          "ft_orient": 0.0, "ft_trafic": 1.0, "dir_band_name": band} for u, v, cost, band in rows],
        geometry=[LineString([u, v]) for u, v, *_ in rows], crs="EPSG:4326")
    graph = tmp_path / "fine_graph_wt_test.gpkg"
    nodes.to_file(graph, layer="nodes", driver="GPKG")
    edges.to_file(graph, layer="edges", driver="GPKG")
    record(tmp_path, [A, C, B])
    return tmp_path


def record(folder, path):
    for layer in ("pass1_scout_path", "pass2_dijkstra_path"):
        gpd.GeoDataFrame(geometry=[LineString(path)], crs="EPSG:4326").to_file(
            folder / "debug_pathfinding.gpkg", layer=layer, driver="GPKG")


def run(script, monkeypatch, folder) -> int:
    monkeypatch.setattr("sys.argv", ["compare_route_baseline.py", "--run-dir", str(folder)])
    return script.main()


def test_same_route_exits_with_0(script, run_dir, monkeypatch, capsys):
    assert run(script, monkeypatch, run_dir) == 0
    out = capsys.readouterr().out
    assert "18 NM corridor (pass2): 3 nodes, cost 2.0000" in out
    assert "0.5 NM corridor (pass2): 2 nodes, cost 1.0000" in out  # the way back
    assert "lane directions {'aligned': 1}" in out


def test_different_route_exits_with_1(script, run_dir, monkeypatch, capsys):
    record(run_dir, [A, B])
    assert run(script, monkeypatch, run_dir) == 1
    assert "differs from the recorded one" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["fine_graph_wt_test.gpkg", "debug_pathfinding.gpkg"])
def test_missing_file_exits_with_1(script, run_dir, monkeypatch, capsys, name):
    (run_dir / name).unlink()
    assert run(script, monkeypatch, run_dir) == 1
    assert str(run_dir) in capsys.readouterr().err


def test_inputs_are_not_changed(script, run_dir, monkeypatch):
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    run(script, monkeypatch, run_dir)
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before
