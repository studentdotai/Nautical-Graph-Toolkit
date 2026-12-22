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


"""``scripts/make_snapshots.py``, run into a temporary folder.

The original run no longer exists, so the committed graph and routes serve as its output. They lie
inside the clip box already, so clipping them again must keep everything.
"""

import importlib.util
import json
import shutil
from pathlib import Path

import geopandas as gpd
import pyogrio
import pytest
from shapely.geometry import LineString

from tests import _snapshots

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "make_snapshots.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("make_snapshots", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(script, monkeypatch, source_dir, enc_root, out_dir) -> int:
    monkeypatch.setattr("sys.argv", ["make_snapshots.py", "--source-dir", str(source_dir),
                                     "--enc-root", str(enc_root), "--out-dir", str(out_dir)])
    return script.main()


@pytest.fixture
def source_dir(script, tmp_path):
    """A stand-in for the output folder of the original run."""
    folder = tmp_path / "run"
    folder.mkdir()
    _snapshots.extract_graph_gpkg(folder).rename(folder / script.SOURCE_GRAPH)
    for key, layer in script.ROUTE_LAYERS.items():
        route = _snapshots.load_routes()[key]
        row = gpd.GeoDataFrame({"distance_nm": [route["properties"]["source_distance_nm"]]},
                               geometry=[LineString(route["coords"])], crs=4326)
        pyogrio.write_dataframe(row, folder / script.SOURCE_ROUTES, layer=layer, driver="GPKG",
                                append=(folder / script.SOURCE_ROUTES).exists())
    return folder


def test_recreates_the_committed_content(script, monkeypatch, source_dir, tmp_path):
    out = tmp_path / "out"
    assert run(script, monkeypatch, source_dir, _snapshots.SNAPSHOT_DIR / "s57", out) == 0

    committed = _snapshots.load_manifest()
    made = json.loads((out / "manifest.json").read_text())
    for key in ("layers", "edge_columns", "isolated_nodes", "strongly_connected_components"):
        assert made["graph"][key] == committed["graph"][key], key
    assert made["enc"]["layer_feature_counts"] == committed["enc"]["layer_feature_counts"]
    assert made["enc"]["source_files"] == committed["enc"]["source_files"]
    assert made["raw_s57"] == committed["raw_s57"]

    # Everything the script wrote passes the hash check against the manifest it wrote.
    monkeypatch.setattr(_snapshots, "SNAPSHOT_DIR", out)
    for name in _snapshots.snapshot_hashes():
        _snapshots.verify_snapshot(name)
    made_routes = _snapshots.load_routes()
    monkeypatch.undo()
    assert {k: r["coords"] for k, r in made_routes.items()} == {
        k: r["coords"] for k, r in _snapshots.load_routes().items()}


def test_longest_run_inside_the_box(script):
    inside, outside = (-122.5, 37.82), (-120.0, 35.0)
    assert script.longest_inside_run([inside, outside, inside, inside, outside]) == (2, 3)
    with pytest.raises(ValueError, match="no vertex inside"):
        script.longest_inside_run([outside])


@pytest.mark.parametrize("missing", ["graph", "routes", "charts", "update"])
def test_missing_input_changes_nothing(script, monkeypatch, tmp_path, capsys, missing):
    folder, out, enc_root = tmp_path / "run", tmp_path / "out", _snapshots.SNAPSHOT_DIR / "s57"
    folder.mkdir()
    out.mkdir()
    (out / "manifest.json").write_text("old")
    graph, routes = folder / script.SOURCE_GRAPH, folder / script.SOURCE_ROUTES
    for path in (graph, routes):
        path.touch()
    if missing == "charts":
        enc_root = tmp_path / "no_charts"
        expected = enc_root / "US5OAKFF" / "US5OAKFF.000"
    elif missing == "update":  # .002 is there, so .001 must be too
        enc_root = shutil.copytree(enc_root, tmp_path / "gap")
        expected = enc_root / "US5OAKFG" / "US5OAKFG.001"
        expected.unlink()
    else:
        expected = graph if missing == "graph" else routes
        expected.unlink()

    assert run(script, monkeypatch, folder, enc_root, out) == 1
    assert str(expected) in capsys.readouterr().err
    assert [p.name for p in out.iterdir()] == ["manifest.json"]
    assert (out / "manifest.json").read_text() == "old"
