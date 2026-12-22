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


"""Generate the real-data snapshot fixtures used by the unit tests.

Snapshots are *clipped copies of real pipeline output*, never hand-built data:

    source run (h3_graph_wt_*.gpkg + debug_pathfinding.gpkg)
        --clip to BBOX-->  tests/data/snapshots/

Selection rules are fixed here, up front, and never depend on test outcomes:

* BBOX is the union of the M_COVR coverage of the two harbour-scale ENC cells that
  cover the Golden Gate approach and TSS (US5OAKFF + US5OAKFG).
* A graph edge is kept iff BOTH endpoints are nodes inside BBOX (no dangling edges).
* A route snapshot is the longest *contiguous run of route vertices* inside BBOX,
  taken from each of pass1 / pass2 / pass3 of the real run.
* The ENC snapshot is the project's own ``S57Advanced.convert_to_layers`` output (GeoPackage, same
  schema as the pipeline's ``enc_west.gpkg``) for the two raw S-57 cells, with their ``.001/.002``
  updates applied by the GDAL driver. Nothing is clipped or edited.

Usage:
    python scripts/make_snapshots.py [--source-dir DIR] [--out-dir DIR]

Data origin: derived from NOAA Electronic Navigational Charts (ENC), U.S. Government
work (public domain). See tests/data/snapshots/README.md for the attribution note.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import platform
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pyogrio
import shapely
from osgeo import gdal
from shapely.geometry import LineString, mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "output" / "workflow_h3_ship1_20260821_133549"
DEFAULT_OUT = PROJECT_ROOT / "tests" / "data" / "snapshots"
DEFAULT_ENC_ROOT = PROJECT_ROOT / "data" / "ENC_SF_LA" / "ENC_ROOT"
ENC_CELLS = ("US5OAKFF", "US5OAKFG")
ENC_NAME = "goldengate_enc.gpkg"

SCHEMA_VERSION = 1
# lon_min, lat_min, lon_max, lat_max -- union of US5OAKFF (-122.55..-122.475) and
# US5OAKFG (-122.475..-122.40), both lat 37.80..37.875 (M_COVR, CATCOV=1).
BBOX = (-122.55, 37.80, -122.40, 37.875)
GRAPH_NAME = "goldengate_graph_weighted.gpkg"
ROUTES_NAME = "goldengate_routes.geojson"
SOURCE_GRAPH = "h3_graph_wt_ship1.gpkg"
SOURCE_ROUTES = "debug_pathfinding.gpkg"
ROUTE_LAYERS = {
    "pass1": "pass1_scout_path",
    "pass2": "pass2_dijkstra_path",
    "pass3": "pass3_smoothed_path",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inside(c, bbox=BBOX) -> bool:
    return bbox[0] <= c[0] <= bbox[2] and bbox[1] <= c[1] <= bbox[3]


def longest_inside_run(coords: list[tuple]) -> tuple[int, int]:
    """Return (first, last) vertex indices (inclusive) of the longest in-bbox run."""
    best, cur = (0, -1), None
    for i, c in enumerate(coords):
        if inside(c):
            cur = [i, i] if cur is None else [cur[0], i]
            if cur[1] - cur[0] > best[1] - best[0]:
                best = tuple(cur)
        else:
            cur = None
    if best[1] < best[0]:
        raise ValueError("route has no vertex inside BBOX")
    return best


def build_graph_gpkg(source: Path, out: Path) -> dict:
    nodes = pyogrio.read_dataframe(source, layer="nodes", bbox=BBOX)
    edges = pyogrio.read_dataframe(source, layer="edges", bbox=BBOX)
    keep = set(nodes["node_str"])
    edges = edges[edges["source_str"].isin(keep) & edges["target_str"].isin(keep)]
    nodes = nodes.sort_values("id").reset_index(drop=True)
    edges = edges.sort_values("id").reset_index(drop=True)

    if out.exists():
        out.unlink()
    pyogrio.write_dataframe(nodes, out, layer="nodes", driver="GPKG")
    pyogrio.write_dataframe(edges, out, layer="edges", driver="GPKG", append=True)

    # Gzip with a zeroed mtime so the archive bytes depend only on the GPKG content.
    gz = out.with_name(out.name + ".gz")
    with open(out, "rb") as fin, open(gz, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as fout:
            shutil.copyfileobj(fin, fout)
    raw_size = out.stat().st_size
    out.unlink()

    g = nx.DiGraph()
    for r in edges.itertuples():
        g.add_edge(ast.literal_eval(r.source_str), ast.literal_eval(r.target_str))
    return {
        "file": gz.name,
        "layers": {"nodes": len(nodes), "edges": len(edges)},
        "edge_columns": list(edges.columns),
        "uncompressed_bytes": raw_size,
        # Nodes whose every edge crosses the bbox boundary end up without edges after clipping.
        "isolated_nodes": len({ast.literal_eval(n) for n in keep} - set(g.nodes)),
        # Counted over nodes that have at least one edge.
        "strongly_connected_components": nx.number_strongly_connected_components(g),
        "sha256": sha256(gz),
        "bytes": gz.stat().st_size,
    }


def build_routes(source: Path, out: Path) -> dict:
    features, summary = [], {}
    for key, layer in ROUTE_LAYERS.items():
        row = pyogrio.read_dataframe(source, layer=layer).iloc[0]
        coords = [tuple(c) for c in row.geometry.coords]
        a, b = longest_inside_run(coords)
        run = coords[a : b + 1]
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(LineString(run)),
                "properties": {
                    "pass": key,
                    "source_layer": layer,
                    "source_vertex_count": len(coords),
                    "source_first_idx": a,
                    "source_last_idx": b,
                    "source_distance_nm": float(row["distance_nm"]),
                },
            }
        )
        summary[key] = {"vertices": len(run), "first_idx": a, "last_idx": b}
    out.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=1) + "\n"
    )
    return {"file": out.name, "routes": summary, "sha256": sha256(out), "bytes": out.stat().st_size}


def build_enc_gpkg(enc_root: Path, out: Path) -> dict:
    """Convert the raw S-57 cells (with updates) to a layer GeoPackage using the project's converter."""
    from nautical_graph_toolkit.core.s57_data import S57Advanced

    sources = {}
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "cells"
        for cell in ENC_CELLS:
            (staging / cell).mkdir(parents=True)
            for f in sorted((enc_root / cell).glob(f"{cell}.0*")):  # .000 base + .001/.002 updates
                shutil.copy2(f, staging / cell / f.name)
                sources[f"{cell}/{f.name}"] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
        gpkg = Path(tmp) / ENC_NAME
        S57Advanced(input_path=staging, output_dest=str(gpkg), output_format="gpkg", overwrite=True).convert_to_layers()

        layers = {}
        for name, _ in pyogrio.list_layers(gpkg):
            layers[name] = pyogrio.read_info(gpkg, layer=name)["features"]

        gz = out.with_name(out.name + ".gz")
        with open(gpkg, "rb") as fin, open(gz, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as fout:
                shutil.copyfileobj(fin, fout)
        uncompressed = gpkg.stat().st_size
    return {
        "file": gz.name,
        "cells": list(ENC_CELLS),
        "source_files": sources,
        "layer_feature_counts": dict(sorted(layers.items())),
        "uncompressed_bytes": uncompressed,
        "sha256": sha256(gz),
        "bytes": gz.stat().st_size,
    }


def copy_raw_s57(enc_root: Path, out_dir: Path) -> dict:
    """Ship the raw S-57 cell files (.000 base + .001/.002 updates) unmodified, for the GDAL-contract tests."""
    files = {}
    for cell in ENC_CELLS:
        dest = out_dir / "s57" / cell
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted((enc_root / cell).glob(f"{cell}.0*")):
            if not (dest / f.name).exists() or sha256(dest / f.name) != sha256(f):
                shutil.copy2(f, dest / f.name)
            files[f"{cell}/{f.name}"] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
    return {"dir": "s57", "files": files}


def required_cell_files(enc_root: Path, cell: str) -> list[Path]:
    """The base file and every update up to the highest one present, so that a gap shows up as a missing file."""
    updates = [int(f.suffix[1:]) for f in (enc_root / cell).glob(f"{cell}.0[0-9][0-9]")]
    return [enc_root / cell / f"{cell}.{n:03d}" for n in range(max(updates, default=0) + 1)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--enc-root", type=Path, default=DEFAULT_ENC_ROOT,
                    help="folder holding the raw S-57 cell folders (US5OAKFF/, US5OAKFG/)")
    args = ap.parse_args()

    graph_src = args.source_dir / SOURCE_GRAPH
    routes_src = args.source_dir / SOURCE_ROUTES
    # Check every input before writing, so a missing one cannot leave a half-updated set of snapshots.
    for p in (graph_src, routes_src, *(f for cell in ENC_CELLS for f in required_cell_files(args.enc_root, cell))):
        if not p.exists():
            print(f"missing source file: {p}", file=sys.stderr)
            return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        graph = build_graph_gpkg(graph_src, Path(tmp) / GRAPH_NAME)
        # build_graph_gpkg wrote the .gz next to the temp gpkg; move it into place
        shutil.move(str(Path(tmp) / (GRAPH_NAME + ".gz")), args.out_dir / (GRAPH_NAME + ".gz"))
    graph["sha256"] = sha256(args.out_dir / (GRAPH_NAME + ".gz"))
    routes = build_routes(routes_src, args.out_dir / ROUTES_NAME)
    enc = build_enc_gpkg(args.enc_root, args.out_dir / ENC_NAME)
    raw_s57 = copy_raw_s57(args.enc_root, args.out_dir)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "scripts/make_snapshots.py",
        "attribution": "Derived from NOAA Electronic Navigational Charts (ENC), U.S. Government "
        "work in the public domain. Source: https://www.nauticalcharts.noaa.gov/",
        "bbox_lonlat": {"lon_min": BBOX[0], "lat_min": BBOX[1], "lon_max": BBOX[2], "lat_max": BBOX[3]},
        "bbox_rationale": "Union of M_COVR coverage of ENC cells US5OAKFF and US5OAKFG "
        "(Golden Gate approach and TSS).",
        "selection_rules": [
            "edge kept iff both endpoints are nodes inside bbox",
            "route snapshot = longest contiguous run of route vertices inside bbox, per pass",
        ],
        "environment": {
            "python": platform.python_version(),
            "gdal": gdal.__version__,
            "pyogrio": pyogrio.__version__,
            "geopandas": gpd.__version__,
            "shapely": shapely.__version__,
            "networkx": nx.__version__,
        },
        "sources": {
            SOURCE_GRAPH: {"run": args.source_dir.name, "bytes": graph_src.stat().st_size, "sha256": sha256(graph_src)},
            SOURCE_ROUTES: {"run": args.source_dir.name, "bytes": routes_src.stat().st_size, "sha256": sha256(routes_src)},
        },
        "graph": graph,
        "routes": routes,
        "enc": enc,
        "raw_s57": raw_s57,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total = sum(p.stat().st_size for p in args.out_dir.iterdir() if p.is_file())
    print(f"wrote {args.out_dir} ({total / 1e6:.1f} MB)")
    print(json.dumps({"graph": graph["layers"], "routes": routes["routes"],
                      "enc": {"layers": len(enc["layer_feature_counts"]),
                              "features": sum(enc["layer_feature_counts"].values())}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
