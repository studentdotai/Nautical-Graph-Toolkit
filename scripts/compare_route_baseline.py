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


"""Compare maritime routes with a finished workflow run.

Replays Pass 1 and Pass 2 of ``AstarMaritime`` with the code of this checkout, on the weighted graph
the run exported, in both directions and with several corridor widths. Run it before and after a
routing change. The files are opened read-only and PostGIS is not used. Smoothing is not replayed.

Usage:
    python scripts/compare_route_baseline.py --run-dir output/workflow_<graph>_<time>

Exit code 0: with the first corridor width (18 NM, the workflow default) the route equals the
recorded one. Exit code 1: it differs, or an input is missing.
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
import time
from collections import Counter
from itertools import pairwise
from pathlib import Path

import networkx as nx
import pyogrio
from shapely.geometry import LineString, Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nautical_graph_toolkit.core.pathfinding_lite import AstarMaritime, Route  # noqa: E402

GRAPH_PATTERN = "*_graph_wt_*.gpkg"
PATHS_FILE = "debug_pathfinding.gpkg"
WEIGHT = "adjusted_weight"
CORRIDORS_NM = (18.0, 5.0, 2.0, 0.5)  # the first is the one compared with the recorded route
EDGE_COLUMNS = ("weight", WEIGHT, "blocking_factor", "penalty_factor", "bonus_factor",
                "ft_orient", "ft_trafic", "dir_band_name")


def load_graph(path: Path) -> nx.DiGraph:
    """Load the exported graph with the edge attributes that the search uses."""
    graph = nx.DiGraph()
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        graph.add_nodes_from(con.execute("SELECT x, y FROM nodes ORDER BY id"))
        query = f"SELECT source_x, source_y, target_x, target_y, {', '.join(EDGE_COLUMNS)} FROM edges ORDER BY fid"
        for x1, y1, x2, y2, *values in con.execute(query):
            u, v = (x1, y1), (x2, y2)
            data = {k: value for k, value in zip(EDGE_COLUMNS, values) if value is not None}
            data["geom"] = {"type": "LineString", "coordinates": (u, v)}
            graph.add_edge(u, v, **data)
    finally:
        con.close()
    return graph


def load_path(path: Path, layer: str) -> list[tuple[float, float]]:
    return list(pyogrio.read_dataframe(path, layer=layer).geometry.iloc[0].coords)


def describe(graph: nx.DiGraph, path: list) -> str:
    edges = [graph.get_edge_data(u, v) for u, v in pairwise(path)]
    if None in edges:
        return "uses an edge that does not exist in this direction"
    cost = sum(e[WEIGHT] for e in edges)
    bands = Counter(e["dir_band_name"] for e in edges if "dir_band_name" in e)
    length = Route._calculate_route_distance(LineString(path))
    return f"{len(path)} nodes, cost {cost:.4f}, {length:.2f} NM, lane directions {dict(bands)}"


def compare(graph: nx.DiGraph, start: tuple, end: tuple, recorded: dict | None) -> bool:
    """Print every pass from start to end. Return False if the first corridor's route differs from the recorded one."""
    cheapest = nx.dijkstra_path_length(graph, start, end, weight=WEIGHT)
    print(f"  cheapest path: cost {cheapest:.4f}")
    same = True
    scout = edge_tree = None
    for corridor in CORRIDORS_NM:
        search = AstarMaritime(graph, corridor_buffer_nm=corridor)
        if edge_tree is not None:
            search._get_edge_tree = lambda tree=edge_tree: tree  # the graph is unchanged
        route = search.compute_route_maritime(Point(start), Point(end), weight_key=WEIGHT, scout_path=scout)
        if route is None:
            print("  no route found")
            return False
        edge_tree = edge_tree or search._get_edge_tree()
        if scout is None:
            scout = search._debug_pass1_path
            note = f"; equals the recorded path: {scout == recorded['pass1']}" if recorded else ""
            print(f"  Pass 1: {describe(graph, scout)}{note}")
        path = search._pass2_path_nodes
        note = ""
        if recorded:
            equal = path == recorded["pass2"]
            note = f"; equals the recorded path: {equal}"
            if corridor == CORRIDORS_NM[0]:
                same = equal
        print(f"  {corridor:g} NM corridor ({search.get_maritime_metrics()['pass_used']}): {describe(graph, path)}{note}")
    return same


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="output folder of a finished workflow run")
    args = ap.parse_args()

    graphs = sorted(args.run_dir.glob(GRAPH_PATTERN))
    if len(graphs) != 1:
        print(f"expected one {GRAPH_PATTERN} in {args.run_dir}, found {len(graphs)}", file=sys.stderr)
        return 1
    paths = args.run_dir / PATHS_FILE
    if not paths.exists():
        print(f"missing source file: {paths}", file=sys.stderr)
        return 1

    logging.disable(logging.INFO)
    started = time.perf_counter()
    graph = load_graph(graphs[0])
    recorded = {"pass1": load_path(paths, "pass1_scout_path"), "pass2": load_path(paths, "pass2_dijkstra_path")}
    print(f"{graphs[0].name}: {graph.number_of_nodes():,} nodes, {graph.number_of_edges():,} edges")

    start, end = recorded["pass2"][0], recorded["pass2"][-1]
    print(f"Recorded direction: {start} to {end}")
    same = compare(graph, start, end, recorded)
    print("Opposite direction")
    compare(graph, end, start, None)
    print(f"Finished in {time.perf_counter() - started:.0f} s")
    if not same:
        print(f"the route with a {CORRIDORS_NM[0]:g} NM corridor differs from the recorded one", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
