"""Pathfinding search tests on a real-data snapshot (Golden Gate approach).

Data: ``tests/data/snapshots`` -- a clipped copy of a real weighted H3 graph plus the routes the
real pipeline produced on the full graph (see that folder's README and manifest). Nothing here
is hand-built or tuned to make a test pass.

Two kinds of checks:

* **Independent oracles** -- ``networkx.dijkstra_path`` on the same graph, and the node sequence
  of the real run's ``pass2`` route (computed months earlier, on the full graph, by the real
  pipeline). The clipped graph contains that whole sub-route, so it must be reproduced exactly.
* **Invariants** -- returned routes are valid directed paths, endpoints are honoured, metrics
  agree with a recomputation from the graph.

Fixtures (``goldengate_graph``, ``goldengate_routes``) live in ``tests/conftest.py``.
"""

import math

import networkx as nx
import pytest
from shapely.geometry import LineString, Point

from nautical_graph_toolkit.core.pathfinding_lite import (
    Astar,
    AstarImproved,
    AstarMaritime,
)

WEIGHT = "adjusted_weight"
SEARCHES = [
    pytest.param(lambda g: Astar(g).compute_route, id="Astar.compute_route"),
    pytest.param(lambda g: AstarImproved(g).compute_route_improved, id="AstarImproved.compute_route_improved"),
    pytest.param(lambda g: AstarMaritime(g).compute_route_maritime, id="AstarMaritime.compute_route_maritime"),
]


# --------------------------------------------------------------------------- helpers

def route_nodes(route: LineString) -> list[tuple]:
    """Graph nodes of a route; the first/last coordinates are the caller's start/end points."""
    return [tuple(c) for c in list(route.coords)[1:-1]]


def path_cost(graph, nodes, key=WEIGHT) -> float:
    return sum(graph[u][v][key] for u, v in zip(nodes, nodes[1:]))


def is_directed_path(graph, nodes) -> bool:
    return all(graph.has_edge(u, v) for u, v in zip(nodes, nodes[1:]))


@pytest.fixture(scope="module")
def od(goldengate_routes):
    """Start/end taken from the real run's pass2 route inside the snapshot box."""
    coords = goldengate_routes["pass2"]["coords"]
    return Point(coords[0]), Point(coords[-1])


@pytest.fixture(scope="module")
def optimum(goldengate_graph, od):
    """Independent oracle: globally optimal node path for ``adjusted_weight``."""
    return nx.dijkstra_path(goldengate_graph, od[0].coords[0], od[1].coords[0], weight=WEIGHT)


# --------------------------------------------------------------------------- snapshot integrity

class TestSnapshotIntegrity:
    """Guards against a stale, truncated or hand-edited snapshot."""

    def test_files_match_manifest_hashes(self, snapshot_manifest):
        from tests._snapshots import SNAPSHOT_DIR, file_sha256

        for entry in (snapshot_manifest["graph"], snapshot_manifest["routes"]):
            assert file_sha256(SNAPSHOT_DIR / entry["file"]) == entry["sha256"], entry["file"]

    def test_graph_counts_match_manifest(self, goldengate_graph, snapshot_manifest):
        layers = snapshot_manifest["graph"]["layers"]
        assert goldengate_graph.number_of_nodes() == layers["nodes"]
        assert goldengate_graph.number_of_edges() == layers["edges"]

    def test_all_nodes_with_edges_form_one_strongly_connected_component(self, goldengate_graph, snapshot_manifest):
        """Nodes whose every edge crosses the clip boundary are isolated (counted in the manifest)."""
        isolated = [n for n in goldengate_graph if goldengate_graph.degree(n) == 0]
        assert len(isolated) == snapshot_manifest["graph"]["isolated_nodes"]

        connected = goldengate_graph.subgraph(set(goldengate_graph) - set(isolated))
        assert nx.is_strongly_connected(connected)

    def test_nodes_inside_bbox(self, goldengate_graph, snapshot_manifest):
        b = snapshot_manifest["bbox_lonlat"]
        for lon, lat in goldengate_graph.nodes:
            assert b["lon_min"] <= lon <= b["lon_max"] and b["lat_min"] <= lat <= b["lat_max"]

    def test_edge_weights_finite_and_positive(self, goldengate_graph):
        for u, v, d in goldengate_graph.edges(data=True):
            for key in ("weight", WEIGHT):
                assert math.isfinite(d[key]) and d[key] > 0, (u, v, key, d[key])

    def test_edge_geometry_connects_its_endpoints(self, goldengate_graph):
        for u, v, d in list(goldengate_graph.edges(data=True))[::97]:  # deterministic sample
            coords = d["geom"]["coordinates"]
            assert tuple(coords[0]) == pytest.approx(u, abs=1e-9)
            assert tuple(coords[-1]) == pytest.approx(v, abs=1e-9)

    @pytest.mark.parametrize("name", ["pass1", "pass2"])
    def test_real_node_routes_are_valid_paths_in_graph(self, goldengate_graph, goldengate_routes, name):
        assert is_directed_path(goldengate_graph, goldengate_routes[name]["coords"])


# --------------------------------------------------------------------------- search behaviour

class TestSearch:
    @pytest.mark.parametrize("search", SEARCHES)
    def test_route_is_valid_directed_path_with_requested_endpoints(self, goldengate_graph, od, search):
        start, end = od
        route = search(goldengate_graph)(start, end)

        assert isinstance(route, LineString)
        assert route.coords[0] == start.coords[0]
        assert route.coords[-1] == end.coords[0]
        assert is_directed_path(goldengate_graph, route_nodes(route))

    @pytest.mark.parametrize("search", SEARCHES)
    def test_route_cost_equals_dijkstra_optimum(self, goldengate_graph, od, optimum, search):
        route = search(goldengate_graph)(*od)
        assert path_cost(goldengate_graph, route_nodes(route)) == pytest.approx(
            path_cost(goldengate_graph, optimum), rel=1e-9
        )

    @pytest.mark.parametrize("search", SEARCHES)
    def test_reproduces_real_pipeline_pass2_route(self, goldengate_graph, goldengate_routes, od, search):
        """The real run's pass2 sub-route, node for node (real output, not a recomputed golden)."""
        route = search(goldengate_graph)(*od)
        assert route_nodes(route) == goldengate_routes["pass2"]["coords"]

    @pytest.mark.parametrize("search", SEARCHES)
    def test_reverse_direction_is_optimal_for_reverse(self, goldengate_graph, od, search):
        """The graph is directed with direction-dependent weights: A->B and B->A are separate problems."""
        start, end = od
        route = search(goldengate_graph)(end, start)
        oracle = nx.dijkstra_path(goldengate_graph, end.coords[0], start.coords[0], weight=WEIGHT)

        assert is_directed_path(goldengate_graph, route_nodes(route))
        assert path_cost(goldengate_graph, route_nodes(route)) == pytest.approx(
            path_cost(goldengate_graph, oracle), rel=1e-9
        )

    def test_weight_key_changes_the_route(self, goldengate_graph, od):
        """Routing really uses the weights: distance-only and adjusted routes differ and are each optimal."""
        start, end = od
        by_adjusted = route_nodes(Astar(goldengate_graph).compute_route(start, end, weight_key=WEIGHT))
        by_distance = route_nodes(Astar(goldengate_graph).compute_route(start, end, weight_key="weight"))
        oracle = nx.dijkstra_path(goldengate_graph, start.coords[0], end.coords[0], weight="weight")

        assert by_adjusted != by_distance
        assert path_cost(goldengate_graph, by_distance, "weight") == pytest.approx(
            path_cost(goldengate_graph, oracle, "weight"), rel=1e-9
        )

    def test_off_node_points_snap_to_nearest_node(self, goldengate_graph, od):
        """Start/end need not be graph nodes: they snap to the nearest node but are kept in the line."""
        start, end = od
        off_start = Point(start.x + 2e-5, start.y - 2e-5)
        off_end = Point(end.x - 2e-5, end.y + 2e-5)
        route = Astar(goldengate_graph).compute_route(off_start, off_end)

        assert route.coords[0] == off_start.coords[0] and route.coords[-1] == off_end.coords[0]
        assert route_nodes(route)[0] == start.coords[0] and route_nodes(route)[-1] == end.coords[0]

    @pytest.mark.parametrize(
        "search",
        [
            pytest.param(lambda g: Astar(g).compute_route, id="Astar"),
            pytest.param(lambda g: AstarImproved(g).compute_route_improved, id="AstarImproved"),
        ],
    )
    def test_no_directed_path_returns_none(self, goldengate_graph, od, search):
        graph = goldengate_graph.copy()  # the shared graph is frozen
        end = od[1].coords[0]
        graph.remove_edges_from(list(graph.in_edges(end)))
        assert not nx.has_path(graph, od[0].coords[0], end)

        assert search(graph)(*od) is None

    def test_maritime_no_directed_path_returns_none(self, goldengate_graph, od):
        """Without a directed path the Pass-1 scout must fail (None), not fall back to a reversed edge.

        Regression: the scout used an undirected rustworkx graph, so it walked an edge against its
        direction and Pass 2 then fell back to that path ('pass1_fallback').
        """
        graph = goldengate_graph.copy()
        graph.remove_edges_from(list(graph.in_edges(od[1].coords[0])))

        assert AstarMaritime(graph).compute_route_maritime(*od) is None


# --------------------------------------------------------------------------- two-pass maritime specifics

class TestAstarMaritime:
    @pytest.fixture(scope="class")
    def solved(self, goldengate_graph, od):
        search = AstarMaritime(goldengate_graph)
        route = search.compute_route_maritime(*od)
        return search, route

    def test_metrics_match_recomputation_from_graph(self, goldengate_graph, solved):
        search, route = solved
        nodes = route_nodes(route)
        edges = [goldengate_graph[u][v] for u, v in zip(nodes, nodes[1:])]
        m = search.get_maritime_metrics()

        assert m["pass_used"] == "pass2"
        assert m["accumulated_weight"] == pytest.approx(sum(e[WEIGHT] for e in edges), abs=1e-3)
        assert m["blocking_count"] == sum(e.get("blocking_factor", 0) >= 1000 for e in edges)
        assert m["penalty_count"] == sum(e.get("penalty_factor", 1.0) > 1.0 for e in edges)
        assert m["bonus_count"] == sum(e.get("bonus_factor", 1.0) < 1.0 for e in edges)

    def test_corridor_stats_describe_the_input_graph(self, goldengate_graph, solved):
        stats = solved[0].get_maritime_metrics()["corridor_stats"]
        assert stats["full_graph_nodes"] == goldengate_graph.number_of_nodes()
        assert stats["full_graph_edges"] == goldengate_graph.number_of_edges()
        assert 0 < stats["subgraph_nodes"] <= stats["full_graph_nodes"]

    def test_injected_real_scout_path_gives_same_optimal_route(self, goldengate_graph, goldengate_routes, od, optimum):
        """Feed the real run's pass1 scout instead of running Pass 1; Pass 2 must still find the optimum."""
        scout = goldengate_routes["pass1"]["coords"]
        route = AstarMaritime(goldengate_graph).compute_route_maritime(*od, scout_path=scout)

        assert route_nodes(route) == optimum

    def test_scout_path_respects_edge_direction_and_directional_weights(self, goldengate_graph, goldengate_routes):
        """Pass-1 scout priced with the true directed edges must not be costlier than the optimum.

        Regression: with an undirected rustworkx graph the scout priced a step with the cheaper of two
        opposite twin edges (e.g. an 'opposite'-band edge at 26.45 vs its 'aligned' twin at 0.13),
        ending up ~31x (median) above the directed optimum. Origin/destination pairs are every 25th
        vertex of the real pass2 route, both directions (90 pairs). The scout is allowed to be
        imprecise, but here the directed scout matches the optimum within tolerance.
        """
        import itertools

        nodes = goldengate_routes["pass2"]["coords"]
        picks = nodes[::25] + [nodes[-1]]
        search = AstarMaritime(goldengate_graph)
        for s, t in itertools.permutations(picks, 2):
            scout = search._pass1_astar_rx(s, t, WEIGHT, refresh=False)
            best = nx.dijkstra_path(goldengate_graph, s, t, weight=WEIGHT)
            assert is_directed_path(goldengate_graph, scout), (s, t)
            assert path_cost(goldengate_graph, scout) <= path_cost(goldengate_graph, best) * (1 + 1e-9), (s, t)

    def test_undirected_graph_still_supported(self):
        """An undirected nx.Graph must keep working (mapped to rx.PyGraph, both directions traversable)."""
        g = nx.Graph()
        g.add_edge((0.0, 0.0), (0.0, 0.01), weight=1.0, adjusted_weight=1.0)
        g.add_edge((0.0, 0.01), (0.0, 0.02), weight=1.0, adjusted_weight=1.0)
        search = AstarMaritime(g)

        assert search._pass1_astar_rx((0.0, 0.02), (0.0, 0.0), WEIGHT) == [(0.0, 0.02), (0.0, 0.01), (0.0, 0.0)]

    def test_networkx_and_rustworkx_scouts_agree(self, goldengate_graph, od):
        via_nx = AstarMaritime(goldengate_graph).compute_route_maritime(*od, pass1_backend="networkx")
        via_rx = AstarMaritime(goldengate_graph).compute_route_maritime(*od, pass1_backend="rustworkx")

        assert route_nodes(via_nx) == route_nodes(via_rx)


# --------------------------------------------------------------------------- heuristic

class TestHeuristic:
    """``Astar._heuristic``: haversine great-circle distance in NM, scaled by ``min_cost_factor``."""

    def test_one_degree_of_latitude_is_about_sixty_nm(self, goldengate_graph):
        assert Astar(goldengate_graph)._heuristic((0.0, 0.0), (0.0, 1.0)) == pytest.approx(60.04, abs=0.01)

    def test_zero_for_same_node_and_symmetric(self, goldengate_graph, od):
        h = Astar(goldengate_graph)._heuristic
        a, b = od[0].coords[0], od[1].coords[0]
        assert h(a, a) == 0.0
        assert h(a, b) == pytest.approx(h(b, a))

    def test_scaled_by_min_cost_factor(self, goldengate_graph, od):
        a, b = od[0].coords[0], od[1].coords[0]
        full = Astar(goldengate_graph, min_cost_factor=1.0)._heuristic(a, b)
        assert Astar(goldengate_graph, min_cost_factor=0.5)._heuristic(a, b) == pytest.approx(full / 2)

    def test_rejects_non_networkx_graph(self):
        with pytest.raises(TypeError):
            Astar(object())
