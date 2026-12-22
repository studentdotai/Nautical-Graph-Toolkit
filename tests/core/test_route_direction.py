"""Maritime routes follow edge direction in the first and second search pass.

The routes expected on the small graphs are worked out by hand. The expected costs on the
Golden Gate graph come from ``networkx``, not from this project's code.
"""

import itertools

import networkx as nx
import pytest
from shapely.geometry import Point

from nautical_graph_toolkit.core.pathfinding_lite import AstarMaritime, AstarMaritimeSmooth

WEIGHT = "adjusted_weight"


def _directed(*edges) -> nx.DiGraph:
    graph = nx.DiGraph()
    for u, v in edges:
        graph.add_edge(u, v, weight=1.0, adjusted_weight=1.0)
    return graph


def _cost(graph, nodes) -> float:
    return sum(graph[u][v][WEIGHT] for u, v in itertools.pairwise(nodes))


def test_permitted_detour_outside_the_corridor_is_taken():
    """The direct edge only allows B -> A. The detour goes 24 NM east, beyond the 5 NM corridor.

    An undirected first pass takes the direct edge. The corridor around it does not contain
    ``far``, so the second pass finds nothing and the forbidden edge was returned.
    """
    a, b = (0.0, 0.0), (0.0, 0.01)
    out, far, back = (0.2, 0.0), (0.4, 0.005), (0.2, 0.01)
    graph = _directed((b, a), (a, out), (out, far), (far, back), (back, b))
    search = AstarMaritime(graph, corridor_buffer_nm=5.0)

    route = search.compute_route_maritime(Point(a), Point(b))

    assert list(route.coords) == [a, a, out, far, back, b, b]  # start and end points are added
    assert search.get_maritime_metrics()["pass_used"] == "pass2"


def test_smoothed_route_is_none_without_a_permitted_path():
    a, b = (0.0, 0.0), (0.0, 0.01)

    assert AstarMaritimeSmooth(_directed((b, a))).compute_route_maritime_smooth(Point(a), Point(b)) is None


def test_undirected_graph_gives_the_networkx_result(goldengate_graph, goldengate_routes):
    graph = nx.Graph(goldengate_graph)
    search = AstarMaritime(graph)
    points = goldengate_routes["pass2"]["coords"][::50]

    for start, end in itertools.permutations(points, 2):
        path = search._pass1_astar_rx(start, end, WEIGHT, refresh=False)
        expected = nx.astar_path(graph, start, end, heuristic=search._heuristic, weight=WEIGHT)
        assert _cost(graph, path) == pytest.approx(_cost(graph, expected), rel=1e-9), (start, end)


@pytest.mark.parametrize(
    "start, end",
    [
        # Before the fix these routes cost 15.0, 1.07 and 1.05 times the cheapest path.
        ((-122.4247963496295, 37.82446091303614), (-122.44408029743086, 37.81955402524997)),
        ((-122.42285291634263, 37.817065752662764), (-122.46309614936452, 37.84392115132976)),
        ((-122.4853944294289, 37.82231983555732), (-122.44999495534073, 37.826186240340185)),
    ],
)
def test_narrow_corridor_contains_the_cheapest_route(goldengate_graph, start, end):
    search = AstarMaritime(goldengate_graph, corridor_buffer_nm=0.5, include_tss=False)

    route = search.compute_route_maritime(Point(start), Point(end))

    cheapest = nx.dijkstra_path_length(goldengate_graph, start, end, weight=WEIGHT)
    assert _cost(goldengate_graph, list(route.coords)[1:-1]) == pytest.approx(cheapest, rel=1e-9)
