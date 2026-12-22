# Technical Design: [STORY-105]

## 1. Interface Contract (locked before parallel work starts)
No public function, parameter or return type changes.

**`AstarMaritime._build_rx_graph`** (`pathfinding_lite.py:416`)

| `self.graph` | Copy used by Pass 1 today | After |
| :--- | :--- | :--- |
| Directed (`nx.DiGraph`) | `rx.PyGraph` | `rx.PyDiGraph` |
| Undirected (`nx.Graph`) | `rx.PyGraph` | `rx.PyGraph` |

- The change is `rx.PyDiGraph() if self.graph.is_directed() else rx.PyGraph()`, plus the docstring. Nothing else in `src/` changes.
- `AstarMaritimeSmooth`, `Route.base_route`, `Route.detailed_route` and `Route.forced_route` use this function through `AstarMaritime` and need no change.

**Behaviour callers can notice**
- `compute_route_maritime` and `compute_route_maritime_smooth` return `None` in cases where they returned a route against a one-way edge. `None` for "no path" is already documented, and `base_route` and `forced_route` already handle it.
- `rx.astar_shortest_path` raises `rx.NoPathFound` for both graph types, and `_NO_PATH_EXC` already catches it.

## 2. Data, Security & Failure Notes
- **Trust boundary**: none. The change reads a graph already in memory. No file, database or network is used.
- **Failure**: if no permitted path exists, the existing warning "Pass 1: No path found in graph." is logged and `None` is returned.
- **Speed**: the copy has the same number of nodes and edges. No slowdown is expected; task 3.3 measures it.
- **Telemetry**: not applicable; this library collects none.

**Tests**
- The two test files are ported unchanged. If one needs an edit, the reason is recorded in `tasks.md`.
- New tests in `test_route_direction.py`:

| Test | Graph | Expected | Today |
| :--- | :--- | :--- | :--- |
| Direct edge is one-way against me; detour outside the corridor | 5 nodes, made up | The detour | Fails: returns the direct edge |
| No permitted path, with `AstarMaritimeSmooth` | 2 nodes, made up | `None` | Expected to fail |
| Undirected graph: `rustworkx` and `networkx` find paths of equal cost | Undirected copy of the Golden Gate graph | Equal | Passes; protects against a regression |
| Narrow corridor (0.5 NM) gives the cheapest route | Golden Gate graph, a few pairs that differ today | Cost equals `nx.dijkstra_path` | Fails |

- The expected routes of the made-up graphs are worked out by hand. The expected costs come from `networkx`, not from this project's code.
- The undirected copy is not compared with the recorded routes, because it keeps only one weight for each pair of opposite edges.

**Baseline route comparison: `scripts/compare_route_baseline.py --run-dir DIR`**
- Reads a finished workflow folder: the weighted graph and the paths in `debug_pathfinding.gpkg`. Files are opened read-only, and PostGIS is not used.
- Calculates Pass 1 and Pass 2 in both directions with corridors of 18, 5, 2 and 0.5 NM. For each it prints the cost, the length, the number of edges per lane direction (`dir_band_name`), and whether the path equals the recorded one and the cheapest one.
- Exit code 0 if the final route equals the recorded one; 1 if it differs or a file is missing, with the reason.
- It tests the code of the checkout it runs in, so "before" and "after" are two runs.
- One run for both directions takes about 50 s.
- `tests/core/test_compare_route_baseline.py` tests it on a made-up run: same route, different route, missing file, inputs unchanged.

| Baseline | Value |
| :--- | :--- |
| Folder | `output/workflow_fine_pg_v2_20_20261221_130546` |
| From / to | -122.400, 37.805 / -122.780, 37.006 |
| Settings | `AstarMaritimeSmooth`, 18 NM corridor, traffic lanes added, `rustworkx` |
| Logged result | Pass 1: 279 nodes, 59.63 NM. Pass 2: 306 nodes, 63.79 NM, cost 3.9972. Smoothed: 62.09 NM |
| Route covers | Traffic lanes (`ft_trafic` 3 and 4), lane directions, depths, distance zones, one vertical clearance. No blocked edges |
| SHA-256 of `fine_graph_wt_pg_v2_20.gpkg` | `9c5a43e43eff8585843de7fcc405ee7a485baebd0e0c7168a0395c0dc9f93da2` |
| SHA-256 of `debug_pathfinding.gpkg` | `c30a02a63fd7a890ca2ab5b14b84d6bee17aab079952979307a978aeb8ac0ad8` |

The folder is about 0.8 GB and is not in git, so this is a local check and not part of the unit tests. It must not be deleted while cards use it as the baseline.

**Golden Gate comparison (repeatable)**
- Pairs: every 25th point of the recorded `pass2` route plus its last point, in both directions (90 pairs), and 60 random pairs: `nodes = sorted(n for n in g if g.degree(n)); random.seed(105); [random.sample(nodes, 2) for _ in range(60)]`. The figures describe this sample; other pairs give other extremes.
- Settings: default (5 NM corridor), and 0.5 NM without added traffic lanes.
- Recorded for each version: cost of the Pass 1 path and of the final route compared with `nx.dijkstra_path_length`, and how many final routes differ.

## 3. Verification Command
`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

This is the board's quality check, and it covers the whole card. The limit is 300 s when the tests run one after another. The 71 ported tests took about 34 s with 4 workers, so task 3.4 checks the total time.
