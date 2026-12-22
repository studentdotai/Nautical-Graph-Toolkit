---
story_id: STORY-105
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: medium
surfaces: [routing, tests]
capabilities: [route-search]
base_branch: dev
git_branch: story/STORY-105
audit_round: 1
round_limit: 3
est_agent_min: 25
est_human_min: 20
started_at: 2026-12-21
rework_note: ""
---

# Proposal: [STORY-105] Respect one-way edges when searching for a route

## Summary
- The fast first search pass ignores edge direction, so `AstarMaritime` and `AstarMaritimeSmooth` can return a route that runs against a one-way edge. This card makes that pass follow edge direction.
- The fix is one line in `_build_rx_graph`. The card adds 71 ported tests, 2 of which fail today, 4 new ones, and a script that repeats the baseline comparison.
- On the baseline route, San Francisco to SF Pilot, the first pass uses 16 edges against the lane direction today and none with the fix. The final route does not change.
- With narrower corridors, some routes change; all changed routes become cheaper.
- Undirected graphs give the same routes as before. Not covered: the shortcuts of the third (smoothing) pass, and first-pass paths supplied by the caller.

- **Parent PRD**: `PRD-2026-001` (`REQ-05`) | **Class of Service**: `standard` | **Complexity**: `medium`
- **Persona & JTBD**: As a Route Planner, when I calculate a route on a directed graph, I want the first search pass to follow edge direction, so that my route does not run against traffic lanes.

## Why
A maritime route is searched in two passes. Pass 1 finds a rough path on the whole graph. Pass 2 finds the cheapest route inside a corridor around that path. If Pass 2 finds nothing, the Pass 1 path is returned.

Pass 1 with `rustworkx` (the default) copies the directed graph into an undirected one. This has three effects:

| Effect today | Result |
| :--- | :--- |
| No permitted path exists | Pass 1 finds one against a one-way edge, and it is returned as the route |
| A permitted detour exists, but outside the corridor | The same: the route against the one-way edge is returned |
| Two opposite edges have different weights | Pass 1 uses the cheaper one for both directions, so the corridor can be in the wrong place |

Pass 2 and the `networkx` version of Pass 1 already follow edge direction.

Measured on 2026-12-21, without and with the one-line fix.

**Tests and the small Golden Gate graph**

| Check | Before | After |
| :--- | :--- | :--- |
| 71 ported tests | 2 fail | All pass |
| Other tests in `tests/core` and `tests/utils`, without `test_source_distribution.py` | Not run | All pass |
| Cost of the Pass 1 path compared with the cheapest path, 150 start and end pairs | Up to 85 times in this sample | Equal |
| Routes with default settings (5 NM corridor) | All 150 are the cheapest | The same 150 routes |
| Routes with a 0.5 NM corridor and no added traffic lanes | 55 cost more than the cheapest; the worst costs 15 times as much | All 150 are the cheapest |

**Baseline route: San Francisco Arrival to SF Pilot** (maintainer's PostGIS run of 2026-12-21 13:05; 115,757 nodes, 926,906 edges, draft 8.0 m)

The replay with the code before the fix gives the same Pass 1 and Pass 2 paths as that run, point for point.

| Direction and corridor | Before: cost | After: cost |
| :--- | :--- | :--- |
| To SF Pilot, Pass 1 | 20.08, with 16 edges against the lane direction | 9.73, with none |
| To SF Pilot, final route, 18 NM (used in the run) or 5 NM | 3.9972 (the cheapest) | The same route |
| To SF Pilot, final route, 2 NM / 0.5 NM | 8.0672 / 8.4667 | The same routes |
| From SF Pilot, Pass 1 | 11.38, with 1 edge against the lane direction | 10.08, with none |
| From SF Pilot, final route, 18 NM | 2.7588 (the cheapest) | The same route |
| From SF Pilot, final route, 5 NM | 2.8381 | 2.7611 |
| From SF Pilot, final route, 2 NM / 0.5 NM | 8.1972 / 8.7820 | 7.7085 / 8.3413 |

Final routes here are the result of Pass 2. Smoothing was not replayed; it starts from the Pass 2 path, which is unchanged at 18 NM.

"Against the lane direction" means the `opposite` band: more than 95 degrees from the lane direction. After the fix, Pass 1 to SF Pilot still has 4 edges that deviate by 60 to 85 degrees.

Limits of these comparisons:
- **Pass 1 stays a rough guess.** On the baseline graph it is not the cheapest path even with the fix. Edge weights there are in degrees, but the search estimates the remaining distance in nautical miles, so it mostly heads straight for the destination. The corridor must therefore stay wide enough.
- **Neither graph has true one-way edges.** Every edge has an opposite edge, and direction shows only in the weights. The first two effects are therefore tested on graphs with edges removed or on small made-up graphs.
- **The Golden Gate area is small.** A 5 NM corridor covers most of it, which hides differences. The baseline route closes this gap: with 5 NM, its return direction changes.

## What Changes
- **ADDED**: none
- **MODIFIED**: the first pass of `AstarMaritime` and `AstarMaritimeSmooth` follows edge direction and uses the weight of the direction travelled. If no permitted path exists, no route is returned instead of one against a one-way edge. Routes on directed graphs can change where the old corridor was in the wrong place

## Out of Scope
- The other differences between the two versions of `pathfinding_lite.py`: GeoPackage route export, the debug export that keeps old layers, and the check of the output format (`STORY-106`)
- **Smoothing shortcuts**: Pass 3 of `AstarMaritimeSmooth` replaces parts of the route with straight lines and does not check lane direction. The Reference Tree does the same
- **Supplied first-pass paths**: if a caller passes its own `scout_path` and Pass 2 finds nothing, that path is returned unchecked. `forced_route` is not affected, because it builds its path on the directed graph
- How opposite-direction edges are weighted
- The different units of edge weights and distance estimate in Pass 1. Correcting them could change routes and needs its own story

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `route-search` (`scrumban-docs/specs/capabilities/route-search/spec.md`, new)
- **Files / Modules Owned**:
  - `src/nautical_graph_toolkit/core/pathfinding_lite.py` (`_build_rx_graph` only; `STORY-106` changes the export functions in the same file and starts after this card)
  - `tests/core/test_pathfinding_snapshot.py`, `tests/core/test_forced_route_and_mask_snapshot.py` (new, ported)
  - `tests/core/test_route_direction.py` (new)
  - `scripts/compare_route_baseline.py`, `tests/core/test_compare_route_baseline.py` (new)
  - `tests/TESTS_GUIDE.md` (two table rows)
