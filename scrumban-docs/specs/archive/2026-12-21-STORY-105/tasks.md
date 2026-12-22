# Implementation Tasks: [STORY-105]

## 1. Failing tests first
- [x] 1.1 Port `test_pathfinding_snapshot.py` and `test_forced_route_and_mask_snapshot.py` (71 tests). Record that exactly 2 fail: `test_maritime_no_directed_path_returns_none` and `test_scout_path_respects_edge_direction_and_directional_weights`
- [x] 1.2 Add the 4 tests from `design.md` in `test_route_direction.py`. Record which fail; the undirected test must pass

## 2. Fix
- [x] 2.1 Change `_build_rx_graph` and its docstring. All tests from step 1 pass

## 3. Checks
- [x] 3.1 Add `compare_route_baseline.py` and run it before and after the fix. Before: both paths equal the recorded ones. After: no edge against the lane direction in Pass 1, and the 18 NM route is unchanged
- [x] 3.2 Repeat the Golden Gate comparison from `design.md` for all 150 pairs, before and after the fix. Record the numbers here and explain every changed route; none may be more expensive
- [x] 3.3 Measure Pass 1 and the graph copy before and after on the baseline graph. Record any slowdown
- [x] 3.4 Time the full quality check. If it takes more than about 200 s of the 300 s limit, make the slowest ported test cheaper without losing its check
- [x] 3.5 Confirm that `git diff dev -- src` shows only `_build_rx_graph`
- [x] 3.6 Make sure "What Changes" in `proposal.md` matches the final result, because the changelog is generated from it
- [x] 3.7 Run `verify-gate STORY-105` and fix every failure

## Results (2026-12-21)

| Check | Result |
| :--- | :--- |
| Ported tests before the fix | 2 of 71 fail, the two named in 1.1 |
| New direction tests before the fix | 5 of 6 fail; the undirected one passes, as intended |
| After the fix | All pass. One line of a ported file was edited: a comment named the wrong `conftest.py` |
| Baseline before the fix | Pass 1 and the 18 NM route equal the recorded paths; 16 edges against the lane direction in Pass 1 |
| Baseline after the fix | No edge against the lane direction in Pass 1; the 18 NM route is unchanged |
| Golden Gate, 150 pairs, default settings | No route changes |
| Golden Gate, 150 pairs, 0.5 NM corridor | 55 routes change; all become the cheapest route, none is more expensive |
| Full quality check, tests one after another | 101 s of the 300 s limit |
| Speed on the baseline graph (median of 7) | Graph copy 0.457 s before, 0.460 s after; search 0.038 s before, 0.037 s after |

**Why routes change**: before the fix, Pass 1 used the cheaper weight of two opposite edges in both directions. It could therefore choose a path whose real cost is up to 85 times the cheapest, and a narrow corridor around that path does not contain the cheapest route. This one cause explains the 55 Golden Gate routes and the changed routes from SF Pilot. A changed route can be longer in miles, because cost and not distance is minimised.
