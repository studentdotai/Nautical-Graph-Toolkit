# Review Brief: [STORY-105] Respect one-way edges when searching for a route

## Summary
- **Defect**: the fast first search pass (Pass 1) treated the directed graph as undirected. `AstarMaritime` and `AstarMaritimeSmooth` could then return a route against a one-way edge, if no permitted path existed or the permitted detour lay outside the corridor.
- **Fix**: one line in `_build_rx_graph`, plus its docstring. Nothing else in `src/` changed.
- **Your baseline route (San Francisco Arrival to SF Pilot)**: Pass 1 used 16 edges against the lane direction before the fix and uses none now. The final route with your 18 NM corridor is unchanged.
- **Other routes**: from SF Pilot, routes with corridors of 5 NM or less become cheaper. Of 150 Golden Gate routes, none changes with default settings. With a 0.5 NM corridor 55 change, and all become the cheapest route.
- **Speed**: no measurable change.

| Change | File |
| :--- | :--- |
| Fix | `src/nautical_graph_toolkit/core/pathfinding_lite.py` |
| 71 ported tests (2 failed before the fix) | `tests/core/test_pathfinding_snapshot.py`, `tests/core/test_forced_route_and_mask_snapshot.py` |
| 6 new direction tests (5 failed before the fix) | `tests/core/test_route_direction.py` |
| Baseline comparison and its 5 tests | `scripts/compare_route_baseline.py`, `tests/core/test_compare_route_baseline.py` |
| Test guide | `tests/TESTS_GUIDE.md` |

## Auditor Verdicts (round 1, fingerprint `acb19f49ab129928`)

| Check | Result |
| :--- | :--- |
| `verify-gate` (`ruff` + `pytest tests/core tests/utils`) | PASS: 883 passed in 103 s (limit 300 s) |
| `auditor-code-spec` (opus) | PASS, no findings |

The auditor repeated the baseline comparison with the old and the new code and got the same values. Of its notes, two led to clearer wording in the card after the audit: how the random pairs are chosen, and what "against the lane direction" means. One is left open: `compare_route_baseline.py` ends with a traceback instead of a clear message if a file exists but lacks an expected layer or column. The exit code is still 1.

## Assumptions Made
- **PostGIS was not used.** The comparison reads the files your run exported.
- **Smoothing was not replayed on the baseline.** It starts from the Pass 2 path, which is unchanged at 18 NM.
- **Neither real graph has true one-way edges.** Those cases are tested on made-up graphs and on a graph with edges removed.
- **The comparison script was added** to repeat your baseline for later cards. The backlog does not list it.

## For the Human
1. `pathfinding_lite.py`, `_build_rx_graph`: the fix.
2. `test_route_direction.py`: the first two tests show the routes against a one-way edge.
3. **Keep the baseline folder** `output/workflow_fine_pg_v2_20_20261221_130546`. It is not in git.
4. **Left out, for you to decide on as possible new stories**:
   - Pass 1 mixes units: edge weights in degrees, distance estimate in nautical miles. It therefore mostly heads straight for the destination.
   - Smoothing shortcuts do not check lane direction.
   - A `scout_path` supplied by the caller can be returned unchecked.
