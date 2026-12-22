---
story_id: STORY-106
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: medium
surfaces: [routing, files, tests]
capabilities: [route-export]
base_branch: dev
git_branch: story/STORY-106
audit_round: 1
round_limit: 3
est_agent_min: 15
est_human_min: 10
started_at: 2026-12-21
rework_note: ""
---

# Proposal: [STORY-106] Export a detailed route to GeoPackage

## Summary
- Exporting a detailed route to GeoPackage always fails for graphs loaded from a file: every edge has a `geom` attribute that GeoPackage cannot store. This card makes the export work.
- An unsupported format is refused instead of being reported as a success, and a repeated debug export no longer keeps layers from the previous one.
- The changes are in two functions of `pathfinding_lite.py`. The card adds 51 ported tests, 7 of which fail today, and 5 new ones.
- One deliberate difference from the Reference Tree: if the old debug file cannot be deleted, the export returns `False`. The Reference Tree raises an error there, and the calculated route would be lost.
- Not covered: a repeated detailed export can keep an old `smoothed_segments` layer (see Out of Scope).

- **Parent PRD**: `PRD-2026-001` (`REQ-05`) | **Class of Service**: `standard` | **Complexity**: `medium`
- **Persona & JTBD**: As a Route Planner, when I have calculated a route, I want to export its segments to GeoPackage, so that I can inspect the route and its edge values in QGIS.

## Why
Measured on 2026-12-21 with the code of `dev` and with the Reference Tree version of `pathfinding_lite.py`, on the recorded Golden Gate graph:

| Case | Today | With the Reference Tree version |
| :--- | :--- | :--- |
| 51 ported tests | 7 fail | All pass |
| Detailed route to GeoPackage | Returns `False`; no usable file | Edge and route layers can be read; also `smoothed_segments` for a smoothed route |
| Explicit format `parquet` | Returns `True` but writes nothing | Returns `False` |
| Debug export over an existing file | Layers that are not written again stay in the file | Only the new layers |
| Debug export over a file in a read-only folder | Returns `False` | **Raises an error** |

The last row would be a regression. `detailed_route` calls the debug export without catching errors, so a file that cannot be deleted would lose the finished route. This card returns `False` instead. The maintainer approved this difference from the Reference Tree on 2026-12-21.

Of the 38 edge attributes in the Golden Gate graph, only `geom` is a dictionary; all others are numbers or text. A smoothed route of 205 edges was exported with every attribute present.

## What Changes
- **ADDED**: none
- **MODIFIED**: a detailed route can be exported to GeoPackage. Lists and dictionaries are stored as JSON text, and the edge attribute `geom` is stored as `geom_json`. An unsupported format returns `False`, names the supported formats and writes nothing; this includes upper-case names such as `GPKG`, which returned `True` without writing a file. A debug export replaces the whole file, so no old layers remain; if the old file cannot be deleted, it returns `False` and the calculated route is kept

## Out of Scope
Found while preparing this card. All of these behave the same in the Reference Tree:
- **Old smoothing layer in the detailed export**: exporting a smoothed route and then an unsmoothed one to the same file keeps the old `smoothed_segments` layer. Replacing the whole file would also delete layers that a user saved there under another `layer_name`, so the maintainer decided on 2026-12-21 not to include it in this card
- `layer_name='route'`: the route layer replaces the edge layer, and the export still returns `True`
- Attributes that do not occur in the project's graphs: `geom` together with `geom_json`, `fid`, or names that differ only in upper and lower case make the export return `False`; NumPy arrays and sets are stored as text that is not JSON, and a NumPy integer inside a list becomes a string
- The workflow scripts ignore the result of the export and always print "Route saved"
- `save_route_to_file`, which already works and only gets tests

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `route-export` (`scrumban-docs/specs/capabilities/route-export/spec.md`, new)
- **Files / Modules Owned**:
  - `src/nautical_graph_toolkit/core/pathfinding_lite.py` (`export_debug_gpkg`, `save_detailed_route_to_file` and one import)
  - `tests/core/test_route_io_snapshot.py`, `tests/core/test_export_debug_gpkg_snapshot.py` (new, ported)
  - `tests/core/test_route_export.py` (new)
  - `tests/TESTS_GUIDE.md` (two table rows)
