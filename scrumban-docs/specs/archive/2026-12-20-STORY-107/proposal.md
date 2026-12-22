---
story_id: STORY-107
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: medium
surfaces: [routing, data]
capabilities: [layer-classification]
base_branch: dev
git_branch: story/STORY-107
audit_round: 1
round_limit: 3
est_agent_min: 20
est_human_min: 15
started_at: 2026-12-20
rework_note: ""
---

# Proposal: [STORY-107] Classify every chart layer correctly

## Summary
- 23 of the 198 default layer classes are stored under lower-case names, so weighting never finds them. Bridge areas (`brgare`) and lock areas (`lokare`) are skipped. The fix makes all 198 reachable.
- Converting a GeoDataFrame to a plain table fails today if the table has rows and a `geometry` column. The fix makes it work again.
- The affected layers come from inland waterway charts. No default setting uses them and `enc_west.gpkg` has none of them, so weights change only for users who have such charts and add these layers to `static_layers`.
- A custom classification CSV with a risk multiplier or buffer that is `nan`, infinite or negative is rejected, with the row named. Today it loads without an error. Approved by the maintainer on 2026-12-20 (decision 6 in the backlog).

- **Parent PRD**: `PRD-2026-001` (`REQ-05`; CSV check approved on 2026-12-20, decision 6) | **Class of Service**: `standard` | **Complexity**: `medium`
- **Persona & JTBD**: As a Route Planner, when I run the graph workflow with inland layers, I want every default layer class to be found, so that bridge and lock areas are weighted as the hazards they are.

## Why
All three backends look a layer up by its upper-case name (`weights.py:5264`, `:6416`, `:7460` and `:9089`). 23 entries in `s57_classification.py` have lower-case names, so the lookup returns nothing and the layer is skipped.

Tested while preparing this card:

| Case | Today | With the fix |
| :--- | :--- | :--- |
| Edge through a bridge area (`brgare`), weighted in memory | Not changed | Blocking factor 100, the same as `BRIDGE` |
| Edge through a lock area (`lokare`), weighted in memory | Not changed | Penalty 30 |
| `get_cost_factor("BRGARE")` | 1.0 (neutral) | Infinite (impassable) |
| `gdf_to_df()` on a table with geometry | `AttributeError`: `geopandas` has no `points` | Plain table, with coordinates if every geometry is a point |
| CSV row with risk multiplier `nan`, `inf` or `-5` | Loaded; `nan` would give edges a `nan` weight | Rejected, naming the row |
| The 57 ported tests | 10 fail, 47 pass | All expected to pass |

## What Changes
- **ADDED**: none
- **MODIFIED**: every default layer class is found by its upper-case name; `gdf_to_df()` works on tables with geometry; learned multipliers for the 23 layers are accepted instead of skipped with a warning; a custom CSV must give finite, non-negative risk multipliers and buffers

## Out of Scope
- The classes and factors themselves. A bridge area gets the blocking factor 100, as `BRIDGE` does, which is below the threshold of 999 for a fully blocked edge.
- Adding any of the 23 layers to the default `static_layers`.
- `gdf_to_df()` keeps a geometry column that has a name other than `geometry`, as it does today.

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `layer-classification` (`scrumban-docs/specs/capabilities/layer-classification/spec.md`, new)
- **Files / Modules Owned**:
  - `src/nautical_graph_toolkit/utils/s57_classification.py` (keys of the default classes and `_load_from_csv` only)
  - `src/nautical_graph_toolkit/utils/misc_utils.py` (`gdf_to_df` and its import only)
  - `tests/utils/test_s57_classifier_extra.py` (new, ported)
  - `tests/utils/test_misc_utils.py` (new, ported)
  - `tests/core/test_layer_classification_weights.py` (new)
