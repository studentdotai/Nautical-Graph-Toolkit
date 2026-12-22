---
story_id: STORY-104
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: medium
surfaces: [backend, data]
capabilities: [chart-attributes]
base_branch: dev
git_branch: story/STORY-104
audit_round: 1
round_limit: 3
est_agent_min: 30
est_human_min: 25
started_at: 2026-12-20
rework_note: ""
---

# Proposal: [STORY-104] Keep chart attributes correct on pandas 3

## Summary
- List attributes stored as text are converted to lists on pandas 2 and 3, and missing values become empty lists.
- A graph that already has a clearance column stored as text can be enriched again. On pandas 3 this stops with a `TypeError` today.
- Text clearances are converted to numbers before the smallest is chosen. Today "10" is chosen over "9".
- The charts checked so far are not affected: GeoPackage, SpatiaLite and PostGIS all return real lists, and clearances are stored as numbers.

- **Parent PRD**: `PRD-2026-001` (`REQ-03`; clearance comparison approved on 2026-12-20, decision 4 in the backlog) | **Class of Service**: `standard` | **Complexity**: `medium`
- **Persona & JTBD**: As a Route Planner, when I load chart layers or enrich a graph, I want text attributes converted the same way on pandas 2 and 3, so that list and clearance values are never silently wrong.

## Why
pandas 3 stores text columns as `str` instead of `object`. Three checks look only for `object`: `s57_data.py:3127`, `weights.py:1084` and `weights.py:1220`.

Tested on pandas 3.1.2 while preparing this card:

| Case | Today |
| :--- | :--- |
| List attribute `["1","3"]` read as text, with a missing value | Stays text; the missing value stays `NaN` |
| Same column as `object`, with `NaN` as the missing value | The whole column is skipped with a warning |
| Existing clearance column stored as text, then enriched | Stops with `TypeError` |
| Two features on one edge with text clearances "9" and "10" | 10 is stored instead of 9 |
| Text clearances "10" and "#x" on one edge | The valid 10 is lost |

Two of these change the work planned in the backlog:
- **Accepting `str` is not enough for list attributes.** Missing values are then `NaN`, and the next check rejects the column because of them.
- **The wrong minimum does not depend on pandas 3.** Text is compared alphabetically on pandas 2 as well. It is included because backlog scenario 2 fails without it when features overlap, and a clearance that is too large is unsafe. The SQLite path already converts a single attribute before it compares features.

## What Changes
- **ADDED**: none
- **MODIFIED**: list attributes are parsed in `object` and text columns, and every kind of missing value becomes an empty list; enrichment in memory converts numeric attributes before it compares them

## Out of Scope
- The SQL enrichment paths. From reading the code, SQLite differs from the in-memory path for text: it reads "9 m" as 9 and text without a leading number as 0, where the in-memory path gives a missing value. It also combines two attributes of one feature, such as `verclr` and `vercsa`, before it converts them, so "10" is still chosen over "9" there. No stored clearance column in `enc_west.gpkg` is text, so this is only noted here.
- The same `object` check in the test helper `tests/core_integ/test_enc_factory.py:461`. STORY-108 replaces that file.
- Running the 2 `test_real_cell_header` cases of the ported `test_s57_logic.py`. They need the chart snapshots from STORY-103 and are skipped until then

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `chart-attributes` (`scrumban-docs/specs/capabilities/chart-attributes/spec.md`, new)
- **Files / Modules Owned**:
  - `src/nautical_graph_toolkit/core/s57_data.py` (`_unify_dataframe` only)
  - `src/nautical_graph_toolkit/core/weights.py` (`_enrich_edges_core_gdf` and `_enrich_depth_layers_batched` only)
  - `tests/core/test_s57_logic.py` (new, ported)
  - `tests/core/test_chart_attributes.py` (new)
  - `tests/core_integ/test_chart_attributes_postgis.py` (new)
