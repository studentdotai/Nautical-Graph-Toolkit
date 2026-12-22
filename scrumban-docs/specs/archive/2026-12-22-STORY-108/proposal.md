---
story_id: STORY-108
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: medium
surfaces: [backend, database, infra]
capabilities: [test-safety, test-graphs, weights-workflow, chart-attributes]
base_branch: dev
git_branch: story/STORY-108
audit_round: 2
round_limit: 3
est_agent_min: 180
est_human_min: 45
started_at: 2026-12-21
rework_note: ""
---

# Proposal: [STORY-108] Check a release against real PostGIS

## Summary
- One documented command checks a release against real PostGIS and real charts: 281 integration tests, up from 141, of which 62 were switched off. The final full run had 277 of them (4 cases without a database were added during the audit) and took 37 minutes: 267 passed, 8 skipped because they do not apply to a variant, and 2 failed as expected (`STORY-116`).
- A PostGIS query that fails now makes the test fail. Today such tests leave PostGIS out and still pass.
- A check before and after each run shows that `enc_west`, `graph` and the other working schemas are unchanged, including their content.
- The recipe for the test graphs moves from the archive into the project and gets its own tests.
- The trial and the first full run found defects in the product. GeoPackage weighting in `sql` mode reports `-1` changed edges for every layer, although the weights are correct. `get_layer` cannot read layers without geometry, such as `dsid`, and leaves out six columns in SpatiaLite. This card fixes all three. The summary of `WeightsOpen` on PostGIS is also wrong; that is `STORY-116`.

- **Parent PRD**: `PRD-2026-001` (`REQ-04`) | **Class of Service**: `standard` | **Complexity**: `medium`
- **Persona & JTBD**: As a Maintainer, when I prepare a release, I want to run one documented command against PostGIS and real charts, so that I know the release works before I tag it.

## Why
No command can check a release against PostGIS today: five test files (62 tests) are switched off because they could replace real tables, the two chart conversion tests are manual scripts, and the buffer tests pass without comparing PostGIS because their SQL names the fixed schema `graph`, which does not contain the test graph.

The Reference Tree versions were tried on 2026-12-21 in a separate copy, with the test graphs from `SPIKE-108`:

| Reference Tree tests | Result in the trial |
| :--- | :--- |
| Directed graph (15), buffers (60), land buffers and bearing (20) | All pass; for the land buffer, ring and `Buffer` strategy tests, the output shows that PostGIS took part |
| Chart conversion to files (4) | All pass |
| Enrichment (13), directional weights (37) | All pass, after the copied tables got their indexes |
| Static weights (25) | 1 fails (row counts `-1`), 2 skip on purpose |
| Dynamic weights (63) | 11 pass, 2 skip, 22 fail, 28 errors. Two causes found, see below; a corrected version has not been run yet |
| Chart layers in three backends (1), made strict | 107 of 110 layers match |
| Import and update workflow for files (1) | Fails: 8 of 16 update checks |
| Our two existing PostGIS files (15) | All pass |
| Chart conversion into PostGIS (2) | Not run, because the tests remove an untagged schema |

The working data did not change: row counts and content checksums of all 161 tables in the working and recipe schemas are the same before and after. The trial did overload the database: nine parts ran at once, Docker Desktop has only 7.75 GB for all containers, and a PostgreSQL process was stopped. The database recovered by itself after 35 seconds. The release check therefore runs one test at a time by default.

The trial also showed what a plain port would get wrong:

| Finding | Effect | In this card |
| :--- | :--- | :--- |
| Buffer, ring and chart layer tests ignore a failed PostGIS query | The test passes without PostGIS | The test fails |
| `test_enc_factory` checks one layer by default, and with all layers it fails only if none matches | Failures stay hidden | Check all 110 layers; every layer must match |
| `get_layer` cannot read layers without geometry (`c_aggr`, `c_asso`, `dsid`). Checked with PostGIS and GeoPackage. This is a defect in the product | 107 of 110 layers match; these three raise an error | Fix in `s57_data.py` (decision 3) |
| Copied graph tables have no spatial index | One query ran for over 8 minutes; the recipe needs 4 s for the same step | Copy the indexes too |
| Chart conversion with `overwrite=True` recreates the schema without its tag | Cleanup refuses the schema and it stays in the database | Create the schema first and convert with `overwrite=False`; tried, the tag stays |
| The check of the working schemas compares only table names, and only in the schemas of the test configuration | Changed content, and new tables in `graph` or `grid`, are missed | Compare content in all configured schemas |
| Only 2 of the 6 update charts are in the test chart set | The update test fails | Use the charts that are in both sets |
| The dynamic weight tests leave out static weights, but `sql` and PostGIS need their columns | 28 errors and most of the failures. `mem` accepts missing columns, the other two do not | Apply static weights first, as the workflow does (decision 2) |
| They also expect `bonus_factor` to be at most 1, but it starts at `open_water_base_multiplier` (2.0), and deep water divides it by 1.5 | 2 failures | Use the configured value as the limit in the test |
| Python reports `-1` changed rows for an `UPDATE` that starts with `WITH` | The `sql` mode shows `-1` per layer and counts no layer as applied | Fix in `weights.py` (decision 1) |
| The recipe stops if any schema was added since its last run | It would refuse to run now, because `graph`, `grid` and `routes` have been created since | Compare the list of schemas only within one run |

## What Changes
- **ADDED**: the integration tests cover directional weights, dynamic weights and chart conversion, including PostGIS; `scripts/build_test_graphs.sh` creates the test graphs
- **MODIFIED**: static weighting of a GeoPackage in `sql` mode reports how many edges each layer changed, instead of `-1`, and counts the applied layers correctly. `get_layer` reads layers without geometry, such as `dsid`, from every backend, and can filter `dsid` by chart name. From SpatiaLite it now also returns the columns that hold lists of numbers, such as `mask` and `name_rcid`. Chart names given as a filter are never run as SQL in GeoPackage and SpatiaLite. The five integration test files that were switched off run again and write only to test schemas

## Decisions of the Maintainer (2026-12-21)
1. **Row counts `-1`**: fix them in this card, because a ported test needs it.
2. **Dynamic weights**: static weights are always applied first. Only a repeated run of the dynamic weights skips them, and then the graph already has them. The error in `sql` and PostGIS without these columns is therefore not a defect, and no story is needed. The tests follow this order.
3. **Layers without geometry**: they belong to the chart data and must be readable; `dsid`, for example, is needed to stamp features with their chart. Supported in this card.
4. **Lists of numbers in SpatiaLite**: `get_layer` left out six columns in 109 of 110 layers, although they are stored correctly. Fixed in this card.
5. **Summary of `WeightsOpen` on PostGIS**: it counts too many blocked edges and has no `max_penalty`; the edges themselves are right. Separate story (`STORY-116`); two tests are marked as known failures until then.

## Out of Scope
- `test_base_grid_cross_backend` (`STORY-204`), and the port and route tests in `tests/utils_integ` (`STORY-209`, `STORY-210`)
- Causes of the known small differences between the backends (`SPIKE-108`): 154 of 97,032 edges have another final weight, 16 another sounding depth. The tests keep the Reference Tree limit of 2%
- Waiting time of real chart updates in GeoPackage and SpatiaLite: the updater saves every small change separately, which took 5 to 12 minutes per step on this disk. No story yet
- The summary of `WeightsOpen` on PostGIS (`STORY-116`)
- `source_id` and `target_id` on reverse edges (`STORY-113`), layer names in `wt_static_sources` (`STORY-114`) and `compare_graphs.py` (`STORY-112`)
- Running the release check itself on `v0.1.6-rc1`, which is part of closing the sprint

## Capabilities & Disjoint File Ownership
- **Capabilities Affected**: `test-safety`, `test-graphs`, `weights-workflow`, `chart-attributes` (in `scrumban-docs/specs/capabilities/`)
- **Files / Modules Owned**:
  - `tests/core_integ/` (all files), `tests/conftest.py`, `tests/_pg_safety.py`
  - `tests/utils/test_suite_selection.py`, `tests/utils/test_pg_safety.py`, `tests/utils/test_check_test_graphs.py` (new)
  - `tests/core/test_static_weights_sql_counts.py` (new)
  - `scripts/build_test_graphs.sh`, `scripts/check_test_graphs.py`, `config/test_graphs_config.yml` (new, from the archived recipe)
  - `config/test_config.yml`
  - `tests/core/test_enc_factory_snapshot.py` (only a comment), `scrumban-docs/backlog/PRD-2026-001-backlog.md` and `PRD-2026-001-story-map.md` (only `STORY-116`)
  - `src/nautical_graph_toolkit/core/weights.py` (only the row counts of static weighting in `sql` mode)
  - `src/nautical_graph_toolkit/core/s57_data.py` (only `get_layer` and the standardising of its columns), `tests/core/test_layers_without_geometry.py` (new)
  - `tests/TESTS_GUIDE.md`, `.claude/skills/integration-tests/SKILL.md`, `documentation/notebooks/import_deeptest.ipynb` (file name in one import)
