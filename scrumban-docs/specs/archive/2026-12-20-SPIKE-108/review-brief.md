# Review brief: [SPIKE-108] Generate matching test graphs

## Summary
- One command builds a small graph near San Francisco, stores it in GeoPackage and PostGIS, and creates the weighted graphs that the integration tests expect. It takes about 6 minutes.
- Both backends have 12,461 nodes and 48,516 edges (97,032 in the weighted graphs), with the same numbers and geometry. Five complete runs gave the same counts.
- Working data is unchanged: the content of all 114 tables in `enc_west` and the file `data/enc_west.gpkg`. No `graph` schema was created.
- The 0.3% difference from STORY-101 is explained. PostGIS splits large areas into regions, and each region starts its own grid. Points exactly on an edge of the area add a small part.
- Five defects were found and written as backlog stories. Nothing under `src/`, `tests/`, `scripts/` or `config/` changed.

## Auditor verdicts

| Lens | Round 1 | Round 2 | Round 3 |
| :--- | :--- | :--- | :--- |
| Code and spec | CHANGES: four findings, all fixed | CHANGES: one finding, fixed | PASS, no findings |
| Architecture | PASS, no findings | CHANGES: one finding, fixed | PASS, no findings |

Gate: PASS, round 3, fingerprint `4f861d073bc9f5f9`. The auditors did not run the recipe or the integration tests, because these use the real database.

## Assumptions Made
- The final weights of 154 of 97,032 edges (0.16%) differ between the backends, and 16 edges have different depths. The causes were not examined.
- The recipe cannot protect a query that somebody starts just after it has checked for other sessions.
- 64 integration tests pass on the new graphs, but the two buffer test files do not compare anything with PostGIS. STORY-108 must fix that.

## For the Human
Look at:
1. `recipe.md`: the steps, the results and the known differences.
2. `prepare` in `recipe/check_recipe.py`: which schemas are dropped and created again.
3. STORY-108 and STORY-110 to STORY-114 in `scrumban-docs/backlog/PRD-2026-001-backlog.md`.

Decisions for you:
- **New stories**: in which release do STORY-110 to STORY-114 belong? They are not ranked and have no requirement, and the PRD limits this work to a port.
- **STORY-110 first?** `maritime_weights_workflow.py` closes every other active session in the database each time it starts.

Kept for STORY-108: the schemas `ngt_source_graph_test`, `ngt_source_grid_test` and `ngt_source_routes_test` (about 680 MB), and about 100 MB of graph files.

Open points from the last audit, none blocking:
- **STORY-108, test schemas**: the recipe stops if tests left their own schemas behind. Ignore schemas with the comment `ngt-pytest` when the script moves into the project.
- **STORY-108, scenario 3**: it protects the schema `graph`, but the graphs are now in `ngt_source_graph_test`. Correct the name.
- **STORY-108, weight differences**: of the 154 edges, 106 are in the 12 NM zone in GeoPackage and in no zone in PostGIS. `recipe.md` does not say this.
- **STORY-114**: GeoPackage graphs will no longer name their source layers by default. Check the exports in `weight_optimization.py:265` and `:354`, and add a changelog line.
- **`check_recipe.py`**: `results` ends with a Python error instead of a clear message when `data/enc_west.gpkg` is missing. It writes nothing.
