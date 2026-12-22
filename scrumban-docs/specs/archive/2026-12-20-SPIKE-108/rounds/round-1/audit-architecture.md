VERDICT: PASS
CODE_FINGERPRINT: cc01c3080cc12143

## Summary
- **Working data**: the recipe drops only schemas that end in `_test` and carry its own comment; anything else stops it before a write. `enc_west` has 0 updates and 0 deletes in the PostgreSQL statistics, `results` reports it and `data/enc_west.gpkg` unchanged, and there is no `graph` schema. The session check uses the same filter as `terminate_all_backends()`; the remaining race is documented.
- **Use by STORY-108**: `results` passes with equal counts (12,461 nodes; 48,516 and 97,032 edges). File and table names match this project's `config/test_config.yml`, which the Reference Tree fixtures read (see note 5). Once `graph_schema` is set to `ngt_source_graph_test`, `_pg_safety.py` refuses it as a test target. The recipe's comment differs from `ngt-pytest`, so test cleanup cannot drop any of the three schemas.
- **After archiving**: a copy of `recipe/` in an `archive/<date>-SPIKE-108/` folder still found its project folder and settings. No path in the scripts depends on the card's location.
- **The 0.3% difference**: the main cause is confirmed. I compared the STORY-101 graphs region by region: the differences add up to exactly 1,044 nodes. The surplus rows and columns at the region borders predict about 1,021.
- **New stories**: the code references and main claims of STORY-110, STORY-111 and STORY-112 are correct, and the stories are separate from each other. Notes 2 and 8 suggest corrections.

Not tested: I did not run the build, the PostGIS workflows or the integration tests, as instructed. Evidence for repeated runs comes from the logs and the delivered graphs.

## Findings
None.

## Notes
Non-blocking, most useful first.

1. **A rerun replaces the baseline** (`recipe/check_recipe.py:174-178`). `prepare` records the current state as the new baseline every time. If a failed run had changed `enc_west`, the rerun would accept the changed state and `results` would report OK. No step is known to write there. Suggested fix, at the latest when STORY-108 moves the recipe: compare with an existing baseline first, and stop on a difference unless the user accepts it.
2. **Columns are shifted too** (`recipe.md`, cause 1; STORY-111 in the backlog). Both texts mention only four row positions. The PostGIS graph also has four column positions. 179,201 nodes are off the common rows; the stated 312,005 counts nodes off the rows or the columns. Correct both texts, so that STORY-111 does not fix only the rows. Its first scenario would catch that.
3. **One question from the proposal is not answered in `recipe.md`**: the areas of 1,009,125 and 977,218 possible points. The two logs use different formulas, and the areas also differ: 25.15 square degrees in several parts for GeoPackage, 24.45 in one part for PostGIS. GeoPackage first had 372,519 nodes and dropped 670 when it kept the largest connected part. Only 14 PostGIS nodes have no GeoPackage node nearby, so this does not explain the 0.3%.
4. **A failed run leaves no complete set.** `prepare` drops the delivered PostGIS graphs before the new build, and the undirected GeoPackage is replaced before the weighted ones. `recipe.md` should say that the graphs are unusable until a rerun succeeds.
5. **Additions for STORY-108**:
   - The Reference Tree versions of the two buffer tests already use the configured schema. The part still to fix is that they ignore a failed PostGIS query.
   - Keep the `compare` names in `config/test_config.yml`. The Reference Tree's own file has other names there, without `_v22w` and `_v22o`.
   - In the undirected GeoPackage, the edge column `id` is one lower than `fid`; PostGIS `id` equals `fid`. I found no Reference Tree test that joins the undirected graphs on `id`. The directed graphs agree on `id`.
6. **Two schemas are protected only by their comment.** If STORY-108 sets only `graph_schema`, the names `ngt_source_grid_test` and `ngt_source_routes_test` still pass `validate_test_schema()`. The Reference Tree's `production_schema_guard` would not watch them either. They cannot be dropped, but a stray write would go unnoticed. Suggestion: set `postgis.grid_schema` to the first name and add `postgis.route_schema` with the second.
7. **Settings copy**: `recipe/workflow_config.yml` copies all 406 lines of `config/workflow_config.yml` and will drift from it. When STORY-108 moves the recipe, consider keeping only the changed values.
8. **Planning**: STORY-110 to STORY-112 have no requirement, rank or release. The PRD limits this work to a port (line 94), so the product owner should decide where they belong. STORY-110 could also cover the fixed schema name `graph` in the health check (`scripts/maritime_weights_workflow.py:411`).
9. **ADR**: none needed for this card. STORY-111 changes node positions in large PostGIS graphs, so consider a short record there.
