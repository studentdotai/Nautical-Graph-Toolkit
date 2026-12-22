VERDICT: CHANGES
CODE_FINGERPRINT: 990c8967f04085c1

## Summary
- **One change needed, text only**: STORY-112 and `recipe.md` say that no code writes `preference_score` and `hazard_score`. The smooth weights option does. Round 1 of this audit accepted the claim; that was wrong.
- **Record of protected data**: works as described. I ran `prepare` with a stub database. A changed table, missing table, changed index or changed chart file stops it before any SQL write and leaves the old record in place. `--accept-changes` records the new state, and the next normal run passes.
- **Current state**: `prerequisites`, `sessions` and `results` all report OK. Counts match (12,461 nodes; 48,516 and 97,032 edges). `enc_west` has 0 updates and 0 deletes in the PostgreSQL statistics, and there is no `graph` schema.
- **The 0.3% difference**: the corrected main cause holds. From the STORY-101 files I again get 312,005 nodes off the GeoPackage grid, with four row positions and four column positions. The code splits into 4, 9 or 16 regions, as stated. I did not recalculate the 371,878 nodes or the small-area figures.
- **Stories**: the problems in STORY-108, STORY-110, STORY-111 and STORY-113 match the code and data, and the stories do not overlap. STORY-113 is confirmed: both columns are empty on all 48,516 reverse edges.

Not run, as instructed: the build, `prepare` against the project, the PostGIS workflows and the integration tests.

## Findings
1. scrumban-docs/backlog/PRD-2026-001-backlog.md:536 and scrumban-docs/specs/changes/SPIKE-108/recipe.md:83 [blocking] STORY-112 gives the wrong cause: "No code writes them to a graph, so the script always reports failure." `recipe.md` repeats it: "`schema` always fails, because it expects two columns that no code writes."
   - **Evidence**: with `smooth_weights.enabled: true` (`src/nautical_graph_toolkit/data/graph_config.yml:100`, default `false`), the dynamic weights step writes both columns in all three paths: in memory (`weight_calculator.py:1614-1616`), GeoPackage SQL (`:1196-1211`) and PostGIS (`:1339-1356`). `weights.py:3384`, `:3881` and `:7936` call them with `store_scores=True`. `tests/core/test_weights.py:1387-1392` checks the in-memory columns, and the smooth tests pass.
   - **Risk**: the wrong cause invites removing the two names from `compare_graphs.py:78`. Graphs made with smooth weights would then lose this schema check, and no scenario would catch it.
   - **Fix**: in both files, say that the columns exist only with smooth weights, which are off by default and in this recipe, so the check fails for default graphs. In STORY-112, require the two columns only for smooth graphs, and add a scenario: given two smooth graphs, one without `hazard_score`, the schema check names the column and the exit code is 1.

## Notes
Non-blocking, most useful first.

1. **A new schema is accepted on a rerun.** `prepare` compares the charts with the old record, but not the list of schemas (`check_recipe.py:181-190`). If a failed run had created a `graph` schema, the rerun would record it as normal and `results` would report OK. I confirmed with the stub that `prepare` accepts it. No step is known to create one. Suggested fix: also compare the schema lists, leaving out the recipe's own three schemas.
2. **Two errors still end in a traceback** instead of a `PROBLEM` line: an empty or damaged `baseline.json` (`JSONDecodeError`), and a chart GeoPackage without a `dsid` table (`sqlite3.OperationalError`). `main()` catches neither type (`check_recipe.py:295`). In `prepare`, both happen before any write and the exit code is still 1, so this is safe, but `design.md` promises a named problem. Writing the record to a temporary file and renaming it would prevent a half-written one.
3. **`--accept-changes` also empties the recipe schemas**, because it runs the whole of `prepare`. `recipe.md` should say that the PostGIS graphs are gone until the next build. The other commands ignore the option silently.
4. **STORY-110**: could also cover the fixed schema name `graph` in the health check (`scripts/maritime_weights_workflow.py:411`), which checks the wrong schema for any other configuration.
5. **STORY-108**: `grid_schema` is now covered. `ngt_source_routes_test` is still protected only by its comment; a `route_schema` entry in `config/test_config.yml` would protect it too.
6. **ADR**: none needed for this card. STORY-111 changes node positions in large PostGIS graphs, so consider a short record there.
