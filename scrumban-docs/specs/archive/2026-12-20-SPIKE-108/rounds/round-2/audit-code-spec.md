VERDICT: CHANGES
CODE_FINGERPRINT: 990c8967f04085c1

## Summary
- All four findings of round 1 are closed. I checked them with stub runs of the build script and with read-only queries on the delivered graphs.
- `prerequisites`, `sessions` and `results` pass. Both backends have 12,461 nodes and 48,516 edges (97,032 weighted) with the same numbers. `enc_west` and `data/enc_west.gpkg` match the baseline, and there is no `graph` schema.
- The new baseline protection works. With a stubbed database, `prepare` stopped before any write when a table, an index or the chart file had changed, and went on with `--accept-changes`.
- One change is needed: comparing all shared columns showed another difference between the backends that `recipe.md` and the backlog do not mention. It comes from a product defect and neither comparison script reports it.
- Not run, because of the safety limits: the recipe, `prepare` on the real database, and the integration tests. Repeat runs were judged from the logs: all five graph runs saved to both backends have the same counts.

## Findings
1. scrumban-docs/specs/changes/SPIKE-108/recipe.md:79 [blocking] The column `wt_static_sources` differs in the `weights` graphs, and the table does not say so. Round 1 missed it too; it is the same kind of gap as round 1 finding 3.
   - **Data**: in `test_graph_directed_mem_v22w.gpkg` the column names the contributing layers on 23,718 of 97,032 edges (for example `{"static_bonus":{"prcare":[0.4,2]}}`). In PostGIS all 97,032 edges have only the three empty groups. The `weights_open` graphs do not have this column.
   - **Cause**: the workflow does not pass `include_sources` for static weights (`scripts/maritime_weights_workflow.py:713` and `:725`), so it is `False`. PostGIS respects that (`weights.py:7653`). The GeoPackage `mem` mode always creates the column (`weights.py:5145`), and `weight_calculator.py:643` fills it whenever it exists, without checking the option.
   - **Why it goes unnoticed**: `compare_graphs.py:614` compares only missing values in `_sources` columns, and `compare_weights.py:171` skips them.
   - **Fix**: add a row to the table and a point to the STORY-108 entry. Write a backlog story for the ignored option, or add it to a suitable existing story. Add the gap in `compare_graphs.py` to STORY-112.

## Notes
Round 1 findings:
- **1, silent stop: closed.** With stub programs, a failure of the graph step or of any of the four weighting steps names its log and exits with 1. Failures of `compare_graphs.py` or `compare_weights.py` do not stop the run.
- **2, depths: closed.** 8 edges have a depth only in GeoPackage, 6 only in PostGIS, and 2 have 3.0 and 2.7. The STORY-108 entry mentions the 14 but not the other 2; adding them would complete it.
- **3, `source_id` and `target_id`: closed.** They are empty on 48,516 edges in PostGIS. STORY-113 and the addition to STORY-112 are correct.
- **4, cause of 12,620 and 12,461 nodes: closed.** The delivered PostGIS graph has 56 nodes in the column x = -122.71333. The 218 for GeoPackage fits the 162 missing points I found in round 1; I did not rebuild that graph.

Non-blocking:
- `recipe.md:75`: "0" is correct for the shared columns. The two graphs also have different columns: 2 exist only with `weights` and 31 only with `weights_open`. Say "shared columns".
- `recipe.md:78`: the 15,406 edges are for `dir_edge_fwd`. `dir_diff` also differs, on 2,852 edges.
- `recipe.md:62`: when a weighting step fails, the steps running in parallel still finish before the script stops.
- `check_recipe.py:202`: `prepare` does not compare the list of schemas with the old baseline. If a failed run had created a `graph` schema, the next run would record it as normal. No step is known to do this.
- `check_recipe.py:110`: from reading the code, a damaged `data/enc_west.gpkg`, or one without a `dsid` table, ends in a traceback, because `sqlite3.Error` is not caught. The exit code is still 1.
- `check_recipe.py` still has no automated tests. That is acceptable for a spike; STORY-108 should add them when it moves the script.
