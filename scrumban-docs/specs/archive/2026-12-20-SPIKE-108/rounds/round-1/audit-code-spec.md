VERDICT: CHANGES
CODE_FINGERPRINT: cc01c3080cc12143

## Summary
- The main result holds. `check_recipe.py results` passes: both backends have 12,461 nodes and 48,516 edges (97,032 weighted) with the same numbers, under the names in `config/test_config.yml`.
- Working data is unchanged: 114 tables and 47 charts in `enc_west`, the checksums match the baseline, there is no `graph` schema, and only the three tagged `_test` schemas exist.
- Confirmed from files, logs and source: cause 1 of the 0.3% question, cause 2, the 154 zone edges, the 15,406 bearings, sizes, times, the fixed `graph.` schema in the buffer tests, and the problems behind STORY-110, 111 and 112.
- Changes needed: the build script can stop without any message, although `recipe.md` says it names the log. Three statements about backend differences are wrong or missing, and one of them hides a product defect that has no story.
- Not run, because of the safety limits: the recipe itself, `prepare` and the integration tests. Q4 (repeat runs) was judged from the logs, which show four PostGIS graph runs with the same counts.

## Findings
1. scrumban-docs/specs/changes/SPIKE-108/recipe/build_test_graphs.sh:27 [blocking] The script stops silently when the undirected graph step fails. With `set -e`, a non-zero exit of the workflow ends the script before the check on line 29, and the output is only in `graph.log`. Lines 65-66 have the same problem: a failing `compare_weights.py`, or a `grep` without a match, ends the script without a message, skips the clean-up on line 68, and fails the run although the step is "for information". Reproduced with stub programs outside the repository: exit 1, and no log named in either case. This contradicts `recipe.md:39` ("If a step fails, the script names the log"). Fix: add `|| { echo "Failed; see <log>" >&2; exit 1; }` to line 27, and either the same or a non-fatal message to lines 65-66.
2. scrumban-docs/specs/changes/SPIKE-108/recipe.md:73 [blocking] "`ft_sounding_point` | 16 | Up to 0.3 m" is wrong. Only 2 of the 16 edges differ by 0.3 m (3.0 and 2.7). In the other 14, one backend has a depth and the other has none: 8 have 34.1 only in GeoPackage; 6 have a value only in PostGIS (150.2, 4.5 or 2.7, two edges each). A numeric tolerance in STORY-108 would not cover this. Fix: state both groups in `recipe.md` and in the STORY-108 entry.
3. scrumban-docs/specs/changes/SPIKE-108/recipe.md:67 [blocking] A difference is missing from the table. In both weighted PostGIS graphs, `source_id` and `target_id` are NULL on all 48,516 reverse edges (id 48517 to 97032); the GeoPackage copies have them on every edge. Cause: the reverse `INSERT` in `convert_to_directed_postgis` (`src/nautical_graph_toolkit/core/graph.py:3022` and `:3039`) leaves out both columns. `compare_graphs.py:358` hides it by reporting "values identical". The card promises a story for each defect found. Fix: add the difference to `recipe.md` and the STORY-108 entry, write a backlog story for the defect, and add the misleading message to STORY-112.
4. scrumban-docs/specs/changes/SPIKE-108/recipe.md:84 [blocking] Cause 3 gives the wrong reason for 12,620 and 12,461 nodes. I rebuilt the grid on the area stored in `ngt_source_grid_test`. Shifting the start row by 0.00005 degrees changes the count by at most 4 (12,619 to 12,623). PostGIS lacks 162 points, and all of them are in one column, x = -122.71333, exactly on a vertical edge of the area. This is the rounding effect of cause 2, here on a different edge. Fix: name the edge column as the cause of the gap and the shifted row as a minor effect. Widen cause 2, which names only the eastern edge.

## Notes
- `recipe.md:82`: "Above 50,000 possible points it fills 16 regions" is true only from 450,000 points. Below that it is 4 regions (under 200,000) or 9 (`s57_data.py:4278`).
- `recipe.md:82`, "explains most of it", is correct. On the same PostGIS area, one grid gives 371,878 nodes and 16 regions give 372,893, so splitting adds 1,015 of the 1,044 nodes.
- `recipe.md:76`: "All its other checks pass" is not exact; `dtypes` reports `WARN`.
- `prepare` overwrites `baseline.json`. If a failed run had changed `enc_west`, the next run would record the changed state as correct. Consider keeping the old baseline until `results` has passed.
- `prerequisites` does not check which charts `data/enc_west.gpkg` contains. When some charts are missing, it names them but does not say where to get them.
- `sessions` and `results` end with a traceback instead of a `PROBLEM` line when the database cannot be reached. The exit code is still 1.
- The integration test result (log time 00:23) comes from before the last three graph runs (00:24, 00:29 and 00:36). Say so in `recipe.md`, or repeat the tests when nobody else uses the database.
- The workflows also write logs to `scripts/logs/` (git-ignored), not only to `output/test_graphs/logs/`.
- `check_recipe.py` has no automated tests. That is acceptable for a spike script in the card folder; STORY-108 should add them when it moves the script into the project.
