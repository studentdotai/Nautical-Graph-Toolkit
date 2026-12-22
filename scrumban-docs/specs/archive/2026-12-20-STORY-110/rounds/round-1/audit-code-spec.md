VERDICT: CHANGES
CODE_FINGERPRINT: ffd1556d43770cfc

## Summary
- Audited the diff `dev...HEAD`, the spec delta, the design, the library steps that the workflow calls, and the logs of the manual runs. Unit tests: 478 passed; `ruff` is clean. The PostGIS tests were read but not run, as instructed.
- The main change is correct: the workflow no longer calls `terminate_all_backends()`, closes nothing without the option, reports a refusal, checks again after closing, and runs the health check last and only on the target graph.
- One blocking gap: the lock check compares names exactly as typed, but the workflow converts them to lowercase before it writes. With an uppercase letter in the target graph or schema name, the check finds no blocker, and the workflow then waits without a message.
- The fix is small: use the same lowercase names in the lock check and the health check, and add a test.

## Findings
1. scripts/maritime_weights_workflow.py:591-599 (and the health check at :658-660) [blocking] **The lock check misses the real tables if a name contains uppercase letters.**
   - **Cause**: `_find_blocking_sessions()` passes `target_graph`, `source_graph` and `database.graph_schema` unchanged to an exact comparison. The steps that write use `BaseGraph._validate_identifier()` (`src/nautical_graph_toolkit/core/graph.py:692`), which accepts uppercase letters and converts them to lowercase with a warning.
   - **Evidence**: with schema `My_Graphs` and target `H3_Graph_WT`, the check looks for `My_Graphs` / `H3_Graph_WT_edges`, while the workflow writes `my_graphs` / `h3_graph_wt_edges`. Shown by calling both functions with a simulated database connection; not run against PostGIS.
   - **Effect**: a session that locks the target table is not reported. The workflow continues and waits at `DROP TABLE` (step 1) or at the first `ALTER TABLE` / `UPDATE`. This breaks the scenarios "A session blocks the graph tables" and "A table is locked exclusively", and `--close-blocking-sessions` and `--dry-run` also report nothing. No unrelated session is closed.
   - **Reachable**: enrichment uses the name as typed, so a default run with such a target name fails at step 2, but only after step 1 has waited for or replaced the lowercase tables. With `--skip-directed --skip-enrichment`, which the guide recommends for repeated weighting (`documentation/user-guides/workflow-weights-guide.md:460-466`), the static, directional, dynamic and export steps all convert the name, so from reading the code such a run works today.
   - **Fix**: convert the schema and both graph names with the same rule (`BaseGraph._validate_identifier`, or `.lower()`) once, and use the result in the lock check and in the health check pattern. Add a unit test that checks the names passed to the query for a mixed-case graph and schema. Rejecting such names with a clear message before the check would also close the gap.

## Notes
Optional, none of these blocks the card.

1. tests/core/test_weights_workflow_sessions.py:40: this guard cannot catch the old fault. The fixture skips the constructor, where the old call was, and `run()` would catch the `AssertionError`. If the call came back in `_initialize_postgis()`, only the PostGIS tests would notice, and the board's quality check does not run them. A unit test that calls `_initialize_postgis()` with a replaced `ENCDataFactory` and asserts that `terminate_all_backends` was not called would close this.
2. tasks.md, task 1.1: it lists unit tests for "the hidden query text", but no unit test covers it. Only the PostGIS test does (tests/core_integ/test_weights_workflow_sessions_postgis.py:142-154). Add one or correct the task.
3. tasks.md, Results: the log `scripts/logs/maritime_weights_20261220_181537.log` supports two parallel runs of about 40 seconds with 12,461 nodes and 97,032 edges each. It shows no pathfinding step, so "two complete workflows" should say that pathfinding was skipped. The logs also support the two command line rows, except the exit codes, which they do not record. I could not check from the files that all final weights are equal, that other schemas are unchanged, or how many tests failed on the original script.
4. scripts/maritime_weights_workflow.py:117-132: locks of prepared transactions have no process number, so the join with `pg_stat_activity` drops them and the workflow would wait. This is rare, because PostgreSQL disables prepared transactions by default. One line under "Out of Scope" is enough.
5. tests/core_integ/test_weights_workflow_sessions_postgis.py: no test covers a session that only waits for a lock, although the design names that case. The query does include it, because it does not filter on `granted`.
6. The two new test files have no AGPL header, which `dev/rules-local/CODE_STANDARDS.md` asks for. Many existing test files have none either.
