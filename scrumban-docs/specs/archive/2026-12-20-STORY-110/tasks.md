# Implementation Tasks: [STORY-110]

## 1. Tests first
- [x] 1.1 Unit tests for the decision (continue, stop, close, dry run), the configured schema, the order of the steps and the hidden query text; show them failing
- [x] 1.2 PostGIS tests with real sessions in schemas from `pg_test_schema`; show them failing. Confirm that the health check waits when a table is locked exclusively

The PostGIS tests must never run the old start code against the shared database, because it closes other sessions. Show that failure with a replaced `terminate_all_backends()`.

## 2. Implementation
- [x] 2.1 Find blocking sessions with the rules in `design.md`
- [x] 2.2 Add `--close-blocking-sessions`; close only those sessions and check again
- [x] 2.3 Move the check and the health check into `run()`, use `database.graph_schema`, and remove the call to `terminate_all_backends()`

## 3. Proof
- [x] 3.1 Run the PostGIS tests; confirm that a query in another session finishes normally
- [x] 3.2 Run two complete workflows at the same time, from one source graph to two target graphs, in new schemas ending in `_test`; both finish. Remove the schemas afterwards
- [x] 3.3 Confirm that `enc_west` and the three `ngt_source_*_test` schemas are unchanged

## 4. Documentation and checks
- [x] 4.1 Add the option and a troubleshooting entry to `workflow-weights-guide.md`
- [x] 4.2 Run `verify-gate STORY-110` and fix every failure

## Results (2026-12-20)

| Check | Result |
| :--- | :--- |
| First tests on the original script, with `terminate_all_backends()` replaced | 12 of 12 unit tests and 11 of 12 PostGIS tests fail. The other one shows that the health check waits for a locked table |
| Tests added after audit round 1, before the fix | The 2 unit tests and 1 PostGIS test for uppercase names fail. The other 3 cover behaviour that was already correct |
| All tests on the final script | 16 unit tests and 14 PostGIS tests pass |
| Two workflows at the same time, all weighting steps and the export, without pathfinding; one source graph, two target graphs. Run before the fix for uppercase names, which does not change lowercase names | Both exit with 0 after about 40 seconds. Each has 12,461 nodes and 97,032 edges, and all final weights are equal |
| Command line with a session that locks the target graph | Default: names the session, exit code 1. `--dry-run --close-blocking-sessions`: names it, exit code 0. The session stays open both times |
| Other schemas, including `enc_west` and `ngt_source_*_test` | Unchanged: same schemas, same table files and no row written. `check_recipe.py results`: OK |

Found while testing: the health check measured every `_edges` table in the schema, so it would have waited for another run that had its own graph locked. It now measures only the target graph.

Found by audit round 1: the check compared names as typed, but most steps write to lowercase tables. A lock was missed if a name had uppercase letters.

Not tested: a database user without the right to close another user's session. A unit test covers the refusal with a simulated error.
