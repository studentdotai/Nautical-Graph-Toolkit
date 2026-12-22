# Review brief: [STORY-110] Weigh a graph without closing other database sessions

## Summary
- Starting the weights workflow on PostGIS no longer closes other database sessions. `--dry-run` did this too, and no longer does.
- If a session blocks the tables of this graph, the workflow names it and stops with exit code 1, before it changes anything.
- The new option `--close-blocking-sessions` closes only those sessions.
- The health check looks at the target graph in the configured schema, and runs after the lock check. Before, it always looked at the schema `graph`.
- Two runs at the same time, from one source graph to two target graphs, both finished with equal weights. They ran every weighting step and the export, without pathfinding.

## Auditor verdicts

| Lens | Round 1 | Round 2 |
| :--- | :--- | :--- |
| Code and spec | CHANGES: one finding, fixed | PASS, no findings |

Gate: PASS, round 2, fingerprint `838adc1f855ff977`, 482 unit tests. The 14 PostGIS tests also pass, but the auditor did not run them, because they use the real database.

The finding of round 1: a lock was missed if a graph or schema name had uppercase letters.

## Assumptions Made
- The check happens once, at the start. If another session locks the tables later, the workflow waits for it.
- A session that only reads the target graph also blocks, because the workflow replaces those tables. A session that reads the source graph does not.
- The refusal to close another user's session is tested with a simulated error, not with a second database user.
- The two parallel runs were made before the fix for uppercase names. That fix does not change lowercase names.

## For the Human
Look at:
1. `_BLOCKING_SESSIONS_SQL` and `_check_database` in `scripts/maritime_weights_workflow.py`: which sessions count as blocking, and the order of the steps.
2. Troubleshooting entry 3 in `documentation/user-guides/workflow-weights-guide.md`: the text that users will read.

Behaviour change: anyone who relied on the workflow to clear forgotten sessions now has to add `--close-blocking-sessions`.

Open points from the last audit, none blocking:
- With uppercase letters in both the schema and the graph name, the check could also report a table that the workflow does not write. Such a table is very unlikely to exist.
- The PostGIS test for uppercase letters covers the graph name; the schema name is covered by a unit test.
