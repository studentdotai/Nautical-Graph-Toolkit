# Technical Design: [STORY-110]

## 1. Interface Contract (locked before parallel work starts)

**Command line**

| Option | Behaviour |
| :--- | :--- |
| none (default) | If a session blocks the graph tables, name it, stop with exit code 1 and change nothing |
| `--close-blocking-sessions` | Close only the sessions that block the graph tables, check again, then continue |
| `--dry-run` | Report blocking sessions as a warning, close nothing, exit code 0. This also applies together with `--close-blocking-sessions` |

With `--backend geopackage`, the new option has no effect and the workflow says so.

**Python**
- `MaritimeWeightsWorkflow(..., close_blocking_sessions=False)`.
- Private helpers in the script find and close the sessions. Nothing public is added under `src/`, because v0.1.6 has no new public API.

**Which sessions block**

| Tables | A session blocks if it |
| :--- | :--- |
| Target graph, `_nodes` and `_edges` (written) | holds or waits for any lock on them |
| Source graph, `_nodes` and `_edges` (read) | holds or waits for an `ACCESS EXCLUSIVE` lock on them |

- Names are checked as typed and in lowercase, because some steps of the library convert them to lowercase and others do not. The health check uses the lowercase names.
- If source and target are the same graph, the rule for written tables applies.
- Two runs that read the same source graph do not block each other.
- The workflow's own connection and background processes such as autovacuum are ignored. PostgreSQL cancels an autovacuum that is in the way.
- Tables that do not exist yet cannot be locked, so a first run passes.

**Order of steps in `run()`**
1. Validate the configuration (unchanged).
2. Find blocking sessions: continue, close or stop.
3. Run the health check on the target graph's edges in `database.graph_schema`. It must not measure other graphs, because it would wait for another run that has its own table locked. A dry run skips it if a session blocks the tables, because it could wait for the lock.
4. Stop here for a dry run; otherwise continue with the existing steps.

Steps 2 and 3 move out of `_initialize_postgis()`, because the graph names and command line options are not known there yet.

## 2. Data, Security & Failure Notes
- **What is shown**: process number, user, application, state, table and lock type. The text of the query is not shown or logged, because it can contain data or passwords.
- **Permissions**: PostgreSQL decides who may close a session. If it refuses, the workflow names the session, says that it could not be closed, and stops.
- **After closing**: the workflow checks again for up to 10 seconds. If a session still blocks the tables, it stops.
- **SQL**: schema and table names are passed as parameters.
- **If the check itself fails**: the workflow stops with the error. It never continues unchecked.
- **Behaviour change**: anyone who relied on the workflow to clear stale sessions now needs the option. The message names it, and the changelog lists the change.

**Telemetry**: not applicable; this library collects none.

## 3. Verification Command
`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

This is the board's quality check. It does not use PostGIS, so these are also needed, with the output recorded in the card:
- `pytest -m integration -p no:randomly tests/core_integ/test_weights_workflow_sessions_postgis.py`
- one manual test with two complete runs at the same time (task 3.2)
