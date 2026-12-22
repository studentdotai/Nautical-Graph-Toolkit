---
story_id: STORY-110
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: medium
surfaces: [backend, database]
capabilities: [weights-workflow]
base_branch: dev
git_branch: story/STORY-110
audit_round: 2
round_limit: 3
est_agent_min: 35
est_human_min: 20
started_at: 2026-12-20
rework_note: ""
---

# Proposal: [STORY-110] Weigh a graph without closing other database sessions

## Summary
- Starting the weights workflow on PostGIS no longer closes other database sessions.
- Before it changes anything, the workflow looks for sessions that hold locks on its own graph tables. If it finds one, it names the session and stops.
- A new option, `--close-blocking-sessions`, closes those sessions and no others.
- `--dry-run` also closes sessions today. It will only report them.
- The database health check looks at the target graph in the configured schema, instead of always at the schema `graph`.

- **Parent PRD**: `PRD-2026-001` (no requirement; addition approved on 2026-12-20, decision 3 in the backlog) | **Class of Service**: `standard` | **Complexity**: `medium`
- **Persona & JTBD**: As a Route Planner, when I start the weights workflow on a shared database, I want it to leave other sessions alone, so I can weigh a graph without stopping somebody's query or import.

## Why
`scripts/maritime_weights_workflow.py:408` calls `terminate_all_backends()` at every start with PostGIS. It closes every session in the database that is not idle, whether or not it has anything to do with the graph. In `SPIKE-108`, two runs started together and one closed the other. STORY-108 runs this workflow again, so this is fixed first.

Found while preparing this card:
- **Dry run**: the call is made while the workflow object is created, before `--dry-run` is checked. A dry run therefore closes sessions too.
- **Why the call cannot simply be deleted**: the health check that follows reads table sizes, and PostgreSQL needs a lock on each table for that. If another session holds a table exclusively, the health check waits without a message (confirmed by a test). The lock check must therefore come first, and the health check must measure only this graph.
- **Two runs at the same time**: every table the workflow writes has the target graph's name in it, so runs with different target graphs should not collide. Task 3.2 confirms it.

## What Changes
- **ADDED**: a check for sessions that block the graph tables, and the option `--close-blocking-sessions`
- **MODIFIED**: the weights workflow closes no session by default, also not with `--dry-run`; the health check runs after the lock check and looks only at the target graph in `database.graph_schema`

## Out of Scope
- `terminate_all_backends()` stays in the library unchanged. Only the workflow stops calling it.
- Locks that another session takes after the check. The workflow then waits for them, as PostgreSQL does by default.
- Locks on the chart tables, which the workflow only reads, and on the buffer zone tables.
- Locks of prepared transactions. They belong to no session, and PostgreSQL disables them by default.
- Graph names with uppercase letters in general. The check covers them, but feature enrichment does not find such tables; that was so before this card.
- The session check in the `SPIKE-108` recipe, which STORY-108 removes
- The interactive menu in `scripts/ngt.py`, which does not offer the new option

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `weights-workflow` (`scrumban-docs/specs/capabilities/weights-workflow/spec.md`)
- **Files / Modules Owned**:
  - `scripts/maritime_weights_workflow.py`
  - `tests/core/test_weights_workflow_sessions.py` (new)
  - `tests/core_integ/test_weights_workflow_sessions_postgis.py` (new)
  - `documentation/user-guides/workflow-weights-guide.md`
