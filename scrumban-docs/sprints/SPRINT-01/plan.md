# SPRINT-01 plan: release v0.1.6

Approved by the maintainer on 2026-12-18; `STORY-110` added with their approval on 2026-12-20. Stories and acceptance criteria: `scrumban-docs/backlog/PRD-2026-001-backlog.md`.

- **Dates**: starts 2026-12-18; no fixed end date (the scope is fixed instead).
- **Sprint goal**: a fresh install creates graphs on PostGIS and GeoPackage, the known routing and data defects are fixed, and every change can be checked without risking the database.
- **Proof**: San Francisco to Los Angeles runs on both backends in a newly built environment, plain `pytest` runs only the unit tests, and the PostGIS tests pass on `v0.1.6-rc1`.

## Committed work

| Pull | ID | Summary | Points | Subtasks | Needs |
|:-:|:--|:--|:-:|:--|:--|
| 1 | `STORY-101` | Create graphs on a fresh install | 3 | Failing version tests; raise versions; fix the 9 check failures; test in a separate new environment | none |
| 2 | `STORY-102` | Run the tests without touching PostGIS | 5 | Database safety rules; rename the test folder; plain `pytest` runs unit tests only | 101 |
| 3 | `SPIKE-108` | Generate matching test graphs | 2 | Build one small graph in both backends; write down the commands | 101, 102 |
| 4 | `STORY-110` | Weigh a graph without closing other database sessions | 1 | Failing test; close sessions only on request; check the configured schema | none |
| 5 | `STORY-104` | Keep chart attributes correct on pandas 3 | 2 | Failing tests; fix 3 checks; compare all 3 backends | 102 |
| 6 | `STORY-107` | Classify every chart layer correctly | 2 | Port tests; fix layer names; compare weights before and after | 102 |
| 7 | `STORY-103` | Verify upgrades against real chart data | 5 | Add snapshots; port tests; package and licence note | 102 |
| 8 | `STORY-105` | Respect one-way edges when searching for a route | 3 | Failing tests; fix; compare routes before and after | 103 |
| 9 | `STORY-106` | Export a detailed route to GeoPackage | 2 | Failing tests; fix both exports | 103 |
| 10 | `STORY-108` | Check a release against real PostGIS | 5 | Port the PostGIS tests; confirm the working schemas stay unchanged | 101, 102, `SPIKE-108` |
| 11 | `STORY-109` | Find the failing weight step quickly | 2 | Map old tests to new; replace the old file | 102 |

Total: **32 points**.

**Readiness**: all items passed the Definition of Ready. Telemetry, screen design and tenant isolation do not apply to this library. `STORY-108` is ready once `SPIKE-108` is done.

## Capacity

- There is no velocity history, so no target velocity or buffer is calculated. This sprint sets the baseline.
- One card in development at a time (board cap). Maintainer review will probably set the pace.
- If the sprint runs long, `STORY-109` is deferred first; nothing else in the sprint depends on it. `STORY-205` (v0.1.7) does, so it must then be done before `STORY-205` in the next sprint.

## Risks

- **Working data**: `enc_west` and `graph` hold real data. Until `STORY-102` is done, do not run plain `pytest`; use `pytest tests/core tests/utils`. `SPIKE-108` and `STORY-108` write only to schemas ending in `_test`.
- **Release contents**: `dev` was already ahead of `main` when the sprint started, mostly with the Agent-Skills-VN setup. All of it ships in v0.1.6.
- **Other database sessions**: until `STORY-110` is done, starting `maritime_weights_workflow.py` with PostGIS closes every other active session in the database.

## Closing the sprint

Follow section 7 of the PRD (release candidate, Integration Tier run, tag), then, with the maintainer's approval:

`python .claude/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py sprint-close --keep-branch --release-version 0.1.6`

`--keep-branch` matters: without it, closing deletes `dev`.
