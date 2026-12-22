---
story_id: STORY-109
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: low
surfaces: [tests]
capabilities: [test-safety]
base_branch: dev
git_branch: story/STORY-109
audit_round: 3
round_limit: 3
est_agent_min: 15
est_human_min: 10
started_at: 2026-12-22
rework_note: ""
---

# Proposal: [STORY-109] Find the failing weight step quickly

## Summary
- `tests/core/weights/`, a package with one test file per weight step, replaces `tests/core/test_weights.py` (2,484 lines). A step that stops working then fails its own file.
- Nothing the old file checks is lost: each of its 142 test functions has a counterpart, and both versions cover the same lines and branches.
- One test function (2 cases) is added. Neither the old file nor the new package notices when static penalties or bonuses stop working.
- Only tests and docs change. `test_graph_metadata_hooks.py` is left out because it needs a v0.1.7 feature (`STORY-205`).

- **Parent PRD**: `PRD-2026-001` (`REQ-06`) | **Class of Service**: `standard` | **Complexity**: `low`
- **Persona & JTBD**: As a Maintainer, when a weight test fails, I want the file name to show which step broke, so that I know where to look without searching a 2,484-line file.

## Why
Measured on 2026-12-22 in a scratch copy of `dev`:

| Check | Old file | New package |
| :--- | :--- | :--- |
| Test cases | 148 pass | 150 pass |
| Lines and branches covered in `src/` | Baseline | Identical |
| Without credentials and without network | Not measured | 150 pass |

Then one value in the result of one step at a time was changed on purpose, still with the 150 ported cases:

| Broken step | Files that fail |
| :--- | :--- |
| Layer list from the configuration; tier rules | `test_base_weights.py` |
| Enrichment | `test_enrichment.py` |
| Static blocking | `test_static_weights.py` |
| **Static penalty; static bonus** | **None: all 150 tests pass** |
| Dynamic weights; smooth mode | `test_dynamic_weights.py` and `test_weights_open.py` |
| Zone penalties | `test_zone_penalties.py` |
| Extra columns of `WeightsOpen` | `test_weights_open.py` |
| PostGIS table manager | `test_postgis_table_manager.py` |

- A file can also fail because its tests use the result of the broken step. For example, `WeightsOpen` uses the dynamic calculation of `Weights`, and the zone tests check how dynamic weights use the zones. `tests/TESTS_GUIDE.md` says which file to look at first.
- A wrong configuration value fails the file of the step that uses it, for example `test_zone_penalties.py` for a zone penalty.
- The gap in static penalties and bonuses is also in the old file. With the added test (152 cases), exactly the matching case fails, in `test_static_weights.py`.

## What Changes
- **ADDED**: weight tests in one file per step, and a test for static penalties and bonuses in memory
- **MODIFIED**: none; the toolkit itself does not change

## Out of Scope
- `test_graph_metadata_hooks.py` (`STORY-205`)
- Steps that neither version tests, such as directional weights; other test files cover those
- Calculations that no weight test checks, found in the audit. The old file did not check them either, except possibly the layer list, which was not tried there:
  - configured values: `max_penalty`, the penalty for restricted depth, `aggr_mode`, and whether the layer list comes from the configuration or the fallback
  - `exp` aggregation of penalties, and the choice of the lowest depth (`test_chart_attributes.py` checks the latter)
  - in dynamic weights: the effect of static penalty, static bonus and deep-water bonus, and of the hazard score in smooth mode
- `documentation/project/devlog.md` names the old file as part of the project history, and `dev/rules/CLAUDE.md` is generated. Neither is edited

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `test-safety` (`scrumban-docs/specs/capabilities/test-safety/spec.md`)
- **Files / Modules Owned**:
  - `tests/core/weights/` (new: `__init__.py`, `conftest.py` and 7 test files)
  - `tests/core/test_weights.py` (deleted)
  - `tests/core/conftest.py` (one docstring line)
  - `tests/TESTS_GUIDE.md` (new table), `README.md` and `documentation/project/contributing.md` (example command)
