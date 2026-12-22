---
story_id: STORY-102
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: medium
surfaces: [backend, infra]
capabilities: [test-safety]
base_branch: dev
git_branch: story/STORY-102
audit_round: 2
round_limit: 3
est_agent_min: 20
est_human_min: 30
started_at: 2026-12-18
rework_note: ""
---

# Proposal: [STORY-102] Run the tests without touching PostGIS

## Summary
- Plain `pytest` runs only the unit tests. Integration tests run only when asked for with `-m integration`.
- Test cleanup can drop only schemas that the tests created themselves and whose names end in `_test`.
- The five old integration test files that can replace or drop tables are skipped until STORY-108 replaces them. This is an addition to the story.
- The unit tests run in parallel and in random order; a trial took about 4 seconds on 16 cores.
- Not included: real-data snapshots (STORY-103), new integration tests (STORY-108) and the regrouped weight tests (STORY-109).

- **Parent PRD**: `PRD-2026-001` (REQ-04) | **Class of Service**: `standard` | **Complexity**: `medium`
- **Persona & JTBD**: As a Maintainer, when I check a change, I want plain `pytest` to run only the fast tests, so that I never overwrite database tables by accident.

## Why
Plain `pytest` currently also collects 126 integration tests that use the PostGIS database in `.env`. Some of them replace or drop tables. Until this is fixed, every card has to remember `pytest tests/core tests/utils`, and the standard quality check cannot be restored.

Baseline and trial, measured 2026-12-18 in a scratch copy without database access:
- Plain `pytest` with the ported setup: 450 tests selected, 126 left out. 449 pass.
- The 1 failure is expected: a safety test names the Reference Tree's schemas (`all_enc`, `ports`), which this project's config does not use.
- `data/test_files` now exists, so `test_enc_factory.py` would no longer skip. It would import charts into PostGIS with `overwrite=True`.

## What Changes
- **ADDED**: PostGIS schema safety rules for tests; the options `-m integration` and `--keep-test-schemas`; coverage settings; tests for the safety rules, logging and S-57 utilities; `pytest-cov`, `pytest-randomly` and `pytest-xdist`.
- **MODIFIED**:
  - Plain `pytest` runs only `tests/core` and `tests/utils`.
  - `tests/core__real_data` is renamed to `tests/core_integ`.
  - Five old integration test files are skipped with a message that names STORY-108.
  - The 102 existing core tests outside `test_weights.py`, and the utils tests, are replaced by their Reference Tree versions.
  - The install guide explains how to fix a NumPy version mismatch (open point from STORY-101).

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `test-safety` (`scrumban-docs/specs/capabilities/test-safety/spec.md`)
- **Files / Modules Owned**:
  - `pytest.ini`, `requirements.in`, `requirements.txt`, `.gitignore`, `config/test_config.yml`
  - `tests/`, except `core/test_weights.py`, `core/test_environment_versions.py` and `core/test_undefined_name_regressions.py`
  - Folder name and test commands in `README.md`, `CLAUDE.md`, `documentation/project/contributing.md`, `documentation/reference/troubleshooting.md`, `dev/rules-local/` and three notebooks (`enc_factory`, `geometry_utils`, `import_deeptest`)
  - `documentation/getting-started/install.md` (test commands and the NumPy advice)
  - `.claude/skills/integration-tests/SKILL.md` (folder name and test commands)
  - `MEMORY.md` (the integration test command)
