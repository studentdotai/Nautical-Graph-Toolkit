---
story_id: STORY-101
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: medium
surfaces: [backend, infra]
capabilities: [runtime-environment]
base_branch: dev
git_branch: story/STORY-101
audit_round: 2
round_limit: 3
est_agent_min: 40
est_human_min: 20
started_at: 2026-12-18
rework_note: ""
---

# Proposal: [STORY-101] Create graphs on a fresh install

## Summary
- A fresh install gets library versions that work together, so base graph creation runs on PostGIS and GeoPackage again.
- Two new unit tests catch incompatible versions and name the package, the installed version and the required version.
- The board's quality check passes for the first time: 8 undefined names and 1 outdated test are fixed. Two of the undefined names are real crashes and get their own tests.
- The final check runs in a new, separate environment and writes only to `_test` schemas. The `nautical` environment and the `graph`, `grid`, `routes` and `enc_west` schemas are not changed.
- Not included: the pandas 3 text-column fixes (STORY-104) and the test database safety rules (STORY-102).

- **Parent PRD**: `PRD-2026-001` (REQ-01, REQ-02) | **Class of Service**: `standard` | **Complexity**: `medium`
- **Persona & JTBD**: As a Route Planner, when I install the toolkit from the guide, I want to create a base graph straight away, so that incompatible library versions never stop my workflow.

## Why
`requirements.txt` pins SQLAlchemy 2.0.41, while `environment.yml` allows any pandas from 2.3 and currently installs 3.1.2, which needs SQLAlchemy 2.0.42 or later. With the older version, pandas treats the engine as a raw connection and graph creation stops with `'Engine' object has no attribute 'cursor'`. The two layers are installed separately and the pip layer uses `--no-deps`, so nothing reports the mismatch.

Baseline, measured 2026-12-18:
- The maintainer's `nautical` environment now has SQLAlchemy 2.0.59, so the failure no longer appears there. The repository still pins 2.0.41, so a fresh install is still broken. The failure must be shown with 2.0.41 in isolation.
- Quality check: 8 undefined names; unit tests 348 pass, 1 fails.

This is first in the sprint because every later card needs a passing quality check.

## What Changes
- **ADDED**: unit tests for reading through a SQLAlchemy engine and for pandas' declared minimum versions.
- **MODIFIED**:
  - SQLAlchemy `>=2.0.42,<2.1` (a trial compile gives 2.0.59 and changes no other pin); pandas `>=2.3,<4`.
  - `EdgeCleaner` can be created. Today it always fails with `NameError`, because `PerformanceTracker` does not exist.
  - `calculate_directional_weights_sql` reports a missing geometry column with its intended message instead of `NameError`.
  - Six missing imports used only in type hints are added; behaviour does not change.
  - `test_simplify_appears_in_sql` expects the current default tolerance, 0.0001, instead of 0.0005.

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `runtime-environment` (`scrumban-docs/specs/capabilities/runtime-environment/spec.md`)
- **Files / Modules Owned**:
  - `requirements.in`, `requirements.txt`, `environment.yml`
  - `documentation/getting-started/install.md`, `THIRD_PARTY_LICENSES.md` (SQLAlchemy version only)
  - `src/nautical_graph_toolkit/core/graph.py` (`EdgeCleaner.__init__` only)
  - `src/nautical_graph_toolkit/core/weights.py` (the raise in `calculate_directional_weights_sql` only)
  - `src/nautical_graph_toolkit/utils/geometry_utils.py`, `src/nautical_graph_toolkit/utils/port_utils.py` (imports only)
  - `tests/core/test_environment_versions.py` (new), `tests/core/test_undefined_name_regressions.py` (new), `tests/utils/test_buffer_zones.py` (one assertion)
