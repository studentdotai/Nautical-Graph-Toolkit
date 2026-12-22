---
story_id: STORY-103
parent_prd: PRD-2026-001
board_column: verification
class_of_service: standard
complexity: medium
surfaces: [tests, packaging]
capabilities: [chart-snapshots]
base_branch: dev
git_branch: story/STORY-103
audit_round: 2
round_limit: 3
est_agent_min: 25
est_human_min: 20
started_at: 2026-12-21
rework_note: ""
---

# Proposal: [STORY-103] Verify upgrades against real chart data

## Summary
- Adds recorded real chart data (two NOAA charts of the Golden Gate, 11 MB) and 100 tests that compare today's results with it. They need no database.
- All 100 tests already pass on the current code. They are a safety net for later GDAL, Python and library upgrades, not a bug fix.
- A changed or missing data file stops the tests with an error that names the file.
- The source distribution gains the data, its licence note and the files the tests need. It contains no S-63 data, permits or credentials.
- Chart contents are also checked by a small reader that uses neither GDAL nor this project's code, so a copied bug cannot pass unnoticed.

- **Parent PRD**: `PRD-2026-001` (`REQ-04`) | **Class of Service**: `standard` | **Complexity**: `medium`
- **Persona & JTBD**: As an Upgrader, when I change the GDAL, Python or library versions, I want to compare results with recorded real chart data, so that I notice when the output changes.

## Why
No unit test reads a real chart today, so an upgrade could change the converted data unnoticed. 2 tests are skipped because their chart files are missing. `STORY-105` and `STORY-106` need the recorded graph and routes.

Tested on 2026-12-21 in a scratch copy of `dev` with the files from the Reference Tree (GDAL 3.10.3, pandas 3.1.2):

| Check | Result |
| :--- | :--- |
| 100 ported tests | All pass, although the data was recorded with older library versions |
| 2 skipped `test_real_cell_header` tests | Pass once the charts are present |
| All unit tests | 765 pass, in 23 s with `-n auto` on 16 cores (limit: about 45 s) |
| Unit tests run from an unpacked source distribution | 765 pass with the new packaging rules |
| Feature counts read without GDAL | Equal to GDAL's: 1,215 and 2,425, before chart updates |

Four findings change the work planned in the backlog:
- **`.gitignore` needs no change.** None of the new files is ignored. The Reference Tree's exception is left out because it would let an unpacked 32 MB graph be committed by mistake.
- **The hash check has gaps.** The ported tests never check the graph and route files, and the check of the chart GeoPackage does not name the file.
- **`make_snapshots.py` does not run here as it is.** It imports `graph_metadata.py`, which this repo does not have.
- **The recorded graph and routes cannot be rebuilt from their source.** The original run is in neither repo. They stay as recorded.

## What Changes
- **ADDED**: recorded chart data and its tests; a hash check whenever the data is loaded; a check against values read without GDAL; the script that made the data; a test of the source distribution
- **MODIFIED**: the source distribution also contains the data, the two `config` files and `pytest.ini`; the 2 skipped tests always run

## Out of Scope
- The tests of routing and route export that use the same data (`STORY-105`, `STORY-106`)
- Copying run details into the recorded graph; this needs `graph_metadata.py` and belongs with `STORY-205`
- RTZ sample routes (`STORY-207`)
- Any change to the code in `src/`. If a test fails after an upgrade, that is a finding to review

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `chart-snapshots` (`scrumban-docs/specs/capabilities/chart-snapshots/spec.md`, new)
- **Files / Modules Owned**:
  - `tests/data/snapshots/` (new, 11 MB, copied unchanged except `README.md`)
  - `tests/_snapshots.py`, `scripts/make_snapshots.py` (new, ported)
  - `tests/core/test_enc_factory_snapshot.py`, `tests/core/test_weight_calculator_snapshot.py`, `tests/core/test_s57_gdal_contract.py`, `tests/utils/test_geometry_utils_snapshot.py` (new, ported)
  - `tests/core/test_snapshot_integrity.py`, `tests/core/test_make_snapshots.py`, `tests/utils/test_source_distribution.py` (new)
  - `tests/conftest.py` (snapshot fixtures only), `tests/core/test_s57_logic.py` (skip marker and docstring only), `tests/TESTS_GUIDE.md`
  - `MANIFEST.in`, `THIRD_PARTY_LICENSES.md`
