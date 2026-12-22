# Review Brief: [STORY-108] Check a release against real PostGIS

## Summary
- **One documented command** in `tests/TESTS_GUIDE.md` now checks a release against PostGIS and real charts. The final run had 277 integration tests (before: 141, of which 62 were switched off): 267 passed, 8 skipped because the check does not apply to that variant, and 2 failed as expected (`STORY-116`). Time 37 min; the database used at most 4.6 GB of the 7.75 GB that Docker Desktop allows. The suite now has 281 tests: audit round 1 added 4 cases without a database that prove the chart import check can fail.
- **Working data is protected**: before and after each run, the content of every table in the configured schemas is compared, and a difference fails the run. An independent checksum script found all working schemas identical before development and after the final run.
- **A failing PostGIS query now fails its test**, including in the chart import comparison (audit round 1).
- **Product fixes (your decisions 1, 3 and 4)**:
  - GeoPackage weighting in `sql` mode reports real counts instead of `-1`.
  - `get_layer` reads `dsid`, `c_aggr` and `c_asso`, and filters `dsid` by the clean chart name.
  - In SpatiaLite, `get_layer` returns the six list columns (`mask`, `usag`, …) that it used to leave out. All 114 layers now match across the three formats.
- **The test graph recipe** moved from the archive into `scripts/` and `config/` and got 12 unit tests. A build from scratch took 5 min 40 s and gave the same counts as `SPIKE-108`.
- **Kill-and-rerun works**: a run killed with `SIGKILL` left `graph_main_test` behind, and the next full run passed and removed it.

| Change | Files |
| :--- | :--- |
| Product | `src/nautical_graph_toolkit/core/weights.py` (5 counters), `src/nautical_graph_toolkit/core/s57_data.py` (`get_layer`, chart filter, SpatiaLite lists) |
| Test safety | `tests/_pg_safety.py`, `tests/conftest.py`, `tests/core_integ/conftest.py`, `tests/core_integ/data_checks.py` |
| Integration tests | `tests/core_integ/` (5 switched on again, 7 new or ported, 2 manual scripts removed) |
| Unit tests | `tests/core/test_static_weights_sql_counts.py`, `tests/core/test_layers_without_geometry.py`, `tests/utils/test_check_test_graphs.py`, `test_pg_safety.py`, `test_suite_selection.py` |
| Recipe | `scripts/build_test_graphs.sh`, `scripts/check_test_graphs.py`, `config/test_graphs_config.yml`, `config/test_config.yml` |
| Docs and planning | `tests/TESTS_GUIDE.md`, `.claude/skills/integration-tests/SKILL.md`, `import_deeptest.ipynb`, backlog and story map (`STORY-116`) |

## Auditor Verdicts

| Check | Round 1 (`25416902fd0bc554`) | Round 2 (`0850e059d8d25dae`) |
| :--- | :--- | :--- |
| `verify-gate` (`ruff` + `pytest tests/core tests/utils`, 1,009 tests in about 135 s; limit 300 s) | PASS | PASS |
| `auditor-code-spec` (opus) | CHANGES: the chart import test could pass with PostGIS missing from its comparison | PASS, no findings |
| `auditor-architecture` (opus) | PASS, 11 notes | PASS, no findings |

Round 1 fix: the import test now fails if a layer, a pair of formats or a difference is missing from the comparison. A test without a database proves it, and the two changed modules passed again against PostGIS (61 passed, 6 skipped, 2 xfailed). The full release run is from before this change; only these two modules changed since.

## Assumptions Made
- **`STORY-116` scores and place are my proposal.** You decided "separate story". I added it to v0.1.7 at pull 7 with WSJF 6.0 (value 2, urgency 1, risk reduction 3, 1 point). Two tests carry `xfail(strict=True)` and fail as soon as it is fixed.
- **The integration tests turn off SQLite's wait for the disk** (`OGR_SQLITE_SYNCHRONOUS=OFF`), as one unit test already did. This cut the file-format import test from 47 min to 2.5 min. It applies only to the tests: release-check times say nothing about real chart update speed.
- **Step 2 of the guide (importing the charts) was not repeated**, because step 3 confirmed that `enc_west` and `data/enc_west.gpkg` already hold the 47 charts. The unpack commands of step 1 were checked by comparing both archives with `data/test_files` (no differences).
- **The rules "one run at a time" and "no `-n`" are written down, not enforced.**

## For the Human
1. `src/nautical_graph_toolkit/core/s57_data.py`, `SpatiaLiteManager._add_number_lists`: rows are matched by the row id that fiona reports, and the chart filter is passed on as SQL that is already escaped. It reads the layer a second time, so large SpatiaLite layers take about twice as long to read.
2. `get_layer` now returns a plain `DataFrame` for layers without geometry. This used to raise an error; no caller in `src`, `scripts` or the notebooks depends on it.
3. `tests/core_integ/conftest.py`, `production_schema_guard`: content check of all configured schemas before and after each run. The first test's setup, which includes the first check, took 33 s in each full run.
4. `test_dynamic_weights_cross_backend.py`, `WRONG_SUMMARY`: please confirm that two `xfailed` results are acceptable in a release check until `STORY-116` is done.
5. **Left out, possible new stories**:
   - Real chart updates in GeoPackage and SpatiaLite wait for the disk after every small change: 5 to 12 minutes per step for two charts on this disk.
   - Enforcing one run at a time with a database lock.
   - Auditor hardening notes, such as finding the geometry column in PostGIS by type instead of by the name `wkb_geometry`.
6. **Files to decide on**: `output/story108_backup/` holds your previous three generated GeoPackages, which the new build replaced. My logs `output/story108_*` and `output/release-check.txt` are kept as evidence until your review.
