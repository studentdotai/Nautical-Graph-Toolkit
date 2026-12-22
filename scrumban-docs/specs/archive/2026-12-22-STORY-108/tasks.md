# Implementation Tasks: [STORY-108]

## 1. Product fixes
- [x] 1.1 Failing unit test: static weights in `sql` mode on a small graph give the real count per layer, `layers_applied` is right, and a layer without matches gives 0
- [x] 1.2 Fix the five places in `weights.py`, and check every other SQLite `rowcount` for statements that start with `WITH`. Confirm that the resulting weights are identical before and after
- [x] 1.3 Failing unit tests for layers without geometry with GeoPackage and SpatiaLite, using the Golden Gate chart snapshot: same rows and columns, filter by chart, and unchanged results for layers with geometry
- [x] 1.4 Fix `get_layer` for all three backends. PostGIS is checked in 4.4

## 2. Test graph recipe
- [x] 2.1 Move the three recipe files to `scripts/` and `config/`. Remove the `sessions` check and its warning
- [x] 2.2 Failing unit tests for `check_test_graphs.py`, without a database: a missing `data/enc_west.gpkg` gives a clear message in `results`; `ngt-pytest` schemas are ignored; schemas added between runs are accepted, during a run reported; changed charts are still reported; schema names without `_test` are refused
- [x] 2.3 Make them pass
- [x] 2.4 Run the whole recipe once, with a leftover `ngt-pytest` schema present. Record counts and time. Result: started without the generated GeoPackages; 5 min 40 s; same counts as in `SPIKE-108` (12,461 nodes; 48,516 and 97,032 edges); content of all tables identical to the build of 2026-12-19

## 3. Test setup
- [x] 3.1 Set the three schema names in `config/test_config.yml`; extend `test_pg_safety.py`
- [x] 3.2 Port `data_checks.py` and the fixtures, with indexed copies; keep large files out of `/tmp`
- [x] 3.3 Write the protection check. Prove with throwaway test schemas that it reports a changed value, a new table and a removed table. Result: `test_working_schema_check_postgis.py`, 6 cases including a moved geometry and rows rewritten in another order

## 4. Integration tests
- [x] 4.1 Port the buffer, land buffer and bearing tests. A failed PostGIS query fails the test; prove it with a table name that does not exist. Keep the parameter name `postgis_engine` of `compare_graph_to_geometry`, because the notebook `geometry_utils.ipynb` uses it
- [x] 4.2 Port the directed graph, enrichment, static, directional and dynamic weight tests
- [x] 4.3 In the dynamic weight tests, apply static weights first and use `open_water_base_multiplier` as the limit for `bonus_factor`. If a test still fails, find out whether the test or the product is wrong. A defect in the product goes to the maintainer before it is fixed here. Result: the summary of `WeightsOpen` on PostGIS is wrong; the maintainer chose a separate story (`STORY-116`), and two tests are marked `xfail(strict=True)`. A skip that hid the PostGIS sources check now fails instead
- [x] 4.4 Port `test_enc_factory`: tagged schema, `overwrite=False`, all layers instead of only `lndmrk`, and every layer must match, including `c_aggr`, `c_asso` and `dsid`. Also filter `dsid` by one chart in every backend. Prove that one differing layer fails the test. Result: the first full run found six list columns missing in SpatiaLite; the maintainer chose to fix it here, and all 114 layers now match (110 of them hold data)
- [x] 4.5 Port the two chart conversion tests in place of the manual scripts: tagged schema, `overwrite=False`, no `require_tag`, and update charts that are in both sets
- [x] 4.6 Remove the list of switched-off files; update `test_suite_selection.py`, the test order in `tests/conftest.py` and the import in `import_deeptest.ipynb`

## 5. Release check
- [x] 5.1 Run the documented command. Record the number of tests, skips with their reasons, the time and the highest memory use. No skip may be caused by missing data or a missing database. Result (2026-12-21, final code): 277 tests, 267 passed, 2 xfailed (`STORY-116`), 8 skipped because the check does not apply to the variant (2 summary comparisons between `gdf` and the per-layer backends, 3 `WeightsOpen` column checks for `Weights`, 3 source checks for `WeightsOpen`); 36 min 40 s; database at most 4.6 GB of 7.75 GB; exit code 0. After audit round 1, only `test_deep_s57_converter.py` and `test_dynamic_weights_cross_backend.py` changed; both were run again: 61 passed, 6 skipped (same reasons), 2 xfailed, 16 min
- [x] 5.2 Stop a run in the middle, then run again: it passes without manual cleanup. Result: killed with `SIGKILL` while `graph_main_test` held 4 tables; the next full run passed (266 passed, 2 xfailed, 37 min) and removed the schema
- [x] 5.3 Compare checksums of all working schemas from before 2.4 and after 5.2, using a script that is independent of the protection check. Result: identical before development and after the final run of 5.1, including the list of schemas
- [x] 5.4 Update `TESTS_GUIDE.md` (recipe, release check, known differences, saving the result) and the `integration-tests` skill
- [x] 5.5 Move the generated GeoPackages (`data/test_files/fine_graph_test_graph.gpkg`, `data/compare_graphs/*`) aside, follow `TESTS_GUIDE.md` literally, and correct every undocumented step. Restore the old files if this fails. Do this together with 2.4 or 5.1 to save a run. Result: the three GeoPackages were moved aside; step 1 was checked by comparing both archives with `data/test_files` (no differences); step 2 was skipped as the guide allows, because step 3 (`prerequisites`) passed; step 4 rebuilt all three files and tables (2.4); the release command was copied from the guide for 5.1. No step was missing
- [x] 5.6 Make sure "What Changes" in `proposal.md` matches the final result, because the changelog is generated from it
- [x] 5.7 Run `verify-gate STORY-108` and fix every failure (ticked before the run, because the gate refuses open tasks; the gate receipt is the proof)
