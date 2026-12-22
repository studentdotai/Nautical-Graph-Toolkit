GATE: PASS
ROUND: 3
COMMIT: 44675192541bf3975ef536fd34f195de7587bf05
CODE_FINGERPRINT: a3f2e3b2715ea7fa
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 3, tasks 12/12)
- Checks (base_branch:dev): exit 0 in 122s
- Protected paths: none changed
- Code fingerprint: a3f2e3b2715ea7fa (commit 4467519, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
tests/core/test_make_snapshots.py ......                                 [ 23%]
tests/core/test_route_io_snapshot.py ............................        [ 25%]
tests/utils/test_s57_utils.py ......                                     [ 26%]
tests/utils/test_buffer_zones.py ...............................         [ 29%]
tests/utils/test_s57_utils_extra.py ................................     [ 32%]
tests/core/test_convert_to_directed.py .....................             [ 34%]
tests/core/test_enc_factory_snapshot.py ..........................       [ 37%]
tests/utils/test_logging_utils.py ...........                            [ 38%]
tests/core/test_static_weights_sql_counts.py ....                        [ 38%]
tests/core/weights/test_enrichment.py ...................                [ 40%]
tests/core/weights/test_zone_penalties.py .......                        [ 41%]
tests/core/test_graph_config_manager.py .............                    [ 42%]
tests/utils/test_check_test_graphs.py ........................           [ 44%]
tests/utils/test_bearing.py ............................................ [ 49%]
....                                                                     [ 49%]
tests/core/test_pathfinding_snapshot.py ................................ [ 52%]
...                                                                      [ 53%]
tests/core/test_s57_gdal_contract.py ..................................  [ 56%]
tests/core/test_string_pulling.py .........................              [ 58%]
tests/core/weights/test_weights_open.py ...........................      [ 61%]
tests/utils/test_pg_safety.py ..................................         [ 64%]
tests/utils/test_s57_classifier_extra.py ............................... [ 68%]
...                                                                      [ 68%]
tests/core/weights/test_dynamic_weights.py .....................         [ 70%]
tests/utils/test_misc_utils.py .....................................     [ 74%]
tests/utils/test_source_distribution.py ....                             [ 74%]
tests/core/weights/test_static_weights.py .............................. [ 77%]
...                                                                      [ 77%]
tests/core/test_weight_calculator_snapshot.py ...............            [ 79%]
tests/utils/test_geometry_utils_snapshot.py .........................    [ 81%]
tests/core/test_snapshot_integrity.py ..........................         [ 84%]
tests/core/test_s57_logic.py ........................................... [ 88%]
.                                                                        [ 88%]
tests/core/test_chart_attributes.py .................................... [ 92%]
.............................                                            [ 94%]
tests/core/test_fillet_smoothing.py .................................    [ 98%]
tests/core/test_environment_versions.py ...........                      [ 99%]
tests/core/test_route_export.py .......                                  [100%]

=============================== warnings summary ===============================
tests/core/test_layers_without_geometry.py::test_dsid_is_found_by_clean_and_original_chart_name[spatialite-US5OAKFF.000]
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[both_cells]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[east_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[outside]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[west_cell]
tests/core/test_enc_factory_snapshot.py::TestSummaries::test_enc_summary_reports_cells_and_applied_updates
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/core/s57_data.py:5489: Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 1013 passed, 246 warnings in 121.82s (0:02:01) ================
```
