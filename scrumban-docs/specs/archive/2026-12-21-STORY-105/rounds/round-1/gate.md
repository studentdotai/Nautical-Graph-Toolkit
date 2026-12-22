GATE: PASS
ROUND: 1
COMMIT: f8d4872b19f7855865b8aad1a8b2427dea7170b3
CODE_FINGERPRINT: acb19f49ab129928
TREE_CLEAN: yes
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 10/10)
- Checks (base_branch:dev): exit 0 in 103s
- Protected paths: none changed
- Code fingerprint: acb19f49ab129928 (commit f8d4872, clean=yes)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
tests/utils/test_source_distribution.py ....                             [  7%]
tests/core/test_layer_classification_weights.py ...                      [  7%]
tests/utils/test_s57_utils_extra.py ................................     [ 11%]
tests/utils/test_buffer_zones.py ...............................         [ 14%]
tests/core/test_s57_logic.py ........................................... [ 19%]
.                                                                        [ 19%]
tests/core/test_undefined_name_regressions.py ..                         [ 20%]
tests/core/test_environment_versions.py ...........                      [ 21%]
tests/utils/test_misc_utils.py .....................................     [ 25%]
tests/core/test_pathfinding_snapshot.py ................................ [ 29%]
...                                                                      [ 29%]
tests/core/test_weights.py ............................................. [ 34%]
........................................................................ [ 42%]
...............................                                          [ 46%]
tests/utils/test_s57_classifier_extra.py ............................... [ 49%]
...                                                                      [ 50%]
tests/utils/test_suite_selection.py ...........                          [ 51%]
tests/utils/test_s57_utils.py ......                                     [ 51%]
tests/utils/test_bearing.py ............................................ [ 56%]
....                                                                     [ 57%]
tests/core/test_weights_workflow_sessions.py ................            [ 59%]
tests/core/test_chart_attributes.py .................................... [ 63%]
.............................                                            [ 66%]
tests/utils/test_s57_classifier.py ....................................  [ 70%]
tests/utils/test_pg_safety.py ............................               [ 73%]
tests/core/test_fillet_smoothing.py .................................    [ 77%]
tests/core/test_s57_gdal_contract.py ..................................  [ 81%]
tests/core/test_enc_factory_snapshot.py ..........................       [ 84%]
tests/core/test_snapshot_integrity.py ..........................         [ 87%]
tests/core/test_route_direction.py ......                                [ 87%]
tests/core/test_compare_route_baseline.py .....                          [ 88%]
tests/core/test_graph_config_manager.py .............                    [ 90%]
tests/utils/test_geometry_utils_snapshot.py .........................    [ 92%]
tests/core/test_convert_to_directed.py .....................             [ 95%]
tests/utils/test_logging_utils.py ...........                            [ 96%]
tests/core/test_buffer_zone_classify.py ..........                       [ 97%]
tests/core/test_weight_calculator_snapshot.py ...............            [ 99%]
tests/core/test_make_snapshots.py ......                                 [100%]

=============================== warnings summary ===============================
tests/core/test_forced_route_and_mask_snapshot.py::TestLoadLandGrid::test_no_source_returns_none
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[east_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[west_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[outside]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[both_cells]
tests/core/test_enc_factory_snapshot.py::TestSummaries::test_enc_summary_reports_cells_and_applied_updates
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/core/s57_data.py:5436: Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 883 passed, 246 warnings in 102.92s (0:01:42) =================
```
