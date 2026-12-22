GATE: PASS
ROUND: 1
COMMIT: 5651aeb484664eef09c4b188ccece31dc6ca13a2
CODE_FINGERPRINT: 2729de4b148b3e59
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 11/11)
- Checks (base_branch:dev): exit 0 in 153s
- Protected paths: none changed
- Code fingerprint: 2729de4b148b3e59 (commit 5651aeb, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
.............................                                            [ 17%]
tests/core/test_buffer_zone_classify.py ..........                       [ 18%]
tests/core/test_fillet_smoothing.py .................................    [ 22%]
tests/utils/test_buffer_zones.py ...............................         [ 25%]
tests/core/test_route_direction.py ......                                [ 26%]
tests/core/test_weights_workflow_sessions.py ................            [ 27%]
tests/core/test_enc_factory_snapshot.py ..........................       [ 30%]
tests/core/test_route_io_snapshot.py ............................        [ 33%]
tests/core/test_graph_config_manager.py .............                    [ 35%]
tests/utils/test_bearing.py ............................................ [ 39%]
....                                                                     [ 40%]
tests/core/test_compare_route_baseline.py .....                          [ 40%]
tests/utils/test_s57_utils.py ......                                     [ 41%]
tests/utils/test_s57_classifier.py ....................................  [ 45%]
tests/core/test_convert_to_directed.py .....................             [ 47%]
tests/utils/test_s57_classifier_extra.py ............................... [ 50%]
...                                                                      [ 51%]
tests/core/test_s57_gdal_contract.py ..................................  [ 54%]
tests/utils/test_pg_safety.py ............................               [ 57%]
tests/core/test_route_export.py .......                                  [ 58%]
tests/core/test_pathfinding_snapshot.py ................................ [ 61%]
...                                                                      [ 62%]
tests/utils/test_geometry_utils_snapshot.py .........................    [ 64%]
tests/core/test_s57_logic.py ........................................... [ 69%]
.                                                                        [ 69%]
tests/core/test_layer_classification_weights.py ...                      [ 69%]
tests/utils/test_s57_utils_extra.py ................................     [ 73%]
tests/utils/test_logging_utils.py ...........                            [ 74%]
tests/core/test_environment_versions.py ...........                      [ 75%]
tests/core/test_undefined_name_regressions.py ..                         [ 75%]
tests/utils/test_suite_selection.py ...........                          [ 76%]
tests/core/test_export_debug_gpkg_snapshot.py .......................    [ 79%]
tests/utils/test_source_distribution.py ....                             [ 79%]
tests/core/test_make_snapshots.py ......                                 [ 80%]
tests/core/test_weights.py ............................................. [ 85%]
........................................................................ [ 92%]
...............................                                          [ 96%]
tests/utils/test_misc_utils.py .....................................     [100%]

=============================== warnings summary ===============================
tests/core/test_weight_calculator_snapshot.py::TestDirectionalParity::test_band_name_and_weight_from_dir_diff
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[outside]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[west_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[both_cells]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[east_cell]
tests/core/test_enc_factory_snapshot.py::TestSummaries::test_enc_summary_reports_cells_and_applied_updates
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/core/s57_data.py:5436: Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 941 passed, 246 warnings in 152.93s (0:02:32) =================
```
