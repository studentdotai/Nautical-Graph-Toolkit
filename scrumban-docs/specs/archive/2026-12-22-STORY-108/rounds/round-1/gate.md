GATE: PASS
ROUND: 1
COMMIT: 73a4c38db8c599981e0e9740d22520ca01e10b99
CODE_FINGERPRINT: 25416902fd0bc554
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 24/24)
- Checks (base_branch:dev): exit 0 in 125s
- Protected paths: none changed
- Code fingerprint: 25416902fd0bc554 (commit 73a4c38, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
...                                                                      [ 22%]
tests/utils/test_misc_utils.py .....................................     [ 25%]
tests/core/test_layer_classification_weights.py ...                      [ 26%]
tests/utils/test_logging_utils.py ...........                            [ 27%]
tests/core/test_environment_versions.py ...........                      [ 28%]
tests/core/test_s57_gdal_contract.py ..................................  [ 31%]
tests/utils/test_s57_classifier.py ....................................  [ 35%]
tests/core/test_weights.py ............................................. [ 39%]
........................................................................ [ 46%]
...............................                                          [ 50%]
tests/utils/test_check_test_graphs.py ........................           [ 52%]
tests/core/test_layers_without_geometry.py ............................. [ 55%]
.....                                                                    [ 55%]
tests/utils/test_source_distribution.py ....                             [ 56%]
tests/core/test_make_snapshots.py ......                                 [ 56%]
tests/utils/test_suite_selection.py ..........                           [ 57%]
tests/core/test_weight_calculator_snapshot.py ...............            [ 59%]
tests/core/test_route_direction.py ......                                [ 59%]
tests/core/test_chart_attributes.py .................................... [ 63%]
.............................                                            [ 66%]
tests/core/test_route_io_snapshot.py ............................        [ 69%]
tests/core/test_fillet_smoothing.py .................................    [ 72%]
tests/core/test_string_pulling.py .........................              [ 74%]
tests/core/test_weights_workflow_sessions.py ................            [ 76%]
tests/core/test_undefined_name_regressions.py ..                         [ 76%]
tests/core/test_export_debug_gpkg_snapshot.py .......................    [ 78%]
tests/core/test_buffer_zone_classify.py ..........                       [ 79%]
tests/core/test_convert_to_directed.py .....................             [ 81%]
tests/core/test_enc_factory_snapshot.py ..........................       [ 84%]
tests/core/test_static_weights_sql_counts.py ....                        [ 84%]
tests/core/test_graph_config_manager.py .............                    [ 86%]
tests/utils/test_buffer_zones.py ...............................         [ 89%]
tests/utils/test_geometry_utils_snapshot.py .........................    [ 91%]
tests/core/test_snapshot_integrity.py ..........................         [ 94%]
tests/core/test_s57_logic.py ........................................... [ 98%]
.                                                                        [ 98%]
tests/core/test_route_export.py .......                                  [ 99%]
tests/utils/test_s57_utils.py ......                                     [100%]

=============================== warnings summary ===============================
tests/utils/test_s57_utils_extra.py::TestLookups::test_attribute_type_and_by_type
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[outside]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[both_cells]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[east_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[west_cell]
tests/core/test_enc_factory_snapshot.py::TestSummaries::test_enc_summary_reports_cells_and_applied_updates
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/core/s57_data.py:5489: Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 1008 passed, 246 warnings in 124.44s (0:02:04) ================
```
