GATE: PASS
ROUND: 2
COMMIT: c1c94997c5f3ffa1b00440b6c09a14f0bee716aa
CODE_FINGERPRINT: d0eb60f0f2f7fe34
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 2, tasks 12/12)
- Checks (base_branch:dev): exit 0 in 122s
- Protected paths: none changed
- Code fingerprint: d0eb60f0f2f7fe34 (commit c1c9499, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
tests/core/test_undefined_name_regressions.py ..                         [ 33%]
tests/core/weights/test_enrichment.py ...................                [ 35%]
tests/core/weights/test_static_weights.py .............................. [ 38%]
...                                                                      [ 38%]
tests/utils/test_check_test_graphs.py ........................           [ 40%]
tests/utils/test_suite_selection.py ..........                           [ 41%]
tests/utils/test_s57_classifier.py ....................................  [ 45%]
tests/core/test_string_pulling.py .........................              [ 47%]
tests/core/test_forced_route_and_mask_snapshot.py ...................... [ 49%]
..............                                                           [ 51%]
tests/core/test_route_export.py .......                                  [ 51%]
tests/utils/test_pg_safety.py ..................................         [ 55%]
tests/utils/test_source_distribution.py ....                             [ 55%]
tests/core/test_chart_attributes.py .................................... [ 59%]
.............................                                            [ 62%]
tests/core/weights/test_base_weights.py .......................          [ 64%]
tests/core/test_fillet_smoothing.py .................................    [ 67%]
tests/core/test_weight_calculator_snapshot.py ...............            [ 69%]
tests/core/test_make_snapshots.py ......                                 [ 69%]
tests/utils/test_s57_utils.py ......                                     [ 70%]
tests/core/test_convert_to_directed.py .....................             [ 72%]
tests/core/test_weights_workflow_sessions.py ................            [ 73%]
tests/core/test_buffer_zone_classify.py ..........                       [ 74%]
tests/core/test_layers_without_geometry.py ............................. [ 77%]
......                                                                   [ 78%]
tests/utils/test_logging_utils.py ...........                            [ 79%]
tests/core/test_graph_config_manager.py .............                    [ 80%]
tests/core/test_static_weights_sql_counts.py ....                        [ 81%]
tests/core/test_enc_factory_snapshot.py ..........................       [ 83%]
tests/core/test_compare_route_baseline.py .....                          [ 84%]
tests/utils/test_buffer_zones.py ...............................         [ 87%]
tests/utils/test_s57_classifier_extra.py ............................... [ 90%]
...                                                                      [ 90%]
tests/core/weights/test_zone_penalties.py .......                        [ 91%]
tests/core/test_snapshot_integrity.py ..........................         [ 93%]
tests/core/test_layer_classification_weights.py ...                      [ 94%]
tests/utils/test_geometry_utils_snapshot.py .........................    [ 96%]
tests/core/test_s57_gdal_contract.py ..................................  [100%]

=============================== warnings summary ===============================
tests/utils/test_s57_utils_extra.py::TestPropertiesConvert::test_unhandled_type_passthrough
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
================ 1013 passed, 246 warnings in 121.93s (0:02:01) ================
```
