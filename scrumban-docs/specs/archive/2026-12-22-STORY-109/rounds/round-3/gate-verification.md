GATE: PASS
ROUND: 3
COMMIT: 643b39f425c555c8aab156b8294bead1c146f84f
CODE_FINGERPRINT: a3f2e3b2715ea7fa
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 3, tasks 12/12)
- Checks (base_branch:dev): exit 0 in 124s
- Protected paths: none changed
- Code fingerprint: a3f2e3b2715ea7fa (commit 643b39f, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
tests/core/test_snapshot_integrity.py ..........................         [ 33%]
tests/core/test_undefined_name_regressions.py ..                         [ 33%]
tests/core/test_route_direction.py ......                                [ 34%]
tests/core/weights/test_base_weights.py .......................          [ 36%]
tests/core/test_export_debug_gpkg_snapshot.py .......................    [ 38%]
tests/utils/test_suite_selection.py ..........                           [ 39%]
tests/core/test_string_pulling.py .........................              [ 42%]
tests/core/test_buffer_zone_classify.py ..........                       [ 43%]
tests/utils/test_s57_classifier.py ....................................  [ 46%]
tests/core/test_layers_without_geometry.py ............................. [ 49%]
......                                                                   [ 50%]
tests/core/weights/test_enrichment.py ...................                [ 52%]
tests/core/weights/test_zone_penalties.py .......                        [ 52%]
tests/core/test_static_weights_sql_counts.py ....                        [ 53%]
tests/core/test_weight_calculator_snapshot.py ...............            [ 54%]
tests/utils/test_check_test_graphs.py ........................           [ 57%]
tests/utils/test_geometry_utils_snapshot.py .........................    [ 59%]
tests/core/test_environment_versions.py ...........                      [ 60%]
tests/core/weights/test_postgis_table_manager.py ......................  [ 62%]
tests/utils/test_misc_utils.py .....................................     [ 66%]
tests/core/test_make_snapshots.py ......                                 [ 67%]
tests/core/test_chart_attributes.py .................................... [ 70%]
.............................                                            [ 73%]
tests/core/test_fillet_smoothing.py .................................    [ 76%]
tests/utils/test_logging_utils.py ...........                            [ 77%]
tests/utils/test_source_distribution.py ....                             [ 78%]
tests/core/test_compare_route_baseline.py .....                          [ 78%]
tests/core/weights/test_dynamic_weights.py .....................         [ 80%]
tests/core/weights/test_weights_open.py ...........................      [ 83%]
tests/core/test_s57_logic.py ........................................... [ 87%]
.                                                                        [ 87%]
tests/core/test_route_io_snapshot.py ............................        [ 90%]
tests/utils/test_pg_safety.py ..................................         [ 93%]
tests/core/test_layer_classification_weights.py ...                      [ 94%]
tests/core/test_pathfinding_snapshot.py ................................ [ 97%]
...                                                                      [ 97%]
tests/core/test_route_export.py .......                                  [ 98%]
tests/core/test_weights_workflow_sessions.py ................            [100%]

=============================== warnings summary ===============================
tests/utils/test_s57_utils.py::test_get_properties_df
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_enc_factory_snapshot.py::TestSummaries::test_enc_summary_reports_cells_and_applied_updates
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[both_cells]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[outside]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[east_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[west_cell]
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/core/s57_data.py:5489: Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 1013 passed, 246 warnings in 123.31s (0:02:03) ================
```
