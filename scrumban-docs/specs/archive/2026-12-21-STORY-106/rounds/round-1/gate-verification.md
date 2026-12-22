GATE: PASS
ROUND: 1
COMMIT: e1ab4f1f4ad13d41bbdd4821fc4672bcc4a35cfd
CODE_FINGERPRINT: 2729de4b148b3e59
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 11/11)
- Checks (base_branch:dev): exit 0 in 137s
- Protected paths: none changed
- Code fingerprint: 2729de4b148b3e59 (commit e1ab4f1, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
tests/core/test_forced_route_and_mask_snapshot.py ...................... [ 11%]
..............                                                           [ 12%]
tests/utils/test_buffer_zones.py ...............................         [ 16%]
tests/utils/test_misc_utils.py .....................................     [ 20%]
tests/core/test_snapshot_integrity.py ..........................         [ 22%]
tests/core/test_buffer_zone_classify.py ..........                       [ 24%]
tests/utils/test_logging_utils.py ...........                            [ 25%]
tests/utils/test_pg_safety.py ............................               [ 28%]
tests/core/test_enc_factory_snapshot.py ..........................       [ 30%]
tests/core/test_graph_config_manager.py .............                    [ 32%]
tests/utils/test_s57_utils_extra.py ................................     [ 35%]
tests/core/test_make_snapshots.py ......                                 [ 36%]
tests/core/test_route_io_snapshot.py ............................        [ 39%]
tests/utils/test_bearing.py ............................................ [ 43%]
....                                                                     [ 44%]
tests/core/test_s57_logic.py ........................................... [ 48%]
.                                                                        [ 49%]
tests/core/test_layer_classification_weights.py ...                      [ 49%]
tests/core/test_string_pulling.py .........................              [ 52%]
tests/core/test_convert_to_directed.py .....................             [ 54%]
tests/utils/test_s57_utils.py ......                                     [ 54%]
tests/core/test_s57_gdal_contract.py ..................................  [ 58%]
tests/core/test_pathfinding_snapshot.py ................................ [ 61%]
...                                                                      [ 62%]
tests/core/test_route_export.py .......                                  [ 63%]
tests/utils/test_geometry_utils_snapshot.py .........................    [ 65%]
tests/core/test_compare_route_baseline.py .....                          [ 66%]
tests/core/test_environment_versions.py ...........                      [ 67%]
tests/core/test_weight_calculator_snapshot.py ...............            [ 68%]
tests/core/test_route_direction.py ......                                [ 69%]
tests/core/test_fillet_smoothing.py .................................    [ 73%]
tests/utils/test_s57_classifier.py ....................................  [ 76%]
tests/utils/test_source_distribution.py ....                             [ 77%]
tests/core/test_chart_attributes.py .................................... [ 81%]
.............................                                            [ 84%]
tests/core/test_weights.py ............................................. [ 89%]
........................................................................ [ 96%]
...............................                                          [100%]

=============================== warnings summary ===============================
tests/core/test_export_debug_gpkg_snapshot.py::TestPathLayers::test_pass3_equals_returned_route
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[both_cells]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[east_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[west_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[outside]
tests/core/test_enc_factory_snapshot.py::TestSummaries::test_enc_summary_reports_cells_and_applied_updates
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/core/s57_data.py:5436: Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 941 passed, 246 warnings in 136.00s (0:02:15) =================
```
