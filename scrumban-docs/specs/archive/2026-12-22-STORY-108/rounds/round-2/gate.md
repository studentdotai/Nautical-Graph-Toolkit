GATE: PASS
ROUND: 2
COMMIT: 73a4c38db8c599981e0e9740d22520ca01e10b99
CODE_FINGERPRINT: 0850e059d8d25dae
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 2, tasks 24/24)
- Checks (base_branch:dev): exit 0 in 125s
- Protected paths: none changed
- Code fingerprint: 0850e059d8d25dae (commit 73a4c38, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
tests/core/test_forced_route_and_mask_snapshot.py ...................... [ 33%]
..............                                                           [ 35%]
tests/core/test_route_io_snapshot.py ............................        [ 37%]
tests/core/test_s57_logic.py ........................................... [ 42%]
.                                                                        [ 42%]
tests/core/test_pathfinding_snapshot.py ................................ [ 45%]
...                                                                      [ 45%]
tests/utils/test_logging_utils.py ...........                            [ 46%]
tests/utils/test_s57_classifier_extra.py ............................... [ 49%]
...                                                                      [ 50%]
tests/core/test_graph_config_manager.py .............                    [ 51%]
tests/core/test_layers_without_geometry.py ............................. [ 54%]
......                                                                   [ 55%]
tests/core/test_enc_factory_snapshot.py ..........................       [ 57%]
tests/core/test_compare_route_baseline.py .....                          [ 58%]
tests/core/test_make_snapshots.py ......                                 [ 58%]
tests/core/test_static_weights_sql_counts.py ....                        [ 59%]
tests/core/test_s57_gdal_contract.py ..................................  [ 62%]
tests/utils/test_s57_utils_extra.py ................................     [ 65%]
tests/utils/test_misc_utils.py .....................................     [ 69%]
tests/core/test_layer_classification_weights.py ...                      [ 69%]
tests/utils/test_s57_utils.py ......                                     [ 70%]
tests/utils/test_bearing.py ............................................ [ 74%]
....                                                                     [ 74%]
tests/core/test_weight_calculator_snapshot.py ...............            [ 76%]
tests/utils/test_suite_selection.py ..........                           [ 77%]
tests/core/test_weights_workflow_sessions.py ................            [ 78%]
tests/core/test_weights.py ............................................. [ 83%]
........................................................................ [ 90%]
...............................                                          [ 93%]
tests/core/test_buffer_zone_classify.py ..........                       [ 94%]
tests/core/test_route_export.py .......                                  [ 95%]
tests/core/test_convert_to_directed.py .....................             [ 97%]
tests/core/test_snapshot_integrity.py ..........................         [100%]

=============================== warnings summary ===============================
tests/core/test_route_direction.py::test_narrow_corridor_contains_the_cheapest_route[start0-end0]
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_chart_attributes.py::test_file_backends_return_lists[chart.gpkg-options0]
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/gdal.py:9395: RuntimeWarning: The output driver does not seem to natively support StringList type for field COLOUR. Converting it to String(JSON) instead. -mapFieldType can be used to control field type conversion.
    return _gdal.wrapper_GDALVectorTranslateDestName(*args)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[east_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[outside]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[both_cells]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[west_cell]
tests/core/test_enc_factory_snapshot.py::TestSummaries::test_enc_summary_reports_cells_and_applied_updates
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/core/s57_data.py:5489: Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 1009 passed, 247 warnings in 124.36s (0:02:04) ================
```
